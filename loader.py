#loader.py
### canonically 
### torchrun --standalone --nproc_per_node=8 loader.py
### but for us, probably 
### set USE_LIBUV=0
### set RANK 
### set TORCH_CUDNN_SDPA_ENABLED=1
### torchrun --standalone --nproc_per_node=1 loader.py
### ...
### uv run python loader.py --config_file configs/ascii_chart5_model.json
import os
import sys
import uuid
import glob
import time
import json
import argparse
from dataclasses import dataclass, field, asdict, fields

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
import torch._inductor.config as tconfig #... as tconfig? what on earth was that? oh okay.
from torch.nn.parallel import DistributedDataParallel as DDP
from datetime import datetime

from config_utils import ConfigError, Key, cfg_get, is_doc_key
# this fork's schema = upstream's + z_loss_coefficient + mtp. see model_schema.py; the
# base table in config_utils.py is deliberately not edited.
from model_schema import FORK_MODEL_CONFIG_SCHEMA, validate_fork_model_config
from prompt_utils import PromptGenerator
from sampler_utils import ar_sample
from t5_utils import T5BatchProcessor, AdaptiveCurriculumSampler # <-- ADD SAMPLER
import pgptlformer
import srvq

# pandas / pyarrow / bitsandbytes are imported at their point of use, not here.
# reason: this file used to be pure top-level script -- it read its own source at import
# time, asserted torch.cuda.is_available() at module scope, and pulled in a cuda-only
# optimizer library. that made it impossible to import on any machine without a gpu, which
# in turn made every function in it untestable, which is why merge_config and the
# gradient-accumulation loop could stay broken for months. everything below is import-safe;
# the training run lives in main().

### modded-nanogpt distributed dataset loader
# -----------------------------------------------------------------------------
# their simple Distributed Data Loader

def _peek_data_shard(filename):
    # only reads the header, returns header data
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
    if header[0] != 20240520:
        print("ERROR: magic number mismatch in the data .bin file!")
        print("---> HINT: Are you passing in a correct file with --input_bin?")
        print("---> HINT: Dataset encoding changed recently, re-run data prepro or refer again to README")
        print("---> HINT: For example re-run: `python dev/data/tinyshakespeare.py`, then re-try")
        exit(1)
    assert header[1] == 1, "unsupported version"
    ntok = header[2] # number of tokens (claimed)
    return ntok # for now just return the number of tokens

def _load_data_shard(filename):
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
        assert header[0] == 20240520, "magic number mismatch in the data .bin file"
        assert header[1] == 1, "unsupported version"
        ntok = header[2] # number of tokens (claimed)
        # the rest of it are tokens, stored as uint16
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == ntok, "number of tokens read does not match header?"
    return tokens

class DistributedDataLoader:
    def __init__(self, filename_pattern, B, T, process_rank, num_processes, device="cuda"):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T
        # was a hardcoded .cuda() in next_batch(). taking the device makes the loader work on
        # a cpu box, which is what lets tests/test_training_semantics.py run a real training
        # loop instead of asserting about one.
        self.device = device

        # glob files that match the pattern
        self.files = sorted(glob.glob(filename_pattern))
        assert len(self.files) > 0, f"did not find any files that match the pattern {filename_pattern}"

        # load and validate all data shards, count number of tokens in total
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= num_processes * B * T + 1
            ntok_total += int(shard_ntok)
        self.ntok_total = ntok_total

        # kick things off
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self): # advance to next data shard
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self):
        B = self.B
        T = self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        # advance current position and load next shard if necessary
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()
        return x.to(self.device), y.to(self.device)

class IntelligentAudioDataLoader:
    def __init__(self, npz_path, parquet_path, B, T, process_rank, num_processes, device="cuda"):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B  # Per-device batch size
        self.T = T  # Sequence length
        self.device = device

        print(f"[Rank {self.process_rank}] Initializing IntelligentAudioDataLoader.")

        import pandas as pd # sure why not. import literally everythign that does anything with data. you go gemini2.5.
        # 1. Load the small priority scores into memory
        priority_df = pd.read_parquet(parquet_path)
        self.weights = torch.from_numpy(priority_df['priority_score'].values).float()
        
        if self.weights.sum() > 0:
            self.weights /= self.weights.sum()
        else:
            self.weights = torch.ones_like(self.weights) / len(self.weights)

        # 2. Open the large token array using memory-mapping
        print(f"[Rank {self.process_rank}] Memory-mapping tokens from {npz_path}...")
        self.tokens_memmap = np.load(npz_path, mmap_mode='r')['tokens'][0, :]

        self.total_tokens = len(self.tokens_memmap)
        self.num_chunks = len(self.weights)
        self.chunk_size_tokens = self.total_tokens // self.num_chunks

        print(f"[Rank {self.process_rank}] Setup complete. Total tokens: {self.total_tokens}")

    def next_batch(self):
        """
        Samples a batch of *clean* token indices using priority scores,
        then reads T+1 tokens from the memory-mapped file to produce (x, y).
        This maintains a consistent API with other data loaders.
        """
        # Each process samples its own indices independently
        selected_chunk_indices = torch.multinomial(self.weights, num_samples=self.B, replacement=True)
        
        # Prepare batch tensors on CPU
        batch_x_np = np.zeros((self.B, self.T), dtype=np.int64)
        batch_y_np = np.zeros((self.B, self.T), dtype=np.int64)

        for i, chunk_idx in enumerate(selected_chunk_indices):
            # Center the sequence on the chosen chunk's start
            start_token = (chunk_idx.item() * self.chunk_size_tokens) - (self.T // 2)
            
            # We need T+1 tokens to create x and y
            end_token = start_token + self.T + 1
            
            # Boundary checks
            if start_token < 0:
                start_token = 0
                end_token = start_token + self.T + 1

            if end_token > self.total_tokens:
                end_token = self.total_tokens
                start_token = end_token - (self.T + 1)
            
            # Read only the required slice from disk into a numpy array
            buf = self.tokens_memmap[start_token:end_token]
            
            # Create x and y from the buffer
            batch_x_np[i] = buf[:-1]
            batch_y_np[i] = buf[1:]

        # Convert the final numpy batches to torch tensors and move to GPU
        x = torch.from_numpy(batch_x_np).to(self.device)
        y = torch.from_numpy(batch_y_np).to(self.device)
        
        return x, y

    def reset(self):
        # This loader is stateless, but we need the method for API consistency
        pass
# -----------------------------------------------------------------------------
# (get_batch() lived here: "downgrade to poor man's data loader / maybe superfluous bc
#  distributed data loader started working / delete? [ ]". it was unreachable and could not
#  have run -- it read module-scope names `data_dir`, `device_type` and `device` that do not
#  exist in this file. checkbox ticked.)

# custom eval pipeline woooooooo~!
class OnlineRolloutSampler:
    """
    Captures autoregressive rollouts from a model during training
    and logs them to a Parquet file with rich metadata.
    """
    def __init__(self, out_dir: str, run_id: str):
        import pyarrow as pa
        self.log_file = os.path.join(out_dir, f"rollouts_{run_id}.parquet")
        self.writer = None
        self.schema = pa.schema([
            pa.field('step', pa.int64()),
            pa.field('timestamp', pa.timestamp('us')),
            pa.field('hyperparameters', pa.string()), # Store as JSON string
            pa.field('prompt', pa.string()),
            pa.field('raw_tokens', pa.list_(pa.int32())),
            pa.field('raw_logits', pa.binary()), # Store as pickled numpy array
            pa.field('decoded_text_raw', pa.string()),
            pa.field('decoded_text_cleaned', pa.string())
        ])
        print(f"OnlineRolloutSampler initialized. Logging to: {self.log_file}")

    def capture_and_log(self, model, prompts: list[str], tokenizer, metadata: dict,
                        max_new_tokens: int, temperature=1.0, top_k=200, device='cuda',
                        autocast_ctx=None):
        import pyarrow as pa
        import pyarrow.parquet as pq

        model.eval() # Ensure model is in eval mode
        prompt_tokens = [tokenizer.encode(p) for p in prompts]
        x = torch.tensor(prompt_tokens, dtype=torch.long, device=device)
        max_seq = metadata['hyperparameters']['model_config']['training_seqlen']
        # the inlined decode loop that used to live here did `logits, _, _ = model(...)`:
        # a 3-unpack of a 4-tuple, so the whole online-rollout-capture feature has been
        # raising ValueError on its first token since forward_arg grew loss_per_sequence.
        # shared, arity-proof sampler now. no eos_id is passed, so there is no per-token
        # stop check and therefore no per-token device sync in this loop at all.
        with torch.no_grad():
            with (autocast_ctx if autocast_ctx is not None else _null_ctx()):
                x = ar_sample(model, x, max_new_tokens=max_new_tokens, max_seq=max_seq,
                              temperature=temperature, top_k=top_k)

        # ONE device->host transfer for the whole batch of rollouts. it used to be
        # `x[i].tolist()` inside the row loop, i.e. one transfer per captured sequence.
        rollout_tokens = x.cpu().tolist()

        # 2. Prepare data for Parquet logging
        table_data = []
        for i, tokens_list in enumerate(rollout_tokens):

            raw_text = tokenizer.decode(tokens_list)
            # Simple cleaning: truncate at first <eos>
            cleaned_text = raw_text.split('<eos>')[0]

            row = {
                'step': metadata['step'],
                'timestamp': metadata['timestamp'],
                'hyperparameters': json.dumps(metadata['hyperparameters']),
                'prompt': prompts[i],
                'raw_tokens': tokens_list,
                'raw_logits': b'', # Placeholder
                'decoded_text_raw': raw_text,
                'decoded_text_cleaned': cleaned_text
            }
            table_data.append(row)
            
        # 3. Write to Parquet file
        table = pa.Table.from_pylist(table_data, schema=self.schema)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.log_file, self.schema)
        self.writer.write_table(table)
        print(f"Logged {len(prompts)} rollouts for step {metadata['step']}.")

def _null_ctx():
    from contextlib import nullcontext
    return nullcontext()

def format_tensor_log(tensor: torch.Tensor, precision: int = 2) -> str:
    """Formats a 1D tensor into a compact string like '[0.12 0.34 ...]'

    iterating a tensor yields 0-d tensors and formatting each one is a separate host read,
    so this is num_buckets device syncs if `tensor` is on the gpu. it is called every step.
    the bucket distribution is now kept on the host (see main(): the curriculum sampler's
    whole state lives there because scipy's brentq runs there), so this iterates cpu memory.
    the .tolist() makes that explicit and costs nothing when the tensor is already local.
    """
    return "[" + " ".join([f"{x:.{precision}f}" for x in tensor.tolist()]) + "]"


# tools/fit_srvq.py's default, and the lr behind every codec number in srvq.py's header.
SRVQ_DEFAULT_LR = 3e-4


class DeferredScalarLog:
    """per-step logging scalars, read ONE STEP LATE, so the log line never stalls the pipe.

    `train_loss.item()` in a training loop is a full device drain per step: the host blocks
    until every queued kernel retires just to print four decimal places. the fix used by the
    modded-nanogpt lineage this trainer descends from is to copy the scalars asynchronously
    into pinned host memory and consume the PREVIOUS step's copy, which has had an entire
    training step's worth of queued work to land.

    consequence, stated plainly because it shows up in the logs: the numbers printed on the
    line labelled `step:N` are the numbers from step N-1. nothing that is COMPUTED changes --
    the loss tensors themselves are untouched and the optimizer never sees these values.
    the first logged line is skipped because there is no previous step to report.

    THE EVENT IS NOT OPTIONAL. `host.copy_(device_tensor, non_blocking=True)` is
    asynchronous, and pinned memory is exactly the case where torch will NOT insert an
    implicit sync for you. reading `host` a step later without waiting on anything is a
    data race: usually a step of queued work has covered it, and when it has not you print
    the step before last, or a torn mix of the two, and nothing anywhere says so. so the
    copy is followed by a recorded cuda Event and the read waits on it. the wait is
    essentially free precisely because the event is a full training step old -- that is the
    same argument that justifies deferring in the first place, and it is what makes the
    deferral correct rather than merely fast.

    keys are named rather than positional so that a caller logging a different SET of
    scalars (an extra objective term, say) cannot silently shift every column by one.
    """

    def __init__(self, keys, device):
        self.keys = list(keys)
        self.is_cuda = torch.device(device).type == "cuda"
        self.host = torch.zeros(len(self.keys), dtype=torch.float32,
                                pin_memory=self.is_cuda)
        self.event = torch.cuda.Event() if self.is_cuda else None
        self.pending_step = None

    def _read(self):
        if self.event is not None:
            self.event.synchronize()   # waits on a copy enqueued a full step ago
        return {k: float(self.host[i]) for i, k in enumerate(self.keys)}

    def push(self, step, scalars):
        """queue `step`'s scalars (name -> 0-d tensor or number); return the PREVIOUS
        submission as (step, {name: float}), or (None, None) the first time.

        one stack + one copy, rather than one small copy per scalar: N slot-wise
        device-to-device copies is N kernel launches to move N floats."""
        previous = (self.pending_step, self._read()) if self.pending_step is not None \
            else (None, None)
        stacked = torch.stack([
            (v.detach() if torch.is_tensor(v) else torch.tensor(float(v)))
            .to(torch.float32).reshape(())
            for v in (scalars[k] for k in self.keys)])
        self.host.copy_(stacked, non_blocking=self.is_cuda)
        if self.event is not None:
            self.event.record()
        self.pending_step = step
        return previous

    def drain(self):
        """the final submission is still in flight when the loop ends. without this the
        last step never gets logged at all."""
        if self.pending_step is None:
            return (None, None)
        out = (self.pending_step, self._read())
        self.pending_step = None
        return out


class DeferredArrayLog:
    """the same deferred-copy discipline as DeferredScalarLog, for telemetry that is a
    VECTOR rather than a scalar, written to an npz sidecar instead of a log line.

    srvq's codebook utilization is per (round, slot): 10x32 numbers per metric, five
    metrics. that is not a log column and it is not a scalar -- and it is also the number
    the study is actually about, since "the codebook collapsed to ~128 of 320 effective
    codes" is a statement about WHICH rounds died, not about a mean. so it is recorded in
    full, and the mean that does fit a log column is recorded beside it by
    DeferredScalarLog rather than instead of it.

    the copy is one stacked pinned transfer read a step late, for exactly the reason the
    scalar log gives, and the cuda Event is not optional for exactly the same reason. it
    is taken every `every` steps rather than every step because nothing here is worth a
    per-step transfer -- and on the steps in between, `should_log` is a python `%` on an
    int and the whole object costs nothing.
    """

    def __init__(self, spec, device, out_path, every=50, flush_every=50):
        self.keys = list(spec)
        self.shapes = [tuple(spec[k]) for k in self.keys]
        self.widths = [int(np.prod(s)) if s else 1 for s in self.shapes]
        self.every = int(every)
        self.out_path = out_path
        self.flush_every = int(flush_every)
        self.is_cuda = torch.device(device).type == "cuda"
        self.host = torch.zeros(sum(self.widths), dtype=torch.float32,
                                pin_memory=self.is_cuda)
        self.event = torch.cuda.Event() if self.is_cuda else None
        self.pending_step = None
        self.steps = []
        self.rows = {k: [] for k in self.keys}
        self._dirty = False

    def should_log(self, step):
        return self.every > 0 and step % self.every == 0

    def _read(self):
        if self.event is not None:
            self.event.synchronize()   # waits on a copy enqueued `every` steps ago
        out, off = {}, 0
        for k, w, s in zip(self.keys, self.widths, self.shapes):
            out[k] = self.host[off:off + w].clone().reshape(s).numpy()
            off += w
        return out

    def push(self, step, arrays):
        """queue `step`'s arrays (name -> device tensor of the declared shape); the
        PREVIOUS submission is retired into the accumulated rows first."""
        self._retire()
        stacked = torch.cat([arrays[k].detach().to(torch.float32).reshape(-1)
                             for k in self.keys])
        self.host.copy_(stacked, non_blocking=self.is_cuda)
        if self.event is not None:
            self.event.record()
        self.pending_step = step

    def _retire(self):
        if self.pending_step is None:
            return
        values = self._read()
        self.steps.append(int(self.pending_step))
        for k in self.keys:
            self.rows[k].append(values[k])
        self.pending_step = None
        self._dirty = True
        if len(self.steps) % self.flush_every == 0:
            self.flush()

    def flush(self):
        """whole-file rewrite, same argument as GroupInstrumenter.flush_arrays: a few MB
        for a whole run is cheaper than any appending format worth the dependency."""
        if not self._dirty:
            return
        payload = {"step": np.asarray(self.steps, dtype=np.int64)}
        for k in self.keys:
            payload[k.replace("/", "_")] = np.stack(self.rows[k])
        np.savez_compressed(self.out_path, **payload)
        self._dirty = False

    def close(self):
        """the last submission is still in flight when the loop ends."""
        self._retire()
        self.flush()

### modded-nanogpt
### either 24/16*20=30 batches per 4090 or 24/32*20=15 batches per 4090, 
### depending on what kind of v100 tinystories used. 
### stuff these w/:
### uv run loader.py --config_file configs/ascii_char_model.json
@dataclass
class Hyperparameters:
    # data hyperparams
    data_format : str = "bin" 
    input_bin : str = 'data/tinystories-pqt/tinystories-pqt_train_*.bin' # input .bin to train on
    input_val_bin : str = 'data/tinystories-pqt/tinystories-pqt_val_*.bin' # input .bin to eval validation loss on
    # those two trailing commas were load-bearing in the worst way: `x: str = "",` makes the
    # default the TUPLE ("",), not the empty string. audited the whole dataclass; these were
    # the only two, and test_hyperparameters_string_defaults_are_strings now checks all of it.
    input_npz: str = ""
    priority_scores_parquet: str = ""
    run_name : str = "re-pqt-rmsXrmsx3-ATTNII_fast"
    # optimization hyperparams
    batch_size : int = 4*64 # macrobatch size, in sequences, across all devices
    device_batch_size : int = 64 # batch size, in sequences, per device. try to increase/decrease by powers of 2
    sequence_length : int = 512 # sequence length, in tokens
    num_iterations : int = 4500 # number of iterations to run #target 8 hrs
    attack : int = 40 # 2*(1-betas)^-1
    release : int = 256 # number of iterations of linear warmup/warmdown for triangular or trapezoidal schedule
    weight_decay : float = 0
    # --- which optimizer runs the trunk's WEIGHT MATRICES -------------------------------
    # "adam8bit" is every run that exists today and it is the default: the matrix and
    # scalar groups get bnb.optim.Adam8bit, or torch.optim.Adam under instrument_fp32_adam,
    # or FusedInstrumentedAdam when grad_instrument_every > 0. that three-way branch is
    # untouched by this key and a run that does not set it is bit-identical to before.
    #
    # "aurora" swaps ONLY the 2-D weight matrices onto aurora.Aurora (arXiv:2606.27715,
    # the Muon-family spectral optimizer; see aurora.py). everything else -- the
    # embedding, the unembedding, biases, norms, learned scalars, the >2-D srvq codebook,
    # the codec's own group -- stays on exactly the Adam it is on today, which is the
    # Muon family's own prescription and not a convenience.
    #
    # WHY IT IS HERE: the two-arm MTP study found the auxiliary objective buys ~10-12%
    # at steps 200-600 and nothing by step 800. that is either an OPTIMIZATION effect or
    # a REPRESENTATIONAL one, and a stronger optimizer distinguishes them -- if the gap
    # shrinks under Aurora it was optimization. the optimizer is the instrument, so
    # comparability matters more here than throughput.
    # "muon" is aurora with the leverage correction off -- the ablation that makes the
    # paper's central claim falsifiable here rather than merely quoted.
    optimizer : str = "adam8bit"   # "adam8bit" | "aurora" | "muon"
    # aurora's hyperparameters. defaults are the reference implementation's EXCEPT
    # aurora_weight_decay, which is 0.025 upstream and 0 here so that swapping the
    # optimizer does not also switch on a regularizer no other arm of the study uses.
    # aurora_lr is NOT on the same scale as the Adam matrix group's 0.02: a Muon-family
    # update has unit RMS by construction and an Adam update does not.
    aurora_lr : float = 0.05
    aurora_weight_decay : float = 0.0
    aurora_momentum : float = 0.95
    aurora_nesterov : bool = True
    aurora_pp_iterations : int = 2   # (balance, polar) rounds; the paper's fixed point by 3
    aurora_pp_beta : float = 0.5     # 0.5 = undamped square-root correction
    # evaluation and logging hyperparams
    val_loss_every : int = 200 # every how many steps to evaluate val loss? 0 for only at the end
    val_tokens : int = 5242880 # how many tokens of validation data? it's important to keep this fixed for consistent comparisons
    val_fraction : float = 0.02 # paired_npz only: fraction of pairs held out of training entirely
    # --- srvq (the learned tokenizer; model_config.srvq is what turns it on) -------------
    # the [rounds, slots] half of the codec's telemetry does not fit a log column. it goes
    # to an npz sidecar beside the run's log, on the same deferred-copy discipline as every
    # other logged number. 0 = off; the SCALAR half is logged every step regardless.
    srvq_array_log_every : int = 50
    # the codec's OWN learning rate. it is not the trunk's: tools/fit_srvq.py, the fit
    # whose reconstruction and utilization numbers srvq.py's header reports, used AdamW
    # 3e-4, and the trunk's matrix group runs at 0.02. at 0.02 the codebook collapses to
    # perplexity 1.008 inside 300 steps and the code stream goes very nearly constant --
    # measured, see the readme. this is the knob that says which fit the study is running.
    srvq_lr : float = SRVQ_DEFAULT_LR
    # the presence-prefix curriculum: draw a nested code-prefix depth per row per step and
    # TRUNCATE the decoder target row to it (see srvq.SRVQCodec.build_decoder_stream).
    # false = every code present on every row, which disables the curriculum -- the codec
    # then only ever trains at full depth and the code stream stops being a nested prefix.
    srvq_prefix_curriculum : bool = True
    # --- wildcard configs (see wildcard.py, docs/wildcard-configs-and-wavelet-srvq.md) ---
    # the seed every wildcard in this config resolves against. it is a GROUP seed, not a run
    # seed: every arm of one comparison states the SAME number, so every arm draws the same
    # value for every shared key. that is a paired design (blocking on the drawn nuisance),
    # and it is why this is a config key rather than something derived from run_name or the
    # wall clock -- either of those would vary per arm and silently unblock the pair.
    # it is inert for a config with no wildcards in it, which is every config shipped today.
    wildcard_group_seed : int = 0
    # per-parameter-group gradient / optimizer-state instrumentation (see mtp_instrumentation.py)
    grad_instrument_every : int = 0   # 0 = off; otherwise emit one jsonl record every N steps
    grad_instrument_path : str = ""   # default: logs/<run_id>/grad_groups.jsonl
    # the optional metric families, each switchable ON ITS OWN because they do not
    # cost the same thing. see mtp_instrumentation.py's cost model and the readme.
    instrument_drift : bool = False       # ||theta_t - theta_0||; costs 4 bytes/param of device memory, permanently
    instrument_alignment : bool = False   # cos(grad_main, grad_mtp); costs a SECOND BACKWARD; the one family the fusion cannot help
    instrument_align_every : int = 1      # in RECORDED steps: 1 = every recorded step, 10 = every tenth
    instrument_quantiles : bool = False   # log2 histograms of |m|, v, |u|, |drift| (p50/p90/p99 recovered from them)
    instrument_effective_step : bool = False  # lr*||update||/||theta||; free on top of the fused step
    instrument_sketch : bool = False      # count-sketch of grad/update/drift direction, name-seeded, k=64
    instrument_sketch_every : int = 1     # in RECORDED steps
    instrument_stable_rank : bool = False # ||A||_F^2/||A||_2^2 per 2D weight, one power iteration/step
    instrument_rank_every : int = 1       # in RECORDED steps; the priciest of the fused families
    # per-ROW reductions: norm(dim=-1) of grad/update/exp_avg/exp_avg_sq/drift per tensor.
    # the one family that is not elementwise, i.e. the only one that can see a starved
    # NEURON population. fuses into the update kernel.
    instrument_rows : bool = False
    instrument_row_every : int = 1        # in RECORDED steps
    # the gradient noise scale / critical batch size (McCandlish et al. 2018,
    # arXiv:1812.06162 A.1), estimated from the gradient accumulation micro-steps this
    # trainer already computes. needs batch_size > device_batch_size (k >= 2 micro-steps)
    # and costs, on recorded steps only, one fp32 snapshot of the gradient (4 bytes/param)
    # and three extra passes over it per micro-step.
    instrument_noise_scale : bool = False
    instrument_noise_every : int = 1      # in RECORDED steps
    # the BASE arm has no mtp head and so no borrow_layers to read: set this to the
    # treatment arm's list (e.g. "1,3") or the base run has no decoder_borrowed group at
    # all and the two files cannot be compared on the group the experiment is about.
    instrument_borrow_layers : str = ""
    instrument_fp32_adam : bool = False # swap bnb Adam8bit -> torch.optim.Adam so optimizer state is readable exactly
    save_every : int = 12500 # every how many steps to save the checkpoint? 0 for only at the end
    #btw rollout capture will cause cuda graph breaks 
    # so this requires writing attention masking and some other extra stuff to recover lost perf.
    capture_rollouts_every: int = 0  # 0 to disable, otherwise capture every N steps
    capture_rollout_prompts_file: str = "data/TinyStories-valid.txt" # Source for prompts
    capture_rollout_batch_size: int = 32 # How many rollouts to capture at once
    # supercompute boilerplate
    ddp_run : bool = False #this stuff is so nyannoying
    # these four had no type annotation, which in a dataclass means they are not fields at
    # all -- just class attributes. they were still settable and still read, but asdict()
    # skipped them, so the ACTIVE HYPERPARAMETERS block written into every logfile has never
    # recorded the device, whether the run was compiled, or the z-loss coefficient. annotated.
    device : str = "cuda" # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
    torch_compile : bool = True   #hahahaha
    use_z_loss : bool = True
    z_loss_coefficient : float = 1e-4
    # model arch boilerplate
    model_config: dict = field(default_factory=lambda: {
        #global hparams
        "vocab_size": 50304,    #magic number wrt one specific tokenizer
        "num_layers": 4,
        #layer hparams
        "dim": 768,
        "dim_head": 64,
        "headcount": 12,
        "ff_mult": 4,
        "lambda": True, # The key 'lambda' is perfectly fine in a dictionary
        "layerwisenorm": "rmsnorm",
        "qknorm": "dynamic_shape_rmsnorm",
        "is_t5": False, #default to autoregressive
        # was True here while pgptlformer's own cfg_flag(..., default=False) said False:
        # ONE key with TWO defaults, so a config file that omitted it got attention-II and
        # a dict built in code did not. aligned to the model's, which is the value that
        # decides what actually gets constructed. every file in configs/ now states the
        # key explicitly (MODEL_CONFIG_SCHEMA requires it), so this default is reachable
        # only by running loader.py with no --config_file at all.
        "attention_deux": False,
        "attention_deux_norm": "none",  # "none" | "mean" | "inv_sqrt_s", see readme
        "attn_gate": "none",            # "none" | "sigmoid", see readme
        "rotary_embedding_base": 1000,  # yes 1000. deliberate. see pgptlformer.py.
        # t5-only special ids. None here means "not a t5 config"; the t5 setup path below
        # raises if they are still None when is_t5 is true.
        "pad_token_id": None,
        "eos_token_id": None,
        "mask_token_start_id": None,
        "training_seqlen": 512, # This was hardcoded before, good to have it here
        # --- fork keys. see model_schema.py.
        # the z weight rides WITH the model so the forward can build LossBundle.aux["z"]
        # complete; injected from the top-level z_loss_coefficient in main().
        "z_loss_coefficient": 0.0,
        # the joint-pretraining MTP head. None = no head, and the model is bit-identical
        # to the trunk.
        "mtp": None,
        # the learned SRVQ tokenizer. None = the analytic 480-token bit-packing, and the
        # model is bit-identical to the trunk. see srvq.py / srvq_schema.py.
        "srvq": None,
    })

# --- REVISED: Simplified config loading logic ---
def merge_config(args: "Hyperparameters", config_data: dict) -> "Hyperparameters":
    """merge a parsed json config into a Hyperparameters instance, loudly.

    the old version was:

        for key, value in config_data.items():
            if key in args.model_config:  args.model_config[key] = value
            elif hasattr(args, key):      setattr(args, key, value)
            else:                         print("WARNING: Unknown hyperparameter ...")

    three separate problems.
      1. the first branch matched TOP-LEVEL json keys against model_config's keys, so a
         top-level "vocab_size" would land in the model config and a nested one would not.
      2. `hasattr(args, "model_config")` is true, so the nested "model_config" dict from the
         json REPLACED the dataclass default wholesale. any key the json omitted did not
         fall back to the default -- it simply ceased to exist, and the model then read it
         with .get() and got None.
      3. a typo'd key printed a warning into a wall of startup spam and carried on training
         for eight hours with the setting you thought you had changed still at its default.
    """
    for key, value in config_data.items():
        # json has no comment syntax. '_'-prefixed keys are documentation -- a config that
        # cannot record WHY a value is what it is grows decisions nobody can reconstruct --
        # and they are dropped here rather than carried into the model.
        if is_doc_key(key):
            continue
        if key == "model_config":
            if not isinstance(value, dict):
                raise ConfigError(f"'model_config' must be an object, got {type(value).__name__}")
            unknown = sorted(k for k in set(value) - set(args.model_config)
                             if not is_doc_key(k))
            if unknown:
                raise ConfigError(
                    f"unknown model_config key(s) {unknown}. "
                    f"known keys: {sorted(args.model_config)}")
            args.model_config.update({k: v for k, v in value.items() if not is_doc_key(k)})
        elif key in {f.name for f in fields(args)}:
            setattr(args, key, value)
        else:
            raise ConfigError(
                f"unknown hyperparameter {key!r} in config file. "
                f"known keys: {sorted(f.name for f in fields(args))} + 'model_config'")

    # Ensure sequence_length is consistent between training params and model params
    args.model_config['training_seqlen'] = args.sequence_length
    # startup-time schema check on the MERGED config: types, allowed values, ranges, and
    # dim_head*headcount == dim, reported all at once. this runs once per process, before
    # any tensor exists. require_present=False because the dataclass has already supplied
    # every key -- "is it written in the FILE" is checked by tests/test_config_schema.py
    # against the file itself, which is the only place that question has an answer.
    validate_fork_model_config(args.model_config, require_present=False)
    # the top-level optimizer choice gets the same treatment the model_config keys get:
    # checked by VALUE, at startup, once. "muon" or "Aurora" or "adam" would otherwise be
    # accepted here and turn into a branch that silently falls through to the default --
    # which is the failure this file's merge_config docstring is entirely about.
    if args.optimizer not in OPTIMIZER_CHOICES:
        raise ConfigError(f"optimizer must be one of {list(OPTIMIZER_CHOICES)}, "
                          f"got {args.optimizer!r}")
    return args


def wildcard_key_for_path(path):
    """the schema Key governing a dotted config path, for THIS file's config shape.

    wildcard.default_key_for_path answers for everything under `model_config` (the fork
    table, the nested mtp block, the nested srvq block). the TOP level of a config file is
    not a Key table at all -- it is this dataclass -- so this wraps it and answers for the
    top level out of the dataclass's own defaults. that is what makes a wildcard on, say,
    `num_iterations` type-checked at declaration time instead of silently drawing a float
    into an int field.

    a float field accepts an int too (json writes 1 for 1.0, and every numeric
    Hyperparameter here is read arithmetically), which mirrors the (int, float) pairs the
    model schema already uses. an unknown top-level name is an error here rather than an
    ignored wildcard, for exactly the reason merge_config raises on an unknown key."""
    import wildcard as _wc
    if "." in path:
        return _wc.default_key_for_path(path)
    defaults = Hyperparameters()
    known = {f.name for f in fields(defaults)}
    if path not in known:
        raise _wc.WildcardError(
            f"{path}: unknown top-level hyperparameter. known keys: {sorted(known)}")
    if path == "wildcard_group_seed":
        raise _wc.WildcardError(
            "wildcard_group_seed cannot itself be a wildcard: it is the seed every wildcard "
            "in the file is drawn against, so drawing it would have to draw itself.")
    if path == "model_config":
        return None                       # a dict; its LEAVES are what carry schema keys
    default = getattr(defaults, path)
    types = (int, float) if isinstance(default, float) else type(default)
    return Key(path, types, default, doc=f"Hyperparameters.{path}")


def load_config(argv=None, resolve_wildcards=True):
    parser = argparse.ArgumentParser(description="Train a PGPT-Lformer model.")
    parser.add_argument("--config_file", type=str, default="", help="Path to a JSON configuration file.")
    parser.add_argument("--wildcard_group_seed", type=int, default=None,
                        help="override the config's wildcard_group_seed (see wildcard.py). "
                             "it is a GROUP seed: every arm of one comparison passes the "
                             "same number and draws the same values for every shared key.")
    cli_args, _ = parser.parse_known_args(argv)

    args = Hyperparameters()

    config_path = cli_args.config_file or args.config_file
    if config_path:
        print(f"Loading configuration from: {config_path}")
        with open(config_path) as f:
            config_data = json.load(f)
        # WILDCARDS RESOLVE BEFORE THE MERGE, and that ordering is not incidental:
        # merge_config validates against the by-value schema, and a wildcard -- a dict where
        # an int belongs -- is not a legal schema value. so the file is made concrete first
        # and then goes through exactly the same merge and the same validator every config
        # has always gone through. a file with no wildcards comes back unchanged, and the
        # branch below is skipped entirely, so this is a no-op for every config shipped.
        if resolve_wildcards:
            import wildcard
            seed = cli_args.wildcard_group_seed
            if seed is None:
                seed = config_data.get("wildcard_group_seed", args.wildcard_group_seed)
            if wildcard.has_wildcards(config_data):
                resolution = wildcard.resolve_config_file(
                    config_data, seed, key_for_path=wildcard_key_for_path,
                    source=config_path)
                config_data = resolution.resolved_config
                print(f"resolved {len(resolution.log)} wildcard(s) at group_seed {seed}:")
                for record in resolution.log:
                    print(f"    {record['pointer']} = {record['value']!r}  "
                          f"<- {json.dumps(record['spec'])}")
                # main() writes this beside the run once the log directory exists. it is an
                # attribute rather than a dataclass field on purpose: asdict(args) goes into
                # every logfile's ACTIVE HYPERPARAMETERS block and the resolution has its
                # own two files, so putting it in both would be two copies to disagree.
                args.wildcard_resolution = resolution
            else:
                # declaration validation is O(0) here, but calling it unconditionally means
                # the no-wildcard path and the wildcard path run the same code.
                wildcard.validate_wildcard_declarations(
                    config_data, key_for_path=wildcard_key_for_path)
        args = merge_config(args, config_data)
    else:
        args.model_config['training_seqlen'] = args.sequence_length

    return args



def _sync_if_cuda(device):
    """torch.cuda.synchronize(), but only where it means anything.

    every call to this is a full pipeline drain. all of them below sit on an INTERVAL
    boundary (checkpoint save, validation, start/end of the timed region) and exist to make
    the wall-clock measurement honest -- none of them are per-step. that is deliberate and
    it is the line: timing syncs are allowed on intervals, never in the inner loop.
    """
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


OPTIMIZER_CHOICES = ("adam8bit", "aurora", "muon")

# aurora.Aurora's kwargs, and the Hyperparameters field each one reads. kept as a table
# so that adding a knob cannot silently fail to be plumbed: tests/test_aurora.py asserts
# every entry names a real dataclass field and a real Aurora argument.
AURORA_HPARAMS = {
    "lr": "aurora_lr",
    "weight_decay": "aurora_weight_decay",
    "momentum": "aurora_momentum",
    "nesterov": "aurora_nesterov",
    "pp_iterations": "aurora_pp_iterations",
    "pp_beta": "aurora_pp_beta",
}


def aurora_kwargs_from_args(args):
    """Hyperparameters -> aurora.Aurora kwargs."""
    return {k: getattr(args, field) for k, field in AURORA_HPARAMS.items()}


def build_optimizers(model, is_t5_model, instrument_fp32_adam=False, fused=False,
                     compile_optimizer=True, srvq_lr=SRVQ_DEFAULT_LR,
                     optimizer="adam8bit", aurora_kwargs=None):
    # bitsandbytes is cuda-only, so it is imported here rather than at module scope. that
    # single import statement is the difference between "this file can be unit tested" and
    # "this file cannot be imported without a gpu".
    import bitsandbytes as bnb
    if is_t5_model:
        # modded-nanogpt optimizer inits
        adam1 = torch.optim.Adam([model.what_the_embedder_doin.weight], lr=0.3,    betas=(0.9, 0.95) )
        adam2 = torch.optim.Adam([model.tokenpicker_head.weight],       lr=0.002,  betas=(0.9, 0.95) )
        params = list(model.encoder.parameters()) + list(model.decoder.parameters())
        if getattr(model, "mtp_head", None) is not None:
            # the mtp head's params MUST be appended or they accumulate gradients and
            # never step -- a head that trains nothing, silently.
            params += list(model.mtp_head.parameters())
        # THE CODEC GETS ITS OWN GROUP AND ITS OWN LEARNING RATE, and that is not a
        # stylistic preference. it must be in SOME optimizer or it is a tokenizer that
        # never moves (the mtp_head rule, one module over), but folding it into the trunk's
        # matrix group runs the codebooks at lr 0.02 -- 67x the 3e-4 that
        # tools/fit_srvq.py used for the fit whose numbers srvq.py's header reports. that
        # was measured, not reasoned: at 0.02 the codebook collapses to perplexity 1.008
        # (163,452 of 163,840 entries dead, batch perplexity exactly 1.0) inside 300 steps,
        # the code stream becomes very nearly constant, and main CE falls to 0.016 because
        # predicting a constant is easy. a degenerate tokenizer makes both arms of the
        # study equally meaningless rather than comparable.
        srvq_params = (list(model.srvq_codec.parameters())
                       if getattr(model, "srvq_codec", None) is not None else [])
    else:
        # modded-nanogpt optimizer inits
        adam1 = torch.optim.Adam([model.what_the_embedder_doin.weight], lr=0.3,    betas=(0.9, 0.95) )
        adam2 = torch.optim.Adam([model.tokenpicker_head.weight],       lr=0.002,  betas=(0.9, 0.95) )
        params = list(model.lambdaformer.blocks.parameters())
        srvq_params = []          # the codec is t5-only; PGPT_Lformer refuses it otherwise
    # `p.ndim == 2` plus `p.ndim < 2` is not a partition: a 3-d or 4-d parameter lands in
    # NEITHER list and is silently never stepped. the trunk has none, so it never bit;
    # the srvq codebook is [rounds, slots, codebook_size, code_dimension] and would have
    # been a tokenizer that trains nothing while every loss term still went down.
    matrix_params = [p for p in params if p.ndim >= 2]
    scalar_params = [p for p in params if p.ndim < 2]
    extra = []
    # --- the Muon-family split, when it is asked for ------------------------------------
    # aurora governs the 2-D HIDDEN WEIGHT MATRICES and nothing else. the rest of
    # matrix_params -- which is exactly the >2-D tensors, i.e. the srvq codebook shape
    # [rounds, slots, codebook_size, code_dimension] if it ever lands in this list -- goes
    # on with the Adam branches below, because there is no polar factor of a 4-D tensor
    # and pretending otherwise is how you get a tokenizer that trains nothing.
    #
    # note what is NOT here: what_the_embedder_doin (adam1, lr 0.3) and tokenpicker_head
    # (adam2, lr 0.002) are already their own groups at their own lrs, and the Muon family
    # deliberately keeps embeddings and the unembedding on Adam -- their rows are TOKENS,
    # not neurons, so row-uniformity is not a property anyone wants there. the split this
    # trainer already had is the split Aurora asks for; it only had to be narrowed from
    # ndim >= 2 to ndim == 2.
    #
    # "muon" is the SAME split with the leverage correction switched off (Aurora's
    # row_balance=False), i.e. the plain polar update. it is the ablation, not a
    # recommendation: the paper's claim is that Muon starves rows and Aurora does not,
    # and a claim of the form "A does X and B does not" cannot be checked in a trainer
    # that only has B. see aurora.aurora_direction.
    aurora_params = []
    if optimizer in ("aurora", "muon"):
        aurora_params = [p for p in matrix_params if p.ndim == 2]
        matrix_params = [p for p in matrix_params if p.ndim != 2]
        from aurora import Aurora
        extra.append(Aurora(aurora_params, track_update=fused or instrument_fp32_adam,
                            row_balance=(optimizer == "aurora"),
                            **(aurora_kwargs or {})))
    elif optimizer != "adam8bit":
        raise ConfigError(f"unknown optimizer {optimizer!r}; expected one of "
                          f"{list(OPTIMIZER_CHOICES)}")
    # matrix_params may now be EMPTY (the AR trunk's only >2-D tensor count is zero, so
    # under optimizer="aurora" aurora takes all of it), and torch.optim.Optimizer raises
    # on an empty parameter list. `_group` returns None instead and the None is dropped
    # from the returned ensemble; every consumer (the LambdaLR loop, the instrumenter)
    # iterates that list and so sees one group fewer rather than a group of nothing.
    def _group(ctor, plist, **kw):
        return ctor(plist, **kw) if plist else None
    if fused:
        # WHICH OPTIMIZER AN INSTRUMENTED RUN USES, stated rather than implied: all four
        # become FusedInstrumentedAdam, i.e. fp32 Adam written in source and torch.compiled
        # so the telemetry reductions fuse into the update kernel. that means an
        # instrumented run also pays fp32 optimizer state instead of bnb's 8-bit -- the
        # cost of the instrument being cheap is memory, not time. an UNINSTRUMENTED run is
        # untouched and still gets bnb.optim.Adam8bit below.
        from mtp_instrumentation import FusedInstrumentedAdam as _FA
        adam1 = _FA([model.what_the_embedder_doin.weight], lr=0.3, betas=(0.9, 0.95),
                    compile=compile_optimizer)
        adam2 = _FA([model.tokenpicker_head.weight], lr=0.002, betas=(0.9, 0.95),
                    compile=compile_optimizer)
        adam3 = _group(_FA, matrix_params, lr=0.02, betas=(0.9, 0.95), compile=compile_optimizer)
        adam4 = _group(_FA, scalar_params, lr=0.02, betas=(0.9, 0.95), compile=compile_optimizer)
        if srvq_params:
            extra.append(_FA(srvq_params, lr=srvq_lr, betas=(0.9, 0.95),
                             compile=compile_optimizer))
    elif instrument_fp32_adam:
        # Adam8bit's exp_avg/exp_avg_sq are blockwise-quantized; mtp_instrumentation can
        # dequantize them, but for the with-MTP vs without-MTP optimizer-state comparison
        # the exact fp32 moments are worth the memory. same lr/betas, so the comparison
        # between the two INSTRUMENTED runs is still apples-to-apples.
        adam3 = _group(torch.optim.Adam, matrix_params, lr=0.02, betas=(0.9, 0.95))
        adam4 = _group(torch.optim.Adam, scalar_params, lr=0.02, betas=(0.9, 0.95))
        if srvq_params:
            extra.append(torch.optim.Adam(srvq_params, lr=srvq_lr, betas=(0.9, 0.95)))
    else:
        adam3 = _group(bnb.optim.Adam8bit, matrix_params, lr=0.02, betas=(0.9, 0.95) ) #tune this, sensitive
        adam4 = _group(bnb.optim.Adam8bit, scalar_params, lr=0.02, betas=(0.9, 0.95) ) #???, less sensitive
        if srvq_params:
            extra.append(bnb.optim.Adam8bit(srvq_params, lr=srvq_lr, betas=(0.9, 0.95)))
    return [o for o in [adam1, adam2, adam3, adam4] + extra if o is not None]


def main(argv=None):
    with open(os.path.abspath(__file__)) as f:
        code = f.read() # read the code of this file, for logging
        # (this used to read sys.argv[0] at import time, which is only this file when the
        #  file is the entrypoint. under pytest it logged pytest's own source.)

    args = load_config(argv)

    # convenience variables
    B, T = args.device_batch_size, args.sequence_length

    # set up DDP (distributed data parallel). torchrun sets this env variable
    if args.ddp_run == True:
        assert torch.cuda.is_available(), "ddp_run requires cuda"
        dist.init_process_group(backend='nccl')
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        print(f"using device: {device}")
        master_process = (ddp_rank == 0) # this process will do logging, checkpointing etc.
    else:
        # if not ddp, we are running on a single gpu, and one process
        master_process = True
        ddp_local_rank = 0
        ddp_world_size = 1
        ddp_rank = 0
        device = args.device
    if torch.device(device).type == "cuda":
        assert torch.cuda.is_available(), f"device={device} but torch.cuda.is_available() is False"
    #tokens_per_iter = train_accumulation_steps * ddp_world_size * batch_size * block_size
    #print(f"tokens per iteration will be: {tokens_per_iter:,}")

    # calculate the number of steps to take in the val loop.
    assert args.val_tokens % (B * T * ddp_world_size) == 0
    val_steps = args.val_tokens // (B * T * ddp_world_size)
    # calculate the steps of gradient accumulation required to attain the desired global batch size.
    assert args.batch_size % (B * ddp_world_size) == 0
    train_accumulation_steps = args.batch_size // (B * ddp_world_size)

    # load tokens
    if args.data_format == "bin":
        if master_process:
            print(f"Using 'bin' data format from {args.input_bin}")
        train_loader = DistributedDataLoader(args.input_bin, B, T, ddp_rank, ddp_world_size, device=device)
        # Only create val_loader if val_tokens is specified
        val_loader = None
        if args.val_tokens > 0:
            val_loader = DistributedDataLoader(args.input_val_bin, B, T, ddp_rank, ddp_world_size, device=device)
        if master_process:
            print(f"Training DataLoader: total number of tokens: {train_loader.ntok_total} across {len(train_loader.files)} files")
            if val_loader is not None:
                # this used to dereference val_loader unconditionally, one line after the
                # branch that leaves it None when val_tokens == 0.
                print(f"Validation DataLoader: total number of tokens: {val_loader.ntok_total} across {len(val_loader.files)} files")
    elif args.data_format == "audio":
        if master_process:
            print(f"Using 'audio' data format from {args.input_npz}")
        train_loader = IntelligentAudioDataLoader(args.input_npz, args.priority_scores_parquet, B, T, ddp_rank, ddp_world_size, device=device)
        # For now, validation will just re-sample from the training distribution
        val_loader = train_loader
        # A proper val set would use a different npz/parquet file.
    elif args.data_format == "jxl_npz":
        if master_process:
            print(f"Using 'jxl_npz' data format from {args.input_npz}")
        # PairedT5DataLoader lives in paired_loader.py so it can be imported and tested
        # without executing this script's module body. it hands over (ascii encoder rows,
        # the JPEG XL q90 DECODE as uint8 samples); the decoder targets do not exist yet,
        # because they are an argmax over the codec's own parameters, built per step by
        # srvq.SRVQCodec.build_decoder_stream. it was called "paired_npz" while it also
        # served the retired 1-bit bit-packed corpus, which had two modes; it has one.
        from paired_loader import PairedT5DataLoader
        train_loader = PairedT5DataLoader(args.input_npz, B, T, ddp_rank, ddp_world_size,
                                          pad_token_id=args.model_config["pad_token_id"],
                                          split="train", val_fraction=args.val_fraction,
                                          verbose=master_process)
        # real held-out rows, its own permutation state. `val_loader = train_loader`
        # measured training loss and ate the training permutation while doing it.
        val_loader = PairedT5DataLoader(args.input_npz, B, T, ddp_rank, ddp_world_size,
                                        pad_token_id=args.model_config["pad_token_id"],
                                        split="val", val_fraction=args.val_fraction,
                                        verbose=master_process)
    elif args.data_format == "interleaved_npz":
        # the single interleaved image/text stream (interleaved_format.py). it has the
        # SAME (x, y) arity as paired_npz on purpose -- x is a constant null encoder
        # prompt, y is the stream, already seq_len wide -- so the paired branch below
        # drives it verbatim and there is no second training code path. the per-token
        # segment/modality/distance labels ride on `train_loader.labels`, refreshed by
        # every next_batch(), for the MTP head's binned loss reduction.
        if master_process:
            print(f"Using 'interleaved_npz' data format from {args.input_npz}")
        from interleaved_format import InterleavedDataLoader
        train_loader = InterleavedDataLoader(args.input_npz, B, T, ddp_rank, ddp_world_size,
                                             pad_token_id=args.model_config["pad_token_id"],
                                             split="train", verbose=master_process)
        val_loader = InterleavedDataLoader(args.input_npz, B, T, ddp_rank, ddp_world_size,
                                           pad_token_id=args.model_config["pad_token_id"],
                                           split="val", verbose=master_process)
    else:
        raise ValueError(f"Unknown data_format: {args.data_format}. "
                         f"Must be 'bin', 'audio', 'jxl_npz' or 'interleaved_npz'.")
    x, y = train_loader.next_batch()

    if master_process:
        print("Building model...")

    # --- REVISED: Model instantiation is now much cleaner ---
    # No more creating a config dict. We just pass the one from our args object.
    # the z-loss coefficient rides along WITH the model so the forward can weight the term
    # at construction; LossBundle.total() then takes no arguments and no call site can drop
    # it. this is the only place it is copied down, and use_z_loss=false spells 0.0 rather
    # than a second flag the forward would have to consult.
    args.model_config["z_loss_coefficient"] = args.z_loss_coefficient if args.use_z_loss else 0.0
    model = pgptlformer.PGPT_Lformer(args.model_config)
    # the codec handle is taken BEFORE torch.compile so the presence-prefix draw (a
    # multinomial, once per step) runs eagerly, outside the compiled region, exactly as
    # srvq.py's INTEGRATION section asks. it is the same module object either way: the
    # codec is a submodule of the model and its forward runs inside the compiled graph.
    srvq_codec = model.srvq_codec
    is_srvq = srvq_codec is not None
    if hasattr(tconfig, "coordinate_descent_tuning"):
        #torch._inductor.config as tconfig
        tconfig.coordinate_descent_tuning = True # suggested by @Chillee
    model = model.to(device)
    if args.torch_compile:
        model = torch.compile(model)

    is_t5_model = args.model_config["is_t5"]
    # paired mode: prebuilt (encoder, decoder-target) rows; no span corruption, no curriculum
    # "paired" here means "the rows are prebuilt (encoder, decoder-target) pairs": no
    # span corruption, no curriculum. the interleaved stream is prebuilt in exactly that
    # sense, so it takes the same branch rather than growing a third one.
    is_paired = args.data_format in ("jxl_npz", "interleaved_npz")
    t5_processor = None
    curriculum_sampler = None
    if is_t5_model:
        if master_process:
            print("Model is in T5 mode.")
        # E.g., vocab_size = 256 for ASCII, pad=256, eos=257, mask_start=258
        pad_token_id = args.model_config['pad_token_id']
        eos_token_id = args.model_config['eos_token_id']
        mask_token_start_id = args.model_config['mask_token_start_id']
        vocab_size = args.model_config['vocab_size']

        if any(tid is None for tid in [pad_token_id, eos_token_id, mask_token_start_id]):
            raise ConfigError("When is_t5=True, the config file must specify 'pad_token_id', 'eos_token_id', and 'mask_token_start_id'.")

        # paired_npz rows are prebuilt (encoder, decoder-target) pairs: no span corruption
        # to apply and no curriculum to sample, so neither object is built. `pad_token_id`
        # above is still required and still used -- paired mode derives both padding masks
        # from it.
        if not is_paired:
            if master_process:
                print("Initializing T5BatchProcessor and the curriculum sampler.")
            t5_processor = T5BatchProcessor(
                mask_token_start_id=mask_token_start_id,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
                vocab_size=vocab_size
            )
            curriculum_sampler = AdaptiveCurriculumSampler()

        if is_srvq:
            # ONE-TIME validation of the row the codec BUILDS, in the place
            # paired_loader.validate_decoder_pad_convention would have validated the row
            # the npz SHIPPED. under srvq the decoder row is manufactured every step, so
            # the invariant three masks in mtp_head.py depend on -- rolled-in pad at
            # position 0, trailing-only padding -- is a property of build_decoder_stream
            # rather than of the data, and it is checked here, once, at the extremes of
            # the presence-prefix curriculum (shallowest and deepest draw) instead of
            # inside forward() on every step forever.
            from paired_loader import validate_decoder_pad_convention
            _probe_depths = torch.tensor(
                [srvq_codec.slots, srvq_codec.code_count, srvq_codec.code_count,
                 srvq_codec.slots], dtype=torch.int64)
            _probe_codes = torch.full((4, srvq_codec.code_count),
                                      srvq_codec.code_token_base, dtype=torch.int64)
            for _active in (None, _probe_depths):
                _t, _d = srvq_codec.build_decoder_stream(
                    _probe_codes, seq_len=T, pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id, active_codes=_active)
                validate_decoder_pad_convention(_d != pad_token_id)
            if master_process:
                print(f"SRVQ tokenizer: {srvq_codec.code_count} codes "
                      f"({srvq_codec.rounds} scale-ordered rounds x {srvq_codec.slots} "
                      f"slots) of "
                      f"{srvq_codec.codebook_size}, ids "
                      f"[{srvq_codec.code_token_base}, "
                      f"{srvq_codec.code_token_base + srvq_codec.codebook_size}); "
                      f"decoder row = 1 pad + {srvq_codec.code_count} codes + 1 eos "
                      f"= {srvq_codec.code_count + 2} of {T}; "
                      f"prefix curriculum {'ON' if args.srvq_prefix_curriculum else 'OFF'}")

    # here we wrap model into DDP container
    if args.ddp_run:
        model = DDP(model, device_ids=[ddp_local_rank])
    #raw_model = model.modules() # always contains the "raw" unwrapped model
    device_type = torch.device(device).type
    ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=(device_type == "cuda"))

    if master_process:
        print("Model built.")

    # CUDNN attention is ~4ms faster than Flash, but doesn't get selected by default in PyTorch 2.5.1
    if device_type == "cuda":
        from torch.backends.cuda import enable_cudnn_sdp, enable_flash_sdp, enable_math_sdp, enable_mem_efficient_sdp
        enable_cudnn_sdp(True)
        enable_flash_sdp(True)
        enable_mem_efficient_sdp(True)
        enable_math_sdp(False)

    optim_ensemble = build_optimizers(model, is_t5_model, args.instrument_fp32_adam,
                                      fused=(args.grad_instrument_every > 0),
                                      srvq_lr=args.srvq_lr,
                                      optimizer=args.optimizer,
                                      aurora_kwargs=aurora_kwargs_from_args(args))

    # one-shot dtype-intent check (construction time; nothing per-step). only does
    # anything if the config declared mtp.attn_dtype.
    if getattr(model, "mtp_head", None) is not None:
        import mtp_head as _mtp_head_mod
        _mtp_head_mod.check_declared_attn_dtype(model, torch.bfloat16,
                                                device_type=torch.device(device).type)

    # lr scheduler
    def get_ASR_env(it):
        assert it <= args.num_iterations
        # A) the famous linear warmup back at it again
        if it < args.attack:
            return (it+1) / args.attack
        # S) constant sustain
        elif it < args.num_iterations - args.release:
            return 1.0
        # R) release
        else:
            release_ratio = (args.num_iterations - it) / args.release
            return release_ratio

    schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, get_ASR_env) for opt in optim_ensemble]

    # begin logging
    logfile = None
    run_id = None
    tokenizer = None
    prompt_generator = None
    rollout_sampler = None
    if master_process:
        run_id = str(uuid.uuid4())
        if args.run_name is not None:
            sep="-"
            run_id = sep.join([args.run_name, run_id])

        logdir = 'logs/%s/' % run_id
        os.makedirs(logdir, exist_ok=True)
        logfile = 'logs/%s.txt' % run_id
        # the wildcard resolution, beside the run it produced. resolved_config.json is
        # RUNNABLE AS IS -- feeding it back to --config_file reproduces this run with
        # nothing left to draw -- and resolution.json is what makes "which value did run 7
        # get" a grep over runs instead of a filename convention nobody maintained.
        _resolution = getattr(args, "wildcard_resolution", None)
        if _resolution is not None:
            _paths = _resolution.write(logdir)
            print(f"wrote {' and '.join(_paths)}")
        # create the log file
        if args.capture_rollouts_every > 0:
            print("Scroingling eval toingos. Kindly wait.")
            # NOTE: You'll need a tokenizer instance. We use the ASCII one from ascii_tokenizer.py
            # For a real run, this should be the same tokenizer used for training.
            from ascii_tokenizer import SimpleASCIITokenizer # Example, adjust as needed
            tokenizer = SimpleASCIITokenizer()

            prompt_generator = PromptGenerator(args.capture_rollout_prompts_file)
            rollout_sampler = OnlineRolloutSampler(logdir, run_id) # Log to the same run directory
            print("Toingles scroingled.")
        with open(logfile, "w") as f:
            # begin the log by printing this file (the Python code)
            f.write('='*100 + '\n')
            f.write(code)
            f.write('='*100 + '\n')
            # Log the final, active hyperparameters. asdict() handles the nested dict perfectly.
            f.write("ACTIVE HYPERPARAMETERS:\n")
            f.write(json.dumps(asdict(args), indent=4))
            f.write('\n' + '='*100 + '\n')
            # log information about the hardware/software environment this is running on
            # and print the full `nvidia-smi` to file
            f.write(f"Running pytorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}\nnvidia-smi:\n")
            import subprocess
            try:
                result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                f.write(f'{result.stdout}\n')
            except FileNotFoundError:
                f.write('nvidia-smi not present on this host\n')
            f.write('='*100 + '\n')

    training_time_ms = 0
    # start the clock
    _sync_if_cuda(device)
    t0 = time.time()
    # begin training
    train_loader.reset()

    # --- device-sync accounting for the logging path -------------------------------------
    # train_loss / aux_loss used to be .item()'d on the step that produced them, which is a
    # full device drain per step for the sake of a print statement. they are now copied
    # asynchronously into pinned host memory and read back one step late. see DeferredScalarLog.
    # the columns are the LossBundle's own scalar names. main_loss is the PURE main CE in
    # every arm, so a with-MTP run and a without-MTP run log the SAME quantity in that
    # column -- which they did not, before LossBundle: the logged "main loss" was
    # main + alpha*mtp, and every MTP-vs-base comparison drawn from it was invalid.
    # total_loss is what backward() actually saw.
    LOG_KEYS = ["main_loss", "total_loss", "z_weighted"]
    if getattr(model, "mtp_head", None) is not None:
        LOG_KEYS += ["mtp_loss", "mtp_weighted"]
    srvq_array_log = None
    if is_srvq:
        # LossBundle.scalars() emits these three the moment forward_t5 splices
        # srvq_out.loss_terms into aux; naming them here is what puts them in a column.
        # main_loss stays the pure decoder CE over code ids -- nothing srvq is folded into
        # it, in either arm.
        for _name in ("srvq_recon", "srvq_codebook", "srvq_commit"):
            LOG_KEYS += [f"{_name}_loss", f"{_name}_weighted"]
        # the SCALAR half of the codec's utilization telemetry rides in the same single
        # pinned transfer as the losses. the [rounds, slots] half cannot -- see
        # DeferredArrayLog.
        LOG_KEYS += list(srvq.SRVQCodec.TELEMETRY_SCALAR_KEYS)
        if master_process and args.srvq_array_log_every > 0:
            srvq_array_log = DeferredArrayLog(
                srvq_codec.telemetry_array_shapes(), device,
                out_path=os.path.join(logdir, "srvq_telemetry.npz"),
                every=args.srvq_array_log_every)
            print(f"srvq per-(round,slot) telemetry -> {srvq_array_log.out_path} "
                  f"(every {args.srvq_array_log_every} steps)")
    step_log = DeferredScalarLog(LOG_KEYS, device)
    pending_log = None   # (step, aug_log) awaiting the scalars queued on the previous step
    _zero_scalar = torch.zeros((), device=device)

    # --- per-parameter-group gradient / Adam-state instrumentation.
    # `instrumenter is None` when disabled: every call site below is then a python identity
    # test and costs exactly nothing. see mtp_instrumentation.py's cost model.
    instrumenter = None
    if master_process and args.grad_instrument_every > 0:
        from mtp_instrumentation import GroupInstrumenter
        _inst_path = args.grad_instrument_path or os.path.join(logdir, "grad_groups.jsonl")
        # ALIGNMENT IS SINGLE-PROCESS ONLY. it replaces loss.backward() with two
        # torch.autograd.grad() calls, and autograd.grad does not fire the AccumulateGrad
        # hooks DDP installs -- under ddp the all-reduce would simply not happen and the
        # ranks would silently diverge. refuse loudly rather than produce a broken run.
        # (this is not a limitation anything here runs into: ddp_run is false in every
        # shipped config and every experiment in this project is a single H200.)
        _align = bool(args.instrument_alignment)
        if _align and ddp_world_size > 1:
            print("!! instrument_alignment is single-process only (autograd.grad bypasses "
                  "DDP's gradient hooks); disabling it for this ddp run.")
            _align = False
        # THE NOISE SCALE IS SINGLE-PROCESS ONLY, and for a sharper reason than alignment:
        # under ddp the gradient all-reduce fires on the LAST micro-step, so the difference
        # this family takes between consecutive p.grad snapshots would be
        # (world-averaged sum) - (local sum) on that step -- not a microbatch gradient at
        # all, and the resulting tr(Sigma) would be a measurement of the all-reduce.
        _noise = bool(args.instrument_noise_scale)
        if _noise and ddp_world_size > 1:
            print("!! instrument_noise_scale is single-process only (the ddp all-reduce "
                  "lands inside the accumulation loop it differences); disabling it.")
            _noise = False
        if _noise and train_accumulation_steps < 2:
            print(f"!! instrument_noise_scale needs two batch sizes and this run has "
                  f"{train_accumulation_steps} micro-step(s) per optimizer step "
                  f"(batch_size {args.batch_size} == device_batch_size {B}); disabling "
                  f"it. raise batch_size to get a large-batch gradient to compare "
                  f"against.")
            _noise = False
        _borrow = ([int(x) for x in args.instrument_borrow_layers.replace(",", " ").split()]
                   if args.instrument_borrow_layers else None)
        instrumenter = GroupInstrumenter(
            model, optim_ensemble, out_path=_inst_path, every=args.grad_instrument_every,
            run_name=args.run_name or run_id, borrow_layers=_borrow,
            drift=bool(args.instrument_drift),
            alignment=_align,
            align_every=int(args.instrument_align_every),
            grad_accum_steps=train_accumulation_steps,
            quantiles=bool(args.instrument_quantiles),
            effective_step=bool(args.instrument_effective_step),
            sketch=bool(args.instrument_sketch),
            sketch_every=int(args.instrument_sketch_every),
            stable_rank=bool(args.instrument_stable_rank),
            rank_every=int(args.instrument_rank_every),
            rows=bool(args.instrument_rows),
            row_every=int(args.instrument_row_every),
            noise_scale=_noise,
            noise_every=int(args.instrument_noise_every),
            # B_small of the two-batch-size noise-scale estimator, in sequences. this is
            # the DEVICE batch -- what one micro-step's backward sees -- and B_big is
            # train_accumulation_steps times it, which is args.batch_size.
            micro_batch_size=B,
            meta={"has_mtp": getattr(model, "mtp_head", None) is not None,
                  "fp32_adam": True,      # the fused optimizer is fp32 Adam by construction
                  # the SEARCH DIMENSIONS this run sat at. `optimizer` is one of them (see
                  # Hyperparameters.optimizer): the study optimizes each arm for its own
                  # fastest loss descent and holds only compute constant, so the optimizer
                  # is allowed to differ BETWEEN arms and that difference is a result. it
                  # is recorded here so a comparison can state where each arm sat rather
                  # than assume they matched.
                  # NOTE the trunk's per-group learning rates (0.3 / 0.002 / 0.02) are
                  # STILL hardcoded in build_optimizers and are not sweepable from a
                  # config. see tools/describe_study.py, which reports that as an open
                  # gap rather than pretending the search dimension exists.
                  "optimizer": args.optimizer,
                  "aurora_lr": args.aurora_lr,
                  "srvq_lr": args.srvq_lr,
                  "batch_size": args.batch_size,
                  "device_batch_size": args.device_batch_size})
        print(f"grad/optimizer instrumentation -> {_inst_path} "
              f"(every {args.grad_instrument_every} steps; optimizer = "
              f"FusedInstrumentedAdam, fp32 state)")

    for step in range(args.num_iterations + 1):
        last_step = (step == args.num_iterations)
        # This effectively ignores timing first 10 steps, which are slower for weird reasons.
        # Alternately, and slightly more correctly in terms of benchmarking, we could do 10
        # steps with dummy data first, and then re-initialize the model and reset the loader.
        if step == 10:
            training_time_ms = 0
            t0 = time.time()
        timed_steps = float('nan') if step <= 11 else (step - 10) + 1 # <= 11 to avoid bug in val

        if master_process and (last_step or (args.save_every != 0 and step % args.save_every == 0)):
            # stop the clock
            _sync_if_cuda(device)
            training_time_ms += 1000 * (time.time() - t0)
            # save the state of the training process
            log = dict(step=step, code=code, model=model.state_dict(), model_args=args.model_config, optim_ensemble=[opt.state_dict() for opt in optim_ensemble])
            torch.save(log, 'logs/%s/state_step%06d.pt' % (run_id, step))
            # start the clock again
            _sync_if_cuda(device)
            t0 = time.time()

        # once in a while evaluate the validation dataset
        if ((last_step and val_steps > 0) or (args.val_loss_every > 0 and step % args.val_loss_every == 0)):
            # stop the clock
            _sync_if_cuda(device)
            training_time_ms += 1000 * (time.time() - t0)
            # run validation batches
            model.eval()
            if val_loader is None:
                if master_process:
                    print("something weird about your validation loader happened. like it didn't exist?\nskipping validation~!")
            else:
                val_loader.reset()
                val_loss = torch.zeros((), device=device)
                val_aux_loss = torch.zeros((), device=device)
                val_mtp_loss = torch.zeros((), device=device)
                for _ in range(val_steps):
                    x_val_continuous, y_val_continuous = val_loader.next_batch()
                    # --- Apply same conditional logic as in training ---
                    if is_t5_model and is_paired and is_srvq:
                        # THE PREFIX CURRICULUM IS A TRAINING-TIME DRAW AND IS NOT TAKEN
                        # HERE. validation encodes at FULL DEPTH, every step, so the val
                        # number is a fixed quantity rather than one that moves with a
                        # random depth; and it is the depth the codec is actually asked
                        # for at sampling time.
                        model_args = {
                            "input_ids": x_val_continuous.to(device),
                            "decoder_input_ids": None,
                            "targets": None,
                            "encoder_padding_mask": (x_val_continuous != args.model_config["pad_token_id"]).to(device),
                            "decoder_padding_mask": None,
                            "srvq_samples": srvq.samples_from_uint8(y_val_continuous.to(device)),
                            "srvq_active_codes": None,
                        }
                    elif is_t5_model and is_paired:
                        dec_in_val = torch.roll(y_val_continuous, shifts=1, dims=1)
                        dec_in_val[:, 0] = args.model_config["pad_token_id"]
                        model_args = {
                            "input_ids": x_val_continuous.to(device),
                            "decoder_input_ids": dec_in_val.to(device),
                            "targets": y_val_continuous.to(device),
                            "encoder_padding_mask": (x_val_continuous != args.model_config["pad_token_id"]).to(device),
                            "decoder_padding_mask": (dec_in_val != args.model_config["pad_token_id"]).to(device)
                        }
                    elif is_t5_model:
                        masked_inputs, decoder_inputs, target_labels, \
                        encoder_mask, decoder_mask = t5_processor(x_val_continuous, avg_span_length=3, mask_prob=0.15)
                        model_args = {
                            "input_ids": masked_inputs.to(device), "decoder_input_ids": decoder_inputs.to(device),
                            "targets": target_labels.to(device), "encoder_padding_mask": encoder_mask.to(device),
                            "decoder_padding_mask": decoder_mask.to(device)
                        }
                    else: # Autoregressive mode
                        padding_mask = torch.ones_like(x_val_continuous, dtype=torch.bool)
                        model_args = {
                            "input_ids": x_val_continuous.to(device), "targets": y_val_continuous.to(device),
                            "padding_mask": padding_mask.to(device)
                        }
                    with ctx:
                        # arity-proof: the val loop used to 4-unpack, which is exactly the
                        # coupling that killed the samplers.
                        outputs = model(**model_args, return_logits=False, return_zloss=args.use_z_loss)
                        vs = outputs[1].scalars()
                        # val_loss is the PURE main CE, same quantity as the train column.
                        # accumulate ON DEVICE. no .item() anywhere in the val loop.
                        val_loss += vs["main_loss"]
                        val_aux_loss += vs.get("z_weighted", _zero_scalar)
                        val_mtp_loss += vs.get("mtp_loss", _zero_scalar)
                if args.ddp_run:
                    dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
                    dist.all_reduce(val_aux_loss, op=dist.ReduceOp.AVG)
                    dist.all_reduce(val_mtp_loss, op=dist.ReduceOp.AVG)
                val_loss /= val_steps
                val_aux_loss /= val_steps
                val_mtp_loss /= val_steps
                # log val loss to console and to logfile
                if master_process:
                    # ONE host transfer for the whole validation pass, and it is on the
                    # validation interval by construction.
                    # still ONE host transfer for the whole validation pass, now of three
                    # scalars instead of two. val_loss is the pure main CE.
                    v_loss, v_aux, v_mtp = torch.stack(
                        [val_loss, val_aux_loss, val_mtp_loss]).cpu().tolist()
                    line = (f'step:{step}/{args.num_iterations} val_loss:{v_loss:.4f} '
                            f'val_aux_loss:{v_aux:.4f} val_mtp_loss:{v_mtp:.4f} '
                            f'train_time:{training_time_ms:.0f}ms '
                            f'step_avg:{training_time_ms/(timed_steps-1):.2f}ms')
                    print(line)
                    with open(logfile, "a") as f:
                        f.write(line + '\n')
            # start the clock again
            _sync_if_cuda(device)
            t0 = time.time()

        # every once in a (probably longer) while sample autoregressive rollouts from model
        if master_process and (args.capture_rollouts_every > 0 and (last_step or step % args.capture_rollouts_every == 0)):
            if is_t5_model:
                # this used to be `pass`, not a skip. it printed "Skipping online rollouts"
                # and then fell straight through into the autoregressive rollout code it had
                # just announced it was skipping.
                print("\n--- Skipping online rollouts: T5 model requires a different generation method ---")
            else:
                print("\n--- Capturing online rollouts ---")
                prompts = prompt_generator.get_prompts(args.capture_rollout_batch_size)

                metadata = {
                    'step': step,
                    'timestamp': datetime.now(),
                    'hyperparameters': asdict(args)
                }

                # The rollout length will be context length - prompt length
                max_new = args.sequence_length - 32 # Assuming 32-char prompts

                rollout_sampler.capture_and_log(
                    model.module if args.ddp_run else model, # unwrap DDP model
                    prompts,
                    tokenizer,
                    metadata,
                    max_new_tokens=max_new,
                    device=device,
                    autocast_ctx=ctx,
                )
                print("--- Finished capturing rollouts ---\n")

        # bit confusing: we want to make sure to eval on 0th iteration
        # but also after the very last iteration. so we loop for step <= num_iterations
        # instead of just < num_iterations (one extra due to <=), only to do
        # the validation/sampling one last time, and then we break right here as we're done.
        if last_step:
            break

        # NEW: compute task distribution per accumulated batch, not per microbatch
        bucket_distribution = None
        crsm_diag = None
        if is_t5_model and not is_paired:
            # the curriculum sampler's ENTIRE state is host-side: its ema tensors are cpu
            # tensors and get_distribution() runs scipy's brentq on numpy. asking for the
            # distribution on `device` only to (a) run one multinomial and (b) format it into
            # a log line meant shipping it across the bus and then reading it back a scalar
            # at a time. keep it where it already lives.
            crsm_diag = curriculum_sampler.get_distribution(device='cpu')
            bucket_distribution = crsm_diag['p_final']

        # --- train time ---
        model.train()
        # per-micro-step curriculum observations, kept ON DEVICE and drained exactly once
        # per optimizer step (see below). the old code did
        #     for i in range(loss_per_seq.size(0)):
        #         curriculum_sampler.update(bucket_indices[i].item(), loss_per_seq[i].item())
        # which is 2*device_batch_size host transfers PER MICRO-STEP -- 256 pipeline drains
        # per optimizer step at B=32, accum=4. it also reused the name `i`, clobbering the
        # gradient-accumulation counter (see below).
        pending_curriculum = []
        # hoisted above the micro-step loop because the gradient-alignment split has to
        # replace backward() INSIDE it. should_record() is a pure function of the step, so
        # hoisting changes nothing about which steps are recorded.
        _instrument_now = instrumenter is not None and instrumenter.should_record(step)
        _align_now = instrumenter is not None and instrumenter.should_align(step)
        # the gradient noise scale needs the MICROBATCH gradients, which exist only inside
        # the loop below, so like alignment its gate is hoisted: a python bool tested once
        # per micro-step and false on every unrecorded step.
        _noise_now = instrumenter is not None and instrumenter.should_noise(step)
        for micro_step in range(1, train_accumulation_steps+1):
            # batch item construction (if you're reviewing this code make this 10x faster ;) )
            if is_t5_model and not is_paired:
                # Process the continuous batch into a T5 objective
                # this is a very 176k token gem2.5 way of passing variables lol but whatever
                masked_inputs, decoder_inputs, target_labels, \
                encoder_mask, decoder_mask, bucket_indices = t5_processor.create_curriculum_batch(
                    x, bucket_distribution, curriculum_sampler)

                # Prepare keyword arguments for the model
                model_args = {
                    "input_ids": masked_inputs.to(device),
                    "decoder_input_ids": decoder_inputs.to(device),
                    "targets": target_labels.to(device),
                    "encoder_padding_mask": encoder_mask.to(device),
                    "decoder_padding_mask": decoder_mask.to(device)
                }
            elif is_t5_model and is_paired and is_srvq:
                # x = ascii encoder rows, y = THE IMAGE (uint8 q90 decode). the decoder
                # targets do not exist yet: forward_t5 encodes the image with the codec,
                # argmaxes, and builds the row. everything this branch is responsible for
                # is the image and the prefix draw.
                model_args = {
                    "input_ids": x.to(device),
                    "decoder_input_ids": None,
                    "targets": None,
                    "encoder_padding_mask": (x != args.model_config["pad_token_id"]).to(device),
                    "decoder_padding_mask": None,
                    # uint8 across the bus (4x less traffic than float32), divided by 255
                    # on the device: static shape, no sync, and the [0, 1] convention is
                    # stated in exactly one place.
                    "srvq_samples": srvq.samples_from_uint8(y.to(device)),
                    # the presence-prefix draw. ONCE PER STEP, EAGERLY, outside the
                    # compiled region -- it is a multinomial over a [rounds] host-resident
                    # distribution and it allocates a [B] device tensor.
                    "srvq_active_codes": (srvq_codec.sample_active_codes(y.size(0),
                                                                         device=device)
                                          if args.srvq_prefix_curriculum else None),
                }
            elif is_t5_model and is_paired:
                # x = encoder rows, y = decoder targets (already padded to T by the loader).
                # no span corruption and no curriculum: the pairs are prebuilt.
                decoder_inputs = torch.roll(y, shifts=1, dims=1)
                decoder_inputs[:, 0] = args.model_config["pad_token_id"]  # t5_utils convention
                model_args = {
                    "input_ids": x.to(device),
                    "decoder_input_ids": decoder_inputs.to(device),
                    "targets": y.to(device),
                    "encoder_padding_mask": (x != args.model_config["pad_token_id"]).to(device),
                    "decoder_padding_mask": (decoder_inputs != args.model_config["pad_token_id"]).to(device)
                }
            else: # Autoregressive mode
                # Create a simple padding mask (assuming 0 is padding for AR, or none is used)
                # In your case, the .bin files are unpadded streams, so the mask is all ones.
                padding_mask = torch.ones_like(x, dtype=torch.bool)
                # Prepare keyword arguments for the model
                model_args = {
                    "input_ids": x.to(device),
                    "targets": y.to(device),
                    "padding_mask": padding_mask.to(device)
                }

            # network forward()
            with ctx:
                outputs = model(**model_args, return_logits=False, return_zloss=args.use_z_loss)
                losses, loss_per_seq = outputs[1], outputs[2]
                # every term stays separate. `train_scalars` is what gets logged -- main_loss
                # is the pure main CE -- and the backward scalar is built by NAMING the terms,
                # each of which carries its own weight. see pgptlformer.LossBundle.
                train_scalars = losses.scalars()
                # the codec's telemetry is NOT part of the bundle's scalars(): it is not a
                # loss, nothing weights it and total() cannot see it. it is merged into the
                # SAME deferred transfer as the losses because two transfers per step to
                # print one line is two too many. last micro-step wins, exactly as
                # train_scalars does.
                train_telemetry = losses.telemetry
                loss = losses.total()
                # loss_per_seq is literally already mean reduced along non-skipped indices, ergo
                # loss_per_seq is of shape [B]
                # we may now pass that right into curriculum_sampler; but NOT one scalar at a
                # time, and NOT from inside the autocast region.
                if is_t5_model and not is_paired:
                    pending_curriculum.append((bucket_indices, loss_per_seq.detach()))
            # backward pass
            if _align_now:
                # THE RECORDED STEP TAKES A DIFFERENT ROUTE TO THE SAME GRADIENT: two
                # autograd.grad() calls (main+z, and alpha*mtp) summed into p.grad, which
                # is what yields cos(grad_main, grad_mtp) per group. the parameters end up
                # with the same gradient plain backward() would have left -- asserted in
                # tests/test_instrumentation.py::
                # test_alignment_backward_matches_plain_total_backward, because if the
                # instrumented step trained differently the whole comparison would be void.
                # single-gpu only; the ddp guard is at construction.
                instrumenter.backward_with_alignment(losses)
            elif args.ddp_run and micro_step < train_accumulation_steps:
                with model.no_sync(): # there's no need to sync gradients every accumulation step
                    loss.backward()
            else:
                # this `else` did not exist. under ddp, the FINAL micro-step -- the one that
                # is supposed to trigger the gradient all-reduce -- never called backward()
                # at all, so every ddp run silently dropped 1/train_accumulation_steps of
                # its gradient and never synced. single-gpu runs were unaffected, which is
                # why it survived: nobody here has been running ddp.
                loss.backward() # just sync on the last step
            if _noise_now:
                # |g_i|^2 for THIS micro-step's gradient, recovered by differencing
                # p.grad against the previous micro-step's snapshot. it must run before
                # the next backward adds into p.grad, i.e. here, and it is the only work
                # this family does inside the loop.
                instrumenter.observe_microbatch(micro_step)
            x, y = train_loader.next_batch()

        # ONE host transfer per optimizer step for the whole curriculum update, replaying the
        # updates in exactly the order the old per-item loop applied them. the sampler state
        # is only READ by get_distribution() at the top of the step, so moving the writes to
        # the end of the accumulation loop is state-identical -- same values, same order,
        # same count. this transfer is deliberate and irreducible: AdaptiveCurriculumSampler
        # runs scipy.optimize.root_scalar (brentq) on the host, so the losses have to land on
        # the host eventually. once per step, not once per sequence.
        if is_t5_model and not is_paired and pending_curriculum:
            all_buckets = torch.cat([b for b, _ in pending_curriculum]).tolist()
            all_losses = torch.cat([l.float() for _, l in pending_curriculum]).cpu().tolist()
            for bucket_idx, item_loss in zip(all_buckets, all_losses):
                curriculum_sampler.update(bucket_idx, item_loss)

        for p in model.parameters():    #grad accum normalization?
            if p.grad is not None:      #params off the taken path (e.g. attn-II off) have no grad
                p.grad /= train_accumulation_steps
        # per-parameter-group gradient instrumentation. this trainer does NOT clip, so the
        # pre-clip and post-clip records would be the same tensor -- recorded once, labelled
        # "pre_clip", and clip_ratio reported as 1.0 rather than fabricated.
        if _instrument_now:
            instrumenter.record_gradients(step, phase="pre_clip")
        # skip muon momentum warmup since we're adaming it
        #...
        # step the optimizers and schedulers
        for opt, sched in zip(optim_ensemble, schedulers):
            opt.step()
            sched.step()
        if _instrument_now:
            instrumenter.record_optimizer_state(step)
            # train_scalars are device tensors; emit() folds them into its own transfer.
            instrumenter.emit(step, extra=train_scalars)
        # null the gradients
        model.zero_grad(set_to_none=True)
        # --- train time is already over ---

        # logging
        #dist.all_reduce(train_loss, op=dist.ReduceOp.AVG) # all-reducing the training loss would be more correct in terms of logging, but slower
        if master_process:
            aug_log = ""
            if is_t5_model and not is_paired:
                # -- Tier 1: Concise `stdout` log --
                # all three of these are already host-side tensors (see get_distribution
                # above), so none of them sync.
                tgt_l = crsm_diag['target_loss'].item()
                exp_l = crsm_diag['expected_loss'].item()
                lmbda = crsm_diag['lambda']
                p_final_str = format_tensor_log(bucket_distribution, precision=2)
                aug_log += f"| crclm: Tgt_L:{tgt_l:.2f} Exp_L:{exp_l:.2f} λ:{lmbda:.2f} Dist:{p_final_str}"

            # queue this step's scalars, get the previous step's back.
            _, previous = step_log.push(
                step, {k: train_scalars.get(k, train_telemetry.get(k, _zero_scalar))
                       for k in LOG_KEYS})
            # the per-(round, slot) arrays, on their own interval and their own transfer.
            if srvq_array_log is not None and srvq_array_log.should_log(step):
                srvq_array_log.push(step, train_telemetry)
            if pending_log is not None and previous is not None:
                prev_step, prev_aug, prev_time = pending_log
                ultimate_log = (f"step:{prev_step+1}/{args.num_iterations} "
                                + " ".join(f"{k}:{previous[k]:.4f}" for k in LOG_KEYS)
                                + f" train_time:{prev_time:.0f}ms "
                                f"step_avg:{prev_time/(float('nan') if prev_step <= 11 else (prev_step-10)+1):.2f}ms"
                                + prev_aug)
                print(ultimate_log)
                with open(logfile, "a") as f:
                    f.write(ultimate_log+"\n")
            pending_log = (step, aug_log, training_time_ms + 1000 * (time.time() - t0))

    if master_process:
        # drain the one deferred log line still in flight. this used to push a fake
        # (0.0, 0.0) record just to shift the pipeline; drain() reads it directly.
        if pending_log is not None:
            _, previous = step_log.drain()
            if previous is not None:
                prev_step, prev_aug, prev_time = pending_log
                ultimate_log = (f"step:{prev_step+1}/{args.num_iterations} "
                                + " ".join(f"{k}:{previous[k]:.4f}" for k in LOG_KEYS)
                                + f" train_time:{prev_time:.0f}ms" + prev_aug)
                print(ultimate_log)
                with open(logfile, "a") as f:
                    f.write(ultimate_log+"\n")
        if torch.device(device).type == "cuda":
            print(f"peak memory consumption: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB")

    # clean up nice
    if instrumenter is not None:
        instrumenter.close()      # final flush of the sidecar arrays
    if srvq_array_log is not None:
        srvq_array_log.close()    # the last push is still in flight; then write the npz
    if args.ddp_run:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
