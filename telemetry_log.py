"""Device-deferred telemetry storage independent of any training loop."""

import numpy as np
import torch
from src.terminal_host import terminal_host_array


class DeferredArrayLog:
    """Stage arrays through one pinned transfer and retire them one record late."""

    def __init__(self, spec, device, out_path, every=50, flush_every=50):
        self.keys = list(spec)
        self.shapes = [tuple(spec[key]) for key in self.keys]
        self.widths = [
            int(np.prod(shape)) if shape else 1
            for shape in self.shapes
        ]
        self.every = int(every)
        self.out_path = out_path
        self.flush_every = int(flush_every)
        self.is_cuda = torch.device(device).type == "cuda"
        self.host = torch.zeros(
            sum(self.widths),
            dtype=torch.float32,
            pin_memory=self.is_cuda,
        )
        self.event = torch.cuda.Event() if self.is_cuda else None
        self.pending_step = None
        self.steps = []
        self.rows = {key: [] for key in self.keys}
        self._dirty = False

    def should_log(self, step):
        return self.every > 0 and step % self.every == 0

    def _read(self):
        if self.event is not None:
            self.event.synchronize()
        output = {}
        offset = 0
        for key, width, shape in zip(
            self.keys,
            self.widths,
            self.shapes,
        ):
            output[key] = terminal_host_array(
                self.host[offset : offset + width]
                .clone()
                .reshape(shape)
            )
            offset += width
        return output

    def push(self, step, arrays):
        self._retire()
        stacked = torch.cat(
            [
                arrays[key].detach().to(torch.float32).reshape(-1)
                for key in self.keys
            ]
        )
        self.host.copy_(stacked, non_blocking=self.is_cuda)
        if self.event is not None:
            self.event.record()
        self.pending_step = step

    def _retire(self):
        if self.pending_step is None:
            return
        values = self._read()
        self.steps.append(int(self.pending_step))
        for key in self.keys:
            self.rows[key].append(values[key])
        self.pending_step = None
        self._dirty = True
        if len(self.steps) % self.flush_every == 0:
            self.flush()

    def flush(self):
        if not self._dirty:
            return
        payload = {"step": np.asarray(self.steps, dtype=np.int64)}
        for key in self.keys:
            payload[key.replace("/", "_")] = np.stack(self.rows[key])
        np.savez_compressed(self.out_path, **payload)
        self._dirty = False

    def close(self):
        self._retire()
        self.flush()
