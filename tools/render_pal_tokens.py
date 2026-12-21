"""Decode a binary PAL capture and replay saved model IDs into the same reader."""
from __future__ import annotations

from argparse import ArgumentParser
from array import array
from pathlib import Path

import torch

from codec.repository_paths import repository_revision
from codec.sit_configuration_io import load_configuration
from src.artifact_publication import write_bytes_atomic, write_json_atomic
from src.data.header import VolumeReader
from src.data.pal_capture import experiment, samples
from src.data.pal_render import render, rgb, sound
from src.data.volume_capture import measurements
from src.literal_json import literal_json_loads


def replay(out, raw, config, draw):
    truth = VolumeReader().read(raw.wire)
    shape = truth.shape
    out.mkdir(parents=True,exist_ok=True)
    program,_,warm,n = experiment(config,raw.episode)
    frames,pcm,_ = samples(program,warm,n)
    for i,frame in enumerate(frames):
        # The PAL engine lends the same bottom-up surface as haar_numerators.
        rgb(out/f"native-{i}.png",frame.flip(0))
    sound(out/"native.wav",shape,pcm)
    render(out,"decoded",shape,truth.fields,"PSTAIM")
    write_bytes_atomic(out/"target.wire",raw.wire)
    receipt = dict(code=repository_revision(),episode=raw.episode,shape=shape._asdict(),
                   full_ids=len(truth.tokens)-1,octets=len(raw.wire))
    if draw is not None:
        # The prefill is read from the archived training problem. No
        # original continuation goes into the candidate's decode.
        prefix = draw["inherited"]
        ids = array("H",(e["token"] for e in draw["events"]))
        before = truth.tokens[1:1+prefix]
        reader = VolumeReader().consume(before)
        kind = draw["section"][0]
        reference = VolumeReader().consume(truth.tokens[1:1+prefix+len(ids)])
        render(out,"given",shape,reader.fields,kind)
        render(out,"held",shape,reference.fields,kind)
        reader.consume(ids)
        render(out,"gpt",shape,reader.fields,kind,reference.fields)
        write_bytes_atomic(out/"sample.u16le",ids.tobytes())
        write_bytes_atomic(out/"prefix.u16le",before.tobytes())
        receipt.update(section=draw["section"],inherited=prefix,sample_ids=len(ids),
                       commits={name:len(live) for name,live in reader.fields.items()},
                       pending=None if reader.pending is None else reader.pending.label)
    write_json_atomic(out/"episode.json",receipt)
    print(raw.episode,receipt.get("section"),len(raw.wire),flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("config","part","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--draw",nargs="+",type=Path,default=[])
    cli.add_argument("--episode",nargs="+",type=int,default=[])
    args = cli.parse_args()
    torch.set_num_threads(1)
    config = load_configuration(args.config).values
    samples_by_id = {v["episode"]:v for path in args.draw
                     for v in literal_json_loads(path.read_text())["samples"]}
    with args.part.open("rb") as inp:
        for raw in measurements(inp):
            if raw.episode in samples_by_id or raw.episode in args.episode or not (args.draw or args.episode):
                replay(args.output/str(raw.episode),raw,config,samples_by_id.get(raw.episode))


if __name__ == "__main__":
    main()
