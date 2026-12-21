"""Run a single committed model on one feature by sequence grid."""
from __future__ import annotations

import argparse
from pathlib import Path

from codec.sit_configuration_io import load_configuration
from src.dnn.stream_execution import Execution, profile
from src.dnn.stream_training import train
from src.dnn.stream_prefix import prefix
from src.dnn.stream_generation import generate
from src.dnn.stream_independent import independent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("descriptor",type=Path)
    parser.add_argument("links",type=Path)
    parser.add_argument("rank",type=int)
    parser.add_argument("output",type=Path)
    parser.add_argument("--mode",choices=["profile","train","prefix","draw","iid","exposure"],required=True)
    parser.add_argument("--checkpoint",type=Path)
    args = parser.parse_args()
    cfg = load_configuration(args.config).values
    runtime = Execution(cfg,args.links,args.rank,args.descriptor)
    args.output.mkdir(parents=True,exist_ok=True)
    match args.mode:
        case "profile":
            profile(runtime,args.output,args.checkpoint)
        case "train":
            train(runtime,args.output)
        case "prefix":
            prefix(runtime,args.output,args.checkpoint)
        case "draw":
            generate(runtime,args.output,args.checkpoint)
        case "iid":
            independent(runtime,args.output,args.checkpoint)
        case "exposure":
            from src.dnn.stream_exposure import exposure
            exposure(runtime,args.output,args.checkpoint)


if __name__ == "__main__":
    main()
