"""Prepare actual decoder traces, build a portable AV inspector or serve new pulls."""
from __future__ import annotations

import argparse
import base64
import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time

from live_predictions import Archive, Decoder, recording, continuation
from live_stream_data import ROOT
from src.artifact_publication import write_bytes_atomic, write_json_atomic, write_text_atomic

SITE = ROOT/"viewer"/"live"
TARGETS = ((4, 2, 4, 1), (8, 8, 16, 2), (16, 16, 16, 4))


def load(args):
    models = {}
    for folder in args.models:
        predictor = Decoder(folder)
        models[predictor.report["name"]] = predictor
    spec = next(iter(models.values())).report
    archive = Archive(args.descriptor, spec["config"]["discovery"])
    if any(m.report["data"] != archive.digest for m in models.values()):
        raise ValueError("checkpoint uses a different corpus")
    return archive, models


def chosen(archive):
    selection = []
    for j, shape in enumerate(TARGETS):
        subset = "shape" if (shape[1], shape[3]) == (16, 4) else "unseen"
        eligible = [i for i, e in enumerate(archive.episodes)
                    if tuple(e["shape"]) == shape and e["split"] == subset]
        if archive.profile == "prism":
            candidates = [(sum(a!=b for a,b in zip(e["shape"],shape)), i)
                          for i,e in enumerate(archive.episodes) if e["split"] == subset
                          and int(e["recipe"][0],16)%3 == j]
            eligible = [min(candidates)[1]]
        selection.append(eligible[0])
    return selection


def take(archive, models, episode, *, draws):
    source = archive.episodes[episode]
    case = {k: source[k] for k in ("shape", "split", "family", "history", "ticks", "q0")}
    case.update(episode=episode, schedules={})
    primary = next(iter(models.values()))
    for i, doc in enumerate(archive.docs):
        if doc["episode"] != episode:
            continue
        recording_data, stream = recording(archive, i, models)
        paths = {}
        if draws:
            coarse = next(c.octets for c in stream.cuts if c.kind == "coarse")
            first = next(c.octets for c in stream.cuts if c.kind == "arrival")
            partial = [j for j, row in enumerate(recording_data["bytes"]) if row[4]]
            middle = min(partial, key=lambda j: abs(j-len(stream.wire)*0.45), default=coarse)
            for k, cut in enumerate((first, coarse, middle)):
                paths[("body", "coarse", "partial")[k]] = continuation(
                    archive.lib, primary, stream, cut, 193+episode*17+k, 1.)
        case["schedules"][doc["schedule"]] = dict(doc=i, reference=recording_data, paths=paths)
    return case


def snapshots(args):
    archive, models = load(args)
    start = time.perf_counter()
    specs = {}
    for name, net in models.items():
        spec = net.report
        specs[name] = dict(allocation=spec["allocation"], parameters=spec["parameters"],
                           heads=spec["addresses"], seed=spec["seed"], train=spec["training"]["ids"],
                           checkpoint=spec["files"]["model.safetensors"], unseen=spec["scores"]["unseen"])
    examples, ledger = [], []
    for episode in chosen(archive):
        sample = take(archive, models, episode, draws=True)
        print(episode, sample["shape"], round(time.perf_counter()-start, 2), flush=True)
        for schedule, traces in sample["schedules"].items():
            for kind, record in {"recording":traces["reference"], **traces["paths"]}.items():
                ledger.append(dict(episode=episode, schedule=schedule, path=kind, proof=record["proof"],
                                   bytes=len(record["wire"])//2, tokens=len(record["digits"]),
                                   cut=record.get("cut"), seed=record.get("seed"),
                                   wire=record["wire"], first_ticks=record["events"][:4]))
        examples.append(sample)
    head = dict(models=specs, digest=archive.digest, primary=next(iter(models)), profile=archive.profile,
                population=len(archive.episodes))
    instrument = None
    if archive.profile == "prism":
        from src.data.live_guest import prism
        root = Path(prism.__file__).parent
        instrument = dict(synth=base64.b64encode((root/"build"/"prism.wasm").read_bytes()).decode(),
                          glsl=(root/"prism.glsl").read_text(), gains=prism.GAINS.tolist(),
                          chirp=base64.b64encode(prism.CHIRP).decode(), band=base64.b64encode(prism.BAND).decode())
    data = json.dumps(dict(**head, instrument=instrument, cases=examples), separators=(",", ":"), allow_nan=False)
    write_bytes_atomic(args.output, gzip.compress(data.encode(), compresslevel=7, mtime=0))
    write_json_atomic(args.output.with_suffix(".json"), dict(**head, samples=ledger))


def assemble(data, server=False):
    template = (SITE/"index.html").read_text()
    return (template.replace("/*STYLES*/", (SITE/"view.css").read_text())
            .replace("/*SCRIPT*/", (SITE/"instrument.js").read_text()+"\n"+(SITE/"view.js").read_text())
            .replace("<!--SNAPSHOT-->", base64.b64encode(data).decode())
            .replace('"__SERVICE__"', json.dumps(server)))


def serve(args):
    archive, models = load(args)
    page = assemble(args.gallery.read_bytes(), True).encode()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, payload, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.respond(page, "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if self.headers.get("Origin") != origin or self.headers.get_content_type() != "application/json":
                self.send_error(403)
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 1 <= n <= 2048:
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(n))
                if self.path == "/api/case":
                    episode = int(request["episode"])
                    if not 0 <= episode < len(archive.episodes):
                        raise ValueError("unknown episode")
                    out = take(archive, models, episode, draws=False)
                elif self.path == "/api/pull":
                    net = models[request["model"]]
                    _, stream, _, _ = archive.document(int(request["doc"]))
                    out = continuation(archive.lib, net, stream, int(request["cut"]),
                                       int(request["seed"]), float(request["temperature"]))
                else:
                    self.send_error(404)
                    return
                self.respond(json.dumps(out, allow_nan=False).encode(), "application/json")
            except (IndexError, KeyError, TypeError, ValueError) as exc:
                self.respond(json.dumps(dict(error=str(exc))).encode(), "application/json", 400)

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Listening at http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    capture = mode.add_parser("snapshots")
    build = mode.add_parser("assemble")
    server = mode.add_parser("serve")
    for cmd in (capture, server):
        cmd.add_argument("descriptor", type=Path)
        cmd.add_argument("--models", nargs="+", required=True, type=Path)
    for cmd in (build, server):
        cmd.add_argument("gallery", type=Path)
    for cmd in (build, capture):
        cmd.add_argument("output", type=Path)
    server.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.mode == "snapshots":
        snapshots(args)
    elif args.mode == "assemble":
        write_text_atomic(args.output, assemble(args.gallery.read_bytes()))
    else:
        serve(args)


if __name__ == "__main__":
    main()
