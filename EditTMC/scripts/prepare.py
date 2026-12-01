"""Prepare training-only EditTMC examples with legal orders, AC prefixes and R geometry."""

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import tempfile
import zlib
from pathlib import Path

import lmdb
import torch
from EditTMC.trajectory import generate
from EditTMC.model.reactant_geometry import endpoint_geometry_inputs
from EditTMC.model.runtime.causal_edit_graph import cache_prefixes
from EditTMC.model.runtime.conservative_graph_data import endpoint_state
from EditTMC.model.runtime.edit_sequence_batches import prepare_edit_record


def prepare(record):
    ident = record["pair_id"]
    result = generate(record)
    if result["status"] != "verified":
        raise ValueError(f"{ident}: {result['status']}")
    source = endpoint_state(record["reactant"])[0]
    row = prepare_edit_record(ident, source, result["group"])
    row["ac"] = cache_prefixes(row, source)
    geometry = endpoint_geometry_inputs(source, record["reactant"])
    row["inputs"].update({name: value[0].numpy() for name, value in geometry.items()})
    return row


def read_split(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["id"] for row in rows if row["split"] == "train"]
    if not ids or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty train partition and unique split IDs")
    return sorted(ids)


def database_stream(path, ids, witnesses):
    with lmdb.open(str(path), readonly=True, lock=False, subdir=False, max_dbs=16) as env:
        with env.begin(db=env.open_db(b"pairs")) as txn:
            for ident in ids:
                raw = txn.get(ident.encode())
                if raw is None:
                    raise KeyError(f"Missing training pair {ident}")
                pair = json.loads(zlib.decompress(raw))
                if ident != pair["pair_id"]:
                    raise ValueError(f"Pair ID mismatch for {ident}")
                if ident in witnesses:
                    pair["witness"] = witnesses[ident]
                yield pair


def write_shard(path, records):
    payload = zlib.compress(pickle.dumps(records, protocol=5), 1)
    path.write_bytes(payload)
    return dict(file=path.name, pairs=len(records), sha256=hashlib.sha256(payload).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--db", type=Path)
    group.add_argument("--example", type=Path, help="Single training pair in JSON format")
    parser.add_argument("--split", type=Path)
    parser.add_argument("--witnesses", type=Path, help="Optional gzipped JSONL with id and actions")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.db and not args.split:
        parser.error("--db requires --split")
    if args.workers < 1 or args.out.exists():
        parser.error("Choose positive worker count and a new output path")
    torch.set_num_threads(1)
    witnesses = {}
    if args.witnesses:
        with gzip.open(args.witnesses, "rt") as stream:
            witnesses = {r["id"]: r["actions"] for r in map(json.loads, stream)}
    if args.example:
        pairs = [json.loads(args.example.read_text())]
    else:
        pairs = database_stream(args.db, read_split(args.split), witnesses)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp, mp.Pool(args.workers) as pool:
        dest = Path(tmp) / "cache"
        dest.mkdir()
        batch, shards = [], []
        for row in pool.imap(prepare, pairs, chunksize=1):
            batch.append(row)
            if len(batch) == 128:
                shards.append(write_shard(dest / f"{len(shards):04d}.pklz", batch))
                batch = []
        if batch:
            shards.append(write_shard(dest / f"{len(shards):04d}.pklz", batch))
        manifest = dict(split="train", pairs=sum(s["pairs"] for s in shards), shards=shards)
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(dest, args.out)
    print(f"Prepared {manifest['pairs']} training pairs")


if __name__ == "__main__":
    main()
