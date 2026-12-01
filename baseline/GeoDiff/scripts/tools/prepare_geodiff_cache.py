#!/usr/bin/env python3
"""Lossless precomputation only: avoids repeated LMDB/XYZ parsing and graph hops."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import lmdb
import torch
from baseline.GeoDiff.model.data import DEFAULT_DATA, GeoDiffDataset
from baseline.GeoDiff.model.efficiency import source_identity, encode_row, decode_row

_DS = None


def init_worker(path):
    global _DS
    torch.set_num_threads(1)
    _DS = {s: GeoDiffDataset(path, s) for s in ("train", "val", "test")}


def process(item):
    split, index = item
    row = _DS[split][index]
    raw = encode_row(row)
    again = decode_row(raw)
    for k, v in row.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(v, again[k]), (row["id"], k)
        else:
            assert v == again[k]
    return (
        row["id"],
        raw,
        len(row["elements"]),
        int((row["elements"] == 1).sum()),
        int((row["pair_features"][:, 4] > 0).sum()),
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, default=ROOT / "data/geometry_cache")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "manifest.json").exists():
        old = json.loads((args.out / "manifest.json").read_text())
        if old["complete"] and old["source"] == source_identity(args.data):
            print("Existing verified cache", flush=True)
            return
        raise ValueError("Existing incompatible cache; choose a new output")
    if shutil.disk_usage(args.out).free < 5 * 2**30:
        raise RuntimeError("Insufficient preparation disk headroom")
    ds = {s: GeoDiffDataset(args.data, s) for s in ("train", "val", "test")}
    jobs = [(s, i) for s in ds for i in range(len(ds[s]))]
    started = time.perf_counter()
    source = source_identity(args.data)
    env = lmdb.open(str(args.out / "data.lmdb"), subdir=False, map_size=4 * 2**30)
    n = h = 0
    sizes = {}
    edges = {}
    txn = env.begin(write=True)
    with ProcessPoolExecutor(
        args.workers, mp_context=mp.get_context("spawn"), initializer=init_worker, initargs=(args.data,)
    ) as pool:
        for key, raw, count, nh, ne in pool.map(process, jobs, chunksize=64):
            if not txn.put(key.encode(), raw, overwrite=False):
                raise ValueError(f"Duplicate cache ID {key}")
            n += 1
            h += nh
            sizes[key] = count
            edges[key] = dict(edges=ne)
            if n % 2000 == 0:
                txn.commit()
                txn = env.begin(write=True)
            if n % 10000 == 0:
                print(json.dumps(dict(records=n, seconds=time.perf_counter() - started)), flush=True)
    txn.commit()
    env.sync()
    env.close()
    assert source == source_identity(args.data)
    (args.out / "atom_counts.json").write_text(json.dumps(sizes))
    (args.out / "graph_costs.json").write_text(
        json.dumps(dict(split_sha256=source["split_sha256"], rows=edges))
    )
    report = dict(
        complete=True,
        source=source,
        records=n,
        explicit_H=h,
        splits={s: len(ds[s]) for s in ds},
        seconds=time.perf_counter() - started,
        compressed_bytes=(args.out / "data.lmdb").stat().st_size,
        all_records_roundtrip_exact=True,
    )
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
