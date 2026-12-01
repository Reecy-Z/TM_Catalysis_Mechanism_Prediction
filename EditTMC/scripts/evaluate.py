"""Measure equivalent-connectivity Top-1 through Top-5 on a fixed partition."""

import argparse
import csv
import json
from pathlib import Path
import zlib
import lmdb
import numpy as np
import torch
from EditTMC.scripts.infer import load_model, predict
from EditTMC.model.runtime.conservative_graph_data import endpoint_state
from EditTMC.model.runtime.connectivity_exact_graph import binary_connectivity_equivalent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("db", "split", "checkpoint", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--partition", choices=["val", "test"], default="test")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(2)
    model = load_model(args.checkpoint, args.device)
    with args.split.open() as stream:
        ids = sorted(r["id"] for r in csv.DictReader(stream) if r["split"] == args.partition)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty partition or duplicate IDs")
    hits = np.zeros(5, dtype=int)
    with lmdb.open(str(args.db), subdir=False, readonly=True, lock=False, max_dbs=16) as env:
        with env.begin(db=env.open_db(b"pairs")) as tx, args.out.open("x") as out:
            for ident in ids:
                raw = tx.get(ident.encode())
                if raw is None:
                    raise KeyError(ident)
                record = json.loads(zlib.decompress(raw))
                candidates = predict(model, record["reactant"], args.device)
                target = endpoint_state(record["product"])[0]
                if tuple(record["reactant"]["symbols"]) != target.symbols:
                    raise ValueError(f"Atom order differs for {ident}")
                expected = (target.directional + target.directional.T + target.covalent) > 0
                rank = None
                for candidate in candidates:
                    if candidate["edges"] is None:
                        continue
                    graph = np.zeros_like(expected)
                    for i, j in candidate["edges"]:
                        graph[i, j] = graph[j, i] = True
                    if binary_connectivity_equivalent(target.symbols, expected, graph):
                        rank = candidate["rank"]
                        hits[rank - 1 :] += 1
                        break
                out.write(json.dumps(dict(id=ident, first_hit=rank, candidates=candidates)) + "\n")
    print(
        json.dumps(dict(pairs=len(ids), hits=hits.tolist(), top_k_percent=(100 * hits / len(ids)).tolist()))
    )


if __name__ == "__main__":
    main()
