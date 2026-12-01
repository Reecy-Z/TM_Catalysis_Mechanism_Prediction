"""Prepare G2S from EditTMC's reaction-pair LMDB and its exact saved split."""

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import pickle
import shutil
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

import lmdb
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from baseline.G2S.model.g2s_author_data import SPECIAL, serialize, deserialize, graph_features
from EditTMC.model.runtime.conservative_graph_data import endpoint_state


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(item):
    ident, split, compressed = item
    try:
        pair = json.loads(zlib.decompress(compressed))
        tokens = {}
        for side in ("reactant", "product"):
            state, _ = endpoint_state(pair[side])
            tokens[side], order = serialize(state)
            recovered = deserialize(tokens[side])
            if (
                tuple(state.symbols[i] for i in order) != recovered.symbols
                or state.charge != recovered.charge
                or not np.array_equal(state.diagonal[order], recovered.diagonal)
                or any(
                    not np.array_equal(getattr(state, attr)[np.ix_(order, order)], getattr(recovered, attr))
                    for attr in ("covalent", "directional")
                )
            ):
                raise ValueError(f"{side} TMC-BE round trip failed")
            if side == "reactant":
                graph = graph_features(state)
        return dict(
            id=ident, split=split, graph=graph, source_tokens=tokens["reactant"], tokens=tokens["product"]
        )
    except Exception as exc:
        raise ValueError(f"{ident}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--real-split",
        type=Path,
        required=True,
        help="Use real pairs from this existing split table in the source LMDB",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    source = args.source.resolve()
    split_path = args.real_split or source / "splits.csv"
    with split_path.open() as f:
        entries = list(csv.DictReader(f))
    if args.real_split:
        entries = [entry for entry in entries if entry["source"] == "real"]
    splits = {entry["id"]: entry["split"] for entry in entries}
    counts = Counter(splits.values())
    valid_counts = (
        set(counts) == {"train", "val", "test"}
        if args.real_split
        else counts == {"train": 14183, "val": 1772, "test": 1772}
    )
    if len(entries) != len(splits) or not valid_counts:
        raise ValueError(f"Unexpected EditTMC split: {counts}")
    rows = []
    with (
        mp.Pool(args.workers) as pool,
        lmdb.open(str(source / "pairs.lmdb"), subdir=False, readonly=True, lock=False, max_dbs=8) as env,
    ):
        with env.begin(db=env.open_db(b"pairs")) as txn:
            ids = [k.decode() for k in txn.cursor().iternext(values=False)]
            if args.real_split:
                ids = [i for i in ids if i in splits]
            if set(ids) != splits.keys():
                raise ValueError("LMDB and split IDs differ")
            items = ((i, splits[i], txn.get(i.encode())) for i in ids)
            for row in pool.imap(encode, items, chunksize=12):
                rows.append(row)
                if len(rows) % 2000 == 0:
                    print(f"{len(rows)}/{len(ids)} validated", flush=True)

    tokens = {
        t for row in rows if row["split"] == "train" for key in ("source_tokens", "tokens") for t in row[key]
    }
    vocab = {t: i for i, t in enumerate(SPECIAL + sorted(tokens))}
    unknown_pairs = Counter()
    unknown_tokens = Counter()
    for row in rows:
        missing = set(row["tokens"]) - vocab.keys()
        if missing:
            unknown_pairs[row["split"]] += 1
            unknown_tokens.update(missing)
        row["target"] = [vocab.get(t, vocab["_UNK"]) for t in row["tokens"]]
    manifest = dict(
        source=str(source),
        source_format="real_split_lmdb" if args.real_split else "edittmc_lmdb",
        source_sha256=digest(source / "pairs.lmdb"),
        splits_sha256=digest(split_path),
        split_file=str(split_path.resolve()),
        pairs=len(rows),
        retained=len(rows),
        roundtrip_endpoints=2 * len(rows),
        failures=[],
        splits=dict(counts),
        vocabulary="train R and P tokens only",
        vocab_size=len(vocab),
        unknown_target_pairs=dict(unknown_pairs),
        unknown_tokens=dict(unknown_tokens),
        max_target_length=max(len(r["tokens"]) for r in rows),
        node_dim=rows[0]["graph"]["fnode"].shape[1],
        edge_dim=rows[0]["graph"]["fe"].shape[1],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        cache = Path(tmp) / "cache"
        cache.mkdir()
        with gzip.open(cache / "rows.pkl.gz", "wb", compresslevel=1) as f:
            pickle.dump(rows, f, protocol=5)
        if args.real_split:
            with (cache / "splits.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=list(entries[0]))
                writer.writeheader()
                writer.writerows(entries)
            manifest["prepared_split_sha256"] = digest(cache / "splits.csv")
        else:
            shutil.copyfile(split_path, cache / "splits.csv")
        for name, value in [("manifest", manifest), ("vocab", vocab)]:
            (cache / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
        cache.rename(args.out)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
