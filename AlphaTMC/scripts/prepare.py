"""Build a portable full-H geometry LMDB from one complex per JSON line."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import lmdb
import numpy as np
from AlphaTMC.model.runtime.fixed_coordination_data import prepare_complete_condition
from AlphaTMC.model.runtime.chemistry_mask import mask_be


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Select a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        directory = Path(tmp) / "dataset"
        (directory / "xyz").mkdir(parents=True)
        sizes, counts = {}, Counter()
        with (
            lmdb.open(str(directory / "data.lmdb"), subdir=False, map_size=32 * (1 << 30)) as env,
            args.records.open() as stream,
            (directory / "splits.csv").open("w", newline="") as split,
        ):
            writer = csv.writer(split)
            writer.writerow(["id", "split"])
            for line in stream:
                row = json.loads(line)
                ident, group, be = row["id"], row["split"], row["tmc_be"]
                if ident in sizes or group not in ("train", "val", "test"):
                    raise ValueError(f"Duplicate ID or unknown split: {ident}")
                prepare_complete_condition(be, identifier=ident)
                xyz = np.asarray(row["coordinates_angstrom"], dtype=float)
                if xyz.shape != (len(be["E"]), 3) or not np.isfinite(xyz).all():
                    raise ValueError(f"Invalid coordinates for {ident}")
                path = Path("xyz") / f"{len(sizes):07d}.xyz"
                with (directory / path).open("w") as f:
                    print(len(xyz), ident, sep="\n", file=f)
                    for symbol, (x, y, z) in zip(be["E"], xyz, strict=True):
                        print(f"{symbol} {x:.12f} {y:.12f} {z:.12f}", file=f)
                masked, _ = mask_be(be, full_hydrogens=True)
                record = dict(
                    id=ident, split=group, xyz_path=str(path), tmc_be=masked, targets={"tmc_be": be}
                )
                with env.begin(write=True) as tx:
                    tx.put(ident.encode(), pickle.dumps(record, protocol=5))
                sizes[ident] = len(xyz)
                counts[group] += 1
                writer.writerow([ident, group])
        if counts["train"] == 0:
            raise ValueError("No training structures")
        (directory / "atom_counts.json").write_text(json.dumps(sizes))
        (directory / "exclude_ids.txt").write_bytes(b"")
        (directory / "summary.json").write_text(
            json.dumps(
                dict(
                    splits=counts,
                    exclude_sha256=hashlib.sha256(b"").hexdigest(),
                    hydrogen_policy="explicit H",
                ),
                indent=2,
            )
        )
        directory.rename(args.out)
    print(dict(counts))


if __name__ == "__main__":
    main()
