#!/usr/bin/env python3
"""Generate every atom, including H, from supplied full TMC-BE and Gaussian noise."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from baseline.GeoDiff.model.data import prepare_chemistry, collate_conditions
from baseline.GeoDiff.model.network import GeoDiffTMC, GeoDiffConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument(
        "--untrained-smoke",
        action="store_true",
        help="Explicitly permit random weights; no chemical validity claim",
    )
    p.add_argument(
        "--tmc-be", type=Path, required=True, help="JSON with E, B, Q, electron_count_mask (no XYZ needed)"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=None, help="Default: complete 5000-step schedule")
    p.add_argument("--seed", type=int, default=20261115)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--clip-local", type=float, default=None)
    args = p.parse_args()
    if args.samples < 1:
        p.error("--samples must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    if args.checkpoint:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if ck["architecture_version"] != GeoDiffTMC.architecture_version:
            raise ValueError("Wrong checkpoint architecture")
        config = GeoDiffConfig(**ck["model_config"])
        model = GeoDiffTMC(config)
        model.load_state_dict(ck["model"], strict=True)
    else:
        config = GeoDiffConfig()
        model = GeoDiffTMC(config)
    model = model.to(args.device).eval()
    be = json.loads(args.tmc_be.read_text())
    row = prepare_chemistry(be, identifier=args.tmc_be.stem, edge_order=config.edge_order)
    condition = collate_conditions([row]).to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(args.samples):
        result = model.sample(condition, seed=args.seed + i, steps=args.steps, clip_local=args.clip_local)
        xyz = result["coordinates"].cpu().tolist()
        name = f"{'UNTRAINED_' if args.untrained_smoke else ''}sample_{i:03}.xyz"
        title = "UNTRAINED SMOKE ONLY" if args.untrained_smoke else "TMC-BE-conditioned GeoDiff, explicit H"
        lines = [str(len(xyz)), title]
        lines += [f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(row["symbols"], xyz)]
        (args.out / name).write_text("\n".join(lines) + "\n")
        records.append(
            dict(
                file=name,
                seed=args.seed + i,
                steps=len(result["timesteps"]),
                respaced=result["respaced"],
                atoms=len(xyz),
                hydrogen_atoms=row["symbols"].count("H"),
            )
        )
    report = dict(
        architecture_version=model.architecture_version,
        model_config=asdict(config),
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        untrained=args.untrained_smoke,
        target_xyz_used=False,
        chemical_input=str(args.tmc_be.resolve()),
        samples=records,
    )
    (args.out / "generation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
