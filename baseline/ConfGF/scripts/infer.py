#!/usr/bin/env python3
"""Generate explicit-H coordinates from complete TMC-BE JSON and a checkpoint."""

import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from baseline.ConfGF.model.data import prepare_chemistry, collate_conditions
from baseline.ConfGF.model.calibrated import model_from_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--be", type=Path, required=True, help="JSON with E, B, electron_count_mask, Q")
    p.add_argument("--checkpoint", type=Path, required=True, help="Trusted local checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--steps-per-level", type=int, default=None)
    args = p.parse_args()
    # Training checkpoints also contain NumPy/Python RNG state for exact resume.
    # --checkpoint is explicitly documented as a trusted local file.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = model_from_checkpoint(checkpoint).to(args.device)
    row = prepare_chemistry(json.loads(args.be.read_text()), identifier=args.be.stem)
    condition = collate_conditions([row]).to(args.device)
    pos = net.sample(condition, seed=args.seed, steps_per_level=args.steps_per_level).cpu().tolist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(len(pos)), "TMC-BE-conditioned ConfGF; all H explicit"]
    lines += [f"{symbol} {x:.8f} {y:.8f} {z:.8f}" for symbol, (x, y, z) in zip(row["symbols"], pos)]
    args.output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
