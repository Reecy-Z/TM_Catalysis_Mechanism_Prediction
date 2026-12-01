"""Export the coordinates visited by AlphaTMC for neutral, singlet ferrocene."""

import argparse
import json
from pathlib import Path

import torch

from AlphaTMC.model.runtime.fixed_coordination_flow import sample_fixed_coordinates
from AlphaTMC.scripts.infer import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.set_num_threads(2)
    be = json.loads(Path(__file__).with_name("tmc_be.json").read_text())
    model = load_model(args.checkpoint, args.device, task="all_atom_3d")
    condition = model.prepare_input(be)
    symbols = be["E"]
    args.out.mkdir(parents=True, exist_ok=True)

    def atom_lines(coords):
        return "".join(
            f"{symbol:<2} {x: .9f} {y: .9f} {z: .9f}\n"
            for symbol, (x, y, z) in zip(symbols, coords[0].tolist(), strict=True)
        )

    def gaussian_block(step, atoms):
        title = f"Ferrocene | AlphaTMC step {step}/{args.steps} | seed {args.seed}"
        return f"#p PBE1PBE/Def2SVP SP NoSymm\n\n{title}\n\n0 1\n{atoms}\n"

    with (
        (args.out / "trajectory.xyz").open("w") as xyz,
        (args.out / "trajectory.gjf").open("w") as gjf,
    ):
        def record(step, coords):
            atoms = atom_lines(coords)
            xyz.write(f"{len(symbols)}\nAlphaTMC ferrocene | step {step}/{args.steps} | seed {args.seed} | angstrom\n")
            xyz.write(atoms)
            if step:
                gjf.write("--Link1--\n")
            gjf.write(gaussian_block(step, atoms))

        final = sample_fixed_coordinates(
            model, condition["inputs"], condition["ring_metadata"],
            steps=args.steps, seed=args.seed, on_frame=record,
        )

    (args.out / "ferrocene.gjf").write_text(gaussian_block(args.steps, atom_lines(final)))


if __name__ == "__main__":
    main()
