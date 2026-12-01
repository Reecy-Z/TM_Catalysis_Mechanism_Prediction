"""Generate an R geometry with AlphaTMC, then rank product graphs with EditTMC."""

import argparse
import json
from pathlib import Path
import torch
from AlphaTMC.scripts.infer import load_model as load_geometry, predict_complete
from EditTMC.scripts.infer import load_model as load_edit, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--be", type=Path, default=Path(__file__).with_name("reactant_be.json"))
    parser.add_argument("--alpha", type=Path, required=True)
    parser.add_argument("--edit", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    be = json.loads(args.be.read_text())
    alpha = load_geometry(args.alpha, args.device, task="all_atom_3d")
    xyz = predict_complete(alpha, be, steps=50, seed=args.seed)["coordinates"][0].cpu().tolist()
    endpoint = dict(symbols=be["E"], total_charge=be["Q"], tmc_be=be, coordinates_angstrom=xyz)
    products = predict(load_edit(args.edit, args.device), endpoint, args.device)
    print(json.dumps(dict(symbols=be["E"], coordinates_angstrom=xyz, candidates=products), indent=2))


if __name__ == "__main__":
    main()
