"""Assign the predicted product graph with TMC-LewisGen and sample its AlphaTMC geometry."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from AlphaTMC.scripts.infer import load_model, predict_complete
from EditTMC.model.runtime.conservative_graph_data import endpoint_state
from EditTMC.scripts.assign_product import assign


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, default=HERE / "prediction.json")
    parser.add_argument("--alpha", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261005)
    args = parser.parse_args()
    reactant = json.loads((HERE / "reactant_be.json").read_text())
    pred = json.loads(args.prediction.read_text())
    top = pred["candidates"][0]
    if pred["symbols"] != reactant["E"] or top["error"] or top["rank"] != 1:
        raise ValueError("Expected a completed greedy prediction on the example atom order")
    state, _ = endpoint_state(dict(symbols=reactant["E"], total_charge=reactant["Q"], tmc_be=reactant))
    with tempfile.TemporaryDirectory() as work:
        result = assign(state, top["actions"], Path(work))
    if result["status"] != "assigned" or len(result["components"]) != 1:
        raise ValueError(f"Expected an assigned, single-component product: {result['status']}")
    be = result["components"][0]
    b = np.array(be["B"])
    edges = np.argwhere(np.triu((b != 0) | (b.T != 0), 1)).tolist()
    if be["atom_order"] != reactant["atom_order"] or be["E"] != pred["symbols"] or edges != top["edges"]:
        raise ValueError("Product assignment differs from the predicted atom order or connectivity")
    torch.set_num_threads(2)
    model = load_model(args.alpha, "cpu", task="all_atom_3d")
    xyz = predict_complete(model, be, steps=50, seed=args.seed)["coordinates"][0].cpu().tolist()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "assigned_product.json").write_text(json.dumps(be, indent=2) + "\n")
    with (args.out / "product.xyz").open("w") as f:
        f.write(f"{len(xyz)}\nRh acetyl | AlphaTMC | charge -1 | seed {args.seed} | 50 steps | angstrom\n")
        for symbol, (x, y, z) in zip(be["E"], xyz, strict=True):
            f.write(f"{symbol:2} {x: .9f} {y: .9f} {z: .9f}\n")


if __name__ == "__main__":
    main()
