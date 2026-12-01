"""Generate all-atom coordinates from complete TMC-BE, or use --alphatmc2 with masked TMC-BE."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from AlphaTMC.model import AlphaTMC, AlphaTMC1
from AlphaTMC.model.runtime.chemistry_mask import mask_be
from AlphaTMC.model.runtime.coordination_discrete_data import prepare_record
from AlphaTMC.model.runtime.coordination_discrete_flow import instantiate
from AlphaTMC.model.runtime.coordination_joint_data import collate_joint, model_inputs, to_device
from AlphaTMC.model.runtime.coordination_joint_flow import sample_joint
from AlphaTMC.model.runtime.fixed_coordination_flow import sample_fixed_coordinates


def load_model(checkpoint, device="cpu", *, task="coordination_3d"):
    expected = {"coordination_3d": "coordination", "all_atom_3d": None}[task]
    # Fixed-coordinate inference also accepts historical joint checkpoints.
    return AlphaTMC.from_checkpoint(checkpoint, device=device, task=expected).eval()


def input_batch(model, masked_be, identifier="input"):
    # Only chemistry is accepted; reference coordinates and target annotations
    # are never needed. Zero coordinates are a collation placeholder only.
    row = prepare_record({"id": identifier, "tmc_be": masked_be}, model.vocabulary)
    row["target_coordinates"] = torch.zeros(len(row["elements"]), 3)
    return to_device(collate_joint([row], vocabulary=model.vocabulary), next(model.parameters()).device)


def cli(predict=None, description=__doc__, *, task=None):
    parser = argparse.ArgumentParser(description=description)
    if task is None:
        parser.add_argument(
            "--alphatmc2",
            action="store_true",
            help="Use masked TMC-BE to predict coordination and coordinates",
        )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Trained checkpoint for the selected model."
    )
    parser.add_argument("--input", type=Path, required=True, help="TMC-BE JSON object")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true", help="CUDA only; default FP32")
    args = parser.parse_args()
    if task is None:
        task = "coordination_3d" if args.alphatmc2 else "all_atom_3d"
        predict = predict_coordination if args.alphatmc2 else predict_complete
    checkpoint = args.checkpoint
    torch.set_num_threads(2)
    model = load_model(checkpoint, args.device, task=task)
    be = json.loads(args.input.read_text())
    result = predict(model, be, steps=args.steps, seed=args.seed, bf16=args.bf16)
    payload = {
        "elements": be["E"],
        "coordinates": result["coordinates"][0].cpu().tolist(),
        "tmc_be": result["tmc_be"][0].cpu().tolist(),
        "states": result["states"][0].cpu().tolist(),
        "evaluations": result["evaluations"],
        "jumps": result["jumps"],
        "seed": args.seed,
        "checkpoint": str(checkpoint),
        "steps": args.steps,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "atoms": len(be["E"]), "jumps": result["jumps"]}))


@torch.no_grad()
def predict_complete(model, complete_be, *, steps=50, seed=20261005, bf16=False):
    if isinstance(model, AlphaTMC1):
        condition = model.prepare_input(complete_be)
        inputs = condition["inputs"]
        coordinates = sample_fixed_coordinates(
            model, inputs, condition["ring_metadata"], steps=steps, seed=seed, bf16=bf16
        )
        return dict(
            coordinates=coordinates,
            states=condition["states"],
            tmc_be=inputs["complete_be"],
            evaluations=steps,
            jumps=0,
            trajectory=None,
            joint_trace=None,
        )

    masked, _ = mask_be(complete_be, full_hydrogens=True)
    batch = input_batch(model, masked)
    q = model.vocabulary.encode_target(complete_be)[None].to(batch["elements"].device)
    reconstructed = instantiate(
        batch["masked_be"], q, batch["metal_index"], batch["candidate_mask"], model.vocabulary
    )
    expected = torch.as_tensor(complete_be["B"], device=reconstructed.device)
    if not torch.equal(reconstructed[0], expected):
        raise ValueError("Complete TMC-BE cannot be reconstructed by the checkpoint vocabulary")
    return sample_joint(
        model,
        model_inputs(batch),
        batch["ring_metadata"],
        steps=steps,
        seed=seed,
        bf16=bf16,
        initial_states=q,
    )


@torch.no_grad()
def predict_coordination(model, masked_be, *, steps=50, seed=20261005, bf16=False):
    batch = input_batch(model, masked_be)
    return sample_joint(model, model_inputs(batch), batch["ring_metadata"], steps=steps, seed=seed, bf16=bf16)


if __name__ == "__main__":
    cli()
