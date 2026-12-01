"""Assign component TMC-BE matrices to a completed EditTMC prediction."""

import argparse
import json
from pathlib import Path
import numpy as np
from AlphaTMC.model.runtime.constants import TM_SET
from EditTMC.model.runtime.conservative_graph_data import endpoint_state
from EditTMC.model.runtime.conservative_edits import ElectronicState
from EditTMC.model.runtime.causal_edit_graph import initial_draft
from EditTMC.model.connectivity_rl_state import ConnectionAction
from EditTMC.model.runtime.connectivity_graph_ilp import (
    solve_binary_graph,
    terminal_pi_constraints,
    terminal_coordination_constraints,
    terminal_aromatic_constraints,
    remap_aromatic_constraints,
    remap_coordination_constraints,
)


def assign(source, actions, directory):
    draft = initial_draft(source)
    for a in actions:
        draft.apply(ConnectionAction(a["verb"], a["kind"], tuple(a["atoms"])))
    if not draft.done:
        raise ValueError("Incomplete trajectory")
    target = draft.adjacency()
    parts = draft.components()
    metals = [i for i, z in enumerate(source.symbols) if z in TM_SET]
    if len(metals) != 1 or len(parts) > 2:
        return dict(status="invalid_component_count")
    parts.sort(key=lambda c: metals[0] not in c)
    pi_pins = terminal_pi_constraints(draft)
    unit_pins = terminal_coordination_constraints(draft)
    aromatic_pins = terminal_aromatic_constraints(draft)
    retained = [tuple(pin["atoms"]) for pin in aromatic_pins]
    report = {}
    offsets = [0] if len(parts) == 1 else [0] + [v for k in range(1, 2 + 1) for v in (-k, k)]
    report["charge_trials"] = []
    selected = None
    for offset in offsets:
        charges = [source.charge + offset, -offset] if len(parts) == 2 else [source.charge]
        solutions = []
        trial = dict(charges=charges, results=[])
        for k, (indices, charge) in enumerate(zip(parts, charges)):
            lookup = {old: new for new, old in enumerate(indices)}
            rings = [tuple(lookup[i] for i in r) for r in retained if all(i in lookup for i in r)]
            local_pins = []
            for pin in pi_pins:
                participants = [*pin["donors"], pin["metal"]]
                if not any(i in lookup for i in participants):
                    continue
                if not all(i in lookup for i in participants):
                    raise ValueError("A pinned pi unit crosses disconnected components")
                local_pins.append(
                    dict(pin, donors=[lookup[i] for i in pin["donors"]], metal=lookup[pin["metal"]])
                )
            local_units = remap_coordination_constraints(unit_pins, lookup)
            local_aromatic = remap_aromatic_constraints(aromatic_pins, lookup)
            pin_options = {}
            if local_pins:
                pin_options["pi_constraints"] = local_pins
            if local_units:
                pin_options["coordination_constraints"] = local_units
            if local_aromatic:
                pin_options["aromatic_constraints"] = local_aromatic
            be, result = solve_binary_graph(
                [source.symbols[i] for i in indices],
                [(source.atom_order or tuple(range(1, source.n_atoms + 1)))[i] for i in indices],
                target[np.ix_(indices, indices)],
                charge,
                rings,
                directory / f"charge_{offset:+d}" / f"component_{k}",
                **pin_options,
            )
            trial["results"].append(result)
            solutions.append(be)
            # Preserve a solved component even if a later component crashes.

            if be is None:
                trial["skipped_components"] = list(range(k + 1, len(parts)))
                trial["skip_reason"] = "earlier_component_infeasible"
                break
        report["charge_trials"].append(trial)
        if len(solutions) == len(parts) and all(be is not None for be in solutions):
            selected = solutions
            break
    if selected is None:
        return dict(status="no_feasible_charge_assignment", **report)
    if sum(ElectronicState.from_tmc_be(be).electron_total() for be in selected) != source.electron_total():
        raise ValueError("Combined fragment electrons not conserved")
    if sum(be["Q"] for be in selected) != source.charge:
        raise ValueError("Charge not conserved")
    report["selected_charges"] = [be["Q"] for be in selected]

    return dict(status="assigned", components=selected, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.input.read_text())
    source = endpoint_state(record.get("reactant", record))[0]
    candidates = json.loads(args.predictions.read_text())
    if isinstance(candidates, dict):
        candidates = candidates["candidates"]
    candidate = next(c for c in candidates if c["rank"] == args.rank)
    if candidate["error"] is not None:
        raise ValueError("The selected rank did not finish a legal edit trajectory")
    args.out.mkdir(parents=True, exist_ok=False)
    result = assign(source, candidate["actions"], args.out)
    (args.out / "assignment.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"])
    return 0 if result["status"] == "assigned" else 1


if __name__ == "__main__":
    raise SystemExit(main())
