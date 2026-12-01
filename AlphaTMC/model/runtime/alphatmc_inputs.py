"""Target-free public AlphaTMC input interfaces (no XYZ needed)."""

import torch
from .coordination_discrete_data import prepare_record, model_inputs
from .coordination_joint_data import collate_joint, to_device
from .coordination_discrete_flow import CoordinationVocabulary
from .fixed_coordination_data import prepare_complete_condition, collate_fixed_coordinates


def prepare_input(tmc_be, *, task="complete_tmc_be", vocabulary=None, identifier="input", device="cpu"):
    vocabulary = vocabulary or CoordinationVocabulary()
    if task == "complete_tmc_be":
        row = prepare_complete_condition(tmc_be, identifier=identifier, vocabulary=vocabulary)
        collator = collate_fixed_coordinates
    elif task == "coordination":
        # This task accepts the existing fully coordination-masked format;
        # fail rather than silently discard supplied metal-ligand relations.
        row = prepare_record({"id": identifier, "tmc_be": tmc_be}, vocabulary)
        collator = collate_joint
    else:
        raise ValueError(f"Unknown AlphaTMC task {task!r}")
    # Shape-only placeholder for the established collator, never returned as a
    # coordinate target. No reference XYZ or hidden ground truth is needed.
    row["target_coordinates"] = torch.zeros(len(row["elements"]), 3)
    batch = to_device(collator([row], vocabulary=vocabulary), torch.device(device))
    states = (
        batch["known_states"]
        if task == "complete_tmc_be"
        else torch.full_like(batch["elements"], vocabulary.mask_id)
    )
    return dict(
        inputs=alphatmc_model_inputs(batch), states=states, ring_metadata=batch["ring_metadata"], task=task
    )


def alphatmc_model_inputs(batch):
    """Whitelist: complete BE for v1, original masked input for v2."""
    inputs = model_inputs(batch)
    if "complete_be" in batch:
        inputs.pop("masked_be")
        inputs["complete_be"] = batch["complete_be"]
    return inputs
