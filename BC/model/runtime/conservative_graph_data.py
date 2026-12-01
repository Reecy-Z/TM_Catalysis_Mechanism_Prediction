import numpy as np
from .conservative_edits import ElectronicState


def endpoint_state(endpoint):
    """Normalize serialization; repair ONLY provably native, unmapped matrices.

    Most endpoints already have mapped matrices and must not be permuted again.
    A mismatched explicit E is repairable only when the saved bijection maps E
    exactly to endpoint.symbols AND both matrix/mask match source_tmc_be bytes
    numerically. This is recorded in the derived cache audit, never in source.
    """
    be = endpoint["tmc_be"]
    symbols = tuple(endpoint["symbols"])
    b, mask = np.asarray(be["B"]), np.asarray(be["electron_count_mask"])
    changes = []
    if mask.dtype == np.bool_:
        mask = mask.astype(np.int64)
        changes.append("boolean_mask_to_integer_without_value_change")
    if "E" in be and tuple(be["E"]) != symbols:
        permutation = np.asarray(endpoint.get("source_permutation_0based", []))
        native = endpoint.get("source_tmc_be", {})
        if (
            permutation.shape != (len(symbols),)
            or not np.issubdtype(permutation.dtype, np.integer)
            or sorted(permutation.tolist()) != list(range(len(symbols)))
            or tuple(be["E"][i] for i in permutation) != symbols
            or not np.array_equal(b, np.asarray(native.get("B")))
            or not np.array_equal(mask, np.asarray(native.get("electron_count_mask")))
        ):
            raise ValueError("Conflicting atom order without proof of an unapplied native permutation")
        b, mask = b[np.ix_(permutation, permutation)], mask[np.ix_(permutation, permutation)]
        changes.append("apply_proven_native_matrix_permutation_to_endpoint_order")
    safe = dict(B=b, electron_count_mask=mask, E=list(symbols), Q=endpoint["total_charge"])
    if "Q" in be and be["Q"] != endpoint["total_charge"]:
        raise ValueError("Endpoint and matrix charges disagree")
    if "atom_order" in be:
        order = be["atom_order"]
        if isinstance(order, str):
            if order != "common_reactant_order_0based" or tuple(be.get("E", [])) != symbols:
                raise ValueError("Unknown atom_order descriptor")
            order = list(range(len(symbols)))
            changes.append("documented_common_order_descriptor_to_identity")
        safe["atom_order"] = order
    return ElectronicState.from_tmc_be(safe), changes
