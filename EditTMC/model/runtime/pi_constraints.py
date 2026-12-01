from .donation_units import DonationUnit


class PiConstraintError(ValueError):
    pass


def terminal_pi_constraints(draft):
    """Snapshot surviving local pi units, including cyclic/aromatic eta2.

    Nonaromatic local pi internal orders are solved by ILP in {2,3}.
    Aromatic eta2 retains its existing double-bond constraint. Connectivity
    and the two directed one-electron donations remain mandatory.
    """
    if not draft.done:
        raise ValueError("Pi constraints are terminal-only")
    constraints = []
    for index in sorted(draft.bound_sites):
        site = draft.sites[index]
        if site.kind != "pi":
            continue
        i, j = site.atoms
        m = site.metal
        if draft.units[DonationUnit("pi", (i, j), m)] != 1:
            raise PiConstraintError("A pinned pi unit must donate exactly one electron pair")
        aromatic = any(i in atoms and j in atoms for atoms in draft.aromatic_systems)
        pin = dict(donors=[i, j], metal=m, donation_per_atom=1)
        if aromatic:
            pin["bond_order"] = 2
        else:
            pin["allowed_bond_orders"] = [2, 3]
        constraints.append(pin)
    return constraints


def _pi_orders(pin):
    # Fixed-order constraints remain supported for aromatic eta2 and diagnostics.
    if "bond_order" in pin:
        return (int(pin["bond_order"]),)
    return tuple(pin.get("allowed_bond_orders", ()))


def _check_pi_export(state, constraints):
    for pin in constraints:
        i, j = pin["donors"]
        m = pin["metal"]
        if state.covalent[i, j] not in _pi_orders(pin) or any(
            state.covalent[a, m] != 0 or state.directional[a, m] != 1 or state.directional[m, a] != 0
            for a in (i, j)
        ):
            raise PiConstraintError("Postprocessing/export violated a pinned pi bond or 1+1 donation")
