"""Terminal binary-graph ILP and inherited aromatic preferences, without XYZ.

Surviving local pi and sigma-XH units retain hard electronic constraints.
Aromatic systems retain connectivity and an ILP aromatic label, not source
bond orders or donor/X assignments, including detached nonmetal components.
Geometry-dependent/unrepresented cases fail explicitly.
"""

from pathlib import Path
import json
import time

import networkx as nx
import numpy as np

from .conservative_edits import ElectronicState
from .tmc_be_ilp_feasibility import DEFAULT_ENGINE, _graph_engine, _ENGINE_LOCK, _solve_pinned, _cbc_records
from AlphaTMC.model.runtime.constants import TM_SET
from .donation_units import DonationUnit
from .connectivity_feature_cache import cached_source

AROMATIC_ORDER_RULE = "aromatic_connectivity_labels_ilp_electronics_v2"


class PiConstraintError(ValueError):
    pass


class CoordinationConstraintError(ValueError):
    pass


class AromaticConstraintError(ValueError):
    pass


def terminal_aromatic_constraints(draft):
    """All source-recognized aromatic systems, independent of bound-site state."""
    if not draft.done:
        raise ValueError("Aromatic constraints are terminal-only")
    result = []
    adjacency = draft.adjacency()
    for atoms in draft.aromatic_systems:
        edges = [
            [i, j] for i in sorted(atoms) for j in sorted(atoms) if i < j and draft.source.covalent[i, j] > 0
        ]
        if any(not adjacency[i, j] for i, j in edges):
            raise AromaticConstraintError("A protected aromatic edge was removed")
        result.append(dict(atoms=list(atoms), internal_edges=edges, aromatic=True))
    return result


def remap_aromatic_constraints(constraints, lookup):
    result = []
    for pin in constraints:
        if not any(a in lookup for a in pin["atoms"]):
            continue
        if not all(a in lookup for a in pin["atoms"]):
            raise AromaticConstraintError("Protected aromatic system crosses components")
        result.append(
            dict(
                atoms=[lookup[a] for a in pin["atoms"]],
                internal_edges=[[lookup[i], lookup[j]] for i, j in pin["internal_edges"]],
                aromatic=True,
            )
        )
    return result


def _validate_aromatic_graph(constraints, graph):
    """Labels refer to complete fixed skeletons, never fixed Kekule orders."""
    n = len(graph)
    for pin in constraints:
        atoms = pin["atoms"]
        edges = pin["internal_edges"]
        if (
            pin.get("aromatic") is not True
            or len(atoms) < 3
            or len(set(atoms)) != len(atoms)
            or any(i < 0 or i >= n for i in atoms)
        ):
            raise AromaticConstraintError("Invalid aromatic label")
        expected = {tuple(sorted(e)) for e in edges}
        actual = {(i, j) for i in atoms for j in atoms if i < j and graph[i, j]}
        if expected != actual:
            raise AromaticConstraintError("Aromatic internal connectivity changed")


def _check_aromatic_export(state, constraints):
    _validate_aromatic_graph(constraints, state.covalent > 0)


def terminal_coordination_constraints(draft):
    """Snapshot bound ring/sigma units and explicit removals of local pi units."""
    if not draft.done:
        raise ValueError("Coordination constraints are terminal-only")
    result = []
    for index in sorted(draft.bound_sites):
        s = draft.sites[index]
        if s.kind == "pi":
            continue
        if s.kind == "sigma_XH":
            if draft.units[DonationUnit("sigma_XH", s.atoms, s.metal)] != 1:
                raise CoordinationConstraintError("A sigma-XH unit must donate one pair")
            result.append(dict(kind=s.kind, atoms=list(s.atoms), metal=s.metal, bond_order=1))
        elif s.kind == "ring_pi":
            result.append(
                dict(
                    kind=s.kind,
                    atoms=list(s.atoms),
                    metal=s.metal,
                    internal_edges=[list(e) for e in s.internal_edges],
                    aromatic=True,
                )
            )
        else:
            raise CoordinationConstraintError("Unsupported bound site type")
    removed = set()
    for action in draft.history:
        if action["kind"] != "pi":
            continue
        i, j, metal = action["atoms"]
        site = (metal, *sorted((i, j)))
        if action["verb"] == "REMOVE":
            removed.add(site)
        elif action["verb"] == "ADD":
            removed.discard(site)
    if removed:
        graph = draft.adjacency()
        # If an edge is absent, this exact pi unit cannot be inferred anyway.
        for metal, i, j in sorted(removed):
            if graph[metal, i] and graph[metal, j] and graph[i, j]:
                result.append(dict(kind="removed_pi", atoms=[i, j], metal=metal))
    return result


def remap_coordination_constraints(constraints, lookup):
    result = []
    for pin in constraints:
        participants = [*pin["atoms"], pin["metal"]]
        if not any(a in lookup for a in participants):
            continue
        if not all(a in lookup for a in participants):
            raise CoordinationConstraintError("Bound coordination unit crosses components")
        local = dict(pin, metal=lookup[pin["metal"]])
        for key in ("atoms", "pi_atoms", "x_atoms", "lp_atoms"):
            if key in pin:
                local[key] = [lookup[a] for a in pin[key]]
        if "internal_edges" in pin:
            local["internal_edges"] = [[lookup[i], lookup[j]] for i, j in pin["internal_edges"]]
        result.append(local)
    return result


def _pin_coordination_units(prob, ctx, constraints, graph, symbols, engine):
    sigma_exemptions = []
    for k, pin in enumerate(constraints):
        atoms = pin["atoms"]
        m = pin["metal"]
        kind = pin["kind"]
        prefix = f"pin_{kind}_{k}"
        if (
            not atoms
            or len(set([*atoms, m])) != len(atoms) + 1
            or any(a < 0 or a >= len(symbols) for a in [*atoms, m])
            or symbols[m] not in TM_SET
            or any(symbols[a] in TM_SET or not graph[a, m] for a in atoms)
        ):
            raise CoordinationConstraintError("Invalid bound-unit atoms or missing metal contacts")
        if kind == "removed_pi":
            if len(atoms) != 2 or any(symbols[a] == "H" for a in atoms):
                raise CoordinationConstraintError("Removed pi unit requires two heavy donors")
            # A different Lewis assignment can retain either metal contact.
            # Only this two-atom L record is forbidden at export.
            continue
        if kind == "sigma_XH":
            if len(atoms) != 2 or not any(symbols[a] == "H" for a in atoms) or pin["bond_order"] != 1:
                raise CoordinationConstraintError("Sigma-XH requires an X-H single bond")
            edge = tuple(sorted(atoms))
            if edge not in ctx["u2"]:
                raise CoordinationConstraintError("Missing X-H bond")
            prob += 1 + ctx["u2"][edge] + ctx["u3"][edge] == 1, prefix + "_internal_single"
            cov_orders = {a: 0 for a in atoms}
            # In this graph wrapper both contacts are retained. The engine's
            # usual geometry path drops M-X for sigma-XH; without that pruning
            # it incorrectly applies single-atom LP donation rules to X.
            # Only explicitly pinned bond donors get these local exceptions.
            for a in atoms:
                if symbols[a] == "H":
                    continue
                if symbols[a] not in engine._SIGMA_AGOSTIC_H_PARENTS:
                    raise CoordinationConstraintError("Unsupported sigma-XH parent element")
                b = ctx["b_tm"].get((m, a))
                lpvar = ctx["lp"].get(a)
                if b is None or lpvar is None:
                    raise CoordinationConstraintError("Missing sigma-parent variables")
                expected = {b.name: 1, lpvar.name: 1}
                for name, c in list(prob.constraints.items()):
                    if (
                        c.sense == 1
                        and c.constant == -1
                        and {v.name: coef for v, coef in c.items()} == expected
                    ):
                        # lp + b + fixed_sigma_pair >= 1; fixed_sigma_pair = 1.
                        c.constant += 1
                        sigma_exemptions.append(
                            dict(atom=a, metal=m, rule="bond_pair_replaces_single_atom_LP", constraint=name)
                        )
        elif kind == "ring_pi":
            # Binary metal contacts are already present in the ILP input.
            # The aromatic label, not source pi pairs / X sites, guides electronics.
            _validate_aromatic_graph([pin], graph)
            continue
        else:
            raise CoordinationConstraintError("Unsupported unit constraint")
        for a, order in cov_orders.items():
            if (m, a) not in ctx["b_tm"]:
                raise CoordinationConstraintError("Missing metal-contact variable")
            prob += ctx["b_tm"][m, a] == order, f"{prefix}_metal_cov_{a}"
    return sigma_exemptions


def _check_coordination_export(state, constraints, records):
    # Shared X in multiple sigma-XH units accumulates one electron per unit.
    expected = {}
    covalent = {}
    for pin in constraints:
        m = pin["metal"]
        atoms = pin["atoms"]
        if pin["kind"] == "removed_pi":
            pair = tuple(sorted(atoms))
            if any(typ == "L" and tuple(sorted(donors)) == pair for donors, typ in records.get(m, ())):
                raise CoordinationConstraintError("Export restored an explicitly removed pi unit")
            continue
        if pin["kind"] == "sigma_XH":
            i, j = atoms
            if state.covalent[i, j] != 1:
                raise CoordinationConstraintError("Export changed pinned X-H single bond")
            pair = tuple(sorted(atoms))
            count = sum(tuple(sorted(donors)) == pair and typ == "L" for donors, typ in records.get(m, []))
            if count != 1:
                raise CoordinationConstraintError("Export lost or duplicated complete sigma-XH L unit")
            donation = {a: 1 for a in atoms}
            orders = {a: 0 for a in atoms}
        elif pin["kind"] == "ring_pi":
            _check_aromatic_export(state, [pin])
            if any(
                state.covalent[a, m] + state.directional[a, m] + state.directional[m, a] <= 0 for a in atoms
            ):
                raise CoordinationConstraintError("Export lost selected ring-metal connectivity")
            continue
        else:
            raise CoordinationConstraintError("Unsupported exported unit kind")
        for a in atoms:
            key = (a, m)
            expected[key] = expected.get(key, 0) + donation[a]
            if key in covalent and covalent[key] != orders[a]:
                raise CoordinationConstraintError("Conflicting pinned metal covalent orders")
            covalent[key] = orders[a]
    for (a, m), d in expected.items():
        if (
            state.directional[a, m] != d
            or state.directional[m, a] != 0
            or state.covalent[a, m] != covalent[a, m]
        ):
            raise CoordinationConstraintError(
                "Export changed pinned donation, X site or metal covalent order"
            )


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


def _pin_pi_units(prob, ctx, constraints, graph, symbols):
    """Pin the Lewis variables underlying the engine's deterministic CBC pi rule."""
    n = len(symbols)
    seen = set()
    for k, pin in enumerate(constraints):
        i, j = map(int, pin["donors"])
        m = int(pin["metal"])
        orders = _pi_orders(pin)
        if (
            len({i, j, m}) != 3
            or any(a < 0 or a >= n for a in (i, j, m))
            or not orders
            or not set(orders) <= {2, 3}
            or pin.get("donation_per_atom", 1) != 1
        ):
            raise PiConstraintError("Malformed local pi constraint")
        if symbols[m] not in TM_SET or any(symbols[a] in TM_SET or symbols[a] == "H" for a in (i, j)):
            raise PiConstraintError("Pi constraint requires two nonmetal heavy donors and a metal")
        if not all(graph[a, b] for a, b in ((i, j), (i, m), (j, m))):
            raise PiConstraintError("Pinned pi unit missing a required target connection")
        if (i, m) in seen or (j, m) in seen:
            raise PiConstraintError("Pinned pi units share a donor")
        seen.update(((i, m), (j, m)))
        edge = tuple(sorted((i, j)))
        if edge not in ctx["u2"] or (m, i) not in ctx["b_tm"] or (m, j) not in ctx["b_tm"]:
            raise PiConstraintError("Engine lacks required pi variables")
        expression = 1 + ctx["u2"][edge] + ctx["u3"][edge]
        if len(orders) == 1:
            prob += expression == orders[0], f"pin_pi_{k}_internal_order"
        else:
            prob += expression >= 2, f"pin_pi_{k}_internal_order_min"
            prob += expression <= 3, f"pin_pi_{k}_internal_order_max"
        # CBC classifies the retained multiple bond between these two dative
        # ends as a two-atom L unit, never as two covalent M-C bonds.
        for a in (i, j):
            prob += ctx["b_tm"][m, a] == 0, f"pin_pi_{k}_metal_cov_{a}"


def _check_pi_export(state, constraints):
    for pin in constraints:
        i, j = pin["donors"]
        m = pin["metal"]
        if state.covalent[i, j] not in _pi_orders(pin) or any(
            state.covalent[a, m] != 0 or state.directional[a, m] != 1 or state.directional[m, a] != 0
            for a in (i, j)
        ):
            raise PiConstraintError("Postprocessing/export violated a pinned pi bond or 1+1 donation")


@cached_source
def input_aromatic_rings(source):
    """RDKit perception on source ligand Lewis graphs; no coordinates.

    Metal covalent bonds are cleaved to ligand electron pairs for perception
    only (e.g. Cp X assignment becomes a ligand anion). This projection never
    changes the source or pins the terminal ILP. Failed perception is reported,
    not silently interpreted as no aromatic rings.
    """
    from rdkit import Chem

    engine, _ = _graph_engine(str(DEFAULT_ENGINE.resolve()))
    keep = [i for i, s in enumerate(source.symbols) if s not in TM_SET]
    metals = [i for i, s in enumerate(source.symbols) if s in TM_SET]
    if not keep:
        return []
    cov = source.covalent[np.ix_(keep, keep)]
    if not nx.cycle_basis(nx.from_numpy_array(cov > 0)):
        return []
    mol = Chem.RWMol()
    for k, i in enumerate(keep):
        atom = Chem.Atom(source.symbols[i])
        atom.SetNoImplicit(True)
        returned = 2 * int(source.covalent[i, metals].sum())
        q = (
            engine.VALENCE_ELECTRONS[source.symbols[i]]
            - int(source.diagonal[i])
            - returned
            - int(cov[k].sum())
        )
        atom.SetFormalCharge(q)
        mol.AddAtom(atom)
    for i, j in np.argwhere(np.triu(cov, 1) > 0):
        mol.AddBond(
            int(i),
            int(j),
            {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[int(cov[i, j])],
        )
    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    return [
        tuple(keep[i] for i in ring)
        for ring in mol.GetRingInfo().AtomRings()
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        and all(
            mol.GetBondBetweenAtoms(ring[k], ring[(k + 1) % len(ring)]).GetIsAromatic()
            for k in range(len(ring))
        )
    ]


def retained_aromatic_rings(draft, source_rings):
    """Retain original cycles only, with unchanged nonmetal neighborhoods.

    Local nonmetal edits conservatively remove the preference; newly created
    cycles never gain it. Metal-contact-only edits do not invalidate it.
    This is terminal metadata, NEVER a rollout action mask.
    """
    source = draft.source
    before = (source.covalent + source.directional + source.directional.T) > 0
    after = draft.adjacency()
    nonmetal = np.array([s not in TM_SET for s in source.symbols])
    retained = []
    for ring in source_rings:
        if all(after[ring[k], ring[(k + 1) % len(ring)]] for k in range(len(ring))) and all(
            np.array_equal(before[i, nonmetal], after[i, nonmetal]) for i in ring
        ):
            retained.append(tuple(ring))
    return retained


def solve_binary_graph(
    symbols,
    ids,
    graph,
    charge,
    aromatic_rings,
    directory,
    time_limit=10.0,
    *,
    pi_constraints=(),
    coordination_constraints=(),
    aromatic_constraints=(),
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    engine, digest = _graph_engine(str(DEFAULT_ENGINE.resolve()))
    n = len(symbols)
    graph = np.asarray(graph, dtype=bool)
    if graph.shape != (n, n) or not np.array_equal(graph, graph.T) or np.diag(graph).any():
        raise ValueError("Malformed binary graph")
    metals = [i for i, s in enumerate(symbols) if s in TM_SET]
    if len(metals) > 1:
        raise ValueError("Only mononuclear components supported")
    atoms = [(i, s, None, None, None) for i, s in enumerate(symbols)]
    edges = [(int(i), int(j), symbols[i], symbols[j]) for i, j in np.argwhere(np.triu(graph, 1))]
    report = dict(
        charge=charge,
        atom_order=list(ids),
        coordinates_used=False,
        aromatic_order_rule=AROMATIC_ORDER_RULE,
        electronic_variables_pinned=bool(
            pi_constraints or any(p["kind"] == "sigma_XH" for p in coordination_constraints)
        ),
        engine_sha256=digest,
        pinned_noncyclic_pi_units=list(pi_constraints),
        pinned_coordination_units=list(coordination_constraints),
        labeled_aromatic_systems=list(aromatic_constraints),
        inherited_aromatic_rings=[list(x) for x in aromatic_rings],
    )
    try:
        # Original NO rules need M-N-O angles. Do not fabricate them.
        if metals:
            a = graph.copy()
            a[metals[0], :] = False
            a[:, metals[0]] = False
            for group in nx.connected_components(nx.from_numpy_array(a)):
                if (
                    len(group) == 2
                    and {symbols[i] for i in group} == {"N", "O"}
                    and any(graph[metals[0], i] for i in group)
                ):
                    raise ValueError("Terminal NO requires an explicit geometry-independent electronic rule")
        with _ENGINE_LOCK:
            # Merge retained fused candidates as the existing engine does.
            labeled_rings = [
                *aromatic_constraints,
                *[p for p in coordination_constraints if p["kind"] == "ring_pi"],
            ]
            _validate_aromatic_graph(labeled_rings, graph)
            ring_sets = {frozenset(x) for x in aromatic_rings}
            ring_sets.update(frozenset(p["atoms"]) for p in labeled_rings)
            systems = engine._fused_groups(sorted(ring_sets, key=lambda x: tuple(sorted(x))))
            report["ilp_aromatic_systems"] = [sorted(x) for x in systems]
            prob, ctx = engine.build_bond_order_ilp(
                atoms,
                edges,
                systems,
                mol_charge=int(charge),
                metal_adjacency_edges=edges,
                ml_distance_class_weight=0,
            )
            _pin_pi_units(prob, ctx, pi_constraints, graph, symbols)
            report["sigma_bond_donor_exemptions"] = _pin_coordination_units(
                prob, ctx, coordination_constraints, graph, symbols, engine
            )
            excluded_pi_pairs = {
                tuple(sorted(p["atoms"])) for p in coordination_constraints if p["kind"] == "removed_pi"
            }

            def export_assignment():
                value = lambda v: int(round(engine.pulp.value(v)))
                bonds = [
                    (
                        i,
                        j,
                        1 + value(ctx["u2"][min(i, j), max(i, j)]) + value(ctx["u3"][min(i, j), max(i, j)]),
                    )
                    for i, j, *_ in ctx["ilp_edges"]
                ]
                bonds += [(i, j, value(v)) for (i, j), v in ctx["b_tm"].items() if value(v)]
                lp = {i: value(v) for i, v in ctx["lp"].items()}
                fc = {i: value(v) for i, v in ctx["q"].items()}
                fc.update({i: value(v) for i, v in ctx["tm_ox_vars"].items()})
                # Existing graph-defined corrections are terminal interpretation,
                # not changes to the policy's draft or an intermediate repair.
                bonds, lp, fc, labels = engine.apply_heterocyclic_carbene_corrections(
                    atoms, bonds, lp, fc, systems, edges, mol_charge=charge
                )
                bonds, lp, fc = engine.apply_eta_covalent_pi_corrections(
                    atoms, bonds, lp, fc, mol_charge=charge, metal_adjacency_edges=edges
                )
                cov = np.zeros((n, n), dtype=np.int64)
                for i, j, b in bonds:
                    cov[i, j] = cov[j, i] = b
                diag = np.array(
                    [
                        engine.VALENCE_ELECTRONS[s] - fc[i] if i in metals else 2 * lp.get(i, 0)
                        for i, s in enumerate(symbols)
                    ],
                    dtype=np.int64,
                )
                tmp = ElectronicState(tuple(symbols), int(charge), cov, diag, np.zeros_like(cov), tuple(ids))
                records = (
                    _cbc_records(engine, tmp, metals[0], edges, excluded_pi_pairs=excluded_pi_pairs)
                    if metals
                    else {}
                )
                be = engine.build_tmc_be(
                    [(ids[i], s, None, None, None) for i, s in enumerate(symbols)],
                    [(ids[i], ids[j], b) for i, j, b in bonds],
                    {ids[i]: v for i, v in lp.items()},
                    {ids[i]: v for i, v in fc.items()},
                    int(charge),
                    cbc_interaction_records=records,
                )
                state = ElectronicState.from_tmc_be(be)
                return be, state, records, labels

            # First try the ordinary optimum. Only a missing requested M–C
            # contact triggers extra searches; all accepted exports use the same checks.
            added_constraints = []
            constrained = set()
            initial_missing = ()
            mode = "default"
            deadline = time.monotonic() + time_limit
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    report.update(status="timeout_or_unsolved", error="Contact search time limit")
                    return None, report
                prob.writeLP(str(directory / "model.lp"))
                solved = _solve_pinned(prob, engine.pulp, remaining, directory / "cbc.log")
                report["solver"] = solved
                if solved["integer_witness"]:
                    try:
                        be, state, records, labels = export_assignment()
                    except ValueError as exc:
                        if mode == "default":
                            raise
                        report.setdefault("alternative_export_errors", []).append(str(exc))
                        state = None
                    if state is not None:
                        reconstructed = (state.covalent + state.directional + state.directional.T) > 0
                        missing = {
                            (m, int(c))
                            for m in metals
                            for c in np.flatnonzero(graph[m] & ~reconstructed[m])
                            if symbols[c] == "C" and (m, c) in ctx["b_tm"]
                        }
                        if mode == "default":
                            initial_missing = missing
                        try:
                            _check_aromatic_export(state, labeled_rings)
                            _check_pi_export(state, pi_constraints)
                            _check_coordination_export(state, coordination_constraints, records)
                            if not np.array_equal(reconstructed, graph):
                                raise ValueError("Exported TMC-BE does not realize the requested adjacency")
                        except ValueError as exc:
                            if not initial_missing:
                                raise
                            report.setdefault("first_export_error", str(exc))
                        else:
                            report.update(
                                status="feasible",
                                binary_connectivity_exact=True,
                                pi_constraints_verified=True,
                                coordination_constraints_verified=True,
                                aromatic_constraints_verified=True,
                                counted_electrons=state.electron_total(),
                                graph_carbene_corrections=len(labels),
                            )
                            (directory / "tmc_be.json").write_text(json.dumps(be, indent=2) + "\n")
                            return be, report
                    else:
                        missing = set()
                else:
                    if mode == "default" or solved["timed_out"] or solved["status"] != "Infeasible":
                        report["status"] = (
                            "infeasible"
                            if solved["status"] == "Infeasible" and not solved["timed_out"]
                            else "timeout_or_unsolved"
                        )
                        return None, report
                    missing = set()

                # New lost contacts can surface after a preceding contact is restored.
                pending = missing - constrained
                if mode == "default":
                    mode = "covalent"
                elif not pending:
                    if mode == "donation_or_covalent":
                        raise ValueError(report["first_export_error"])
                    for name in added_constraints:
                        del prob.constraints[name]
                    added_constraints.clear()
                    constrained.clear()
                    mode = "donation_or_covalent"
                    pending = initial_missing
                for m, c in sorted(pending):
                    name = f"retain_mc_{m}_{c}"
                    options = [ctx["b_tm"][m, c]]
                    if mode == "donation_or_covalent":
                        options.append(ctx["lp"][c])
                        for j in np.flatnonzero(graph[c] & graph[m]):
                            j = int(j)
                            edge = tuple(sorted((c, j)))
                            # The engine's local pi donor requires a multiple bond
                            # and both metal contacts to be noncovalent.
                            if (
                                symbols[j] == "H"
                                or edge in excluded_pi_pairs
                                or edge not in ctx["u2"]
                                or (m, j) not in ctx["b_tm"]
                            ):
                                continue
                            site = engine.pulp.LpVariable(f"pi_{m}_{c}_{j}", cat="Binary")
                            order = 1 + ctx["u2"][edge] + ctx["u3"][edge]
                            prob += order >= engine.ILP_ETA_PI_BOND_MIN_ORDER * site
                            prob += ctx["b_tm"][m, j] <= 3 * (1 - site)
                            prob += ctx["b_tm"][m, c] <= 3 * (1 - site)
                            options.append(site)
                    prob += engine.pulp.lpSum(options) >= 1, name
                    added_constraints.append(name)
                constrained.update(pending)
                report.setdefault("contact_retries", []).append(
                    dict(mode=mode, contacts=[[ids[m], ids[c]] for m, c in sorted(constrained)])
                )
    except Exception as e:
        status = (
            "pi_constraint_failure"
            if isinstance(e, PiConstraintError)
            else (
                "coordination_constraint_failure"
                if isinstance(e, CoordinationConstraintError)
                else (
                    "aromatic_constraint_failure"
                    if isinstance(e, AromaticConstraintError)
                    else "backend_failure"
                )
            )
        )
        report.update(status=status, error=f"{type(e).__name__}: {e}")
        return None, report
