"""Build and verify an all-atom edit trajectory and its admissible orderings."""

import argparse
import hashlib
import heapq
import itertools
import json
import time
from pathlib import Path
import numpy as np
from AlphaTMC.model.runtime.constants import TM_SET
from EditTMC.model.connectivity_rl_state import ConnectionAction, ConnectionDraft, STOP
from EditTMC.model.reactant_geometry import ReactantEditScope
from EditTMC.model.runtime.conservative_graph_data import endpoint_state
from EditTMC.model.runtime.pi_constraints import _check_pi_export, terminal_pi_constraints


def bound(draft):
    return {(s.kind, s.atoms, s.metal) for i in draft.bound_sites for s in [draft.sites[i]]}


def all_orders(source, product, actions):
    source.r_edit_scope = ReactantEditScope(
        float("inf"), tuple(range(source.n_atoms)), (), policy="all_atoms"
    )
    initial = ConnectionDraft.from_source(source, use_effective_edits=True)
    goal = bound(ConnectionDraft.from_source(product))
    target = (product.covalent + product.directional + product.directional.T) > 0
    edits = tuple(
        ConnectionAction(a["verb"], a["kind"], tuple(a["atoms"])) for a in actions if a["verb"] != "STOP"
    )
    if not 1 <= len(edits) <= 6 or list(actions) != (
        [e.to_dict() for e in edits] + ([STOP.to_dict()] if len(edits) < 6 else [])
    ):
        raise ValueError("Malformed witness")

    # Without inverse pairs the effective-length check is history independent.
    # With inverses, replay each ordered prefix to preserve the exact witness policy.
    has_inverse = any(ConnectionAction("REMOVE", a.kind, a.atoms) in edits for a in edits if a.verb == "ADD")
    cache = {}

    def visit(draft, remaining):
        key = None
        if not has_inverse:
            key = (
                remaining,
                frozenset(draft.ordinary),
                frozenset(draft.units.items()),
                draft.sites,
                frozenset(draft.bound_sites),
            )
            if key in cache:
                return cache[key]
        result = []
        if not remaining:
            if np.array_equal(draft.adjacency(), target) and bound(draft) == goal:
                if not draft.done:
                    draft.apply(STOP)
                try:
                    _check_pi_export(product, terminal_pi_constraints(draft))
                except ValueError:
                    pass
                else:
                    if not has_inverse or draft.effective_edit_count() == draft.edits:
                        result.append("")
        else:
            tried = set()
            for pos, idx in enumerate(remaining):
                edit = edits[idx]
                if edit in tried:
                    continue
                tried.add(edit)
                if draft.action_allowed(edit):
                    child = draft.clone()
                    child.apply(edit)
                    suffix = visit(child, remaining[:pos] + remaining[pos + 1 :])
                    result.extend(str(idx) + tail for tail in suffix)
        if key is not None:
            cache[key] = result
        return result

    orders = visit(initial, tuple(range(len(edits))))
    if "".join(map(str, range(len(edits)))) not in orders:
        raise ValueError("Original verified witness was lost")
    return dict(edits=[e.to_dict() for e in edits], orders=orders)


def sitekey(s):
    return s.kind, s.atoms, s.metal


def adjacency(s):
    return (s.covalent + s.directional + s.directional.T) > 0


def compatible_goal(d, p, goal_bound):
    if not np.array_equal(d.adjacency(), adjacency(p)):
        return False
    return {sitekey(d.sites[i]) for i in d.bound_sites} == goal_bound


def search(start, p, goal_bound, node_limit=1500, seconds=3):
    target = adjacency(p)
    metal = next(i for i, z in enumerate(start.source.symbols) if z in TM_SET)
    queue = []
    serial = itertools.count()
    seen = {}
    expanded = 0
    t0 = time.perf_counter()

    def key(d):
        return (
            frozenset(d.ordinary),
            frozenset((u, n) for u, n in d.units.items() if n),
            frozenset(sitekey(d.sites[i]) for i in d.bound_sites),
            frozenset(d.active_atoms),
        )

    def distance(d):
        return int(np.triu(d.adjacency() != target, 1).sum())

    def lower_bound(d):
        # Unit macros only alter metal contacts. Every other differing edge
        # requires an ordinary edit, independently of bound-unit add/removes.
        diff = d.adjacency() != target
        diff[metal, :] = False
        diff[:, metal] = False
        bound = {sitekey(d.sites[i]) for i in d.bound_sites}
        return int(np.triu(diff, 1).sum()) + len(bound ^ goal_bound)

    heapq.heappush(queue, (lower_bound(start), distance(start), next(serial), start))
    while queue:
        if expanded >= node_limit or time.perf_counter() - t0 > seconds:
            return None, dict(search="budget_exhausted", expanded=expanded)
        _, _, _, d = heapq.heappop(queue)
        statekey = key(d)
        if seen.get(statekey, 7) <= d.edits:
            continue
        seen[statekey] = d.edits
        expanded += 1
        if compatible_goal(d, p, goal_bound):
            # Replay produced-state pins against actual P (not a solver run).
            final = d.clone()
            final.done = True
            try:
                _check_pi_export(p, terminal_pi_constraints(final))
            except ValueError:
                pass
            else:
                return d, dict(search="found", expanded=expanded)
        if d.done:
            continue
        a = d.adjacency()
        changed = [tuple(map(int, e)) for e in np.argwhere(np.triu(a != target, 1))]
        relevant = {i for edge in changed for i in edge}
        candidates = set()
        for edge in changed:
            act = ConnectionAction("ADD" if target[edge] else "REMOVE", "ordinary", edge)
            if d.action_allowed(act):
                candidates.add(act)
        # Include whole-unit release to unlock an edit, even if it must rebind.
        current_bound = {sitekey(d.sites[i]) for i in d.bound_sites}
        for act in d.site_actions():
            sk = (act.kind, tuple(act.atoms[:-1]), act.atoms[-1])
            if sk in goal_bound or sk in current_bound - goal_bound or relevant.intersection(act.atoms[:-1]):
                candidates.add(act)
        # Existing 3-hop rule permits a metal contact to unlock a distant atom;
        # it must be restored/removed by the eventual exact-target check.
        if d.edits <= 3:
            for i in relevant - d.active_atoms:
                edge = tuple(sorted((i, metal)))
                act = ConnectionAction("REMOVE" if a[edge] else "ADD", "ordinary", edge)
                if d.action_allowed(act):
                    candidates.add(act)
        # A target-kept contact may need release before a whole-unit ADD.
        # Generate helpers from the current state; all legality rules still apply.
        for edge in d.ordinary:
            if relevant.intersection(edge):
                act = ConnectionAction("REMOVE", "ordinary", edge)
                if d.action_allowed(act):
                    candidates.add(act)
        for act in sorted(candidates):
            nxt = d.clone()
            nxt.apply(act)
            if seen.get(key(nxt), 7) <= nxt.edits:
                continue
            estimate = nxt.edits + lower_bound(nxt)
            if estimate > nxt.max_edits:
                continue
            heapq.heappush(queue, (estimate, distance(nxt), next(serial), nxt))
    return None, dict(search="restricted_search_exhausted", expanded=expanded)


def certify(r, p, actions, goal):
    draft = ConnectionDraft.from_source(r, use_effective_edits=True)
    for a in actions:
        draft.apply(ConnectionAction(a["verb"], a["kind"], tuple(a["atoms"])))
    if not draft.done or not compatible_goal(draft, p, goal):
        raise ValueError("Teacher endpoint mismatch")
    _check_pi_export(p, terminal_pi_constraints(draft))
    report = draft.effective_edit_report()
    if report["effective_edits"] != draft.edits:
        raise ValueError("Redundant teacher edits")
    payload = json.dumps(actions, sort_keys=True, separators=(",", ":")).encode()
    return dict(
        actions=actions,
        effective_edits=draft.edits,
        termination="STOP" if actions[-1]["verb"] == "STOP" else "budget",
        trajectory_sha256=hashlib.sha256(payload).hexdigest(),
        replay_verified=True,
        fixed_R_scope_replay_verified=True,
    )


def witness(r, p, goal, seq):
    if not 1 <= len(seq) <= 6:
        return None
    ops = [a.to_dict() for a in seq] + ([STOP.to_dict()] if len(seq) < 6 else [])
    try:
        certify(r, p, ops, goal)
    except (ValueError, IndexError, RuntimeError):
        return None
    return ops


def solve(r, p, old, seconds=5):
    m = next(i for i, s in enumerate(r.symbols) if s in TM_SET)
    ar, ap = adjacency(r), adjacency(p)
    touched = set(map(int, np.where(ar != ap)[0]))
    if touched - set(r.r_edit_scope.eligible_atoms):
        return dict(status="outside_scope")
    try:
        d = ConnectionDraft.from_source(r, use_effective_edits=True)
    except ValueError as e:
        return dict(status="R_unit_representation", detail=str(e))
    try:
        end = ConnectionDraft.from_source(p)
    except ValueError as e:
        return dict(status="P_unit_representation", detail=str(e))
    start, goal = bound(d), bound(end)
    if old:
        seq = [ConnectionAction(x["verb"], x["kind"], tuple(x["atoms"])) for x in old if x["verb"] != "STOP"]
        ops = witness(r, p, goal, seq)
        if ops:
            return dict(status="verified", actions=ops)
    diff = ar ^ ap
    if any(k == "ring_pi" for k, _, _ in start ^ goal):
        return dict(status="ring_unit_change")
    if (diff & d.ring_masks()[1]).any():
        return dict(status="protected_ring_edge")
    for k, atoms, _ in goal:
        if k == "pi" and p.covalent[atoms] not in (
            (2,) if any(set(atoms) <= set(z) for z in d.aromatic_systems) else (2, 3)
        ):
            return dict(status="target_pi_order")
    nonmetal = diff.copy()
    nonmetal[m, :] = False
    nonmetal[:, m] = False
    changed_ligand = set(np.where(nonmetal)[0])
    if any(k == "ring_pi" and changed_ligand.intersection(atoms) for k, atoms, _ in start):
        return dict(status="protected_bound_ring")
    unlock = {s for s in start & goal if changed_ligand.intersection(s[1])}
    required = int(np.triu(nonmetal, 1).sum()) + len(start ^ goal) + 2 * len(unlock)
    if required > 6:
        return dict(status="over_six_lower_bound")

    def unit(verb, sites):
        return [ConnectionAction(verb, k, (*atoms, m)) for k, atoms, m in sorted(sites)]

    def ords(verb, edges):
        return [ConnectionAction(verb, "ordinary", e) for e in sorted(edges)]

    seq = (
        unit("REMOVE", start - goal | unlock)
        + ords("REMOVE", d.ordinary - end.ordinary)
        + ords("ADD", end.ordinary - d.ordinary)
        + unit("ADD", goal - start | unlock)
    )

    def perm(state, remaining, prefix):
        if not remaining:
            return witness(r, p, goal, prefix) if compatible_goal(state, p, goal) else None
        for i, a in enumerate(remaining):
            if state.action_allowed(a):
                ch = state.clone()
                ch.apply(a)
                ops = perm(ch, remaining[:i] + remaining[i + 1 :], prefix + [a])
                if ops:
                    return ops
        return None

    if 0 < len(seq) <= 6:
        w = perm(d, seq, [])
        if w:
            return dict(status="verified", actions=w)
    path, info = search(d, p, goal, node_limit=12000, seconds=seconds)
    if path:
        seq = [
            ConnectionAction(a["verb"], a["kind"], tuple(a["atoms"]))
            for a in [path.history[i] for i in path.effective_edit_report()["kept_indices"]]
        ]
        w = witness(r, p, goal, seq)
        if w:
            return dict(status="verified", actions=w)
        return dict(status="no_certified_replay")
    return dict(status=info["search"])


def generate(record, seconds=5):
    source, product = [endpoint_state(record[side])[0] for side in ("reactant", "product")]
    if source.symbols != product.symbols or source.charge != product.charge:
        raise ValueError("Endpoints must share atom order, elements, and total charge.")
    if sum(z in TM_SET for z in source.symbols) != 1:
        raise ValueError("Expected one transition metal per pair.")
    source.r_edit_scope = ReactantEditScope(
        float("inf"), tuple(range(source.n_atoms)), (), policy="all_atoms"
    )
    result = solve(source, product, record.get("witness"), seconds)
    if result["status"] == "verified":
        result["group"] = all_orders(source, product, result["actions"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("--seconds", type=float, default=5)
    args = parser.parse_args()
    result = generate(json.loads(args.pair.read_text()), args.seconds)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
