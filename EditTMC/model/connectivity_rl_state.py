"""Four-type connectivity editing with dynamically protected coordination sites.

No intermediate electronic/valence solving. While bound, complete donor sites
forbid all ordinary additions and deletions touching their donor atoms,
including peripheral connections. Whole-site dissociation unlocks them.
All recognized aromatic skeletons remain fixed, regardless of coordination.
Ordinary external additions use the same scope and donor-site protections as
other additions. Whole-ring association and dissociation are disabled by default.
"""

from collections import Counter
from dataclasses import dataclass, field
import copy
from collections.abc import Sequence

import networkx as nx
import numpy as np

from AlphaTMC.model.runtime.constants import TM_SET
from EditTMC.model.runtime.conservative_edits import ElectronicState
from EditTMC.model.runtime.donation_units import decompose_units
from EditTMC.model.runtime.connectivity_pi_sites import CoordinationSite, source_coordination_sites, apply_site
from EditTMC.model.runtime.connectivity_feature_cache import cached_source, state_memo


@cached_source
def _source_recognition(source):
    raw, counts = decompose_units(source)
    raw = Counter(dict(zip(raw, map(int, counts))))
    sites, audit = source_coordination_sites(source, raw)
    return raw, sites, audit


@cached_source
def _aromatic_donor_resources(source):
    """Source lone pairs available outside the aromatic π system, before other LP donations."""
    raw, _, audit = _source_recognition(source)
    aromatic = {i for ring in audit if ring["passed"] for i in ring["atoms"]}
    pi_lp = {i for ring in audit if ring["passed"] for i in ring["lp_atoms"]}
    metal = next(i for i, z in enumerate(source.symbols) if z in TM_SET)
    donors = []
    for i in sorted(aromatic):
        pairs = int(source.diagonal[i]) // 2 - int(i in pi_lp)
        if source.symbols[i] not in ("C", "H") and pairs > 0:
            # A missing donor–metal edge cannot already use this pair at the metal.
            other = tuple(
                (tuple(sorted((i, u.acceptor))), n)
                for u, n in raw.items()
                if u.kind == "LP" and u.donors == (i,) and u.acceptor != metal
            )
            donors.append((i, pairs, other))
    return metal, donors


@dataclass(frozen=True, order=True)
class ConnectionAction:
    verb: str
    kind: str = "ordinary"
    atoms: tuple[int, ...] = ()

    def __deepcopy__(self, memo):
        # Frozen value object containing only scalars and tuples of scalars.
        return self

    def to_dict(self):
        return dict(verb=self.verb, kind=self.kind, atoms=list(self.atoms))


STOP = ConnectionAction("STOP", "global")
KINDS = ("ordinary", "ring_pi", "sigma_XH", "pi")
EDIT_KINDS = ("ordinary", "sigma_XH", "pi")


class ActionCatalog(Sequence):
    """Columns: kind, verb, i, j, acceptor. STOP has kind=-1.

    A ring row uses (registry_index, metal, -1), not an atom for column i.
    Other site rows use (donor_i, donor_j, metal). Ordinary rows use (i,j,-1).
    """

    kinds = KINDS  # Also used by older serialized catalogs.

    def __init__(self, table, sites=(), kinds=KINDS):
        self.kinds = kinds
        self.table = np.asarray(table, dtype=np.int32)
        self.sites = sites

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        kind, verb, i, j, a = map(int, self.table[index])
        if kind == -1:
            return STOP
        atoms = (
            (*self.sites[i].atoms, j) if self.kinds[kind] == "ring_pi" else ((i, j) if a < 0 else (i, j, a))
        )
        return ConnectionAction(("ADD", "REMOVE")[verb], self.kinds[kind], atoms)

    def index(self, action, start=0, stop=None):
        if action == STOP:
            if start == 0 and (stop is None or stop > 0) and len(self) and self.table[0, 0] == -1:
                return 0
            raise ValueError("STOP not in slice")
        if action.verb not in ("ADD", "REMOVE"):
            raise ValueError("Unknown verb")
        if action.kind == "ring_pi":
            sid = next(
                (
                    i
                    for i, s in enumerate(self.sites)
                    if s.kind == "ring_pi" and action.atoms == (*s.atoms, s.metal)
                ),
                None,
            )
            if sid is None:
                raise ValueError("Unknown ring site")
            address = (sid, self.sites[sid].metal, -1)
        else:
            address = (*action.atoms, *([-1] if len(action.atoms) == 2 else []))
        row = np.array(
            [self.kinds.index(action.kind), ("ADD", "REMOVE").index(action.verb), *address], np.int32
        )
        if row.shape != (5,):
            raise ValueError("Malformed action")
        matches = np.flatnonzero((self.table == row).all(1))
        matches = matches[(matches >= start) & (matches < (len(self) if stop is None else stop))]
        if not len(matches):
            raise ValueError("Action not in catalog")
        return int(matches[0])


@dataclass
class ConnectionDraft:
    source: ElectronicState
    ordinary: set[tuple[int, int]]  # untyped pair contacts, including source LP/Z
    units: Counter  # complete two-donor contact tokens
    max_edits: int = 6
    edits: int = 0
    done: bool = False
    history: list = field(default_factory=list)
    active_atoms: set[int] = field(default_factory=set)
    initial_radius: int = 3
    input_provenance: dict = field(default_factory=dict)
    sites: tuple = ()
    bound_sites: set[int] = field(default_factory=set)
    site_audit: tuple = ()
    ring_external_reference: tuple[int, ...] = ()
    aromatic_systems: tuple[tuple[int, ...], ...] = ()
    min_edits: int = 1
    use_effective_edits: bool = False
    target_effective_edits: int | None = None
    termination_reason: str = ""

    legacy_aromatic_edits = False

    @classmethod
    def from_source(
        cls,
        source,
        max_edits=6,
        initial_radius=3,
        input_provenance=None,
        min_edits=1,
        use_effective_edits=False,
        target_effective_edits=None,
    ):
        if max_edits != 6:
            raise ValueError("This protocol uses a six-edit maximum")
        if target_effective_edits is not None:
            if type(target_effective_edits) is not int or not 1 <= target_effective_edits <= max_edits:
                raise ValueError("Target effective edits must be an integer from 1 to 6")
            if not use_effective_edits:
                raise ValueError("Exact targets require legal-replay effective counting")
            min_edits = target_effective_edits
        if type(min_edits) is not int or not 1 <= min_edits <= max_edits:
            raise ValueError("Minimum edit count must be an integer from 1 to 6")
        raw, sites, audit = _source_recognition(source)
        ordinary = {tuple(map(int, x)) for x in np.argwhere(np.triu(source.covalent > 0, 1))}
        metals = [i for i, s in enumerate(source.symbols) if s in TM_SET]
        if len(metals) != 1 or initial_radius < -1:
            raise ValueError("One metal; radius >=0 or -1 for global edits required")
        m = metals[0]
        units = Counter()
        for u, k in raw.items():
            if len(u.donors) == 2 and u.acceptor == m:
                units[u] = k
            else:
                # One graph edge for LP/Z; final ILP selects its electronic type.
                ordinary.update(tuple(sorted((i, u.acceptor))) for i in u.donors)
        graph = nx.from_numpy_array((source.covalent + source.directional + source.directional.T) > 0)
        active = (
            set(range(source.n_atoms))
            if initial_radius == -1
            else set(nx.single_source_shortest_path_length(graph, m, cutoff=initial_radius))
        )
        scope = getattr(source, "r_edit_scope", None)
        if scope is not None:
            active = set(scope.eligible_atoms)
        frozen = source.copy()
        if scope is not None:
            frozen.r_edit_scope = scope
        if hasattr(source, "r_geometry"):
            # Original coordinates/validity remain fixed through all edits.
            frozen.r_geometry = source.r_geometry
        for name in ("covalent", "diagonal", "directional"):
            getattr(frozen, name).flags.writeable = False
        draft = cls(
            frozen,
            ordinary,
            units,
            active_atoms=active,
            initial_radius=initial_radius,
            input_provenance=copy.deepcopy(input_provenance or {}),
            sites=sites,
            min_edits=min_edits,
            use_effective_edits=use_effective_edits,
            target_effective_edits=target_effective_edits,
            bound_sites={i for i, s in enumerate(sites) if s.initial_bound},
            site_audit=audit,
            aromatic_systems=tuple(sorted({tuple(a["atoms"]) for a in audit if a["passed"]})),
        )
        draft.ring_external_reference = tuple(map(int, draft.ring_external_counts()))
        draft.refresh_local_sites()
        return draft

    def refresh_local_sites(self):
        """Append current-graph pi / sigma candidates, without an electronic solve.

        Registry IDs stay stable within a trajectory. Removed internal edges
        deactivate their sites through site_actions(); restoring an edge reuses
        the same ID. Aromatic systems still use the inherited recognition rule.
        Potential pi donation does NOT require a multiple bond in the source.
        """
        m = next(i for i, z in enumerate(self.source.symbols) if z in TM_SET)
        known = {(s.kind, s.atoms, s.metal) for s in self.sites}
        extra = []
        for i, j in sorted(self.ordinary):
            if any(self.source.symbols[a] in TM_SET for a in (i, j)):
                continue
            symbols = (self.source.symbols[i], self.source.symbols[j])
            # H-H is a sigma donor too, matching static source recognition.
            kind = "sigma_XH" if "H" in symbols else "pi"
            if (kind, (i, j), m) in known:
                continue
            extra.append(
                CoordinationSite(
                    kind, (i, j), m, ((i, j),), pi_bonds=((i, j),) if kind == "pi" else (), dynamic=True
                )
            )
            known.add((kind, (i, j), m))
        if extra:
            self.sites = (*self.sites, *extra)

    def __getstate__(self):
        # Derived CPU arrays/catalogues are process-local, not rollout IPC payloads.
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_memo_")}

    def clone(self):
        return type(self)(
            self.source,
            self.ordinary.copy(),
            self.units.copy(),
            self.max_edits,
            self.edits,
            self.done,
            copy.deepcopy(self.history),
            self.active_atoms.copy(),
            self.initial_radius,
            copy.deepcopy(self.input_provenance),
            self.sites,
            self.bound_sites.copy(),
            self.site_audit,
            self.ring_external_reference,
            self.aromatic_systems,
            self.min_edits,
            self.use_effective_edits,
            self.target_effective_edits,
            self.termination_reason,
        )

    @state_memo
    def effective_edit_report(self):
        from EditTMC.model.runtime.connectivity_effective_edits import effective_edit_report

        return effective_edit_report(self)

    def effective_edit_count(self):
        return self.effective_edit_report()["effective_edits"] if self.use_effective_edits else self.edits

    @state_memo
    def adjacency(self):
        a = np.zeros((self.source.n_atoms,) * 2, dtype=bool)
        for i, j in self.ordinary:
            a[i, j] = a[j, i] = True
        for u, k in self.units.items():
            if k > 0:
                for i in u.donors:
                    a[i, u.acceptor] = a[u.acceptor, i] = True
        return a

    @state_memo
    def components(self):
        return sorted(
            (sorted(c) for c in nx.connected_components(nx.from_numpy_array(self.adjacency()))),
            key=lambda c: c[0],
        )

    @state_memo
    def ring_masks(self):
        n = self.source.n_atoms
        members = np.zeros(n, bool)
        internal = np.zeros((n, n), bool)
        # Protection includes accepted fused domains as well as minimal rings;
        # only the latter define coordination actions. Overlapping action sites
        # do not weaken permanent protection.
        for atoms in self.aromatic_systems:
            members[list(atoms)] = True
            internal[np.ix_(atoms, atoms)] = True
        np.fill_diagonal(internal, False)
        return members, internal

    @state_memo
    def ring_external_counts(self):
        """Binary external contacts, excluding bound ring L contacts (not X).

        Losing pi/LP coordination alone never grants ordinary ADD permission.
        The reference counts are captured once, before any editing.
        """
        members, internal = self.ring_masks()
        counts = np.zeros(self.source.n_atoms, dtype=np.int64)
        ignored = set()
        for index in self.bound_sites:
            site = self.sites[index]
            if site.kind == "ring_pi":
                ignored.update(tuple(sorted((i, site.metal))) for i in site.atoms if i not in site.x_atoms)
        for i, j in self.ordinary:
            if internal[i, j] or (i, j) in ignored:
                continue
            if members[i]:
                counts[i] += 1
            if members[j]:
                counts[j] += 1
        return counts

    @state_memo
    def ring_add_capacity(self):
        members, _ = self.ring_masks()
        return (
            np.maximum(
                0, np.asarray(self.ring_external_reference, dtype=np.int64) - self.ring_external_counts()
            )
            * members
        )

    @state_memo
    def protection(self):
        n = self.source.n_atoms
        _, internal = self.ring_masks()
        atoms = np.zeros(n, bool)
        interface = np.zeros((n, n), bool)
        for index in self.bound_sites:
            s = self.sites[index]
            atoms[list(s.atoms)] = True
            # Bound noncyclic units add temporary protection to the permanent
            # ring protection initialized above.
            internal[np.ix_(s.atoms, s.atoms)] = True
            np.fill_diagonal(internal, False)
            for i in s.atoms:
                interface[i, s.metal] = interface[s.metal, i] = True
        return atoms, internal, interface

    def _legacy_external_add_mask(self):
        ring_atoms, _ = self.ring_masks()
        add_ok = ~ring_atoms | (self.ring_add_capacity() > 0)
        allowed_pair = add_ok[:, None] & add_ok[None, :]
        if ring_atoms.any():
            metal, donors = _aromatic_donor_resources(self.source)
            for i, pairs, other in donors:
                if pairs > sum(n for edge, n in other if edge in self.ordinary):
                    allowed_pair[i, metal] = allowed_pair[metal, i] = True
        return allowed_pair

    @state_memo
    def ordinary_masks(self):
        a = self.adjacency()
        locked, inside, _ = self.protection()
        active = np.zeros(len(a), bool)
        active[list(self.active_atoms)] = True
        valid = np.triu(
            active[:, None] & active[None, :]
            if hasattr(self.source, "r_edit_scope")
            else active[:, None] | active[None, :],
            1,
        )
        unlocked = ~(locked[:, None] | locked[None, :])
        add = valid & ~a & unlocked & ~inside
        if self.legacy_aromatic_edits:
            add &= self._legacy_external_add_mask()
        remove = valid & a & unlocked & ~inside
        # Do not recreate a full, source-defined coordination unit through
        # ordinary edits while bypassing the explicit association/locking step.
        # Partial single-atom metal contacts remain allowed after unlocking.
        for index, site in enumerate(self.sites):
            if index in self.bound_sites:
                continue
            # A hypothetical donor on an untyped single/new edge is an OPTION,
            # not evidence that two ordinary metal contacts must be pi donation.
            if site.dynamic:
                continue
            signature = set(site.internal_edges) | {tuple(sorted((i, site.metal))) for i in site.atoms}
            missing = [(i, j) for i, j in signature if not a[i, j]]
            if len(missing) == 1:
                i, j = missing[0]
                add[i, j] = False
        return add, remove

    @state_memo
    def site_actions(self):
        if self.done:
            return []
        adjacency = self.adjacency()
        locked, _, _ = self.protection()
        result = []
        for index, site in enumerate(self.sites):
            if site.kind == "ring_pi" and not self.legacy_aromatic_edits:
                continue
            ids = (*site.atoms, site.metal)
            if not self.in_edit_scope(ids):
                continue
            if index in self.bound_sites:
                result.append(ConnectionAction("REMOVE", site.kind, ids))
            elif (
                not locked[list(site.atoms)].any()
                and all(adjacency[i, j] for i, j in site.internal_edges)
                and not adjacency[list(site.atoms), site.metal].all()
            ):
                # Structural site support only; no new bond-order/valence solve.
                result.append(ConnectionAction("ADD", site.kind, ids))
        return result

    def action_allowed(self, action):
        if self.done:
            return False
        # Exact-depth episodes terminate in the environment, never by a sampled STOP.
        if action == STOP:
            return self.target_effective_edits is None and self.effective_edit_count() >= self.min_edits
        if action.verb not in ("ADD", "REMOVE") or action.kind not in KINDS:
            return False
        ids = action.atoms
        n = self.source.n_atoms
        if len(set(ids)) != len(ids) or any(i < 0 or i >= n for i in ids):
            return False
        if not self.in_edit_scope(ids):
            return False
        if action.kind == "ordinary":
            if len(ids) != 2 or ids[0] >= ids[1]:
                return False
            add, remove = self.ordinary_masks()
            return bool((add if action.verb == "ADD" else remove)[ids])
        return action in self.site_actions()

    def in_edit_scope(self, ids):
        if hasattr(self.source, "r_edit_scope"):
            return set(ids).issubset(self.active_atoms)
        return bool(self.active_atoms.intersection(ids))

    def reference_actions(self):
        if self.done:
            return []
        result = [STOP] if self.action_allowed(STOP) else []
        for i in range(self.source.n_atoms):
            for j in range(i + 1, self.source.n_atoms):
                for verb in ("ADD", "REMOVE"):
                    a = ConnectionAction(verb, "ordinary", (i, j))
                    if self.action_allowed(a):
                        result.append(a)
        return result + self.site_actions()

    def action_count(self):
        if self.done:
            return 0
        return len(self.actions())

    @state_memo
    def actions(self):
        return self._action_catalog(KINDS, self.sites)

    @state_memo
    def edit_actions(self):
        sites = tuple(site for site in self.sites if site.kind in EDIT_KINDS)
        return self._action_catalog(EDIT_KINDS, sites)

    def _action_catalog(self, kinds, sites):
        if self.done:
            return ActionCatalog(np.empty((0, 5), np.int32), sites, kinds)
        tables = [np.full((1, 5), -1, np.int32)] if self.action_allowed(STOP) else []
        for verb, mask in enumerate(self.ordinary_masks()):
            i, j = np.where(mask)
            if len(i):
                tables.append(
                    np.stack((np.zeros_like(i), np.full_like(i, verb), i, j, np.full_like(i, -1)), 1)
                )
        site_actions = self.site_actions()
        site_ids = {(s.kind, (*s.atoms, s.metal)): i for i, s in enumerate(sites) if s.kind == "ring_pi"}
        for index, kind in enumerate(kinds[1:], start=1):
            for a in site_actions:
                if a.kind != kind:
                    continue
                if kind == "ring_pi":
                    address = (site_ids[kind, a.atoms], a.atoms[-1], -1)
                else:
                    address = a.atoms
                tables.append(np.array([[index, ("ADD", "REMOVE").index(a.verb), *address]], np.int32))
        table = np.concatenate(tables) if tables else np.empty((0, 5), np.int32)
        return ActionCatalog(table, sites, kinds)

    def apply(self, action):
        if not self.action_allowed(action):
            raise ValueError(
                f"Unavailable action: STOP requires at least one edit and the configured minimum ({self.min_edits}); otherwise binding protection, locality or site support"
            )
        self.history.append(action.to_dict())
        if action == STOP:
            self.done = True
            self.termination_reason = "sampled_stop"
            return
        if action.kind == "ordinary":
            if action.verb == "ADD":
                self.ordinary.add(action.atoms)
            else:
                # Protected complete-unit contacts never reach this branch.
                self.ordinary.remove(action.atoms)
        else:
            index = next(
                i
                for i, s in enumerate(self.sites)
                if s.kind == action.kind and action.atoms == (*s.atoms, s.metal)
            )
            apply_site(self, self.sites[index], action.verb)
            if action.verb == "ADD":
                self.bound_sites.add(index)
            else:
                self.bound_sites.remove(index)
        self.edits += 1
        if not hasattr(self.source, "r_edit_scope"):
            self.active_atoms.update(action.atoms)
        self.done = self.edits >= self.max_edits
        self.refresh_local_sites()
        if self.target_effective_edits is not None:
            effective = self.effective_edit_count()
            if effective >= self.target_effective_edits:
                self.done = True
                self.termination_reason = (
                    "target_reached" if effective == self.target_effective_edits else "target_overshot"
                )
            elif self.done:
                self.termination_reason = "budget_exhausted"
            elif not self.actions():
                self.done = True
                self.termination_reason = "no_legal_action"
        elif self.done:
            self.termination_reason = "budget_exhausted"

    def to_dict(self):
        locked, internal, interface = self.protection()
        ring_atoms, ring_internal = self.ring_masks()
        add, _ = self.ordinary_masks()
        ring_eligible = ring_atoms & (add.any(axis=0) | add.any(axis=1))
        protocol = (
            "four_types_aromatic_lp_metal_v19"
            if self.legacy_aromatic_edits
            else "fixed_ring_skeleton_no_ring_pi_v20"
        )
        return dict(
            protocol=protocol,
            ordinary=[list(x) for x in sorted(self.ordinary)],
            units=[
                dict(kind=u.kind, donors=list(u.donors), acceptor=u.acceptor, count=k)
                for u, k in sorted(self.units.items())
            ],
            adjacency=self.adjacency().astype(int).tolist(),
            edits=self.edits,
            max_edits=self.max_edits,
            done=self.done,
            stop_rule=(
                "exact_effective_target_v4"
                if self.target_effective_edits is not None
                else "legal_replay_effective_minimum_v3"
                if self.use_effective_edits
                else "configured_minimum_edits_before_stop_v2"
            ),
            min_edits=self.min_edits,
            target_effective_edits=self.target_effective_edits,
            termination_reason=self.termination_reason,
            use_effective_edits=self.use_effective_edits,
            effective_edits=self.effective_edit_count(),
            effective_edit_audit=self.effective_edit_report() if self.use_effective_edits else None,
            history=self.history,
            active_atoms=sorted(self.active_atoms),
            initial_radius=self.initial_radius,
            fixed_R_edit_scope=(
                vars(self.source.r_edit_scope) if hasattr(self.source, "r_edit_scope") else None
            ),
            input_provenance=self.input_provenance,
            sites=[s.to_dict() for s in self.sites],
            bound_sites=sorted(self.bound_sites),
            protected_atoms=np.flatnonzero(locked).tolist(),
            protected_internal_edges=np.argwhere(np.triu(internal, 1)).tolist(),
            permanent_ring_atoms=np.flatnonzero(ring_atoms).tolist(),
            aromatic_systems=[list(a) for a in self.aromatic_systems],
            permanent_ring_internal_pairs=np.argwhere(np.triu(ring_internal, 1)).tolist(),
            ring_external_reference=list(self.ring_external_reference),
            ring_add_capacity=self.ring_add_capacity().tolist() if self.legacy_aromatic_edits else None,
            ring_add_eligible_atoms=np.flatnonzero(ring_eligible).tolist(),
            protected_metal_edges=np.argwhere(np.triu(interface, 1)).tolist(),
            site_recognition_audit=list(self.site_audit),
        )


class LegacyAromaticDraft(ConnectionDraft):
    """Replay archived trajectories using the v19 external-capacity and whole-ring rules."""

    legacy_aromatic_edits = True


class ConnectionEnvironment:
    def __init__(self, source, terminal_evaluator, *, min_edits=1, use_effective_edits=False):
        self.state = ConnectionDraft.from_source(
            source, min_edits=min_edits, use_effective_edits=use_effective_edits
        )
        self.terminal_evaluator = terminal_evaluator
        self.terminal_result = None

    def step(self, action):
        self.state.apply(action)
        if not self.state.done:
            return self.state, 0.0, False, {}
        self.terminal_result = self.terminal_evaluator(self.state)
        from EditTMC.model.runtime.connectivity_effective_edits import exploration_outcome

        outcome = exploration_outcome(self.state, self.terminal_result["reward"])
        self.terminal_result = {**self.terminal_result, "exploration": outcome}
        return self.state, outcome["actor_reward"], True, self.terminal_result
