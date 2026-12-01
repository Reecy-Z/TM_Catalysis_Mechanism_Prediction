"""Source-only, ILP-referenced 4n+2 ring and complete donor-site recognition.

No coordinates, products or intermediate ILP solves are used. The source
registry is immutable during an episode; actual binding/protection is dynamic.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from AlphaTMC.model.runtime.constants import TM_SET
from .donation_units import DonationUnit
from . import ring_rules as engine


@dataclass(frozen=True)
class CoordinationSite:
    kind: str
    atoms: tuple[int, ...]
    metal: int
    internal_edges: tuple[tuple[int, int], ...]
    pi_bonds: tuple[tuple[int, int], ...] = ()
    x_atoms: tuple[int, ...] = ()
    lp_atoms: tuple[int, ...] = ()
    pi_electrons: int = 0
    initial_bound: bool = False
    unit_count: int = 1
    pi_atoms: tuple[int, ...] = ()
    dynamic: bool = False

    def __deepcopy__(self, memo):
        # Frozen value object containing only scalars and tuples of scalars.
        return self

    def to_dict(self):
        return dict(
            kind=self.kind,
            atoms=list(self.atoms),
            metal=self.metal,
            internal_edges=[list(x) for x in self.internal_edges],
            pi_bonds=[list(x) for x in self.pi_bonds],
            pi_atoms=list(self.pi_atoms),
            x_atoms=list(self.x_atoms),
            lp_atoms=list(self.lp_atoms),
            pi_electrons=self.pi_electrons,
            huckel_n=(self.pi_electrons - 2) // 4 if self.pi_electrons else None,
            initial_bound=self.initial_bound,
            unit_count=self.unit_count,
            dynamic=self.dynamic,
        )


def ring_pi_electrons(source, atoms):
    """Evaluate the engine's edge/lone-pair pi expression on fixed source BE.

    E_pi = 2*n_double + 4*n_triple + 2*n_lp_contributors. An atom on an
    internal multiple bond cannot ALSO contribute a lone pair. Each remaining
    ring atom contributes at most ONE lone pair, including N/O/S/P etc.
    Metal covalent bonds are heterolytically projected onto the ligand solely
    for recognition (Cp X -> ring lone pair); the real source is never changed.
    Unlike the ILP's soft size-dependent target, this protocol requires strict
    4n+2 AND continuous p-orbital eligibility.
    """
    atoms = tuple(sorted(atoms))
    members = set(atoms)
    metals = [i for i, z in enumerate(source.symbols) if z in TM_SET]
    edges = tuple((i, j) for i in atoms for j in atoms if i < j and source.covalent[i, j] > 0)
    multiple = tuple((i, j) for i, j in edges if source.covalent[i, j] >= 2)
    on_multiple = {i for e in multiple for i in e}
    lp_atoms = []
    vacant = []
    ineligible = []
    nonmetal = [i for i, z in enumerate(source.symbols) if z not in TM_SET]
    p_elements = {"B", "C", "N", "O", "Si", "P", "S", "Ge", "As", "Se", "Sn", "Sb", "Te"}
    for i in atoms:
        if source.symbols[i] not in p_elements:
            ineligible.append(i)
            continue
        # An exocyclic multiple bond cannot silently be reused as a ring lone pair.
        exocyclic = any(source.covalent[i, j] >= 2 for j in nonmetal if j not in members)
        if i in on_multiple:
            if exocyclic:
                ineligible.append(i)
            continue
        projected = int(source.diagonal[i]) + 2 * int(source.covalent[i, metals].sum())
        sigma_degree = int(np.count_nonzero(source.covalent[i, nonmetal]))
        if projected >= 2 and not exocyclic and sigma_degree <= 3:
            lp_atoms.append(i)
        else:
            valence = engine.VALENCE.get(source.symbols[i])
            charge = (
                None if valence is None else valence - projected - int(source.covalent[i, nonmetal].sum())
            )
            empty_p = (source.symbols[i] == "B" and sigma_degree <= 3 and projected == 0) or (
                source.symbols[i] in {"C", "Si", "Ge"}
                and charge is not None
                and charge > 0
                and sigma_degree <= 3
                and projected == 0
            )
            if empty_p and not exocyclic:
                vacant.append(i)
            else:
                ineligible.append(i)
    pi = sum(2 * (int(source.covalent[i, j]) - 1) for i, j in multiple) + 2 * len(lp_atoms)
    return dict(
        atoms=list(atoms),
        internal_edges=edges,
        pi_bonds=multiple,
        lp_atoms=tuple(lp_atoms),
        vacant_p_atoms=tuple(vacant),
        ineligible_atoms=tuple(ineligible),
        pi_electrons=pi,
        continuous=not ineligible,
        huckel=(pi >= 2 and (pi - 2) % 4 == 0),
        passed=not ineligible and pi >= 2 and (pi - 2) % 4 == 0,
    )


def ligand_ring_domains(source):
    """Return the heavy-atom ligand graph, minimal rings and fused domains."""
    heavy = [i for i, z in enumerate(source.symbols) if z not in TM_SET and z != "H"]
    graph = nx.Graph()
    graph.add_nodes_from(heavy)
    graph.add_edges_from((i, j) for i in heavy for j in heavy if i < j and source.covalent[i, j] > 0)
    rings = [frozenset(r) for r in nx.chordless_cycles(graph, length_bound=12)]
    rings = engine._minimal_rings(rings)
    fused = [frozenset(r) for r in engine._fused_groups(rings)]
    return graph, rings, fused


def source_coordination_sites(source, units):
    """Recognize whole aromatic sites, local pi bonds and X-H sigma donors.

    Only minimal aromatic rings become action sites; overlapping candidates
    are retained. Accepted fused domains provide aromatic-recognition context
    and permanent protection, not whole-domain association actions. An existing
    Complete bound rings take precedence over their local pi constituents.
    Remaining local pi donors are allowed inside cycles, independently of
    whole-ring conjugation. Aromatic edges also offer local eta2 candidates
    independent of the source Kekule drawing; terminal ILP supplies the double
    bond. Candidate construction uses only the source, never a target graph.
    """
    metals = [i for i, z in enumerate(source.symbols) if z in TM_SET]
    if len(metals) != 1:
        raise ValueError("One metal required")
    m = metals[0]
    graph, rings, fused = ligand_ring_domains(source)
    source_adj = (source.covalent + source.directional + source.directional.T) > 0
    fused_audit = [
        dict(ring_pi_electrons(source, r), candidate_scope="fused_protection_only")
        for r in sorted(set(fused) - set(rings), key=lambda r: tuple(sorted(r)))
    ]
    accepted = []
    audit = list(fused_audit)
    for ring in sorted(set(rings), key=lambda r: (len(r), tuple(sorted(r)))):
        detail = dict(ring_pi_electrons(source, ring), candidate_scope="minimal_ring")
        pi_atoms = {a for e in detail["pi_bonds"] for a in e}
        # A local Kekule drawing can put a fused junction's double bond in the
        # OTHER ring. Recognize the minimal ring from its accepted fused parent
        # without moving any source bond or creating a donor electron pair.
        if not detail["passed"]:
            parents = [p for p in fused_audit if p["passed"] and ring <= set(p["atoms"])]
            for parent in parents:
                contribution = {a: 0 for a in parent["atoms"]}
                for i, j in parent["pi_bonds"]:
                    contribution[i] += int(source.covalent[i, j]) - 1
                    contribution[j] += int(source.covalent[i, j]) - 1
                for a in parent["lp_atoms"]:
                    contribution[a] = 2
                electrons = sum(contribution[a] for a in ring)
                if electrons < 2 or (electrons - 2) % 4:
                    continue
                pi_atoms = {a for e in parent["pi_bonds"] for a in e if a in ring}
                detail.update(
                    source_internal_pi_electrons=detail["pi_electrons"],
                    pi_electrons=electrons,
                    passed=True,
                    continuous=True,
                    huckel=True,
                    ineligible_atoms=(),
                    lp_atoms=tuple(a for a in parent["lp_atoms"] if a in ring),
                    vacant_p_atoms=tuple(a for a in parent["vacant_p_atoms"] if a in ring),
                    recognition_basis="accepted_fused_parent_atom_contributions",
                    parent_aromatic_atoms=parent["atoms"],
                )
                break
        detail["pi_atoms"] = tuple(sorted(pi_atoms))
        audit.append(detail)
        if not detail["passed"]:
            continue
        atoms = tuple(sorted(ring))
        pi_units = [
            u
            for u, k in units.items()
            if k > 0 and u.kind == "pi" and u.acceptor == m and set(u.donors) <= ring
        ]
        covered_atoms = {a for u in pi_units for a in u.donors}
        bound = bool(pi_units) and pi_atoms <= covered_atoms and all(source_adj[i, m] for i in atoms)
        x = tuple(
            i
            for i in atoms
            if source.covalent[i, m] > 0
            or (i in detail["lp_atoms"] and source.symbols[i] in {"C", "Si", "Ge"})
        )
        lp = tuple(i for i in detail["lp_atoms"] if i not in x)
        accepted.append(
            CoordinationSite(
                "ring_pi",
                atoms,
                m,
                detail["internal_edges"],
                detail["pi_bonds"],
                x,
                lp,
                detail["pi_electrons"],
                bound,
                pi_atoms=tuple(sorted(pi_atoms)),
            )
        )
    selected = accepted
    occupied = set()
    for site in selected:
        if site.initial_bound:
            if occupied.intersection(site.atoms):
                raise ValueError(
                    "Source bound aromatic sites overlap; cannot assign independent units without ambiguity"
                )
            occupied.update(site.atoms)
    covered = set()
    for site in selected:
        if site.initial_bound:
            covered.update(
                u
                for u, k in units.items()
                if k > 0 and u.kind == "pi" and u.acceptor == m and set(u.donors) <= set(site.atoms)
            )
    aromatic_edges = {
        tuple(sorted(e)) for detail in audit if detail["passed"] for e in detail["internal_edges"]
    }
    # Whole-ring occupancy suppresses constituent local REMOVE actions, while
    # retaining those candidates for after whole-ring dissociation.
    for i, j in sorted(graph.edges):
        pair = tuple(sorted((i, j)))
        if source.covalent[i, j] >= 2 or pair in aromatic_edges:
            u = DonationUnit("pi", pair, m)
            selected.append(
                CoordinationSite(
                    "pi",
                    pair,
                    m,
                    (pair,),
                    (pair,),
                    initial_bound=units[u] > 0 and u not in covered,
                    unit_count=max(1, units[u]),
                )
            )
    for i, j in np.argwhere(np.triu(source.covalent == 1, 1)):
        i, j = int(i), int(j)
        if "H" in (source.symbols[i], source.symbols[j]) and not any(
            source.symbols[k] in TM_SET for k in (i, j)
        ):
            u = DonationUnit("sigma_XH", (i, j), m)
            selected.append(
                CoordinationSite(
                    "sigma_XH", (i, j), m, ((i, j),), initial_bound=units[u] > 0, unit_count=max(1, units[u])
                )
            )
    return tuple(sorted(selected, key=lambda s: (s.kind, s.atoms, s.metal))), tuple(audit)


def apply_site(draft, site, verb):
    m, members = site.metal, set(site.atoms)
    if verb == "REMOVE":
        # Other complete units sharing a donor retain their own contacts.
        draft.ordinary.difference_update(tuple(sorted((i, m))) for i in members)
        for u in list(draft.units):
            if u.acceptor == m and set(u.donors) <= members:
                del draft.units[u]
    elif verb == "ADD":
        if site.kind in ("pi", "sigma_XH"):
            draft.units[DonationUnit(site.kind, site.atoms, m)] = site.unit_count
        else:
            for bond in site.pi_bonds:
                draft.units[DonationUnit("pi", bond, m)] = 1
            for i in set(site.x_atoms) | set(site.lp_atoms):
                draft.ordinary.add(tuple(sorted((i, m))))
            # Full eta contact support includes any zero-electron p centre;
            # no electronic assignment is fabricated for it at this stage.
            a = draft.adjacency()
            for i in members:
                if not a[i, m]:
                    draft.ordinary.add(tuple(sorted((i, m))))
    else:
        raise ValueError("Unknown site verb")
