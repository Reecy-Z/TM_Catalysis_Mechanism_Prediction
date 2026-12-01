"""Explicit R-only geometry: unknown relative placement is not a long distance.

Geometry is attached to immutable draft sources, never to edited connectivity.
By default only distances within an ORIGINAL connected component are trusted.
An explicitly reviewed mask may also admit real intercomponent arrangements.
"""

from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class ReactantGeometry:
    coordinates: np.ndarray
    known: np.ndarray
    provenance: str


@dataclass(frozen=True)
class ReactantEditScope:
    """Fixed R-only editing scope; free components retain all their atoms."""

    radius_angstrom: float
    eligible_atoms: tuple[int, ...]
    metal_component: tuple[int, ...]
    policy: str = "fixed_R_radius_both_endpoints_all_unit_members_no_expansion_v1"


def attach_reactant_edit_scope(source, radius_angstrom=6.0):
    import networkx as nx
    from AlphaTMC.model.runtime.constants import TM_SET

    geometry = getattr(source, "r_geometry", None)
    if geometry is None or not np.isfinite(radius_angstrom) or radius_angstrom <= 0:
        raise ValueError("Fixed spatial scope requires R geometry and a positive finite radius")
    metals = [i for i, z in enumerate(source.symbols) if z in TM_SET]
    if len(metals) != 1:
        raise ValueError("Fixed spatial scope requires exactly one metal")
    m = metals[0]
    graph = nx.from_numpy_array((source.covalent + source.directional + source.directional.T) > 0)
    component = set(nx.node_connected_component(graph, m))
    if any(i != m and not geometry.known[m, i] for i in component):
        raise ValueError("Missing original intracomponent metal distances")
    distances = np.linalg.norm(geometry.coordinates - geometry.coordinates[m], axis=1)
    eligible = [
        i for i in range(source.n_atoms) if i not in component or distances[i] <= radius_angstrom + 1e-10
    ]
    result = source.copy()
    result.r_geometry = geometry
    result.r_edit_scope = ReactantEditScope(float(radius_angstrom), tuple(eligible), tuple(sorted(component)))
    return result


def edit_scope_atom_mask(source):
    scope = attach_reactant_edit_scope(source).r_edit_scope
    eligible = torch.zeros(source.n_atoms, dtype=torch.bool)
    eligible[list(scope.eligible_atoms)] = True
    return eligible


def editable_pair_mask(eligible):
    """Two eligible atoms, excluding self edges. False atom padding is supported."""
    n = eligible.shape[-1]
    return (
        eligible.unsqueeze(-1)
        & eligible.unsqueeze(-2)
        & ~torch.eye(n, dtype=torch.bool, device=eligible.device)
    )


def attach_reactant_geometry(
    source, coordinates, *, symbols, known=None, provenance="R coordinates in angstrom; intracomponent only"
):
    if tuple(symbols) != source.symbols:
        raise ValueError("R geometry symbols must match the source atom order")
    xyz = np.array(coordinates, dtype=np.float64, copy=True)
    n = source.n_atoms
    if xyz.shape != (n, 3) or not np.isfinite(xyz).all():
        raise ValueError("R coordinates must be finite [N,3] in angstrom")
    if known is None:
        # Includes coordination contacts: do NOT split metal from its ligands.
        import networkx as nx

        adjacency = (source.covalent + source.directional + source.directional.T) > 0
        known = np.zeros((n, n), dtype=bool)
        for group in nx.connected_components(nx.from_numpy_array(adjacency)):
            indices = sorted(group)
            known[np.ix_(indices, indices)] = True
    else:
        known = np.array(known, copy=True)
        if known.dtype != np.bool_ or known.shape != (n, n) or not np.array_equal(known, known.T):
            raise ValueError("Distance validity must be a symmetric boolean [N,N] mask")
    np.fill_diagonal(known, False)
    xyz.flags.writeable = known.flags.writeable = False
    result = source.copy()
    result.r_geometry = ReactantGeometry(xyz, known, str(provenance))
    return result


def pack_reactant_geometry(sources, padded_n, device):
    """Compute known distances in float64 on CPU; no RBF(999), no P input.

    Unknown distances are stored as 999 for inspection only. The encoder masks
    them before RBF. Nothing learned is cached across optimizer updates.
    """
    distances = np.full((len(sources), padded_n, padded_n), 999.0, dtype=np.float32)
    known = np.zeros(distances.shape, dtype=bool)
    for row, source in enumerate(sources):
        geometry = getattr(source, "r_geometry", None)
        if geometry is None:
            raise ValueError("Geometry EditTMC requires explicit R geometry for every source")
        n = source.n_atoms
        if geometry.coordinates.shape != (n, 3) or geometry.known.shape != (n, n):
            raise ValueError("R geometry and source atom count disagree")
        i, j = np.nonzero(geometry.known)
        distances[row, i, j] = np.linalg.norm(geometry.coordinates[i] - geometry.coordinates[j], axis=-1)
        known[row, :n, :n] = geometry.known
    return torch.as_tensor(distances, device=device), torch.as_tensor(known, device=device)


def endpoint_geometry_inputs(source, endpoint):
    """Geometry inputs in the mapped R atom order, using the EditTMC component mask."""
    coordinates = endpoint.get("coordinates_angstrom", endpoint.get("coords_angstrom"))
    known = None
    if coordinates is None and "partial_coordinate_components" in endpoint:
        from scipy.sparse.csgraph import connected_components

        _, groups = connected_components(
            source.covalent + source.directional + source.directional.T, directed=False
        )
        coordinates = np.zeros((source.n_atoms, 3))
        known = np.zeros((source.n_atoms, source.n_atoms), dtype=bool)
        seen = set()
        for component in endpoint["partial_coordinate_components"]:
            ids = np.asarray(component["atom_indices_0based"])
            if (
                ids.ndim != 1
                or not ids.size
                or not np.issubdtype(ids.dtype, np.integer)
                or ids.min() < 0
                or ids.max() >= source.n_atoms
            ):
                raise ValueError("Invalid R coordinate atom indices")
            group = groups[ids[0]]
            if group in seen or not np.array_equal(ids, np.flatnonzero(groups == group)):
                raise ValueError(
                    "R coordinates must cover an entire component exactly once in mapped atom order"
                )
            seen.add(group)
            xyz = np.asarray(component["coordinates_angstrom"], dtype=np.float64)
            if xyz.shape != (len(ids), 3):
                raise ValueError("R component coordinate shape mismatch")
            coordinates[ids] = xyz
            known[np.ix_(ids, ids)] = True
    source = attach_reactant_geometry(source, coordinates, symbols=endpoint["symbols"], known=known)
    distance, known = pack_reactant_geometry([source], source.n_atoms, "cpu")
    return {"r_distance": distance, "r_distance_known": known}
