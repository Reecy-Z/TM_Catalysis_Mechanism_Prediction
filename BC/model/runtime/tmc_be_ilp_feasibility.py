"""Graph-only interface to the TMC-LewisGen engine used for product assignment."""

import os
from collections import defaultdict
from functools import lru_cache
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
import threading
import numpy as np

DEFAULT_ENGINE = Path(
    os.environ.get("TMC_LEWIS_ENGINE", "third_party/TMC-Lewis-Structure/Lewis-engine-ILP.py")
)
_ENGINE_LOCK = threading.RLock()


@lru_cache(maxsize=4)
def _graph_engine(path):
    """Private module: disable geometry/contact pruning without editing the engine."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    name = "_tmc_be_graph_feasibility_" + digest[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    engine = importlib.util.module_from_spec(spec)
    sys.modules[name] = engine
    spec.loader.exec_module(engine)
    engine._ligand_ml_zcov_pair_weights = lambda *a, **k: []
    # Explicit candidate contacts are not geometric guesses to be pruned.
    engine._filter_tm_nm_keys_agostic_shadow_ligands = lambda keys, *a: list(keys)
    engine._filter_tm_nm_keys_oxo_bridge_shadow_center = lambda keys, *a: list(keys)
    # Terminal NO is reported unsupported before model construction.
    engine._terminal_no_tm_n_o_records = lambda *a: ([], [])

    def no_geometry(*args, **kwargs):
        raise RuntimeError("A geometry operation was unexpectedly requested in graph-only validation")

    engine.connectivity = no_geometry
    engine.dist = no_geometry
    engine._angle_at_vertex_deg = no_geometry
    return engine, digest


def _cbc_records(engine, state, metal, edges, *, excluded_pi_pairs=()):
    """Use engine CBC group rules on explicit, fixed covalent/coordination graphs."""
    symbols = list(state.symbols)
    bo = {
        (i, j): int(state.covalent[i, j])
        for i in range(state.n_atoms)
        for j in range(i + 1, state.n_atoms)
        if state.covalent[i, j]
    }
    adj = defaultdict(set)
    full = defaultdict(set)
    for i, j in bo:
        adj[i].add(j)
        adj[j].add(i)
    for i, j, *_ in edges:
        full[i].add(j)
        full[j].add(i)
    order = lambda i, j: bo.get(tuple(sorted((i, j))), 0)
    lp = {i: int(state.diagonal[i] // 2) for i in range(state.n_atoms) if i != metal}
    coord = set(full[metal])
    records = []
    seen_hh = set()
    for i in sorted(coord):
        if symbols[i] != "H":
            continue
        record = engine._cbc_record_for_h_neighbor(
            metal,
            i,
            symbols,
            None,
            adj,
            full,
            order,
            seen_hh_pairs=seen_hh,
            require_explicit_sigma_contacts=True,
        )
        if record is not None:
            records.append(record)
    comp = engine._ligand_component_by_array_index(symbols, bo, edges)
    for group in engine._eta_coordinating_groups(metal, {i for i in coord if symbols[i] != "H"}, comp, adj):
        records.extend(
            engine._ilp_cbc_records_for_eta_group(
                metal,
                group,
                order,
                adj,
                lp,
                atoms=symbols,
                **({"excluded_pi_pairs": excluded_pi_pairs} if excluded_pi_pairs else {}),
            )
        )
    return {metal: engine._sigma_bh_l_only_records(symbols, records)}


def _solve_pinned(prob, pulp, time_limit, log_path):
    if log_path is None:
        with tempfile.TemporaryDirectory(prefix="tmc_be_ilp_") as scratch:
            return _solve_pinned(prob, pulp, time_limit, Path(scratch) / "cbc.log")
    solver = pulp.PULP_CBC_CMD(
        msg=False, timeLimit=time_limit, threads=1, **({"logPath": str(log_path)} if log_path else {})
    )
    code = prob.solve(solver)
    status = pulp.LpStatus.get(code, str(code))
    solution = pulp.LpSolution.get(prob.sol_status, str(prob.sol_status))
    # Check the incumbent ourselves; timeout with a certified incumbent is fine
    # for a feasibility question, while status alone is insufficient.
    variables = prob.variables()
    # PuLP's zero-objective __dummy may be removed by CBC and left unset.
    # Completing a fixed variable from its equal bounds is a verified value,
    # not an assumption about an unconstrained/incomplete integer solution.
    for v in variables:
        if v.varValue is None and v.lowBound is not None and v.lowBound == v.upBound:
            v.varValue = v.lowBound
    integer_ok = all(
        v.varValue is not None and math.isfinite(v.varValue) and abs(v.varValue - round(v.varValue)) < 1e-6
        for v in variables
        if v.cat != pulp.LpContinuous
    )
    bounded = all(
        v.varValue is not None
        and math.isfinite(v.varValue)
        and (v.lowBound is None or v.varValue >= v.lowBound - 1e-6)
        and (v.upBound is None or v.varValue <= v.upBound + 1e-6)
        for v in variables
    )
    constraints_ok = bounded and all(c.valid(1e-6) for c in prob.constraints.values())
    log = Path(log_path).read_text(errors="replace") if Path(log_path).exists() else ""
    timed_out = any(s in log.lower() for s in ["stopped on time", "exiting on maximum time"])
    return dict(
        status=status,
        solution_status=solution,
        integer_witness=integer_ok and constraints_ok,
        timed_out=timed_out,
    )
