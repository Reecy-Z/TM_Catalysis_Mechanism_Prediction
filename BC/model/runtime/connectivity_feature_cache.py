"""Bounded CPU-only caches. Never cache learned features or autograd graphs."""

from collections import OrderedDict
from functools import wraps
import copy
import hashlib
import json
import threading
import numpy as np

_CACHE = OrderedDict()
_LOCK = threading.RLock()
_BYTES = 0
_MAX_BYTES = 64 * 2**20
_MAX_ITEMS = 128


def source_key(source):
    source.validate()  # cache hits must not bypass integer/type/shape checks
    h = hashlib.sha256(
        json.dumps(
            [
                list(source.symbols),
                int(source.charge),
                None
                if source.atom_order is None
                else [i.item() if isinstance(i, np.generic) else i for i in source.atom_order],
            ],
            separators=(",", ":"),
        ).encode()
    )
    for name in ("covalent", "diagonal", "directional"):
        h.update(np.asarray(getattr(source, name), dtype="<i8").tobytes())
    return h.hexdigest()


def size(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(size(k) + size(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(map(size, value))
    return 128


def memo(key, build):
    global _BYTES
    with _LOCK:
        if key in _CACHE:
            value, n = _CACHE[key]
            _CACHE.move_to_end(key)
            return copy.deepcopy(value)
        value = build()
        n = size(value)
        if n <= _MAX_BYTES:
            while _CACHE and (_BYTES + n > _MAX_BYTES or len(_CACHE) >= _MAX_ITEMS):
                _, (_, old) = _CACHE.popitem(last=False)
                _BYTES -= old
            _CACHE[key] = (value, n)
            _BYTES += n
        return copy.deepcopy(value)


def cached_source(function):
    @wraps(function)
    def wrapped(source):
        return memo(
            (function.__module__, function.__qualname__, source_key(source)), lambda: function(source)
        )

    return wrapped


def cached_graph_inputs(sources, *, alphatmc_rings=False):
    from .graph_inputs import graph_inputs

    def build():
        packed = graph_inputs(sources, include_ring_features=False)
        if alphatmc_rings:
            from AlphaTMC.model.primitives import ligand_ring_membership

            inputs = packed["inputs"]
            matrix = inputs["source_covalent"] + inputs["source_directional"]
            covalent = matrix.minimum(matrix.transpose(1, 2))
            rows = range(len(sources))
            covalent[rows, inputs["metal_index"], :] = 0
            covalent[rows, :, inputs["metal_index"]] = 0
            inputs["atom_in_ring"] = ligand_ring_membership(inputs["elements"], covalent, inputs["atom_mask"])
        return packed

    return memo(("actor_cpu_topology_v2", alphatmc_rings, tuple(source_key(s) for s in sources)), build)


def state_signature(self):
    """Fingerprint public draft mutations; source matrices are immutable."""
    return (
        frozenset(self.ordinary),
        frozenset(self.units.items()),
        frozenset(self.bound_sites),
        frozenset(self.active_atoms),
        self.done,
        self.edits,
        self.min_edits,
        self.use_effective_edits,
        self.target_effective_edits,
        self.termination_reason,
        tuple((a["verb"], a["kind"], tuple(a["atoms"])) for a in self.history),
        self.ring_external_reference,
        self.aromatic_systems,
        self.sites,
        id(self.source),
        self.source.symbols,
        self.source.charge,
        self.source.atom_order,
        id(self.source.covalent),
        id(self.source.diagonal),
        id(self.source.directional),
        getattr(self.source, "r_edit_scope", None),
    )


def state_memo(function):
    @wraps(function)
    def wrapped(self):
        # Public draft sets can be edited by diagnostic callers; do not rely
        # solely on an apply() counter for invalidation.
        signature = state_signature(self)
        if getattr(self, "_memo_signature", None) != signature:
            self._memo_signature = signature
            self._memo_values = {}
        name = function.__name__
        if name not in self._memo_values:
            self._memo_values[name] = function(self)
        return copy.deepcopy(self._memo_values[name])

    return wrapped
