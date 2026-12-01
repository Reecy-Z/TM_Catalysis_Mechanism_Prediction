import torch
from rdkit import Chem
from AlphaTMC.model.runtime.constants import TM_SET


def _atomic_numbers(symbols):
    periodic = Chem.GetPeriodicTable()
    try:
        numbers = [periodic.GetAtomicNumber(symbol) for symbol in symbols]
    except (RuntimeError, TypeError) as error:
        raise ValueError("Unknown element symbol") from error
    if not numbers or min(numbers) <= 0:
        raise ValueError("Nonempty valid elements are required")
    return torch.tensor(numbers, dtype=torch.long)


def _metal_index(symbols):
    metals = [i for i, symbol in enumerate(symbols) if symbol in TM_SET]
    if len(metals) != 1:
        raise ValueError("Conservative joint generation requires one metal")
    return metals[0]


def pack_states(states, padded_n=None, device=None):
    """Pack current integer states; no target-derived features are computed."""
    if not states:
        raise ValueError("Cannot pack an empty state batch")
    n = max(state.n_atoms for state in states) if padded_n is None else int(padded_n)
    if n < max(state.n_atoms for state in states):
        raise ValueError("padded_n is smaller than an electronic state")
    out = {
        "covalent": torch.zeros(len(states), n, n, dtype=torch.long),
        "diagonal": torch.zeros(len(states), n, dtype=torch.long),
        "directional": torch.zeros(len(states), n, n, dtype=torch.long),
    }
    for i, state in enumerate(states):
        k = state.n_atoms
        out["covalent"][i, :k, :k] = torch.as_tensor(state.covalent.copy(), dtype=torch.long)
        out["diagonal"][i, :k] = torch.as_tensor(state.diagonal.copy(), dtype=torch.long)
        out["directional"][i, :k, :k] = torch.as_tensor(state.directional.copy(), dtype=torch.long)
    return {key: value.to(device) for key, value in out.items()} if device is not None else out
