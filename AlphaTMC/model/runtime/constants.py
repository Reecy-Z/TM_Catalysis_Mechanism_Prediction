"""Shared paths and element sets for TMC 3D generation."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

ATOM_ENCODER_DICT_PATH = ROOT / "3D_encoder_dict.txt"

TM_SET = frozenset(
    {
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
    }
)


def load_atom_encoder_dict(path: Path = ATOM_ENCODER_DICT_PATH) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    tokens: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            token = line.strip()
            if token:
                tokens.append(token)
    if not tokens:
        raise ValueError(f"empty atom encoder dict: {path}")
    return tokens


ATOM_VOCAB = load_atom_encoder_dict()
ATOM_TO_IDX = {sym: i for i, sym in enumerate(ATOM_VOCAB)}
ATOM_PAD_IDX = ATOM_TO_IDX.get("[PAD]", 0)
ATOM_UNK_IDX = ATOM_TO_IDX.get("[UNK]", 3)


def atom_type_index(symbol: str) -> int:
    return ATOM_TO_IDX.get(symbol, ATOM_UNK_IDX)
