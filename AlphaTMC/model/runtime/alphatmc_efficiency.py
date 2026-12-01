"""Runtime-only affine factorization; architecture, weights and loss unchanged."""

from AlphaTMC.model.blocks import ChemicalAttention
from AlphaTMC.model.attention import ScalarAttentionV2
from AlphaTMC.model.geometry_decoder import RefreshedPairDecoderLayer


def configure_efficiency(model, *, factorized_pair_linear=False):
    count = 0
    for module in model.modules():
        if isinstance(module, (ChemicalAttention, ScalarAttentionV2, RefreshedPairDecoderLayer)):
            module.factorized_pair_linear = bool(factorized_pair_linear)
            count += 1
    return {"factorized_pair_linear": bool(factorized_pair_linear), "modules": count}
