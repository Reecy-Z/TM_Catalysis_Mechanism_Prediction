"""ConfGF with fixed, training-only calibrated output parameterization.

The GIN backbone, distance DSM loss and Langevin sampler are inherited unchanged.
The two readout input branches are scaled separately before the SAME output MLP;
a fixed output gain makes initial sigma*score small but nonzero. This prevents
the node product (initially ~1e8) from drowning the distance-edge branch (~1).

All scales are frozen checkpoint buffers. This is not LayerNorm, dynamic clipping,
mean aggregation, per-batch normalization or an auxiliary/rescaled loss.
"""

from dataclasses import dataclass
import torch
from baseline.ConfGF.model.network import ConfGFConfig, ConfGFTMC


@dataclass(frozen=True)
class ConfGFCalibratedConfig(ConfGFConfig):
    initial_raw_score_rms: float = 0.1
    calibration_floor: float = 1e-12


class CalibratedConfGFTMC(ConfGFTMC):
    architecture_version = "confgf_tmc_fullH_calibrated_v2"

    def __init__(self, config=None):
        super().__init__(config or ConfGFCalibratedConfig())
        if not 0 < self.config.initial_raw_score_rms <= 1:
            raise ValueError("Initial raw score RMS must be in (0, 1]")
        self.register_buffer("readout_branch_scale", torch.ones(2))
        self.register_buffer("readout_gain", torch.ones(()))
        self.register_buffer("readout_calibrated", torch.tensor(False))
        # A Python flag prevents a per-forward GPU synchronization. Loading is
        # explicit and refreshes it from the persisted readiness buffer.
        self._calibration_ready = False

    def set_readout_calibration(self, branch_scale, output_gain):
        scales = torch.as_tensor(branch_scale, device=self.readout_gain.device, dtype=self.readout_gain.dtype)
        gain = torch.as_tensor(output_gain, device=self.readout_gain.device, dtype=self.readout_gain.dtype)
        if scales.shape != (2,) or gain.ndim != 0:
            raise ValueError("Expected two branch scales and one output gain")
        if not torch.isfinite(scales).all() or not torch.isfinite(gain) or (scales <= 0).any() or gain <= 0:
            raise ValueError("Calibration scales must be finite and positive")
        self.readout_branch_scale.copy_(scales)
        self.readout_gain.copy_(gain)
        self.readout_calibrated.fill_(True)
        self._calibration_ready = True

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._calibration_ready = bool(self.readout_calibrated)
        if self._calibration_ready:
            if not torch.isfinite(self.readout_branch_scale).all() or not torch.isfinite(self.readout_gain):
                raise ValueError("Nonfinite persisted calibration")
            if (self.readout_branch_scale <= 0).any() or self.readout_gain <= 0:
                raise ValueError("Invalid persisted calibration")
        return result

    def normalized_readout_features(self, features):
        h = self.config.hidden_dim
        return torch.cat(
            [features[:, :h] / self.readout_branch_scale[0], features[:, h:] / self.readout_branch_scale[1]],
            dim=-1,
        )

    def readout(self, features):
        if not self._calibration_ready:
            raise RuntimeError(
                "Calibrate the v2 readout on TRAINING samples or load a calibrated checkpoint first"
            )
        return self.output_mlp(self.normalized_readout_features(features)) * self.readout_gain


def model_from_checkpoint(checkpoint):
    version = checkpoint.get("architecture_version")
    if version == ConfGFTMC.architecture_version:
        model = ConfGFTMC(ConfGFConfig(**checkpoint["model_config"]))
    elif version == CalibratedConfGFTMC.architecture_version:
        model = CalibratedConfGFTMC(ConfGFCalibratedConfig(**checkpoint["model_config"]))
    else:
        raise ValueError(f"Unsupported ConfGF checkpoint: {version}")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model
