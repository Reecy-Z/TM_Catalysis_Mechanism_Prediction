"""One-time scale calibration using training structures only; no optimizer."""

import hashlib
import torch
from baseline.ConfGF.model.efficiency import collate_prepared, transfer
from baseline.ConfGF.model.network import distances


@torch.no_grad()
def calibrate_readout(model, dataset, indices, *, batch_size=32, seed=20261116):
    if dataset.split != "train":
        raise ValueError("Readout calibration must use the training split only")
    if len(indices) != len(set(indices)) or not indices:
        raise ValueError("Calibration indices must be nonempty and unique")
    device = next(model.parameters()).device
    original_mode = model.training
    model.eval()
    ids = [dataset.keys[i] for i in indices]
    before = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()

    def batches():
        for start in range(0, len(indices), batch_size):
            rows = [dataset[i] for i in indices[start : start + batch_size]]
            c, x = collate_prepared(rows)
            c, x = transfer(c, device), x.to(device)
            gen = torch.Generator(device=device).manual_seed(seed + start)
            # Stratify the 50 levels across the calibration set; same draw on both passes.
            levels = torch.arange(start, start + len(rows), device=device) % len(model.sigmas)
            sigma = model.sigmas[levels][c.batch[c.edge_index[0]], None]
            epsilon = model.symmetric_noise(c, generator=gen)
            noisy = distances(x, c.edge_index) + sigma * epsilon
            yield model.score_features(c, noisy)

    try:
        h = model.config.hidden_dim
        sumsq = torch.zeros(2, device=device, dtype=torch.float64)
        entries = 0
        for features in batches():
            sumsq[0] += features[:, :h].double().square().sum()
            sumsq[1] += features[:, h:].double().square().sum()
            entries += len(features) * h
        if entries == 0:
            raise ValueError("Calibration set has no graph edges")
        scales = (sumsq / entries).sqrt().clamp_min(model.config.calibration_floor)
        if not torch.isfinite(scales).all():
            raise FloatingPointError("Nonfinite calibration features")
        model.set_readout_calibration(scales, 1.0)
        output_sum = torch.zeros((), device=device, dtype=torch.float64)
        edges = 0
        for features in batches():
            raw = model.output_mlp(model.normalized_readout_features(features))
            output_sum += raw.double().square().sum()
            edges += len(raw)
        initial_rms = (output_sum / edges).sqrt().clamp_min(model.config.calibration_floor)
        gain = model.config.initial_raw_score_rms / initial_rms
        model.set_readout_calibration(scales, gain)
        after = hashlib.sha256(
            b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
        ).hexdigest()
        assert before == after
        return dict(
            split="train",
            split_sha256=dataset.split_sha256,
            ids=ids,
            structures=len(ids),
            edges=edges,
            seed=seed,
            batch_size=batch_size,
            branch_rms=scales.tolist(),
            output_gain=float(gain),
            normalized_head_rms_before_gain=float(initial_rms),
            target_raw_rms=model.config.initial_raw_score_rms,
            parameters_sha256=before,
            parameters_unchanged=True,
            optimizer_steps=0,
            calibration_statistic="global edge-weighted RMS, fixed after initialization",
        )
    finally:
        model.train(original_mode)
