"""Initialize the calibrated ConfGF readout from the training partition."""

import argparse
from dataclasses import asdict
from pathlib import Path
import random
import torch
from baseline.ConfGF.model.calibrated import CalibratedConfGFTMC
from baseline.ConfGF.model.calibration import calibrate_readout
from baseline.ConfGF.model.efficiency import PreparedConfGFDataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    ds = PreparedConfGFDataset(args.cache, "train")
    ids = random.Random(20261117).sample(range(len(ds)), min(640, len(ds)))[:512]
    torch.manual_seed(2021)
    model = CalibratedConfGFTMC().to(args.device)
    info = calibrate_readout(model, ds, ids, seed=20261116)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            model=model.state_dict(),
            model_config=asdict(model.config),
            architecture_version=model.architecture_version,
            calibration=info,
            trained=False,
            optimizer_steps=0,
        ),
        args.out,
    )


if __name__ == "__main__":
    main()
