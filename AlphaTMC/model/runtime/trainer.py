#!/usr/bin/env python3
"""Train AlphaTMC: fixed complete chemistry -> coordinates, or joint coordination + coordinates.

Legacy joint entrypoint remains supported; --task defaults to coordination.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import timedelta
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[3]
from .coordination_joint_data import CoordinationJointDataset, collate_joint, model_inputs, to_device
from .coordination_discrete_flow import CoordinationVocabulary
from .coordination_joint_flow import sample_joint_training_state, joint_loss
from AlphaTMC.model import CoordinationJointConfig
from .rotation_quadrature import VERSION as TEACHER_VERSION
from .batching import TMCBEBudgetBatchSampler


def training_iterator(loader, *, restoring=False):
    """Recreate a checkpointed iterator without a duplicate CPU seed draw."""
    if not restoring:
        return iter(loader)
    state = torch.get_rng_state()
    try:
        return iter(loader)
    finally:
        torch.set_rng_state(state)


def build_parser(*, default_task="coordination", require_out=True):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--task",
        choices=("complete_tmc_be", "coordination"),
        default=default_task,
        help="AlphaTMC: known complete chemistry -> coordinates, or joint coordination + coordinates",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data/geometry/data.lmdb")
    p.add_argument("--out", type=Path, required=require_out, help="Training output directory")
    weights = p.add_mutually_exclusive_group()
    weights.add_argument("--resume", type=Path)
    weights.add_argument(
        "--initialize-from",
        type=Path,
        help="Strictly load existing joint/AlphaTMC weights; start fresh optimizer and RNG",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--pair-budget", type=int, default=80000)
    p.add_argument("--triangle-budget", type=int, default=10000000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cpu-threads", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=100000)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--recovery-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261005)
    p.add_argument("--eval-samples", type=int, default=512)
    p.add_argument("--endpoint-weight", type=float, default=1.0)
    p.add_argument(
        "--coordinate-target",
        choices=(
            "so3_average",
            "haar_sampled",
            "linear_velocity",
            "kabsch_endpoint",
            "so3_average_velocity",
            "kabsch_velocity",
        ),
        help="Coordinate supervision (default: Kabsch endpoint for AlphaTMC1, SO(3) for joint/FiLM controls; resume uses the saved target)",
    )
    p.add_argument("--disk-reserve-gib", type=float, default=6.0)
    p.add_argument("--linalg-backend", choices=("default", "cusolver", "magma"), default="default")
    p.add_argument("--allocator-memory-fraction", type=float, default=1.0)
    p.add_argument("--fp32", action="store_true")
    p.add_argument(
        "--factorized-pair-linear",
        action="store_true",
        help="Equivalent affine factorization; lower pair activation memory, unchanged weights/loss",
    )
    p.add_argument(
        "--shared-round-geometry",
        choices=("xt", "updated"),
        help="Tie a three-interaction, one-decoder Stage C across three refinement rounds",
    )
    p.add_argument(
        "--decoder-carry-pair",
        action="store_true",
        default=None,
        help="Pass each decoder block's refreshed pair to the next block",
    )
    p.add_argument(
        "--axiswise-coordinate-updates",
        action="store_true",
        default=None,
        help="Use separate Cartesian coefficients for the no-FiLM velocity ablation",
    )
    film = p.add_mutually_exclusive_group()
    film.add_argument(
        "--stage-c-film", action="store_true", help="Train the historical AlphaTMC1 FiLM control"
    )
    film.add_argument(
        "--no-stage-c-film", action="store_true", help="Use the default AlphaTMC1 without Stage C FiLM"
    )
    p.add_argument(
        "--smoke-samples",
        type=int,
        default=0,
        help="Explicit test-only training subset; formal run must use zero",
    )
    return p


def parse_args(*, default_task="coordination"):
    return build_parser(default_task=default_task).parse_args()


def main(*, default_task="coordination", args=None):
    if args is None:
        args = parse_args(default_task=default_task)
    ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    coordinate_only = args.task == "complete_tmc_be"
    if args.coordinate_target is None:
        if ck is not None:
            # Checkpoints predating the target selector used SO(3) endpoints.
            args.coordinate_target = ck["training_options"].get("coordinate_target", "so3_average")
        elif coordinate_only and not args.stage_c_film:
            args.coordinate_target = "kabsch_endpoint"
        else:
            args.coordinate_target = "so3_average"
    target_type = args.coordinate_target
    velocity_ablation = target_type in ("so3_average_velocity", "kabsch_velocity")
    direct_velocity = velocity_ablation or target_type == "linear_velocity"
    if args.axiswise_coordinate_updates and not velocity_ablation:
        raise ValueError("Axiswise readout requires a velocity ablation target")
    if target_type != "so3_average" and not coordinate_only:
        raise ValueError("Alternative coordinate targets require --task complete_tmc_be")
    if direct_velocity and args.stage_c_film:
        raise ValueError("The direct velocity comparison uses the no-FiLM AlphaTMC1")
    mse_metric = "velocity_mse" if direct_velocity else "endpoint_mse"
    teacher_version = TEACHER_VERSION
    from AlphaTMC.model import AlphaTMC, AlphaTMC1, AlphaTMC2
    from .alphatmc_inputs import alphatmc_model_inputs as model_inputs

    model_cls = AlphaTMC1 if coordinate_only else AlphaTMC2
    if (args.stage_c_film or args.no_stage_c_film) and not coordinate_only:
        raise ValueError("Stage C FiLM flags require --task complete_tmc_be")
    allowed_versions = {model_cls.architecture_version}
    if coordinate_only:
        allowed_versions.add(AlphaTMC1.film_architecture_version)
    if coordinate_only:
        from .fixed_coordination_data import FixedCoordinationDataset, collate_fixed_coordinates
        from .fixed_coordination_flow import (
            KABSCH_ENDPOINT_VERSION,
            LINEAR_VELOCITY_VERSION,
            SAMPLED_ENDPOINT_VERSION,
            fixed_coordinate_loss,
            fixed_velocity_loss,
            sample_fixed_training_state,
        )

        dataset_cls, collator, sample_state = (
            FixedCoordinationDataset,
            collate_fixed_coordinates,
            partial(sample_fixed_training_state, target_type=target_type),
        )
        validation_state = partial(sample_fixed_training_state, target_type="so3_average")
        teacher_version = {
            "so3_average": TEACHER_VERSION,
            "haar_sampled": SAMPLED_ENDPOINT_VERSION,
            "linear_velocity": LINEAR_VELOCITY_VERSION,
            "kabsch_endpoint": KABSCH_ENDPOINT_VERSION,
            "kabsch_velocity": "kabsch_velocity_joint_rotation_v1",
            "so3_average_velocity": TEACHER_VERSION + "_velocity_joint_rotation_v1",
        }[target_type]
        if target_type == "kabsch_endpoint" or velocity_ablation:
            validation_state = sample_state
        coordinate_loss = fixed_velocity_loss if direct_velocity else fixed_coordinate_loss
    else:
        dataset_cls, collator, sample_state = (
            CoordinationJointDataset,
            collate_joint,
            sample_joint_training_state,
        )
        validation_state = sample_state

    def loss_parts(output, batch, states, target, vocabulary):
        if coordinate_only:
            mse = coordinate_loss(output, target, batch["atom_mask"])
            return mse, mse.detach().new_zeros(()), mse
        return joint_loss(output, batch, states, target, vocabulary, endpoint_weight=args.endpoint_weight)

    if min(args.max_steps, args.save_every, args.batch_size, args.pair_budget, args.triangle_budget) < 1:
        raise ValueError("Positive steps and budgets required")
    if args.endpoint_weight <= 0:
        raise ValueError("Both tasks must have positive supervision")
    if coordinate_only and args.endpoint_weight != 1.0:
        raise ValueError("Coordinate-only training uses unweighted MSE (endpoint-weight=1)")
    if args.disk_reserve_gib < 2:
        raise ValueError("At least 2 GiB checkpoint disk reserve required")
    if not 0 < args.allocator_memory_fraction <= 1:
        raise ValueError("CUDA allocator memory fraction must lie in (0,1]")
    world, rank, local = (
        int(os.environ.get(k, d)) for k, d in [("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")]
    )
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(f"cuda:{local}" if world > 1 else args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.preferred_linalg_library(args.linalg_backend)
        torch.cuda.set_per_process_memory_fraction(args.allocator_memory_fraction, device)
        # Solver handles are initialized lazily per native thread. Create both
        # forward and backward handles before dense activations occupy memory.
        # This does not consume RNG or change the model / optimizer state.
        with torch.enable_grad():
            matrix = torch.eye(4, device=device).repeat(2, 1, 1).requires_grad_(True)
            rhs = torch.ones(2, 4, 1, device=device)
            torch.linalg.solve(matrix, rhs).square().sum().backward()
        with torch.no_grad():
            torch.linalg.eigvalsh(matrix.detach())
            torch.linalg.svd(torch.eye(3, device=device, dtype=torch.float64))
        del matrix, rhs
        torch.cuda.synchronize(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)

    if ck and (
        ck["architecture_version"] not in allowed_versions or ck["teacher_version"] != teacher_version
    ):
        raise ValueError("Cannot resume from a different model or teacher")
    if ck and ck["training_options"].get("task", "coordination") != args.task:
        raise ValueError("Cannot resume optimizer across AlphaTMC tasks; select a fresh run")
    weights_ck = (
        torch.load(args.initialize_from, map_location="cpu", weights_only=False)
        if args.initialize_from
        else ck
    )
    if weights_ck and weights_ck["architecture_version"] not in allowed_versions:
        raise ValueError("Initialization checkpoint belongs to a different architecture")
    cfg = AlphaTMC.checkpoint_config(weights_ck) if weights_ck else CoordinationJointConfig()
    coordinate_output = "velocity" if direct_velocity else "endpoint"
    if ck and cfg.coordinate_output != coordinate_output:
        raise ValueError("Cannot resume with a different coordinate output parameterization")
    if direct_velocity and cfg.stage_c_ligand_metal_film:
        raise ValueError("Direct velocity training requires a checkpoint without FiLM")
    if args.shared_round_geometry:
        if not coordinate_only or args.decoder_carry_pair:
            raise ValueError("Shared rounds require complete chemistry and own the inter-round pair update")
        if weights_ck and cfg.shared_round_geometry != args.shared_round_geometry:
            raise ValueError("Shared round geometry differs from checkpoint")
        cfg = replace(
            cfg,
            shared_round_geometry=args.shared_round_geometry,
            dynamic_layers=3,
            geometric_decoder_layers=1,
        )
    if args.decoder_carry_pair:
        if not coordinate_only:
            raise ValueError("Decoder pair propagation requires --task complete_tmc_be")
        if ck and not cfg.decoder_carry_pair:
            raise ValueError("Cannot change decoder pair propagation when resuming")
        cfg = replace(cfg, decoder_carry_pair=True)
    if args.axiswise_coordinate_updates is not None:
        if weights_ck and cfg.axiswise_coordinate_updates != args.axiswise_coordinate_updates:
            raise ValueError("Requested coordinate coefficients differ from the checkpoint")
        cfg = replace(cfg, axiswise_coordinate_updates=args.axiswise_coordinate_updates)
    cfg = replace(cfg, coordinate_output=coordinate_output)
    if args.stage_c_film or args.no_stage_c_film:
        requested_film = args.stage_c_film
        if weights_ck and cfg.stage_c_ligand_metal_film is not requested_film:
            raise ValueError("The Stage C FiLM flag disagrees with the checkpoint configuration")
        cfg = replace(cfg, stage_c_ligand_metal_film=requested_film)
    vocabulary = (
        CoordinationVocabulary(tuple(tuple(x) for x in weights_ck["states"]))
        if weights_ck
        else CoordinationVocabulary()
    )
    core = model_cls(cfg, vocabulary, task=args.task).to(device)
    if weights_ck and weights_ck["architecture_version"] != core.architecture_version:
        raise ValueError("Checkpoint architecture and FiLM configuration disagree")
    from .alphatmc_efficiency import configure_efficiency

    efficiency = configure_efficiency(core, factorized_pair_linear=args.factorized_pair_linear)
    cfg = core.config
    if args.initialize_from:
        core.load_state_dict(weights_ck["model"], strict=True)
    optimizer = torch.optim.AdamW(
        (p for p in core.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    summary = json.loads((args.data.parent / "summary.json").read_text())
    # The prepared dataset ships its verified exclusion list alongside the LMDB.
    exclude_path = args.data.parent / "exclude_ids.txt"
    if not exclude_path.is_file():
        exclude_path = Path(summary["exclude"])
    exclude_sha = hashlib.sha256(exclude_path.read_bytes()).hexdigest()
    if exclude_sha != summary["exclude_sha256"]:
        raise RuntimeError("Masked LMDB does not match the latest exclude list")
    counts = json.loads((args.data.parent / "atom_counts.json").read_text())
    train_data = dataset_cls(args.data, "train", vocabulary=vocabulary)
    full_train_count = len(train_data)
    if full_train_count != summary["splits"]["train"]:
        raise ValueError("Training split coverage mismatch")
    if args.smoke_samples:
        indices = np.random.default_rng(args.seed).permutation(len(train_data))[: args.smoke_samples].tolist()
        sizes = [counts[train_data.keys[i].decode()] for i in indices]
        train_data = Subset(train_data, indices)
    else:
        sizes = [counts[key.decode()] for key in train_data.keys]
    sampler = TMCBEBudgetBatchSampler(
        sizes,
        pair_budget=args.pair_budget,
        triangle_budget=args.triangle_budget,
        max_complexes=args.batch_size,
        max_atoms=max(sizes),
        bucket_size=1024,
        seed=args.seed,
        num_replicas=world,
        rank=rank,
        drop_distributed_tail=False,
    )
    loader = DataLoader(
        train_data,
        batch_sampler=sampler,
        num_workers=args.workers,
        multiprocessing_context="spawn" if args.workers > 0 else None,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
        collate_fn=partial(collator, vocabulary=vocabulary),
        timeout=300 if args.workers else 0,
    )
    step = epoch = next_batch = 0
    if ck:
        if ck["data"] != str(args.data.resolve()) or ck["exclude_sha256"] != exclude_sha:
            raise ValueError("Resume dataset differs")
        if ck["world_size"] != world:
            raise ValueError("Exact optimizer / rank-RNG continuation requires the same world size")
        old = ck["training_options"]
        if old.get("factorized_pair_linear", False) != args.factorized_pair_linear:
            raise ValueError("Resume execution precision path changed: factorized_pair_linear")
        for key in (
            "seed",
            "batch_size",
            "pair_budget",
            "triangle_budget",
            "endpoint_weight",
            "lr",
            "min_lr",
            "warmup_steps",
            "max_steps",
        ):
            if old[key] != getattr(args, key):
                raise ValueError(f"Resume option changed: {key}")
        core.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        step, epoch, next_batch = ck["step"], ck["epoch"], ck["next_batch"]
    model = (
        DDP(core, device_ids=[local], find_unused_parameters=False, gradient_as_bucket_view=True)
        if world > 1
        else core
    )
    parameter_count = sum(p.numel() for p in core.parameters())
    if rank == 0:
        if (args.out / "config.json").exists() and not args.resume:
            raise FileExistsError("Refusing to overwrite a run without explicit resume")
        args.out.mkdir(parents=True, exist_ok=True)
        # Existing checkpoints already occupy disk: a resume needs space only
        # for future periodic saves, recovery replacement and temporary files.
        remaining_saves = math.ceil(args.max_steps / args.save_every) - step // args.save_every
        projected = int(parameter_count * 12 * (remaining_saves + 3) * 1.1)
        free = shutil.disk_usage(args.out).free
        reserve = int(args.disk_reserve_gib * 1024**3)
        if not args.smoke_samples and free < projected + reserve:
            raise RuntimeError(
                "Insufficient disk for all checkpoints, optimizer, recovery, and requested reserve"
            )
        settings = dict(
            architecture_version=core.architecture_version,
            model=asdict(cfg),
            states=vocabulary.states,
            data=str(args.data.resolve()),
            exclude_sha256=exclude_sha,
            splits=summary["splits"],
            train_count=len(train_data),
            full_train_count=full_train_count,
            world_size=world,
            parameters=parameter_count,
            training_options=vars(args),
            initialization=(
                "explicit_resume"
                if ck
                else "pretrained_weights_fresh_optimizer"
                if args.initialize_from
                else "random_from_scratch_no_weights_loaded"
            ),
            precision="BF16 neural and normalized QK; FP32 geometry/accumulation/AdamW; FP64 training-path geometry; TF32 disabled",
            task=args.task,
            model_name=core.model_name,
            efficiency=efficiency,
            path=(
                "known coordination fixed; linear interpolation from Kabsch-aligned Gaussian noise to centered GT"
                if target_type in ("kabsch_endpoint", "kabsch_velocity")
                else "known coordination fixed at every t; exact centered Gaussian/Haar SO3 marginal"
                if coordinate_only
                else "shared uniform t<0.999; paired conditional MASK and exact centered Gaussian/Haar SO3 marginal"
            ),
            supervision=(
                {
                    "so3_average": "unweighted all-atom SO(3)-averaged endpoint MSE, per-complex averages",
                    "haar_sampled": "unweighted all-atom MSE to one Haar-rotated endpoint, per-complex averages",
                    "linear_velocity": "unweighted all-atom velocity MSE to X1_rotated - X0, per-complex averages",
                    "kabsch_velocity": "per-complex all-atom MSE to GT minus aligned noise, with joint Haar augmentation",
                    "so3_average_velocity": "per-complex all-atom MSE to posterior mean velocity, with joint Haar augmentation",
                    "kabsch_endpoint": "unweighted all-atom MSE to centered GT, per-complex averages",
                }[target_type]
                if coordinate_only
                else "unweighted masked-site CE + unweighted effective-endpoint MSE, per-complex averages"
            ),
            prior=(
                "centered Gaussian aligned to GT during training"
                if target_type.startswith("kabsch")
                else "fresh centered standard Gaussian; no alignment, covariance, or permutation candidates"
            ),
            probability_embedding=(
                "absent; complete coordination encoded in static A/B"
                if coordinate_only
                else "current predicted category probabilities -> directional learned embeddings on MASK sites; end-to-end gradients"
            ),
            gated_fusion=(
                "learned chemistry/geometry gate, initialized at 0.5"
                if coordinate_only
                else "learned per-channel state/geometry sigmoid gates, initialized at 0.5"
            ),
            teacher_version=teacher_version,
            hydrogen_policy=summary.get("hydrogen_policy", "CH folded"),
            linalg_backend=args.linalg_backend,
            allocator_memory_fraction=args.allocator_memory_fraction,
            repair_overlay=summary.get("repair_overlay"),
            repair_ids=summary.get("repair_ids", []),
            disk_plan=dict(free_bytes=free, estimated_bytes=projected, reserve_bytes=reserve),
        )
        (args.out / "config.json").write_text(json.dumps(settings, default=str, indent=2) + "\n")
        print(json.dumps(settings, default=str), flush=True)
    if world > 1:
        dist.barrier()

    validation_data = (
        dataset_cls(args.data, "val", vocabulary=vocabulary) if rank == 0 and args.eval_samples else None
    )
    validation_loader = None
    if validation_data is not None:
        vi = np.random.default_rng(args.seed).permutation(len(validation_data))[: args.eval_samples].tolist()
        vs = TMCBEBudgetBatchSampler(
            [counts[validation_data.keys[i].decode()] for i in vi],
            pair_budget=args.pair_budget,
            triangle_budget=args.triangle_budget,
            max_complexes=args.batch_size,
            max_atoms=max(counts.values()),
            shuffle=False,
        )
        validation_loader = DataLoader(
            Subset(validation_data, vi),
            batch_sampler=vs,
            num_workers=0,
            collate_fn=partial(collator, vocabulary=vocabulary),
        )
        (args.out / "validation_ids.json").write_text(
            json.dumps([validation_data.keys[i].decode() for i in vi], indent=2)
        )
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and not args.fp32)

    def validate():
        if validation_loader is None:
            return {}
        core.eval()
        values = torch.zeros(7, device=device, dtype=torch.float64)
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            torch.manual_seed(args.seed + 900)
            with torch.no_grad():
                for batch in validation_loader:
                    batch = to_device(batch, device)
                    states, x, t, target = validation_state(batch, vocabulary)
                    with torch.autocast(**amp):
                        out = core(model_inputs(batch), states, x, t, ring_metadata=batch["ring_metadata"])
                    if coordinate_only:
                        if direct_velocity and not velocity_ablation:
                            out = {"endpoint": x + (1 - t[:, None, None]) * out["velocity"].float()}
                        validation_loss = fixed_velocity_loss if velocity_ablation else fixed_coordinate_loss
                        mse = validation_loss(out, target, batch["atom_mask"])
                        values[1] += mse.double() * len(t)
                        values[2] += len(t)
                        continue
                    _, ce, mse = loss_parts(out, batch, states, target, vocabulary)
                    active = batch["candidate_mask"] & (states == vocabulary.mask_id)
                    coord = active & (batch["target_states"] != 0)
                    right = out["logits"].argmax(-1) == batch["target_states"]
                    values += torch.stack(
                        (
                            ce.double() * len(t),
                            mse.double() * len(t),
                            t.new_tensor(len(t)).double(),
                            (right & active).sum().double(),
                            active.sum().double(),
                            (right & coord).sum().double(),
                            coord.sum().double(),
                        )
                    )
        core.train()
        if velocity_ablation:
            return dict(
                validation_velocity_mse=float(values[1] / values[2]),
                validation_samples=int(values[2]),
                validation_protocol=teacher_version,
            )
        if coordinate_only:
            protocol = (
                "Kabsch-aligned noise and centered GT endpoint labels"
                if target_type == "kabsch_endpoint"
                else "fixed known coordination and SO(3)-averaged endpoint labels"
            )
            return dict(
                validation_endpoint_mse=float(values[1] / values[2]),
                validation_samples=int(values[2]),
                validation_protocol=protocol,
            )
        return dict(
            validation_ce=float(values[0] / values[2]),
            validation_endpoint_mse=float(values[1] / values[2]),
            validation_masked_accuracy=float(values[3] / values[4].clamp_min(1)),
            validation_coordination_accuracy=float(values[5] / values[6].clamp_min(1)),
            validation_samples=int(values[2]),
            validation_protocol="fixed paired training-state prediction; not ODE generation accuracy",
        )

    def save(periodic):
        rng = dict(
            torch=torch.get_rng_state(),
            numpy=np.random.get_state(),
            python=random.getstate(),
            cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        )
        all_rng = [None] * world
        if world > 1:
            dist.all_gather_object(all_rng, rng)
        else:
            all_rng = [rng]
        if rank == 0:
            path = args.out / (f"step_{step:06d}.pt" if periodic else "recovery.pt")
            temp = path.with_suffix(".tmp")
            size = max(1, parameter_count * 12)
            if shutil.disk_usage(args.out).free < size + 2 * 1024**3:
                raise RuntimeError("Disk reserve would be exhausted by the next checkpoint")
            torch.save(
                dict(
                    architecture_version=core.architecture_version,
                    teacher_version=teacher_version,
                    model_name=core.model_name,
                    task=args.task,
                    step=step,
                    epoch=epoch,
                    next_batch=next_batch,
                    model=core.state_dict(),
                    optimizer=optimizer.state_dict(),
                    model_config=asdict(cfg),
                    states=vocabulary.states,
                    data=str(args.data.resolve()),
                    exclude_sha256=exclude_sha,
                    world_size=world,
                    rng_by_rank=all_rng,
                    training_options=vars(args),
                ),
                temp,
            )
            os.replace(temp, path)
            metrics = validate() if periodic else {}
            metrics.update(step=step, event="checkpoint" if periodic else "recovery")
            print(json.dumps(metrics), flush=True)
            with (args.out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
        if world > 1:
            dist.barrier()

    if ck:
        rng = ck["rng_by_rank"][rank]
        torch.set_rng_state(rng["torch"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], device)
    started = block_start = time.monotonic()
    aggregate = torch.zeros(6, device=device, dtype=torch.float64)
    model.train()
    restoring_loader = ck is not None
    while step < args.max_steps:
        sampler.set_epoch(epoch)
        cursor = next_batch
        # The checkpoint already contains RNG state AFTER this epoch's loader
        # was constructed. Reconstructing the iterator must not consume a
        # second base-seed draw from the model's CPU RNG. Worker preprocessing
        # is deterministic; the sampler owns its own seeded RNG.
        iterator = training_iterator(loader, restoring=restoring_loader)
        restoring_loader = False
        for batch_index, batch in enumerate(iterator):
            if batch_index < cursor:
                continue
            batch = to_device(batch, device)
            states, coordinates, t, target = sample_state(batch, vocabulary)
            if step < args.warmup_steps:
                lr = args.lr * (step + 1) / max(args.warmup_steps, 1)
            else:
                fraction = min(
                    1.0, (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps - 1, 1)
                )
                lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * fraction))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(**amp):
                output = model(
                    model_inputs(batch), states, coordinates, t, ring_metadata=batch["ring_metadata"]
                )
                loss, ce, mse = loss_parts(output, batch, states, target, vocabulary)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            local_count = torch.tensor(len(t), device=device, dtype=torch.float32)
            global_count = local_count.clone()
            if world > 1:
                dist.all_reduce(global_count)
            (loss * (world * local_count / global_count)).backward()
            grad = torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            next_batch = batch_index + 1
            aggregate += torch.stack(
                (
                    loss.detach().double() * local_count,
                    ce.detach().double() * local_count,
                    mse.detach().double() * local_count,
                    local_count.double(),
                    batch["atom_mask"].sum().double(),
                    global_count.double(),
                )
            )
            if step == 1 or step % args.log_every == 0:
                peak = torch.tensor(
                    torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
                    device=device,
                )
                if world > 1:
                    dist.all_reduce(aggregate)
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if rank == 0:
                    elapsed = time.monotonic() - block_start
                    metrics = dict(
                        step=step,
                        epoch=epoch,
                        next_batch=next_batch,
                        loss=float(aggregate[0] / aggregate[3]),
                        posterior_ce=float(aggregate[1] / aggregate[3]),
                        lr=lr,
                        gradient_norm=float(grad),
                        global_complexes=int(global_count),
                        complexes_per_second=float(aggregate[3]) / elapsed,
                        atoms_per_second=float(aggregate[4]) / elapsed,
                        elapsed_seconds=time.monotonic() - started,
                        gpu_peak_MiB=float(peak),
                    )
                    metrics[mse_metric] = float(aggregate[2] / aggregate[3])
                    if coordinate_only:
                        metrics.pop("posterior_ce")
                        metrics["task"] = args.task
                    print(json.dumps(metrics), flush=True)
                    with (args.out / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(metrics) + "\n")
                aggregate.zero_()
                block_start = time.monotonic()
            periodic = step % args.save_every == 0 or step == args.max_steps
            if periodic or (args.recovery_every and step % args.recovery_every == 0):
                save(periodic)
                block_start = time.monotonic()
            if step >= args.max_steps:
                break
        epoch += 1
        next_batch = 0
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
