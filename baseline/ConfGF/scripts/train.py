#!/usr/bin/env python3
"""Official ConfGF objective/Adam/scheduler; exact full-H splits, DDP and prefetch."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import random
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from baseline.ConfGF.model.data import ConfGFDataset, collate_confgf
from baseline.ConfGF.model.efficiency import (
    PreparedConfGFDataset,
    collate_prepared,
    transfer,
    split_microbatches,
    partition,
    gradients_finite,
    ScaleInvariantAdam,
)
from baseline.ConfGF.model.network import ConfGFTMC
from baseline.ConfGF.model.calibrated import CalibratedConfGFTMC, model_from_checkpoint
from baseline.ConfGF.model.metrics import noise_loss_statistics, summarize_noise_statistics


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        numpy=np.random.get_state(),
        python=random.getstate(),
    )


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=ROOT / "data/geometry_cache")
    p.add_argument("--costs", type=Path, default=ROOT / "data/geometry_cache/graph_costs.json")
    p.add_argument("--global-batch", type=int, default=768)
    p.add_argument("--microbatch", type=int, default=256)
    p.add_argument("--edge-budget", type=int, default=300000)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--recovery-every", type=int, default=500)
    p.add_argument("--benchmark-steps", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--benchmark-validation", action="store_true")
    p.add_argument("--mode", choices=["baseline", "optimized"], default="optimized")
    weights = p.add_mutually_exclusive_group()
    weights.add_argument("--resume", type=Path)
    weights.add_argument(
        "--initialization",
        type=Path,
        help="Untrained calibrated v2 initialization; starts a fresh ordinary Adam",
    )
    args = p.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if (
        min(args.global_batch, args.microbatch, args.edge_budget, args.epochs, args.save_every, args.lr) <= 0
        or args.global_batch < world
    ):
        raise ValueError("Invalid training options")
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))
    args.out.mkdir(parents=True, exist_ok=True)
    if rank == 0 and not args.resume and (args.out / "config.json").exists():
        raise FileExistsError("Fresh training requires a new output directory; existing run preserved")
    meta = json.loads(args.costs.read_text())
    cls = PreparedConfGFDataset if args.mode == "optimized" else ConfGFDataset
    train = cls(args.cache, "train") if args.mode == "optimized" else cls(split="train")
    val = cls(args.cache, "val") if args.mode == "optimized" else cls(split="val")
    assert train.split_sha256 == val.split_sha256 == meta["split_sha256"]
    costs = [meta["rows"][k]["edges"] for k in train.keys]
    val_costs = [meta["rows"][k]["edges"] for k in val.keys]
    assert max(costs + val_costs) <= args.edge_budget
    torch.manual_seed(args.seed)
    ck = (
        torch.load(args.resume or args.initialization, map_location="cpu", weights_only=False)
        if args.resume or args.initialization
        else None
    )
    if args.initialization:
        assert ck["architecture_version"] == CalibratedConfGFTMC.architecture_version
        assert ck["trained"] is False and ck["optimizer_steps"] == 0, "Initialization must be untrained"
        assert (
            ck["calibration"]["split"] == "train" and ck["calibration"]["split_sha256"] == train.split_sha256
        )
        assert set(ck["calibration"]["ids"]).issubset(set(train.keys)), "Calibration must use training IDs"
    core = (model_from_checkpoint(ck) if ck is not None else ConfGFTMC()).to(device)
    calibrated = isinstance(core, CalibratedConfGFTMC)
    calibration = ck.get("calibration") if ck is not None else None
    if calibrated and not core._calibration_ready:
        raise ValueError("Calibrated model is not initialized")
    optimizer = (torch.optim.Adam if calibrated else ScaleInvariantAdam)(
        core.parameters(), lr=args.lr, fused=args.mode == "optimized"
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.6, patience=10)
    model = (
        DDP(core, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
        if world > 1
        else core
    )
    torch.manual_seed(args.seed + rank + 1)
    random.seed(args.seed + rank + 1)
    np.random.seed(args.seed + rank + 1)
    epoch = step = seen = next_batch = 0
    best = float("inf")
    epoch_stats = torch.zeros(2, dtype=torch.float64, device=device)
    if args.resume:
        assert (
            ck["architecture_version"] == core.architecture_version
            and ck["split_sha256"] == train.split_sha256
        )
        assert ck["world_size"] == world
        for k in ["global_batch", "microbatch", "edge_budget", "epochs", "seed", "lr", "mode"]:
            assert ck["options"][k] == getattr(args, k), f"Resume mismatch: {k}"
        core.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        epoch, step, seen, next_batch, best = [ck[k] for k in ("epoch", "step", "seen", "next_batch", "best")]
        state = ck["rng"][rank]
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state(state["cuda"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        epoch_stats.copy_(ck["epoch_stats"][rank].to(device))
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config = dict(
        options=options,
        world_size=world,
        model_config=asdict(core.config),
        architecture_version=core.architecture_version,
        parameters=sum(p.numel() for p in core.parameters()),
        split_sha256=train.split_sha256,
        splits=dict(
            train=len(train),
            val=len(val),
            test=len(cls(args.cache, "test") if args.mode == "optimized" else cls(split="test")),
        ),
        precision="fp32 (TF32 disabled)",
        optimizer=(
            "standard Adam, betas=(0.9,0.999), eps=1e-8, weight_decay=0; no gradient clipping"
            if calibrated
            else "legacy ScaleInvariantAdam, g/epsilon scale=1e-8"
        ),
        calibration=calibration,
        scheduler="ReduceLROnPlateau factor=0.6 patience=10 (official implementation)",
        loss="sum directed-edge DSM per complex, mean complexes; all H explicit",
        validation="full validation every epoch, fixed level/noise per validation chunk; molecule-weighted",
        noise_monitor="same validation draws for model/zero-score; all 50 levels and five 10-level bins; ratio=sum model loss / sum zero loss",
        checkpoint_policy="best, last each epoch, epoch every 10, recovery every 500 updates; optimizer/scheduler/RNG included",
        test_used_for_training_or_selection=False,
        total_sample_presentations=args.epochs * len(train),
    )
    if rank == 0:
        write_json(args.out / "config.json", config)
        snapshot = args.out / "source_snapshot"
        snapshot.mkdir(exist_ok=True)
        sources = [
            "baseline/ConfGF/scripts/train.py",
            "baseline/ConfGF/model/network.py",
            "baseline/ConfGF/model/efficiency.py",
            "baseline/ConfGF/model/data.py",
            "baseline/GeoDiff/model/data.py",
            "baseline/GeoDiff/model/efficiency.py",
            "baseline/ConfGF/scripts/configs/confgf_tmc_fullH.json",
            "baseline/ConfGF/model/calibrated.py",
            "baseline/ConfGF/model/calibration.py",
            "baseline/ConfGF/model/metrics.py",
            "baseline/ConfGF/scripts/configs/confgf_tmc_fullH_calibrated.json",
        ]
        for file in sources:
            dest = snapshot / file
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / file, dest)
        write_json(
            args.out / "source_hashes.json",
            {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sources},
        )
    stop = [False]

    def request_stop(*_):
        stop[0] = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    pool = ThreadPoolExecutor(max_workers=1) if args.mode == "optimized" else None

    def pack(ds, indices, weights):
        output = []
        for ids in split_microbatches(indices, weights, args.microbatch, args.edge_budget):
            c, x = (collate_prepared if args.mode == "optimized" else collate_confgf)([ds[i] for i in ids])
            if pool:
                c, x = transfer(c, pin=True), x.pin_memory()
            output.append((c, x))
        return output

    def save(name):
        if args.benchmark_steps:
            return
        state = dict(rng=rng_state(), stats=epoch_stats.cpu())
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, state)
        else:
            states = [state]
        enough = torch.tensor(int(shutil.disk_usage(args.out).free > 1024**3), device=device)
        if world > 1:
            dist.all_reduce(enough, op=dist.ReduceOp.MIN)
        if not bool(enough):
            raise RuntimeError("Insufficient checkpoint disk space")
        if rank == 0:
            ck = dict(
                architecture_version=core.architecture_version,
                model_config=asdict(core.config),
                model=core.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                epoch=epoch,
                step=step,
                seen=seen,
                next_batch=next_batch,
                best=best,
                rng=[s["rng"] for s in states],
                epoch_stats=[s["stats"] for s in states],
                world_size=world,
                split_sha256=train.split_sha256,
                options=options,
                calibration=calibration,
            )
            temp = args.out / (name + ".tmp")
            torch.save(ck, temp)
            temp.replace(args.out / name)
        if world > 1:
            dist.barrier()

    @torch.no_grad()
    def evaluate():
        started = time.perf_counter()
        core.eval()
        stats = torch.zeros(2, device=device, dtype=torch.float64)
        noise_stats = torch.zeros((len(core.sigmas), 3), device=device, dtype=torch.float64)
        indices = partition(list(range(len(val))), val_costs, world)[rank]
        chunks = split_microbatches(indices, val_costs, args.microbatch, args.edge_budget)
        for k, ids in enumerate(chunks):
            c, x = (collate_prepared if pool else collate_confgf)([val[i] for i in ids])
            c = transfer(c, device)
            x = x.to(device)
            gen = torch.Generator(device=device).manual_seed(args.seed + 800000 + rank * 10000 + k)
            o = core(c, x, generator=gen)
            stats[0] += o["per_complex"].double().sum()
            stats[1] += len(ids)
            noise_stats += noise_loss_statistics(o, c, core.sigmas, core.config.anneal_power)
        if world > 1:
            dist.all_reduce(stats)
            dist.all_reduce(noise_stats)
        assert int(stats[1]) == len(val) and torch.isfinite(stats).all()
        assert int(noise_stats[:, 2].sum()) == len(val) and torch.isfinite(noise_stats).all()
        noise = summarize_noise_statistics(noise_stats, core.sigmas)
        core.train()
        return dict(
            validation_loss=float(stats[0] / stats[1]),
            validation_complexes=int(stats[1]),
            validation_seconds=time.perf_counter() - started,
            validation_zero_score_loss=noise["overall"]["zero_score_loss"],
            validation_loss_to_zero_ratio=noise["overall"]["loss_to_zero_ratio"],
            noise_bins=noise["noise_bins"],
            noise_levels=noise["noise_levels"],
        )

    def log(value):
        if rank == 0:
            with (args.out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(value) + "\n")
            print(json.dumps({k: v for k, v in value.items() if k != "noise_levels"}), flush=True)

    started = time.perf_counter()
    window_start = started
    window_samples = 0
    bench = []
    try:
        if not args.resume and not args.benchmark_steps:
            initial = evaluate()
            initial.update(event="initial_validation", epoch=0, step=0)
            if rank == 0:
                write_json(args.out / "validation_initial.json", initial)
            log(initial)
            window_start = time.perf_counter()
        while epoch < args.epochs:
            order = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(order)
            batches = [order[k : k + args.global_batch] for k in range(0, len(order), args.global_batch)]
            if len(batches[-1]) < world:
                batches[-2].extend(batches.pop())

            def local_pack(k):
                return pack(train, partition(batches[k], costs, world)[rank], costs)

            future = pool.submit(local_pack, next_batch) if pool and next_batch < len(batches) else None
            for bi in range(next_batch, len(batches)):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                packed = future.result() if future else local_pack(bi)
                wait = time.perf_counter() - begin
                future = pool.submit(local_pack, bi + 1) if pool and bi + 1 < len(batches) else None
                optimizer.zero_grad(set_to_none=True)
                stats = torch.zeros(2, device=device, dtype=torch.float64)
                for k, (c, x) in enumerate(packed):
                    c = transfer(c, device)
                    x = x.to(device, non_blocking=True)
                    sync = model.no_sync() if world > 1 and k + 1 < len(packed) else nullcontext()
                    with sync:
                        o = model(c, x)
                        (o["loss"] * (world * len(c.ids) / len(batches[bi]))).backward()
                    stats[0] += o["per_complex"].detach().double().sum()
                    stats[1] += len(c.ids)
                finite = gradients_finite(core) & torch.isfinite(stats).all()
                finite = finite.to(torch.int32)
                if world > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not bool(finite):
                    raise FloatingPointError("Nonfinite loss/gradient; no optimizer update")
                optimizer.step()
                if step < 3 or step % 100 == 0:
                    ok = (
                        torch.stack([torch.isfinite(s["exp_avg_sq"]).all() for s in optimizer.state.values()])
                        .all()
                        .int()
                    )
                    if world > 1:
                        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                    if not bool(ok):
                        raise FloatingPointError("Nonfinite Adam state")
                step += 1
                next_batch = bi + 1
                seen += len(batches[bi])
                epoch_stats += stats
                window_samples += len(batches[bi])
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                if args.benchmark_steps:
                    v = torch.tensor(
                        [
                            elapsed,
                            wait,
                            torch.cuda.max_memory_allocated() / 2**30,
                            torch.cuda.max_memory_reserved() / 2**30,
                        ],
                        device=device,
                        dtype=torch.float64,
                    )
                    if world > 1:
                        dist.all_reduce(v, op=dist.ReduceOp.MAX)
                    if step > args.warmup_steps:
                        bench.append(
                            dict(
                                seconds=float(v[0]),
                                data_wait_seconds=float(v[1]),
                                peak_allocated_gib=float(v[2]),
                                peak_reserved_gib=float(v[3]),
                                samples=len(batches[bi]),
                            )
                        )
                    if step == args.warmup_steps:
                        torch.cuda.reset_peak_memory_stats()
                    if step >= args.warmup_steps + args.benchmark_steps:
                        flat = torch.cat([p.detach().flatten() for p in core.parameters()])
                        reference = flat.clone()
                        if world > 1:
                            dist.broadcast(reference, src=0)
                        delta = (flat - reference).abs().max()
                        if world > 1:
                            dist.all_reduce(delta, op=dist.ReduceOp.MAX)
                        assert float(delta) < 1e-6, float(delta)
                        result = dict(
                            passed=True,
                            mode=args.mode,
                            global_batch=args.global_batch,
                            microbatch=args.microbatch,
                            edge_budget=args.edge_budget,
                            world_size=world,
                            complexes_per_second=sum(r["samples"] for r in bench)
                            / sum(r["seconds"] for r in bench),
                            mean_data_wait_seconds=sum(r["data_wait_seconds"] for r in bench) / len(bench),
                            peak_allocated_gib=max(r["peak_allocated_gib"] for r in bench),
                            peak_reserved_gib=max(r["peak_reserved_gib"] for r in bench),
                            max_ddp_parameter_difference=float(delta),
                            updates_discarded=True,
                            rows=bench,
                        )
                        if args.benchmark_validation:
                            result.update(evaluate())
                        if rank == 0:
                            write_json(args.out / "benchmark.json", result)
                            log({k: v for k, v in result.items() if k != "rows"})
                        return
                if step == 1 or step % 20 == 0:
                    reduced = epoch_stats.clone()
                    if world > 1:
                        dist.all_reduce(reduced)
                    status = dict(
                        state="training",
                        epoch=epoch + 1,
                        step=step,
                        batch=next_batch,
                        batches_in_epoch=len(batches),
                        seen_samples=seen,
                        completed_epochs=seen / len(train),
                        train_loss=float(reduced[0] / reduced[1]),
                        lr=optimizer.param_groups[0]["lr"],
                        complexes_per_second=window_samples / (time.perf_counter() - window_start),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        elapsed_seconds=time.perf_counter() - started,
                    )
                    if rank == 0:
                        write_json(args.out / "status.json", status)
                    log(status)
                    window_start = time.perf_counter()
                    window_samples = 0
                stop_tensor = torch.tensor(int(stop[0]), device=device)
                if world > 1:
                    dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
                if bool(stop_tensor):
                    save("recovery.pt")
                    if rank == 0:
                        write_json(args.out / "stopped.json", dict(epoch=epoch, step=step, reason="signal"))
                    return
                if args.recovery_every and step % args.recovery_every == 0:
                    save("recovery.pt")
                del o, c, x, packed
            metrics = evaluate()
            metrics.update(event="validation", epoch=epoch + 1, step=step, seen_samples=seen)
            reduced = epoch_stats.clone()
            if world > 1:
                dist.all_reduce(reduced)
            metrics["train_loss"] = float(reduced[0] / reduced[1])
            log(metrics)
            scheduler.step(metrics["validation_loss"])
            improved = metrics["validation_loss"] < best
            if improved:
                best = metrics["validation_loss"]
            epoch += 1
            next_batch = 0
            epoch_stats.zero_()
            if rank == 0:
                write_json(args.out / "validation_latest.json", metrics)
            if improved:
                save("best.pt")
            if epoch % args.save_every == 0:
                save(f"epoch_{epoch:03}.pt")
            save("last.pt")
            window_start = time.perf_counter()
            window_samples = 0
        if rank == 0:
            done = dict(
                state="complete",
                epochs=epoch,
                step=step,
                seen_samples=seen,
                best_validation_loss=best,
                elapsed_seconds=time.perf_counter() - started,
            )
            write_json(args.out / "training_complete.json", done)
            write_json(args.out / "status.json", done)
            log(done)
    finally:
        if pool:
            pool.shutdown(wait=True)
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
