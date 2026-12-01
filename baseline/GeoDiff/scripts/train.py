#!/usr/bin/env python3
"""Explicit-H GeoDiff training, exact original splits, sample-exposure budget.

Benchmark mode runs disposable updates and never writes a model checkpoint.
"""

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
import math
from pathlib import Path
import random
import shutil
import signal
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from baseline.GeoDiff.model.data import GeoDiffDataset, collate_geodiff
from baseline.GeoDiff.model.efficiency import (
    PreparedGeoDiffDataset,
    GeoDiffObjective,
    make_adam,
    rank_partition,
    microbatches,
    epoch_global_batches,
    pin_condition,
    move_condition,
)
from baseline.GeoDiff.model.network import GeoDiffTMC, GeoDiffConfig


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        numpy=np.random.get_state(),
        python=random.getstate(),
    )


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=ROOT / "data/geometry_cache")
    p.add_argument("--budget", type=Path, default=ROOT / "configs/geodiff_budget.json")
    p.add_argument("--global-batch", type=int, default=288)
    p.add_argument("--microbatch", type=int, default=96)
    p.add_argument("--pair-budget", type=int, default=900000)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--mode", choices=["baseline", "optimized"], default="optimized")
    p.add_argument("--benchmark-updates", type=int, default=0)
    p.add_argument("--benchmark-warmup", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=20261115)
    p.add_argument("--save-every-epochs", type=int, default=10)
    p.add_argument("--recovery-every", type=int, default=1000)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if (
        args.global_batch < world
        or min(args.microbatch, args.pair_budget, args.lr, args.save_every_epochs) <= 0
    ):
        raise ValueError("Invalid batching/training configuration")
    torch.set_num_threads(2)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Atomic GPU scatter is used for throughput; deterministic mode is used in
    # the separate equivalence tests. Numerical drift is checked there.
    torch.use_deterministic_algorithms(False)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
    args.out.mkdir(parents=True, exist_ok=True)
    budget = json.loads(args.budget.read_text())
    target_samples = int(budget["total_sample_presentations"])
    train = PreparedGeoDiffDataset(args.cache, "train") if args.mode == "optimized" else GeoDiffDataset()
    val = (
        PreparedGeoDiffDataset(args.cache, "val") if args.mode == "optimized" else GeoDiffDataset(split="val")
    )
    if train.split_sha256 != budget["split_sha256"]:
        raise ValueError("Original 3D split mismatch")
    counts = json.loads((args.cache / "atom_counts.json").read_text())
    sizes = [counts[k] for k in train.keys]
    val_sizes = [counts[k] for k in val.keys]
    torch.manual_seed(args.seed)
    core = GeoDiffTMC().to(device)
    objective = GeoDiffObjective(core)
    optimizer = make_adam(objective.parameters(), lr=args.lr, fused=args.mode == "optimized")
    model = (
        DDP(objective, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
        if world > 1
        else objective
    )
    torch.manual_seed(args.seed + rank + 1)
    np.random.seed(args.seed + rank + 1)
    random.seed(args.seed + rank + 1)
    step = seen = epoch = next_batch = 0
    best = float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        assert (
            ck["architecture_version"] == core.architecture_version
            and ck["split_sha256"] == train.split_sha256
        )
        assert ck["target_samples"] == target_samples and ck["world_size"] == world
        for k in ("global_batch", "microbatch", "pair_budget", "precision", "seed", "lr", "min_lr"):
            assert ck["options"][k] == getattr(args, k), f"Resume changed {k}"
        core.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        step, seen, epoch, next_batch, best = [ck[k] for k in ("step", "seen", "epoch", "next_batch", "best")]
        restore_rng(ck["rng"][rank])
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config = dict(
        options=options,
        architecture_version=core.architecture_version,
        model_config=asdict(core.config),
        parameters=sum(q.numel() for q in core.parameters()),
        world_size=world,
        split_sha256=train.split_sha256,
        splits={s: len(PreparedGeoDiffDataset(args.cache, s)) for s in ("train", "val", "test")},
        target_samples=target_samples,
        source_budget=budget,
        optimizer="Adam beta=(0.95,0.999), no weight decay",
        lr_schedule="1% sample warmup, then cosine 3e-4 -> 3e-5 by sample presentations",
        gradient_clip=30000.0,
        loss="All-atom mean of 2*global coordinate-score squared error + 5*local error",
        validation="Full validation fixed noise/t by microbatch, atom-weighted; not free-generation accuracy",
        checkpoint_policy="every 10 completed epochs, best validation, recovery every 1000 updates, final",
        total_exposure_epochs=target_samples / len(train),
        test_used_for_training_or_selection=False,
    )
    if rank == 0:
        atomic_json(args.out / "config.json", config)
    stop = [False]

    def request_stop(*_):
        stop[0] = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    pool = ThreadPoolExecutor(max_workers=1) if args.mode == "optimized" else None

    def prepare(dataset, indices, ds_sizes):
        chunks = microbatches(indices, ds_sizes, args.microbatch, args.pair_budget)
        out = []
        for ids in chunks:
            c, x = collate_geodiff([dataset[i] for i in ids])
            if args.mode == "optimized":
                c, x = pin_condition(c), x.pin_memory()
            out.append((c, x))
        return out

    def save(name):
        if args.benchmark_updates:
            return
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, rng_state())
        else:
            states = [rng_state()]
        if rank == 0:
            if shutil.disk_usage(args.out).free < 3 * 2**30:
                raise RuntimeError("Less than 3 GiB free; refusing checkpoint write")
            payload = dict(
                architecture_version=core.architecture_version,
                model_config=asdict(core.config),
                model=core.state_dict(),
                optimizer=optimizer.state_dict(),
                step=step,
                seen=seen,
                epoch=epoch,
                next_batch=next_batch,
                best=best,
                rng=states,
                world_size=world,
                split_sha256=train.split_sha256,
                target_samples=target_samples,
                options=options,
            )
            tmp = args.out / (name + ".tmp")
            torch.save(payload, tmp)
            tmp.replace(args.out / name)
        if world > 1:
            dist.barrier()

    @torch.no_grad()
    def evaluate():
        objective.eval()
        stats = torch.zeros(7, device=device, dtype=torch.float64)
        ordered = sorted(range(len(val)), key=val_sizes.__getitem__)
        local_ids = ordered[rank::world]
        chunks = microbatches(local_ids, val_sizes, args.microbatch, args.pair_budget)
        for k, ids in enumerate(chunks):
            c, x = collate_geodiff([val[i] for i in ids])
            c = move_condition(c, device)
            x = x.to(device)
            gen = torch.Generator(device=device).manual_seed(args.seed + 800000 + rank * 10000 + k)
            t = torch.randint(5000, (len(ids),), device=device, generator=gen)
            noise = torch.randn(x.shape, device=device, generator=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                o = objective(c, x, t, noise)
            h = c.elements == 1
            stats += torch.stack(
                [
                    o["per_atom"].sum(),
                    o["local_loss"] * len(x),
                    o["global_loss"] * len(x),
                    o["per_atom"][h].sum(),
                    h.sum(),
                    torch.tensor(len(x), device=device),
                    torch.tensor(len(ids), device=device),
                ]
            ).double()
        if world > 1:
            dist.all_reduce(stats)
        assert int(stats[6]) == len(val) and torch.isfinite(stats).all()
        result = dict(
            validation_loss=float(stats[0] / stats[5]),
            validation_local_loss=float(stats[1] / stats[5]),
            validation_global_loss=float(stats[2] / stats[5]),
            validation_hydrogen_loss=float(stats[3] / stats[4]),
            validation_heavy_loss=float((stats[0] - stats[3]) / (stats[5] - stats[4])),
            validation_complexes=int(stats[6]),
        )
        objective.train()
        return result

    started = time.perf_counter()
    bench = []
    epoch_stats = torch.zeros(5, device=device, dtype=torch.float64)
    window_start = time.perf_counter()
    window_samples = 0
    try:
        while seen < target_samples:
            remaining_in_epoch = min(len(train), target_samples - epoch * len(train))
            batches = epoch_global_batches(
                len(train), args.global_batch, epoch, args.seed, remaining_in_epoch
            )
            if next_batch >= len(batches):
                epoch += 1
                next_batch = 0
                continue

            def local_prepare(k):
                ids = rank_partition(batches[k], sizes, world)[rank]
                return prepare(train, ids, sizes)

            future = pool.submit(local_prepare, next_batch) if pool else None
            for bi in range(next_batch, len(batches)):
                if not rank_partition(batches[bi], sizes, world)[rank]:
                    raise ValueError("Empty DDP rank in final batch")
                torch.cuda.synchronize()
                start = time.perf_counter()
                packed = future.result() if future else local_prepare(bi)
                wait = time.perf_counter() - start
                if pool:
                    future = pool.submit(local_prepare, bi + 1) if bi + 1 < len(batches) else None
                warmup = max(1, int(target_samples * 0.01))
                if seen < warmup:
                    lr = args.lr * max(1, seen + len(batches[bi])) / warmup
                else:
                    fraction = (seen - warmup) / max(1, target_samples - warmup)
                    lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * fraction))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                denominator = sum(sizes[i] for i in batches[bi])
                fw = bw = transfer = 0.0
                local_stats = torch.zeros(5, device=device, dtype=torch.float64)
                for k, (c, x) in enumerate(packed):
                    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    events[0].record()
                    c = move_condition(c, device)
                    x = x.to(device, non_blocking=True)
                    events[1].record()
                    sync = model.no_sync() if world > 1 and k < len(packed) - 1 else nullcontext()
                    with sync:
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                            o = model(c, x)
                            loss = o["loss"] * (world * len(x) / denominator)
                        events[2].record()
                        loss.backward()
                        events[3].record()
                    h = c.elements == 1
                    local_stats += torch.stack(
                        [
                            o["per_atom"].detach().sum(),
                            o["per_atom"][h].detach().sum(),
                            h.sum(),
                            torch.tensor(len(x), device=device),
                            torch.tensor(len(c.ids), device=device),
                        ]
                    ).double()
                    torch.cuda.synchronize()
                    transfer += events[0].elapsed_time(events[1])
                    fw += events[1].elapsed_time(events[2])
                    bw += events[2].elapsed_time(events[3])
                    del c, x, o, loss
                opt_start = time.perf_counter()
                grad = torch.nn.utils.clip_grad_norm_(core.parameters(), 30000.0, error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                opt_ms = (time.perf_counter() - opt_start) * 1000
                if not torch.isfinite(local_stats).all():
                    raise FloatingPointError("Nonfinite training loss")
                step += 1
                seen += len(batches[bi])
                next_batch = bi + 1
                elapsed = time.perf_counter() - start
                epoch_stats += local_stats
                window_samples += len(batches[bi])
                if args.benchmark_updates:
                    v = torch.tensor(
                        [
                            elapsed,
                            wait,
                            transfer,
                            fw,
                            bw,
                            opt_ms,
                            torch.cuda.max_memory_allocated() / 2**30,
                            torch.cuda.max_memory_reserved() / 2**30,
                        ],
                        device=device,
                        dtype=torch.float64,
                    )
                    if world > 1:
                        dist.all_reduce(v, op=dist.ReduceOp.MAX)
                    vals = v.tolist()
                    if step > args.benchmark_warmup:
                        bench.append(
                            dict(
                                step=step,
                                seconds=vals[0],
                                data_wait_seconds=vals[1],
                                h2d_ms=vals[2],
                                forward_ms=vals[3],
                                backward_and_ddp_ms=vals[4],
                                optimizer_ms=vals[5],
                                peak_allocated_gib=vals[6],
                                peak_reserved_gib=vals[7],
                                samples=len(batches[bi]),
                            )
                        )
                    if step == args.benchmark_warmup:
                        torch.cuda.reset_peak_memory_stats()
                    if step >= args.benchmark_warmup + args.benchmark_updates:
                        # Parameters must still agree across ranks despite embedding projections.
                        flat = torch.cat([q.detach().flatten() for q in core.parameters()])
                        ref = flat.clone()
                        if world > 1:
                            dist.broadcast(ref, src=0)
                        delta = (flat - ref).abs().max()
                        if world > 1:
                            dist.all_reduce(delta, op=dist.ReduceOp.MAX)
                        assert float(delta) < 1e-6, float(delta)
                        summary = dict(
                            passed=True,
                            mode=args.mode,
                            precision=args.precision,
                            global_batch=args.global_batch,
                            microbatch=args.microbatch,
                            pair_budget=args.pair_budget,
                            world_size=world,
                            complexes_per_second=sum(q["samples"] for q in bench)
                            / sum(q["seconds"] for q in bench),
                            mean_seconds=statistics.mean(q["seconds"] for q in bench),
                            peak_allocated_gib=max(q["peak_allocated_gib"] for q in bench),
                            peak_reserved_gib=max(q["peak_reserved_gib"] for q in bench),
                            mean_phases={
                                k: statistics.mean(q[k] for q in bench)
                                for k in [
                                    "data_wait_seconds",
                                    "h2d_ms",
                                    "forward_ms",
                                    "backward_and_ddp_ms",
                                    "optimizer_ms",
                                ]
                            },
                            max_ddp_parameter_difference=float(delta),
                            updates_discarded=True,
                            rows=bench,
                        )
                        if rank == 0:
                            atomic_json(args.out / "benchmark.json", summary)
                            print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
                        return
                if step == 1 or step % 20 == 0:
                    stats = epoch_stats.clone()
                    if world > 1:
                        dist.all_reduce(stats)
                    status = dict(
                        state="training",
                        step=step,
                        epoch=epoch + 1,
                        batch=next_batch,
                        batches_in_epoch=len(batches),
                        seen_samples=seen,
                        target_samples=target_samples,
                        completed_exposure_epochs=seen / len(train),
                        train_loss=float(stats[0] / stats[3]),
                        train_hydrogen_loss=float(stats[1] / stats[2]),
                        train_heavy_loss=float((stats[0] - stats[1]) / (stats[3] - stats[2])),
                        lr=lr,
                        gradient_norm=float(grad),
                        complexes_per_second=window_samples / (time.perf_counter() - window_start),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        elapsed_seconds=time.perf_counter() - started,
                    )
                    if rank == 0:
                        atomic_json(args.out / "status.json", status)
                        with (args.out / "metrics.jsonl").open("a") as f:
                            f.write(json.dumps(status) + "\n")
                        print(json.dumps(status), flush=True)
                    window_start = time.perf_counter()
                    window_samples = 0
                stop_tensor = torch.tensor(int(stop[0]), device=device)
                if world > 1:
                    dist.all_reduce(stop_tensor, op=dist.ReduceOp.MAX)
                if bool(stop_tensor):
                    save("recovery.pt")
                    if rank == 0:
                        atomic_json(args.out / "stopped.json", dict(step=step, seen=seen, reason="signal"))
                    return
                if args.recovery_every and step % args.recovery_every == 0:
                    save("recovery.pt")
            if not args.benchmark_updates:
                evaluation = evaluate()
                evaluation.update(epoch=epoch + 1, step=step, seen_samples=seen, event="validation")
                if rank == 0:
                    with (args.out / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(evaluation) + "\n")
                    atomic_json(args.out / "validation_latest.json", evaluation)
                    print(json.dumps(evaluation), flush=True)
                if evaluation["validation_loss"] < best:
                    best = evaluation["validation_loss"]
                    save("best.pt")
                if (epoch + 1) % args.save_every_epochs == 0:
                    save(f"epoch_{epoch + 1:03}.pt")
            epoch += 1
            next_batch = 0
            epoch_stats.zero_()
            window_start = time.perf_counter()
            window_samples = 0
        save("final.pt")
        save("last.pt")
        if rank == 0:
            atomic_json(
                args.out / "training_complete.json",
                dict(
                    step=step,
                    seen_samples=seen,
                    target_samples=target_samples,
                    epochs=seen / len(train),
                    best_validation_loss=best,
                ),
            )
    finally:
        if pool:
            pool.shutdown(wait=True)
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
