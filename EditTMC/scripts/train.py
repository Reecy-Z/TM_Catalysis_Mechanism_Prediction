"""Train EditTMC on verified trajectories from the training split."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from EditTMC.model import EditSequenceFlow
from EditTMC.model.causal_graph_edit_sequence import CausalGraphEditSequence
from EditTMC.model.runtime.connectivity_velocity_batches import epoch_batches, rank_groups
from EditTMC.model.runtime.edit_sequence_batches import load_edit_training_cache, pack_cached_batch


class TrainingObjective(torch.nn.Module):
    def __init__(
        self, layers=2, heads=4, width=128, causal_prefix=False, current_graph=False, reactant_geometry=False
    ):
        super().__init__()
        model = CausalGraphEditSequence if current_graph else EditSequenceFlow
        kwargs = {"reactant_geometry": reactant_geometry} if current_graph else {}
        self.network = model(layers=layers, heads=heads, width=width, causal_prefix=causal_prefix, **kwargs)

    def forward(self, inputs, targets):
        return self.network.loss(inputs, targets)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def update(model, optimizer, groups, rng, device, scale):
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for i, group in enumerate(groups):
        inputs, targets = pack_cached_batch(group, rng, device)
        with model.no_sync() if i + 1 < len(groups) else nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(inputs, targets)
            (loss * (scale * len(group))).backward()
        total += loss.detach() * len(group)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    dist.all_reduce(total)
    return total.item(), grad.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", "--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--decoder-layers", type=int, default=8)
    parser.add_argument("--decoder-heads", type=int, default=8)
    parser.add_argument("--decoder-width", type=int, default=256)
    parser.add_argument(
        "--causal-prefix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train next-edit prediction from teacher-forced legal prefixes",
    )
    parser.add_argument(
        "--current-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Encode each replayed draft with the EditTMC AC embedder",
    )
    parser.add_argument(
        "--reactant-geometry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Condition edit predictions on fixed R geometry",
    )
    parser.add_argument(
        "--per-rank-pair-budget",
        type=int,
        default=195000,
        help="Padded atom-pair budget per microbatch during gradient accumulation",
    )
    parser.add_argument("--pause-after", type=int, help="Save and exit after this epoch, for later resume")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.reactant_geometry and not args.current_graph:
        parser.error("--reactant-geometry requires --current-graph")
    if args.current_graph and not args.causal_prefix:
        parser.error("--current-graph requires --causal-prefix")
    if args.decoder_layers < 1:
        parser.error("--decoder-layers must be positive")
    if args.per_rank_pair_budget < 1:
        parser.error("--per-rank-pair-budget must be positive")
    if args.decoder_width < 2 or args.decoder_heads < 1 or args.decoder_width % args.decoder_heads:
        parser.error("--decoder-width must be at least 2 and divisible by the positive --decoder-heads")
    if args.pause_after is not None and not 1 <= args.pause_after < args.epochs:
        parser.error("--pause-after must be between 1 and the penultimate epoch")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("nccl")
    batch_size, budget, window, micro_limit = 1152, args.per_rank_pair_budget, 2304, 64
    seed, lr = 20261125, 3e-4
    manifest_digest = hashlib.sha256((args.cache / "manifest.json").read_bytes()).hexdigest()
    if rank == 0:
        args.run.mkdir(parents=True, exist_ok=True)
        args.checkpoints.mkdir(parents=True, exist_ok=True)
        lock = (args.checkpoints / "train.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume is None and (
            any(args.checkpoints.glob("*.pt")) or (args.run / "metrics.jsonl").exists()
        ):
            raise ValueError("Existing run requires an explicit resume checkpoint or a new run directory")
    torch.manual_seed(seed)
    rows = load_edit_training_cache(args.cache)
    if any(("ac" in r) != args.current_graph for r in rows):
        raise ValueError("Training cache does not match per-prefix graph configuration")
    if any(("r_distance" in r["inputs"]) != args.reactant_geometry for r in rows):
        raise ValueError("Training cache does not match R geometry configuration")
    rows.sort(key=lambda r: r["id"])
    indices = list(range(len(rows)))
    tail = len(rows) % batch_size
    if len(rows) < world or 0 < tail < world:
        raise ValueError("Final global batch must supply data to every DDP rank")
    module = TrainingObjective(
        layers=args.decoder_layers,
        heads=args.decoder_heads,
        width=args.decoder_width,
        causal_prefix=args.causal_prefix,
        current_graph=args.current_graph,
        reactant_geometry=args.reactant_geometry,
    ).to(device)
    model = DistributedDataParallel(
        module, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    config = dict(
        architecture="edit_sequence_flow",
        encoder=asdict(module.network.reactant_encoder.config),
        decoder=dict(width=args.decoder_width, heads=args.decoder_heads, layers=len(module.network.blocks)),
        packed_triangles=True,
        initialization="random",
        seed=seed,
        batch_size=batch_size,
        per_rank_pair_budget=budget,
        per_rank_micro_limit=micro_limit,
        window=window,
        world_size=world,
        optimizer="fused AdamW",
        lr=lr,
        lr_schedule="constant",
        weight_decay=0.01,
        grad_clip=1.0,
        precision="bf16",
        pairs=len(rows),
        cache_sha256=manifest_digest,
        order_sampling="uniform per pair per epoch",
    )
    first_epoch = 1
    if args.causal_prefix:
        config.update(architecture="causal_edit_sequence")
        config["decoder"]["causal_prefix"] = True
    if args.current_graph:
        config.update(architecture="causal_graph_edit_sequence")
    if args.reactant_geometry:
        config["decoder"]["reactant_geometry"] = True
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_config = saved["config"].copy()
        encoder = saved_config["encoder"].copy()
        # Earlier checkpoints stored the six EditTMC encoder options with a shorter prefix.
        for name in config["encoder"]:
            if name.startswith("edittmc_"):
                legacy_name = "bc_" + name.removeprefix("edittmc_")
                if legacy_name in encoder:
                    if name in encoder:
                        raise ValueError(f"Duplicate encoder option in checkpoint: {name}")
                    encoder[name] = encoder.pop(legacy_name)
        saved_config["encoder"] = encoder
        if saved_config != config:
            raise ValueError("Checkpoint training configuration differs")
        module.network.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first_epoch = saved["epoch"] + 1
        del saved
    last_epoch = args.pause_after or args.epochs
    if first_epoch > last_epoch:
        raise ValueError("Resume checkpoint is already at or beyond the requested stopping epoch")
    steps = math.ceil(len(rows) / batch_size)
    status_path = args.run / "status.json"
    if rank == 0:
        write_json(
            args.run / "protocol.json",
            dict(
                **config,
                epochs=args.epochs,
                save_every=args.save_every,
                cache=str(args.cache.resolve()),
                train_only=True,
                pause_after=args.pause_after,
            ),
        )
        print(f"Starting epoch {first_epoch}, {len(rows)} pairs, {steps} updates/epoch", flush=True)
    dist.barrier()
    for epoch in range(first_epoch, last_epoch + 1):
        batches = epoch_batches(rows, indices, batch_size, seed + epoch, window)
        stream_seed = seed + (epoch * world + rank) * 1009
        torch.manual_seed(stream_seed)
        rng = random.Random(stream_seed)
        start = time.monotonic()
        loss_sum = 0.0
        seen = 0
        for step, batch in enumerate(batches, 1):
            groups = rank_groups(rows, batch, rank, world, budget, micro_limit)
            value, grad = update(model, optimizer, groups, rng, device, world / len(batch))
            loss_sum += value
            seen += len(batch)
            if rank == 0 and (step in (1, steps) or step % 5 == 0):
                metrics = dict(
                    epoch=epoch,
                    step=step,
                    steps_per_epoch=steps,
                    global_step=(epoch - 1) * steps + step,
                    batch_loss=value / len(batch),
                    mean_epoch_loss=loss_sum / seen,
                    grad_norm_before_clip=grad,
                    pairs_processed=seen,
                    elapsed_epoch_s=round(time.monotonic() - start, 2),
                )
                write_json(status_path, dict(status="training", **metrics))
                print(json.dumps(metrics), flush=True)
        if rank == 0:
            if seen != len(rows):
                raise RuntimeError("Epoch coverage incomplete")
            with (args.run / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(metrics) + "\n")
            if epoch % args.save_every == 0 or epoch == last_epoch:
                path = args.checkpoints / f"epoch_{epoch:03d}.pt"
                tmp = path.with_suffix(".tmp")
                torch.save(
                    dict(
                        config=config,
                        epoch=epoch,
                        global_step=epoch * steps,
                        model=module.network.state_dict(),
                        optimizer=optimizer.state_dict(),
                    ),
                    tmp,
                )
                tmp.replace(path)
                print(f"Saved {path}", flush=True)
        dist.barrier()
    if rank == 0:
        if args.pause_after is None:
            write_json(status_path, dict(status="complete", **metrics))
        else:
            write_json(status_path, dict(status="paused", resume_checkpoint=str(path.resolve()), **metrics))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
