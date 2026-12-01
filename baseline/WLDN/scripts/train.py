import gc
import json
import pickle
import sys
import time

import numpy as np
import torch
from baseline.WLDN.model.bond_order import data

out = data.OUT
data.OUT = out
from baseline.WLDN.model.bond_order import center_train as ct, rank_train as rt
from baseline.WLDN.model.bond_order.network import Center, Ranker, attach, atom_features, pack_center

torch.set_num_threads(1)
torch.set_float32_matmul_precision("high")


def groups(rows, config, rng):
    cap, budget = config
    ordered = sorted(rows, key=lambda r: len(r["z"]) + rng.uniform(-8, 8))
    blocks, block, width = [], [], 0
    for row in ordered:
        n = len(row["z"])
        if block and (len(block) >= cap or (len(block) + 1) * max(n, width) ** 2 > budget):
            blocks.append(block)
            block, width = [], 0
        block.append(row)
        width = max(width, n)
    if block:
        blocks.append(block)
    rng.shuffle(blocks)
    return blocks


def rank_groups(rows, size, rng):
    ordered = list(rows)
    rng.shuffle(ordered)
    return [ordered[i : i + size] for i in range(0, len(ordered), size)]


def tune(stage, rows, configs, make_blocks, make_model, loss_fn, seed):
    sample = [
        rows[i]
        for i in np.random.default_rng(seed).choice(
            len(rows), min(len(rows), 768 if stage == "center" else 256), replace=False
        )
    ]
    results = []
    for config in configs:
        torch.manual_seed(seed)
        model = make_model()
        opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=True)
        blocks = make_blocks(sample, config, np.random.default_rng(seed))
        try:
            for block in blocks[:2]:
                update(model, opt, block, loss_fn, stage)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for block in blocks:
                update(model, opt, block, loss_fn, stage)
            torch.cuda.synchronize()
            rate = len(sample) / (time.perf_counter() - start)
            entry = dict(
                config=config,
                pairs_s=rate,
                peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                steps=len(blocks),
                pairs=len(sample),
            )
            results.append(entry)
            print("benchmark", stage, entry, flush=True)
        except torch.cuda.OutOfMemoryError:
            print("OOM", stage, config, flush=True)
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()
    (out / (stage + "_benchmark.json")).write_text(json.dumps(results, indent=2))
    return max(results, key=lambda x: x["pairs_s"])["config"]


def update(model, opt, block, loss_fn, stage):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model, block)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5 if stage == "center" else 50)
    opt.step()
    return loss.detach()


def train_stage(stage, rows, configs, blocks, make_model, loss_fn, seed, epochs, validation):
    config = tune(stage, rows, configs, blocks, make_model, loss_fn, seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=True)
    best = None
    for ep in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        acc = torch.zeros((), device="cuda")
        for i, block in enumerate(blocks(rows, config, rng)):
            partial = [block]
            while partial:
                part = partial.pop()
                oom = False
                try:
                    loss = update(model, opt, part, loss_fn, stage)
                    acc += loss * len(part)
                except torch.cuda.OutOfMemoryError:
                    if len(part) == 1:
                        raise
                    oom = True
                if oom:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    mid = len(part) // 2
                    partial.extend((part[mid:], part[:mid]))
            if ep == 1 and i == 0:
                print(stage, "first training update", config, "loss", float(acc) / len(block), flush=True)
        model.eval()
        metric = validation(model)
        loss = float(acc) / len(rows)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        e = ep if stage == "center" else ep + 30
        print(stage, e, loss, metric, "seconds", time.perf_counter() - start, flush=True)
        if best is None or metric > best:
            best = metric
            torch.save(model.state_dict(), out / (stage + ".pt"))
        if e % 10 == 0:
            torch.save(model.state_dict(), out / f"{stage}_epoch{e:03d}.pt")
    return model


def center():
    v, rows, lut = ct.load()
    rows = [attach(r, v, lut) for r in rows if r["split"] != "test"]
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]

    def loss(model, block):
        g, t = pack_center(block, "cuda", v)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = model(g)
        s = s.float()
        mask = g[-1][:, :, None] & g[-1][:, None, :]
        mask &= ~torch.eye(mask.shape[1], device="cuda", dtype=torch.bool)
        old = (g[-2] % ((len(v) + 1) * 4)) // 4
        pos = (t != old) & (t < len(v)) & mask
        return (
            (torch.nn.functional.softplus(s).sum(-1) * mask).sum()
            - (s.gather(-1, t.clamp_max(len(v) - 1).unsqueeze(-1)).squeeze(-1) * pos).sum()
        ) / len(block)

    def validate(model):
        p = ct.propose(model, val, v, "cuda")
        return sum(set(map(tuple, r["gold"])).issubset(map(tuple, p[r["id"]][0])) for r in val)

    m = train_stage(
        "center",
        train,
        [(20, 105000), (32, 180000), (48, 260000), (64, 400000)],
        groups,
        lambda: Center(train[0]["center_x"].shape[1], v).cuda(),
        loss,
        37,
        30,
        validate,
    )
    m.load_state_dict(torch.load(out / "center.pt", weights_only=True))
    with (out / "proposals.pkl").open("wb") as f:
        pickle.dump(ct.propose(m, rows, v, "cuda"), f)


def rank():
    v, rows, _ = ct.load()
    rows = [r for r in rows if r["split"] != "test"]
    with (out / "proposals.pkl").open("rb") as f:
        proposals = pickle.load(f)
    bank = rt.build_banks(rows, proposals, out / "train_val_banks.pkl")
    enc = rt.encode_split(rows, bank, v)
    train = [r for r in rows if r["split"] == "train" and len(bank[r["id"]][0]) > 1]
    val = [r for r in rows if r["split"] == "val"]

    def loss(model, block):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = rt.score(model, [enc[r["id"]] for r in block])
        return torch.stack([s.logsumexp(0) - s[0] for s in scores]).mean()

    def validate(model):
        report = rt.evaluate(model, val, bank, enc)
        return (report["bond_order_top1"], report["binary_top1"])

    train_stage(
        "ranker",
        train,
        [4, 8, 16, 32],
        rank_groups,
        lambda: Ranker(atom_features(train[0], True).shape[1], v).cuda(),
        loss,
        41,
        20,
        validate,
    )


if __name__ == "__main__":
    {"center": center, "rank": rank}[sys.argv[1]]()
