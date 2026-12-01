import json, pickle
import numpy as np
import torch
from .data import OUT, invert
from .network import attach, Center, pack_center


def load():
    with (OUT / "data.pkl").open("rb") as f:
        v, rows = pickle.load(f)
    lut = np.full(1000, len(v), np.int16)
    lut[v] = np.arange(len(v))
    return v, rows, lut


def batches(rows, rng=None):
    ordered = sorted(rows, key=lambda r: len(r["z"]) + (rng.uniform(-8, 8) if rng else 0))
    groups = []
    group = []
    for r in ordered:
        if group and (
            len(group) == 20 or (len(group) + 1) * max(len(r["z"]), len(group[-1]["z"])) ** 2 > 105000
        ):
            groups.append(group)
            group = []
        group.append(r)
    if group:
        groups.append(group)
    if rng:
        rng.shuffle(groups)
    return groups


def propose(model, rows, v, device):
    output = {}
    with torch.no_grad():
        for block in batches(rows):
            g, _ = pack_center(block, device, v, with_targets=False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = model(g)
            for k, r in enumerate(block):
                n = len(r["z"])
                a = r["source_code"]
                i, j = np.triu_indices(n, 1)
                logits = s[k, :n, :n].float().cpu().numpy()[i, j]
                current = a[i, j]
                logits[current[:, None] == np.array(v)[None, :]] = -np.inf
                best = np.argsort(-logits.ravel(), kind="stable")[:16]
                q, c = np.divmod(best, len(v))
                keep = np.isfinite(logits[q, c])
                q = q[keep]
                c = c[keep]
                output[r["id"]] = (np.stack((i[q], j[q], np.array(v)[c]), 1).astype("i2"), logits[q, c])
    return output


def main():
    v, rows, lut = load()
    rows = [attach(r, v, lut) for r in rows if r["split"] != "test"]
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    rng = np.random.default_rng(37)
    torch.manual_seed(37)
    device = "cuda"
    model = Center(train[0]["center_x"].shape[1], v).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    best = -1
    for ep in range(1, 8):
        total = 0.0
        model.train()
        for block in batches(train, rng):
            g, target = pack_center(block, device, v)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(g)
            scores = scores.float()
            pair = g[-1][:, :, None] & g[-1][:, None, :]
            m = pair.size(1)
            pair &= ~torch.eye(m, device=device, dtype=torch.bool)
            old = (g[-2] % ((len(v) + 1) * 4)) // 4
            # Independent BCE on all ordered pairs/classes; unchanged pairs have all-zero labels.
            positive = (target != old) & (target < len(v)) & pair
            loss = (
                (torch.nn.functional.softplus(scores).sum(-1) * pair).sum()
                - scores.gather(-1, target.clamp_max(len(v) - 1).unsqueeze(-1)).squeeze(-1)[positive].sum()
            ) / len(block)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            total += float(loss.detach()) * len(block)
        model.eval()
        p = propose(model, val, v, device)
        hits = sum(set(map(tuple, r["gold"])).issubset(map(tuple, p[r["id"]][0])) for r in val)
        print(
            ep,
            "avg_loss",
            total / len(train),
            "validation all true edits in top16",
            hits,
            len(val),
            flush=True,
        )
        if hits > best:
            best = hits
            torch.save(model.state_dict(), OUT / "center.pt")
            (OUT / "center.json").write_text(
                json.dumps(dict(epoch=ep, recall_count=hits, pairs=len(val), hidden=300, depth=3))
            )
    model.load_state_dict(torch.load(OUT / "center.pt", weights_only=True))
    model.eval()
    output = propose(model, rows, v, device)
    with (OUT / "proposals.pkl").open("wb") as f:
        pickle.dump(output, f)


if __name__ == "__main__":
    main()
