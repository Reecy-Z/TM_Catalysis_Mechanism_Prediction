"""Candidate ranking with the authors' tied WL encoder and one WL-difference update."""

import json
import pickle
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import torch
from .data import OUT, invert
from .network import Ranker, atom_features, arrays
from .center_train import load
from .candidates import modify, graph_key, build_banks

sys.path.insert(0, str(OUT))
import wldn_compress


def encode(item):
    r, (edits, priors), vocab = item
    lut = np.full(1000, len(vocab), int)
    lut[vocab] = np.arange(len(vocab))
    inv = lut[invert(np.array(vocab))].tolist() + [len(vocab)]
    atoms, index = np.unique(atom_features(r, True), axis=0, return_inverse=True)
    bonds = r["source"].copy()
    bonds[:, 2] = 4 * lut[bonds[:, 2]] + r["ring"]
    typed = []
    for edits_g in edits:
        e = edits_g.copy()
        e[:, 2] = lut[e[:, 2]]
        typed.append(e.tolist())
    tape = wldn_compress.compress(index.tolist(), bonds.tolist(), typed, inv, len(inv))
    return r["id"], (atoms, tape, priors)


def encode_split(rows, banks, vocab):
    with Pool(18) as pool:
        return dict(pool.imap_unordered(encode, ((r, banks[r["id"]], vocab) for r in rows), chunksize=6))


def pack(items, device):
    atoms = []
    layers = [[] for _ in range(4)]
    diff = [[], []]
    pooled = [[], [], []]
    counts = np.zeros(7, int)
    scores = []
    sizes = []
    for x, tape, priors in items:
        ops, pa, pb, group, nodes, mult = tape
        atoms.append(x)
        # counts: input, WL1, WL2, WL3, difference, last WL, candidates.
        for k, ((s, i, j, b), inp, out) in enumerate(zip(ops, (0, 1, 2, 4), (1, 2, 3, 5))):
            layers[k].append((s + counts[inp], i + counts[inp], j + counts[out], b))
        diff[0].append(pa + counts[3])
        diff[1].append(pb + counts[3])
        pooled[0].append(group + counts[6])
        pooled[1].append(nodes + counts[5])
        pooled[2].append(mult)
        counts += np.array([len(x), *[len(op[0]) for op in ops[:3]], len(pa), len(ops[3][0]), len(priors)])
        scores.append(priors)
        sizes.append(len(priors))

    def indices(parts):
        return arrays(np.concatenate(parts), device, torch.long)

    return (
        arrays(np.concatenate(atoms), device),
        [tuple(indices(a) for a in zip(*op)) for op in layers],
        [indices(a) for a in diff],
        [indices(a) for a in pooled],
        arrays(np.concatenate(scores), device),
        sizes,
    )


def score(model, items):
    x, ops, (a, b), (group, idx, mult), prior, sizes = pack(items, "cuda")
    h = model.wl.input(x).relu()
    for stage, (self_idx, src, dst, ty) in enumerate(ops):
        if stage == 3:
            h = h[a] - h[b]
            nei, bond, join = model.nei, model.bond, model.join
        else:
            nei, bond, join = model.wl.nei, model.wl.bond, model.wl.join
        message = (nei(h)[src] + bond(model.wl.basis)[ty]).relu()
        own = h[self_idx]
        agg = torch.zeros_like(own).index_add_(0, dst, message)
        h = join(torch.cat((own, agg), 1)).relu()
    pooled = h.new_zeros(len(prior), h.shape[1]).index_add_(0, group, h[idx] * mult[:, None].to(h.dtype))
    return (model.out(model.hidden(pooled).relu()).flatten().float() + prior).split(sizes)


def graph_hits(r, edits):
    pred = modify(r, edits)
    tar = r["target"]
    if len(pred) != len(tar):
        return False, False

    def binary(edges):
        e = edges.copy()
        e[:, 2] = 100
        return e

    same_binary = graph_key(r["z"], binary(pred)) == graph_key(r["z"], binary(tar))
    typed = same_binary and graph_key(r["z"], pred) == graph_key(r["z"], tar)
    return same_binary, typed


@torch.no_grad()
def evaluate(rank, rows, bank, encoded, filename=None):
    rank.eval()
    n = len(rows)
    binary = typed = 0
    out = []
    for r in rows:
        seq, priors = bank[r["id"]]
        top = None
        b = t = False
        if len(seq):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = score(rank, [encoded[r["id"]]])[0]
            if not torch.isfinite(logits).all():
                raise RuntimeError("Nonfinite candidate score")
            top = seq[int(logits.argmax())]
            b, t = graph_hits(r, top)
        binary += b
        typed += t
        if filename:
            out.append(
                dict(
                    id=r["id"],
                    candidates=len(seq),
                    binary_top1=b,
                    bond_order_top1=t,
                    predicted_edits=None if top is None else top.tolist(),
                )
            )
    if filename:
        with filename.open("w") as f:
            for row in out:
                f.write(json.dumps(row) + "\n")
    return dict(pairs=n, binary_top1=int(binary), bond_order_top1=int(typed))


def main():
    torch.manual_seed(41)
    rng = np.random.default_rng(41)
    torch.set_float32_matmul_precision("high")
    v, rows, lut = load()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    with (OUT / "proposals.pkl").open("rb") as f:
        proposals = pickle.load(f)
    bank = build_banks(train + val, proposals, OUT / "train_val_banks.pkl")
    enc = encode_split(train + val, bank, v)
    rank = Ranker(atom_features(train[0], True).shape[1], v).cuda()
    opt = torch.optim.Adam(rank.parameters(), lr=0.001)
    eligible = [r for r in train if len(bank[r["id"]][0]) > 1]
    best = (-1, -1)
    print(
        "ranker",
        len(eligible),
        "informative training cases;",
        len(train) - len(eligible),
        "positive-only",
        flush=True,
    )
    history = []
    for epoch in range(1, 7):
        rng.shuffle(eligible)
        rank.train()
        loss_sum = 0
        for start in range(0, len(eligible), 4):
            block = eligible[start : start + 4]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = score(rank, [enc[r["id"]] for r in block])
            loss = torch.stack([s.logsumexp(0) - s[0] for s in scores]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rank.parameters(), 50)
            opt.step()
            loss_sum += float(loss.detach()) * len(block)
        metrics = evaluate(rank, val, bank, enc)
        h = dict(epoch=epoch, loss=loss_sum / len(eligible), **metrics)
        history.append(h)
        print(h, flush=True)
        (OUT / "rank_history.json").write_text(json.dumps(history, indent=2))
        key = metrics["bond_order_top1"], metrics["binary_top1"]
        if key > best:
            best = key
            torch.save(rank.state_dict(), OUT / "ranker.pt")
            (OUT / "ranker.json").write_text(json.dumps(h))
    # Test is decoded only after selecting both checkpoints on validation.
    from .network import Center, attach
    from .center_train import propose

    test = [attach(r, v, lut) for r in rows if r["split"] == "test"]
    center = Center(test[0]["center_x"].shape[1], v).cuda()
    center.load_state_dict(torch.load(OUT / "center.pt", weights_only=True))
    center.eval()
    test_bank = build_banks(test, propose(center, test, v, "cuda"), OUT / "test_bank.pkl")
    test_enc = encode_split(test, test_bank, v)
    rank.load_state_dict(torch.load(OUT / "ranker.pt", weights_only=True))
    report = evaluate(rank, test, test_bank, test_enc, OUT / "test_predictions.jsonl")
    report.update(
        center=json.loads((OUT / "center.json").read_text()),
        ranker=json.loads((OUT / "ranker.json").read_text()),
        split="test",
        empty=sum(not len(b[0]) for b in test_bank.values()),
    )
    print("TEST", report, flush=True)
    (OUT / "test_metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
