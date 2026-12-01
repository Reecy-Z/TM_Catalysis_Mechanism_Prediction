import csv
import gzip
import json
from pathlib import Path
import numpy as np
import torch

import argparse
from baseline.WLDN.scripts.train import ct, rt, Center, Ranker, atom_features, attach


def key(r, edges):
    binary = edges.copy()
    binary[:, 2] = 100
    return rt.graph_key(r["z"], binary)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranker", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--center", type=Path, help="Generate proposals from a trained center predictor")
    source.add_argument("--candidate-bank", type=Path, help="Reuse center proposals and priors (JSONL.gz)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    vocab, rows, lut = ct.load()
    test = [r for r in rows if r["split"] == "test"]
    if args.center:
        for row in test:
            attach(row, vocab, lut)
        center = Center(test[0]["center_x"].shape[1], vocab).cuda().eval()
        center.load_state_dict(torch.load(args.center, weights_only=True))
        proposals = ct.propose(center, test, vocab, "cuda")
        # The ranker recreates atom features from each source graph.
        for r in test:
            for k in ("source_code", "edge_code", "idx_t", "center_x", "rank_x"):
                del r[k]
    if args.candidate_bank:
        test_ids = {r["id"] for r in test}
        bank = {}
        with gzip.open(args.candidate_bank, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key_id = row["id"]
                if key_id not in test_ids:
                    continue
                if key_id in bank or len(row["edits"]) != len(row["priors"]):
                    raise ValueError(f"Invalid candidate bank entry for {key_id}")
                edits = [np.asarray(e, dtype=np.int16).reshape(-1, 3) for e in row["edits"]]
                bank[key_id] = (edits, np.asarray(row["priors"], dtype=np.float32))
        if test_ids != bank.keys():
            raise ValueError("Candidate bank does not cover every selected test pair")
    else:
        bank = rt.build_banks(test, proposals, dest / "test_bank.pkl")
    enc = rt.encode_split(test, bank, vocab)
    model = Ranker(atom_features(test[0], True).shape[1], vocab).cuda().eval()
    model.load_state_dict(torch.load(args.ranker, weights_only=True))
    results = []
    with (dest / "predictions.jsonl").open("w") as f:
        for r in test:
            edits = bank[r["id"]][0]
            target = key(r, r["target"])
            seen = set()
            candidates = []
            rank = 0
            if edits:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    scores = rt.score(model, [enc[r["id"]]])[0].float().cpu().numpy()
                assert len(scores) == len(edits) and np.isfinite(scores).all()
                for ix in np.argsort(-scores, kind="stable"):
                    event = edits[ix]
                    graph = key(r, rt.modify(r, event))
                    if graph in seen:
                        continue
                    seen.add(graph)
                    candidates.append(dict(score=float(scores[ix]), edits=event.tolist()))
                    if graph == target:
                        rank = len(seen)
                    if len(seen) == 5:
                        break
            results.append(rank)
            f.write(
                json.dumps(dict(id=r["id"], raw_candidates=len(edits), top=candidates)) + "\n"
            )
    counts = [sum(0 < v <= k for v in results) for k in range(1, 6)]
    with (dest / "summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["k", "hits", "pairs", "accuracy_percent"])
        for k, n in enumerate(counts, 1):
            w.writerow([k, n, len(results), round(100 * n / len(results), 4)])
    print(counts, flush=True)


if __name__ == "__main__":
    main()
