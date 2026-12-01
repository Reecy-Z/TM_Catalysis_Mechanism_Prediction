"""Evaluate greedy-first Top-5 using distinct binary product graphs."""

import argparse
import gzip
import json
import pickle
from pathlib import Path
import igraph as ig


def canonical_key(g):
    nodes = list(g)
    ix = {n: i for i, n in enumerate(nodes)}
    labels = [("node", g.nodes[n]["label"]) for n in nodes]
    edges = []
    for a, b, d in g.edges(data=True):
        i = len(labels)
        labels.append(("edge", d["role"]))
        edges.extend([(ix[a], i), (ix[b], i)])
    palette = {v: i for i, v in enumerate(sorted(set(labels)))}
    graph = ig.Graph(n=len(labels), edges=edges)
    graph.vs["label"] = labels
    c = graph.permute_vertices(graph.canonical_permutation(color=[palette[v] for v in labels]))
    return tuple(c.vs["label"]), tuple(sorted(tuple(sorted(e)) for e in c.get_edgelist()))


def evaluate(data, checkpoint, output, device):
    import torch
    from baseline.G2S.model.g2s_tmc_metrics import binary_graph
    from baseline.G2S.model.g2s_author_data import collate, deserialize
    from baseline.G2S.model.g2s_author_runtime import make_model

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vocab = json.loads((data / "vocab.json").read_text())
    inv = {i: t for t, i in vocab.items()}
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    spec = ck["config"]["source_manifest"]
    net = make_model(vocab, spec["node_dim"], spec["edge_dim"])
    net.load_state_dict(ck["model"])
    del ck
    net.to(device).eval()
    with gzip.open(data / "rows.pkl.gz", "rb") as stream:
        rows = sorted(
            (r for r in pickle.load(stream) if r["split"] == "test"),
            key=lambda r: (len(r["source_tokens"]), r["id"]),
        )

    def key(tokens):
        if "_EOS" not in tokens:
            return None
        try:
            s = deserialize(tokens)
        except (AssertionError, ValueError, IndexError, KeyError, RuntimeError):
            return None
        return canonical_key(binary_graph(s))

    with torch.inference_mode(), output.open("x", buffering=1) as f:

        def process(gr):
            inp = collate(gr, vocab, device, targets=False)
            greedy = net.predict_step(inp, len(gr), 1, 1, 1.0, 1, 1024)["predictions"]
            beams = net.predict_step(inp, len(gr), 30, 30, 1.0, 1, 1024)
            for row, g, bb, ss in zip(gr, greedy, beams["predictions"], beams["scores"]):
                gt = [inv[t] for t in g[0].tolist()]
                keys = [key(gt)]
                cand = [gt]
                for score, b in sorted(zip(ss, bb), key=lambda x: -float(x[0])):
                    ts = [inv[t] for t in b.tolist()]
                    k = key(ts)
                    if k is None or k in keys:
                        continue
                    keys.append(k)
                    cand.append(ts)
                    if len(keys) == 5:
                        break
                target = canonical_key(binary_graph(deserialize(row["tokens"])))
                f.write(
                    json.dumps(
                        dict(
                            id=row["id"],
                            rank=keys.index(target) + 1 if target in keys else 0,
                            candidates=cand,
                        )
                    )
                    + "\n"
                )

        def batch(gr):
            try:
                process(gr)
                return
            except torch.cuda.OutOfMemoryError:
                if len(gr) == 1:
                    raise
            torch.cuda.empty_cache()
            n = len(gr) // 2
            batch(gr[:n])
            batch(gr[n:])

        for pos in range(0, len(rows), 8):
            batch(rows[pos : pos + 8])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    evaluate(args.data, args.checkpoint, args.output, args.device)
