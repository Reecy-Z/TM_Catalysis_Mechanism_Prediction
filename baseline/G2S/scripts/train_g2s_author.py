#!/usr/bin/env python3
"""Author G2S/OpenNMT execution, strict split isolation and gated full training.

Noam/AdamW/initialization/loss/gradient accumulation follow upstream. Only
batching and I/O are external. The input/output representation is documented
in g2s_author_data; this is NOT a claim of reproducing FlowER's organic dataset.
"""

import os, sys, json, gzip, pickle, random, time, argparse, hashlib, subprocess
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from baseline.G2S.model.g2s_author_runtime import make_model
from baseline.G2S.model.g2s_author_data import collate, deserialize
from baseline.G2S.model.g2s_tmc_metrics import binary_graph, electronic_graph, summarize
from EditTMC.model.connectivity_rl_state import ConnectionDraft
from EditTMC.model.runtime.connectivity_endpoint_equivalence import endpoint_graph, equivalent_graphs


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def save(path, model, opt, sched, epoch, step, config):
    tmp = Path(str(path) + ".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            epoch=epoch,
            step=step,
            config=config,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),
        ),
        tmp,
    )
    tmp.replace(path)


def batches(rows, budget, seed):
    # Upstream-supported tokens_sum rule: padded source + target lengths.
    # Random bucket order; no sample removal or target-dependent inference.
    rng = random.Random(seed)
    ordered = list(rows)
    rng.shuffle(ordered)
    result = []
    for start in range(0, len(ordered), 256):
        bucket = sorted(
            ordered[start : start + 256], key=lambda r: len(r["source_tokens"]) + len(r["target"])
        )
        group = []
        ms = mt = 0
        for r in bucket:
            ns = max(ms, len(r["source_tokens"]))
            nt = max(mt, len(r["target"]) + 1)
            if group and (ns + nt) * (len(group) + 1) > budget:
                result.append(group)
                group = []
                ns = len(r["source_tokens"])
                nt = len(r["target"]) + 1
            group.append(r)
            ms = ns
            mt = nt
        if group:
            result.append(group)
    rng.shuffle(result)
    return result


def score(tokens, source, target):
    r = {
        k: False
        for k in [
            "syntax_valid",
            "atom_conserved",
            "charge_conserved",
            "electrons_conserved",
            "unit_decode_valid",
            "equivalent_graph_match",
            "equivalent_graph_and_units_match",
            "equivalent_complete_be_match",
        ]
    }
    if "_EOS" not in tokens:
        return dict(r, error="no_EOS")
    try:
        p = deserialize(tokens)
    except Exception as e:
        return dict(r, error=str(e))
    r.update(
        syntax_valid=True,
        atom_conserved=Counter(p.symbols) == Counter(source.symbols),
        charge_conserved=p.charge == source.charge,
        electrons_conserved=p.electron_total() == source.electron_total(),
    )
    if not r["atom_conserved"]:
        return r
    r["equivalent_graph_match"] = equivalent_graphs(binary_graph(p), binary_graph(target))
    r["equivalent_complete_be_match"] = p.charge == target.charge and equivalent_graphs(
        electronic_graph(p), electronic_graph(target)
    )
    try:
        pg = endpoint_graph(ConnectionDraft.from_source(p))
        tg = endpoint_graph(ConnectionDraft.from_source(target))
        r["unit_decode_valid"] = True
        r["equivalent_graph_and_units_match"] = equivalent_graphs(pg, tg)
    except Exception as e:
        r["unit_error"] = str(e)
    return r


@torch.inference_mode()
def evaluate(model, rows, records, vocab, device, out, free=True, beam_size=1):
    model.eval()
    tokens_by_id = {i: t for t, i in vocab.items()}
    loss = correct = nt = 0
    for group in batches(rows, 4096, 0):
        b = collate(group, vocab, device)
        l, a = model(b)
        n = int((b.tgt_token_ids != vocab["_PAD"]).sum())
        loss += l.item() * n
        correct += a.item() * n
        nt += n
    result = dict(
        pairs=len(rows), teacher_nll=loss / nt, teacher_token_accuracy=correct / nt, beam_size=beam_size
    )
    predictions = []
    if free:
        # Source-only inference batching and fixed maximum length, no P lengths.
        ordered = sorted(rows, key=lambda r: len(r["graph"]["fnode"]))
        for start in range(0, len(ordered), 8):
            group = ordered[start : start + 8]
            b = collate(group, vocab, device, targets=False)
            generated = model.predict_step(b, len(group), beam_size, beam_size, 1.0, 1, 1024)["predictions"]
            for row, beams in zip(group, generated):
                ts = [tokens_by_id[int(i)] for i in beams[0].cpu().tolist()]
                # Author search retains EOS. Forced termination without EOS is
                # a failure; never append an invented termination token.
                rec = records[row["id"]]
                item = dict(id=row["id"], tokens=ts, **score(ts, rec["R"], rec["P"]))
                if beam_size > 1:
                    candidates = []
                    for beam in beams:
                        bt = [tokens_by_id[int(i)] for i in beam.cpu().tolist()]
                        candidates.append(dict(tokens=bt, **score(bt, rec["R"], rec["P"])))
                    item["candidates"] = candidates
                    item["top5_graph_units"] = any(x["equivalent_graph_and_units_match"] for x in candidates)
                predictions.append(item)
        result.update(summarize(predictions))
        if beam_size > 1:
            n = sum(x["top5_graph_units"] for x in predictions)
            result["top5_graph_units"] = dict(correct=n, accuracy=n / len(predictions))
        with open(str(out) + ".jsonl", "w") as f:
            for p in predictions:
                f.write(json.dumps(p) + "\n")
    write_json(Path(str(out) + ".json"), result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "fit", "full"], required=True)
    p.add_argument("--data", required=True, help="Prepared G2S dataset directory")
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--token-budget", type=int, default=4096)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--warmup", type=int, default=8000)
    p.add_argument("--lr-factor", type=float, default=4.0)
    p.add_argument(
        "--teacher-validation-only",
        action="store_true",
        help="Use teacher-forced validation and save every 10 epochs; skip generated validation/test.",
    )
    p.add_argument("--resume-completed-epoch", type=Path)
    p.add_argument("--fast-fp32", action="store_true", help="Allow TF32 matmul and fused AdamW.")
    p.add_argument("--auto-full-run")
    a = p.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "last.pt").exists():
        raise RuntimeError("Fresh-start runner refuses to overwrite an existing run")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = a.fast_fp32
    torch.backends.cudnn.allow_tf32 = a.fast_fp32
    data = Path(a.data).resolve()
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["failures"]:
        raise ValueError("Prepared dataset contains failed conversions")
    with gzip.open(data / "rows.pkl.gz", "rb") as f:
        rows = pickle.load(f)
    vocab = json.loads((data / "vocab.json").read_text())
    if manifest.get("source_format") == "real_split_lmdb":
        import csv, lmdb, zlib
        from EditTMC.model.runtime.conservative_graph_data import endpoint_state
        from baseline.G2S.scripts.prepare_edittmc import digest

        db = Path(manifest["source"]) / "pairs.lmdb"
        assert digest(db) == manifest["source_sha256"]
        assert digest(Path(manifest["split_file"])) == manifest["splits_sha256"]
        assert digest(data / "splits.csv") == manifest["prepared_split_sha256"]
        with (data / "splits.csv").open() as stream:
            split_rows = list(csv.DictReader(stream))
        assert len(rows) == len(split_rows) == manifest["retained"]
        assert all(r["source"] == "real" for r in split_rows)
        assert {(r["id"], r["split"]) for r in rows} == {(r["id"], r["split"]) for r in split_rows}
        env = lmdb.open(str(db), readonly=True, lock=False, subdir=False, max_dbs=8)
        pair_db = env.open_db(b"pairs")

        class Records:
            def __getitem__(self, ident):
                with env.begin(db=pair_db) as txn:
                    record = json.loads(zlib.decompress(txn.get(ident.encode())))
                return dict(R=endpoint_state(record["reactant"])[0], P=endpoint_state(record["product"])[0])

        records = Records()
    else:
        raise ValueError("Prepare the literature split with prepare_edittmc first")
    training = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "val"]
    if a.mode == "fit":
        training = random.Random(20261031).sample(sorted(training, key=lambda r: r["id"]), 64)
    if a.mode == "smoke":
        training = random.Random(42).sample(training, 4)
        validation = random.Random(42).sample(validation, 2)
    write_json(run / "training_ids.json", [r["id"] for r in training])
    model = make_model(vocab, manifest["node_dim"], manifest["edge_dim"]).to(a.device)
    from utils.train_utils import NoamLR

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=a.lr_factor,
        betas=(0.9, 0.998),
        eps=1e-9,
        weight_decay=0.0,
        fused=True if a.fast_fp32 else None,
    )
    sched = NoamLR(opt, 256, a.warmup)
    config = dict(
        vars(a),
        parameters=sum(p.numel() for p in model.parameters()),
        precision="FP32; TF32 disabled",
        source_manifest=manifest,
        model_args=vars(model.args),
        criterion="author token-mean cross entropy",
        gradient_accumulation="sum microbatch losses as upstream train.py; clip norm 20",
        selection="validation equivalent graph+coordination units beam5 Top1; greedy also reported; test never used",
        search_patch="inference only: reorder beam decoder cache every step, verified by prefix rescoring",
        small_fit_gate="at least 60/64 equivalent graph+units and at least 60/64 complete BE; fresh full model",
        graph2smiles_commit=subprocess.check_output(
            ["git", "-C", str(ROOT / "baseline/G2S/model/graph2smiles_upstream"), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        opennmt_commit=subprocess.check_output(
            ["git", "-C", str(ROOT / "baseline/G2S/model/opennmt_py_1_2_0"), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    config["resume_completed_epoch"] = str(a.resume_completed_epoch) if a.resume_completed_epoch else None
    if a.teacher_validation_only:
        config["selection"] = "teacher-forced validation only; checkpoints every ten epochs"
    if a.fast_fp32:
        config["precision"] = "FP32 parameters with TF32 matmul and fused AdamW"
    write_json(run / "config.json", config)
    hashes = {}
    for pattern in [
        "baseline/G2S/model/g2s_author*.py",
        "baseline/G2S/scripts/*g2s_author*.py",
        "baseline/G2S/model/graph2smiles_upstream/models/*.py",
        "baseline/G2S/model/opennmt_py_1_2_0/onmt/decoders/*.py",
        "baseline/G2S/model/opennmt_py_1_2_0/onmt/modules/*.py",
    ]:
        for f in ROOT.glob(pattern):
            hashes[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    write_json(run / "source_hashes.json", hashes)
    if a.mode == "smoke":
        model.train()
        batch = collate(training, vocab, a.device)
        loss, accuracy = model(batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite smoke loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0, error_if_nonfinite=True)
        param = model.output_layer.weight
        before = param.detach().clone()
        opt.step()
        sched.step()
        if torch.equal(before, param) or not torch.isfinite(param).all():
            raise RuntimeError("Smoke optimizer step did not produce a finite parameter update")
        val = evaluate(model, validation, records, vocab, a.device, run / "smoke_validation")
        if not np.isfinite(val["teacher_nll"]) or val["pairs"] != len(validation):
            raise RuntimeError("Incomplete validation smoke evaluation")
        for row in validation:
            ref = records[row["id"]]
            if not score(row["tokens"] + ["_EOS"], ref["R"], ref["P"])["equivalent_complete_be_match"]:
                raise ValueError("Reference product failed the scoring round trip")
        report = dict(
            mode="smoke",
            device=a.device,
            optimizer_steps=1,
            train_pairs=len(training),
            training_nll=loss.item(),
            gradient_norm=float(norm),
            training_token_accuracy=accuracy.item(),
            validation_pairs=len(validation),
            validation_nll=val["teacher_nll"],
            validation_greedy_predictions=val["pairs"],
            test_pairs_evaluated=0,
            source_split_sha256=manifest["splits_sha256"],
            passed=True,
        )
        write_json(run / "completion.json", report)
        print(json.dumps(report), flush=True)
        return
    step = 0
    accum = 0
    metrics = []
    start = time.time()
    passed = False
    best = -1
    epoch = 0
    if a.resume_completed_epoch:
        ck = torch.load(a.resume_completed_epoch, map_location="cpu", weights_only=False)
        assert (
            ck["config"]["source_manifest"] == manifest and ck["config"]["model_args"] == config["model_args"]
        )
        assert 0 < ck["epoch"] < a.epochs and a.mode == "full"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        # Loading restores old group flags. Fused AdamW keeps its step tensor on device.
        if a.fast_fp32:
            for group in opt.param_groups:
                group.update(fused=True, foreach=False)
                for param in group["params"]:
                    if "step" in opt.state[param]:
                        opt.state[param]["step"] = opt.state[param]["step"].to(param.device)
        sched.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        epoch, step = ck["epoch"], ck["step"]
        print(f"Restored epoch {epoch}, optimizer step {step}", flush=True)
        del ck
    opt.zero_grad(set_to_none=True)
    while (a.mode == "fit" and step < a.steps) or (a.mode == "full" and epoch < a.epochs):
        epoch += 1
        model.train()
        enll = ecorrect = etokens = 0
        for group in batches(training, a.token_budget, 42 + epoch):
            b = collate(group, vocab, a.device)
            loss, accuracy = model(b)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}")
            (loss * (4 / a.accumulation if a.teacher_validation_only else 1)).backward()
            n = int((b.tgt_token_ids != vocab["_PAD"]).sum())
            enll += loss.item() * n
            ecorrect += accuracy.item() * n
            etokens += n
            accum += 1
            if accum < a.accumulation:
                continue
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            accum = 0
            step += 1
            row = dict(
                step=step,
                epoch=epoch,
                loss=loss.item(),
                token_accuracy=accuracy.item(),
                lr=opt.param_groups[0]["lr"],
                grad_norm=float(norm),
                seconds=time.time() - start,
                peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            with open(run / "metrics.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            if step % 10 == 0 or step == 1:
                print(json.dumps(row), flush=True)
            if step % 100 == 0 and not a.teacher_validation_only:
                save(run / "last.pt", model, opt, sched, epoch, step, config)
            if a.mode == "fit" and (step % 200 == 0 or step == a.steps):
                ev = evaluate(model, training, records, vocab, a.device, run / f"fit_step_{step:06d}")
                print("FIT_EVALUATION " + json.dumps(ev), flush=True)
                model.train()
                passed = (
                    ev["equivalent_graph_and_units_match"]["correct"] >= 60
                    and ev["equivalent_complete_be_match"]["correct"] >= 60
                )
                if passed or step >= a.steps:
                    break
        if a.mode == "full":
            val = evaluate(
                model,
                validation,
                records,
                vocab,
                a.device,
                run / f"val_epoch_{epoch:03d}",
                free=not a.teacher_validation_only and (epoch % 10 == 0 or epoch == a.epochs),
            )
            print(
                "EPOCH "
                + json.dumps(
                    dict(
                        epoch=epoch,
                        step=step,
                        train_nll=enll / etokens,
                        train_token_accuracy=ecorrect / etokens,
                        validation=val,
                    )
                ),
                flush=True,
            )
            if a.teacher_validation_only and (epoch % 10 == 0 or epoch == a.epochs):
                save(run / f"epoch_{epoch:03d}.pt", model, opt, sched, epoch, step, config)
            if "equivalent_graph_and_units_match" in val:
                beamval = evaluate(
                    model,
                    validation,
                    records,
                    vocab,
                    a.device,
                    run / f"val_beam5_epoch_{epoch:03d}",
                    beam_size=5,
                )
                print("VALIDATION_BEAM5 " + json.dumps(dict(epoch=epoch, **beamval)), flush=True)
                value = beamval["equivalent_graph_and_units_match"]["accuracy"]
                save(run / f"epoch_{epoch:03d}.pt", model, opt, sched, epoch, step, config)
                if value > best:
                    best = value
                    save(run / "best.pt", model, opt, sched, epoch, step, config)
            save(run / "last.pt", model, opt, sched, epoch, step, config)
        if a.mode == "fit" and (passed or step >= a.steps):
            break
    save(run / "last.pt", model, opt, sched, epoch, step, config)
    write_json(
        run / "completion.json",
        dict(mode=a.mode, step=step, epoch=epoch, fit_passed=passed, seconds=time.time() - start),
    )
    if a.mode == "fit" and passed and a.auto_full_run:
        print("FIT_GATE_PASSED: starting independent full training from scratch", flush=True)
        argv = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "full",
            "--run",
            a.auto_full_run,
            "--data",
            str(data),
            "--epochs",
            str(a.epochs),
            "--device",
            a.device,
        ]
        log = open(Path(a.auto_full_run).with_suffix(".launcher.log"), "a", buffering=1)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.execv(sys.executable, argv)
    elif a.mode == "fit" and not passed:
        print("FIT_GATE_NOT_PASSED: full training NOT started; diagnose before comparison", flush=True)
    elif a.mode == "full" and not a.teacher_validation_only:
        ck = torch.load(run / "best.pt", map_location=a.device, weights_only=False)
        model.load_state_dict(ck["model"])
        test = [r for r in rows if r["split"] == "test"]
        result = evaluate(model, test, records, vocab, a.device, run / "test_best_validation")
        print("TEST_FINAL " + json.dumps(result), flush=True)
        result = evaluate(
            model, test, records, vocab, a.device, run / "test_beam5_best_validation", beam_size=5
        )
        print("TEST_FINAL_BEAM5 " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
