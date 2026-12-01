# Comparison models

The AlphaTMC baselines, GeoDiff and ConfGF, generate coordinates for one transition-metal complex. The EditTMC baselines, G2S and WLDN, predict the product of an elementary step. Run the commands from the repository root. Install the extra dependencies first.

```bash
python -m pip install -r baseline/requirements.txt
git submodule update --init --recursive
```

## GeoDiff and ConfGF

Both adaptations use explicit hydrogens and the same single-complex geometry split as AlphaTMC. First prepare the geometry LMDB as described in the [main README](../README.md). For the paper split, write the geometry training records in the order of `splits/geometry.csv` so the generated split file has the expected checksum. GeoDiff checks the split identity and sample budget in [geodiff_budget.json](../configs/geodiff_budget.json). For a different split, pass a budget file containing its SHA-256 and the desired number of sample presentations.

```bash
python -m baseline.GeoDiff.scripts.tools.prepare_geodiff_cache \
  --data data/geometry/data.lmdb --out data/geometry_cache --workers 8
torchrun --standalone --nproc-per-node=3 -m baseline.GeoDiff.scripts.train \
  --cache data/geometry_cache --budget configs/geodiff_budget.json --out runs/geodiff
python -m baseline.GeoDiff.scripts.infer --tmc-be examples/reactant_be.json \
  --checkpoint checkpoints/geodiff.pt --out runs/geodiff-example
```

ConfGF shares the chemistry cache. Its calibration step uses training complexes to initialize the distance-score model before the 100-epoch training run.

```bash
python -m baseline.ConfGF.scripts.calibrate --cache data/geometry_cache --out runs/confgf_init.pt
torchrun --standalone --nproc-per-node=3 -m baseline.ConfGF.scripts.train \
  --cache data/geometry_cache --costs data/geometry_cache/graph_costs.json \
  --initialization runs/confgf_init.pt --out runs/confgf --epochs 100
python -m baseline.ConfGF.scripts.infer --be examples/reactant_be.json \
  --checkpoint checkpoints/confgf.pt --output runs/confgf-example.xyz
```

The geometry models adapt the upstream [GeoDiff implementation](https://github.com/MinkaiXu/GeoDiff/tree/ea0ca48045a2f7abfccd7f0df449e45eb6eae638) and [ConfGF implementation](https://github.com/DeepGraphLearning/ConfGF/tree/38aeb6c7719343d13fa867f4b17b02ed45d09bd0). Their MIT notices are in [licenses](../licenses/).

## Graph2SMILES (G2S)

The TMC adapter encodes the starting graph and serializes the product TMC-BE. Vocabulary construction uses the training split. Data preparation checks a lossless round trip for each endpoint. The submodules pin the [Graph2SMILES encoder and decoder](https://github.com/coleygroup/Graph2SMILES/tree/1b87f9ffdb739346b94853dfe8e5d63ac0198a38) and its [OpenNMT-py runtime](https://github.com/OpenNMT/OpenNMT-py/tree/60125c807d1cb18099a69dbfba699bcdf30560b1).

```bash
mkdir -p data/g2s-source
ln -s ../merge_final.lmdb data/g2s-source/pairs.lmdb
python -m baseline.G2S.scripts.prepare_edittmc --source data/g2s-source \
  --real-split splits/literature_baselines.csv --out runs/g2s-data --workers 8
python -m baseline.G2S.scripts.train_g2s_author --mode full --data runs/g2s-data \
  --run runs/g2s-start --epochs 2 --token-budget 4096 --accumulation 4 --teacher-validation-only
python -m baseline.G2S.scripts.train_g2s_author --mode full --data runs/g2s-data \
  --run runs/g2s --epochs 50 --token-budget 8192 --accumulation 2 \
  --fast-fp32 --teacher-validation-only --resume-completed-epoch runs/g2s-start/last.pt
python -m baseline.G2S.scripts.evaluate --data runs/g2s-data \
  --checkpoint runs/g2s/epoch_050.pt --output runs/g2s-test.jsonl --device cuda
```

The evaluator keeps the greedy prediction in the first slot and uses width-30 beam search to complete a list of up to five distinct product connectivities. The JSONL field `rank` is the first matching rank, or zero for a miss.

## WLDN

This adaptation of the [WLDN reaction-center and candidate-ranking approach](https://github.com/connorcoley/rexgen_direct) uses a learned center predictor to propose bond edits and a second network to rank the resulting candidates. A C++17 compiler is required for candidate enumeration. Set `WLDN_RUN` before invoking any of the programs. The same directory stores the extension, prepared data, intermediate proposals and checkpoints.

```bash
export WLDN_RUN="$PWD/runs/wldn"
python -m baseline.WLDN.scripts.build
python -m baseline.WLDN.scripts.prepare --db data/merge_final.lmdb --split splits/literature_baselines.csv
python -m baseline.WLDN.scripts.train center
python -m baseline.WLDN.scripts.train rank
python -m baseline.WLDN.scripts.evaluate --center "$WLDN_RUN/center.pt" \
  --ranker "$WLDN_RUN/ranker_epoch040.pt" --out runs/wldn-test
```

The center trains for 30 epochs, followed by 20 epochs of ranker training. The epoch-40 checkpoint corresponds to the tenth ranker epoch. The evaluator orders product graphs by the ranker score and writes per-pair predictions and Top-1 through Top-5 recovery.

For the paper benchmark, the same center candidate bank and priors were used to compare ranker epochs. The archived [candidate bank](../reference/wldn_test_candidates.jsonl.gz) contains the predicted edit lists and scores for the 2,120 test IDs. To reproduce ranker evaluation with these inputs, replace `--center "$WLDN_RUN/center.pt"` with `--candidate-bank reference/wldn_test_candidates.jsonl.gz`. For new test pairs, use the center network.

The [epoch-40 prediction file](../reference/wldn_epoch040_test.jsonl.gz) records each test pair ID, the raw candidate count, and the highest-ranked edit sets with their scores in prediction order. Across the 2,120 pairs, the reported Top-1 through Top-5 hit counts were 1,037, 1,243, 1,348, 1,402 and 1,454. A release check using the same checkpoint and archived candidate bank yielded 1,048, 1,244, 1,345, 1,403 and 1,446. The mixed-precision GPU evaluation does not exactly reproduce every archived rank.
