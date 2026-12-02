# Asymmetric Bond–Electron Matrices for Generative 3D Modeling of Elementary Steps in Transition-Metal Catalysis

This repository contains the companion code for the paper, including the trajectory generator, model implementations, training and inference scripts, fixed data splits, and four baselines.

**AlphaTMC** generates an explicit-hydrogen 3D structure from the asymmetric TMC-BE matrix of a transition-metal complex. **EditTMC** uses the reactant TMC-BE and geometry to predict the product connectivity of one elementary step. Its eight-layer causal decoder conditions each edit on the current connectivity graph and the preceding edits.

![AlphaTMC generates the 3D geometry of a rhenium complex from its asymmetric bond–electron matrix, and EditTMC edits its connectivity to predict and rank candidate products.](docs/figures/TOC.png)

## Installation

Run the commands below from the repository root. The reference environment uses Linux, Python 3.11 and PyTorch 2.5.1. The trajectory example and model inference can run on CPU. The paper's EditTMC training configuration uses CUDA, NCCL and BF16-capable GPUs.

```bash
git clone --recurse-submodules https://github.com/Reecy-Z/TM_Catalysis_Mechanism_Prediction.git
cd TM_Catalysis_Mechanism_Prediction
python -m venv .venv
source .venv/bin/activate
# Install torch==2.5.1 with a CUDA build suitable for your machine for GPU training.
python -m pip install -r requirements.txt
```

## Pretrained checkpoints

The [v1.0.0 release](https://github.com/Reecy-Z/TM_Catalysis_Mechanism_Prediction/releases/tag/v1.0.0) contains the two inference checkpoints used for the paper.

| Checkpoint | Training run | Size |
| --- | --- | ---: |
| [AlphaTMC.pt](https://github.com/Reecy-Z/TM_Catalysis_Mechanism_Prediction/releases/download/v1.0.0/AlphaTMC.pt) | Step 100,000, complete TMC-BE to all-atom geometry | 52.02 MiB |
| [EditTMC.pt](https://github.com/Reecy-Z/TM_Catalysis_Mechanism_Prediction/releases/download/v1.0.0/EditTMC.pt) | Epoch 30, eight-layer decoder trained on 57,398 literature and substrate-augmented pairs | 59.44 MiB |

Save both files in `checkpoints/`, or download them from the repository root with the GitHub CLI. For a private repository, sign in to the CLI with an account that has read access.

```bash
gh release download v1.0.0 --repo Reecy-Z/TM_Catalysis_Mechanism_Prediction \
  --pattern 'AlphaTMC.pt' --pattern 'EditTMC.pt' --dir checkpoints
```

## A minimal example

### Generate the 3D structure of ferrocene with AlphaTMC

Starting from the [TMC-BE of ferrocene](examples/ferrocene/tmc_be.json), AlphaTMC samples Cartesian coordinates for Fe(C₅H₅)₂. The animation follows one trajectory from Gaussian noise through all 50 model updates (seed 20262039, CPU, FP32). This sample was selected for its staggered endpoint. Viewed along the axis joining the two Cp ring centroids, the rings are rotated by 35.6° relative to one another (36° for ideal staggered ferrocene). The camera and scale are fixed. The sticks and orange Cp-to-Fe donation arrows show the input connectivity and fade in for clarity. Each frame is labeled with its sampling step.

<img src="examples/ferrocene/ferrocene.gif" width="520" alt="AlphaTMC sampling trajectory from Gaussian noise to staggered ferrocene.">

Download the [animation](examples/ferrocene/ferrocene.gif), the full coordinate trajectory as [multi-frame XYZ](examples/ferrocene/trajectory.xyz) or [multi-job Gaussian input](examples/ferrocene/trajectory.gjf), or the [final geometry as a Gaussian input](examples/ferrocene/ferrocene.gjf). Coordinates are in ångströms. The Gaussian files specify neutral, singlet ferrocene. All coordinates shown come directly from AlphaTMC.

Run the following commands to reproduce the coordinates and animation from the released weights.

```bash
python -m examples.ferrocene.generate --checkpoint checkpoints/AlphaTMC.pt --out runs/ferrocene
python -m pip install 'Pillow>=10.1'
python -m examples.ferrocene.render --xyz runs/ferrocene/trajectory.xyz --out runs/ferrocene/ferrocene.gif
```

### Predict CO migratory insertion with EditTMC

In the Monsanto carbonylation cycle, methyl migrates from Rh to a coordinated CO to form a Rh-bound acetyl group. [Mechanistic study by Haynes et al.](https://doi.org/10.1021/ja00063a030)

<img src="examples/monsanto_co_insertion/edit_sequence.gif" width="620" alt="A rhodium methyl Lewis structure becomes a connectivity graph. EditTMC removes Rh–methyl, joins methyl to carbonyl carbon, and stops. TMC-LewisGen assigns the acetyl Lewis structure and AlphaTMC generates the rotating 3D product.">

The [reactant Lewis structure](examples/monsanto_co_insertion/reactant_be.json) specifies which CO ligands donate to Rh. AlphaTMC generated the starting geometry, and EditTMC edited its connectivity graph. The greedy decoder removed Rh–C(methyl), added C(carbonyl)–C(methyl), and selected STOP. These are two graph edits in one elementary step. [Five ranked predictions and reactant coordinates](examples/monsanto_co_insertion/prediction.json)

TMC-LewisGen assigned the [product TMC-BE](examples/monsanto_co_insertion/assigned_product.json) from the completed greedy graph and charge −1. Its bond–electron matrix and electron-count mask match the [reference acetyl complex](examples/monsanto_co_insertion/reference_product.json) in the original atom order. A second AlphaTMC inference generated the [12-atom product geometry (XYZ)](examples/monsanto_co_insertion/product.xyz) from the assigned matrix. Both geometry calculations used the released checkpoint, 50 updates and seed 20261005 on CPU. The final frames rotate that single product conformer.

The checked-in files are sufficient to render the animation with Pillow 10.1 or later.

```bash
python -m examples.monsanto_co_insertion.render --out runs/monsanto/edit_sequence.gif
```

To regenerate the data, install the [TMC-LewisGen graph-assignment solver](docs/lewis-assignment.md) and run the three commands below from the repository root after creating the output directory.

```bash
mkdir -p runs/monsanto
python -m examples.workflow --be examples/monsanto_co_insertion/reactant_be.json \
  --alpha checkpoints/AlphaTMC.pt --edit checkpoints/EditTMC.pt --device cpu > runs/monsanto/prediction.json
python -m examples.monsanto_co_insertion.product --prediction runs/monsanto/prediction.json \
  --alpha checkpoints/AlphaTMC.pt --out runs/monsanto
python -m examples.monsanto_co_insertion.render --prediction runs/monsanto/prediction.json \
  --product-dir runs/monsanto --out runs/monsanto/edit_sequence.gif
```

### Generate the geometry with AlphaTMC and predict the product with EditTMC

The example starts from the TMC-BE of a single 19-atom Pd complex. With checkpoints for both models, the workflow runs AlphaTMC to generate reactant coordinates, then passes those coordinates and the starting TMC-BE to EditTMC to rank candidate product graphs.

```bash
python -m examples.workflow --be examples/reactant_be.json \
  --alpha checkpoints/AlphaTMC.pt --edit checkpoints/EditTMC.pt --device cpu > products.json
```

`products.json` contains the 19 reactant coordinates in ångströms and five ranked product graphs with their edit sequences. The top-ranked graph forms the B–B bond and removes both Pd–B connections. To run on an NVIDIA GPU, use `--device cuda`.

### Replay the reference edits with EditTMC

For the same complex, the literature step removes both Pd–B connections and forms a B–B bond. The following command uses the reference pair and runs on CPU without either checkpoint. Atoms 0 and 5 are B, and atom 14 is Pd. All indices in the edit representation are zero-based. [Source article](https://doi.org/10.1021/acs.organomet.3c00367) · [Input pair](examples/pair.json) · [Expected trajectory](examples/expected_trajectory.json)

```bash
python -m EditTMC.trajectory examples/pair.json
```

The trajectory generator finds three edits and six legal orders. Each order is replayed from the reactant, checked against the product graph and its coordination units, and terminated with STOP. A string such as `201` executes edit 2, then edit 0, then edit 1 from the listed edit set. The six-edit budget terminates a sequence automatically.

To exercise the training-to-inference path on one GPU, build a cache for that same pair, take one optimizer step, then run the resulting model. Its purpose is to check the installation and file formats.

```bash
python -m EditTMC.scripts.prepare --example examples/pair.json --out runs/demo-cache
torchrun --standalone --nproc-per-node=1 -m EditTMC.scripts.train \
  --cache runs/demo-cache --run-dir runs/demo --checkpoints runs/demo-weights --epochs 1
python -m EditTMC.scripts.infer --input examples/pair.json \
  --checkpoint runs/demo-weights/epoch_001.pt --device cpu
```

## Data and splits

For AlphaTMC training, heavy-atom coordinates come from the [Cambridge Structural Database (CSD)](https://www.ccdc.cam.ac.uk/solutions/software/csd/) and hydrogen atom coordinates come from the [BOS-TMC dataset](https://zenodo.org/records/21383037). Because the [CSD licence restricts redistribution of the original coordinates](https://support.ccdc.cam.ac.uk/support/solutions/articles/103000339607-can-i-redistribute-data-from-the-csd-), this repository provides the [structure IDs and dataset splits](splits/geometry.csv) and omits the full coordinate dataset.

The reaction-pair data are distributed separately through [Reecy/Mechanism](https://huggingface.co/datasets/Reecy/Mechanism). Access to that dataset currently requires authorization. Repository examples use derived numerical structures. The [pretrained checkpoints](#pretrained-checkpoints) and the included example are sufficient to run the prediction workflow.

| Manifest | Train | Validation | Test | Use |
| --- | ---: | ---: | ---: | --- |
| [Geometry split](splits/geometry.csv) | 96,873 | 12,106 | 12,126 | AlphaTMC, GeoDiff and ConfGF |
| [Final literature split](splits/literature.csv) | 17,942 | 1,064 | 2,120 | Final literature dataset in `merge_final.lmdb` |
| [Substrate-augmented training IDs](splits/augmented_train.csv) | 57,398 | — | — | 17,942 literature pairs plus 39,456 substrate-derived pairs |

To reproduce the published literature-only EditTMC, G2S and WLDN runs, use the [archived split](splits/literature_baselines.csv). It has one fewer training pair and the same validation and test IDs as the final literature split.

Substrate augmentation is restricted to training. The augmentation manifest gives the parent of each derived pair. Reproducing the augmented run requires the final training records with **qualified reactant coordinates and corrected endpoint matrices**. The larger `merge_substrate.lmdb` is the substrate-scope collection and by itself does not reproduce these inputs. The [training witnesses](splits/train_witnesses.jsonl.gz) give one verified edit sequence per pair. Enumerating their legal orders yielded 951,169 trajectories in the augmented training run.

The mechanism LMDB uses a named database `pairs`, UTF-8 pair IDs as keys, and zlib-compressed JSON as values. Each record contains `pair_id`, `reactant` and `product`. Both endpoints share atom order and provide `symbols`, `total_charge`, and `tmc_be` with integer matrix `B` and `electron_count_mask`. The geometry-conditioned model additionally requires reactant `coordinates_angstrom`. These are distinct data formats from the single-complex geometry database described below.

## AlphaTMC training and inference

AlphaTMC conditions a coordinate generator on the complete TMC-BE. The paper model uses atom and pair widths of 320 and 128, three atom layers, three ligand layers and six dynamic layers. Training regresses the aligned endpoint. Inference starts from Gaussian noise and uses 50 sampling steps by default. [Model](AlphaTMC/model/complete_model.py) · [Training configuration](configs/all_atom_3d.json)

```bash
python -m AlphaTMC.scripts.prepare --records complexes.jsonl --out data/geometry
torchrun --standalone --nproc-per-node=3 -m AlphaTMC.scripts.train \
  --data data/geometry/data.lmdb --out runs/alpha
python -m AlphaTMC.scripts.infer --input examples/reactant_be.json \
  --checkpoint checkpoints/AlphaTMC.pt --device cuda --output geometry.json
```

The preparation input is one JSON object per line with `id`, `split` (`train`, `val`, or `test`), `tmc_be` in the [example format](examples/reactant_be.json), and `coordinates_angstrom` in the same explicit-H atom order. Use the supplied geometry split for the paper experiment. The preparer creates the LMDB, relative XYZ files, a split table and the training metadata. Inference needs only the complete TMC-BE and a checkpoint.

## EditTMC training

```bash
python -m EditTMC.scripts.prepare --db data/merge_final.lmdb \
  --split splits/literature_baselines.csv --witnesses splits/train_witnesses.jsonl.gz \
  --workers 8 --out runs/literature-cache
torchrun --standalone --nproc-per-node=3 -m EditTMC.scripts.train \
  --cache runs/literature-cache --run-dir runs/literature \
  --checkpoints runs/literature-weights --epochs 50 --save-every 10
```

For the augmented model, use the qualified training LMDB with `--split splits/augmented_train.csv` and new cache, run and checkpoint directories. Preparation selects only IDs marked `train`, replays the supplied witness, enumerates the legal permutations and caches the pre-edit graph for every reachable prefix. Without a witness, the generator searches for a feasible sequence under the six-edit budget. A search timeout is reported explicitly.

The paper configuration uses eight decoder blocks, width 256, eight attention heads, a global batch of 1,152 and a per-rank microbatch budget of 195,000 padded atom pairs. Each epoch samples one verified order for each pair. Teacher forcing supplies the preceding actions and their replayed graphs. Operation and site cross-entropies supervise the next action. Intercomponent geometry is masked. During free generation the current graph is updated by the model's own edits. [Causal decoder](EditTMC/model/causal_graph_edit_sequence.py) · [Geometry encoder and mask](EditTMC/model/reactant_geometry.py) · [Training entry point](EditTMC/scripts/train.py)

## EditTMC prediction and evaluation

For pairs with measured or precomputed R coordinates, use `python -m EditTMC.scripts.infer --input examples/pair.json --checkpoint checkpoints/EditTMC.pt`. Only the reactant is read for prediction. Rank 1 is the unassisted greedy trajectory. A width-30 beam search supplies up to four additional distinct product graphs. Candidates equivalent under element-preserving graph isomorphism are merged. An illegal greedy trajectory keeps its rank as a miss. Missing ranks cannot contribute a hit.

```bash
python -m EditTMC.scripts.evaluate --db data/merge_final.lmdb --split splits/literature.csv \
  --checkpoint checkpoints/EditTMC.pt --device cuda --out test_predictions.jsonl
```

The evaluator reports Top-1 through Top-5 recovery of the reference binary connectivity graph. All selected pairs enter the denominator. The output records the actions and edge list at each rank, together with the reference product's first matching rank. Electronic assignments can be generated for completed trajectories with the [optional TMC-LewisGen step](docs/lewis-assignment.md).

## Baselines and licensing

[Baseline instructions](docs/baselines.md) cover GeoDiff and ConfGF for 3D generation, followed by Graph2SMILES (G2S) and WLDN for product prediction. They include data preparation, training and inference commands and identify upstream revisions. Project code is released under the [MIT License](LICENSE). Third-party code retains its upstream license.
