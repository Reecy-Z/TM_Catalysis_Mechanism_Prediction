# Electronic assignment of a predicted endpoint

EditTMC predicts connectivity. To assign an asymmetric TMC-BE, the terminal solver replays one predicted edit sequence and passes the resulting connected components, total charge and surviving donor constraints to TMC-LewisGen. For two components it tries charge partitions with the organic fragment neutral first, then offsets up to two charge units. An accepted assignment must preserve the binary graph, total charge and electron count.

Install PuLP with its CBC executable and fetch the matching TMC-LewisGen source. The patch contains the graph-assignment changes used in these experiments. Run these commands from the release root.

```bash
python -m pip install pulp==3.3.2
git clone https://github.com/Reecy-Z/TMC-Lewis-Structure.git third_party/TMC-Lewis-Structure
git -C third_party/TMC-Lewis-Structure checkout 82e41b51ef7f9150289fd718532e6b0b8d1fdab2
git -C third_party/TMC-Lewis-Structure apply "$PWD/licenses/edittmc-lewisgen.patch"
python -m EditTMC.scripts.infer --input examples/pair.json --checkpoint checkpoints/EditTMC.pt > predictions.json
python -m EditTMC.scripts.assign_product --input examples/pair.json \
  --predictions predictions.json --rank 1 --out runs/product-assignment
```

The result is written to `assignment.json`, with one matrix per product component, its atom order and the solver status for each attempted partition. The solver may report infeasibility, timeout, or an unsupported chemical rule. Set `TMC_LEWIS_ENGINE` to an alternative path to the patched `Lewis-engine-ILP.py` when using an existing installation. [TMC-LewisGen](https://github.com/Reecy-Z/TMC-Lewis-Structure) · [Method](https://doi.org/10.1021/acs.jcim.6c02278)
