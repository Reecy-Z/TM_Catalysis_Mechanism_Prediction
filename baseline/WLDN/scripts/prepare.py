import csv, lmdb, pickle
from multiprocessing import Pool
from pathlib import Path
from baseline.WLDN.model.bond_order.data import prepare_one, invert
from baseline.WLDN.model.bond_order.data import OUT as out
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--db", type=Path, required=True)
parser.add_argument("--split", type=Path, required=True)
args = parser.parse_args()
out.mkdir(exist_ok=True, parents=True)
with args.split.open() as f:
    rows = list(csv.DictReader(f))
assert all(r["source"] == "real" for r in rows) and len({r["id"] for r in rows}) == len(rows)
db = args.db
with lmdb.open(str(db), subdir=False, readonly=True, lock=False, max_dbs=8) as env, Pool(18) as pool:
    with env.begin(db=env.open_db(b"pairs")) as txn:
        items = list(
            pool.imap(
                prepare_one, ((r["id"], r["split"], txn.get(r["id"].encode())) for r in rows), chunksize=10
            )
        )
v = {0, 100, 200, 300, 400}
for r in items:
    if r["split"] == "train":
        for e in (r["source"], r["target"]):
            v.update(map(int, e[:, 2]))
            v.update(map(int, invert(e[:, 2])))
with (out / "data.tmp").open("wb") as f:
    pickle.dump((sorted(v), items), f, protocol=5)
(out / "data.tmp").rename(out / "data.pkl")
print("prepared", len(items), sorted(v), flush=True)
