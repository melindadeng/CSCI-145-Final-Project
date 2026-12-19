import gzip
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SELF_COUNT = 426316
SEED = 145
AA = "ACDEFGHIKLMNPQRSTVWY"
FILES = [
    "human_grcg38_GSE201719_netMHCpan4_all_thymic_sixmer_abundance_binding.csv",
    "human_grcg38_netMHCpan4_all_gtex_sixmer_abundance_binding_all.csv",
    "xreact_all_vs_self_r1.15_carl.txt",
]
os.environ.setdefault("MPLCONFIGDIR", str(DATA / "mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def expression(path):
    table = pd.read_csv(path, usecols=[1, 2, 3], keep_default_na=False)
    table.columns = ["sequence", "tpm", "binding"]
    table = table.loc[table.binding.isin(["WB", "SB"])].copy()
    table["tpm"] = pd.to_numeric(table.tpm)
    if (not table.sequence.str.fullmatch(f"[{AA}]{{6}}").all()
            or not np.isfinite(table.tpm).all() or (table.tpm < 0).any()):
        raise ValueError(f"Invalid binder in {path}")
    total = table.groupby("sequence").tpm.sum()
    if not 0 < total.sum() < np.inf:
        raise ValueError("Invalid TPM sum")
    print(path.name, "repeat rows", len(table)-len(total), "zeros", (total == 0).sum())
    return total / total.sum()


def abundance(weights, out):
    r = weights.thymus.corr(weights.periphery)
    weights.agg(["size", "min", "max", "sum"]).to_csv(out / "weights.csv")
    pd.DataFrame([dict(pearson=r, **(weights == 0).sum().to_dict())]).to_csv(
        out / "correlation_and_zeros.csv", index=False)


def neighborhoods(path, weights, indices):
    wanted = {s.encode() for s in indices}
    lookup = {s.encode(): row for s, row in zip(weights.index, weights.to_numpy())}
    rows = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        for line in stream:
            if line[:6] not in wanted:
                continue
            index, *ball = line.split()
            if index in rows or index not in ball or len(set(ball)) != len(ball):
                raise ValueError(f"Invalid or repeated self neighborhood {index}")
            mass = np.sum([lookup[p] for p in ball], axis=0)
            rows[index] = [len(ball), *mass]
    if rows.keys() != wanted:
        raise ValueError(f"Missing {len(wanted - rows.keys())} complete neighborhoods")
    return pd.DataFrame([rows[s.encode()] for s in indices], index=indices,
                        columns=["neighbors", "thymus_mass", "periphery_mass", "shuffle_mass"])


def survive(mass, draws):
    if not np.isfinite(mass).all() or np.min(mass) < 0 or np.max(mass) > 1 + 1e-12:
        raise ValueError("Invalid neighborhood probability")
    return (1 - np.minimum(mass, 1)) ** draws


def prepare(out, small):
    import json
    paths = []
    for name in FILES:
        path = (DATA / "raw" if (DATA / "raw").is_dir() else DATA) / name
        paths.append(path if path.exists() else DATA / (name + ".gz"))
    stamp = [SEED, "v1"]
    for p in paths[:2]:
        if not p.exists():
            raise FileNotFoundError(f"Supply {p.name} or uncompressed equivalent in data/")
        stamp.append([p.name, p.stat().st_size, p.stat().st_mtime_ns])
    cache = DATA / "weights.pkl"
    meta = DATA / "weights.json"
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == stamp:
        weights = pd.read_pickle(cache)
    else:
        t, p = map(expression, paths[:2])
        if not t.index.equals(p.index) or len(t) != SELF_COUNT:
            raise ValueError(f"Check published key sets and sizes ({len(t)}, {len(p)})")
        weights = pd.DataFrame(dict(thymus=t, periphery=p))
        weights.to_pickle(cache)
        meta.write_text(json.dumps(stamp))
    abundance(weights, out)
    path = paths[2]
    if not path.exists():
        raise FileNotFoundError(f"Supply {FILES[2]} or .gz in data/")
    stamp.append([path.name, path.stat().st_size, path.stat().st_mtime_ns])
    cache, meta = DATA / "indices.pkl", DATA / "indices.json"
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == stamp:
        frame = pd.read_pickle(cache)
    else:
        shuffled = weights.assign(shuffled=np.random.default_rng(SEED+1).permutation(weights.thymus))
        indices = weights.sample(10000, random_state=SEED).index
        frame = weights.loc[indices].join(neighborhoods(path, shuffled, indices))
        frame.to_pickle(cache)
        meta.write_text(json.dumps(stamp))
    frame = frame.iloc[:1000 if small else 10000].copy()
    frame["p_survive"] = survive(frame.thymus_mass, 100000)
    frame["y_delete"] = (frame.p_survive < .5).astype(int)
    frame.to_csv(out / "targets.csv")
    return weights, frame
