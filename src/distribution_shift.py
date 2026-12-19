from scipy.sparse import csr_matrix
from prepare_data import DATA, FILES, SEED, np, pd, survive

LEVELS = [0, 25, 50, 75, 100]


def protection(peripheral, survival):
    if survival.sum() == 0 or peripheral.mean() == 0:
        return np.nan
    return 1 - np.average(peripheral, weights=survival) / peripheral.mean()


def experiment(weights, frame, out):
    from scipy.optimize import brentq
    log_miss = np.log1p(-weights.thymus.to_numpy())
    rows = []
    for name, col in [("Representative", "thymus_mass"), ("Shuffled", "shuffle_mass")]:
        for target in range(20000, 100001, 20000):
            k = round(brentq(lambda n: -np.expm1(n * log_miss).sum() - target, 0, 1e9))
            s = survive(frame[col], k)
            rows.append(dict(condition=name, draws=k, expected_unique=-np.expm1(k*log_miss).sum(),
                             protection=protection(frame.periphery_mass, s)))
    pd.DataFrame(rows).to_csv(out / "protection.csv", index=False)


def recognition_matrix(weights, frame):
    lookup = {s.encode(): i for i, s in enumerate(weights.index)}
    wanted = {s.encode() for s in frame.index}
    rows = {}
    with (DATA / "raw" / FILES[2]).open("rb") as stream:
        for line in stream:
            if line[:6] in wanted:
                key, *neighbors = line.split()
                if key in rows or key not in neighbors or len(set(neighbors)) != len(neighbors):
                    raise ValueError("Invalid neighborhood")
                rows[key] = [lookup[p] for p in neighbors]
    arrays = [rows[s.encode()] for s in frame.index]
    sizes = np.array(list(map(len, arrays)))
    np.testing.assert_array_equal(sizes, frame.neighbors)
    matrix = csr_matrix((np.ones(sizes.sum()), np.concatenate(arrays),
                         np.r_[0, sizes.cumsum()]), shape=(len(frame), len(weights)))
    for col in ["thymus", "periphery"]:
        np.testing.assert_allclose(matrix @ weights[col].values, frame[col + "_mass"], atol=1e-15)
    return matrix


def shuffle_experiment(out):
    w = pd.read_pickle(DATA / "weights.pkl")
    frame = pd.read_pickle(DATA / "indices.pkl")
    baseline = pd.read_csv(out / "protection.csv")
    grid = baseline[baseline.condition == "Representative"]
    matrix = recognition_matrix(w, frame)
    t, p = w.thymus.values, w.periphery.values
    records = []
    for seed in range(SEED + 1, SEED + 21):
        order = np.random.default_rng([seed, 1]).permutation(len(t))
        for pct in LEVELS:
            if pct == 0 and seed != SEED + 1:
                continue
            x = t.copy()
            selected = order[:round(len(t) * pct / 100)]
            if pct == 100:
                x = np.random.default_rng(seed).permutation(t)
            elif pct:
                x[selected] = np.random.default_rng([seed, pct]).permutation(t[selected])
            mass = matrix @ x
            corr = np.corrcoef(x, p)[0, 1]
            for row in grid.itertuples():
                score = protection(frame.periphery_mass, survive(mass, row.draws))
                records.append((pct, seed if pct else None, row.draws,
                                round(row.expected_unique), corr, score))
    runs = pd.DataFrame(records, columns=["shuffle_pct", "seed", "draws",
                                        "expected_unique", "pearson", "protection"])
    for pct, condition in [(0, "Representative"), (100, "Shuffled")]:
        check = runs[(runs.shuffle_pct == pct) & (runs.seed.fillna(SEED+1) == SEED+1)]
        np.testing.assert_allclose(check.protection, baseline[baseline.condition == condition].protection)
    summary = runs.groupby(["shuffle_pct", "expected_unique"]).agg(
        mean=("protection", "mean"), sd=("protection", "std"), n=("protection", "size"),
        mean_r=("pearson", "mean"), sd_r=("pearson", "std")).reset_index()
    runs.to_csv(out / "shuffle_runs.csv", index=False)
    summary.to_csv(out / "shuffle_summary.csv", index=False)
    return summary
