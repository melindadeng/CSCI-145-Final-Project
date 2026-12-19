from prepare_data import np, pd, SEED
from scipy.spatial.distance import pdist


def experiment(frame, x, groups, out, small):
    train, _, test = groups["iid"]
    n = 100 if small else 300
    dims = [25, 75, 100, 125, 300] if small else [
        25, 50, 100, 150, 225, 270, 290, 300, 310, 330, 450, 600, 900]
    ids = np.r_[train[:n], test[:1000]]
    y = frame.p_survive.to_numpy()[ids]
    sigma = np.median(pdist(x[ids[:n]]))
    rows = []
    for seed in range(SEED, SEED + (1 if small else 3)):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(120, max(dims))) / sigma
        phi = np.cos(x[ids] @ a + rng.uniform(0, 2*np.pi, max(dims)))
        for d in dims:
            z = phi[:, :d]
            coef, _, rank, _ = np.linalg.lstsq(z[:n], y[:n], rcond=None)
            err = (z @ coef - y)**2
            rows.append(dict(seed=seed, n=n, test_n=len(test[:1000]), d=d, ratio=d/n,
                             sigma=sigma, rank=rank, train=err[:n].mean(), test=err[n:].mean()))
    table = pd.DataFrame(rows)
    table.to_csv(out / "double_descent.csv", index=False)
