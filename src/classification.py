from prepare_data import AA, SEED, np, pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score


def encode(index):
    codes = [[AA.index(c) for c in s] for s in index]
    return np.eye(20)[codes].reshape(len(index), 120)


def splits(frame, out):
    y = frame.y_delete.to_numpy()
    ids = np.arange(len(frame))

    def partition(indices, fraction):
        counts = np.bincount(y[indices], minlength=2)
        return train_test_split(indices, test_size=fraction, random_state=SEED,
                                stratify=y[indices] if counts.min() >= 2 else None)

    train, rest = partition(ids, .3)
    val, test = partition(rest, .5)
    order = frame.thymus.sample(frac=1, random_state=SEED).sort_values(
        ascending=False, kind="stable").index
    high, middle, low = np.split(frame.index.get_indexer(order), [len(train), len(train)+len(val)])
    groups = {"iid": (train, val, test), "shift": (high, middle, low)}
    assignments = pd.DataFrame(index=frame.index)
    summary = []
    for split, parts in groups.items():
        assert np.array_equal(np.sort(np.concatenate(parts)), ids) and frame.index.is_unique
        assignments[split] = ""
        for label, part in zip(["train", "validation", "test"], parts):
            assignments.loc[frame.index[part], split] = label
            t = frame.thymus.iloc[part]
            summary.append(dict(split=split, subset=label, seed=SEED, n=len(part),
                                positive=y[part].sum(), fraction=y[part].mean(),
                                zeros=(t == 0).sum(), minimum=t.min(), median=t.median(), maximum=t.max()))
    assignments.to_csv(out / "splits.csv")
    pd.DataFrame(summary).to_csv(out / "balance.csv", index=False)
    return groups


def experiment(frame, x, groups, out):
    rows = []
    y = frame.y_delete.to_numpy()
    for split, (train, _, test) in groups.items():
        model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000)
        model.fit(x[train], y[train])
        pred = model.predict_proba(x[test])[:, 1] >= .5
        tn, fp, fn, tp = confusion_matrix(y[test], pred, labels=[0, 1]).ravel()
        rows.append(dict(split=split, model="logistic", tn=tn, fp=fp, fn=fn, tp=tp,
                         macro_f1=f1_score(y[test], pred, average="macro")))
    pd.DataFrame(rows).to_csv(out / "classification.csv", index=False)
