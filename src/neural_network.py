from copy import deepcopy
from prepare_data import SEED, np, pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss, f1_score, confusion_matrix
from threadpoolctl import threadpool_limits

LAYERS = {
    2: (64,32),
    4: (128,64,32,16),
    6: (128,128,64,64,32,16),
    8: (128,128,128,64,64,32,32,16),
}

FILES = {depth: f"neural_network_{depth}_layers" for depth in LAYERS}


def experiment(frame, x, out):
    splits = pd.read_csv(out / "splits.csv", index_col="sequence").loc[frame.index]
    y = frame.y_delete.to_numpy()
    for depth, layers in LAYERS.items():
        deep = depth > 2
        prefix = FILES[depth]
        rows = []
        with threadpool_limits(limits=1):
            for split in ("iid","shift"):
                train,val,test = [np.flatnonzero(splits[split]==k) for k in ("train","validation","test")]
                assert list(map(len,[train,val,test]))==[7000,1500,1500]
                for seed in range(SEED, SEED+5):
                    net = MLPClassifier(hidden_layer_sizes=layers,alpha=0.01 if deep else 0.0001,random_state=seed)
                    loss = np.inf
                    for epoch in range(1,51):
                        net.partial_fit(x[train],y[train],classes=[0,1])
                        current = log_loss(y[val],net.predict_proba(x[val]))
                        if current < loss:
                            loss, best, chosen = current, deepcopy(net), epoch
                        if epoch-chosen >= 5:
                            break
                    pred = best.predict_proba(x[test])[:,1] >= .5
                    tn,fp,fn,tp = confusion_matrix(y[test],pred).ravel()
                    rows.append(dict(split=split,seed=seed,epoch=chosen,val_loss=loss,
                        macro_f1=f1_score(y[test],pred,average="macro"),accuracy=np.mean(y[test]==pred),
                        tn=tn,fp=fp,fn=fn,tp=tp))
        runs = pd.DataFrame(rows)
        runs.to_csv(out/f"{prefix}_runs.csv",index=False)
        assert len(runs)==10 and (runs[["tn","fp","fn","tp"]].sum(axis=1)==1500).all()
