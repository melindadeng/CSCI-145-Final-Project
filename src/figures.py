from matplotlib.ticker import NullLocator, PercentFormatter
from prepare_data import ROOT, DATA, SEED, np, pd, plt
from neural_network import FILES
from distribution_shift import LEVELS

out = DATA / "results"
folder = ROOT / "figures"


@plt.rc_context()
def abundance():
    w = pd.read_pickle(DATA / "weights.pkl")
    r = w.thymus.corr(w.periphery)
    assert np.isclose(r, pd.read_csv(out / "correlation_and_zeros.csv").pearson.iloc[0])
    plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman","DejaVu Serif"],
                         "mathtext.fontset":"stix", "font.size":16})
    fig, ax = plt.subplots(figsize=(10,6))
    fig.subplots_adjust(left=.14,right=.974,bottom=.19,top=.95)
    ax.scatter(w.thymus,w.periphery,s=6,alpha=.27,color="#197896",linewidths=0,rasterized=True)
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_tick_params(length=0,pad=8)
        axis.set_label_text(("Thymic" if axis is ax.xaxis else "Peripheral")+" peptide abundance",
                            fontsize=20)
        axis.labelpad = 9
    ticks=[0]+[10.**i for i in range(-9,-2)]
    for scale,limits,set_ticks in [(ax.set_xscale,ax.set_xlim,ax.set_xticks),(ax.set_yscale,ax.set_ylim,ax.set_yticks)]:
        scale("symlog",linthresh=1e-9)
        set_ticks(ticks)
        limits(-2e-10,2.6e-3)
    ax.set_axisbelow(True)
    ax.grid(color="#e5eaea",linewidth=.65)
    ax.spines[["right","top"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#736d69")
    ax.text(.04,.90,f"Pearson’s r = {r:.3f}",transform=ax.transAxes,fontsize=21,weight="bold",
            bbox=dict(facecolor="#d7e9eb",edgecolor="none",pad=4))
    ax.text(.04,.81,f"{len(w):,} self-peptides",transform=ax.transAxes,fontsize=16)
    fig.savefig(folder / "positive_correlation.png", dpi=240)
    plt.close(fig)


@plt.rc_context()
def shuffle():
    s = pd.read_csv(out / "shuffle_summary.csv")
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"font.size":17})
    fig, ax = plt.subplots(figsize=(11,6))
    fig.subplots_adjust(left=.13,right=.72,bottom=.22,top=.94)
    for count,color,marker in [(100000,"#147c82","o"),(60000,"#3276a0","^"),(40000,"#65588b","D"),(20000,"#193d64","s")]:
        g = s[s.expected_unique==count].sort_values("shuffle_pct")
        assert g.shuffle_pct.tolist()==LEVELS
        y = 100*g["mean"].values
        ax.errorbar(LEVELS,y,yerr=100*g.sd.fillna(0),color=color,marker=marker,ms=8,lw=3,capsize=4,elinewidth=1.5)
        for i in ((0,-1) if count in (100000,20000) else ()):
            ax.annotate(f"{y[i]:.1f}%",(LEVELS[i],y[i]),xytext=(0,13 if count==100000 else -23),textcoords="offset points",
                        ha="center",color=color,weight="bold")
        ax.text(107,y[-1],f"{count:,} peptides",va="center",color=color,weight="bold",clip_on=False)
    ax.set(xlim=(-4,104),ylim=(72,101),xticks=LEVELS,yticks=range(75,101,5))
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(PercentFormatter(100,0))
    ax.text(107,98,"Expected exposure",fontsize=15,clip_on=False)
    ax.set_xlabel("Percentage of peptides selected for abundance shuffling",labelpad=12,fontsize=20)
    ax.set_ylabel("Immune protection",labelpad=10,fontsize=20)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#dde6e7")
    ax.tick_params(length=0,pad=8)
    fig.savefig(folder / "shuffled_distributions.png", dpi=240)
    plt.close(fig)


@plt.rc_context()
def regression():
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"font.size":17})
    fig,ax=plt.subplots(figsize=(10,5))
    fig.subplots_adjust(left=.135,right=.97,bottom=.19,top=.93)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dee6e7")
    ax.tick_params(length=0,pad=8)
    green,blue="#327343","#233d62"
    data=pd.read_csv(out/"double_descent.csv")
    ax.axvline(300,color="#888",ls="--",lw=1)
    for key,color in [("test",green),("train",blue)]:
        g=data.groupby("d")[key]
        y=g.mean()
        ax.fill_between(y.index,g.min(),g.max(),color=color,alpha=.16)
        ax.plot(y.index,y,"o-",color=color,lw=2.6,label=key.capitalize())
    ax.set_yscale("symlog",linthresh=.05)
    ax.set_yticks([0,.05,.1,1,10,50],["0","0.05","0.1","1","10","50"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set(xticks=[0,150,300,450,600,750,900],xlim=(-10,925),ylim=(-.006,75),xlabel="Number of features",ylabel="Mean squared error")
    ax.legend(frameon=False)
    fig.savefig(folder / "double_descent.png", dpi=220)
    plt.close(fig)


@plt.rc_context()
def plot_depth():
    tables = []
    for depth, prefix in FILES.items():
        runs = pd.read_csv(out / f"{prefix}_runs.csv")
        scores = runs.pivot(index="seed", columns="split", values="macro_f1")
        assert list(scores.index) == list(range(SEED, SEED+5))
        assert scores.columns.tolist() == ["iid", "shift"] and scores.notna().all().all()
        tn, fp, fn, tp = runs[["tn","fp","fn","tp"]].to_numpy().T
        np.testing.assert_allclose(runs.macro_f1, tn/(2*tn+fp+fn) + tp/(2*tp+fp+fn))
        tables.append(runs.assign(depth=depth))
    stats = pd.concat(tables).groupby(["split","depth"]).macro_f1.agg(["mean","std"])
    base = pd.read_csv(out / "classification.csv")
    logistic = base.loc[base.model == "logistic"].set_index("split")
    assert sorted(logistic.index) == ["iid", "shift"]
    np.testing.assert_allclose(logistic.macro_f1,
        logistic.tn/(2*logistic.tn+logistic.fp+logistic.fn) +
        logistic.tp/(2*logistic.tp+logistic.fp+logistic.fn))
    plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"font.size":15})
    fig, ax = plt.subplots(figsize=(12,6))
    for split, label, offset, color, marker in [
        ("iid","Random split",-.15,"#297d80","o"),
        ("shift","High to low abundance",.15,"#a52c61","s")]:
        s = stats.loc[split]
        x = s.index + offset
        ax.errorbar(x,s["mean"],yerr=s["std"],fmt=marker,ms=8,capsize=5,
                    color=color,label=label,lw=2)
        score = logistic.loc[split,"macro_f1"]
        ax.plot(offset, score, marker=marker, ms=8, color=color)
        for pos, mean in zip([offset, *x], [score, *s["mean"]]):
            ax.annotate(f"{mean:.3f}",(pos,mean),xytext=(-10 if offset<0 else 10,0),
                        textcoords="offset points",ha="right" if offset<0 else "left",
                        va="center",color=color,fontsize=13)
    ax.set(xticks=[0,*FILES],xlim=(-1.1,9.1),
           xticklabels=["Logistic regression", *[f"{d} hidden layers" for d in FILES]],ylabel="Test macro F1")
    ax.grid(axis="y",color="#e3e8e8")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.legend(frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,1))
    fig.suptitle("Macro F1 by model and split",fontsize=21)
    fig.text(.5,.025,"Logistic regression uses one fit per split. Neural networks show the mean ±1 standard deviation across five seeds.",
             ha="center",fontsize=12,color="#475569")
    fig.tight_layout(rect=(0,.065,1,.98))
    fig.savefig(folder / "macro_f1_depth.png",dpi=220)
    plt.close(fig)


@plt.rc_context()
def confusion():
    base = pd.read_csv(out / "classification.csv")
    models = {"Logistic regression": base[base.model == "logistic"]}
    models["4-layer neural network"] = pd.read_csv(out / f"{FILES[4]}_runs.csv")

    plt.rcParams.update({"font.family":"serif", "font.serif":["Times New Roman","DejaVu Serif"]})
    fig, axes = plt.subplots(2, len(models), figsize=(10, 5.6))
    fig.subplots_adjust(left=.19, right=.98, top=.74, bottom=.045, hspace=.4, wspace=.12)
    fig.suptitle("Confusion matrices", fontsize=23, y=.98)
    for i, (split, title) in enumerate([("iid","Random split"),("shift","Abundance split")]):
        for j, (model, df) in enumerate(models.items()):
            ax = axes[i,j]
            runs = df[df.split == split]
            if j:
                assert sorted(runs.seed) == list(range(SEED, SEED+5))
            else:
                assert len(runs) == 1
            counts = runs[["tn","fp","fn","tp"]].to_numpy().reshape(-1,2,2)
            totals = counts.sum(axis=2)
            if j == 0:
                reference = totals[0]
            assert (totals == reference).all() and reference.sum() == 1500
            rates = (counts / totals[:,:,None]).mean(axis=0)
            np.testing.assert_allclose(rates.sum(axis=1),1)
            ax.set(xlim=(0,2),ylim=(2,0))
            ax.axis("off")
            for (r,c), value in np.ndenumerate(rates):
                color = ("#226b70" if i == 0 else "#813258") if r == c else ("#e2f1f0" if i == 0 else "#f5e8ef")
                ax.add_patch(plt.Rectangle((c,r),1,1,facecolor=color,edgecolor="white",lw=2))
                ax.text(c+.5,r+.5,f"{value:.1%}",ha="center",va="center",fontsize=18,
                        weight="bold",color="white" if r==c else "#253440")
            if i == 0:
                ax.text(1,-.48,model,ha="center",fontsize=16,weight="bold")
            for k, name in enumerate(["Survive","Delete"]):
                ax.text(k+.5,-.1,"Pred. " + name.lower(),ha="center",fontsize=14)
                if j == 0:
                    ax.text(-.09,k+.5,name,ha="right",va="center",fontsize=15)
            if j == 0:
                ax.text(-.09,-.1,title,ha="right",fontsize=15,weight="bold")
    fig.savefig(folder / "confusion_matrices.png", dpi=220)
    plt.close(fig)


def render(stage=None):
    folder.mkdir(exist_ok=True)
    if stage in (None, "prepare", "shift"):
        abundance()
    if stage in (None, "shift"):
        shuffle()
    if stage in (None, "regression"):
        regression()
    if stage in (None, "classification"):
        plot_depth()
        confusion()


if __name__ == "__main__":
    render()
