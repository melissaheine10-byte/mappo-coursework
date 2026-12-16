"""Summarise complete paired panels. Inference is across training seeds."""
from itertools import product
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt
from train import ROOT, ARMS, STEPS, SEEDS, np

METRICS = ['coverage','return','distance','overlaps']
LABELS = ['Distinct landmarks','Original return','Assignment distance','Pair-steps']
COLORS = ['#265985','#bc4816','#16765d']
OUT = ROOT/'analysis'
K = np.array(STEPS)/1000
CRIT = t.ppf(.975,4)


def summarise(x):
    m = x.mean()
    sd = x.std(ddof=1)
    half = CRIT*sd/np.sqrt(5)
    return dict(mean=m,sd=sd,lower=m-half,upper=m+half)


def plot_line(ax,x,color,label):
    m = x.mean(axis=0)
    err = CRIT*x.std(axis=0,ddof=1)/np.sqrt(5)
    ax.plot(K,m,'o-',color=color,label=label,ms=3)
    ax.fill_between(K,m-err,m+err,color=color,alpha=.12)
    ax.set_xscale('symlog',linthresh=20)
    ax.set_xticks(K,STEPS_LABEL)
    ax.grid(axis='y',alpha=.25)


STEPS_LABEL = [str(int(k)) for k in K]


def save(fig,name):
    fig.savefig(OUT/f'{name}.pdf',metadata={'CreationDate':None})
    fig.savefig(OUT/f'{name}.png',dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    panels = []
    for seed,arm in product(SEEDS,ARMS):
        df = pd.read_csv(ROOT/'runs'/str(seed)/arm/'episodes.csv')
        assert (df.seed==seed).all() and (df.arm==arm).all()
        assert len(df)==1536 and set(zip(df.steps,df.layout))==set(product(STEPS,range(92001,92257)))
        assert np.isfinite(df[METRICS]).all().all() and df.coverage.isin(range(4)).all()
        panels.append(df)
    means = pd.concat(panels).groupby(['arm','seed','steps'])[METRICS].mean()
    means.to_csv(OUT/'means.csv')
    assert means.xs(0,level='steps').groupby('seed').nunique().eq(1).all().all()
    tables = {arm:means.loc[arm] for arm in ARMS}
    for a,b in [('assignment','baseline'),('nearest','baseline'),('assignment','nearest')]:
        tables[a+' minus '+b] = tables[a]-tables[b]
    rows = []
    pairs = pd.DataFrame(index=list(SEEDS))
    for key,table in tables.items():
        for n,g in table.groupby(level='steps'):
            for metric in METRICS:
                rows.append(dict(series=key,metric=metric,steps=n,**summarise(g[metric])))
        cov = table.coverage.unstack()
        pairs[key+' change'] = cov[500000]-cov[20000]
        pairs[key+' mean coverage'] = np.trapz(cov.values,K,axis=1)/500
        pairs[key+' final'] = cov[500000]
    pairs.to_csv(OUT/'paired.csv',index_label='seed')
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    stats = pd.DataFrame({k:summarise(v) for k,v in pairs.items()}).T
    stats.to_csv(OUT/'contrasts.csv')
    print(stats)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(1,3,figsize=(10,3.25),layout='constrained')
    for ax,metric,label in zip(axes,METRICS,LABELS):
        for arm,c in zip(ARMS,COLORS):
            plot_line(ax,tables[arm][metric].unstack().values,c,arm.title())
        ax.set_title(label)
    axes[0].legend(fontsize=8)
    fig.supxlabel('Training steps (thousands, linear to 20k then logarithmic)',fontsize=10)
    save(fig,'learning')
    fig,ax = plt.subplots(figsize=(6,3.5),layout='constrained')
    ax.axhline(0,color='grey',lw=1)
    for arm,c in zip(ARMS[1:],COLORS[1:]):
        plot_line(ax,tables[arm+' minus baseline'].coverage.unstack().values,c,arm.title())
    ax.set(xlabel='Training steps (thousands)',ylabel='Coverage difference from baseline')
    ax.legend()
    save(fig,'effects')
    fig,axes = plt.subplots(2,2,figsize=(7,5),layout='constrained')
    for ax,metric,label in zip(axes.flat,METRICS,LABELS):
        for seed in SEEDS:
            ax.plot([a.title() for a in ARMS],[tables[a].loc[(seed,500000),metric] for a in ARMS],
                    'o-',ms=3,label=str(seed))
        ax.set_title(label)
    axes[0,0].legend(title='Seed',fontsize=7,ncol=2)
    save(fig,'final')
    fig,axes = plt.subplots(3,3,figsize=(7,7),sharex=True,sharey=True,layout='constrained')
    for j,arm in enumerate(ARMS):
        data = np.loadtxt(ROOT/'runs'/'11'/arm/'paths.csv',delimiter=',')
        for i,layout in enumerate(range(92001,92004)):
            a = data[data[:,0]==layout,2:].reshape(25,6,2)
            ax = axes[i,j]
            ax.set_aspect('equal')
            for k,c in enumerate(COLORS):
                ax.plot(*a[:,k].T,color=c)
                ax.scatter(*a[0,k],marker='o',color=c,s=14)
                ax.scatter(*a[-1,k],marker='x',color=c,s=28)
                ax.add_patch(plt.Circle(a[0,k+3],.1,fill=False))
            if i==0: ax.set_title(arm.title())
            if j==0: ax.set_ylabel(str(layout))
    save(fig,'trajectories')
    primary = stats.loc['assignment minus baseline change']
    (OUT/'finding.md').write_text(
        f"From 20k to 500k steps, the assignment-minus-baseline coverage gap changed by "
        f"{primary['mean']:+.4f} landmarks (paired SD {primary.sd:.4f}, approximate 95% t "
        f"interval [{primary.lower:.4f}, {primary.upper:.4f}], five seeds on 256 shared layouts).\n")


if __name__ == '__main__':
    main()
