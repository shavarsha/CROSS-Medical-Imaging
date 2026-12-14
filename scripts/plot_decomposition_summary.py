#!/usr/bin/env python3
"""Recreate main-paper Figure 2: mean ± sample SD of test concept AUROC."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ccaudit.config import load_config, domain_dir

DOMAINS = [('dermatology', 'Dermoscopy'), ('mammography', 'Mammography'),
           ('retina', 'Retinal imaging')]
RESIDUAL = [('DCRM R', 'DCRM'), ('DCRM adjusted R', 'DCRM\n+ Ridge'),
            ('GAN R', 'GAN'), ('GAN adjusted R', 'GAN\n+ Ridge'),
            ('LEACE R', 'LEACE'), ('Geometric R', r'$\tilde{r}$' + '\n(Eq. 1)'),
            ('Proposed R', r'$r$'+ ' (Ours)' + '\n(Eq. 2)')]


# Read the input and output locations for Figure 2.
def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, help='Override the output root in paths.yaml')
    p.add_argument('--out', type=Path, default=ROOT/'paper_figures'/'figure2')
    return p.parse_args()


# Load the complete encoder-level decomposition results for one domain.
def load_domain(args, domain, concepts):
    cfg = load_config(ROOT/'configs'/f'{domain}.yaml')
    root = args.output_root/domain if args.output_root else domain_dir(cfg)
    path = root / 'ablations' / 'concept_decomposition_probes' / 'proposed_leace_dcrm_gan' / 'per_encoder.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing completed comparison: {path}. Run the decomposition comparison for {domain} first.')
    df = pd.read_csv(path)
    key = ['encoder', 'representation', 'split']
    needed = set(key + ['mean_auc', 'min_n_concepts'])
    if needed.difference(df.columns):
        raise ValueError(f'{path}: missing columns {sorted(needed.difference(df.columns))}')
    df = df[df['split'].eq('test')].copy()
    reps = [k for k, _ in concepts + RESIDUAL]
    df = df[df['representation'].isin(reps)]
    if df.duplicated(key).any():
        raise ValueError(f'{path}: duplicate encoder/representation rows')
    missing = set(reps).difference(df['representation'])
    if missing:
        raise ValueError(f'{path}: missing representations {sorted(missing)}. Check completed methods.')
    # Require every method to use the same encoder cohort; no silent dropping.
    counts = df.groupby('representation')['encoder'].apply(set)
    encoders = set.union(*counts)
    for method, present in counts.items():
        if present != encoders:
            raise ValueError(f'{path}: {method} missing encoders {sorted(encoders-present)}')
    if len(encoders) != 33:
        raise ValueError(f'{path}: expected 33 encoders, found {len(encoders)}')
    for col, upper in [('mean_auc', 1)]:
        values = pd.to_numeric(df[col], errors='raise').to_numpy()
        if not np.isfinite(values).all() or ((values < 0) | (values > upper + 1e-9)).any():
            raise ValueError(f'{path}: invalid {col} values')
    if (df['min_n_concepts'] <= 0).any():
        raise ValueError(f'{path}: no evaluable concepts for at least one representation')
    if df.groupby('encoder')['min_n_concepts'].nunique().gt(1).any():
        raise ValueError(f'{path}: unequal evaluable concept counts within an encoder')
    print(f'[{domain}] {len(encoders)} encoders; read {path}')
    configured = set(cfg['encoders'])
    if encoders != configured:
        raise ValueError(f'{domain}: encoder IDs differ from the paper configuration')
    return df, sorted(encoders)


# Each domain has one consistent color and marker in both panels.
DOMAIN_STYLES = {'dermatology': ('#7868A6', 'o'),
                 'mammography': ('#398C8C', 's'),
                 'retina': ('#BD7944', 'D')}


# Choose common axis limits that contain means, SDs and their labels.
def limits_for_panel(data, categories, metric, base, args):
    """Use compact common limits; expand if necessary to avoid hiding data."""
    lo, hi = base
    for df, _ in data:
        for key, _ in categories:
            v = df.loc[df.representation.eq(key), metric].to_numpy(float)
            sd = np.std(v, ddof=1) if len(v) > 1 else 0.
            ends = [v.mean()-sd, v.mean()+sd]
            if min(ends) < lo:
                lo = np.floor((min(ends)-.01)*20)/20
            if max(ends) > hi:
                hi = np.ceil((max(ends)+.01)*20)/20
    # The displayed mean +/- SD is not clipped even if its mathematical range
    # extends beyond AUROC's support (unusual for these data).
    # Reserve vertical room for the mean labels above the largest error bar.
    high = max(float(v.mean() + (v.std(ddof=1) if len(v)>1 else 0.))
               for df, _ in data for key, _ in categories
               for v in [df.loc[df.representation.eq(key), metric].to_numpy(float)])
    hi = max(hi, high + .24 * (hi-lo))
    return float(lo), float(hi)


# Draw one domain using the original Figure 2 point and error-bar style.
def draw_row(ax, df, encoders, categories, metric, domain, args, bottom, limits):
    wide = df.pivot(index='encoder', columns='representation', values=metric).loc[encoders]
    values = [wide[k].to_numpy(float) for k, _ in categories]
    loc = np.arange(1, len(categories)+1)
    c, marker = DOMAIN_STYLES[domain]
    for x, v, (key, label) in zip(loc, values, categories):
        ridge = 'adjusted' in key
        ours = key.startswith('Proposed')
        sd = np.std(v, ddof=1) if len(v)>1 else 0.
        ax.errorbar(x, v.mean(), yerr=sd, fmt=marker, color=c,
                    markerfacecolor='white' if ridge else c,
                    markeredgecolor=c, markeredgewidth=.85,
                    markersize=4.9 if ours else 4.3,
                    elinewidth=1.35 if ours else 1.1, capsize=2.6,
                    capthick=1.0, zorder=4)
        ax.annotate(f'{v.mean():.3f}', (x, v.mean()+sd),
                    xytext=(0, 2.4), textcoords='offset points',
                    ha='center', va='bottom', fontsize=5.6,
                    color=c, fontweight='bold' if ours else 'normal',
                    annotation_clip=False, zorder=5)
    ax.set_ylim(*limits)
    ref = .5
    if limits[0] <= ref <= limits[1]:
        ax.axhline(ref, color='#888888', ls=(0,(3,2)), lw=.65, zorder=0)
    # A small number of ticks prevents clutter in short panels.
    preferred = [.5,.65,.8] if len(categories)==4 else [.4,.5,.7]
    ticks = [t for t in preferred if limits[0]-1e-9<=t<=limits[1]+1e-9]
    if limits[1]>.96: ticks.append(1.)
    if limits[0]<.34: ticks.insert(0,round(limits[0],2))
    ax.set_yticks(ticks, [f'{t:g}' for t in ticks]); ax.set_ylim(*limits)
    ax.set_xlim(.48,len(categories)+.52)
    ax.set_xticks(loc, [label for _,label in categories])
    ax.tick_params(axis='x', length=0, pad=3, labelbottom=bottom, labelsize=6.4)
    ax.tick_params(axis='y', length=2, pad=2, width=.5, labelsize=6.4)
    ax.spines[['top','right']].set_visible(False)
    ax.spines['bottom'].set_visible(bottom)
    for side in ('left','bottom'):
        ax.spines[side].set_linewidth(.5); ax.spines[side].set_color('#929292')


# Read command-line options, run the experiment and save the results.
def main():
    args = get_args()
    concepts = [('DCRM C','DCRM'), ('GAN C latent','GAN'), ('LEACE Hc','LEACE'),
                ('Proposed Hc', r'$h^c$ (Ours)' + '\n(Eq. 2)')]
    data = [load_domain(args, domain, concepts) for domain, _ in DOMAINS]
    # Cross-domain consistency is expected in the current 33-encoder study.
    if any(set(encoders)!=set(data[0][1]) for _,encoders in data):
        raise ValueError('Encoder cohorts differ between domains; use the same encoder set.')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,
                         'font.weight':'normal','axes.titleweight':'bold',
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig, axes = plt.subplots(3,2,figsize=(7.0,2.35),sharex='col',sharey='col',
                             gridspec_kw={'width_ratios':[4,7]})
    residual_metric = 'mean_auc'
    concept_limits = limits_for_panel(data,concepts,'mean_auc',(.45,.85),args)
    residual_limits = limits_for_panel(data,RESIDUAL,residual_metric,
                                      (.35,.80),args)
    for row, ((domain, title), (df, encoders)) in enumerate(zip(DOMAINS,data)):
        draw_row(axes[row,0],df,encoders,concepts,'mean_auc',domain,args,row==2,concept_limits)
        draw_row(axes[row,1],df,encoders,RESIDUAL,residual_metric,domain,args,row==2,residual_limits)
    axes[0,0].set_title('(a) Concept retention', fontsize=8, fontweight='bold', pad=4)
    axes[0,1].set_title('(b) Residual concept leakage', fontsize=8, fontweight='bold', pad=4)
    fig.text(.012,.52,'Mean concept AUROC', rotation=90,ha='center',va='center',fontsize=7)
    handles = [Line2D([0],[0], marker=DOMAIN_STYLES[domain][1],
                      color=DOMAIN_STYLES[domain][0], linestyle='None',
                      markersize=4.7, label=title) for domain, title in DOMAINS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52,.996),
               ncol=3, frameon=False, fontsize=6.8, columnspacing=1.6,
               handletextpad=.35, borderaxespad=0., handlelength=1.)
    fig.subplots_adjust(left=.065,right=.995,top=.835,bottom=.17,hspace=.27,wspace=.17)
    print('[plot] Mean ± sample SD across encoders')
    print(f'[axis] concept={concept_limits}; residual={residual_limits}')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    # Save the actual means and SDs and compare means with the printed paper values.
    summary = pd.concat([df.groupby('representation').mean_auc.agg(['mean','std','count']).reset_index().assign(domain=domain)
                         for (domain,_),(df,_) in zip(DOMAINS,data)],ignore_index=True)
    summary = summary.merge(pd.read_csv(ROOT/'reference'/'figure2_manuscript_means.csv'),on=['domain','representation'],validate='one_to_one')
    summary['matches_paper_rounding'] = np.isclose(summary['mean'].round(3),summary.paper_mean_auc,rtol=0,atol=1e-10)
    summary.to_csv(args.out.with_name(args.out.stem+'_statistics.csv'),index=False)
    print(summary.round(6).to_string(index=False))
    print(f"Figure 2 means: {summary.matches_paper_rounding.sum()}/{len(summary)} match manuscript rounding.")
    for ext in ('.pdf','.png','.svg'):
        dest=args.out.with_suffix(ext)
        fig.savefig(dest,dpi=450 if ext=='.png' else 200,bbox_inches='tight', pad_inches=0.02)
        print(f'[saved] {dest}')
    plt.close(fig)

if __name__=='__main__':
    main()
