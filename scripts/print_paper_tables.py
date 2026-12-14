#!/usr/bin/env python3
"""Generate main-paper Tables 1–3 from encoder metrics, with nominal p and 95% CI."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ccaudit.config import load_config, domain_dir
from ccaudit.manifest import load_manifest, summarize
from ccaudit.stats import correlation, boot_ci

# Keep the manuscript labels and original metric columns together.
TARGETS = [('dermatology','ham10000','HAM10k'), ('dermatology','ph2','PH2'),
           ('dermatology','isic2019','ISIC'), ('dermatology','weighted','Dermoscopy W. Mean'),
           ('mammography','cmmd','CMMD'), ('retina','aptos','APTOS'),
           ('retina','messidor2','Messidor-2'), ('retina','weighted','Retina W. Mean')]
TABLE1 = [('ID AUC','id_auc'), ('Concept AUC','concept_carried_auc'),
          ('Entropy','entropy'), ('ECE','ece'), ('STAMP (prob)','stamp_class_prob'),
          ('STAMP (logit)','stamp_class_logit'), ('TopoGeoScore','topogeoscore'),
          ('Random','joint_dcrm_style'), ('S_C (Ours)','concept_sensitivity'),
          ('S_R (Ours)','residual_stability'), ('S_CROSS (Ours)','joint_proposed')]
TABLE2 = [('Random','joint_dcrm_style'), ('Rand. Conflict','joint_dcrm_opposite'),
          ('Matching','joint_nearest'), ('S_CROSS (unnorm.)','joint_unnormalized'),
          ('Magnitude Diff.','magnitude_balance'), ('Variance Diff.','variance_balance'),
          ('S_CROSS (Ours)','joint_proposed')]
TABLE3 = [('Random','joint_dcrm_style'), ('S_CROSS','joint_proposed')]
SIGNS = {'entropy':-1, 'ece':-1, 'topogeoscore':-1}
BOTH = ('id_auc','concept_variance_ratio','residual_variance_ratio')
EXPECTED_COUNTS = {'ham10000':10015,'ph2':200,'isic2019':15316,'cmmd':3220,'aptos':3662,'messidor2':1744}
EXPECTED_SPLITS = {'dermatology':(413,203,395),'mammography':(921,225,327),'retina':(383,149,223)}

# Validate the full 33-encoder cohort without changing its original ordering.
def load_metrics(cfg):
    root = domain_dir(cfg)
    df = pd.read_csv(root/'proposed_method'/'proposed_metrics.csv')
    geometry = pd.read_csv(root/'baselines'/'topogeoscore'/'topogeo_scores.csv')
    expected = list(cfg['encoders'])
    if len(expected)!=33 or len(set(expected))!=33:
        raise ValueError('Paper requires 33 distinct encoder IDs')
    for frame in (df,geometry):
        if frame.encoder.duplicated().any() or set(frame.encoder)!=set(expected):
            raise ValueError(f"{cfg['domain']}: expected the exact 33 configured encoder IDs")
    df = df.merge(geometry[['encoder','topogeoscore']],on='encoder',validate='one_to_one',sort=False)
    df = df.set_index('encoder').loc[expected].reset_index()
    src = load_manifest(cfg,cfg['source'])
    print(summarize(src,cfg['source']))
    counts = tuple(int((src.split==s).sum()) for s in ('train','valid','test'))
    if counts != EXPECTED_SPLITS[cfg['domain']]:
        raise ValueError(f"{cfg['domain']}: source split counts {counts} do not match paper {EXPECTED_SPLITS[cfg['domain']]}")
    weights = []
    cols = ['ood_auc_'+t for t in cfg['external']]
    for t in cfg['external']:
        manifest = load_manifest(cfg,t)
        print(summarize(manifest,t))
        n = len(manifest)
        if n != EXPECTED_COUNTS[t]:
            raise ValueError(f'{t}: {n} images, paper uses {EXPECTED_COUNTS[t]}')
        weights.append(n)
    auc = df[cols].to_numpy(float)
    if not np.isfinite(auc).all() or ((auc<0)|(auc>1)).any():
        raise ValueError('Invalid or missing external AUROC')
    df['ood_auc_weighted'] = np.average(auc,axis=1,weights=weights)
    print(f"{cfg['domain']}: {len(df)} encoders; OOD image counts {dict(zip(cfg['external'],weights))}")
    return df

# Compute one coefficient and its uncertainty using the original encoder bootstrap.
def estimate(df, metric, outcome, controls, rank, n_boot=2000, seed=0):
    cols = list(dict.fromkeys([metric,outcome,*controls]))
    x0 = df[cols].to_numpy(float)
    if len(df)!=33 or not np.isfinite(x0).all():
        raise ValueError(f'{metric}/{outcome}: expected 33 complete encoder rows')
    x = SIGNS.get(metric,1)*df[metric].to_numpy(float)
    y = df[outcome].to_numpy(float)
    z = df[list(controls)].to_numpy(float) if controls else None
    if len(controls)==1:
        z=z[:,0]
    idx = np.random.default_rng(seed).integers(0,len(df),(n_boot,len(df)))
    r,p = correlation(x,y,z,rank)
    lo,hi,nv = boot_ci(x,y,z,rank,idx) if np.isfinite(r) else (np.nan,np.nan,0)
    if not np.isfinite([r,p,lo,hi]).all():
        raise ValueError(f'{metric}/{outcome}: undefined correlation or bootstrap interval')
    return dict(correlation=('partial_' if controls else '')+('spearman' if rank else 'pearson'),
                controls='+'.join(controls) or 'none',n=len(df),aligned_rho=r,p=p,
                ci_low=lo,ci_high=hi,boot_valid=nv,n_boot=n_boot,seed=seed)

# Calculate all paper cells; the ID reference is always marginal.
def calculate(frames, cfgs, mode):
    rank = 'spearman' in mode
    partial = mode.startswith('partial_')
    results=[]
    for number, rows in [(1,TABLE1),(2,TABLE2),(3,TABLE3)]:
        for domain,target,label in TARGETS:
            if target=='weighted' and number!=1:
                continue
            df = frames[domain]
            cfg = cfgs[domain]
            for method,metric in rows:
                controls = () if not partial or metric=='id_auc' else (BOTH if number==3 else ('id_auc',))
                record=estimate(df,metric,'ood_auc_'+target,controls,rank,
                                int(cfg['stats']['bootstrap']),int(cfg['stats']['seed']))
                results.append(dict(table=number,domain=domain,method=method,metric=metric,
                                    outcome='ood_auc_'+target,target_label=label,**record))
    return pd.DataFrame(results)

# Format the main tables with p-values, significance markers, and optional intervals.
def render(full, number, show_ci=False):
    rows={1:TABLE1,2:TABLE2,3:TABLE3}[number]
    columns=[t[2] for t in TARGETS if number==1 or t[1]!='weighted']
    data=[]
    for method,metric in rows:
        row={'Method':method}
        if number==2:
            row['Conflict'],row['Matching']={
                'joint_dcrm_style':('✗','✗'),'joint_dcrm_opposite':('✓','✗'),
                'joint_nearest':('✗','✓'),'joint_unnormalized':('✓','✓'),
                'magnitude_balance':('–','–'),'variance_balance':('–','–'),
                'joint_proposed':('✓','✓')}[metric]
        for label in columns:
            hit=full[(full.table==number)&(full.metric==metric)&(full.target_label==label)]
            if len(hit)!=1:
                raise ValueError(f'Missing or duplicate result: {number}/{metric}/{label}')
            r=hit.iloc[0]
            p='<0.001' if r.p<.001 else f'{r.p:.3f}'
            cell=f'{r.aligned_rho:.3f}'+('*' if r.p<.05 else '')+f' (p={p})'
            if show_ci:
                cell+=f' [{r.ci_low:.3f}, {r.ci_high:.3f}]'
            row[label]=cell
        data.append(row)
    return pd.DataFrame(data)

# Compare newly computed numbers against the manuscript and archived statistics.
def audit(full,out):
    expected=pd.read_csv(ROOT/'reference'/'manuscript_correlations.csv')
    keys=['table','domain','metric','outcome']
    merged=full.merge(expected,on=keys,validate='one_to_one')
    if len(merged)!=len(expected):
        raise ValueError('Manuscript comparison is missing cells')
    merged['matches_paper_rounding']=np.isclose(merged.aligned_rho.round(3),merged.paper_rho,atol=1e-10,rtol=0)
    merged['matches_paper_significance']=(merged.p<.05)==merged.paper_significant
    merged.to_csv(out/'manuscript_audit.csv',index=False)
    archive=pd.read_csv(ROOT/'reference'/'archived_statistics.csv')
    stats=full.merge(archive,on=keys,suffixes=('','_archive'),validate='one_to_one')
    fields=['aligned_rho','p','ci_low','ci_high']
    for field in fields:
        stats[field+'_matches']=np.isclose(stats[field],stats[field+'_archive'],atol=1e-9,rtol=1e-7)
    stats.to_csv(out/'archived_statistics_audit.csv',index=False)
    print(f"Manuscript: {int(merged.matches_paper_rounding.sum())}/{len(merged)} rounded correlations match; "
          f"{int(merged.matches_paper_significance.sum())}/{len(merged)} significance markers match.")
    print(f'Archived full-precision statistics available for {len(stats)}/{len(full)} cells.')

# Print and save the three tables in one command.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metric',default='partial_spearman',choices=['partial_spearman','raw_spearman','spearman','partial_pearson','raw_pearson','pearson'])
    p.add_argument('--show-ci',action='store_true')
    p.add_argument('--latex',action='store_true')
    p.add_argument('--config-dir',type=Path,default=ROOT/'configs')
    p.add_argument('--out',type=Path,default=ROOT/'paper_tables')
    args=p.parse_args()
    mode=args.metric if args.metric.startswith(('raw_','partial_')) else 'raw_'+args.metric
    domains=list(dict.fromkeys(t[0] for t in TARGETS))
    cfgs={d:load_config(args.config_dir/f'{d}.yaml') for d in domains}
    if any(cfgs[d]['encoders']!=cfgs[domains[0]]['encoders'] for d in domains):
        raise ValueError('All domains must use the same ordered encoder list')
    frames={d:load_metrics(cfg) for d,cfg in cfgs.items()}
    full=calculate(frames,cfgs,mode)
    out=args.out/mode; out.mkdir(parents=True,exist_ok=True)
    full.to_csv(out/'paper_statistics.csv',index=False)
    titles={1:'Source-only generalization assessment',2:'Ablation study',3:'Beyond component variability'}
    for number,title in titles.items():
        table=render(full,number,args.show_ci)
        print(f'\nTable {number}: {title} ({mode})')
        if number==1 and mode.startswith('partial_'):
            print('ID AUC is marginal; all other scores control for ID AUC.')
        if number==3:
            print('Controls: '+('+'.join(BOTH) if mode.startswith('partial_') else 'none (raw sensitivity analysis)'))
        print(table.to_string(index=False))
        table.to_csv(out/f'table{number}.csv',index=False)
        if args.latex:
            (out/f'table{number}.tex').write_text(table.to_latex(index=False,escape=True,caption=f'{title} ({mode})',label=f'tab:table{number}'))
    if mode=='partial_spearman':
        audit(full,out)
    print('\nNominal two-sided p-values; percentile 95% CI from encoder-row bootstrap.')
    print(f'[saved] {out}')

if __name__=='__main__':
    main()
