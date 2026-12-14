#!/usr/bin/env python3
"""Compare concept retention and residual leakage on the current MIDL encoders.

Place in scripts/. Reuses current decomposition and existing LEACE NPZ outputs.
Optional neural baselines reuse the earlier scripts' original model training and
extraction functions (not their obsolete data loaders). All probes use train-only
scaling and fixed unweighted logistic regression C=0.1 by default.
"""
from __future__ import annotations
import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# Import a local neural baseline adapter by its file path.
def load_module(path, name):
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Missing earlier baseline script: {path}. Supply its path or omit that method.')
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Verify that the saved LEACE components match the current source data.
def checked_leace(path, H, C, ids, names, sp):
    with np.load(path, allow_pickle=False) as f:
        expected = {'sample_id': ids, 'concept_names': names, 'C': C, **sp}
        for key, value in expected.items():
            if not np.array_equal(f[key], value):
                raise ValueError(f'{path}: {key} differs from current source data')
        if f['H'].shape != H.shape or not np.allclose(f['H'], H, atol=2e-6, rtol=1e-6):
            raise ValueError(f'{path}: full embeddings differ')
        hc, r = f['Hc'].astype(float), f['R'].astype(float)
    if hc.shape != H.shape or r.shape != H.shape or np.linalg.norm(H-hc-r)/max(np.linalg.norm(H),1e-12)>2e-6:
        raise ValueError(f'{path}: additive reconstruction failed')
    return hc, r


# Remove residual variation predicted by concept logits using training-only ridge.
def ridge_adjust(z, r, tr, alpha):
    return r - Ridge(alpha=alpha).fit(z[tr], r[tr]).predict(z)


# Fit concept probes on training rows and evaluate their test AUROCs.
def probe_rows(enc, rep, reps, C, names, sp, probe_C):
    rows = []
    tr = sp['train']
    for label, x in reps.items():
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(C) or not np.isfinite(x).all():
            raise ValueError(f'{enc} {label}: invalid representation')
        for j, name in enumerate(names):
            probe = make_pipeline(StandardScaler(), LogisticRegression(C=probe_C,
                solver='liblinear', max_iter=2000, random_state=42))
            probe.fit(x[tr], C[tr,j])
            for split in ('test',):
                ix = sp[split]
                auc = (roc_auc_score(C[ix,j], probe.decision_function(x[ix]))
                       if np.unique(C[ix,j]).size == 2 else np.nan)
                rows.append(dict(encoder=enc, replicate=rep, representation=label,
                    concept=name, split=split, probe_C=probe_C, auc=auc))
    return rows


# Read command-line options, run the experiment and save the results.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--encoders',nargs='+')
    p.add_argument('--methods',nargs='+',choices=['proposed','leace','dcrm','gan'],default=['proposed','leace','dcrm','gan'])
    p.add_argument('--dcrm-script',type=Path,default=ROOT/'scripts'/'02_concept_residual_dcrm_official.py')
    p.add_argument('--gan-script',type=Path,default=ROOT/'scripts'/'02_concept_residual_dispel_gan.py')
    p.add_argument('--dcrm-repo',type=Path,default=ROOT/'concept-residual-models')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--probe-C',type=float,default=.1)
    args=p.parse_args()
    from ccaudit.config import load_config,domain_dir
    from ccaudit.manifest import load_manifest,concept_columns,source_splits
    from ccaudit.extract import embedding_path,load_embeddings
    from ccaudit.decomposition import fit_decomposition,usable_concepts
    cfg=load_config(args.config); root=domain_dir(cfg)
    src=load_manifest(cfg,cfg['source']); names_all=concept_columns(src)
    from ccaudit.manifest import summarize
    print(summarize(src, cfg['source']))
    C_all=src[names_all].to_numpy(int); y=src['y'].to_numpy(np.int64); ids=src['sample_id'].to_numpy(str)
    encoders=list(args.encoders or cfg['encoders']); methods=list(dict.fromkeys(args.methods))
    if len(set(encoders)) != len(encoders) or not set(encoders) <= set(cfg['encoders']):
        raise ValueError('Choose unique configured encoders')
    out=root/'ablations'/'concept_decomposition_probes'/('_'.join(methods))
    if args.encoders: out=out/'subset'
    out.mkdir(parents=True,exist_ok=True)
    n_rep=1 if cfg['split']['mode']=='official' else int(cfg['split'].get('replicates',1))
    alpha=float(cfg['decomposition']['ridge_alpha']); c=float(cfg['decomposition']['concept_C'])
    dcrm=load_module(args.dcrm_script,'legacy_dcrm') if 'dcrm' in methods else None
    official=dcrm.ensure_authors_repository(args.dcrm_repo) if dcrm else None
    gan=load_module(args.gan_script,'legacy_gan') if 'gan' in methods else None
    if gan:
        import torch
        device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else ('cpu' if args.device=='auto' else args.device))
        torch.set_num_threads(4)
    # Preflight missing inputs before starting expensive neural training.
    for enc in encoders:
        if not embedding_path(cfg,enc,cfg['source'],'clean').is_file():
            raise FileNotFoundError(f'{enc}: missing source embedding file')
        if 'leace' in methods:
            for rep in range(n_rep):
                path=root/'leace_decomposition'/enc/f'split_{rep}.npz'
                if not path.is_file(): raise FileNotFoundError(path)
    rows=[]
    for enc in encoders:
        X=load_embeddings(embedding_path(cfg,enc,cfg['source'],'clean'),ids).astype(np.float64)
        for rep in range(n_rep):
            sp={k:np.asarray(v,dtype=int) for k,v in source_splits(cfg,src,rep).items() if k in ('train','valid','test')}
            masks={k:np.isin(np.arange(len(X)),ix) for k,ix in sp.items()}
            keep=usable_concepts(C_all,names_all,sp['train']); names=np.asarray([names_all[j] for j in keep],dtype=str); C=C_all[:,keep]
            if len(names)==0: raise ValueError('No retained concepts')
            model=fit_decomposition(X,C,masks['train'],concept_C=c,ridge_alpha=alpha)
            T=model.transform(X); H=T['H']; h=H.astype(np.float32); cf=C.astype(np.float32)
            rawH=(X-model.H_mean)/model.H_scale
            reps={}
            if 'proposed' in methods:
                reps.update({'Proposed Hc':T['Hc'],
                    'Geometric R':(rawH-(rawH@model.Q)@model.Q.T).astype(np.float32), 'Proposed R':T['R']})
            if 'leace' in methods:
                hc,r=checked_leace(root/'leace_decomposition'/enc/f'split_{rep}.npz',H,C,ids,names,sp)
                reps.update({'LEACE Hc':hc,'LEACE R':r})
            run=out/'neural'/enc/f'split_{rep}'
            if dcrm:
                d=run/'dcrm'; d.mkdir(parents=True,exist_ok=True)
                opts=SimpleNamespace(seed=42,torch_threads=4,residual_dim=64,mi_hidden_dim=512,mi_lr=1e-3,
                    beta=1.,lr=1e-4,weight_decay=4e-6,batch_size=64,epochs=200,patience=20,
                    device=args.device,reuse_checkpoint=False,checkpoint=None,_encoder_out=d)
                lightning,*_=dcrm.fit_model(h,cf,y,masks,opts,official)
                z,r,_=dcrm.extract_outputs(lightning,h,opts.batch_size)
                reps.update({'DCRM C':z,'DCRM R':r,'DCRM adjusted R':ridge_adjust(z,r,sp['train'],alpha)})
                np.savez_compressed(d/'representations.npz',C_dcrm=z,R_dcrm=r,sample_id=ids,concept_names=names)
            if gan:
                g=run/'gan'; g.mkdir(parents=True,exist_ok=True)
                opts=SimpleNamespace(seed=42,hidden_dim=256,latent_dim=64,lr=1e-4,batch_size=64,epochs=100,
                    patience=20,critic_steps=5,gp_weight=10.,lambda_adv=1.,lambda_recon=1.,lambda_cls=1.,lambda_dispel=1.)
                ckpt=gan.train_model(h,cf,masks,opts,g,device)
                z,latent,r,*_=gan.extract_from_checkpoint(ckpt,h,opts,device,expected_concept_count=len(names))
                reps.update({'GAN C latent':latent.reshape(len(h),-1),'GAN R':r,'GAN adjusted R':ridge_adjust(z,r,sp['train'],alpha)})
                np.savez_compressed(g/'representations.npz',C_gan_logits=z,C_gan_latent=latent,R_gan=r,sample_id=ids,concept_names=names)
            rows.extend(probe_rows(enc,rep,reps,C,names,sp,args.probe_C))
            pd.DataFrame(rows).to_csv(out/'per_concept.csv',index=False)
            print(f'[{enc} split={rep}] complete',flush=True)
    frame=pd.DataFrame(rows)
    per=frame.groupby(['encoder','replicate','representation','split'],sort=False).agg(mean_auc=('auc','mean'),n_concepts=('auc','count')).reset_index()
    per.to_csv(out/'per_encoder_split.csv',index=False)
    summary=per.groupby(['encoder','representation','split'],sort=False).agg(mean_auc=('mean_auc','mean'),min_n_concepts=('n_concepts','min')).reset_index()
    summary.to_csv(out/'per_encoder.csv',index=False)
    print(summary[summary.split=='test'].groupby('representation')[['mean_auc']].mean().round(4).to_string())
    print(f'[saved] {out}')

if __name__=='__main__': main()
