#!/usr/bin/env python3
"""TopoGeoScore-inspired reimplementation (Hazratian et al., arXiv:2605.08870v2).
Source-only fit. Not authors' code. Use print_paper_tables.py for evaluation.
Paper defaults: mutual k=10, <=100 points/class, L2 embeddings, 1500 projected
steps, lambda=1, margin=.5, mu=.001. Same balanced points across encoders.
Underspecified choices: weighted walk idleness=.5, Euclidean edge lengths,
Sinkhorn reg=.05 times median edge length, 150 iterations; topology = mean
of anchor-standardized Hodge logdet, spectral entropy, beta1 and total finite
H0/H1 persistence (then z-normalized). Anchor statistics shared across views.
Positive views: exact rotation (reuse invariant features), Gaussian noise
(.01 times RMS coordinate), 90% subsample without replacement, 5% shared
feature dropout, PCA retaining 95% centered variance then L2 normalization.
Negative views: label permutation, independent feature-column permutation.
Rewiring omitted (also not reported in paper Table 4). Default uses source
VALID as paper; --source-split test uses our audit split. No target inputs
or labels are loaded.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from scipy.linalg import eigvalsh
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ccaudit.config import load_config, domain_dir
from ccaudit.manifest import load_manifest, source_splits
from ccaudit.extract import embedding_path, load_embeddings


# Return the number of fixed source splits.
def n_splits(cfg):
    return 1 if cfg['split']['mode'] == 'official' else int(cfg['split'].get('replicates',1))


# Load cached embeddings aligned to manifest sample IDs.
def get_embeddings(cfg, encoder, dataset, ids):
    path = embedding_path(cfg, encoder, dataset, 'clean')
    if not path.is_file():
        return None
    return load_embeddings(path, ids).astype(np.float64)

NAMES = ['torsion','ricci','hodge_logdet','hodge_entropy','beta1','ph0','ph1']
POS = ['rotate','noise','subsample','dropout','pca']
NEG = ['label_shuffle','feature_shuffle']


# L2-normalize feature rows.
def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


# Compute finite Vietoris–Rips persistence lengths.
def persistence(d):
    # Ripser computes Vietoris-Rips diagrams with distance threshold filtration.
    # Small dependency-free exact fallback for synthetic tests only.
    try:
        from ripser import ripser
    except ImportError:
        if len(d)>25:
            raise ImportError('Install ripser: python -m pip install ripser')
        n=len(d); edges=sorted((d[i,j],i,j) for i in range(n) for j in range(i+1,n))
        ei={(i,j):k for k,(_,i,j) in enumerate(edges)}
        parent=list(range(n))
        # Find a union-find root for the persistence fallback.
        def root(i):
            while parent[i]!=i: i=parent[i]
            return i
        h0=0.
        for val,i,j in edges:
            a,b=root(i),root(j)
            if a!=b: parent[a]=b; h0+=val
        piv={}; h1=0.
        triangles=sorted((max(d[i,j],d[i,k],d[j,k]),i,j,k) for i in range(n) for j in range(i+1,n) for k in range(j+1,n))
        for val,i,j,k in triangles:
            col=(1<<ei[i,j])|(1<<ei[i,k])|(1<<ei[j,k])
            while col:
                p=col.bit_length()-1
                if p in piv: col^=piv[p]
                else:
                    piv[p]=col; h1+=val-edges[p][0]; break
        return h0,h1
    dg=ripser(d,distance_matrix=True,maxdim=1)['dgms']
    return tuple(float(np.sum(a[np.isfinite(a[:,1]),1]-a[np.isfinite(a[:,1]),0])) for a in dg)


# Compute mutual-neighbor geometry and topology features for TopoGeoScore.
def graph_features(x,k):
    d=cdist(x,x); n=len(x); k=min(k,n-1)
    order=d.copy(); np.fill_diagonal(order,np.inf)
    nn=np.argsort(order,axis=1,kind='stable')[:,:k]
    a=np.zeros((n,n),bool); a[np.arange(n)[:,None],nn]=True; a=a&a.T
    sig=np.maximum(d[np.arange(n),nn[:,-1]],1e-10)
    w=np.where(a,np.exp(-d*d/np.maximum(sig[:,None]*sig[None,:],1e-20)),0.)
    deg=w.sum(1); inv=np.zeros(n); inv[deg>0]=1/np.sqrt(deg[deg>0])
    lap=np.diag((deg>0).astype(float))-inv[:,None]*w*inv[None,:]
    ev=eigvalsh(lap); torsion=np.log(ev[ev>1e-9]).sum()
    edges=np.argwhere(np.triu(a,1)); m=len(edges)
    if not m: raise ValueError('No mutual edges; cannot estimate curvature')
    # Vectorized Sinkhorn transport over all graph edges; pad neighbor supports.
    edge_lengths=np.where(a,np.maximum(d,1e-10),0.)
    path=shortest_path(edge_lengths,directed=False)
    supports=np.tile(np.arange(n)[:,None],(1,k+1)); mass=np.zeros((n,k+1)); mass[:,0]=.5
    for i in range(n):
        ns=np.flatnonzero(a[i]); supports[i,1:1+len(ns)]=ns
        if len(ns): mass[i,1:1+len(ns)]=.5*w[i,ns]/deg[i]
        else: mass[i,0]=1.
    i,j=edges.T; p,q=mass[i],mass[j]
    cost=path[supports[i,:,None],supports[j,None,:]]
    reg=max(.05*np.median(d[i,j]),1e-10)
    kernel=np.exp(-np.minimum(cost/reg,690)); u=np.ones_like(p); v=np.ones_like(q)
    for _ in range(150):
        u=p/np.maximum(np.einsum('bij,bj->bi',kernel,v),1e-300)
        v=q/np.maximum(np.einsum('bij,bi->bj',kernel,u),1e-300)
    plan=u[:,:,None]*kernel*v[:,None,:]
    curvature=np.mean(1-(plan*cost).sum((1,2))/path[i,j])
    # Hodge 1-Laplacian of the unweighted 2D clique complex.
    b1=np.zeros((n,m)); b1[i,np.arange(m)]=-1; b1[j,np.arange(m)]=1
    h=b1.T@b1; ei={tuple(e):l for l,e in enumerate(edges)}
    for i,j in edges:
        for t in np.flatnonzero(a[i]&a[j]):
            if t<=j: continue
            ids=[ei[i,j],ei[i,t],ei[j,t]]; s=np.array([1.,-1.,1.]); h[np.ix_(ids,ids)]+=np.outer(s,s)
    ev=eigvalsh(h); nz=ev[ev>1e-8]; prob=nz/nz.sum()
    ph0,ph1=persistence(d)
    return np.array([torsion,curvature,np.log(nz).sum(),-(prob*np.log(prob)).sum(),m-len(nz),ph0,ph1])


# Average the graph features across diagnosis classes.
def features(x,y,k):
    return np.mean([graph_features(x[y==c],k) for c in np.unique(y)],axis=0)


# Build the source-only structure-preserving and disrupting views.
def views(x,y,k,seed):
    rng=np.random.default_rng(seed); x=unit(x); base=features(x,y,k)
    keep=np.concatenate([rng.choice(np.flatnonzero(y==c),max(2,int(.9*(y==c).sum())),replace=False) for c in np.unique(y)])
    mask=rng.random(x.shape[1])>=.05
    if not mask.any(): mask[0]=True
    xc=x-x.mean(0); u,s,v=np.linalg.svd(xc,full_matrices=False)
    r=np.searchsorted(np.cumsum(s*s),.95*np.sum(s*s))+1
    xp=unit((u[:,:r]*s[:r])@v[:r]+x.mean(0))
    shuffled=np.column_stack([rng.permutation(x[:,j]) for j in range(x.shape[1])])
    return {'anchor':base,'rotate':base.copy(),
        'noise':features(unit(x+rng.normal(0,.01/np.sqrt(x.shape[1]),x.shape)),y,k),
        'subsample':features(x[keep],y[keep],k),
        'dropout':features(unit(x[:,mask]),y,k), 'pca':features(xp,y,k),
        'label_shuffle':features(x,np.random.default_rng(seed+10001).permutation(y),k),
        'feature_shuffle':features(unit(shuffled),y,k)}


# Fit nonnegative TopoGeoScore weights without external labels.
def fit_scores(raw):
    # raw [encoder,view,feature]; anchor-only normalization shared across views.
    a=raw[:,0]; mean=a.mean(0); sd=a.std(0); active=sd>1e-10
    z=np.zeros_like(raw); z[:,:,active]=(raw[:,:,active]-mean[active])/sd[active]
    omega=z[:,:,2:].mean(2); os=omega[:,0].std()
    omega=(omega-omega[:,0].mean())/os if os>1e-10 else np.zeros_like(omega)
    delta=np.abs(z[:,:,0]+z[:,:,1]); g=np.stack([z[:,:,0],-z[:,:,1],omega,delta,omega*delta],axis=2)
    A=(g[:,0,None]-g[:,1:1+len(POS)]).reshape(-1,5)
    B=(g[:,1+len(POS):]-g[:,0,None]).reshape(-1,5)
    # Projected subgradient descent for paper Eq. 4; decreasing step size.
    w=np.zeros(5); scale=max(1.,2*np.linalg.norm(A,2)**2/len(A)+.002,np.max(np.linalg.norm(B,axis=1)))
    # Evaluate the TopoGeoScore optimization objective.
    def loss(w): return np.mean((A@w)**2)+np.maximum(.5-B@w,0).mean()+.001*(w@w)
    best=w.copy(); bestloss=loss(w)
    for t in range(1500):
        grad=2*A.T@(A@w)/len(A)-B.T@((B@w)<.5).astype(float)/len(B)+.002*w
        w=np.maximum(0,w-grad/(scale*np.sqrt(1+t/50)))
        l=loss(w)
        if l<bestloss: best,bestloss=w.copy(),l
    w=best; score=g@w
    return g,w,score,{'weights':w.tolist(),'loss':float(bestloss),'zero_weight_loss':.5,
        'positive_mean_abs_delta':float(np.abs(score[:,1:6]-score[:,0,None]).mean()),
        'negative_mean_delta':float((score[:,6:]-score[:,0,None]).mean()),
        'negative_margin_fraction':float(np.mean(score[:,6:]-score[:,0,None]>=.5)),
        'anchor_feature_mean':mean.tolist(),'anchor_feature_sd':sd.tolist()}


# Read command-line options, run the experiment and save the results.
def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config',required=True); p.add_argument('--encoders',nargs='+'); p.add_argument('--source-split',choices=['valid','test'],default='valid')
    p.add_argument('--points-per-class',type=int,default=100); p.add_argument('--k',type=int,default=10); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args(); cfg=load_config(args.config); out=domain_dir(cfg)/'baselines'/'topogeoscore'; out.mkdir(parents=True,exist_ok=True)
    src=load_manifest(cfg,cfg['source']); y=src.y.to_numpy(); encs=args.encoders or cfg['encoders']
    from ccaudit.manifest import summarize
    print(summarize(src,cfg['source']))
    if len(set(encs)) != len(encs) or not set(encs) <= set(cfg['encoders']):
        raise ValueError('Choose unique configured encoders')
    if args.encoders or args.source_split != 'valid' or args.points_per_class != 100 or args.k != 10 or args.seed != 42:
        out=out/'nonpaper_run'; out.mkdir(parents=True,exist_ok=True)
    if len(encs)<3: p.error('Need >=3 encoders for shared normalization and weight fit')
    if args.points_per_class<3 or args.k<1: p.error('Invalid sample count/k')
    all_scores=[]; fit_info=[]
    with threadpool_limits(limits=args.threads):
        for rep in range(n_splits(cfg)):
            # Official splits may have a single-class validation set; do not silently switch split.
            ix=np.flatnonzero(src.split.to_numpy()==args.source_split) if cfg['split']['mode']=='official' else source_splits(cfg,src,rep)[args.source_split]
            classes=np.unique(y); counts=[np.sum(y[ix]==c) for c in classes]; n=int(min([args.points_per_class]+counts))
            if n<3: raise ValueError(f'{args.source_split} class counts {counts}: insufficient samples. Explicitly choose --source-split test if appropriate.')
            rng=np.random.default_rng(args.seed+rep); sel=np.concatenate([rng.choice(ix[y[ix]==c],n,replace=False) for c in classes]); k=min(args.k,n-1)
            pd.DataFrame({'sample_id':src.sample_id.iloc[sel].to_numpy(),'y':y[sel]}).to_csv(out/f'source_samples_split{rep}.csv',index=False)
            print(f'Split {rep}: {n} samples/class, k={k}',flush=True); raws=[]
            for enc in encs:
                x=get_embeddings(cfg,enc,cfg['source'],src.sample_id)
                if x is None: raise FileNotFoundError(f'Missing source embeddings for {enc}')
                v=views(x[sel],y[sel],k,args.seed+rep); raw=np.stack([v[t] for t in ['anchor']+POS+NEG]); raws.append(raw)
                if not np.isfinite(raw).all(): raise ValueError(f'Nonfinite geometry features: {enc}')
                print(f'[{enc}] geometry complete',flush=True)
            raw=np.stack(raws); g,w,s,info=fit_scores(raw); info.update(split=rep,n_per_class=n,k=k,source_split=args.source_split); fit_info.append(info)
            for j,enc in enumerate(encs): all_scores.append(dict(encoder=enc,split=rep,topogeoscore=s[j,0]))
        per=pd.DataFrame(all_scores); per.to_csv(out/'topogeo_per_split.csv',index=False); scores=per.drop(columns='split').groupby('encoder',sort=False).mean().reset_index(); scores.to_csv(out/'topogeo_scores.csv',index=False)
        (out/'topogeo_fit.json').write_text(json.dumps(fit_info,indent=2))
    print(scores.round(6).to_string(index=False))
    print(f'Done: {out}')

if __name__=='__main__': main()
