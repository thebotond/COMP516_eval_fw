"""Pooled-training conditional randomisation reference for decision evaluation.

Validity is conditional on an independent audit sample and exchangeable training
group labels under the common-distribution null. Synthetic data fitted to the
real training data generally violate this exchangeability assumption; in that
setting the reference provides an exploratory independent-sampling benchmark.
"""
from __future__ import annotations
from collections import defaultdict
import time
import numpy as np
import pandas as pd


def pooled_decision_reference(real_train, synthetic_train, audit, features, target,
                              classes, positive, scenarios, decision_design,
                              decision_values, seed, B, progress=True):
    """Return observed probabilities, source-specific reference draws and metadata.

    Group identical complete training rows and sample the real-training counts
    from the multivariate hypergeometric distribution. Its complement determines
    the synthetic-training counts. All original rows contribute to the calculation.
    Every observed and permuted model uses the same weighted fitting procedure,
    group sizes, outcome vocabulary, independent audit rows and policy tie order.
    """
    if B < 20:
        raise ValueError('Use at least 20 permutation replications.')
    cols=list(features)+[target]
    if real_train[cols].isna().any().any() or synthetic_train[cols].isna().any().any():
        raise ValueError('Complete preprocessed training rows are required.')
    if set(real_train[target].astype(str)) != set(classes) or not set(synthetic_train[target].astype(str)) <= set(classes):
        raise ValueError('The binary outcome vocabulary must match the reference.')
    stamp=time.perf_counter()
    a=real_train[cols].value_counts(sort=False,dropna=False).rename('real')
    b=synthetic_train[cols].value_counts(sort=False,dropna=False).rename('synthetic')
    counts=pd.concat([a,b],axis=1).fillna(0).astype(np.int64)
    support=counts.index.to_frame(index=False)
    wa=counts.real.to_numpy(dtype=np.int64);wb=counts.synthetic.to_numpy(dtype=np.int64)
    pooled=wa+wb
    assert wa.sum()==len(real_train) and wb.sum()==len(synthetic_train)
    design=decision_design(support,audit,features,target)
    pos=classes.index(positive)
    def prediction(w):
        return design.fit_predict(classes,seed,w)[:,pos]
    p=prediction(wa);q=prediction(wb)
    refs=defaultdict(list)
    rng=np.random.default_rng(seed+734902)
    for j in range(B):
        w=rng.multivariate_hypergeometric(pooled,int(wa.sum()))
        assert w.sum()==wa.sum() and np.all(w<=pooled)
        p0,q0=prediction(w),prediction(pooled-w)
        for sc in scenarios:
            for m,val in decision_values(p0,q0,audit,sc)[0].items():
                refs[sc,m].append(float(val[0]))
        if progress and ((j+1)%25==0 or j+1==B):
            print(f'  Decision permutation reference: {j+1}/{B}',flush=True)
    return p,q,dict(refs),dict(real_n=int(wa.sum()),synthetic_n=int(wb.sum()),
        distinct_pooled_rows=len(support),replications=B,seconds=time.perf_counter()-stamp)


def conservative_tail_probability(observed, reference, atol=1e-12):
    """Monte Carlo upper-tail probability with ties included."""
    r=np.asarray(reference,float);r=r[np.isfinite(r)]
    if not np.isfinite(observed) or not len(r):return np.nan
    return float((1+np.count_nonzero(r>=observed-atol))/(len(r)+1))


def boundary_summary(p,q,kind,value):
    """Descriptive probability changes, boundary proximity and allocation ties."""
    p,q=np.asarray(p,float),np.asarray(q,float)
    out={'mean_absolute_probability_difference':float(np.mean(np.abs(p-q)))}
    for name,z in [('real',p),('synthetic',q)]:
        if kind=='threshold':
            cut=value;tie=np.nan
        else:
            k=int(np.floor(value*len(z)))
            if not k:
                out[name+'_boundary_probability']=np.nan
                out[name+'_near_boundary_005']=np.nan
                out[name+'_near_boundary_02']=np.nan
                out[name+'_boundary_tie_fraction']=np.nan
                continue
            cut=np.partition(z,len(z)-k)[len(z)-k]
            tie=float(np.mean(z==cut))
        out[name+'_boundary_probability']=float(cut)
        out[name+'_near_boundary_005']=float(np.mean(np.abs(z-cut)<=.005))
        out[name+'_near_boundary_02']=float(np.mean(np.abs(z-cut)<=.02))
        out[name+'_boundary_tie_fraction']=tie
    return out
