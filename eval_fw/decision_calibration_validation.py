"""Conditional randomisation calibration of decision diagnostics.

Under an iid common-distribution training null, conditional on the pooled
training observations and an independent audit sample, all assignments of the
training labels with the observed group sizes are exchangeable. The grouped
hypergeometric sampler implements the same random allocations on finite support.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from framework_validation import Engine, analytic, empirical, HERE, endpoints, altered

# Extract the primary decision discrepancies from two predicted probability vectors.
def score(e,pa,pb,audit):
    out={}
    for sc in e['scenarios']:
        kind,t=sc
        vals,_,_=e['decision_values'](pa,pb,audit,sc)
        for m,v in vals.items():
            if m in ('Excess missed event rate','Excess false positive rate') or (m=='Net benefit deterioration' and kind=='threshold' and np.isclose(t,e['C_FP']/(e['C_FP']+e['C_FN']))):continue
            out[(f'{kind}={t:.6g}',m)]=v[0]
    return out

# Return probabilities for the positive outcome class.
def fit(des,w,seed):
    return des.fit_predict(['0','1'],seed,w)[:,1]

# Describe threshold proximity or ties at the allocation boundary.
def tie_stats(p,kind,value):
    if kind=='threshold':
        return float(np.mean(np.abs(p-value)<=.005)),float(np.mean(np.abs(p-value)<=.02)),np.nan
    k=int(np.floor(value*len(p)))
    if not k:return np.nan,np.nan,0.
    cut=np.partition(p,len(p)-k)[len(p)-k]
    return float(np.mean(np.abs(p-cut)<=.005)),float(np.mean(np.abs(p-cut)<=.02)),float(np.mean(p==cut))

# Compare reference methods under independent null or controlled alternative sampling.
def study(name,block,out,seed=20271221,B=199,R=100,n=1000000,alternative=False):
    # Each block uses a new development and calibration sample.
    names=['analytical','parity','cvd','diabetes']
    seed=seed+names.index(name)*100000+block*1000
    d,p,_=analytic(name=='parity') if name in ('analytical','parity') else empirical(name,HERE.parent)
    cfg=dict(n_dev=54719,n_real=6839,B=B,pilot=20,alpha=.05,threads=1)
    en=Engine(d,p,cfg,seed);e=en.e;D=cfg['n_dev'];N=cfg['n_real'];rng=np.random.default_rng(seed+1)
    # Fixed calibration audit, bootstrap both training groups from development.
    des0=e['DecisionDesign'](d,d,['x','z','g','h'],'y')
    # Audit codes allow prediction for the finite support once, preserving audit row order.
    def audit_sample():
        ix=rng.choice(len(d),N,p=p)
        return d.iloc[ix].reset_index(drop=True),ix
    # Match the training model in the evaluation notebook; refit with the original weighted logistic procedure.
    ca,ci=en.cal, pd.MultiIndex.from_frame(d).get_indexer(pd.MultiIndex.from_frame(en.cal))
    pdv=en.dev_w/en.dev_w.sum()
    # Reuse the same reference training predictions for both the fixed and the current audit.
    a0=[];b0=[]
    for i in range(B):
        a0.append(fit(des0,rng.multinomial(D,pdv),i))
        b0.append(fit(des0,rng.multinomial(n,pdv),i))
    a0,b0=np.array(a0),np.array(b0)
    old=pd.DataFrame([score(e,a[ci],b[ci],ca) for a,b in zip(a0,b0)])
    lim=old.quantile(.95,interpolation='higher').to_dict()
    records=[];ties=[];tick=time.perf_counter()
    # Vectorise policy comparison across refits. Ranking follows the same stable
    # audit-order tie rule as the evaluation notebook.
    # Evaluate common decision rules across a matrix of reference predictions.
    def batch_scores(a,b,ix,audit):
        a,b=a[:,ix],b[:,ix];y=audit.y.eq('1').to_numpy();out={}
        for kind,t in e['scenarios']:
            if kind=='threshold':u=a>=t;v=b>=t
            else:
                k=int(np.floor(t*len(y)));u=np.zeros(a.shape,bool);v=np.zeros(b.shape,bool)
                np.put_along_axis(u,np.argsort(-a,axis=1,kind='stable')[:,:k],True,axis=1)
                np.put_along_axis(v,np.argsort(-b,axis=1,kind='stable')[:,:k],True,axis=1)
            key=f'{kind}={t:.6g}';fp0=(u&~y).sum(1);fp1=(v&~y).sum(1)
            fn0=(~u&y).sum(1);fn1=(~v&y).sum(1)
            out[key,'Decision disagreement rate']=(u!=v).mean(1)
            out[key,'Excess decision loss']=(e['C_FP']*(fp1-fp0)+e['C_FN']*(fn1-fn0))/len(y)
            if kind=='threshold' and not np.isclose(t,e['C_FP']/(e['C_FP']+e['C_FN'])):
                out[key,'Net benefit deterioration']=((fn1-fn0)+(fp1-fp0)*t/(1-t))/len(y)
        return out
    # Three null reference approaches: original bootstrap, same-audit bootstrap,
    # and conditional permutation. Use independent population-null trial draws.
    scenarios=[('null',0.,p)]
    if alternative:
        if name=='parity':
            q=endpoints(d,p,'parity_reversal');scenarios=[('parity_reversal',a,altered(p,q,a)) for a in [.1,.5,1.]]
        else:
            qx=endpoints(d,p,'decision_x');qh=endpoints(d,p,'decision_h')
            mx=.5*np.abs(qx-p).sum();mh=.5*np.abs(qh-p).sum();common=min(mx,mh)
            scenarios=[(f,a,altered(p,q,a*common/m)) for f,q,m in [('matched_x',qx,mx),('matched_h',qh,mh)] for a in [.5,1.] if m>0]
    for family,severity,p_alt in scenarios:
      for r in range(R):
        w=rng.multinomial(D,p);z=rng.multinomial(n,p_alt);audit,ix=audit_sample()
        a=fit(des0,w,r);b=fit(des0,z,r)
        obs=score(e,a[ix],b[ix],audit)
        conditional=batch_scores(a0,b0,ix,audit)
        pooled=w+z
        aa=[];bb=[]
        for j in range(B):
            wt=rng.multivariate_hypergeometric(pooled,D)
            aa.append(fit(des0,wt,j));bb.append(fit(des0,pooled-wt,j))
        perm=batch_scores(np.array(aa),np.array(bb),ix,audit)
        for k,v in obs.items():
            # Conservative Monte Carlo permutation p-value; equality counted in upper tail.
            pv=(1+np.count_nonzero(perm[k]>=v-1e-12))/(B+1)
            q=float(np.quantile(conditional[k],.95,method='higher'))
            records.append(dict(mechanism=name,block=block,family=family,severity=severity,population_tvd=.5*np.abs(p_alt-p).sum(),replicate=r,scenario=k[0],metric=k[1],observed=v,
                original_threshold=lim[k],same_audit_threshold=q,permutation_p=pv,
                original_alarm=v>lim[k]+1e-12,same_audit_alarm=v>q+1e-12,permutation_alarm=pv<=.05))
        for kind,t in e['scenarios']:
            m1,m2,tie=tie_stats(a[ix],kind,t);n1,n2,ntie=tie_stats(b[ix],kind,t)
            ties.append(dict(mechanism=name,block=block,family=family,severity=severity,population_tvd=.5*np.abs(p_alt-p).sum(),replicate=r,scenario=f'{kind}={t:.6g}',
                real_within_005=m1,real_within_02=m2,synthetic_within_005=n1,synthetic_within_02=n2,
                real_boundary_tie=tie,synthetic_boundary_tie=ntie,mean_absolute_score_gap=np.mean(np.abs(a[ix]-b[ix])),
                decision_disagreement=obs[f'{kind}={t:.6g}','Decision disagreement rate']))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(out/f'{name}_{block}{"_alternative" if alternative else ""}_calibration.csv',index=False)
    pd.DataFrame(ties).to_csv(out/f'{name}_{block}{"_alternative" if alternative else ""}_ties.csv',index=False)
    print(name,block,'completed',round(time.perf_counter()-tick,1),flush=True)

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('mechanism');a.add_argument('block',type=int);a.add_argument('out');a.add_argument('--B',type=int,default=199);a.add_argument('--R',type=int,default=100);a.add_argument('--alternative',action='store_true');q=a.parse_args()
    with threadpool_limits(limits=1):study(q.mechanism,q.block,q.out,B=q.B,R=q.R,alternative=q.alternative)
