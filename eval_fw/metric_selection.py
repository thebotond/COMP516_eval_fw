"""Independent matched-null comparisons for metric additions and core deletions."""
from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from framework_validation import Engine, analytic, empirical, HERE, read_core

CONSTRUCTS=['Marginal','Pairwise','Conditional','Higher order']
SEP=' | '
# Recover the diagnostic key from its serialised representation.
def parse_key(key):
    a,rest=key.split(SEP,1);b,c=rest.rsplit(SEP,1)
    return (a,b,c)
def read(path,**kwargs):
    return pd.read_csv(path,keep_default_na=False,na_values=[''],**kwargs)

# Recalibrate the reduced panel after removing each candidate metric family.
def exclusion_experiment(run):
    run=Path(run);s=json.loads((run/'settings.json').read_text());name=run.name
    if not (run/'completed.json').exists():raise RuntimeError('Complete the mechanism run first.')
    assert read_core()[1]==s['core_sha256'],'Kernel changed since validation.'
    d,p,_=analytic(name=='parity') if name in ('analytical','parity') else empirical(name,HERE.parent)
    th=read(run/'thresholds.csv');th=th[(th.unit=='panel')&(th.metric=='reduced')]
    # Use categorical columns to reduce memory pressure for the detailed diagnostic table.
    dt={c:'category' for c in ['construct','unit','metric','family','role']}
    obs=read(run/'diagnostics.csv',usecols=['block','n_synthetic','family','severity','replicate','construct','unit','metric','role','observed','affected'],dtype=dt)
    obs=obs[obs.role.eq('core')&obs.construct.isin(CONSTRUCTS)].copy()
    obs['affected_bool']=obs.affected.astype(str).eq('True')
    rows=[];meta=[]
    for block in range(s['blocks']):
      seed=int(s['seed']+100000*['analytical','parity','cvd','diabetes'].index(name)+1000*block)
      engine=Engine(d,p,s,seed)
      for n in s['sample_sizes']:
        defs={}
        for r in th[(th.block==block)&(th.n_synthetic==n)].itertuples():
            scale={parse_key(k):v for k,v in json.loads(r.scales).items()}
            defs[r.construct,'reduced']=scale
            for m in sorted({k[2] for k in scale}):
                defs[r.construct,'drop:'+m]={k:v for k,v in scale.items() if k[2]!=m}
        rg=np.random.default_rng(seed+int(n)+200_000_003);scores={k:[] for k in defs}
        for i in range(s['match_reps']):
            vals=engine.statistics(rg.multinomial(s['n_real'],p),rg.multinomial(n,p))
            for k,scale in defs.items():
                z=[vals[x]/v for x,v in scale.items() if np.isfinite(vals.get(x,np.nan))]
                scores[k].append(max(z) if z else np.nan)
        lim={k:float(np.nanquantile(z,1-s['alpha'],method='higher')) if np.isfinite(z).mean()>=.9 else np.nan for k,z in scores.items()}
        for con in CONSTRUCTS:
            r=th[(th.block==block)&(th.n_synthetic==n)&(th.construct==con)].iloc[0]
            assert np.isclose(lim[con,'reduced'],r.matched_threshold,rtol=1e-9,atol=1e-10,equal_nan=True),(con,lim[con,'reduced'],r.matched_threshold)
        x=obs[(obs.block==block)&(obs.n_synthetic==n)]
        for con,g in x.groupby('construct',observed=True):
            idx=['family','severity','replicate']
            a=g.pivot(index=idx,columns=['construct','unit','metric'],values='observed')
            b=g.pivot(index=idx,columns=['construct','unit','metric'],values='affected_bool')
            for (c,label),scale in defs.items():
                if c!=con:continue
                keys=list(scale);v=a.reindex(columns=keys).to_numpy(float)
                affected=b.reindex(columns=keys).fillna(False).to_numpy(bool)
                flag=(v>np.array([scale[k] for k in keys])*lim[c,label])&np.isfinite(v)
                evaluable=np.isfinite(v).any(axis=1)&np.isfinite(lim[c,label])
                any_alarm=np.where(evaluable,flag.any(axis=1),np.nan)
                targeted=np.where(evaluable,(flag&affected).any(axis=1),np.nan)
                frame=a.index.to_frame(index=False)
                frame=frame.assign(mechanism=name,block=block,n_synthetic=n,construct=con,panel=label,
                                   matched_any_exceedance=any_alarm,matched_affected_exceedance=targeted,
                                   affected_available=(affected&np.isfinite(v)).any(axis=1))
                rows.append(frame)
                meta.append(dict(mechanism=name,block=block,n_synthetic=n,construct=con,panel=label,matched_threshold=lim[c,label],eligible_units=len(keys)))
        print(name,block,n,'core exclusions complete',flush=True)
    pd.concat(rows,ignore_index=True).to_csv(run/'core_exclusions.csv',index=False)
    pd.DataFrame(meta).to_csv(run/'core_exclusion_thresholds.csv',index=False)

# Pair candidate and baseline trials before applying metric-selection criteria.
def summarise(root):
    root=Path(root);paths=[root/x for x in ['analytical','parity','cvd','diabetes']]
    keys=['mechanism','block','n_synthetic','family','severity','construct','replicate']
    panel=pd.concat([read(p/'panel_results.csv',usecols=keys+['panel','matched_any_exceedance','matched_affected_exceedance']) for p in paths],ignore_index=True)
    panel=panel[panel.panel.eq('reduced')|panel.panel.str.startswith('add:')|panel.panel.eq('expanded')]
    drops=pd.concat([read(p/'core_exclusions.csv') for p in paths],ignore_index=True)
    drops=drops[drops.panel.str.startswith('drop:')]
    panel=pd.concat([panel,drops[panel.columns]],ignore_index=True)
    base=panel[panel.panel.eq('reduced')][keys+['matched_any_exceedance','matched_affected_exceedance']].rename(columns={'matched_any_exceedance':'base_any','matched_affected_exceedance':'base_target'})
    # Every candidate is assessed on the exact same independent trial.
    q=panel[~panel.panel.eq('reduced')].merge(base,on=keys,validate='many_to_one')
    q['delta_target']=q.matched_affected_exceedance-q.base_target
    q['delta_null']=q.matched_any_exceedance-q.base_any
    group=keys[:-1]+['panel']
    rates=q.groupby(group,observed=True).agg(candidate_detection=('matched_affected_exceedance','mean'),base_detection=('base_target','mean'),
        paired_detection_change=('delta_target','mean'),candidate_any=('matched_any_exceedance','mean'),base_any=('base_any','mean'),
        paired_any_change=('delta_null','mean'),trials=('replicate','size')).reset_index()
    rates.to_csv(root/'metric_selection_by_block.csv',index=False)
    k0=['mechanism','n_synthetic','construct','panel']
    nul=rates[rates.family.eq('null')].groupby(k0).agg(candidate_null=('candidate_any','mean'),base_null=('base_any','mean'),null_difference=('paired_any_change','mean')).reset_index()
    alt=rates[rates.family.ne('null')]
    scenario=alt.groupby(k0+['family','severity']).agg(candidate_detection=('candidate_detection','mean'),base_detection=('base_detection','mean'),
        detection_change=('paired_detection_change','mean'),blocks=('block','nunique'),blocks_gain_10pp=('paired_detection_change',lambda x:int((x>=.1-1e-10).sum())),
        min_block_change=('paired_detection_change','min'),max_block_change=('paired_detection_change','max')).reset_index().merge(nul,on=k0,how='left')
    scenario['null_comparable']=scenario.null_difference.abs()<=.03+1e-10
    scenario['addition_criterion']=scenario.panel.str.startswith('add:')&scenario.null_comparable&(scenario.detection_change>=.1-1e-10)&(scenario.blocks_gain_10pp>=2)
    scenario.to_csv(root/'metric_selection_scenarios.csv',index=False)
    out=[]
    for (con,panel_name),g in scenario.groupby(['construct','panel']):
        if panel_name=='expanded':continue
        hit=g[g.addition_criterion]
        comparable=g[g.null_comparable]
        out.append(dict(construct=con,panel=panel_name,scenarios=len(g),comparable_scenarios=len(comparable),largest_gain=g.detection_change.max(),
            largest_loss=-g.detection_change.min(),criterion_hits=len(hit),
            minimum_comparable_change=comparable.detection_change.min(),
            all_null_comparable=bool(g.null_comparable.all()),
            exclusion_screen_pass=bool(panel_name.startswith('drop:') and g.null_comparable.all() and (g.detection_change>=-.05-1e-10).all())))
    summary=pd.DataFrame(out);summary.to_csv(root/'metric_selection_summary.csv',index=False)
    print(summary.round(4).to_string(index=False))
    hits=scenario[scenario.addition_criterion].sort_values('detection_change',ascending=False)
    print('ADDITION CRITERION HITS');print(hits.round(4).to_string(index=False))
    return summary

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('path',type=Path);a.add_argument('--summary',action='store_true');q=a.parse_args()
    with threadpool_limits(limits=1):
        if q.summary:summarise(q.path)
        else:exclusion_experiment(q.path)
