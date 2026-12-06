"""Aggregate the follow-up validation results, retaining trial-level uncertainty."""
from pathlib import Path
import json, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits
from validation_report import DISPLAY
from framework_validation import Engine, analytic, empirical, HERE

def read(p,**kw):return pd.read_csv(p,keep_default_na=False,na_values=[''],**kw)
def ci(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)];m=v.mean() if len(v) else np.nan
    if len(v)<2:return m,np.nan,np.nan
    d=student_t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return m,m-d,m+d

# Summarise null calibration, boundary behaviour and alternative sensitivity.
def decision_report(root):
    root=Path(root);files=list(root.glob('*_calibration.csv'))
    d=pd.concat([read(f) for f in files],ignore_index=True)
    d['family']=d.family.fillna('null').replace('','null');d['severity']=d.severity.fillna(0.)
    for c in ['original_alarm','same_audit_alarm','permutation_alarm']:
        d[c]=d[c].astype(str).eq('True')
    d.to_csv(root/'calibration_trials.csv',index=False)
    z=pd.concat([read(f) for f in root.glob('*_ties.csv')],ignore_index=True)
    z['family']=z.family.fillna('null').replace('','null')
    z.to_csv(root/'boundary_trials.csv',index=False)
    alarms=['original_alarm','same_audit_alarm','permutation_alarm']
    n=d[d.family.eq('null')];trial=n.groupby(['mechanism','block','replicate'])[alarms].mean().reset_index()
    block=trial.groupby(['mechanism','block'])[alarms].mean().reset_index()
    rows=[]
    for m,g in block.groupby('mechanism'):
        for col in alarms:
            a,l,h=ci(g[col]);rows.append(dict(mechanism=m,method=col,mean=a,lower=max(0,l),upper=min(1,h),blocks=len(g)))
    pd.DataFrame(rows).to_csv(root/'null_summary.csv',index=False)
    block.to_csv(root/'null_by_block.csv',index=False)
    n.groupby(['mechanism','scenario','metric'])[alarms].mean().reset_index().to_csv(root/'null_by_rule.csv',index=False)
    z[z.family.eq('null')].groupby(['mechanism','scenario']).mean(numeric_only=True).reset_index().to_csv(root/'boundary_summary.csv',index=False)
    alt=d[d.family.ne('null')].groupby(['mechanism','family','severity','scenario','metric'])[alarms].mean().reset_index()
    alt.to_csv(root/'alternative_by_rule.csv',index=False)
    # Standalone publication-ready summary plots.
    fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for ax,subset in [(axs[0],block.groupby('mechanism')[alarms].mean()),
                      (axs[1],n[n.metric.eq('Decision disagreement rate')].groupby(['mechanism','scenario'])[alarms].mean().sort_values('original_alarm',ascending=False).head(5))]:
        x=np.arange(len(subset));width=.25
        for j,(c,l) in enumerate(zip(alarms,['Original bootstrap','Audit-conditioned bootstrap','Pooled permutation'])):
            ax.bar(x+(j-1)*width,subset[c],width,label=l)
        ax.axhline(.05,ls='--',c='gray');ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(x,[DISPLAY.get(i,i) if isinstance(i,str) else DISPLAY.get(i[0],i[0])+'\n'+i[1] for i in subset.index],rotation=25,ha='right')
    axs[0].set_title('Mean null exceedance frequency');axs[1].set_title('Decision rules with highest original null rates')
    axs[0].legend(frameon=False,fontsize=8)
    for ext in ['png','svg']:fig.savefig(root/f'decision_null_comparison.{ext}',dpi=300)
    plt.close(fig)
    print('Decision calibration report',root,flush=True)

# Combine independent mechanism outputs while verifying their shared kernel identity.
def merge_runs(root):
    root=Path(root);names=['analytical','parity','cvd','diabetes'];paths=[root/x for x in names]
    assert all((p/'completed.json').exists() for p in paths)
    settings=json.loads((paths[0]/'settings.json').read_text())
    fps={json.loads((p/'settings.json').read_text())['core_sha256'] for p in paths};assert len(fps)==1
    # Stream concatenated files to avoid materialising the full diagnostic data in memory.
    import shutil
    for name in ['diagnostics','localisation','panel_results','decision_distortions','population_truth','thresholds','verification','distribution_truth']:
        dest=root/(name+'.csv')
        with dest.open('wb') as w:
            for i,p in enumerate(paths):
                with (p/(name+'.csv')).open('rb') as f:
                    line=f.readline()
                    if i==0:head=line;w.write(line)
                    else:assert line==head,(name,'column mismatch',p)
                    shutil.copyfileobj(f,w,1024*1024)
    (root/'settings.json').write_text(json.dumps(settings,indent=2))
    meta=[json.loads((p/'completed.json').read_text()) for p in paths]
    (root/'completed.json').write_text(json.dumps(dict(mechanisms=names,core_sha256=next(iter(fps)),worker_seconds={p.name:m['seconds'] for p,m in zip(paths,meta)}),indent=2))
    print('Merged independent mechanism runs',flush=True)
    return root

# Summarise equal-TVD predictor experiments and population ablation results.
def matched_summary(root):
    root=Path(root);names=['analytical','cvd','diabetes'];res=[];relevance=[]
    for name in names:
        path=root/name;s=json.loads((path/'settings.json').read_text())
        d,p,_=analytic(False) if name=='analytical' else empirical(name,HERE.parent)
        en=Engine(d,p,s,17);e=en.e
        # Population ablation at a fixed one-million-weight learning objective.
        # Use integer counts summing exactly to one million, with deterministic rounding.
        counts=np.floor(p*1e6).astype(int);remaining=1000000-counts.sum()
        counts[np.argsort(-(p*1e6-counts),kind='stable')[:remaining]]+=1
        y=d.y.eq('1').to_numpy()
        def risk(features):
            des=e['DecisionDesign'](d,d,features,'y')
            q=des.fit_predict(['0','1'],17,counts)[:,1]
            return -np.sum(p*(y*np.log(np.clip(q,1e-15,1))+(~y)*np.log(np.clip(1-q,1e-15,1))))
        full=risk(['x','z','g','h'])
        for f in ['x','h']:
            relevance.append(dict(mechanism=name,predictor=f,full_log_loss=full,ablation_increase=risk([c for c in ['x','z','g','h'] if c!=f])-full))
        a=read(path/'decision_distortions.csv')
        a=a[a.family.isin(['matched_decision_x','matched_decision_h'])]
        block=a.groupby(['mechanism','block','family','severity','population_tvd','scenario','metric']).change.mean().reset_index()
        for k,g in block.groupby(['mechanism','family','severity','scenario','metric']):
            mean,lo,hi=ci(g.change)
            res.append(dict(mechanism=k[0],family=k[1],severity=k[2],scenario=k[3],metric=k[4],
                population_tvd=g.population_tvd.mean(),mean=mean,lower=lo,upper=hi,blocks=len(g)))
    r=pd.DataFrame(res);r.to_csv(root/'matched_predictor_utility.csv',index=False)
    rel=pd.DataFrame(relevance);rel.to_csv(root/'population_predictor_relevance.csv',index=False)
    fig,axs=plt.subplots(3,2,figsize=(10,10),layout='constrained')
    for i,name in enumerate(names):
        for j,sc in enumerate(['threshold=0.166667','budget=0.2']):
            ax=axs[i,j];q=r[(r.mechanism==name)&(r.scenario==sc)&r.metric.eq('Excess decision loss')]
            for f,h in q.groupby('family'):
                h=h.sort_values('population_tvd');l=ax.plot(h.population_tvd,h['mean'],'o-',label='Predictor X' if f.endswith('_x') else 'Predictor H')[0]
                ax.fill_between(h.population_tvd,h.lower,h.upper,color=l.get_color(),alpha=.15)
            ax.axhline(0,ls='--',c='gray');ax.set(xlabel='Joint population TVD',ylabel='Excess mean decision loss',title=DISPLAY[name]+' — '+('cost-optimal threshold' if j==0 else '20% allocation'))
            ax.legend(frameon=False)
    for ext in ['png','svg']:fig.savefig(root/f'matched_predictor_utility.{ext}',dpi=300)
    plt.close(fig)
    print(rel.round(6).to_string(index=False));print(r[(r.severity.eq(1))&r.metric.eq('Excess decision loss')&r.scenario.isin(['threshold=0.166667','budget=0.2'])].round(6).to_string(index=False))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['decision','merge','matched']);a.add_argument('path',type=Path);q=a.parse_args()
    with threadpool_limits(limits=1):
        if q.mode=='decision':decision_report(q.path)
        elif q.mode=='merge':merge_runs(q.path)
        else:matched_summary(q.path)
