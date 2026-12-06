"""Tables and figures for the framework validation study."""
from pathlib import Path
import json, re, html, textwrap
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from IPython.display import display, Markdown, Image
from framework_validation import wilson

CON=['Marginal','Pairwise','Conditional','Higher order','Decision']
DISPLAY={'analytical':'Analytical','parity':'Parity','cvd':'CVD-derived','diabetes':'Diabetes-derived'}
FAMILY={'location':'Location change','dispersion':'Dispersion change','tail':'Tail truncation',
        'category':'Category attenuation','dependency':'Dependence attenuation','reversal':'Dependence reversal',
        'nonlinear':'Nonlinear reweighting','conditional_shift':'Conditional location change',
        'outcome_redistribution':'Outcome redistribution','decision_x':'Outcome dependence: x',
        'decision_h':'Outcome dependence: h','parity_attenuation':'Parity attenuation',
        'parity_reversal':'Parity reversal','main_tilt':'Main-effect tilt','pair_tilt':'Pairwise tilt'}
BLUE='#204B72';ORANGE='#BB571D';GREY='#657180'
def slug(s):return re.sub(r'[^a-z0-9]+','_',str(s).lower()).strip('_')
def read(p):return pd.read_csv(p,keep_default_na=False,na_values=[''])
def fmt(x,d=3):return f'{x:.{d}f}' if pd.notna(x) else 'Unavailable'
def pct(x):return f'{100*x:.1f}%' if pd.notna(x) else 'Unavailable'
# Estimate uncertainty from independent block-level means.
def proportion_interval(x):
    z=np.asarray(x,float);z=z[np.isfinite(z)]
    if not len(z):return np.nan,np.nan,np.nan,0
    m=z.mean()
    if len(z)==1:return m,np.nan,np.nan,1
    hw=student_t.ppf(.975,len(z)-1)*z.std(ddof=1)/np.sqrt(len(z))
    return m,m-hw,m+hw,len(z)

class Report:
    def __init__(self,run,show=True):
        self.run=Path(run);self.root=self.run/'report';self.root.mkdir(exist_ok=True)
        self.tables=self.root/'tables';self.figures=self.root/'figures'
        for x in [self.tables,self.figures]:x.mkdir(exist_ok=True)
        self.s=json.loads((self.run/'settings.json').read_text());self.show=show;self.catalog=[]
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white'})
    def register(self,key,title,caption,files,preview=False):
        self.catalog.append(dict(id=key,title=title,caption=caption,files='; '.join(str(p.relative_to(self.root)) for p in files)))
        if preview and self.show:
            display(Image(filename=str(next(x for x in files if x.suffix=='.png')),width=850))
            if files[0].suffix!='.csv':display(Markdown(caption))
    # Paginate and export compact scientific tables.
    def table(self,key,title,df,caption,preview=False):
        if df.empty:return
        for i,start in enumerate(range(0,len(df),10),1):
            d=df.iloc[start:start+10].fillna('Unavailable');k=key+(f'_p{i:02}' if len(df)>10 else '')
            base=self.tables/k;paths=[]
            for ext in ['csv','tex']:
                f=base.with_suffix('.'+ext)
                if ext=='csv':d.to_csv(f,index=False)
                else:f.write_text('% '+caption+'\n'+d.to_latex(index=False,escape=True))
                paths.append(f)
            cols=[textwrap.fill(str(c),21) for c in d.columns]
            widths=np.array([min(35,max(12,len(str(c)),max(len(str(x)) for x in d[c]))) for c in d.columns],float)
            text=[[textwrap.fill(str(x),int(w)) for x,w in zip(row,widths)] for row in d.to_numpy()]
            heights=[max(x.count('\n')+1 for x in row) for row in text];hh=max(c.count('\n')+1 for c in cols)
            fw=max(7.5,widths.sum()*.115+.6);fh=1.65+.34*(sum(heights)+hh)
            fig,ax=plt.subplots(figsize=(fw,fh));ax.set_axis_off()
            fig.subplots_adjust(left=.025,right=.975,top=1-.65/fh,bottom=.58/fh)
            tbl=ax.table(cellText=text,colLabels=cols,colWidths=widths/widths.sum(),cellLoc='center',bbox=[0,0,1,1])
            tbl.auto_set_font_size(False);tbl.set_fontsize(9.5)
            for (r,c),cell in tbl.get_celld().items():
                cell.set_height((hh if r==0 else heights[r-1])/(sum(heights)+hh));cell.set_edgecolor('white')
                cell.set_facecolor(BLUE if r==0 else '#EEF3F7' if r%2 else 'white')
                cell.set_text_props(color='white' if r==0 else '#1B2733',weight='bold' if r==0 else 'normal',ha='left' if r>0 and c==0 else 'center')
            fig.text(.025,1-.14/fh,title+(f' ({i})' if len(df)>10 else ''),weight='bold',fontsize=12,va='top')
            fig.text(.025,.08/fh,textwrap.fill(caption,int(fw*13)),fontsize=8,va='bottom',color=GREY)
            for ext in ['png','svg']:
                f=base.with_suffix('.'+ext);fig.savefig(f,dpi=300,bbox_inches='tight');paths.append(f)
            plt.close(fig);self.register(k,title,caption,paths,preview and i==1)
    # Export a labelled figure in raster and vector formats.
    def fig(self,key,title,fig,caption,preview=False):
        paths=[]
        for ext in ['png','svg']:
            f=self.figures/(key+'.'+ext);fig.savefig(f,dpi=300,bbox_inches='tight');paths.append(f)
        plt.close(fig);self.register(key,title,caption,paths,preview)
    # Write the browsable index and output catalogue.
    def finish(self):
        pd.DataFrame(self.catalog).to_csv(self.root/'index.csv',index=False)
        cards=[]
        for r in self.catalog:
            files=r['files'].split('; ');png=next(x for x in files if x.endswith('.png'))
            links=' · '.join(f'<a href="{html.escape(f)}">{Path(f).suffix[1:].upper()}</a>' for f in files)
            cards.append(f'<article><h3>{html.escape(r["title"])}</h3><p>{html.escape(r["caption"])}</p><p>{links}</p><img loading="lazy" src="{html.escape(png)}" alt="{html.escape(r["title"])}"></article>')
        (self.root/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Framework validation</title><style>body{font:16px system-ui;background:#f5f7fa;max-width:1100px;margin:30px auto;color:#1b2733}article{background:white;margin:16px 0;padding:20px;border:1px solid #dbe3eb}img{max-width:100%}h1,h3{color:#204b72}</style><h1>Framework validation</h1><p>'+html.escape(str(self.s.get('profile','custom')))+' · '+str(self.s['blocks'])+' independent calibration blocks · '+str(self.s['B'])+' reference replications</p>'+''.join(cards)+'</html>',encoding='utf-8')
        print('Report:',self.root.resolve())
        return self.root

# Generate the report from a completed experimental run.
def build_report(run,show=True):
    run=Path(run);assert (run/'completed.json').exists(),'Select a completed validation run.'
    r=Report(run,show);s=r.s
    d=read(run/'diagnostics.csv');loc=read(run/'localisation.csv');pan=read(run/'panel_results.csv');truth=read(run/'population_truth.csv')
    d['flag']=d.exceedance.astype(str).eq('True')&d.evaluable.astype(bool)
    d['known_affected']=d.affected.astype(str).eq('True')
    d['valid']=d.evaluable.astype(bool)
    # Rates within a diagnostic unit and calibration block; repeated units share samples.
    keys=['mechanism','block','n_synthetic','family','severity','construct','unit','metric','role']
    a=d.groupby(keys,dropna=False,sort=False).agg(trials=('replicate','size'),evaluable=('valid','sum'),exceedances=('flag','sum'),affected=('known_affected','first')).reset_index()
    a['rate']=a.exceedances/a.evaluable.replace(0,np.nan);a['detection_all_trials']=a.exceedances/a.trials
    # Wilson bounds conditional on the realised development/calibration block.
    ci=np.array([wilson(k,n) for k,n in zip(a.exceedances,a.evaluable)])
    a['wilson_lower']=ci[:,0];a['wilson_upper']=ci[:,1];a.to_csv(r.root/'diagnostic_detection.csv',index=False)
    # Empirical null rates: average across diagnostic units within each replicate.
    null=d[(d.family=='null')&d.role.eq('core')].copy()
    nkeys=['mechanism','n_synthetic','construct','block','replicate']
    nr=null.groupby(nkeys).agg(flag=('flag','sum'),valid=('valid','sum'),planned=('unit','size')).reset_index()
    nr['rate']=nr.flag/nr.valid.replace(0,np.nan);nr['any_exceedance']=nr.flag.gt(0).astype(float)
    nr['coverage']=nr.valid/nr.planned
    nb=nr.groupby(['mechanism','n_synthetic','construct','block']).agg(mean_rate=('rate','mean'),any_rate=('any_exceedance','mean'),coverage=('coverage','mean'),null_trials=('replicate','size')).reset_index()
    nb.to_csv(r.root/'null_by_block.csv',index=False)
    # Independent calibration-block means and uncertainty. Single block: report within-block conditional MCSE.
    rows=[]
    for k,g in nr.groupby(['mechanism','n_synthetic','construct']):
        b=g.groupby('block').rate.mean();m,lo,hi,nn=proportion_interval(b)
        rows.append(dict(mechanism=k[0],n_synthetic=k[1],construct=k[2],mean_false_alarm=m,
                         conditional_mcse=g.groupby('block').rate.std(ddof=1).mean()/np.sqrt(s['null_reps']),
                         between_block_lower=max(0,lo) if np.isfinite(lo) else np.nan,between_block_upper=min(1,hi) if np.isfinite(hi) else np.nan,
                         any_exceedance=g.groupby('block').any_exceedance.mean().mean(),coverage=g.coverage.mean(),blocks=nn))
    nsum=pd.DataFrame(rows);nsum.to_csv(r.root/'null_summary.csv',index=False)
    for n,g in nsum.groupby('n_synthetic'):
        table=pd.DataFrame([{'Mechanism':DISPLAY.get(mech,mech),**{c:pct(h.loc[h.construct.eq(c),'mean_false_alarm'].iloc[0]) if c in set(h.construct) else 'Inapplicable' for c in CON}} for mech,h in g.groupby('mechanism',sort=False)])
        r.table(f'01_null_n{n}','Empirical null exceedance frequencies',table,
                'Mean proportion of evaluable core diagnostics exceeding their reference limits across independent null trials. Nominal reference-tail probability: '+f'{s["alpha"]:.0%}.'+'',True)
        fig,axs=plt.subplots(1,len(g.mechanism.unique()),figsize=(4.1*len(g.mechanism.unique()),3.8),squeeze=False,layout='constrained',sharey=True)
        for ax,(mech,h) in zip(axs.flat,g.groupby('mechanism',sort=False)):
            h=h.set_index('construct').reindex(CON);ax.bar(range(len(h)),h.mean_false_alarm,color=BLUE)
            ax.axhline(s['alpha'],ls='--',color=ORANGE);ax.set_xticks(range(len(h)),['Marginal','Pairwise','Conditional','Higher','Decision'],rotation=45,ha='right')
            ax.set_title(DISPLAY.get(mech,mech));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(bottom=0)
        axs.flat[0].set_ylabel('Mean null exceedance frequency');fig.suptitle(f'Null calibration, synthetic n = {n:,}',weight='bold')
        r.fig(f'01_null_figure_n{n}','Null calibration',fig,'The dashed line indicates the nominal reference-tail probability. Independent null trials use fresh samples from the defined baseline distribution.',True)
    # Detection of known affected metric estimands. Units within each replicate remain dependent.
    affected=d[d.known_affected&d.role.eq('core')&d.family.ne('null')].copy()
    detkeys=['mechanism','n_synthetic','family','severity','construct','block','replicate']
    ar=affected.groupby(detkeys).agg(found=('flag','sum'),eligible=('valid','sum'),affected=('unit','size')).reset_index()
    ar['detection']=ar.found/ar.affected;ar['coverage']=ar.eligible/ar.affected
    ar.to_csv(r.root/'detection_by_trial.csv',index=False)
    ds=ar.groupby(detkeys[:-2]).agg(detection=('detection','mean'),coverage=('coverage','mean'),trial_count=('replicate','size')).reset_index()
    uncert=[]
    for k,g in ar.groupby(detkeys[:-2]):
        b=g.groupby('block').detection.mean()
        if len(b)>1:
            m,lo,hi,nb_=proportion_interval(b)
            kind='between-calibration t interval'
        else:
            m=g.detection.mean();se=g.detection.std(ddof=1)/np.sqrt(len(g))
            lo=m-1.96*se;hi=m+1.96*se;kind='conditional Monte Carlo interval'
        uncert.append(dict(zip(detkeys[:-2],k),lower=max(0,lo) if np.isfinite(lo) else np.nan,upper=min(1,hi) if np.isfinite(hi) else np.nan,interval=kind))
    ds=ds.merge(pd.DataFrame(uncert),on=detkeys[:-2],how='left')
    ds.to_csv(r.root/'detection_summary.csv',index=False)
    for (mech,n),g in ds.groupby(['mechanism','n_synthetic']):
        fs=list(g.family.unique())
        for start in range(0,len(fs),6):
            selected=fs[start:start+6];fig,axs=plt.subplots(int(np.ceil(len(selected)/3)),min(3,len(selected)),figsize=(10,3.3*int(np.ceil(len(selected)/3))),squeeze=False,layout='constrained',sharey=True)
            for ax,f in zip(axs.flat,selected):
                for con,h in g[g.family.eq(f)].groupby('construct'):
                    h=h.sort_values('severity');line=ax.plot(h.severity,h.detection,'o-',label=con)[0]
                    ax.fill_between(h.severity,h.lower,h.upper,color=line.get_color(),alpha=.13)
                ax.axhline(.8,ls='--',c=GREY,lw=.9);ax.set_ylim(-.03,1.03);ax.set_title(FAMILY.get(f,f),fontsize=10)
                ax.set_xlabel('Distortion severity');ax.yaxis.set_major_formatter(PercentFormatter(1))
            for ax in list(axs.flat)[len(selected):]:ax.set_visible(False)
            handles,labels=[],[]
            for ax in axs.flat:
                for h,l in zip(*ax.get_legend_handles_labels()):
                    if l not in labels:handles.append(h);labels.append(l)
            fig.legend(handles,labels,loc='outside lower center',ncol=min(4,len(labels)),frameon=False)
            fig.suptitle(DISPLAY.get(mech,mech)+' — detection of affected diagnostics',weight='bold')
            r.fig(f'02_detection_{mech}_n{n}_{start//6+1}','Detection sensitivity',fig,
                  'Each curve gives the mean fraction of affected core diagnostic units detected. Unavailable affected estimates count as missed detections. Shading indicates 95% Monte Carlo intervals based on trial-level means or independent calibration-block means. The dashed line indicates 80% detection.',start==0)
    # Minimum tested severity reaching 80%, with known population discrepancy.
    a1=a[a.affected&a.family.ne('null')].copy()
    mkeys=['mechanism','n_synthetic','family','construct','unit','metric','role','severity']
    ma=a1.groupby(mkeys).agg(detection=('detection_all_trials','mean'),evaluable=('evaluable','sum'),trials=('trials','sum'),blocks=('block','nunique')).reset_index()
    tt=truth.groupby(['mechanism','n_synthetic','family','severity','construct','unit','metric']).population_discrepancy.mean().reset_index()
    ma=ma.merge(tt,on=['mechanism','n_synthetic','family','severity','construct','unit','metric'],how='left')
    mdd=[]
    for k,h in ma.groupby(mkeys[:-1]):
        h=h.sort_values('severity');z=h[h.detection.ge(.8)]
        row=dict(zip(mkeys[:-1],k))
        if len(z):
            x=z.iloc[0];row.update(min_tested_severity=x.severity,population_discrepancy=x.population_discrepancy,detection=x.detection,coverage=x.evaluable/x.trials,status='Reached')
        else:row.update(min_tested_severity=np.nan,population_discrepancy=np.nan,detection=h.detection.max(),coverage=h.evaluable.sum()/h.trials.sum(),status='Beyond tested range')
        mdd.append(row)
    mdd=pd.DataFrame(mdd);mdd.to_csv(r.root/'minimum_detectable_distortion.csv',index=False)
    # A priori examples: location x, dependence x-z, parity g-h-y, conditional outcome.
    examples=[('analytical','location','x','Wasserstein Distance'),('analytical','location','x','KS statistic'),
              ('analytical','dependency','x | z',"Spearman's rho"),('analytical','dependency','x | z','Mutual information'),
              ('analytical','dependency','x | z','Bivariate JSD'),('parity','parity_attenuation','g | h | y','common_margin_interaction_tvd'),
              ('parity','parity_reversal','g | h | y','common_margin_interaction_tvd')]
    if len(mdd):
        rows=[]
        for mech,f,u,m in examples:
            h=mdd[(mdd.mechanism==mech)&(mdd.family==f)&(mdd.unit==u)&(mdd.metric==m)]
            for x in h.itertuples():rows.append({'Mechanism':DISPLAY.get(mech,mech),'Distortion':FAMILY.get(f,f),'Metric':m,'Synthetic n':f'{x.n_synthetic:,}','Severity':fmt(x.min_tested_severity,2) if x.status=='Reached' else x.status,'Population discrepancy':fmt(x.population_discrepancy,4),'Detection':pct(x.detection)})
        r.table('03_minimum_detectable','Minimum tested severity with 80% detection',pd.DataFrame(rows),
                'Severity indexes the specified transformation. Population discrepancy uses the corresponding metric scale. Estimates refer to the tested severity grid.',True)
    # Structural localisation: target set derived directly from the population distributions.
    l=loc[loc.family.ne('null')].groupby(['mechanism','n_synthetic','family','severity','construct']).agg(
        precision=('structural_precision','mean'),recall=('structural_recall','mean'),top3_recall=('structural_top3_recall','mean'),
        affected_units=('structural_affected_units','mean'),trials=('replicate','size')).reset_index()
    l.to_csv(r.root/'localisation_summary.csv',index=False)
    for (mech,n),g in l.groupby(['mechanism','n_synthetic']):
        h=g[g.severity.eq(g.severity.max())];h=h[h.affected_units.gt(0)]
        mat=h.pivot(index='family',columns='construct',values='recall');mat=mat.reindex(columns=[x for x in ['Marginal','Pairwise','Conditional','Conditional leaf','Higher order'] if x in mat])
        if mat.empty:continue
        fig,ax=plt.subplots(figsize=(7.5,max(3.4,.42*len(mat)+1.6)),layout='constrained')
        cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#EEEEEE')
        im=ax.imshow(mat.to_numpy(),vmin=0,vmax=1,cmap=cmap,aspect='auto')
        ax.set_yticks(range(len(mat)),[FAMILY.get(x,x) for x in mat.index]);ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=30,ha='right')
        for i,j in np.ndindex(mat.shape):
            v=mat.iloc[i,j]
            ax.text(j,i,pct(v) if pd.notna(v) else '—',ha='center',va='center',color='white' if pd.notna(v) and v>.65 else '#182532',fontsize=8)
        fig.colorbar(im,ax=ax,label='Recall of affected locations',format=PercentFormatter(1));ax.set_title(DISPLAY.get(mech,mech)+f' — localisation at severity {h.severity.max():g}',weight='bold',loc='left')
        r.fig(f'04_localisation_{mech}_n{n}','Localisation recall',fig,
              'Recall is the fraction of population-defined affected locations identified by at least one core diagnostic. Affected locations are determined from exact marginal, joint or conditional probability distributions. Grey cells indicate an unavailable or inapplicable estimate.',True)
    # Compare panels after independent population-null matching. Report actual achieved null rates.
    pk=['mechanism','n_synthetic','family','severity','construct','panel']
    ps=pan.groupby(pk,dropna=False).agg(reference_any=('any_exceedance','mean'),reference_targeted=('affected_exceedance','mean'),
        matched_any=('matched_any_exceedance','mean'),matched_targeted=('matched_affected_exceedance','mean'),trials=('replicate','size')).reset_index()
    ps.to_csv(r.root/'panel_summary.csv',index=False)
    pnull=ps[ps.family.eq('null')&ps.panel.isin(['reduced','expanded'])]
    for n,g in pnull.groupby('n_synthetic'):
        rows=[]
        for (mech,c),h in g.groupby(['mechanism','construct']):
            a0=h.set_index('panel');rows.append({'Mechanism':DISPLAY.get(mech,mech),'Construct':c,'Reduced null rate':pct(a0.loc['reduced','matched_any']) if 'reduced' in a0.index else 'Unavailable','Expanded null rate':pct(a0.loc['expanded','matched_any']) if 'expanded' in a0.index else 'Unavailable'})
        r.table(f'05_panel_null_n{n}','Achieved null rates after panel matching',pd.DataFrame(rows),
                'Panel thresholds were estimated using independent population-null matching samples. These rates use separate null evaluation samples.',True)
    # Original notebook-08 higher-order family calibration, including coverage constraints.
    fam=ps[ps.panel.str.startswith('08 family:')&ps.family.eq('null')].copy()
    if not fam.empty:
        r.table('05_higher_family_null','Higher-order family null exceedance rates',
            pd.DataFrame({'Mechanism':fam.mechanism.map(DISPLAY),'Synthetic n':fam.n_synthetic.map(lambda n:f'{n:,}'),'Family':fam.panel.str.replace('08 family: ','',regex=False),'Null rate':fam.reference_any.map(pct)}),
            'The pilot scales and family limits follow notebook 08. Null samples originate independently from the baseline distribution.')
    pp=ps[ps.family.ne('null')&ps.panel.isin(['reduced','expanded'])].pivot(index=pk[:-1],columns='panel',values='matched_targeted').reset_index()
    if not pp.empty:
        pp['expanded_minus_reduced']=pp.expanded-pp.reduced;pp.to_csv(r.root/'reduced_expanded_comparison.csv',index=False)
        for (mech,n),g in pp.groupby(['mechanism','n_synthetic']):
            h=g[g.severity.eq(g.severity.max())]
            fig,ax=plt.subplots(figsize=(6.2,5),layout='constrained')
            for c,z in h.groupby('construct'):
                ax.scatter(z.reduced,z.expanded,label=c,s=38,alpha=.8)
            ax.plot([0,1],[0,1],'--',color=GREY);ax.set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='Reduced panel: targeted detection',ylabel='Expanded panel: targeted detection')
            ax.set_aspect('equal');ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(frameon=False,fontsize=8)
            ax.set_title(DISPLAY.get(mech,mech)+': reduced and expanded panels',weight='bold',loc='left')
            r.fig(f'06_panel_comparison_{mech}_n{n}','Reduced and expanded panel detection',fig,
                  'Points represent construct–distortion combinations at the highest tested severity. Detection requires an exceedance at an affected diagnostic. Both panels use independently matched nominal null limits.',True)
    full=ps[ps.panel.eq('expanded')][pk[:-1]+['matched_targeted']].rename(columns={'matched_targeted':'expanded_detection'})
    inc=ps[ps.panel.str.startswith('without:')].merge(full,on=pk[:-1],how='left')
    inc['metric_removed']=inc.panel.str.removeprefix('without:');inc['incremental_detection']=inc.expanded_detection-inc.matched_targeted
    inc.to_csv(r.root/'metric_incremental_detection.csv',index=False)
    # Decision consequence curves compare distorted versus undistorted training at identical synthetic n.
    path=run/'decision_distortions.csv'
    if path.exists():
        dec=read(path)
        dk=['mechanism','n_synthetic','family','severity','scenario','metric']
        dd=dec.groupby(dk).agg(mean_change=('change','mean'),sd=('change','std'),trials=('change','size'),population_tvd=('population_tvd','first')).reset_index()
        uu=[]
        for k,g in dec.groupby(dk):
            b=g.groupby('block').change.mean()
            if len(b)>1:m,lo,hi,_=proportion_interval(b)
            else:
                m=g.change.mean();se=g.change.std(ddof=1)/np.sqrt(len(g));lo=m-1.96*se;hi=m+1.96*se
            uu.append(dict(zip(dk,k),lower=lo,upper=hi))
        dd=dd.merge(pd.DataFrame(uu),on=dk,how='left')
        dd.to_csv(r.root/'decision_consequence_summary.csv',index=False)
        for (mech,n),g in dd[dd.family.isin(['decision_x','decision_h','outcome_redistribution','parity_reversal','parity_attenuation'])].groupby(['mechanism','n_synthetic']):
            threshold=f"threshold={s.get('cost_fp',1)/(s.get('cost_fp',1)+s.get('cost_fn',5)):.6g}"
            fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
            for ax,scenario in zip(axs,[threshold,'budget=0.2']):
                h=g[g.scenario.eq(scenario)&g.metric.eq('Excess decision loss')]
                for f,z in h.groupby('family'):
                    z=z.sort_values('severity');line=ax.plot(z.severity,z.mean_change,'o-',label=FAMILY.get(f,f))[0]
                    ax.fill_between(z.severity,z.lower,z.upper,color=line.get_color(),alpha=.15)
                ax.axhline(0,c=GREY,ls='--');ax.set(xlabel='Distortion severity',ylabel='Difference in mean loss (cost units)',title='Cost-optimal threshold' if scenario==threshold else '20% allocation')
                ax.legend(frameon=False,fontsize=8)
            fig.suptitle(DISPLAY.get(mech,mech)+' — decision consequences',weight='bold')
            r.fig(f'07_decision_{mech}_n{n}','Distortion–utility response',fig,
                  'Each point is mean loss under a distorted training distribution minus mean loss under an undistorted training distribution of equal size. Both models are evaluated on the same independent audit sample in each replication. Shading indicates 95% Monte Carlo intervals for the mean change.',True)
    # Implementation checks.
    v=read(run/'verification.csv');r.table('08_verification','Numerical verification',
        pd.DataFrame({'Mechanism':v.mechanism.map(DISPLAY),'Block':v.block+1,'Checks':v.metric_checks,'Maximum metric error':v.maximum_metric_error.map(lambda x:f'{x:.2e}'),'Maximum probability error':v.maximum_probability_error.map(lambda x:f'{x:.2e}')}),
        'Frequency-weighted estimates are compared with explicitly expanded samples and the original numerical kernels.')
    return r.finish()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();build_report(a.run,show=False)
