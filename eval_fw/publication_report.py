"""Statistical reporting for the completed evaluation.

Detailed diagnostic estimates are archived in CSV format. The module generates
tables (CSV/LaTeX/PNG/SVG), descriptive figures (PNG/SVG) and figure captions
from a completed evaluation run. Optional distribution profiles use full samples.
"""
from pathlib import Path
import json, re, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from IPython.display import display, Markdown, Image

BLUE='#204B72'; ORANGE='#B85B19'; GREY='#596573'; DARK='#1B2733'
PALETTE=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#6B4C9A','#8C6D31']
CONSTRUCTS=['Marginal','Pairwise','Conditional','Higher order','Decision']
METRIC={
 'Wasserstein Distance':'Wasserstein (W1)','KS statistic':'KS','TVD':'Categorical TVD','Hellinger':'Hellinger',
 'Bivariate JSD':'Joint JSD','Mutual information':'MI gap',"Spearman's rho":'Spearman gap',
 "Bias-corrected Cramer's V":'Cramér V gap','Correlation ratio eta^2':'Eta² gap',
 'partition_occupancy_tvd':'Partition occupancy TVD','conditional_weighted':'Weighted mean distance','conditional_worst':'Worst supported distance',
 'synthetic_insufficient_mass':'Insufficient support','common_margin_interaction_tvd':'Interaction-only TVD',
 'triplet_joint_tvd':'Triplet joint TVD','risk_interaction_max':'Maximum risk interaction gap',
 'Decision disagreement rate':'Action disagreement','Excess decision loss':'Excess loss',
 'Net benefit deterioration':'Net benefit deterioration','missing_real_category_mass':'Missing real category mass',
 'novel_synthetic_category_mass':'Novel category mass','lost_real_cell_mass':'Missing real cell mass',
 'outside_support_mass_gap':'Outside-support mass gap'}
FAMILY={'expanded_common_margin_interaction_tvd':'All triplets: interaction',
 'expanded_triplet_joint_tvd':'All triplets: joint distribution',
 'expanded_risk_interaction_max':'Outcome triplets: risk interaction',
 'domain_common_margin':'Prespecified domain triplets: interaction'}
VARIABLE={'age_years':'Age (years)','height_cm':'Height (cm)','weight_kg':'Weight (kg)',
 'sbp':'Systolic BP (mmHg)','cardio':'CVD status','glucose_category':'Glucose category',
 'physical_activity':'Physical activity','readmitted_30d':'30-day readmission'}
def vname(x):return VARIABLE.get(str(x),str(x).replace('_',' ').capitalize())
def uname(x):return ' × '.join(vname(a) for a in str(x).split(' | '))
def mname(x):return METRIC.get(x,str(x).replace('_',' '))
def slug(x):return re.sub(r'[^a-z0-9]+','_',str(x).lower()).strip('_')
def pages(seq,k):
    seq=list(seq)
    for i in range(0,len(seq),k):yield seq[i:i+k]
def fmt(x,dec=3):
    if not np.isfinite(x):return 'Unavailable'
    return f'{x:.{dec}f}' if abs(x)>=10**(-dec) or x==0 else f'{x:.2e}'
def pct(x):return f'{100*x:.1f}%' if np.isfinite(x) else 'Unavailable'
def count_text(g):
    if g.empty:return 'Inapplicable'
    ok=g.status.eq('ok'); n=int(ok.sum()); planned=len(g)
    if not n:return f'0/{planned} evaluable'
    a=int((ok & g.alarm.eq(True)).sum())
    return f'{a}/{n} ({100*a/n:.0f}%)'+(f'; {planned-n} NE' if n<planned else '')
def compact_name(x):
    return {'Independent Marginals':'Indep. marginals','Gaussian Copula':'Gaussian copula',
            'GANBLR++ Calibrated':'GANBLR++ cal.'}.get(x,x)

class Report:
    def __init__(self,run,show=True,source_page=6,row_page=10):
        self.run=Path(run);self.root=self.run/'publication';self.root.mkdir(exist_ok=True)
        self.tables=self.root/'tables';self.figures=self.root/'figures'
        for p in (self.tables,self.figures):p.mkdir(exist_ok=True)
        self.settings=json.loads((self.run/'settings.json').read_text())
        self.sources=pd.read_csv(self.run/'sources.csv');self.names=self.sources.source.tolist()
        self.numerical=self.settings['numerical'];self.categorical=self.settings['categorical'];self.cols=self.numerical+self.categorical
        self.results=pd.read_csv(self.run/'diagnostics.csv')
        self.core=self.results[self.results.role.eq('core')].copy()
        try:self.families=pd.read_csv(self.run/'higher_order_families.csv')
        except pd.errors.EmptyDataError:self.families=pd.DataFrame()
        try:self.decision=pd.read_csv(self.run/'decision_details.csv')
        except pd.errors.EmptyDataError:self.decision=pd.DataFrame()
        self.show=show;self.sp=max(1,min(source_page,8));self.rp=max(1,min(row_page,12));self.catalog=[]
        self.colors={s:PALETTE[i%len(PALETTE)] for i,s in enumerate(self.names)}
        self.label={s:compact_name(s) for s in self.names}
        if len(set(self.label.values()))!=len(self.names):self.label={s:s for s in self.names}
        self.alpha=self.settings['alpha'];self.ref_label=f'{100*(1-self.alpha):g}th-percentile real–real limit'
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
            'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
            'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white',
            'figure.facecolor':'white','svg.fonttype':'none'})
    def detail(self,kind):
        files=sorted(self.run.glob(f'*_{kind}.csv'))
        return pd.concat([pd.read_csv(p) for p in files],ignore_index=True) if files else pd.DataFrame()
    def heading(self,t,body):
        if self.show:display(Markdown(f'### {t}\n\n{body}'))
    def record(self,kind,key,title,note,files,main=False):
        self.catalog.append(dict(kind=kind,id=key,title=title,caption=note,section='Main' if main else ('Variables' if key.startswith(('60_','61_','62_','63_','64_','65_')) else 'Supplement'),files='; '.join(str(x.relative_to(self.root)) for x in files)))
    # Paginate and export compact scientific tables.
    def table(self,key,title,df,note,preview=False):
        # Export complete summaries in paginated tables.
        if df.empty:return
        df=df.dropna(axis=1,how='all').copy().fillna('Unavailable')
        for page,idx in enumerate(pages(range(len(df)),self.rp),1):
            sub=df.iloc[idx].copy();suffix=f'_p{page:02}' if len(df)>self.rp else ''
            stem=self.tables/(key+suffix); files=[]
            for ext in ['csv','tex']:
                f=stem.with_suffix('.'+ext)
                if ext=='csv':sub.to_csv(f,index=False)
                else:f.write_text('% '+title+'\n% '+note+'\n'+sub.to_latex(index=False,escape=True),encoding='utf-8')
                files.append(f)
            # Wrapping and variable row heights keep readable labels without shrinking the entire table.
            columns=[textwrap.fill(str(c),21) for c in sub.columns]
            widths=[]
            for j,c in enumerate(sub.columns):
                length=max([len(str(c))]+[len(str(v)) for v in sub[c]])
                widths.append(min(37,max(13,length)))
            text=[[textwrap.fill(str(v),widths[j],break_long_words=True) for j,v in enumerate(row)] for row in sub.to_numpy()]
            h=[max(x.count('\n')+1 for x in row) for row in text]
            header=max(x.count('\n')+1 for x in columns)
            figw=max(7.5,sum(widths)*.11+0.6); figh=1.65+.34*(sum(h)+header)
            fig,ax=plt.subplots(figsize=(figw,figh));ax.set_axis_off()
            fig.subplots_adjust(left=.025,right=.975,top=1-.65/figh,bottom=.55/figh)
            tbl=ax.table(cellText=text,colLabels=columns,colWidths=np.array(widths)/sum(widths),cellLoc='center',bbox=[0,0,1,1])
            tbl.auto_set_font_size(False);tbl.set_fontsize(9.6)
            total=sum(h)+header
            for (i,j),cell in tbl.get_celld().items():
                cell.set_height((header if i==0 else h[i-1])/total)
                cell.set_edgecolor('white');cell.set_linewidth(.8)
                if i==0:cell.set_facecolor(BLUE);cell.set_text_props(color='white',weight='bold')
                else:
                    cell.set_facecolor('#F1F5F8' if i%2 else '#FFFFFF')
                    cell.set_text_props(color=DARK,ha='left' if j==0 else 'center')
            page_title=title+(f' (page {page})' if suffix else '')
            fig.text(.025,1-.16/figh,page_title,weight='bold',size=12,va='top',color=DARK)
            fig.text(.025,.10/figh,textwrap.fill(note,int(figw*13)),size=8,va='bottom',color=GREY)
            for ext in ['png','svg']:
                f=stem.with_suffix('.'+ext);fig.savefig(f,dpi=300,bbox_inches='tight',pad_inches=.12);files.append(f)
            plt.close(fig);self.record('Table',key+suffix,page_title,note,files,preview)
            if preview and self.show:
                display(Image(filename=str(stem.with_suffix('.png')),width=900))
    # Export a labelled figure in raster and vector formats.
    def figure(self,key,title,fig,note,preview=False):
        stem=self.figures/key;files=[]
        for ext in ['png','svg']:
            f=stem.with_suffix('.'+ext);fig.savefig(f,dpi=300,bbox_inches='tight',pad_inches=.12);files.append(f)
        plt.close(fig);self.record('Figure',key,title,note,files,preview)
        if preview and self.show:
            display(Image(filename=str(stem.with_suffix('.png')),width=850));display(Markdown(note))
    def counts_table(self,g,metrics):
        return pd.DataFrame([{'Model':self.label[s],**{mname(m):count_text(g[(g.source==s)&(g.metric==m)]) for m in metrics}} for s in self.names])
    # Export construct and metric summaries separately from support and composition.
    def metric_tables(self):
        note='Detected discrepancies among evaluable diagnostics, n/N (%). NE indicates an unavailable estimate. Reference limits are unadjusted; support diagnostics are reported separately.'
        self.heading('1. Overall comparison','Entries summarise detected discrepancies for each evaluation construct. Conditional fidelity includes the weighted mean and maximum supported distances. Support diagnostics are summarised separately.')
        # Insufficient synthetic mass was labelled core by the calculation code. Separate it from fidelity summaries.
        core=self.core[~self.core.metric.eq('synthetic_insufficient_mass')]
        overview=pd.DataFrame([{'Model':self.label[s],**{c:count_text(core[(core.source==s)&(core.construct==c)]) for c in CONSTRUCTS if c in set(core.construct)}} for s in self.names])
        numeric=core.assign(evaluable=core.status.eq('ok'),flagged=core.status.eq('ok')&core.alarm.eq(True)).groupby(['source','construct']).agg(planned=('unit','size'),evaluable=('evaluable','sum'),flagged=('flagged','sum')).reset_index()
        numeric['flagged_fraction']=numeric.flagged/numeric.evaluable.replace(0,np.nan)
        numeric.to_csv(self.root/'construct_fidelity_counts.csv',index=False)
        self.table('01_construct_overview','Table 1. Detected discrepancies by evaluation construct',overview,note,True)
        # Summarise detected discrepancies separately for each construct.
        for c in CONSTRUCTS:
            d=core[core.construct==c]
            if d.empty:continue
            for i,ss in enumerate(pages(self.names,self.sp),1):
                fig,ax=plt.subplots(figsize=(7.5,max(2.6,.47*len(ss)+1.4)),layout='constrained')
                values=[];labels=[]
                for s in ss:
                    g=d[(d.source==s)&d.status.eq('ok')];n=len(g);a=int(g.alarm.eq(True).sum());values.append(a/n if n else np.nan);labels.append(f'{a}/{n}' if n else 'NE')
                y=np.arange(len(ss));ax.barh(y,np.nan_to_num(values,nan=0),color=[self.colors[s] for s in ss],height=.6)
                for yy,x,t in zip(y,values,labels):ax.text((x if np.isfinite(x) else 0)+.015,yy,t,va='center',fontsize=9)
                ax.set_yticks(y,[self.label[s] for s in ss]);ax.invert_yaxis();ax.set_xlim(0,1.13)
                ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Proportion of evaluable diagnostics exceeding the reference limit')
                ax.axvline(self.alpha,color=GREY,ls='--',lw=1,label='Nominal reference-tail probability')
                ax.set_title(f'{c}: detected discrepancies',loc='left',weight='bold')
                ax.legend(loc='lower left',bbox_to_anchor=(0,-.31),frameon=False,fontsize=8)
                self.figure(f'01_{slug(c)}_overview_p{i:02}',f'{c}: detected discrepancies',fig,note)
        order={'Marginal':['Wasserstein Distance','KS statistic','TVD','Hellinger'],
               'Pairwise':["Spearman's rho","Bias-corrected Cramer's V",'Correlation ratio eta^2','Mutual information','Bivariate JSD'],
               'Conditional':['conditional_weighted','conditional_worst'],
               'Higher order':['common_margin_interaction_tvd','triplet_joint_tvd','risk_interaction_max'],
               'Decision':['Decision disagreement rate','Excess decision loss','Net benefit deterioration']}
        for c,ms in order.items():
            g=core[core.construct==c];ms=[m for m in ms if m in set(g.metric)]
            if not ms:continue
            self.heading(c+' results' if c!='Decision' else 'Decision fidelity and utility',
                         'Entries report the proportion of detected discrepancies for each model and metric.')
            self.table('02_'+slug(c)+'_metrics',c+': detected discrepancies by metric',self.counts_table(g,ms),note,True)
        # Support summaries use counts of detected discrepancies.
        for c in ['Marginal','Conditional','Higher order']:
            g=self.results[(self.results.construct==c)&(self.results.role.eq('support')|self.results.metric.eq('synthetic_insufficient_mass'))]
            if g.empty:continue
            self.table('03_'+slug(c)+'_support',c+': support and coverage checks',self.counts_table(g,list(g.metric.unique())),note)
        occupancy=self.results[(self.results.construct=='Conditional')&self.results.metric.eq('partition_occupancy_tvd')]
        if not occupancy.empty:
            self.table('03_conditional_composition','Conditional partitions: composition',self.counts_table(occupancy,['partition_occupancy_tvd']),
                       'Partition occupancy TVD measures the absolute redistribution of mass between fixed leaves. This composition diagnostic is summarised separately from conditional distances.')
            for i,ss in enumerate(pages(self.names,self.sp),1):
                rows=[]
                for unit in occupancy.unit.unique():
                    g=occupancy[occupancy.unit==unit];row={'Partition':str(unit)}
                    for source in ss:
                        a=g[g.source==source]
                        row[self.label[source]]=fmt(a.iloc[0].observed,4)+' / '+fmt(a.iloc[0].threshold,4) if len(a) and a.iloc[0].status=='ok' else 'Unavailable'
                    rows.append(row)
                self.table(f'03_conditional_composition_values_p{i:02}','Partition occupancy TVD: observed / reference',pd.DataFrame(rows),'Observed and reference-limit estimates use a common partition and unitless TVD.')
        # Raw marginal values are in variable-specific units, and never averaged over unlike scales.
        for m in order['Marginal']:
            g=core[(core.construct=='Marginal')&(core.metric==m)]
            if g.empty:continue
            units=[x for x in self.cols if x in set(g.unit)]
            for i,ss in enumerate(pages(self.names,self.sp),1):
                rows=[]
                for u in units:
                    h=g[g.unit==u];row={'Variable':vname(u)}
                    for s in ss:
                        r=h[h.source==s]
                        if len(r):
                            r=r.iloc[0];row[self.label[s]]=fmt(r.observed)+'*' if r.status=='ok' and r.alarm==True else fmt(r.observed) if r.status=='ok' else 'Unavailable'
                        else:row[self.label[s]]='Inapplicable'
                    rows.append(row)
                self.table(f'04_{slug(m)}_values_m{i:02}',f'Marginal {mname(m)} — observed discrepancies',pd.DataFrame(rows),
                    '* = above the source-specific '+self.ref_label+'. W1 uses the variable’s original units; KS, TVD and Hellinger are unitless.',m=='Wasserstein Distance' and i==1)
        # Export detailed results by construct.
        for c in CONSTRUCTS:
            g=self.results[self.results.construct==c]
            if g.empty:continue
            g.dropna(axis=1,how='all').to_csv(self.root/f'details_{slug(c)}.csv',index=False)
    # Summarise numerical quantiles and categorical probability discrepancies.
    def marginal(self):
        d=self.detail('marginal_detail')
        if d.empty:return
        self.heading('2. Marginal distributions','Numerical plots compare empirical quantiles on the original measurement scale. Categorical plots show differences in estimated probabilities, expressed in percentage points. Estimates use the complete samples.')
        for j in self.numerical:
            q=d[(d.unit==j)&d.statistic.str.startswith('quantile ')].copy()
            if q.empty:continue
            q['quantile']=q.statistic.str.split().str[-1].astype(float)
            for i,ss in enumerate(pages(self.names,self.sp),1):
                fig,ax=plt.subplots(figsize=(7.3,4.3),layout='constrained')
                lo=float(min(q.real.min(),q.synthetic.min()));hi=float(max(q.real.max(),q.synthetic.max()))
                ax.plot([lo,hi],[lo,hi],ls='--',color=GREY,label='Identity line')
                for s in ss:
                    g=q[q.source==s].sort_values('quantile')
                    ax.plot(g.real,g.synthetic,'o-',ms=4,lw=1.4,color=self.colors[s],label=self.label[s])
                ax.set(xlabel='Real audit quantile — '+vname(j),ylabel='Synthetic quantile — '+vname(j))
                ax.set_title(vname(j)+': quantile–quantile comparison',loc='left',weight='bold')
                ax.legend(frameon=False,loc='upper left',fontsize=8)
                self.figure(f'10_qq_{slug(j)}_p{i:02}',vname(j)+': quantile comparison',fig,
                    'Points represent 1%, 5%, 25%, 50%, 75%, 95% and 99% empirical quantiles. The diagonal represents exact agreement at these quantiles.',j==('sbp' if 'sbp' in self.numerical else self.numerical[0]) and i==1)
        for j in self.categorical:
            q=d[(d.unit==j)&d.statistic.str.startswith('category ')].copy()
            if q.empty:continue
            q['level']=q.statistic.str.removeprefix('category ')
            levels=list(q.groupby('level').real.max().sort_values(ascending=False).index)
            for a,lv in enumerate(pages(levels,10),1):
                for i,ss in enumerate(pages(self.names,self.sp),1):
                    fig,ax=plt.subplots(figsize=(7.5,max(3.3,.55*len(lv)+1.6)),layout='constrained')
                    for k,s in enumerate(ss):
                        g=q[q.source==s].set_index('level').reindex(lv)
                        # A category absent from both tables has zero mass; the union is from all sources.
                        ax.scatter(g.signed_gap.fillna(0)*100,np.arange(len(lv))+(k-(len(ss)-1)/2)*.10,
                                   s=29,color=self.colors[s],label=self.label[s])
                    base=q.groupby('level').real.max().reindex(lv).fillna(0)
                    ax.set_yticks(range(len(lv)),[f'{v}  (real {100*p:.1f}%)' for v,p in zip(lv,base)])
                    ax.invert_yaxis();ax.axvline(0,color=GREY,ls='--')
                    ax.set_xlabel('Synthetic − real category probability (percentage points)')
                    ax.set_title(vname(j)+': category probability differences',loc='left',weight='bold')
                    ax.legend(frameon=False,ncol=min(3,len(ss)),loc='upper left',bbox_to_anchor=(0,-.18),fontsize=8)
                    self.figure(f'11_categories_{slug(j)}_l{a:02}_m{i:02}',vname(j)+': category mass differences',fig,
                        'Positive = overrepresented; negative = underrepresented. Labels include real audit prevalence. Level codes follow the dataset schema.',j==self.settings.get('target') and a==i==1)
    # Compare association estimates and display joint-distribution distances.
    def pairwise(self):
        d=self.core[self.core.construct=='Pairwise'];self.heading('3. Pairwise relationships',
        'Scatterplots compare association coefficients estimated from the real and synthetic samples. The identity line represents equality of the estimated coefficients. Bivariate JSD summarises discrepancies in joint probability distributions.')
        for m,label,bounds in [("Spearman's rho",'Spearman rank correlation',(-1,1)),
          ("Bias-corrected Cramer's V",'Bias-corrected Cramér V',(0,1)),
          ('Correlation ratio eta^2','Correlation ratio η²',(0,1)),('Mutual information','Discretised mutual information (nats)',None)]:
            g=d[(d.metric==m)&d.status.eq('ok')].dropna(subset=['real_score','synthetic_score'])
            if g.empty:continue
            limits=bounds or (0,max(.01,float(g[['real_score','synthetic_score']].max().max())*1.05))
            for i,ss in enumerate(pages(self.names,self.sp),1):
                fig,axs=plt.subplots(int(np.ceil(len(ss)/3)),min(3,len(ss)),figsize=(10,3.25*int(np.ceil(len(ss)/3))),squeeze=False,layout='constrained')
                for ax,s in zip(axs.flat,ss):
                    h=g[g.source==s];flag=h.alarm.eq(True)
                    ax.plot(limits,limits,'--',color=GREY,lw=1)
                    ax.scatter(h.loc[~flag,'real_score'],h.loc[~flag,'synthetic_score'],c=BLUE,s=18,alpha=.8,label='Within reference')
                    ax.scatter(h.loc[flag,'real_score'],h.loc[flag,'synthetic_score'],c=ORANGE,marker='x',s=33,label='Above reference')
                    ax.set(xlim=limits,ylim=limits,xlabel='Real',ylabel='Synthetic');ax.set_aspect('equal',adjustable='box')
                    ax.set_title(self.label[s],fontsize=10)
                for ax in list(axs.flat)[len(ss):]:ax.set_visible(False)
                fig.suptitle(label+' — real vs synthetic',weight='bold')
                handles=[Line2D([],[],marker='o',ls='',color=BLUE,label='Within reference'),Line2D([],[],marker='x',ls='',color=ORANGE,label='Above reference'),Line2D([],[],ls='--',color=GREY,label='Identity line')]
                axs.flat[0].legend(handles=handles,frameon=False,fontsize=7,loc='upper left')
                self.figure(f'20_association_{slug(m)}_p{i:02}',label+' comparison',fig,'Each point represents a variable pair. Orange crosses denote absolute coefficient discrepancies exceeding the matched reference limit. Axis scales are identical across models.',m=="Spearman's rho" and i==1)
        # Display the matrix of bivariate JSD estimates.
        g=d[d.metric=='Bivariate JSD'];finite=g.loc[g.status.eq('ok'),'observed']
        vmax=max(float(finite.max()) if len(finite) else .01,1e-8)
        for i,s in enumerate(self.names,1):
            h=g[g.source==s];n=len(self.cols);matrix=np.full((n,n),np.nan);flag=np.zeros((n,n),bool)
            for r in h.itertuples():
                if r.status!='ok':continue
                x,y=r.unit.split(' | ');a,b=self.cols.index(x),self.cols.index(y)
                # lower triangle only: each unordered pair appears once
                a,b=max(a,b),min(a,b);matrix[a,b]=r.observed;flag[a,b]=r.alarm==True
            fig,ax=plt.subplots(figsize=(max(7,n*.34+2),max(6,n*.34+1)),layout='constrained')
            cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#F2F2F2')
            im=ax.imshow(matrix,vmin=0,vmax=vmax,cmap=cmap,aspect='equal')
            a,b=np.where(flag);ax.scatter(b,a,s=15 if n>16 else 33,marker='x',color=ORANGE,lw=1.2)
            ax.set_xticks(range(n),[vname(x) for x in self.cols],rotation=55,ha='right')
            ax.set_yticks(range(n),[vname(x) for x in self.cols]);ax.tick_params(labelsize=7 if n>16 else 9)
            ax.set_title(self.label[s]+' — bivariate distribution differences',loc='left',weight='bold')
            fig.colorbar(im,ax=ax,shrink=.7,label='Joint Jensen–Shannon divergence (bits)')
            ax.legend(handles=[Line2D([],[],marker='x',ls='',color=ORANGE,label='Above matched reference limit')],frameon=False,loc='upper left',bbox_to_anchor=(0,1.01))
            self.figure(f'21_joint_jsd_{i:02}_{slug(s)}',self.label[s]+' bivariate JSD',fig,'Darker blue = larger raw joint-distribution discrepancy; 0 = identical discretised joint distribution. Cross = above reference. Grey cells = diagonal, duplicate triangle or unavailable pair. Same colour scale for every model.',i==1)
        # Summarise localised discrepancies separately for each metric.
        self.top_tables(d,'22_pairwise',5)
    # Localise selected detected discrepancies using the documented ordering rule.
    def top_tables(self,d,prefix,k):
        for m in d.metric.unique():
            rows=[]
            g=d[(d.metric==m)&d.status.eq('ok')&d.alarm.eq(True)]
            if g.empty:continue
            for s in self.names:
                h=g[g.source==s].sort_values(['tail_probability','excess'],ascending=[True,False]).head(k)
                for r in h.itertuples():rows.append({'Model':self.label[s],'Location':uname(r.unit),'Observed':fmt(r.observed,4),'Reference limit':fmt(r.threshold,4)})
            self.table(prefix+'_'+slug(m),'Localisation: '+mname(m),pd.DataFrame(rows),
                       f'For each model, up to {k} detected discrepancies are selected in ascending order of empirical tail probability, with ties ordered by decreasing excess. Selection is exploratory.')
    # Summarise weighted and maximum conditional distances and partition rules.
    def conditional(self):
        d=self.core[(self.core.construct=='Conditional')&~self.core.metric.eq('synthetic_insufficient_mass')]
        self.heading('4. Conditional fidelity (LOO-style partitions)','For each target, all other variables define a fixed real-development partition. Numerical conditional discrepancies are W1 divided by the development scale; categorical discrepancies are TVD. Weighted mean and worst supported leaf measure different aspects of conditional fidelity.')
        for m in ['conditional_weighted','conditional_worst']:
            for kind,filter_ in [('tree',d.partition.eq('tree')),('strata',d.partition.str.startswith('strata:',na=False))]:
                for typ,cols in [('numeric',self.numerical),('categorical',self.categorical)]:
                    g=d[(d.metric==m)&filter_&d.target.isin(cols)]
                    if g.empty:continue
                    for j,units in enumerate(pages(g.unit.unique(),10),1):
                        for i,ss in enumerate(pages(self.names,self.sp),1):
                            fig,ax=plt.subplots(figsize=(8.5,max(3.2,.58*len(units)+1.7)),layout='constrained')
                            # Paired observed and limit markers on the SAME metric scale.
                            for k,s in enumerate(ss):
                                h=g[g.source==s].set_index('unit').reindex(units)
                                y=np.arange(len(units))+(k-(len(ss)-1)/2)*.10
                                ok=h.status.eq('ok').to_numpy()
                                x=h.observed.to_numpy(float);t=h.threshold.to_numpy(float)
                                ax.hlines(y[ok],np.minimum(x,t)[ok],np.maximum(x,t)[ok],color=self.colors[s],alpha=.45,lw=1)
                                ax.scatter(x[ok],y[ok],color=self.colors[s],s=24,label=self.label[s],zorder=3)
                                ax.scatter(t[ok],y[ok],color=self.colors[s],marker='|',s=80,zorder=3)
                            labels=[vname(str(u).split('|')[0])+((' / '+str(u).split('|')[1].replace('strata:','').replace('_',' ')) if kind=='strata' else '') for u in units]
                            ax.set_yticks(range(len(units)),[textwrap.fill(x,33) for x in labels]);ax.invert_yaxis();ax.set_xlim(left=0)
                            ax.set_xlabel('Conditional distance (W1 / development scale)' if typ=='numeric' else 'Conditional distance (TVD)')
                            ax.set_title(mname(m)+' — '+kind+' / '+typ+'\nCircle: observed distance   |   Tick: real–real reference limit',loc='left',weight='bold',fontsize=11)
                            ax.legend(frameon=False,ncol=min(3,len(ss)),loc='upper left',bbox_to_anchor=(0,-.18),fontsize=8)
                            self.figure(f'30_{slug(m)}_{kind}_{typ}_u{j:02}_m{i:02}',mname(m)+' by target',fig,
                                'Circle = observed discrepancy; vertical tick = matched real–real reference limit. A circle to the right of its tick exceeds the reference. Missing markers indicate unavailable estimates.',m=='conditional_weighted' and kind=='tree' and typ=='numeric' and i==j==1)
        # Summarise conditional leaf estimates.
        leaves=self.detail('conditional_leaves')
        if not leaves.empty:
            target='sbp' if 'sbp' in self.numerical else self.settings.get('target') or self.cols[0]
            g=leaves[(leaves.target==target)&(leaves.partition=='tree')]
            if not g.empty:
                base=g[g.source==self.names[0]].sort_values('real_weight',ascending=False)
                chosen=base.head(6).leaf.tolist()
                rules=base[base.leaf.isin(chosen)][['leaf','rule','real_weight']].copy()
                rules.columns=['Leaf','Condition (fixed on development data)','Real audit share'];rules['Real audit share']=rules['Real audit share'].map(pct)
                self.table('31_conditional_leaf_definitions',vname(target)+': largest real-audit leaves',rules,'Leaves are ordered by their proportion of the real audit sample.',True)
                for i,ss in enumerate(pages(self.names,self.sp),1):
                    rows=[]
                    for l in chosen:
                        row={'Leaf':f'Leaf {l}'}
                        for s in ss:
                            h=g[(g.leaf==l)&(g.source==s)]
                            r=h.iloc[0] if len(h) else None
                            row[self.label[s]]=(fmt(r.observed,4)+(' *' if r.alarm==True else '')) if r is not None and r.status=='ok' else 'Unavailable'
                        rows.append(row)
                    self.table(f'32_conditional_leaf_gaps_m{i:02}',vname(target)+': conditional leaf discrepancies',pd.DataFrame(rows),
                               '* = above matched leaf-specific reference limit. Numeric W1 is scaled by development dispersion; categorical TVD is unitless.',i==1)
    # Report family maxima, coverage and localised triplet estimates.
    def higher(self):
        self.heading('5. Higher-order structure','The family statistic is the maximum pilot-scaled triplet discrepancy. Its reference distribution comprises the maxima calculated across real–real replications. The reported ratio expresses the observed statistic relative to its empirical reference limit.')
        f=self.families
        if f.empty:return
        rows=[]
        fs=list(f.family.unique())
        for s in self.names:
            row={'Model':self.label[s]}
            for fam in fs:
                h=f[(f.source==s)&(f.family==fam)]
                if len(h) and h.iloc[0].status=='ok' and h.iloc[0].threshold>0:
                    r=h.iloc[0];row[FAMILY.get(fam,fam)]=f'{r.observed/r.threshold:.2f}×'+(' *' if r.alarm==True else '')
                else:row[FAMILY.get(fam,fam)]='Unavailable'
            rows.append(row)
        self.table('40_higher_order_families','Higher-order family maxima / reference limits',pd.DataFrame(rows),
                   'An asterisk denotes a family-level detection relative to the complete-null reference limit. Strong family-wise error control requires additional validation. Coverage is reported separately.',True)
        for fam in fs:
            h=f[f.family==fam]
            self.table('41_coverage_'+slug(fam),FAMILY.get(fam,fam)+': family coverage',
                       pd.DataFrame([{'Model':self.label[r.source],'Planned':int(r.planned),'Reference eligible':int(r.eligible),
                                      'Observed evaluable':int(getattr(r,'observed_available')) if pd.notna(getattr(r,'observed_available',np.nan)) else 'Unavailable'} for r in h.itertuples()]),
                       'The coverage summary records planned, reference-eligible and observed evaluable triplets.')
        for i,ss in enumerate(pages(self.names,self.sp),1):
            fig,axs=plt.subplots(len(fs),1,figsize=(7.5,2.1*len(fs)),squeeze=False,layout='constrained')
            for ax,fam in zip(axs.flat,fs):
                h=f[f.family==fam].set_index('source').reindex(ss)
                val=h.observed/h.threshold.where(h.threshold>0);y=np.arange(len(ss))
                ax.barh(y,val,color=[self.colors[s] for s in ss],height=.55)
                ax.axvline(1,color=ORANGE,ls='--');ax.set_yticks(y,[self.label[s] for s in ss]);ax.invert_yaxis()
                ax.set_xlabel('Observed family maximum / reference limit');ax.set_title(FAMILY.get(fam,fam),loc='left',fontsize=10)
            self.figure(f'40_higher_family_ratios_p{i:02}','Reference-normalised higher-order family discrepancies',fig,
                        'Ratios above unity exceed the family reference limit. Each ratio is standardised to its corresponding family reference distribution.',i==1)
        self.top_tables(self.core[self.core.construct=='Higher order'],'42_triplets',3)

        h=self.core[(self.core.construct=='Higher order')&self.core.status.eq('ok')]
        for metric in ['common_margin_interaction_tvd','triplet_joint_tvd','risk_interaction_max']:
            g=h[h.metric==metric].copy()
            if g.empty:continue
            # Common comparison panel chosen by largest observed excess anywhere; explicitly exploratory.
            units=g.groupby('unit').excess.max().sort_values(ascending=False).head(6).index.tolist()
            for i,ss in enumerate(pages(self.names,self.sp),1):
                fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
                for k,src in enumerate(ss):
                    d=g[g.source==src].set_index('unit').reindex(units)
                    y=np.arange(len(units))+(k-(len(ss)-1)/2)*.1
                    ok=d.status.eq('ok').to_numpy();obs=d.observed.to_numpy(float);lim=d.threshold.to_numpy(float)
                    ax.hlines(y[ok],np.minimum(obs,lim)[ok],np.maximum(obs,lim)[ok],color=self.colors[src],alpha=.5)
                    ax.scatter(obs[ok],y[ok],color=self.colors[src],s=25,label=self.label[src]);ax.scatter(lim[ok],y[ok],color=self.colors[src],marker='|',s=80)
                ax.set_yticks(range(len(units)),[textwrap.fill(uname(u),36) for u in units]);ax.invert_yaxis();ax.set_xlim(left=0)
                ax.set_xlabel('Absolute risk interaction gap (probability scale)' if metric=='risk_interaction_max' else 'Total variation distance')
                ax.set_title(mname(metric)+' — six localised triplets\nCircle: observed distance   |   Tick: reference limit',loc='left',weight='bold',fontsize=11)
                ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper left',bbox_to_anchor=(0,-.19))
                self.figure(f'43_triplet_localisation_{slug(metric)}_p{i:02}',mname(metric)+' localised triplets',fig,
                    'The six triplets are selected by the largest observed excess across models. Circles represent observed discrepancies and ticks represent unadjusted reference limits. Selection is exploratory.',False)

    # Summarise threshold and resource-allocation utility separately.
    def decisions(self):
        d=self.decision
        if d.empty:return
        self.heading('6. Decision utility','Results are stratified by decision scenario. Excess loss is the difference in mean loss between synthetic-trained and real-trained models; positive values indicate greater loss. Threshold-specific net benefit is reported for probability-threshold scenarios.')
        for kind in ['threshold','budget']:
            g=d[d.scenario==kind]
            for value,h in g.groupby('value',sort=True):
                rows=[]
                for r in h.itertuples():
                    dr=self.results[(self.results.source==r.source)&(self.results.unit==r.unit)&(self.results.metric=='Decision disagreement rate')]
                    row={'Model':self.label[r.source],'Action disagreement':pct(float(dr.iloc[0].observed)) if len(dr) else 'Unavailable','Selected (synthetic)':pct(r.synthetic_selected),
                         'Real loss':fmt(r.real_loss,4),'Synthetic loss':fmt(r.synthetic_loss,4),'Excess loss':fmt(r.excess_loss,4),
                         '90% paired interval':f'[{fmt(r.lower_one_sided_95,4)}, {fmt(r.upper_one_sided_95,4)}]'}
                    if kind=='threshold':row['Net benefit gap']=fmt(r.synthetic_nb-r.real_nb,4)
                    if self.settings.get('practical_margin') is not None:row['Practical assessment']=r.practical_status
                    rows.append(row)
                self.table(f'50_{kind}_{slug(f"{value:.6g}")}',f'{kind.capitalize()} rule at {value:.1%}: decision utility',pd.DataFrame(rows),
                    'Action disagreement is the proportion of audit individuals with different selection status. Loss is expressed as mean cost. The central 90% paired bootstrap interval uses one-sided 95% endpoints and is conditional on the fitted models. Net benefit differences are synthetic minus real.',kind=='threshold' and np.isclose(value,self.settings['cost_FP']/(self.settings['cost_FP']+self.settings['cost_FN'])))
                # Summarise the components of classification error.
                self.table(f'51_{kind}_{slug(f"{value:.6g}")}_errors',f'{kind.capitalize()} rule at {value:.1%}: decision errors',
                           pd.DataFrame([{'Model':self.label[r.source],'Real FNR':pct(r.real_fnr),'Synthetic FNR':pct(r.synthetic_fnr),
                                          'Real FPR':pct(r.real_fpr),'Synthetic FPR':pct(r.synthetic_fpr)} for r in h.itertuples()]),
                           'FNR = fraction of actual events missed; FPR = fraction of actual non-events selected.')
            if g.empty:continue
            for i,ss in enumerate(pages(self.names,self.sp),1):
                fig,ax=plt.subplots(figsize=(7.6,4.3),layout='constrained')
                for s in ss:
                    h=g[g.source==s].sort_values('value')
                    ax.plot(h.value,h.excess_loss,'o-',color=self.colors[s],label=self.label[s])
                ax.axhline(0,color=GREY,ls='--');ax.set_xlabel('Probability threshold' if kind=='threshold' else 'Allocation budget')
                ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Difference in mean decision loss (cost units)')
                ax.set_title('Decision loss: '+kind+' rules',loc='left',weight='bold');ax.legend(frameon=False,ncol=2,fontsize=8)
                self.figure(f'50_excess_loss_{kind}_p{i:02}','Decision excess loss — '+kind,fig,'Positive values indicate increased mean loss associated with the synthetic-trained model; negative values indicate reduced mean loss.',i==1)
            # Display uncertainty for a selected rule in each decision scenario.
            values=sorted(g.value.unique());value=min(values,key=lambda x:abs(x-(self.settings['cost_FP']/(self.settings['cost_FP']+self.settings['cost_FN']) if kind=='threshold' else .2)))
            for i,ss in enumerate(pages(self.names,self.sp),1):
                h=g[np.isclose(g.value,value)&g.source.isin(ss)].set_index('source').reindex(ss)
                fig,ax=plt.subplots(figsize=(7.5,max(3,.48*len(ss)+1.5)),layout='constrained');y=np.arange(len(ss))
                ax.hlines(y,h.lower_one_sided_95,h.upper_one_sided_95,color=BLUE,lw=2)
                ax.scatter(h.excess_loss,y,c=BLUE,s=35,zorder=3);ax.axvline(0,color=GREY,ls='--')
                ax.set_yticks(y,[self.label[s] for s in ss]);ax.invert_yaxis();ax.set_xlabel('Difference in mean decision loss (cost units)')
                ax.set_title(f'{kind.capitalize()} {value:.1%} — paired decision loss uncertainty',loc='left',weight='bold')
                self.figure(f'51_loss_interval_{kind}_p{i:02}',f'{kind} {value:.1%}: uncertainty',fig,'Points represent excess mean loss; horizontal lines represent central 90% paired bootstrap intervals with one-sided 95% endpoints. Practical acceptability requires a prespecified tolerance.',i==1)

            for i,ss in enumerate(pages(self.names,self.sp),1):
                fig,ax=plt.subplots(figsize=(7.6,4.3),layout='constrained')
                for src in ss:
                    h=self.results[(self.results.source==src)&(self.results.metric=='Decision disagreement rate')&(self.results.scenario==kind)].sort_values('value')
                    h=h[h.status.eq('ok')]
                    ax.plot(h.value,h.observed,'o-',color=self.colors[src],label=self.label[src])
                    ax.plot(h.value,h.threshold,'--',color=self.colors[src],alpha=.65)
                ax.set(xlabel='Probability threshold' if kind=='threshold' else 'Allocation budget',ylabel='Share with different actions')
                ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_title('Decision agreement — '+kind+' rules\nSolid: observed; dashed: matched reference limit',loc='left',weight='bold',fontsize=11)
                ax.legend(frameon=False,ncol=2,fontsize=8)
                self.figure(f'53_disagreement_{kind}_p{i:02}','Decision disagreement — '+kind,fig,
                    'The fraction of audit individuals whose action differs between synthetic-trained and real-trained decision models. A solid curve above its dashed curve indicates a detected discrepancy.',False)

        # Display threshold-specific net benefit.
        g=d[d.scenario=='threshold']
        if not g.empty:
            for i,ss in enumerate(pages(self.names,self.sp),1):
                fig,ax=plt.subplots(figsize=(7.6,4.3),layout='constrained')
                h=g[g.source==self.names[0]].sort_values('value');ax.plot(h.value,h.real_nb,'k--o',label='Real trained')
                for s in ss:
                    h=g[g.source==s].sort_values('value');ax.plot(h.value,h.synthetic_nb,'o-',color=self.colors[s],label=self.label[s])
                ax.set(xlabel='Probability threshold',ylabel='Net benefit');ax.xaxis.set_major_formatter(PercentFormatter(1))
                ax.set_title('Decision curve: threshold-specific net benefit',loc='left',weight='bold');ax.legend(frameon=False,ncol=2,fontsize=8)
                self.figure(f'52_net_benefit_p{i:02}','Threshold-specific decision curve',fig,'Larger net benefit indicates greater estimated utility at a given threshold. The threshold determines the weight assigned to false positives; this coincides with the fixed-cost ratio at the cost-optimal threshold.',i==1)

    # Plot full-sample empirical distribution summaries.
    def distribution_profiles(self):
        path=self.run/'distribution_profiles.csv'
        if not path.exists():return
        d=pd.read_csv(path,keep_default_na=False)
        for c in ['x','real','synthetic']:d[c]=pd.to_numeric(d[c],errors='coerce')
        self.heading('Distribution-level checks','ECDFs show cumulative proportions across the numerical range. Categorical figures display estimated probabilities. Conditional examples use the largest real-audit leaf of the development-fitted tree, subject to support requirements.')
        for (scope,var),g in d.groupby(['scope','variable'],sort=False):
            typ=g.kind.iloc[0]; leaf=g.condition.iloc[0];real_label='Real audit'
            if scope=='conditional':real_label='Real audit within selected leaf'
            title=f'{vname(var)} — '+('marginal distribution' if scope=='marginal' else 'conditional distribution')
            main=(scope=='marginal' and var==('sbp' if 'sbp' in self.numerical else (self.numerical or self.cols)[0])) or (scope=='conditional' and var==self.settings.get('target'))
            if typ=='ecdf':
                # Plot exact empirical CDF evaluations on a shared real-defined grid.
                for i,ss in enumerate(pages(self.names,self.sp),1):
                    fig,ax=plt.subplots(figsize=(7.6,4.6),layout='constrained')
                    h=g[g.source==self.names[0]].sort_values('x')
                    ax.step(h.x,h.real,where='post',color='black',lw=2,ls='--',label=real_label,zorder=4)
                    for src in ss:
                        h=g[g.source==src].sort_values('x')
                        if not h.empty and h.synthetic.notna().any():ax.step(h.x,h.synthetic,where='post',color=self.colors[src],lw=1.35,label=self.label[src])
                    ax.set(xlabel=vname(var),ylabel='Cumulative proportion',ylim=(-.02,1.02))
                    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_title(title,loc='left',weight='bold')
                    ax.legend(frameon=False,ncol=2,fontsize=8,loc='best')
                    self.figure(f'12_{scope}_ecdf_{slug(var)}_p{i:02}',title,fig,
                        'Empirical cumulative probabilities are evaluated on a shared grid defined by real-audit quantiles and equally spaced values, including left limits. The horizontal range follows the real audit. '+(f'Condition: {leaf}. ' if leaf else '')+'Estimates use the complete empirical samples.',main and i==1)
            else:
                levels=list(g.groupby('level').real.max().sort_values(ascending=False).index)
                for a,lv in enumerate(pages(levels,8),1):
                    for i,ss in enumerate(pages(self.names,self.sp),1):
                        fig,ax=plt.subplots(figsize=(8,max(3.5,.6*len(lv)+1.8)),layout='constrained')
                        real=g[g.source==self.names[0]].set_index('level').reindex(lv).real.fillna(0)
                        y=np.arange(len(lv));ax.scatter(real,y,c='black',marker='D',s=38,label=real_label,zorder=4)
                        for k,src in enumerate(ss):
                            h=g[g.source==src].set_index('level').reindex(lv)
                            yy=y+(k-(len(ss)-1)/2)*.10
                            # Only set absent categories to zero when the leaf is evaluable.
                            if not h.empty and h.synthetic.notna().any():
                                ax.scatter(h.synthetic.fillna(0),yy,c=self.colors[src],s=26,label=self.label[src])
                        ax.set_yticks(y,lv);ax.invert_yaxis();ax.set_xlim(-.01,1.02)
                        ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Category probability')
                        ax.set_title(title,loc='left',weight='bold')
                        ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper left',bbox_to_anchor=(0,-.17))
                        self.figure(f'13_{scope}_probability_{slug(var)}_l{a:02}_m{i:02}',title,fig,
                           'Black diamond = real probability; coloured circle = synthetic probability. '+(f'Condition: {leaf}. ' if leaf else '')+'Conditional estimates are displayed where the minimum support requirement is satisfied.',main and i==a==1)
    # Plot real joint probabilities and signed synthetic probability differences.
    def joint_profiles(self):
        path=self.run/'joint_distribution_profiles.csv'
        if not path.exists():return
        d=pd.read_csv(path,keep_default_na=False)
        for c in ['real','synthetic']:d[c]=pd.to_numeric(d[c],errors='coerce')
        self.heading('Example joint distributions','The figures show estimated real joint probabilities and signed synthetic-minus-real probability differences. Numerical intervals and example pairs are defined from the development data and schema.')
        for (x,y),g in d.groupby(['x_variable','y_variable'],sort=False):
            lx=list(g.x_level.unique());ly=list(g.y_level.unique())
            if len(lx)>16 or len(ly)>16:continue # wide tables remain in raw exports
            vmax=max(float(np.nanmax(np.abs(g.synthetic-g.real)))*100,1e-5)
            for i,ss in enumerate(pages(self.names,self.sp),1):
                count=len(ss)+1;cols=min(3,count);rows=int(np.ceil(count/cols))
                fig,axs=plt.subplots(rows,cols,figsize=(4.0*cols,3.6*rows),squeeze=False,layout='constrained')
                base=g[g.source==self.names[0]].pivot(index='y_level',columns='x_level',values='real').reindex(index=ly,columns=lx).fillna(0)
                im=axs.flat[0].imshow(base.to_numpy()*100,cmap='Blues',vmin=0,aspect='auto')
                axs.flat[0].set_title('Real audit probability (%)');fig.colorbar(im,ax=axs.flat[0],shrink=.65,label='%')
                ims=[]
                for ax,src in zip(list(axs.flat)[1:],ss):
                    h=g[g.source==src].assign(gap=lambda z:100*(z.synthetic-z.real)).pivot(index='y_level',columns='x_level',values='gap').reindex(index=ly,columns=lx).fillna(0)
                    im2=ax.imshow(h.to_numpy(),cmap='RdBu_r',vmin=-vmax,vmax=vmax,aspect='auto');ims.append(ax)
                    ax.set_title(self.label[src]+' — difference')
                for ax in list(axs.flat)[:count]:
                    ax.set_xticks(range(len(lx)),lx,rotation=55,ha='right');ax.set_yticks(range(len(ly)),ly);ax.tick_params(labelsize=7)
                    ax.set_xlabel(vname(x));ax.set_ylabel(vname(y))
                for ax in list(axs.flat)[count:]:ax.set_visible(False)
                if ims:fig.colorbar(im2,ax=ims,shrink=.65,label='Synthetic − real (percentage points)')
                fig.suptitle(vname(x)+' × '+vname(y)+' — joint probability mass',weight='bold')
                self.figure(f'23_joint_cells_{slug(x)}_{slug(y)}_p{i:02}',vname(x)+' × '+vname(y)+' joint probability mass',fig,
                   'The real panel shows joint probabilities (%). Synthetic panels show signed differences (percentage points), using a common symmetric colour scale: red = excess mass; blue = missing mass; white = zero. Separate real probability scale.',i==1 and x==('age_years' if 'age_years' in self.numerical else self.numerical[0] if self.numerical else self.cols[0]))


    def variable_results(self):
        """Organise the diagnostic results by variable and outcome association."""
        target=self.settings.get('target')
        d=self.results.copy()
        c=self.core
        valid=c[c.status.eq('ok')]
        self.heading('Variable-level results','Each variable has separate marginal and conditional tables. Relationship summaries report the number of detected discrepancies involving that variable. A relationship may contribute to the summaries of several variables.')
        # Compact tables by variable, with observed values and the matched limits.
        def values(g,metrics):
            rows=[]
            for src in self.names:
                row={'Model':self.label[src]}
                for m in metrics:
                    h=g[(g.source==src)&(g.metric==m)]
                    if h.empty:
                        row[mname(m)]='Inapplicable';continue
                    r=h.iloc[0]
                    if r.status=='ok':
                        row[mname(m)]=fmt(r.observed,4)+' / '+fmt(r.threshold,4)+(' *' if r.alarm==True else '')
                    else:row[mname(m)]='Unavailable'
                rows.append(row)
            return pd.DataFrame(rows)
        note='Cells contain the observed distance / matched empirical reference limit. An asterisk indicates a detected discrepancy.'
        variable_summary=[]
        for v in self.cols:
            marg=c[(c.construct=='Marginal')&c.unit.eq(v)]
            cond=c[(c.construct=='Conditional')&c.target.eq(v)&c.metric.isin(['conditional_weighted','conditional_worst'])]
            pair=c[(c.construct=='Pairwise')&c.unit.map(lambda u:v in str(u).split(' | '))]
            trip=c[(c.construct=='Higher order')&c.unit.map(lambda u:v in str(u).split(' | '))]
            for src in self.names:
                for con,g in [('Marginal',marg),('Conditional',cond),('Pairwise',pair),('Higher order',trip)]:
                    h=g[g.source==src];ok=h.status.eq('ok')
                    variable_summary.append(dict(variable=v,source=src,construct=con,planned=len(h),evaluable=int(ok.sum()),exceedances=int((ok&h.alarm.eq(True)).sum())))
            if not marg.empty:
                self.table(f'60_{slug(v)}_marginal',vname(v)+': marginal discrepancy',values(marg,list(marg.metric.unique())),note+' Wasserstein distance uses the original measurement scale; KS, TVD and Hellinger are unitless.')
            for part,g in cond.groupby('partition',sort=False):
                label='Development tree' if part=='tree' else str(part).replace('strata:','Stratification: ').replace('_',' ')
                self.table(f'61_{slug(v)}_{slug(part)}',vname(v)+': conditional discrepancies — '+label,
                           values(g,['conditional_weighted','conditional_worst']),note+' Numerical distances use the development dispersion scale; categorical distances use TVD.')
            # Separate association-specific estimates in the outcome-focused tables.
            if target and v!=target:
                h=pair[pair.unit.map(lambda u:target in str(u).split(' | '))]
                for m,g in h.groupby('metric',sort=False):
                    rows=[]
                    for r in g.itertuples():
                        row={'Model':self.label[r.source]}
                        if np.isfinite(r.real_score) and np.isfinite(r.synthetic_score):
                            row.update({'Real association':fmt(r.real_score,4),'Synthetic association':fmt(r.synthetic_score,4)})
                        row.update({'Observed discrepancy':fmt(r.observed,4),'Reference limit':fmt(r.threshold,4),'Detected discrepancy':'Yes' if r.alarm==True else 'No' if r.status=='ok' else 'Unavailable'})
                        rows.append(row)
                    self.table(f'62_{slug(v)}_{slug(m)}',vname(v)+' × '+vname(target)+': '+mname(m),pd.DataFrame(rows),
                               'The discrepancy is evaluated against the matched real–real reference distribution. Association estimates describe the observed relationship.')
        vs=pd.DataFrame(variable_summary)
        vs['exceedance_fraction']=vs.exceedances/vs.evaluable.replace(0,np.nan)
        vs.to_csv(self.root/'variable_diagnostic_counts.csv',index=False)
        # One cross-model matrix for each construct; raw values are preserved above.
        for con in ['Marginal','Conditional','Pairwise','Higher order']:
            g=vs[vs.construct==con]
            for page,ss in enumerate(pages(self.names,self.sp),1):
                rows=[]
                for v in self.cols:
                    row={'Variable':vname(v)}
                    for src in ss:
                        r=g[(g.variable==v)&(g.source==src)].iloc[0]
                        row[self.label[src]]=f'{r.exceedances}/{r.evaluable}'+(f'; {r.planned-r.evaluable} NE' if r.planned>r.evaluable else '') if r.evaluable else 'Unavailable'
                    rows.append(row)
                self.table(f'63_{slug(con)}_variable_summary_m{page:02}',con+': variable-level detected discrepancies',pd.DataFrame(rows),
                           'Entries are detected discrepancies / evaluable diagnostics. NE indicates an unavailable estimate. Pairwise and higher-order relationships contribute to the summary of every constituent variable.',con in ('Marginal','Conditional') and page==1)
        # Outcome relevance uses a separate development-validation experiment.
        pred_path=self.run/'predictor_relevance.csv'
        if pred_path.exists():
            pred=pd.read_csv(pred_path)
            if not pred.empty:
                pred=pred.sort_values('log_loss_increase',ascending=False)
                self.heading('Predictor relevance','Logistic regression is refitted after excluding each predictor. Evaluation uses the real development validation sample. Positive changes in log loss indicate a reduction in predictive performance following exclusion.')
                tab=pd.DataFrame({'Predictor':pred.variable.map(vname),'Log loss increase':pred.log_loss_increase.map(lambda x:fmt(x,5)),
                                 'AUROC decrease':pred.auc_decrease.map(lambda x:fmt(x,5)),
                                 'Loss increase, cost-optimal threshold':pred.threshold_loss_increase.map(lambda x:fmt(x,5)),
                                 'Loss increase, 20% allocation':pred.budget20_loss_increase.map(lambda x:fmt(x,5))})
                self.table('64_predictor_relevance','Predictor ablation on real development validation data',tab,
                           f"Training n={int(pred.training_n.iloc[0]):,}; validation n={int(pred.validation_n.iloc[0]):,}. Full-model log loss={pred.baseline_log_loss.iloc[0]:.4f}; AUROC={pred.baseline_auc.iloc[0]:.4f}. Estimates are conditional on the specified logistic model and cost function.",True)
                for page,ix in enumerate(pages(range(len(pred)),12),1):
                    h=pred.iloc[ix];fig,ax=plt.subplots(figsize=(7.6,max(3,.38*len(h)+1.5)),layout='constrained')
                    y=np.arange(len(h));ax.barh(y,h.log_loss_increase,color=BLUE);ax.axvline(0,color=GREY,lw=1)
                    ax.set_yticks(y,h.variable.map(vname));ax.invert_yaxis()
                    ax.set_xlabel('Increase in validation log loss after predictor exclusion')
                    ax.set_title('Incremental predictive contribution',loc='left',weight='bold')
                    self.figure(f'64_predictor_relevance_p{page:02}','Predictor ablation',fig,
                                'Predictors are ordered by their incremental contribution to validation log loss in the full logistic regression model.',page==1)
        # Report the largest observed deviations within each metric family.
        rows=[]
        for m,g in valid[valid.construct.eq('Marginal')].groupby('metric'):
            # Within-metric rank by number of models exceeding, followed by the largest matched ratio.
            # W1 has variable-specific units, so its ratios are used for this ordering.
            rank=g.groupby('unit').agg(exceedances=('alarm','sum'),maximum_ratio=('ratio','max')).sort_values(['exceedances','maximum_ratio'],ascending=False)
            for v,r in rank.iterrows():rows.append(dict(variable=v,metric=m,models_exceeding=int(r.exceedances),maximum_reference_ratio=r.maximum_ratio))
        pd.DataFrame(rows).to_csv(self.root/'marginal_variable_priority.csv',index=False)
        if target:
            h=valid[(valid.construct=='Pairwise')&valid.metric.eq('Mutual information')&valid.unit.map(lambda u:target in str(u).split(' | '))]
            rows=[]
            for u,g in h.groupby('unit'):
                v=next(x for x in u.split(' | ') if x!=target)
                rows.append({'Variable':vname(v),'Real MI (nats)':fmt(g.real_score.iloc[0],4),'Models exceeding':f'{int(g.alarm.sum())}/{len(g)}','Largest MI difference':fmt(g.observed.max(),4)})
            if rows:self.table('65_outcome_relationships','Outcome associations: mutual information',pd.DataFrame(rows),'Mutual information is estimated from development-defined numerical intervals and categorical levels. Values characterise bivariate outcome dependence.',True)

    # Write the browsable index and output catalogue.
    def finish(self):
        pd.DataFrame(self.catalog).to_csv(self.root/'index.csv',index=False)
        pd.DataFrame([{'source':s,'display_label':self.label[s]} for s in self.names]).to_csv(self.root/'model_labels.csv',index=False)
        lines=['# Evaluation results','',
               f"Dataset: {self.settings['dataset']}; real audit n={self.settings['n_audit']:,}; reference replications B={self.settings['B']}; alpha={self.alpha:g}.",
               'Results describe fidelity and decision utility using matched empirical reference limits for each source.',
               'NE indicates an unavailable estimate. Zero reference limits require inspection of the absolute discrepancy and support status. Detailed diagnostic CSVs are available in the parent directory.',
               'PNG: 300 dpi for slides; SVG: editable vector; CSV: editable data; TEX: LaTeX tabular (booktabs package).','']
        for r in self.catalog:lines.extend([f"## {r['title']}",r['caption'],r['files'],''])
        (self.root/'README.md').write_text('\n'.join(lines),encoding='utf-8')
        import html
        esc=html.escape
        cards=[]
        for section in ['Main','Variables','Supplement']:
            cards.append(f'<h2 id="{section.lower()}">{section} outputs</h2>')
            for r in self.catalog:
                if r['section']!=section:continue
                files=r['files'].split('; ');png=next((x for x in files if x.endswith('.png')),'')
                links=' · '.join(f'<a href="{esc(x)}">{Path(x).suffix[1:].upper()}</a>' for x in files)
                cards.append(f'<article><h3>{esc(r["title"])}</h3><p>{esc(r["caption"])}</p><p>{links}</p><a href="{esc(png)}"><img loading="lazy" src="{esc(png)}" alt="{esc(r["title"])}"></a></article>')
        (self.root/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Evaluation report</title><style>body{font:16px system-ui;color:#1b2733;max-width:1150px;margin:32px auto;padding:0 20px;background:#f4f7fa}article{background:white;padding:22px;margin:18px 0;border:1px solid #dbe3eb;border-radius:8px}img{max-width:100%;height:auto}h1,h2,h3{color:#204b72}a{color:#006aa0}nav{background:white;padding:15px}</style><h1>Publication report</h1><p>'+esc(lines[2])+'</p><p>Detected discrepancies are summarised by construct. NE indicates an unavailable estimate.</p><nav><a href="#main">Main outputs</a> · <a href="#variables">Variable-level results</a> · <a href="#supplement">Supplementary outputs</a> · <a href="index.csv">Export index</a> · <a href="variable_diagnostic_counts.csv">Variable-level counts</a></nav>'+''.join(cards)+'</html>',encoding='utf-8')
        live={x for r in self.catalog for x in r['files'].split('; ')}
        for folder in (self.tables,self.figures):
            for f in folder.iterdir():
                if f.is_file() and re.match(r'^\d{2}_',f.name) and str(f.relative_to(self.root)) not in live:
                    f.unlink()
        print(f'Publication report: {self.root.resolve()} ({len(self.catalog)} table/figure panels)')
        return self.root
    def build(self):
        self.metric_tables();self.marginal();self.distribution_profiles();self.pairwise();self.joint_profiles();self.conditional();self.higher();self.decisions();self.variable_results();return self.finish()


def capture_profiles(audit,s,label,numeric,categorical,partitions,edges,target,min_leaf=30):
    """Summarise empirical distributions using the complete evaluation samples."""
    out=[];joint=[]
    def distribution(a,b,var,scope,condition='',supported=True):
        if var in numeric:
            u=np.sort(np.asarray(a,float));v=np.sort(np.asarray(b,float))
            if not len(u):return
            quantiles=np.unique(np.quantile(u,np.linspace(0,1,501)))
            # Include left limits of discrete jumps and a uniform grid between them.
            # A shared grid remains independent of the synthetic source.
            grid=np.unique(np.r_[quantiles,np.nextafter(quantiles,-np.inf),np.linspace(u[0],u[-1],501)])
            real=np.searchsorted(u,grid,side='right')/len(u)
            syn=np.searchsorted(v,grid,side='right')/len(v) if supported and len(v) else np.full(len(grid),np.nan)
            out.extend(dict(source=label,scope=scope,variable=var,condition=condition,kind='ecdf',x=x,level='',real=p,synthetic=q) for x,p,q in zip(grid,real,syn))
        else:
            a=pd.Series(a).astype(str);b=pd.Series(b).astype(str)
            p=a.value_counts(normalize=True);q=b.value_counts(normalize=True)
            levels=sorted(set(p.index)|set(q.index))
            out.extend(dict(source=label,scope=scope,variable=var,condition=condition,kind='category',x='',level=l,real=p.get(l,0.),synthetic=q.get(l,0.) if supported else np.nan) for l in levels)
    for c in numeric+categorical:
        distribution(audit[c],s[c],c,'marginal')
        if (c,'tree') in partitions:
            fn,rules=partitions[c,'tree'];r=fn(audit);k=fn(s);counts=np.bincount(r,minlength=len(rules))
            leaf=int(np.argmax(counts)); ar=audit.loc[r==leaf,c];bs=s.loc[k==leaf,c]
            if len(ar)>=min_leaf:distribution(ar,bs,c,'conditional',f'Leaf {leaf}: {rules[leaf]} (real n={len(ar):,})',len(bs)>=min_leaf)
    # Preselected examples: one per applicable pair type, independent of observed discrepancies.
    pairs=[]
    if len(numeric)>=2:pairs.append(('age_years','sbp') if {'age_years','sbp'}<=set(numeric) else tuple(numeric[:2]))
    if len(categorical)>=2:
        pair=('smoking','cardio') if {'smoking','cardio'}<=set(categorical) else tuple(categorical[:2])
        pairs.append(pair)
    if numeric and categorical:pairs.append(('sbp','cardio') if 'sbp' in numeric and 'cardio' in categorical else (numeric[0],target if target in categorical else categorical[0]))
    def code(c):
        if c in numeric:
            e=np.asarray(edges[c],float);cuts=e[1:-1]
            names=[f'≤ {cuts[0]:.6g}']+[f'({a:.6g}, {b:.6g}]' for a,b in zip(cuts[:-1],cuts[1:])]+[f'> {cuts[-1]:.6g}'] if len(cuts) else ['All values']
            return np.searchsorted(cuts,audit[c],side='left'),np.searchsorted(cuts,s[c],side='left'),names
        levels=sorted(set(audit[c].astype(str))|set(s[c].astype(str)));ix=pd.Index(levels)
        return ix.get_indexer(audit[c].astype(str)),ix.get_indexer(s[c].astype(str)),levels
    for x,y in pairs:
        a,b,lx=code(x);u,v,ly=code(y);shape=(len(lx),len(ly))
        p=np.bincount(a*len(ly)+u,minlength=np.prod(shape)).reshape(shape)/len(a)
        q=np.bincount(b*len(ly)+v,minlength=np.prod(shape)).reshape(shape)/len(b)
        joint.extend(dict(source=label,x_variable=x,y_variable=y,x_level=xx,y_level=yy,real=p[i,j],synthetic=q[i,j]) for i,xx in enumerate(lx) for j,yy in enumerate(ly))
    return out,joint


# Generate the report from a completed experimental run.
def build_report(run,show=True,source_page=7,row_page=10):
    return Report(run,show,source_page,row_page).build()

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);a=parser.parse_args()
    build_report(a.run,show=False)
