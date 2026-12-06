"""Monte Carlo validation using the numerical kernels in the evaluation notebook.

Finite-support designs permit exact multinomial sampling of million-row tables.
All probability masses and transformations are archived. Real-data designs use
coarsened development distributions; independent draws define the simulation null.
"""
from pathlib import Path
import hashlib, itertools, json, time, os
import numpy as np
import pandas as pd
import nbformat
from scipy.special import expit, xlogy
from scipy.stats import norm
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
CORE_NB=Path(os.environ.get('EVAL_FW_CORE_NOTEBOOK',str(HERE/'archive'/'08_validation_protocol_20261206.ipynb')))
NUM=['x','z']; CAT=['g','h','y']; COLS=NUM+CAT
METRIC_TOL=1e-5 # finite-population estimates, including smoothed IPF
# Check probability masses and normalise the finite distribution.
def normalize(p):
    p=np.asarray(p,float)
    if np.min(p)<-1e-12 or not np.isfinite(p).all() or p.sum()<=0:raise ValueError('Invalid probability mass')
    p=np.maximum(p,0);return p/p.sum()
# Enumerate the full Cartesian support of the simulation mechanism.
def grid(xs,zs):
    d=pd.DataFrame(itertools.product(xs,zs,['0','1'],['0','1'],['0','1']),columns=COLS)
    return d
# Assign integer indices to joint category configurations.
def joint_codes(d,cols):
    return pd.factorize(pd.MultiIndex.from_frame(d[list(cols)]),sort=False)[0]
# Aggregate probability masses or frequencies by integer support code.
def marginal(p,code):
    return np.bincount(code,weights=p,minlength=int(code.max())+1)
# Preserve both block marginals while removing dependence between blocks.
def independent(p,d,left):
    right=[c for c in COLS if c not in left];a=joint_codes(d,left);b=joint_codes(d,right)
    return marginal(p,a)[a]*marginal(p,b)[b]
# Preserve predictor structure and remove the selected conditional outcome relationship.
def conditional_independence(p,d,removed):
    # Keep predictor joint distribution and the joint distribution of Y with retained predictors.
    pred=COLS[:-1]; retained=[c for c in pred if c!=removed]
    a=joint_codes(d,pred);b=joint_codes(d,retained+['y']);c=joint_codes(d,retained)
    den=marginal(p,c)[c]
    return marginal(p,a)[a]*np.divide(marginal(p,b)[b],den,out=np.zeros_like(p),where=den>0)
# Define the analytical or parity mechanism with known joint probabilities.
def analytic(parity=False):
    v=np.arange(-3,4,dtype=float);d=grid(v,v);x=d.x.to_numpy();z=d.z.to_numpy()
    g=2*d.g.astype(int).to_numpy()-1;h=2*d.h.astype(int).to_numpy()-1;y=d.y.astype(int).to_numpy()
    # Marginal normal-like grid and mixture of independent and diagonal coupling.
    q=normalize(np.exp(-v*v/3));a=q[(x+3).astype(int)];b=q[(z+3).astype(int)]
    joint=.45*a*b+.55*a*(x==z)
    risk=(.5+.3*g*h) if parity else expit(1.25*x+.65*g+.12*h+.20*g*h)
    p=normalize(joint*.25*np.where(y==1,risk,1-risk))
    return d,p,{'x':'Strong numerical predictor','z':'Correlated numerical variable','g':'Binary predictor','h':'Weak binary predictor','y':'Binary outcome','mechanism':'parity' if parity else 'analytical'}
# Coarsen the development distribution into a finite healthcare-derived mechanism.
def empirical(dataset,root):
    ver={'cvd':'cvd_v2_nodbp','diabetes':'diabetes_v1'}[dataset]
    path=Path(root)/dataset/'data'/'processed'/ver/'train.csv'
    spec={'cvd':('sbp','weight_kg','cholesterol','physical_activity','cardio'),
          'diabetes':('number_inpatient','number_diagnoses','change','diabetesMed','readmitted_30d')}[dataset]
    a=pd.read_csv(path,usecols=list(spec),dtype={k:str for k in spec[2:]})
    a=a[list(spec)].rename(columns=dict(zip(spec,COLS)))
    meta=dict(zip(COLS,spec));meta['source']=str(path);meta['source_n']=len(a)
    for c in NUM:
        v=pd.to_numeric(a[c],errors='raise').to_numpy(float)
        cuts=np.unique(np.quantile(v,[.2,.4,.6,.8]));cuts=cuts[(cuts>v.min())&(cuts<v.max())]
        # Right-closed intervals preserve a mass at the lowest discrete value.
        if len(cuts)<2 and len(np.unique(v))>3:cuts=np.unique(v)[:3]
        ids=np.searchsorted(cuts,v,side='left')
        reps={i:float(np.median(v[ids==i])) for i in np.unique(ids)}
        a[c]=pd.Series(ids).map(reps);meta[c+'_representatives']={str(k):v for k,v in reps.items()}
    for c in ['g','h']:
        counts=a[c].value_counts();major=str(counts.index[0])
        a[c]=np.where(a[c].astype(str)==major,'0','1')
        meta[c+'_coding']={'0':major,'1':'remaining levels'}
    a['y']=a.y.astype(str).str.replace(r'\.0$','',regex=True)
    if set(a.y)!= {'0','1'}:raise ValueError(f'Outcome coding: {a.y.unique()}')
    d=grid(sorted(a.x.unique()),sorted(a.z.unique()))
    ix=pd.MultiIndex.from_frame(d);ct=a.value_counts(COLS).reindex(ix,fill_value=0).to_numpy()
    meta['mechanism']='coarsened empirical distribution'
    return d,normalize(ct),meta

# Redistribute probability mass through a deterministic transformation.
def move(p,d,column,mask,new_values):
    new=d.copy();new.loc[mask,column]=new_values
    ix=pd.MultiIndex.from_frame(d).get_indexer(pd.MultiIndex.from_frame(new))
    if (ix<0).any():raise ValueError('Transformation outside defined grid')
    return normalize(np.bincount(ix,weights=p,minlength=len(p)))
# Construct the endpoint distribution for the specified distortion.
def endpoints(d,p,family):
    x=d.x.to_numpy();z=d.z.to_numpy();g=d.g.eq('1').to_numpy();h=d.h.eq('1').to_numpy();y=d.y.eq('1').to_numpy()
    v=np.sort(d.x.unique());up=v[np.minimum(np.searchsorted(v,x)+1,len(v)-1)]
    all_=np.ones(len(d),bool)
    if family=='location':return move(p,d,'x',all_,up)
    if family=='dispersion':
        # Mean-preserving spread of X conditional on each original value.
        t=(x-v[0])/(v[-1]-v[0])
        return normalize(move_mass(p*(1-t),d,'x',v[0])+move_mass(p*t,d,'x',v[-1]))
    if family=='tail':
        q=np.clip(x,v[1],v[-2]) if len(v)>2 else np.full(len(x),v[0])
        return move(p,d,'x',all_,q)
    if family=='category':return move(p,d,'g',g,'0')
    if family=='dependency':return normalize(independent(p,d,['x']))
    if family=='reversal':return move(p,d,'x',all_,v[len(v)-1-np.searchsorted(v,x)])
    if family=='nonlinear':
        # Reweight the X-Z joint to induce nonlinear dependence; other properties may change.
        zz=(z-z.mean())/(z.std()+1e-12);xx=(x-x.mean())/(x.std()+1e-12)
        return normalize(p*np.exp(np.clip(.45*(xx*xx-1)*zz,-5,5)))
    if family=='conditional_shift':return move(p,d,'x',g,up[g])
    if family=='outcome_redistribution':return normalize(independent(p,d,['y']))
    if family=='decision_x':return normalize(conditional_independence(p,d,'x'))
    if family=='decision_h':return normalize(conditional_independence(p,d,'h'))
    if family=='parity_attenuation':return normalize(independent(p,d,['y']))
    if family=='parity_reversal':return move(p,d,'y',all_,np.where(y,'0','1'))
    if family=='main_tilt':return normalize(p*np.exp(.9*(2*g.astype(int)-1)))
    if family=='pair_tilt':return normalize(p*np.exp(.9*(2*g.astype(int)-1)*(2*h.astype(int)-1)))
    raise ValueError(family)
# Transfer weighted mass to the chosen support value.
def move_mass(p,d,column,value):
    new=d.copy();new[column]=value
    ix=pd.MultiIndex.from_frame(d).get_indexer(pd.MultiIndex.from_frame(new))
    return np.bincount(ix,weights=p,minlength=len(p))
FAMILIES={
 'analytical':['location','dispersion','tail','category','dependency','reversal','nonlinear','conditional_shift','outcome_redistribution','decision_x','decision_h'],
 'parity':['parity_attenuation','parity_reversal','main_tilt','pair_tilt'],
 'cvd':['location','tail','category','dependency','conditional_shift','decision_x','decision_h'],
 'diabetes':['location','tail','category','dependency','conditional_shift','decision_x','decision_h']}
# Interpolate between baseline and endpoint probability distributions.
def altered(p,q,delta):return normalize((1-delta)*p+delta*q)
# Materialise frequencies for small numerical verification samples or audit policies.
def expand(d,w,rng=None):
    ix=np.repeat(np.arange(len(d)),np.asarray(w,int))
    if rng is not None:rng.shuffle(ix)
    return d.iloc[ix].reset_index(drop=True)
# Load and fingerprint the frozen numerical implementation used in the simulation.
def read_core():
    nb=nbformat.read(CORE_NB,as_version=4)
    indices=[2,5,6,7,8,9,10,11,12,13,14]
    codes={i:nb.cells[i].source for i in indices}
    fingerprint=hashlib.sha256('\n'.join(codes.values()).encode()).hexdigest()
    required={7:'class DirectProfile',9:'def summarize',11:'def difference',13:'class DecisionDesign',14:'def decision_values'}
    assert all(x in codes[i] for i,x in required.items()),'Evaluation notebook code layout changed; inspect adapter'
    return codes,fingerprint

class Engine:
    """Shared numerical kernels and fixed development-derived representations."""
    def __init__(self,d,p,settings,seed):
        self.d=d;self.p=p;self.s=settings;self.rng=np.random.default_rng(seed)
        self.dev_w=self.rng.multinomial(settings['n_dev'],p)
        self.cal_w=self.rng.multinomial(settings['n_real'],p)
        self.dev=expand(d,self.dev_w,self.rng);self.cal=expand(d,self.cal_w,self.rng)
        # An independent initial audit fixes the required audit size; evaluated trials use fresh draws.
        self.audit=expand(d,self.rng.multinomial(settings['n_real'],p),self.rng)
        codes,self.fingerprint=read_core();e={}
        exec(compile(codes[2],'08_configuration','exec'),e)
        e.update(dev=self.dev,real_train=self.dev,cal_audit=self.cal,audit=self.audit,
                 NUM=NUM,CAT=CAT,COLS=COLS,TARGET='y',DEMO=False,DATASET='custom',
                 POSITIVE_CLASS='1',SEED=seed,B=settings['B'],B_SCALE=settings['pilot'],
                 ALPHA=settings['alpha'],RUN_EXTENDED_HIGHER=True,RUN_AD=False,
                 RUN_EXTENDED_PAIRWISE=False,MAX_TRIPLETS_OVERRIDE=None,PAIRS=None,
                 CONFIRMATORY_TRIPLETS_OVERRIDE=[('g','h','y')],CUSTOM_TRIPLETS_OVERRIDE=[],
                 NATIVE_THREADS=settings['threads'],DECISION_EXCLUDE=[],SAVE_REFERENCE=False,
                 C_FP=settings.get('cost_fp',1.),C_FN=settings.get('cost_fn',5.),
                 THRESHOLDS=settings.get('thresholds',[.1,.2,.3,.5]),BUDGETS=settings.get('budgets',[.1,.2]),
                 RUN_DECISION=True,N_BINS=10,RUN_OCCUPANCY=False)
        with threadpool_limits(limits=settings['threads']):
            for i in [5,6,7,8,9,10,11,12,13,14]:exec(compile(codes[i],f'08_cell_{i}','exec'),e)
        self.e=e;self.profile=e['DirectProfile'](d,e['codebook'](d),cache_pairs=True)
        self.leaves={}
        for key,(fn,rules) in e['PARTITIONS'].items():self.leaves[key]=(fn(d),rules)
        self.higher=e['PROFILE'];self.hcodes=e['encode'](d,self.higher['specs'])
        self.hidx={t:e['indices'](self.hcodes,t,inf['shape']) for t,inf in self.higher['info'].items()}
        self.design=e['DecisionDesign'](d,d,COLS[:-1],'y')
        self.xy=self.d[NUM].drop_duplicates().reset_index(drop=True)
        self.xy_code=pd.MultiIndex.from_frame(self.xy).get_indexer(pd.MultiIndex.from_frame(self.d[NUM]))
    def statistics(self,a,b,truth=False,n_s=None):
        e=self.e;P=self.profile;A=P.stats(a);Z=P.stats(b);out={};roles={}
        def add(con,u,m,v,role='core'):
            key=(con,u,m);out[key]=float(v);roles[key]=role
        for c in COLS:
            for m,v in e['weighted_marginal'](P,A,Z,c).items():add('Marginal',c,m,v,'support' if 'mass' in m else 'core')
            # Expanded marginal candidates evaluated on the same discretised support;
            # numeric bins follow the evaluation notebook's fixed development intervals.
            aa=marginal(a,P.codes[c]);bb=marginal(b,P.codes[c]);pa=aa/aa.sum();pb=bb/bb.sum()
            # Common fixed smoothing for KL and PSI, with explicit recorded definition.
            eps=1e-12;u=(pa+eps)/(pa+eps).sum();v=(pb+eps)/(pb+eps).sum()
            add('Marginal',c,'Hellinger',np.sqrt(.5*np.sum((np.sqrt(pa)-np.sqrt(pb))**2)),'optional')
            add('Marginal',c,'JSD marginal',stable_js(pa,pb),'optional')
            add('Marginal',c,'KL marginal',np.sum(u*np.log(u/v)),'optional')
            add('Marginal',c,'PSI marginal',np.sum((u-v)*np.log(u/v)),'optional')
            if c in NUM:
                aa=A[1][c];bb=Z[1][c]
                ad=ad_raw(aa,bb)
                if truth:ad=ad/(aa.sum()*bb.sum()/(aa.sum()+bb.sum()))
                add('Marginal',c,'AD midrank (raw)',ad,'optional')
        for (x,y,m),v in e['compare_pair_stats'](A,Z).items():add('Pairwise',f'{x} | {y}',m,v[0])
        for x,y in e['pairs']:add('Pairwise',f'{x} | {y}','Bivariate TVD',e['tv'](A[2][x,y],Z[2][x,y]),'optional')
        x,y=self.xy.x.to_numpy(),self.xy.z.to_numpy();wa=marginal(a,self.xy_code);wb=marginal(b,self.xy_code)
        for m,fn in [('Kendall tau-b',kendall_counts),('Distance correlation (full)',dcor_counts)]:
            add('Pairwise','x | z',m,abs(fn(x,y,wa)-fn(x,y,wb)),'optional')
        for (c,kind),(ids,rules) in self.leaves.items():
            k=len(rules);nr=np.bincount(ids,weights=a,minlength=k);ns=np.bincount(ids,weights=b,minlength=k)
            if truth:
                nr=nr/nr.sum()*self.s['n_real'];ns=ns/ns.sum()*n_s
            distances=np.full(k,np.nan)
            for j in range(k):
                ix=ids==j
                if min(nr[j],ns[j])<e['MIN_EVAL_LEAF']:
                    add('Conditional leaf',f'{c}|{kind}|{j}','leaf distance',np.nan,'localisation');continue
                if c in NUM:
                    v=self.d[c].to_numpy(float)[ix]
                    distances[j]=e['stats'].wasserstein_distance(v,v,u_weights=a[ix],v_weights=b[ix])/e['SCALES'][c]
                else:
                    ca=np.bincount(P.codes[c][ix],weights=a[ix],minlength=P.card[c])/a[ix].sum()
                    cb=np.bincount(P.codes[c][ix],weights=b[ix],minlength=P.card[c])/b[ix].sum()
                    distances[j]=e['tv'](ca,cb)
                add('Conditional leaf',f'{c}|{kind}|{j}','leaf distance',distances[j],'localisation')
            u=f'{c}|{kind}';v=e['summarize'](nr,ns,distances)
            for j,m in enumerate(e['METRICS']):add('Conditional',u,m,v[j],'core' if j<2 else 'support' if j==2 else 'optional')
        for t,inf in self.higher['info'].items():
            k=int(np.prod(inf['shape']));ids=self.hidx[t]
            ta=np.bincount(ids,weights=a,minlength=k).reshape(inf['shape'])
            tb=np.bincount(ids,weights=b,minlength=k).reshape(inf['shape'])
            if truth:
                ta=ta/ta.sum()*self.s['n_real'];tb=tb/tb.sum()*n_s
            args=(inf['mask'],self.higher['eps'],inf['common'])
            u=e['statistics'](ta,*args);v=e['statistics'](tb,*args)
            for m,x in e['difference'](u,v,t,self.higher['labels'],inf['cs']).items():
                role='core' if m in (e['CORE'],e['RISK'],'triplet_joint_tvd') else 'support' if m in ('lost_real_cell_mass','outside_support_mass_gap') else 'optional'
                add('Higher order',' | '.join(t),m,x[0],role)
        self.roles=roles
        return out
    # Fit two frequency-weighted learners on the same audit representation.
    def decision(self,train_a,train_b,audit,seed,design=None):
        e=self.e
        design=design or e['DecisionDesign'](self.d,audit,COLS[:-1],'y')
        pa=design.fit_predict(['0','1'],seed,train_a)[:,1]
        pb=design.fit_predict(['0','1'],seed,train_b)[:,1]
        return self.decision_scores(pa,pb,audit)
    # Apply the configured decision policies to fitted probability vectors.
    def decision_scores(self,pa,pb,audit):
        e=self.e
        out={}
        for sc in e['scenarios']:
            kind,t=sc
            vals,_,_=e['decision_values'](pa,pb,audit,sc)
            for m,v in vals.items():
                if m in ('Excess missed event rate','Excess false positive rate') or (m=='Net benefit deterioration' and kind=='threshold' and np.isclose(t,e['C_FP']/(e['C_FP']+e['C_FN']))):continue
                out['Decision',f'{kind}={t:.6g}',m]=float(v[0])
        return out
    # Generate independent pilot and reference estimates from empirical calibration frequencies.
    def reference(self,n):
        # Shared row-frequency draws retain cross-metric dependence. The conditional
        # leaf factorisation in 08 has the same marginal sampling law.
        p=self.cal_w/self.cal_w.sum();p_dev=self.dev_w/self.dev_w.sum()
        rng=self.rng;N=self.s['n_real'];D=self.s['n_dev']
        design=self.e['DecisionDesign'](self.d,self.cal,COLS[:-1],'y')
        rows=[]
        for i in range(self.s['pilot']+self.s['B']):
            a=rng.multinomial(N,p);b=rng.multinomial(n,p)
            r=self.statistics(a,b)
            r.update(self.decision(rng.multinomial(D,p_dev),rng.multinomial(n,p_dev),self.cal,i,design))
            rows.append(r)
        return pd.DataFrame(rows)
    # Compare weighted estimates with the expanded-row implementations.
    def verify(self,n=2400):
        rng=np.random.default_rng(731);a=rng.multinomial(1200,self.p);b=rng.multinomial(n,self.p)
        x=expand(self.d,a);y=expand(self.d,b);w=self.statistics(a,b);err=[]
        e=self.e
        for c in COLS:
            for m,v in e['marginal_values'](x,y,c).items():
                err.append(abs(v-w['Marginal',c,m]))
        for (x1,y1,m),v in e['expanded_pair_rep'](x,y).items():
            z=w['Pairwise',f'{x1} | {y1}',m]
            if np.isfinite(z) and np.isfinite(v[0]):err.append(abs(z-v[0]))
        for (c,kind),(ids,rules) in self.leaves.items():
            fn=e['PARTITIONS'][c,kind][0];r=fn(x);s=fn(y)
            nr=np.bincount(r,minlength=len(rules));ns=np.bincount(s,minlength=len(rules));ds=np.full(len(rules),np.nan)
            for l in range(len(rules)):
                if min(nr[l],ns[l])>=e['MIN_EVAL_LEAF']:ds[l]=e['leaf_distance'](x.loc[r==l,c].to_numpy(),y.loc[s==l,c].to_numpy(),c)
            vs=e['summarize'](nr,ns,ds)
            for i,m in enumerate(e['METRICS']):
                z=w['Conditional',f'{c}|{kind}',m]
                if np.isfinite(z) and np.isfinite(vs[i]):err.append(abs(z-vs[i]))
        # Compare triplet tables and original higher-order kernels on identical expanded rows.
        for t,inf in self.higher['info'].items():
            u=e['statistics'](e['table'](e['encode'](x,self.higher['specs']),t,inf['shape']),inf['mask'],self.higher['eps'],inf['common'])
            v=e['statistics'](e['table'](e['encode'](y,self.higher['specs']),t,inf['shape']),inf['mask'],self.higher['eps'],inf['common'])
            for m,z in e['difference'](u,v,t,self.higher['labels'],inf['cs']).items():
                q=w['Higher order',' | '.join(t),m]
                if np.isfinite(q) and np.isfinite(z[0]):err.append(abs(q-z[0]))
        for c in NUM:
            aa=self.profile.stats(a)[1][c];bb=self.profile.stats(b)[1][c]
            from scipy.stats._morestats import _anderson_ksamp_midrank
            pooled=np.sort(np.r_[x[c].to_numpy(),y[c].to_numpy()])
            raw=_anderson_ksamp_midrank([x[c].to_numpy(),y[c].to_numpy()],pooled,np.unique(pooled),2,np.array([len(x),len(y)]),len(pooled))
            err.append(abs(raw-ad_raw(aa,bb)))
        from scipy.stats import kendalltau
        for weights,ex in [(a,x),(b,y)]:
            cnt=marginal(weights,self.xy_code)
            v=kendall_counts(self.xy.x.to_numpy(),self.xy.z.to_numpy(),cnt)
            err.append(abs(v-kendalltau(ex.x,ex.z).statistic))
        ev=self.audit[:500];des=e['DecisionDesign'](self.d,ev,COLS[:-1],'y')
        pr=des.fit_predict(['0','1'],731,b);pe=e['expanded_logistic_prob'](y,ev,'y',COLS[:-1],['0','1'],731)
        de=float(np.max(np.abs(pr-pe)))
        # Full empirical distance correlation equals the expanded estimator when
        # the original subsample cap includes all observations.
        tiny=rng.multinomial(200,self.p);ex=expand(self.d,tiny);cnt=marginal(tiny,self.xy_code)
        orig=e['DCOR_CAP'];e['DCOR_CAP']=max(orig,200)
        err.append(abs(dcor_counts(self.xy.x.to_numpy(),self.xy.z.to_numpy(),cnt)-e['dcor'](ex.x,ex.z)))
        e['DCOR_CAP']=orig
        a0=np.ones((2,2,2));mask=np.ones_like(a0,dtype=bool)
        assert e['smooth_counts'](a0,mask,.01)[3][0]==0.
        assert max(err)<1e-7 and de<.005,(max(err),de)
        return dict(metric_checks=len(err),maximum_metric_error=max(err),maximum_probability_error=de)

# Calculate JSD with explicit treatment of zero probability mass.
def stable_js(p,q):
    m=(p+q)/2
    return max(0.,float(.5*(np.sum(xlogy(p,np.divide(p,m,out=np.ones_like(p),where=m>0)))+
                            np.sum(xlogy(q,np.divide(q,m,out=np.ones_like(q),where=m>0))))/np.log(2)))

def ad_raw(a,b):
    # Scholz-Stephens midrank statistic before sample-size-only standardisation.
    a,b=np.asarray(a,float),np.asarray(b,float);good=a+b>0;a,b=a[good],b[good]
    if len(a)<2:return np.nan
    n,m=a.sum(),b.sum();N=n+m;lj=a+b;Bj=np.cumsum(lj)-lj/2
    den=Bj*(N-Bj)-N*lj/4
    result=0.
    for w,k in [(a,n),(b,m)]:
        M=np.cumsum(w)-w/2
        result+=np.sum(lj/N*(N*M-Bj*k)**2/den)/k
    return result*(N-1)/N

def kendall_counts(x,y,w):
    # Tau-b using pair frequencies, with ties in each coordinate.
    sx=np.sign(x[:,None]-x);sy=np.sign(y[:,None]-y);p=w/w.sum()
    prod=np.outer(p,p);num=np.sum(prod*sx*sy)
    den=np.sqrt(np.sum(prod*(sx!=0))*np.sum(prod*(sy!=0)))
    return num/den if den>0 else np.nan

def dcor_counts(x,y,w):
    # Biased full-sample distance correlation, using grouped row frequencies.
    p=w/w.sum();A=np.abs(x[:,None]-x);B=np.abs(y[:,None]-y)
    def center(a):
        m=a@p
        return a-m[:,None]-m[None,:]+p@m
    A,B=center(A),center(B);ww=np.outer(p,p)
    den=np.sqrt(np.sum(ww*A*A)*np.sum(ww*B*B))
    return np.sqrt(max(0.,np.sum(ww*A*B)/den)) if den>0 else np.nan

# Calculate a Wilson interval for a binomial detection probability.
def wilson(k,n):
    if not n:return (np.nan,np.nan)
    z=norm.ppf(.975);p=k/n;d=1+z*z/n;mid=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,mid-h),min(1,mid+h)
# Estimate diagnostic reference limits subject to finite-estimate coverage.
def thresholds(ref,pilot,alpha):
    r=ref.iloc[pilot:];return {k:float(np.quantile(v.dropna(),1-alpha,method='higher')) for k,v in r.items() if v.notna().sum()>=.9*len(r)}
# Calibrate a maximum statistic with independent pilot scales.
def max_panel(ref,keys,pilot,alpha):
    r=ref.reindex(columns=keys);eligible=[k for k in r if r[k].iloc[:pilot].notna().mean()>=.9 and r[k].iloc[pilot:].notna().mean()>=.9]
    if not eligible:return {},np.nan
    scale={k:max(float(np.nanquantile(r[k].iloc[:pilot],1-alpha,method='higher')),1e-9) for k in eligible}
    mx=(r[eligible]/pd.Series(scale)).max(axis=1,skipna=True).iloc[pilot:]
    return scale,float(np.nanquantile(mx,1-alpha,method='higher'))
# Record overall and targeted detection at a matched panel limit.
def panel_exceed(values,scale,limit,affected):
    avail=[k for k in scale if np.isfinite(values.get(k,np.nan))]
    if not avail or not np.isfinite(limit):return np.nan,np.nan
    return float(any(values[k]>scale[k]*limit for k in avail)),float(any(values[k]>scale[k]*limit and k in affected for k in avail))

# Execute independent calibration blocks and archive trial-level estimates.
def run(settings,out,mechanisms=None):
    out=Path(out);settings=dict(settings)
    assert settings['B']>=20 and settings['pilot']>=20 and settings.get('match_reps',100)>=20
    assert 0<settings['alpha']<1 and all(0<x<=1 for x in settings['levels'])
    assert settings['n_real']>=500 and settings['n_dev']>=1000 and all(n>=100 for n in settings['sample_sizes'])
    assert settings['blocks']>=1 and settings['reps']>=1 and settings['null_reps']>=1
    out.mkdir(parents=True,exist_ok=False)
    codes,fp=read_core();settings['core_sha256']=fp
    settings['implementation_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    settings['optional_metric_scope']='Marginal Hellinger, JSD, KL, PSI, raw AD; pairwise TVD, Kendall and full distance correlation; conditional occupancy; higher-order residual, interaction information, weighted risk; PhiK and PPS excluded.'
    (out/'settings.json').write_text(json.dumps(settings,indent=2,default=str))
    records=[];loc=[];panels=[];decisions=[];truth_rows=[];checks=[];threshold_rows=[];start=time.perf_counter()
    names=mechanisms or settings['mechanisms']
    for di,name in enumerate(names):
        d,p,meta=analytic(name=='parity') if name in ('analytical','parity') else empirical(name,HERE.parent)
        d.assign(probability=p).to_csv(out/f'{name}_baseline.csv',index=False)
        (out/f'{name}_mechanism.json').write_text(json.dumps(meta,indent=2,default=str))
        families=list(FAMILIES[name])
        if settings.get('matched_predictors') and name!='parity':families+=['matched_decision_x','matched_decision_h']
        if settings.get('families'):families=[f for f in families if f in settings['families']]
        endpoints_={f:endpoints(d,p,f.removeprefix('matched_')) for f in families}
        match_tv=None
        if any(f.startswith('matched_') for f in families):
            e1=endpoints(d,p,'decision_x');e2=endpoints(d,p,'decision_h')
            match_tv=min(.5*np.abs(e1-p).sum(),.5*np.abs(e2-p).sum())
            for f in [x for x in families if x.startswith('matched_')]:
                end=endpoints_[f];tv=.5*np.abs(end-p).sum()
                endpoints_[f]=altered(p,end,match_tv/tv) if tv>0 else p.copy()
        meta['matched_predictor_max_tvd']=match_tv
        (out/f'{name}_mechanism.json').write_text(json.dumps(meta,indent=2,default=str))
        # For main/pair tilts interpolate the log-linear tilt, preserving the unsmoothed
        # three-way log-linear term along the path.
        def dist(f,delta):
            if f in ('main_tilt','pair_tilt'):
                g=2*d.g.astype(int).to_numpy()-1;h=2*d.h.astype(int).to_numpy()-1
                return normalize(p*np.exp(.9*delta*g*(h if f=='pair_tilt' else 1)))
            return altered(p,endpoints_[f],delta)
        pmfs={(f,float(delta)):dist(f,delta) for f in families for delta in settings.get('family_levels',{}).get(f,settings['levels'])}
        if match_tv is not None:
            for delta in settings.get('family_levels',{}).get('matched_decision_x',settings['levels']):
                if ('matched_decision_x',float(delta)) in pmfs and ('matched_decision_h',float(delta)) in pmfs:
                    assert np.isclose(.5*np.abs(pmfs['matched_decision_x',float(delta)]-p).sum(),.5*np.abs(pmfs['matched_decision_h',float(delta)]-p).sum(),atol=1e-12)
        pd.DataFrame([dict(family=f,severity=delta,cell=i,probability=q) for (f,delta),pp in pmfs.items() for i,q in enumerate(pp)]).to_csv(out/f'{name}_distortions.csv',index=False)
        for block in range(settings['blocks']):
            seed=int(settings['seed']+100000*['analytical','parity','cvd','diabetes'].index(name)+1000*block)
            print(f'{name}, calibration block {block+1}',flush=True)
            engine=Engine(d,p,settings,seed);check=engine.verify();checks.append(dict(mechanism=name,block=block,**check))
            for n in settings['sample_sizes']:
                tick=time.perf_counter();ref=engine.reference(n);lim=thresholds(ref,settings['pilot'],settings['alpha'])
                # Record the actual empirical limits and retain reference vectors for audit.
                ref.columns=pd.MultiIndex.from_tuples(ref.columns,names=['construct','unit','metric'])
                ref.to_csv(out/f'{name}_block{block}_n{n}_reference.csv')
                for k,v in lim.items():threshold_rows.append(dict(mechanism=name,block=block,n_synthetic=n,construct=k[0],unit=k[1],metric=k[2],threshold=v))
                roles=dict(engine.roles)
                core=[k for k in lim if roles.get(k)=='core'];extra=[k for k in lim if roles.get(k)=='optional']
                # Compare panels separately within each construct at matched family reference levels.
                panel_defs={}
                original_family={}
                for con in ['Marginal','Pairwise','Conditional','Higher order']:
                    kk=[k for k in core if k[0]==con];ee=[k for k in extra if k[0]==con]
                    for label,keys in [('reduced',kk),('expanded',kk+ee)]+[(f'without:{m}',[k for k in kk+ee if k[2]!=m]) for m in sorted(set(k[2] for k in kk+ee))]+[(f'add:{m}',kk+[k for k in ee if k[2]==m]) for m in sorted(set(k[2] for k in ee))]:
                        panel_defs[con,label]=max_panel(ref,keys,settings['pilot'],settings['alpha'])
                # Reproduce the evaluation notebook's original family statistic and scale floor.
                e=engine.e;href={}
                for t in e['TRIPLETS']:
                    u=' | '.join(t);href[t]={k[2]:ref[k].to_numpy() for k in ref if k[0]=='Higher order' and k[1]==u}
                for metric in (e['CORE'],'triplet_joint_tvd',e['RISK']):
                    rows_=[dict(unit=' | '.join(t),metric=metric,observed=0.) for t in e['TRIPLETS'] if metric in href[t]]
                    fcal=e['family_calibration'](rows_,href,e['TRIPLETS'],metric,'validation_family')
                    scale={('Higher order',r['unit'],metric):r['validation_family_scale'] for r in rows_ if 'validation_family_scale' in r}
                    original_family[metric]=(scale,fcal.get('threshold',np.nan))
                # Independent population-null samples tune panel maxima to a common nominal
                # false-alarm rate. Subsequent null trials assess realised rates.
                match_rng=np.random.default_rng(seed+int(n)+200_000_003)
                match_n=settings.get('match_reps',100)
                match_scores={key:[] for key in panel_defs}
                for j in range(match_n):
                    vv=engine.statistics(match_rng.multinomial(settings['n_real'],p),match_rng.multinomial(n,p))
                    for key,(scale,limit) in panel_defs.items():
                        z=[vv[k]/v for k,v in scale.items() if np.isfinite(vv.get(k,np.nan))]
                        match_scores[key].append(max(z) if z else np.nan)
                matched={k:float(np.nanquantile(v,1-settings['alpha'],method='higher')) if np.isfinite(v).mean()>=.9 else np.nan for k,v in match_scores.items()}
                pd.DataFrame({f'{c}::{label}':v for (c,label),v in match_scores.items()}).to_csv(out/f'{name}_block{block}_n{n}_panel_matching.csv',index=False)
                for (con,label),(scale,limit) in panel_defs.items():
                    threshold_rows.append(dict(mechanism=name,block=block,n_synthetic=n,construct=con,unit='panel',metric=label,threshold=limit,matched_threshold=matched[con,label],eligible_units=len(scale),scales=json.dumps({' | '.join(k):v for k,v in scale.items()})))
                # Original unadjusted unit alarms are retained separately from panel comparisons.
                experiments=[('null',0.,p)]+[(f,delta,pp) for (f,delta),pp in pmfs.items() if delta>0]
                rng=np.random.default_rng(seed+int(n)+413)
                for f,delta,pp in experiments:
                    # Population-scale diagnostic estimands on the fixed partitions and bins.
                    # Large effective weights remove finite-sample Cramér V bias correction.
                    # Expected count eligibility is assessed separately at the design sample sizes.
                    pop=engine.statistics(p*1e12,pp*1e12,truth=True,n_s=n)
                    affected={k for k,v in pop.items() if np.isfinite(v) and abs(v)>METRIC_TOL and roles.get(k) in ('core','optional','localisation')} if f!='null' else set()
                    for c in NUM:
                        k=('Marginal',c,'AD midrank (raw)')
                        if ('Marginal',c,'Wasserstein Distance') in affected:affected.add(k)
                    # Null has exactly zero population distortion. Support-dependent estimands
                    # with population-level insufficient mass are excluded from truth scoring.
                    for k,v in pop.items():
                        truth_rows.append(dict(mechanism=name,block=block,n_synthetic=n,family=f,severity=delta,construct=k[0],unit=k[1],metric=k[2],population_discrepancy=v,affected=k in affected))
                    tv=.5*np.abs(pp-p).sum()
                    structural={c:set() for c in ['Marginal','Pairwise','Conditional','Conditional leaf','Higher order']}
                    for size,con in [(1,'Marginal'),(2,'Pairwise'),(3,'Higher order')]:
                        for cs in itertools.combinations(COLS,size):
                            code=joint_codes(d,cs)
                            if .5*np.abs(marginal(p,code)-marginal(pp,code)).sum()>1e-10:
                                structural[con].add(frozenset(cs))
                    for (c,kind),(ids,rules) in engine.leaves.items():
                        for l in range(len(rules)):
                            ix=ids==l;u=p[ix].sum();v=pp[ix].sum()
                            if u>0 and v>0:
                                code=engine.profile.codes[c][ix];k=engine.profile.card[c] if c in CAT else len(engine.e['EDGES'][c])-1
                                # Numerical leaves use original support rather than the pairwise bins.
                                if c in NUM:code=engine.profile.nums[c][1][ix];k=len(engine.profile.nums[c][0])
                                aa=np.bincount(code,weights=p[ix]/u,minlength=k);bb=np.bincount(code,weights=pp[ix]/v,minlength=k)
                                if .5*np.abs(aa-bb).sum()>1e-10:
                                    structural['Conditional'].add(f'{c}|{kind}');structural['Conditional leaf'].add(f'{c}|{kind}|{l}')
                    def canonical_unit(con,u):
                        return frozenset(u.split(' | ')) if con in ('Marginal','Pairwise','Higher order') else u
                    # Exact changes in one- and two-variable probability masses are archived separately.
                    if block==0 and n==settings['sample_sizes'][0]:
                        rr=[]
                        for size in (1,2,3):
                            for cs in itertools.combinations(COLS,size):
                                code=joint_codes(d,cs);a_=marginal(p,code);b_=marginal(pp,code)
                                rr.append(dict(mechanism=name,family=f,severity=delta,unit=' | '.join(cs),order=size,population_tvd=.5*np.abs(a_-b_).sum()))
                        path=out/'distribution_truth.csv';pd.DataFrame(rr).to_csv(path,index=False,mode='a',header=not path.exists())
                    reps=settings['null_reps'] if f=='null' else settings['reps']
                    for rep in range(reps):
                        a=rng.multinomial(settings['n_real'],p);b=rng.multinomial(n,pp)
                        vals=engine.statistics(a,b)
                        da=rng.multinomial(settings['n_dev'],p)
                        # Pair baseline/distorted training samples on the same real audit.
                        # A separate undistorted comparison fit estimates the distortion-specific utility change.
                        db=rng.multinomial(n,pp);base=rng.multinomial(n,p)
                        ix=np.repeat(np.arange(len(d)),a);rng.shuffle(ix);au=d.iloc[ix].reset_index(drop=True)
                        pa=engine.design.fit_predict(['0','1'],rep,da)[:,1][ix]
                        pb=engine.design.fit_predict(['0','1'],rep,db)[:,1][ix]
                        dv=engine.decision_scores(pa,pb,au);vals.update(dv)
                        if f!='null':
                            p0=engine.design.fit_predict(['0','1'],rep,base)[:,1][ix]
                            du=engine.decision_scores(p0,pb,au)
                            for k,v in du.items():
                                decisions.append(dict(mechanism=name,block=block,n_synthetic=n,family=f,severity=delta,population_tvd=tv,replicate=rep,scenario=k[1],metric=k[2],change=v))
                        # Core metric-unit detection; keep undefined results and denominator explicitly.
                        for k,v in vals.items():
                            t=lim.get(k,np.nan);ok=np.isfinite(v) and np.isfinite(t)
                            records.append(dict(mechanism=name,block=block,n_synthetic=n,family=f,severity=delta,population_tvd=tv,replicate=rep,
                                construct=k[0],unit=k[1],metric=k[2],role=roles.get(k,'core'),observed=v,threshold=t,evaluable=ok,
                                exceedance=bool(v>t) if ok else None,affected=k in affected if k[0]!='Decision' else None))
                        for con in ['Marginal','Pairwise','Conditional','Higher order','Conditional leaf']:
                            valid={k for k,v in vals.items() if k[0]==con and roles.get(k) in ('core','localisation') and np.isfinite(v) and k in lim}
                            expected={k for k in affected if k[0]==con and roles.get(k) in ('core','localisation')}
                            detected={k for k in valid if vals[k]>lim[k]}
                            # Collapse metric duplicates to the unit level.
                            eu={k[1] for k in expected};du={k[1] for k in detected};vu={k[1] for k in valid}
                            ranked=sorted(valid,key=lambda k:vals[k]/max(lim[k],1e-9),reverse=True)
                            top=list(dict.fromkeys(k[1] for k in ranked))[:3]
                            loc.append(dict(mechanism=name,block=block,n_synthetic=n,family=f,severity=delta,replicate=rep,construct=con,
                                affected_units=len(eu),evaluable_affected=len(eu&vu),detected_units=len(du),true_detected=len(eu&du),
                                precision=len(eu&du)/len(du) if du else np.nan,recall=len(eu&du)/len(eu) if eu else np.nan,
                                top3_recall=len(eu&set(top))/len(eu) if eu else np.nan,
                                structural_affected_units=len(structural[con]),
                                structural_precision=len({canonical_unit(con,u) for u in du}&structural[con])/len(du) if du else np.nan,
                                structural_recall=len({canonical_unit(con,u) for u in du}&structural[con])/len(structural[con]) if structural[con] else np.nan,
                                structural_top3_recall=len({canonical_unit(con,u) for u in top}&structural[con])/len(structural[con]) if structural[con] else np.nan))
                        for metric,(scale,limit) in original_family.items():
                            any_,target=panel_exceed(vals,scale,limit,affected)
                            panels.append(dict(mechanism=name,block=block,n_synthetic=n,family=f,severity=delta,replicate=rep,construct='Higher order',panel='08 family: '+metric,any_exceedance=any_,affected_exceedance=target,matched_any_exceedance=np.nan,matched_affected_exceedance=np.nan))
                        for (con,label),(scale,limit) in panel_defs.items():
                            any_,target=panel_exceed(vals,scale,limit,affected)
                            ma,mt=panel_exceed(vals,scale,matched[con,label],affected)
                            panels.append(dict(mechanism=name,block=block,n_synthetic=n,family=f,severity=delta,replicate=rep,construct=con,panel=label,any_exceedance=any_,affected_exceedance=target,matched_any_exceedance=ma,matched_affected_exceedance=mt))
                # Checkpoint every completed mechanism/block/size.
                for filename,data in [('diagnostics',records),('localisation',loc),('panel_results',panels),('decision_distortions',decisions),('population_truth',truth_rows),('thresholds',threshold_rows),('verification',checks)]:
                    path=out/(filename+'.csv')
                    if data:pd.DataFrame(data).to_csv(path,index=False,mode='a',header=not path.exists())
                    data.clear()
                print(f'  n={n:,}: {len(experiments)} scenarios; {time.perf_counter()-tick:.1f} s',flush=True)
    (out/'completed.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,mechanisms=names,core_sha256=fp),indent=2))
    return out
