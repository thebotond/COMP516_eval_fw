"""Fresh campaign baselines; no TEST access."""
import numpy as np
import pandas as pd
from pathlib import Path
import subprocess, os, json
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
def smote_sample(train,schema,params,n,seed):
    import sys
    sys.path.insert(0,str(HERE/'remediation_env/smote'))
    from imblearn.over_sampling import SMOTENC
    from sklearn.preprocessing import StandardScaler
    num=schema['numerical_columns']; cat=schema['categorical_columns']; target=schema['target']
    x=train[num+cat].copy()
    scaler=StandardScaler()
    x[num]=scaler.fit_transform(x[num])
    for c in cat: x[c]=x[c].astype(str).astype('category')
    y=train[target].astype(int)
    counts=y.value_counts().sort_index()
    expected=n*counts/counts.sum()
    alloc=np.floor(expected).astype(int)
    for c in (expected-alloc).sort_values(ascending=False).index[:n-int(alloc.sum())]: alloc[c]+=1
    strategy={int(c):int(counts[c]+alloc[c]) for c in counts.index if alloc[c]>0}
    k=int(params['k_neighbors'])
    if counts.min()<=k: raise ValueError('Insufficient class support for SMOTENC')
    sm=SMOTENC(categorical_features=cat,sampling_strategy=strategy,k_neighbors=k,random_state=seed)
    xx,yy=sm.fit_resample(x,y)
    assert xx.iloc[:len(x)].reset_index(drop=True).equals(x.reset_index(drop=True)), 'Unexpected SMOTENC ordering'
    assert np.array_equal(np.asarray(yy[:len(y)]),np.asarray(y))
    out=xx.iloc[len(x):].copy().reset_index(drop=True)
    out[num]=scaler.inverse_transform(out[num])
    for c in schema.get('integer_columns',[]): out[c]=out[c].round()
    for c in cat: out[c]=out[c].astype(str)
    out[target]=np.asarray(yy[len(y):])
    assert len(out)==n
    return out[schema['all_columns']].sample(frac=1,random_state=seed).reset_index(drop=True)

def synthpop_sample(train,schema,params,n,seed,folder):
    # Official R synthpop CART; sequential synthesis, first column empirical.
    # Each draw calls syn() from the same training split (no original rows appended).
    folder.mkdir(parents=True,exist_ok=True)
    inp=folder/'synthpop_input.csv'; out=folder/f'synthpop_{seed}.csv'
    train.to_csv(inp,index=False)
    cfg=folder/'synthpop_config.json'
    cfg.write_text(json.dumps({'categorical':schema['categorical_columns']+[schema['target']],
        'order':params['order'],'target':schema['target'],'minbucket':params['minbucket'],
        'proper':params['proper'],'n':n,'seed':seed}))
    env=os.environ.copy(); env['R_LIBS_USER']=os.pathsep.join([str(HERE/'remediation_env/Rlib'),str(Path.home()/'R/x86_64-pc-linux-gnu-library/4.3')])
    try:
        subprocess.run(['Rscript',str(HERE/'remediation_synthpop.R'),str(inp),str(cfg),str(out)],env=env,check=True)
        result=pd.read_csv(out,dtype={c:str for c in schema['categorical_columns']})
        assert len(result)==n
        return result[schema['all_columns']]
    finally:
        inp.unlink(missing_ok=True)
        out.unlink(missing_ok=True)

def patch_ganblrpp():
    """Correct occupied mixture ID mapping without modifying installed package."""
    import importlib
    from sklearn.mixture import BayesianGaussianMixture
    mod=importlib.import_module('ganblr.models.ganblrpp')
    cls=mod.DMMDiscritizer
    def fixed(self,x):
        self._DMMDiscritizer__dmms.clear()
        self._DMMDiscritizer__arr_mu.clear()
        self._DMMDiscritizer__arr_sigma.clear()
        modes=[]
        for i in range(x.shape[1]):
            cfg=dict(self._DMMDiscritizer__dmm_params)
            cfg['reg_covar']=max(cfg['reg_covar'],1e-6)
            dmm=BayesianGaussianMixture(**cfg)
            y=dmm.fit_predict(x[:,i:i+1])
            occupied,encoded=np.unique(y,return_inverse=True)
            mu=dmm.means_[occupied].ravel()
            sigma=np.sqrt(dmm.covariances_[occupied]).ravel()
            assert np.array_equal(occupied[encoded],y)
            self._DMMDiscritizer__dmms.append(dmm)
            self._DMMDiscritizer__arr_mu.append(mu)
            self._DMMDiscritizer__arr_sigma.append(sigma)
            modes.append(encoded)
        return modes
    cls._DMMDiscritizer__internal_fit=fixed

