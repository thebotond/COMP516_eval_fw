"""Development-sample predictor ablation for the logistic decision model."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,roc_auc_score
from threadpoolctl import threadpool_limits

# Refit logistic regression after excluding each predictor and assess validation loss.
def predictor_ablation(train,validation,num,cat,target,positive='1',seed=2026,c_fp=1.,c_fn=5.,threads=4):
    if target is None or target not in cat or train[target].nunique()!=2 or validation[target].nunique()!=2:
        return pd.DataFrame()
    features=[x for x in num+cat if x!=target]
    if len(features)<2:return pd.DataFrame()
    y=train[target].astype(str).eq(str(positive)).astype(int)
    z=validation[target].astype(str).eq(str(positive)).astype(int).to_numpy()
    if y.nunique()!=2 or len(np.unique(z))!=2:return pd.DataFrame()
    # Return probabilities for the positive outcome class.
    def fit(fs):
        nf=[x for x in fs if x in num];cf=[x for x in fs if x in cat]
        prep=ColumnTransformer([('numeric',StandardScaler(),nf),('categorical',OneHotEncoder(handle_unknown='ignore'),cf)],sparse_threshold=1.0)
        model=make_pipeline(prep,LogisticRegression(max_iter=1000,random_state=seed))
        with threadpool_limits(limits=threads):
            model.fit(train[fs],y)
            p=model.predict_proba(validation[fs])[:,1]
        a=p>=c_fp/(c_fp+c_fn)
        loss=np.mean(c_fp*(a&(z==0))+c_fn*(~a&(z==1)))
        k=int(np.floor(.2*len(p)));act=np.zeros(len(p),bool);act[np.argsort(-p,kind='stable')[:k]]=True
        budget_loss=np.mean(c_fp*(act&(z==0))+c_fn*(~act&(z==1)))
        return log_loss(z,p,labels=[0,1]),roc_auc_score(z,p),loss,budget_loss
    baseline=np.array(fit(features));rows=[]
    for c in features:
        reduced=np.array(fit([x for x in features if x!=c]))
        rows.append(dict(variable=c,baseline_log_loss=baseline[0],excluded_log_loss=reduced[0],log_loss_increase=reduced[0]-baseline[0],
          baseline_auc=baseline[1],excluded_auc=reduced[1],auc_decrease=baseline[1]-reduced[1],
          threshold_loss_increase=reduced[2]-baseline[2],budget20_loss_increase=reduced[3]-baseline[3],
          training_n=len(train),validation_n=len(validation)))
    return pd.DataFrame(rows).sort_values('log_loss_increase',ascending=False)

# Load the fixed real development partitions for the ablation experiment.
def project_ablation(root,dataset,num,cat,target,positive='1',seed=2026,c_fp=1.,c_fn=5.,exclude=(),threads=4):
    version={'cvd':'cvd_v2_nodbp','diabetes':'diabetes_v1'}[dataset]
    path=Path(root)/dataset/'data'/'processed'/version
    num=[x for x in num if x not in exclude];cat=[x for x in cat if x not in exclude or x==target]
    def load(name):
        d=pd.read_csv(path/name,dtype={c:str for c in cat});return d[num+cat]
    return predictor_ablation(load('train.csv'),load('tune.csv'),num,cat,target,positive,seed,c_fp,c_fn,threads)

if __name__=='__main__':
    import json
    root=Path(__file__).resolve().parent.parent
    for dataset,version in [('cvd','cvd_v2_nodbp'),('diabetes','diabetes_v1')]:
        schema=json.loads((root/dataset/'data'/'processed'/version/'schema.json').read_text())
        target=schema['target'];num=schema['numerical_columns'];cat=list(dict.fromkeys(schema['categorical_columns']+[target]))
        d=project_ablation(root,dataset,num,cat,target)
        d.to_csv(Path(__file__).parent/f'{dataset}_predictor_relevance.csv',index=False)
        print(dataset,d.head(12).to_string(index=False),flush=True)
