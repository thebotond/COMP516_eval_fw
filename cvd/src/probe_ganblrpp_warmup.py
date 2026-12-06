"""Test whether longer official-style GANBLR warmup fixes marginals."""
import argparse,sys,time,json
import numpy as np,pandas as pd
sys.path.insert(0,"src")
from ganblrpp_stabilized import StabilizedGANBLRPP
from marginal_pairwise_comparison import marginals,pairwise
p=argparse.ArgumentParser()
p.add_argument("--warmup",type=int,default=60)
p.add_argument("--epochs",type=int,default=0)
p.add_argument("--k",type=int,default=0)
args=p.parse_args()
d=pd.read_csv("data/processed/cvd_v1/train.csv").sample(2600,random_state=14)
schema=json.load(open("data/processed/cvd_v1/schema.json"))
num=schema["numerical_columns"];cat=schema["categorical_columns"];cols=num+cat
t=time.monotonic()
model=StabilizedGANBLRPP(list(range(len(num))),seed=41,n_components=4,reg_covar=1e-5)
model.fit(d[cols].to_numpy(float),d["cardio"].to_numpy(int),
    k=args.k,batch_size=256,epochs=args.epochs,warmup_epochs=args.warmup)
print("FIT_SECONDS",time.monotonic()-t,flush=True)
s=pd.DataFrame(model.sample_with_seed(6000,41),columns=cols+["cardio"])
m=marginals(d[cols],s[cols],num,cat)
print("CAT_TV",m["total_variation"].mean(),
      "NUM_W1",m["wasserstein_over_IQR"].mean(),flush=True)
for c in cat:
 print(c,"REAL",d[c].value_counts(normalize=True).round(3).to_dict(),
       "SYN",s[c].value_counts(normalize=True).round(3).to_dict(),flush=True)
