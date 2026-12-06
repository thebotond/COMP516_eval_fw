"""Development-only probe of the patched GANBLR++ implementation."""
import sys,time,json
sys.path.insert(0,"src")
import pandas as pd,numpy as np
from ganblrpp_stabilized import StabilizedGANBLRPP
from marginal_pairwise_comparison import marginals,pairwise
reference=pd.read_csv("data/processed/cvd_v1/train.csv")
schema=json.load(open("data/processed/cvd_v1/schema.json"))
num=schema["numerical_columns"]
cat=schema["categorical_columns"]
cols=num+cat
train=reference.sample(2600,random_state=14).copy()
start=time.monotonic()
model=StabilizedGANBLRPP(
    list(range(len(num))),seed=41,n_components=4,
    reg_covar=1e-5,
)
print("FITTING_PATCHED",len(train),flush=True)
model.fit(
    train[cols].to_numpy(dtype=float),
    train["cardio"].to_numpy(dtype=int),
    k=0,batch_size=256,epochs=2,warmup_epochs=8,verbose=0,
)
print("FITTING_DONE_SEC",time.monotonic()-start,flush=True)
x=model.sample_with_seed(3000,521)
y=model.sample_with_seed(3000,522)
print("SYNTH_SHAPE",x.shape,"DIFFERENT_SEED",
      not np.array_equal(x,y),flush=True)
s=pd.DataFrame(x,columns=cols+["cardio"])
print("MARGINALS",marginals(train[cols],s[cols],num,cat)[
    ["column","wasserstein_over_IQR","total_variation"]
].round(3).to_dict("records"),flush=True)
print("CATEGORY_COUNTS")
for c in cat:
    print(c,
          "REAL",train[c].value_counts(normalize=True).to_dict(),
          "SYN",s[c].value_counts(normalize=True).to_dict(),
          flush=True)
print("NUM_BOUNDS")
for c in num:print(c,s[c].min(),s[c].max(),flush=True)
print("DIAGNOSTICS",model.diagnostics(),flush=True)
