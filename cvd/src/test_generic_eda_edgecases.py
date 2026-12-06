"""Stress important schema extremes and multiple formats; don't modify input datasets."""
from pathlib import Path
import csv,sys
import numpy as np,pandas as pd
sys.path.insert(0,"src")
from generic_eda import *
out=Path("results/eda_test_runs/edge_inputs")
out.mkdir(parents=True,exist_ok=True)
gen=np.random.default_rng(77)
n=100
frames={
 "numeric_only":pd.DataFrame({"a":gen.normal(size=n),"b":gen.exponential(size=n),
                              "c":np.arange(n)/10}),
 "categorical_only":pd.DataFrame({"flag":gen.choice(["yes","no"],n),
                                   "category":gen.choice(["a","b","c"],n),
                                   "empty":[None]*n}),
 "one_column":pd.DataFrame({"value":gen.normal(size=n)}),
 "constant":pd.DataFrame({"only":[3]*n,"empty":[None]*n}),
 "nested_json":pd.DataFrame({
     "value":gen.normal(size=n),
     "json":[{"a":int(v%3),"b":[1,2]} for v in range(n)],
     "group":gen.choice(["a","b","c"],n),
 }),
 "infinite":pd.DataFrame({
    "x":np.r_[gen.normal(size=n-2),np.inf,-np.inf],
    "y":gen.normal(size=n),"group":gen.choice(["a","b"],n),
 }),
}
for name,df in frames.items():
    path=out/f"{name}.jsonl" if name=="nested_json" else out/f"{name}.csv"
    if name=="nested_json":df.to_json(path,orient="records",lines=True)
    else: df.to_csv(path,index=False)
    cfg=EDAConfig(str(path),report_root="results/eda_test_runs/edge_reports",
       plot_sample_rows=500,association_sample_rows=500,max_numeric_plots=8,
       max_categorical_plots=8,max_association_columns=12,min_group_n=10)
    ctx=create_context(cfg)
    overview(ctx); missingness(ctx);numerical_summary(ctx)
    outlier_diagnostics(ctx);categorical_summary(ctx)
    date_and_text_summary(ctx);associations(ctx)
    conditional_relationships(ctx);subgroup_eda(ctx)
    target_analysis(ctx);interaction_eda(ctx);write_report(ctx)
    print("EDGE_OK",name,ctx.data.shape,len(ctx.figures),flush=True)
# format adapters using one conventional source
sample=frames["numeric_only"]
sample.to_feather(out/"sample.feather")
sample.to_csv(out/"sample.csv.gz",index=False,compression="gzip")
sample.to_csv(out/"sample.tsv",sep="\t",index=False)
for file in ("sample.feather","sample.csv.gz","sample.tsv"):
    _,df,_=read_tabular(EDAConfig(str(out/file)))
    assert df.shape==(n,3)
    print("FORMAT_OK",file)
print("ALL_EDA_EDGE_CASES_PASSED",flush=True)
