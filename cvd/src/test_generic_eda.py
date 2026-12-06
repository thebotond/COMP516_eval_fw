"""Dataset-agnostic EDA integration test. Run from project root; no raw data modified."""
import sys
import traceback
import time
from pathlib import Path

import numpy as np
import pandas as pd
sys.path.insert(0,"src")
from generic_eda import *

CASES=[
    ("cvd","data/raw/cvd/cardio_train.csv","cardio",5000),
    ("stroke","data/raw/brain_stroke/healthcare-dataset-stroke-data.csv","stroke",5000),
    ("aml","data/raw/acute_myeloid_leukemia/aml_training_clinical.tsv",None,500),
    ("diabetes","data/raw/diabetes_1999_2008/diabetic_data.csv","readmitted",2500),
]
fixtures=Path("results/eda_test_runs/fixtures")
fixtures.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(42)
data=pd.DataFrame({
    "id":np.arange(100),
    "float":rng.normal(size=100),
    "categorical":["x","y"]*50,
    "timestamp":pd.date_range("2020-01-01",periods=100),
    "outcome":rng.choice([0,1],size=100),
    "constant":2,
    "missing":np.where(np.arange(100)%4==0,np.nan,rng.normal(size=100)),
    "text":["This is a longer piece of example text "+str(i) for i in range(100)],
})
for ext in (".xlsx",".parquet",".jsonl"):
    path=fixtures/("fixture"+ext)
    if ext==".xlsx":data.to_excel(path,index=False)
    elif ext==".parquet":data.to_parquet(path,index=False)
    else:data.to_json(path,orient="records",lines=True,date_format="iso")
    CASES.append(("fixture"+ext,str(path),"outcome",None))

for name,path,target,limit in CASES:
    start=time.monotonic()
    try:
        cfg=EDAConfig(path=path,target=target,max_load_rows=limit,
             plot_sample_rows=1200,association_sample_rows=1500,
             max_numeric_plots=5,max_categorical_plots=5,max_association_columns=9,
             report_root="results/eda_test_runs/reports",min_group_n=20)
        ctx=create_context(cfg)
        overview(ctx);missingness(ctx);numerical_summary(ctx);outlier_diagnostics(ctx)
        categorical_summary(ctx);date_and_text_summary(ctx);associations(ctx)
        conditional_relationships(ctx);subgroup_eda(ctx);target_analysis(ctx)
        interaction_eda(ctx);report=write_report(ctx)
        assert report is not None and report.exists()
        assert (report.parent/"metadata.json").exists()
        print("CASE_OK",name,"shape",ctx.data.shape,
              "types",pd.Series(ctx.column_types).value_counts().to_dict(),
              "plots",len(ctx.figures),"tables",len(ctx.tables),
              "seconds",round(time.monotonic()-start,2),flush=True)
    except Exception as e:
        print("CASE_FAILED",name,type(e).__name__,str(e),flush=True)
        traceback.print_exc()
        sys.exit(1)
print("ALL_DATASETS_PASSED",flush=True)
