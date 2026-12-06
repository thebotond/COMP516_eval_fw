#!/usr/bin/env python3
"""Scientific regression tests for the marginal and pairwise comparison engine.

No real TEST data accessed. Self-contained deterministic synthetic cases
plus a catalog count check for existing CVD research artifacts.
"""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from marginal_pairwise_comparison import (
    category_probs,marginals,pairwise,discover,
    infer_columns,load_reference,run_batch,Entry,
)


def test_identity_and_discrepancy():
    rng=np.random.default_rng(314159)
    n=2500
    x=rng.normal(size=n)
    y=x+.3*rng.normal(size=n)
    group=np.where(x>0,"A","B")
    binary=np.where(group=="A",1,0)
    real=pd.DataFrame({
        "x":x,"y":y,
        "group":group,
        "binary":binary,
    })
    m=marginals(real,real,["x","y"],["group","binary"])
    assert np.nanmax(abs(m["wasserstein_over_IQR"]))==0
    assert np.nanmax(abs(m["ks_statistic"]))==0
    assert np.nanmax(abs(m["total_variation"]))==0
    assert np.nanmax(abs(m["js_distance"]))==0
    p,real_heat,syn_heat=pairwise(
        real,real,["x","y"],["group","binary"],max_rows=3000
    )
    assert len(p)==6
    assert p.absolute_difference.max()==0
    assert p.pair_type.value_counts().to_dict()=={
        "numerical–categorical":4,
        "numerical–numerical":1,
        "categorical–categorical":1,
    }
    # Numeric code 1.0 is the same nominal level as integer code 1.
    a,b,c=category_probs(
        pd.Series([1,2,1]),pd.Series([1.0,2.0,1.0])
    )
    assert a==["1","2"]
    assert np.allclose(b,c)

    shuffled=real.copy()
    shuffled["y"]=rng.permutation(shuffled["y"].to_numpy())
    damaged,_,_=pairwise(real,shuffled,["x","y"],["group","binary"])
    rho=damaged[
        (damaged.variable_1=="x")&(damaged.variable_2=="y")
    ].iloc[0]
    assert rho.real_association>.9
    assert abs(rho.synthetic_association)<.1
    assert rho.absolute_difference>.8

    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        f=root/"synthetic_case.csv"
        shuffled.to_csv(f,index=False)
        e=Entry("custom","controlled_shuffling",f,"explicit")
        result=run_batch([e],real,["x","y"],["group","binary"],
                         output=root/"audit",max_pair_rows=2000,
                         save_plots=True)
        assert len(result)==1
        report=root/"audit"/"runs"/e.key
        assert (report/"marginals.csv").is_file()
        assert (report/"pairwise_absolute_difference.png").is_file()
        assert (report/"report.html").is_file()
        assert (root/"audit"/"index.html").is_file()
        assert (root/"audit"/"model_by_run_type_summary.csv").is_file()
    print("METRIC_AND_REPORT_TEST_PASS")


def test_catalog_and_no_test_usage():
    catalog=discover()
    assert len([x for x in catalog if x.origin=="research_campaign"])==22
    # Additional full research variants may be added later without
    # invalidating the frozen original 22-dataset campaign assertions.
    assert len(catalog)>=22
    assert not any(x.is_bootstrap or x.is_smoke for x in catalog)
    extended=discover(include_previews=True,include_ad_hoc=True)
    assert len(extended)>=57
    assert not any(x.is_bootstrap or x.is_smoke for x in extended)
    try:
        load_reference(["data/processed/cvd_v1/test.csv"])
    except ValueError:
        pass
    else:
        raise AssertionError("Real test partition was not sealed.")
    print("DISCOVERY_AND_TEST_GUARD_PASS",len(extended))


if __name__=="__main__":
    test_identity_and_discrepancy()
    test_catalog_and_no_test_usage()
    print("ALL_MARGINAL_PAIRWISE_TESTS_PASSED")
