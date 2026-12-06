"""Locked independent follow-up protocol; execute one mechanism in each worker."""
from pathlib import Path
import argparse
from framework_validation import run
from threadpoolctl import threadpool_limits

# Calibration and candidate criteria fixed before observing follow-up results.
SETTINGS=dict(profile='independent_confirmatory',seed=20271206,n_dev=54719,n_real=6839,
              sample_sizes=[1000000],B=1000,pilot=200,alpha=.05,blocks=3,reps=40,
              null_reps=100,match_reps=500,threads=1,
              mechanisms=['analytical','parity','cvd','diabetes'],levels=[.1,.25,.5,1.],
              matched_predictors=True,cost_fp=1.,cost_fn=5.,
              family_levels={
                  'location':[.005,.01,.025,.05,.1,.25,.5,1.],
                  'tail':[.025,.05,.1,.25,.5,1.],
                  'dependency':[.005,.01,.025,.05,.1,.25,.5,1.],
                  'parity_attenuation':[.005,.01,.025,.05,.1,.25,.5,1.],
                  'parity_reversal':[.005,.01,.025,.05,.1,.25,.5,1.],
                  'main_tilt':[.25,1.], 'pair_tilt':[.25,1.],
                  'dispersion':[.25,1.], 'reversal':[.25,1.], 'nonlinear':[.1,.25,1.],
                  'category':[.05,.25,1.], 'conditional_shift':[.025,.05,.1,.25,.5,1.],
                  'outcome_redistribution':[.25,1.],
                  'decision_x':[.25,1.], 'decision_h':[.25,1.],
                  'matched_decision_x':[.1,.25,.5,.75,1.],
                  'matched_decision_h':[.1,.25,.5,.75,1.]})
# All pilot families are retained; the fine grids concentrate on the boundaries
# identified in the initial pilot. Three independent blocks and 40 repeats provide
# a bounded confirmatory experiment, with wider replication uncertainty reported.
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mechanism',choices=SETTINGS['mechanisms']);ap.add_argument('out',type=Path);a=ap.parse_args()
    with threadpool_limits(limits=1):run(SETTINGS,a.out,mechanisms=[a.mechanism])
