from pathlib import Path
import json
import remediation_campaign as r
for ds in r.DS:
    _,out,_,_=r.paths(ds)
    p=r.read(out/'plan.json')
    print('\n',ds.upper(),out)
    for s in sorted(out.glob('state_*.json')):
        v=r.read(s); print(s.stem,v)
    for m,n in p['hpo_trial_budgets'].items():
        folders=list((out/m/'tuning/trials').glob('trial_*'))
        done=sum((x/'fidelity_metrics.json').exists() for x in folders)
        final=sum(1 for x in (out/m).glob('*/final_manifest.json'))
        print(f'{m:24} HPO completed {done:2}/{n:2} | attempted {len(folders):2} | finals {final}')
