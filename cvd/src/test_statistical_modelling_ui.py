"""Exercise the statistical Jupyter controls as if clicked in a notebook.

Testing actual preview full-development training and CSV generation.
Does not open the final real TEST dataset.
"""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0,"src")
from statistical_notebook_ui import StatisticalPanel,ROOT

def until_complete(panel, limit=90):
    seen=[]
    start=time.monotonic()
    while panel.proc is not None and time.monotonic()-start<limit:
        seen.append(float(panel.progress.value))
        time.sleep(.20)
    if panel.proc is not None:
        panel._stop(None)
        raise TimeoutError(f"Timed out, state={panel.stage.value}")
    print("FINISHED_STAGE",panel.stage.value,"progress",panel.progress.value,
          "observations",len(seen),
          "unique_percentages",len(set(seen)),
          "eta",panel.eta.value,flush=True)
    assert panel.progress.value==100 and "completed" in panel.stage.value.lower() or "exported" in panel.stage.value.lower(),panel.stage.value

chow=StatisticalPanel("chow_liu")
chow.mode.value="preview"
chow.ntrials.value=1
chow.count.value=131
chow.batch.value=41
chow._start_training(None)
until_complete(chow,limit=100)
assert chow.models.value and "preview_" in Path(chow.models.value).name
newrun=Path(chow.models.value)
assert (newrun/"final_manifest.json").is_file()
print("TRAINING_BUTTON_PASS",newrun,flush=True)
chow._start_sampling(None)
until_complete(chow,limit=45)
generated=chow.sample_status.value
assert "Saved:" in generated,generated
print("GENERATION_BUTTON_PASS",generated,flush=True)

mixture=StatisticalPanel("mixed_gmm")
mixture.mode.value="preview"
mixture.ntrials.value=1
mixture._start_training(None)
until_complete(mixture,limit=100)
run=Path(mixture.models.value)
assert (run/"final_manifest.json").is_file()
progress=run/"progress.jsonl"
events=[json.loads(x) for x in progress.read_text().splitlines() if x.strip()]
steps=[x for x in events if x.get("kind")=="model_step"]
assert steps and steps[-1]["total_steps"]==50,steps[-2:]
print("MIXED_EM_TELEMETRY_PASS",len(steps),"iterations streamed, saved convergence",flush=True)

bootstrap=StatisticalPanel("row_bootstrap")
assert bootstrap.train.disabled
bootstrap._start_training(None)
assert bootstrap.proc is None, "Privacy gate did not block training"
bootstrap.privacy_ack.value=True
assert not bootstrap.train.disabled
bootstrap.privacy_ack.value=False
assert bootstrap.train.disabled
print("BOOTSTRAP_PRIVACY_GUARD_PASS",flush=True)
print("ALL_STATISTICAL_PANEL_CONTROL_TESTS_PASSED",flush=True)
