"""Execute the exported notebook exactly as a Jupyter user would."""
import copy
import json
import re
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root=Path.cwd()
source=root/"notebooks/03_dataset_agnostic_eda.ipynb"
note=nbformat.read(source,as_version=4)
variants=[
    ("default_cvd",None,None,None),
    ("aml_tsv","~/Desktop/eval_fw_paper/data/raw/acute_myeloid_leukemia/aml_training_clinical.tsv",None,500),
    ("stroke_target","~/Desktop/eval_fw_paper/data/raw/brain_stroke/healthcare-dataset-stroke-data.csv","stroke",2000),
]
for label,path,target,max_load in variants:
    copy_nb=copy.deepcopy(note)
    config_cell=next(c for c in copy_nb.cells
                     if c.cell_type=="code" and c.source.lstrip().startswith("# ═══"))
    if path is not None:
        config_cell.source=re.sub(
            r'^DATASET_PATH = .*$',f'DATASET_PATH = r"{path}"',
            config_cell.source,flags=re.M
        )
    if target:
        config_cell.source=re.sub(
            r'^TARGET_COLUMN = .*$',f'TARGET_COLUMN = "{target}"',
            config_cell.source,flags=re.M
        )
    if max_load:
        config_cell.source=re.sub(
            r'^MAX_LOAD_ROWS = .*$',f'MAX_LOAD_ROWS = {max_load}',
            config_cell.source,flags=re.M
        )
    config_cell.source += '\nREPORT_ROOT = "~/Desktop/eval_fw_paper/results/eda_notebook_integration_tests"'
    nbformat.validate(copy_nb)
    start=time.monotonic()
    client=NotebookClient(
        copy_nb,timeout=120,kernel_name="eval-fw-paper",
        resources={"metadata":{"path":str((root/"notebooks").resolve())}},
        allow_errors=False,record_timing=False,
    )
    try:
        executed=client.execute()
        errors=[(i,o) for i,c in enumerate(executed.cells)
                if c.cell_type=="code"
                for o in c.outputs if o.output_type=="error"]
        assert not errors,errors
        last=next(c for c in reversed(executed.cells) if c.cell_type=="code")
        print("EXECUTE_OK",label,"seconds",round(time.monotonic()-start,2),
              "executed_code",sum(c.cell_type=="code" for c in executed.cells),
              "final_output",str(last.outputs[-1])[:300],flush=True)
    except Exception as e:
        print("EXECUTE_FAILED",label,repr(e),flush=True)
        raise
print("ALL_NOTEBOOK_EXECUTIONS_PASSED")
