"""Data-independent integration tests for the evaluation and validation workflows.

Run from the repository root with the evaluation environment activated.
All generated files are placed in a temporary directory.
"""
from pathlib import Path
import os
import sys
import tempfile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval_fw"
sys.path.insert(0, str(EVAL))
os.environ["EVAL_FW_PROJECT_ROOT"] = str(ROOT)
os.environ.setdefault("MPLBACKEND", "Agg")


def main():
    from framework_validation import read_core

    with tempfile.TemporaryDirectory(prefix="eval-fw-smoke-") as tmp:
        output = Path(tmp)
        notebook = nbformat.read(EVAL / "08_unified_million_evaluation.ipynb", as_version=4)
        namespace = {}
        # Execute the actual notebook cells with a reduced reference budget.
        # Explicitly override output settings to protect research results.
        for i, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            source = cell.source
            if i == 2:
                source = source.replace("DEMO = False", "DEMO = True")
                source = source.replace("B = 200", "B = 20").replace("B_SCALE = 100", "B_SCALE = 20")
                source = source.replace("SHOW_PUBLICATION_PREVIEW = True", "SHOW_PUBLICATION_PREVIEW = False")
                source += f"\nOUTPUT_DIR = Path({str(output / 'evaluation')!r})\n"
            exec(compile(source, f"notebook_08_cell_{i}", "exec"), namespace)
        assert {"Hellinger", "partition_occupancy_tvd"} <= set(namespace["results"].metric)
        assert (namespace["publication_dir"] / "index.html").exists()

        # Execute the validation notebook in a separate namespace with data-independent
        # mechanisms. Keep the simulation output outside the project directory.
        validation = nbformat.read(EVAL / "09_framework_validation.ipynb", as_version=4)
        validation_namespace = {}
        for i, cell in enumerate(validation.cells):
            if cell.cell_type != "code":
                continue
            source = cell.source
            if i == 1:
                source = source.replace("PROFILE = 'confirmatory'", "PROFILE = 'smoke'")
                source = source.replace("MECHANISMS = ['analytical','parity','cvd','diabetes']",
                                        "MECHANISMS = ['analytical','parity']")
                source = source.replace("RUN_EXPERIMENT = False", "RUN_EXPERIMENT = True")
                source = source.replace("SHOW_PREVIEW = True", "SHOW_PREVIEW = False")
                source += f"\nVALIDATION_OUTPUT_DIR = Path({str(output / 'validation')!r})\n"
                source += "\nSETTINGS['families'] = ['location', 'dependency', 'parity_reversal']\n"
                source += "\nSETTINGS['threads'] = 2\n"
            exec(compile(source, f"notebook_09_cell_{i}", "exec"), validation_namespace)
        result = validation_namespace["REPORT_RUN_DIR"]
        assert (result / "completed.json").exists()
        assert (result / "report" / "index.html").exists()
        print("Frozen kernel:", read_core()[1])
        print("PASS: evaluation, simulation and reporting")


if __name__ == "__main__":
    main()
