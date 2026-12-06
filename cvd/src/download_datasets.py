#!/usr/bin/env python3
"""Download documented source datasets, preserving raw data and provenance."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import requests
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)
SOURCES = [
    dict(id="diabetes_1999_2008", title="Diabetes 130-US Hospitals for Years 1999-2008",
         url="https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip",
         publication="https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008",
         name="diabetes_1999_2008.zip", unpack=True, provenance="Official UCI download"),
    dict(id="brain_stroke", title="Stroke Prediction Dataset (Kaggle/fedesoriano)",
         url="https://raw.githubusercontent.com/georgemelrose/Patient-Level-Stroke-Prediction-Models/main/healthcare-dataset-stroke-data.csv",
         publication="https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset",
         name="healthcare-dataset-stroke-data.csv", provenance="Public GitHub mirror of Kaggle-listed dataset; redistribution terms must be reviewed"),
    dict(id="cvd", title="Cardiovascular Disease Dataset (Kaggle/sulianova)",
         url="https://raw.githubusercontent.com/study-avishek/Cardio_vascular_disease/master/cardio_train.csv",
         publication="https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset",
         name="cardio_train.csv", provenance="Public GitHub mirror of Kaggle-listed dataset; redistribution terms must be reviewed"),
    dict(id="acute_myeloid_leukemia", title="Tazi et al. 2022 Acute Myeloid Leukemia, research clinical table",
         url="https://raw.githubusercontent.com/papaemmelab/Tazi_NatureC_AML/main/data/df_TRAINING_personalization_updated.tsv",
         publication="https://doi.org/10.1038/s41467-022-32103-8",
         name="aml_training_clinical.tsv", provenance="Author research repository; treatment/survival outcomes require explicit validation"),
    dict(id="acute_myeloid_leukemia_validation", title="Tazi et al. 2022 AML validation cohort table",
         url="https://raw.githubusercontent.com/papaemmelab/Tazi_NatureC_AML/main/data/paper_full_data_validation.tsv",
         publication="https://doi.org/10.1038/s41467-022-32103-8",
         name="aml_validation_clinical.tsv", provenance="Author research repository; independent test eligibility requires study review"),
]
records = []
session = requests.Session()
for src in SOURCES:
    destdir = OUT / ("acute_myeloid_leukemia" if src["id"].startswith("acute_") else src["id"])
    destdir.mkdir(parents=True, exist_ok=True)
    dest = destdir / src["name"]
    try:
        if not dest.is_file() or dest.stat().st_size == 0:
            response = session.get(src["url"], timeout=90, stream=True)
            response.raise_for_status()
            tmp = dest.with_name(dest.name + ".part")
            with tmp.open("wb") as fh:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        fh.write(chunk)
            tmp.replace(dest)
        fileinfos = []
        paths = [dest]
        if src.get("unpack"):
            with zipfile.ZipFile(dest) as archive:
                for member in archive.infolist():
                    if member.is_dir() or not member.filename.lower().endswith((".csv", ".txt", ".md")):
                        continue
                    target = destdir / Path(member.filename).name
                    if not target.exists():
                        target.write_bytes(archive.read(member))
                    paths.append(target)
        for path in paths:
            info = {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            if path.suffix.lower() in (".csv", ".tsv"):
                with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
                    if path.suffix.lower() == ".tsv":
                        # The Tazi AML repository uses R write.table-style quoted,
                        # whitespace-separated files, despite the .tsv extension.
                        import shlex
                        header = shlex.split(next(f, ""))
                        count = sum(1 for _ in f)
                    else:
                        sep = ";" if path.name == "cardio_train.csv" else ","
                        reader = csv.reader(f, delimiter=sep)
                        header = next(reader, [])
                        count = sum(1 for _ in reader)
                info["rows"] = count
                info["columns"] = len(header)
                info["header"] = header
            fileinfos.append(info)
        records.append({**src, "status": "downloaded", "files": fileinfos})
        print(src["id"], "OK", [(f["path"], f.get("rows")) for f in fileinfos], flush=True)
    except Exception as error:
        records.append({**src, "status": "error", "error": repr(error)})
        print(src["id"], "ERROR", repr(error), flush=True)
with (ROOT / "data" / "dataset_manifest.json").open("w") as f:
    json.dump(records, f, indent=2)
print("WROTE", ROOT / "data" / "dataset_manifest.json")
