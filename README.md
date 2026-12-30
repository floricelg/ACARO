# ACARO — Adaptive Cost-Aware Resource Optimization

Research code accompanying the manuscript by Floriana Gerea and Marian Pompiliu Cristescu (author approval pending). This is a pre-release review package, not an accepted publication.

## Reproduction (PowerShell)

Original reported environment: Python 3.14.5; dependency versions in `requirements.txt`. Availability of those exact versions on a fresh machine has not been independently checked.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe prepare_30days_v2.py --download
.\.venv\Scripts\python.exe acaro_v3.py
```

The preparation downloads 125 compressed fragments (substantial disk space and network traffic). Source: https://github.com/Azure/AzurePublicDataset/blob/master/AzurePublicDatasetV1.md. Raw traces and trained model are not redistributed. After training, replace `RUN_DIRECTORY` with the printed run path:

```powershell
.\.venv\Scripts\python.exe acaro_v3.py --final RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v3_analysis.py RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v4_experiments.py --max-runs 8
.\.venv\Scripts\python.exe acaro_v5_supplementary.py RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v6_extended_analysis.py RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v7_economic.py RUN_DIRECTORY
```

Run v5 before v7. v7 retrieves current retail prices; it does not automatically reuse the archived snapshot. Archived original outputs are under `results/`. See `docs/limitations.md`. The release uses English directory and file names. Generated datasets and run outputs are stored in `run_outputs/`. Historical result labels `QB_prag` (thresholded quantile boosting) and `Arbori_fara_corectie` (trees without correction) are retained for traceability. Some original source comments and diagnostic messages remain in Romanian.

## Release status

No DOI or license is assigned yet. Do not make public until both authors and any relevant rights holders approve the release and the redistribution terms for the archived results and price snapshot are checked. The full pipeline has not been independently rerun. Unit tests cover only small synthetic examples.
