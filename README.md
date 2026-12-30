# ACARO - Adaptive Cost-Aware Resource Optimization

Research software accompanying the manuscript by Floriana Gerea and Marian Pompiliu Cristescu.

ACARO investigates adaptive cloud resource allocation under asymmetric penalties, combining machine learning, causal residual correction and switching-aware decision-making.

## Repository structure

| Path | Description |
|---|---|
| scripts/ | Azure dataset processing utilities |
| results/ | Archived experimental results |
| figures/ | Publication-oriented PNG and SVG figures |
| tables/ | Experimental CSV tables and manifest |
| tests/ | Unit tests |
| docs/ | Methodological limitations |
| generate_primary_figures.py | Primary figure generation |
| generate_figures.py | Supplementary figure generation |
| generate_tables.py | Table generation |
| generate_all.py | Combined reproduction entry point |
| requirements.txt | Pinned Python dependencies |
| CITATION.cff | Software citation metadata |
| SHA256SUMS.txt | File integrity manifest |

## Quick reproduction

The archived experimental results allow figures and tables to be regenerated without downloading the original Azure traces or retraining the models.

Tested environment: Windows, Python 3.14.5.

```powershell
git clone https://github.com/floricelg/ACARO.git
cd ACARO
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe generate_all.py
```

Expected outputs:

- 31 PNG figures
- 31 SVG figures
- 57 CSV tables and one CSV manifest

## Reproducibility verification

A separate GitHub clone and a newly created Python virtual environment were used to verify the archived-result reproduction workflow.

All four unit tests passed, and pip reported no broken requirements.

Regenerated tracked CSV and PNG files showed no differences from the repository versions.

SVG export was subsequently configured to remove variable timestamps and use stable internal identifiers. All 21 SVG files produced identical SHA-256 hashes across two consecutive runs in the development environment.

These checks validate archived-result reproduction in the tested environment. They do not establish platform-independent byte-level reproducibility or independent end-to-end model retraining.

## Full experimental pipeline

The original experiments use the Microsoft Azure Public Dataset V1.

Dataset source:
https://github.com/Azure/AzurePublicDataset/blob/master/AzurePublicDatasetV1.md

Data preparation downloads 125 compressed fragments and requires substantial disk space and network traffic.

```powershell
.\.venv\Scripts\python.exe prepare_30days_v2.py --download
.\.venv\Scripts\python.exe acaro_v3.py
```

Replace RUN_DIRECTORY with the actual run directory printed by the training script.

```powershell
.\.venv\Scripts\python.exe acaro_v3.py --final RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v3_analysis.py RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v4_experiments.py --max-runs 8
.\.venv\Scripts\python.exe acaro_v5_supplementary.py RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v6_extended_analysis.py RUN_DIRECTORY
.\.venv\Scripts\python.exe acaro_v7_economic.py RUN_DIRECTORY
```

Run v5 before v7.

Generated datasets and run outputs are stored in run_outputs/.

Raw Azure traces and trained models are not redistributed.

The full experimental pipeline has not been independently rerun from this public repository.

## Economic evaluation

The repository includes hypothetical proportional-capacity cost scenarios and a separate evaluation based on Azure retail prices and discrete VM configurations.

These are simulated economic estimates, not measured production savings or actual Azure invoices.

The v7 script retrieves current retail prices. It does not automatically reuse the archived price snapshot. Consequently, rerunning the economic evaluation at a later date may produce different monetary estimates.

## Historical result labels

The following original labels are retained for traceability:

- QB_prag: thresholded quantile boosting.
- Arbori_fara_corectie: trees without adaptive correction.

Some original source comments and diagnostic messages remain in Romanian.

## Limitations

See docs/limitations.md.

Unit tests cover small synthetic examples. Archived-result reproduction does not replace independent validation of the complete experimental pipeline.

## Citation

Please use CITATION.cff or the GitHub "Cite this repository" option when referencing the software.

## Release status and licensing

This repository is a public pre-release research package.

The associated manuscript is not yet an accepted publication.

No software DOI or license has been assigned.

Final archival release and licensing remain subject to author approval, applicable rights-holder approval and verification of third-party redistribution terms.

