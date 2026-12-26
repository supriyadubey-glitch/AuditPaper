# Auditing shortcut learning in chest X-ray models for COVID-19 and tuberculosis

Code for the audit protocol in the paper *Auditing shortcut learning in chest X-ray models for COVID-19 and tuberculosis: matched cohorts, controlled confounds and external validation* (manuscript under review; citation to be added).

**This repository contains no images and no credentials.** All images come from third-party datasets that you must obtain yourself under each dataset's own terms.

## Data you need to obtain
| Dataset | Used for | Where |
|---|---|---|
| TBX11K | TB training source | TBX11K project page (follow its licence) |
| Montgomery and Shenzhen (NLM) | TB external sets | National Library of Medicine (NIH) Open-i/ research page (follow the ReadMe terms) |
| MIDRC | COVID-19 images, matched cohort | MIDRC Data Commons (requires your own account and data use agreement) |

MIDRC image identifiers are not included. Rebuild that part with your own MIDRC login (the notebook uses `gen3` with a `credentials.json` you download from your MIDRC profile; **never commit that file**, `.gitignore` already blocks it).

## Layout
- `notebooks/full_analysis_cleaned.ipynb`: the full analysis in the order it was run, outputs removed. Written for Google Colab with Google Drive mounted at `MyDrive/cxr/`.
- `lib/lib_taskb.py`: shared library (training, evaluation, probes, recalibration).
- `manifests/manifest_tbx11k_nlm.csv`: image identifiers, labels, source groups and splits for TBX11K and NLM (made with `tools/make_public_manifest.py`).
- `results/`: small CSV result tables behind the paper's tables and figures.
- `tools/`: helper scripts.

## Reproducing
1. Open the notebook in Colab (GPU runtime; the paper used an L4).
2. Put the datasets under `MyDrive/cxr/` as the notebook's setup cells expect, and the manifest in `manifests/`.
3. Run the cells in order. Seeds are set in the notebook.

## Notes
- Numbers in the paper come from the saved CSV results; Task A SDs are population SDs and Task B SDs are sample SDs (see the paper's Methods).
- Not every cell is needed to reproduce the paper. Cells that produced superseded results are kept for transparency.

## Licence
Code: MIT (see `LICENSE`). The licence does not cover any dataset.
