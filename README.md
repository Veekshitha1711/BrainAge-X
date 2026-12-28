# BrainAge-X

**Explainable and uncertainty-aware brain-age gap estimation from structural MRI for early neurodegeneration screening.**
Project Work (23CSE703), Batch 55, Team NeuroAge. Guide: Dr. R. Nidhya.

BrainAge-X estimates biological brain age from a T1-weighted MRI scan. It then:

- corrects the estimate for regression-to-the-mean bias;
- computes the brain-age gap and compares it with healthy people of the same age (z-score / centile);
- reports a confidence range from Monte Carlo dropout and a deep ensemble;
- shows which regions look older, using 3D saliency maps and region-wise brain-age models;
- presents everything in a web dashboard with a 3D viewer and a downloadable PDF report.

> Research and decision-support prototype. The brain-age gap is a screening risk marker, **not a diagnosis**.

---

## Quick start (CPU demo, synthetic data, about 1.5 h end to end)

The real datasets need downloads or applications, so the repository includes a **synthetic T1 phantom generator**
([brainage/data/synthetic.py](brainage/data/synthetic.py)). It encodes the ageing effects from Sec. 2.2 of the project document:

- cortical thinning;
- global atrophy;
- ventricular enlargement;
- sulcal widening;
- hippocampal shrinkage, faster in MCI and Alzheimer's disease.

It also adds individual variability and scanner effects. With it, the whole pipeline runs on a laptop CPU.
Each phantom is rendered as a raw scan (skull, random head pose, strong bias field) and passes through the same preprocessing pipeline as uploaded scans. An early version that rendered training data directly in template space showed why this matters: a healthy 60-year-old was predicted at 58 when rendered directly but 77 after the pipeline.
**Numbers from the demo show that the software works. They are not scientific results.**

```bash
pip install -r requirements.txt
python scripts/make_synthetic_data.py --config configs/demo_cpu.yaml              # ~1,360 subjects + raw demo scans
python scripts/train.py --config configs/demo_cpu.yaml                            # 3-member SFCN ensemble
python scripts/train.py --config configs/demo_cpu.yaml --model resnet3d --members 1 --epochs 12
python scripts/fit_and_evaluate.py --config configs/demo_cpu.yaml                 # calibration + Sec. 9 evaluation
python scripts/analyze_scan.py data/synthetic/raw_demo/demo_03_age60_AD.nii.gz --age 60 --sex F
python -m uvicorn app.server:app --port 8000                                      # dashboard -> http://localhost:8000
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests                        # unit tests
```

## Real data (Colab / Kaggle GPU)

Download and preprocessing: [notebooks/colab_full_training.ipynb](notebooks/colab_full_training.ipynb). Training and evaluation run in Colab too, or on Kaggle with [notebooks/kaggle_training.ipynb](notebooks/kaggle_training.ipynb) when the Colab GPU quota runs out. Both use [configs/full_gpu.yaml](configs/full_gpu.yaml):

- 2 mm grid (80 × 96 × 80);
- full-width SFCN (32-64-128-256-256-64, ≈3 M parameters);
- 5-member ensemble;
- mixed precision;
- OASIS-1 held out.

```bash
python scripts/prepare_real_data.py --config configs/full_gpu.yaml atlas
python scripts/prepare_real_data.py --config configs/full_gpu.yaml ixi     --t1-dir IXI-T1 --demographics IXI.xls
python scripts/prepare_real_data.py --config configs/full_gpu.yaml openbhb --root openBHB
python scripts/prepare_real_data.py --config configs/full_gpu.yaml bids    --root camcan --name CamCAN
python scripts/prepare_real_data.py --config configs/full_gpu.yaml oasis1  --root OASIS1 --csv oasis_cross-sectional.csv
python scripts/train.py            --config configs/full_gpu.yaml
python scripts/fit_and_evaluate.py --config configs/full_gpu.yaml
BRAINAGE_CONFIG=configs/full_gpu.yaml python -m uvicorn app.server:app
```

## How the code maps to the project document

| Doc section | What | Where |
|---|---|---|
| 8.1 Preprocessing | DICOM→NIfTI (dcm2niix), skull stripping (SynthStrip / HD-BET, built-in fallback), N4 bias correction (ANTsPy, polynomial fallback), **affine-only** registration to MNI152 (ANTsPy 12-dof, NCC + Powell 9-dof fallback), z-score within brain mask, resampling to a fixed 2 mm / 4 mm grid, QC (brain volume, NCC, Dice) | [brainage/preprocessing/](brainage/preprocessing/) |
| 8.2 SFCN | 5 × [3³ conv, BN, max-pool, ReLU] + 1³ conv, global average pooling, dropout, one-year age bins; soft Gaussian labels + KL loss; shifts / flips / intensity augmentation; SGD/Adam | [brainage/models/sfcn.py](brainage/models/sfcn.py), [brainage/training/engine.py](brainage/training/engine.py) |
| 8.2 Baselines | 3D ResNet; gradient boosting (XGBoost if installed) on regional features | [brainage/models/resnet3d.py](brainage/models/resnet3d.py), [brainage/analysis/regional.py](brainage/analysis/regional.py) |
| 8.3 Bias correction | `predicted = α·age + β` fitted on healthy validation; `corrected = (predicted − β)/α` | [brainage/analysis/bias_correction.py](brainage/analysis/bias_correction.py) |
| 8.4 Normative comparison | heteroscedastic normal model of healthy gaps → z-score, centile, decade-band wording | [brainage/analysis/normative.py](brainage/analysis/normative.py) |
| 8.5 Explainability | 3D Grad-CAM and occlusion sensitivity on the predicted age, averaged over atlas regions; region-wise brain-age models (regional gap = deviation from the healthy fit line, de Lange & Cole 2020) | [brainage/analysis/explain.py](brainage/analysis/explain.py), [brainage/analysis/regional.py](brainage/analysis/regional.py) |
| 8.6 Uncertainty | MC dropout × deep ensemble (+ aleatoric bin spread), σ-scaled on healthy validation; scans above the healthy 95th-percentile SD, or failing QC, are flagged | [brainage/analysis/uncertainty.py](brainage/analysis/uncertainty.py) |
| 8.7 Worked example | α = 0.85, β = 9, 71 → 72.9 y, gap +12.9 y | [tests/test_core.py](tests/test_core.py) |
| 9 Evaluation plan | MAE / r / R², unseen-site MAE, CN vs MCI vs AD (ANOVA, Welch t, Cohen's d, age/sex-adjusted OLS), AUC, gap vs MMSE/CDR, regional check, slope before/after correction, uncertainty under quality shift, baselines | [scripts/fit_and_evaluate.py](scripts/fit_and_evaluate.py), [brainage/analysis/evaluation.py](brainage/analysis/evaluation.py) |
| 10 Dashboard | upload + live pipeline progress, patient report (brain age ± SD, gap, centile chart, NiiVue 3D viewer with saliency overlay, regional table, PDF), model-performance page | [app/](app/), [brainage/report.py](brainage/report.py) |
| 6 Data split | split by **subject**, age-stratified; healthy-only training; one whole dataset held out as an unseen site | [brainage/data/manifest.py](brainage/data/manifest.py) |

## Project layout

```
brainage/            library
  preprocessing/     steps.py (each step + fallbacks), pipeline.py (orchestration + QC)
  models/            sfcn.py, resnet3d.py, soft_labels.py, factory.py
  training/          engine.py (soft-label KL training, prediction, MC dropout)
  analysis/          bias_correction, normative, uncertainty, explain, regional, evaluation, figures
  data/              synthetic.py (phantoms), manifest.py (splits), dataset.py (loading, augmentation)
  atlas.py grid.py   coarse MNI lobar/subcortical atlas; fixed working grid
  inference.py       BrainAgeX: ensemble + calibration + explainability for a subject or a batch
  service.py         raw scan -> preprocessing -> analysis -> report bundle
  report.py          slice images, centile / regional charts, PDF
app/                 FastAPI server + static dashboard (NiiVue, Plotly)
scripts/             make_synthetic_data, prepare_real_data, train, fit_and_evaluate, analyze_scan
configs/             demo_cpu.yaml (synthetic, 4 mm), full_gpu.yaml (real data, 2 mm)
notebooks/           Colab / Kaggle full-training notebook
tests/               unit tests
```

## Real-data results (IXI → OASIS-1)

**Setup**
- **Preprocessing:** done on Colab with SynthStrip, ANTs N4 and ANTs affine registration to MNI152 at 2 mm.
- **Training:** done on Kaggle, on one T4 GPU.
- **Model:** 5 × SFCN, about 2.96 M parameters each.
- **Data:** trained on healthy IXI scans only (393 train, 84 val, 84 test, split by subject). OASIS-1 is held out entirely as an unseen cohort (different scanner, protocol, image format and population): 315 CN, 70 "MCI" (CDR 0.5) and 30 AD (CDR ≥ 1).

Full numbers are in `outputs/full/metrics.json` and the figures in `outputs/full/figures/`.

| Experiment (Sec. 9) | Result |
|---|---|
| Healthy test set (IXI, n = 84) | **MAE 4.74 y**, r 0.918, R² 0.841 (target ≤ 4 y: not met). Single members: 4.71–5.41 y |
| Unseen cohort, healthy (OASIS-1, n = 315) | MAE 9.97 y, r 0.923. Mean error −6.7 y: predictions are compressed toward the middle of the age range |
| Bias correction | α = 0.851, β = 7.65; gap-vs-age slope on the test set −0.24 → −0.11 per year |
| CN vs MCI vs AD, age ≥ 55 (n = 114 / 70 / 30) | mean gap −16.6 / −11.9 / −12.2 y; ANOVA p = 1.3e-4; Cohen's d MCI 0.60, AD 0.59 |
| Screening (AUC, gap alone, age ≥ 55) | AD vs CN 0.67, MCI vs CN 0.67 |
| Cognition (OASIS, n = 235) | gap vs MMSE Spearman ρ = −0.19 (p = 0.003); gap vs CDR ρ = +0.27 (p = 3e-5) |
| Regional check (OASIS, age ≥ 55) | hippocampus is the oldest-looking region in AD: regional z +0.2 (CN), +2.3 (MCI), +4.7 (AD) |
| Uncertainty | 95% interval coverage 96% on the test set. SD vs absolute error ρ = 0.39. Degraded scans: MAE 4.7 → 16.2 y, flagged 11% → 100%. 62% of OASIS scans are flagged as outside the training distribution |
| Baselines (test / unseen-site MAE) | 3D ResNet 5.03 / 12.94 y; gradient boosting on regional features 6.94 / 17.79 y. The SFCN ensemble is best on both |

**How to read these numbers**

- **Cohort shift dominates the held-out results.** The model was trained on one study (IXI). On OASIS it compresses predictions: young adults land around 25 y and the over-80s level off around 70 y. The healthy OASIS gap therefore depends strongly on age.
  - Comparing the disease groups (mean age 76–78) with all OASIS healthy subjects (mean age 45) gives a misleading AUC of 0.34. The summary therefore uses the age-matched comparison (age ≥ 55), which is also what Sec. 9 prescribes.
  - Within that range, MCI and AD brains look about 4.5 years older than healthy brains. Age ≥ 55 still leaves controls 3–5 years younger than patients; with strict 1:1 age- and sex-matching the excess is +3.8 y for MCI (p = 0.006, AUC 0.64) and +2.7 y for AD (p = 0.04, AUC 0.62). The clinical results are exploratory (30 AD subjects; CDR 0.5 is only a proxy for MCI).
- **Site calibration helps.** This was a post-hoc check on `predictions.csv`. We refitted the α/β bias correction on half of the OASIS healthy subjects and evaluated on the other half, over 200 random splits. The unseen-site MAE dropped to a median of 7.2 y (6.5–8.2), and the age ≥ 55 AUCs rose to 0.73 (AD vs CN) and 0.72 (MCI vs CN).
  - In practice: calibrate on about 50–100 healthy scans from each new scanner before using the gap clinically.
- **MAE 4.7 y, against a ≤ 4 y target.** This is from about 400 training subjects of a single study. Published SFCN results (about 2.1–2.5 y) use roughly 10,000+ subjects from UK Biobank and pooled datasets. Adding OpenBHB or Cam-CAN (supported by `prepare_real_data.py`) is the most direct improvement.
- **The direction of every clinical effect is as expected:**
  - older-looking brains in MCI/AD;
  - a larger gap with lower MMSE and higher CDR;
  - the hippocampus as the region that ages most in AD.

  The effect sizes are moderate (d ≈ 0.6), in line with the literature for the global gap alone.

## Reproducing the paper

The manuscript's numbers come from the steps below. Data are not redistributed: download IXI (https://brain-development.org/ixi-dataset/) and OASIS-1 (https://sites.wustl.edu/oasisbrains/, data use agreement required) yourself.

1. **Preprocess** both cohorts with [notebooks/colab_full_training.ipynb](notebooks/colab_full_training.ipynb) (or `scripts/prepare_real_data.py`, see above). This produces `data/real/manifest.csv`, the preprocessed scans and the atlas.
2. **Train and evaluate** with [notebooks/kaggle_training.ipynb](notebooks/kaggle_training.ipynb) (5 × SFCN + 3D ResNet, about 1 h on a T4), or locally with `scripts/train.py` and `scripts/fit_and_evaluate.py`. Main results: `outputs/full/metrics.json` and `outputs/full/predictions.csv`.
3. **Leave-one-hospital-out test within IXI** with [notebooks/kaggle_loso.ipynb](notebooks/kaggle_loso.ipynb) or `python scripts/loso.py --config configs/full_gpu.yaml --members 3`. Results: `outputs/loso/loso_summary.csv`. Held-out-hospital MAE was 10.6 (Guy's), 6.4 (Hammersmith) and 8.1 years (IOP), against 5.0–6.0 years within the training hospitals.
4. **Paper analyses** (CPU, minutes):
   ```bash
   python scripts/paper/site_calibration_analysis.py outputs/full/site_calibration.json   # recalibration vs ComBat-style, sample-size curve
   python scripts/paper/revision_analyses.py outputs/full/revision_analyses.json          # 1:1 matching, coverage under shift, nested CIs
   python scripts/paper/saliency_maps.py outputs/full/saliency path/to/brainage_data.zip   # example saliency maps
   python scripts/paper/make_figures.py paper/figures path/to/brainage_data.zip            # all manuscript figures
   ```

**Trained weights.** The weights of the five SFCN members, the 3D ResNet, the calibration file and the regional models are attached to the [v1.0 release](https://github.com/Veekshitha1711/BrainAge-X/releases/tag/v1.0) (trained on IXI only). Unzip the archive in the repository root (files land in `outputs/full/`) and put the atlas in `data/real/` to run the dashboard or `scripts/analyze_scan.py` without retraining.

**Software.** Python 3.10, PyTorch 2.x, ANTsPy, nibabel, nilearn, scikit-learn, XGBoost (`requirements.txt`). Seeds: data split 42, ensemble members 1000–1004, LOSO members 2000–2002.

## Demo results (synthetic phantoms, CPU)

These numbers come from a 3 × SFCN ensemble (189 k parameters each, 4 mm), trained on 728 healthy phantoms. SYN-OASIS is held out entirely: it is an unseen scanner with healthy, MCI and AD subjects. Full numbers are in `outputs/demo/metrics.json` and the figures in `outputs/demo/figures/`. **The data are synthetic, so these results validate the software, not brain-age science.**

| Experiment (Sec. 9) | Result |
|---|---|
| Healthy test set (n = 156) | **MAE 3.11 y**, r 0.982, R² 0.961 (target ≤ 4 y: met). Single members: 3.07–3.40 y |
| Unseen-site healthy (SYN-OASIS, n = 195) | MAE 3.60 y |
| Bias correction | α = 0.853, β = 8.21; gap-vs-age slope −0.133 → +0.016 per year |
| CN vs MCI vs AD, age ≥ 55 | mean gap −1.7 / +2.3 / +3.5 y; ANOVA p = 7e-10; Cohen's d MCI 0.80, AD 0.92 |
| Screening (AUC, gap alone) | AD vs CN 0.70, MCI vs CN 0.73 |
| Cognition | gap vs MMSE Spearman ρ = −0.25 (p = 7e-6); gap vs CDR ρ = +0.33 |
| Regional check | hippocampus is the oldest-looking region in MCI (z +2.1) and AD (+2.6) vs CN (+0.7) |
| Uncertainty | σ-scaled on validation; 95% interval coverage 97%; degraded scans: MAE 3.1 → 8.0 y, flagged 3% → 47% |
| Baselines (test / unseen-site MAE) | 3D ResNet 2.99 / 3.25 y; gradient boosting on regional features 3.82 / 3.91 y |
| Ground truth (phantoms only) | corrected gap vs the phantom's true individual ageing offset: r = 0.48 |

Pipeline check on the six raw demo scans (skull, random pose, strong bias field, unseen scanner):

- The healthy 34-year-old and 60-year-old come out at 28 and 58.
- The three MCI/AD scans all look older than their age (+2 to +8 years), with hippocampal predominance.
- The low-quality scan fails QC (registration NCC 0.26) and is reported as "not reliable", not given a verdict.

Observations worth carrying over to the real-data run:

- **Moderate AUC.** AD/MCI separation from the global gap alone is moderate (AUC ≈ 0.7), as in the literature. Regional (hippocampal) gaps separate the groups more clearly.
- **Age ceiling.** Predictions level off near the oldest training age (≈ 88 y), which compresses gaps in very old patients. Include older healthy subjects or widen the age bins.
- **Regional site shift.** Regional models shift more across sites than the CNN. Healthy held-out subjects show negative frontal and temporal z-scores, so re-fit regional normative models per site, or use harmonisation such as ComBat.
- **QC failures.** About 8% of phantoms fall just below the registration-NCC QC threshold, and those scans have larger errors (4.8 y vs 3.6 y).

## Limitations and notes

- **Synthetic demo.** The phantoms are geometric. A model that does well on them says nothing about real MRI. Re-run on the real datasets for the project results.
- **Dashboard on Windows.** SynthStrip (FreeSurfer) does not run on Windows, so scans uploaded to the dashboard on a Windows laptop go through the built-in skull stripper. Its output is coarser than the SynthStrip-processed training data, so predictions on such uploads are less accurate than the numbers above. Use WSL/Linux with `mri_synthstrip` installed for accurate results.
- **Fallbacks.** The built-in skull stripping, bias correction and registration exist so the pipeline runs without external tools. They are coarser than SynthStrip, N4 and ANTs. Install `antspyx` and FreeSurfer's `mri_synthstrip` for real data; they are picked up automatically. The ANTsPy code path has not been exercised in this environment because ANTsPy is not installed here.
- **Atlas.** The atlas is a coarse rule-based lobar/subcortical parcellation in MNI coordinates. It works offline and identically for phantoms and real scans. For publication-quality regional analysis, swap in SynthSeg or Harvard-Oxford labels.
- **OASIS-1 labels.** OASIS-1 has no MCI label. CDR 0.5 ("very mild dementia") is used as an MCI proxy. Use ADNI if access is approved.
- **Population.** The training data are mostly European and American. Report population shift and calibrate on a local sample before any clinical use.
