# DASID Project and Model Report

**Project:** Detector-Aware Satellite Image Destriping (DASID)  
**Report date:** 8 December 2026  
**Status:** Experimental AIML lab prototype

## 1. Objective and scope

DASID explores detecting and reducing repeating line artifacts (striping) in single-band satellite imagery. The current application uses a CNN to estimate a repeating 10-line additive correction, then subtracts a user-selected fraction of that estimate.

This is an experimental prototype. The main real-scene evaluation uses image-based diagnostics without clean references. It does not establish verified clean-image restoration accuracy.

## 2. System flow

1. Upload a single-band image, or select a band from a TIFF.
2. Treat finite, non-nodata pixels as valid.
3. Normalize valid pixels using the 1st and 99th percentile values.
4. Select horizontal or vertical striping orientation.
5. Calculate a median intensity profile across image lines.
6. Run the profile through a periodic-profile CNN.
7. Repeat the predicted zero-mean correction every 10 lines.
8. Subtract the correction scaled by the selected strength.
9. Display input, corrected result, estimated correction, and candidate mask. Offer normalized downloads.

Frontend: `app.py`. Inference and preprocessing: `src/destriping/inference.py`.

## 3. Current model and training parameters

The app's default checkpoint is `checkpoints/destriping_periodic_profile.pt`.

| Parameter | Value |
|---|---|
| Architecture | 1D profile CNN constrained to a 10-line periodic output |
| Base width | 32 channels |
| Profile blocks | Residual Conv1D blocks; dilations 1, 2, and 4 |
| Training pairs | MODIS bands 27–29 from the Mendeley destriping data |
| Validation | MODIS band 30 from the paired scene |
| Target | 10-phase residual after removing a 101-line moving-average trend; phase medians centered to zero mean |
| Epochs | 40 (script default) |
| Batch size | 8 |
| Patch size | 120 profile samples |
| Samples per training band | 128 (script default) |
| Optimizer / learning rate | AdamW / 0.001 |
| Seed | 42 |
| Checkpoint selection | Lowest band-30 periodic-profile MAE |
| Device | CUDA if available, otherwise CPU |

The paired “destriped” images used for this training are another algorithm's outputs, not verified clean ground truth. The validation result is agreement with that algorithmic target, not a physical truth score. The checkpoint does not save the validation MAE value.

### Earlier synthetic/profile training route

An earlier CNN training route used clean image patches plus stripe profiles. The sampler created:

- 20% clean/no-stripe patches.
- 40% sparse stripe examples with 1–5 inserted segments, each 1–3 profile pixels wide.
- 40% empirical stripe-profile examples.
- Stripe strength sampled uniformly from 1%–8% of clean-patch standard deviation, with a minimum scale for low-contrast patches.
- Median-centered profiles, broadcast across a patch and added to the clean patch.
- 128×128 patches, batch 8, 10 epochs, AdamW with learning rate 0.001 in the recorded runs.

Empirical profiles make those examples more realistic than arbitrary sinusoids, but applying profiles to clean backgrounds still does not reproduce every sensor's acquisition physics or all spatially varying real artifacts.

Recorded **training losses** from earlier runs:

| Epoch | Initial run | Mixed-profile run | Balanced-profile run |
|---:|---:|---:|---:|
| 1 | 0.190709 | 0.094899 | 0.328816 |
| 2 | 0.153453 | 0.060992 | 0.314051 |
| 3 | 0.129844 | 0.058835 | 0.310727 |
| 4 | 0.098137 | 0.058899 | 0.310840 |
| 5 | 0.087579 | 0.059185 | 0.306019 |
| 6 | 0.078980 | 0.058626 | 0.307780 |
| 7 | 0.054196 | 0.056250 | 0.304615 |
| 8 | 0.042412 | 0.057568 | 0.312635 |
| 9 | 0.038214 | 0.055892 | 0.314070 |
| 10 | 0.036166 | 0.058989 | 0.304188 |

These are training losses, not F1 scores or restoration accuracy. The runs use different training data/settings; compare each sequence only within that run.

## 4. Data

### Training and paired comparisons

- **Mendeley striped-image archive:** real Hyperion, Landsat 8 TIRS, and MODIS paired data; also synthetic Sentinel examples with references. The paired destriped images are algorithm outputs, not verified truth. License: CC BY 4.0.
- **Washington DC Mall HYDICE:** 191-band airborne hyperspectral data, used as clean background content in earlier controlled experiments. It is not satellite data or verified stripe-free satellite truth.
- The current periodic-profile checkpoint specifically uses MODIS profiles, not the HYDICE patches or the synthetic Sentinel images.

Dataset details and sources are documented in `DATASETS.md`.

### Held-out real MODIS scenes

Three Terra MOD021KM Collection 6.1 granules were prepared. Band 30 arrays are approximately 1 km swath imagery, about 1,354 columns by 2,030–2,040 rows. They have no clean references.

| Granule | Prepared dimensions |
|---|---:|
| MOD021KM.A2018166.0345.061.2018166133345 | 1,354 × 2,030 |
| MOD021KM.A2021166.0420.061.2021166132752 | 1,354 × 2,030 |
| MOD021KM.A2024167.0255.061.2024167131159 | 1,354 × 2,040 |

## 5. Metrics available and their meaning

- **Training loss:** training objective only; does not prove image quality.
- **Profile MAE:** used by the periodic training script for checkpoint selection against the algorithmic band-30 target. The numeric value is not saved with the checkpoint.
- **Line-profile RMS / 95th-percentile absolute residual:** older script removes a local moving-average trend (window 15 by default) and measures residual line variation. Scene content can affect it.
- **10-line phase RMS / reduction:** newer MODIS diagnostics remove a 101-row moving-average trend and measure the repeating 10-row component, normalized by scene or tile median.
- **Median tile phase reduction:** median percentage reduction across eight across-track tiles; checks consistency across the swath.
- **Edge correlation:** correlation between input and corrected image gradients along/across track. Near 1 indicates similar gradients, but does not prove all details were preserved.
- **Correction RMS / input standard deviation:** relative size of the applied correction.
- **Candidate-mask coverage:** share of pixels/lines marked by a heuristic threshold.

### F1, precision/recall, PSNR, and SSIM

The current periodic-profile model does **not** calculate detection F1. An older paired-profile training script implements a validation mask F1 calculation, but no numeric F1 log was found in the saved outputs for these runs. Do not report an F1 value.

The app's mask is generated by thresholding predicted correction-profile magnitude. It is not a separately trained confidence map or validated segmentation. No saved precision, recall, PSNR, or SSIM values were found.

## 6. Results from saved runs

Positive reduction means the measured stripe-related metric decreased. These are diagnostics, not clean-reference accuracy scores.

### Earlier Hyperion/profile experiments

The CSVs report vertical line-profile metrics. “Published reference” is another algorithm's output, not clean ground truth.

| Run / output | Input RMS | Corrected RMS | Reduction | Mask coverage from recorded run |
|---|---:|---:|---:|---:|
| Initial CNN — `outputs/hyperion` | 0.021365 | 0.024146 | −13.0% | 85.2% |
| Mixed profile CNN — `outputs/hyperion_mixed_cnn` | 0.021365 | 0.021405 | −0.2% | 0.0% |
| Balanced profile CNN — `outputs/hyperion_balanced_cnn` | 0.021365 | 0.021281 | +0.4% | 12.4% |
| Paired MODIS CNN — `outputs/hyperion_paired_modis_mask` | 0.021365 | 0.008338 | +61.0% | 0.5% |
| Real-profile CNN — `outputs/hyperion_real_profiles` | 0.021365 | 0.021308 | +0.3% | Not recorded |

For the paired MODIS Hyperion result, p95 absolute residual decreased from 0.041971 to 0.016508. The published algorithmic reference had RMS 0.020766 and p95 0.040715. It is not clean truth; the difference underscores that lower line RMS alone does not prove correct restoration.

### Paired MODIS band-30 comparison

Saved in `outputs/modis_band_030/stripe_metrics.csv`. This in-domain paired comparison uses an algorithm-produced reference, not verified ground truth.

| Image | Line-profile RMS | p95 absolute residual |
|---|---:|---:|
| Input | 0.049729 | 0.134398 |
| CNN corrected | 0.008811 | 0.015604 |
| Published algorithm reference | 0.004956 | 0.008915 |

Input-to-corrected RMS reduction: **82.3%**. The corrected output remains different from the algorithmic reference.

### Three real MODIS scenes: saved line-profile metrics

These CSVs have input and corrected values but no reference row. Percentages below are calculated from those values.

| Scene | RMS input → corrected | RMS reduction | p95 input → corrected | p95 reduction |
|---|---:|---:|---:|---:|
| 2018 granule | 0.010745 → 0.004151 | 61.4% | 0.021707 → 0.007115 | 67.2% |
| 2021 granule | 0.009170 → 0.004197 | 54.2% | 0.018467 → 0.006768 | 63.3% |
| 2024 granule | 0.010521 → 0.004930 | 53.1% | 0.020231 → 0.008018 | 60.4% |

Files: `outputs/modis_new_scenes/<granule>/stripe_metrics.csv`. The CSVs do not store the checkpoint ID, so do not claim a specific checkpoint without confirming the command used for that run.

### Periodic CNN strength sweep

The app default correction strength is 0.75. These values are the α=0.75 rows from `outputs/periodic_model_sweep/correction_strength_sweep.csv`.

| Scene | Global phase RMS reduction | Median 8-tile reduction | Correction RMS / input std | Along-track edge correlation |
|---|---:|---:|---:|---:|
| 2018 granule | 69.3% | 62.0% | 0.0163 | 0.9924 |
| 2021 granule | 59.2% | 47.2% | 0.0101 | 0.9961 |
| 2024 granule | 72.3% | 55.3% | 0.0136 | 0.9873 |

At full correction (α=1), global reductions were 85.5%, 65.6%, and 87.4%; median tile reductions were 67.1%, 51.7%, and 68.8%. Higher correction strength applies a larger adjustment and can remove scene detail. The phase-only baseline often reduces the same metric more than the CNN, so the CNN has not been shown to win on every criterion.

### Neighbor-band negative control

The model was trained for band-30 behavior. Applying it to neighboring bands is a negative control, not a clean-reference test. Global 10-row phase RMS reductions from `outputs/neighbor_band_control/neighbor_band_control.csv`:

| Scene | Band 29 | Band 30 | Band 31 |
|---|---:|---:|---:|
| 2018 granule | +41.4% | +85.6% | −53.5% |
| 2021 granule | +12.4% | +65.4% | +9.8% |
| 2024 granule | +55.7% | +87.1% | −31.9% |

Negative reduction means the measured periodic component increased. Band 31 shows that the model should not be indiscriminately applied to other bands.

## 7. App and inference parameters

| Parameter | Behavior |
|---|---|
| Upload types | PNG/JPEG, TIFF/GeoTIFF, 2D `.npy` |
| Multiband TIFF | Select one band |
| Minimum size | 128 × 128 valid pixels |
| Normalization | Per-image p1–p99 stretch to [0, 1] |
| Orientation | Horizontal bands by default; vertical selectable |
| Correction strength | Default 0.75; range 0.10–1.00 by 0.05 |
| Device | CUDA if available, otherwise CPU |
| App diagnostic | 10-line phase RMS; 101-line smoothing window |
| Mask | Heuristic threshold of predicted profile magnitude |
| Downloads | Normalized PNG, normalized corrected `.npy`, candidate mask `.npy`, stripe estimate `.npy` |

The checkpoint is trained and validated on horizontal MODIS patterns. Vertical mode is experimental. Downloads do not preserve original radiance units or GeoTIFF georeferencing.

## 8. Limitations and current conclusion

1. Main real-scene tests have no verified clean satellite references.
2. Paired reference outputs are algorithm results and may contain their own errors.
3. Three MODIS scenes are a small sample; they do not establish broad sensor or acquisition generalization.
4. A lower line metric may result from changing real scene content, not solely removing stripes.
5. The model assumes an additive, repeating 10-line pattern and the correct orientation.
6. Missing data, detector fill rows, and Landsat 7 SLC-off wedges are not repaired.
7. The mask is heuristic; no validated segmentation F1 is available.
8. Negative-control results show possible harm when applied outside the training target band.

The current evidence supports a promising experimental demonstration of reducing a MODIS band-30 periodic signal. It does not yet support a claim of generally accurate satellite image restoration.

## 9. Supporting artifacts

The detailed result tables are in these CSVs:

- `outputs/hyperion*/stripe_metrics.csv`
- `outputs/modis_band_030/stripe_metrics.csv`
- `outputs/modis_new_scenes/<granule>/stripe_metrics.csv`
- `outputs/periodic_model_sweep/correction_strength_sweep.csv`
- `outputs/periodic_phase_consistency/phase_consistency_model_vs_baseline.csv`
- `outputs/periodic_structure_change/structure_change_metrics.csv`
- `outputs/neighbor_band_control/neighbor_band_control.csv`
- `outputs/mask_guidance/mask_guidance_metrics.csv`

Additional project descriptions: `README.md`, `MODEL_CARD.md`, and `DATASETS.md`.

## 10. Controlled benchmark and fine-tuning experiment

### Protocol

To get a measurable benchmark with known injected corrections, the periodic CNN was fine-tuned using synthetic 10-row stripe profiles added to median profiles from real MODIS scenes. The scene split was by acquisition:

| Role | Scene | Use |
|---|---|---|
| Training | 2018 granule | Real MODIS line-profile backgrounds with randomly generated 10-phase stripe profiles |
| Validation | 2021 granule | Select the best fine-tuning epoch and correction strength |
| Held-out test | 2024 granule | Test only; not used to train or select correction strength |

Fine-tuning started from `checkpoints/destriping_periodic_profile.pt` and used 20 epochs, 1,024 generated training samples per epoch, batch size 32, AdamW, and learning rate 0.0001. Stripe peak amplitudes were 0.004–0.035 of normalized range during training. The held-out evaluation used 100 balanced examples, 25 each at amplitudes 0.006, 0.012, 0.020, and 0.030. Stripe profiles were zero-mean 10-phase patterns; 25% used a single-phase outlier and the rest used random phase offsets. Evaluation used the app's p1–p99 input stretch and the app's default correction strength of 0.75.

The “reference” was the unmodified 2024 MODIS image before the synthetic stripes were added. That image is not verified clean ground truth and may contain native sensor or scene effects. The benchmark measures recovery of the injected perturbation while returning to that specific background, not general restoration quality. The stripe patterns were synthetic even though the backgrounds were real satellite observations.

### Held-out results at correction strength 0.75

Means across the 100 held-out perturbations:

| Method | MAE | RMSE | PSNR | Global SSIM | Stripe-profile MAE |
|---|---:|---:|---:|---:|---:|
| Striped input | 0.006558 | 0.008317 | 43.19 dB | 0.999504 | 0.006695 |
| Existing periodic CNN | 0.004033 | 0.004780 | 46.53 dB | 0.999873 | 0.004010 |
| Phase-only baseline | 0.004018 | 0.004816 | 46.48 dB | 0.999871 | 0.003998 |
| Fine-tuned periodic CNN | **0.003767** | **0.004467** | **47.28 dB** | **0.999885** | **0.003757** |

Relative to the existing CNN at this setting, fine-tuning reduced mean MAE by about 6.6% and raised PSNR by about 0.75 dB. The fine-tuned CNN was only slightly better than the phase baseline on these aggregate metrics.

### Strength-level result and caveat

| Injected peak amplitude | Input MAE | Fine-tuned CNN MAE | Outcome vs input |
|---:|---:|---:|---|
| 0.006 | 0.002325 | 0.003022 | Worse; weak stripes were overcorrected |
| 0.012 | 0.004980 | 0.003438 | Improved |
| 0.020 | 0.007924 | 0.003887 | Improved |
| 0.030 | 0.011003 | 0.004721 | Improved |

This is not a reliable detector for all stripe strengths: the fine-tuned model harms the weakest cases, and the strongest-level result is slightly worse than the existing CNN. The fine-tuned checkpoint is available for inspection in the app but should remain an experimental option, not a replacement for the original by default.

Validation selected correction strength 1.0 when minimizing mean MAE over the validation perturbations; the app continues to start at its conservative 0.75 setting. The validation strength scores are in `outputs/synthetic_benchmark_tuned/validation_strength_sweep.csv`. Held-out results at 1.0 are in `outputs/synthetic_benchmark_tuned/heldout_synthetic_summary.csv`; the app-default 0.75 result is in `outputs/synthetic_benchmark_strength075/heldout_synthetic_summary.csv` and its per-amplitude breakdown is in `outputs/synthetic_benchmark_strength075/heldout_synthetic_by_strength.csv`.

The benchmark and fine-tuning workflow is implemented in `scripts/benchmark_and_finetune.py`. It can be rerun as described in `README.md`.

