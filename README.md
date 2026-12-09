# DASID — Detector-Aware Satellite Image Destriping

A CNN project for detecting and correcting repeating line artifacts in single-band satellite imagery. The current model targets a 10-line periodic pattern; it is an experimental research prototype, not a general-purpose image restoration system.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the model setup, dataset details, evaluation metrics, recorded results, and limitations.

## Run the web app

Install the requirements in the project environment, then launch the Streamlit interface:

    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m streamlit run app.py

Upload a grayscale PNG/JPEG, TIFF band, or 2D `.npy` array. Select the stripe direction and correction strength; the app displays the input, corrected image, estimated stripe profile, candidate mask, and a 10-line RMS diagnostic. The checkpoint was validated on horizontal MODIS striping; vertical mode is experimental. Downloads are normalized PNG/NumPy outputs; GeoTIFF georeferencing and original radiance units are not preserved. The candidate mask is a threshold on the predicted profile, and the RMS indicator is not a clean-reference accuracy score.

## Data preparation

After downloading the source data, activate the project virtual environment and run:

    .venv\Scripts\activate
    python scripts/prepare_data.py

This exports selected Washington DC Mall bands to data/clean/ and prepares a Hyperion real-scene pair plus an initial profile in data/real_test/ and data/stripe_bank/. For the held-out Hyperion evaluation, do not train from that Hyperion-derived profile. Use scripts/prepare_stripe_bank.py to build a separate profile bank from the Landsat TIRS and MODIS pairs. Those published destriped outputs are algorithm results, not verified clean ground truth.

The Washington DC Mall scene is airborne data; it is used only as background image content. The Mendeley archive also contains synthetic Sentinel examples with clean references, documented in DATASETS.md.

## Download new real MODIS scenes

With a free Earthdata account, run the downloader below. It prompts for your Earthdata token without displaying or saving it, then downloads one Terra MOD021KM granule for each of three dates to `data/raw/modis_scenes/`. The default dates span 2018, 2021, and 2024 and search a broad India bounding box. These raw files contain band 30; they are not yet extracted into model-ready arrays.

    python scripts/download_modis_scenes.py

To choose different dates, pass them as `--dates YYYY-MM-DD YYYY-MM-DD ...`. Keep downloaded raw files out of Git if they exceed your repository limits.

For a confirmed positive example, add `--known-issue-example`. This also downloads NASA's documented Terra band 30 Collection 6 granule with the dead-detector stripe; the default Collection 6.1 scenes are a separate, newer data version.

    python scripts/download_modis_scenes.py --known-issue-example

If LAADS returns HTTP 401, check that the token is current and that `LAADS Web` and `LAADS DAAC Cumulus (PROD)` are listed under Earthdata Login > Applications > Authorized Apps. The downloader checks access before searching and reports this guidance if LAADS rejects the token.

## Prepare downloaded scenes

Install the HDF4 reader once, then extract calibrated band 30, a normalized model input, a valid-pixel mask, and a preview/profile plot for every downloaded granule:

    .venv\Scripts\python.exe -m pip install -r requirements.txt
    python scripts/prepare_modis_scenes.py

Outputs are written under `data/processed/modis_scenes/`. MOD021KM granules are five-minute swath segments; their rows run along-track and columns run across-track.

## Check for MODIS detector-period striping

Compare the 10-line row phase in bands 29, 30, and 31, then compare the CNN correction against a simple 10-line phase baseline:

    python scripts/analyze_modis_detector_period.py

The CSV and plot are saved under `data/processed/modis_scenes/`; baseline-corrected arrays are saved beside each scene's CNN outputs. This is an exploratory detector-pattern check, not a clean-reference accuracy score.

## Synthetic-profile training

Prepare profiles from the separate TIRS and MODIS pairs, then train a new checkpoint. Each training epoch samples clean patches (20%), sparse 1–5 line examples (40%), and empirical profile patterns (40%). The sparse mask marks the inserted columns exactly. Predicted profiles are zero-mean to avoid global brightness shifts, and the mask loss is weighted for sparse positives.

    python scripts/prepare_stripe_bank.py
    $env:PYTHONPATH = "src"
    python scripts/train.py --clean-dir data/clean --stripe-dir data/stripe_bank_real --epochs 10 --batch-size 8 --patch-size 128 --output checkpoints/destriping_profile_cnn.pt

## Paired MODIS training

Train on MODIS bands 27–29 and validate on band 30. The reference images are algorithm outputs, not verified clean truth; the validation band comes from the same scene.

    $env:PYTHONPATH = "src"
    python scripts/train_paired.py --epochs 30 --batch-size 8 --patch-size 128 --output checkpoints/destriping_paired_modis.pt

## Period-constrained profile CNN

This experimental profile CNN projects its correction onto a zero-mean 10-line repeating pattern. Training targets use the 10-line component of paired MODIS residual profiles, after removing a 101-line smooth trend. The paired references are algorithm outputs, not verified clean truth.

    $env:PYTHONPATH = "src"
    python scripts/train_periodic_profile.py --epochs 40 --batch-size 8 --patch-size 120 --output checkpoints/destriping_periodic_profile.pt

## Known-reference synthetic benchmark and fine-tuning

Run the reproducible benchmark below after preparing the three MODIS scenes. It fine-tunes a separate checkpoint using the 2018 scene's real MODIS backgrounds with known injected 10-row stripe profiles, uses 2021 for validation and correction-strength selection, and reserves 2024 for held-out testing. The unmodified 2024 image is the reference for the injected perturbation; it is not verified stripe-free ground truth. The run reports MAE, RMSE, PSNR, global SSIM, and stripe-profile MAE. It also saves per-strength CSVs and a comparison figure.

    $env:PYTHONPATH = "src"
    python scripts/benchmark_and_finetune.py --epochs 20 --samples 1024 --test-samples 100

The fine-tuned checkpoint is saved as `checkpoints/destriping_periodic_profile_finetuned.pt` and appears in the app's checkpoint selector. The script keeps the original checkpoint intact. Current held-out results show improvement on average, but the weakest synthetic stripe level can be overcorrected; do not treat this small semi-synthetic benchmark as proof of real-world restoration accuracy.

Run inference on every prepared MODIS scene, then compare eight swath tiles and scene-change indicators. These are exploratory no-reference measures, not accuracy scores:

    $env:PYTHONPATH = "src"
    foreach ($scene in Get-ChildItem data/processed/modis_scenes -Directory -Filter "MOD021KM.*") {
        $output = Join-Path "outputs/modis_periodic_cnn" $scene.Name
        python scripts/predict.py --input (Join-Path $scene.FullName "band30_normalized.npy") --checkpoint checkpoints/destriping_periodic_profile.pt --output-dir $output --orientation horizontal
    }
    python scripts/analyze_phase_consistency.py --predictions-dir outputs/modis_periodic_cnn --output-dir outputs/periodic_phase_consistency
    python scripts/evaluate_structure_change.py --predictions-dir outputs/modis_periodic_cnn --output-dir outputs/periodic_structure_change
    python scripts/sweep_correction_strength.py --predictions-dir outputs/modis_periodic_cnn --output-dir outputs/periodic_model_sweep
    python scripts/evaluate_neighbor_band_control.py --checkpoint checkpoints/destriping_periodic_profile.pt --output-dir outputs/neighbor_band_control

## In-domain MODIS validation

Export band 30, predict in its horizontal stripe direction, and measure horizontal line variation. This reuses the same-scene band used for training-time validation; it is not an independent scene test.

    python scripts/prepare_modis_validation.py
    python scripts/predict.py --input data/real_test/modis_band_030_striped.npy --checkpoint checkpoints/destriping_paired_modis.pt --output-dir outputs/modis_band_030 --orientation horizontal
    python scripts/evaluate_prediction.py --input data/real_test/modis_band_030_striped.npy --output-dir outputs/modis_band_030 --reference data/real_test/modis_band_030_reference.npy --orientation horizontal

## Predict

    $env:PYTHONPATH = "src"
    python scripts/predict.py --input data/real_test/hyperion_band_097_striped.npy --checkpoint checkpoints/destriping.pt

Prediction writes corrected.npy, stripe_estimate.npy, and detection_mask.npy to outputs/.

## Current scope

The starter handles one band at a time and assumes vertical additive stripe profiles. Missing-data gaps, including Landsat 7 SLC-off wedges, are outside the current scope. The real stripe profile is only an estimate; inspect the derived profile before using it for training.

## Inspect prediction

After running prediction, create a diagnostic figure of the input, correction, estimated stripe pattern, detection mask, column profile, and optional reference:

    python scripts/visualize_prediction.py --reference data/real_test/hyperion_band_097_destriped_reference.npy

The reference is another algorithm's output, not verified clean ground truth. The figure is saved to outputs/hyperion/diagnostic.png.

## Measure stripe reduction

Compare vertical line variation before and after prediction and save the values to CSV:

    python scripts/evaluate_prediction.py --reference data/real_test/hyperion_band_097_destriped_reference.npy

The reported profile RMS is a heuristic: scene content can affect it, so a lower value alone does not prove a better correction. The optional reference is not verified clean ground truth.


## Held-out Hyperion evaluation

Predict and measure stripe reduction on Hyperion, whose profile was not used in this training bank:

    python scripts/predict.py --input data/real_test/hyperion_band_097_striped.npy --checkpoint checkpoints/destriping_paired_modis.pt --output-dir outputs/hyperion_paired_modis
    python scripts/evaluate_prediction.py --input data/real_test/hyperion_band_097_striped.npy --output-dir outputs/hyperion_paired_modis --reference data/real_test/hyperion_band_097_destriped_reference.npy

The profile RMS is a heuristic affected by scene content. The reference is a published algorithm output, not verified clean ground truth.
