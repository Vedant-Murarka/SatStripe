# Model card: periodic profile CNN

## Intended use

Experimental single-band destriping for satellite images with a suspected repeating 10-line pattern. The model predicts a zero-mean line correction repeated every 10 lines.

## Training data

Trained on profile residuals from MODIS bands 27–29 in the Mendeley destriping dataset. Band 30 from that paired scene was used for validation. The paired destriped images are algorithm outputs, not verified clean ground truth. Dataset source and attribution are documented in `DATASETS.md`.

## Limitations

- Tested on only three separate Terra MODIS Collection 6.1 granules for the current no-reference evaluation.
- The current outputs and metrics do not establish true image restoration accuracy.
- The model targets repeating additive line variations; it does not reconstruct dead-detector fill rows or missing-data wedges.
- Inference expects one grayscale band and assumes the selected stripe orientation is correct.

## Checkpoint

`checkpoints/destriping_periodic_profile.pt` is included so the Streamlit demo can run immediately after installing the requirements.

An experimental fine-tuned checkpoint, `checkpoints/destriping_periodic_profile_finetuned.pt`, is also available in the app selector. It was fine-tuned on synthetic 10-line offsets added to real 2018 MODIS scene profiles, validated on the 2021 scene, and benchmarked on synthetic perturbations over the 2024 scene. Aggregate held-out MAE improved over the original checkpoint at correction strength 0.75, but the fine-tuned model worsened the weakest stripe-strength group and slightly underperformed the original model on the strongest group. Keep the original checkpoint as the default until broader testing is done. The benchmark details are in `PROJECT_REPORT.md`.
