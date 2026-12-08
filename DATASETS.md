# Dataset sources

Downloaded files are stored under data/raw. Raw data are excluded from version control.

## Clean image content

- File: data/raw/washington_dc_mall.tif
- Source/download page: https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html
- Format: TIFF; 191-band HYDICE hyperspectral scene (airborne, not satellite).
- Intended use: background patches for controlled training examples.
- The source page describes the imagery as free for research and testing.

## Real and synthetic stripe examples

- Archive: data/raw/mendeley_striped_images.zip
- Extracted to: data/raw/mendeley_striped/
- Source: https://data.mendeley.com/datasets/zh5jym6wwn/1
- License: CC BY 4.0.
- Real pairs: EO-1 Hyperion band 97, Landsat 8 TIRS band 10, and MODIS bands 27–30. The paired "destriped" images are outputs of the paper's algorithm, not verified clean ground truth.
- Synthetic Sentinel-2 and Sentinel-3 examples include unstriped references and multiple stripe strengths.

## New Terra MODIS scenes

- Product: MOD021KM, Collection 6.1 (Terra Level-1B calibrated radiance, 1 km).
- Archive: [NASA LAADS DAAC](https://ladsweb.modaps.eosdis.nasa.gov/).
- Access: free; Earthdata Login and a download token are required for scripted downloads.
- Download: `python scripts/download_modis_scenes.py`; raw granules go to `data/raw/modis_scenes/` and the selected filenames are recorded in `manifest.csv`.
- The default dates are in 2018, 2021, and 2024, covering an India bounding box. These are Collection 6.1 scenes, where a crosstalk correction was added for bands 27–30; inspect each granule rather than assuming the original dead-detector stripe is present ([MCST Collection 6.1](https://mcst.gsfc.nasa.gov/collection-61)).
- Optional confirmed example: `python scripts/download_modis_scenes.py --known-issue-example` adds the NASA-documented Collection 6 granule `MOD021KM.A2014151.1710.006.2014225015652.hdf`, showing the dead-detector fill stripe ([NASA issue record](https://landweb.modaps.eosdis.nasa.gov/displayissue?id=74)).
- These are raw scenes, not clean/reference pairs. They can test generalization across acquisitions after band 30 is extracted.
- Prepare: `python scripts/prepare_modis_scenes.py` extracts band 30 using its band-name, scale, and offset metadata, then saves calibrated radiance, normalized model input, valid-pixel mask, and a preview under `data/processed/modis_scenes/`.
- MOD021KM granules cover five minutes of swath data and have roughly 2,030 along-track lines by 1,354 across-track samples. The radiance conversion follows NASA's [Level-1B Product User's Guide](https://mcst.gsfc.nasa.gov/sites/default/files/file_attachments/M1054_PUG_REV_E_C7.pdf).
- `python scripts/analyze_modis_detector_period.py` compares the 10-line row-phase signature in bands 29, 30, and 31, and reports the detector-period component before/after the CNN and a phase-only baseline. Treat these metrics as exploratory because the scenes have no verified clean reference.

## Derived data

Run scripts/prepare_data.py to create selected normalized clean bands, a Hyperion real-test pair, and a 1D vertical stripe profile derived from the Hyperion pair. The profile estimates the column-wise residual between the striped image and the algorithm's destriped output. It may contain some scene or algorithm differences as well as sensor noise, so inspect it before using it.
