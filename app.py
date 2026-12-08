from io import BytesIO
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import streamlit as st
import torch
from PIL import Image
from rasterio.io import MemoryFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from destriping.inference import load_periodic_model, normalize_image, phase_rms_percent, predict_normalized


CHECKPOINT_DIR = ROOT / "checkpoints"


def read_uploaded_image(data: bytes, filename: str, band: int = 1) -> np.ndarray:
    suffix = Path(filename).suffix.lower()
    if suffix == ".npy":
        image = np.load(BytesIO(data), allow_pickle=False)
    elif suffix in (".tif", ".tiff"):
        with MemoryFile(data) as memory_file:
            with memory_file.open() as dataset:
                if band < 1 or band > dataset.count:
                    raise ValueError("The selected band is outside the TIFF band range.")
                image = dataset.read(band, masked=True).astype(np.float32).filled(np.nan)
    else:
        with Image.open(BytesIO(data)) as source:
            image = np.asarray(source.convert("L"))
    if image.ndim != 2:
        raise ValueError("Use a single grayscale image/band or a 2D .npy array.")
    return np.asarray(image, dtype=np.float32)


def tiff_band_count(data: bytes) -> int:
    with MemoryFile(data) as memory_file:
        with memory_file.open() as dataset:
            return dataset.count


def png_bytes(image: np.ndarray) -> bytes:
    display = np.nan_to_num(np.clip(image, 0.0, 1.0), nan=0.0)
    output = BytesIO()
    Image.fromarray(np.rint(display * 255).astype(np.uint8)).save(output, format="PNG")
    return output.getvalue()


@st.cache_resource
def cached_model(checkpoint_path: str):
    return load_periodic_model(checkpoint_path)


st.set_page_config(page_title="DASID | Satellite Destriping", page_icon="🛰️", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1200px; padding-top: 2rem;}
    .hero {padding: 1.4rem 1.6rem; border-radius: 16px; background: linear-gradient(120deg,#10223a,#1e4960); color: white; margin-bottom: 1.2rem;}
    .hero p {color: #d8e7ef; margin-bottom: 0;}
    </style>
    <div class="hero"><h1>DASID</h1><p>Detector-Aware Satellite Image Destriping</p></div>
    """,
    unsafe_allow_html=True,
)
st.write("Upload a single-band satellite image, choose the stripe direction, and preview the model correction.")
st.caption("This prototype targets repeating 10-line patterns. Its image metrics are diagnostics, not proof of clean-reference accuracy.")

periodic_checkpoints = sorted(CHECKPOINT_DIR.glob("*periodic_profile*.pt"))
if not periodic_checkpoints:
    st.error("No period-constrained checkpoint found. Train it with scripts/train_periodic_profile.py first.")
    st.stop()

with st.sidebar:
    st.header("Correction settings")
    selected_checkpoint = st.selectbox("Model checkpoint", periodic_checkpoints, format_func=lambda path: path.name)
    orientation_label = st.radio("Stripe direction", ("Horizontal bands", "Vertical bands"), index=0)
    orientation = "horizontal" if orientation_label == "Horizontal bands" else "vertical"
    strength = st.slider("Correction strength", 0.1, 1.0, 0.75, 0.05)
    device_label = "CUDA GPU" if torch.cuda.is_available() else "CPU"
    st.caption(f"Inference device: {device_label}")
    st.caption("The current checkpoint was validated on horizontal MODIS striping; vertical mode is experimental.")

uploaded = st.file_uploader(
    "Choose an image",
    type=("png", "jpg", "jpeg", "tif", "tiff", "npy"),
    max_upload_size=200,
    help="Supported: PNG/JPEG (converted to grayscale), single or multiband TIFF, and 2D NumPy arrays.",
)

band = 1
upload_data = None
if uploaded is not None:
    upload_data = uploaded.getvalue()
    if Path(uploaded.name).suffix.lower() in (".tif", ".tiff"):
        try:
            band_count = tiff_band_count(upload_data)
            if band_count > 1:
                band = st.selectbox("TIFF band to process", range(1, band_count + 1), index=0)
        except Exception as error:
            st.error(f"Could not read this TIFF: {error}")

if uploaded is not None and upload_data is not None:
    if st.button("Detect and correct striping", type="primary", width="stretch"):
        try:
            source = read_uploaded_image(upload_data, uploaded.name, band)
            normalized, valid, low, high = normalize_image(source)
            model, device = cached_model(str(selected_checkpoint))
            corrected, stripe, mask = predict_normalized(
                normalized, valid, model, device, orientation=orientation, strength=strength
            )
            before = phase_rms_percent(normalized, valid, orientation=orientation)
            after = phase_rms_percent(corrected, valid, orientation=orientation)
            change = 100 * (before - after) / before if before > 1e-8 else 0.0

            st.subheader("Result")
            first, second = st.columns(2)
            first.image(np.nan_to_num(normalized), caption="Uploaded image (normalized stretch)", clamp=True, width="stretch")
            second.image(np.nan_to_num(corrected), caption="CNN corrected image", clamp=True, width="stretch")
            st.caption(f"Image: {source.shape[0]} × {source.shape[1]} pixels · TIFF band selected: {band}")

            figure, axes = plt.subplots(1, 3, figsize=(15, 3.8), constrained_layout=True)
            profile_axis = 1 if orientation == "horizontal" else 0
            line_label = "row" if orientation == "horizontal" else "column"
            row_profile = np.nanmedian(np.where(valid, normalized, np.nan), axis=profile_axis)
            corrected_profile = np.nanmedian(np.where(valid, corrected, np.nan), axis=profile_axis)
            axes[0].plot(row_profile, linewidth=0.7, label="Input")
            axes[0].plot(corrected_profile, linewidth=0.7, label="Corrected")
            axes[0].set_title(f"Median intensity by {line_label}")
            axes[0].set_xlabel(line_label.title())
            axes[0].legend()
            stripe_limit = max(float(np.nanpercentile(np.abs(stripe), 99)), 1e-6)
            axes[1].imshow(stripe, cmap="RdBu_r", vmin=-stripe_limit, vmax=stripe_limit)
            axes[1].set_title("Estimated stripe correction")
            axes[1].set_xlabel("Sample")
            axes[1].set_ylabel("Line")
            axes[2].imshow(normalized, cmap="gray", vmin=0, vmax=1)
            overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
            overlay[mask] = (1.0, 0.12, 0.08, 0.5)
            axes[2].imshow(overlay)
            axes[2].set_title("Candidate stripe mask")
            axes[2].set_xlabel("Sample")
            axes[2].set_ylabel("Line")
            st.pyplot(figure, width="stretch")
            plt.close(figure)

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Input 10-line pattern RMS", f"{before:.4f}%")
            metric2.metric("Corrected 10-line pattern RMS", f"{after:.4f}%")
            metric3.metric("Measured reduction", f"{change:+.1f}%")
            st.caption(f"Candidate-mask coverage: {100 * mask[valid].mean():.1f}% · Input stretch: p1={low:.4g}, p99={high:.4g}")
            st.caption("The candidate mask is a thresholded view of the predicted line profile, not a separately trained confidence map.")

            st.download_button(
                "Download corrected PNG",
                data=png_bytes(corrected),
                file_name="dasid_corrected.png",
                mime="image/png",
            )
            output = BytesIO()
            np.save(output, corrected.astype(np.float32), allow_pickle=False)
            st.download_button(
                "Download corrected normalized array",
                data=output.getvalue(),
                file_name="dasid_corrected.npy",
                mime="application/octet-stream",
            )
            mask_output = BytesIO()
            np.save(mask_output, mask.astype(np.uint8), allow_pickle=False)
            st.download_button(
                "Download candidate stripe mask",
                data=mask_output.getvalue(),
                file_name="dasid_candidate_mask.npy",
                mime="application/octet-stream",
            )
            stripe_output = BytesIO()
            np.save(stripe_output, stripe.astype(np.float32), allow_pickle=False)
            st.download_button(
                "Download estimated stripe profile",
                data=stripe_output.getvalue(),
                file_name="dasid_stripe_estimate.npy",
                mime="application/octet-stream",
            )
            st.info("The downloads contain a display-normalized result. GeoTIFF georeferencing and original radiance units are not retained.")
        except Exception as error:
            st.error(f"Could not process the uploaded image: {error}")
