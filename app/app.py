import io
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.inference import load_model, predict_image

st.set_page_config(page_title="Rooftop Solar PV Mapper", layout="wide")
st.title("Rooftop Solar PV Mapping & Capacity Estimator")

CHECKPOINTS_DIR = ROOT / "checkpoints"
SAMPLES_DIR = ROOT / "samples"
SAMPLE_EXTS = {".png", ".jpg", ".jpeg"}
HF_REPO_ID = "sulieman25/rooftop-solar-pv"

SAMPLE_BATCHES = (
    ("google", "Google"),
    ("IGN", "IGN"),
    ("local", "Local"),
)

MODEL_OPTIONS = {
    "DeepLabV3+ (ResNet-50)": ("DeepLabV3+", CHECKPOINTS_DIR / "D2_deeplab_adamw_3e4_cos_best.pth"),
    "SegFormer (MiT-B2)": ("SegFormer", CHECKPOINTS_DIR / "S2_segformer_adamw_6e5_cos_best.pth"),
    "DeepLabV3+ (ResNet-50)-FULL": ("DeepLabV3+", CHECKPOINTS_DIR / "D2_deeplab_adamw_3e4_cos_best(FULL).pth"),
    "SegFormer (MiT-B2)-FULL": ("SegFormer", CHECKPOINTS_DIR / "S2_segformer_adamw_6e5_cos_best(FULL).pth"),
    "DeepLabV3+ (ResNet-50)-Balanced": ("DeepLabV3+", CHECKPOINTS_DIR / "D2_deeplab_adamw_3e4_cos_best(Balanced).pth"),
    "SegFormer (MiT-B2)-Balanced": ("SegFormer", CHECKPOINTS_DIR / "S3_segformer_adamw_2e4_cos_bs32_best(Balanced).pth"),
}


def ensure_weights(local_path: Path) -> Path:
    if local_path.exists():
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=local_path.name,
        local_dir=str(local_path.parent),
    )
    return Path(downloaded)


def load_sample_batch(folder_name: str) -> list[tuple[str, bytes]]:
    folder = SAMPLES_DIR / folder_name
    if not folder.exists():
        return []
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SAMPLE_EXTS
    )
    return [(p.name, p.read_bytes()) for p in files]


def clear_sample_batch():
    st.session_state["active_sample_batch"] = None


def gsd_from_zoom_lat(zoom: float, lat_deg: float) -> float:
    return 156543.03392 * math.cos(math.radians(lat_deg)) / (2 ** zoom)


@st.cache_resource(max_entries=1)
def get_model(arch: str, weights_path: str):
    return load_model(arch, weights_path)


@st.cache_data(show_spinner=False)
def run_base_inference(arch: str, weights_path: str, file_bytes: bytes):
    """Cache raw probabilities per (model, image) so threshold drags stay instant."""
    model = get_model(arch, weights_path)
    pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    out = predict_image(model, pil_img, gsd_native=0.10, threshold=0.50)
    return out["probs"], out["infer_ms"], pil_img.size


def format_time(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.1f} ms"


def build_result(name, file_bytes, probs, infer_ms, size, gsd_native, threshold):
    orig_w, orig_h = size
    img_np = np.array(Image.open(io.BytesIO(file_bytes)).convert("RGB"))

    mask = (probs >= threshold).astype(np.uint8)
    uncertainty = ((probs >= 0.30) & (probs <= 0.70)).astype(np.uint8)
    unc_px = int(uncertainty.sum())
    unc_ratio = float(uncertainty.mean())

    # Relative uncertainty: fraction of candidate (solar OR uncertain) pixels in doubt
    candidate_px = int(((mask == 1) | (uncertainty == 1)).sum())
    region_unc = unc_px / candidate_px if candidate_px > 0 else 0.0
    needs_review = (unc_px >= 25 and region_unc >= 0.25) or (unc_ratio > 0.02)

    if gsd_native is not None:
        gsd_x = gsd_native * (orig_w / 384.0)
        gsd_y = gsd_native * (orig_h / 384.0)
        area_m2 = int(mask.sum()) * gsd_x * gsd_y
        kwp_est = area_m2 * 0.19
    else:
        area_m2 = kwp_est = None

    mask_vis = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    mask_overlay = img_np.copy()
    mask_overlay[mask_vis == 1] = [0, 255, 0]
    blended_mask = cv2.addWeighted(img_np, 0.65, mask_overlay, 0.35, 0)

    unc_score = np.clip(1.0 - np.abs(probs - 0.5) * 2.0, 0.0, 1.0)
    unc_u8 = cv2.resize((unc_score * 255).astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(unc_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    return {
        "name": name,
        "img_np": img_np,
        "blended_mask": blended_mask,
        "heatmap_rgb": heatmap_rgb,
        "solar_pixels": int(mask_vis.sum()),
        "coverage_pct": float(mask_vis.mean()) * 100.0,
        "area_m2": area_m2,
        "kwp_est": kwp_est,
        "unc_ratio": unc_ratio,
        "region_unc": region_unc,
        "infer_
