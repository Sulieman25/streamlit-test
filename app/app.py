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
        "infer_ms": infer_ms,
        "needs_review": needs_review,
    }


def render_batch_summary(results, has_gsd):
    avg_unc = float(np.mean([r["unc_ratio"] for r in results])) * 100.0
    total_ms = sum(r["infer_ms"] for r in results)
    flagged = sum(r["needs_review"] for r in results)

    st.subheader(f"Batch Summary ({len(results)} images)")
    m1, m2, m3, m4 = st.columns(4)
    if has_gsd:
        m1.metric("Total Solar Area", f"{sum(r['area_m2'] for r in results):.2f} m²")
        m2.metric("Total Capacity", f"{sum(r['kwp_est'] for r in results):.2f} kWp")
    else:
        m1.metric("Total Solar Pixels", f"{sum(r['solar_pixels'] for r in results):,}")
        m2.metric("Avg Coverage", f"{float(np.mean([r['coverage_pct'] for r in results])):.2f}%")
    m3.metric("Avg Uncertainty", f"{avg_unc:.2f}%")
    m4.metric("Total Time", format_time(total_ms))

    if flagged:
        st.warning(f"{flagged} of {len(results)} images flagged for human review.")
    else:
        st.success(f"All {len(results)} images show high-confidence predictions.")
    if not has_gsd:
        st.info("GSD is unknown — select a GSD source in the sidebar to compute m² and kWp.")

    rows = []
    for i, r in enumerate(results, start=1):
        base = {"#": i, "Image": r["name"]}
        extra = (
            {"Area (m²)": round(r["area_m2"], 2), "Capacity (kWp)": round(r["kwp_est"], 2)}
            if has_gsd
            else {"Solar Pixels": r["solar_pixels"], "Coverage (%)": round(r["coverage_pct"], 2)}
        )
        rows.append({
            **base,
            **extra,
            "Uncertainty (%)": round(r["unc_ratio"] * 100.0, 2),
            "Time (ms)": round(r["infer_ms"], 1),
            "Status": "Review" if r["needs_review"] else "High confidence",
        })

    with st.expander("Summary table", expanded=len(results) > 2):
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_single_image(r, has_gsd):
    c1, c2, c3 = st.columns(3)
    for col, label, img in (
        (c1, "Original Image", r["img_np"]),
        (c2, "Mask Overlay", r["blended_mask"]),
        (c3, "Uncertainty Map", r["heatmap_rgb"]),
    ):
        col.caption(label)
        col.image(img, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    if has_gsd:
        m1.metric("Solar Area", f"{r['area_m2']:.2f} m²")
        m2.metric("Est. Capacity", f"{r['kwp_est']:.2f} kWp")
    else:
        m1.metric("Solar Pixels", f"{r['solar_pixels']:,}")
        m2.metric("Image Coverage", f"{r['coverage_pct']:.2f}%")
    m3.metric("Uncertain Pixels", f"{r['unc_ratio'] * 100:.2f}%")
    m4.metric("Inference Time", format_time(r["infer_ms"]))

    if r["needs_review"]:
        st.warning("Human review recommended: elevated uncertainty detected.")
    elif r["solar_pixels"] == 0:
        st.info("No panels detected. This can be a miss.")
    else:
        st.success("Low uncertainty prediction.")


# --- Session State ---
st.session_state.setdefault("active_sample_batch", None)
st.session_state.setdefault("uploader_key", 0)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Controls")
    model_label = st.selectbox("Model Architecture", list(MODEL_OPTIONS.keys()))
    arch, weights_path = MODEL_OPTIONS[model_label]

    gsd_mode = st.selectbox(
        "Image Resolution (GSD)",
        ["Google (0.10 m/px)", "IGN (0.20 m/px)", "Zoom + Latitude", "Custom GSD", "Unknown (pixels only)"],
    )

    if gsd_mode == "Google (0.10 m/px)":
        gsd_native = 0.10
    elif gsd_mode == "IGN (0.20 m/px)":
        gsd_native = 0.20
    elif gsd_mode == "Zoom + Latitude":
        lat = st.number_input("Latitude (°)", -85.0, 85.0, 32.0, step=0.01, format="%.4f")
        zoom = st.number_input("Zoom Level", 1.0, 23.0, 20.0, step=0.5)
        gsd_native = gsd_from_zoom_lat(zoom, lat)
        st.caption(f"Computed GSD: `{gsd_native:.4f} m/px` (raw tiles / 100% browser zoom)")
    elif gsd_mode == "Custom GSD":
        gsd_native = st.number_input("Custom GSD (m/pixel)", 0.01, 2.0, 0.10, step=0.01, format="%.3f")
    else:
        gsd_native = None
        st.caption("Outputs mask, pixel count, and % coverage only.")

    threshold = st.slider("Confidence Threshold", 0.10, 0.90, 0.50, step=0.05)

    uploaded_files = st.file_uploader(
        "Upload Satellite / Aerial Images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_key']}",
        on_change=clear_sample_batch,
    )

    st.caption("Or load a sample batch:")
    b1, b2, b3 = st.columns(3)
    for col, (folder_name, label) in zip((b1, b2, b3), SAMPLE_BATCHES):
        if col.button(label, key=f"sample_btn_{folder_name}", use_container_width=True):
            st.session_state["active_sample_batch"] = folder_name
            st.session_state["uploader_key"] += 1
            st.rerun()

    if st.session_state["active_sample_batch"]:
        st.caption(f"Active batch: `{st.session_state['active_sample_batch']}`")

# --- Main App ---
active_batch = st.session_state["active_sample_batch"]

if active_batch:
    items = load_sample_batch(active_batch)
    if not items:
        st.warning(f"No PNG/JPG images found in `samples/{active_batch}`.")
        st.stop()
elif uploaded_files:
    items = [(uf.name, uf.getvalue()) for uf in uploaded_files]
else:
    st.info("Upload one or more top-down satellite images or pick a sample batch from the sidebar.")
    st.stop()

try:
    with st.spinner(f"Preparing {model_label}..."):
        resolved_weights = ensure_weights(weights_path)
except Exception as exc:
    st.error(f"Failed to download `{weights_path.name}` from `{HF_REPO_ID}`: {exc}")
    st.stop()

results = []
with st.spinner(f"Running {model_label} on {len(items)} image(s)..."):
    for name, file_bytes in items:
        probs, infer_ms, size = run_base_inference(arch, str(resolved_weights), file_bytes)
        results.append(build_result(name, file_bytes, probs, infer_ms, size, gsd_native, threshold))

has_gsd = gsd_native is not None
n = len(results)

if n == 1:
    render_single_image(results[0], has_gsd)
else:
    render_batch_summary(results, has_gsd)
    st.divider()
    for i, r in enumerate(results, start=1):
        stats = f"{r['area_m2']:.2f} m² | {r['kwp_est']:.2f} kWp" if has_gsd else f"{r['solar_pixels']:,} px ({r['coverage_pct']:.2f}%)"
        title = f"#{i} · {r['name']} — {stats}" + (" · Review" if r["needs_review"] else "")
        with st.expander(title, expanded=(n <= 3 or i == 1)):
            render_single_image(r, has_gsd)
