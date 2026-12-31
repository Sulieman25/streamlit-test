import time
import numpy as np
import torch
import cv2
import segmentation_models_pytorch as smp
from PIL import Image

DEVICE = torch.device("cpu")  # Safe for laptop & free hosting


def load_model(arch: str, weights_path: str):
    if arch == "DeepLabV3+":
        model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1)
    elif arch == "SegFormer":
        model = smp.Segformer(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1)
    else:
        raise ValueError(f"Unsupported model architecture: {arch!r}")

    state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_image(model, pil_img: Image.Image, gsd_native: float, threshold: float = 0.5):
    orig_w, orig_h = pil_img.size
    img_np = np.array(pil_img.convert("RGB"))

    # 1. Preprocess (384x384 + ImageNet norm)
    resized = cv2.resize(img_np, (384, 384))
    x = resized.astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

    # 2. Inference + timing
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()  # shape: (384, 384)
    infer_ms = (time.perf_counter() - t0) * 1000

    # 3. Binary mask & Uncertainty zone (0.30 <= p <= 0.70)
    mask = (probs >= threshold).astype(np.uint8)
    uncertainty = ((probs >= 0.30) & (probs <= 0.70)).astype(np.uint8)
    unc_ratio = float(uncertainty.mean())  # fraction of uncertain pixels

    # 4. Physical Math: Pixels -> m^2 -> kWp
    gsd_resized = gsd_native * (400.0 / 384.0)  # adjust if your screenshot isn't 400px wide
    solar_pixels = int(mask.sum())
    area_m2 = solar_pixels * (gsd_resized ** 2)
    kwp_est = area_m2 * 0.19  # 0.19 kWp/m^2

    # 5. Upscale masks back to original image size for crisp overlay
    mask_vis = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    unc_vis = cv2.resize(uncertainty, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    return {
        "probs": probs,
        "mask": mask_vis,
        "uncertainty": unc_vis,
        "unc_ratio": unc_ratio,
        "area_m2": area_m2,
        "kwp_est": kwp_est,
        "infer_ms": infer_ms,
        "needs_review": unc_ratio > 0.02  # tweak this flag threshold
    }
