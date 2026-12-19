import torch


class SegmentationMeter:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0

    @torch.no_grad()
    def update(self, logits, targets):
        preds = torch.sigmoid(logits.float()) >= self.threshold
        targs = targets >= 0.5
        self.tp += (preds & targs).sum().item()
        self.fp += (preds & ~targs).sum().item()
        self.fn += (~preds & targs).sum().item()

    def compute(self, eps=1e-7):
        iou = (self.tp + eps) / (self.tp + self.fp + self.fn + eps)
        dice = (2 * self.tp + eps) / (2 * self.tp + self.fp + self.fn + eps)
        precision = (self.tp + eps) / (self.tp + self.fp + eps)
        recall = (self.tp + eps) / (self.tp + self.fn + eps)
        return {
            "iou": iou,
            "dice": dice,
            "precision": precision,
            "recall": recall,
        }


def estimate_capacity_kwp(
    solar_pixels,
    native_gsd=0.10,
    orig_size=400,
    resized_size=384,
    power_density=0.19,
):
    """Convert predicted solar pixel count into area (m^2) and estimated peak capacity (kWp)."""
    gsd_resized = native_gsd * (orig_size / resized_size)
    area_m2 = solar_pixels * (gsd_resized ** 2)
    return area_m2, area_m2 * power_density
