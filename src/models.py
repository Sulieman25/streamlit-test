import segmentation_models_pytorch as smp


def build_model(arch_name: str):
    if arch_name == "deeplabv3plus":
        return smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        )
    if arch_name == "segformer":
        return smp.Segformer(
            encoder_name="mit_b2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        )
    raise ValueError(f"Unknown architecture: {arch_name}")
