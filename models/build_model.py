"""Model factory for the CFRP segmentation project.

Primary model: a U-Net decoder on top of an ImageNet-pretrained ResNet34 encoder
(via segmentation-models-pytorch). Transfer learning is used because we only have
2 source images (~549 patches) and a severely rare class, so a pretrained encoder
converges faster and generalizes better than training from scratch.

I/O contract (kept from the brief): input [B,3,512,512] -> output [B,4,512,512]
logits (no activation; apply softmax/argmax downstream).
"""

from __future__ import annotations

import segmentation_models_pytorch as smp

NUM_CLASSES = 4


def build_model(
    encoder_name: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    num_classes: int = NUM_CLASSES,
):
    """Create a U-Net with the given (pretrained) encoder. Returns raw logits."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,   # None => random init
        in_channels=in_channels,
        classes=num_classes,
        activation=None,                   # logits; loss/metrics take it from here
    )


def encoder_preprocessing_params(encoder_name: str = "resnet34", encoder_weights: str = "imagenet") -> dict:
    """Mean/std (and input range/space) the pretrained encoder expects.

    When using ImageNet weights, normalize inputs with these stats rather than the
    dataset's own mean/std, so the encoder sees the distribution it was trained on.
    """
    return smp.encoders.get_preprocessing_params(encoder_name, pretrained=encoder_weights)
