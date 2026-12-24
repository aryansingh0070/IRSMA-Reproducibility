"""Frozen DINOv2-ViT-S/14 feature extractor for Apple Silicon MPS / CPU."""

from typing import Sequence
import torch
import torch.nn as nn
import timm


class DINOv2FeatureExtractor(nn.Module):
    """Extracts spatial patch tokens from specified 1-indexed transformer blocks."""

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        input_size: int = 336,
        layers_1_indexed: Sequence[int] = (3, 6, 9, 12),
        aggregation: str = "mean",
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=input_size,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.input_size = input_size
        self.patch_size = 14
        self.grid_size = input_size // self.patch_size
        self.layers_0_indexed = [idx - 1 for idx in layers_1_indexed]
        self.aggregation = aggregation
        self.num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 1)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns spatial features of shape (B, H, W, D)."""
        feats = self.model.forward_intermediates(
            x,
            indices=self.layers_0_indexed,
            return_prefix_tokens=False,
            intermediates_only=True,
            output_fmt="NCHW",
        )
        if self.aggregation == "mean":
            stacked = torch.stack(feats, dim=0).mean(dim=0)  # (B, D, H, W)
        elif self.aggregation == "concat":
            stacked = torch.cat(feats, dim=1)  # (B, L*D, H, W)
        else:
            raise ValueError(f"Unsupported aggregation: {self.aggregation}")
        return stacked.permute(0, 2, 3, 1).contiguous()  # (B, H, W, D)
