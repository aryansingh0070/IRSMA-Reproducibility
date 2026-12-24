"""Deterministic 2D photometric probes and controlled illumination-shift suite."""

from typing import Callable
import torch


def gamma_probe(img: torch.Tensor, gamma: float) -> torch.Tensor:
    """Apply gamma correction to (B, 3, H, W) tensor in [0, 1]."""
    return img.clamp(1e-6, 1.0).pow(gamma)


def exposure_probe(img: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply linear exposure scaling in [0, 1]."""
    return (img * scale).clamp(0.0, 1.0)


def linear_ramp_probe(img: torch.Tensor, direction: str = "lr", strength: float = 0.5) -> torch.Tensor:
    """Apply smooth directional illumination ramp across spatial axes."""
    _, _, h, w = img.shape
    if direction == "lr":
        ramp = torch.linspace(1.0 - strength, 1.0 + strength, w, device=img.device, dtype=img.dtype).view(1, 1, 1, w)
    elif direction == "tb":
        ramp = torch.linspace(1.0 - strength, 1.0 + strength, h, device=img.device, dtype=img.dtype).view(1, 1, h, 1)
    elif direction == "diag":
        rx = torch.linspace(-strength, strength, w, device=img.device, dtype=img.dtype).view(1, 1, 1, w)
        ry = torch.linspace(-strength, strength, h, device=img.device, dtype=img.dtype).view(1, 1, h, 1)
        ramp = 1.0 + 0.5 * (rx + ry)
    else:
        raise ValueError(f"Unknown ramp direction: {direction}")
    return (img * ramp).clamp(0.0, 1.0)


def build_probe_suite(suite_name: str = "standard_4") -> list[tuple[str, Callable[[torch.Tensor], torch.Tensor]]]:
    """Return deterministic photometric probe suite for calibration."""
    if suite_name == "gamma_only_2":
        return [
            ("gamma_0.6", lambda x: gamma_probe(x, 0.6)),
            ("gamma_1.4", lambda x: gamma_probe(x, 1.4)),
        ]
    if suite_name == "standard_4":
        return [
            ("gamma_0.6", lambda x: gamma_probe(x, 0.6)),
            ("gamma_1.4", lambda x: gamma_probe(x, 1.4)),
            ("exp_0.7", lambda x: exposure_probe(x, 0.7)),
            ("exp_1.3", lambda x: exposure_probe(x, 1.3)),
        ]
    if suite_name == "extended_6":
        return [
            ("gamma_0.6", lambda x: gamma_probe(x, 0.6)),
            ("gamma_1.4", lambda x: gamma_probe(x, 1.4)),
            ("exp_0.7", lambda x: exposure_probe(x, 0.7)),
            ("exp_1.3", lambda x: exposure_probe(x, 1.3)),
            ("ramp_lr", lambda x: linear_ramp_probe(x, "lr", 0.45)),
            ("ramp_tb", lambda x: linear_ramp_probe(x, "tb", 0.45)),
        ]
    raise ValueError(f"Unknown probe suite: {suite_name}")


def apply_test_illumination_shift(img: torch.Tensor, shift_type: str) -> torch.Tensor:
    """Controlled unseen illumination shifts for robustness evaluation."""
    if shift_type == "nominal":
        return img
    if shift_type == "dark_gamma":
        return gamma_probe(img, 1.8) * 0.75
    if shift_type == "bright_overexp":
        return exposure_probe(gamma_probe(img, 0.65), 1.35)
    if shift_type == "directional_grad":
        return linear_ramp_probe(img, "diag", 0.65)
    if shift_type == "low_contrast_dim":
        return (0.55 * img + 0.10).clamp(0.0, 1.0)
    raise ValueError(f"Unknown test shift: {shift_type}")
