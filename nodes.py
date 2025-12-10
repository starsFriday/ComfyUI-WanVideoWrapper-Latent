from typing import Dict, List, Tuple

import logging

import torch
import torch.nn.functional as F


NODE_CLASS_MAPPINGS: Dict[str, type] = {}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {}

logger = logging.getLogger("ComfyUI.WanVideoLatentEnhancer")


def _flatten_samples(samples: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Converts Wan video latents to a 4D tensor suitable for spatial processing."""
    if samples.ndim == 5:
        batch, channels, frames, height, width = samples.shape
        flat = samples.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        meta = {
            "ndim": 5,
            "batch": batch,
            "channels": channels,
            "frames": frames,
            "height": height,
            "width": width,
        }
    elif samples.ndim == 4:
        batch, channels, height, width = samples.shape
        flat = samples
        meta = {
            "ndim": 4,
            "batch": batch,
            "channels": channels,
            "frames": 1,
            "height": height,
            "width": width,
        }
    else:
        raise ValueError("Expected LATENT tensor with 4 or 5 dimensions.")
    return flat.contiguous(), meta


def _restore_samples(samples: torch.Tensor, meta: Dict[str, int]) -> torch.Tensor:
    """Rebuilds the original Wan latent layout after processing."""
    if meta["ndim"] == 5:
        batch = meta["batch"]
        frames = meta["frames"]
        channels = meta["channels"]
        height = meta["height"]
        width = meta["width"]
        restored = samples.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)
    else:
        restored = samples
    return restored


def _temporal_blend(mask: torch.Tensor, meta: Dict[str, int], blend: float) -> torch.Tensor:
    """Smooths masks over time to reduce flicker in video latents."""
    if meta["ndim"] != 5 or blend <= 0.0:
        return mask

    batch = meta["batch"]
    channels = meta["channels"]
    frames = meta["frames"]
    height = meta["height"]
    width = meta["width"]

    mask_seq = mask.view(batch, frames, channels, height, width).permute(0, 2, 3, 4, 1)
    mask_seq = mask_seq.reshape(-1, 1, frames)

    kernel = torch.tensor([1.0, 2.0, 1.0], device=mask.device, dtype=mask.dtype)
    kernel = kernel / kernel.sum()
    smoothed = F.conv1d(mask_seq, kernel.view(1, 1, -1), padding=1)

    smoothed = smoothed.view(batch, channels, height, width, frames).permute(0, 4, 1, 2, 3)
    smoothed = smoothed.reshape_as(mask)

    return torch.lerp(mask, smoothed, blend)


def _locate_tensor_path(data) -> List[str] | None:
    """Find the first tensor reachable via the preferred latent keys."""
    if torch.is_tensor(data):
        return []
    if not isinstance(data, dict):
        return None

    queue: List[Tuple[List[str], object]] = [([], data)]
    preferred_keys = ("samples", "latents", "latent", "video")

    while queue:
        path, node = queue.pop(0)
        if torch.is_tensor(node):
            return path
        if not isinstance(node, dict):
            continue
        for key in preferred_keys:
            if key in node:
                queue.append((path + [key], node[key]))
    return None


def _get_by_path(data, path: List[str]):
    node = data
    for key in path:
        node = node[key]
    return node


def _set_by_path(data, path: List[str], value):
    if not path:
        return value
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return data


def _extract_sample_tensor(latent):
    """
    Returns (tensor, path, input_is_dict). If tensor can't be located, returns (None, None, flag)
    but still indicates whether the input was a dict so we can passthrough cleanly.
    """
    if torch.is_tensor(latent):
        return latent, [], False

    if not isinstance(latent, dict):
        logger.warning(
            "WanVideoLatentFrequencyEnhancer expected LATENT dict/tensor, got %s; data passed through unchanged.",
            type(latent).__name__,
        )
        return None, None, False

    path = _locate_tensor_path(latent)
    if path is None:
        logger.warning(
            "WanVideoLatentFrequencyEnhancer could not find a tensor under keys %s; passing data through unchanged.",
            ["samples", "latents", "latent"],
        )
        return None, None, True

    tensor = _get_by_path(latent, path)
    if not torch.is_tensor(tensor):
        logger.warning(
            "WanVideoLatentFrequencyEnhancer located path %s but it does not contain a tensor; skipping enhancement.",
            "->".join(path),
        )
        return None, None, True

    return tensor, path, True


def _ensure_channel_first(samples: torch.Tensor):
    """Convert channel-last video tensors to channel-first for processing."""
    orientation = {
        "ndim": samples.ndim,
        "channel_last": False,
    }

    if samples.ndim == 4 and samples.shape[-1] in (1, 3, 4):
        samples = samples.permute(3, 0, 1, 2)
        orientation["channel_last"] = True
    elif samples.ndim == 5 and samples.shape[-1] in (1, 3, 4):
        samples = samples.permute(0, 4, 1, 2, 3)
        orientation["channel_last"] = True
    return samples, orientation


def _restore_channel_orientation(samples: torch.Tensor, orientation):
    if orientation.get("channel_last"):
        if orientation["ndim"] == 4:
            samples = samples.permute(1, 2, 3, 0)
        elif orientation["ndim"] == 5:
            samples = samples.permute(0, 2, 3, 4, 1)
    return samples


def _gaussian_blur_per_channel(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """Applies spatial Gaussian blur independently on each latent channel."""
    if sigma <= 0.0:
        return tensor

    kernel_size = int(2 * round(3 * sigma) + 1)
    kernel_size = max(3, kernel_size | 1)  # ensure odd >= 3

    pad = kernel_size // 2
    coords = torch.arange(kernel_size, device=tensor.device, dtype=tensor.dtype) - pad
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, kernel_size, kernel_size)

    reshaped = tensor.reshape(-1, 1, tensor.shape[-2], tensor.shape[-1])
    blurred = F.conv2d(reshaped, kernel_2d, padding=pad)
    return blurred.view_as(tensor)


def _multi_scale_detail_boost(
    flat_samples: torch.Tensor,
    pyramid_base_blur: float,
    cascade_stages: int,
    stage_decay: float,
    detail_gain: float,
    energy_gate: float,
    gate_steepness: float,
    speckle_blur: float,
    detail_soft_clip: float,
    meta: Dict[str, int],
    interframe_mix: float,
) -> torch.Tensor:
    """Builds a Laplacian-style pyramid and boosts detail with temporal-aware masks."""

    current = flat_samples
    combined = torch.zeros_like(flat_samples)

    for level in range(cascade_stages):
        sigma = max(0.05, pyramid_base_blur * (2 ** level))
        blurred = _gaussian_blur_per_channel(current, sigma)
        detail = current - blurred

        if detail_soft_clip > 0:
            clip = detail_soft_clip
            detail = torch.tanh(detail / clip) * clip

        detection = _gaussian_blur_per_channel(detail, speckle_blur) if speckle_blur > 0 else detail
        energy = detection.abs()
        kernel_size = max(3, int(round(sigma * 4)) | 1)
        if kernel_size > 3:
            energy = F.avg_pool2d(energy, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

        energy_norm = energy / energy.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        mask = torch.sigmoid((energy_norm - energy_gate) * gate_steepness)
        mask = _temporal_blend(mask, meta, interframe_mix)

        gain = detail_gain * (stage_decay ** level)
        boost = gain - 1.0
        if boost != 0.0:
            combined = combined + detail * mask * boost
        current = blurred

    return flat_samples + combined


def enhance_latents(
    latent: Dict[str, torch.Tensor],
    detail_gain: float,
    pyramid_base_blur: float,
    energy_gate: float,
    gate_steepness: float,
    speckle_blur: float,
    detail_soft_clip: float,
    interframe_mix: float,
    cascade_stages: int,
    stage_decay: float,
    mean_restore: float,
    residual_mix: float,
) -> Dict[str, torch.Tensor]:
    """Core enhancer that keeps WanVideo metadata intact while boosting latent detail."""
    samples, tensor_path, input_is_dict = _extract_sample_tensor(latent)
    if samples is None:
        return latent

    original_dtype = samples.dtype
    device = samples.device

    work_samples, orientation = _ensure_channel_first(samples.to(dtype=torch.float32))
    flat_samples, meta = _flatten_samples(work_samples)

    enhanced_flat = _multi_scale_detail_boost(
        flat_samples=flat_samples,
        pyramid_base_blur=pyramid_base_blur,
        cascade_stages=cascade_stages,
        stage_decay=stage_decay,
        detail_gain=detail_gain,
        energy_gate=energy_gate,
        gate_steepness=gate_steepness,
        speckle_blur=speckle_blur,
        detail_soft_clip=detail_soft_clip,
        meta=meta,
        interframe_mix=interframe_mix,
    )

    if mean_restore > 0:
        orig_mean = flat_samples.mean(dim=(2, 3), keepdim=True)
        enh_mean = enhanced_flat.mean(dim=(2, 3), keepdim=True)
        enhanced_flat = enhanced_flat + (orig_mean - enh_mean) * mean_restore

    residual_mix = float(residual_mix)
    if residual_mix < 0:
        residual_mix = 0.0
    elif residual_mix > 1:
        residual_mix = 1.0
    enhanced_flat = torch.lerp(flat_samples, enhanced_flat, residual_mix)

    restored = _restore_samples(enhanced_flat, meta)
    restored = _restore_channel_orientation(restored, orientation).to(dtype=original_dtype, device=device)
    if input_is_dict:
        updated_latent = dict(latent)
        if tensor_path:
            _set_by_path(updated_latent, tensor_path, restored)
        if "samples" in updated_latent and (not tensor_path or tensor_path[-1] != "samples"):
            updated_latent["samples"] = restored
    else:
        updated_latent = {"samples": restored}

    return updated_latent


class WanVideoLatentFrequencyEnhancer:
    """
    Multi-scale spatial enhancer tailored for WanVideo latents.
    Builds a Laplacian-style pyramid, boosts masked details at each level,
    and applies temporal-aware masking before the Wan VAE decode step.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "detail_gain": ("FLOAT", {
                    "default": 1.12,
                    "min": 0.8,
                    "max": 2.5,
                    "step": 0.01,
                    "label": "Detail Gain"
                }),
                "pyramid_base_blur": ("FLOAT", {
                    "default": 3.0,
                    "min": 0.25,
                    "max": 20.0,
                    "step": 0.05,
                    "label": "Pyramid Base Blur"
                }),
                "energy_gate": ("FLOAT", {
                    "default": 0.04,
                    "min": 0.0,
                    "max": 0.4,
                    "step": 0.001,
                    "label": "Energy Gate"
                }),
                "gate_steepness": ("FLOAT", {
                    "default": 3.0,
                    "min": 0.5,
                    "max": 100.0,
                    "step": 0.1,
                    "label": "Gate Steepness"
                }),
                "speckle_blur": ("FLOAT", {
                    "default": 0.4,
                    "min": 0.0,
                    "max": 1.5,
                    "step": 0.01,
                    "label": "Speckle Blur"
                }),
                "interframe_mix": ("FLOAT", {
                    "default": 0.25,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "label": "Inter-frame Mix"
                }),
                "cascade_stages": ("INT", {
                    "default": 3,
                    "min": 1,
                    "max": 5,
                    "label": "Cascade Stages"
                }),
                "stage_decay": ("FLOAT", {
                    "default": 0.65,
                    "min": 0.2,
                    "max": 1.0,
                    "step": 0.01,
                    "label": "Stage Decay"
                }),
                "detail_soft_clip": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.01,
                    "label": "Detail Soft Clip"
                }),
                "mean_restore": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "label": "Mean Restore"
                }),
                "residual_mix": ("FLOAT", {
                    "default": 0.85,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "label": "Residual Mix"
                }),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("enhanced_latent",)
    FUNCTION = "enhance"
    CATEGORY = "WanVideoWrapper/latents"
    DESCRIPTION = "Multi-scale spatial latent enhancer tuned for WanVideo latents. Place before the WanVideo Decode node."

    @torch.inference_mode()
    def enhance(self, latent, detail_gain, pyramid_base_blur, energy_gate, gate_steepness, speckle_blur, interframe_mix, cascade_stages, stage_decay, detail_soft_clip, mean_restore, residual_mix):
        enhanced_latent = enhance_latents(
            latent,
            detail_gain=detail_gain,
            pyramid_base_blur=pyramid_base_blur,
            energy_gate=energy_gate,
            gate_steepness=gate_steepness,
            speckle_blur=speckle_blur,
            detail_soft_clip=detail_soft_clip,
            interframe_mix=interframe_mix,
            cascade_stages=cascade_stages,
            stage_decay=stage_decay,
            mean_restore=mean_restore,
            residual_mix=residual_mix,
        )
        return (enhanced_latent,)


NODE_CLASS_MAPPINGS["WanVideoLatentFrequencyEnhancer"] = WanVideoLatentFrequencyEnhancer
NODE_DISPLAY_NAME_MAPPINGS["WanVideoLatentFrequencyEnhancer"] = "WanVideo Latent Frequency Enhancer"
