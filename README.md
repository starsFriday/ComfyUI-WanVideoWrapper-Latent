# ComfyUI-WanVideoWrapper-Latent

This project adds a “latent detail enhancement before VAE decode” node to WanVideoWrapper workflows. The node implements a multi-scale Laplacian pyramid directly in the spatial domain, isolates detail bands at different scales, builds adaptive energy masks, and smooths them across time so Wan video latents retain their metadata while gaining sharper structure with controlled noise.

https://github.com/user-attachments/assets/b26b23e1-a4bd-40a9-8937-df600df51b49

## Node Overview

<img width="1056" height="850" src="https://ai.static.ad2.cc/LATENT.png" />

| Node | Description |
| --- | --- |
| `WanVideo Latent Frequency Enhancer` | Accepts the WanVideoWrapper `LATENT` dictionary (metadata intact) and enhances or denoises latents before VAE decode using a Laplacian cascade. |

### Key Features
- Multi-scale Laplacian pyramid: extracts detail residuals per level and applies gain decay when accumulating them.
- Adaptive energy masking: locally normalized energy decides which regions are boosted.
- Temporal mask smoothing: reduces flicker across frames while keeping motion-sensitive regions responsive.
- Drop-in compatible with `WanVideoDecode`, `WanVideoEncode`, and other nodes that consume Wan latents.

## Parameters

- **Detail Gain**: Base multiplier for detail bands; >1.0 sharpens, 0.8–1.0 softens slightly.
- **Pyramid Base Blur**: Blur sigma for the first Laplacian level; higher values preserve more coarse structure.
- **Energy Gate**: Normalized energy threshold; larger values enhance only strong edges and suppress faint noise.
- **Gate Steepness**: Sigmoid slope that controls how abruptly the mask turns on.
- **Speckle Blur**: Extra blur applied to the detection branch to merge isolated speckles before thresholding.
- **Inter-frame Mix**: Weight for temporal smoothing (0 disables, 1 applies strong smoothing across frames).
- **Cascade Stages**: Number of pyramid stages; more stages capture larger spatial patterns at additional cost.
- **Stage Decay**: Gain decay applied per stage (0.2–1.0) so deeper stages can contribute less aggressively.
- **Detail Soft Clip**: Smoothly limits the per-scale residual before boosting (0 disables, lower values reduce contrast jumps).
- **Mean Restore**: Re-injects each latent’s original per-channel mean (0 disables, 1 fully restores) to avoid global gray veils.
- **Residual Mix**: Final blend between the original latent and the enhanced result (0 keeps the original, 1 applies the full enhancement).
- The node automatically walks through nested dictionaries (keys `samples/latents/latent`) so it stays compatible with WanVideo sampler utilities that wrap latents before decoding.

## Usage

1. Place the node right after `WanVideoSampler` (or any node that outputs Wan latents).
2. Connect `enhanced_latent` to `WanVideoDecode` or any downstream node that expects `LATENT`.
> Start with defaults. Increase `Detail Gain` for more sharpness, raise `Energy Gate` or `Inter-frame Mix` if artifacts appear. Lower `Detail Soft Clip` (e.g. 0.3–0.6) when contrast becomes too harsh.
> Use `Mean Restore`/`Residual Mix` to pull the result back toward the untouched latent whenever you notice gray veils or over-sharpening. If the incoming LATENT lacks a `samples` tensor (for example some utility nodes only forward decoded video), the enhancer falls back to a passthrough and logs a warning so the workflow keeps running.

## Layout

```
ComfyUI/custom_nodes/ComfyUI-WanVideoWrappe-Latent
├── README.md
├── __init__.py
└── nodes.py
```

Clone or copy the folder into `custom_nodes`, restart ComfyUI, and look under `WanVideoWrapper/latents` for the node.
