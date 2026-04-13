# ComfyUI-PinkBlushOverlay

Webtoon-style pink airbrush overlay node for ComfyUI.

Simulates the post-processing technique where artists apply a soft pink color on an overlay layer with an airbrush tool. Automatically detects skin areas and applies pink blush.

## Features
- Anime/Realistic/Both skin detection modes
- Face detection with cheek blush targeting
- Photoshop-style overlay blending mode
- Adjustable body focus, face blush, highlight boost
- Optional mask input

## Installation
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/mingyu4537-creator/ComfyUI-PinkBlushOverlay.git
```

## Node
- **Pink Blush Overlay** — Category: `image/skin`

## Parameters
| Parameter | Default | Description |
|---|---|---|
| pink_hue | 340 | Pink color hue (300-360) |
| saturation | 0.4 | Color saturation |
| strength | 0.15 | Overall overlay strength |
| skin_mode | anime | Skin detection mode |
| body_focus | 0.7 | Body vs face intensity |
| face_blush | 0.3 | Cheek blush intensity |
| highlight_boost | 0.5 | Extra pink on highlights |
