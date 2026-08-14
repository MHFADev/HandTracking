# CyberNoir Camera - Hand Tracking AR Filters

Real-time hand tracking application with cyberpunk-style AR filters using MediaPipe Tasks API.

## Features

- **Hand Tracking**: MediaPipe Hand Landmarker (Tasks API v1.0.0)
- **11 Cyberpunk Filters**: Monochrome, Cyberpunk Neon, Matrix Rain, Thermal Vision, Glitch Art, Synthwave, Hologram, Pencil Sketch, Pixelate, Inverted, Steel
- **Gesture Controls**:
  - **Left Hand L-Shape**: Open/close filter menu
  - **Right Hand Swipe**: Scroll through filters
  - **Right Hand Pinch**: Select filter
- **Holographic UI**: Animated menu with scanline effects
- **Smooth Transitions**: Crossfade between filters

## Requirements

- Python 3.10+
- Windows 10/11 (tested)
- Webcam (built-in or phone via Phone Link/DroidCam)

## Installation

```bash
# Clone repository
git clone https://github.com/MHFADev/HandTracking
cd HandTracking

# Install dependencies
pip install -r requirements.txt
```

Or manually:
```bash
pip install opencv-python mediapipe numpy
```

## Usage

### Basic (built-in webcam)
```bash
python gabut.py
```

### With Phone Link / specific camera index
```bash
# Camera index 0 (built-in), 1 (Phone Link), etc.
# Edit CAMERA_INDEX in gabut.py line 20
CAMERA_INDEX = 0  # or 1, 2...
python gabut.py
```

## Controls

| Gesture | Action |
|---------|--------|
| Left Hand **L-Shape** (thumb + index extended, others folded) | Toggle filter menu |
| Right Hand **Swipe Left/Right** | Scroll filters |
| Right Hand **Pinch** (thumb + index tips together) | Select filter |
| `q` | Quit |
| `n` | Next filter (debug) |
| `p` | Previous filter (debug) |

## Filters

1. **MONOCHROME** - Grayscale
2. **CYBERPUNK NEON** - Cyan/magenta edge glow
3. **MATRIX RAIN** - Digital rain overlay
4. **THERMAL VISION** - Predator-style heatmap
5. **GLITCH ART** - Chromatic aberration
6. **SYNTHWAVE** - Retro grid
7. **HOLOGRAM** - Iridescent scanlines
8. **PENCIL SKETCH** - Artistic sketch
9. **PIXELATE** - Retro pixelation
10. **INVERTED** - Negative colors
11. **STEEL** - Metallic effect

## Model

Includes `hand_landmarker.task` - MediaPipe hand landmarker model (float16, 21 landmarks, 2 hands max).

## Troubleshooting

**Camera not found:**
- Check `CAMERA_INDEX` in `gabut.py` (line 20)
- Try 0 for built-in, 1 for Phone Link

**MediaPipe error:**
```bash
pip install --upgrade mediapipe
```

**Low FPS:**
- Lower `FRAME_WIDTH`/`FRAME_HEIGHT` in Config
- Ensure good lighting for hand detection

## License

MIT