# Smart Image Enhancement & Analysis System
### Digital Image Processing — Lab 06 | BS Computer Science

---

## How to Run

**1. Install required libraries:**
```bash
pip install -r requirements.txt
```

**2. Run the application:**
```bash
python main.py
```

---

## Required Libraries

| Library | Purpose |
|---|---|
| `opencv-python` | Core image processing algorithms |
| `numpy` | Array and matrix operations |
| `Pillow` | Tkinter-compatible image display |
| `matplotlib` | Histogram plotting |
| `tkinter` | GUI framework (built into Python) |

---

## Project Structure

```
Lab06/
├── main.py                    ← Entry point
├── requirements.txt
├── README.md
│
├── gui/
│   ├── __init__.py
│   └── app.py                 ← Main Tkinter GUI window
│
├── processing/
│   ├── __init__.py
│   ├── enhancement.py         ← Equalization, Gamma, Negative, Contrast
│   ├── transformations.py     ← Rotate, Scale, Flip, Translate
│   ├── histogram.py           ← Gray, Color, Compare histograms
│   └── sampling.py            ← Downsample, Upsample, Bit-depth
│
├── utils/
│   ├── __init__.py
│   └── image_utils.py         ← Load, save, convert, display utilities
│
└── images/
    ├── input/                 ← Place input images here
    └── output/                ← Processed images saved here
```

---

## Features

### Image Loading
- Load JPG, PNG, BMP images
- Display original image in the center panel
- Show image metadata: width, height, channels, data type

### Histogram Analysis
- **Grayscale Histogram** — intensity frequency distribution
- **Color Histogram** — per-channel (R, G, B) distribution
- **Comparison Histogram** — before vs. after processing side-by-side

### Image Enhancement
| Operation | DIP Concept |
|---|---|
| Histogram Equalization | Redistributes intensities for better contrast |
| Gamma Correction | Power-law brightness adjustment (γ < 1 = brighter) |
| Negative Transform | Inverts all pixel intensities (255 − value) |
| Contrast Stretching | Linear normalization to full [0, 255] range |

### Image Transformations
| Operation | Description |
|---|---|
| Rotation | User-specified angle, affine transformation |
| Scale 0.5× | Halves image dimensions |
| Scale 2× | Doubles image dimensions |
| Flip Horizontal | Mirrors left ↔ right |
| Flip Vertical | Mirrors top ↔ bottom |
| Translation | Shifts image by user-specified (tx, ty) pixels |

### Sampling & Quantization
| Operation | Description |
|---|---|
| Downsample ÷2 | Reduces spatial resolution by half |
| Upsample ×2 | Doubles spatial resolution |
| 4-bit Depth | Reduces to 16 intensity levels |
| 2-bit Depth | Reduces to 4 intensity levels |

### Save Results
- Save processed image to `images/output/` in PNG, JPG, or BMP format

### Help Menu
- **Help → About Algorithms** — explains every DIP concept in simple terms
- **Help → About This Project** — project and library information

---

## DIP Concepts Explained

### Histogram
A histogram shows how many pixels exist at each intensity level (0–255).
A flat histogram indicates uniform contrast. A peaked histogram means low contrast.

### Histogram Equalization
Applies the Cumulative Distribution Function (CDF) to remap intensity values so
the resulting histogram is approximately uniform. Significantly improves contrast
in underexposed or overexposed images.

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
equalized = cv2.equalizeHist(gray)
```

### Gamma Correction
A power-law (non-linear) transformation used to control image brightness:

```
output = (input / 255) ^ gamma × 255
```

- `gamma < 1` → brightens
- `gamma > 1` → darkens

### Negative Transformation
Inverts pixel values to produce a photographic negative:

```
output = 255 - input
```

### Contrast Stretching
Linear normalization maps the existing intensity range to the full [0, 255]:

```
output = (input - min) / (max - min) × 255
```

### Quantization (Bit Depth)
Reduces the number of discrete intensity levels:

```
step = 256 / (2^bits)
output = (input // step) × step
```

| Bits | Levels | Visual Effect |
|---|---|---|
| 8 | 256 | Normal |
| 4 | 16 | Visible banding |
| 2 | 4 | Heavy posterization |

---

*Lab 06 — Digital Image Processing — BS Computer Science*
