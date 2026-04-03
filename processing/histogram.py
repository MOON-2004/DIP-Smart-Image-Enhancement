"""
processing/histogram.py
------------------------
Module for computing and displaying image histograms.

Techniques:
- Grayscale Histogram
- Color (RGB) Histogram
- Side-by-side Before/After Histogram Comparison

Author: DIP Lab 06
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


def compute_histogram(img):
    """
    Computes and plots the grayscale histogram of an image.

    DIP Concept:
        A histogram shows the frequency (count) of each intensity value (0–255).
        It helps analyze the brightness distribution of an image.
        A well-distributed histogram indicates good contrast.

    Input:
        img (numpy.ndarray): Input BGR image.

    Output:
        matplotlib.figure.Figure: The histogram figure.
    """
    # Convert image to grayscale for single-channel histogram
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # cv2.calcHist computes the histogram
    # [img], [0] = channel index, None = no mask, [256] = bins, [0,256] = range
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

    # Create matplotlib figure for display
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_facecolor('#1e1e2e')
    fig.patch.set_facecolor('#1e1e2e')

    ax.plot(hist, color='#89b4fa')
    ax.fill_between(range(256), hist.ravel(), alpha=0.4, color='#89b4fa')
    ax.set_title('Grayscale Histogram', color='white', fontsize=12)
    ax.set_xlabel('Pixel Intensity (0-255)', color='#cdd6f4')
    ax.set_ylabel('Frequency', color='#cdd6f4')
    ax.tick_params(colors='#cdd6f4')
    for spine in ax.spines.values():
        spine.set_edgecolor('#45475a')

    plt.tight_layout()
    return fig


def compute_color_histogram(img):
    """
    Computes and plots the color (RGB) histogram of an image.

    DIP Concept:
        A color histogram shows intensity distributions for each color channel
        (Red, Green, Blue) separately. It helps in understanding the color
        composition and balance of an image.

    Input:
        img (numpy.ndarray): Input BGR image (OpenCV format).

    Output:
        matplotlib.figure.Figure: The color histogram figure.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_facecolor('#1e1e2e')
    fig.patch.set_facecolor('#1e1e2e')

    # OpenCV stores images in BGR order: index 0=Blue, 1=Green, 2=Red
    colors = [('#f38ba8', 'Red'), ('#a6e3a1', 'Green'), ('#89b4fa', 'Blue')]
    bgr_indices = [2, 1, 0]  # Plot R, G, B in that order

    for color_hex, label, ch_idx in zip(
            [c[0] for c in colors], [c[1] for c in colors], bgr_indices):
        hist = cv2.calcHist([img], [ch_idx], None, [256], [0, 256])
        ax.plot(hist, color=color_hex, label=label, linewidth=1.5)

    ax.set_title('Color Histogram (RGB)', color='white', fontsize=12)
    ax.set_xlabel('Pixel Intensity (0-255)', color='#cdd6f4')
    ax.set_ylabel('Frequency', color='#cdd6f4')
    ax.tick_params(colors='#cdd6f4')
    ax.legend(facecolor='#313244', labelcolor='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#45475a')

    plt.tight_layout()
    return fig


def compare_histograms(original, processed):
    """
    Displays a side-by-side comparison of grayscale histograms
    before and after processing.

    DIP Concept:
        Comparing histograms helps evaluate the effect of image processing
        operations (e.g., equalization redistributes the histogram more evenly).

    Input:
        original  (numpy.ndarray): Original BGR image.
        processed (numpy.ndarray): Processed BGR image.

    Output:
        matplotlib.figure.Figure: Figure with two histograms side by side.
    """
    # Convert both images to grayscale for comparison
    gray_orig = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray_proc = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

    hist_orig = cv2.calcHist([gray_orig], [0], None, [256], [0, 256])
    hist_proc = cv2.calcHist([gray_proc], [0], None, [256], [0, 256])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor('#1e1e2e')

    # Before histogram
    ax1.set_facecolor('#1e1e2e')
    ax1.plot(hist_orig, color='#89b4fa')
    ax1.fill_between(range(256), hist_orig.ravel(), alpha=0.4, color='#89b4fa')
    ax1.set_title('Before Processing', color='white', fontsize=11)
    ax1.set_xlabel('Intensity', color='#cdd6f4')
    ax1.set_ylabel('Frequency', color='#cdd6f4')
    ax1.tick_params(colors='#cdd6f4')
    for spine in ax1.spines.values():
        spine.set_edgecolor('#45475a')

    # After histogram
    ax2.set_facecolor('#1e1e2e')
    ax2.plot(hist_proc, color='#a6e3a1')
    ax2.fill_between(range(256), hist_proc.ravel(), alpha=0.4, color='#a6e3a1')
    ax2.set_title('After Processing', color='white', fontsize=11)
    ax2.set_xlabel('Intensity', color='#cdd6f4')
    ax2.set_ylabel('Frequency', color='#cdd6f4')
    ax2.tick_params(colors='#cdd6f4')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#45475a')

    plt.tight_layout()
    return fig
