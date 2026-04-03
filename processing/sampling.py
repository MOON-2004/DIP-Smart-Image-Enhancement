"""
processing/sampling.py
-----------------------
Module for image sampling and quantization operations.

Techniques:
- Downsampling (resize smaller)
- Upsampling (resize larger)
- Bit-depth Reduction (8-bit → 4-bit → 2-bit simulation)

Author: DIP Lab 06
"""

import cv2
import numpy as np


def downsample(img, factor=2):
    """
    Downsamples (shrinks) the image by reducing its resolution.

    DIP Concept:
        Downsampling reduces the number of pixels (spatial resolution) in
        the image. Each pixel in the output represents multiple pixels from
        the input. This reduces file size but can cause loss of detail.

        Formula: new size = (width / factor, height / factor)

    Input:
        img    (numpy.ndarray): Input BGR image.
        factor (int)          : Reduction factor (default 2 → half size).

    Output:
        numpy.ndarray: Downsampled image (smaller dimensions).
    """
    h, w = img.shape[:2]
    new_w = max(1, w // factor)
    new_h = max(1, h // factor)

    # INTER_AREA is best for shrinking — avoids aliasing artifacts
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return small


def upsample(img, factor=2):
    """
    Upsamples (enlarges) the image by increasing its resolution.

    DIP Concept:
        Upsampling increases the number of pixels using interpolation.
        The new pixels are estimated from neighboring values.
        This can make the image appear blurry or pixelated.

        Common interpolation: bilinear (INTER_LINEAR)

    Input:
        img    (numpy.ndarray): Input BGR image.
        factor (int)          : Enlargement factor (default 2 → double size).

    Output:
        numpy.ndarray: Upsampled image (larger dimensions).
    """
    h, w = img.shape[:2]
    new_w = w * factor
    new_h = h * factor

    # INTER_LINEAR provides smooth bilinear interpolation for upsampling
    large = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return large


def reduce_bit_depth(img, bits):
    """
    Reduces the bit depth of the image to simulate quantization.

    DIP Concept:
        Quantization maps the continuous range of intensity values to a
        smaller set of discrete levels. Reducing bit depth reduces the
        number of gray levels:
            - 8-bit: 256 levels  (normal)
            - 4-bit: 16 levels   (visible banding)
            - 2-bit: 4 levels    (heavy posterization)

        Formula: reduced = floor(pixel / step) * step
        where step = 256 / (2^bits)

    Input:
        img  (numpy.ndarray): Input BGR image.
        bits (int)          : Target bit depth (e.g., 4 or 2).

    Output:
        numpy.ndarray: Quantized image with reduced intensity levels.
    """
    # Compute step size based on number of bits
    # 8-bit → step=1 (no change), 4-bit → step=16, 2-bit → step=64
    levels = 2 ** bits          # Number of intensity levels
    step = 256 // levels        # Step size for each level

    # Quantize: floor division then multiply back — reduces precision
    # Bit depth reduction simulates quantization noise
    reduced = (img // step) * step
    return reduced.astype('uint8')
