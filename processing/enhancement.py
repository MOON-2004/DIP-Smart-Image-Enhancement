"""
processing/enhancement.py
--------------------------
Module for image enhancement techniques used in Digital Image Processing.

Techniques:
- Histogram Equalization
- Gamma Correction
- Negative Transformation
- Contrast Stretching (Normalization)

Author: DIP Lab 06
"""

import cv2
import numpy as np


def histogram_equalization(img):
    """
    Applies histogram equalization to improve image contrast.

    DIP Concept:
        Histogram equalization redistributes the intensity values of an image
        so that the histogram of the output image is approximately uniform.
        This enhances the global contrast, making features more visible.

    Input:
        img (numpy.ndarray): Input image (BGR or Grayscale).

    Output:
        numpy.ndarray: Equalized image (converted to BGR for display).
    """
    # Convert to grayscale for histogram equalization
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply OpenCV's built-in histogram equalization
    # cv2.equalizeHist works only on single-channel (grayscale) images
    equalized = cv2.equalizeHist(gray)

    # Convert back to BGR so it can be displayed consistently in the GUI
    return cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)


def gamma_correction(img, gamma=1.5):
    """
    Applies gamma correction to brighten or darken the image.

    DIP Concept:
        Gamma correction is a power-law (non-linear) operation:
            output = (input / 255) ^ gamma * 255

        - gamma < 1 → brightens the image
        - gamma > 1 → darkens the image
        - gamma = 1 → no change

    Input:
        img   (numpy.ndarray): Input BGR image.
        gamma (float)        : Gamma value (default 1.5).

    Output:
        numpy.ndarray: Gamma-corrected image.
    """
    # Normalize pixel values to [0, 1], apply power law, scale back to [0, 255]
    # Gamma correction controls brightness of the image
    gamma_corrected = np.array(255 * (img / 255) ** gamma, dtype='uint8')
    return gamma_corrected


def negative_transform(img):
    """
    Applies the negative (inversion) transformation to an image.

    DIP Concept:
        Negative transformation inverts the intensity of each pixel:
            output = 255 - input

        Used for enhancing white/gray details embedded in dark regions.

    Input:
        img (numpy.ndarray): Input BGR image.

    Output:
        numpy.ndarray: Negative of the input image.
    """
    # Negative transformation inverts intensity values
    # Dark pixels become bright, bright pixels become dark
    negative = 255 - img
    return negative


def contrast_stretching(img):
    """
    Applies contrast stretching (linear normalization) to the image.

    DIP Concept:
        Contrast stretching (min-max normalization) linearly scales the pixel
        intensities to span the full [0, 255] range:
            output = (input - min) / (max - min) * 255

        This is useful when the pixel values are clustered in a narrow range,
        causing a low-contrast appearance.

    Input:
        img (numpy.ndarray): Input BGR image.

    Output:
        numpy.ndarray: Contrast-stretched image.
    """
    # Find minimum and maximum pixel values
    img_min = img.min()
    img_max = img.max()

    # Avoid division by zero when all pixel values are the same
    if img_max == img_min:
        return img.copy()

    # Linearly stretch pixel values to full [0, 255] range
    # Contrast stretching (simple normalization) expands dynamic range
    stretched = (img - img_min) / (img_max - img_min) * 255
    return stretched.astype('uint8')
