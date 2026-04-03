"""
processing/transformations.py
------------------------------
Module for geometric image transformations used in Digital Image Processing.

Techniques:
- Rotation
- Scaling (0.5x and 2x)
- Flipping (horizontal and vertical)
- Translation

Author: DIP Lab 06
"""

import cv2
import numpy as np


def rotate_image(img, angle):
    """
    Rotates the image by a given angle around its center.

    DIP Concept:
        Rotation is a geometric transformation that repositions pixels using
        an affine rotation matrix M:
            M = [[cos(a), -sin(a), tx],
                 [sin(a),  cos(a), ty]]
        where (tx, ty) ensure the center stays fixed.

    Input:
        img   (numpy.ndarray): Input BGR image.
        angle (float)        : Rotation angle in degrees (positive = counter-clockwise).

    Output:
        numpy.ndarray: Rotated image (same size, borders filled with black).
    """
    h, w = img.shape[:2]

    # Compute the center of the image for rotation pivot
    center = (w // 2, h // 2)

    # Build the 2x3 affine rotation matrix using OpenCV
    # scale=1 means no scaling during rotation
    M = cv2.getRotationMatrix2D(center, angle, 1)

    # Apply the affine transformation (warpAffine) to rotate the image
    rotated = cv2.warpAffine(img, M, (w, h))
    return rotated


def scale_image(img, scale_factor):
    """
    Scales (resizes) the image by the given factor.

    DIP Concept:
        Scaling changes the spatial resolution of the image.
        - scale < 1 → downsampling (shrink)
        - scale > 1 → upsampling (enlarge)

        OpenCV uses bilinear interpolation by default for smooth results.

    Input:
        img          (numpy.ndarray): Input BGR image.
        scale_factor (float)        : Scaling factor (e.g., 0.5 or 2.0).

    Output:
        numpy.ndarray: Scaled image.
    """
    # Resize using relative scaling with fx and fy factors
    # INTER_LINEAR is bilinear interpolation — a good default
    scaled = cv2.resize(img, None, fx=scale_factor, fy=scale_factor,
                        interpolation=cv2.INTER_LINEAR)
    return scaled


def flip_image(img, flip_code):
    """
    Flips the image horizontally or vertically.

    DIP Concept:
        Flipping mirrors pixel positions:
        - Horizontal flip: pixel at (x, y) → (width-1-x, y)
        - Vertical flip:   pixel at (x, y) → (x, height-1-y)

    Input:
        img       (numpy.ndarray): Input BGR image.
        flip_code (int)          : 1 = horizontal, 0 = vertical, -1 = both.

    Output:
        numpy.ndarray: Flipped image.
    """
    # cv2.flip: flip_code=1 → horizontal, flip_code=0 → vertical
    flipped = cv2.flip(img, flip_code)
    return flipped


def translate_image(img, tx, ty):
    """
    Translates (shifts) the image by (tx, ty) pixels.

    DIP Concept:
        Translation is the simplest geometric transformation. It shifts all
        pixels by a fixed offset using an affine translation matrix:
            M = [[1, 0, tx],
                 [0, 1, ty]]

    Input:
        img (numpy.ndarray): Input BGR image.
        tx  (int)          : Horizontal shift in pixels (positive = right).
        ty  (int)          : Vertical shift in pixels (positive = down).

    Output:
        numpy.ndarray: Translated image (borders filled with black).
    """
    h, w = img.shape[:2]

    # Create a 2x3 affine translation matrix
    M = np.float32([[1, 0, tx],
                    [0, 1, ty]])

    # Apply translation using warpAffine
    translated = cv2.warpAffine(img, M, (w, h))
    return translated
