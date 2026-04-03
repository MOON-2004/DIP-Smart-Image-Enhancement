"""
utils/image_utils.py
---------------------
Utility functions for loading, saving, and converting images
between OpenCV (NumPy array) and PIL/Tkinter formats.

Author: DIP Lab 06
"""

import cv2
import numpy as np
from PIL import Image, ImageTk


def load_image(filepath):
    """
    Loads an image from disk using OpenCV.

    Input:
        filepath (str): Full path to the image file (JPG, PNG, BMP).

    Output:
        numpy.ndarray: Loaded BGR image, or None if loading fails.
    """
    img = cv2.imread(filepath)
    return img


def save_image(img, filepath):
    """
    Saves a processed image to disk using OpenCV.

    Input:
        img      (numpy.ndarray): BGR image to save.
        filepath (str)          : Destination file path.

    Output:
        bool: True if saved successfully, False otherwise.
    """
    result = cv2.imwrite(filepath, img)
    return result


def cv2_to_pil(img):
    """
    Converts an OpenCV BGR image to a PIL RGB Image.

    OpenCV stores pixels as BGR; PIL uses RGB order.
    This conversion is required before displaying via Tkinter.

    Input:
        img (numpy.ndarray): OpenCV BGR image.

    Output:
        PIL.Image.Image: RGB PIL image.
    """
    # cv2 uses BGR, PIL uses RGB — swap channels
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    return pil_image


def resize_for_display(img, max_width=450, max_height=380):
    """
    Resizes an image to fit within the display panel while keeping aspect ratio.

    This does NOT modify the processed image — only the displayed thumbnail.

    Input:
        img        (numpy.ndarray): Input BGR image.
        max_width  (int)          : Maximum display width in pixels.
        max_height (int)          : Maximum display height in pixels.

    Output:
        numpy.ndarray: Resized image for display only.
    """
    h, w = img.shape[:2]

    # Calculate scale to fit within the box while preserving aspect ratio
    scale = min(max_width / w, max_height / h, 1.0)

    # Only downscale — don't upscale small images to avoid distortion
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return img


def get_image_info(img):
    """
    Extracts basic metadata from a loaded image.

    Input:
        img (numpy.ndarray): Input BGR image.

    Output:
        dict: Dictionary with keys: width, height, channels, dtype.
    """
    h, w = img.shape[:2]
    channels = img.shape[2] if img.ndim == 3 else 1
    return {
        "width": w,
        "height": h,
        "channels": channels,
        "dtype": str(img.dtype)
    }


def numpy_to_imagetk(img, max_width=450, max_height=380):
    """
    Converts a NumPy BGR image to a Tkinter-compatible PhotoImage.

    This is used to display images inside a Tkinter Label or Canvas widget.

    Input:
        img        (numpy.ndarray): OpenCV BGR image.
        max_width  (int)          : Max display width.
        max_height (int)          : Max display height.

    Output:
        ImageTk.PhotoImage: Tkinter-compatible image object.
    """
    # Resize for display (keeps aspect ratio)
    display_img = resize_for_display(img, max_width, max_height)

    # Convert BGR → RGB PIL image
    pil_image = cv2_to_pil(display_img)

    # Wrap in ImageTk for Tkinter
    tk_image = ImageTk.PhotoImage(pil_image)
    return tk_image
