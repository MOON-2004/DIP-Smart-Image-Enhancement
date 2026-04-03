"""
gui/app.py
-----------
Main application window for the Smart Image Enhancement & Analysis System.

GUI Layout:
    LEFT PANEL   → Buttons: Load, Save, all processing operations
    CENTER PANEL → Original image display + image info
    RIGHT PANEL  → Processed image display
    BOTTOM BAR   → Status messages

Author: DIP Lab 06
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import cv2
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Add the project root to sys.path so imports work from anywhere
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from processing.enhancement import (
    histogram_equalization, gamma_correction,
    negative_transform, contrast_stretching
)
from processing.transformations import (
    rotate_image, scale_image, flip_image, translate_image
)
from processing.histogram import (
    compute_histogram, compute_color_histogram, compare_histograms
)
from processing.sampling import downsample, upsample, reduce_bit_depth
from utils.image_utils import (
    load_image, save_image, numpy_to_imagetk, get_image_info
)


# ─────────────────────────────────────────────────────────────────────────────
# Color palette — simple dark theme
# ─────────────────────────────────────────────────────────────────────────────
BG_DARK     = "#1e1e2e"
BG_PANEL    = "#181825"
BG_SECTION  = "#313244"
ACCENT      = "#89b4fa"
ACCENT2     = "#a6e3a1"
ACCENT3     = "#f38ba8"
TEXT_MAIN   = "#cdd6f4"
TEXT_DIM    = "#6c7086"
BTN_BG      = "#313244"
BTN_HOVER   = "#45475a"
BTN_TEXT    = "#cdd6f4"


class ImageApp:
    """
    Main application class that builds and manages the Tkinter GUI.
    Holds the original and processed images and dispatches processing calls.
    """

    def __init__(self, root):
        """
        Initialises the application window, state variables, and all widgets.

        Input:
            root (tk.Tk): The root Tkinter window.
        """
        self.root = root
        self.root.title("Smart Image Enhancement & Analysis System — DIP Lab 06")
        self.root.geometry("1280x780")
        self.root.minsize(1100, 680)
        self.root.configure(bg=BG_DARK)

        # ── State ─────────────────────────────────────────────────────────────
        self.original_image  = None   # numpy BGR — never modified after load
        self.processed_image = None   # numpy BGR — result of last operation
        self.current_filepath = ""

        # ── Build UI ──────────────────────────────────────────────────────────
        self._build_menu()
        self._build_title_bar()
        self._build_main_layout()
        self._build_status_bar()

        self.set_status("Welcome! Load an image to begin.", color=ACCENT)

    # ═════════════════════════════════════════════════════════════════════════
    #  MENU BAR
    # ═════════════════════════════════════════════════════════════════════════

    def _build_menu(self):
        """Creates the top menu bar with File and Help menus."""
        menubar = tk.Menu(self.root, bg=BG_PANEL, fg=TEXT_MAIN,
                          activebackground=BG_SECTION, activeforeground=ACCENT,
                          relief="flat")

        # File menu
        file_menu = tk.Menu(menubar, tearoff=0, bg=BG_PANEL, fg=TEXT_MAIN,
                            activebackground=BG_SECTION, activeforeground=ACCENT)
        file_menu.add_command(label="Load Image",  command=self.load_image)
        file_menu.add_command(label="Save Result", command=self.save_image)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        menubar.add_cascade(label="File", menu=file_menu)

        # Help menu — Viva preparation explanations
        help_menu = tk.Menu(menubar, tearoff=0, bg=BG_PANEL, fg=TEXT_MAIN,
                            activebackground=BG_SECTION, activeforeground=ACCENT)
        help_menu.add_command(label="About Algorithms", command=self._show_algorithm_help)
        help_menu.add_command(label="About This Project", command=self._show_about)
        menubar.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menubar)

    # ═════════════════════════════════════════════════════════════════════════
    #  TITLE BAR
    # ═════════════════════════════════════════════════════════════════════════

    def _build_title_bar(self):
        """Creates the decorative title bar at the top of the window."""
        title_frame = tk.Frame(self.root, bg=BG_PANEL, height=50)
        title_frame.pack(fill=tk.X, side=tk.TOP)
        title_frame.pack_propagate(False)

        tk.Label(
            title_frame,
            text="🖼  Smart Image Enhancement & Analysis System",
            font=("Segoe UI", 14, "bold"),
            bg=BG_PANEL, fg=ACCENT
        ).pack(side=tk.LEFT, padx=16, pady=10)

        tk.Label(
            title_frame,
            text="DIP — Lab 06",
            font=("Segoe UI", 10),
            bg=BG_PANEL, fg=TEXT_DIM
        ).pack(side=tk.RIGHT, padx=16, pady=10)

    # ═════════════════════════════════════════════════════════════════════════
    #  MAIN 3-COLUMN LAYOUT
    # ═════════════════════════════════════════════════════════════════════════

    def _build_main_layout(self):
        """Creates the three-panel layout (left controls / center / right)."""
        # Outer container
        container = tk.Frame(self.root, bg=BG_DARK)
        container.pack(fill=tk.BOTH, expand=True, padx=6, pady=(4, 0))

        # LEFT: control panel
        left = tk.Frame(container, bg=BG_PANEL, width=210)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 4), pady=4)
        left.pack_propagate(False)
        self._build_left_panel(left)

        # CENTER: original image
        center = tk.Frame(container, bg=BG_PANEL)
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=4)
        self._build_image_panel(center, "Original Image", is_original=True)

        # RIGHT: processed image
        right = tk.Frame(container, bg=BG_PANEL)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0), pady=4)
        self._build_image_panel(right, "Processed Image", is_original=False)

    # ─────────────────────────────────────────────────────────────────────────
    #  LEFT PANEL — buttons
    # ─────────────────────────────────────────────────────────────────────────

    def _build_left_panel(self, parent):
        """Builds all control buttons in the left panel."""

        # Scrollable frame to handle many buttons
        canvas = tk.Canvas(parent, bg=BG_PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        inner = tk.Frame(canvas, bg=BG_PANEL)
        canvas_window = canvas.create_window((0, 0), window=inner, anchor="nw")

        def on_frame_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_canvas_configure(event):
            canvas.itemconfig(canvas_window, width=event.width)

        inner.bind("<Configure>", on_frame_configure)
        canvas.bind("<Configure>", on_canvas_configure)

        # Mouse wheel scroll
        def on_mousewheel(event):
            canvas.yview_scroll(-1 * (event.delta // 120), "units")
        canvas.bind_all("<MouseWheel>", on_mousewheel)

        pad = {"padx": 8, "pady": 3, "fill": tk.X}

        # ── File IO ───────────────────────────────────────────────────────────
        self._section_label(inner, "📁  File")
        self._btn(inner, "Load Image",  self.load_image,  ACCENT).pack(**pad)
        self._btn(inner, "Save Result", self.save_image,  ACCENT2).pack(**pad)

        # ── Image Info ────────────────────────────────────────────────────────
        self._section_label(inner, "ℹ  Image Info")
        info_frame = tk.Frame(inner, bg=BG_SECTION, padx=6, pady=6)
        info_frame.pack(fill=tk.X, padx=8, pady=3)
        self.lbl_width    = self._info_row(info_frame, "Width",    "—")
        self.lbl_height   = self._info_row(info_frame, "Height",   "—")
        self.lbl_channels = self._info_row(info_frame, "Channels", "—")
        self.lbl_dtype    = self._info_row(info_frame, "Dtype",    "—")

        # ── Histogram ─────────────────────────────────────────────────────────
        self._section_label(inner, "📊  Histogram")
        self._btn(inner, "Gray Histogram",  self.show_gray_histogram).pack(**pad)
        self._btn(inner, "Color Histogram", self.show_color_histogram).pack(**pad)
        self._btn(inner, "Compare Histograms", self.show_compare_histogram).pack(**pad)

        # ── Enhancement ───────────────────────────────────────────────────────
        self._section_label(inner, "✨  Enhancement")
        self._btn(inner, "Histogram Equalization", self.apply_equalization).pack(**pad)
        self._btn(inner, "Gamma Correction", self.apply_gamma).pack(**pad)
        self._btn(inner, "Negative Transform", self.apply_negative).pack(**pad)
        self._btn(inner, "Contrast Stretching", self.apply_contrast_stretch).pack(**pad)

        # ── Transformations ───────────────────────────────────────────────────
        self._section_label(inner, "🔄  Transformations")
        self._btn(inner, "Rotate",          self.apply_rotate).pack(**pad)
        self._btn(inner, "Scale 0.5×",      self.apply_scale_half).pack(**pad)
        self._btn(inner, "Scale 2×",        self.apply_scale_double).pack(**pad)
        self._btn(inner, "Flip Horizontal", self.apply_flip_h).pack(**pad)
        self._btn(inner, "Flip Vertical",   self.apply_flip_v).pack(**pad)
        self._btn(inner, "Translate",       self.apply_translate).pack(**pad)

        # ── Sampling & Quantization ───────────────────────────────────────────
        self._section_label(inner, "🔢  Sampling & Quantization")
        self._btn(inner, "Downsample (÷2)", self.apply_downsample).pack(**pad)
        self._btn(inner, "Upsample (×2)",   self.apply_upsample).pack(**pad)
        self._btn(inner, "4-bit Depth",     self.apply_4bit).pack(**pad)
        self._btn(inner, "2-bit Depth",     self.apply_2bit).pack(**pad)

        # ── Reset ─────────────────────────────────────────────────────────────
        self._section_label(inner, "🔁  Reset")
        self._btn(inner, "Reset to Original",
                  self.reset_to_original, ACCENT3).pack(**pad)

    # ─────────────────────────────────────────────────────────────────────────
    #  CENTER / RIGHT IMAGE PANELS
    # ─────────────────────────────────────────────────────────────────────────

    def _build_image_panel(self, parent, title, is_original):
        """
        Builds an image display panel with a title label and an image canvas.

        Input:
            parent      (tk.Frame): Parent widget.
            title       (str)     : Panel heading text.
            is_original (bool)    : True → store label ref as original; else processed.
        """
        # Panel header
        header = tk.Frame(parent, bg=BG_SECTION, height=32)
        header.pack(fill=tk.X, padx=6, pady=(6, 0))
        header.pack_propagate(False)
        tk.Label(header, text=title, font=("Segoe UI", 10, "bold"),
                 bg=BG_SECTION, fg=ACCENT).pack(side=tk.LEFT, padx=10, pady=6)

        # Image display label (centred inside a dark frame)
        img_frame = tk.Frame(parent, bg="#11111b", bd=1, relief="solid")
        img_frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        lbl = tk.Label(img_frame, bg="#11111b",
                        text="No image loaded", fg=TEXT_DIM,
                        font=("Segoe UI", 10))
        lbl.pack(expand=True)

        if is_original:
            self.lbl_original = lbl
        else:
            self.lbl_processed = lbl

    # ─────────────────────────────────────────────────────────────────────────
    #  STATUS BAR
    # ─────────────────────────────────────────────────────────────────────────

    def _build_status_bar(self):
        """Creates the status bar at the bottom of the window."""
        status_frame = tk.Frame(self.root, bg=BG_PANEL, height=28)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)

        self.status_var = tk.StringVar(value="Ready")
        tk.Label(
            status_frame,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            bg=BG_PANEL, fg=ACCENT2,
            anchor="w", padx=12
        ).pack(fill=tk.X, expand=True)

    # ─────────────────────────────────────────────────────────────────────────
    #  HELPER WIDGET BUILDERS
    # ─────────────────────────────────────────────────────────────────────────

    def _section_label(self, parent, text):
        """Renders a section header label in the left panel."""
        # Note: pady tuple must go in pack(), NOT in the Label constructor
        tk.Label(
            parent, text=text,
            font=("Segoe UI", 9, "bold"),
            bg=BG_PANEL, fg=ACCENT,
            anchor="w", padx=8
        ).pack(fill=tk.X, pady=(10, 2))

        # Thin separator line
        sep = tk.Frame(parent, bg=BG_SECTION, height=1)
        sep.pack(fill=tk.X, padx=8, pady=(0, 3))

    def _btn(self, parent, text, command, color=None):
        """
        Creates a styled Tkinter button with hover effects.

        Input:
            parent  (tk.Widget): Parent container.
            text    (str)      : Button label.
            command (callable) : Callback when clicked.
            color   (str)      : Optional text color override.

        Output:
            tk.Button: The created button widget.
        """
        fg = color if color else BTN_TEXT
        btn = tk.Button(
            parent, text=text, command=command,
            bg=BTN_BG, fg=fg, activebackground=BTN_HOVER,
            activeforeground=fg, relief="flat",
            font=("Segoe UI", 9), cursor="hand2",
            bd=0, pady=5
        )

        # Hover effect
        btn.bind("<Enter>", lambda e: btn.config(bg=BTN_HOVER))
        btn.bind("<Leave>", lambda e: btn.config(bg=BTN_BG))
        return btn

    def _info_row(self, parent, label, default):
        """Creates a key-value info row inside the Image Info block."""
        row = tk.Frame(parent, bg=BG_SECTION)
        row.pack(fill=tk.X, pady=1)
        tk.Label(row, text=label + ":", font=("Segoe UI", 8),
                 bg=BG_SECTION, fg=TEXT_DIM, width=9, anchor="w").pack(side=tk.LEFT)
        var = tk.StringVar(value=default)
        tk.Label(row, textvariable=var, font=("Segoe UI", 8, "bold"),
                 bg=BG_SECTION, fg=TEXT_MAIN, anchor="w").pack(side=tk.LEFT)
        return var

    # ═════════════════════════════════════════════════════════════════════════
    #  STATUS MESSAGE
    # ═════════════════════════════════════════════════════════════════════════

    def set_status(self, message, color=None):
        """
        Updates the status bar with a message.

        Input:
            message (str): Status text to display.
            color   (str): Optional color override.
        """
        self.status_var.set(f"  ⬤  {message}")

    # ═════════════════════════════════════════════════════════════════════════
    #  IMAGE DISPLAY HELPERS
    # ═════════════════════════════════════════════════════════════════════════

    def _display_image(self, img, label_widget):
        """
        Converts an OpenCV image and displays it in a Tkinter label.

        Input:
            img          (numpy.ndarray): BGR image to display.
            label_widget (tk.Label)     : Target Tkinter label widget.
        """
        tk_img = numpy_to_imagetk(img, max_width=450, max_height=380)
        label_widget.configure(image=tk_img, text="")
        # Keep a reference to prevent garbage collection
        label_widget.image = tk_img

    def _update_info_panel(self, img):
        """Updates the image info fields after loading."""
        info = get_image_info(img)
        self.lbl_width.set(f'{info["width"]} px')
        self.lbl_height.set(f'{info["height"]} px')
        self.lbl_channels.set(str(info["channels"]))
        self.lbl_dtype.set(info["dtype"])

    # ═════════════════════════════════════════════════════════════════════════
    #  FILE OPERATIONS
    # ═════════════════════════════════════════════════════════════════════════

    def load_image(self):
        """
        Opens a file dialog to let the user choose an image,
        then loads it and displays it in the Original panel.
        """
        filepath = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All Files", "*.*")
            ],
            initialdir=os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "images", "input"
            )
        )

        if not filepath:
            return  # User cancelled

        img = load_image(filepath)
        if img is None:
            messagebox.showerror("Load Error",
                                 f"Failed to load image:\n{filepath}\n\n"
                                 "Make sure the file is a valid image.")
            return

        self.original_image   = img
        self.processed_image  = img.copy()
        self.current_filepath = filepath

        self._display_image(img, self.lbl_original)
        self._display_image(img, self.lbl_processed)
        self._update_info_panel(img)

        filename = os.path.basename(filepath)
        self.set_status(f"Loaded: {filename}  "
                        f"({img.shape[1]}×{img.shape[0]} px)")

    def save_image(self):
        """
        Opens a save dialog and writes the processed image to disk.
        Warns the user if no processed image is available.
        """
        if self.processed_image is None:
            messagebox.showwarning("No Image",
                                   "No processed image to save.\n"
                                   "Please load and process an image first.")
            return

        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "images", "output"
        )
        os.makedirs(output_dir, exist_ok=True)

        filepath = filedialog.asksaveasfilename(
            title="Save Processed Image",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")],
            initialdir=output_dir
        )

        if not filepath:
            return

        success = save_image(self.processed_image, filepath)
        if success:
            self.set_status(f"Saved: {os.path.basename(filepath)}", color=ACCENT2)
        else:
            messagebox.showerror("Save Error", "Failed to save the image.")

    # ═════════════════════════════════════════════════════════════════════════
    #  GUARD — check image loaded
    # ═════════════════════════════════════════════════════════════════════════

    def _require_image(self):
        """
        Checks if an image is loaded. Shows a warning if not.

        Output:
            bool: True if image is available, False otherwise.
        """
        if self.original_image is None:
            messagebox.showwarning("No Image",
                                   "Please load an image first.")
            return False
        return True

    # ═════════════════════════════════════════════════════════════════════════
    #  HISTOGRAM OPERATIONS
    # ═════════════════════════════════════════════════════════════════════════

    def _show_histogram_window(self, fig, title):
        """
        Opens a new Tkinter Toplevel window and embeds a matplotlib figure.

        Input:
            fig   (Figure): Matplotlib figure to display.
            title (str)   : Window title.
        """
        win = tk.Toplevel(self.root)
        win.title(title)
        win.configure(bg=BG_DARK)
        win.resizable(False, False)

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        tk.Button(win, text="Close", command=win.destroy,
                  bg=BTN_BG, fg=BTN_TEXT, relief="flat",
                  font=("Segoe UI", 9), padx=20, pady=4).pack(pady=(0, 10))

    def show_gray_histogram(self):
        """Computes and displays the grayscale histogram of the original image."""
        if not self._require_image():
            return
        try:
            fig = compute_histogram(self.original_image)
            self._show_histogram_window(fig, "Grayscale Histogram")
            self.set_status("Showing grayscale histogram.")
        except Exception as e:
            messagebox.showerror("Histogram Error", str(e))

    def show_color_histogram(self):
        """Computes and displays the RGB color histogram of the original image."""
        if not self._require_image():
            return
        try:
            fig = compute_color_histogram(self.original_image)
            self._show_histogram_window(fig, "Color Histogram")
            self.set_status("Showing color (RGB) histogram.")
        except Exception as e:
            messagebox.showerror("Histogram Error", str(e))

    def show_compare_histogram(self):
        """Shows side-by-side histograms of original and processed image."""
        if not self._require_image():
            return
        if self.processed_image is None:
            messagebox.showwarning("No Processed Image",
                                   "Apply a processing operation first.")
            return
        try:
            fig = compare_histograms(self.original_image, self.processed_image)
            self._show_histogram_window(fig, "Histogram Comparison: Before vs After")
            self.set_status("Showing histogram comparison.")
        except Exception as e:
            messagebox.showerror("Histogram Error", str(e))

    # ═════════════════════════════════════════════════════════════════════════
    #  INTERNAL: apply result helper
    # ═════════════════════════════════════════════════════════════════════════

    def _apply_result(self, result_img, operation_name):
        """
        Stores the processing result and updates the Processed panel.

        Input:
            result_img     (numpy.ndarray): Processed BGR image.
            operation_name (str)          : Label shown in the status bar.
        """
        self.processed_image = result_img
        self._display_image(result_img, self.lbl_processed)
        self.set_status(f"Applied: {operation_name}")

    # ═════════════════════════════════════════════════════════════════════════
    #  ENHANCEMENT OPERATIONS
    # ═════════════════════════════════════════════════════════════════════════

    def apply_equalization(self):
        """Applies histogram equalization to improve global contrast."""
        if not self._require_image():
            return
        try:
            # Histogram equalization improves contrast by redistributing intensities
            result = histogram_equalization(self.original_image)
            self._apply_result(result, "Histogram Equalization")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_gamma(self):
        """Asks the user for a gamma value and applies gamma correction."""
        if not self._require_image():
            return
        try:
            val = simpledialog.askfloat(
                "Gamma Correction",
                "Enter gamma value:\n"
                "  < 1.0 → brighten\n"
                "  > 1.0 → darken\n"
                "  = 1.0 → no change",
                initialvalue=1.5, minvalue=0.1, maxvalue=10.0
            )
            if val is None:
                return  # Cancelled

            # Gamma correction controls brightness of the image
            result = gamma_correction(self.original_image, gamma=val)
            self._apply_result(result, f"Gamma Correction (γ={val})")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_negative(self):
        """Applies negative transformation (intensity inversion)."""
        if not self._require_image():
            return
        try:
            # Negative transformation inverts intensity values
            result = negative_transform(self.original_image)
            self._apply_result(result, "Negative Transform")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_contrast_stretch(self):
        """Applies contrast stretching (linear normalization)."""
        if not self._require_image():
            return
        try:
            result = contrast_stretching(self.original_image)
            self._apply_result(result, "Contrast Stretching")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ═════════════════════════════════════════════════════════════════════════
    #  TRANSFORMATION OPERATIONS
    # ═════════════════════════════════════════════════════════════════════════

    def apply_rotate(self):
        """Asks user for angle and rotates the current processed image."""
        if not self._require_image():
            return
        try:
            angle = simpledialog.askfloat(
                "Rotate Image",
                "Enter rotation angle in degrees:\n"
                "(Positive = counter-clockwise)",
                initialvalue=45.0
            )
            if angle is None:
                return  # Cancelled

            result = rotate_image(self.original_image, angle)
            self._apply_result(result, f"Rotation ({angle}°)")
        except Exception as e:
            messagebox.showerror("Rotation Error", str(e))

    def apply_scale_half(self):
        """Scales image to 0.5× (downscale)."""
        if not self._require_image():
            return
        try:
            result = scale_image(self.original_image, 0.5)
            self._apply_result(result, "Scale 0.5×")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_scale_double(self):
        """Scales image to 2× (upscale)."""
        if not self._require_image():
            return
        try:
            result = scale_image(self.original_image, 2.0)
            self._apply_result(result, "Scale 2×")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_flip_h(self):
        """Flips image horizontally (left ↔ right)."""
        if not self._require_image():
            return
        try:
            # flip_code=1 → horizontal flip
            result = flip_image(self.original_image, 1)
            self._apply_result(result, "Flip Horizontal")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_flip_v(self):
        """Flips image vertically (top ↔ bottom)."""
        if not self._require_image():
            return
        try:
            # flip_code=0 → vertical flip
            result = flip_image(self.original_image, 0)
            self._apply_result(result, "Flip Vertical")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_translate(self):
        """Asks user for tx, ty and translates the image."""
        if not self._require_image():
            return
        try:
            tx = simpledialog.askinteger(
                "Translate", "Enter horizontal shift (tx) in pixels:",
                initialvalue=50
            )
            if tx is None:
                return
            ty = simpledialog.askinteger(
                "Translate", "Enter vertical shift (ty) in pixels:",
                initialvalue=50
            )
            if ty is None:
                return

            result = translate_image(self.original_image, tx, ty)
            self._apply_result(result, f"Translation (tx={tx}, ty={ty})")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ═════════════════════════════════════════════════════════════════════════
    #  SAMPLING & QUANTIZATION OPERATIONS
    # ═════════════════════════════════════════════════════════════════════════

    def apply_downsample(self):
        """Downsamples (shrinks) the image by factor 2."""
        if not self._require_image():
            return
        try:
            result = downsample(self.original_image, factor=2)
            self._apply_result(result, "Downsample ÷2")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_upsample(self):
        """Upsamples (enlarges) the image by factor 2."""
        if not self._require_image():
            return
        try:
            result = upsample(self.original_image, factor=2)
            self._apply_result(result, "Upsample ×2")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_4bit(self):
        """Reduces image bit depth to 4-bit (16 intensity levels)."""
        if not self._require_image():
            return
        try:
            # Bit depth reduction simulates quantization (4-bit = 16 levels)
            result = reduce_bit_depth(self.original_image, bits=4)
            self._apply_result(result, "4-bit Quantization (16 levels)")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def apply_2bit(self):
        """Reduces image bit depth to 2-bit (4 intensity levels)."""
        if not self._require_image():
            return
        try:
            # Bit depth reduction simulates quantization (2-bit = 4 levels)
            result = reduce_bit_depth(self.original_image, bits=2)
            self._apply_result(result, "2-bit Quantization (4 levels)")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    # ═════════════════════════════════════════════════════════════════════════
    #  RESET
    # ═════════════════════════════════════════════════════════════════════════

    def reset_to_original(self):
        """Resets the processed image back to the original loaded image."""
        if not self._require_image():
            return
        self.processed_image = self.original_image.copy()
        self._display_image(self.original_image, self.lbl_processed)
        self.set_status("Reset to original image.")

    # ═════════════════════════════════════════════════════════════════════════
    #  HELP DIALOGS
    # ═════════════════════════════════════════════════════════════════════════

    def _show_algorithm_help(self):
        """
        Opens a Toplevel window explaining the DIP concepts used.
        This is useful for viva/oral exam preparation.
        """
        win = tk.Toplevel(self.root)
        win.title("About Algorithms — DIP Concepts")
        win.geometry("600x560")
        win.configure(bg=BG_DARK)
        win.resizable(False, False)

        tk.Label(win, text="DIP Algorithm Reference",
                 font=("Segoe UI", 13, "bold"),
                 bg=BG_DARK, fg=ACCENT).pack(pady=(16, 6))

        # Scrollable text area
        frame = tk.Frame(win, bg=BG_DARK)
        frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=8)

        text = tk.Text(frame, bg=BG_PANEL, fg=TEXT_MAIN,
                       font=("Consolas", 9), relief="flat",
                       wrap=tk.WORD, padx=12, pady=10,
                       state=tk.NORMAL, bd=0)
        sb = tk.Scrollbar(frame, command=text.yview)
        text.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        text.pack(fill=tk.BOTH, expand=True)

        content = """
HISTOGRAM
─────────
A histogram shows how many pixels exist at each intensity level (0–255).
A flat histogram means uniform distribution = good contrast.
A peaked histogram means most pixels have similar brightness = low contrast.

HISTOGRAM EQUALIZATION
──────────────────────
Redistributes pixel intensities so the histogram becomes approximately flat.
Enhances global contrast, especially for images with narrow intensity ranges.
Formula: uses Cumulative Distribution Function (CDF) to map old → new values.
OpenCV: cv2.equalizeHist(gray_image)

GAMMA CORRECTION
────────────────
A non-linear (power-law) intensity transformation:
  output = (input / 255) ^ gamma * 255
  • gamma < 1  → brightens shadows
  • gamma > 1  → darkens highlights
  • gamma = 1  → no change
Used to correct monitor display characteristics.

NEGATIVE TRANSFORMATION
───────────────────────
Inverts all intensity values:
  output = 255 - input
Dark areas become bright, bright areas become dark.
Useful to reveal light details embedded in dark regions.

CONTRAST STRETCHING
───────────────────
Linearly scales pixel values to fill the full [0, 255] range:
  output = (input - min) / (max - min) * 255
Useful when the image has a narrow dynamic range.

ROTATION
────────
Geometric transformation using an affine rotation matrix:
  M = getRotationMatrix2D(center, angle, scale)
  output = warpAffine(image, M, (w, h))
Pixels are repositioned based on angle and pivot center.

SCALING
───────
Changes image spatial resolution using interpolation:
  cv2.resize(img, None, fx=factor, fy=factor)
  • INTER_AREA → best for shrinking
  • INTER_LINEAR → smooth for enlarging

FLIPPING
────────
Mirror transformation:
  cv2.flip(img, 1)  → horizontal
  cv2.flip(img, 0)  → vertical

TRANSLATION
───────────
Shifts all pixels by a fixed offset (tx, ty):
  M = [[1, 0, tx], [0, 1, ty]]
  output = warpAffine(image, M, (w, h))

SAMPLING (RESIZE)
─────────────────
Spatial resolution change. Downsampling reduces pixels (loses detail).
Upsampling adds pixels (estimated via interpolation).

QUANTIZATION (BIT DEPTH)
─────────────────────────
Reduces the number of intensity levels:
  8-bit = 256 levels (normal)
  4-bit = 16 levels  (banding visible)
  2-bit = 4 levels   (heavy posterization)
Formula: reduced = (pixel // step) * step
  where step = 256 / (2^bits)
"""
        text.insert(tk.END, content)
        text.configure(state=tk.DISABLED)

        tk.Button(win, text="Close", command=win.destroy,
                  bg=BTN_BG, fg=BTN_TEXT, relief="flat",
                  font=("Segoe UI", 9), padx=20, pady=4).pack(pady=10)

    def _show_about(self):
        """Shows the About project dialog."""
        messagebox.showinfo(
            "About This Project",
            "Smart Image Enhancement & Analysis System\n"
            "─────────────────────────────────────────\n"
            "Course  : Digital Image Processing\n"
            "Lab     : 06\n"
            "Degree  : BS Computer Science\n\n"
            "Libraries:\n"
            "  • OpenCV  — Image processing algorithms\n"
            "  • NumPy   — Array/matrix operations\n"
            "  • Pillow  — Tkinter image display\n"
            "  • Matplotlib — Histogram plotting\n"
            "  • Tkinter — GUI framework\n\n"
            "Run:  python main.py"
        )
