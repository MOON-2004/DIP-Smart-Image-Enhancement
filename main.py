"""
main.py
--------
Entry point for the Smart Image Enhancement & Analysis System.

Run with:
    python main.py

Author: DIP Lab 06
"""

import tkinter as tk
from gui.app import ImageApp


def main():
    """Initialises the Tkinter root window and starts the application."""
    root = tk.Tk()

    # Create the application instance (builds all widgets)
    app = ImageApp(root)

    # Start the Tkinter event loop
    root.mainloop()


if __name__ == "__main__":
    main()
