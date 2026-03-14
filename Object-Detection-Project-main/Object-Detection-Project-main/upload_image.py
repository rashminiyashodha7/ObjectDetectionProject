import cv2
import os
import tkinter as tk
from tkinter import filedialog

from detection import detect_and_draw


def upload_image_and_detect():
    root = tk.Tk()
    root.withdraw()
    filetypes = [("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"), ("All files", "*.*")]
    path = filedialog.askopenfilename(title="Select an image for detection", filetypes=filetypes)
    root.destroy()
    if not path:
        print("No file selected.")
        return
    if not os.path.isfile(path):
        print("File does not exist:", path)
        return
    img = cv2.imread(path)
    if img is None:
        print("Failed to load image:", path)
        return
    out, counts = detect_and_draw(img.copy())
    # print counts to console
    if counts:
        print("Detections summary:")
        for label, cnt in counts.items():
            print(f"{label}: {cnt}")
    else:
        print("No objects detected.")

    winname = f"Image: {os.path.basename(path)} - press any key to close"
    cv2.imshow(winname, out)
    cv2.waitKey(0)
    cv2.destroyWindow(winname)
