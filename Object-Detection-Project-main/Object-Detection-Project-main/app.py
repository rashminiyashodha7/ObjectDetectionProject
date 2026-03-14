import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, simpledialog
import os
import tempfile
import urllib.request

import detection as det

# Detection settings (can be modified at runtime via trackbars)
thres = 0.5 # Threshold to detect object
nms_threshold = 0.2 #(0.1 to 1) 1 means no suppress , 0.1 means high suppress 


# Detection implementation moved to detection.py; provide a thin wrapper
def detect_and_draw(img):
    return det.detect_and_draw(img, conf_threshold=thres, nms_threshold=nms_threshold)


def open_image_dialog():
    """Open a file dialog to pick an image, run detection and show result."""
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


def open_video_dialog():
    """Open a file dialog to pick a video, run detection per-frame and show result."""
    root = tk.Tk()
    root.withdraw()
    filetypes = [("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")]
    path = filedialog.askopenfilename(title="Select a video for detection", filetypes=filetypes)
    root.destroy()
    if not path:
        print("No file selected.")
        return
    if not os.path.isfile(path):
        print("File does not exist:", path)
        return

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print("Failed to open video:", path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        delay = max(1, int(1000.0 / fps)) if fps and fps > 0 else 33
    except Exception:
        delay = 33

    winname = f"Video: {os.path.basename(path)} - press 'q' to quit"
    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)

    frame_idx = 0
    last_counts = {}
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        out, counts = detect_and_draw(frame)
        cv2.imshow(winname, out)

        # print counts every 30 frames or when changed
        if frame_idx % 30 == 0 or counts != last_counts:
            if counts:
                print("Detections summary:")
                for label, cnt in counts.items():
                    print(f"{label}: {cnt}")
            else:
                print("No objects detected.")
            last_counts = counts.copy()

        frame_idx += 1
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyWindow(winname)


def open_video_url_dialog():
    """Prompt user for a video URL, try to open it directly; if that fails, download and play."""
    root = tk.Tk()
    root.withdraw()
    url = simpledialog.askstring("Video URL", "Enter video URL (http/https/rtsp):")
    root.destroy()
    if not url:
        print("No URL provided.")
        return

    print(f"Attempting to open URL: {url}")
    cap = cv2.VideoCapture(url)
    downloaded_tmp = None
    if not cap.isOpened():
        print("Direct stream open failed; attempting to download the file and open locally...")
        try:
            tmpf = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tmp_path = tmpf.name
            tmpf.close()
            print(f"Downloading to temporary file: {tmp_path}")
            urllib.request.urlretrieve(url, tmp_path)
            cap = cv2.VideoCapture(tmp_path)
            downloaded_tmp = tmp_path
        except Exception as e:
            print("Failed to download or open video URL:", e)
            try:
                if downloaded_tmp and os.path.exists(downloaded_tmp):
                    os.remove(downloaded_tmp)
            except Exception:
                pass
            return

    if not cap.isOpened():
        print("Failed to open video from URL.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        delay = max(1, int(1000.0 / fps)) if fps and fps > 0 else 33
    except Exception:
        delay = 33

    winname = f"Video URL: {url} - press 'q' to quit"
    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)

    frame_idx = 0
    last_counts = {}
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        out, counts = detect_and_draw(frame)
        cv2.imshow(winname, out)

        if frame_idx % 30 == 0 or counts != last_counts:
            if counts:
                print("Detections summary:")
                for label, cnt in counts.items():
                    print(f"{label}: {cnt}")
            else:
                print("No objects detected.")
            last_counts = counts.copy()

        frame_idx += 1
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyWindow(winname)
    if downloaded_tmp:
        try:
            os.remove(downloaded_tmp)
        except Exception:
            pass


def run_webcam():
    """Start the webcam detection loop (blocking)."""
    cap = cv2.VideoCapture(0) # Use 0 for built-in webcam, 1 for external webcam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,800) #width 
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,600) #height 
    cap.set(cv2.CAP_PROP_BRIGHTNESS,100) #brightness 

    frame_idx = 0
    last_counts = {}
    while True:
        success,img = cap.read()
        if not success:
            print("Failed to read frame from webcam")
            break
        out, counts = detect_and_draw(img)
        cv2.imshow("Output",out)
        # print counts every 30 frames or when changed
        if frame_idx % 30 == 0 or counts != last_counts:
            if counts:
                print("Detections summary:")
                for label, cnt in counts.items():
                    print(f"{label}: {cnt}")
            else:
                print("No objects detected.")
            last_counts = counts.copy()
        frame_idx += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()


def main_ui():
    # launcher moved to ui.simple_ui; keep for backward compatibility
    try:
        try:
            # prefer top-level simple_ui.py if present
            from simple_ui import launch_ui
        except Exception:
            from ui.simple_ui import launch_ui
        launch_ui()
    except Exception as e:
        print("Failed to launch UI:", e)


if __name__ == '__main__':
    main_ui()
