import cv2
import os
import tkinter as tk
from tkinter import filedialog

from detection import detect_and_draw


def upload_video_and_detect():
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
