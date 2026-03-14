import numpy as np
import cv2

# Load class names
classNames = []
with open('objects.txt','r') as f:
    classNames = f.read().splitlines()

font = cv2.FONT_HERSHEY_PLAIN
Colors = np.random.uniform(0, 255, size=(len(classNames), 3))
# Font sizes
label_font_scale = 1.2  # larger text for labels on boxes
label_thickness = 2
count_font_scale = 0.9  # larger text for counts overlay
count_thickness = 2

# Load model
weightsPath = "frozen_inference_graph.pb"
configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
net = cv2.dnn_DetectionModel(weightsPath, configPath)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)


def _parse_indices(indices):
    if indices is None:
        return []
    if isinstance(indices, np.ndarray):
        try:
            return indices.flatten().astype(int).tolist()
        except Exception:
            return [int(x) for x in indices.tolist()]
    if isinstance(indices, (list, tuple)):
        out = []
        for i in indices:
            if isinstance(i, (list, tuple, np.ndarray)):
                try:
                    out.append(int(i[0]))
                except Exception:
                    continue
            else:
                try:
                    out.append(int(i))
                except Exception:
                    continue
        return out
    try:
        return [int(indices)]
    except Exception:
        return []


def detect_and_draw(img, conf_threshold=0.5, nms_threshold=0.2):
    if img is None:
        return img, {}

    classIds, confs, bbox = net.detect(img, confThreshold=conf_threshold)

    try:
        bbox = bbox.tolist()
    except Exception:
        bbox = list(bbox) if isinstance(bbox, (list, tuple, np.ndarray)) else []

    try:
        confs = list(np.array(confs).reshape(-1).tolist())
        confs = list(map(float, confs))
    except Exception:
        confs = []

    try:
        classIds = list(np.array(classIds).reshape(-1).astype(int).tolist())
    except Exception:
        try:
            classIds = [int(x) for x in classIds]
        except Exception:
            classIds = []

    indices = []
    if len(bbox) > 0 and len(confs) > 0:
        try:
            indices = cv2.dnn.NMSBoxes(bbox, confs, conf_threshold, nms_threshold)
        except Exception:
            indices = []

    indices = _parse_indices(indices)

    counts = {}
    if len(classIds) != 0 and len(indices) > 0:
        for i in indices:
            if i < 0 or i >= len(bbox):
                continue
            box = bbox[i]
            class_index = int(classIds[i]) - 1
            if class_index < 0 or class_index >= len(classNames):
                label = str(classIds[i])
                color = (0, 255, 0)
            else:
                label = classNames[class_index]
                color = Colors[class_index]

            confidence = float(confs[i]) if i < len(confs) else 0.0
            x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness=2)
            conf_text = f"{confidence * 100:.1f}%"
            cv2.putText(img, f"{label} {conf_text}", (x + 10, y + 20), font, label_font_scale, color, label_thickness)

            counts[label] = counts.get(label, 0) + 1

    if len(counts) > 0:
        lines = []
        for label, cnt in counts.items():
            display_label = label + ('s' if cnt > 1 else '')
            lines.append(f"{cnt} {display_label}")

        pad = 8
        maxw = 0
        maxh = 0
        # calculate max width and height for the chosen font scale
        for ln in lines:
            (w, h), _ = cv2.getTextSize(ln, font, count_font_scale, count_thickness)
            if w > maxw:
                maxw = w
            if h > maxh:
                maxh = h

        line_height = maxh + 6
        box_w = maxw + pad * 2
        box_h = line_height * len(lines) + pad * 2
        cv2.rectangle(img, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), thickness=-1)
        y0 = 8 + pad + maxh
        for ln in lines:
            cv2.putText(img, ln, (10, y0), font, count_font_scale, (255, 255, 255), count_thickness)
            y0 += line_height

    return img, counts
