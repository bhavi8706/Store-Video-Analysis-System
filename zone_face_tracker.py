import cv2
import numpy as np
import os
import csv
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

#  CONFIGURATION
VIDEO_PATH = 'input_video/your_video.mp4'
OUTPUT_DIR = 'outputs'
YOLO_FACE_MODEL = 'models/yolov11-face.pt'

OUTPUT_VIDEO = os.path.join(OUTPUT_DIR, 'zone_tracking_output.avi')
OUTPUT_CSV = os.path.join(OUTPUT_DIR, 'zone_tracking_data.csv')
HEATMAP_IMG = os.path.join(OUTPUT_DIR, 'zone_heatmap.png')

ZONE_TOP_LEFT = (100, 100)
ZONE_BOTTOM_RIGHT = (500, 400)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Init video and output
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise IOError("Cannot open video file")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))
heatmap = np.zeros((height, width), dtype=np.float32)

model = YOLO(YOLO_FACE_MODEL)
model.fuse()
tracker = DeepSort(max_age=20)

csv_file = open(OUTPUT_CSV, 'w', newline='')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['Frame', 'TrackID', 'X', 'Y', 'Event'])

frame_id = 0
track_history = {}
entries, exits = 0, 0

def is_inside_zone(x, y):
    return ZONE_TOP_LEFT[0] <= x <= ZONE_BOTTOM_RIGHT[0] and ZONE_TOP_LEFT[1] <= y <= ZONE_BOTTOM_RIGHT[1]

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1
    results = model(frame, conf=0.4, iou=0.5)
    result = results[0]
    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            coords = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, coords[:4])
            detections.append([[x1, y1, x2, y2], conf, 0])

    tracks = tracker.update_tracks(detections, frame=frame)
    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        x1, y1, x2, y2 = map(int, track.to_ltrb())
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        event = ""

        heatmap = cv2.circle(heatmap, (cx, cy), 20, 1, -1)

        prev_in_zone = track_history.get(track_id, None)
        current_in_zone = is_inside_zone(cx, cy)

        if prev_in_zone is not None and prev_in_zone != current_in_zone:
            if current_in_zone:
                entries += 1
                event = "Entry"
            else:
                exits += 1
                event = "Exit"

        track_history[track_id] = current_in_zone
        color = (0, 255, 0) if current_in_zone else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'ID:{track_id} {event}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        csv_writer.writerow([frame_id, track_id, cx, cy, event])

    # Draw zone and stats
    cv2.rectangle(frame, ZONE_TOP_LEFT, ZONE_BOTTOM_RIGHT, (255, 0, 0), 2)
    cv2.putText(frame, f'Entries: {entries}  Exits: {exits}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Overlay heatmap
    heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heat_color = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(frame, 0.6, heat_color, 0.4, 0)

    out.write(overlay)

# Final heatmap save
heatmap_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
final_heatmap = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
cv2.imwrite(HEATMAP_IMG, final_heatmap)

cap.release()
out.release()
csv_file.close()
cv2.destroyAllWindows()
