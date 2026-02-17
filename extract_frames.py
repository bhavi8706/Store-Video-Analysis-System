import cv2
import os

# Configurable Paths
video_path = 'input_video/your_video.mp4'  # Replace with your video filename
output_folder = 'outputs/frames'
max_frames = 300

# Create output directory if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Load the video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Failed to open video: {video_path}")
    exit()

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_filename = os.path.join(output_folder, f"frame_{frame_count:05d}.jpg")
    cv2.imwrite(frame_filename, frame)
    frame_count += 1

print(f"Done. Extracted {frame_count} frames to '{output_folder}'.")

cap.release()

