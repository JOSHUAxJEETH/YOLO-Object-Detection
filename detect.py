from ultralytics import YOLO
from picamera2 import Picamera2
import cv2
import time

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start camera
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"size": (640, 480)}))
picam2.start()
prev_time = time.time()

while True:
    frame = picam2.capture_array()
    frame = cv2.cvtColor(frame,cv2.COLOR_RGBA2BGR)

    # Run object detection
    results = model(frame, conf=0.35, imgsz=320, verbose=False)

    # Draw boxes
    annotated = results[0].plot(conf=True)
    count = len(results[0].boxes)
    cv2.putText(annotated, f"objects: {count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX,1,(0, 255, 0),2)
    cv2.imshow("YOLO Object Detection", annotated)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

picam2.stop()
cv2.destroyAllWindows()
