from ultralytics import YOLO
import cv2

model = YOLO("best.pt")
ip_url = "http://172.21.1.106:8080/video"
cap = cv2.VideoCapture(ip_url)

if not cap.isOpened():
    print("Error: Could not open video stream")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    # Resize for display
    resized_frame = cv2.resize(annotated_frame, (800, 600))  # Adjust size as needed
    cv2.imshow("Fall Detection Camera", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
