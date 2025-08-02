import cv2
import torch
import numpy as np
import time
import os
from torchvision import transforms, models
from ultralytics import YOLO

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load emotion model (ResNet18)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = torch.nn.Linear(model.fc.in_features, len(emotion_labels))
model.load_state_dict(torch.load("resnet18_emotion_model.pt", map_location=device))
model.to(device)
model.eval()

# Load YOLOv8 face detector
face_detector = YOLO("yolov8n.pt")

# Preprocessing
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

def detect_emotion(frame):
    results = face_detector(frame, conf=0.5)
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue
            try:
                face_tensor = transform(face).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(face_tensor)
                    _, predicted = torch.max(outputs, 1)
                    emotion = emotion_labels[predicted.item()]
            except Exception as e:
                emotion = "Error"
                print("❌ Face error:", e)

            # Draw bounding box & label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, emotion, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return frame

def run_video(source, save_output=False):
    cap = cv2.VideoCapture(source)
    cv2.namedWindow("Emotion Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Emotion Detection", 800, 600)

    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter("output.avi", fourcc, 20.0, (700, 500))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()
        frame = detect_emotion(frame)
        end_time = time.time()

        # Calculate FPS
        fps = 1 / (end_time - start_time)
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        frame = cv2.resize(frame, (700, 500))
        cv2.imshow("Emotion Detection", frame)

        if save_output:
            out.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if save_output:
        out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Choose input mode:")
    print("1. Real-time webcam")
    print("2. Video file")
    choice = input("Enter choice (1 or 2): ")

    if choice == '1':
        print("📷 Starting webcam...")
        run_video(0, save_output=True)
    elif choice == '2':
        path = input("Enter video file path (e.g., video.mp4): ")
        if os.path.exists(path):
            print(f"📼 Playing video: {path}")
            run_video(path, save_output=True)
        else:
            print("❌ Video file not found.")
    else:
        print("❌ Invalid choice.")
