import cv2
from pathlib import Path

# Create folder to save face images
dataset_folder = Path(__file__).parent / "face_dataset" / "person_01"
dataset_folder.mkdir(parents=True, exist_ok=True)

# Load face detection model
model_path = Path(__file__).parent / "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(str(model_path))

if face_cascade.empty():
    raise RuntimeError("Face detection model not loaded!")

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Camera not found!")

count = 0
max_images = 100

print("Look at the camera.")
print("Press S to save a face image.")
print("Press Q to quit.")

while count < max_images:
    success, frame = camera.read()

    if not success:
        print("Camera reading failed!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(
        frame,
        f"Saved: {count}/{max_images}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Face Dataset Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda face: face[2] * face[3])

            face_image = gray[y:y+h, x:x+w]
            face_image = cv2.resize(face_image, (200, 200))

            count += 1
            image_path = dataset_folder / f"face_{count}.jpg"

            cv2.imwrite(str(image_path), face_image)
            print(f"Saved: {image_path.name}")
        else:
            print("No face detected. Try again.")

    elif key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print(f"Dataset collection finished. Images saved: {count}")