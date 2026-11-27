import cv2
from pathlib import Path

# Step 1: Get the XML model from the project folder
model_path = Path(__file__).parent / "haarcascade_frontalface_default.xml"

# Step 2: Load the face detection model
face_cascade = cv2.CascadeClassifier(str(model_path))

# Step 3: Check whether the model loaded successfully
if face_cascade.empty():
    raise RuntimeError(
        "Face detection model not loaded! "
        "Check whether haarcascade_frontalface_default.xml "
        "is inside your project folder."
    )

print("Face detection model loaded successfully!")

# Step 4: Open laptop camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Camera not found! Check your webcam.")

print("Camera started. Press Q to exit.")

# Step 5: Detect faces using webcam
while True:
    success, frame = camera.read()

    if not success:
        print("Unable to read camera.")
        break

    # Convert camera image to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Draw rectangle around each detected face
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face Detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display number of faces
    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("AI Face Detection", frame)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Step 6: Release camera and close window
camera.release()
cv2.destroyAllWindows()

print("Face detection stopped.")