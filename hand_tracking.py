import cv2
import mediapipe as mp
import time
from pathlib import Path

# Model file
model_path = Path(__file__).parent / "hand_landmarker.task"

if not model_path.exists() or model_path.stat().st_size == 0:
    raise FileNotFoundError("Valid hand_landmarker.task file not found!")

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Finger connections
connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

def count_fingers(hand, handedness):
    count = 0

    # Thumb detection
    thumb_tip = hand[4]
    thumb_joint = hand[3]

    if handedness == "Right":
        if thumb_tip.x < thumb_joint.x:
            count += 1
    else:
        if thumb_tip.x > thumb_joint.x:
            count += 1

    # Index, middle, ring and little fingers
    finger_tips = [8, 12, 16, 20]
    finger_joints = [6, 10, 14, 18]

    for tip, joint in zip(finger_tips, finger_joints):
        if hand[tip].y < hand[joint].y:
            count += 1

    return count


# Start camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Camera not detected!")

print("AI Finger Counting Started!")
print("Press Q to exit.")

try:
    with HandLandmarker.create_from_options(options) as detector:

        while True:
            success, frame = cap.read()

            if not success:
                print("Cannot read camera frame!")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp = int(time.monotonic() * 1000)

            result = detector.detect_for_video(
                mp_image, timestamp
            )

            height, width, _ = frame.shape

            if result.hand_landmarks:

                for i, hand in enumerate(result.hand_landmarks):

                    handedness = "Right"

                    if i < len(result.handedness):
                        handedness = (
                            result.handedness[i][0].category_name
                        )

                    fingers = count_fingers(hand, handedness)

                    points = []

                    for landmark in hand:
                        x = int(landmark.x * width)
                        y = int(landmark.y * height)
                        points.append((x, y))

                        cv2.circle(
                            frame, (x, y), 6,
                            (0, 255, 0), -1
                        )

                    for start, end in connections:
                        cv2.line(
                            frame,
                            points[start],
                            points[end],
                            (255, 0, 0),
                            2
                        )

                    cv2.putText(
                        frame,
                        f"{handedness}: {fingers} Fingers",
                        (20, 50 + i * 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Count: {fingers}/5",
                        (20, 150 + i * 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 255),
                        2
                    )

            else:
                cv2.putText(
                    frame,
                    "Show Your Hand",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "AI Finger Counting System",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("AI Finger Counting Stopped!")