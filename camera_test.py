import cv2

# Open laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected!")
else:
    print("Camera opened successfully!")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame")
            break

        cv2.imshow("My AI Project - Camera", frame)

        # Press Q to close camera
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()