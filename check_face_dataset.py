import cv2
from pathlib import Path

# Dataset folder location
dataset_folder = (
    Path(__file__).parent / "face_dataset" / "person_01"
)

print("Checking face dataset...")
print("-------------------------")

# Check folder
if not dataset_folder.exists():
    print("ERROR: Dataset folder not found!")
    raise SystemExit

# Get all JPG images
images = list(dataset_folder.glob("*.jpg"))

print("Total images found:", len(images))

valid_images = 0
invalid_images = 0

# Check each image
for image_path in images:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is not None:
        valid_images += 1
    else:
        invalid_images += 1
        print("Invalid image:", image_path.name)

print("-------------------------")
print("Valid images:", valid_images)
print("Invalid images:", invalid_images)

if valid_images >= 30 and invalid_images == 0:
    print("SUCCESS: Dataset is ready for training!")
elif valid_images > 0:
    print("Dataset found. Collect more images if needed.")
else:
    print("No valid images found. Capture face images again.")