import cv2
import mediapipe as mp
import os

# ==============================
# PATHS
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "face_landmarker.task"
)

IMAGE_PATH = os.path.join(
    BASE_DIR,
    "..",
    "..",
    "dataset",
    "face-test.jpg"
)

# ==============================
# CHECK FILES
# ==============================

print("Checking files...")
print("Model:", MODEL_PATH)
print("Image:", IMAGE_PATH)

if not os.path.exists(MODEL_PATH):
    print("ERROR: Face Landmarker model not found.")
    exit()

if not os.path.exists(IMAGE_PATH):
    print("ERROR: Image not found.")
    exit()

print("Model found.")
print("Image found.")

# ==============================
# LOAD MEDIAPIPE
# ==============================

print("\nLoading Face Landmarker...")

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

detector = mp.tasks.vision.FaceLandmarker.create_from_options(
    options
)

print("Face Landmarker loaded successfully.")

# ==============================
# LOAD IMAGE
# ==============================

print("\nLoading image...")

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("ERROR: Could not load image.")
    exit()

height, width = image.shape[:2]

print("Image loaded successfully.")
print("Image width :", width)
print("Image height:", height)

# Convert BGR → RGB
rgb_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_image
)

# ==============================
# DETECT FACE
# ==============================

print("\nDetecting face...")

result = detector.detect(mp_image)

if not result.face_landmarks:

    print("\nNo face detected.")

else:

    print("\nFACE DETECTED!")

    print(
        "Number of faces:",
        len(result.face_landmarks)
    )

    landmarks = result.face_landmarks[0]

    print(
        "Number of face landmarks:",
        len(landmarks)
    )

    # ==============================
    # DRAW LANDMARKS
    # ==============================

    output = image.copy()

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        if (
            0 <= x < width
            and 0 <= y < height
        ):

            cv2.circle(
                output,
                (x, y),
                1,
                (0, 255, 0),
                -1
            )

    # ==============================
    # SAVE OUTPUT
    # ==============================

    output_path = os.path.join(
        BASE_DIR,
        "face_landmarks_output.jpg"
    )

    cv2.imwrite(
        output_path,
        output
    )

    print("\nLandmark image saved to:")
    print(output_path)

# ==============================
# FINISH
# ==============================

detector.close()

print("\nTest completed.")
