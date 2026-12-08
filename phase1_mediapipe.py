import os
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# 1. Project paths
# ==========================================

# Current file:
# researchbodytype/
# └── mediapipe/
#     └── body/
#         └── phase1_mediapipe.py

# Go up:
# body -> mediapipe -> researchbodytype

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


# MediaPipe body model
model_path = os.path.join(
    BASE_DIR,
    "mediapipe",
    "body",
    "pose_landmarker_full.task"
)


# Test image
image_path = os.path.join(
    BASE_DIR,
    "dataset",
    "test.jpg"
)


# Output image
output_path = os.path.join(
    BASE_DIR,
    "mediapipe",
    "body",
    "output_landmarks.jpg"
)


# ==========================================
# 2. Check file paths
# ==========================================

print("Project folder:", BASE_DIR)
print("Model path:", model_path)
print("Image path:", image_path)
print("Output path:", output_path)


if not os.path.exists(model_path):
    print("ERROR: pose_landmarker_full.task not found!")
    exit()


if not os.path.exists(image_path):
    print("ERROR: test.jpg not found!")
    exit()


# ==========================================
# 3. Create Pose Landmarker
# ==========================================

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=False
)

detector = vision.PoseLandmarker.create_from_options(
    options
)


# ==========================================
# 4. Load image
# ==========================================

image = cv2.imread(image_path)

if image is None:
    print("ERROR: Could not load test.jpg")
    detector.close()
    exit()


height, width = image.shape[:2]

print("Image loaded!")
print("Image size:", width, "x", height)


# ==========================================
# 5. Convert image to MediaPipe format
# ==========================================

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=image_rgb
)


# ==========================================
# 6. Detect pose
# ==========================================

result = detector.detect(mp_image)


# ==========================================
# 7. Draw landmarks
# ==========================================

if result.pose_landmarks:

    print("Person detected!")

    landmarks = result.pose_landmarks[0]

    print(
        "Number of landmarks:",
        len(landmarks)
    )


    # --------------------------------------
    # Draw all 33 landmarks
    # --------------------------------------

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        # Keep coordinates inside image
        x = max(
            0,
            min(x, width - 1)
        )

        y = max(
            0,
            min(y, height - 1)
        )

        cv2.circle(
            image,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )


    # --------------------------------------
    # Important body connections
    # --------------------------------------

    connections = [

        (11, 12),  # shoulders

        (11, 23),  # left torso
        (12, 24),  # right torso

        (23, 24),  # hips

        (23, 25),  # left upper leg
        (25, 27),  # left lower leg

        (24, 26),  # right upper leg
        (26, 28),  # right lower leg

        (11, 13),  # left arm
        (13, 15),  # left forearm

        (12, 14),  # right arm
        (14, 16)   # right forearm
    ]


    # --------------------------------------
    # Draw connections
    # --------------------------------------

    for start, end in connections:

        x1 = int(
            landmarks[start].x * width
        )

        y1 = int(
            landmarks[start].y * height
        )

        x2 = int(
            landmarks[end].x * width
        )

        y2 = int(
            landmarks[end].y * height
        )

        cv2.line(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


    # ======================================
    # 8. Save output
    # ======================================

    cv2.imwrite(
        output_path,
        image
    )

    print("Landmark image saved!")
    print("File:", output_path)


else:

    print("No person detected.")


# ==========================================
# 9. Close detector
# ==========================================

detector.close()

print("Done!")