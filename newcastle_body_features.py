import os
import cv2
import csv
import math
import mediapipe as mp

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "newcastle",
    "Images_Blurred"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "mediapipe",
    "body",
    "pose_landmarker_full.task"
)

OUTPUT_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "newcastle_body_features.csv"
)


# ============================================================
# MEDIA PIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions


options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.IMAGE
)


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def distance(p1, p2):
    return math.sqrt(
        (p1.x - p2.x) ** 2 +
        (p1.y - p2.y) ** 2 +
        (p1.z - p2.z) ** 2
    )


# ============================================================
# PROCESS IMAGES
# ============================================================

rows = []

image_files = [
    f for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

image_files.sort(
    key=lambda x: int(os.path.splitext(x)[0])
    if os.path.splitext(x)[0].isdigit()
    else x
)

print("Images found:", len(image_files))


with PoseLandmarker.create_from_options(options) as landmarker:

    for filename in image_files:

        image_path = os.path.join(
            IMAGE_DIR,
            filename
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Could not read:", filename)
            continue

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )
        )

        result = landmarker.detect(mp_image)

        # ----------------------------------------------------
        # NO PERSON DETECTED
        # ----------------------------------------------------

        if not result.pose_landmarks:

            print(filename, "→ NO PERSON DETECTED")

            rows.append({
                "image_name": filename,
                "person_detected": 0,
                "shoulder_width": "",
                "hip_width": "",
                "torso_length": "",
                "leg_length": "",
                "shoulder_hip_ratio": "",
                "torso_leg_ratio": ""
            })

            continue

        # ----------------------------------------------------
        # FIRST PERSON
        # ----------------------------------------------------

        landmarks = result.pose_landmarks[0]

        # MediaPipe landmark indices
        LEFT_SHOULDER = 11
        RIGHT_SHOULDER = 12

        LEFT_HIP = 23
        RIGHT_HIP = 24

        LEFT_SHOULDER_POINT = landmarks[LEFT_SHOULDER]
        RIGHT_SHOULDER_POINT = landmarks[RIGHT_SHOULDER]

        LEFT_HIP_POINT = landmarks[LEFT_HIP]
        RIGHT_HIP_POINT = landmarks[RIGHT_HIP]

        LEFT_ANKLE = landmarks[27]
        RIGHT_ANKLE = landmarks[28]

        # ----------------------------------------------------
        # FEATURES
        # ----------------------------------------------------

        shoulder_width = distance(
            LEFT_SHOULDER_POINT,
            RIGHT_SHOULDER_POINT
        )

        hip_width = distance(
            LEFT_HIP_POINT,
            RIGHT_HIP_POINT
        )

        # Torso = midpoint of shoulders to midpoint of hips

        shoulder_mid_x = (
            LEFT_SHOULDER_POINT.x +
            RIGHT_SHOULDER_POINT.x
        ) / 2

        shoulder_mid_y = (
            LEFT_SHOULDER_POINT.y +
            RIGHT_SHOULDER_POINT.y
        ) / 2

        shoulder_mid_z = (
            LEFT_SHOULDER_POINT.z +
            RIGHT_SHOULDER_POINT.z
        ) / 2

        hip_mid_x = (
            LEFT_HIP_POINT.x +
            RIGHT_HIP_POINT.x
        ) / 2

        hip_mid_y = (
            LEFT_HIP_POINT.y +
            RIGHT_HIP_POINT.y
        ) / 2

        hip_mid_z = (
            LEFT_HIP_POINT.z +
            RIGHT_HIP_POINT.z
        ) / 2

        torso_length = math.sqrt(
            (shoulder_mid_x - hip_mid_x) ** 2 +
            (shoulder_mid_y - hip_mid_y) ** 2 +
            (shoulder_mid_z - hip_mid_z) ** 2
        )

        # Leg length = average of left and right hip-to-ankle

        left_leg = distance(
            LEFT_HIP_POINT,
            LEFT_ANKLE
        )

        right_leg = distance(
            RIGHT_HIP_POINT,
            RIGHT_ANKLE
        )

        leg_length = (
            left_leg + right_leg
        ) / 2

        # Ratios

        shoulder_hip_ratio = (
            shoulder_width / hip_width
            if hip_width != 0
            else 0
        )

        torso_leg_ratio = (
            torso_length / leg_length
            if leg_length != 0
            else 0
        )

        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        rows.append({
            "image_name": filename,
            "person_detected": 1,
            "shoulder_width": shoulder_width,
            "hip_width": hip_width,
            "torso_length": torso_length,
            "leg_length": leg_length,
            "shoulder_hip_ratio": shoulder_hip_ratio,
            "torso_leg_ratio": torso_leg_ratio
        })

        print(
            filename,
            "→ detected"
        )


# ============================================================
# SAVE CSV
# ============================================================

fieldnames = [
    "image_name",
    "person_detected",
    "shoulder_width",
    "hip_width",
    "torso_length",
    "leg_length",
    "shoulder_hip_ratio",
    "torso_leg_ratio"
]

with open(
    OUTPUT_CSV,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


# ============================================================
# SUMMARY
# ============================================================

detected = sum(
    1
    for row in rows
    if row["person_detected"] == 1
)

print("\n======================================")
print("NEWCASTLE MEDIAPIPE EXTRACTION COMPLETE")
print("======================================")
print("Images found:", len(image_files))
print("Persons detected:", detected)
print("Persons not detected:", len(image_files) - detected)
print("CSV saved to:")
print(OUTPUT_CSV)
