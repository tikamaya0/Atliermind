import os
import json
import math
import cv2
import pandas as pd
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# 1. PATHS
# ============================================================

# Current file:
# researchbodytype/
# └── mediapipe/
#     └── body/
#         └── compare_measurement_accuracy.py
#
# Go up:
# body -> mediapipe -> researchbodytype

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


# ============================================================
# DATASET PATHS
# ============================================================

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "sample50"
)

ANNOTATION_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "annotations",
    "person_keypoints_val2017.json"
)


# ============================================================
# MEDIAPIPE MODEL
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "mediapipe",
    "body",
    "pose_landmarker_full.task"
)


# ============================================================
# OUTPUT FILE
# ============================================================

OUTPUT_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "body_measurement_accuracy.csv"
)


# ============================================================
# 2. CHECK PATHS
# ============================================================

print("======================================")
print("BODY MEASUREMENT ACCURACY")
print("======================================")

print()
print("Project directory:")
print(BASE_DIR)

print()
print("COCO image directory:")
print(IMAGE_DIR)

print()
print("COCO annotation file:")
print(ANNOTATION_FILE)

print()
print("MediaPipe model:")
print(MODEL_PATH)

print()
print("Output file:")
print(OUTPUT_FILE)


if not os.path.exists(IMAGE_DIR):

    print()
    print("ERROR: COCO sample50 folder not found!")
    print(IMAGE_DIR)
    exit()


if not os.path.exists(ANNOTATION_FILE):

    print()
    print("ERROR: COCO annotation file not found!")
    print(ANNOTATION_FILE)
    exit()


if not os.path.exists(MODEL_PATH):

    print()
    print("ERROR: MediaPipe model not found!")
    print(MODEL_PATH)
    exit()


print()
print("All required paths found.")


# ============================================================
# 3. COCO KEYPOINT INDEX
# ============================================================

COCO_KEYPOINTS = {

    "nose": 0,

    "left_eye": 1,
    "right_eye": 2,

    "left_ear": 3,
    "right_ear": 4,

    "left_shoulder": 5,
    "right_shoulder": 6,

    "left_elbow": 7,
    "right_elbow": 8,

    "left_wrist": 9,
    "right_wrist": 10,

    "left_hip": 11,
    "right_hip": 12,

    "left_knee": 13,
    "right_knee": 14,

    "left_ankle": 15,
    "right_ankle": 16
}


# ============================================================
# 4. MEDIAPIPE LANDMARK INDEX
# ============================================================

MEDIAPIPE_KEYPOINTS = {

    "left_shoulder": 11,
    "right_shoulder": 12,

    "left_hip": 23,
    "right_hip": 24,

    "left_ankle": 27,
    "right_ankle": 28
}


# ============================================================
# 5. DISTANCE FUNCTION
# ============================================================

def distance(point1, point2):

    return math.sqrt(

        (point1[0] - point2[0]) ** 2 +

        (point1[1] - point2[1]) ** 2

    )


# ============================================================
# 6. CALCULATE BODY MEASUREMENTS
# ============================================================

def calculate_measurements(points):

    left_shoulder = points["left_shoulder"]
    right_shoulder = points["right_shoulder"]

    left_hip = points["left_hip"]
    right_hip = points["right_hip"]

    left_ankle = points["left_ankle"]
    right_ankle = points["right_ankle"]


    # --------------------------------------------------------
    # Shoulder width
    # --------------------------------------------------------

    shoulder_width = distance(
        left_shoulder,
        right_shoulder
    )


    # --------------------------------------------------------
    # Hip width
    # --------------------------------------------------------

    hip_width = distance(
        left_hip,
        right_hip
    )


    # --------------------------------------------------------
    # Shoulder center
    # --------------------------------------------------------

    shoulder_center = (

        (
            left_shoulder[0] +
            right_shoulder[0]
        ) / 2,

        (
            left_shoulder[1] +
            right_shoulder[1]
        ) / 2

    )


    # --------------------------------------------------------
    # Hip center
    # --------------------------------------------------------

    hip_center = (

        (
            left_hip[0] +
            right_hip[0]
        ) / 2,

        (
            left_hip[1] +
            right_hip[1]
        ) / 2

    )


    # --------------------------------------------------------
    # Ankle center
    # --------------------------------------------------------

    ankle_center = (

        (
            left_ankle[0] +
            right_ankle[0]
        ) / 2,

        (
            left_ankle[1] +
            right_ankle[1]
        ) / 2

    )


    # --------------------------------------------------------
    # Torso length
    # --------------------------------------------------------

    torso_length = distance(
        shoulder_center,
        hip_center
    )


    # --------------------------------------------------------
    # Leg length
    # --------------------------------------------------------

    leg_length = distance(
        hip_center,
        ankle_center
    )


    # --------------------------------------------------------
    # Shoulder / hip ratio
    # --------------------------------------------------------

    if hip_width != 0:

        shoulder_hip_ratio = (
            shoulder_width /
            hip_width
        )

    else:

        shoulder_hip_ratio = 0


    # --------------------------------------------------------
    # Torso / leg ratio
    # --------------------------------------------------------

    if leg_length != 0:

        torso_leg_ratio = (
            torso_length /
            leg_length
        )

    else:

        torso_leg_ratio = 0


    return {

        "shoulder_width":
            shoulder_width,

        "hip_width":
            hip_width,

        "torso_length":
            torso_length,

        "leg_length":
            leg_length,

        "shoulder_hip_ratio":
            shoulder_hip_ratio,

        "torso_leg_ratio":
            torso_leg_ratio

    }


# ============================================================
# 7. LOAD COCO ANNOTATIONS
# ============================================================

print()
print("Loading COCO annotations...")

with open(
    ANNOTATION_FILE,
    "r",
    encoding="utf-8"
) as file:

    coco = json.load(file)


print("COCO annotations loaded successfully.")


# ============================================================
# 8. MAP IMAGE FILE NAME -> IMAGE INFORMATION
# ============================================================

images = {

    image["file_name"]: image

    for image in coco["images"]

}


# ============================================================
# 9. MAP IMAGE ID -> ANNOTATIONS
# ============================================================

annotations_by_image = {}


for annotation in coco["annotations"]:

    image_id = annotation["image_id"]

    if image_id not in annotations_by_image:

        annotations_by_image[image_id] = []

    annotations_by_image[image_id].append(
        annotation
    )


# ============================================================
# 10. LOAD MEDIAPIPE MODEL
# ============================================================

print()
print("Loading MediaPipe model...")

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.PoseLandmarkerOptions(

    base_options=base_options,

    num_poses=1

)

detector = vision.PoseLandmarker.create_from_options(
    options
)

print("MediaPipe model loaded successfully.")


# ============================================================
# 11. GET SAMPLE IMAGES
# ============================================================

sample_files = [

    filename

    for filename in os.listdir(IMAGE_DIR)

    if filename.lower().endswith(
        (".jpg", ".jpeg", ".png")
    )

]


print()
print(
    "Images in sample folder:",
    len(sample_files)
)


# ============================================================
# 12. RESULT STORAGE
# ============================================================

results = []

complete_coco = 0

mediapipe_detected = 0

paired_cases = 0


# ============================================================
# 13. PROCESS EACH IMAGE
# ============================================================

for filename in sample_files:

    # --------------------------------------------------------
    # Check whether image exists in COCO
    # --------------------------------------------------------

    if filename not in images:

        continue


    image_info = images[filename]

    image_id = image_info["id"]


    # --------------------------------------------------------
    # Get COCO annotation
    # --------------------------------------------------------

    annotations = annotations_by_image.get(
        image_id,
        []
    )


    if len(annotations) == 0:

        continue


    # Use first person annotation
    annotation = annotations[0]

    keypoints = annotation["keypoints"]


    # --------------------------------------------------------
    # Required landmarks
    # --------------------------------------------------------

    required_landmarks = [

        "left_shoulder",
        "right_shoulder",

        "left_hip",
        "right_hip",

        "left_ankle",
        "right_ankle"

    ]


    coco_points = {}

    valid_coco = True


    # --------------------------------------------------------
    # Extract COCO landmarks
    # --------------------------------------------------------

    for name in required_landmarks:

        index = COCO_KEYPOINTS[name] * 3

        x = keypoints[index]

        y = keypoints[index + 1]

        visibility = keypoints[index + 2]


        # COCO visibility:
        # 0 = not labeled
        # 1 = labeled but not visible
        # 2 = visible

        if visibility <= 0:

            valid_coco = False

            break


        coco_points[name] = (
            x,
            y
        )


    if not valid_coco:

        continue


    complete_coco += 1


    # ========================================================
    # 14. LOAD IMAGE
    # ========================================================

    image_path = os.path.join(
        IMAGE_DIR,
        filename
    )


    image = cv2.imread(
        image_path
    )


    if image is None:

        continue


    height, width = image.shape[:2]


    # ========================================================
    # 15. RUN MEDIAPIPE
    # ========================================================

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(

        image_format=mp.ImageFormat.SRGB,

        data=rgb_image

    )


    detection_result = detector.detect(
        mp_image
    )


    # --------------------------------------------------------
    # Check detection
    # --------------------------------------------------------

    if len(
        detection_result.pose_landmarks
    ) == 0:

        continue


    mediapipe_detected += 1


    # First detected person

    landmarks = (
        detection_result.pose_landmarks[0]
    )


    mp_points = {}


    # ========================================================
    # 16. EXTRACT MEDIAPIPE LANDMARKS
    # ========================================================

    for name, index in MEDIAPIPE_KEYPOINTS.items():

        landmark = landmarks[index]


        # MediaPipe coordinates are normalized 0–1.
        # Convert to pixel coordinates.

        x = landmark.x * width

        y = landmark.y * height


        mp_points[name] = (
            x,
            y
        )


    # ========================================================
    # 17. CALCULATE COCO MEASUREMENTS
    # ========================================================

    coco_measurements = calculate_measurements(
        coco_points
    )


    # ========================================================
    # 18. CALCULATE MEDIAPIPE MEASUREMENTS
    # ========================================================

    mp_measurements = calculate_measurements(
        mp_points
    )


    # ========================================================
    # 19. COCO BOUNDING BOX
    # ========================================================

    bbox = annotation["bbox"]

    bbox_width = bbox[2]

    bbox_height = bbox[3]


    bbox_diagonal = math.sqrt(

        bbox_width ** 2 +

        bbox_height ** 2

    )


    if bbox_diagonal == 0:

        continue


    # ========================================================
    # 20. CREATE RESULT ROW
    # ========================================================

    row = {

        "image": filename

    }


    # ========================================================
    # 21. LENGTH MEASUREMENTS
    # ========================================================

    length_features = [

        "shoulder_width",

        "hip_width",

        "torso_length",

        "leg_length"

    ]


    for feature in length_features:

        # Normalize COCO measurement

        coco_normalized = (

            coco_measurements[feature]

            / bbox_diagonal

        )


        # Normalize MediaPipe measurement
        # using the SAME COCO bounding-box diagonal

        mp_normalized = (

            mp_measurements[feature]

            / bbox_diagonal

        )


        # Absolute error

        absolute_error = abs(

            mp_normalized -

            coco_normalized

        )


        # Percentage error

        if coco_normalized != 0:

            percentage_error = (

                absolute_error /

                abs(coco_normalized)

                * 100

            )

        else:

            percentage_error = 0


        row[
            f"{feature}_coco"
        ] = coco_normalized


        row[
            f"{feature}_mediapipe"
        ] = mp_normalized


        row[
            f"{feature}_absolute_error"
        ] = absolute_error


        row[
            f"{feature}_percentage_error"
        ] = percentage_error


    # ========================================================
    # 22. RATIO MEASUREMENTS
    # ========================================================

    ratio_features = [

        "shoulder_hip_ratio",

        "torso_leg_ratio"

    ]


    for feature in ratio_features:

        coco_value = (
            coco_measurements[feature]
        )

        mp_value = (
            mp_measurements[feature]
        )


        # Absolute error

        absolute_error = abs(

            mp_value -

            coco_value

        )


        # Percentage error

        if coco_value != 0:

            percentage_error = (

                absolute_error /

                abs(coco_value)

                * 100

            )

        else:

            percentage_error = 0


        row[
            f"{feature}_coco"
        ] = coco_value


        row[
            f"{feature}_mediapipe"
        ] = mp_value


        row[
            f"{feature}_absolute_error"
        ] = absolute_error


        row[
            f"{feature}_percentage_error"
        ] = percentage_error


    # ========================================================
    # 23. SAVE RESULT
    # ========================================================

    results.append(row)

    paired_cases += 1


# ============================================================
# 24. CLOSE MEDIAPIPE
# ============================================================

detector.close()


# ============================================================
# 25. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(
    results
)


# ============================================================
# 26. SAVE CSV
# ============================================================

df.to_csv(

    OUTPUT_FILE,

    index=False

)


# ============================================================
# 27. PRINT SUMMARY
# ============================================================

print()
print("======================================")
print("BODY MEASUREMENT ACCURACY COMPLETE")
print("======================================")

print(
    "Images in sample:",
    len(sample_files)
)

print(
    "Complete COCO measurements:",
    complete_coco
)

print(
    "MediaPipe detected:",
    mediapipe_detected
)

print(
    "Paired cases:",
    paired_cases
)


# ============================================================
# 28. CALCULATE AVERAGE ERRORS
# ============================================================

print()
print("Average percentage errors:")
print()


features = [

    "shoulder_width",

    "hip_width",

    "torso_length",

    "leg_length",

    "shoulder_hip_ratio",

    "torso_leg_ratio"

]


if len(df) > 0:

    for feature in features:

        column = (
            f"{feature}_percentage_error"
        )


        if column in df.columns:

            mean_error = df[column].mean()


            print(

                f"{feature:25s}: "
                f"{mean_error:.2f}%"

            )

else:

    print(
        "No paired cases were found."
    )


# ============================================================
# 29. OUTPUT FILE
# ============================================================

print()

print("CSV saved to:")

print(OUTPUT_FILE)

print()

print("Done!")