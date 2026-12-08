import os
import json
import math
import pandas as pd


# ============================================================
# BASE PROJECT DIRECTORY
# ============================================================

# Current file:
# researchbodytype/mediapipe/body/compare_body_measurements.py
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
# FILE PATHS
# ============================================================

ANNOTATION_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "annotations",
    "person_keypoints_val2017.json"
)

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "sample50"
)

# Save output in the same folder as this Python script
OUTPUT_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "coco_ground_truth_measurements.csv"
)


# ============================================================
# CHECK PATHS
# ============================================================

print("======================================")
print("COCO BODY MEASUREMENT EXTRACTION")
print("======================================")

print("\nProject directory:")
print(BASE_DIR)

print("\nAnnotation file:")
print(ANNOTATION_FILE)

print("\nImage directory:")
print(IMAGE_DIR)

print("\nOutput file:")
print(OUTPUT_FILE)


if not os.path.exists(ANNOTATION_FILE):
    print("\nERROR: COCO annotation file not found!")
    print("Expected:")
    print(ANNOTATION_FILE)
    exit()

if not os.path.exists(IMAGE_DIR):
    print("\nERROR: COCO sample50 folder not found!")
    print("Expected:")
    print(IMAGE_DIR)
    exit()


# ============================================================
# LOAD COCO ANNOTATIONS
# ============================================================

print("\nLoading COCO annotations...")

with open(
    ANNOTATION_FILE,
    "r",
    encoding="utf-8"
) as f:

    data = json.load(f)

print("COCO annotations loaded successfully.")


# ============================================================
# ORGANIZE IMAGE INFORMATION
# ============================================================

images = {
    img["id"]: img
    for img in data["images"]
}


# ============================================================
# GROUP ANNOTATIONS BY IMAGE
# ============================================================

annotations_by_image = {}

for ann in data["annotations"]:

    image_id = ann["image_id"]

    if image_id not in annotations_by_image:
        annotations_by_image[image_id] = []

    annotations_by_image[image_id].append(ann)


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def distance(p1, p2):

    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    )


# ============================================================
# GET COCO KEYPOINT
# ============================================================

def get_point(keypoints, index):

    x = keypoints[index * 3]
    y = keypoints[index * 3 + 1]
    visibility = keypoints[index * 3 + 2]

    # COCO visibility:
    # 0 = not labeled
    # 1 = labeled but not visible
    # 2 = labeled and visible

    if visibility <= 0:
        return None

    return (x, y)


# ============================================================
# COCO KEYPOINT INDICES
# ============================================================

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_HIP = 11
RIGHT_HIP = 12

LEFT_ANKLE = 15
RIGHT_ANKLE = 16


# ============================================================
# GET SAMPLE IMAGES
# ============================================================

sample_files = [
    f
    for f in os.listdir(IMAGE_DIR)
    if f.lower().endswith(
        (".jpg", ".jpeg", ".png")
    )
]

print(
    "\nImages in sample folder:",
    len(sample_files)
)


# ============================================================
# PROCESS IMAGES
# ============================================================

results = []

for filename in sample_files:

    # --------------------------------------------------------
    # Find COCO image ID
    # --------------------------------------------------------

    image_id = None

    for img_id, img in images.items():

        if img["file_name"] == filename:

            image_id = img_id
            break

    if image_id is None:
        print(
            f"Skipping {filename}: "
            "COCO image ID not found."
        )
        continue


    # --------------------------------------------------------
    # Get annotations
    # --------------------------------------------------------

    image_annotations = annotations_by_image.get(
        image_id,
        []
    )


    # We selected single-person images
    if len(image_annotations) != 1:

        print(
            f"Skipping {filename}: "
            f"{len(image_annotations)} annotations found."
        )

        continue


    ann = image_annotations[0]

    keypoints = ann["keypoints"]


    # --------------------------------------------------------
    # Get important body points
    # --------------------------------------------------------

    left_shoulder = get_point(
        keypoints,
        LEFT_SHOULDER
    )

    right_shoulder = get_point(
        keypoints,
        RIGHT_SHOULDER
    )

    left_hip = get_point(
        keypoints,
        LEFT_HIP
    )

    right_hip = get_point(
        keypoints,
        RIGHT_HIP
    )

    left_ankle = get_point(
        keypoints,
        LEFT_ANKLE
    )

    right_ankle = get_point(
        keypoints,
        RIGHT_ANKLE
    )


    # --------------------------------------------------------
    # Require all six landmarks
    # --------------------------------------------------------

    if not all([
        left_shoulder,
        right_shoulder,
        left_hip,
        right_hip,
        left_ankle,
        right_ankle
    ]):

        print(
            f"Skipping {filename}: "
            "missing required keypoints."
        )

        continue


    # ========================================================
    # SHOULDER WIDTH
    # ========================================================

    shoulder_width = distance(
        left_shoulder,
        right_shoulder
    )


    # ========================================================
    # HIP WIDTH
    # ========================================================

    hip_width = distance(
        left_hip,
        right_hip
    )


    # ========================================================
    # BODY CENTERS
    # ========================================================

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


    # ========================================================
    # TORSO LENGTH
    # ========================================================

    torso_length = distance(
        shoulder_center,
        hip_center
    )


    # ========================================================
    # LEG LENGTH
    # ========================================================

    leg_length = distance(
        hip_center,
        ankle_center
    )


    # ========================================================
    # SHOULDER / HIP RATIO
    # ========================================================

    if hip_width != 0:

        shoulder_hip_ratio = (
            shoulder_width /
            hip_width
        )

    else:

        shoulder_hip_ratio = None


    # ========================================================
    # TORSO / LEG RATIO
    # ========================================================

    if leg_length != 0:

        torso_leg_ratio = (
            torso_length /
            leg_length
        )

    else:

        torso_leg_ratio = None


    # ========================================================
    # STORE RESULT
    # ========================================================

    results.append({

        "image": filename,

        "image_id": image_id,

        "shoulder_width_coco":
            shoulder_width,

        "hip_width_coco":
            hip_width,

        "torso_length_coco":
            torso_length,

        "leg_length_coco":
            leg_length,

        "shoulder_hip_ratio_coco":
            shoulder_hip_ratio,

        "torso_leg_ratio_coco":
            torso_leg_ratio

    })


# ============================================================
# CONVERT TO DATAFRAME
# ============================================================

result_df = pd.DataFrame(results)


# ============================================================
# SAVE CSV
# ============================================================

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# RESULTS
# ============================================================

print()
print("======================================")
print("COCO BODY MEASUREMENT EXTRACTION")
print("======================================")

print(
    "Images with complete body measurements:",
    len(result_df)
)

print()

if len(result_df) > 0:

    print("Average COCO ground-truth measurements:")

    columns = [

        "shoulder_width_coco",

        "hip_width_coco",

        "torso_length_coco",

        "leg_length_coco",

        "shoulder_hip_ratio_coco",

        "torso_leg_ratio_coco"

    ]

    print(
        result_df[columns]
        .mean()
        .round(4)
    )

else:

    print(
        "WARNING: No complete body measurements were extracted."
    )


print()

print("CSV saved to:")

print(OUTPUT_FILE)

print()
print("======================================")
print("PROCESS COMPLETED")
print("======================================")