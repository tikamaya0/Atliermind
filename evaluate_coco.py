import os
import json
import math
import csv
import cv2
import mediapipe as mp


# ============================================================
# PATHS
# ============================================================

# Current script location:
# researchbodytype/
# └── mediapipe/
#     └── body/
#         └── evaluate_coco.py
#
# Therefore we go up:
# body -> mediapipe -> researchbodytype

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)


# COCO annotation file
ANNOTATION_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "annotations",
    "person_keypoints_val2017.json"
)


# COCO sample images
IMAGE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "sample50"
)


# MediaPipe body model
MODEL_PATH = os.path.join(
    BASE_DIR,
    "mediapipe",
    "body",
    "pose_landmarker_full.task"
)


# Output CSV
OUTPUT_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "coco_landmark_evaluation.csv"
)


# ============================================================
# CHECK PATHS
# ============================================================

print("Project folder:")
print(BASE_DIR)

print("\nAnnotation file:")
print(ANNOTATION_FILE)

print("\nImage directory:")
print(IMAGE_DIR)

print("\nModel path:")
print(MODEL_PATH)

print("\nOutput file:")
print(OUTPUT_FILE)


if not os.path.exists(ANNOTATION_FILE):
    print("\nERROR: COCO annotation file not found!")
    exit()


if not os.path.exists(IMAGE_DIR):
    print("\nERROR: COCO sample image folder not found!")
    exit()


if not os.path.exists(MODEL_PATH):
    print("\nERROR: MediaPipe model not found!")
    exit()


# ============================================================
# COCO KEYPOINT NAMES
# ============================================================

COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle"
]


# ============================================================
# MEDIAPIPE → COCO MAPPING
# ============================================================

MEDIAPIPE_TO_COCO = {

    "nose": 0,

    "left_eye": 2,
    "right_eye": 5,

    "left_ear": 7,
    "right_ear": 8,

    "left_shoulder": 11,
    "right_shoulder": 12,

    "left_elbow": 13,
    "right_elbow": 14,

    "left_wrist": 15,
    "right_wrist": 16,

    "left_hip": 23,
    "right_hip": 24,

    "left_knee": 25,
    "right_knee": 26,

    "left_ankle": 27,
    "right_ankle": 28
}


# ============================================================
# LOAD COCO ANNOTATIONS
# ============================================================

print("\nLoading COCO annotations...")

with open(
    ANNOTATION_FILE,
    "r",
    encoding="utf-8"
) as f:

    coco_data = json.load(f)


# Create image dictionary
images = {
    item["id"]: item
    for item in coco_data["images"]
}


# Group annotations by image
annotations_by_image = {}

for annotation in coco_data["annotations"]:

    image_id = annotation["image_id"]

    if image_id not in annotations_by_image:
        annotations_by_image[image_id] = []

    annotations_by_image[image_id].append(
        annotation
    )


print(
    "COCO images loaded:",
    len(images)
)

print(
    "COCO annotations loaded:",
    len(coco_data["annotations"])
)


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

print("\nLoading MediaPipe model...")

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


options = PoseLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=VisionRunningMode.IMAGE,

    num_poses=1
)


# ============================================================
# DISTANCE / ERROR FUNCTION
# ============================================================

def calculate_error(
    predicted_x,
    predicted_y,
    ground_x,
    ground_y,
    image_width,
    image_height,
    person_width,
    person_height
):

    # Convert normalized MediaPipe coordinates
    # to pixel coordinates

    predicted_pixel_x = (
        predicted_x * image_width
    )

    predicted_pixel_y = (
        predicted_y * image_height
    )


    # Pixel distance

    distance = math.sqrt(

        (
            predicted_pixel_x -
            ground_x
        ) ** 2

        +

        (
            predicted_pixel_y -
            ground_y
        ) ** 2
    )


    # Normalize by person's bounding-box diagonal

    normalization = math.sqrt(

        person_width ** 2

        +

        person_height ** 2
    )


    if normalization == 0:
        return None


    return distance / normalization


# ============================================================
# OPEN OUTPUT CSV
# ============================================================

csv_file = open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
)


writer = csv.writer(csv_file)


writer.writerow([
    "image",
    "keypoint",
    "error"
])


# ============================================================
# PROCESS IMAGES
# ============================================================

total_images = 0
processed_images = 0

total_keypoints = 0
valid_keypoints = 0

error_sum = 0.0


print("\nStarting COCO evaluation...\n")


# ============================================================
# CREATE MEDIAPIPE LANDMARKER
# ============================================================

with PoseLandmarker.create_from_options(
    options
) as landmarker:

    # --------------------------------------------------------
    # Process every image in sample50
    # --------------------------------------------------------

    for filename in sorted(
        os.listdir(IMAGE_DIR)
    ):

        if not filename.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue


        total_images += 1


        # ----------------------------------------------------
        # Find corresponding COCO image
        # ----------------------------------------------------

        matching_image = None

        for image_id, image_info in images.items():

            if image_info["file_name"] == filename:

                matching_image = image_info

                break


        if matching_image is None:

            print(
                f"Skipping {filename}: "
                "not found in COCO annotations"
            )

            continue


        image_id = matching_image["id"]


        # ----------------------------------------------------
        # Find person annotations
        # ----------------------------------------------------

        annotations = annotations_by_image.get(
            image_id,
            []
        )


        if len(annotations) == 0:

            print(
                f"Skipping {filename}: "
                "no person annotation"
            )

            continue


        # ----------------------------------------------------
        # Select largest person
        # ----------------------------------------------------

        annotation = max(
            annotations,
            key=lambda x: x["area"]
        )


        keypoints = annotation["keypoints"]

        bbox = annotation["bbox"]

        (
            bbox_x,
            bbox_y,
            bbox_width,
            bbox_height
        ) = bbox


        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        image_path = os.path.join(
            IMAGE_DIR,
            filename
        )


        image = cv2.imread(
            image_path
        )


        if image is None:

            print(
                f"Skipping {filename}: "
                "could not load image"
            )

            continue


        height, width = image.shape[:2]


        # ----------------------------------------------------
        # Convert image to MediaPipe format
        # ----------------------------------------------------

        image_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )


        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_rgb
        )


        # ----------------------------------------------------
        # Run MediaPipe
        # ----------------------------------------------------

        result = landmarker.detect(
            mp_image
        )


        if not result.pose_landmarks:

            print(
                f"Skipping {filename}: "
                "MediaPipe detected no person"
            )

            continue


        landmarks = result.pose_landmarks[0]


        processed_images += 1


        # ----------------------------------------------------
        # Compare 17 COCO keypoints
        # ----------------------------------------------------

        for (
            coco_index,
            keypoint_name
        ) in enumerate(COCO_KEYPOINTS):


            total_keypoints += 1


            # COCO format:
            # x, y, visibility

            x = keypoints[
                coco_index * 3
            ]

            y = keypoints[
                coco_index * 3 + 1
            ]

            visibility = keypoints[
                coco_index * 3 + 2
            ]


            # ------------------------------------------------
            # Skip keypoints not labeled
            # ------------------------------------------------

            if visibility == 0:

                continue


            # ------------------------------------------------
            # Find corresponding MediaPipe landmark
            # ------------------------------------------------

            mp_index = MEDIAPIPE_TO_COCO[
                keypoint_name
            ]


            mp_landmark = landmarks[
                mp_index
            ]


            # ------------------------------------------------
            # Calculate normalized error
            # ------------------------------------------------

            error = calculate_error(

                mp_landmark.x,
                mp_landmark.y,

                x,
                y,

                width,
                height,

                bbox_width,
                bbox_height
            )


            if error is not None:

                valid_keypoints += 1

                error_sum += error


                writer.writerow([

                    filename,

                    keypoint_name,

                    round(error, 6)

                ])


        print(
            f"Processed: {filename}"
        )


# ============================================================
# CLOSE CSV
# ============================================================

csv_file.close()


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n======================================")
print("COCO LANDMARK EVALUATION COMPLETE")
print("======================================")


print(
    f"Images found: {total_images}"
)


print(
    f"Images evaluated: {processed_images}"
)


print(
    f"Total keypoints checked: {total_keypoints}"
)


print(
    f"Valid keypoints: {valid_keypoints}"
)


# ============================================================
# AVERAGE ERROR
# ============================================================

if valid_keypoints > 0:

    average_error = (
        error_sum /
        valid_keypoints
    )


    print(
        f"Average normalized landmark error: "
        f"{average_error:.4f}"
    )

else:

    print(
        "No valid keypoints were evaluated."
    )


# ============================================================
# OUTPUT LOCATION
# ============================================================

print("\nCSV saved to:")
print(OUTPUT_FILE)