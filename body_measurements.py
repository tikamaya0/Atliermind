import os
import csv
import math
import mediapipe as mp
import cv2

# ============================================================
# PATHS
# ============================================================

# Current file:
# researchbodytype/
# └── mediapipe/
#     └── body/
#         └── coco_body_features.py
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
# IMAGE DIRECTORY
# ============================================================

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "sample50"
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
# OUTPUT CSV
# ============================================================

OUTPUT_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "coco_body_features.csv"
)


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

BaseOptions = mp.tasks.BaseOptions

PoseLandmarker = mp.tasks.vision.PoseLandmarker

PoseLandmarkerOptions = (
    mp.tasks.vision.PoseLandmarkerOptions
)

VisionRunningMode = mp.tasks.vision.RunningMode


options = PoseLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=VisionRunningMode.IMAGE,

    num_poses=1
)


# ============================================================
# DISTANCE FUNCTION
# ============================================================

def distance(point1, point2):

    dx = point1.x - point2.x

    dy = point1.y - point2.y

    dz = point1.z - point2.z

    return math.sqrt(
        dx * dx +
        dy * dy +
        dz * dz
    )


# ============================================================
# BODY MEASUREMENT FUNCTION
# ============================================================

def calculate_measurements(landmarks):

    # MediaPipe landmark indices

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12

    LEFT_HIP = 23
    RIGHT_HIP = 24

    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28


    # --------------------------------------------------------
    # Shoulder width
    # --------------------------------------------------------

    shoulder_width = distance(

        landmarks[LEFT_SHOULDER],

        landmarks[RIGHT_SHOULDER]

    )


    # --------------------------------------------------------
    # Hip width
    # --------------------------------------------------------

    hip_width = distance(

        landmarks[LEFT_HIP],

        landmarks[RIGHT_HIP]

    )


    # --------------------------------------------------------
    # Shoulder midpoint
    # --------------------------------------------------------

    shoulder_mid_x = (

        landmarks[LEFT_SHOULDER].x +

        landmarks[RIGHT_SHOULDER].x

    ) / 2


    shoulder_mid_y = (

        landmarks[LEFT_SHOULDER].y +

        landmarks[RIGHT_SHOULDER].y

    ) / 2


    shoulder_mid_z = (

        landmarks[LEFT_SHOULDER].z +

        landmarks[RIGHT_SHOULDER].z

    ) / 2


    # --------------------------------------------------------
    # Hip midpoint
    # --------------------------------------------------------

    hip_mid_x = (

        landmarks[LEFT_HIP].x +

        landmarks[RIGHT_HIP].x

    ) / 2


    hip_mid_y = (

        landmarks[LEFT_HIP].y +

        landmarks[RIGHT_HIP].y

    ) / 2


    hip_mid_z = (

        landmarks[LEFT_HIP].z +

        landmarks[RIGHT_HIP].z

    ) / 2


    # --------------------------------------------------------
    # Torso length
    # --------------------------------------------------------

    torso_length = math.sqrt(

        (shoulder_mid_x - hip_mid_x) ** 2 +

        (shoulder_mid_y - hip_mid_y) ** 2 +

        (shoulder_mid_z - hip_mid_z) ** 2

    )


    # --------------------------------------------------------
    # Left leg
    # --------------------------------------------------------

    left_leg = distance(

        landmarks[LEFT_HIP],

        landmarks[LEFT_ANKLE]

    )


    # --------------------------------------------------------
    # Right leg
    # --------------------------------------------------------

    right_leg = distance(

        landmarks[RIGHT_HIP],

        landmarks[RIGHT_ANKLE]

    )


    # --------------------------------------------------------
    # Average leg length
    # --------------------------------------------------------

    leg_length = (
        left_leg +
        right_leg
    ) / 2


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
# MAIN FUNCTION
# ============================================================

def main():

    print(
        "Starting MediaPipe COCO evaluation..."
    )

    print()


    # ========================================================
    # CHECK MODEL
    # ========================================================

    if not os.path.exists(MODEL_PATH):

        print(
            "ERROR: MediaPipe model not found:"
        )

        print(MODEL_PATH)

        return


    # ========================================================
    # CHECK IMAGE DIRECTORY
    # ========================================================

    if not os.path.exists(IMAGE_DIR):

        print(
            "ERROR: COCO sample folder not found:"
        )

        print(IMAGE_DIR)

        return


    # ========================================================
    # GET IMAGE FILES
    # ========================================================

    image_files = [

        f

        for f in os.listdir(IMAGE_DIR)

        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )

    ]


    image_files.sort()


    print(
        f"Images found: {len(image_files)}"
    )

    print()


    results = []


    # ========================================================
    # CREATE MEDIAPIPE LANDMARKER
    # ========================================================

    with PoseLandmarker.create_from_options(
        options
    ) as landmarker:


        # ====================================================
        # PROCESS EACH IMAGE
        # ====================================================

        for index, filename in enumerate(
            image_files,
            start=1
        ):


            image_path = os.path.join(
                IMAGE_DIR,
                filename
            )


            print(
                f"[{index}/{len(image_files)}] "
                f"Processing {filename}"
            )


            # ------------------------------------------------
            # Load image
            # ------------------------------------------------

            image = cv2.imread(
                image_path
            )


            if image is None:

                print(
                    "  Could not load image."
                )

                continue


            # ------------------------------------------------
            # Convert BGR -> RGB
            # ------------------------------------------------

            image_rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )


            # ------------------------------------------------
            # Convert to MediaPipe image
            # ------------------------------------------------

            mp_image = mp.Image(

                image_format=mp.ImageFormat.SRGB,

                data=image_rgb

            )


            # ------------------------------------------------
            # Run MediaPipe
            # ------------------------------------------------

            detection_result = (
                landmarker.detect(mp_image)
            )


            # ------------------------------------------------
            # Check detection
            # ------------------------------------------------

            if not detection_result.pose_landmarks:

                print(
                    "  No person detected."
                )


                results.append({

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


            # ------------------------------------------------
            # Use first detected person
            # ------------------------------------------------

            landmarks = (
                detection_result.pose_landmarks[0]
            )


            # ------------------------------------------------
            # Calculate measurements
            # ------------------------------------------------

            measurements = (
                calculate_measurements(
                    landmarks
                )
            )


            print(
                "  Person detected."
            )


            print(
                f"  Shoulder width: "
                f"{measurements['shoulder_width']:.4f}"
            )


            print(
                f"  Hip width: "
                f"{measurements['hip_width']:.4f}"
            )


            print(
                f"  Torso length: "
                f"{measurements['torso_length']:.4f}"
            )


            print(
                f"  Leg length: "
                f"{measurements['leg_length']:.4f}"
            )


            print(
                f"  Shoulder/Hip ratio: "
                f"{measurements['shoulder_hip_ratio']:.4f}"
            )


            print(
                f"  Torso/Leg ratio: "
                f"{measurements['torso_leg_ratio']:.4f}"
            )


            # ------------------------------------------------
            # Store result
            # ------------------------------------------------

            results.append({

                "image_name": filename,

                "person_detected": 1,

                **measurements

            })


    # ========================================================
    # SAVE CSV
    # ========================================================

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

        newline="",

        encoding="utf-8"

    ) as csvfile:

        writer = csv.DictWriter(

            csvfile,

            fieldnames=fieldnames

        )


        writer.writeheader()

        writer.writerows(results)


    # ========================================================
    # SUMMARY
    # ========================================================

    detected = sum(

        1

        for r in results

        if r["person_detected"] == 1

    )


    not_detected = (

        len(results) -
        detected

    )


    print()

    print(
        "======================================"
    )

    print(
        "COCO MEDIAPIPE MEASUREMENT COMPLETE"
    )

    print(
        "======================================"
    )


    print(
        f"Images processed: {len(results)}"
    )

    print(
        f"Persons detected: {detected}"
    )

    print(
        f"Persons not detected: {not_detected}"
    )


    print()

    print(
        "CSV saved to:"
    )

    print(
        OUTPUT_CSV
    )


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()