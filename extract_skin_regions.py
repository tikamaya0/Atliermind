import cv2
import mediapipe as mp
import numpy as np
import os


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "face_landmarker.task"
)

DATASET_DIR = os.path.join(
    BASE_DIR,
    "..",
    "..",
    "dataset",
    "undertone_test"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "skin_region_outputs"
)


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Face model not found:\n{MODEL_PATH}"
    )


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# FIND IMAGES
# ============================================================

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".JPG",
    ".JPEG",
    ".PNG"
)

image_files = sorted(
    [
        f
        for f in os.listdir(DATASET_DIR)
        if f.endswith(valid_extensions)
    ],
    key=lambda name: int(
        os.path.splitext(name)[0]
    )
    if os.path.splitext(name)[0].isdigit()
    else name
)


print("Images found:", len(image_files))
print()


# ============================================================
# LOAD MEDIAPIPE FACE LANDMARKER
# ============================================================

options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)

detector = mp.tasks.vision.FaceLandmarker.create_from_options(
    options
)


# ============================================================
# FUNCTION TO CREATE LANDMARK MASK
# ============================================================

def create_polygon_mask(
    points,
    indices,
    height,
    width
):

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    polygon = points[indices]

    cv2.fillPoly(
        mask,
        [polygon],
        255
    )

    return mask


# ============================================================
# PROCESS EACH IMAGE
# ============================================================

for image_name in image_files:

    print("=" * 60)
    print("Processing:", image_name)

    image_path = os.path.join(
        DATASET_DIR,
        image_name
    )

    image = cv2.imread(
        image_path
    )

    if image is None:

        print(
            "ERROR: Could not load image."
        )

        continue


    height, width = image.shape[:2]


    # --------------------------------------------------------
    # CONVERT TO RGB
    # --------------------------------------------------------

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )


    # --------------------------------------------------------
    # DETECT FACE
    # --------------------------------------------------------

    result = detector.detect(
        mp_image
    )


    if not result.face_landmarks:

        print(
            "WARNING: No face detected."
        )

        continue


    landmarks = result.face_landmarks[0]

    print(
        "Face detected: True"
    )

    print(
        "Facial landmarks:",
        len(landmarks)
    )


    # --------------------------------------------------------
    # CONVERT LANDMARKS TO PIXELS
    # --------------------------------------------------------

    points = np.array(
        [
            [
                int(lm.x * width),
                int(lm.y * height)
            ]
            for lm in landmarks
        ],
        dtype=np.int32
    )


    # ========================================================
    # FACE OVAL
    # ========================================================

    FACE_OVAL = [
        10, 338, 297, 332, 284, 251, 389, 356,
        454, 323, 361, 288, 397, 365, 379, 378,
        400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21,
        54, 103, 67, 109
    ]

    face_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    face_polygon = points[
        FACE_OVAL
    ]

    cv2.fillPoly(
        face_mask,
        [face_polygon],
        255
    )


    # ========================================================
    # EYES
    # ========================================================

    LEFT_EYE = [
        33, 7, 163, 144, 145,
        153, 154, 155, 133, 173,
        157, 158, 159, 160, 161,
        246
    ]

    RIGHT_EYE = [
        362, 382, 381, 380, 374,
        373, 390, 249, 263, 466,
        388, 387, 386, 385, 384,
        398
    ]


    # ========================================================
    # EYEBROWS
    # ========================================================

    LEFT_EYEBROW = [
        70, 63, 105, 66, 107,
        55, 65, 52, 53, 46
    ]

    RIGHT_EYEBROW = [
        336, 296, 334, 293, 300,
        285, 295, 282, 283, 276
    ]


    # ========================================================
    # LIPS
    # ========================================================

    LIPS = [
        61, 146, 91, 181, 84,
        17, 314, 405, 321, 375,
        291, 409, 270, 269, 267,
        0, 37, 39, 40, 185,
        61
    ]


    # ========================================================
    # NOSE
    # ========================================================

    NOSE = [
        1, 2, 98, 97, 326,
        327, 168, 197, 5, 4,
        45, 220, 115, 48,
        64, 278, 344, 440,
        275, 274
    ]


    # ========================================================
    # CREATE EXCLUSION MASKS
    # ========================================================

    left_eye_mask = create_polygon_mask(
        points,
        LEFT_EYE,
        height,
        width
    )

    right_eye_mask = create_polygon_mask(
        points,
        RIGHT_EYE,
        height,
        width
    )

    left_eyebrow_mask = create_polygon_mask(
        points,
        LEFT_EYEBROW,
        height,
        width
    )

    right_eyebrow_mask = create_polygon_mask(
        points,
        RIGHT_EYEBROW,
        height,
        width
    )

    lips_mask = create_polygon_mask(
        points,
        LIPS,
        height,
        width
    )

    nose_mask = create_polygon_mask(
        points,
        NOSE,
        height,
        width
    )


    # ========================================================
    # COMBINE EXCLUDED AREAS
    # ========================================================

    excluded_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for exclusion in [
        left_eye_mask,
        right_eye_mask,
        left_eyebrow_mask,
        right_eyebrow_mask,
        lips_mask,
        nose_mask
    ]:

        excluded_mask = cv2.bitwise_or(
            excluded_mask,
            exclusion
        )


    # ========================================================
    # INITIAL SKIN AREA
    # ========================================================

    skin_area = face_mask.copy()

    skin_area[
        excluded_mask > 0
    ] = 0


    # ========================================================
    # FACE BOUNDING BOX
    # ========================================================

    x, y, w, h = cv2.boundingRect(
        face_polygon
    )


    # ========================================================
    # CHEEK MASK
    # ========================================================

    cheek_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )


    # --------------------------------------------------------
    # LEFT CHEEK
    # --------------------------------------------------------

    left_cheek = np.array(
        [
            [
                int(x + 0.15 * w),
                int(y + 0.43 * h)
            ],
            [
                int(x + 0.38 * w),
                int(y + 0.43 * h)
            ],
            [
                int(x + 0.42 * w),
                int(y + 0.60 * h)
            ],
            [
                int(x + 0.37 * w),
                int(y + 0.76 * h)
            ],
            [
                int(x + 0.18 * w),
                int(y + 0.72 * h)
            ],
            [
                int(x + 0.10 * w),
                int(y + 0.57 * h)
            ]
        ],
        dtype=np.int32
    )


    # --------------------------------------------------------
    # RIGHT CHEEK
    # --------------------------------------------------------

    right_cheek = np.array(
        [
            [
                int(x + 0.62 * w),
                int(y + 0.43 * h)
            ],
            [
                int(x + 0.85 * w),
                int(y + 0.43 * h)
            ],
            [
                int(x + 0.90 * w),
                int(y + 0.57 * h)
            ],
            [
                int(x + 0.82 * w),
                int(y + 0.72 * h)
            ],
            [
                int(x + 0.63 * w),
                int(y + 0.76 * h)
            ],
            [
                int(x + 0.58 * w),
                int(y + 0.60 * h)
            ]
        ],
        dtype=np.int32
    )


    cv2.fillPoly(
        cheek_mask,
        [left_cheek],
        255
    )

    cv2.fillPoly(
        cheek_mask,
        [right_cheek],
        255
    )


    # ========================================================
    # FINAL SKIN MASK
    # ========================================================

    final_mask = cv2.bitwise_and(
        cheek_mask,
        skin_area
    )


    # ========================================================
    # REMOVE SMALL COMPONENTS
    # ========================================================

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            final_mask,
            connectivity=8
        )
    )

    clean_mask = np.zeros_like(
        final_mask
    )

    for i in range(
        1,
        num_labels
    ):

        area = stats[
            i,
            cv2.CC_STAT_AREA
        ]

        if area > 100:

            clean_mask[
                labels == i
            ] = 255


    final_mask = clean_mask


    # ========================================================
    # EXTRACT SKIN PIXELS
    # ========================================================

    pixels = image[
        final_mask > 0
    ]

    print(
        "Selected skin pixels:",
        len(pixels)
    )


    # ========================================================
    # VISUALIZATION
    # ========================================================

    output = image.copy()


    # Green = selected skin

    green_overlay = output.copy()

    green_overlay[
        final_mask > 0
    ] = (0, 255, 0)

    output = cv2.addWeighted(
        output,
        0.65,
        green_overlay,
        0.35,
        0
    )


    # Red = excluded regions

    red_overlay = output.copy()

    red_overlay[
        excluded_mask > 0
    ] = (0, 0, 255)

    output = cv2.addWeighted(
        output,
        0.75,
        red_overlay,
        0.25,
        0
    )


    # ========================================================
    # DRAW LANDMARKS
    # ========================================================

    for px, py in points:

        cv2.circle(
            output,
            (px, py),
            1,
            (255, 255, 0),
            -1
        )


    # ========================================================
    # SAVE VISUALIZATION
    # ========================================================

    output_path = os.path.join(
        OUTPUT_DIR,
        image_name
    )

    success = cv2.imwrite(
        output_path,
        output
    )


    if success:

        print(
            "Visualization saved:"
        )

        print(
            output_path
        )

    else:

        print(
            "ERROR: Could not save visualization."
        )


    print()


# ============================================================
# CLOSE DETECTOR
# ============================================================

detector.close()


print("=" * 60)
print("BATCH PROCESSING COMPLETED")
print("Total images:", len(image_files))
print("Output folder:")
print(OUTPUT_DIR)
print("=" * 60)