import os
import cv2
import csv
import numpy as np
import mediapipe as mp


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_DIR = os.path.join(
    BASE_DIR,
    "..",
    "..",
    "dataset",
    "undertone_test"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "face_landmarker.task"
)

OUTPUT_CSV = os.path.join(
    BASE_DIR,
    "undertone_results.csv"
)


# ============================================================
# SETTINGS
# ============================================================

# Initial experimental thresholds.
# These are NOT taken directly from Paper 1.
WARM_THRESHOLD = 0.10
COOL_THRESHOLD = -0.10

# Skin-region quality thresholds
LOW_PIXEL_LIMIT = 500
MEDIUM_PIXEL_LIMIT = 1000


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clamp(value, minimum=-1.0, maximum=1.0):
    return max(minimum, min(maximum, value))


def classify_quality(pixel_count):

    if pixel_count < LOW_PIXEL_LIMIT:
        return "LOW"

    elif pixel_count < MEDIUM_PIXEL_LIMIT:
        return "MEDIUM"

    else:
        return "GOOD"


def classify_undertone(normalized_difference):

    if normalized_difference > WARM_THRESHOLD:
        return "WARM"

    elif normalized_difference < COOL_THRESHOLD:
        return "COOL"

    else:
        return "NEUTRAL"


def calculate_confidence(normalized_difference, quality):

    # Distance from the neutral region
    if normalized_difference >= 0:
        distance = normalized_difference - WARM_THRESHOLD
    else:
        distance = abs(normalized_difference) - abs(COOL_THRESHOLD)

    # Maximum useful distance for scaling confidence
    confidence = clamp(distance / 0.40, 0.0, 1.0) * 100

    # Reduce confidence when the skin region contains
    # relatively few valid pixels.
    if quality == "LOW":
        confidence *= 0.60

    elif quality == "MEDIUM":
        confidence *= 0.85

    return round(confidence, 2)


# ============================================================
# FACE LANDMARK INDICES
# ============================================================

FACE_OVAL = [
    10, 338, 297, 332, 284,
    251, 389, 356, 454, 323,
    361, 288, 397, 365, 379,
    378, 400, 377, 152, 148,
    176, 149, 150, 136, 172,
    58, 132, 93, 234, 127,
    162, 21, 54, 103, 67
]


# Eyes
LEFT_EYE = [
    33, 133, 160, 159, 158,
    157, 173, 144, 145, 153
]

RIGHT_EYE = [
    362, 263, 387, 386, 385,
    384, 398, 373, 374, 380
]


# Eyebrows
LEFT_EYEBROW = [
    70, 63, 105, 66, 107,
    55, 65, 52, 53
]

RIGHT_EYEBROW = [
    300, 293, 334, 296, 336,
    285, 295, 282, 283
]


# Lips
LIPS = [
    61, 146, 91, 181, 84,
    17, 314, 405, 321, 375,
    291, 308, 324, 318, 402,
    317, 14, 87, 178, 88,
    95, 185, 40, 39, 37
]


# Nose region
NOSE = [
    1, 2, 98, 327, 168,
    197, 5, 4, 195, 94,
    326, 358, 250, 290, 305
]


# Left cheek
LEFT_CHEEK = [
    50, 101, 118, 117,
    111, 123, 147, 192,
    213, 147, 187, 207
]


# Right cheek
RIGHT_CHEEK = [
    280, 330, 347, 346,
    340, 352, 376, 416,
    433, 376, 411, 427
]


# ============================================================
# LANDMARK → PIXEL COORDINATES
# ============================================================

def landmarks_to_points(landmarks, width, height):

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        x = max(0, min(width - 1, x))
        y = max(0, min(height - 1, y))

        points.append([x, y])

    return np.array(points, dtype=np.int32)


# ============================================================
# CREATE POLYGON MASK
# ============================================================

def create_polygon_mask(points, indices, height, width):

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
# CREATE SKIN REGION
# ============================================================

def extract_skin_region(
    image,
    face_landmarks
):

    height, width = image.shape[:2]

    points = landmarks_to_points(
        face_landmarks,
        width,
        height
    )

    # --------------------------------------------------------
    # Face mask
    # --------------------------------------------------------

    face_mask = create_polygon_mask(
        points,
        FACE_OVAL,
        height,
        width
    )

    # --------------------------------------------------------
    # Exclusion mask
    # --------------------------------------------------------

    exclusion_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    exclusion_regions = [
        LEFT_EYE,
        RIGHT_EYE,
        LEFT_EYEBROW,
        RIGHT_EYEBROW,
        LIPS,
        NOSE
    ]

    for region in exclusion_regions:

        region_mask = create_polygon_mask(
            points,
            region,
            height,
            width
        )

        exclusion_mask = cv2.bitwise_or(
            exclusion_mask,
            region_mask
        )

    # --------------------------------------------------------
    # Cheek regions
    # --------------------------------------------------------

    left_cheek_mask = create_polygon_mask(
        points,
        LEFT_CHEEK,
        height,
        width
    )

    right_cheek_mask = create_polygon_mask(
        points,
        RIGHT_CHEEK,
        height,
        width
    )

    cheek_mask = cv2.bitwise_or(
        left_cheek_mask,
        right_cheek_mask
    )

    # --------------------------------------------------------
    # Keep only cheek pixels inside face
    # --------------------------------------------------------

    skin_mask = cv2.bitwise_and(
        cheek_mask,
        face_mask
    )

    # Remove eyes, eyebrows, lips and nose
    skin_mask = cv2.bitwise_and(
        skin_mask,
        cv2.bitwise_not(exclusion_mask)
    )

    # --------------------------------------------------------
    # Morphological cleanup
    # --------------------------------------------------------

    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    skin_mask = cv2.morphologyEx(
        skin_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    skin_mask = cv2.morphologyEx(
        skin_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # --------------------------------------------------------
    # Remove tiny connected components
    # --------------------------------------------------------

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        skin_mask,
        connectivity=8
    )

    cleaned_mask = np.zeros_like(
        skin_mask
    )

    for label in range(1, num_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        if area >= 30:

            cleaned_mask[
                labels == label
            ] = 255

    return cleaned_mask


# ============================================================
# EXTRACT MEDIAN SKIN RGB
# ============================================================

def get_median_skin_rgb(
    image,
    skin_mask
):

    pixels = image[
        skin_mask > 0
    ]

    if len(pixels) == 0:

        return None, 0

    # OpenCV stores images as BGR.
    # Convert to RGB before calculating colour values.

    pixels_rgb = pixels[:, ::-1]

    median_rgb = np.median(
        pixels_rgb,
        axis=0
    )

    return median_rgb, len(pixels_rgb)


# ============================================================
# RGB → CIELAB
# ============================================================

def rgb_to_lab(
    median_rgb
):

    rgb_pixel = np.uint8(
        [[median_rgb]]
    )

    bgr_pixel = cv2.cvtColor(
        rgb_pixel,
        cv2.COLOR_RGB2BGR
    )

    lab_pixel = cv2.cvtColor(
        bgr_pixel,
        cv2.COLOR_BGR2LAB
    )

    L_opencv = float(
        lab_pixel[0, 0, 0]
    )

    A_opencv = float(
        lab_pixel[0, 0, 1]
    )

    B_opencv = float(
        lab_pixel[0, 0, 2]
    )

    # --------------------------------------------------------
    # Convert OpenCV 8-bit LAB to approximately conventional
    # CIELAB coordinates.
    #
    # OpenCV:
    # L = 0–255
    # A = 0–255 with neutral around 128
    # B = 0–255 with neutral around 128
    #
    # Conventional:
    # L* ≈ 0–100
    # a* ≈ A - 128
    # b* ≈ B - 128
    # --------------------------------------------------------

    L_star = L_opencv * 100.0 / 255.0

    a_star = A_opencv - 128.0

    b_star = B_opencv - 128.0

    return (
        round(L_star, 2),
        round(a_star, 2),
        round(b_star, 2),
        round(L_opencv, 2),
        round(A_opencv, 2),
        round(B_opencv, 2)
    )


# ============================================================
# NORMALIZED RED–YELLOW DIFFERENCE INDEX
# ============================================================

def calculate_nrydi(
    a_star,
    b_star
):

    denominator = a_star + b_star

    # Avoid division by zero
    if abs(denominator) < 0.000001:

        return 0.0

    normalized_difference = (
        b_star - a_star
    ) / denominator

    return round(
        normalized_difference,
        4
    )


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(
    image_path,
    face_landmarker
):

    image = cv2.imread(
        image_path
    )

    if image is None:

        print(
            f"Could not read image: {image_path}"
        )

        return None

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    detection_result = (
        face_landmarker.detect(mp_image)
    )

    if not detection_result.face_landmarks:

        print(
            f"{os.path.basename(image_path)} → "
            f"No face detected"
        )

        return None

    face_landmarks = (
        detection_result.face_landmarks[0]
    )

    print(
        f"{os.path.basename(image_path)} → "
        f"{len(face_landmarks)} landmarks detected"
    )

    # --------------------------------------------------------
    # Extract cheek skin
    # --------------------------------------------------------

    skin_mask = extract_skin_region(
        image,
        face_landmarks
    )

    # --------------------------------------------------------
    # Median RGB
    # --------------------------------------------------------

    median_rgb, pixel_count = (
        get_median_skin_rgb(
            image,
            skin_mask
        )
    )

    if median_rgb is None:

        print(
            "   No valid skin pixels found"
        )

        return None

    R, G, B = [
        round(float(value), 2)
        for value in median_rgb
    ]

    # --------------------------------------------------------
    # CIELAB
    # --------------------------------------------------------

    (
        L_star,
        a_star,
        b_star,
        L_opencv,
        A_opencv,
        B_opencv
    ) = rgb_to_lab(
        median_rgb
    )

    # --------------------------------------------------------
    # Normalized Red-Yellow Difference Index
    # --------------------------------------------------------

    nrydi = calculate_nrydi(
        a_star,
        b_star
    )

    # --------------------------------------------------------
    # Undertone
    # --------------------------------------------------------

    undertone = classify_undertone(
        nrydi
    )

    # --------------------------------------------------------
    # Quality
    # --------------------------------------------------------

    quality = classify_quality(
        pixel_count
    )

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence = calculate_confidence(
        nrydi,
        quality
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        f"   Skin pixels : {pixel_count}"
    )

    print(
        f"   RGB         : "
        f"({R}, {G}, {B})"
    )

    print(
        f"   CIELAB      : "
        f"(L*={L_star}, "
        f"a*={a_star}, "
        f"b*={b_star})"
    )

    print(
        f"   NRYDI       : {nrydi}"
    )

    print(
        f"   Undertone   : {undertone}"
    )

    print(
        f"   Confidence  : {confidence}%"
    )

    print(
        f"   Quality     : {quality}"
    )

    print()

    # --------------------------------------------------------
    # Save visualization
    # --------------------------------------------------------

    visualization = image.copy()

    # Draw skin region
    visualization[
        skin_mask > 0
    ] = (
        0.5 * visualization[
            skin_mask > 0
        ]
        + 0.5 * np.array(
            [0, 255, 0]
        )
    ).astype(np.uint8)

    output_dir = os.path.join(
        BASE_DIR,
        "undertone_visualizations"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    output_path = os.path.join(
        output_dir,
        os.path.basename(image_path)
    )

    cv2.imwrite(
        output_path,
        visualization
    )

    return {
        "image": os.path.basename(image_path),

        "skin_pixels": pixel_count,

        "R": R,
        "G": G,
        "B": B,

        "L_star": L_star,
        "a_star": a_star,
        "b_star": b_star,

        "L_opencv": L_opencv,
        "A_opencv": A_opencv,
        "B_opencv": B_opencv,

        "normalized_red_yellow_difference": nrydi,

        "undertone": undertone,

        "confidence": confidence,

        "quality": quality
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("RESEARCH-BASED UNDERTONE ANALYSIS")
    print("=" * 60)
    print()

    # --------------------------------------------------------
    # Check paths
    # --------------------------------------------------------

    if not os.path.exists(MODEL_PATH):

        print(
            "ERROR: face_landmarker.task not found:"
        )

        print(
            MODEL_PATH
        )

        return

    if not os.path.exists(IMAGE_DIR):

        print(
            "ERROR: undertone_test folder not found:"
        )

        print(
            IMAGE_DIR
        )

        return

    # --------------------------------------------------------
    # Get images
    # --------------------------------------------------------

    valid_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    )

    image_files = sorted(
        [
            file
            for file in os.listdir(IMAGE_DIR)
            if file.lower().endswith(
                valid_extensions
            )
        ]
    )

    if not image_files:

        print(
            "No images found."
        )

        return

    print(
        f"Images found: {len(image_files)}"
    )

    print()

    # --------------------------------------------------------
    # MediaPipe options
    # --------------------------------------------------------

    BaseOptions = (
        mp.tasks.BaseOptions
    )

    FaceLandmarker = (
        mp.tasks.vision.FaceLandmarker
    )

    FaceLandmarkerOptions = (
        mp.tasks.vision.FaceLandmarkerOptions
    )

    VisionRunningMode = (
        mp.tasks.vision.RunningMode
    )

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1
    )

    # --------------------------------------------------------
    # Create detector
    # --------------------------------------------------------

    face_landmarker = (
        FaceLandmarker.create_from_options(
            options
        )
    )

    results = []

    # --------------------------------------------------------
    # Process images
    # --------------------------------------------------------

    for image_file in image_files:

        image_path = os.path.join(
            IMAGE_DIR,
            image_file
        )

        result = process_image(
            image_path,
            face_landmarker
        )

        if result is not None:

            results.append(
                result
            )

    # --------------------------------------------------------
    # Close MediaPipe
    # --------------------------------------------------------

    face_landmarker.close()

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    if results:

        fieldnames = [
            "image",
            "skin_pixels",

            "R",
            "G",
            "B",

            "L_star",
            "a_star",
            "b_star",

            "L_opencv",
            "A_opencv",
            "B_opencv",

            "normalized_red_yellow_difference",

            "undertone",
            "confidence",
            "quality"
        ]

        with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(
                results
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("=" * 60)
    print("UNDERTONE ANALYSIS COMPLETE!")
    print("=" * 60)

    print()

    print(
        f"Total images processed: "
        f"{len(results)}"
    )

    print(
        "Method: CIELAB + "
        "Normalized Red-Yellow Difference Index"
    )

    print(
        "No classifier was trained."
    )

    print()

    print(
        "Initial thresholds:"
    )

    print(
        f"   U > +{WARM_THRESHOLD} → WARM"
    )

    print(
        f"   U < {COOL_THRESHOLD} → COOL"
    )

    print(
        f"   Otherwise → NEUTRAL"
    )

    print()

    print(
        "CSV saved to:"
    )

    print(
        OUTPUT_CSV
    )

    print()

    print(
        "Visualizations saved to:"
    )

    print(
        os.path.join(
            BASE_DIR,
            "undertone_visualizations"
        )
    )

    print()


if __name__ == "__main__":
    main()