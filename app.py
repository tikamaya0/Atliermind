import os
import joblib
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MEDIAPIPE_DIR = os.path.join(
    BASE_DIR,
    "mediapipe"
)

FACE_DIR = os.path.join(
    MEDIAPIPE_DIR,
    "face"
)

BODY_DIR = os.path.join(
    MEDIAPIPE_DIR,
    "body"
)


# ============================================================
# AUTOMATIC FILE SEARCH
# ============================================================

def find_file_recursive(filename_patterns):

    for root, dirs, files in os.walk(BASE_DIR):

        for file in files:

            if file in filename_patterns:

                return os.path.join(root, file)

    return None


# ============================================================
# FIND BODY MODEL
# ============================================================

BODY_MODEL_PATH = find_file_recursive([
    "body_type_model.pkl",
    "random_forest_model.pkl",
    "body_model.pkl",
    "body_type_rf.pkl",
    "random_forest_body_type.pkl"
])


# ============================================================
# FIND BODY LABEL ENCODER
# ============================================================

BODY_ENCODER_PATH = find_file_recursive([
    "body_type_label_encoder.pkl"
])


# ============================================================
# FIND POSE MODEL
# ============================================================

POSE_MODEL_PATH = find_file_recursive([
    "pose_landmarker_full.task",
    "pose_landmarker_full (1).task"
])


# ============================================================
# FIND FACE MODEL
# ============================================================

FACE_MODEL_PATH = find_file_recursive([
    "face_landmarker.task"
])


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Outfit Recommendation",
    page_icon="👗",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title(
    "👗 AI Outfit Recommendation System"
)

st.write(
    "Upload a body image and a separate face image "
    "to estimate body type, skin undertone, "
    "and suitable outfit colours."
)


# ============================================================
# MODEL STATUS
# ============================================================

with st.expander(
    "🔧 Model Status",
    expanded=False
):

    if BODY_MODEL_PATH:

        st.success(
            f"Random Forest model found:\n\n"
            f"{BODY_MODEL_PATH}"
        )

    else:

        st.error(
            "Body-type Random Forest model was not found."
        )


    if BODY_ENCODER_PATH:

        st.success(
            f"Body-type label encoder found:\n\n"
            f"{BODY_ENCODER_PATH}"
        )

    else:

        st.error(
            "Body-type label encoder was not found."
        )


    if POSE_MODEL_PATH:

        st.success(
            f"MediaPipe Pose model found:\n\n"
            f"{POSE_MODEL_PATH}"
        )

    else:

        st.error(
            "MediaPipe Pose model was not found."
        )


    if FACE_MODEL_PATH:

        st.success(
            f"MediaPipe Face model found:\n\n"
            f"{FACE_MODEL_PATH}"
        )

    else:

        st.error(
            "MediaPipe Face Landmarker model was not found."
        )


# ============================================================
# LOAD RANDOM FOREST MODEL
# ============================================================

body_model = None

if BODY_MODEL_PATH:

    try:

        body_model = joblib.load(
            BODY_MODEL_PATH
        )

    except Exception as e:

        st.error(
            f"Could not load body model: {e}"
        )


# ============================================================
# LOAD BODY LABEL ENCODER
# ============================================================

body_label_encoder = None

if BODY_ENCODER_PATH:

    try:

        body_label_encoder = joblib.load(
            BODY_ENCODER_PATH
        )

    except Exception as e:

        st.error(
            f"Could not load body-type label encoder: {e}"
        )


# ============================================================
# CREATE MEDIAPIPE POSE LANDMARKER
# ============================================================

pose_landmarker = None

if POSE_MODEL_PATH:

    try:

        base_options = python.BaseOptions(
            model_asset_path=POSE_MODEL_PATH
        )

        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1
        )

        pose_landmarker = (
            vision.PoseLandmarker.create_from_options(
                options
            )
        )

    except Exception as e:

        st.error(
            f"Could not initialize Pose Landmarker: {e}"
        )


# ============================================================
# CREATE MEDIAPIPE FACE LANDMARKER
# ============================================================

face_landmarker = None

if FACE_MODEL_PATH:

    try:

        base_options = python.BaseOptions(
            model_asset_path=FACE_MODEL_PATH
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1
        )

        face_landmarker = (
            vision.FaceLandmarker.create_from_options(
                options
            )
        )

    except Exception as e:

        st.error(
            f"Could not initialize Face Landmarker: {e}"
        )


# ============================================================
# IMAGE UPLOAD SECTION
# ============================================================

st.header(
    "📸 Upload Images"
)

st.write(
    "Please upload two separate images. "
    "The body image is used only for body-shape analysis, "
    "while the face image is used only for skin-undertone analysis."
)


body_col, face_col = st.columns(2)


# ============================================================
# BODY IMAGE UPLOAD
# ============================================================

with body_col:

    st.subheader(
        "👗 Body Image"
    )

    st.caption(
        "Use a full-body, front-facing image where the "
        "shoulders, hips, and ankles are visible."
    )

    body_uploaded_file = st.file_uploader(
        "Upload body image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ],
        key="body_image"
    )


# ============================================================
# FACE IMAGE UPLOAD
# ============================================================

with face_col:

    st.subheader(
        "😊 Face Image"
    )

    st.caption(
        "Use a clear, front-facing face image with good "
        "lighting and minimal makeup if possible."
    )

    face_uploaded_file = st.file_uploader(
        "Upload face image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ],
        key="face_image"
    )


# ============================================================
# INITIAL VARIABLES
# ============================================================

body_features = None
body_prediction = None

undertone = None
undertone_data = None
skin_pixels = None


# ============================================================
# BODY FEATURE EXTRACTION
# ============================================================

def extract_body_features(image_rgb):

    if pose_landmarker is None:

        return None

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_rgb
    )

    result = pose_landmarker.detect(
        mp_image
    )

    if not result.pose_landmarks:

        return None

    landmarks = result.pose_landmarks[0]


    # --------------------------------------------------------
    # MediaPipe Pose indexes
    # --------------------------------------------------------

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12

    LEFT_HIP = 23
    RIGHT_HIP = 24

    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28


    # --------------------------------------------------------
    # Distance function
    # --------------------------------------------------------

    def distance(p1, p2):

        return np.sqrt(
            (p1.x - p2.x) ** 2 +
            (p1.y - p2.y) ** 2 +
            (p1.z - p2.z) ** 2
        )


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

    torso_length = np.sqrt(
        (shoulder_mid_x - hip_mid_x) ** 2 +
        (shoulder_mid_y - hip_mid_y) ** 2 +
        (shoulder_mid_z - hip_mid_z) ** 2
    )


    # --------------------------------------------------------
    # Leg length
    # --------------------------------------------------------

    leg_length_left = distance(
        landmarks[LEFT_HIP],
        landmarks[LEFT_ANKLE]
    )

    leg_length_right = distance(
        landmarks[RIGHT_HIP],
        landmarks[RIGHT_ANKLE]
    )

    leg_length = (
        leg_length_left +
        leg_length_right
    ) / 2


    # --------------------------------------------------------
    # Ratios
    # --------------------------------------------------------

    if hip_width != 0:

        shoulder_hip_ratio = (
            shoulder_width /
            hip_width
        )

    else:

        shoulder_hip_ratio = 0


    if leg_length != 0:

        torso_leg_ratio = (
            torso_length /
            leg_length
        )

    else:

        torso_leg_ratio = 0


    # --------------------------------------------------------
    # Return features
    # --------------------------------------------------------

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
# FACE SKIN REGION EXTRACTION
# ============================================================

def extract_skin_pixels(
    image_rgb,
    face_result
):

    if not face_result.face_landmarks:

        return None

    landmarks = (
        face_result.face_landmarks[0]
    )

    height, width, _ = (
        image_rgb.shape
    )


    # --------------------------------------------------------
    # Convert landmarks to image coordinates
    # --------------------------------------------------------

    points = []

    for landmark in landmarks:

        x = int(
            landmark.x * width
        )

        y = int(
            landmark.y * height
        )

        x = max(
            0,
            min(width - 1, x)
        )

        y = max(
            0,
            min(height - 1, y)
        )

        points.append(
            (x, y)
        )


    # --------------------------------------------------------
    # Face bounds
    # --------------------------------------------------------

    xs = [
        p[0]
        for p in points
    ]

    ys = [
        p[1]
        for p in points
    ]

    min_x = max(
        0,
        int(min(xs))
    )

    max_x = min(
        width - 1,
        int(max(xs))
    )

    min_y = max(
        0,
        int(min(ys))
    )

    max_y = min(
        height - 1,
        int(max(ys))
    )

    face_width = (
        max_x - min_x
    )

    face_height = (
        max_y - min_y
    )


    # --------------------------------------------------------
    # Face mask
    # --------------------------------------------------------

    face_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    center = (
        (min_x + max_x) // 2,
        (min_y + max_y) // 2
    )

    axes = (
        max(
            1,
            face_width // 2
        ),
        max(
            1,
            face_height // 2
        )
    )

    cv2.ellipse(
        face_mask,
        center,
        axes,
        0,
        0,
        360,
        255,
        -1
    )


    # --------------------------------------------------------
    # Exclusion mask
    # --------------------------------------------------------

    exclusion_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )


    # --------------------------------------------------------
    # Eyes + eyebrows
    # --------------------------------------------------------

    eye_y1 = int(
        min_y +
        face_height * 0.25
    )

    eye_y2 = int(
        min_y +
        face_height * 0.48
    )

    eye_x1 = int(
        min_x +
        face_width * 0.15
    )

    eye_x2 = int(
        min_x +
        face_width * 0.85
    )

    cv2.rectangle(
        exclusion_mask,
        (eye_x1, eye_y1),
        (eye_x2, eye_y2),
        255,
        -1
    )


    # --------------------------------------------------------
    # Nose
    # --------------------------------------------------------

    nose_y1 = int(
        min_y +
        face_height * 0.38
    )

    nose_y2 = int(
        min_y +
        face_height * 0.70
    )

    nose_x1 = int(
        min_x +
        face_width * 0.38
    )

    nose_x2 = int(
        min_x +
        face_width * 0.62
    )

    cv2.rectangle(
        exclusion_mask,
        (nose_x1, nose_y1),
        (nose_x2, nose_y2),
        255,
        -1
    )


    # --------------------------------------------------------
    # Mouth / lips
    # --------------------------------------------------------

    mouth_y1 = int(
        min_y +
        face_height * 0.65
    )

    mouth_y2 = int(
        min_y +
        face_height * 0.83
    )

    mouth_x1 = int(
        min_x +
        face_width * 0.30
    )

    mouth_x2 = int(
        min_x +
        face_width * 0.70
    )

    cv2.rectangle(
        exclusion_mask,
        (mouth_x1, mouth_y1),
        (mouth_x2, mouth_y2),
        255,
        -1
    )


    # --------------------------------------------------------
    # Cheek mask
    # --------------------------------------------------------

    cheek_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )


    # Left cheek

    left_cheek = np.array([
        [
            int(
                min_x +
                face_width * 0.10
            ),
            int(
                min_y +
                face_height * 0.43
            )
        ],
        [
            int(
                min_x +
                face_width * 0.40
            ),
            int(
                min_y +
                face_height * 0.40
            )
        ],
        [
            int(
                min_x +
                face_width * 0.42
            ),
            int(
                min_y +
                face_height * 0.68
            )
        ],
        [
            int(
                min_x +
                face_width * 0.12
            ),
            int(
                min_y +
                face_height * 0.72
            )
        ]
    ], dtype=np.int32)


    # Right cheek

    right_cheek = np.array([
        [
            int(
                min_x +
                face_width * 0.60
            ),
            int(
                min_y +
                face_height * 0.40
            )
        ],
        [
            int(
                min_x +
                face_width * 0.90
            ),
            int(
                min_y +
                face_height * 0.43
            )
        ],
        [
            int(
                min_x +
                face_width * 0.88
            ),
            int(
                min_y +
                face_height * 0.72
            )
        ],
        [
            int(
                min_x +
                face_width * 0.58
            ),
            int(
                min_y +
                face_height * 0.68
            )
        ]
    ], dtype=np.int32)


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


    # --------------------------------------------------------
    # Final skin mask
    # --------------------------------------------------------

    skin_mask = cv2.bitwise_and(
        face_mask,
        cheek_mask
    )

    skin_mask = cv2.bitwise_and(
        skin_mask,
        cv2.bitwise_not(
            exclusion_mask
        )
    )


    # --------------------------------------------------------
    # Extract pixels
    # --------------------------------------------------------

    pixels = image_rgb[
        skin_mask > 0
    ]

    if len(pixels) == 0:

        return None

    return pixels


# ============================================================
# UNDERTONE ANALYSIS
# ============================================================

def analyze_undertone(
    skin_pixels
):

    # Preliminary thresholds

    WARM_THRESHOLD = 0.10
    COOL_THRESHOLD = -0.10


    # Pixel quality thresholds

    LOW_PIXEL_LIMIT = 500
    MEDIUM_PIXEL_LIMIT = 1000


    # --------------------------------------------------------
    # Median RGB
    # --------------------------------------------------------

    median_rgb = np.median(
        skin_pixels,
        axis=0
    )

    red = float(
        median_rgb[0]
    )

    green = float(
        median_rgb[1]
    )

    blue = float(
        median_rgb[2]
    )


    # --------------------------------------------------------
    # RGB → BGR
    # --------------------------------------------------------

    pixel_image = np.uint8(
        skin_pixels.reshape(
            (-1, 1, 3)
        )
    )

    pixel_bgr = cv2.cvtColor(
        pixel_image,
        cv2.COLOR_RGB2BGR
    )


    # --------------------------------------------------------
    # BGR → LAB
    # --------------------------------------------------------

    lab = cv2.cvtColor(
        pixel_bgr,
        cv2.COLOR_BGR2LAB
    )

    median_lab = np.median(
        lab.reshape(-1, 3),
        axis=0
    )

    L_opencv = float(
        median_lab[0]
    )

    A_opencv = float(
        median_lab[1]
    )

    B_opencv = float(
        median_lab[2]
    )


    # --------------------------------------------------------
    # Convert OpenCV LAB
    # --------------------------------------------------------

    L_star = (
        L_opencv *
        100.0 /
        255.0
    )

    a_star = (
        A_opencv -
        128.0
    )

    b_star = (
        B_opencv -
        128.0
    )


    # --------------------------------------------------------
    # HSV
    # --------------------------------------------------------

    hsv = cv2.cvtColor(
        pixel_bgr,
        cv2.COLOR_BGR2HSV
    )

    median_hsv = np.median(
        hsv.reshape(-1, 3),
        axis=0
    )

    hue = float(
        median_hsv[0]
    )

    saturation = float(
        median_hsv[1]
    )

    value = float(
        median_hsv[2]
    )


    # --------------------------------------------------------
    # Additional colour indicators
    # --------------------------------------------------------

    red_blue_difference = (
        red - blue
    )

    yellow_index = (
        (red + green) / 2
    ) - blue


    # --------------------------------------------------------
    # NRYDI
    # --------------------------------------------------------

    denominator = (
        b_star +
        a_star
    )

    if denominator != 0:

        nrydi = (
            (b_star - a_star)
            / denominator
        )

    else:

        nrydi = 0.0


    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    if nrydi > WARM_THRESHOLD:

        undertone = "WARM"

    elif nrydi < COOL_THRESHOLD:

        undertone = "COOL"

    else:

        undertone = "NEUTRAL"


    # --------------------------------------------------------
    # Pixel quality
    # --------------------------------------------------------

    skin_pixel_count = len(
        skin_pixels
    )

    if skin_pixel_count < LOW_PIXEL_LIMIT:

        quality = "LOW"

    elif skin_pixel_count < MEDIUM_PIXEL_LIMIT:

        quality = "MEDIUM"

    else:

        quality = "GOOD"


    # --------------------------------------------------------
    # Rule confidence
    # --------------------------------------------------------

    if undertone == "WARM":

        confidence = (
            (
                nrydi -
                WARM_THRESHOLD
            )
            /
            (
                1.0 -
                WARM_THRESHOLD
            )
        ) * 100.0

    elif undertone == "COOL":

        confidence = (
            (
                abs(nrydi) -
                abs(COOL_THRESHOLD)
            )
            /
            (
                1.0 -
                abs(COOL_THRESHOLD)
            )
        ) * 100.0

    else:

        confidence = 0.0


    confidence = max(
        0.0,
        min(
            100.0,
            confidence
        )
    )


    if quality == "LOW":

        confidence *= 0.5

    elif quality == "MEDIUM":

        confidence *= 0.8


    # --------------------------------------------------------
    # Return
    # --------------------------------------------------------

    return {

        "Skin Pixels":
            skin_pixel_count,

        "R":
            red,

        "G":
            green,

        "B":
            blue,

        "L":
            L_star,

        "a":
            a_star,

        "b":
            b_star,

        "Hue":
            hue,

        "Saturation":
            saturation,

        "Value":
            value,

        "Red-Blue Difference":
            red_blue_difference,

        "Yellow Index":
            yellow_index,

        "NRYDI":
            nrydi,

        "Undertone":
            undertone,

        "Confidence":
            confidence,

        "Quality":
            quality
    }


# ============================================================
# OUTFIT COLOUR RECOMMENDATIONS
# ============================================================

def get_colour_recommendations(
    undertone
):

    if undertone == "WARM":

        return [
            "Cream",
            "Beige",
            "Camel",
            "Warm Brown",
            "Olive",
            "Mustard",
            "Terracotta",
            "Coral",
            "Peach"
        ]

    elif undertone == "COOL":

        return [
            "Navy Blue",
            "Royal Blue",
            "Lavender",
            "Emerald",
            "Burgundy",
            "Cool Pink",
            "Plum",
            "Charcoal",
            "Icy Blue"
        ]

    else:

        return [
            "White",
            "Black",
            "Navy",
            "Grey",
            "Teal",
            "Soft Pink",
            "Lavender",
            "Emerald",
            "Beige"
        ]


# ============================================================
# BODY IMAGE PROCESSING
# ============================================================

if body_uploaded_file is not None:

    body_image = Image.open(
        body_uploaded_file
    ).convert("RGB")

    body_image_rgb = np.array(
        body_image
    )

    st.divider()

    st.header(
        "👗 Body Analysis"
    )


    body_display_col, body_result_col = (
        st.columns([1, 1])
    )


    # --------------------------------------------------------
    # Display body image
    # --------------------------------------------------------

    with body_display_col:

        st.subheader(
            "Uploaded Body Image"
        )

        st.image(
            body_image,
            width=300
        )


    # --------------------------------------------------------
    # Body processing
    # --------------------------------------------------------

    with body_result_col:

        if pose_landmarker is None:

            st.error(
                "MediaPipe Pose model is not available."
            )

        else:

            with st.spinner(
                "Analyzing body landmarks..."
            ):

                body_features = (
                    extract_body_features(
                        body_image_rgb
                    )
                )


            if body_features is None:

                st.error(
                    "No full body was detected. "
                    "Please upload a clear front-facing "
                    "full-body image."
                )

            else:

                # ------------------------------------------------
                # Random Forest prediction
                # ------------------------------------------------

                if (
                    body_model is not None
                    and body_label_encoder is not None
                ):

                    feature_order = [

                        "shoulder_width",

                        "hip_width",

                        "torso_length",

                        "leg_length",

                        "shoulder_hip_ratio",

                        "torso_leg_ratio"

                    ]


                    feature_values = [

                        body_features[
                            x
                        ]

                        for x in feature_order

                    ]


                    feature_df = pd.DataFrame(
                        [feature_values],
                        columns=feature_order
                    )


                    try:

                        encoded_prediction = (
                            body_model.predict(
                                feature_df
                            )[0]
                        )


                        body_prediction = (
                            body_label_encoder
                            .inverse_transform(
                                [encoded_prediction]
                            )[0]
                        )


                    except Exception as e:

                        st.error(
                            f"Body prediction failed: {e}"
                        )


                elif body_model is None:

                    st.warning(
                        "Body measurements were extracted, "
                        "but the Random Forest model is unavailable."
                    )


                elif body_label_encoder is None:

                    st.warning(
                        "Body model was found, but the "
                        "body-type label encoder is unavailable."
                    )


                # ------------------------------------------------
                # Body result
                # ------------------------------------------------

                if body_prediction is not None:

                    st.success(
                        f"Estimated Body Type: "
                        f"{body_prediction}"
                    )


    # --------------------------------------------------------
    # Body measurements
    # --------------------------------------------------------

    if body_features is not None:

        st.subheader(
            "Body Measurements"
        )


        col1, col2, col3 = (
            st.columns(3)
        )


        col1.metric(
            "Shoulder Width",
            f"{body_features['shoulder_width']:.4f}"
        )


        col2.metric(
            "Hip Width",
            f"{body_features['hip_width']:.4f}"
        )


        col3.metric(
            "Torso Length",
            f"{body_features['torso_length']:.4f}"
        )


        col4, col5, col6 = (
            st.columns(3)
        )


        col4.metric(
            "Leg Length",
            f"{body_features['leg_length']:.4f}"
        )


        col5.metric(
            "Shoulder/Hip Ratio",
            f"{body_features['shoulder_hip_ratio']:.4f}"
        )


        col6.metric(
            "Torso/Leg Ratio",
            f"{body_features['torso_leg_ratio']:.4f}"
        )


# ============================================================
# FACE IMAGE PROCESSING
# ============================================================

if face_uploaded_file is not None:

    face_image = Image.open(
        face_uploaded_file
    ).convert("RGB")

    face_image_rgb = np.array(
        face_image
    )

    st.divider()

    st.header(
        "🎨 Skin Undertone Analysis"
    )


    face_display_col, face_result_col = (
        st.columns([1, 1])
    )


    # --------------------------------------------------------
    # Display face image
    # --------------------------------------------------------

    with face_display_col:

        st.subheader(
            "Uploaded Face Image"
        )

        st.image(
            face_image,
            width=300
        )


    # --------------------------------------------------------
    # Face processing
    # --------------------------------------------------------

    with face_result_col:

        if face_landmarker is None:

            st.error(
                "Face Landmarker model is not available."
            )

        else:

            with st.spinner(
                "Analyzing facial skin..."
            ):

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=face_image_rgb
                )


                face_result = (
                    face_landmarker.detect(
                        mp_image
                    )
                )


                skin_pixels = (
                    extract_skin_pixels(
                        face_image_rgb,
                        face_result
                    )
                )


            if skin_pixels is None:

                st.error(
                    "No suitable cheek skin region "
                    "was detected. Please upload a "
                    "clear front-facing face image."
                )

            else:

                undertone_data = (
                    analyze_undertone(
                        skin_pixels
                    )
                )


                undertone = (
                    undertone_data[
                        "Undertone"
                    ]
                )


                # ------------------------------------------------
                # Result
                # ------------------------------------------------

                if undertone == "WARM":

                    st.success(
                        "Estimated Skin Undertone: WARM"
                    )

                elif undertone == "COOL":

                    st.info(
                        "Estimated Skin Undertone: COOL"
                    )

                else:

                    st.warning(
                        "Estimated Skin Undertone: NEUTRAL"
                    )


                st.write(
                    f"**Skin Pixel Quality:** "
                    f"{undertone_data['Quality']}"
                )


                st.write(
                    f"**Valid Skin Pixels:** "
                    f"{undertone_data['Skin Pixels']}"
                )


    # ========================================================
    # SKIN COLOUR MEASUREMENTS
    # ========================================================

    if undertone_data is not None:

        st.subheader(
            "Skin Colour Measurements"
        )


        col1, col2, col3 = (
            st.columns(3)
        )


        col1.metric(
            "R",
            f"{undertone_data['R']:.1f}"
        )


        col2.metric(
            "G",
            f"{undertone_data['G']:.1f}"
        )


        col3.metric(
            "B",
            f"{undertone_data['B']:.1f}"
        )


        col4, col5, col6 = (
            st.columns(3)
        )


        col4.metric(
            "L*",
            f"{undertone_data['L']:.2f}"
        )


        col5.metric(
            "a*",
            f"{undertone_data['a']:.2f}"
        )


        col6.metric(
            "b*",
            f"{undertone_data['b']:.2f}"
        )


        # ----------------------------------------------------
        # HSV
        # ----------------------------------------------------

        st.subheader(
            "HSV Measurements"
        )


        col7, col8, col9 = (
            st.columns(3)
        )


        col7.metric(
            "Hue",
            f"{undertone_data['Hue']:.1f}"
        )


        col8.metric(
            "Saturation",
            f"{undertone_data['Saturation']:.1f}"
        )


        col9.metric(
            "Value",
            f"{undertone_data['Value']:.1f}"
        )


        # ----------------------------------------------------
        # Undertone indicators
        # ----------------------------------------------------

        st.subheader(
            "Undertone Indicators"
        )


        col10, col11, col12 = (
            st.columns(3)
        )


        col10.metric(
            "NRYDI",
            f"{undertone_data['NRYDI']:.4f}"
        )


        col11.metric(
            "Rule Confidence",
            f"{undertone_data['Confidence']:.2f}%"
        )


        col12.metric(
            "Quality",
            undertone_data["Quality"]
        )


        col13, col14 = (
            st.columns(2)
        )


        col13.metric(
            "Red - Blue",
            f"{undertone_data['Red-Blue Difference']:.1f}"
        )


        col14.metric(
            "Yellow Index",
            f"{undertone_data['Yellow Index']:.1f}"
        )


        # ----------------------------------------------------
        # Method
        # ----------------------------------------------------

        with st.expander(
            "ℹ️ Undertone Method"
        ):

            st.write(
                "The system uses cheek skin pixels "
                "detected with MediaPipe Face Landmarker."
            )


            st.write(
                "The median skin colour is converted "
                "to CIELAB colour space."
            )


            st.write(
                "The experimental Normalized Red-Yellow "
                "Difference Index (NRYDI) is calculated as:"
            )


            st.latex(
                r"""
                U =
                \frac{b^* - a^*}
                {b^* + a^*}
                """
            )


            st.write(
                "Initial experimental thresholds:"
            )


            st.write(
                "U > +0.10 → WARM"
            )


            st.write(
                "U < -0.10 → COOL"
            )


            st.write(
                "-0.10 ≤ U ≤ +0.10 → NEUTRAL"
            )


            st.caption(
                "These thresholds are preliminary and "
                "require validation against labelled "
                "undertone data."
            )


# ============================================================
# OUTFIT COLOUR RECOMMENDATION
# ============================================================

if undertone is not None:

    st.divider()

    st.header(
        "👚 Outfit Colour Recommendation"
    )


    recommended_colours = (
        get_colour_recommendations(
            undertone
        )
    )


    st.write(
        f"Based on the detected "
        f"**{undertone.lower()} undertone**:"
    )


    colour_columns = (
        st.columns(3)
    )


    for index, colour in enumerate(
        recommended_colours
    ):

        colour_columns[
            index % 3
        ].success(
            colour
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

if (
    body_prediction is not None
    or undertone is not None
):

    st.divider()

    st.header(
        "✨ Analysis Summary"
    )


    summary_col1, summary_col2 = (
        st.columns(2)
    )


    # --------------------------------------------------------
    # Body summary
    # --------------------------------------------------------

    with summary_col1:

        st.subheader(
            "👗 Body"
        )


        if body_prediction is not None:

            st.success(
                f"Body Type: "
                f"{body_prediction}"
            )

        else:

            st.warning(
                "Body type could not be determined."
            )


    # --------------------------------------------------------
    # Face summary
    # --------------------------------------------------------

    with summary_col2:

        st.subheader(
            "🎨 Face"
        )


        if undertone is not None:

            st.success(
                f"Skin Undertone: "
                f"{undertone}"
            )


            if undertone_data is not None:

                st.write(
                    f"NRYDI: "
                    f"{undertone_data['NRYDI']:.4f}"
                )


                st.write(
                    f"Quality: "
                    f"{undertone_data['Quality']}"
                )

        else:

            st.warning(
                "Skin undertone could not be determined."
            )


# ============================================================
# INSTRUCTIONS WHEN NO IMAGE IS UPLOADED
# ============================================================

if (
    body_uploaded_file is None
    and face_uploaded_file is None
):

    st.info(
        "👆 Upload a body image and/or a face image "
        "above to begin the analysis."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Research prototype: MediaPipe Pose + Random Forest "
    "for body-shape estimation, and MediaPipe Face Landmarker "
    "+ CIELAB/NRYDI rule-based analysis for skin-undertone estimation."
)

# Run with:
# python -m streamlit run app.py    