import os
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BODY_DIR = os.path.dirname(os.path.abspath(__file__))

MEASUREMENTS_FILE = os.path.join(
    BODY_DIR,
    "..",
    "..",
    "dataset",
    "newcastle",
    "Images_Blurred",
    "measurements.csv"
)

PREDICTED_FILE = os.path.join(
    BODY_DIR,
    "..",
    "..",
    "dataset",
    "newcastle",
    "Images_Blurred",
    "predicted.csv"
)

OUTPUT_FILE = os.path.join(
    BODY_DIR,
    "newcastle_combined.csv"
)

# --------------------------------------------------
# READ DATA
# --------------------------------------------------

measurements = pd.read_csv(MEASUREMENTS_FILE)
predicted = pd.read_csv(PREDICTED_FILE)

# --------------------------------------------------
# RENAME BODY-TYPE COLUMN
# --------------------------------------------------

predicted = predicted.rename(
    columns={
        "prediction": "body_type"
    }
)

# --------------------------------------------------
# SELECT ONLY REQUIRED COLUMNS
# --------------------------------------------------

predicted = predicted[
    [
        "filename",
        "body_type"
    ]
]

# --------------------------------------------------
# MERGE DATA
# --------------------------------------------------

df = pd.merge(
    predicted,
    measurements,
    on="filename",
    how="left"
)

# --------------------------------------------------
# ADD MEDIAPIPE BODY FEATURES
# --------------------------------------------------

MEDIAPIPE_FILE = os.path.join(
    BODY_DIR,
    "newcastle_body_features.csv"
)

mediapipe = pd.read_csv(MEDIAPIPE_FILE)

mediapipe = mediapipe[
    [
        "image_name",
        "shoulder_width",
        "hip_width",
        "torso_length",
        "leg_length",
        "shoulder_hip_ratio",
        "torso_leg_ratio"
    ]
]

# Rename image_name → filename
mediapipe = mediapipe.rename(
    columns={
        "image_name": "filename"
    }
)

# --------------------------------------------------
# MERGE MEDIAPIPE FEATURES
# --------------------------------------------------

df = pd.merge(
    df,
    mediapipe,
    on="filename",
    how="left"
)

# --------------------------------------------------
# KEEP ONLY FINAL ML COLUMNS
# --------------------------------------------------

final_columns = [
    "filename",
    "shoulder_width",
    "hip_width",
    "torso_length",
    "leg_length",
    "shoulder_hip_ratio",
    "torso_leg_ratio",
    "body_type"
]

df = df[final_columns]

# --------------------------------------------------
# ROUND NUMERIC FEATURES
# --------------------------------------------------

feature_columns = [
    "shoulder_width",
    "hip_width",
    "torso_length",
    "leg_length",
    "shoulder_hip_ratio",
    "torso_leg_ratio"
]

df[feature_columns] = df[feature_columns].round(4)

# --------------------------------------------------
# SORT BY IMAGE NUMBER
# --------------------------------------------------

df["_sort_number"] = (
    df["filename"]
    .str.extract(r"(\d+)")
    .astype(int)
)

df = df.sort_values("_sort_number")

df = df.drop(columns=["_sort_number"])

# --------------------------------------------------
# SAVE CLEAN DATASET
# --------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

print("\nCLEAN NEWCASTLE DATASET CREATED")
print("================================")

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nBody-type distribution:")
print(df["body_type"].value_counts())

print("\nFinal Dataset:")
print(df.to_string(index=False))

print("\nSaved to:")
print(OUTPUT_FILE)