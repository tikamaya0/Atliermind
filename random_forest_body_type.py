import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


# --------------------------------------------------
# PATH
# --------------------------------------------------

BODY_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FILE = os.path.join(
    BODY_DIR,
    "newcastle_combined.csv"
)

MODEL_FILE = os.path.join(
    BODY_DIR,
    "body_type_model.pkl"
)

ENCODER_FILE = os.path.join(
    BODY_DIR,
    "body_type_label_encoder.pkl"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATASET_FILE)


# --------------------------------------------------
# FEATURES AND TARGET
# --------------------------------------------------

feature_columns = [
    "shoulder_width",
    "hip_width",
    "torso_length",
    "leg_length",
    "shoulder_hip_ratio",
    "torso_leg_ratio"
]

X = df[feature_columns]
y = df["body_type"]


# --------------------------------------------------
# ENCODE BODY-TYPE LABELS
# --------------------------------------------------

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


# --------------------------------------------------
# RANDOM FOREST
# --------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y_encoded)


# --------------------------------------------------
# SAVE MODEL AND LABEL ENCODER
# --------------------------------------------------

joblib.dump(model, MODEL_FILE)

joblib.dump(label_encoder, ENCODER_FILE)

print("\nModel saved to:")
print(MODEL_FILE)

print("\nLabel encoder saved to:")
print(ENCODER_FILE)


# --------------------------------------------------
# TRAINING PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X)

predicted_labels = label_encoder.inverse_transform(
    predictions
)


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

df["predicted_body_type"] = predicted_labels

print("\n========================================")
print("RANDOM FOREST BODY-TYPE CLASSIFIER")
print("========================================")

print("\nNumber of samples:")
print(len(df))

print("\nFeatures used:")

for feature in feature_columns:
    print("-", feature)

print("\nBody-type classes:")
print(label_encoder.classes_)

print("\nPredictions:")

print(
    df[
        [
            "filename",
            "body_type",
            "predicted_body_type"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance.to_string(index=False))


# --------------------------------------------------
# TRAINING ACCURACY
# --------------------------------------------------

training_accuracy = (
    predictions == y_encoded
).mean()

print("\nTraining Accuracy:")
print(f"{training_accuracy * 100:.2f}%")


# --------------------------------------------------
# FINAL STATUS
# --------------------------------------------------

print("\n========================================")
print("MODEL TRAINING COMPLETE")
print("========================================")