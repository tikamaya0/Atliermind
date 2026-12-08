import os
import json
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
    "images",
    "val2017"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "sample50"
)

TARGET_TOTAL = 100
MIN_PERSON_AREA = 50000

BODY_KEYPOINTS = [
    5, 6,
    11, 12,
    13, 14,
    15, 16
]

print("Loading COCO annotations...")

with open(ANNOTATION_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

images = {
    img["id"]: img
    for img in data["images"]
}

annotations_by_image = {}

for ann in data["annotations"]:
    image_id = ann["image_id"]

    if image_id not in annotations_by_image:
        annotations_by_image[image_id] = []

    annotations_by_image[image_id].append(ann)

existing_files = {
    f for f in os.listdir(OUTPUT_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
}

print("Existing images:", len(existing_files))

candidates = []

for image_id, annotations in annotations_by_image.items():

    if len(annotations) != 1:
        continue

    ann = annotations[0]

    bbox = ann["bbox"]
    area = bbox[2] * bbox[3]

    if area < MIN_PERSON_AREA:
        continue

    keypoints = ann["keypoints"]

    all_body_points_visible = True

    for kp_index in BODY_KEYPOINTS:
        visibility = keypoints[kp_index * 3 + 2]

        if visibility <= 0:
            all_body_points_visible = False
            break

    if not all_body_points_visible:
        continue

    filename = images[image_id]["file_name"]

    if filename in existing_files:
        continue

    candidates.append({
        "image_id": image_id,
        "file_name": filename,
        "bbox_area": area
    })

candidates.sort(
    key=lambda x: x["bbox_area"],
    reverse=True
)

needed = TARGET_TOTAL - len(existing_files)

selected = candidates[:needed]

print("Suitable new images found:", len(candidates))
print("New images to add:", len(selected))

for item in selected:

    source = os.path.join(
        IMAGE_DIR,
        item["file_name"]
    )

    destination = os.path.join(
        OUTPUT_DIR,
        item["file_name"]
    )

    shutil.copy2(source, destination)

print()
print("DONE!")

final_count = len([
    f for f in os.listdir(OUTPUT_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

print("Images now in sample50:", final_count)