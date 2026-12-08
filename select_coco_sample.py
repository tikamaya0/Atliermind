import json
import os
import shutil

# --------------------------------------------------
# PATHS
# --------------------------------------------------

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
# -------------------------------
# CREATE OUTPUT FOLDER
# --------------------------------

print("Loading COCO annotations...")

with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

images = {
    image["id"]: image
    for image in coco["images"]
}

annotations = coco["annotations"]

# --------------------------------------------------
# GROUP PERSON ANNOTATIONS BY IMAGE
# --------------------------------------------------

image_people = {}

for annotation in annotations:

    # COCO keypoint annotation
    if annotation.get("num_keypoints", 0) == 0:
        continue

    image_id = annotation["image_id"]

    if image_id not in image_people:
        image_people[image_id] = []

    image_people[image_id].append(annotation)

# --------------------------------------------------
# SELECT SUITABLE SINGLE-PERSON IMAGES
# --------------------------------------------------

selected = []

for image_id, people in image_people.items():

    # We want exactly one annotated person
    if len(people) != 1:
        continue

    person = people[0]

    # Bounding box:
    # [x, y, width, height]
    x, y, width, height = person["bbox"]

    area = width * height

    # Ignore very small people
    if area < MIN_PERSON_AREA:
        continue

    image_info = images[image_id]

    selected.append({
        "image_id": image_id,
        "file_name": image_info["file_name"],
        "bbox_area": area,
        "num_keypoints": person["num_keypoints"]
    })

# --------------------------------------------------
# SORT BY PERSON SIZE
# --------------------------------------------------

selected.sort(
    key=lambda x: x["bbox_area"],
    reverse=True
)

# Take first 50
selected = selected[:NUMBER_OF_IMAGES]

# --------------------------------------------------
# COPY IMAGES
# --------------------------------------------------

print(f"\nFound {len(selected)} suitable images.")

copied = 0

for item in selected:

    source = os.path.join(
        IMAGE_DIR,
        item["file_name"]
    )

    destination = os.path.join(
        OUTPUT_DIR,
        item["file_name"]
    )

    if os.path.exists(source):

        shutil.copy2(source, destination)

        copied += 1

        print(
            f"{copied:02d}. "
            f"{item['file_name']} | "
            f"Keypoints: {item['num_keypoints']} | "
            f"Person area: {int(item['bbox_area'])}"
        )

# --------------------------------------------------
# SAVE SAMPLE INFORMATION
# --------------------------------------------------

sample_info_file = os.path.join(
    OUTPUT_DIR,
    "sample_info.json"
)

with open(sample_info_file, "w") as f:
    json.dump(selected, f, indent=4)

print("\n----------------------------------")
print("COCO SAMPLE SELECTION COMPLETE")
print("----------------------------------")
print(f"Images copied: {copied}")
print(f"Output folder: {OUTPUT_DIR}")
print(f"Information: {sample_info_file}")