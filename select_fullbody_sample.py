import os
import json
import shutil

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

ANNOTATION_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "coco",
    "annotations",
    "person_keypoints_val2017.json"
)

SOURCE_DIR = os.path.join(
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

TARGET_IMAGES = 100

# Minimum person size
MIN_BBOX_AREA = 50000

# Keep person away from image borders
EDGE_MARGIN = 5

with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

images = {
    image["id"]: image
    for image in coco["images"]
}

annotations_by_image = {}

for ann in coco["annotations"]:

    image_id = ann["image_id"]

    if image_id not in annotations_by_image:
        annotations_by_image[image_id] = []

    annotations_by_image[image_id].append(ann)


# COCO keypoint indexes
# 5  = left shoulder
# 6  = right shoulder
# 11 = left hip
# 12 = right hip
# 13 = left knee
# 14 = right knee
# 15 = left ankle
# 16 = right ankle

REQUIRED_KEYPOINTS = [
    5, 6,
    11, 12,
    13, 14,
    15, 16
]


candidates = []

for image_id, annotations in annotations_by_image.items():

    # Only one person in image
    if len(annotations) != 1:
        continue

    ann = annotations[0]

    bbox = ann["bbox"]
    keypoints = ann["keypoints"]

    x = bbox[0]
    y = bbox[1]
    width = bbox[2]
    height = bbox[3]

    image_info = images[image_id]

    image_width = image_info["width"]
    image_height = image_info["height"]

    bbox_area = width * height

    # Person must be reasonably large
    if bbox_area < MIN_BBOX_AREA:
        continue

    # Person must not touch image boundaries
    if x <= EDGE_MARGIN:
        continue

    if y <= EDGE_MARGIN:
        continue

    if x + width >= image_width - EDGE_MARGIN:
        continue

    if y + height >= image_height - EDGE_MARGIN:
        continue


    # Check required body landmarks
    all_required_visible = True

    for kp_index in REQUIRED_KEYPOINTS:

        visibility = keypoints[kp_index * 3 + 2]

        # COCO:
        # 0 = not labeled
        # 1 = labeled but not visible
        # 2 = labeled and visible

        if visibility != 2:
            all_required_visible = False
            break

    if not all_required_visible:
        continue


    # Check that the keypoints themselves are inside the image
    keypoints_inside = True

    for kp_index in REQUIRED_KEYPOINTS:

        px = keypoints[kp_index * 3]
        py = keypoints[kp_index * 3 + 1]

        if px <= 0 or py <= 0:
            keypoints_inside = False
            break

        if px >= image_width or py >= image_height:
            keypoints_inside = False
            break

    if not keypoints_inside:
        continue


    # Person size relative to image
    image_area = image_width * image_height

    person_area_ratio = bbox_area / image_area


    candidates.append({
        "image_id": image_id,
        "file_name": image_info["file_name"],
        "bbox_area": bbox_area,
        "bbox_width": width,
        "bbox_height": height,
        "person_area_ratio": person_area_ratio,
        "image_width": image_width,
        "image_height": image_height
    })


# Prefer images where the person occupies more of the image
candidates.sort(
    key=lambda x: x["person_area_ratio"],
    reverse=True
)


print()
print("======================================")
print("FULL-BODY COCO SELECTION")
print("======================================")

print(
    "Suitable full-body images found:",
    len(candidates)
)


if len(candidates) < TARGET_IMAGES:

    print()
    print("WARNING: Not enough suitable images.")
    print("Found:", len(candidates))
    print("Required:", TARGET_IMAGES)
    print()
    print("Selecting all suitable images instead.")

    selected = candidates

else:

    selected = candidates[:TARGET_IMAGES]


print()
print("Clearing old sample images...")


if os.path.exists(OUTPUT_DIR):

    for filename in os.listdir(OUTPUT_DIR):

        file_path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        if os.path.isfile(file_path):
            os.remove(file_path)

else:

    os.makedirs(OUTPUT_DIR)


print("Copying full-body images...")


for item in selected:

    source_file = os.path.join(
        SOURCE_DIR,
        item["file_name"]
    )

    destination_file = os.path.join(
        OUTPUT_DIR,
        item["file_name"]
    )

    shutil.copy2(
        source_file,
        destination_file
    )


info_file = os.path.join(
    OUTPUT_DIR,
    "fullbody_sample_info.json"
)


with open(info_file, "w") as f:

    json.dump(
        selected,
        f,
        indent=4
    )


print()
print("======================================")
print("DONE!")
print("======================================")

print(
    "Images selected:",
    len(selected)
)

print()
print("Sample folder:")
print(OUTPUT_DIR)

print()
print("Required body landmarks:")
print("✓ Left shoulder")
print("✓ Right shoulder")
print("✓ Left hip")
print("✓ Right hip")
print("✓ Left knee")
print("✓ Right knee")
print("✓ Left ankle")
print("✓ Right ankle")

print()
print("Full-body conditions:")
print("✓ Exactly one person")
print("✓ Person fully inside image")
print("✓ Person not touching image boundary")
print("✓ Person is reasonably large")