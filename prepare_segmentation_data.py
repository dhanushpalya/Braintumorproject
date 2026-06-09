import os
import shutil

IMAGE_DIR = "dataset/proc/brats_slices"
MASK_DIR = "dataset/proc/brats_masks"

OUTPUT_IMAGE = "dataset/train/images"
OUTPUT_MASK = "dataset/train/masks"

os.makedirs(OUTPUT_IMAGE, exist_ok=True)
os.makedirs(OUTPUT_MASK, exist_ok=True)

count = 0

images = os.listdir(IMAGE_DIR)

for img in images:

    image_path = os.path.join(
        IMAGE_DIR,
        img
    )

    mask_path = os.path.join(
        MASK_DIR,
        img
    )

    if os.path.exists(mask_path):

        shutil.copy(
            image_path,
            os.path.join(
                OUTPUT_IMAGE,
                img
            )
        )

        shutil.copy(
            mask_path,
            os.path.join(
                OUTPUT_MASK,
                img
            )
        )

        count += 1

print("Matched pairs:", count)