import os
import nibabel as nib
import numpy as np
import cv2

DATASET_PATH = "dataset/raw/brats/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"

OUTPUT_PATH = "dataset/proc/brats_masks"

os.makedirs(OUTPUT_PATH, exist_ok=True)

count = 0

for patient in os.listdir(DATASET_PATH):

    patient_path = os.path.join(DATASET_PATH, patient)

    if os.path.isdir(patient_path):

        seg_file = None

        for file in os.listdir(patient_path):

            if file.endswith("_seg.nii"):

                seg_file = os.path.join(patient_path, file)
                break

        if seg_file:

            try:

                img = nib.load(seg_file)

                data = img.get_fdata()

                total_slices = data.shape[2]

                start = total_slices//2 - 15
                end = total_slices//2 + 15

                for i in range(start, end):

                    mask = data[:, :, i]

                    if np.max(mask) == 0:
                        continue

                    mask = np.uint8(mask > 0) * 255

                    filename = f"{patient}_{i}.png"

                    save_path = os.path.join(
                        OUTPUT_PATH,
                        filename
                    )

                    cv2.imwrite(save_path, mask)

                    count += 1

                print("Processed:", patient)

            except Exception as e:

                print(e)

print("Total masks:", count)