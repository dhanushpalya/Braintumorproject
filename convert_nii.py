import os
import nibabel as nib
import numpy as np
import cv2

DATASET_PATH = "dataset/raw/brats/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"

OUTPUT_PATH = "dataset/proc/brats_slices"

os.makedirs(OUTPUT_PATH, exist_ok=True)

count = 0

for patient in os.listdir(DATASET_PATH):

    patient_path = os.path.join(DATASET_PATH, patient)

    if os.path.isdir(patient_path):

        flair_file = None

        for file in os.listdir(patient_path):

            if file.endswith("_flair.nii"):

                flair_file = os.path.join(patient_path, file)
                break

        if flair_file:

            try:

                img = nib.load(flair_file)

                data = img.get_fdata()

                total_slices = data.shape[2]

                start = total_slices//2 - 15
                end = total_slices//2 + 15

                for i in range(start, end):

                    slice_img = data[:, :, i]

                    if np.max(slice_img) == 0:
                        continue

                    slice_img = cv2.normalize(
                        slice_img,
                        None,
                        0,
                        255,
                        cv2.NORM_MINMAX
                    )

                    slice_img=np.uint8(slice_img)

                    filename = f"{patient}_{i}.png"

                    save_path = os.path.join(
                        OUTPUT_PATH,
                        filename
                    )

                    cv2.imwrite(
                        save_path,
                        slice_img
                    )

                    count += 1

                print("Processed:", patient)

            except Exception as e:

                print(e)

print("Total:",count)