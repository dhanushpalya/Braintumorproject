import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model

model=load_model(
    "save_models/unet_brain_tumor.keras"
)

input_folder="dataset/raw/kaggle/Training"

output_folder="dataset/roi"

os.makedirs(
    output_folder,
    exist_ok=True
)

classes=[
    "glioma",
    "meningioma",
    "pituitary",
    "notumor"
]

for cls in classes:

    in_path=os.path.join(
        input_folder,
        cls
    )

    out_path=os.path.join(
        output_folder,
        cls
    )

    os.makedirs(
        out_path,
        exist_ok=True
    )

    files=os.listdir(
        in_path
    )

    print("Processing:",cls)

    for file in files:

        img=cv2.imread(
            os.path.join(
                in_path,
                file
            ),
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            continue

        original=img.copy()

        img=cv2.resize(
            img,
            (128,128)
        )

        x=img/255.0

        x=np.expand_dims(
            x,
            axis=(0,-1)
        )

        pred=model.predict(
            x,
            verbose=0
        )

        mask=(pred[0,:,:,0]>0.5).astype(np.uint8)

        contours,_=cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours)>0:

            c=max(
                contours,
                key=cv2.contourArea
            )

            x,y,w,h=cv2.boundingRect(c)

            roi=img[
                y:y+h,
                x:x+w
            ]

        else:

            roi=img

        roi=cv2.resize(
            roi,
            (224,224)
        )

        cv2.imwrite(
            os.path.join(
                out_path,
                file
            ),
            roi
        )

print("ROI extraction completed")