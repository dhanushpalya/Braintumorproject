import cv2
import os

input_dir="dataset/raw/kaggle/Training"
output_dir="dataset/processed"

classes=[
"glioma",
"meningioma",
"pituitary",
"notumor"
]

for cls in classes:

    os.makedirs(
        os.path.join(output_dir,cls),
        exist_ok=True
    )

    files=os.listdir(
        os.path.join(input_dir,cls)
    )

    for f in files:

        path=os.path.join(
            input_dir,
            cls,
            f
        )

        img=cv2.imread(path)

        if img is None:
            continue

        gray=cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        _,thresh=cv2.threshold(
            gray,
            45,
            255,
            cv2.THRESH_BINARY
        )

        cnts,_=cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        c=max(
            cnts,
            key=cv2.contourArea
        )

        x,y,w,h=cv2.boundingRect(c)

        crop=img[y:y+h,x:x+w]

        crop=cv2.resize(
            crop,
            (224,224)
        )

        cv2.imwrite(
            os.path.join(output_dir,cls,f),
            crop
        )

print("Completed")