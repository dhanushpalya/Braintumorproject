import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

model = load_model(
    "save_models/unet_brain_tumor.keras"
)

img = cv2.imread(
    "dataset/train/images/BraTS20_Training_001_65.png",
    cv2.IMREAD_GRAYSCALE
)

img=cv2.resize(img,(128,128))

input_img=img/255.0
input_img=np.expand_dims(
    input_img,
    axis=(0,-1)
)

prediction=model.predict(input_img)

prediction=prediction[0,:,:,0]

mask=(prediction>0.5).astype(np.uint8)

img_color=cv2.cvtColor(
    img,
    cv2.COLOR_GRAY2BGR
)

img_color[:,:,2]=np.maximum(
    img_color[:,:,2],
    mask*255
)

plt.figure(figsize=(8,8))
plt.imshow(img_color)
plt.title("Tumor Overlay")
plt.axis("off")

plt.savefig("tumor_overlay.png")

print("Overlay saved successfully")
plt.close()