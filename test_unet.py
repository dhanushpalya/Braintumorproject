import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

model=load_model(
    "save_models/unet_brain_tumor.keras"
)

img=cv2.imread(
    "dataset/train/images/BraTS20_Training_001_65.png",
    cv2.IMREAD_GRAYSCALE
)

img=cv2.resize(
    img,
    (128,128)
)

input_img=img/255.0

input_img=np.expand_dims(
    input_img,
    axis=(0,-1)
)

prediction=model.predict(input_img)

prediction=prediction[0,:,:,0]

plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.imshow(img,cmap='gray')
plt.title("Original MRI")

plt.subplot(1,2,2)
plt.imshow(prediction,cmap='gray')
plt.title("Predicted Mask")

plt.show()