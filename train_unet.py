import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.layers import *

from tensorflow.keras.models import Model

IMAGE_PATH="dataset/train/images"
MASK_PATH="dataset/train/masks"

images=[]
masks=[]

print("Loading data...")

for file in os.listdir(IMAGE_PATH):

    img=cv2.imread(
        os.path.join(
            IMAGE_PATH,
            file
        ),
        cv2.IMREAD_GRAYSCALE
    )

    mask=cv2.imread(
        os.path.join(
            MASK_PATH,
            file
        ),
        cv2.IMREAD_GRAYSCALE
    )

    if img is None or mask is None:
        continue

    img=cv2.resize(img,(128,128))
    mask=cv2.resize(mask,(128,128))

    img=img/255.0
    mask=mask/255.0

    images.append(img)
    masks.append(mask)

images=np.array(images)
masks=np.array(masks)

images=np.expand_dims(images,-1)
masks=np.expand_dims(masks,-1)

X_train,X_test,Y_train,Y_test= train_test_split(
    images,
    masks,
    test_size=0.2,
    random_state=42
)

print("Train:",X_train.shape)

# ---------- U-NET ----------

inputs=Input((128,128,1))

c1=Conv2D(
    16,
    (3,3),
    activation='relu',
    padding='same'
)(inputs)

c1=Conv2D(
    16,
    (3,3),
    activation='relu',
    padding='same'
)(c1)

p1=MaxPooling2D((2,2))(c1)

c2=Conv2D(
    32,
    (3,3),
    activation='relu',
    padding='same'
)(p1)

c2=Conv2D(
    32,
    (3,3),
    activation='relu',
    padding='same'
)(c2)

p2=MaxPooling2D((2,2))(c2)

b=Conv2D(
    64,
    (3,3),
    activation='relu',
    padding='same'
)(p2)

u1=UpSampling2D((2,2))(b)

m1=concatenate([u1,c2])

c3=Conv2D(
    32,
    (3,3),
    activation='relu',
    padding='same'
)(m1)

u2=UpSampling2D((2,2))(c3)

m2=concatenate([u2,c1])

c4=Conv2D(
    16,
    (3,3),
    activation='relu',
    padding='same'
)(m2)

outputs=Conv2D(
    1,
    (1,1),
    activation='sigmoid'
)(c4)

model=Model(
    inputs,
    outputs
)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()
history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_test,Y_test),
    epochs=10,
    batch_size=8
)

os.makedirs(
    "save_models",
    exist_ok=True
)

model.save(
    "save_models/unet_brain_tumor.keras"
)

print(
    "Model Saved Successfully"
)