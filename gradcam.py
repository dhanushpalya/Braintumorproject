import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# Load trained model
model=load_model(
    "save_models/best_classifier.keras"
)

# Class labels
classes=[
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# Load image
img=cv2.imread(
r"C:\Users\dhanu\OneDrive\Desktop\brainai\test_images\test.jpg"
)

if img is None:
    print("Image not found")
    exit()

original=img.copy()

img=cv2.resize(
    img,
    (224,224)
)

x=img.astype("float32")/255.0

x=np.expand_dims(
    x,
    axis=0
)

# Prediction
pred=model.predict(
    x,
    verbose=0
)

class_idx=np.argmax(pred[0])

prediction=classes[class_idx]

confidence=round(
    float(np.max(pred))*100,
    2
)

print("Prediction:",prediction)
print("Confidence:",confidence,"%")

# GradCAM

last_conv_layer="conv5_block3_out"

grad_model=tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(
            last_conv_layer
        ).output,
        model.output
    ]
)

with tf.GradientTape() as tape:

    conv_outputs,preds=grad_model([x])

    loss=preds[:,class_idx]

grads=tape.gradient(
    loss,
    conv_outputs
)

pooled_grads=tf.reduce_mean(
    grads,
    axis=(0,1,2)
)

conv_outputs=conv_outputs[0]

heatmap=tf.reduce_sum(
    pooled_grads*conv_outputs,
    axis=-1
)

heatmap=np.maximum(
    heatmap,
    0
)

heatmap=heatmap/np.max(
    heatmap
)

heatmap=cv2.resize(
    heatmap,
    (224,224)
)

heatmap=np.uint8(
    255*heatmap
)

heatmap=cv2.applyColorMap(
    heatmap,
    cv2.COLORMAP_JET
)

original=cv2.resize(
    original,
    (224,224)
)

overlay=cv2.addWeighted(
    original,
    0.6,
    heatmap,
    0.4,
    0
)

cv2.imwrite(
    "gradcam_output.jpg",
    overlay
)

plt.imshow(
    cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )
)

plt.title(
f"{prediction} ({confidence}%)"
)

plt.axis("off")

plt.show()

print("Saved: gradcam_output.jpg")