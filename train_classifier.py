import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

IMG_SIZE=(224,224)
BATCH_SIZE=16

train_path="dataset/processed"

print("Loading Dataset...")

train_gen=ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

train_data=train_gen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data=train_gen.flow_from_directory(
    train_path,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

print(train_data.class_indices)

classes=np.unique(
    train_data.classes
)

weights=compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=train_data.classes
)

class_weights=dict(
    enumerate(weights)
)

print(class_weights)

print("Loading ResNet50...")

base=ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

base.trainable=True

for layer in base.layers[:-30]:
    layer.trainable=False

x=base.output

x=GlobalAveragePooling2D()(x)

x=Dropout(0.5)(x)

x=Dense(
    256,
    activation='relu'
)(x)

x=Dropout(0.3)(x)

output=Dense(
    4,
    activation='softmax'
)(x)

model=Model(
    inputs=base.input,
    outputs=output
)

model.compile(
    optimizer=Adam(
        learning_rate=0.0001
    ),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early=EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=True
)

reduce=ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    verbose=1
)

checkpoint=ModelCheckpoint(
    "save_models/best_classifier.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

print("Training Started...")

history=model.fit(
    train_data,
    validation_data=val_data,
    epochs=20,
    class_weight=class_weights,
    callbacks=[
        early,
        reduce,
        checkpoint
    ]
)

model.save(
    "save_models/resnet_classifier.keras"
)

print("Training Complete")