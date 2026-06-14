"""
U-Net Model Training for Brain Tumor Segmentation
- Builds and trains U-Net architecture for binary segmentation
- Uses balanced dataset from processed images and masks
- Implements train/validation split
- Saves trained model for inference
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import logging

from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

IMAGE_PATH = "dataset/train/images"
MASK_PATH = "dataset/train/masks"

# Verify directories exist
if not os.path.exists(IMAGE_PATH) or not os.path.exists(MASK_PATH):
    logger.error(f"Dataset directories not found!")
    logger.error(f"  Images: {IMAGE_PATH}")
    logger.error(f"  Masks: {MASK_PATH}")
    exit(1)

images = []
masks = []

logger.info("Loading dataset...")

for file in os.listdir(IMAGE_PATH):
    
    try:
        img = cv2.imread(
            os.path.join(IMAGE_PATH, file),
            cv2.IMREAD_GRAYSCALE
        )
        
        mask = cv2.imread(
            os.path.join(MASK_PATH, file),
            cv2.IMREAD_GRAYSCALE
        )
        
        if img is None or mask is None:
            logger.warning(f"Failed to load {file}")
            continue
        
        img = cv2.resize(img, (128, 128))
        mask = cv2.resize(mask, (128, 128))
        
        # Normalize to [0, 1]
        img = img / 255.0
        mask = mask / 255.0
        
        images.append(img)
        masks.append(mask)
        
    except Exception as e:
        logger.error(f"Error loading {file}: {str(e)}")
        continue

logger.info(f"✓ Loaded {len(images)} image-mask pairs")

if len(images) == 0:
    logger.error("No images loaded!")
    exit(1)

images = np.array(images)
masks = np.array(masks)

# Add channel dimension
images = np.expand_dims(images, -1)
masks = np.expand_dims(masks, -1)

logger.info(f"Dataset shape - Images: {images.shape}, Masks: {masks.shape}")

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    images,
    masks,
    test_size=0.2,
    random_state=42
)

logger.info(f"Training set: {X_train.shape}")
logger.info(f"Test set: {X_test.shape}")

# ==================== U-NET ARCHITECTURE ====================

logger.info("Building U-Net architecture...")

inputs = Input((128, 128, 1))

# Encoder (contracting path)
c1 = Conv2D(16, (3, 3), activation='relu', padding='same')(inputs)
c1 = Conv2D(16, (3, 3), activation='relu', padding='same')(c1)
p1 = MaxPooling2D((2, 2))(c1)

c2 = Conv2D(32, (3, 3), activation='relu', padding='same')(p1)
c2 = Conv2D(32, (3, 3), activation='relu', padding='same')(c2)
p2 = MaxPooling2D((2, 2))(c2)

# Bottleneck
b = Conv2D(64, (3, 3), activation='relu', padding='same')(p2)

# Decoder (expanding path)
u1 = UpSampling2D((2, 2))(b)
m1 = concatenate([u1, c2])
c3 = Conv2D(32, (3, 3), activation='relu', padding='same')(m1)

u2 = UpSampling2D((2, 2))(c3)
m2 = concatenate([u2, c1])
c4 = Conv2D(16, (3, 3), activation='relu', padding='same')(m2)

# Output layer
outputs = Conv2D(1, (1, 1), activation='sigmoid')(c4)

model = Model(inputs, outputs)

# Compile model
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', 'AUC']
)

logger.info("✓ Model compiled successfully")
model.summary()

# ==================== TRAINING CALLBACKS ====================

# Early stopping
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# Learning rate reduction
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

# Model checkpoint
os.makedirs("save_models", exist_ok=True)

checkpoint = ModelCheckpoint(
    "save_models/unet_brain_tumor.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ==================== TRAINING ====================

logger.info("Starting training...")

history = model.fit(
    X_train,
    Y_train,
    validation_data=(X_test, Y_test),
    epochs=50,
    batch_size=8,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

logger.info("✓ Training complete")

# Save final model
model.save("save_models/unet_brain_tumor.keras")
logger.info("✓ Model saved: save_models/unet_brain_tumor.keras")

# ==================== PLOT TRAINING HISTORY ====================

try:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=100)
    logger.info("✓ Training history saved: training_history.png")
    plt.close()
    
except Exception as e:
    logger.warning(f"Could not save training history plot: {str(e)}")

logger.info("\n========== TRAINING SUMMARY ==========")
logger.info(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
logger.info(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
logger.info(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
logger.info(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
