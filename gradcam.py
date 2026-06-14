"""
Grad-CAM (Gradient-weighted Class Activation Mapping) Visualization
- Loads trained brain tumor classification model
- Generates Grad-CAM heatmap for explainability
- Highlights regions influencing the model's prediction
- Saves visualization with overlay on original image
"""

import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import logging
import os
import sys
from tensorflow.keras.models import load_model

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Class labels
classes = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

# Model path
model_path = "save_models/best_classifier.keras"

# Load trained model
try:
    logger.info(f"Loading model from: {model_path}")
    model = load_model(model_path)
    logger.info("✓ Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {str(e)}")
    logger.error(f"Model path: {model_path}")
    exit(1)

# Get image path from command line or use default
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    # Use a default test image path
    image_path = "dataset/train/images/BraTS20_Training_001_65.png"
    if not os.path.exists(image_path):
        logger.error(f"No image path provided. Usage: python gradcam.py <image_path>")
        logger.error(f"Attempted default: {image_path}")
        exit(1)

# Load image
logger.info(f"Loading image from: {image_path}")
img = cv2.imread(image_path)

if img is None:
    logger.error(f"Image not found: {image_path}")
    exit(1)

logger.info(f"✓ Image loaded: {img.shape}")

original = img.copy()

# Resize for model
img = cv2.resize(img, (224, 224))

# Normalize
x = img.astype("float32") / 255.0

# Add batch dimension
x = np.expand_dims(x, axis=0)

# ==================== PREDICTION ====================

logger.info("Running inference...")

pred = model.predict(x, verbose=0)

class_idx = np.argmax(pred[0])
prediction = classes[class_idx]
confidence = round(float(np.max(pred)) * 100, 2)

logger.info(f"Prediction: {prediction}")
logger.info(f"Confidence: {confidence}%")

# Log all class probabilities
logger.info("\nClass Probabilities:")
for i, cls in enumerate(classes):
    logger.info(f"  {cls}: {pred[0][i]*100:.2f}%")

# ==================== GRAD-CAM ====================

logger.info("\nGenerating Grad-CAM visualization...")

try:
    # Get the last convolutional layer
    last_conv_layer = "conv5_block3_out"
    
    # Create model for Grad-CAM
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer).output,
            model.output
        ]
    )
    
    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model([x])
        loss = preds[:, class_idx]
    
    grads = tape.gradient(loss, conv_outputs)
    
    # Average gradients spatially
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Get convolutional output
    conv_outputs = conv_outputs[0]
    
    # Generate heatmap
    heatmap = tf.reduce_sum(pooled_grads * conv_outputs, axis=-1)
    
    # ReLU
    heatmap = np.maximum(heatmap, 0)
    
    # Normalize heatmap
    if np.max(heatmap) != 0:
        heatmap = heatmap / np.max(heatmap)
    
    # Resize heatmap to original image size
    heatmap = cv2.resize(heatmap, (224, 224))
    
    # Convert to uint8
    heatmap = np.uint8(255 * heatmap)
    
    # Apply colormap
    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Resize original image
    original_resized = cv2.resize(original, (224, 224))
    
    # Create overlay
    overlay = cv2.addWeighted(original_resized, 0.6, heatmap_color, 0.4, 0)
    
    logger.info("✓ Grad-CAM generated successfully")
    
except Exception as e:
    logger.error(f"Failed to generate Grad-CAM: {str(e)}")
    overlay = cv2.resize(original, (224, 224))

# ==================== SAVE RESULTS ====================

# Save overlay
output_path = "gradcam_output.jpg"
cv2.imwrite(output_path, overlay)
logger.info(f"✓ Overlay saved: {output_path}")

# ==================== VISUALIZATION ====================

try:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Original image
    axes[0, 0].imshow(cv2.cvtColor(original_resized, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Original MRI Image")
    axes[0, 0].axis("off")
    
    # Heatmap
    axes[0, 1].imshow(heatmap, cmap='jet')
    axes[0, 1].set_title("Grad-CAM Heatmap")
    axes[0, 1].axis("off")
    
    # Heatmap with colorbar
    axes[1, 0].imshow(heatmap_color)
    axes[1, 0].set_title("Heatmap (Colored)")
    axes[1, 0].axis("off")
    
    # Overlay
    axes[1, 1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"Grad-CAM Overlay\n{prediction} ({confidence}%)")
    axes[1, 1].axis("off")
    
    plt.tight_layout()
    plt.savefig("gradcam_visualization.png", dpi=150, bbox_inches='tight')
    logger.info("✓ Visualization saved: gradcam_visualization.png")
    plt.close()
    
except Exception as e:
    logger.warning(f"Could not save visualization: {str(e)}")

logger.info("\n========== GRAD-CAM COMPLETE ==========")
logger.info(f"Result: {prediction} with {confidence}% confidence")
logger.info(f"Output files:")
logger.info(f"  - {output_path} (overlay)")
logger.info(f"  - gradcam_visualization.png (detailed visualization)")
