#!/usr/bin/env python3
"""
Single Image Diabetic Retinopathy Detection Script
Usage: python predict_single_image.py --image path/to/image.jpg --model path/to/model.keras
"""

import argparse
import numpy as np
import cv2
import tensorflow as tf
from pathlib import Path
import sys

def preprocess_retina_image(image_bgr: np.ndarray, image_size: tuple = (224, 224)) -> np.ndarray:
    """
    Apply the same preprocessing as training pipeline
    - CLAHE (contrast enhancement) on LAB-L channel
    - Gaussian blur (noise reduction)
    - Resize and normalize
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.GaussianBlur(image_rgb, (5, 5), 0)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

    resized = cv2.resize(enhanced, image_size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized

def load_model(model_path: str):
    """Load the trained model"""
    try:
        model = tf.keras.models.load_model(model_path)
        print(f"✅ Model loaded successfully from: {model_path}")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def predict_single_image(model, image_path: str):
    """Predict DR and DME for a single image"""
    
    # Load and preprocess image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Error: Could not read image from {image_path}")
        return None
    
    # Preprocess
    processed_image = preprocess_retina_image(image)
    input_batch = np.expand_dims(processed_image, axis=0)
    
    # Make prediction
    predictions = model.predict(input_batch, verbose=0)
    
    # Extract DR and DME predictions
    dr_probs = predictions[0][0]  # First output, first (only) sample
    dme_probs = predictions[1][0]  # Second output, first (only) sample
    
    # Get predicted classes
    dr_pred_class = np.argmax(dr_probs)
    dme_pred_class = np.argmax(dme_probs)
    
    # Get confidence scores
    dr_confidence = np.max(dr_probs) * 100
    dme_confidence = np.max(dme_probs) * 100
    
    return {
        'dr_probs': dr_probs,
        'dme_probs': dme_probs,
        'dr_pred_class': dr_pred_class,
        'dme_pred_class': dme_pred_class,
        'dr_confidence': dr_confidence,
        'dme_confidence': dme_confidence
    }

def interpret_results(results):
    """Interpret and display results in user-friendly format"""
    
    dr_grade_names = {
        0: "No DR (Healthy)",
        1: "Mild DR", 
        2: "Moderate DR",
        3: "Severe DR",
        4: "Proliferative DR"
    }
    
    dme_risk_names = {
        0: "No Risk",
        1: "Low Risk", 
        2: "High Risk"
    }
    
    dr_pred = results['dr_pred_class']
    dme_pred = results['dme_pred_class']
    
    print("\n" + "="*60)
    print("🩺 DIABETIC RETINOPATHY DETECTION RESULTS")
    print("="*60)
    
    print(f"\n📊 DR Severity: {dr_grade_names[dr_pred]} (Class {dr_pred})")
    print(f"   Confidence: {results['dr_confidence']:.1f}%")
    print(f"   Probabilities: {[f'{p:.1%}' for p in results['dr_probs']]}")
    
    print(f"\n💧 Macular Edema Risk: {dme_risk_names[dme_pred]} (Class {dme_pred})")
    print(f"   Confidence: {results['dme_confidence']:.1f}%")
    print(f"   Probabilities: {[f'{p:.1%}' for p in results['dme_probs']]}")
    
    # Clinical interpretation
    print(f"\n🏥 CLINICAL INTERPRETATION:")
    
    if dr_pred == 0:
        print("   ✅ No signs of diabetic retinopathy detected")
        print("   💡 Recommendation: Routine screening as per diabetes care guidelines")
    elif dr_pred in [1, 2]:
        print("   ⚠️  Early to moderate diabetic retinopathy detected")
        print("   💡 Recommendation: Close monitoring, optimize blood sugar control")
    else:
        print("   🚨 Severe diabetic retinopathy detected")
        print("   💡 Recommendation: Urgent ophthalmology referral needed")
    
    if dme_pred == 2:
        print("   🔴 High risk of macular edema - potential vision threat")
    elif dme_pred == 1:
        print("   🟡 Low risk of macular edema - monitor closely")
    else:
        print("   ✅ No significant macular edema risk")
    
    print("\n" + "="*60)

def main():
    parser = argparse.ArgumentParser(description="Detect diabetic retinopathy from a single retinal image")
    parser.add_argument("--image", type=str, required=True, help="Path to the retinal image")
    parser.add_argument("--model", type=str, default="outputs/idrid_multitask_model.keras", 
                       help="Path to the trained model file")
    parser.add_argument("--size", type=int, default=224, help="Image size for preprocessing")
    
    args = parser.parse_args()
    
    # Check if image exists
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ Error: Image file not found: {args.image}")
        sys.exit(1)
    
    # Check if model exists
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Error: Model file not found: {args.model}")
        print(f"💡 Make sure you have trained the model and the file exists")
        sys.exit(1)
    
    print(f"🔍 Analyzing image: {image_path}")
    print(f"🧠 Using model: {model_path}")
    
    # Load model
    model = load_model(str(model_path))
    if model is None:
        sys.exit(1)
    
    # Make prediction
    print("🔄 Processing image and making predictions...")
    results = predict_single_image(model, str(image_path))
    
    if results is None:
        sys.exit(1)
    
    # Display results
    interpret_results(results)

if __name__ == "__main__":
    main()
