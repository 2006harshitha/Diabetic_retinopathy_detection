#!/usr/bin/env python3
"""
Extract features from test image and detect diabetic retinopathy risk
Shows traditional lesion features + deep learning features + risk assessment
"""

import argparse
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import pandas as pd
from sklearn.metrics import confusion_matrix

def preprocess_retina_image(image_bgr: np.ndarray, image_size: tuple = (224, 224)) -> np.ndarray:
    """Enhanced preprocessing for feature extraction"""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    
    denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
    resized = cv2.resize(denoised, image_size, interpolation=cv2.INTER_CUBIC)
    normalized = resized.astype(np.float32) / 255.0
    
    return normalized

def extract_traditional_features(image_bgr: np.ndarray, output_dir: Path) -> dict:
    """Extract traditional lesion features like in training pipeline"""
    
    print("🔬 Extracting Traditional Lesion Features...")
    
    # Convert to different channels
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Enhanced channels for better lesion detection
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    gray_eq = cv2.equalizeHist(image_gray)
    green_eq = cv2.equalizeHist(image_rgb[:, :, 1])
    
    features = {}
    
    # 1. Microaneurysms (small dark lesions)
    ma_blackhat = cv2.morphologyEx(green_eq, cv2.MORPH_BLACKHAT, 
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    features['microaneurysms'] = ma_blackhat
    
    # 2. Hemorrhages (larger dark lesions)
    he_blackhat = cv2.morphologyEx(green_eq, cv2.MORPH_BLACKHAT,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    features['hemorrhages'] = he_blackhat
    
    # 3. Hard Exudates (bright sharp lesions)
    hard_tophat = cv2.morphologyEx(gray_eq, cv2.MORPH_TOPHAT,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    features['hard_exudates'] = hard_tophat
    
    # 4. Soft Exudates (bright diffuse lesions)
    blur = cv2.GaussianBlur(gray_eq, (21, 21), 0)
    soft_resp = cv2.subtract(gray_eq, blur)
    features['soft_exudates'] = soft_resp
    
    # 5. Blood Vessels (for additional context)
    vessels = cv2.morphologyEx(l_enhanced, cv2.MORPH_GRADIENT,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    features['blood_vessels'] = vessels
    
    # Save feature visualizations
    feature_dir = output_dir / "extracted_features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    
    for name, feature_map in features.items():
        # Normalize for visualization
        viz = cv2.normalize(feature_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(str(feature_dir / f"{name}.png"), viz)
        print(f"   ✅ Saved {name}: {feature_dir / f'{name}.png'}")
    
    return features

def extract_deep_features(model, image_path: str, output_dir: Path) -> np.ndarray:
    """Extract deep learning features from the model"""
    
    print("🧠 Extracting Deep Learning Features...")
    
    # Load and preprocess image
    image = cv2.imread(image_path)
    processed_image = preprocess_retina_image(image)
    input_batch = np.expand_dims(processed_image, axis=0)
    
    # Create feature extractor (from global average pooling layer)
    feature_extractor = tf.keras.Model(
        inputs=model.inputs, 
        outputs=model.get_layer("gap").output
    )
    
    # Extract features
    deep_features = feature_extractor.predict(input_batch, verbose=0)
    
    # Save features
    features_df = pd.DataFrame(deep_features)
    features_df.columns = [f"feature_{i}" for i in range(deep_features.shape[1])]
    features_df.to_csv(output_dir / "deep_features.csv", index=False)
    
    print(f"   ✅ Extracted {deep_features.shape[1]} deep features")
    print(f"   ✅ Saved to: {output_dir / 'deep_features.csv'}")
    
    return deep_features[0]

def detect_risk(model, image_path: str) -> dict:
    """Detect DR and DME risk from the image"""
    
    print("🎯 Detecting Diabetic Retinopathy Risk...")
    
    # Load and preprocess image
    image = cv2.imread(image_path)
    processed_image = preprocess_retina_image(image)
    input_batch = np.expand_dims(processed_image, axis=0)
    
    # Make prediction
    predictions = model.predict(input_batch, verbose=0)
    
    dr_probs = predictions[0][0]
    dme_probs = predictions[1][0]
    
    # Get predictions and confidence
    dr_pred = np.argmax(dr_probs)
    dme_pred = np.argmax(dme_probs)
    dr_confidence = np.max(dr_probs) * 100
    dme_confidence = np.max(dme_probs) * 100
    
    # Class names
    dr_names = {0: "No DR", 1: "Mild DR", 2: "Moderate DR", 3: "Severe DR", 4: "Proliferative DR"}
    dme_names = {0: "No Risk", 1: "Low Risk", 2: "High Risk"}
    
    results = {
        'dr_pred': dr_pred,
        'dr_name': dr_names[dr_pred],
        'dr_confidence': dr_confidence,
        'dr_probs': dr_probs,
        'dme_pred': dme_pred,
        'dme_name': dme_names[dme_pred],
        'dme_confidence': dme_confidence,
        'dme_probs': dme_probs
    }
    
    print(f"   🩺 DR: {results['dr_name']} (Confidence: {dr_confidence:.1f}%)")
    print(f"   💧 DME: {results['dme_name']} (Confidence: {dme_confidence:.1f}%)")
    
    return results

def visualize_results(image_path: str, traditional_features: dict, deep_features: np.ndarray, 
                     risk_results: dict, output_dir: Path):
    """Create comprehensive visualization of all results"""
    
    print("📊 Creating Visualization...")
    
    # Load original image
    original_image = cv2.imread(image_path)
    original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    
    # Create large figure
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Original Image
    ax1 = plt.subplot(3, 4, 1)
    ax1.imshow(original_rgb)
    ax1.set_title("Original Retinal Image", fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # 2-6. Traditional Features
    feature_names = ['microaneurysms', 'hemorrhages', 'hard_exudates', 'soft_exudates', 'blood_vessels']
    feature_titles = ['Microaneurysms', 'Hemorrhages', 'Hard Exudates', 'Soft Exudates', 'Blood Vessels']
    
    for i, (name, title) in enumerate(zip(feature_names, feature_titles)):
        ax = plt.subplot(3, 4, i + 2)
        feature_map = traditional_features[name]
        
        # Apply colormap for better visualization
        if name in ['microaneurysms', 'hemorrhages']:
            # Dark lesions - use inverted colormap
            viz = cv2.normalize(feature_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            ax.imshow(viz, cmap='Reds')
        else:
            # Bright lesions - use normal colormap
            viz = cv2.normalize(feature_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            ax.imshow(viz, cmap='Blues')
        
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    
    # 7. Deep Features Visualization (top 20 features)
    ax7 = plt.subplot(3, 4, 7)
    top_indices = np.argsort(np.abs(deep_features))[-20:]
    top_features = deep_features[top_indices]
    
    colors = ['red' if f < 0 else 'blue' for f in top_features]
    bars = ax7.barh(range(20), top_features, color=colors, alpha=0.7)
    ax7.set_title("Top 20 Deep Features", fontsize=10)
    ax7.set_xlabel("Feature Value")
    ax7.set_ylabel("Feature Index")
    ax7.grid(alpha=0.3)
    
    # 8. DR Probability Distribution
    ax8 = plt.subplot(3, 4, 8)
    dr_labels = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']
    dr_colors = ['green', 'yellow', 'orange', 'red', 'darkred']
    bars = ax8.bar(dr_labels, risk_results['dr_probs'] * 100, color=dr_colors, alpha=0.7)
    ax8.set_title(f"DR Prediction\n{risk_results['dr_name']}", fontsize=10)
    ax8.set_ylabel("Probability (%)")
    ax8.set_ylim(0, 100)
    ax8.grid(alpha=0.3)
    
    # Highlight predicted class
    bars[risk_results['dr_pred']].set_edgecolor('black')
    bars[risk_results['dr_pred']].set_linewidth(2)
    
    # 9. DME Probability Distribution
    ax9 = plt.subplot(3, 4, 9)
    dme_labels = ['No Risk', 'Low Risk', 'High Risk']
    dme_colors = ['green', 'yellow', 'red']
    bars = ax9.bar(dme_labels, risk_results['dme_probs'] * 100, color=dme_colors, alpha=0.7)
    ax9.set_title(f"DME Prediction\n{risk_results['dme_name']}", fontsize=10)
    ax9.set_ylabel("Probability (%)")
    ax9.set_ylim(0, 100)
    ax9.grid(alpha=0.3)
    
    # Highlight predicted class
    bars[risk_results['dme_pred']].set_edgecolor('black')
    bars[risk_results['dme_pred']].set_linewidth(2)
    
    # 10. Risk Assessment Summary
    ax10 = plt.subplot(3, 4, 10)
    ax10.axis('off')
    
    # Determine risk level
    dr_risk = "Low" if risk_results['dr_pred'] <= 1 else "Moderate" if risk_results['dr_pred'] <= 2 else "High"
    dme_risk = "Low" if risk_results['dme_pred'] <= 1 else "High"
    overall_risk = "High" if dr_risk == "High" or dme_risk == "High" else "Moderate" if dr_risk == "Moderate" else "Low"
    
    risk_colors = {"Low": "green", "Moderate": "orange", "High": "red"}
    
    summary_text = f"""
RISK ASSESSMENT

Overall Risk: {overall_risk}

DR Severity: {risk_results['dr_name']}
Confidence: {risk_results['dr_confidence']:.1f}%

DME Risk: {risk_results['dme_name']}
Confidence: {risk_results['dme_confidence']:.1f}%

Recommendation:
"""
    
    if overall_risk == "Low":
        summary_text += "Routine screening\nas per guidelines"
    elif overall_risk == "Moderate":
        summary_text += "Close monitoring\nOptimize control"
    else:
        summary_text += "Urgent referral\nneeded"
    
    ax10.text(0.1, 0.5, summary_text, fontsize=10, 
              bbox=dict(boxstyle="round,pad=0.3", facecolor=risk_colors[overall_risk], alpha=0.3),
              verticalalignment='center')
    
    # 11. Feature Statistics
    ax11 = plt.subplot(3, 4, 11)
    ax11.axis('off')
    
    # Calculate some statistics
    feature_stats = {
        'Microaneurysms': np.sum(traditional_features['microaneurysms'] > 50),
        'Hemorrhages': np.sum(traditional_features['hemorrhages'] > 50),
        'Hard Exudates': np.sum(traditional_features['hard_exudates'] > 50),
        'Soft Exudates': np.sum(traditional_features['soft_exudates'] > 50),
    }
    
    stats_text = "LESION DETECTION\n\n"
    for lesion, count in feature_stats.items():
        status = "Detected" if count > 0 else "Not Detected"
        color = "green" if count > 0 else "gray"
        stats_text += f"{lesion}: {status}\n"
    
    ax11.text(0.1, 0.5, stats_text, fontsize=10,
              bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.3),
              verticalalignment='center')
    
    # 12. Confidence Meter
    ax12 = plt.subplot(3, 4, 12)
    ax12.axis('off')
    
    avg_confidence = (risk_results['dr_confidence'] + risk_results['dme_confidence']) / 2
    
    # Create confidence gauge
    confidence_color = "green" if avg_confidence > 60 else "orange" if avg_confidence > 40 else "red"
    
    gauge_text = f"PREDICTION CONFIDENCE\n\n"
    gauge_text += f"DR: {risk_results['dr_confidence']:.1f}%\n"
    gauge_text += f"DME: {risk_results['dme_confidence']:.1f}%\n"
    gauge_text += f"Average: {avg_confidence:.1f}%\n\n"
    
    if avg_confidence > 60:
        gauge_text += "Status: RELIABLE"
    elif avg_confidence > 40:
        gauge_text += "Status: MODERATE"
    else:
        gauge_text += "Status: UNCERTAIN"
    
    ax12.text(0.1, 0.5, gauge_text, fontsize=10,
              bbox=dict(boxstyle="round,pad=0.3", facecolor=confidence_color, alpha=0.3),
              verticalalignment='center')
    
    plt.suptitle(f"Diabetic Retinopathy Analysis - {Path(image_path).name}", 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save visualization
    output_path = output_dir / "complete_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Saved complete analysis: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Extract features and detect DR risk from test image")
    parser.add_argument("--image", type=str, required=True, help="Path to the retinal image")
    parser.add_argument("--model", type=str, default="outputs/idrid_multitask_model.keras", 
                       help="Path to the trained model file")
    parser.add_argument("--output", type=str, default="feature_analysis", 
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🔬 FEATURE EXTRACTION & RISK DETECTION")
    print("=" * 50)
    print(f"📁 Image: {args.image}")
    print(f"🧠 Model: {args.model}")
    print(f"📊 Output: {output_dir}")
    
    # Check files
    if not Path(args.image).exists():
        print(f"❌ Image not found: {args.image}")
        sys.exit(1)
    
    if not Path(args.model).exists():
        print(f"❌ Model not found: {args.model}")
        sys.exit(1)
    
    # Load model
    try:
        model = tf.keras.models.load_model(args.model, compile=False)
        print(f"✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        sys.exit(1)
    
    # 1. Extract traditional features
    image = cv2.imread(args.image)
    traditional_features = extract_traditional_features(image, output_dir)
    
    # 2. Extract deep features
    deep_features = extract_deep_features(model, args.image, output_dir)
    
    # 3. Detect risk
    risk_results = detect_risk(model, args.image)
    
    # 4. Create visualization
    visualize_results(args.image, traditional_features, deep_features, risk_results, output_dir)
    
    # 5. Summary report
    print("\n" + "=" * 50)
    print("📋 ANALYSIS COMPLETE")
    print("=" * 50)
    print(f"🩺 DR Risk: {risk_results['dr_name']} ({risk_results['dr_confidence']:.1f}% confidence)")
    print(f"💧 DME Risk: {risk_results['dme_name']} ({risk_results['dme_confidence']:.1f}% confidence)")
    print(f"📁 Results saved to: {output_dir}")
    print(f"🖼️  Visualization: {output_dir / 'complete_analysis.png'}")
    print(f"📊 Deep features: {output_dir / 'deep_features.csv'}")
    print(f"🔬 Lesion maps: {output_dir / 'extracted_features/'}")

if __name__ == "__main__":
    main()
