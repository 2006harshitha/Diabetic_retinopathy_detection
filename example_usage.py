#!/usr/bin/env python3
"""
Example usage of single image prediction
"""

import subprocess
import sys
from pathlib import Path

def show_usage_examples():
    print("🎯 SINGLE IMAGE DETECTION USAGE EXAMPLES")
    print("=" * 50)
    
    print("\n📝 Basic Usage:")
    print("python predict_single_image.py --image path/to/retinal_image.jpg")
    
    print("\n📝 With Custom Model Path:")
    print("python predict_single_image.py --image image.jpg --model outputs/my_model.keras")
    
    print("\n📝 With Custom Image Size:")
    print("python predict_single_image.py --image image.jpg --size 256")
    
    print("\n📝 Full Example:")
    print('python predict_single_image.py --image "IDRiD_dataset/B. Disease Grading/1. Original Images/a. Training Set/IDRiD_001.jpg" --model "outputs/idrid_multitask_model.keras"')
    
    print("\n🔍 What the script tells you:")
    print("• DR Severity: No DR, Mild, Moderate, Severe, or Proliferative")
    print("• Macular Edema Risk: No Risk, Low Risk, or High Risk")
    print("• Confidence scores for each prediction")
    print("• Clinical recommendations based on results")
    
    print("\n📋 Supported Image Formats:")
    print("• .jpg, .jpeg, .png, .bmp, .tif, .tiff")
    
    print("\n⚠️  Important Notes:")
    print("• Image should be a retinal fundus photo")
    print("• Model must be trained before use")
    print("• Results are for screening purposes only")
    print("• Always consult healthcare professionals for diagnosis")

if __name__ == "__main__":
    show_usage_examples()
