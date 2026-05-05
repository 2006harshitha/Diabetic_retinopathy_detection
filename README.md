# Diabetic Retinopathy Detection using IDRiD Dataset

A comprehensive Python project that combines Digital Image Processing techniques with Deep Learning to detect Diabetic Retinopathy severity from retinal images.

## Project Overview

This project implements a complete pipeline for:
1. **Image Enhancement**: Using advanced DIP techniques to improve retinal image quality
2. **Feature Extraction**: Highlighting blood vessels and important structures
3. **Classification**: Using CNN with transfer learning to classify DR severity

## Features

### Image Processing Pipeline
- **Green Channel Extraction**: Optimized for blood vessel contrast
- **Gaussian Blur**: Noise reduction
- **CLAHE**: Contrast Limited Adaptive Histogram Equalization
- **Morphological Operations**: Background subtraction
- **Edge Detection**: Canny and Sobel operators for vessel detection

### Deep Learning Model
- **Transfer Learning**: ResNet50 pre-trained on ImageNet
- **Data Augmentation**: Rotation, flipping, zooming
- **5-Class Classification**: No DR, Mild, Moderate, Severe, Proliferative DR

## Dataset Structure

The project expects the IDRiD dataset to be organized as follows:

```
IDRiD_dataset/
├── No DR/
│   ├── image1.jpg
│   ├── image2.png
│   └── ...
├── Mild/
│   ├── image1.jpg
│   └── ...
├── Moderate/
│   ├── image1.jpg
│   └── ...
├── Severe/
│   ├── image1.jpg
│   └── ...
└── Proliferative DR/
    ├── image1.jpg
    └── ...
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone or download the project**
   ```bash
   # If using git
   git clone <repository-url>
   cd diabetic-retinopathy-detector
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download IDRiD Dataset**
   - Download from: [IDRiD Dataset Official Page](https://idrid.grand-challenge.org/)
   - Extract and organize as shown in the dataset structure above
   - Place the dataset folder in the project directory

## Usage

### Running the Complete Pipeline

```bash
python diabetic_retinopathy_detector.py
```

This will:
1. Load and preprocess the dataset
2. Apply image enhancement techniques
3. Train the CNN model
4. Evaluate performance
5. Display visualizations
6. Save the trained model

### Using Individual Components

```python
from diabetic_retinopathy_detector import DiabeticRetinopathyDetector

# Initialize detector
detector = DiabeticRetinopathyDetector(image_size=(224, 224))

# Load data
X_train, X_test, y_train, y_test = detector.load_data("IDRiD_dataset")

# Enhance a single image
enhanced = detector.enhance_image(image)

# Build and train model
detector.build_model()
history = detector.train_model(X_train, y_train, X_test, y_test)

# Evaluate
report, cm, predictions = detector.evaluate_model(X_test, y_test)
```

## Output Files

The pipeline generates several outputs:

- **diabetic_retinopathy_model.h5**: Trained model file
- **enhanced_samples/**: Directory with sample enhanced images
- **Training plots**: Accuracy and loss graphs
- **Confusion Matrix**: Visual representation of model performance
- **Sample Predictions**: Visual comparison of original vs enhanced images with predictions

## Key Functions

### Image Enhancement Pipeline
```python
def enhance_image(self, image):
    """
    Complete enhancement pipeline:
    1. Extract green channel
    2. Apply Gaussian blur
    3. Apply CLAHE
    4. Perform background subtraction
    """
```

### Blood Vessel Detection
```python
def enhance_blood_vessels(self, image):
    """
    Vessel enhancement using:
    1. Canny edge detection
    2. Sobel edge detection
    """
```

### Model Architecture
- **Base Model**: ResNet50 (frozen layers)
- **Custom Head**: GlobalAveragePooling2D → Dense(256) → Dropout → Output(5)
- **Optimizer**: Adam
- **Loss**: Sparse Categorical Crossentropy

## Performance Metrics

The model provides:
- **Overall Accuracy**
- **Per-class Precision, Recall, F1-score**
- **Confusion Matrix**
- **Training/Validation curves**

## Customization

### Changing Image Size
```python
detector = DiabeticRetinopathyDetector(image_size=(299, 299))  # For Xception
```

### Using Different Base Models
Modify the `build_model()` method to use:
- VGG16: `tf.keras.applications.VGG16`
- InceptionV3: `tf.keras.applications.InceptionV3`
- EfficientNet: `tf.keras.applications.EfficientNetB0`

### Adjusting Enhancement Parameters
```python
# CLAHE parameters
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))

# Gaussian blur kernel size
blurred = cv2.GaussianBlur(green_channel, (7, 7), 0)
```

## Troubleshooting

### Common Issues

1. **Memory Issues**
   - Reduce batch size in `train_model()`
   - Use smaller image size
   - Limit dataset size for testing

2. **Dataset Loading Errors**
   - Verify dataset structure
   - Check image file formats
   - Ensure correct path in `DATA_DIR`

3. **Training Issues**
   - Reduce learning rate
   - Increase patience in early stopping
   - Check class distribution

### GPU Support

For GPU acceleration:
```bash
# Install GPU version of TensorFlow
pip install tensorflow-gpu

# Verify GPU is detected
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## File Descriptions

- **diabetic_retinopathy_detector.py**: Main implementation file
- **requirements.txt**: Python dependencies
- **README.md**: This documentation file

## Technical Details

### Image Processing Techniques

1. **Green Channel Extraction**: The green channel provides the best contrast for blood vessels in retinal images.

2. **CLAHE**: Enhances local contrast while limiting noise amplification.

3. **Morphological Background Subtraction**: Removes the optic disc and other background structures.

4. **Edge Detection**: Canny and Sobel operators highlight vessel boundaries.

### Deep Learning Architecture

The model uses transfer learning to leverage pre-trained features from ImageNet, adapting them for medical image classification through fine-tuning.

## Citation

If you use this project, please cite the IDRiD dataset:
```
@article{porwal2020idrid,
  title={IDRiD: Indian diabetic retinopathy image dataset},
  author={Porwal, Pankaj and Pachade, Sachin and Kokare, Manesh and Deshmukh, Girish and Sahasrabuddhe, Vivek and Soni, Ameya and Bane, Sushant},
  journal={IEEE Access},
  volume={8},
  pages={177552--177563},
  year={2020},
  publisher={IEEE}
}
```

## License

This project is for educational and research purposes. Please refer to the IDRiD dataset license for usage terms.

## Contact

For questions or issues, please create an issue in the project repository.
