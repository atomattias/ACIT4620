# CheXpert Dataset Preprocessing for Explainable Deep Learning

A comprehensive preprocessing pipeline for the CheXpert chest X-ray dataset, designed for pneumonia detection and explainable AI research.

## 📋 Overview

This repository contains modular preprocessing notebooks for the CheXpert dataset, implementing a complete pipeline from dataset setup to model explainability visualization using Grad-CAM.

### Key Features

- **Modular Design**: Independent modules that can be run separately
- **Environment Detection**: Automatically adapts to local PC or Google Colab
- **Complete Pipeline**: From dataset extraction to explainability visualization
- **Pneumonia Focus**: Specialized binary classification for pneumonia detection
- **Explainability**: Grad-CAM implementation for model interpretability

## 📁 Repository Structure

```
.
├── 01_chexpert_setup_local.ipynb    # Dataset setup and extraction
├── 02_chexpert_preprocessing.ipynb  # Complete preprocessing pipeline
└── README.md                         # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab
- Required packages:
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `PIL` (Pillow)
  - `torch` (PyTorch)
  - `torchvision`
  - `opencv-python` (for Grad-CAM)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy matplotlib seaborn pillow torch torchvision opencv-python
   ```

3. **Download the CheXpert dataset**
   - Download `archive.zip` from the [CheXpert website](https://stanfordmlgroup.github.io/competitions/chexpert/)
   - Place it in the same directory as the notebooks

## 📚 Notebooks Overview

### 01_chexpert_setup_local.ipynb

**Purpose**: Initial dataset setup and extraction

**Modules**:
1. **Environment Setup**: Import libraries and configure settings
2. **Dataset Detection**: Find and verify the CheXpert dataset
3. **Dataset Extraction**: Extract dataset from zip file
4. **Path Configuration**: Set up all necessary file paths
5. **Data Verification**: Confirm dataset structure and integrity
6. **Dataset Preview**: Show sample data and statistics

**Usage**:
1. Place `archive.zip` in the same folder as the notebook
2. Run all cells in order
3. Verify that extraction was successful
4. Proceed to the preprocessing notebook

**Output**:
- Extracted dataset in `chexpert_data/` directory
- Global variables: `DATA_ROOT`, `TRAIN_CSV`, `VALID_CSV`, `TRAIN_IMG_DIR`

### 02_chexpert_preprocessing.ipynb

**Purpose**: Complete preprocessing pipeline for model training

**Modules**:
1. **Environment Setup and Data Loading**: Load data and configure environment
2. **Data Exploration and Analysis**: Analyze label distribution and dataset statistics
3. **Image Preprocessing Pipeline**: Create transforms, handle uncertain labels
4. **Train/Validation/Test Splits**: Create proper data splits (70/15/15)
5. **PyTorch Dataset and DataLoader Creation**: Custom dataset classes and data loaders
6. **Pneumonia-focused Binary Classification**: Specialized dataset for pneumonia detection
7. **Data Visualization and Validation**: Visualize samples and validate preprocessing
8. **Model Explainability with Grad-CAM**: Implement Grad-CAM for model interpretability

**Usage**:
1. **Prerequisite**: Run `01_chexpert_setup_local.ipynb` first (or ensure dataset is extracted)
2. Run all cells in order, or run modules independently
3. Each module can be run separately for debugging

**Output**:
- Preprocessed datasets (multi-label and binary pneumonia)
- PyTorch DataLoaders ready for training
- Grad-CAM implementation for explainability

## 🔧 Configuration

### Local PC Settings

The notebooks automatically detect local environment and use optimized settings:
- **Batch Size**: 16 (conservative for local development)
- **Number of Workers**: 2
- **Pin Memory**: Enabled
- **Image Size**: 224×224

### Google Colab Settings

If running in Google Colab, the notebooks will:
- Automatically detect Colab environment
- Apply Colab-optimized settings
- Enable mixed precision training (if available)
- Adjust batch size based on GPU memory

## 📊 Dataset Information

- **Dataset**: CheXpert v1.0
- **Images**: ~223,000 training images, ~234 validation images
- **Labels**: 14 pathology labels
- **Focus**: Pneumonia detection (binary classification)
- **Image Size**: 224×224 (resized from original)
- **Normalization**: ImageNet mean/std (for transfer learning)

### Pathology Labels

1. No Finding
2. Enlarged Cardiomediastinum
3. Cardiomegaly
4. Lung Opacity
5. Lung Lesion
6. Edema
7. Consolidation
8. **Pneumonia** (primary focus)
9. Atelectasis
10. Pneumothorax
11. Pleural Effusion
12. Pleural Other
13. Fracture
14. Support Devices

## 🎯 Usage Examples

### Basic Usage

```python
# After running both notebooks, you'll have:

# Multi-label classification
train_loader, val_loader, test_loader

# Binary pneumonia classification
pneumonia_train_loader, pneumonia_val_loader, pneumonia_test_loader

# Grad-CAM for explainability
from module_8 import GradCAM, visualize_gradcam
```

### Training a Model

```python
# Example: Train a ResNet50 model for pneumonia detection
import torchvision.models as models

model = models.resnet50(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, 1)  # Binary classification

# Use pneumonia_train_loader for training
# Use pneumonia_val_loader for validation
```

### Using Grad-CAM

```python
# After training your model
visualize_gradcam(
    model=trained_model,
    dataloader=pneumonia_test_loader,
    device=device,
    num_samples=8,
    model_name='resnet50',
    class_names=['No Pneumonia', 'Pneumonia']
)
```

## 🛠️ Troubleshooting

### Common Issues

1. **Dataset not found**
   - Ensure `archive.zip` is in the same directory as the notebooks
   - Run `01_chexpert_setup_local.ipynb` first

2. **Memory errors**
   - Reduce `BATCH_SIZE` in Module 3
   - Close other applications
   - Use smaller dataset subset for testing

3. **Image loading errors**
   - Verify dataset extraction was successful
   - Check that image paths in CSV match actual file locations
   - Ensure `TRAIN_IMG_DIR` is correctly set

4. **Path errors**
   - Run setup notebook first to configure paths
   - Check that `DATA_ROOT` points to extracted dataset

## 📝 Notes

- **Uncertain Labels**: The pipeline handles uncertain labels (-1.0) by converting them to negative (0.0)
- **Data Augmentation**: Applied only to training data (random flip, rotation, color jitter)
- **Normalization**: Uses ImageNet statistics for transfer learning compatibility
- **Frontal X-rays**: Pneumonia dataset filters for frontal X-rays only (better for detection)

## 🤝 Contributing

This is a research project. For issues or suggestions, please open an issue or submit a pull request.

## 📄 License

This project is for educational and research purposes. Please refer to the CheXpert dataset license for dataset usage terms.

## 🙏 Acknowledgments

- **CheXpert Dataset**: Stanford ML Group
- **Grad-CAM**: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Note**: This preprocessing pipeline is designed for explainable deep learning research, specifically focusing on pneumonia detection in chest X-ray images.

