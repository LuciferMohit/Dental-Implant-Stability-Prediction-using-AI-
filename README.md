# Medical Imaging Model

A machine learning pipeline for medical imaging analysis using multimodal deep learning approaches.

## Overview

This repository contains a complete pipeline for training and deploying medical imaging models. The main entry point is `app_v3.py`, which orchestrates the model inference and predictions.

## Features

- **Multimodal Analysis**: Combines clinical data with radiomics and imaging features
- **Multiple Model Variants**: Includes ensemble, hybrid, and specialized model architectures
- **ROI Extraction**: Automated region of interest extraction from medical images
- **Feature Engineering**: Comprehensive feature extraction and preprocessing
- **GPU Support**: Optimized training with GPU acceleration

## Quick Start

### Prerequisites

- Python 3.7+
- Required dependencies (install via pip)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd <repository-folder>

# Install dependencies
pip install -r requirements.txt
```

### Running the Model

```bash
# Run the main application
python app_v3.py
```

## Project Structure

### Core Application
- `app_v3.py` - Main application entry point for model inference

### Data Processing
- `clean_data.py` - Data cleaning and preprocessing
- `extract_features.py` / `extract_features_v2.py` - Feature extraction from raw data
- `extract_rois.py` / `extract_rois_v2.py` / `extract_rois_v3.py` - ROI extraction from images
- `build_implant_level_table.py` - Building structured data tables

### Training Scripts
- `train_final_v2_clean.py` - Final trained model (recommended)
- `train_ensemble_final.py` - Ensemble model training
- `train_multimodal.py` - Multimodal model training
- `train_hybrid_elite.py` - Hybrid architecture training
- `train_radiomics_only.py` / `train_clinical_only.py` - Specialized single-modality models
- `train_gpu.py` / `train_gpu_v2.py` / `train_gpu_v3.py` - GPU-optimized training scripts

### Other Versions
- `app_v2.py` / `app_final.py` - Previous application versions

## File Organization

| Directory | Purpose |
|-----------|---------|
| Root | Main Python scripts for data processing and model training |
| `.venv/` | Python virtual environment (excluded from version control) |

## Usage

### Data Preparation
1. Place raw data in the appropriate input directory
2. Run `clean_data.py` to preprocess the data
3. Run `extract_features.py` to generate feature vectors
4. Run `extract_rois.py` to extract regions of interest

### Model Training
1. Execute the appropriate training script (e.g., `train_final_v2_clean.py`)
2. The model will be saved during training

### Model Inference
1. Run `app_v3.py` with your data
2. Results will be output according to configuration

## Configuration

Modify parameters in individual scripts as needed:
- Model hyperparameters in training scripts
- Data paths in processing scripts
- Model paths and inference parameters in `app_v3.py`

## Performance

The ensemble model typically achieves the best performance. See individual script documentation for benchmark results.

## Contributing

Contributions are welcome. Please ensure your code follows the existing structure and style.

## License

[Add your license information here]

## Contact

[Add contact information here]

## Acknowledgments

Built for medical imaging analysis and predictive modeling tasks.
