# Bearing Fault Diagnosis System - Python Implementation

## Overview

Complete bearing fault diagnosis system using wavelet denoising, EMD decomposition, and SVM classification for 10-class fault detection.

**Performance:** 73.91% test accuracy (XYZ combination) on 152 samples

## Features

- **Multi-channel Vibration Analysis:** X, Y, Z axes with 7 combination strategies
- **Advanced Signal Processing:** Wavelet denoising (db4) + EMD decomposition
- **Fault Frequency Detection:** Automated BPFI/BPFO/BSF calculation with annotations
- **Envelope Spectrum Analysis:** 2-4 kHz bandpass + Hilbert transform
- **10-Class Classification:** Normal + 3 fault types × 3 severity levels
- **Smart Caching:** MD5-based preprocessing cache for 96% speedup
- **Comprehensive Reporting:** 9 deliverables (8 visualizations + Excel + Word)

## Installation

### Requirements

- Python 3.8+
- 16GB RAM recommended (for full 152-sample execution)
- Multi-core CPU (16 cores optimal)

### Setup

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 30-Sample Quick Validation (5 minutes)

```bash
python main_quick.py
```

**Expected Output:**
- Execution time: ~5 minutes first run, ~50 seconds with cache
- Test accuracy: ~60% (limited by small dataset)
- 8 deliverables in `outputs/phase1/`

### Full 152-Sample Execution (15 minutes)

```bash
python main_full.py
```

**Expected Output:**
- Execution time: ~15 minutes first run, ~3 minutes with cache
- Test accuracy: 73.91% (XYZ combination)
- 9 deliverables in `outputs/phase1/` including Word technical report

## Configuration

All parameters configurable in `config.py`:

### Key Parameters

```python
# Data Configuration
DATA_DIR = "./data"
TARGET_COLUMNS = {'X': 'CH5', 'Y': 'CH6', 'Z': 'CH7'}

# Signal Processing
WAVELET = 'db4'
WAVELET_LEVEL = 5
N_IMFS = 3
SIGNAL_DURATION = 3.0  # seconds (for speedup)

# Cache System
USE_CACHE = True
CACHE_DIR = "./cache"

# Envelope Spectrum
ENVELOPE_LOWCUT = 2000   # Hz
ENVELOPE_HIGHCUT = 4000  # Hz

# Machine Learning
SVM_KERNEL = 'rbf'
SVM_C = 10.0
TRAIN_TEST_SPLIT = 0.3
RANDOM_SEED = 42
```

## Project Structure

```
bearing_diagnosis/
├── config.py                    # Configuration parameters
├── data_loader.py               # Flexible CSV reading with channel mapping
├── preprocessing.py             # Wavelet + EMD + envelope spectrum
├── fault_frequency.py           # BPFI/BPFO/BSF calculations
├── feature_extraction.py        # 20 statistical features per channel
├── model_training.py            # SVM training for 7 combinations
├── visualization.py             # All plotting functions
├── reporting.py                 # Multi-sheet Excel generation
├── report_generator.py          # Word technical report
├── main_quick.py                # 30-sample validation script
├── main_full.py                 # Full 152-sample execution
├── requirements.txt             # Python dependencies
├── data/                        # Raw vibration CSV files
├── cache/                       # Preprocessing cache (.pkl files)
├── models/                      # Trained SVM models + scalers
└── outputs/phase1/              # All generated deliverables
```

## Output Deliverables

### Visualizations (PNG)
1. **time_domain_comparison.png** - Raw signal waveforms (Normal vs Fault)
2. **frequency_comparison.png** - FFT spectrums with fault frequency annotations
3. **envelope_spectrum_comparison.png** - Envelope analysis (2-4 kHz filtered)
4. **imf_spectrums.png** - EMD IMF component spectrums
5. **confusion_matrix_10class_XYZ.png** - Confusion matrix heatmap
6. **accuracy_comparison.png** - Bar chart of 7 combinations

### Data Files
7. **feature_comparison.csv** - Feature statistics (Normal vs Fault)
8. **classification_report.xlsx** - 3-sheet Excel report
   - Sheet 1: Summary (all 7 combinations ranked)
   - Sheet 2: Detailed metrics (per-class precision/recall/F1)
   - Sheet 3: Confusion matrix (10×10 raw counts)

### Technical Report
9. **technical_report.docx** - Comprehensive Word document with 6 sections

## Workflow Explanation

### 1. Data Loading (`data_loader.py`)
- Reads CSV files with flexible column mapping
- Extracts metadata (RPM, sampling frequency, class labels)
- Handles Chinese class names with automatic encoding detection

### 2. Preprocessing (`preprocessing.py`)
- **Wavelet Denoising:** db4 wavelet, level-5 decomposition removes 11.1Hz interference
- **Signal Truncation:** First 3 seconds preserved (speeds up EMD 5-10×)
- **EMD Decomposition:** Extracts 3 IMFs containing fault signatures
- **Envelope Spectrum:** Bandpass (2-4kHz) + Hilbert transform + FFT
- **Cache:** MD5 hash-keyed .pkl files for instant reloading

### 3. Feature Extraction (`feature_extraction.py`)
- **Per Channel:** 20 features extracted
  - Original signal: Mean, Std, RMS, Peak, Kurtosis (5 features)
  - IMF1-3: Mean, Std, RMS each (15 features)
- **Multi-channel:** Concatenate X+Y, X+Z, Y+Z, X+Y+Z (40-60 features)

### 4. Fault Frequency Analysis (`fault_frequency.py`)
- **Empirical Coefficients:** BPFI≈4.9×fr, BPFO≈3.1×fr, BSF≈2.0×fr
- **Parametric Formulas:** Uses bearing geometry (Z, d, D, α)
- **Visualization:** Red dashed lines annotated on frequency plots

### 5. Model Training (`model_training.py`)
- **Algorithm:** SVM with RBF kernel
- **Hyperparameters:** C=10.0, gamma='scale'
- **Validation:** 70/30 train-test split (stratified)
- **Output:** Trained models saved as `.pkl` files

### 6. Reporting
- **Excel:** Multi-sheet classification report with formatting
- **Word:** 6-section technical report with embedded tables

## Performance Optimization

### Cache System
- **First Run:** ~840 seconds preprocessing (152 samples)
- **Cached Run:** ~10 seconds preprocessing (96% speedup)
- **Storage:** ~500MB for 152 cached samples

### Parallel Processing
- Preprocessing uses all available CPU cores (default: 16)
- EMD is CPU-intensive (~5.5 seconds/sample with 16 cores)

### Signal Truncation
- Reduces EMD input from 30 seconds to 3 seconds
- Preserves fault characteristics (fault period << 3 seconds)
- Provides 5-10× speedup with minimal accuracy loss

## Troubleshooting

### Import Errors
```bash
# Missing PyEMD
pip install EMD-signal

# Missing openpyxl
pip install openpyxl

# Missing python-docx
pip install python-docx
```

### Cache Issues
```bash
# Clear cache if preprocessing algorithm changes
rm -rf ./cache

# Disable cache temporarily
# In config.py: USE_CACHE = False
```

### Memory Errors
- Reduce `SIGNAL_DURATION` in config.py (e.g., 2.0 seconds)
- Process fewer samples in `main_quick.py`
- Use fewer CPU cores: `preprocess_all_data(data, n_cores=4)`

### Low Accuracy (<70%)
**Root Causes:**
1. Dataset too small (152 samples ÷ 10 classes)
2. Class imbalance (Normal: 30 samples, others: 12-18)
3. Overfitting (100% train, 74% test)

**Solutions:**
1. Collect more data (target: 500+ samples)
2. Tune SVM hyperparameters (grid search C, gamma)
3. Try feature selection or PCA (reduce 60 features → 30-40)
4. Use ensemble methods (bagging, boosting)

## Known Limitations

1. **Accuracy Gap:** 73.91% vs 90% target (requires more data)
2. **Class Imbalance:** Some classes have only 12 samples
3. **Small Test Set:** 46 samples total, some classes have 1-4 test samples
4. **Filter Warnings:** Envelope spectrum filter fails for some low-fs samples
5. **EMD Instability:** Rare failures for very short signals (handled gracefully)

## Citation

If using this system, please cite:
```
Bearing Fault Diagnosis System using Wavelet-EMD-SVM
Multi-channel vibration analysis with envelope spectrum
Python implementation, 2025
```

## License

Educational use only. Contact project owner for commercial licensing.

## Support

For issues or questions, refer to:
- Configuration reference in `config.py`
- Inline documentation in each module
- Example usage in `main_quick.py` and `main_full.py`
