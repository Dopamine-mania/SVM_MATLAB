"""
Configuration file for bearing fault diagnosis system
"""

# Data paths
DATA_ROOT = "../数据"
OUTPUT_DIR = "./outputs/phase2"  # Phase 2: Optimized results with RF K=30
MODEL_DIR = "./models"
LOG_DIR = "./logs"
CACHE_DIR = "./cache"

# Label encoding (10 classes)
LABEL_MAPPING = {
    ('正常', None): 0,
    ('内圈', '轻度'): 1,
    ('内圈', '中度'): 2,
    ('内圈', '重度'): 3,
    ('外圈', '轻度'): 4,
    ('外圈', '中度'): 5,
    ('外圈', '重度'): 6,
    ('滚动体', '轻度'): 7,
    ('滚动体', '中度'): 8,
    ('滚动体', '重度'): 9,
}

CLASS_NAMES = [
    'Normal',
    'Inner-Light', 'Inner-Medium', 'Inner-Severe',
    'Outer-Light', 'Outer-Medium', 'Outer-Severe',
    'Rolling-Light', 'Rolling-Medium', 'Rolling-Severe',
]

# Unit conversion
VOLTAGE_TO_G = 0.1  # 100mv/g sensitivity -> divide voltage by 0.1 to get acceleration

# Preprocessing parameters
WAVELET_TYPE = 'db4'
WAVELET_LEVEL = 5
WAVELET_THRESHOLD_MODE = 'soft'

# EMD parameters
N_IMFS = 3  # Extract first 3 IMF components
N_CORES = 16  # Number of cores for parallel processing

# Feature extraction
FEATURE_NAMES = ['Kurtosis', 'RMS', 'Crest Factor', 'Skewness', 'Envelope Energy']
CHANNEL_NAMES = ['X', 'Y', 'Z']
CHANNEL_COMBINATIONS = ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']

# Model training
TRAIN_TEST_SPLIT = 0.3  # 70% training, 30% testing
RANDOM_SEED = 42
SVM_KERNEL = 'rbf'
SVM_C = 20.0  # Optimized from 10.0 (Phase 2)
SVM_GAMMA = 0.05  # Optimized from 'scale' (Phase 2)

# Feature Selection (Phase 2 Optimization)
# Random Forest K=30 optimized feature indices for XYZ combination
# These 30 features achieved 80.43% test accuracy (+2.17% from baseline)
USE_FEATURE_SELECTION = True  # Enable optimized feature selection
FEATURE_SELECTION_K = 30  # Number of features to select
# RF selected indices (0-indexed for Python)
RF_SELECTED_INDICES = [0, 1, 2, 3, 4, 14, 16, 19, 21, 23, 24, 30, 32, 34, 36, 39, 40, 41, 42, 44, 45, 46, 47, 50, 51, 52, 54, 55, 56, 59]

# Cross-validation parameters
CV_FOLDS = 5
CV_STRATEGY = 'stratified'  # Stratified k-fold
CV_RANDOM_STATE = 42

# Hyperparameter grid search - Phase 2: Include optimized parameters
GRID_SEARCH_C = [1, 5, 10, 20, 50]  # Optimal: C=20 (Phase 2)
GRID_SEARCH_GAMMA = ['scale', 0.001, 0.01, 0.05]  # Optimal: gamma=0.05 (Phase 2)
GRID_SEARCH_SCORING = 'accuracy'
GRID_SEARCH_VERBOSE = 1

# Visualization
FIGURE_DPI = 300
FIGURE_FORMAT = 'png'

# Multi-channel flexible mapping
TARGET_COLUMNS = {
    'X': 'CH5',
    'Y': 'CH6',
    'Z': 'CH7'
}

# Cache configuration
USE_CACHE = True
CACHE_VERSION = "v1.0"

# Bearing fault frequency parameters (empirical coefficients)
BEARING_COEFFICIENTS = {
    'inner': 4.9,
    'outer': 3.1,
    'rolling': 2.0
}

# Envelope spectrum parameters
ENVELOPE_LOWCUT = 2000  # Hz
ENVELOPE_HIGHCUT = 4000  # Hz
ENVELOPE_FILTER_ORDER = 4
