"""
Feature extraction module for bearing fault diagnosis
Extracts features from original signals and IMF components
"""

import numpy as np
from scipy import stats
from scipy.signal import hilbert
from typing import Dict, List
from config import FEATURE_NAMES, CHANNEL_COMBINATIONS


def extract_features(signal: np.ndarray) -> List[float]:
    """
    Extract 5 features from a signal:
    1. Kurtosis (峭度)
    2. RMS (有效值)
    3. Crest Factor (峰值因子)
    4. Skewness (偏度)
    5. Envelope Energy (包络能量)

    Args:
        signal: Input signal

    Returns:
        List of 5 feature values
    """
    # Handle edge case: empty or constant signal
    if len(signal) == 0 or np.std(signal) < 1e-10:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    # Feature 1: Kurtosis (Fisher's definition: excess kurtosis, normal distribution = 0)
    kurtosis = stats.kurtosis(signal, fisher=True)

    # Feature 2: RMS (Root Mean Square)
    rms = np.sqrt(np.mean(signal**2))

    # Feature 3: Crest Factor (Peak-to-RMS ratio)
    crest_factor = np.max(np.abs(signal)) / (rms + 1e-10)

    # Feature 4: Skewness
    skewness = stats.skew(signal)

    # Feature 5: Envelope Energy (using Hilbert transform)
    try:
        envelope = np.abs(hilbert(signal))
        envelope_energy = np.sum(envelope**2)
    except:
        envelope_energy = 0.0

    return [kurtosis, rms, crest_factor, skewness, envelope_energy]


def extract_channel_features(denoised_signal: np.ndarray, imfs: List[np.ndarray]) -> List[float]:
    """
    Extract features from denoised signal and its IMF components

    Args:
        denoised_signal: Denoised signal array
        imfs: List of IMF components (3 IMFs)

    Returns:
        Feature vector (20 dimensions: 4 signals × 5 features)
    """
    feature_vector = []

    # Extract features from denoised original signal
    feature_vector.extend(extract_features(denoised_signal))

    # Extract features from each IMF
    for imf in imfs:
        feature_vector.extend(extract_features(imf))

    return feature_vector


def build_feature_vector(preprocessed_sample: Dict) -> Dict[str, List[float]]:
    """
    Build feature vectors for all 7 channel combinations

    Args:
        preprocessed_sample: Preprocessed sample from preprocessing module

    Returns:
        Dictionary mapping combination names to feature vectors
        - 'X': 20 features
        - 'Y': 20 features
        - 'Z': 20 features
        - 'XY': 40 features
        - 'XZ': 40 features
        - 'YZ': 40 features
        - 'XYZ': 60 features
    """
    features = {}

    # Extract features for individual channels
    for channel in ['X', 'Y', 'Z']:
        denoised_signal = preprocessed_sample['denoised'][channel]
        imfs = preprocessed_sample['imfs'][channel]
        features[channel] = extract_channel_features(denoised_signal, imfs)

    # Combine features for multi-channel combinations
    features['XY'] = features['X'] + features['Y']
    features['XZ'] = features['X'] + features['Z']
    features['YZ'] = features['Y'] + features['Z']
    features['XYZ'] = features['X'] + features['Y'] + features['Z']

    return features


def extract_features_from_all_samples(preprocessed_data: List[Dict]) -> Dict:
    """
    Extract features from all preprocessed samples

    Args:
        preprocessed_data: List of preprocessed sample dictionaries

    Returns:
        Dictionary containing feature matrices and labels
        {
            'features': {
                'X': np.array (n_samples, 20),
                'Y': np.array (n_samples, 20),
                ...
            },
            'labels': np.array (n_samples,),
            'class_names': list of class names,
            'metadata': list of metadata dicts
        }
    """
    print(f"\nExtracting features from {len(preprocessed_data)} samples...")

    # Initialize storage
    all_features = {combo: [] for combo in CHANNEL_COMBINATIONS}
    all_labels = []
    all_class_names = []
    all_metadata = []

    # Process each sample
    for i, sample in enumerate(preprocessed_data):
        # Extract features
        feature_dict = build_feature_vector(sample)

        # Store features for each combination
        for combo in CHANNEL_COMBINATIONS:
            all_features[combo].append(feature_dict[combo])

        # Store label and metadata
        all_labels.append(sample['label']['class_id'])
        all_class_names.append(sample['label']['class_name'])
        all_metadata.append(sample['metadata'])

        if (i + 1) % 20 == 0:
            print(f"  Extracted features from {i + 1} samples")

    # Convert to numpy arrays
    feature_matrices = {}
    for combo in CHANNEL_COMBINATIONS:
        feature_matrices[combo] = np.array(all_features[combo])
        print(f"  {combo}: {feature_matrices[combo].shape}")

    labels = np.array(all_labels)

    print(f"\nFeature extraction completed!")
    print(f"Total samples: {len(labels)}")
    print(f"Feature dimensions:")
    for combo in ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']:
        print(f"  {combo}: {feature_matrices[combo].shape[1]} features")

    return {
        'features': feature_matrices,
        'labels': labels,
        'class_names': all_class_names,
        'metadata': all_metadata
    }


def get_feature_names() -> List[str]:
    """
    Get human-readable feature names

    Returns:
        List of feature names (20 per channel)
    """
    feature_names = []
    signal_types = ['Original', 'IMF1', 'IMF2', 'IMF3']

    for signal_type in signal_types:
        for feat_name in FEATURE_NAMES:
            feature_names.append(f"{signal_type}_{feat_name}")

    return feature_names


if __name__ == "__main__":
    # Test feature extraction
    print("Testing feature extraction module...")

    from data_loader import load_all_data
    from preprocessing import preprocess_all_data

    # Load a small subset for testing
    print("\nLoading test data...")
    all_data = load_all_data(verbose=False)
    test_subset = all_data[:3]

    # Preprocess
    print("\nPreprocessing...")
    preprocessed = preprocess_all_data(test_subset, n_cores=1, use_cache=False)

    # Test single sample feature extraction
    print("\nTesting single sample feature extraction...")
    sample = preprocessed[0]
    features = build_feature_vector(sample)

    print(f"Sample class: {sample['label']['class_name']}")
    print(f"Feature vector dimensions:")
    for combo, feat_vec in features.items():
        print(f"  {combo}: {len(feat_vec)} features")

    # Test feature extraction from all samples
    print("\nTesting batch feature extraction...")
    feature_data = extract_features_from_all_samples(preprocessed)

    print(f"\nFeature data keys: {feature_data.keys()}")
    print(f"Number of labels: {len(feature_data['labels'])}")

    # Display feature statistics
    print("\nFeature statistics (X channel):")
    X_features = feature_data['features']['X']
    print(f"  Shape: {X_features.shape}")
    print(f"  Mean: {np.mean(X_features, axis=0)[:5]}  (first 5 features)")
    print(f"  Std:  {np.std(X_features, axis=0)[:5]}  (first 5 features)")
