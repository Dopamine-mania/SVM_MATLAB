"""
Preprocessing module for bearing fault diagnosis
Includes wavelet denoising and EMD decomposition
"""

import numpy as np
import pywt
from PyEMD import EMD
from multiprocessing import Pool, cpu_count
from typing import Dict, List, Tuple
import time
import hashlib
import pickle
from pathlib import Path
from scipy.signal import butter, filtfilt, hilbert
from config import WAVELET_TYPE, WAVELET_LEVEL, WAVELET_THRESHOLD_MODE, N_IMFS, N_CORES, CACHE_DIR, CACHE_VERSION, ENVELOPE_LOWCUT, ENVELOPE_HIGHCUT, ENVELOPE_FILTER_ORDER


def compute_envelope_spectrum(
    signal: np.ndarray,
    fs: float,
    lowcut: float = None,
    highcut: float = None,
    filter_order: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute envelope spectrum for bearing fault diagnosis

    Pipeline:
    1. Bandpass filter (default: 2000-4000 Hz) to isolate bearing frequencies
    2. Hilbert transform to extract envelope signal
    3. FFT of envelope to get envelope spectrum

    Args:
        signal: Input signal (acceleration)
        fs: Sampling frequency in Hz
        lowcut: Lower cutoff frequency (Hz), defaults to ENVELOPE_LOWCUT from config
        highcut: Upper cutoff frequency (Hz), defaults to ENVELOPE_HIGHCUT from config
        filter_order: Butterworth filter order, defaults to ENVELOPE_FILTER_ORDER from config

    Returns:
        Tuple of (frequencies, magnitude_spectrum):
        - frequencies: Frequency array in Hz
        - magnitude_spectrum: Magnitude of envelope spectrum

    Example:
        >>> freqs, spectrum = compute_envelope_spectrum(signal, fs=12000)
        >>> peak_idx = np.argmax(spectrum[10:100]) + 10
        >>> print(f"Peak at {freqs[peak_idx]:.2f} Hz")
    """
    # Use config defaults if not specified
    if lowcut is None:
        lowcut = ENVELOPE_LOWCUT
    if highcut is None:
        highcut = ENVELOPE_HIGHCUT
    if filter_order is None:
        filter_order = ENVELOPE_FILTER_ORDER

    # Validate and clamp filter cutoffs to valid range
    nyq = fs / 2.0
    low_norm = lowcut / nyq
    high_norm = highcut / nyq

    # Clamp to valid range (0.01 to 0.99 of Nyquist frequency)
    low_norm = max(0.01, min(low_norm, 0.99))
    high_norm = max(low_norm + 0.01, min(high_norm, 0.99))

    # Design Butterworth bandpass filter
    try:
        b, a = butter(filter_order, [low_norm, high_norm], btype='band')
        filtered_signal = filtfilt(b, a, signal)
    except Exception as e:
        print(f"Warning: Filter design failed ({e}), using unfiltered signal")
        filtered_signal = signal

    # Apply Hilbert transform to get analytic signal
    analytic_signal = hilbert(filtered_signal)

    # Extract envelope (magnitude of analytic signal)
    envelope = np.abs(analytic_signal)

    # Compute FFT of envelope
    fft_envelope = np.fft.rfft(envelope)
    freqs = np.fft.rfftfreq(len(envelope), 1/fs)
    magnitude_spectrum = np.abs(fft_envelope)

    return freqs, magnitude_spectrum


def get_cache_key(sample_id: int, metadata: Dict, max_duration: float = 3.0) -> str:
    """
    Generate MD5 cache key based on sample ID and preprocessing parameters

    Args:
        sample_id: Sample index
        metadata: Sample metadata dictionary
        max_duration: Signal truncation duration

    Returns:
        MD5 hash string as cache key
    """
    # Include all parameters that affect preprocessing
    params = f"{sample_id}_{WAVELET_TYPE}_{WAVELET_LEVEL}_{WAVELET_THRESHOLD_MODE}_{N_IMFS}_{max_duration}_{CACHE_VERSION}"
    return hashlib.md5(params.encode()).hexdigest()


def load_from_cache(cache_key: str) -> Dict:
    """
    Load preprocessed sample from cache

    Args:
        cache_key: MD5 hash key

    Returns:
        Preprocessed sample dictionary, or None if not found
    """
    cache_path = Path(CACHE_DIR)
    cache_file = cache_path / f"{cache_key}.pkl"

    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Warning: Failed to load cache file {cache_file}: {e}")
            return None
    return None


def save_to_cache(cache_key: str, preprocessed_sample: Dict) -> None:
    """
    Save preprocessed sample to cache

    Args:
        cache_key: MD5 hash key
        preprocessed_sample: Preprocessed sample dictionary
    """
    cache_path = Path(CACHE_DIR)
    cache_path.mkdir(exist_ok=True, parents=True)
    cache_file = cache_path / f"{cache_key}.pkl"

    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(preprocessed_sample, f)
    except Exception as e:
        print(f"Warning: Failed to save cache file {cache_file}: {e}")


def wavelet_denoise(signal: np.ndarray,
                     wavelet: str = WAVELET_TYPE,
                     level: int = WAVELET_LEVEL,
                     mode: str = WAVELET_THRESHOLD_MODE) -> np.ndarray:
    """
    Apply wavelet denoising to remove 11.1Hz synchronous wheel interference

    Uses soft thresholding with universal threshold

    Args:
        signal: Input signal
        wavelet: Wavelet type (default: db4)
        level: Decomposition level (default: 5)
        mode: Threshold mode ('soft' or 'hard')

    Returns:
        Denoised signal
    """
    # Wavelet decomposition
    coeffs = pywt.wavedec(signal, wavelet, level=level)

    # Calculate universal threshold
    # sigma = median(|coeffs|) / 0.6745 (robust estimator of noise std)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(signal)))

    # Apply soft thresholding to detail coefficients
    coeffs_thresh = [coeffs[0]]  # Keep approximation coefficients unchanged
    for i in range(1, len(coeffs)):
        coeffs_thresh.append(pywt.threshold(coeffs[i], threshold, mode=mode))

    # Wavelet reconstruction
    denoised_signal = pywt.waverec(coeffs_thresh, wavelet)

    # Handle length mismatch due to padding
    if len(denoised_signal) > len(signal):
        denoised_signal = denoised_signal[:len(signal)]
    elif len(denoised_signal) < len(signal):
        denoised_signal = np.pad(denoised_signal,
                                  (0, len(signal) - len(denoised_signal)),
                                  mode='edge')

    return denoised_signal


def emd_decompose(signal: np.ndarray, n_imfs: int = N_IMFS) -> List[np.ndarray]:
    """
    Perform Empirical Mode Decomposition (EMD) and extract IMF components

    Args:
        signal: Input signal
        n_imfs: Number of IMFs to extract (default: 3)

    Returns:
        List of IMF components (first n_imfs)
    """
    try:
        emd = EMD()
        IMFs = emd(signal)

        # Return first n_imfs components
        if len(IMFs) >= n_imfs:
            return [IMFs[i] for i in range(n_imfs)]
        else:
            # If fewer IMFs available, pad with zeros
            result = [IMFs[i] for i in range(len(IMFs))]
            while len(result) < n_imfs:
                result.append(np.zeros_like(signal))
            return result
    except Exception as e:
        print(f"EMD decomposition failed: {e}")
        # Return zero arrays if EMD fails
        return [np.zeros_like(signal) for _ in range(n_imfs)]


def truncate_signal(signal: np.ndarray, fs: int, duration: float = 3.0) -> np.ndarray:
    """
    Truncate signal to specified duration for faster processing

    Args:
        signal: Input signal
        fs: Sampling frequency (Hz)
        duration: Duration in seconds (default: 3.0)

    Returns:
        Truncated signal
    """
    max_length = int(fs * duration)
    if len(signal) > max_length:
        return signal[:max_length]
    return signal


def preprocess_single_sample(args: Tuple, truncate: bool = True, max_duration: float = 3.0, use_cache: bool = True) -> Dict:
    """
    Preprocess a single sample (wavelet denoising + EMD decomposition)

    This function is designed to be used with multiprocessing

    Args:
        args: Tuple of (sample_index, data_dict, label_dict, metadata_dict)
        truncate: Whether to truncate signals for faster processing
        max_duration: Maximum signal duration in seconds (if truncate=True)
        use_cache: Whether to use caching for preprocessed results

    Returns:
        Dictionary containing preprocessed data
    """
    idx, data_dict, label_dict, metadata_dict = args

    # Check cache first
    if use_cache:
        cache_key = get_cache_key(idx, metadata_dict, max_duration)
        cached_result = load_from_cache(cache_key)
        if cached_result is not None:
            return cached_result

    result = {
        'index': idx,
        'label': label_dict,
        'metadata': metadata_dict,
        'original': {},
        'denoised': {},
        'imfs': {}
    }

    # Process each channel
    for channel in ['X', 'Y', 'Z']:
        original_signal = data_dict[channel]

        # Optional: Truncate signal for speed
        if truncate:
            fs = metadata_dict['fs']
            original_signal = truncate_signal(original_signal, fs, max_duration)

        # Step 1: Wavelet denoising
        denoised_signal = wavelet_denoise(original_signal)

        # Step 2: EMD decomposition (on denoised signal)
        imfs = emd_decompose(denoised_signal, n_imfs=N_IMFS)

        # Store results
        result['original'][channel] = original_signal
        result['denoised'][channel] = denoised_signal
        result['imfs'][channel] = imfs

    # Save to cache
    if use_cache:
        save_to_cache(cache_key, result)

    if (idx + 1) % 10 == 0:
        print(f"  Processed sample {idx + 1}")

    return result


def preprocess_all_data(all_data: List[Tuple],
                        n_cores: int = None,
                        use_cache: bool = True,
                        truncate: bool = True,
                        max_duration: float = 3.0) -> List[Dict]:
    """
    Preprocess all data samples with parallel processing

    Args:
        all_data: List of (data_dict, label_dict, metadata_dict) from data_loader
        n_cores: Number of cores for parallel processing (default: from config)
        use_cache: Whether to use cached results if available
        truncate: Whether to truncate signals to max_duration (default: True)
        max_duration: Maximum signal duration in seconds (default: 3.0)

    Returns:
        List of preprocessed sample dictionaries
    """
    if n_cores is None:
        n_cores = min(N_CORES, cpu_count())

    print(f"\nPreprocessing {len(all_data)} samples...")
    print(f"Using {n_cores} CPU cores for parallel processing")
    print(f"Steps: Wavelet denoising (db4, level={WAVELET_LEVEL}) + EMD decomposition ({N_IMFS} IMFs)")
    if truncate:
        print(f"Signal truncation: ENABLED (max {max_duration}s per sample)")
    else:
        print(f"Signal truncation: DISABLED (full signals)")

    if use_cache:
        print(f"Cache: ENABLED (directory: {CACHE_DIR})")
    else:
        print(f"Cache: DISABLED")

    # Prepare arguments for multiprocessing
    args_list = [(idx, data_dict, label_dict, metadata_dict)
                 for idx, (data_dict, label_dict, metadata_dict) in enumerate(all_data)]

    # Parallel processing
    start_time = time.time()

    if n_cores > 1:
        from functools import partial
        worker_func = partial(preprocess_single_sample, truncate=truncate, max_duration=max_duration, use_cache=use_cache)
        with Pool(n_cores) as pool:
            preprocessed_data = pool.map(worker_func, args_list)
    else:
        # Single-threaded for debugging
        preprocessed_data = [preprocess_single_sample(args, truncate=truncate, max_duration=max_duration, use_cache=use_cache) for args in args_list]

    elapsed_time = time.time() - start_time
    print(f"\nPreprocessing completed in {elapsed_time:.2f} seconds")
    print(f"Average time per sample: {elapsed_time / len(all_data):.2f} seconds")

    return preprocessed_data


def get_denoising_comparison(preprocessed_sample: Dict, channel: str = 'X') -> Tuple[np.ndarray, np.ndarray]:
    """
    Get original and denoised signals for comparison

    Args:
        preprocessed_sample: Preprocessed sample dictionary
        channel: Channel to retrieve ('X', 'Y', or 'Z')

    Returns:
        Tuple of (original_signal, denoised_signal)
    """
    original = preprocessed_sample['original'][channel]
    denoised = preprocessed_sample['denoised'][channel]
    return original, denoised


def get_imf_components(preprocessed_sample: Dict, channel: str = 'X') -> List[np.ndarray]:
    """
    Get IMF components for a specific channel

    Args:
        preprocessed_sample: Preprocessed sample dictionary
        channel: Channel to retrieve ('X', 'Y', or 'Z')

    Returns:
        List of IMF arrays
    """
    return preprocessed_sample['imfs'][channel]


if __name__ == "__main__":
    # Test preprocessing module
    print("Testing preprocessing module...")

    from data_loader import load_all_data, find_sample_by_label

    # Load a small subset for testing
    print("\nLoading data...")
    all_data = load_all_data(verbose=False)

    # Test on first sample
    print("\nTesting single sample preprocessing...")
    data_dict, label_dict, metadata_dict = all_data[0]

    # Test wavelet denoising
    original_signal = data_dict['X']
    denoised_signal = wavelet_denoise(original_signal)
    print(f"Original signal shape: {original_signal.shape}")
    print(f"Denoised signal shape: {denoised_signal.shape}")
    print(f"Original RMS: {np.sqrt(np.mean(original_signal**2)):.6f}")
    print(f"Denoised RMS: {np.sqrt(np.mean(denoised_signal**2)):.6f}")

    # Test EMD decomposition
    print("\nTesting EMD decomposition...")
    # Use a shorter signal for faster testing
    test_signal = original_signal[:50000]
    imfs = emd_decompose(test_signal, n_imfs=3)
    print(f"Number of IMFs: {len(imfs)}")
    for i, imf in enumerate(imfs):
        print(f"  IMF{i+1} shape: {imf.shape}, RMS: {np.sqrt(np.mean(imf**2)):.6f}")

    # Test parallel preprocessing on a subset
    print("\nTesting parallel preprocessing on 5 samples...")
    test_subset = all_data[:5]
    preprocessed = preprocess_all_data(test_subset, n_cores=2, use_cache=False)
    print(f"Preprocessed {len(preprocessed)} samples")

    # Verify results
    sample = preprocessed[0]
    print(f"\nSample structure:")
    print(f"  Label: {sample['label']['class_name']}")
    print(f"  Channels: {list(sample['original'].keys())}")
    print(f"  IMFs per channel: {len(sample['imfs']['X'])}")
