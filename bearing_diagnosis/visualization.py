"""
Visualization module for bearing fault diagnosis
Generates plots and tables for Phase 1 deliverables
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from config import OUTPUT_DIR, FIGURE_DPI, FIGURE_FORMAT, CLASS_NAMES
from feature_extraction import extract_features
from fault_frequency import calculate_fault_frequencies_default


# Set plotting style with Chinese font support
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False  # Fix minus sign display
sns.set_style("whitegrid")


def get_english_class_name(sample: Dict) -> str:
    """Get English class name from sample label"""
    class_id = sample['label']['class_id']
    return CLASS_NAMES[class_id]


def plot_time_domain_comparison(normal_sample: Dict,
                                 fault_sample: Dict,
                                 output_dir: str = OUTPUT_DIR):
    """
    Plot time-domain waveform comparison (before and after denoising)

    Args:
        normal_sample: Preprocessed normal sample
        fault_sample: Preprocessed fault sample (rolling element severe)
        output_dir: Output directory for saving figures
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))

    channels = ['X', 'Y', 'Z']
    sample_length = 5000  # Show first 5000 points for clarity

    for i, channel in enumerate(channels):
        # Normal - original vs denoised
        ax = axes[i, 0]
        normal_orig = normal_sample['original'][channel][:sample_length]
        normal_denoised = normal_sample['denoised'][channel][:sample_length]
        time = np.arange(len(normal_orig)) / normal_sample['metadata']['fs']

        ax.plot(time, normal_orig, 'b-', alpha=0.6, label='Original', linewidth=0.8)
        ax.plot(time, normal_denoised, 'r-', alpha=0.8, label='Denoised', linewidth=1.0)
        ax.set_xlabel('Time (s)', fontsize=11)
        ax.set_ylabel('Acceleration (g)', fontsize=11)
        ax.set_title(f'Normal - Channel {channel}', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

        # Fault - original vs denoised
        ax = axes[i, 1]
        fault_orig = fault_sample['original'][channel][:sample_length]
        fault_denoised = fault_sample['denoised'][channel][:sample_length]
        time = np.arange(len(fault_orig)) / fault_sample['metadata']['fs']

        ax.plot(time, fault_orig, 'b-', alpha=0.6, label='Original', linewidth=0.8)
        ax.plot(time, fault_denoised, 'r-', alpha=0.8, label='Denoised', linewidth=1.0)
        ax.set_xlabel('Time (s)', fontsize=11)
        ax.set_ylabel('Acceleration (g)', fontsize=11)
        ax.set_title(f'{get_english_class_name(fault_sample)} - Channel {channel}', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    save_file = output_path / f"time_domain_comparison.{FIGURE_FORMAT}"
    plt.savefig(save_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"Saved: {save_file}")
    plt.close()


def plot_frequency_comparison(normal_sample: Dict,
                               fault_sample: Dict,
                               output_dir: str = OUTPUT_DIR):
    """
    Plot frequency spectrum comparison (before and after denoising)

    Args:
        normal_sample: Preprocessed normal sample
        fault_sample: Preprocessed fault sample
        output_dir: Output directory for saving figures
    """
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))

    channels = ['X', 'Y', 'Z']

    for i, channel in enumerate(channels):
        # Normal - FFT spectrum
        ax = axes[i, 0]
        normal_orig = normal_sample['original'][channel]
        normal_denoised = normal_sample['denoised'][channel]
        fs = normal_sample['metadata']['fs']

        # Compute FFT
        fft_orig = np.fft.rfft(normal_orig)
        fft_denoised = np.fft.rfft(normal_denoised)
        freqs = np.fft.rfftfreq(len(normal_orig), 1/fs)

        ax.plot(freqs, np.abs(fft_orig), 'b-', alpha=0.6, label='Original', linewidth=0.8)
        ax.plot(freqs, np.abs(fft_denoised), 'r-', alpha=0.8, label='Denoised', linewidth=1.0)
        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Magnitude', fontsize=11)
        ax.set_title(f'Normal - Channel {channel}', fontsize=12, fontweight='bold')
        ax.set_xlim([0, fs/2])
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

        # Highlight 11.1Hz region
        ax.axvline(x=11.1, color='green', linestyle='--', alpha=0.5, label='11.1Hz (sync wheel)')

        # Fault - FFT spectrum
        ax = axes[i, 1]
        fault_orig = fault_sample['original'][channel]
        fault_denoised = fault_sample['denoised'][channel]
        fs = fault_sample['metadata']['fs']

        fft_orig = np.fft.rfft(fault_orig)
        fft_denoised = np.fft.rfft(fault_denoised)
        freqs = np.fft.rfftfreq(len(fault_orig), 1/fs)

        ax.plot(freqs, np.abs(fft_orig), 'b-', alpha=0.6, label='Original', linewidth=0.8)
        ax.plot(freqs, np.abs(fft_denoised), 'r-', alpha=0.8, label='Denoised', linewidth=1.0)
        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Magnitude', fontsize=11)
        ax.set_title(f'{get_english_class_name(fault_sample)} - Channel {channel}', fontsize=12, fontweight='bold')
        ax.set_xlim([0, min(500, fs/2)])  # Show up to 500Hz for better visibility
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)

        ax.axvline(x=11.1, color='green', linestyle='--', alpha=0.5)

        # Add fault frequency annotations
        rpm = fault_sample['metadata'].get('rpm', 600)
        fault_freqs = calculate_fault_frequencies_default(rpm)

        # Only annotate on first channel to avoid legend clutter
        if i == 0:
            for fault_type, freq in fault_freqs.items():
                if fault_type != 'shaft' and freq <= min(500, fs/2):
                    label_map = {'inner': 'Inner fault', 'outer': 'Outer fault', 'rolling': 'Rolling fault'}
                    ax.axvline(x=freq, color='red', linestyle='--', alpha=0.7, linewidth=0.8, label=label_map.get(fault_type, fault_type))
        else:
            # Other channels - no labels to keep plot clean
            for fault_type, freq in fault_freqs.items():
                if fault_type != 'shaft' and freq <= min(500, fs/2):
                    ax.axvline(x=freq, color='red', linestyle='--', alpha=0.7, linewidth=0.8)

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir)
    save_file = output_path / f"frequency_comparison.{FIGURE_FORMAT}"
    plt.savefig(save_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"Saved: {save_file}")
    plt.close()


def plot_envelope_spectrum_comparison(normal_sample: Dict,
                                       fault_sample: Dict,
                                       output_dir: str = OUTPUT_DIR):
    """
    Plot envelope spectrum comparison for bearing fault diagnosis

    Uses bandpass filter (2k-4kHz) → Hilbert transform → FFT pipeline
    to highlight bearing fault frequencies

    Args:
        normal_sample: Preprocessed normal sample
        fault_sample: Preprocessed fault sample
        output_dir: Output directory for saving figures
    """
    from preprocessing import compute_envelope_spectrum

    fig, axes = plt.subplots(3, 2, figsize=(16, 12))

    channels = ['X', 'Y', 'Z']

    for i, channel in enumerate(channels):
        # Normal - Envelope spectrum
        ax = axes[i, 0]
        normal_signal = normal_sample['denoised'][channel]
        fs_normal = normal_sample['metadata']['fs']

        # Compute envelope spectrum
        freqs_normal, env_spectrum_normal = compute_envelope_spectrum(normal_signal, fs_normal)

        ax.plot(freqs_normal, env_spectrum_normal, 'b-', alpha=0.8, linewidth=1.0)
        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Envelope Magnitude', fontsize=11)
        ax.set_title(f'Normal - Channel {channel} (Envelope Spectrum)', fontsize=12, fontweight='bold')
        ax.set_xlim([0, min(200, fs_normal/2)])  # Focus on low frequencies where faults appear
        ax.grid(True, alpha=0.3)

        # Fault - Envelope spectrum
        ax = axes[i, 1]
        fault_signal = fault_sample['denoised'][channel]
        fs_fault = fault_sample['metadata']['fs']

        # Compute envelope spectrum
        freqs_fault, env_spectrum_fault = compute_envelope_spectrum(fault_signal, fs_fault)

        ax.plot(freqs_fault, env_spectrum_fault, 'r-', alpha=0.8, linewidth=1.0)
        ax.set_xlabel('Frequency (Hz)', fontsize=11)
        ax.set_ylabel('Envelope Magnitude', fontsize=11)
        ax.set_title(f'{get_english_class_name(fault_sample)} - Channel {channel} (Envelope Spectrum)', fontsize=12, fontweight='bold')
        ax.set_xlim([0, min(200, fs_fault/2)])
        ax.grid(True, alpha=0.3)

        # Add fault frequency annotations
        rpm = fault_sample['metadata'].get('rpm', 600)
        fault_freqs = calculate_fault_frequencies_default(rpm)

        # Only annotate on first channel to avoid legend clutter
        if i == 0:
            for fault_type, freq in fault_freqs.items():
                if fault_type != 'shaft' and freq <= min(200, fs_fault/2):
                    label_map = {'inner': 'Inner fault', 'outer': 'Outer fault', 'rolling': 'Rolling fault'}
                    ax.axvline(x=freq, color='darkred', linestyle='--', alpha=0.7, linewidth=1.2, label=label_map.get(fault_type, fault_type))
            ax.legend(loc='upper right', fontsize=9)
        else:
            # Other channels - no labels to keep plot clean
            for fault_type, freq in fault_freqs.items():
                if fault_type != 'shaft' and freq <= min(200, fs_fault/2):
                    ax.axvline(x=freq, color='darkred', linestyle='--', alpha=0.7, linewidth=1.2)

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir)
    save_file = output_path / f"envelope_spectrum_comparison.{FIGURE_FORMAT}"
    plt.savefig(save_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"Saved: {save_file}")
    plt.close()


def plot_imf_spectrums(normal_sample: Dict,
                        fault_sample: Dict,
                        output_dir: str = OUTPUT_DIR):
    """
    Plot IMF component frequency spectrums (9 subplots: 3 channels × 3 IMFs)

    Args:
        normal_sample: Preprocessed normal sample
        fault_sample: Preprocessed fault sample
        output_dir: Output directory for saving figures
    """
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))

    channels = ['X', 'Y', 'Z']

    for i, channel in enumerate(channels):
        normal_imfs = normal_sample['imfs'][channel]
        fault_imfs = fault_sample['imfs'][channel]
        fs_normal = normal_sample['metadata']['fs']
        fs_fault = fault_sample['metadata']['fs']

        for j in range(3):  # 3 IMFs
            ax = axes[i, j]

            # Normal IMF spectrum
            if j < len(normal_imfs):
                imf = normal_imfs[j]
                fft_imf = np.fft.rfft(imf)
                freqs = np.fft.rfftfreq(len(imf), 1/fs_normal)
                ax.plot(freqs, np.abs(fft_imf), 'b-', alpha=0.7, label='Normal', linewidth=1.0)

            # Fault IMF spectrum
            if j < len(fault_imfs):
                imf = fault_imfs[j]
                fft_imf = np.fft.rfft(imf)
                freqs = np.fft.rfftfreq(len(imf), 1/fs_fault)
                ax.plot(freqs, np.abs(fft_imf), 'r-', alpha=0.7, label=get_english_class_name(fault_sample), linewidth=1.0)

            ax.set_xlabel('Frequency (Hz)', fontsize=10)
            ax.set_ylabel('Magnitude', fontsize=10)
            ax.set_title(f'Channel {channel} - IMF{j+1}', fontsize=11, fontweight='bold')
            ax.set_xlim([0, min(500, max(fs_normal, fs_fault)/2)])
            ax.legend(loc='upper right', fontsize=9)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir)
    save_file = output_path / f"imf_spectrums.{FIGURE_FORMAT}"
    plt.savefig(save_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"Saved: {save_file}")
    plt.close()


def generate_feature_table(normal_sample: Dict,
                            fault_sample: Dict,
                            output_dir: str = OUTPUT_DIR) -> pd.DataFrame:
    """
    Generate feature comparison table

    Args:
        normal_sample: Preprocessed normal sample
        fault_sample: Preprocessed fault sample
        output_dir: Output directory for saving CSV

    Returns:
        Feature comparison DataFrame
    """
    channels = ['X', 'Y', 'Z']
    feature_names = ['Kurtosis', 'RMS', 'Crest Factor', 'Skewness', 'Envelope Energy']

    data = []

    for channel in channels:
        # Normal features
        normal_orig = normal_sample['denoised'][channel]
        normal_imfs = normal_sample['imfs'][channel]

        # Fault features
        fault_orig = fault_sample['denoised'][channel]
        fault_imfs = fault_sample['imfs'][channel]

        # Original signal features
        normal_feat_orig = extract_features(normal_orig)
        fault_feat_orig = extract_features(fault_orig)

        for i, feat_name in enumerate(feature_names):
            data.append({
                'Feature': f'{feat_name} (Original)',
                'Channel': channel,
                'Normal': f"{normal_feat_orig[i]:.4e}",
                'Fault (Rolling-Severe)': f"{fault_feat_orig[i]:.4e}"
            })

        # IMF1 features
        normal_feat_imf1 = extract_features(normal_imfs[0])
        fault_feat_imf1 = extract_features(fault_imfs[0])

        for i, feat_name in enumerate(feature_names):
            data.append({
                'Feature': f'{feat_name} (IMF1)',
                'Channel': channel,
                'Normal': f"{normal_feat_imf1[i]:.4e}",
                'Fault (Rolling-Severe)': f"{fault_feat_imf1[i]:.4e}"
            })

    df = pd.DataFrame(data)

    # Save to CSV
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    save_file = output_path / "feature_comparison.csv"
    df.to_csv(save_file, index=False)
    print(f"Saved: {save_file}")

    return df


def plot_confusion_matrix(training_result: Dict,
                           output_dir: str = OUTPUT_DIR):
    """
    Plot confusion matrix heatmap for 10-class classification

    Args:
        training_result: Training result dictionary for a specific combination
        output_dir: Output directory for saving figure
    """
    cm = training_result['confusion_matrix']
    combination = training_result['combination']
    accuracy = training_result['test_accuracy']

    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Count'})

    ax.set_xlabel('Predicted Label', fontsize=13)
    ax.set_ylabel('True Label', fontsize=13)
    ax.set_title(f'Confusion Matrix - {combination} Combination\nTest Accuracy: {accuracy*100:.2f}%',
                 fontsize=14, fontweight='bold')

    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir)
    save_file = output_path / f"confusion_matrix_10class_{combination}.{FIGURE_FORMAT}"
    plt.savefig(save_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"Saved: {save_file}")
    plt.close()


def plot_accuracy_comparison(training_results: Dict,
                              output_dir: str = OUTPUT_DIR):
    """
    Plot accuracy comparison bar chart for all 7 combinations

    Args:
        training_results: Dictionary of training results for all combinations
        output_dir: Output directory for saving figure
    """
    combinations = ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']
    test_accuracies = [training_results[c]['test_accuracy'] * 100 for c in combinations]

    fig, ax = plt.subplots(figsize=(12, 7))

    bars = ax.bar(combinations, test_accuracies, color='steelblue', alpha=0.8, edgecolor='black')

    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xlabel('Channel Combination', fontsize=13)
    ax.set_ylabel('Classification Accuracy (%)', fontsize=13)
    ax.set_title('Test Accuracy Comparison Across Channel Combinations',
                 fontsize=14, fontweight='bold')
    ax.set_ylim([0, 105])
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure
    output_path = Path(output_dir)
    save_file = output_path / f"accuracy_comparison.{FIGURE_FORMAT}"
    plt.savefig(save_file, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"Saved: {save_file}")
    plt.close()


if __name__ == "__main__":
    # Test visualization module
    print("Testing visualization module...")

    from data_loader import load_all_data, find_sample_by_label
    from preprocessing import preprocess_single_sample

    # Load samples
    all_data = load_all_data(verbose=False)

    # Find specific samples
    normal_data, normal_label, normal_meta = find_sample_by_label(all_data, class_id=0)
    fault_data, fault_label, fault_meta = find_sample_by_label(all_data, class_id=9)

    # Preprocess samples
    print("\nPreprocessing samples...")
    normal_sample = preprocess_single_sample((0, normal_data, normal_label, normal_meta))
    fault_sample = preprocess_single_sample((1, fault_data, fault_label, fault_meta))

    # Test visualization functions
    print("\nGenerating test plots...")
    plot_time_domain_comparison(normal_sample, fault_sample)
    plot_frequency_comparison(normal_sample, fault_sample)
    plot_imf_spectrums(normal_sample, fault_sample)
    generate_feature_table(normal_sample, fault_sample)

    print("\nVisualization tests completed!")
