"""
Quick validation version - 30 samples (3 per class)
Fast execution for Phase 1 deliverables review
"""

import time
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

# Import custom modules
from data_loader import load_all_data
from preprocessing import preprocess_all_data
from feature_extraction import extract_features_from_all_samples
from model_training import train_all_combinations, print_classification_report
from visualization import (plot_time_domain_comparison, plot_frequency_comparison,
                            plot_envelope_spectrum_comparison, plot_imf_spectrums,
                            generate_feature_table, plot_confusion_matrix,
                            plot_accuracy_comparison)
from config import OUTPUT_DIR, LOG_DIR, CLASS_NAMES


def select_sample_subset(all_data, samples_per_class=3):
    """
    Select a subset of samples (3 per class) for quick validation

    Args:
        all_data: List of all data samples
        samples_per_class: Number of samples to select per class

    Returns:
        Subset of samples
    """
    class_samples = {i: [] for i in range(10)}

    # Group samples by class
    for data in all_data:
        class_id = data[1]['class_id']
        class_samples[class_id].append(data)

    # Select subset
    subset = []
    for class_id in range(10):
        samples = class_samples[class_id][:samples_per_class]
        subset.extend(samples)

    print(f"\nSelected {len(subset)} samples for quick validation:")
    for class_id in range(10):
        count = sum(1 for d in subset if d[1]['class_id'] == class_id)
        print(f"  Class {class_id} ({CLASS_NAMES[class_id]}): {count} samples")

    return subset


def main():
    """Quick validation main function"""

    print("="*80)
    print("BEARING FAULT DIAGNOSIS - QUICK VALIDATION (30 samples)")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")

    total_start_time = time.time()

    try:
        # Step 1: Load all data
        print("Step 1: Loading all data...")
        step_start = time.time()
        all_data = load_all_data(verbose=False)
        print(f"Loaded {len(all_data)} total samples")
        print(f"Step 1 completed in {time.time() - step_start:.2f}s\n")

        # Select subset
        print("="*80)
        print("Selecting 30-sample subset (3 per class)...")
        print("="*80)
        subset = select_sample_subset(all_data, samples_per_class=3)

        # Step 2: Preprocess (with signal truncation for speed)
        print("\n" + "="*80)
        print("Step 2: Preprocessing (Wavelet + EMD) - OPTIMIZED")
        print("="*80)
        print("Using signal truncation: First 3 seconds (~18K-36K points)")
        print("This preserves fault characteristics while dramatically speeding up EMD\n")

        step_start = time.time()
        from config import USE_CACHE
        preprocessed_data = preprocess_all_data(subset, n_cores=8, use_cache=USE_CACHE)
        print(f"\nStep 2 completed in {time.time() - step_start:.2f}s\n")

        # Step 3: Extract features
        print("="*80)
        print("Step 3: Feature Extraction")
        print("="*80)
        step_start = time.time()
        feature_data = extract_features_from_all_samples(preprocessed_data)
        print(f"Step 3 completed in {time.time() - step_start:.2f}s\n")

        # Step 4: Train models
        print("="*80)
        print("Step 4: Training SVM Models")
        print("="*80)
        step_start = time.time()
        training_results = train_all_combinations(feature_data, save_models=False, generate_report=True)
        print(f"Step 4 completed in {time.time() - step_start:.2f}s\n")

        # Step 5: Generate visualizations
        print("="*80)
        print("Step 5: Generating Phase 1 Deliverables")
        print("="*80)

        # Find samples
        normal_sample = None
        rolling_severe_sample = None

        for sample in preprocessed_data:
            if sample['label']['class_id'] == 0 and normal_sample is None:
                normal_sample = sample
            if sample['label']['class_id'] == 9 and rolling_severe_sample is None:
                rolling_severe_sample = sample
            if normal_sample and rolling_severe_sample:
                break

        print("\n(1/7) Time-domain waveform comparison...")
        plot_time_domain_comparison(normal_sample, rolling_severe_sample)

        print("(2/7) Frequency spectrum comparison...")
        plot_frequency_comparison(normal_sample, rolling_severe_sample)

        print("(3/7) Envelope spectrum comparison...")
        plot_envelope_spectrum_comparison(normal_sample, rolling_severe_sample)

        print("(4/7) IMF component spectrums...")
        plot_imf_spectrums(normal_sample, rolling_severe_sample)

        print("(5/7) Feature comparison table...")
        feature_table = generate_feature_table(normal_sample, rolling_severe_sample)

        best_combo = max(training_results.items(), key=lambda x: x[1]['test_accuracy'])[0]

        print("(6/7) Confusion matrix (10-class)...")
        plot_confusion_matrix(training_results[best_combo])

        print("(7/7) Accuracy comparison chart...")
        plot_accuracy_comparison(training_results)

        # Summary
        total_time = time.time() - total_start_time
        print("\n" + "="*80)
        print("QUICK VALIDATION SUMMARY")
        print("="*80)
        print(f"Total execution time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
        print(f"\nSamples used: 30 (3 per class)")
        print(f"Best combination: {best_combo}")
        print(f"Test accuracy: {training_results[best_combo]['test_accuracy']*100:.2f}%")

        print("\n" + "-"*80)
        print("Accuracy comparison:")
        print("-"*80)
        for combo in ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']:
            acc = training_results[combo]['test_accuracy'] * 100
            print(f"  {combo:>3}: {acc:>6.2f}%")

        print("\n" + "="*80)
        print("Deliverables location: " + OUTPUT_DIR)
        print("="*80)

        output_path = Path(OUTPUT_DIR)
        deliverables = [
            "time_domain_comparison.png",
            "frequency_comparison.png",
            "envelope_spectrum_comparison.png",
            "imf_spectrums.png",
            "feature_comparison.csv",
            "classification_report.xlsx",
            f"confusion_matrix_10class_{best_combo}.png",
            "accuracy_comparison.png"
        ]

        for filename in deliverables:
            filepath = output_path / filename
            if filepath.exists():
                print(f"  ✓ {filename}")

        print("\n" + "="*80)
        print("QUICK VALIDATION COMPLETED!")
        print("="*80)

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
