"""
Full execution version - All 152 samples
Complete pipeline for Phase 1 deliverables with model saving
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
from config import OUTPUT_DIR, LOG_DIR, CLASS_NAMES, USE_CACHE


def main():
    """Full execution main function"""

    print("="*80)
    print("BEARING FAULT DIAGNOSIS - FULL EXECUTION (152 samples)")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")

    total_start_time = time.time()

    try:
        # Step 1: Load all data
        print("Step 1: Loading all data...")
        step_start = time.time()
        all_data = load_all_data(verbose=True)
        print(f"Loaded {len(all_data)} total samples")
        print(f"Step 1 completed in {time.time() - step_start:.2f}s\n")

        # Step 2: Preprocess with signal truncation for speed
        print("="*80)
        print("Step 2: Preprocessing (Wavelet + EMD) - OPTIMIZED")
        print("="*80)
        print("Using signal truncation: First 3 seconds (~18K-36K points)")
        print("This preserves fault characteristics while dramatically speeding up EMD\n")

        step_start = time.time()
        from config import USE_CACHE
        preprocessed_data = preprocess_all_data(all_data, n_cores=16, use_cache=USE_CACHE)
        print(f"\nStep 2 completed in {time.time() - step_start:.2f}s\n")

        # Step 3: Extract features
        print("="*80)
        print("Step 3: Feature Extraction")
        print("="*80)
        step_start = time.time()
        feature_data = extract_features_from_all_samples(preprocessed_data)
        print(f"Step 3 completed in {time.time() - step_start:.2f}s\n")

        # Step 4: Train models with model saving enabled
        print("="*80)
        print("Step 4: Training SVM Models")
        print("="*80)
        step_start = time.time()
        training_results = train_all_combinations(feature_data, save_models=True, generate_report=True)
        print(f"Step 4 completed in {time.time() - step_start:.2f}s\n")

        # Step 5: Generate visualizations
        print("="*80)
        print("Step 5: Generating Phase 1 Deliverables")
        print("="*80)

        # Find representative samples
        normal_sample = None
        rolling_severe_sample = None

        for sample in preprocessed_data:
            if sample['label']['class_id'] == 0 and normal_sample is None:
                normal_sample = sample
            if sample['label']['class_id'] == 9 and rolling_severe_sample is None:
                rolling_severe_sample = sample
            if normal_sample and rolling_severe_sample:
                break

        print("\n(1/8) Time-domain waveform comparison...")
        plot_time_domain_comparison(normal_sample, rolling_severe_sample)

        print("(2/8) Frequency spectrum comparison...")
        plot_frequency_comparison(normal_sample, rolling_severe_sample)

        print("(3/8) Envelope spectrum comparison...")
        plot_envelope_spectrum_comparison(normal_sample, rolling_severe_sample)

        print("(4/8) IMF component spectrums...")
        plot_imf_spectrums(normal_sample, rolling_severe_sample)

        print("(5/8) Feature comparison table...")
        feature_table = generate_feature_table(normal_sample, rolling_severe_sample)

        best_combo = max(training_results.items(), key=lambda x: x[1]['test_accuracy'])[0]

        print("(6/8) Confusion matrix (10-class)...")
        plot_confusion_matrix(training_results[best_combo])

        print("(7/8) Accuracy comparison chart...")
        plot_accuracy_comparison(training_results)

        print("(8/8) Multi-sheet Excel classification report...")
        print("      (Already generated in Step 4)")

        # Step 6: Generate Word technical report
        print("\n" + "="*80)
        print("Step 6: Generating Technical Report (Word)")
        print("="*80)
        step_start = time.time()

        from report_generator import generate_word_report
        # Use first 2 samples for frequency analysis in report
        report_path = generate_word_report(training_results, preprocessed_data[:2])
        print(f"Step 6 completed in {time.time() - step_start:.2f}s\n")

        # Summary
        total_time = time.time() - total_start_time
        print("\n" + "="*80)
        print("FULL EXECUTION SUMMARY")
        print("="*80)
        print(f"Total execution time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
        print(f"\nSamples used: {len(all_data)} (full dataset)")
        print(f"Best combination: {best_combo}")
        print(f"Test accuracy: {training_results[best_combo]['test_accuracy']*100:.2f}%")

        print("\n" + "-"*80)
        print("Accuracy comparison:")
        print("-"*80)
        for combo in ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']:
            acc = training_results[combo]['test_accuracy'] * 100
            print(f"  {combo:>3}: {acc:>6.2f}%")

        # Detailed report for best combination
        print("\n" + "="*80)
        print(f"Detailed Classification Report - Best Combination ({best_combo})")
        print("="*80)
        print_classification_report(
            training_results[best_combo]['y_test'],
            training_results[best_combo]['y_test_pred']
        )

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
            "accuracy_comparison.png",
            "technical_report.docx"
        ]

        for filename in deliverables:
            filepath = output_path / filename
            if filepath.exists():
                print(f"  ✓ {filename}")

        # Check if target accuracy met
        target_accuracy = 0.90
        xyz_accuracy = training_results['XYZ']['test_accuracy']

        print("\n" + "="*80)
        print("ACCURACY TARGET ASSESSMENT")
        print("="*80)
        print(f"Target accuracy: {target_accuracy*100:.2f}%")
        print(f"XYZ combination: {xyz_accuracy*100:.2f}%")

        if xyz_accuracy >= target_accuracy:
            print(f"\n✓ TARGET MET! XYZ achieved {xyz_accuracy*100:.2f}% (>= {target_accuracy*100:.2f}%)")
        else:
            print(f"\n✗ TARGET NOT MET. XYZ achieved {xyz_accuracy*100:.2f}% (< {target_accuracy*100:.2f}%)")
            print("\nRecommendations:")
            print("  - Increase training samples per class")
            print("  - Tune SVM hyperparameters (C, gamma)")
            print("  - Consider feature selection or dimensionality reduction")
            print("  - Analyze confusion matrix for systematic errors")

        print("\n" + "="*80)
        print("FULL EXECUTION COMPLETED!")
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
