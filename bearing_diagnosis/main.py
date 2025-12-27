"""
Main program for bearing fault diagnosis - Phase 1
Integrates all modules and generates deliverables
"""

import time
import sys
from pathlib import Path
from datetime import datetime

# Import custom modules
from data_loader import load_all_data, find_sample_by_label
from preprocessing import preprocess_all_data
from feature_extraction import extract_features_from_all_samples
from model_training import train_all_combinations, print_classification_report
from visualization import (plot_time_domain_comparison, plot_frequency_comparison,
                            plot_imf_spectrums, generate_feature_table,
                            plot_confusion_matrix, plot_accuracy_comparison)
from config import OUTPUT_DIR, LOG_DIR


def setup_logging():
    """Setup logging to file"""
    log_dir = Path(LOG_DIR)
    log_dir.mkdir(exist_ok=True, parents=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"phase1_log_{timestamp}.txt"

    # Redirect stdout to both console and file
    class Logger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, 'w', encoding='utf-8')

        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()

        def flush(self):
            self.terminal.flush()
            self.log.flush()

    sys.stdout = Logger(log_file)
    print(f"Logging to: {log_file}")
    print("="*80)
    print("BEARING FAULT DIAGNOSIS - PHASE 1")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")

    return log_file


def print_section_header(title: str):
    """Print formatted section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)


def main():
    """Main execution function"""

    # Setup logging
    log_file = setup_logging()

    # Track total time
    total_start_time = time.time()

    try:
        # ========================================
        # Step 1: Load Data
        # ========================================
        print_section_header("Step 1: Loading Data")
        step_start = time.time()

        all_data = load_all_data(verbose=True)

        step_time = time.time() - step_start
        print(f"\nStep 1 completed in {step_time:.2f} seconds")

        # ========================================
        # Step 2: Preprocess Data
        # ========================================
        print_section_header("Step 2: Preprocessing (Wavelet Denoising + EMD Decomposition)")
        print("WARNING: EMD decomposition is computationally intensive.")
        print("This step may take 30-60 minutes for 152 samples with parallel processing.")
        print("Progress will be displayed every 10 samples.\n")

        step_start = time.time()

        preprocessed_data = preprocess_all_data(all_data, n_cores=16, use_cache=True)

        step_time = time.time() - step_start
        print(f"\nStep 2 completed in {step_time:.2f} seconds ({step_time/60:.2f} minutes)")

        # ========================================
        # Step 3: Extract Features
        # ========================================
        print_section_header("Step 3: Feature Extraction")
        step_start = time.time()

        feature_data = extract_features_from_all_samples(preprocessed_data)

        step_time = time.time() - step_start
        print(f"\nStep 3 completed in {step_time:.2f} seconds")

        # ========================================
        # Step 4: Train SVM Models
        # ========================================
        print_section_header("Step 4: Training SVM Models for All Combinations")
        step_start = time.time()

        training_results = train_all_combinations(feature_data, save_models=True)

        step_time = time.time() - step_start
        print(f"\nStep 4 completed in {step_time:.2f} seconds")

        # ========================================
        # Step 5: Generate Visualizations
        # ========================================
        print_section_header("Step 5: Generating Phase 1 Deliverables")
        step_start = time.time()

        # Find specific samples for detailed analysis
        print("\nFinding samples for detailed analysis...")
        normal_sample = None
        rolling_severe_sample = None

        for sample in preprocessed_data:
            if sample['label']['class_id'] == 0 and normal_sample is None:
                normal_sample = sample
                print(f"  Normal sample: {sample['metadata']['file']}")
            if sample['label']['class_id'] == 9 and rolling_severe_sample is None:
                rolling_severe_sample = sample
                print(f"  Rolling severe sample: {sample['metadata']['file']}")
            if normal_sample and rolling_severe_sample:
                break

        # Generate visualizations
        print("\n(1) Generating time-domain waveform comparison...")
        plot_time_domain_comparison(normal_sample, rolling_severe_sample)

        print("(2) Generating frequency spectrum comparison...")
        plot_frequency_comparison(normal_sample, rolling_severe_sample)

        print("(3) Generating IMF component spectrums...")
        plot_imf_spectrums(normal_sample, rolling_severe_sample)

        print("(4) Generating feature comparison table...")
        feature_table = generate_feature_table(normal_sample, rolling_severe_sample)
        print("\nFeature comparison (first 10 rows):")
        print(feature_table.head(10).to_string(index=False))

        print("\n(5) Generating confusion matrix (best combination)...")
        # Find best combination
        best_combo = max(training_results.items(), key=lambda x: x[1]['test_accuracy'])[0]
        plot_confusion_matrix(training_results[best_combo])

        print("(6) Generating accuracy comparison chart...")
        plot_accuracy_comparison(training_results)

        step_time = time.time() - step_start
        print(f"\nStep 5 completed in {step_time:.2f} seconds")

        # ========================================
        # Summary
        # ========================================
        print_section_header("Phase 1 Summary")

        total_time = time.time() - total_start_time
        print(f"\nTotal execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")

        print("\n" + "-"*80)
        print("Model Performance Summary:")
        print("-"*80)
        print(f"{'Combination':<15} {'Train Acc':<15} {'Test Acc':<15} {'Features':<10}")
        print("-"*80)

        for combo in ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']:
            result = training_results[combo]
            n_features = feature_data['features'][combo].shape[1]
            train_acc = result['train_accuracy'] * 100
            test_acc = result['test_accuracy'] * 100
            print(f"{combo:<15} {train_acc:>13.2f}% {test_acc:>13.2f}% {n_features:>9d}")

        print("-"*80)
        print(f"Best combination: {best_combo} (Test accuracy: {training_results[best_combo]['test_accuracy']*100:.2f}%)")
        print("-"*80)

        # Print detailed classification report for best combination
        print(f"\nDetailed Classification Report ({best_combo} combination):")
        print_classification_report(
            training_results[best_combo]['y_test'],
            training_results[best_combo]['y_test_pred']
        )

        # List deliverables
        print("\n" + "="*80)
        print("Phase 1 Deliverables Generated:")
        print("="*80)

        output_path = Path(OUTPUT_DIR)
        deliverables = [
            "time_domain_comparison.png",
            "frequency_comparison.png",
            "imf_spectrums.png",
            "feature_comparison.csv",
            f"confusion_matrix_10class_{best_combo}.png",
            "accuracy_comparison.png"
        ]

        for i, filename in enumerate(deliverables, 1):
            filepath = output_path / filename
            if filepath.exists():
                print(f"  {i}. {filename}")
            else:
                print(f"  {i}. {filename} [WARNING: File not found]")

        print(f"\nAll deliverables saved to: {output_path}")
        print(f"Log file: {log_file}")

        print("\n" + "="*80)
        print("PHASE 1 COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)

    except Exception as e:
        print(f"\n{'='*80}")
        print("ERROR OCCURRED!")
        print("="*80)
        print(f"Error message: {e}")
        print("\nPlease check the log file for details.")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
