"""
Generate final Phase 2 reports: Excel and Word technical report
Uses the trained models from main.py execution
"""

import sys
from pathlib import Path
import pickle

# Import custom modules
from reporting import generate_multi_sheet_excel_report
from config import MODEL_DIR, OUTPUT_DIR

def main():
    """Generate Excel and Word reports from trained models"""

    print("\n" + "="*80)
    print("GENERATING FINAL PHASE 2 REPORTS")
    print("="*80)

    # Load training results from saved models
    model_dir = Path(MODEL_DIR)
    results_file = model_dir / "training_results.pkl"

    if not results_file.exists():
        print(f"ERROR: Training results not found at {results_file}")
        print("Please run main.py first to generate training results")
        return 1

    print(f"\nLoading training results from: {results_file}")
    with open(results_file, 'rb') as f:
        training_results = pickle.load(f)

    print(f"Loaded results for {len(training_results)} channel combinations")

    # Generate Excel report
    print("\n" + "-"*80)
    print("Generating Excel Classification Report (3 sheets)...")
    print("-"*80)

    excel_path = generate_multi_sheet_excel_report(training_results)
    print(f"\n✓ Excel report saved: {excel_path}")

    # Generate Word technical report
    print("\n" + "-"*80)
    print("Generating Word Technical Report...")
    print("-"*80)

    # Check if Word report generation module exists
    try:
        from technical_report import generate_technical_report
        word_path = generate_technical_report(training_results)
        print(f"\n✓ Word report saved: {word_path}")
    except ImportError:
        print("\n⚠ Word report generation module not found")
        print("  technical_report.py module is required for Word report generation")

    print("\n" + "="*80)
    print("REPORT GENERATION COMPLETED")
    print("="*80)
    print(f"\nAll reports saved to: {OUTPUT_DIR}/")

    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
