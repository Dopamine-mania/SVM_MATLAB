"""
Multi-sheet Excel reporting module for bearing fault diagnosis
Generates comprehensive classification reports with multiple sheets
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict
from config import OUTPUT_DIR, CLASS_NAMES


def generate_multi_sheet_excel_report(training_results: Dict,
                                       output_path: str = None) -> str:
    """
    Generate multi-sheet Excel report with comprehensive classification metrics

    Creates 3 sheets:
    - Summary: All combinations ranked by test accuracy
    - Detailed_Metrics: Per-class precision/recall/F1 for best combination
    - Confusion_Matrix: Raw confusion matrix data for best combination

    Args:
        training_results: Dictionary of training results for all combinations
        output_path: Output file path (default: outputs/phase1/classification_report.xlsx)

    Returns:
        Path to generated Excel file
    """
    if output_path is None:
        output_path = Path(OUTPUT_DIR) / "classification_report.xlsx"
    else:
        output_path = Path(output_path)

    # Ensure output directory exists
    output_path.parent.mkdir(exist_ok=True, parents=True)

    # Create Excel writer
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:

        # ==================== Sheet 1: Summary ====================
        summary_data = []
        for combination in ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']:
            result = training_results[combination]
            summary_data.append({
                'Combination': combination,
                'Train Accuracy': f"{result['train_accuracy'] * 100:.2f}%",
                'Test Accuracy': f"{result['test_accuracy'] * 100:.2f}%",
                'Train Samples': result['n_train'],
                'Test Samples': result['n_test'],
                'Feature Dimensions': result['feature_dim']
            })

        # Sort by test accuracy descending
        summary_df = pd.DataFrame(summary_data)
        summary_df['_sort_key'] = summary_df['Test Accuracy'].str.rstrip('%').astype(float)
        summary_df = summary_df.sort_values('_sort_key', ascending=False).drop('_sort_key', axis=1)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)

        # ==================== Sheet 2: Detailed Metrics ====================
        # Find best combination
        best_combo = max(training_results.items(), key=lambda x: x[1]['test_accuracy'])[0]
        best_result = training_results[best_combo]

        # Get classification report data
        report_dict = best_result.get('classification_report_dict', {})

        if report_dict:
            # Build detailed metrics table
            detailed_data = []
            for class_id in range(10):
                class_name = CLASS_NAMES[class_id]
                metrics = report_dict.get(str(class_id), {})

                detailed_data.append({
                    'Class ID': class_id,
                    'Class Name': class_name,
                    'Precision': f"{metrics.get('precision', 0) * 100:.2f}%",
                    'Recall': f"{metrics.get('recall', 0) * 100:.2f}%",
                    'F1-Score': f"{metrics.get('f1-score', 0) * 100:.2f}%",
                    'Support': int(metrics.get('support', 0))
                })

            detailed_df = pd.DataFrame(detailed_data)

            # Add overall metrics
            overall_metrics = []
            for avg_type in ['macro avg', 'weighted avg']:
                if avg_type in report_dict:
                    metrics = report_dict[avg_type]
                    overall_metrics.append({
                        'Class ID': '',
                        'Class Name': avg_type.title(),
                        'Precision': f"{metrics.get('precision', 0) * 100:.2f}%",
                        'Recall': f"{metrics.get('recall', 0) * 100:.2f}%",
                        'F1-Score': f"{metrics.get('f1-score', 0) * 100:.2f}%",
                        'Support': int(metrics.get('support', 0))
                    })

            if overall_metrics:
                overall_df = pd.DataFrame(overall_metrics)
                detailed_df = pd.concat([detailed_df, overall_df], ignore_index=True)

            detailed_df.to_excel(writer, sheet_name='Detailed_Metrics', index=False)

            # Add header note
            from openpyxl.styles import Font
            workbook = writer.book
            worksheet = writer.sheets['Detailed_Metrics']
            worksheet.insert_rows(0)
            worksheet['A1'] = f'Best Combination: {best_combo}'
            worksheet['A1'].font = Font(bold=True, size=12)

        # ==================== Sheet 3: Confusion Matrix ====================
        cm = best_result['confusion_matrix']

        # Create DataFrame with class names
        cm_df = pd.DataFrame(cm, columns=CLASS_NAMES, index=CLASS_NAMES)
        cm_df.index.name = 'True \\ Predicted'

        cm_df.to_excel(writer, sheet_name='Confusion_Matrix')

        # Add header note
        from openpyxl.styles import Font
        workbook = writer.book
        worksheet = writer.sheets['Confusion_Matrix']
        worksheet.insert_rows(0)
        worksheet['A1'] = f'Best Combination: {best_combo} (Test Accuracy: {best_result["test_accuracy"]*100:.2f}%)'
        worksheet['A1'].font = Font(bold=True, size=12)

    print(f"Saved: {output_path}")
    return str(output_path)


if __name__ == "__main__":
    # Test reporting module
    print("Testing reporting module...")

    from data_loader import load_all_data
    from preprocessing import preprocess_all_data
    from feature_extraction import extract_features_from_all_samples
    from model_training import train_all_combinations

    # Load and process small subset
    print("\nLoading data...")
    all_data = load_all_data(verbose=False)[:15]  # Use 15 samples for quick test

    print("\nPreprocessing...")
    preprocessed_data = preprocess_all_data(all_data, n_cores=2, use_cache=True)

    print("\nExtracting features...")
    feature_data = extract_features_from_all_samples(preprocessed_data)

    print("\nTraining models...")
    training_results = train_all_combinations(feature_data, save_models=False)

    print("\nGenerating multi-sheet Excel report...")
    report_path = generate_multi_sheet_excel_report(training_results)

    print(f"\nReport generated: {report_path}")
    print("\nReporting test completed!")
