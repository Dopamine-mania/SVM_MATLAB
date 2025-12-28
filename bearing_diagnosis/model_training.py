"""
Model training module for bearing fault diagnosis
Trains SVM classifiers for all channel combinations
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from typing import Dict, Tuple
import pickle
from pathlib import Path
from config import (TRAIN_TEST_SPLIT, RANDOM_SEED, SVM_KERNEL, SVM_C, SVM_GAMMA, CLASS_NAMES, MODEL_DIR,
                    USE_FEATURE_SELECTION, RF_SELECTED_INDICES, FEATURE_SELECTION_K)


def train_svm_with_gridsearch(features: np.ndarray,
                               labels: np.ndarray,
                               combination: str,
                               test_size: float = TRAIN_TEST_SPLIT,
                               random_state: int = RANDOM_SEED,
                               feature_selection_k: int = None,
                               rf_indices: list = None) -> Dict:
    """
    Train SVM classifier with 5-fold CV and hyperparameter grid search

    This function implements grid search over C and gamma parameters with
    stratified 5-fold cross-validation, then trains a final model on 70% of
    data and evaluates on 30% test set.

    Args:
        features: Feature matrix (n_samples, n_features)
        labels: Label vector (n_samples,)
        combination: Channel combination name (e.g., 'X', 'XY', 'XYZ')
        test_size: Proportion of test set for final evaluation
        random_state: Random seed for reproducibility
        feature_selection_k: Number of best features to select (None = use all)

    Returns:
        Dictionary containing model, scaler, and evaluation results
        (same structure as train_svm_for_combination for compatibility)
    """
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.feature_selection import SelectKBest, f_classif
    from config import (CV_FOLDS, GRID_SEARCH_C, GRID_SEARCH_GAMMA,
                        GRID_SEARCH_SCORING, GRID_SEARCH_VERBOSE)

    print(f"\nTraining SVM with GridSearchCV for {combination} combination...")
    print(f"  Feature dimensions: {features.shape}")

    # Feature selection if specified
    feature_selector = None
    if rf_indices is not None:
        # Phase 2 optimization: Use pre-selected RF feature indices
        print(f"  RF feature selection (Phase 2): {features.shape[1]} → {len(rf_indices)} features")
        features = features[:, rf_indices]
        print(f"  Selected features: {features.shape[1]}")
    elif feature_selection_k is not None and feature_selection_k < features.shape[1]:
        # Phase 1: Use SelectKBest
        print(f"  Feature selection: {features.shape[1]} → {feature_selection_k} features")
        feature_selector = SelectKBest(f_classif, k=feature_selection_k)
        features = feature_selector.fit_transform(features, labels)
        print(f"  Selected features: {features.shape[1]}")

    print(f"  Grid search: C={GRID_SEARCH_C}")
    print(f"  Grid search: gamma={GRID_SEARCH_GAMMA}")
    print(f"  Cross-validation: {CV_FOLDS}-fold stratified")

    # Define parameter grid
    param_grid = {
        'C': GRID_SEARCH_C,
        'gamma': GRID_SEARCH_GAMMA
    }

    # Standardize features first (important for SVM)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # Create stratified k-fold
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)

    # GridSearchCV with 5-fold CV and class balancing
    print(f"  Running grid search (this may take several minutes)...")
    grid_search = GridSearchCV(
        SVC(kernel='rbf', random_state=random_state, class_weight='balanced'),
        param_grid,
        cv=cv,
        scoring=GRID_SEARCH_SCORING,
        n_jobs=-1,  # Use all CPU cores
        verbose=GRID_SEARCH_VERBOSE
    )

    # Fit grid search on all data to find best hyperparameters
    grid_search.fit(X_scaled, labels)

    # Get best model and parameters
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    print(f"  Best parameters: C={best_params['C']}, gamma={best_params['gamma']}")
    print(f"  Best CV score: {best_score * 100:.2f}%")

    # For final evaluation: use 70-30 split with best params
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    print(f"  Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Train final model on train set with best hyperparameters and class balancing
    final_model = SVC(kernel='rbf', **best_params, random_state=random_state, class_weight='balanced')
    final_model.fit(X_train, y_train)

    # Evaluate on train set
    y_train_pred = final_model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_train_pred)

    # Evaluate on test set
    y_test_pred = final_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred)

    # Generate classification report
    report_dict = classification_report(y_test, y_test_pred, output_dict=True, zero_division=0)

    print(f"  Train accuracy: {train_accuracy * 100:.2f}%")
    print(f"  Test accuracy:  {test_accuracy * 100:.2f}%")

    # CRITICAL: Return same structure for compatibility with reporting/visualization
    return {
        'combination': combination,
        'model': final_model,
        'scaler': scaler,
        'feature_selector': feature_selector,  # NEW: For feature selection pipeline
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'confusion_matrix': cm,
        'classification_report_dict': report_dict,
        'y_test': y_test,
        'y_test_pred': y_test_pred,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'n_train': len(X_train),
        'n_test': len(X_test),
        'feature_dim': X_train.shape[1] if len(X_train.shape) > 1 else 1,
        'feature_importance': None,
        # NEW: CV and grid search info
        'best_params': best_params,
        'cv_best_score': best_score,
        'cv_results': grid_search.cv_results_
    }


def train_svm_for_combination(features: np.ndarray,
                               labels: np.ndarray,
                               combination: str,
                               test_size: float = TRAIN_TEST_SPLIT,
                               random_state: int = RANDOM_SEED,
                               kernel: str = SVM_KERNEL,
                               C: float = SVM_C,
                               gamma: str = SVM_GAMMA) -> Dict:
    """
    Train SVM classifier for a specific channel combination

    Args:
        features: Feature matrix (n_samples, n_features)
        labels: Label vector (n_samples,)
        combination: Channel combination name (e.g., 'X', 'XY', 'XYZ')
        test_size: Proportion of test set
        random_state: Random seed for reproducibility
        kernel: SVM kernel type ('linear' or 'rbf')
        C: SVM regularization parameter
        gamma: Kernel coefficient ('scale' or 'auto')

    Returns:
        Dictionary containing model, scaler, and evaluation results
    """
    print(f"\nTraining SVM for {combination} combination...")
    print(f"  Feature dimensions: {features.shape}")
    print(f"  Kernel: {kernel}, C: {C}, Gamma: {gamma}")

    # Adjust test_size for small datasets
    n_samples = len(features)
    n_classes = len(np.unique(labels))
    min_test_samples = n_classes  # Need at least 1 sample per class in test set

    adjusted_test_size = test_size
    if n_samples * test_size < min_test_samples:
        # Adjust to ensure at least n_classes samples in test set
        adjusted_test_size = min_test_samples / n_samples
        print(f"  Adjusting test_size from {test_size:.2f} to {adjusted_test_size:.2f} for small dataset")

    # Split data (stratified to maintain class distribution)
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels,
        test_size=adjusted_test_size,
        random_state=random_state,
        stratify=labels
    )

    print(f"  Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train SVM
    print(f"  Training SVM...")
    svm = SVC(kernel=kernel, C=C, gamma=gamma, random_state=random_state)
    svm.fit(X_train_scaled, y_train)

    # Evaluate on train set
    y_train_pred = svm.predict(X_train_scaled)
    train_accuracy = accuracy_score(y_train, y_train_pred)

    # Evaluate on test set
    y_test_pred = svm.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    cm = confusion_matrix(y_test, y_test_pred)

    # Generate classification report
    from sklearn.metrics import classification_report
    report_dict = classification_report(y_test, y_test_pred, output_dict=True, zero_division=0)

    print(f"  Train accuracy: {train_accuracy * 100:.2f}%")
    print(f"  Test accuracy:  {test_accuracy * 100:.2f}%")

    return {
        'combination': combination,
        'model': svm,
        'scaler': scaler,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'confusion_matrix': cm,
        'classification_report_dict': report_dict,
        'y_test': y_test,
        'y_test_pred': y_test_pred,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'n_train': len(X_train),
        'n_test': len(X_test),
        'feature_dim': X_train.shape[1] if len(X_train.shape) > 1 else 1,
        'feature_importance': None  # Can be added for linear kernel
    }


def train_all_combinations(feature_data: Dict, save_models: bool = True, generate_report: bool = False) -> Dict:
    """
    Train SVM classifiers for all 7 channel combinations

    Args:
        feature_data: Feature data from feature_extraction module
        save_models: Whether to save trained models to disk
        generate_report: Whether to generate multi-sheet Excel report

    Returns:
        Dictionary mapping combination names to training results
    """
    print("\n" + "="*70)
    print("Training SVM classifiers for all channel combinations")
    print("="*70)

    features = feature_data['features']
    labels = feature_data['labels']

    results = {}

    # Train for each combination using GridSearchCV
    # Phase 2 optimization: Apply RF feature selection for XYZ (60 → 30 features)
    for combination in ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']:
        # Feature selection: Use RF-selected indices for XYZ if enabled
        rf_indices = None
        feature_k = None

        if combination == 'XYZ' and USE_FEATURE_SELECTION:
            rf_indices = RF_SELECTED_INDICES  # Phase 2: RF K=30
        elif combination == 'XYZ':
            feature_k = 50  # Phase 1 fallback: SelectKBest K=50

        result = train_svm_with_gridsearch(
            features[combination],
            labels,
            combination,
            feature_selection_k=feature_k,
            rf_indices=rf_indices
        )
        results[combination] = result

    # Print summary
    print("\n" + "="*70)
    print("Training Summary")
    print("="*70)
    print(f"{'Combination':<12} {'Train Acc':<12} {'Test Acc':<12}")
    print("-"*70)

    for combo in ['X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ']:
        train_acc = results[combo]['train_accuracy'] * 100
        test_acc = results[combo]['test_accuracy'] * 100
        print(f"{combo:<12} {train_acc:>11.2f}% {test_acc:>11.2f}%")

    # Find best combination
    best_combo = max(results.items(), key=lambda x: x[1]['test_accuracy'])
    print("\n" + "="*70)
    print(f"Best combination: {best_combo[0]} (Test accuracy: {best_combo[1]['test_accuracy']*100:.2f}%)")
    print("="*70)

    # Save models if requested
    if save_models:
        save_path = Path(MODEL_DIR)
        save_path.mkdir(exist_ok=True, parents=True)

        for combo, result in results.items():
            model_file = save_path / f"svm_{combo}.pkl"
            scaler_file = save_path / f"scaler_{combo}.pkl"

            with open(model_file, 'wb') as f:
                pickle.dump(result['model'], f)
            with open(scaler_file, 'wb') as f:
                pickle.dump(result['scaler'], f)

        print(f"\nModels saved to: {save_path}")

    # Generate Excel report if requested
    if generate_report:
        from reporting import generate_multi_sheet_excel_report
        print("\nGenerating multi-sheet Excel report...")
        generate_multi_sheet_excel_report(results)

    return results


def load_trained_model(combination: str) -> Tuple[SVC, StandardScaler]:
    """
    Load a trained model and scaler from disk

    Args:
        combination: Channel combination name

    Returns:
        Tuple of (model, scaler)
    """
    save_path = Path(MODEL_DIR)
    model_file = save_path / f"svm_{combination}.pkl"
    scaler_file = save_path / f"scaler_{combination}.pkl"

    with open(model_file, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_file, 'rb') as f:
        scaler = pickle.load(f)

    return model, scaler


def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray, class_names: list = None):
    """
    Print detailed classification report

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
    """
    if class_names is None:
        class_names = CLASS_NAMES

    print("\nClassification Report:")
    print("="*70)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


if __name__ == "__main__":
    # Test model training
    print("Testing model training module...")

    from data_loader import load_all_data
    from preprocessing import preprocess_all_data
    from feature_extraction import extract_features_from_all_samples

    # Load a small subset for testing
    print("\nLoading test data...")
    all_data = load_all_data(verbose=False)
    test_subset = all_data[:20]  # Use 20 samples for quick testing

    # Preprocess
    print("\nPreprocessing...")
    preprocessed = preprocess_all_data(test_subset, n_cores=2, use_cache=False)

    # Extract features
    print("\nExtracting features...")
    feature_data = extract_features_from_all_samples(preprocessed)

    # Train models
    results = train_all_combinations(feature_data, save_models=False)

    # Print detailed report for best combination
    best_combo = max(results.items(), key=lambda x: x[1]['test_accuracy'])[0]
    print(f"\nDetailed report for best combination ({best_combo}):")
    print_classification_report(
        results[best_combo]['y_test'],
        results[best_combo]['y_test_pred']
    )

    # Display confusion matrix
    print(f"\nConfusion Matrix for {best_combo}:")
    print(results[best_combo]['confusion_matrix'])
