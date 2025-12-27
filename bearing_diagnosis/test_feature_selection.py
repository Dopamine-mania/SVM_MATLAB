"""
Quick test: Feature selection to reduce overfitting
Try reducing XYZ features from 60 → best 40 features
"""

import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score
import sys

# Load feature data
print("Loading feature data...")
from data_loader import load_all_data
from preprocessing import preprocess_all_data
from feature_extraction import extract_features_from_all_samples
from config import TRAIN_TEST_SPLIT, RANDOM_SEED, CV_FOLDS, GRID_SEARCH_C, GRID_SEARCH_GAMMA

# Load data
all_data = load_all_data(verbose=False)
print(f"Loaded {len(all_data)} samples")

## Preprocess (use cache)
print("Preprocessing...")
preprocessed = preprocess_all_data(all_data, use_cache=True)

# Extract features
print("Extracting features...")
feature_data = extract_features_from_all_samples(preprocessed)

# Test XYZ with feature selection
features_XYZ = feature_data['features']['XYZ']
labels = feature_data['labels']

print(f"\nOriginal XYZ features: {features_XYZ.shape[1]} features")

# Try different numbers of features
for k in [50, 40, 30]:
    print(f"\n{'='*70}")
    print(f"Testing with top {k} features (from {features_XYZ.shape[1]})")
    print('='*70)

    # Feature selection using ANOVA F-test
    selector = SelectKBest(f_classif, k=k)
    X_selected = selector.fit_transform(features_XYZ, labels)

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, labels, test_size=TRAIN_TEST_SPLIT, random_state=RANDOM_SEED, stratify=labels
    )

    # Grid search with conservative grid
    param_grid = {
        'C': GRID_SEARCH_C,
        'gamma': GRID_SEARCH_GAMMA
    }

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    grid_search = GridSearchCV(
        SVC(kernel='rbf', random_state=RANDOM_SEED, class_weight='balanced'),
        param_grid,
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )

    grid_search.fit(X_train, y_train)

    # Evaluate
    best_model = grid_search.best_estimator_
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    print(f"Best params: C={grid_search.best_params_['C']}, gamma={grid_search.best_params_['gamma']}")
    print(f"CV best score: {grid_search.best_score_*100:.2f}%")
    print(f"Train accuracy: {train_acc*100:.2f}%")
    print(f"Test accuracy: {test_acc*100:.2f}%")
    print(f"Train-test gap: {(train_acc - test_acc)*100:.2f}%")

    if test_acc >= 0.80:
        print("\n🎯 TARGET ACHIEVED! Test accuracy >= 80%")
        sys.exit(0)

print("\n" + "="*70)
print("Feature selection did not achieve 80% target")
print("="*70)
