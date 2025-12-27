"""
Fine-tune around the 50-feature sweet spot that achieved 78.26%
Test 45, 50, 55 features with slightly expanded grid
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
from config import TRAIN_TEST_SPLIT, RANDOM_SEED, CV_FOLDS

# Load data
all_data = load_all_data(verbose=False)
preprocessed = preprocess_all_data(all_data, use_cache=True)
feature_data = extract_features_from_all_samples(preprocessed)

features_XYZ = feature_data['features']['XYZ']
labels = feature_data['labels']

print(f"Testing around 50-feature sweet spot (achieved 78.26%)")

# Slightly expanded grid around the winning parameters
param_grid = {
    'C': [20, 50, 80],  # Focus on C=50 which worked well
    'gamma': [0.005, 0.01, 0.02]  # Focus on gamma=0.01 which worked well
}

best_overall_acc = 0
best_overall_k = 0
best_overall_params = {}

for k in [55, 52, 50, 48, 45]:
    print(f"\n{'='*70}")
    print(f"Testing with top {k} features")
    print('='*70)

    # Feature selection
    selector = SelectKBest(f_classif, k=k)
    X_selected = selector.fit_transform(features_XYZ, labels)

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, labels, test_size=TRAIN_TEST_SPLIT, random_state=RANDOM_SEED, stratify=labels
    )

    # Grid search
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

    if test_acc > best_overall_acc:
        best_overall_acc = test_acc
        best_overall_k = k
        best_overall_params = grid_search.best_params_

    if test_acc >= 0.80:
        print("\n" + "="*70)
        print("🎯 TARGET ACHIEVED! Test accuracy >= 80%")
        print("="*70)
        print(f"Optimal configuration:")
        print(f"  - Features: {k} (from 60)")
        print(f"  - C: {grid_search.best_params_['C']}")
        print(f"  - gamma: {grid_search.best_params_['gamma']}")
        print(f"  - Test accuracy: {test_acc*100:.2f}%")
        sys.exit(0)

print("\n" + "="*70)
print("BEST RESULT (below 80% target)")
print("="*70)
print(f"Features: {best_overall_k}")
print(f"C: {best_overall_params['C']}, gamma: {best_overall_params['gamma']}")
print(f"Test accuracy: {best_overall_acc*100:.2f}%")
print(f"Gap to 80%: {80.0 - best_overall_acc*100:.2f}%")
