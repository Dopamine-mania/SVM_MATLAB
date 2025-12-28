"""
快速测试：Random Forest特征选择 K=30
"""

import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from data_loader import load_all_data
from preprocessing import preprocess_all_data
from feature_extraction import extract_features_from_all_samples
from feature_selection_advanced import select_features_random_forest, get_feature_names_xyz
from model_training import train_svm_with_gridsearch

print("="*70)
print("测试Random Forest特征选择 K=30")
print("="*70)

# 加载数据
print("\n加载和预处理数据...")
all_data = load_all_data(verbose=False)
preprocessed = preprocess_all_data(all_data, n_cores=16, use_cache=True)
feature_data = extract_features_from_all_samples(preprocessed)

X_full = feature_data['features']['XYZ']
y = feature_data['labels']

# Random Forest特征选择 K=30
print(f"\n使用Random Forest选择Top-30特征...")
k = 30
rf_indices, rf_scores = select_features_random_forest(X_full, y, k=k)

X_selected = X_full[:, rf_indices]
print(f"筛选后特征矩阵: {X_selected.shape}")

# 训练
print(f"\n训练SVM (K={k})...")
results = train_svm_with_gridsearch(
    X_selected, y,
    combination=f'XYZ_RF{k}',
    test_size=0.3,
    feature_selection_k=None
)

# 结果
print("\n" + "="*70)
print(f"K={k} 测试集准确率: {results['test_accuracy']*100:.2f}%")
print(f"最佳参数: C={results['best_params']['C']}, gamma={results['best_params']['gamma']}")
print("="*70)

if results['test_accuracy'] >= 0.77:
    print("✅ 精度≥77%，可以继续第二步（数据增强）")
else:
    print(f"⚠️ 精度<77%，建议保持K=50或直接进入数据增强")
