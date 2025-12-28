"""
综合优化测试：特征选择(K=30) + 数据增强(SNR=40dB)
目标：从80.43%推到82%+
"""

import numpy as np
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sys.path.append(str(Path(__file__).parent))

from data_loader import load_all_data
from preprocessing import preprocess_all_data
from feature_extraction import extract_features_from_all_samples, build_feature_vector
from feature_selection_advanced import select_features_random_forest
from data_augmentation import augment_training_samples
from config import TRAIN_TEST_SPLIT, RANDOM_SEED, CV_FOLDS, GRID_SEARCH_C, GRID_SEARCH_GAMMA, CLASS_NAMES

print("="*70)
print("综合优化测试：特征选择 + 数据增强")
print("="*70)

# 1. 加载和预处理数据
print("\n[1/6] 加载数据...")
all_data = load_all_data(verbose=False)
print(f"  总样本数: {len(all_data)}")

print("\n[2/6] 预处理数据...")
preprocessed = preprocess_all_data(all_data, n_cores=16, use_cache=True)
print(f"  预处理完成: {len(preprocessed)} 样本")

# 2. 划分train/test（在增强之前）
print("\n[3/6] 划分训练集和测试集...")
all_indices = np.arange(len(preprocessed))
labels = np.array([s['label']['class_id'] for s in preprocessed])

train_indices, test_indices = train_test_split(
    all_indices,
    test_size=TRAIN_TEST_SPLIT,
    random_state=RANDOM_SEED,
    stratify=labels
)

print(f"  训练集: {len(train_indices)} 样本")
print(f"  测试集: {len(test_indices)} 样本")

# 3. 数据增强（仅训练集）
print("\n[4/6] 数据增强（仅训练集）...")
augmented_train_samples = augment_training_samples(
    preprocessed,
    train_indices,
    snr_db=40,
    n_augments_per_sample=1,
    random_state=RANDOM_SEED
)

# 构建完整的样本列表（增强的训练集 + 原始测试集）
all_samples_augmented = augmented_train_samples + [preprocessed[i] for i in test_indices]

print(f"\n  增强后总样本数: {len(all_samples_augmented)}")
print(f"    训练集（增强后）: {len(augmented_train_samples)}")
print(f"    测试集（未增强）: {len(test_indices)}")

# 4. 提取特征
print("\n[5/6] 提取特征...")
# 为增强后的样本重新构建特征
features_list = []
labels_list = []

for sample in all_samples_augmented:
    feature_vec = build_feature_vector(sample)
    features_list.append(feature_vec['XYZ'])
    labels_list.append(sample['label']['class_id'])

X_full = np.array(features_list)
y = np.array(labels_list)

print(f"  特征矩阵: X.shape={X_full.shape}")
print(f"  标签向量: y.shape={y.shape}")

# 5. Random Forest特征选择（K=30）
print("\n[6/6] Random Forest特征选择 (K=30)...")
# 仅在训练集上fit特征选择器
X_train_full = X_full[:len(augmented_train_samples)]
y_train = y[:len(augmented_train_samples)]
X_test_full = X_full[len(augmented_train_samples):]
y_test = y[len(augmented_train_samples):]

print(f"  训练集: {X_train_full.shape}")
print(f"  测试集: {X_test_full.shape}")

# 在未增强的训练集上选择特征（使用原始106个样本，避免增强偏差）
X_train_orig = X_full[:len(train_indices)]
y_train_orig = y[:len(train_indices)]

rf_indices, rf_scores = select_features_random_forest(X_train_orig, y_train_orig, k=30)

# 应用特征选择
X_train_selected = X_train_full[:, rf_indices]
X_test_selected = X_test_full[:, rf_indices]

print(f"  筛选后训练集: {X_train_selected.shape}")
print(f"  筛选后测试集: {X_test_selected.shape}")

# 6. 标准化
print("\n标准化特征...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_selected)
X_test_scaled = scaler.transform(X_test_selected)

# 7. Grid Search训练
print("\n" + "="*70)
print("训练SVM（GridSearchCV）")
print("="*70)

param_grid = {
    'C': GRID_SEARCH_C,
    'gamma': GRID_SEARCH_GAMMA
}

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

print(f"  Grid参数: C={GRID_SEARCH_C}")
print(f"  Grid参数: gamma={GRID_SEARCH_GAMMA}")
print(f"  交叉验证: {CV_FOLDS}-fold")

grid_search = GridSearchCV(
    SVC(kernel='rbf', random_state=RANDOM_SEED, class_weight='balanced'),
    param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

print("\n开始Grid Search（可能需要几分钟）...")
grid_search.fit(X_train_scaled, y_train)

# 8. 评估
print("\n" + "="*70)
print("评估结果")
print("="*70)

best_model = grid_search.best_estimator_
y_train_pred = best_model.predict(X_train_scaled)
y_test_pred = best_model.predict(X_test_scaled)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"\n最佳参数: C={grid_search.best_params_['C']}, gamma={grid_search.best_params_['gamma']}")
print(f"最佳CV分数: {grid_search.best_score_*100:.2f}%")
print(f"\n训练集准确率: {train_acc*100:.2f}%")
print(f"测试集准确率: {test_acc*100:.2f}%")
print(f"Train-Test Gap: {(train_acc - test_acc)*100:.2f}%")

# 9. 混淆矩阵和分类报告
print("\n" + "-"*70)
print("测试集混淆矩阵")
print("-"*70)

cm = confusion_matrix(y_test, y_test_pred)
print(cm)

print("\n" + "-"*70)
print("测试集分类报告")
print("-"*70)

print(classification_report(y_test, y_test_pred, target_names=CLASS_NAMES, zero_division=0))

# 10. 结果总结
print("\n" + "="*70)
print("优化结果总结")
print("="*70)

print(f"\n  Baseline（SelectKBest k=50，无增强）: 78.26%")
print(f"  第一步（RF k=30，无增强）:          80.43%")
print(f"  第二步（RF k=30 + 增强）:           {test_acc*100:.2f}%")

improvement = test_acc * 100 - 78.26
print(f"\n  总提升: {improvement:+.2f}%")

# 决策
print("\n【决策】")
if test_acc >= 0.82:
    print(f"  🎯 目标达成！测试集准确率 {test_acc*100:.2f}% >= 82%")
    print(f"  ✅ 优化成功，准备交付")
    decision = "SUCCESS"
elif test_acc >= 0.80:
    print(f"  ⚠️ 接近目标：{test_acc*100:.2f}% >= 80% but < 82%")
    print(f"  建议：考虑第三步（Grid Search扩展）")
    decision = "NEAR_TARGET"
else:
    print(f"  ❌ 未达预期：{test_acc*100:.2f}% < 80%")
    print(f"  建议：检查数据增强配置或尝试其他方法")
    decision = "BELOW_TARGET"

print(f"\n  决策: {decision}")

# 11. 保存结果
print("\n保存优化结果...")
import pickle

results = {
    'test_accuracy': test_acc,
    'train_accuracy': train_acc,
    'best_params': grid_search.best_params_,
    'best_cv_score': grid_search.best_score_,
    'confusion_matrix': cm,
    'rf_indices': rf_indices,
    'decision': decision,
    'config': {
        'feature_selection': 'random_forest',
        'feature_k': 30,
        'augmentation_snr_db': 40,
        'n_augments': 1,
        'n_train_original': len(train_indices),
        'n_train_augmented': len(augmented_train_samples),
        'n_test': len(test_indices)
    }
}

save_path = Path(__file__).parent / 'experiments' / 'combined_optimization_results.pkl'
save_path.parent.mkdir(exist_ok=True)

with open(save_path, 'wb') as f:
    pickle.dump(results, f)

print(f"  结果已保存: {save_path}")

print("\n" + "="*70)
print("综合优化测试完成")
print("="*70)
