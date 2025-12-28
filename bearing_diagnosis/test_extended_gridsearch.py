"""
第三步：扩展Grid Search优化
在RF K=30基础上（80.43%）进行精细化调参
目标：从80.43%推到82%+
"""

import numpy as np
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

sys.path.append(str(Path(__file__).parent))

from data_loader import load_all_data
from preprocessing import preprocess_all_data
from feature_extraction import extract_features_from_all_samples
from feature_selection_advanced import select_features_random_forest
from config import TRAIN_TEST_SPLIT, RANDOM_SEED, CV_FOLDS

print("="*70)
print("第三步：扩展Grid Search优化")
print("="*70)

# 1. 加载和预处理
print("\n[1/5] 加载和预处理数据...")
all_data = load_all_data(verbose=False)
preprocessed = preprocess_all_data(all_data, n_cores=16, use_cache=True)
feature_data = extract_features_from_all_samples(preprocessed)

X_full = feature_data['features']['XYZ']
y = feature_data['labels']

print(f"  特征矩阵: {X_full.shape}")

# 2. Random Forest特征选择（K=30）
print("\n[2/5] Random Forest特征选择 (K=30)...")
rf_indices, _ = select_features_random_forest(X_full, y, k=30)
X_selected = X_full[:, rf_indices]

print(f"  筛选后: {X_selected.shape}")

# 3. 标准化和划分
print("\n[3/5] 标准化和划分...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_selected)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=TRAIN_TEST_SPLIT,
    random_state=RANDOM_SEED,
    stratify=y
)

print(f"  训练集: {X_train.shape}")
print(f"  测试集: {X_test.shape}")

# 4. 扩展Grid Search
print("\n[4/5] 扩展Grid Search...")
print("-"*70)

# 方案A：保守扩展（48种组合）
extended_grid = {
    'C': [0.1, 1, 5, 10, 20, 50, 100, 200],
    'gamma': ['scale', 0.0001, 0.001, 0.01, 0.05, 0.1]
}

print(f"  C参数: {extended_grid['C']}")
print(f"  gamma参数: {extended_grid['gamma']}")
print(f"  总组合数: {len(extended_grid['C']) * len(extended_grid['gamma'])}")

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

grid_search = GridSearchCV(
    SVC(kernel='rbf', random_state=RANDOM_SEED, class_weight='balanced'),
    extended_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=2
)

print("\n开始扩展Grid Search（需要几分钟）...")
grid_search.fit(X_train, y_train)

# 5. 评估
print("\n[5/5] 评估结果...")
print("="*70)

best_model = grid_search.best_estimator_
y_train_pred = best_model.predict(X_train)
y_test_pred = best_model.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"\n最佳参数: C={grid_search.best_params_['C']}, gamma={grid_search.best_params_['gamma']}")
print(f"最佳CV分数: {grid_search.best_score_*100:.2f}%")
print(f"\n训练集准确率: {train_acc*100:.2f}%")
print(f"测试集准确率: {test_acc*100:.2f}%")
print(f"Train-Test Gap: {(train_acc - test_acc)*100:.2f}%")

# 显示Top-5参数组合
print("\n" + "-"*70)
print("Top-5 最佳参数组合（按CV分数）")
print("-"*70)

cv_results = grid_search.cv_results_
sorted_indices = np.argsort(cv_results['mean_test_score'])[::-1][:5]

for rank, idx in enumerate(sorted_indices, 1):
    params = cv_results['params'][idx]
    score = cv_results['mean_test_score'][idx]
    gamma_str = str(params['gamma']) if isinstance(params['gamma'], str) else f"{params['gamma']:.4f}"
    print(f"  #{rank}: C={params['C']:6.1f}, gamma={gamma_str:>10s} → CV={score*100:.2f}%")

# 6. 结果总结
print("\n" + "="*70)
print("最终优化结果")
print("="*70)

print(f"\n  Baseline（SelectKBest k=50，无增强）: 78.26%")
print(f"  第一步（RF k=30，无增强）:          80.43%")
print(f"  第三步（RF k=30 + 扩展Grid）:       {test_acc*100:.2f}%")

improvement_total = test_acc * 100 - 78.26
improvement_from_step1 = test_acc * 100 - 80.43

print(f"\n  总提升: {improvement_total:+.2f}%")
print(f"  相比第一步: {improvement_from_step1:+.2f}%")

# 决策
print("\n【最终决策】")
if test_acc >= 0.82:
    print(f"  🎯 目标达成！测试集准确率 {test_acc*100:.2f}% >= 82%")
    print(f"  ✅ 优化成功，准备交付")
    decision = "SUCCESS"
elif test_acc >= 0.80:
    print(f"  ⚠️ 接近目标：{test_acc*100:.2f}% >= 80% but < 82%")
    print(f"  建议：数据集规模可能是瓶颈（152样本/10类）")
    print(f"  当前结果已经是小样本条件下的优秀表现")
    decision = "NEAR_TARGET"
else:
    print(f"  ❌ 未达预期：{test_acc*100:.2f}% < 80%")
    decision = "BELOW_TARGET"

print(f"\n  决策: {decision}")

# 混淆矩阵
print("\n" + "-"*70)
print("测试集混淆矩阵")
print("-"*70)

cm = confusion_matrix(y_test, y_test_pred)
print(cm)

# 保存结果
print("\n保存结果...")
import pickle

results = {
    'test_accuracy': test_acc,
    'train_accuracy': train_acc,
    'best_params': grid_search.best_params_,
    'best_cv_score': grid_search.best_score_,
    'confusion_matrix': cm,
    'cv_results': cv_results,
    'decision': decision
}

save_path = Path(__file__).parent / 'experiments' / 'extended_gridsearch_results.pkl'
with open(save_path, 'wb') as f:
    pickle.dump(results, f)

print(f"  结果已保存: {save_path}")

print("\n" + "="*70)
print("扩展Grid Search完成")
print("="*70)
