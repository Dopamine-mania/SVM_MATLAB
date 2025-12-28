"""
测试特征筛选效果 - 第一步优化
对比：Baseline (50维) vs Random Forest筛选 (20维)
"""

import numpy as np
import sys
from pathlib import Path

# 添加模块路径
sys.path.append(str(Path(__file__).parent))

from data_loader import load_all_data
from preprocessing import preprocess_all_data
from feature_extraction import extract_features_from_all_samples
from feature_selection_advanced import select_features_random_forest, get_feature_names_xyz
from model_training import train_svm_with_gridsearch

print("="*70)
print("第一步：特征筛选优化测试")
print("="*70)

# 1. 加载数据
print("\n[1/5] 加载数据...")
all_data = load_all_data(verbose=False)
print(f"  总样本数: {len(all_data)}")

# 2. 预处理（使用缓存）
print("\n[2/5] 预处理数据（使用缓存）...")
preprocessed = preprocess_all_data(all_data, n_cores=16, use_cache=True)
print(f"  预处理完成: {len(preprocessed)} 样本")

# 3. 提取特征
print("\n[3/5] 提取特征...")
feature_data = extract_features_from_all_samples(preprocessed)

# 使用XYZ组合
X_full = feature_data['features']['XYZ']
y = feature_data['labels']

print(f"  原始特征矩阵: X.shape={X_full.shape}, y.shape={y.shape}")
print(f"  类别分布: {np.bincount(y)}")

# 4. Random Forest特征选择
print("\n[4/5] 应用Random Forest特征选择...")
k = 20
rf_indices, rf_scores = select_features_random_forest(X_full, y, k=k)

# 获取选中的特征
X_selected = X_full[:, rf_indices]
print(f"  筛选后特征矩阵: {X_selected.shape}")

# 显示选中的特征
feature_names = get_feature_names_xyz()
print(f"\n  选中的Top-{k}特征:")
for idx in rf_indices:
    print(f"    [{idx:2d}] {feature_names[idx]:30s} : {rf_scores[idx]:.4f}")

# 5. 对比训练
print("\n[5/5] 对比训练结果...")
print("-"*70)

# Baseline: 当前配置 (SelectKBest, k=50)
print("\n【Baseline】使用SelectKBest (k=50):")
baseline_results = train_svm_with_gridsearch(
    X_full, y,
    combination='XYZ',
    test_size=0.3,
    feature_selection_k=50
)

print(f"\n  Baseline测试集准确率: {baseline_results['test_accuracy']:.4f} ({baseline_results['test_accuracy']*100:.2f}%)")
print(f"  Baseline最佳参数: C={baseline_results['best_params']['C']}, gamma={baseline_results['best_params']['gamma']}")

# 新方案: Random Forest特征选择 (k=20)
print("\n【新方案】使用Random Forest特征选择 (k=20):")
new_results = train_svm_with_gridsearch(
    X_selected, y,
    combination='XYZ_RF20',
    test_size=0.3,
    feature_selection_k=None  # 已经选好了，不再使用SelectKBest
)

print(f"\n  新方案测试集准确率: {new_results['test_accuracy']:.4f} ({new_results['test_accuracy']*100:.2f}%)")
print(f"  新方案最佳参数: C={new_results['best_params']['C']}, gamma={new_results['best_params']['gamma']}")

# 6. 结果总结
print("\n" + "="*70)
print("结果总结")
print("="*70)

baseline_acc = baseline_results['test_accuracy'] * 100
new_acc = new_results['test_accuracy'] * 100
diff = new_acc - baseline_acc

print(f"\n  Baseline (SelectKBest k=50):  {baseline_acc:.2f}%")
print(f"  新方案 (RF k=20):             {new_acc:.2f}%")
print(f"  精度变化:                     {diff:+.2f}%")

# 决策
print("\n【决策建议】")
if new_acc >= 77:  # 精度≥77%
    if diff >= -1:  # 精度下降不超过1%
        print(f"  ✅ 特征筛选成功！精度保持或提升，从60维降到20维")
        print(f"  ✅ 建议：保持K=20，继续第二步（数据增强）")
        decision = "PROCEED_TO_STEP2"
    else:
        print(f"  ⚠️ 精度下降{abs(diff):.2f}%，建议尝试K=25或K=30")
        decision = "TRY_LARGER_K"
else:
    print(f"  ❌ 精度低于77%阈值，需要增加特征数量")
    decision = "TRY_LARGER_K"

print(f"\n  决策: {decision}")

# 7. 保存结果
print("\n[保存] 保存特征选择结果...")
import pickle

results_to_save = {
    'baseline': baseline_results,
    'new_method': new_results,
    'rf_indices': rf_indices,
    'rf_scores': rf_scores,
    'feature_names': [feature_names[i] for i in rf_indices],
    'decision': decision
}

save_path = Path(__file__).parent / 'experiments' / 'step1_feature_selection_results.pkl'
save_path.parent.mkdir(exist_ok=True)

with open(save_path, 'wb') as f:
    pickle.dump(results_to_save, f)

print(f"  结果已保存: {save_path}")

print("\n" + "="*70)
print("第一步测试完成")
print("="*70)
