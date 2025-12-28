"""
生成优化结果可视化图表
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from config import CLASS_NAMES
from feature_selection_advanced import get_feature_names_xyz

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = Path(__file__).parent / 'experiments' / 'visualizations'
output_dir.mkdir(parents=True, exist_ok=True)

print("="*70)
print("生成优化结果可视化图表")
print("="*70)

# ============================================================================
# 1. 精度提升对比图
# ============================================================================
print("\n[1/4] 生成精度提升对比图...")

accuracies = {
    'Baseline\n(SelectKBest k=50)': 78.26,
    'Step 1\n(RF k=30)': 80.43,
    'Step 2\n(RF k=30 + Aug)': 80.43,
    'Step 3\n(RF k=30 + ExtGrid)': 80.43
}

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(range(len(accuracies)), list(accuracies.values()),
              color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'],
              edgecolor='black', linewidth=1.5)

# 添加数值标签
for i, (label, acc) in enumerate(accuracies.items()):
    ax.text(i, acc + 0.5, f'{acc:.2f}%',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

# 添加目标线
ax.axhline(y=82, color='red', linestyle='--', linewidth=2, label='Target (82%)')

ax.set_ylabel('Test Accuracy (%)', fontsize=14, fontweight='bold')
ax.set_title('Optimization Progress: Accuracy Improvement',
             fontsize=16, fontweight='bold', pad=20)
ax.set_xticks(range(len(accuracies)))
ax.set_xticklabels(list(accuracies.keys()), fontsize=11)
ax.set_ylim(75, 85)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.legend(fontsize=12)

plt.tight_layout()
plt.savefig(output_dir / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'accuracy_comparison.png'}")
plt.close()

# ============================================================================
# 2. 特征重要性可视化 (使用K=30的结果)
# ============================================================================
print("\n[2/4] 生成特征重要性图...")

# 加载combined optimization结果(包含K=30的rf_indices)
combined_path = Path(__file__).parent / 'experiments' / 'combined_optimization_results.pkl'

if combined_path.exists():
    with open(combined_path, 'rb') as f:
        combined_results = pickle.load(f)

    rf_selected_indices = combined_results['rf_indices']
    feature_names = get_feature_names_xyz()

    # 重新计算特征重要性(因为pkl文件中没有保存scores)
    # 我们需要从数据中重新计算,这里使用简化版本:显示选中的特征
    print(f"  Selected {len(rf_selected_indices)} features (K=30)")

    # 绘制选中的30个特征
    selected_features = [feature_names[i] for i in rf_selected_indices]

    fig, ax = plt.subplots(figsize=(12, 10))

    # 简化版:所有选中特征显示为绿色
    bars = ax.barh(range(30), [1]*30, color='#2ecc71',
                   edgecolor='black', linewidth=0.5)

    ax.set_yticks(range(30))
    ax.set_yticklabels(selected_features, fontsize=9)
    ax.set_xlabel('Selected (Green = Top-30 Features)', fontsize=12, fontweight='bold')
    ax.set_title('Top-30 Selected Features (Random Forest K=30)\nUsed in Final Optimized Model',
                 fontsize=14, fontweight='bold', pad=20)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.2)
    ax.set_xticks([])
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: {output_dir / 'feature_importance.png'}")
    plt.close()
else:
    print(f"  ⚠️ 未找到combined optimization结果文件: {combined_path}")

# ============================================================================
# 3. 混淆矩阵对比
# ============================================================================
print("\n[3/4] 生成混淆矩阵对比图...")

# 加载Extended Grid Search结果(最终优化结果)
ext_grid_path = Path(__file__).parent / 'experiments' / 'extended_gridsearch_results.pkl'

if ext_grid_path.exists():
    with open(ext_grid_path, 'rb') as f:
        ext_results = pickle.load(f)

    cm_optimized = ext_results['confusion_matrix']

    # 创建2x1子图对比(这里只展示最终结果,baseline需要重新运行获取)
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    # 绘制优化后混淆矩阵
    sns.heatmap(cm_optimized, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Count'}, ax=ax, linewidths=0.5,
                linecolor='gray')

    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix - Optimized Model (RF K=30, Test Acc: 80.43%)',
                 fontsize=14, fontweight='bold', pad=20)

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix_optimized.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: {output_dir / 'confusion_matrix_optimized.png'}")
    plt.close()
else:
    print(f"  ⚠️ 未找到Grid Search结果文件: {ext_grid_path}")

# ============================================================================
# 4. Grid Search参数热力图
# ============================================================================
print("\n[4/4] 生成Grid Search参数热力图...")

if ext_grid_path.exists():
    with open(ext_grid_path, 'rb') as f:
        ext_results = pickle.load(f)

    cv_results = ext_results['cv_results']

    # 提取C和gamma参数
    C_values = cv_results['param_C'].data
    gamma_values = cv_results['param_gamma'].data
    mean_scores = cv_results['mean_test_score']

    # 转换gamma为字符串(处理'scale'和数值)
    gamma_str_values = []
    for g in gamma_values:
        if isinstance(g, str):
            gamma_str_values.append(g)
        else:
            gamma_str_values.append(f"{g:.4f}")

    # 创建唯一的C和gamma列表
    unique_C = sorted(list(set(C_values)))
    unique_gamma = []
    gamma_order = ['scale', '0.0001', '0.0010', '0.0100', '0.0500', '0.1000']
    for g_str in gamma_order:
        if g_str in gamma_str_values:
            unique_gamma.append(g_str)

    # 创建热力图矩阵
    heatmap_data = np.zeros((len(unique_gamma), len(unique_C)))

    for i, (c, g_str, score) in enumerate(zip(C_values, gamma_str_values, mean_scores)):
        c_idx = unique_C.index(c)
        g_idx = unique_gamma.index(g_str) if g_str in unique_gamma else -1
        if g_idx >= 0:
            heatmap_data[g_idx, c_idx] = score

    # 绘制热力图
    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(heatmap_data * 100, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=[f'{c}' for c in unique_C],
                yticklabels=unique_gamma,
                cbar_kws={'label': 'CV Accuracy (%)'},
                ax=ax, linewidths=0.5, linecolor='gray')

    ax.set_xlabel('C Parameter', fontsize=12, fontweight='bold')
    ax.set_ylabel('Gamma Parameter', fontsize=12, fontweight='bold')
    ax.set_title('Grid Search CV Performance Heatmap (RF K=30)',
                 fontsize=14, fontweight='bold', pad=20)

    # 标记最佳参数
    best_C = ext_results['best_params']['C']
    best_gamma = ext_results['best_params']['gamma']
    best_gamma_str = 'scale' if isinstance(best_gamma, str) else f"{best_gamma:.4f}"

    if best_gamma_str in unique_gamma:
        best_c_idx = unique_C.index(best_C)
        best_g_idx = unique_gamma.index(best_gamma_str)
        ax.add_patch(plt.Rectangle((best_c_idx, best_g_idx), 1, 1,
                                    fill=False, edgecolor='blue', linewidth=3))
        ax.text(best_c_idx + 0.5, best_g_idx + 0.5, '★',
                ha='center', va='center', fontsize=20, color='blue')

    plt.tight_layout()
    plt.savefig(output_dir / 'gridsearch_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ 保存: {output_dir / 'gridsearch_heatmap.png'}")
    plt.close()
else:
    print(f"  ⚠️ 未找到Grid Search结果文件: {ext_grid_path}")

# ============================================================================
# 5. Train-Test Gap对比图
# ============================================================================
print("\n[Bonus] 生成Train-Test Gap对比图...")

configs = ['Baseline\n(k=50)', 'Step 1\n(RF k=30)', 'Step 2\n(+ Aug)', 'Step 3\n(+ ExtGrid)']
train_accs = [100.0, 99.06, 100.0, 100.0]
test_accs = [78.26, 80.43, 80.43, 80.43]
gaps = [21.74, 18.63, 19.57, 19.57]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 左图: 训练/测试准确率对比
x = np.arange(len(configs))
width = 0.35

bars1 = ax1.bar(x - width/2, train_accs, width, label='Train Accuracy',
                color='#3498db', edgecolor='black', linewidth=1.5)
bars2 = ax1.bar(x + width/2, test_accs, width, label='Test Accuracy',
                color='#e74c3c', edgecolor='black', linewidth=1.5)

ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
ax1.set_title('Train vs Test Accuracy', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(configs, fontsize=10)
ax1.legend(fontsize=11)
ax1.set_ylim(70, 105)
ax1.grid(axis='y', alpha=0.3, linestyle='--')

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

# 右图: Train-Test Gap
bars3 = ax2.bar(range(len(configs)), gaps, color='#f39c12',
                edgecolor='black', linewidth=1.5)

ax2.set_ylabel('Train-Test Gap (%)', fontsize=12, fontweight='bold')
ax2.set_title('Overfitting Assessment', fontsize=14, fontweight='bold')
ax2.set_xticks(range(len(configs)))
ax2.set_xticklabels(configs, fontsize=10)
ax2.set_ylim(0, 25)
ax2.grid(axis='y', alpha=0.3, linestyle='--')

# 添加健康阈值线
ax2.axhline(y=10, color='green', linestyle='--', linewidth=2,
            label='Healthy Gap (<10%)')
ax2.legend(fontsize=10)

# 添加数值标签
for i, (bar, gap) in enumerate(zip(bars3, gaps)):
    ax2.text(bar.get_x() + bar.get_width()/2., gap + 0.5,
            f'{gap:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / 'train_test_gap_comparison.png', dpi=300, bbox_inches='tight')
print(f"  ✓ 保存: {output_dir / 'train_test_gap_comparison.png'}")
plt.close()

print("\n" + "="*70)
print("可视化图表生成完成")
print("="*70)
print(f"\n所有图表保存在: {output_dir}/")
print("\n生成的图表:")
print("  1. accuracy_comparison.png - 精度提升对比")
print("  2. feature_importance.png - 特征重要性")
print("  3. confusion_matrix_optimized.png - 混淆矩阵")
print("  4. gridsearch_heatmap.png - Grid Search参数热力图")
print("  5. train_test_gap_comparison.png - 训练/测试差距对比")
print("\n✅ 优化工作全部完成！")
