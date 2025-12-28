"""
Advanced feature selection module for bearing fault diagnosis
Implements multiple feature selection methods: Random Forest, Correlation, RFE
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt


def select_features_random_forest(X: np.ndarray, y: np.ndarray, k: int = 20,
                                    random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用Random Forest选择Top-K最重要特征

    Args:
        X: 特征矩阵 (n_samples, n_features)
        y: 标签向量 (n_samples,)
        k: 选择的特征数量
        random_state: 随机种子

    Returns:
        selected_indices: 选中的特征索引
        importance_scores: 特征重要性分数
    """
    print(f"\n使用Random Forest选择Top-{k}特征...")
    print(f"  原始特征维度: {X.shape[1]}")

    # 训练Random Forest分类器
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=random_state,
        n_jobs=-1
    )
    rf.fit(X, y)

    # 获取特征重要性
    importance_scores = rf.feature_importances_

    # 选择Top-K特征
    selected_indices = np.argsort(importance_scores)[-k:]
    selected_indices = np.sort(selected_indices)  # 保持原始顺序

    print(f"  选中特征索引: {selected_indices[:10]}... (showing first 10)")
    print(f"  最高重要性: {importance_scores[selected_indices[-1]]:.4f}")
    print(f"  最低重要性: {importance_scores[selected_indices[0]]:.4f}")

    return selected_indices, importance_scores


def select_features_correlation(X: np.ndarray, y: np.ndarray, k: int = 20,
                                 method: str = 'pearson') -> Tuple[np.ndarray, np.ndarray]:
    """
    使用相关性分析选择特征

    Args:
        X: 特征矩阵 (n_samples, n_features)
        y: 标签向量 (n_samples,)
        k: 选择的特征数量
        method: 相关系数方法 ('pearson' or 'spearman')

    Returns:
        selected_indices: 选中的特征索引
        correlation_scores: 相关性分数（绝对值）
    """
    print(f"\n使用{method}相关性选择Top-{k}特征...")
    print(f"  原始特征维度: {X.shape[1]}")

    n_features = X.shape[1]
    correlation_scores = np.zeros(n_features)

    # 计算每个特征与标签的相关性
    for i in range(n_features):
        if method == 'pearson':
            corr, _ = pearsonr(X[:, i], y)
        else:  # spearman
            corr, _ = spearmanr(X[:, i], y)
        correlation_scores[i] = abs(corr)  # 使用绝对值

    # 选择Top-K特征
    selected_indices = np.argsort(correlation_scores)[-k:]
    selected_indices = np.sort(selected_indices)

    print(f"  选中特征索引: {selected_indices[:10]}... (showing first 10)")
    print(f"  最高相关性: {correlation_scores[selected_indices[-1]]:.4f}")
    print(f"  最低相关性: {correlation_scores[selected_indices[0]]:.4f}")

    return selected_indices, correlation_scores


def select_features_rfe(X: np.ndarray, y: np.ndarray, k: int = 20,
                        random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用递归特征消除(RFE)选择特征

    Args:
        X: 特征矩阵 (n_samples, n_features)
        y: 标签向量 (n_samples,)
        k: 选择的特征数量
        random_state: 随机种子

    Returns:
        selected_indices: 选中的特征索引
        ranking: 特征排名（1=最重要）
    """
    print(f"\n使用RFE选择Top-{k}特征...")
    print(f"  原始特征维度: {X.shape[1]}")

    # 标准化特征（SVM需要）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 使用SVM作为estimator
    estimator = SVC(kernel='linear', random_state=random_state)

    # 执行RFE
    rfe = RFE(estimator=estimator, n_features_to_select=k, step=1)
    rfe.fit(X_scaled, y)

    # 获取选中的特征
    selected_indices = np.where(rfe.support_)[0]
    ranking = rfe.ranking_

    print(f"  选中特征索引: {selected_indices[:10]}... (showing first 10)")
    print(f"  特征排名范围: 1 到 {ranking.max()}")

    return selected_indices, ranking


def visualize_feature_importance(importance_scores: np.ndarray,
                                  feature_names: List[str] = None,
                                  top_k: int = 20,
                                  save_path: str = None) -> None:
    """
    可视化特征重要性

    Args:
        importance_scores: 特征重要性分数
        feature_names: 特征名称列表
        top_k: 显示Top-K特征
        save_path: 保存路径
    """
    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(len(importance_scores))]

    # 选择Top-K
    top_indices = np.argsort(importance_scores)[-top_k:]
    top_scores = importance_scores[top_indices]
    top_names = [feature_names[i] for i in top_indices]

    # 绘制水平条形图
    plt.figure(figsize=(10, 8))
    y_pos = np.arange(len(top_names))
    plt.barh(y_pos, top_scores, align='center', alpha=0.8)
    plt.yticks(y_pos, top_names)
    plt.xlabel('Importance Score')
    plt.title(f'Top-{top_k} Feature Importance')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  特征重要性图已保存: {save_path}")
    else:
        plt.show()

    plt.close()


def compare_feature_selection_methods(X: np.ndarray, y: np.ndarray,
                                       k_values: List[int] = [15, 20, 25, 30],
                                       feature_names: List[str] = None) -> Dict:
    """
    对比不同特征选择方法的效果

    Args:
        X: 特征矩阵 (n_samples, n_features)
        y: 标签向量 (n_samples,)
        k_values: 要测试的特征数量列表
        feature_names: 特征名称列表

    Returns:
        results: 包含所有方法和K值的结果字典
    """
    print("\n" + "="*70)
    print("对比不同特征选择方法")
    print("="*70)

    results = {
        'random_forest': {},
        'correlation': {},
        'rfe': {}
    }

    for k in k_values:
        print(f"\n测试 K={k}...")

        # Random Forest
        rf_indices, rf_scores = select_features_random_forest(X, y, k)
        results['random_forest'][k] = {
            'indices': rf_indices,
            'scores': rf_scores
        }

        # Correlation
        corr_indices, corr_scores = select_features_correlation(X, y, k)
        results['correlation'][k] = {
            'indices': corr_indices,
            'scores': corr_scores
        }

        # RFE (较慢，仅对较小的K值测试)
        if k <= 25:
            rfe_indices, rfe_ranking = select_features_rfe(X, y, k)
            results['rfe'][k] = {
                'indices': rfe_indices,
                'ranking': rfe_ranking
            }

    return results


def get_feature_names_xyz() -> List[str]:
    """
    获取XYZ组合的60个特征名称

    Returns:
        feature_names: 特征名称列表
    """
    feature_types = ['Kurtosis', 'RMS', 'Crest Factor', 'Skewness', 'Envelope Energy']
    signal_types = ['Original', 'IMF1', 'IMF2', 'IMF3']
    channels = ['X', 'Y', 'Z']

    feature_names = []
    for channel in channels:
        for signal_type in signal_types:
            for feature_type in feature_types:
                feature_names.append(f"{channel}_{signal_type}_{feature_type}")

    return feature_names


if __name__ == "__main__":
    # 测试特征选择模块
    print("测试特征选择模块...")

    from data_loader import load_all_data
    from preprocessing import preprocess_all_data
    from feature_extraction import extract_features_from_all_samples

    # 加载数据
    print("\n加载数据...")
    all_data = load_all_data(verbose=False)
    print(f"总样本数: {len(all_data)}")

    # 预处理（使用缓存）
    print("\n预处理数据...")
    preprocessed = preprocess_all_data(all_data, n_cores=16, use_cache=True)

    # 提取特征
    print("\n提取特征...")
    feature_data = extract_features_from_all_samples(preprocessed)

    # 使用XYZ组合测试
    X = feature_data['features']['XYZ']
    y = feature_data['labels']

    print(f"\n测试数据: X.shape={X.shape}, y.shape={y.shape}")

    # 测试Random Forest特征选择
    k = 20
    rf_indices, rf_scores = select_features_random_forest(X, y, k)

    # 可视化
    feature_names = get_feature_names_xyz()
    visualize_feature_importance(
        rf_scores,
        feature_names,
        top_k=30,
        save_path="experiments/feature_importance_rf.png"
    )

    print(f"\n选中的Top-{k}特征:")
    for idx in rf_indices:
        print(f"  {feature_names[idx]}: {rf_scores[idx]:.4f}")
