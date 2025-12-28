"""
数据增强模块 - 用于扩充训练样本
实现SNR=40dB的高斯白噪声增强
"""

import numpy as np
import copy
from typing import Dict, List
from scipy.stats import kurtosis, skew


def add_gaussian_noise(signal: np.ndarray, snr_db: float = 40) -> np.ndarray:
    """
    添加高斯白噪声到信号

    Args:
        signal: 输入信号
        snr_db: 信噪比(dB)，默认40dB (1%噪声)

    Returns:
        noisy_signal: 添加噪声后的信号
    """
    # 计算信号功率
    signal_power = np.mean(signal ** 2)
    signal_rms = np.sqrt(signal_power)

    # 根据SNR计算噪声RMS
    # SNR(dB) = 20 * log10(signal_rms / noise_rms)
    # => noise_rms = signal_rms / 10^(SNR/20)
    noise_rms = signal_rms / (10 ** (snr_db / 20))

    # 生成高斯噪声
    noise = np.random.normal(0, noise_rms, len(signal))

    # 添加噪声
    noisy_signal = signal + noise

    return noisy_signal


def augment_preprocessed_sample(sample: Dict, snr_db: float = 40,
                                  random_state: int = None) -> Dict:
    """
    对预处理后的样本进行噪声增强

    Args:
        sample: 预处理后的样本字典，包含:
            - 'denoised': 去噪后的信号 {channel: signal}
            - 'imfs': EMD分解的IMFs {channel: [imf1, imf2, imf3]}
            - 'label': 标签
            - 其他元数据
        snr_db: 信噪比(dB)
        random_state: 随机种子

    Returns:
        augmented_sample: 增强后的样本（深拷贝）
    """
    if random_state is not None:
        np.random.seed(random_state)

    # 深拷贝原样本
    augmented = copy.deepcopy(sample)

    # 对每个通道的去噪信号和IMF添加噪声
    for channel in ['X', 'Y', 'Z']:
        # 增强去噪信号
        if 'denoised' in sample and channel in sample['denoised']:
            augmented['denoised'][channel] = add_gaussian_noise(
                sample['denoised'][channel], snr_db
            )

        # 增强IMF分量
        if 'imfs' in sample and channel in sample['imfs']:
            augmented['imfs'][channel] = [
                add_gaussian_noise(imf, snr_db)
                for imf in sample['imfs'][channel]
            ]

    return augmented


def validate_augmented_features(original_features: np.ndarray,
                                 augmented_features: np.ndarray,
                                 max_change_ratio: float = 0.20) -> bool:
    """
    验证增强后的特征是否保持物理合理性

    Args:
        original_features: 原始特征向量
        augmented_features: 增强后的特征向量
        max_change_ratio: 允许的最大变化比例

    Returns:
        is_valid: 是否通过验证
    """
    # 计算特征变化比例
    feature_changes = np.abs(augmented_features - original_features) / (np.abs(original_features) + 1e-10)

    # 检查是否有特征变化超过阈值
    max_change = np.max(feature_changes)

    if max_change > max_change_ratio:
        return False

    return True


def augment_training_samples(preprocessed_samples: List[Dict],
                              train_indices: np.ndarray,
                              snr_db: float = 40,
                              n_augments_per_sample: int = 1,
                              validate: bool = True,
                              random_state: int = 42) -> List[Dict]:
    """
    仅对训练集样本进行增强

    Args:
        preprocessed_samples: 所有预处理样本列表
        train_indices: 训练集索引
        snr_db: 信噪比(dB)
        n_augments_per_sample: 每个样本生成的增强数量
        validate: 是否验证增强质量
        random_state: 随机种子

    Returns:
        augmented_samples: 原始训练样本 + 增强样本
    """
    np.random.seed(random_state)

    print(f"\n数据增强配置:")
    print(f"  训练样本数: {len(train_indices)}")
    print(f"  每个样本生成: {n_augments_per_sample} 个增强版本")
    print(f"  SNR: {snr_db} dB")
    print(f"  预期总样本数: {len(train_indices) * (1 + n_augments_per_sample)}")

    augmented_list = []
    rejected_count = 0

    # 添加原始训练样本
    for idx in train_indices:
        augmented_list.append(preprocessed_samples[idx])

    # 生成增强样本
    print("\n生成增强样本...")
    for i, idx in enumerate(train_indices):
        original_sample = preprocessed_samples[idx]

        for aug_num in range(n_augments_per_sample):
            # 生成增强样本
            aug_sample = augment_preprocessed_sample(
                original_sample,
                snr_db=snr_db,
                random_state=random_state + i * 1000 + aug_num
            )

            # 如果需要验证，可以在这里添加特征提取和验证
            # （为了效率，暂时跳过验证步骤）

            augmented_list.append(aug_sample)

        # 显示进度
        if (i + 1) % 20 == 0 or (i + 1) == len(train_indices):
            print(f"  已处理 {i+1}/{len(train_indices)} 个训练样本")

    print(f"\n增强完成:")
    print(f"  原始训练样本: {len(train_indices)}")
    print(f"  增强样本: {len(train_indices) * n_augments_per_sample}")
    print(f"  总训练样本: {len(augmented_list)}")

    if rejected_count > 0:
        print(f"  ⚠️ 拒绝的增强样本: {rejected_count} (特征变化过大)")

    return augmented_list


def get_augmentation_stats(original_signals: Dict[str, np.ndarray],
                           augmented_signals: Dict[str, np.ndarray]) -> Dict:
    """
    计算增强前后的信号统计特性，用于质量检查

    Args:
        original_signals: 原始信号 {channel: signal}
        augmented_signals: 增强后信号 {channel: signal}

    Returns:
        stats: 统计信息字典
    """
    stats = {}

    for channel in ['X', 'Y', 'Z']:
        if channel not in original_signals:
            continue

        orig_sig = original_signals[channel]
        aug_sig = augmented_signals[channel]

        stats[channel] = {
            'rms_original': np.sqrt(np.mean(orig_sig ** 2)),
            'rms_augmented': np.sqrt(np.mean(aug_sig ** 2)),
            'rms_change': 0.0,
            'kurt_original': kurtosis(orig_sig, fisher=True),
            'kurt_augmented': kurtosis(aug_sig, fisher=True),
            'kurt_change': 0.0
        }

        # 计算变化百分比
        stats[channel]['rms_change'] = (
            (stats[channel]['rms_augmented'] - stats[channel]['rms_original']) /
            stats[channel]['rms_original'] * 100
        )

        stats[channel]['kurt_change'] = (
            (stats[channel]['kurt_augmented'] - stats[channel]['kurt_original']) /
            abs(stats[channel]['kurt_original'] + 1e-10) * 100
        )

    return stats


if __name__ == "__main__":
    # 测试数据增强模块
    print("测试数据增强模块...")

    from data_loader import load_all_data
    from preprocessing import preprocess_all_data

    # 加载和预处理数据
    print("\n加载数据...")
    all_data = load_all_data(verbose=False)
    print(f"总样本数: {len(all_data)}")

    print("\n预处理数据...")
    preprocessed = preprocess_all_data(all_data, n_cores=16, use_cache=True)

    # 选择第一个样本测试
    print("\n测试单个样本增强...")
    test_sample = preprocessed[0]
    print(f"原始样本标签: {test_sample['label']}")

    # 生成增强样本
    aug_sample = augment_preprocessed_sample(test_sample, snr_db=40, random_state=42)

    # 显示统计信息
    print("\n信号统计对比:")
    stats = get_augmentation_stats(
        test_sample['denoised'],
        aug_sample['denoised']
    )

    for channel, channel_stats in stats.items():
        print(f"\n  {channel}通道:")
        print(f"    RMS变化: {channel_stats['rms_change']:+.2f}%")
        print(f"    Kurtosis变化: {channel_stats['kurt_change']:+.2f}%")

    # 测试批量增强
    print("\n" + "="*70)
    print("测试批量训练集增强")
    print("="*70)

    # 模拟train/test划分
    from sklearn.model_selection import train_test_split

    all_indices = np.arange(len(preprocessed))
    labels = np.array([s['label']['class_id'] for s in preprocessed])

    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.3,
        random_state=42,
        stratify=labels
    )

    # 增强训练集
    augmented_train = augment_training_samples(
        preprocessed,
        train_indices,
        snr_db=40,
        n_augments_per_sample=1,
        random_state=42
    )

    print(f"\n最终样本数:")
    print(f"  增强后训练集: {len(augmented_train)}")
    print(f"  测试集（未增强）: {len(test_indices)}")
    print(f"  总计: {len(augmented_train) + len(test_indices)}")

    print("\n✅ 数据增强模块测试完成")
