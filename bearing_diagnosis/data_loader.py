"""
Data loader module for bearing fault diagnosis
Handles CSV file reading, parsing, and label extraction
"""

import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from config import DATA_ROOT, LABEL_MAPPING, VOLTAGE_TO_G


def parse_folder_name(folder_name: str) -> Tuple[int, int]:
    """
    Parse folder name to extract RPM and sampling rate (Fs)

    Folder format: RPM_Fs_date_temperature
    Example: "6000_6000_2025_08_12_33.7"

    Args:
        folder_name: Folder name string

    Returns:
        Tuple of (rpm, fs)
    """
    pattern = r'(\d+)_(\d+)_'
    match = re.search(pattern, folder_name)

    if match:
        rpm = int(match.group(1))
        fs = int(match.group(2))
        return rpm, fs
    else:
        raise ValueError(f"Cannot parse folder name: {folder_name}")


def extract_label_from_path(file_path: str) -> Tuple[str, str, int]:
    """
    Extract fault type and severity from file path

    Args:
        file_path: Full path to CSV file

    Returns:
        Tuple of (fault_type, severity, class_id)
    """
    path_parts = Path(file_path).parts

    # Find fault type
    fault_type = None
    severity = None

    if '正常' in path_parts:
        fault_type = '正常'
        severity = None
    elif '内圈' in path_parts:
        fault_type = '内圈'
    elif '外圈' in path_parts:
        fault_type = '外圈'
    elif '滚动体' in path_parts:
        fault_type = '滚动体'

    # Find severity (if not normal)
    if fault_type != '正常':
        if '轻度' in path_parts:
            severity = '轻度'
        elif '中度' in path_parts:
            severity = '中度'
        elif '重度' in path_parts:
            severity = '重度'

    # Get class ID
    class_id = LABEL_MAPPING.get((fault_type, severity))

    if class_id is None:
        raise ValueError(f"Cannot determine label for path: {file_path}")

    return fault_type, severity, class_id


def read_csv_file(file_path: str, target_columns: Dict[str, str] = None) -> Dict[str, np.ndarray]:
    """
    Read CSV file and convert voltage to acceleration

    CSV format:
        Row 1: Sampling,6000,Save start time,2025/8/12 15:49
        Row 2: ax+b,CH5(1.000000/0.000000),CH6(1.000000/0.000000),CH7(1.000000/0.000000)
        Row 3+: Time(s),CH5,CH6,CH7

    Args:
        file_path: Path to CSV file
        target_columns: Dictionary mapping axes to CSV columns (e.g., {'X': 'CH5', 'Y': 'CH6', 'Z': 'CH7'})
                       If None, uses TARGET_COLUMNS from config

    Returns:
        Dictionary with keys 'X', 'Y', 'Z' containing acceleration arrays (in g)
    """
    # Use default target columns if not provided
    if target_columns is None:
        from config import TARGET_COLUMNS
        target_columns = TARGET_COLUMNS

    # Read CSV, skip first 2 rows of metadata
    df = pd.read_csv(file_path, skiprows=2)

    # Validate columns exist
    for axis, col_name in target_columns.items():
        if col_name not in df.columns:
            raise ValueError(f"Column '{col_name}' not found in {file_path}. Available columns: {list(df.columns)}")

    # Extract channel data and convert to acceleration (g)
    # CSV data is in voltage (V), divide by 0.1 to get acceleration (g)
    data_dict = {
        'X': df[target_columns['X']].values / VOLTAGE_TO_G,
        'Y': df[target_columns['Y']].values / VOLTAGE_TO_G,
        'Z': df[target_columns['Z']].values / VOLTAGE_TO_G,
        'Time': df['Time(s)'].values
    }

    return data_dict


def load_all_data(data_root: str = None, verbose: bool = True) -> List[Tuple[Dict, Dict, Dict]]:
    """
    Load all data from the data directory

    Args:
        data_root: Root directory of data (default: from config)
        verbose: Print progress information

    Returns:
        List of tuples: (data_dict, label_dict, metadata_dict)
        - data_dict: {'X': array, 'Y': array, 'Z': array, 'Time': array}
        - label_dict: {'fault_type': str, 'severity': str, 'class_id': int, 'class_name': str}
        - metadata_dict: {'rpm': int, 'fs': int, 'folder': str, 'file': str, 'path': str}
    """
    if data_root is None:
        data_root = DATA_ROOT

    all_data = []
    file_count = 0

    # Walk through all directories
    for root, dirs, files in os.walk(data_root):
        # Find CSV files
        csv_files = [f for f in files if f.endswith('.csv') and f.startswith('VK')]

        if csv_files:
            # Parse folder name to get RPM and Fs
            folder_name = os.path.basename(root)
            try:
                rpm, fs = parse_folder_name(folder_name)
            except ValueError:
                # Skip folders that don't match the pattern
                continue

            for csv_file in csv_files:
                file_path = os.path.join(root, csv_file)

                try:
                    # Extract label from path
                    fault_type, severity, class_id = extract_label_from_path(file_path)

                    # Read CSV data
                    data_dict = read_csv_file(file_path)

                    # Prepare label dictionary
                    if severity is None:
                        class_name = fault_type
                    else:
                        class_name = f"{fault_type}-{severity}"

                    label_dict = {
                        'fault_type': fault_type,
                        'severity': severity,
                        'class_id': class_id,
                        'class_name': class_name
                    }

                    # Prepare metadata dictionary
                    metadata_dict = {
                        'rpm': rpm,
                        'fs': fs,
                        'folder': folder_name,
                        'file': csv_file,
                        'path': file_path
                    }

                    all_data.append((data_dict, label_dict, metadata_dict))
                    file_count += 1

                    if verbose and file_count % 10 == 0:
                        print(f"Loaded {file_count} files... (Latest: {class_name}, RPM={rpm}, Fs={fs})")

                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
                    continue

    if verbose:
        print(f"\nTotal files loaded: {file_count}")
        print(f"Total samples: {len(all_data)}")

        # Print class distribution
        class_counts = {}
        for _, label_dict, _ in all_data:
            class_name = label_dict['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        print("\nClass distribution:")
        for class_name, count in sorted(class_counts.items()):
            print(f"  {class_name}: {count} samples")

    return all_data


def find_sample_by_label(all_data: List, class_id: int) -> Tuple[Dict, Dict, Dict]:
    """
    Find a sample by class ID

    Args:
        all_data: List of (data_dict, label_dict, metadata_dict)
        class_id: Class ID to search for

    Returns:
        First matching sample tuple
    """
    for data_dict, label_dict, metadata_dict in all_data:
        if label_dict['class_id'] == class_id:
            return data_dict, label_dict, metadata_dict

    raise ValueError(f"No sample found with class_id={class_id}")


if __name__ == "__main__":
    # Test the data loader
    print("Testing data loader...")
    all_data = load_all_data(verbose=True)

    # Test finding samples
    print("\n" + "="*50)
    print("Testing sample retrieval:")

    # Find normal sample
    normal_data, normal_label, normal_meta = find_sample_by_label(all_data, class_id=0)
    print(f"\nNormal sample:")
    print(f"  Class: {normal_label['class_name']}")
    print(f"  RPM: {normal_meta['rpm']}, Fs: {normal_meta['fs']}")
    print(f"  File: {normal_meta['file']}")
    print(f"  Data shape (X): {normal_data['X'].shape}")
    print(f"  Data range (X): [{normal_data['X'].min():.4f}, {normal_data['X'].max():.4f}] g")

    # Find rolling element severe fault
    rolling_data, rolling_label, rolling_meta = find_sample_by_label(all_data, class_id=9)
    print(f"\nRolling element severe fault sample:")
    print(f"  Class: {rolling_label['class_name']}")
    print(f"  RPM: {rolling_meta['rpm']}, Fs: {rolling_meta['fs']}")
    print(f"  File: {rolling_meta['file']}")
    print(f"  Data shape (X): {rolling_data['X'].shape}")
    print(f"  Data range (X): [{rolling_data['X'].min():.4f}, {rolling_data['X'].max():.4f}] g")
