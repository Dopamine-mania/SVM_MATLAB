"""
Fault frequency calculation module for bearing fault diagnosis
Provides both empirical coefficient and parametric formula approaches
"""

import numpy as np
from typing import Dict
from config import BEARING_COEFFICIENTS


def calculate_fault_frequencies_default(rpm: float, coefficients: Dict[str, float] = None) -> Dict[str, float]:
    """
    Calculate bearing fault frequencies using empirical coefficients

    This is the default simplified approach using empirical multipliers:
    - Inner race fault: ~4.9 × shaft frequency
    - Outer race fault: ~3.1 × shaft frequency
    - Rolling element fault: ~2.0 × shaft frequency

    Args:
        rpm: Shaft rotational speed in revolutions per minute
        coefficients: Dictionary with 'inner', 'outer', 'rolling' coefficients
                     If None, uses BEARING_COEFFICIENTS from config

    Returns:
        Dictionary with fault frequencies in Hz:
        - 'shaft': Shaft rotation frequency (fr)
        - 'inner': Inner race fault frequency (BPFI ≈ 4.9fr)
        - 'outer': Outer race fault frequency (BPFO ≈ 3.1fr)
        - 'rolling': Rolling element fault frequency (BSF ≈ 2.0fr)

    Example:
        >>> freqs = calculate_fault_frequencies_default(rpm=600)
        >>> print(f"Shaft: {freqs['shaft']:.2f} Hz")
        Shaft: 10.00 Hz
        >>> print(f"Inner: {freqs['inner']:.2f} Hz")
        Inner: 49.00 Hz
    """
    if coefficients is None:
        coefficients = BEARING_COEFFICIENTS

    # Convert RPM to Hz (revolutions per second)
    fr = rpm / 60.0

    return {
        'shaft': fr,
        'inner': coefficients['inner'] * fr,
        'outer': coefficients['outer'] * fr,
        'rolling': coefficients['rolling'] * fr
    }


def calculate_fault_frequencies_parametric(
    rpm: float,
    Z: int,
    d: float,
    D: float,
    alpha: float
) -> Dict[str, float]:
    """
    Calculate bearing fault frequencies using parametric formulas

    This approach uses bearing geometry parameters for precise calculation:
    - BPFI = (Z/2) × fr × [1 + (d/D)cos(α)]
    - BPFO = (Z/2) × fr × [1 - (d/D)cos(α)]
    - BSF = (D/2d) × fr × [1 - ((d/D)cos(α))²]
    - FTF = (fr/2) × [1 - (d/D)cos(α)]

    Args:
        rpm: Shaft rotational speed in revolutions per minute
        Z: Number of rolling elements (balls/rollers)
        d: Rolling element diameter (mm)
        D: Pitch diameter (center-to-center distance of rolling elements) (mm)
        alpha: Contact angle in radians

    Returns:
        Dictionary with fault frequencies in Hz:
        - 'shaft': Shaft rotation frequency (fr)
        - 'inner': Ball Pass Frequency Inner race (BPFI)
        - 'outer': Ball Pass Frequency Outer race (BPFO)
        - 'rolling': Ball Spin Frequency (BSF)
        - 'cage': Fundamental Train Frequency (FTF)

    Example:
        >>> freqs = calculate_fault_frequencies_parametric(
        ...     rpm=600, Z=8, d=7.5, D=39.0, alpha=np.deg2rad(15)
        ... )
        >>> print(f"BPFI: {freqs['inner']:.2f} Hz")
        BPFI: 48.68 Hz
    """
    # Convert RPM to Hz
    fr = rpm / 60.0

    # Calculate diameter ratio
    d_over_D = d / D

    # Contact angle terms
    cos_alpha = np.cos(alpha)
    d_cos = d_over_D * cos_alpha

    # Fault frequencies
    BPFI = (Z / 2) * fr * (1 + d_cos)  # Inner race
    BPFO = (Z / 2) * fr * (1 - d_cos)  # Outer race
    BSF = (D / (2 * d)) * fr * (1 - d_cos ** 2)  # Rolling element
    FTF = (fr / 2) * (1 - d_cos)  # Cage/train

    return {
        'shaft': fr,
        'inner': BPFI,
        'outer': BPFO,
        'rolling': BSF,
        'cage': FTF
    }


def get_fault_frequencies_for_sample(metadata: Dict, use_parametric: bool = False, **kwargs) -> Dict[str, float]:
    """
    Get fault frequencies for a specific sample based on its metadata

    Args:
        metadata: Sample metadata dictionary (must contain 'rpm' key)
        use_parametric: If True, use parametric formulas (requires Z, d, D, alpha in kwargs)
                       If False, use empirical coefficients
        **kwargs: Additional parameters for parametric calculation (Z, d, D, alpha)

    Returns:
        Dictionary with fault frequencies in Hz

    Example:
        >>> metadata = {'rpm': 600, 'fs': 12000}
        >>> freqs = get_fault_frequencies_for_sample(metadata)
        >>> print(f"Inner fault: {freqs['inner']:.2f} Hz")
        Inner fault: 49.00 Hz
    """
    rpm = metadata.get('rpm', 600)  # Default 600 RPM if not specified

    if use_parametric:
        required_params = ['Z', 'd', 'D', 'alpha']
        missing = [p for p in required_params if p not in kwargs]
        if missing:
            raise ValueError(f"Parametric calculation requires: {missing}")
        return calculate_fault_frequencies_parametric(rpm, **kwargs)
    else:
        return calculate_fault_frequencies_default(rpm)


if __name__ == "__main__":
    # Test the fault frequency calculation functions
    print("="*70)
    print("Testing Fault Frequency Calculation Module")
    print("="*70)

    # Test 1: Empirical coefficients (default)
    print("\nTest 1: Empirical Coefficient Approach")
    print("-"*70)
    rpm_test = 600  # 600 RPM
    freqs_empirical = calculate_fault_frequencies_default(rpm_test)

    print(f"Shaft RPM: {rpm_test} RPM ({freqs_empirical['shaft']:.2f} Hz)")
    print(f"  Inner race fault (BPFI): {freqs_empirical['inner']:.2f} Hz (≈ 4.9 × fr)")
    print(f"  Outer race fault (BPFO): {freqs_empirical['outer']:.2f} Hz (≈ 3.1 × fr)")
    print(f"  Rolling element fault (BSF): {freqs_empirical['rolling']:.2f} Hz (≈ 2.0 × fr)")

    # Test 2: Parametric formulas
    print("\nTest 2: Parametric Formula Approach")
    print("-"*70)
    freqs_parametric = calculate_fault_frequencies_parametric(
        rpm=600,
        Z=8,           # 8 balls
        d=7.5,         # 7.5 mm ball diameter
        D=39.0,        # 39 mm pitch diameter
        alpha=np.deg2rad(15)  # 15° contact angle
    )

    print(f"Bearing geometry: Z=8, d=7.5mm, D=39mm, α=15°")
    print(f"  Shaft frequency (fr): {freqs_parametric['shaft']:.2f} Hz")
    print(f"  BPFI (inner): {freqs_parametric['inner']:.2f} Hz")
    print(f"  BPFO (outer): {freqs_parametric['outer']:.2f} Hz")
    print(f"  BSF (rolling): {freqs_parametric['rolling']:.2f} Hz")
    print(f"  FTF (cage): {freqs_parametric['cage']:.2f} Hz")

    # Test 3: Comparison
    print("\nTest 3: Comparison (Empirical vs Parametric)")
    print("-"*70)
    print(f"{'Fault Type':<15} {'Empirical':<12} {'Parametric':<12} {'Difference'}")
    print("-"*70)
    for fault_type in ['inner', 'outer', 'rolling']:
        emp = freqs_empirical[fault_type]
        param = freqs_parametric[fault_type]
        diff = abs(emp - param)
        print(f"{fault_type.capitalize():<15} {emp:>10.2f} Hz {param:>10.2f} Hz {diff:>8.2f} Hz")

    print("\n" + "="*70)
    print("All tests completed!")
    print("="*70)
