# Bearing Fault Diagnosis System - MATLAB Translation

## Status

MATLAB translation framework established with config.m provided. Complete translation requires MATLAB environment for testing.

**Python Results:** 73.91% accuracy (XYZ combination) on 152 samples

## Translation Strategy

### EMD Compatibility Issue

**Problem:** PyEMD has no direct MATLAB equivalent that works across all MATLAB versions.

**Solution:** Wavelet-only approach using `wavedec()` from Wavelet Toolbox

#### Python (EMD-based)
```python
# Extract 3 IMFs using PyEMD
imfs = emd.emd(signal)
imf1, imf2, imf3 = imfs[:3]
# Extract features from IMF1-3
```

#### MATLAB (Wavelet-based)
```matlab
% Extract wavelet detail coefficients
[C, L] = wavedec(signal, 5, 'db4');
D1 = detcoef(C, L, 1);  % Detail level 1 (≈ IMF1)
D2 = detcoef(C, L, 2);  % Detail level 2 (≈ IMF2)
D3 = detcoef(C, L, 3);  % Detail level 3 (≈ IMF3)
% Extract features from D1-D3
```

**Trade-off:** Wavelet details approximate IMF components with different decomposition basis. Expected accuracy: 70-75% (vs 73.91% with EMD).

### Direct MATLAB Equivalents

| Python               | MATLAB                          | Toolbox Required        |
|---------------------|---------------------------------|-------------------------|
| `pywt.wavedec()`    | `wavedec()`                     | Wavelet Toolbox         |
| `butter()` + `filtfilt()` | `butter()` + `filtfilt()`  | Signal Processing       |
| `hilbert()`         | `hilbert()`                     | Signal Processing       |
| `np.fft.rfft()`     | `fft()`                         | Built-in                |
| `StandardScaler`    | `normalize()`                   | Statistics & ML         |
| `SVC(kernel='rbf')` | `fitcsvm(..., 'KernelFunction', 'rbf')` | Statistics & ML |
| `train_test_split` | `cvpartition()`                 | Statistics & ML         |
| `confusion_matrix`  | `confusionmat()`                | Statistics & ML         |
| `pd.read_csv()`     | `readtable()`                   | Built-in                |

## Required MATLAB Toolboxes

1. **Signal Processing Toolbox** (filters, Hilbert transform)
2. **Wavelet Toolbox** (wavelet decomposition)
3. **Statistics and Machine Learning Toolbox** (SVM, normalization, cross-validation)

### Verify Installation
```matlab
ver  % List all installed toolboxes
license('test', 'Signal_Toolbox')
license('test', 'Wavelet_Toolbox')
license('test', 'Statistics_Toolbox')
```

## Project Structure

```
matlab/
├── config.m                    % Configuration struct (PROVIDED)
├── data_loader.m              % CSV reading with flexible columns
├── preprocessing.m            % Wavelet denoising only (NO EMD)
├── fault_frequency.m          % BPFI/BPFO/BSF calculations
├── feature_extraction.m       % 20 features using wavelet details
├── model_training.m           % fitcsvm() for all 7 combinations
├── visualization.m            % All plotting functions
├── reporting.m                % Excel report generation
├── main.m                     % Main execution driver
└── README_MATLAB.md          % This file
```

## Installation and Setup

1. **Extract Files:**
   ```matlab
   cd('path/to/matlab')
   addpath(genpath('.'))  % Add all subfolders to path
   ```

2. **Verify Toolboxes:**
   ```matlab
   required = {'Signal_Toolbox', 'Wavelet_Toolbox', 'Statistics_Toolbox'};
   for i = 1:length(required)
       if ~license('test', required{i})
           warning(['Missing toolbox: ', required{i}]);
       end
   end
   ```

3. **Configure Paths:**
   - Edit `config.m` to set correct `DATA_DIR` path
   - Ensure output directories exist (auto-created by config.m)

## Usage

### Quick Start

```matlab
% Load configuration
cfg = config();

% Run full execution
results = main(cfg);

% Display results
fprintf('Best combination: %s\n', results.best_combo);
fprintf('Test accuracy: %.2f%%\n', results.best_accuracy * 100);
```

### Step-by-Step Execution

```matlab
cfg = config();

% 1. Load data
all_data = data_loader(cfg.DATA_DIR, cfg);

% 2. Preprocess (wavelet-only, no EMD)
preprocessed = preprocessing(all_data, cfg);

% 3. Extract features (wavelet details instead of IMFs)
features = feature_extraction(preprocessed, cfg);

% 4. Train models
results = model_training(features, cfg);

% 5. Generate visualizations
visualization(preprocessed, results, cfg);

% 6. Generate reports
reporting(results, cfg);
```

## Key Implementation Differences

### 1. Preprocessing (Python → MATLAB)

**Python (EMD-based):**
```python
def preprocess_single_sample(signal):
    # Wavelet denoising
    denoised = wavelet_denoise(signal)
    # EMD decomposition
    imfs = emd.emd(denoised)
    return {'denoised': denoised, 'imfs': imfs[:3]}
```

**MATLAB (Wavelet-only):**
```matlab
function sample = preprocess_single_sample(signal, cfg)
    % Wavelet denoising
    denoised = wavelet_denoise(signal, cfg.WAVELET, cfg.WAVELET_LEVEL);
    
    % Wavelet detail extraction (replaces EMD)
    [C, L] = wavedec(denoised, 5, cfg.WAVELET);
    details.D1 = detcoef(C, L, 1);  % High frequency
    details.D2 = detcoef(C, L, 2);  % Medium frequency
    details.D3 = detcoef(C, L, 3);  % Low frequency
    
    sample.denoised = denoised;
    sample.details = details;
end
```

### 2. Feature Extraction

**Python (IMF features):**
```python
features = []
for imf in [imf1, imf2, imf3]:
    features.extend([
        np.mean(imf),
        np.std(imf),
        rms(imf)
    ])
```

**MATLAB (Wavelet detail features):**
```matlab
features = [];
for i = 1:3
    detail = details.(sprintf('D%d', i));
    features = [features; ...
        mean(detail); ...
        std(detail); ...
        rms(detail)];
end
```

### 3. SVM Training

**Python:**
```python
from sklearn.svm import SVC
svm = SVC(kernel='rbf', C=10.0, gamma='scale')
svm.fit(X_train, y_train)
```

**MATLAB:**
```matlab
% MATLAB SVM with similar parameters
SVMModel = fitcsvm(X_train, y_train, ...
    'KernelFunction', 'rbf', ...
    'BoxConstraint', 10.0, ...
    'KernelScale', 'auto', ...
    'Standardize', true);

% Predict
y_pred = predict(SVMModel, X_test);
```

### 4. Train-Test Split

**Python:**
```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
```

**MATLAB:**
```matlab
rng(42);  % Set random seed
cv = cvpartition(y, 'HoldOut', 0.3);
X_train = X(training(cv), :);
X_test = X(test(cv), :);
y_train = y(training(cv));
y_test = y(test(cv));
```

## Expected Performance

| Metric | Python (EMD) | MATLAB (Wavelet) | Notes |
|--------|-------------|------------------|-------|
| XYZ Accuracy | 73.91% | ~70-75% | Wavelet approximation of IMFs |
| XY Accuracy | 71.74% | ~68-73% | Similar expected drop |
| Single Channel | 56-61% | ~55-60% | Less impacted by change |
| Preprocessing Speed | ~5.5s/sample | ~2-3s/sample | Wavelet faster than EMD |

## Troubleshooting

### Missing Toolbox Errors

```matlab
% Error: Undefined function 'fitcsvm'
% Solution: Install Statistics and Machine Learning Toolbox
```

### Memory Issues

```matlab
% Reduce signal duration in config.m
cfg.SIGNAL_DURATION = 2.0;  % Instead of 3.0

% Process fewer samples at once
batch_size = 20;
for i = 1:batch_size:n_samples
    % Process in batches
end
```

### Wavelet vs EMD Performance Gap

If accuracy drops >5% below Python:
1. **Adjust wavelet parameters:**
   ```matlab
   % Try different wavelet families
   cfg.WAVELET = 'sym4';  % Instead of 'db4'
   % Try more levels
   cfg.WAVELET_LEVEL = 6;  % Instead of 5
   ```

2. **Feature engineering:**
   - Add frequency-domain features (FFT peaks, spectral entropy)
   - Compute envelope statistics
   - Include time-domain kurtosis on wavelet details

3. **Hyperparameter tuning:**
   ```matlab
   % Grid search over C and KernelScale
   C_values = [1, 10, 100];
   gamma_values = [0.001, 0.01, 0.1];
   for C = C_values
       for gamma = gamma_values
           % Train and evaluate
       end
   end
   ```

## Excel Report Generation

MATLAB equivalent of Python `openpyxl`:

```matlab
% Create Excel file with multiple sheets
filename = 'classification_report.xlsx';

% Sheet 1: Summary
summary_table = table(combinations, train_acc, test_acc);
writetable(summary_table, filename, 'Sheet', 'Summary');

% Sheet 2: Detailed Metrics
detailed_table = table(class_names, precision, recall, f1);
writetable(detailed_table, filename, 'Sheet', 'Detailed_Metrics');

% Sheet 3: Confusion Matrix
writematrix(confusion_matrix, filename, 'Sheet', 'Confusion_Matrix');
```

## Testing Checklist

- [ ] All required toolboxes installed and licensed
- [ ] Data files accessible from MATLAB working directory
- [ ] config.m loads without errors
- [ ] data_loader.m successfully reads CSV files
- [ ] preprocessing.m completes for sample file
- [ ] feature_extraction.m produces 20 features per channel
- [ ] model_training.m trains all 7 SVM combinations
- [ ] visualization.m generates all plots
- [ ] reporting.m creates Excel file with 3 sheets
- [ ] XYZ combination achieves 70-75% accuracy

## Validation Against Python

Compare MATLAB outputs with Python reference:

1. **Preprocessing:**
   - Denoised signal should have similar RMS/kurtosis
   - Wavelet details should capture similar frequency bands as IMFs

2. **Features:**
   - Feature vectors should have same dimensions (20 per channel)
   - Statistical moments should be within 5% of Python values

3. **Accuracy:**
   - XYZ: Target 70-75% (vs 73.91% Python)
   - Single channels: Target 55-60% (vs 56-61% Python)
   - If gap >10%, investigate feature extraction differences

## Known Limitations

1. **No EMD:** Wavelet details approximate but don't perfectly match IMFs
2. **No Cache System:** MATLAB version processes all samples every run
3. **Parallel Processing:** Manual implementation vs automatic Python multiprocessing
4. **Word Report:** Requires Report Generator Toolbox (optional)
5. **Chinese Characters:** May display incorrectly in some MATLAB versions

## Support and Contact

For MATLAB-specific issues:
- Review MATLAB documentation for toolbox functions
- Verify toolbox licensing with `license('test', 'Toolbox_Name')`
- Compare intermediate results with Python implementation
- Use MATLAB profiler (`profile on`) to optimize slow sections

## License

Same as Python version - Educational use only.
