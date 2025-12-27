% Configuration parameters for bearing fault diagnosis system
% MATLAB implementation

function cfg = config()
    %% Data Configuration
    cfg.DATA_DIR = '../data';
    cfg.OUTPUT_DIR = '../outputs/phase1';
    cfg.MODEL_DIR = '../models';
    cfg.LOG_DIR = '../logs';
    
    % Multi-channel flexible mapping
    cfg.TARGET_COLUMNS = struct('X', 'CH5', 'Y', 'CH6', 'Z', 'CH7');
    
    %% Signal Processing Parameters
    % Wavelet denoising
    cfg.WAVELET = 'db4';
    cfg.WAVELET_LEVEL = 5;
    cfg.WAVELET_THRESHOLD_MODE = 'soft';
    
    % Signal truncation for speedup
    cfg.SIGNAL_DURATION = 3.0;  % seconds
    
    % Envelope spectrum
    cfg.ENVELOPE_LOWCUT = 2000;   % Hz
    cfg.ENVELOPE_HIGHCUT = 4000;  % Hz
    cfg.ENVELOPE_FILTER_ORDER = 4;
    
    %% Bearing Fault Frequency Parameters
    % Empirical coefficients (fr = shaft frequency)
    cfg.BEARING_COEFFICIENTS = struct(...
        'inner', 4.9, ...   % BPFI ≈ 4.9 × fr
        'outer', 3.1, ...   % BPFO ≈ 3.1 × fr
        'rolling', 2.0);    % BSF  ≈ 2.0 × fr
    
    %% Machine Learning Parameters
    cfg.SVM_KERNEL = 'rbf';          % 'linear' or 'rbf'
    cfg.SVM_C = 10.0;                % Regularization parameter
    cfg.SVM_GAMMA = 'auto';          % Kernel coefficient
    cfg.TRAIN_TEST_SPLIT = 0.3;      % 30% test, 70% train
    cfg.RANDOM_SEED = 42;
    
    %% Feature Extraction
    cfg.N_FEATURES_PER_CHANNEL = 20;  % 5 original + 5×3 wavelet details
    
    %% Class Names (10 classes)
    cfg.CLASS_NAMES = {
        'Normal',         % Class 0
        'Inner-Light',    % Class 1
        'Inner-Medium',   % Class 2
        'Inner-Severe',   % Class 3
        'Outer-Light',    % Class 4
        'Outer-Medium',   % Class 5
        'Outer-Severe',   % Class 6
        'Rolling-Light',  % Class 7
        'Rolling-Medium', % Class 8
        'Rolling-Severe'  % Class 9
    };
    
    %% Class ID Mapping (Chinese to English)
    cfg.CLASS_ID_MAP = containers.Map(...
        {'正常', '内圈-轻度', '内圈-中度', '内圈-重度', ...
         '外圈-轻度', '外圈-中度', '外圈-重度', ...
         '滚动体-轻度', '滚动体-中度', '滚动体-重度'}, ...
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    
    %% Create output directories
    if ~exist(cfg.OUTPUT_DIR, 'dir')
        mkdir(cfg.OUTPUT_DIR);
    end
    if ~exist(cfg.MODEL_DIR, 'dir')
        mkdir(cfg.MODEL_DIR);
    end
    if ~exist(cfg.LOG_DIR, 'dir')
        mkdir(cfg.LOG_DIR);
    end
end
