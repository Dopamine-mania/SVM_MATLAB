function feature_data = feature_extraction(preprocessed_data, cfg)
% FEATURE_EXTRACTION Extract statistical features from preprocessed signals
%
% DESCRIPTION:
%   Extracts 20 features per channel from original signal and IMFs:
%       - Original signal: mean, std, rms, peak, kurtosis (5 features)
%       - IMF1: mean, std, rms (3 features)
%       - IMF2: mean, std, rms (3 features)
%       - IMF3: mean, std, rms (3 features)
%       - Frequency domain: 3 spectral features
%       - Envelope: 3 envelope features
%   Total: 20 features per channel × 3 channels = 60 features for XYZ
%
% INPUTS:
%   preprocessed_data - Cell array of preprocessed sample structs
%   cfg - Configuration struct from config()
%
% OUTPUTS:
%   feature_data - Struct with fields:
%       .features - Struct with channel combination feature matrices:
%           .X - (n_samples × 20) features from X channel
%           .Y - (n_samples × 20) features from Y channel
%           .Z - (n_samples × 20) features from Z channel
%           .XY - (n_samples × 40) concatenated X and Y features
%           .XZ - (n_samples × 40) concatenated X and Z features
%           .YZ - (n_samples × 40) concatenated Y and Z features
%           .XYZ - (n_samples × 60) concatenated X, Y, and Z features
%       .labels - (n_samples × 1) class labels (0-9)
%       .n_samples - Number of samples
%       .feature_dim - Struct with feature dimensions for each combination
%
% EXAMPLE:
%   cfg = config();
%   all_data = data_loader('../数据', cfg);
%   preprocessed_data = preprocessing(all_data, cfg);
%   feature_data = feature_extraction(preprocessed_data, cfg);
%
% Author: AI Mechanic Bearing Diagnosis System
% Date: 2025-12-27

    n_samples = length(preprocessed_data);
    fprintf('\nExtracting features from %d samples...\n', n_samples);

    % Initialize feature matrices (n_samples × 20 features per channel)
    features_X = zeros(n_samples, 20);
    features_Y = zeros(n_samples, 20);
    features_Z = zeros(n_samples, 20);
    labels = zeros(n_samples, 1);

    % Extract features for each sample
    for i = 1:n_samples
        sample = preprocessed_data{i};

        % Extract features for each channel
        features_X(i, :) = extract_single_channel_features(sample, 'X');
        features_Y(i, :) = extract_single_channel_features(sample, 'Y');
        features_Z(i, :) = extract_single_channel_features(sample, 'Z');

        % Store label
        labels(i) = sample.label.class_id;

        % Progress indicator (every 20 samples)
        if mod(i, 20) == 0
            fprintf('  Extracted features from %d samples\n', i);
        end
    end

    % Create multi-channel combinations
    feature_data = struct();
    feature_data.features = struct();
    feature_data.features.X = features_X;
    feature_data.features.Y = features_Y;
    feature_data.features.Z = features_Z;
    feature_data.features.XY = [features_X, features_Y];   % 40 features
    feature_data.features.XZ = [features_X, features_Z];   % 40 features
    feature_data.features.YZ = [features_Y, features_Z];   % 40 features
    feature_data.features.XYZ = [features_X, features_Y, features_Z];  % 60 features

    feature_data.labels = labels;
    feature_data.n_samples = n_samples;

    % Store feature dimensions
    feature_data.feature_dim = struct();
    feature_data.feature_dim.X = size(features_X, 2);
    feature_data.feature_dim.Y = size(features_Y, 2);
    feature_data.feature_dim.Z = size(features_Z, 2);
    feature_data.feature_dim.XY = size(feature_data.features.XY, 2);
    feature_data.feature_dim.XZ = size(feature_data.features.XZ, 2);
    feature_data.feature_dim.YZ = size(feature_data.features.YZ, 2);
    feature_data.feature_dim.XYZ = size(feature_data.features.XYZ, 2);

    fprintf('\nFeature extraction completed!\n');
    fprintf('Total samples: %d\n', n_samples);
    fprintf('Feature dimensions:\n');
    fprintf('  X: %d features\n', feature_data.feature_dim.X);
    fprintf('  Y: %d features\n', feature_data.feature_dim.Y);
    fprintf('  Z: %d features\n', feature_data.feature_dim.Z);
    fprintf('  XY: %d features\n', feature_data.feature_dim.XY);
    fprintf('  XZ: %d features\n', feature_data.feature_dim.XZ);
    fprintf('  YZ: %d features\n', feature_data.feature_dim.YZ);
    fprintf('  XYZ: %d features\n', feature_data.feature_dim.XYZ);
end


function features = extract_single_channel_features(sample, channel)
% Extract 20 features from a single channel
%
% INPUTS:
%   sample - Preprocessed sample struct
%   channel - 'X', 'Y', or 'Z'
%
% OUTPUTS:
%   features - (1 × 20) feature vector

    % Get signals for this channel
    if strcmp(channel, 'X')
        denoised = sample.denoised_x;
        imf1 = sample.imf1_x;
        imf2 = sample.imf2_x;
        imf3 = sample.imf3_x;
    elseif strcmp(channel, 'Y')
        denoised = sample.denoised_y;
        imf1 = sample.imf1_y;
        imf2 = sample.imf2_y;
        imf3 = sample.imf3_y;
    elseif strcmp(channel, 'Z')
        denoised = sample.denoised_z;
        imf1 = sample.imf1_z;
        imf2 = sample.imf2_z;
        imf3 = sample.imf3_z;
    else
        error('Invalid channel: %s (must be X, Y, or Z)', channel);
    end

    % Initialize feature vector (20 features total)
    features = zeros(1, 20);
    idx = 1;

    % ===== Original signal features (5 features) =====
    features(idx) = mean(denoised);         % Mean
    idx = idx + 1;
    features(idx) = std(denoised);          % Standard deviation
    idx = idx + 1;
    features(idx) = rms(denoised);          % RMS (root mean square)
    idx = idx + 1;
    features(idx) = max(abs(denoised));     % Peak value
    idx = idx + 1;
    features(idx) = kurtosis(denoised);     % Kurtosis (4th moment)
    idx = idx + 1;

    % ===== IMF1 features (3 features) =====
    features(idx) = mean(imf1);
    idx = idx + 1;
    features(idx) = std(imf1);
    idx = idx + 1;
    features(idx) = rms(imf1);
    idx = idx + 1;

    % ===== IMF2 features (3 features) =====
    features(idx) = mean(imf2);
    idx = idx + 1;
    features(idx) = std(imf2);
    idx = idx + 1;
    features(idx) = rms(imf2);
    idx = idx + 1;

    % ===== IMF3 features (3 features) =====
    features(idx) = mean(imf3);
    idx = idx + 1;
    features(idx) = std(imf3);
    idx = idx + 1;
    features(idx) = rms(imf3);
    idx = idx + 1;

    % ===== Frequency domain features (3 features) =====
    % Compute FFT
    fft_signal = fft(denoised);
    power_spectrum = abs(fft_signal).^2;
    power_spectrum = power_spectrum(1:floor(length(power_spectrum)/2));  % One-sided

    % Peak frequency
    [~, peak_idx] = max(power_spectrum);
    features(idx) = peak_idx;  % Index of peak frequency
    idx = idx + 1;

    % Spectral energy
    features(idx) = sum(power_spectrum);
    idx = idx + 1;

    % Spectral entropy
    prob = power_spectrum / sum(power_spectrum);
    prob = prob(prob > 0);  % Remove zeros
    features(idx) = -sum(prob .* log(prob));  % Shannon entropy
    idx = idx + 1;

    % ===== Envelope features (3 features) =====
    % Compute envelope using Hilbert transform
    envelope = abs(hilbert(denoised));

    features(idx) = mean(envelope);
    idx = idx + 1;
    features(idx) = std(envelope);
    idx = idx + 1;
    features(idx) = rms(envelope);
    % idx = idx + 1;  % Final index = 20
end
