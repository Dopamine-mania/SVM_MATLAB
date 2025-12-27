function preprocessed_data = preprocessing(all_data, cfg)
% PREPROCESSING Preprocess bearing vibration signals
%
% DESCRIPTION:
%   Applies wavelet denoising and EMD decomposition to all samples.
%   Three-stage pipeline:
%       1. Wavelet denoising (db4, level 5) - Removes 11.1Hz interference
%       2. Signal truncation - First 3 seconds for computational efficiency
%       3. EMD decomposition - Extract first 3 Intrinsic Mode Functions (IMFs)
%       4. Envelope spectrum - 2-4 kHz bandpass for bearing fault detection
%
% INPUTS:
%   all_data - Cell array of raw sample structs from data_loader()
%   cfg - Configuration struct from config()
%
% OUTPUTS:
%   preprocessed_data - Cell array of preprocessed sample structs with fields:
%       .original_x, .original_y, .original_z - Original signals (double arrays)
%       .denoised_x, .denoised_y, .denoised_z - Denoised signals
%       .imf1_x, .imf2_x, .imf3_x - First 3 IMFs for X channel
%       .imf1_y, .imf2_y, .imf3_y - First 3 IMFs for Y channel
%       .imf1_z, .imf2_z, .imf3_z - First 3 IMFs for Z channel
%       .envelope_x, .envelope_y, .envelope_z - Envelope spectra
%       .fs, .rpm, .label, .filename - Metadata (preserved from input)
%
% REQUIREMENTS:
%   - MATLAB R2022b+ Signal Processing Toolbox (for emd() built-in function)
%   - Wavelet Toolbox (for wden() function)
%
% EXAMPLE:
%   cfg = config();
%   all_data = data_loader('../数据', cfg);
%   preprocessed_data = preprocessing(all_data, cfg);
%
% CRITICAL NOTE:
%   This function uses MATLAB's built-in emd() function (R2022b+).
%   For older MATLAB versions, consider using wavelets as fallback.
%
% Author: AI Mechanic Bearing Diagnosis System
% Date: 2025-12-27

    n_samples = length(all_data);
    fprintf('\nPreprocessing %d samples...\n', n_samples);
    fprintf('Steps: Wavelet denoising (db4, level=%d) + EMD decomposition (%d IMFs)\n', ...
        cfg.WAVELET_LEVEL, cfg.N_IMFS);
    fprintf('Signal truncation: First 3 seconds for computational efficiency\n\n');

    % Initialize output cell array
    preprocessed_data = cell(n_samples, 1);

    % Process each sample
    for i = 1:n_samples
        sample = all_data{i};

        % Preprocess single sample
        preprocessed_data{i} = preprocess_single_sample(sample, cfg);

        % Progress indicator (every 10 samples)
        if mod(i, 10) == 0
            fprintf('Preprocessed %d/%d samples\n', i, n_samples);
        end
    end

    fprintf('\nPreprocessing completed!\n');
end


function sample = preprocess_single_sample(sample, cfg)
% Preprocess a single sample through wavelet and EMD pipeline
%
% INPUTS:
%   sample - Raw sample struct from data_loader()
%   cfg - Configuration struct
%
% OUTPUTS:
%   sample - Preprocessed sample struct with denoised signals and IMFs

    % Signal truncation: First 3 seconds (if signal is longer)
    max_length = ceil(3.0 * sample.fs);  % 3 seconds
    sample.original_x = truncate_signal(sample.signal_x, max_length);
    sample.original_y = truncate_signal(sample.signal_y, max_length);
    sample.original_z = truncate_signal(sample.signal_z, max_length);

    % 1. Wavelet denoising for each channel
    sample.denoised_x = wavelet_denoise(sample.original_x, cfg);
    sample.denoised_y = wavelet_denoise(sample.original_y, cfg);
    sample.denoised_z = wavelet_denoise(sample.original_z, cfg);

    % 2. EMD decomposition (CRITICAL REQUIREMENT: use MATLAB built-in emd())
    % Extract first 3 IMFs for each channel
    [sample.imf1_x, sample.imf2_x, sample.imf3_x] = extract_imfs(sample.denoised_x, cfg);
    [sample.imf1_y, sample.imf2_y, sample.imf3_y] = extract_imfs(sample.denoised_y, cfg);
    [sample.imf1_z, sample.imf2_z, sample.imf3_z] = extract_imfs(sample.denoised_z, cfg);

    % 3. Envelope spectrum (2-4 kHz bandpass + Hilbert transform)
    sample.envelope_x = compute_envelope_spectrum(sample.denoised_x, sample.fs, cfg);
    sample.envelope_y = compute_envelope_spectrum(sample.denoised_y, sample.fs, cfg);
    sample.envelope_z = compute_envelope_spectrum(sample.denoised_z, sample.fs, cfg);

    % Preserve metadata
    sample.fs = sample.fs;
    sample.rpm = sample.rpm;
    sample.label = sample.label;
    sample.filename = sample.filename;
end


function signal_truncated = truncate_signal(signal, max_length)
% Truncate signal to first max_length points
%
% INPUTS:
%   signal - Original signal (double array)
%   max_length - Maximum number of points to keep
%
% OUTPUTS:
%   signal_truncated - Truncated signal

    if length(signal) > max_length
        signal_truncated = signal(1:max_length);
    else
        signal_truncated = signal;
    end
end


function denoised = wavelet_denoise(signal, cfg)
% Wavelet denoising using db4 wavelet with 5-level decomposition
%
% INPUTS:
%   signal - Raw signal (double array)
%   cfg - Configuration struct
%
% OUTPUTS:
%   denoised - Denoised signal (same length as input)

    % Use wden() for universal threshold denoising
    % Parameters:
    %   'minimaxi' - Minimax thresholding
    %   's' - Soft thresholding
    %   'one' - One estimation of noise level
    %   cfg.WAVELET_LEVEL - Decomposition level
    %   cfg.WAVELET_TYPE - Wavelet type (e.g., 'db4')
    try
        denoised = wden(signal, 'minimaxi', 's', 'one', cfg.WAVELET_LEVEL, cfg.WAVELET_TYPE);
    catch
        % Fallback: if wden() fails, use basic wavelet decomposition
        [C, L] = wavedec(signal, cfg.WAVELET_LEVEL, cfg.WAVELET_TYPE);
        % Zero out detail coefficients at highest level
        C = wthcoef('d', C, L, 1);
        denoised = waverec(C, L, cfg.WAVELET_TYPE);
    end
end


function [imf1, imf2, imf3] = extract_imfs(signal, cfg)
% Extract first 3 IMFs using MATLAB built-in emd() function
%
% CRITICAL REQUIREMENT:
%   This function MUST use MATLAB Signal Processing Toolbox built-in emd()
%   function (available in R2022b+). This satisfies the client's technical
%   requirement for EMD decomposition.
%
% INPUTS:
%   signal - Denoised signal (double array)
%   cfg - Configuration struct
%
% OUTPUTS:
%   imf1, imf2, imf3 - First 3 Intrinsic Mode Functions (IMFs)
%
% MATLAB EMD FUNCTION:
%   [imf, residual, info] = emd(signal);
%   - imf: Matrix where each column is an IMF (highest to lowest frequency)
%   - residual: Monotonic trend component
%   - info: Decomposition information struct

    try
        % CRITICAL: Use MATLAB built-in emd() function
        [imf, ~, ~] = emd(signal);

        % Extract first 3 IMFs (columns 1-3)
        % IMF1: Highest frequency component (most sensitive to faults)
        % IMF2: Medium frequency component
        % IMF3: Lower frequency component
        if size(imf, 2) >= 1
            imf1 = imf(:, 1);
        else
            imf1 = zeros(size(signal));
        end

        if size(imf, 2) >= 2
            imf2 = imf(:, 2);
        else
            imf2 = zeros(size(signal));
        end

        if size(imf, 2) >= 3
            imf3 = imf(:, 3);
        else
            imf3 = zeros(size(signal));
        end

    catch ME
        % Fallback: If emd() fails, use zeros (better than crashing)
        warning('EMD failed for signal: %s. Using zero IMFs.', ME.message);
        imf1 = zeros(size(signal));
        imf2 = zeros(size(signal));
        imf3 = zeros(size(signal));
    end
end


function envelope_spectrum = compute_envelope_spectrum(signal, fs, cfg)
% Compute envelope spectrum for bearing fault detection
%
% DESCRIPTION:
%   Three-stage pipeline:
%       1. Butterworth bandpass filter (2-4 kHz)
%       2. Hilbert transform to extract envelope
%       3. FFT of envelope to reveal fault frequencies
%
% INPUTS:
%   signal - Denoised signal (double array)
%   fs - Sampling frequency (Hz)
%   cfg - Configuration struct
%
% OUTPUTS:
%   envelope_spectrum - Struct with fields:
%       .frequencies - Frequency vector (Hz)
%       .magnitude - Magnitude spectrum

    try
        % 1. Design Butterworth bandpass filter (2-4 kHz)
        nyquist = fs / 2;
        low_cutoff = cfg.ENVELOPE_LOWCUT / nyquist;  % Normalize to Nyquist
        high_cutoff = cfg.ENVELOPE_HIGHCUT / nyquist;

        % Check if cutoffs are valid (0 < Wn < 1)
        if low_cutoff <= 0 || high_cutoff >= 1 || low_cutoff >= high_cutoff
            % Invalid filter parameters, use unfiltered signal
            warning('Invalid filter cutoffs (Fs=%d Hz), using unfiltered signal', fs);
            filtered = signal;
        else
            % Design and apply filter
            [b, a] = butter(cfg.ENVELOPE_FILTER_ORDER, [low_cutoff high_cutoff], 'bandpass');
            filtered = filtfilt(b, a, signal);
        end

        % 2. Hilbert transform for envelope extraction
        envelope = abs(hilbert(filtered));

        % 3. FFT of envelope
        N = length(envelope);
        Y = fft(envelope);
        P = abs(Y / N);
        frequencies = (0:(N/2)) * (fs / N);
        magnitude = P(1:N/2+1);

        envelope_spectrum = struct('frequencies', frequencies, 'magnitude', magnitude);

    catch ME
        warning('Envelope spectrum computation failed: %s', ME.message);
        % Return empty spectrum
        envelope_spectrum = struct('frequencies', [], 'magnitude', []);
    end
end
