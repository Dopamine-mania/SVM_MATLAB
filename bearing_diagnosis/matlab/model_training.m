function training_results = model_training(feature_data, cfg)
% MODEL_TRAINING Train SVM classifiers for all 7 channel combinations
%
% DESCRIPTION:
%   Trains SVM classifiers with RBF kernel for all 7 channel combinations:
%       X, Y, Z (single channels - 20 features each)
%       XY, XZ, YZ (dual channels - 40 features each)
%       XYZ (triple channel - 60 features)
%
%   Pipeline for each combination:
%       1. Train-test split (70-30, stratified)
%       2. Feature standardization (z-score normalization)
%       3. SVM training with fitcsvm() (RBF kernel)
%       4. Evaluation on train and test sets
%       5. Confusion matrix and classification metrics
%
% INPUTS:
%   feature_data - Struct from feature_extraction() with fields:
%       .features - Struct with X, Y, Z, XY, XZ, YZ, XYZ feature matrices
%       .labels - (n_samples × 1) class labels (0-9)
%   cfg - Configuration struct from config()
%
% OUTPUTS:
%   training_results - Struct with fields for each combination:
%       .<combination> - Struct with fields:
%           .model - Trained SVM model (CompactClassificationSVM)
%           .scaler_mu - Mean values for standardization (1 × n_features)
%           .scaler_sigma - Std values for standardization (1 × n_features)
%           .train_accuracy - Training set accuracy (0-1)
%           .test_accuracy - Test set accuracy (0-1)
%           .confusion_matrix - (10 × 10) confusion matrix
%           .y_test - True test labels
%           .y_test_pred - Predicted test labels
%       .best_combo - Name of best combination (by test accuracy)
%       .best_accuracy - Best test accuracy achieved
%
% REQUIREMENTS:
%   - MATLAB R2022b+ Statistics and Machine Learning Toolbox
%
% EXAMPLE:
%   cfg = config();
%   % ... load, preprocess, extract features ...
%   training_results = model_training(feature_data, cfg);
%   fprintf('Best: %s (%.2f%%)\n', training_results.best_combo, ...
%       training_results.best_accuracy * 100);
%
% Author: AI Mechanic Bearing Diagnosis System
% Date: 2025-12-27

    fprintf('\n');
    fprintf('======================================================================\n');
    fprintf('Training SVM classifiers for all channel combinations\n');
    fprintf('======================================================================\n');

    combinations = {'X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ'};
    training_results = struct();

    % Train for each combination
    for i = 1:length(combinations)
        combo = combinations{i};
        features = feature_data.features.(combo);
        labels = feature_data.labels;

        % Apply feature selection for XYZ combination (Phase 2 optimization)
        if strcmp(combo, 'XYZ') && cfg.USE_FEATURE_SELECTION
            fprintf('\nApplying RF K=30 feature selection for XYZ...\n');
            fprintf('  Original features: %d → Selected: %d\n', size(features, 2), cfg.FEATURE_SELECTION_K);
            features = features(:, cfg.RF_SELECTED_INDICES);
        end

        fprintf('\nTraining SVM for %s combination...\n', combo);
        fprintf('  Feature dimensions: (%d, %d)\n', size(features, 1), size(features, 2));
        fprintf('  Kernel: %s, C: %.1f, gamma: %.4f\n', cfg.SVM_KERNEL, cfg.SVM_C, cfg.SVM_GAMMA);

        % Train-test split (stratified 70-30)
        rng(cfg.RANDOM_SEED);  % Set random seed for reproducibility
        cv = cvpartition(labels, 'HoldOut', cfg.TRAIN_TEST_SPLIT);

        X_train = features(training(cv), :);
        X_test = features(test(cv), :);
        y_train = labels(training(cv));
        y_test = labels(test(cv));

        fprintf('  Train samples: %d, Test samples: %d\n', length(y_train), length(y_test));

        % Standardize features (z-score normalization)
        [X_train_scaled, mu, sigma] = zscore(X_train);
        X_test_scaled = (X_test - mu) ./ sigma;  % Use train statistics

        % Calculate KernelScale from gamma
        % MATLAB: K(x,y) = exp(-||x-y||^2 / (2*sigma^2)), sigma = KernelScale
        % sklearn: K(x,y) = exp(-gamma * ||x-y||^2), gamma = 1/(2*sigma^2)
        % Therefore: sigma = 1 / sqrt(2*gamma)
        if isnumeric(cfg.SVM_GAMMA)
            kernel_scale = 1 / sqrt(2 * cfg.SVM_GAMMA);
            fprintf('  KernelScale: %.4f (from gamma=%.4f)\n', kernel_scale, cfg.SVM_GAMMA);
        else
            kernel_scale = 'auto';
            fprintf('  KernelScale: auto\n');
        end

        % Train SVM with RBF kernel
        fprintf('  Training SVM...\n');
        SVMModel = fitcsvm(X_train_scaled, y_train, ...
            'KernelFunction', cfg.SVM_KERNEL, ...
            'BoxConstraint', cfg.SVM_C, ...
            'KernelScale', kernel_scale, ...
            'Standardize', false);  % Already standardized

        % Note: For multi-class, MATLAB automatically uses one-vs-one approach
        % Convert to multi-class if not already
        if ~isa(SVMModel, 'ClassificationPartitionedModel')
            try
                % Attempt to train multi-class (10 classes) SVM
                % MATLAB fitcsvm() handles binary classification natively
                % For multi-class, we use fitcecoc() (Error-Correcting Output Codes)
                template = templateSVM('KernelFunction', cfg.SVM_KERNEL, ...
                    'BoxConstraint', cfg.SVM_C, ...
                    'KernelScale', kernel_scale, ...
                    'Standardize', false);

                SVMModel = fitcecoc(X_train_scaled, y_train, ...
                    'Learners', template, ...
                    'Coding', 'onevsone');  % One-vs-one for 10-class

            catch ME
                warning('fitcecoc failed: %s. Using fitcsvm with predict.', ME.message);
                % Fallback: fitcsvm with default multi-class handling
            end
        end

        % Predict on train set
        y_train_pred = predict(SVMModel, X_train_scaled);
        train_acc = sum(y_train == y_train_pred) / length(y_train);

        % Predict on test set
        y_test_pred = predict(SVMModel, X_test_scaled);
        test_acc = sum(y_test == y_test_pred) / length(y_test);

        % Confusion matrix
        cm = confusionmat(y_test, y_test_pred);

        fprintf('  Train accuracy: %.2f%%\n', train_acc * 100);
        fprintf('  Test accuracy:  %.2f%%\n', test_acc * 100);

        % Store results
        training_results.(combo) = struct(...
            'model', SVMModel, ...
            'scaler_mu', mu, ...
            'scaler_sigma', sigma, ...
            'train_accuracy', train_acc, ...
            'test_accuracy', test_acc, ...
            'confusion_matrix', cm, ...
            'y_test', y_test, ...
            'y_test_pred', y_test_pred, ...
            'n_train', length(y_train), ...
            'n_test', length(y_test), ...
            'feature_dim', size(X_train, 2));
    end

    % Find best combination
    fprintf('\n');
    fprintf('======================================================================\n');
    fprintf('Training Summary\n');
    fprintf('======================================================================\n');
    fprintf('%-12s %-12s %-12s\n', 'Combination', 'Train Acc', 'Test Acc');
    fprintf('----------------------------------------------------------------------\n');

    best_acc = 0;
    best_combo = '';

    for i = 1:length(combinations)
        combo = combinations{i};
        train_acc = training_results.(combo).train_accuracy * 100;
        test_acc = training_results.(combo).test_accuracy * 100;

        fprintf('%-12s %11.2f%% %11.2f%%\n', combo, train_acc, test_acc);

        if training_results.(combo).test_accuracy > best_acc
            best_acc = training_results.(combo).test_accuracy;
            best_combo = combo;
        end
    end

    fprintf('\n');
    fprintf('======================================================================\n');
    fprintf('Best combination: %s (Test accuracy: %.2f%%)\n', best_combo, best_acc * 100);
    fprintf('======================================================================\n');

    % Store best information
    training_results.best_combo = best_combo;
    training_results.best_accuracy = best_acc;
end
