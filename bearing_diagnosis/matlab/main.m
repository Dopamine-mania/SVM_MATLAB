% Main execution script for bearing fault diagnosis system
% MATLAB implementation with wavelet-only approach (no EMD)

function results = main(cfg)
    % Main bearing fault diagnosis execution
    %
    % Args:
    %   cfg: Configuration struct from config()
    %
    % Returns:
    %   results: Struct with training results and best combination
    
    if nargin < 1
        cfg = config();
    end
    
    fprintf('\n%s\n', repmat('=', 1, 80));
    fprintf('BEARING FAULT DIAGNOSIS - MATLAB IMPLEMENTATION\n');
    fprintf('%s\n', repmat('=', 1, 80));
    fprintf('Start time: %s\n', datestr(now));
    fprintf('%s\n\n', repmat('=', 1, 80));
    
    tic;  % Start timer
    
    %% Step 1: Load all data
    fprintf('Step 1: Loading data from %s...\n', cfg.DATA_DIR);
    step_start = tic;
    all_data = data_loader(cfg.DATA_DIR, cfg);
    fprintf('Loaded %d samples\n', length(all_data));
    fprintf('Step 1 completed in %.2fs\n\n', toc(step_start));
    
    %% Step 2: Preprocessing (Wavelet-only, NO EMD)
    fprintf('%s\n', repmat('=', 1, 80));
    fprintf('Step 2: Preprocessing (Wavelet Denoising)\n');
    fprintf('%s\n', repmat('=', 1, 80));
    fprintf('Using wavelet detail coefficients (D1-D3) instead of EMD IMFs\n');
    fprintf('This ensures MATLAB compatibility without external EMD toolboxes\n\n');
    
    step_start = tic;
    preprocessed_data = preprocessing(all_data, cfg);
    fprintf('\nStep 2 completed in %.2fs\n\n', toc(step_start));
    
    %% Step 3: Feature Extraction
    fprintf('%s\n', repmat('=', 1, 80));
    fprintf('Step 3: Feature Extraction\n');
    fprintf('%s\n', repmat('=', 1, 80));
    
    step_start = tic;
    feature_data = feature_extraction(preprocessed_data, cfg);
    fprintf('Step 3 completed in %.2fs\n\n', toc(step_start));
    
    %% Step 4: Train SVM Models
    fprintf('%s\n', repmat('=', 1, 80));
    fprintf('Step 4: Training SVM Models\n');
    fprintf('%s\n', repmat('=', 1, 80));
    
    step_start = tic;
    training_results = model_training(feature_data, cfg);
    fprintf('Step 4 completed in %.2fs\n\n', toc(step_start));
    
    %% Step 5: Generate Visualizations
    fprintf('%s\n', repmat('=', 1, 80));
    fprintf('Step 5: Generating Deliverables\n');
    fprintf('%s\n', repmat('=', 1, 80));
    
    visualization(preprocessed_data, training_results, cfg);
    
    %% Step 6: Generate Reports
    fprintf('\n%s\n', repmat('=', 1, 80));
    fprintf('Step 6: Generating Reports\n');
    fprintf('%s\n', repmat('=', 1, 80));
    
    reporting(training_results, cfg);
    
    %% Summary
    total_time = toc;
    fprintf('\n%s\n', repmat('=', 1, 80));
    fprintf('EXECUTION SUMMARY\n');
    fprintf('%s\n', repmat('=', 1, 80));
    fprintf('Total execution time: %.2fs (%.2f minutes)\n', ...
        total_time, total_time/60);
    fprintf('\nSamples used: %d (full dataset)\n', length(all_data));
    fprintf('Best combination: %s\n', training_results.best_combo);
    fprintf('Test accuracy: %.2f%%\n', training_results.best_accuracy * 100);
    
    fprintf('\n%s\n', repmat('-', 1, 80));
    fprintf('Accuracy comparison:\n');
    fprintf('%s\n', repmat('-', 1, 80));
    combos = {'X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ'};
    for i = 1:length(combos)
        fprintf('  %3s: %6.2f%%\n', combos{i}, ...
            training_results.(combos{i}).test_accuracy * 100);
    end
    
    fprintf('\n%s\n', repmat('=', 1, 80));
    fprintf('Deliverables location: %s\n', cfg.OUTPUT_DIR);
    fprintf('%s\n', repmat('=', 1, 80));
    
    deliverables = {
        'time_domain_comparison.png', ...
        'frequency_comparison.png', ...
        'envelope_spectrum_comparison.png', ...
        'imf_spectrums.png', ...
        'feature_comparison.csv', ...
        'classification_report.xlsx', ...
        sprintf('confusion_matrix_10class_%s.png', training_results.best_combo), ...
        'accuracy_comparison.png'
    };
    
    for i = 1:length(deliverables)
        filepath = fullfile(cfg.OUTPUT_DIR, deliverables{i});
        if exist(filepath, 'file')
            fprintf('  \u2713 %s\n', deliverables{i});
        else
            fprintf('  \u2717 %s (NOT FOUND)\n', deliverables{i});
        end
    end
    
    fprintf('\n%s\n', repmat('=', 1, 80));
    fprintf('EXECUTION COMPLETED!\n');
    fprintf('%s\n', repmat('=', 1, 80));
    
    results = training_results;
end
