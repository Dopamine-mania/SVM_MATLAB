function reporting(training_results, cfg, output_file)
% REPORTING Generate Excel classification report
%
% DESCRIPTION:
%   Generates a multi-sheet Excel report with:
%       Sheet 1 - Summary: Accuracy for all 7 combinations
%       Sheet 2 - Per-class metrics for best combination
%       Sheet 3 - Confusion matrix for best combination
%
% INPUTS:
%   training_results - Struct from model_training()
%   cfg - Configuration struct from config()
%   output_file - Output Excel file path (default: './outputs/classification_report.xlsx')
%
% OUTPUTS:
%   Excel file saved to output_file
%
% EXAMPLE:
%   reporting(training_results, cfg, './outputs/report.xlsx');
%
% REQUIREMENTS:
%   - MATLAB R2022b+ (for writetable with Excel support)
%
% Author: AI Mechanic Bearing Diagnosis System
% Date: 2025-12-27

    if nargin < 3
        output_file = './outputs/classification_report.xlsx';
    end

    % Create output directory if needed
    [output_dir, ~, ~] = fileparts(output_file);
    if ~isempty(output_dir) && ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end

    fprintf('\nGenerating Excel report...\n');

    % Sheet 1: Summary of all combinations
    generate_summary_sheet(training_results, output_file);

    % Sheet 2: Per-class metrics for best combination
    generate_perclass_sheet(training_results, cfg, output_file);

    % Sheet 3: Confusion matrix for best combination
    generate_confusion_sheet(training_results, cfg, output_file);

    fprintf('Excel report saved: %s\n', output_file);
end


function generate_summary_sheet(training_results, output_file)
% Generate summary sheet with accuracy for all combinations

    combinations = {'X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ'};
    n_combos = length(combinations);

    % Create table
    Combination = combinations';
    TrainAcc = zeros(n_combos, 1);
    TestAcc = zeros(n_combos, 1);
    Features = zeros(n_combos, 1);
    TrainSamples = zeros(n_combos, 1);
    TestSamples = zeros(n_combos, 1);

    for i = 1:n_combos
        combo = combinations{i};
        result = training_results.(combo);

        TrainAcc(i) = result.train_accuracy * 100;
        TestAcc(i) = result.test_accuracy * 100;
        Features(i) = result.feature_dim;
        TrainSamples(i) = result.n_train;
        TestSamples(i) = result.n_test;
    end

    % Create table
    summary_table = table(Combination, TrainAcc, TestAcc, Features, TrainSamples, TestSamples);
    summary_table.Properties.VariableNames = {'Combination', 'Train Accuracy (%)', ...
        'Test Accuracy (%)', 'Features', 'Train Samples', 'Test Samples'};

    % Write to Excel
    writetable(summary_table, output_file, 'Sheet', 'Summary');
    fprintf('  Sheet 1: Summary\n');
end


function generate_perclass_sheet(training_results, cfg, output_file)
% Generate per-class performance metrics for best combination

    best_combo = training_results.best_combo;
    result = training_results.(best_combo);

    y_true = result.y_test;
    y_pred = result.y_test_pred;

    % Calculate per-class metrics
    n_classes = 10;
    ClassID = (0:n_classes-1)';
    ClassName = cfg.CLASS_NAMES';
    Precision = zeros(n_classes, 1);
    Recall = zeros(n_classes, 1);
    F1Score = zeros(n_classes, 1);
    Support = zeros(n_classes, 1);

    for class_id = 0:n_classes-1
        % True positives, false positives, false negatives
        tp = sum((y_true == class_id) & (y_pred == class_id));
        fp = sum((y_true ~= class_id) & (y_pred == class_id));
        fn = sum((y_true == class_id) & (y_pred ~= class_id));

        % Metrics
        if (tp + fp) > 0
            Precision(class_id + 1) = tp / (tp + fp);
        else
            Precision(class_id + 1) = 0;
        end

        if (tp + fn) > 0
            Recall(class_id + 1) = tp / (tp + fn);
        else
            Recall(class_id + 1) = 0;
        end

        if (Precision(class_id + 1) + Recall(class_id + 1)) > 0
            F1Score(class_id + 1) = 2 * Precision(class_id + 1) * Recall(class_id + 1) / ...
                (Precision(class_id + 1) + Recall(class_id + 1));
        else
            F1Score(class_id + 1) = 0;
        end

        Support(class_id + 1) = sum(y_true == class_id);
    end

    % Convert to percentage
    Precision = Precision * 100;
    Recall = Recall * 100;
    F1Score = F1Score * 100;

    % Create table
    perclass_table = table(ClassID, ClassName, Precision, Recall, F1Score, Support);
    perclass_table.Properties.VariableNames = {'Class ID', 'Class Name', ...
        'Precision (%)', 'Recall (%)', 'F1-Score (%)', 'Support'};

    % Write to Excel
    writetable(perclass_table, output_file, 'Sheet', 'Per-Class Metrics');
    fprintf('  Sheet 2: Per-Class Metrics (%s)\n', best_combo);
end


function generate_confusion_sheet(training_results, cfg, output_file)
% Generate confusion matrix sheet for best combination

    best_combo = training_results.best_combo;
    result = training_results.(best_combo);
    cm = result.confusion_matrix;

    % Create table with row and column labels
    % Rows: True labels, Columns: Predicted labels
    confusion_table = array2table(cm, 'VariableNames', cfg.CLASS_NAMES, ...
        'RowNames', cfg.CLASS_NAMES);

    % Write to Excel
    writetable(confusion_table, output_file, 'Sheet', 'Confusion Matrix', 'WriteRowNames', true);
    fprintf('  Sheet 3: Confusion Matrix (%s)\n', best_combo);
end
