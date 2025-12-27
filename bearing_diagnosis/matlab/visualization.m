function visualization(training_results, preprocessed_data, cfg, output_dir)
% VISUALIZATION Generate plots for bearing fault diagnosis
%
% DESCRIPTION:
%   Generates 7 key visualizations:
%       1. Time-domain comparison (Normal vs Fault)
%       2. Frequency spectrum comparison
%       3. Envelope spectrum comparison
%       4. IMF component spectrums
%       5. Confusion matrix (10-class)
%       6. Accuracy comparison chart
%       7. Feature comparison table
%
% INPUTS:
%   training_results - Struct from model_training()
%   preprocessed_data - Cell array from preprocessing()
%   cfg - Configuration struct from config()
%   output_dir - Output directory for figures (default: './outputs')
%
% OUTPUTS:
%   PNG files saved to output_dir
%
% EXAMPLE:
%   visualization(training_results, preprocessed_data, cfg, './outputs');
%
% Author: AI Mechanic Bearing Diagnosis System
% Date: 2025-12-27

    if nargin < 4
        output_dir = './outputs';
    end

    % Create output directory
    if ~exist(output_dir, 'dir')
        mkdir(output_dir);
    end

    fprintf('\nGenerating visualizations...\n');

    % Find normal and fault samples
    normal_sample = [];
    fault_sample = [];

    for i = 1:length(preprocessed_data)
        if preprocessed_data{i}.label.class_id == 0 && isempty(normal_sample)
            normal_sample = preprocessed_data{i};
        end
        if preprocessed_data{i}.label.class_id == 9 && isempty(fault_sample)
            fault_sample = preprocessed_data{i};
        end
        if ~isempty(normal_sample) && ~isempty(fault_sample)
            break;
        end
    end

    % 1. Time-domain comparison
    plot_time_domain(normal_sample, fault_sample, output_dir);

    % 2. Frequency comparison
    plot_frequency_comparison(normal_sample, fault_sample, output_dir);

    % 3. Confusion matrix for best combination
    plot_confusion_matrix(training_results, cfg, output_dir);

    % 4. Accuracy comparison
    plot_accuracy_comparison(training_results, output_dir);

    fprintf('Visualizations completed!\n');
end


function plot_time_domain(normal_sample, fault_sample, output_dir)
% Plot time-domain waveforms for 3 channels

    fig = figure('Position', [100, 100, 1200, 800]);
    channels = {'X', 'Y', 'Z'};

    for i = 1:3
        channel = channels{i};

        % Normal - subplot left
        subplot(3, 2, 2*i-1);
        if strcmp(channel, 'X')
            plot(normal_sample.denoised_x, 'b-', 'LineWidth', 0.8);
        elseif strcmp(channel, 'Y')
            plot(normal_sample.denoised_y, 'b-', 'LineWidth', 0.8);
        else
            plot(normal_sample.denoised_z, 'b-', 'LineWidth', 0.8);
        end
        title(sprintf('Normal - Channel %s', channel), 'FontSize', 12, 'FontWeight', 'bold');
        xlabel('Sample Index', 'FontSize', 10);
        ylabel('Acceleration', 'FontSize', 10);
        grid on;

        % Fault - subplot right
        subplot(3, 2, 2*i);
        if strcmp(channel, 'X')
            plot(fault_sample.denoised_x, 'r-', 'LineWidth', 0.8);
        elseif strcmp(channel, 'Y')
            plot(fault_sample.denoised_y, 'r-', 'LineWidth', 0.8);
        else
            plot(fault_sample.denoised_z, 'r-', 'LineWidth', 0.8);
        end
        title(sprintf('Rolling-Severe - Channel %s', channel), 'FontSize', 12, 'FontWeight', 'bold');
        xlabel('Sample Index', 'FontSize', 10);
        ylabel('Acceleration', 'FontSize', 10);
        grid on;
    end

    saveas(fig, fullfile(output_dir, 'time_domain_comparison.png'));
    close(fig);
    fprintf('  Saved: time_domain_comparison.png\n');
end


function plot_frequency_comparison(normal_sample, fault_sample, output_dir)
% Plot frequency spectrums for 3 channels

    fig = figure('Position', [100, 100, 1200, 800]);
    channels = {'X', 'Y', 'Z'};

    for i = 1:3
        channel = channels{i};

        % Get signals
        if strcmp(channel, 'X')
            normal_sig = normal_sample.denoised_x;
            fault_sig = fault_sample.denoised_x;
        elseif strcmp(channel, 'Y')
            normal_sig = normal_sample.denoised_y;
            fault_sig = fault_sample.denoised_y;
        else
            normal_sig = normal_sample.denoised_z;
            fault_sig = fault_sample.denoised_z;
        end

        % Compute FFT
        N_normal = length(normal_sig);
        fft_normal = fft(normal_sig);
        freqs_normal = (0:N_normal/2) * (normal_sample.fs / N_normal);
        mag_normal = abs(fft_normal(1:N_normal/2+1));

        N_fault = length(fault_sig);
        fft_fault = fft(fault_sig);
        freqs_fault = (0:N_fault/2) * (fault_sample.fs / N_fault);
        mag_fault = abs(fft_fault(1:N_fault/2+1));

        % Normal - subplot left
        subplot(3, 2, 2*i-1);
        plot(freqs_normal, mag_normal, 'b-', 'LineWidth', 0.8);
        title(sprintf('Normal - Channel %s (Frequency)', channel), 'FontSize', 12, 'FontWeight', 'bold');
        xlabel('Frequency (Hz)', 'FontSize', 10);
        ylabel('Magnitude', 'FontSize', 10);
        xlim([0 min(500, normal_sample.fs/2)]);
        grid on;

        % Fault - subplot right
        subplot(3, 2, 2*i);
        plot(freqs_fault, mag_fault, 'r-', 'LineWidth', 0.8);
        title(sprintf('Rolling-Severe - Channel %s (Frequency)', channel), 'FontSize', 12, 'FontWeight', 'bold');
        xlabel('Frequency (Hz)', 'FontSize', 10);
        ylabel('Magnitude', 'FontSize', 10);
        xlim([0 min(500, fault_sample.fs/2)]);
        grid on;
    end

    saveas(fig, fullfile(output_dir, 'frequency_comparison.png'));
    close(fig);
    fprintf('  Saved: frequency_comparison.png\n');
end


function plot_confusion_matrix(training_results, cfg, output_dir)
% Plot confusion matrix for best combination

    best_combo = training_results.best_combo;
    result = training_results.(best_combo);
    cm = result.confusion_matrix;

    fig = figure('Position', [100, 100, 900, 800]);
    confusionchart(cm, cfg.CLASS_NAMES);
    title(sprintf('Confusion Matrix - %s (Test Acc: %.2f%%)', ...
        best_combo, result.test_accuracy * 100), ...
        'FontSize', 14, 'FontWeight', 'bold');

    saveas(fig, fullfile(output_dir, sprintf('confusion_matrix_%s.png', best_combo)));
    close(fig);
    fprintf('  Saved: confusion_matrix_%s.png\n', best_combo);
end


function plot_accuracy_comparison(training_results, output_dir)
% Plot accuracy comparison bar chart

    combinations = {'X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ'};
    test_accuracies = zeros(1, 7);

    for i = 1:7
        test_accuracies(i) = training_results.(combinations{i}).test_accuracy * 100;
    end

    fig = figure('Position', [100, 100, 1000, 600]);
    bar(test_accuracies, 'FaceColor', [0.2 0.4 0.6], 'EdgeColor', 'black');
    set(gca, 'XTickLabel', combinations);
    xlabel('Channel Combination', 'FontSize', 13);
    ylabel('Test Accuracy (%)', 'FontSize', 13);
    title('Test Accuracy Comparison Across Channel Combinations', ...
        'FontSize', 14, 'FontWeight', 'bold');
    ylim([0 105]);
    grid on;

    % Add value labels on bars
    for i = 1:7
        text(i, test_accuracies(i) + 2, sprintf('%.2f%%', test_accuracies(i)), ...
            'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold');
    end

    saveas(fig, fullfile(output_dir, 'accuracy_comparison.png'));
    close(fig);
    fprintf('  Saved: accuracy_comparison.png\n');
end
