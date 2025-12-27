function all_data = data_loader(data_dir, cfg)
% DATA_LOADER Load all CSV bearing vibration data files
%
% DESCRIPTION:
%   Recursively finds and loads all CSV files in the data directory.
%   Each file contains multi-channel vibration data (X, Y, Z axes).
%   Extracts metadata (RPM, class, severity) from filenames and Chinese labels.
%
% INPUTS:
%   data_dir - Path to root data directory (e.g., '../数据')
%   cfg - Configuration struct from config()
%
% OUTPUTS:
%   all_data - Cell array of sample structs with fields:
%       .signal_x - X-axis vibration data (double array)
%       .signal_y - Y-axis vibration data (double array)
%       .signal_z - Z-axis vibration data (double array)
%       .fs - Sampling frequency (Hz)
%       .rpm - Shaft speed (RPM)
%       .label - Struct with fields:
%           .class_name - Chinese fault name (e.g., '正常', '内圈-轻度')
%           .class_id - Numeric label (0-9)
%           .severity - Severity level (e.g., '轻度', '中度', '重度', or empty for normal)
%       .filename - Original CSV filename
%
% EXAMPLE:
%   cfg = config();
%   all_data = data_loader('../数据', cfg);
%   fprintf('Loaded %d samples\n', length(all_data));
%
% REQUIREMENTS:
%   - MATLAB R2022b+ (for readtable with improved CSV handling)
%   - Data files must follow naming convention with Chinese fault labels
%
% Author: AI Mechanic Bearing Diagnosis System
% Date: 2025-12-27

    fprintf('Loading all data from: %s\n', data_dir);

    % Find all CSV files recursively
    csv_files = dir(fullfile(data_dir, '**', '*.csv'));
    n_files = length(csv_files);

    if n_files == 0
        error('No CSV files found in directory: %s', data_dir);
    end

    fprintf('Found %d CSV files\n', n_files);

    % Initialize cell array for samples
    all_data = cell(n_files, 1);
    n_valid = 0;

    % Process each CSV file
    for i = 1:n_files
        file_path = fullfile(csv_files(i).folder, csv_files(i).name);

        try
            % Load CSV file
            data_table = readtable(file_path, 'VariableNamingRule', 'preserve');

            % Extract X, Y, Z channels using flexible column mapping
            % TARGET_COLUMNS: {'X': 'CH5', 'Y': 'CH6', 'Z': 'CH7'}
            signal_x = data_table.(cfg.TARGET_COLUMNS('X'));
            signal_y = data_table.(cfg.TARGET_COLUMNS('Y'));
            signal_z = data_table.(cfg.TARGET_COLUMNS('Z'));

            % Parse metadata from filename
            % Expected format: <class>-<severity>_<rpm>rpm_<fs>hz.csv
            % Examples: "正常_600rpm_12000hz.csv", "内圈-轻度_800rpm_10000hz.csv"
            [metadata, label_info] = parse_filename(csv_files(i).name, cfg);

            % Create sample struct
            n_valid = n_valid + 1;
            all_data{n_valid} = struct(...
                'signal_x', signal_x, ...
                'signal_y', signal_y, ...
                'signal_z', signal_z, ...
                'fs', metadata.fs, ...
                'rpm', metadata.rpm, ...
                'label', label_info, ...
                'filename', csv_files(i).name);

            % Progress indicator (every 10 files)
            if mod(i, 10) == 0
                fprintf('Loaded %d files... (Latest: %s, RPM=%d, Fs=%d)\n', ...
                    i, label_info.class_name, metadata.rpm, metadata.fs);
            end

        catch ME
            warning('Failed to load %s: %s', csv_files(i).name, ME.message);
            continue;
        end
    end

    % Trim cell array to valid samples
    all_data = all_data(1:n_valid);

    fprintf('\nTotal files loaded: %d\n', n_valid);
    fprintf('Total samples: %d\n', n_valid);

    % Print class distribution
    class_counts = containers.Map('KeyType', 'char', 'ValueType', 'double');
    for i = 1:n_valid
        class_name = all_data{i}.label.class_name;
        if isKey(class_counts, class_name)
            class_counts(class_name) = class_counts(class_name) + 1;
        else
            class_counts(class_name) = 1;
        end
    end

    fprintf('\nClass distribution:\n');
    class_names = keys(class_counts);
    for i = 1:length(class_names)
        fprintf('  %s: %d samples\n', class_names{i}, class_counts(class_names{i}));
    end
end


function [metadata, label_info] = parse_filename(filename, cfg)
% Parse metadata and label information from filename
%
% INPUTS:
%   filename - CSV filename (e.g., '正常_600rpm_12000hz.csv')
%   cfg - Configuration struct
%
% OUTPUTS:
%   metadata - Struct with .rpm and .fs fields
%   label_info - Struct with .class_name, .class_id, .severity fields

    % Remove .csv extension
    name = regexprep(filename, '\.csv$', '');

    % Split by underscore
    parts = strsplit(name, '_');

    % Extract RPM (e.g., '600rpm' -> 600)
    rpm_str = parts{end-1};
    rpm = str2double(regexprep(rpm_str, 'rpm', ''));

    % Extract sampling frequency (e.g., '12000hz' -> 12000)
    fs_str = parts{end};
    fs = str2double(regexprep(fs_str, 'hz', ''));

    % Extract class name (first part before RPM)
    class_name = parts{1};

    % Determine severity
    if contains(class_name, '-')
        % Fault with severity: e.g., '内圈-轻度'
        class_parts = strsplit(class_name, '-');
        fault_type = class_parts{1};  % '内圈'
        severity = class_parts{2};    % '轻度'

        % Create label tuple for mapping
        label_tuple = {fault_type, severity};
    else
        % Normal condition
        label_tuple = {class_name, ''};  % {'正常', ''}
        severity = '';
    end

    % Map to class ID using cfg.CLASS_ID_MAP
    class_id = lookup_class_id(label_tuple, cfg);

    % Create structs
    metadata = struct('rpm', rpm, 'fs', fs);
    label_info = struct(...
        'class_name', class_name, ...
        'class_id', class_id, ...
        'severity', severity);
end


function class_id = lookup_class_id(label_tuple, cfg)
% Look up class ID from label tuple
%
% INPUTS:
%   label_tuple - Cell array {fault_type, severity} or {class_name, ''}
%   cfg - Configuration struct with CLASS_ID_MAP
%
% OUTPUTS:
%   class_id - Numeric class ID (0-9)

    % Try to find exact match in CLASS_ID_MAP
    % CLASS_ID_MAP keys are cell arrays like {'正常', ''}, {'内圈', '轻度'}, etc.

    fault_type = label_tuple{1};
    severity = label_tuple{2};

    % Iterate through CLASS_ID_MAP to find match
    map_keys = keys(cfg.CLASS_ID_MAP);
    for i = 1:length(map_keys)
        key = map_keys{i};
        if strcmp(key{1}, fault_type) && strcmp(key{2}, severity)
            class_id = cfg.CLASS_ID_MAP(key);
            return;
        end
    end

    % If not found, return -1 (error)
    warning('Unknown label tuple: {%s, %s}', fault_type, severity);
    class_id = -1;
end
