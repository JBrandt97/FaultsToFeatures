import pandas as pd
import numpy as np
import re
import os
from datetime import datetime

def parse_beijing_ts_file_fixed(file_path):
    """
    Parse Beijing PM10 Quality .ts file into pandas DataFrames
    http://tseregression.org/
    https://zenodo.org/records/3902667
    """
    with open(file_path, 'r') as file:
        content = file.read()
    
    lines = content.strip().split('\n')
    metadata = {}
    data_start_idx = 0
    
    # Parse metadata
    for i, line in enumerate(lines):
        if line.startswith('@'):
            if line.startswith('@data'):
                data_start_idx = i + 1
                break
            else:
                try:
                    key, value = line[1:].split(' ', 1)
                    metadata[key] = value
                except:
                    metadata[line[1:]] = ''
    
    all_series = []
    
    for line_idx, line in enumerate(lines[data_start_idx:], data_start_idx):
        if line.strip() and not line.startswith('@'):
            try:
                # Extract target value (everything after the last ):)
                last_colon_paren = line.rfind('):')
                if last_colon_paren == -1:
                    print(f"Warning: No '):' pattern found in line {line_idx}")
                    continue
                
                target_value = float(line[last_colon_paren + 2:])
                dimensions_part = line[:last_colon_paren + 1]  # Include the closing )
                
                # Use regex to find all complete dimensions
                dimension_pattern = r'\([^)]+\)(?:,\([^)]+\))*'
                dimensions = re.findall(dimension_pattern, dimensions_part)
                
                # Parse timestamps from first dimension
                first_dim = dimensions[0]
                time_value_pairs = re.findall(r'\(([^)]+)\)', first_dim)
                
                timestamps = []
                for pair in time_value_pairs:
                    if ',' in pair:
                        timestamp_str = pair.split(',')[0]
                        timestamps.append(pd.to_datetime(timestamp_str))
                
                # Parse all 9 dimensions
                series_data = []
                for dim_idx, dimension in enumerate(dimensions):
                    time_value_pairs = re.findall(r'\(([^)]+)\)', dimension)
                    values = []
                    
                    for pair in time_value_pairs:
                        if ',' in pair:
                            _, value_str = pair.split(',', 1)
                            if value_str == '?' or 'NaN' in value_str:
                                values.append(np.nan)
                            else:
                                try:
                                    values.append(float(value_str))
                                except ValueError:
                                    values.append(np.nan)
                    
                    series_data.append(values)
                
                # Ensure all dimensions have same length
                if series_data:
                    min_length = min(len(data) for data in series_data if len(data) > 0)
                    timestamps = timestamps[:min_length]
                    series_data = [data[:min_length] for data in series_data]
                    
                    if min_length > 0:
                        df = pd.DataFrame({
                            'timestamp': timestamps,
                            'SO2': series_data[0],
                            'NO2': series_data[1],
                            'CO': series_data[2],
                            'O3': series_data[3],
                            'TEMP': series_data[4],
                            'PRES': series_data[5],
                            'DEWP': series_data[6],
                            'RAIN': series_data[7],
                            'WSPM': series_data[8],
                            'PM10': target_value
                        })
                        all_series.append(df)
                
            except Exception as e:
                print(f"Error parsing line {line_idx}: {e}")
                continue
    
    return all_series, metadata

def process_file(file_path, output_dir_name):
    """
    Loads, parses, interpolates, and saves the data from a .ts file.
    """
    print(f"--- Processing file: {file_path} ---")
    
    # Load and parse the dataset
    time_series_list, metadata = parse_beijing_ts_file_fixed(file_path)

    # Display information about the dataset
    print(f"Number of time series: {len(time_series_list)}")
    print(f"Metadata: {metadata}")

    if not time_series_list:
        print("No time series were successfully parsed!")
        return

    print(f"Example series length: {len(time_series_list[0])} timesteps")
    
    # Interpolate missing values
    ct = 0
    interpolated_time_series_list = []
    for df in time_series_list:
        if df.isnull().values.any():
            ct += 1
            df_interpolated = df.interpolate(method='linear', limit_direction='both')
            interpolated_time_series_list.append(df_interpolated)
            if df_interpolated.isnull().values.any():
                print("Interpolation failed, still NaN values present in a DataFrame")
        else:
            interpolated_time_series_list.append(df)
    
    print(f"Found and interpolated NaN values in {ct} DataFrames")

    # Check for remaining NaNs after interpolation
    for df in interpolated_time_series_list:
        if df.isnull().values.any():
            print("Found NaN values in DataFrame after interpolation")

    # Check lengths
    lens = [len(df) for df in interpolated_time_series_list]
    print(f"Unique series lengths found: {np.unique(lens)}")
    
    # Create output directory and save files
    output_path = f"datasets/BeijingPM10Quality_csvs/{output_dir_name}"
    os.makedirs(output_path, exist_ok=True)
    
    for i, df in enumerate(interpolated_time_series_list):
        df.to_csv(f"{output_path}/BeiPM10_{i}.csv", header=True, index=False)
        
    print(f"Successfully saved {len(interpolated_time_series_list)} CSV files to {output_path}")
    print("-" * (len(file_path) + 20))
    print("\n")


if __name__ == '__main__':
    test_file = 'datasets_raw/BeijingPM10Quality/BeijingPM10Quality_TEST.ts'
    train_file = 'datasets_raw/BeijingPM10Quality/BeijingPM10Quality_TRAIN.ts'

    process_file(test_file, "Test")
    process_file(train_file, "Train")