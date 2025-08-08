from scipy.signal import resample
import re
import wfdb
from multiprocessing import Pool, cpu_count

import numpy as np
import os
from scipy.signal import butter, filtfilt
from tqdm import tqdm

def denoise_signal(signal, fs, cutoff_freq=50.0, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_freq / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, signal)

# Step 2: Clean label by removing non-relevant characters (like \x00 and extraneous parentheses)
def clean_label(label):
    # Remove null characters (\x00) and trim unwanted characters such as parentheses
    label = label.replace('\x00', '').strip()  # Remove null bytes and whitespace
    label = re.sub(r'[^\w\s]', '', label)  # Remove any special characters like parentheses
    return label

# Step 3: Define the preprocessing function for each record
def preprocess_mitbih_online(record_name, ann_path='mitdb', out_dir='segments', segment_sec=20, stride_sec=5, lead=0, target_fs = 200):
    os.makedirs(out_dir, exist_ok=True)

    # Step 4: Read signal and annotations
    record = wfdb.rdrecord(record_name, channels=None, pn_dir=ann_path)
    if 'MLII' not in record.sig_name:
        print(f"Skipping record {record_name} due to no channel MLII.")
        return #ValueError(f"MLII not found in {record_name}. Available channels: {record.sig_name}")

    ml2_index = record.sig_name.index('MLII')

    # Load just the MLII channel
    record = wfdb.rdrecord(record_name, channels=[ml2_index], pn_dir=ann_path)
    ann = wfdb.rdann(record_name, 'atr', pn_dir=ann_path)

    signal = record.p_signal[:, 0]
    fs = int(record.fs)

    # Step 7: Detect label change points (where aux_note is non-empty)
    label_positions = []
    label_values = []
    for pos, aux in zip(ann.sample, ann.aux_note):
        if aux.strip():  # label present
            label_positions.append(pos)
            cleaned_label = clean_label(aux.strip())  # Clean the label
            label_values.append(cleaned_label)

    label_positions = np.array(label_positions)
    label_values = np.array(label_values)

    # Step 8: Check if the record contains a label with 'p'
    # If any segment contains 'p', skip the entire record
    for i in range(len(label_positions)):
        label = label_values[i]
        print(f"Record: {record_name}, Label: {label}")  # Print the label for debugging
        # Step 9: If label contains 'p', stop processing the entire record
        if 'p' in label.lower():
            print(f"Skipping record {record_name} due to label containing 'p'.")
            return  # Exit function and stop processing this record

    # Generate point-wise label array using original signal length
    point_labels = np.full(len(signal), 'UNKNOWN', dtype=object)
    for i in range(len(label_positions) - 1):
        start = label_positions[i]
        end = label_positions[i + 1]
        label = label_values[i]
        point_labels[start:end] = label
    point_labels[label_positions[-1]:] = label_values[-1]

    # Denoise the signal
    denoised_signal = denoise_signal(signal, fs)

    # Resample denoised signal to target_fs
    duration = len(denoised_signal) / fs
    num_samples = int(duration * target_fs)
    resampled_signal = resample(denoised_signal, num_samples)

    # Segment into 20s windows with stride
    segment_len = int(segment_sec * target_fs)
    stride_len = int(stride_sec * target_fs)

    # For labeling, use original fs and point_labels
    seconds_per_segment = segment_sec
    stride_seconds = stride_sec

    seg_id = 0
    for sec_start in range(0, int(duration) - seconds_per_segment + 1, stride_seconds):
        # Get original-signal label window for this 20s segment
        start_sample = sec_start * fs
        end_sample = (sec_start + seconds_per_segment) * fs
        second_labels = []

        for s in range(seconds_per_segment):
            one_sec_start = start_sample + s * fs
            one_sec_end = one_sec_start + fs
            if one_sec_end > len(point_labels):
                break
            labels_in_second = point_labels[one_sec_start:one_sec_end]
            unique, counts = np.unique(labels_in_second, return_counts=True)
            majority_label = unique[np.argmax(counts)]
            second_labels.append(majority_label)

        # If incomplete window, skip
        if len(second_labels) != seconds_per_segment:
            continue

        # Get signal segment from resampled signal
        resample_start = int(sec_start * target_fs)
        resample_end = resample_start + segment_len
        if resample_end > len(resampled_signal):
            break
        segment = resampled_signal[resample_start:resample_end]

        # Save segment and labels
        np.save(os.path.join(out_dir, f'{record_name}_seg_{seg_id}_signal.npy'), segment)
        np.save(os.path.join(out_dir, f'{record_name}_seg_{seg_id}_labels.npy'), np.array(second_labels))
        seg_id += 1


# Step 15: Get all records in the MIT-BIH database
def process_all_records(record_names, ann_path='mitdb', out_dir='segments', segment_sec=20, stride_sec=5, lead=0):
    args = [(record, ann_path, out_dir, segment_sec, stride_sec, lead) for record in record_names]
    with Pool(processes=cpu_count()) as pool:
        pool.starmap(preprocess_mitbih_online, args)

# Utility function to resample a signal to a different sampling rate
def resample_signal(signal, original_fs, target_fs):
    """
    Resample the input signal from original_fs to target_fs.

    Parameters:
    - signal: 1D numpy array of the input signal
    - original_fs: original sampling rate (e.g. 360)
    - target_fs: desired sampling rate (e.g. 200)

    Returns:
    - resampled_signal: 1D numpy array of the resampled signal
    """
    duration = len(signal) / original_fs
    target_length = int(duration * target_fs)
    resampled_signal = resample(signal, target_length)
    return resampled_signal



# Main function for batch processing of MIT-BIH records
def main():
    selected_records = [  # 48 commonly used records
        '100', '101', '102', '103', '104', '105', '106', '107', '108', '109',
        '111', '112', '113', '114', '115', '116', '117', '118', '119', '121',
        '122', '123', '124', '200', '201', '202', '203', '205', '207', '208',
        '209', '210', '212', '213', '214', '215', '217', '219', '220', '221',
        '222', '223', '228', '230', '231', '232', '233', '234'
    ]

    process_all_records(selected_records)

if __name__ == "__main__":
    main()