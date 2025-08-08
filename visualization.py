import wfdb
import numpy as np
import matplotlib.pyplot as plt
import re

def clean_label(label):
    label = label.replace('\x00', '').strip()
    label = re.sub(r'[^\w\s]', '', label)
    return label

def plot_record_with_labels(record_name, ann_path='mitdb', start_sec=0, end_sec=20):
    # Load record and annotations
    record = wfdb.rdrecord(record_name, pn_dir=ann_path)
    if 'MLII' not in record.sig_name:
        raise ValueError(f"MLII not found in {record_name}. Available channels: {record.sig_name}")

    ml2_index = record.sig_name.index('MLII')
    record = wfdb.rdrecord(record_name, channels=[ml2_index], pn_dir=ann_path)
    ann = wfdb.rdann(record_name, 'atr', pn_dir=ann_path)

    signal = record.p_signal[:, 0]
    fs = int(record.fs)
    time = np.arange(len(signal)) / fs

    # Clean and extract annotation info
    ann_samples = np.array(ann.sample)
    ann_labels = [clean_label(aux) for aux in ann.aux_note if aux.strip()]
    ann_times = ann_samples / fs

    # Define start and end sample
    start_sample = int(start_sec * fs)
    end_sample = int(end_sec * fs)

    # Plot
    plt.figure(figsize=(20, 4))
    plt.plot(time[start_sample:end_sample], signal[start_sample:end_sample], label='MLII signal', color='black')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (mV)')
    plt.title(f'Record {record_name} with Annotations from {start_sec}s to {end_sec}s')

    # Determine if any labels fall within the interval
    in_interval_mask = (ann_times >= start_sec) & (ann_times <= end_sec)
    in_interval_labels = ann_times[in_interval_mask]

    # If no annotations in the interval, find the most recent prior label
    if not np.any(in_interval_mask) and len(ann_times) > 0:
        prior_labels = [(t, lbl) for t, lbl in zip(ann_times, ann_labels) if t < start_sec]
        if prior_labels:
            last_time, last_label = prior_labels[-1]
            plt.text(time[start_sample], np.max(signal[start_sample:end_sample]) * 0.9,
                     f"(ongoing) {last_label}", rotation=0, fontsize=9, color='purple', va='top', ha='left')

    # Mark labels
    for t, label in zip(ann_times, ann_labels):
        if start_sec <= t <= end_sec:
            plt.axvline(x=t, color='red', linestyle='--', alpha=0.3)
            plt.text(t, np.max(signal[start_sample:end_sample]) * 0.9, label, rotation=90, fontsize=8, color='blue', va='top', ha='right')

    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Example usage
# plot_record_with_labels('203')