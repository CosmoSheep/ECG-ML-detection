from torch.utils.data import Dataset
import torch
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from preprocessing import resample_signal

# def split_and_compute_weights(data_dir, target_label, split_ratio=0.8):
#     # List all files in the directory
#     file_paths = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz')]
#
#     # Get labels for all files
#     labels = []
#     for file in file_paths:
#         data = np.load(file)
#         label_str = str(data['label'])
#         label = 1 if target_label in label_str else 0
#         labels.append(label)
#
#     # Stratified split based on labels to maintain class distribution
#     train_paths, val_paths, _, _ = train_test_split(file_paths, labels, test_size=1-split_ratio, stratify=labels, random_state=42)
#
#     # Calculate positive class weight for BCEWithLogitsLoss
#     num_pos = sum(labels)
#     num_neg = len(labels) - num_pos
#     pos_weight = torch.tensor(num_neg / num_pos, dtype=torch.float32)  # scalar weight for positive class
#
#     return train_paths, val_paths, pos_weight

# def compute_dataset_stats(file_paths):
#     all_signals = []
#     for path in file_paths:
#         data = np.load(path)
#         signal = data['signal'].astype(np.float32)
#         all_signals.append(signal)
#     all_signals = np.concatenate(all_signals)
#     mean = np.mean(all_signals)`
#     std = np.std(all_signals) + 1e-8
#     return mean, std

def split_segment_dataset(segment_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    all_bases = [f.replace("_signal.npy", "") for f in os.listdir(segment_dir) if f.endswith("_signal.npy")]
    all_bases.sort()  # Ensure consistent order

    # Optionally, create dummy labels or load labels for stratified split — omitted here for simplicity
    train_val_bases, test_bases = train_test_split(all_bases, test_size=test_ratio, random_state=42)
    train_bases, val_bases = train_test_split(train_val_bases, test_size=val_ratio / (train_ratio + val_ratio), random_state=42)

    return train_bases, val_bases, test_bases

class ECGSegmentDataset(Dataset):
    def __init__(self, segment_dir, base_names = None):
        self.segment_dir = segment_dir
        self.pairs = []

        for file in os.listdir(segment_dir):
            if file.endswith("_signal.npy"):
                base = file.replace("_signal.npy", "")
                if base_names is not None and base not in base_names:
                    continue
                signal_path = os.path.join(segment_dir, f"{base}_signal.npy")
                label_path = os.path.join(segment_dir, f"{base}_labels.npy")
                if os.path.exists(label_path):
                    self.pairs.append((signal_path, label_path))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        signal = np.load(self.pairs[idx][0])   # shape: (4000,)
        label_raw = np.load(self.pairs[idx][1])    # shape: (20,)

        # Z-score normalization
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        signal = torch.tensor(signal, dtype=torch.float32).unsqueeze(0)  # shape: (1, 4000)

        # Segment the signal without averaging
        x = signal.unfold(1, 200, 200)  # shape: (1, 20, 200)
        x = x.permute(1, 0, 2)          # shape: (20, 1, 200) → (seq_len, input_dim=1, segment_len)

        # Flatten segment (optional, depends on model design)
        x = x.reshape(20, -1)           # shape: (20, 200)

        # Map labels
        LABEL_MAP = {'N': 0, 'AFIB': 1, 'AFL': 2}
        label = torch.tensor([LABEL_MAP.get(l, 3) for l in label_raw], dtype=torch.long)  # shape: (20,)

        return x, label  # (seq_len=20, input_dim=200), (seq_len,)
