

import numpy as np
import random
from scipy.ndimage import zoom

def add_gaussian_noise(signal, std=0.01):
    """Add Gaussian noise to the signal."""
    noise = np.random.normal(0, std, size=signal.shape).astype(np.float32)
    return signal + noise

def time_stretch(signal, stretch_range=(0.9, 1.1)):
    """Randomly stretch or compress the signal."""
    factor = random.uniform(*stretch_range)
    stretched = zoom(signal, factor)
    if len(stretched) > len(signal):
        return stretched[:len(signal)]
    else:
        return np.pad(stretched, (0, len(signal) - len(stretched)), mode='constant')

def amplitude_scale(signal, scale_range=(0.8, 1.2)):
    """Randomly scale the amplitude of the signal."""
    factor = random.uniform(*scale_range)
    return signal * factor

def random_cutout(signal, cutout_frac=0.1):
    """Randomly zero out a portion of the signal."""
    cutout_len = int(len(signal) * cutout_frac)
    start = random.randint(0, len(signal) - cutout_len)
    signal[start:start + cutout_len] = 0
    return signal