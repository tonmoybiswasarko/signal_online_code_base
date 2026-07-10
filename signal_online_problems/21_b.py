import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

INF = 8

def plot(
        signal, 
        title=None, 
        y_range=(-1, 3), 
        figsize = (8, 3),
        x_label='n (Time Index)',
        y_label='x[n]',
        saveTo=None
    ):
    plt.figure(figsize=figsize)
    plt.xticks(np.arange(-INF, INF + 1, 1))
    
    y_range = (y_range[0], max(np.max(signal), y_range[1]) + 1)
    # set y range of 
    plt.ylim(*y_range)
    plt.stem(np.arange(-INF, INF + 1, 1), signal)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.grid(True)
    if saveTo is not None:
        plt.savefig(saveTo)
    # plt.show()

def init_signal():
    return np.zeros(2 * INF + 1)


def time_scale_signal(x: np.ndarray, k: int) -> np.ndarray:
    """
    Returns a numpy array representing the time scaled signal x[n/k].
    Intermediate samples are set to 0.
    """
    # Create the time index array from -8 to 8
    n = np.arange(-8, 9)
    y = np.zeros_like(x)
    
    # Valid n values are those perfectly divisible by k
    mask = (n % k == 0)
    
    # Calculate the corresponding original indices for valid n's
    orig_indices = (n[mask] // k)
    
    # Filter out indices that fall outside the bounds of [-8, 8]
    valid_bounds = (orig_indices >= -8) & (orig_indices <= 8)
    
    # Identify the final destination indices in y, and source indices in x
    # We add 8 to shift the original time index back to the Python array index (0 to 16)
    final_y_idx = np.where(mask)[0][valid_bounds]
    final_x_idx = orig_indices[valid_bounds] + 8
    
    # Map the values
    y[final_y_idx] = x[final_x_idx]
    
    return y

def time_scale_signal_interpolate(x: np.ndarray, k: int) -> np.ndarray:
    """
    Returns a numpy array representing the time scaled signal x[n/k].
    Intermediate samples are set to the average of the two original signal 
    samples between which it lies.
    """
    n = np.arange(-8, 9)
    
    # Calculate the continuous (floating point) index mappings 
    orig_n_float = n / k
    
    # Find the left and right discrete indices surrounding the float index
    orig_left = np.floor(orig_n_float).astype(int)
    orig_right = np.ceil(orig_n_float).astype(int)
    
    # Pad the original signal with zeros to safely handle index bounds.
    # The original array is length 17 with the center at index 8.
    # By padding with 17 zeros on each side, the new center moves to index 25.
    pad_size = len(x)
    pad_x = np.pad(x, (pad_size, pad_size), mode='constant')
    center = 8 + pad_size
    
    # Extract the values from the padded array
    left_vals = pad_x[orig_left + center]
    right_vals = pad_x[orig_right + center]
    
    # Average the two adjacent original samples.
    # Note: If n is a multiple of k, orig_left == orig_right, so 
    # (val + val) / 2 smoothly evaluates to just the original val.
    y = (left_vals + right_vals) / 2
    
    return y
    


def main():
    img_root = '.'
    signal = init_signal()
    signal[INF] = 1
    signal[INF+1] = .5
    signal[INF-1] = 2
    signal[INF + 2] = 1
    signal[INF - 2] = .5

    plot(signal, title='Original Signal(x[n])', saveTo=f'{img_root}/x[n].png')
    plot(time_scale_signal(signal, 3), title='x[n/3]', saveTo=f'{img_root}/x[n divided by 3].png')
    plot(time_scale_signal(signal, 1), title='x[n/1]', saveTo=f'{img_root}/x[n divided by 1].png')
    plot(time_scale_signal_interpolate(signal, 3), title='x[n/3] with interpolation', saveTo=f'{img_root}/x[n divided by 3]_with_interpolation.png')
    plot(time_scale_signal_interpolate(signal, 1), title='x[n/1] with interpolation', saveTo=f'{img_root}/x[n divided by 1]_with_interpolation.png')

main()
