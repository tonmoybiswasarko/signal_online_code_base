"""
CSE 220 - Online on Fourier Transform
Task: recover the hidden letter from noisy_image.png using Fourier Transform.

The Fourier Transform is computed by numerical integration (trapezoidal rule,
np.trapezoid) instead of the built-in FFT.

The hidden letter is:  G
"""

import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# Fourier Transform of ONE signal, done by numerical integration.
#
#   F(f) = integral of  signal(x) * exp(-2j*pi*f*x)  dx
#
# We approximate that integral with np.trapezoid, once for each
# frequency in `frequencies`.
# -------------------------------------------------------------------
def fourier_transform(signal, frequencies, x):
    ft = np.zeros(len(frequencies), dtype=complex)
    for i, f in enumerate(frequencies):
        ft[i] = np.trapezoid(signal * np.exp(-2j * np.pi * f * x), x)
    return ft


# -------------------------------------------------------------------
# Inverse Fourier Transform (rebuild the signal from its spectrum).
#
#   signal(x) = integral of  F(f) * exp(+2j*pi*f*x)  df
# -------------------------------------------------------------------
def inverse_fourier_transform(ft, frequencies, x):
    signal = np.zeros(len(x), dtype=complex)
    for i, xi in enumerate(x):
        signal[i] = np.trapezoid(ft * np.exp(2j * np.pi * frequencies * xi), frequencies)
    return signal


# -------------------------------------------------------------------
# 1. Load the image
# -------------------------------------------------------------------
image = plt.imread("noisy_image.png")

# A PNG can have colour + alpha channels. Convert to grayscale by
# averaging R, G, B (index :3 skips the alpha channel).
if image.ndim == 3:
    image = np.mean(image[:, :, :3], axis=2)

plt.figure()
plt.title("Noisy Image")
plt.imshow(image, cmap="gray")
plt.axis("off")

n_rows, n_cols = image.shape

# x positions of the pixels in a row, and the frequencies we test for.
x = np.arange(n_cols)
frequencies = np.linspace(-0.5, 0.5, n_cols)


# -------------------------------------------------------------------
# 2. Fourier Transform each row
# -------------------------------------------------------------------
F = np.zeros((n_rows, n_cols), dtype=complex)
for r in range(n_rows):
    F[r] = fourier_transform(image[r], frequencies, x)


# -------------------------------------------------------------------
# 3. Remove the noise
# -------------------------------------------------------------------
# The noise looks the same in every row, so averaging the spectra of
# all rows gives us (basically) just the noise. Subtracting that from
# every row cancels the noise and leaves the letter behind.
noise_spectrum = F.mean(axis=0)
F_clean = F - noise_spectrum


# -------------------------------------------------------------------
# 4. Inverse transform each row to rebuild the cleaned image
# -------------------------------------------------------------------
denoised = np.zeros((n_rows, n_cols))
for r in range(n_rows):
    denoised[r] = inverse_fourier_transform(F_clean[r], frequencies, x)


# -------------------------------------------------------------------
# 5. Show the result
# -------------------------------------------------------------------
plt.figure()
plt.title("Denoised Image (the letter is G)")
plt.imshow(denoised, cmap="gray")
plt.axis("off")
plt.show()