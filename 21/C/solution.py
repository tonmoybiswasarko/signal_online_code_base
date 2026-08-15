"""
CSE 220 - Online C1-C2  |  Fourier Transform

Given:
    f(t) = 2 sin(14*pi*t) - sin(2*pi*t) * (4 sin(2*pi*t) sin(14*pi*t) - 1)

This is a sum of sine waves (all amplitude 1, phase 0). Plot f(t), use the
Fourier Transform to find the frequencies, rebuild the sum, and check it
matches f(t).

Result:  f(t) = sin(2*pi*t) + sin(10*pi*t) + sin(18*pi*t)   ->  1, 5, 9 Hz
"""

import numpy as np
import matplotlib.pyplot as plt

# NumPy 2.0 renamed np.trapz to np.trapezoid; this works on both.
trapz = getattr(np, "trapz", None) or np.trapezoid


# -------------------------------------------------------------------
# The given function
# -------------------------------------------------------------------
def given_function(t):
    return (2 * np.sin(14 * np.pi * t)
            - np.sin(2 * np.pi * t)
            * (4 * np.sin(2 * np.pi * t) * np.sin(14 * np.pi * t) - 1))


# -------------------------------------------------------------------
# Fourier Transform:  F(f) = integral f(t) * exp(-2j*pi*f*t) dt
# Split into real and imaginary parts with cos/sin, integrate with trapz.
# -------------------------------------------------------------------
def fourier_transform(signal, frequencies, sampled_times):
    real = np.zeros(len(frequencies))
    imag = np.zeros(len(frequencies))
    for i, f in enumerate(frequencies):
        real[i] = trapz(signal * np.cos(2 * np.pi * f * sampled_times), sampled_times)
        imag[i] = trapz(-signal * np.sin(2 * np.pi * f * sampled_times), sampled_times)
    return real, imag


# -------------------------------------------------------------------
# 1. Plot the given function
# -------------------------------------------------------------------
sampled_times = np.linspace(-5, 5, 20001)
signal = given_function(sampled_times)

plt.figure()
plt.plot(sampled_times, signal)
plt.title("Given function f(t)")
plt.xlabel("t")
plt.ylabel("f(t)")
plt.xlim(-1, 1)          # zoom in; the pattern repeats every 1 second
plt.grid(True)


# -------------------------------------------------------------------
# 2. Fourier Transform to find the frequencies
# -------------------------------------------------------------------
# Spacing the frequencies by 1/T (T = length of the time window) makes the
# peaks land exactly on the true frequencies with no leakage.
T = sampled_times[-1] - sampled_times[0]          # 10 seconds
frequencies = np.arange(0, 12 + 0.5 / T, 1 / T)

real, imag = fourier_transform(signal, frequencies, sampled_times)
magnitude = np.sqrt(real ** 2 + imag ** 2)

plt.figure()
plt.stem(frequencies, magnitude)
plt.title("Magnitude Spectrum |F(f)|")
plt.xlabel("frequency f (Hz)")
plt.ylabel("|F(f)|")
plt.grid(True)


# -------------------------------------------------------------------
# 3. Pick out the peaks (frequencies present in the signal)
# -------------------------------------------------------------------
# A peak is any frequency whose magnitude is more than half the maximum.
detected_freqs = frequencies[magnitude > 0.5 * magnitude.max()]
print("Frequencies found by the FT:", np.round(detected_freqs, 3), "Hz")


# -------------------------------------------------------------------
# 4. Rebuild the signal from those sines and compare
# -------------------------------------------------------------------
reconstructed = np.zeros_like(sampled_times)
for f in detected_freqs:
    reconstructed += np.sin(2 * np.pi * f * sampled_times)

print("Max difference between f(t) and the rebuilt sum:",
      np.abs(signal - reconstructed).max())

plt.figure()
plt.plot(sampled_times, signal, label="given f(t)")
plt.plot(sampled_times, reconstructed, "--", label="sum of detected sines")
plt.title("Given function vs rebuilt sum")
plt.xlabel("t")
plt.ylabel("amplitude")
plt.xlim(-1, 1)
plt.legend()
plt.grid(True)

plt.show()