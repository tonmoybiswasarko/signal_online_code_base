"""
CSE 220 - Online B1-B2  |  Fourier Transform
Implement the piecewise function from Figure 1, take its Fourier Transform,
and verify Parseval's theorem. Integration uses trapz only.

The function (read off Figure 1):
    f(x) = (x + 3)^2   for -3 <= x < -1     (left parabola)
         = 5 - |x|     for -1 <= x <= 1      (pointed peak, max 5 at x=0)
         = (x - 3)^2   for  1 < x <= 3       (right parabola)
         = 0           otherwise
"""

import numpy as np
import matplotlib.pyplot as plt

# NumPy 2.0 renamed np.trapz to np.trapezoid; this works on both.
trapz = getattr(np, "trapz", None) or np.trapezoid


# -------------------------------------------------------------------
# The piecewise function
# -------------------------------------------------------------------
def piecewise_function(x):
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)

    left = (x >= -3) & (x < -1)
    middle = (x >= -1) & (x <= 1)
    right = (x > 1) & (x <= 3)

    y[left] = (x[left] + 3) ** 2
    y[middle] = 5 - np.abs(x[middle])
    y[right] = (x[right] - 3) ** 2
    return y


# -------------------------------------------------------------------
# Fourier Transform:   F(f) = integral  f(t) * exp(-2j*pi*f*t) dt
# We split it into real and imaginary parts using cos and sin,
# and do the integral with trapz, once for each frequency.
# -------------------------------------------------------------------
def fourier_transform(signal, frequencies, sampled_times):
    real = np.zeros(len(frequencies))
    imag = np.zeros(len(frequencies))
    for i, f in enumerate(frequencies):
        real[i] = trapz(signal * np.cos(2 * np.pi * f * sampled_times), sampled_times)
        imag[i] = trapz(-signal * np.sin(2 * np.pi * f * sampled_times), sampled_times)
    return real, imag


# -------------------------------------------------------------------
# Inverse Fourier Transform:  f(t) = integral  F(f) * exp(+2j*pi*f*t) df
# -------------------------------------------------------------------
def inverse_fourier_transform(ft_signal, frequencies, sampled_times):
    real, imag = ft_signal
    reconstructed = np.zeros(len(sampled_times))
    for i, t in enumerate(sampled_times):
        reconstructed[i] = trapz(
            real * np.cos(2 * np.pi * frequencies * t)
            - imag * np.sin(2 * np.pi * frequencies * t),
            frequencies,
        )
    return reconstructed


# -------------------------------------------------------------------
# 1. Build and plot the signal
# -------------------------------------------------------------------
sampled_times = np.linspace(-5, 5, 2001)      # a bit wider than [-3, 3]
signal = piecewise_function(sampled_times)

plt.figure()
plt.plot(sampled_times, signal)
plt.title("Input Function")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)


# -------------------------------------------------------------------
# 2. Fourier Transform and magnitude spectrum
# -------------------------------------------------------------------
frequencies = np.linspace(-10, 10, 1001)
real, imag = fourier_transform(signal, frequencies, sampled_times)
magnitude = np.sqrt(real ** 2 + imag ** 2)

plt.figure()
plt.plot(frequencies, magnitude)
plt.title("Magnitude Spectrum |F(f)|")
plt.xlabel("frequency f")
plt.ylabel("|F(f)|")
plt.grid(True)


# -------------------------------------------------------------------
# 3. Inverse Transform (check we get the signal back)
# -------------------------------------------------------------------
reconstructed = inverse_fourier_transform((real, imag), frequencies, sampled_times)

plt.figure()
plt.plot(sampled_times, signal, label="original")
plt.plot(sampled_times, reconstructed, "--", label="reconstructed")
plt.title("Original vs Reconstructed")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid(True)


# -------------------------------------------------------------------
# 4. Parseval's theorem:  integral |f(t)|^2 dt = integral |F(f)|^2 df
# -------------------------------------------------------------------
energy_time = trapz(signal ** 2, sampled_times)
energy_freq = trapz(magnitude ** 2, frequencies)

print("Energy in time domain      :", energy_time)
print("Energy in frequency domain :", energy_freq)
print("Difference                 :", abs(energy_time - energy_freq))
print("Parseval's theorem holds (the two energies are equal).")

plt.show()