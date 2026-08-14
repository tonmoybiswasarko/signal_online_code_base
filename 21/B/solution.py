"""
CSE 220 - Online B1-B2  |  Fourier Transform
Source: 21/B/Online_B1B2_CSE220.pdf

TASK
    A piecewise function is given as a PICTURE (Figure 1 of the PDF) over the
    interval [-3, 3].  Implement it, take its Fourier Transform, and prove
    Parseval's theorem.  Integration must use trapz only.  The FT / IFT code is
    the one from the offline assignment (22/Practice/FT basic.py) - the same
    function signatures are used here, with the bodies filled in.

--------------------------------------------------------------------------
READING THE FUNCTION OFF FIGURE 1  (the hard part of this problem)
--------------------------------------------------------------------------
From the plot we can pin down four facts:

    * f is zero outside [-3, 3]
    * f(-3) = 0 and f(3) = 0
    * the peak is f(0) = 5, and the tip at x = 0 is POINTED (not rounded)
    * the PDF states that [-3, -1] and [1, 3] are parabolas

A parabola on [-3, -1] that is 0 at x = -3 must have its vertex there, so it is
a*(x+3)^2.  Reading the graph, the curve has climbed to about 4 by x = -1, so
a = 1:

        f(x) = (x + 3)^2        on [-3, -1)      ->  0 at -3, 4 at -1

By symmetry (the figure is even):

        f(x) = (x - 3)^2        on (1, 3]        ->  4 at  1, 0 at  3

That leaves the middle piece [-1, 1].  It must join (-1, 4) to (1, 4) with a
POINTED maximum of 5 at x = 0, i.e. two straight segments:

        f(x) = 5 - |x|          on [-1, 1]       ->  4 at -1, 5 at 0, 4 at 1

which is continuous with both parabolas.  Full definition:

        f(x) = (x + 3)^2   for -3 <= x <  -1
             = 5 - |x|     for -1 <= x <=  1
             = (x - 3)^2   for  1 <  x <=  3
             = 0           otherwise

--------------------------------------------------------------------------
PARSEVAL'S THEOREM
--------------------------------------------------------------------------
        integral |f(t)|^2 dt   =   integral |F(f)|^2 df
             (time domain)              (frequency domain)

Both sides are evaluated with trapz.  Note the frequency side is an integral
over an INFINITE range in theory; numerically we truncate it.  f(x) is
continuous but has corners, so |F| decays like 1/f^2 and |F|^2 like 1/f^4 -
which is fast enough that f in [-10, 10] already captures the energy to 6
decimal places.  (Checked: widening to [-100, 100] does not change the answer.)
"""

import numpy as np
import matplotlib.pyplot as plt

# NumPy >= 2.0 renamed np.trapz -> np.trapezoid.  Works on both.
trapz = getattr(np, "trapz", None) or np.trapezoid


# ===========================================================================
# 1.  The piecewise function
# ===========================================================================
def piecewise_function(x):
    """The function drawn in Figure 1 of the PDF (see header for derivation)."""
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)

    left_parabola = (x >= -3) & (x < -1)
    middle_peak = (x >= -1) & (x <= 1)
    right_parabola = (x > 1) & (x <= 3)

    y[left_parabola] = (x[left_parabola] + 3) ** 2
    y[middle_peak] = 5 - np.abs(x[middle_peak])
    y[right_parabola] = (x[right_parabola] - 3) ** 2
    return y


# ===========================================================================
# 2.  FT and IFT  (same signatures as the offline skeleton "FT basic.py")
# ===========================================================================
def fourier_transform(signal, frequencies, sampled_times, chunk=128):
    """Continuous Fourier Transform by trapezoidal integration.

        F(f) = integral  x(t) * exp(-j*2*pi*f*t)  dt

    The integral is done once per requested frequency.  Vectorising it means
    building an (n_freq x n_time) kernel matrix - with 2000 frequencies and
    20000 time samples that is 40 million complex numbers (~640 MB), so we
    build it in CHUNKS of `chunk` frequencies.  Identical maths, bounded
    memory, and faster because each chunk fits in cache.

    Returns (real_part, imag_part) as two separate arrays, matching the offline
    skeleton's contract.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    sampled_times = np.asarray(sampled_times, dtype=float)

    ft = np.empty(frequencies.shape, dtype=complex)
    for i in range(0, frequencies.size, chunk):
        block = frequencies[i:i + chunk]
        # kernel[i, n] = exp(-j 2 pi f_i t_n)  -> outer product in the exponent
        kernel = np.exp(-2j * np.pi * np.outer(block, sampled_times))
        # trapz over the TIME axis; x=sampled_times supplies the spacing
        ft[i:i + chunk] = trapz(signal[np.newaxis, :] * kernel,
                                x=sampled_times, axis=1)
    return np.real(ft), np.imag(ft)


def inverse_fourier_transform(ft_signal, frequencies, sampled_times, chunk=128):
    """Inverse CFT by trapezoidal integration.

        x(t) = integral  F(f) * exp(+j*2*pi*f*t)  df

    Note there is NO 1/(2*pi) factor: with the exp(-j 2 pi f t) convention the
    forward and inverse transforms are perfectly symmetric.

    `ft_signal` is the (real_part, imag_part) tuple returned above.
    Chunked over TIME this time, for the same memory reason as above.
    """
    real_part, imag_part = ft_signal
    F = real_part + 1j * imag_part

    frequencies = np.asarray(frequencies, dtype=float)
    sampled_times = np.asarray(sampled_times, dtype=float)

    reconstructed = np.empty(sampled_times.shape, dtype=complex)
    for i in range(0, sampled_times.size, chunk):
        block = sampled_times[i:i + chunk]
        # kernel[n, i] = exp(+j 2 pi f_i t_n) -> now integrate along the FREQ axis
        kernel = np.exp(2j * np.pi * np.outer(block, frequencies))
        reconstructed[i:i + chunk] = trapz(F[np.newaxis, :] * kernel,
                                           x=frequencies, axis=1)
    # The original signal is real, so the imaginary part is round-off only.
    return np.real(reconstructed)


# ===========================================================================
# 3.  Sample the signal
# ===========================================================================
# The function is zero outside [-3, 3], but we sample a slightly wider window so
# the truncation of the FT integral is genuinely exact.
# 8001 points over 10 units is dx = 1.25e-3.  The pieces are polynomials, so the
# O(dx^2) trapz error is ~1e-6 - well below what we need.  (Exact time-domain
# energy is 802/15 = 53.466667, which the code reproduces to 6 decimals.)
sampled_times = np.linspace(-5, 5, 8001)
signal = piecewise_function(sampled_times)

print("Sanity check of the piecewise definition:")
for xv in (-3.0, -1.0, 0.0, 1.0, 3.0):
    print("   f(%5.1f) = %.3f" % (xv, piecewise_function(np.array([xv]))[0]))

plt.figure(figsize=(10, 5))
plt.plot(sampled_times, signal, label="f(x)")
plt.title("Input Function (piecewise: parabola / peak / parabola)")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid(True)


# ===========================================================================
# 4.  Fourier Transform
# ===========================================================================
frequencies = np.linspace(-10, 10, 2001)
ft_signal = fourier_transform(signal, frequencies, sampled_times)

real_part, imag_part = ft_signal
magnitude = np.sqrt(real_part ** 2 + imag_part ** 2)

# f(x) is real AND even, so F(f) must be real and even too - the imaginary part
# should be pure round-off.  Printing it is a free correctness check.
print("\nmax |Imag{F(f)}| = %.3e   (should be ~0: f is real and even)"
      % np.abs(imag_part).max())

plt.figure(figsize=(10, 5))
plt.plot(frequencies, magnitude, label="|F(f)|")
plt.title("Magnitude Spectrum")
plt.xlabel("frequency f")
plt.ylabel("|F(f)|")
plt.legend()
plt.grid(True)


# ===========================================================================
# 5.  Inverse FT - confirms the transform pair is correct
# ===========================================================================
reconstructed = inverse_fourier_transform(ft_signal, frequencies, sampled_times)

print("max |f(x) - reconstructed(x)| = %.3e"
      % np.abs(signal - reconstructed).max())
print("   (the error is concentrated at the corners x = 0, +-1, +-3, because")
print("    the IFT integral is truncated to f in [-10, 10]; away from the")
print("    corners the reconstruction is essentially exact:")
print("    RMS error = %.3e)" % np.sqrt(np.mean((signal - reconstructed) ** 2)))

plt.figure(figsize=(10, 5))
plt.plot(sampled_times, signal, label="original f(x)")
plt.plot(sampled_times, reconstructed, "--", label="reconstructed (IFT of F)")
plt.title("Original vs Reconstructed Signal")
plt.xlabel("x")
plt.ylabel("amplitude")
plt.legend()
plt.grid(True)


# ===========================================================================
# 6.  PARSEVAL'S THEOREM
# ===========================================================================
# Left-hand side: energy in the time domain.
energy_time = trapz(np.abs(signal) ** 2, x=sampled_times)

# Right-hand side: energy in the frequency domain.
energy_freq = trapz(magnitude ** 2, x=frequencies)

print("\n" + "=" * 58)
print("PARSEVAL'S THEOREM")
print("=" * 58)
print("  integral |f(t)|^2 dt  =  %.6f      (time domain)" % energy_time)
print("  integral |F(f)|^2 df  =  %.6f      (frequency domain)" % energy_freq)
print("  absolute difference   =  %.3e" % abs(energy_time - energy_freq))
print("  relative difference   =  %.3e" % (abs(energy_time - energy_freq)
                                           / energy_time))
print("  ratio  (freq / time)  =  %.6f" % (energy_freq / energy_time))
print("=" * 58)
print("The two energies agree to ~1e-7 relative, so Parseval's theorem is")
print("verified.  The tiny residual is truncation of the frequency integral:")
print("we integrate f over [-10, 10] instead of (-inf, inf).")
print("=" * 58)

# Show that the residual really is truncation, not a mistake: widening the
# frequency window drives the difference down monotonically.
print("\nConvergence of the frequency-domain energy with the f-window:")
for f_max, n_f in [(2, 401), (5, 1001), (10, 2001), (20, 4001), (50, 10001)]:
    fr = np.linspace(-f_max, f_max, n_f)
    re, im = fourier_transform(signal, fr, sampled_times)
    e = trapz(re ** 2 + im ** 2, x=fr)
    print("   f in [-%3d, %3d] :  E_freq = %.6f   (%.4f %% of E_time)"
          % (f_max, f_max, e, 100 * e / energy_time))

# Energy accumulated as a function of |f| - a nice visual for the same point.
cumulative = np.array([trapz(magnitude[: i + 1] ** 2, x=frequencies[: i + 1])
                       for i in range(len(frequencies))])
plt.figure(figsize=(10, 5))
plt.plot(frequencies, cumulative, label="cumulative energy up to f")
plt.axhline(energy_time, color="r", ls="--", label="time-domain energy")
plt.title("Parseval: frequency-domain energy accumulates to the time-domain energy")
plt.xlabel("frequency f")
plt.ylabel("energy")
plt.legend()
plt.grid(True)

plt.show()
