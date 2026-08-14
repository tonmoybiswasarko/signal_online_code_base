"""
CSE 220 - Online C1-C2  |  Fourier Transform
Source: 21/C/Online_C1C2_CSE220_FT.pdf

TASK
    Given
        f(t) = 2 sin(14*pi*t) - sin(2*pi*t) * ( 4 sin(2*pi*t) sin(14*pi*t) - 1 )

    it is claimed that f is a SUM of sine/cosine waves that all have amplitude 1
    and phase 0, but different frequencies.  Plot f, find those frequencies with
    the Fourier Transform, rebuild the sum, and check that it equals f.

--------------------------------------------------------------------------
THE ALGEBRA  (worth doing by hand - it tells us what the FT should show)
--------------------------------------------------------------------------
Expand the bracket:

    f = 2 sin(14pi t) - 4 sin^2(2pi t) sin(14pi t) + sin(2pi t)

Use the power-reduction identity  4 sin^2(A) = 2 - 2 cos(2A)  with A = 2pi t:

    4 sin^2(2pi t) = 2 - 2 cos(4pi t)

so

    - 4 sin^2(2pi t) sin(14pi t) = -2 sin(14pi t) + 2 cos(4pi t) sin(14pi t)

The -2 sin(14pi t) exactly cancels the leading +2 sin(14pi t):

    f = 2 sin(14pi t) cos(4pi t) + sin(2pi t)

Finally the product-to-sum identity  2 sin(A) cos(B) = sin(A+B) + sin(A-B)
with A = 14pi t, B = 4pi t:

    2 sin(14pi t) cos(4pi t) = sin(18pi t) + sin(10pi t)

    ==>   f(t) = sin(2pi t) + sin(10pi t) + sin(18pi t)

Converting angular frequency to ordinary frequency (omega = 2*pi*f):

        2pi t  -> f = 1 Hz
       10pi t  -> f = 5 Hz
       18pi t  -> f = 9 Hz

All three have amplitude 1 and phase 0, exactly as the PDF promised.  The code
below does NOT hard-code these numbers - it finds them from the FT and only
compares against the algebra at the end.

--------------------------------------------------------------------------
WHY THE FT WINDOW AND THE FREQUENCY GRID MATTER  (the subtle part)
--------------------------------------------------------------------------
Pure sinusoids have infinite energy, so their true CFT is a pair of Dirac
deltas which we can never get numerically.  Integrating over a finite window
t in [-T/2, T/2] gives instead

    FT{ sin(2 pi f0 t) } = (T/2j) [ sinc(T (f - f0)) - sinc(T (f + f0)) ]

i.e. a sinc of height T/2 centred on each true frequency, WITH SIDE LOBES.
The first side lobe of a sinc is 21.7% of the main lobe, and here the three
components sit close enough that their side lobes leak into each other.  If you
just take local maxima of |F| on an arbitrary fine frequency grid you get eight
"peaks" instead of three, and the biggest one lands at 0.995 Hz instead of
1.000 Hz - the leakage literally moves the maximum off the true frequency.

The fix is to choose the frequency grid to be a multiple of 1/T:

    f_n = n / T           with T = the length of the time window

because sinc(T * (f_n - f0)) = sinc(n - T*f0) = 0 for every integer n whenever
T*f0 is an integer - i.e. every side lobe is sampled exactly at one of its
zeros.  With T = 10 s and f0 in {1, 5, 9} Hz, T*f0 = {10, 50, 90} are integers,
so on the grid f_n = n/10 the leakage is EXACTLY zero and the spectrum is three
clean spikes of height T/2 = 5.

Both grids are computed below: the fine one to plot (so the sinc leakage is
visible), the matched one to actually measure the frequencies.
"""

import numpy as np
import matplotlib.pyplot as plt

# NumPy >= 2.0 renamed np.trapz -> np.trapezoid.  Works on both.
trapz = getattr(np, "trapz", None) or np.trapezoid


# ===========================================================================
# 1.  The given function
# ===========================================================================
def given_function(t):
    """f(t) = 2 sin(14 pi t) - sin(2 pi t) (4 sin(2 pi t) sin(14 pi t) - 1)"""
    return (2 * np.sin(14 * np.pi * t)
            - np.sin(2 * np.pi * t)
            * (4 * np.sin(2 * np.pi * t) * np.sin(14 * np.pi * t) - 1))


# ===========================================================================
# 2.  Fourier Transform by trapezoidal integration (no np.fft)
# ===========================================================================
def fourier_transform(signal, frequencies, sampled_times, chunk=128):
    """F(f) = integral x(t) exp(-j 2 pi f t) dt, evaluated with trapz.

    The kernel exp(-j 2 pi f t) is an (n_freq x n_time) matrix.  With 4800
    frequencies and 20000 time samples that is 96 million complex numbers -
    about 1.5 GB - so we build it in CHUNKS of `chunk` frequencies at a time.
    Same maths, bounded memory, and much faster because it stays in cache.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    out = np.empty(frequencies.shape, dtype=complex)
    for i in range(0, frequencies.size, chunk):
        block = frequencies[i:i + chunk]
        kernel = np.exp(-2j * np.pi * np.outer(block, sampled_times))
        out[i:i + chunk] = trapz(signal[np.newaxis, :] * kernel,
                                 x=sampled_times, axis=1)
    return out


# ===========================================================================
# 3.  Plot the given function
# ===========================================================================
# t spans a whole number of periods (see header).  20001 samples over 10 s is a
# 2 kHz sampling rate - hugely oversampled for a 9 Hz signal, so the trapz
# integral is accurate to ~1e-12.
sampled_times = np.linspace(-5, 5, 20001)
signal = given_function(sampled_times)

plt.figure(figsize=(11, 5))
plt.plot(sampled_times, signal, lw=1)
plt.title("Given function  f(t)")
plt.xlabel("t")
plt.ylabel("f(t)")
plt.xlim(-1, 1)          # zoom in: the pattern repeats every 1 second
plt.grid(True)

# ===========================================================================
# 4.  Fourier Transform -> find the frequencies
# ===========================================================================
T = sampled_times[-1] - sampled_times[0]      # window length = 10 s

# (a) FINE grid - only for plotting.  It shows the sinc side lobes and makes it
#     obvious why we cannot read the frequencies straight off this curve.
frequencies_fine = np.linspace(-12, 12, 4801)
F_fine = fourier_transform(signal, frequencies_fine, sampled_times)

# (b) MATCHED grid, spacing 1/T - side lobes are sampled exactly at their
#     zeros, so this spectrum is three clean spikes.  See the header.
frequencies = np.arange(-12.0, 12.0 + 0.5 / T, 1.0 / T)
F = fourier_transform(signal, frequencies, sampled_times)
magnitude = np.abs(F)

plt.figure(figsize=(11, 5))
plt.plot(frequencies_fine, np.abs(F_fine), lw=1, alpha=0.6,
         label="fine grid (side-lobe leakage visible)")
plt.stem(frequencies, magnitude, linefmt="C1-", markerfmt="C1o", basefmt=" ",
         label="grid matched to 1/T (leakage-free)")
plt.title("Magnitude spectrum |F(f)| - one spike per constituent sine")
plt.xlabel("frequency f  (Hz)")
plt.ylabel("|F(f)|")
plt.legend()
plt.grid(True)


# --- Peak detection ------------------------------------------------------
# A bin is a peak if it is larger than both neighbours and is a significant
# fraction of the global maximum.  We keep only f > 0: the spectrum of a real
# signal is conjugate-symmetric, so the negative-frequency peaks are mirrors and
# carry no new information.
def find_peaks(mags, rel_threshold=0.5):
    """Indices of local maxima above rel_threshold * global max."""
    is_local_max = (mags[1:-1] > mags[:-2]) & (mags[1:-1] > mags[2:])
    is_big = mags[1:-1] > rel_threshold * mags.max()
    return np.where(is_local_max & is_big)[0] + 1


peak_idx = find_peaks(magnitude)
positive = peak_idx[frequencies[peak_idx] > 0]
detected_freqs = frequencies[positive]

print("=" * 60)
print("FREQUENCIES FOUND FROM THE FOURIER TRANSFORM")
print("=" * 60)
for f_peak, m in zip(detected_freqs, magnitude[positive]):
    print("   f = %6.3f Hz     |F| = %8.3f" % (f_peak, m))
print("=" * 60)

plt.plot(detected_freqs, magnitude[positive], "rv", ms=9,
         label="detected peaks (f > 0)")
plt.legend()


# ===========================================================================
# 5.  Rebuild the signal from the detected frequencies
# ===========================================================================
# The PDF guarantees amplitude 1 and phase 0 for every component.  A component
# with zero phase and unit amplitude is sin(2 pi f t) - and we can confirm the
# choice of sine (rather than cosine) from the FT itself: for a sine, F(f) is
# purely IMAGINARY and negative at f > 0, whereas for a cosine it is purely
# real.  Print it to make the choice evidence-based rather than assumed.
print("\nIs each component a sine or a cosine?")
print("   (sine  -> F(f) purely imaginary;  cosine -> F(f) purely real)")
for f_peak, val in zip(detected_freqs, F[positive]):
    kind = "sine" if abs(val.imag) > abs(val.real) else "cosine"
    print("   f = %5.2f Hz :  F = %9.3f %+9.3fj   -> %s"
          % (f_peak, val.real, val.imag, kind))

reconstructed = np.zeros_like(sampled_times)
for f_peak in detected_freqs:
    reconstructed += np.sin(2 * np.pi * f_peak * sampled_times)

print("\n" + "=" * 60)
print("VERIFICATION")
print("=" * 60)
print("   detected frequencies : %s Hz"
      % np.array2string(np.round(detected_freqs, 3)))
print("   expected (algebra)   : [1. 5. 9.] Hz")
print("   max |f(t) - sum|     : %.3e" % np.abs(signal - reconstructed).max())
print("   RMS  |f(t) - sum|    : %.3e"
      % np.sqrt(np.mean((signal - reconstructed) ** 2)))
print("=" * 60)
print("   f(t) = sin(2*pi*t) + sin(10*pi*t) + sin(18*pi*t)")
print("=" * 60)

plt.figure(figsize=(11, 5))
plt.plot(sampled_times, signal, lw=2.5, label="given f(t)")
plt.plot(sampled_times, reconstructed, "--", lw=1.5,
         label="sum of detected sines")
plt.title("Given function vs the sum of the sines found by the FT")
plt.xlabel("t")
plt.ylabel("amplitude")
plt.xlim(-1, 1)
plt.legend()
plt.grid(True)

# Individual components, for illustration.
plt.figure(figsize=(11, 5))
for f_peak in detected_freqs:
    plt.plot(sampled_times, np.sin(2 * np.pi * f_peak * sampled_times),
             label="sin(2*pi*%.0f*t)" % f_peak)
plt.title("The constituent waves (all amplitude 1, phase 0)")
plt.xlabel("t")
plt.ylabel("amplitude")
plt.xlim(-1, 1)
plt.legend()
plt.grid(True)

plt.show()
