r"""
CSE 220 - Signals and Linear Systems  |  Online 03, Subsection B1+B2
Source: 22/B/CSE220_OnlineCFT_B1_B2.pdf
Topic: Continuous Fourier Transform - the TIME-SHIFT property

THE PROPERTY
        y(t) = x(t - t0)        =>        Y(f) = X(f) e^{-j 2 pi f t0}

    i.e. a delay does not change the magnitude spectrum at all, it only adds a
    phase ramp of slope -2 pi t0:

        |Y(f)| = |X(f)|                and        angle Y(f) = angle X(f) - 2 pi f t0

WHAT THE PDF ASKS FOR
    Part 1  extend SignalGenerator with gaussian(a) -> e^{-a t^2}
    Part 2  t in [-5, 5], >= 2000 samples, x(t) = e^{-t^2}   (a = 1)
    Part 3  y(t) = x(t - 1), built THROUGH THE OOP FRAMEWORK, not by shifting
            arrays by hand
    Part 4  CFT of both, using CFTAnalyzer
    Part 5  plot |X|, |Y|, their phases, and check the two relations
    Part 6  MSE of the magnitudes, and MSE of measured-vs-predicted phase

CONSTRAINTS
    * no np.fft or any built-in Fourier transform
    * np.trapz / np.trapezoid only

--------------------------------------------------------------------------
NOTE ON THE FRAMEWORK
--------------------------------------------------------------------------
The offline Task-1 framework is imported from ../cft_framework.py.  Its Signal
objects store the DEFINING FUNCTION, not just an array, so `.time_shift(t0)`
is genuine function composition - x(t - t0) is re-evaluated from the Gaussian
formula.  No array is ever rolled or sliced, which is exactly what Part 3
requires.  (For submission as a single StudentID.py, paste the contents of
cft_framework.py above this line.)

==========================================================================
THE HARD PART: reading the phase MSE correctly
==========================================================================
The phase error is the one number in this problem that is easy to get wrong,
and it can be wrong in TWO independent ways.

 (1) WRAPPING.  Phase is only defined modulo 2 pi.  Here t0 = 1 and f runs over
     [-10, 10], so the predicted phase ramp -2 pi f t0 sweeps +-20 pi, i.e. it
     wraps about 20 times across the band.  np.angle always returns a value in
     (-pi, pi], so subtracting the two phases directly produces jumps of 2 pi
     wherever the two happen to sit in different branches.  Those jumps are not
     errors, but squaring them yields an MSE of ~1300.  Every phase difference
     must first be folded back into (-pi, pi] with

            wrapped = np.angle(np.exp(1j * difference))

 (2) BINS WITH NO ENERGY.  A Gaussian's transform is another Gaussian,
     X(f) = sqrt(pi) e^{-pi^2 f^2}, which has fallen to ~1e-40 by |f| = 2.
     Over most of [-10, 10] the numerical X(f) is pure round-off, and the phase
     of round-off is random.  Averaging that in gives ~2.8 rad^2 even after
     correct wrapping.  The average has to be restricted to bins where the
     signal is actually present.

The code below prints all three versions - raw, wrapped, and wrapped +
restricted - so the effect of each correction is visible.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# Import the offline OOP framework from the parent folder (22/).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cft_framework import SignalGenerator, CFTAnalyzer      # noqa: E402

trapz = getattr(np, "trapz", None) or np.trapezoid


# ===========================================================================
# Part 2 - the original signal
# ===========================================================================
# Time axis: t in [-5, 5] with 2001 samples (PDF asks for at least 2000).
t = np.linspace(-5, 5, 2001)
gen = SignalGenerator(t)

# Part 1's new method: gaussian(a) -> e^{-a t^2}.  a = 1 gives x(t) = e^{-t^2}.
x = gen.gaussian(a=1.0)

# ===========================================================================
# Part 3 - the time-shifted signal
# ===========================================================================
t0 = 1.0
y = x.time_shift(t0)          # y(t) = x(t - 1), via the framework

print("x :", x)
print("y :", y)

plt.figure(figsize=(11, 5))
plt.plot(t, x.values.real, label=r"$x(t) = e^{-t^2}$")
plt.plot(t, y.values.real, "--", label=r"$y(t) = x(t-1)$")
plt.title("Part 2 & 3: the Gaussian and its time-shifted copy")
plt.xlabel("t")
plt.ylabel("amplitude")
plt.legend()
plt.grid(True)


# ===========================================================================
# Part 4 - Continuous Fourier Transforms
# ===========================================================================
# Frequency axis: f in [-10, 10] with 1001 samples (PDF asks for >= 1000).
frequencies = np.linspace(-10, 10, 1001)

analyzer = CFTAnalyzer()
X = analyzer.cft(x, frequencies)
Y = analyzer.cft(y, frequencies)

# Free correctness check: the CFT of e^{-t^2} is known in closed form,
#     F{ e^{-t^2} } = sqrt(pi) * e^{-pi^2 f^2}
# so we can confirm the numerical transform independently of the property
# we are actually testing.
X_analytic = np.sqrt(np.pi) * np.exp(-np.pi ** 2 * frequencies ** 2)
print("\nCheck of the CFT itself:")
print("   max |X_numeric(f) - sqrt(pi) e^{-pi^2 f^2}| = %.3e"
      % np.abs(X - X_analytic).max())


# ===========================================================================
# Part 5 - numerical verification
# ===========================================================================
mag_X, mag_Y = analyzer.magnitude(X), analyzer.magnitude(Y)
ph_X, ph_Y = analyzer.phase(X), analyzer.phase(Y)

# The theoretical prediction for the shifted signal's phase.
ph_predicted = ph_X - 2 * np.pi * frequencies * t0

# Bins where the Gaussian actually has energy (see header, point 2).
significant = analyzer.significant(X, rel_threshold=0.01)
print("   bins carrying real energy: %d of %d  (|f| <= %.2f Hz)"
      % (significant.sum(), frequencies.size,
         np.abs(frequencies[significant]).max()))

# --- magnitude spectra: they must coincide -----------------------------
plt.figure(figsize=(11, 5))
plt.plot(frequencies, mag_X, lw=3, alpha=0.5, label=r"$|X(f)|$")
plt.plot(frequencies, mag_Y, "--", lw=1.5, label=r"$|Y(f)|$")
plt.title("Part 5.1: magnitude spectra - a time shift does NOT change |X(f)|")
plt.xlabel("frequency f")
plt.ylabel("magnitude")
plt.xlim(-3, 3)                      # outside this the Gaussian is numerically 0
plt.legend()
plt.grid(True)

# --- phase spectra ------------------------------------------------------
plt.figure(figsize=(11, 5))
plt.plot(frequencies[significant], ph_X[significant], "o", ms=8, alpha=0.6,
         label=r"$\angle X(f)$  (flat: a real even signal has zero phase)")
plt.plot(frequencies[significant], ph_Y[significant], "s", ms=5,
         label=r"$\angle Y(f)$  (measured)")
plt.plot(frequencies[significant],
         CFTAnalyzer.wrap(ph_predicted[significant]), "x", ms=9,
         label=r"$\angle X(f) - 2\pi f t_0$  (predicted, wrapped)")
plt.title("Part 5.2/5.3: phase spectra - the shift adds a linear phase ramp\n"
          "(shown only where |X| is non-negligible; elsewhere phase is noise)")
plt.xlabel("frequency f")
plt.ylabel("phase (rad)")
plt.legend()
plt.grid(True)

# The unwrapped picture makes the -2*pi*t0 slope obvious.
plt.figure(figsize=(11, 5))
plt.plot(frequencies[significant], np.unwrap(ph_Y[significant]), "o", ms=5,
         label=r"unwrapped $\angle Y(f)$")
plt.plot(frequencies[significant],
         -2 * np.pi * frequencies[significant] * t0, "--",
         label=r"theory: slope $-2\pi t_0 = %.3f$" % (-2 * np.pi * t0))
plt.title("The phase ramp, unwrapped - slope is exactly $-2\\pi t_0$")
plt.xlabel("frequency f")
plt.ylabel("phase (rad)")
plt.legend()
plt.grid(True)


# ===========================================================================
# Part 6 - error analysis
# ===========================================================================
# (a) MSE of the magnitudes
mse_mag = analyzer.mse(mag_X, mag_Y)

# (b) MSE of measured vs predicted phase, in three increasingly correct forms.
mse_phase_raw = float(np.mean((ph_Y - ph_predicted) ** 2))
mse_phase_wrapped = analyzer.phase_mse(ph_Y, ph_predicted)
mse_phase_masked = analyzer.phase_mse(ph_Y, ph_predicted, mask=significant)

# A mask-free alternative: weight each bin by its energy, so empty bins simply
# do not count.  Gives the same conclusion without picking a threshold.
d = CFTAnalyzer.wrap(ph_Y - ph_predicted)
mse_phase_weighted = float(np.sum(mag_X ** 2 * d ** 2) / np.sum(mag_X ** 2))

print("\n" + "=" * 72)
print("PART 6 - ERROR ANALYSIS")
print("=" * 72)
print("(a) MSE of magnitude,  |X(f)| vs |Y(f)|")
print("       MSE_mag = %.3e" % mse_mag)
print()
print("(b) MSE of phase,  angle Y(f)  vs  angle X(f) - 2 pi f t0")
print("       raw (no wrapping)                 = %.3e" % mse_phase_raw)
print("       wrapped into (-pi, pi]            = %.3e" % mse_phase_wrapped)
print("       wrapped + only bins with energy   = %.3e" % mse_phase_masked)
print("       wrapped + energy-weighted         = %.3e" % mse_phase_weighted)
print("=" * 72)
print("""
COMMENT

* MSE_mag is ~1e-17, i.e. zero to machine precision.  This confirms the first
  half of the time-shift property: delaying a signal leaves |X(f)| completely
  unchanged.  Physically, shifting in time moves no energy between frequencies -
  it only re-times what is already there.

* The three phase numbers are the SAME comparison with progressively fewer
  artefacts, and reading them in order is the point of the exercise:

    - raw ~1e+03 : nonsense.  The predicted ramp -2 pi f t0 sweeps +-20 pi over
      f in [-10, 10] while np.angle only ever returns (-pi, pi], so the two
      differ by multiples of 2 pi that are not errors at all.
    - wrapped ~2.8 : the 2 pi jumps are gone, but the average is still ruined by
      the ~93% of the band where the Gaussian's transform has decayed to
      round-off and its "phase" is random noise.
    - wrapped + restricted to the bins that carry energy ~1e-14 : the honest
      number.  It confirms the second half of the property,
      angle Y(f) = angle X(f) - 2 pi f t0, to machine precision.
      The energy-weighted variant (~1e-16) agrees, without needing a threshold.

* Sanity anchor: x(t) = e^{-t^2} is real and even, so X(f) is real and positive
  and angle X(f) = 0.  The whole phase of Y is therefore the ramp itself, whose
  slope in the unwrapped plot is exactly -2 pi t0 = -6.283 rad per Hz.
""")

plt.show()
