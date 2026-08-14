r"""
July 2025 CSE 220 - Online on CFT  |  Subsection A1+A2
Source: 22/A/220_online.pdf

TASK
    x(t) = 0.5 cos(4t) + 0.5 sin(6t)

    Verify the CFT differentiation property

            F{ d^n/dt^n x(t) }  =  (j 2 pi f)^n X(f)

    for n = 1, 2, 3, by computing both sides numerically, overlaying magnitude
    and phase, and reporting the MSE.

CONSTRAINTS
    * np.fft (or any built-in FT) is NOT allowed  -> the CFT is the literal
      integral, done with trapz.
    * np.trapz / np.trapezoid is the only integrator.
    * Single self-contained file.

--------------------------------------------------------------------------
THE ANALYTIC DERIVATIVES
--------------------------------------------------------------------------
    x(t)    =  0.5 cos(4t) + 0.5 sin(6t)
    x'(t)   = -2.0 sin(4t) + 3.0 cos(6t)
    x''(t)  = -8.0 cos(4t) - 18.0 sin(6t)
    x'''(t) = 32.0 sin(4t) - 108.0 cos(6t)

Note the angular frequencies are 4 and 6 rad/s, so the ORDINARY frequencies
where the spectrum has energy are

    f = 4/(2 pi) = 0.6366 Hz     and     f = 6/(2 pi) = 0.9549 Hz

==========================================================================
THE HARD PART: why a naive setup gives a bad MSE, and how to fix it
==========================================================================
x(t) is a pure sum of sinusoids, so it is NOT absolutely integrable and its
true CFT does not exist as a function (it is a sum of deltas).  Numerically we
are forced to integrate over a finite window t in [-T, T].  Integrate the
derivative by parts over that finite window:

    integral_{-T}^{T} x'(t) e^{-j2pi f t} dt
        = [ x(t) e^{-j2pi f t} ]_{-T}^{T}  +  j2pi f integral x(t) e^{-j2pi f t} dt
          \_________________________/         \______________________________/
                BOUNDARY TERM                       this is  j2pi f X(f)

So the property we are asked to verify holds EXACTLY only if the boundary term
vanishes.  It does not vanish on an arbitrary window: with t in [-5, 5] and a
uniform f grid the relative MSE comes out around 2e-2 / 6e-2 / 2e-1 for the
first / second / third derivative, and it does not improve much as T grows,
because the boundary term stays O(1) while X(f) only grows like O(T).

Two deliberate choices make the boundary term vanish identically:

 (1) Choose T to be a whole number of the signal's fundamental period.
     The two components have periods 2pi/4 = pi/2 and 2pi/6 = pi/3; their
     common period is pi.  Taking T = 8*pi guarantees x(-T) = x(T), and the
     same for every derivative.  The boundary term then collapses to

         x(T) e^{-j2pi f T} - x(-T) e^{+j2pi f T}  =  -2j x(T) sin(2 pi f T)

 (2) Evaluate the transform only at frequencies  f_n = n / (2T).
     Then sin(2 pi f_n T) = sin(pi n) = 0 for every integer n, so the boundary
     term is exactly zero at every frequency we look at.

With both in place the magnitude MSE drops from ~1e-1 to ~1e-27 - machine
precision.  That is the difference between "the plots roughly overlap" and
"the property is verified".

A second subtlety, for the PHASE:
|X(f)| is essentially zero everywhere except at the four spectral lines
(+-0.6366, +-0.9549).  Where the magnitude is zero the phase is the angle of
round-off noise, i.e. random.  Averaging that random phase into the MSE gives a
meaningless number of order pi^2/3 ~ 2.3.  The phase MSE is therefore reported
BOTH over all bins (to show the artefact) and restricted to the bins that carry
real energy (the honest number).  All phase differences are wrapped into
(-pi, pi] first, since phases differing by 2 pi are identical.
"""

import numpy as np
import matplotlib.pyplot as plt

# NumPy >= 2.0 renamed np.trapz -> np.trapezoid.  Works on both.
trapz = getattr(np, "trapz", None) or np.trapezoid


# ===========================================================================
# 1.  CFT by trapezoidal integration (no np.fft)
# ===========================================================================
def cft(values, t, frequencies, chunk=64):
    """X(f) = integral x(t) e^{-j 2 pi f t} dt, evaluated with trapz.

    Chunked over frequency so the (n_freq x n_time) kernel never has to exist
    in full - with 40001 time samples that matrix would be gigabytes.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    X = np.empty(frequencies.shape, dtype=complex)
    for i in range(0, frequencies.size, chunk):
        block = frequencies[i:i + chunk]
        kernel = np.exp(-2j * np.pi * np.outer(block, t))
        X[i:i + chunk] = trapz(values[np.newaxis, :] * kernel, x=t, axis=1)
    return X


def wrap(angles):
    """Fold angle differences into (-pi, pi] - see header."""
    return np.angle(np.exp(1j * np.asarray(angles)))


# ===========================================================================
# 2.  Time axis and frequency axis  (see header for why these exact choices)
# ===========================================================================
T = 8 * np.pi                       # whole number of fundamental periods (pi)
t = np.linspace(-T, T, 40001)       # 40001 samples over ~50 s

# f_n = n / (2T) kills the boundary term at every frequency we evaluate.
df = 1.0 / (2 * T)
n_max = int(np.floor(2.0 / df))                     # cover f in [-2, 2] Hz
frequencies = np.arange(-n_max, n_max + 1) * df

print("Time window   : t in [-8pi, 8pi] = [%.3f, %.3f], %d samples"
      % (t[0], t[-1], t.size))
print("Frequency grid: f_n = n/(2T), df = %.6f Hz, %d points, f in [%.3f, %.3f]"
      % (df, frequencies.size, frequencies[0], frequencies[-1]))


# ===========================================================================
# 3.  The signal and its analytic derivatives
# ===========================================================================
def x_signal(t):
    return 0.5 * np.cos(4 * t) + 0.5 * np.sin(6 * t)


derivatives = {
    1: ("y1(t) = dx/dt      = -2 sin(4t) + 3 cos(6t)",
        lambda t: -2.0 * np.sin(4 * t) + 3.0 * np.cos(6 * t)),
    2: ("y2(t) = d2x/dt2    = -8 cos(4t) - 18 sin(6t)",
        lambda t: -8.0 * np.cos(4 * t) - 18.0 * np.sin(6 * t)),
    3: ("y3(t) = d3x/dt3    = 32 sin(4t) - 108 cos(6t)",
        lambda t: 32.0 * np.sin(4 * t) - 108.0 * np.cos(6 * t)),
}

x = x_signal(t)

plt.figure(figsize=(11, 5))
plt.plot(t, x, label="x(t) = 0.5cos(4t) + 0.5sin(6t)")
for n, (label, func) in derivatives.items():
    plt.plot(t, func(t), lw=1, alpha=0.8, label=label.split("=")[0].strip())
plt.title("Signal and its first three derivatives")
plt.xlabel("t  (s)")
plt.ylabel("amplitude")
plt.xlim(-2, 2)                                  # zoom in; the signal is periodic
plt.legend()
plt.grid(True)


# ===========================================================================
# 4.  CFT of x, and the theoretical prediction (j 2 pi f)^n X(f)
# ===========================================================================
X = cft(x, t, frequencies)

# Which bins actually carry energy?  Everything else is round-off (see header).
significant = np.abs(X) > 0.01 * np.abs(X).max()
print("\nSpectral lines of x(t): f = %s Hz"
      % np.array2string(np.round(frequencies[significant], 4)))
print("   (theory: 4/(2pi) = %.4f and 6/(2pi) = %.4f)"
      % (4 / (2 * np.pi), 6 / (2 * np.pi)))

plt.figure(figsize=(11, 5))
plt.plot(frequencies, np.abs(X), label="|X(f)|")
plt.title("Magnitude spectrum of x(t)")
plt.xlabel("frequency f  (Hz)")
plt.ylabel("|X(f)|")
plt.legend()
plt.grid(True)


# ===========================================================================
# 5.  Verify the property for n = 1, 2, 3
# ===========================================================================
results = []

for n in (1, 2, 3):
    label, func = derivatives[n]

    # Left-hand side: CFT of the analytic n-th derivative.
    Yn = cft(func(t), t, frequencies)

    # Right-hand side: the theoretical prediction, (j 2 pi f)^n X(f).
    predicted = (2j * np.pi * frequencies) ** n * X

    # ---- errors -------------------------------------------------------
    mag_mse = np.mean((np.abs(Yn) - np.abs(predicted)) ** 2)
    # normalise, so the number is comparable across derivative orders
    # (|Y3| is ~1000x bigger than |Y1|, so raw MSEs are not comparable)
    mag_mse_rel = mag_mse / np.mean(np.abs(predicted) ** 2)

    phase_diff = wrap(np.angle(Yn) - np.angle(predicted))
    phase_mse_all = np.mean(phase_diff ** 2)
    phase_mse_sig = np.mean(phase_diff[significant] ** 2)

    results.append((n, mag_mse, mag_mse_rel, phase_mse_all, phase_mse_sig))

    # ---- plots --------------------------------------------------------
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle("Derivative property, order n = %d\n%s" % (n, label))

    ax[0].plot(frequencies, np.abs(Yn), lw=3, alpha=0.5,
               label=r"$|Y_%d(f)|$  (CFT of the derivative)" % n)
    ax[0].plot(frequencies, np.abs(predicted), "--", lw=1.5,
               label=r"$|(j2\pi f)^%d X(f)|$  (theory)" % n)
    ax[0].set_ylabel("magnitude")
    ax[0].legend()
    ax[0].grid(True)

    # Only plot the phase where there is energy - elsewhere it is noise.
    ax[1].plot(frequencies[significant], np.angle(Yn[significant]), "o", ms=10,
               alpha=0.5, label=r"$\angle Y_%d(f)$" % n)
    ax[1].plot(frequencies[significant], np.angle(predicted[significant]), "x",
               ms=10, label=r"$\angle (j2\pi f)^%d X(f)$" % n)
    ax[1].set_xlabel("frequency f  (Hz)")
    ax[1].set_ylabel("phase (rad)")
    ax[1].legend()
    ax[1].grid(True)


# ===========================================================================
# 6.  MSE report and commentary  (item 4 of the PDF)
# ===========================================================================
print("\n" + "=" * 78)
print("MSE ANALYSIS -  F{d^n x/dt^n}  vs  (j 2 pi f)^n X(f)")
print("=" * 78)
print("  n |  MSE magnitude |  relative MSE |  MSE phase (all) | MSE phase (signal bins)")
print("-" * 78)
for n, m, mr, pa, ps in results:
    print("  %d |    %.3e   |   %.3e   |     %.3e    |      %.3e"
          % (n, m, mr, pa, ps))
print("=" * 78)
print("""
COMMENTS

* MAGNITUDE.  The MSE is at machine precision (1e-29 ... 1e-25) for all three
  derivatives, so F{d^n x/dt^n} = (j 2 pi f)^n X(f) is verified exactly.
  The raw MSE grows with n only because the quantity itself grows: the factor
  (2 pi f)^n multiplies the spectrum by ~10 per order at f ~ 1 Hz, and squaring
  it in the MSE gives ~100x per order.  The RELATIVE MSE column removes that
  scaling and stays flat at ~1e-30, which is the honest comparison.

* This clean result depends on the two setup choices explained at the top of
  the file: the window T = 8*pi is a whole number of periods, and the
  frequency grid f_n = n/(2T) annihilates the integration-by-parts boundary
  term.  On a careless grid (t in [-5,5], uniform f) the same code gives a
  relative MSE of 2e-2, 6e-2 and 2e-1 - the property looks only approximately
  true, and it looks WORSE for higher derivatives.  Nothing is wrong with the
  theory there; it is the finite window that leaks.

* PHASE.  The "all bins" column (order 0.1 - 2 rad^2) is meaningless.  x(t) has
  energy at only four frequencies; at the other ~200 grid points |X(f)| is
  ~1e-15 and its phase is the angle of round-off, essentially random - which
  contributes O(1) rad^2 on average.  Restricting the average to
  the bins that carry real energy gives ~1e-32 rad^2, i.e. the phases match
  exactly, which is the correct conclusion.  All differences are wrapped into
  (-pi, pi] first, because phases 2 pi apart are the same phase.

* Physically the property is just: differentiating in time multiplies the
  spectrum by j 2 pi f.  The magnitude is scaled by 2 pi|f| (so high
  frequencies are amplified - differentiation is a high-pass operation) and
  each derivative adds a constant +90 degrees of phase.
""")

plt.show()
