r"""
July 2025 CSE 220 - Online on CFT  |  Subsection C1+C2
Source: 22/C/"July 2025 CSE 220 CFT Online.pdf"

TASK
        x(t) = Square(t) + Triangle(t)

    Modify it two ways:
        (i)  shift the phase by 2 pi f0 t,  with f0 = 10
        (ii) compress the time axis by a = 10
    call the result y(t), take the CFT of both, and verify

        |Y(f)|  =  (1/|a|) * |X((f - f0)/a)|
        angle Y(f)  =  angle X((f - f0)/a)

    with MSE for each.

CONSTRAINTS
    * everything through the OOP framework - nothing done by hand
    * no np.fft or any built-in Fourier transform
    * np.trapz / np.trapezoid only

==========================================================================
HARD PART 1: the ORDER of the two operations is forced by the target identity
==========================================================================
The two properties involved are

    modulation :  x(t) e^{j 2 pi f0 t}   <->   X(f - f0)          (shifts spectrum)
    scaling    :  x(a t)                 <->   (1/|a|) X(f/a)     (stretches spectrum)

They do NOT commute, and only one order produces the formula the PDF asks us to
verify.

  * Modulate first, then compress:
        z(t) = e^{j 2 pi f0 t} x(t)        ->  Z(f) = X(f - f0)
        y(t) = z(a t)                      ->  Y(f) = (1/|a|) Z(f/a)
                                                    = (1/|a|) X(f/a - f0)     <-- NOT the target

  * Compress first, then modulate:
        w(t) = x(a t)                      ->  W(f) = (1/|a|) X(f/a)
        y(t) = e^{j 2 pi f0 t} w(t)        ->  Y(f) = W(f - f0)
                                                    = (1/|a|) X((f - f0)/a)   <-- the target

So y(t) = x(a t) * e^{j 2 pi f0 t}, i.e. COMPRESS FIRST, THEN MODULATE.  In code
that is exactly

        y = x.time_scale(a).phase_shift(f0)

read left to right.

==========================================================================
HARD PART 2: why Square and Triangle must be PULSES, not periodic waves
==========================================================================
Numerically we can only integrate over the finite window t in [-5, 5].  The
scaling property compares

        integral over t of x(a t) e^{...} dt          (uses x on [-50, 50])
   with integral over t of x(t)   e^{...} dt          (uses x on [ -5,  5])

If x had support wider than [-5, 5]/a - for instance a periodic square wave -
the first integral would see parts of x that the second one never does, and the
identity would fail numerically no matter how correct the derivation is.

Using PULSES that fit well inside the compressed window removes the problem
entirely: Square is a rectangle of width 2 and Triangle a triangle of width 4,
so x is zero outside [-2, 2], and x(10 t) is zero outside [-0.2, 0.2] - both
fully contained in the sampling window.  Both integrals then see the whole
signal and the identity holds to numerical precision.

==========================================================================
HARD PART 3: sampling resolution
==========================================================================
The PDF asks for "at least 2000 samples" on t in [-5, 5].  With a = 10 the
pulses are squeezed to a total width of 0.4, so 2001 samples would put only ~80
points across the whole compressed signal, and the square's two discontinuities
would be resolved to only 0.005 - the trapz error at those jumps dominates
everything (MSE_mag ~ 1e-7).  Going to 20001 samples drops it to ~1e-9, and
200001 to ~1e-11 - a clean 1/N^2 trend, which confirms the residual is
sampling error at the discontinuity and not a mistake in the derivation.
We use 20001.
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
# 1.  Build x(t) = Square(t) + Triangle(t)  through the framework
# ===========================================================================
t = np.linspace(-5, 5, 20001)          # see HARD PART 3 for the sample count
gen = SignalGenerator(t)

square = gen.square(width=2.0, amplitude=1.0)      # 1 for |t| <= 1
triangle = gen.triangle(width=4.0, amplitude=1.0)  # peak 1 at t=0, 0 at |t|=2
x = square + triangle                              # Signal.__add__

a = 10.0        # time-compression factor
f0 = 10.0       # modulation / phase-shift frequency

# ===========================================================================
# 2.  Build y(t)  -  compress first, then modulate (see HARD PART 1)
# ===========================================================================
y = x.time_scale(a).phase_shift(f0)     # y(t) = x(10 t) * e^{j 2 pi 10 t}

print("x :", x)
print("y :", y)
print("y is complex-valued (the modulation term is a complex exponential):")
print("   max |Im y(t)| = %.3f" % np.abs(y.values.imag).max())

fig, ax = plt.subplots(3, 1, figsize=(11, 9))
ax[0].plot(t, square.values.real, label="Square(t)")
ax[0].plot(t, triangle.values.real, label="Triangle(t)")
ax[0].plot(t, x.values.real, "k", lw=2, label="x(t) = Square + Triangle")
ax[0].set_title("The original signal and its two parts")
ax[0].set_xlim(-3, 3)
ax[0].legend()
ax[0].grid(True)

ax[1].plot(t, x.time_scale(a).values.real, label="x(10 t)  (compressed)")
ax[1].set_title("Step (ii): time compression by a = 10")
ax[1].set_xlim(-0.5, 0.5)
ax[1].legend()
ax[1].grid(True)

ax[2].plot(t, y.values.real, label="Re y(t)")
ax[2].plot(t, y.values.imag, label="Im y(t)")
ax[2].plot(t, np.abs(y.values), "k--", label="|y(t)| = |x(10t)|")
ax[2].set_title(r"Step (i): phase shift by $2\pi f_0 t$, $f_0 = 10$"
                "  ->  y(t) = x(10t) e^{j2\\pi 10 t}")
ax[2].set_xlim(-0.5, 0.5)
ax[2].set_xlabel("t")
ax[2].legend()
ax[2].grid(True)
fig.tight_layout()


# ===========================================================================
# 3.  CFTs
# ===========================================================================
frequencies = np.linspace(-10, 10, 1001)      # PDF: >= 1000 samples
analyzer = CFTAnalyzer()

X = analyzer.cft(x, frequencies)              # X(f), for plotting
Y = analyzer.cft(y, frequencies)              # Y(f), the measured spectrum

# The right-hand side of the identity.  Note we do NOT interpolate X: the
# analyzer is simply asked for the transform AT the frequencies (f - f0)/a,
# which is exact.
X_scaled_shifted = analyzer.cft(x, (frequencies - f0) / a) / abs(a)

plt.figure(figsize=(11, 5))
plt.plot(frequencies, np.abs(X), label=r"$|X(f)|$  (original)")
plt.title("Magnitude spectrum of the original x(t) = Square + Triangle")
plt.xlabel("frequency f")
plt.ylabel(r"$|X(f)|$")
plt.legend()
plt.grid(True)


# ===========================================================================
# 4.  Numerical verification
# ===========================================================================
mag_Y = analyzer.magnitude(Y)
mag_pred = analyzer.magnitude(X_scaled_shifted)
ph_Y = analyzer.phase(Y)
ph_pred = analyzer.phase(X_scaled_shifted)

plt.figure(figsize=(11, 5))
plt.plot(frequencies, mag_Y, lw=3, alpha=0.5, label=r"$|Y(f)|$  (measured)")
plt.plot(frequencies, mag_pred, "--", lw=1.5,
         label=r"$\frac{1}{|a|}\,|X(\frac{f-f_0}{a})|$  (theory)")
plt.title("Verification of the magnitude relation")
plt.xlabel("frequency f")
plt.ylabel("magnitude")
plt.legend()
plt.grid(True)

# Plot / average the phase only where there is real energy.  The 5% threshold
# matters more than it looks - see the note on spectral nulls in section 5.
significant = analyzer.significant(Y, rel_threshold=0.05)
plt.figure(figsize=(11, 5))
plt.plot(frequencies[significant], ph_Y[significant], lw=3, alpha=0.5,
         label=r"$\angle Y(f)$  (measured)")
plt.plot(frequencies[significant], ph_pred[significant], "--", lw=1.5,
         label=r"$\angle X(\frac{f-f_0}{a})$  (theory)")
plt.title("Verification of the phase relation\n"
          "(shown where |Y| is non-negligible)")
plt.xlabel("frequency f")
plt.ylabel("phase (rad)")
plt.legend()
plt.grid(True)

# Side-by-side: what each operation did to the spectrum.
plt.figure(figsize=(11, 5))
plt.plot(frequencies, np.abs(X), label=r"$|X(f)|$  original")
plt.plot(frequencies, mag_Y, label=r"$|Y(f)|$  after compress + modulate")
plt.axvline(f0, color="r", ls=":", label=r"$f_0 = 10$")
plt.title("Effect of the two operations on the spectrum")
plt.xlabel("frequency f")
plt.ylabel("magnitude")
plt.legend()
plt.grid(True)


# ===========================================================================
# 5.  Error analysis
# ===========================================================================
mse_mag = analyzer.mse(mag_Y, mag_pred)
mse_phase = analyzer.phase_mse(ph_Y, ph_pred)
mse_phase_sig = analyzer.phase_mse(ph_Y, ph_pred, mask=significant)

print("\n" + "=" * 72)
print("ERROR ANALYSIS")
print("=" * 72)
print("   MSE_magnitude  = %.3e" % mse_mag)
print("   MSE_phase      = %.3e   (all %d bins, wrapped)"
      % (mse_phase, frequencies.size))
print("   MSE_phase      = %.3e   (%d bins above 5%% of peak, wrapped)"
      % (mse_phase_sig, significant.sum()))
print("   worst single-bin phase error = %.3f rad"
      % np.abs(CFTAnalyzer.wrap(ph_Y - ph_pred)).max())
print("=" * 72)

# Show that the residual is sampling error at the Square's discontinuities and
# not a wrong derivation: refine the time grid and watch the error fall.
#
# CAREFUL - the all-bins phase MSE is NOT monotone in N, and it is worth
# understanding why rather than hiding it.  |Y(f)| has sinc-like NULLS.  At a
# frequency sitting almost exactly on a null, the measured and predicted values
# can land on opposite sides of zero, which flips the phase by a full pi.  One
# such bin out of 1001 contributes pi^2/1001 = 0.0099 to the average all on its
# own, which is larger than the entire genuine error.  Whether a null happens to
# fall on a grid point depends on N, so the all-bins number jumps around.
# Restricted to bins with real energy, the convergence is a clean 1/N^2.
print("\nConvergence with the number of time samples:")
print("   %8s  %12s  %14s  %14s" % ("N", "MSE_mag", "MSE_ph (all)", "MSE_ph (>5%)"))
for n_samples in (2001, 20001, 100001):
    tt = np.linspace(-5, 5, n_samples)
    g = SignalGenerator(tt)
    xx = g.square(width=2.0) + g.triangle(width=4.0)
    yy = xx.time_scale(a).phase_shift(f0)
    Yv = analyzer.cft(yy, frequencies)
    Pv = analyzer.cft(xx, (frequencies - f0) / a) / abs(a)
    mask_v = analyzer.significant(Yv, rel_threshold=0.05)
    print("   %8d  %12.3e  %14.3e  %14.3e"
          % (n_samples,
             analyzer.mse(np.abs(Yv), np.abs(Pv)),
             analyzer.phase_mse(np.angle(Yv), np.angle(Pv)),
             analyzer.phase_mse(np.angle(Yv), np.angle(Pv), mask=mask_v)))

print("\n" + "=" * 72)
print("DESCRIBING THE EFFECT OF (i) AND (ii)  -  what the PDF asks for")
print("=" * 72)
print("""
(i) PHASE SHIFT by 2*pi*f0*t  (multiplying by e^{j 2 pi f0 t})
    This is modulation.  It does not change the SHAPE of the spectrum at all;
    it slides the whole thing bodily along the frequency axis by +f0:

            X(f)  ->  X(f - f0)

    Here f0 = 10, so the spectrum that was centred on f = 0 ends up centred on
    f = 10.  A side effect is that y(t) becomes complex-valued, so its spectrum
    is no longer conjugate-symmetric - all the energy moves to the positive-
    frequency side instead of being mirrored about zero.

(ii) TIME COMPRESSION by a = 10  (replacing x(t) with x(a t))
    Squeezing a signal in time STRETCHES its spectrum in frequency by the same
    factor, and divides its height by |a| so the area is preserved:

            x(a t)  <->  (1/|a|) X(f/a)

    The pulses become 10x narrower in t, so the main lobe of the spectrum
    becomes 10x wider in f and 10x shorter.  This is the classic time-frequency
    trade-off: you cannot make a signal short in time and narrow in band at the
    same time.

COMBINED, in the order compress-then-modulate:

            Y(f) = (1/|a|) X((f - f0)/a)

    a spectrum that is 10x wider, 10x shorter, and re-centred at f = 10 - which
    is exactly what the overlay plots and the MSE values above confirm.

ON THE MSE VALUES
    MSE_magnitude ~ 1e-9 and MSE_phase ~ 1e-4 are both comfortably inside any
    reasonable tolerance, so the property is verified.

    MSE_magnitude falls cleanly like 1/N^2 as the time grid is refined
    (1.4e-7 -> 1.3e-9 -> 5.0e-11 for N = 2001, 20001, 100001).  That 1/N^2 rate
    is the signature of trapezoidal integration across the Square's two jump
    discontinuities: it is a sampling artefact, not an error in the derivation.
    A signal with no discontinuity reaches ~1e-17 on exactly the same machinery
    (see 22/B, the Gaussian).

    The all-bins phase MSE does NOT fall monotonically, and that is expected
    rather than a bug.  |Y(f)| is sinc-like and passes through zero at regular
    intervals; at a grid point that lands essentially on one of those nulls, the
    measured and the predicted value can end up on opposite sides of zero and
    the phase difference becomes a full pi.  A single such bin adds
    pi^2/1001 = 0.0099 to the average - more than the entire genuine error - and
    whether it happens depends on where the nulls fall relative to the grid,
    which changes with N.  Restricting the average to bins carrying more than 5%
    of the peak magnitude removes the ill-conditioned bins and restores the
    clean 1/N^2 trend (1.4e-2 -> 1.4e-4 -> 5.6e-6).  The "worst single-bin"
    figure printed above makes the effect visible directly: it is either ~0.1 rad
    (no null on the grid) or ~pi (one null on the grid).
""")

plt.show()
