"""
Shared OOP framework for the CSE 220 Continuous-Fourier-Transform onlines.

Both 22/B and 22/C say "use the OOP framework developed in Task 1 of the offline
assignment".  That offline file is not in this repository, so this module is a
clean re-implementation of it, written to match what the two problem statements
actually ask for:

    SignalGenerator  - builds signals on a fixed time axis
                       .gaussian(a)   -> e^{-a t^2}      (22/B Part 1)
                       .square(...)   -> rectangular pulse
                       .triangle(...) -> triangular pulse
    Signal           - a signal object that knows how to transform ITSELF
                       .time_shift(t0)   -> x(t - t0)
                       .time_scale(a)    -> x(a t)
                       .phase_shift(f0)  -> x(t) e^{j 2 pi f0 t}
                       s1 + s2           -> sum of two signals
    CFTAnalyzer      - CFT / inverse CFT and the error metrics

--------------------------------------------------------------------------
DESIGN NOTE - why Signal stores a FUNCTION and not just an array
--------------------------------------------------------------------------
22/B says, in bold: "The time shift must be implemented using the OOP
framework.  Do not manually shift arrays."  If a Signal were only a sampled
array, the only way to shift it would be np.roll / slicing - exactly what is
forbidden, and also wrong at the edges.

So every Signal carries `func`, a callable that evaluates the signal at ANY
time.  A shift is then just function composition:

        x.time_shift(t0)  ->  new func = lambda tt: old_func(tt - t0)

and the samples are obtained by re-evaluating that composed function on the
time axis.  Nothing is ever rolled or sliced.  The same mechanism gives exact
time scaling and modulation for free.

--------------------------------------------------------------------------
CONSTRAINTS HONOURED
--------------------------------------------------------------------------
  * No np.fft, no built-in Fourier transform anywhere - the CFT is the literal
    integral, evaluated with trapz.
  * np.trapz / np.trapezoid is the only integrator used.
"""

import numpy as np

# NumPy >= 2.0 renamed np.trapz -> np.trapezoid.  This works on both.
trapz = getattr(np, "trapz", None) or np.trapezoid


# ===========================================================================
#  Signal
# ===========================================================================
class Signal:
    """A signal sampled on a time axis, which also remembers its definition.

    Attributes
    ----------
    t     : the time axis (1-D array)
    func  : callable, func(t) -> signal values at those times
    values: func(t), cached
    name  : label used in plots / printouts
    """

    def __init__(self, t, func, name="x(t)"):
        self.t = np.asarray(t, dtype=float)
        self.func = func
        self.values = np.asarray(func(self.t))
        self.name = name

    # -- transformations ----------------------------------------------------
    def time_shift(self, t0):
        """y(t) = x(t - t0).

        Implemented by composing the definition, NOT by shifting the array.
        """
        return Signal(self.t,
                      lambda tt, f=self.func, s=t0: f(tt - s),
                      name="%s shifted by %g" % (self.name, t0))

    def time_scale(self, a):
        """y(t) = x(a*t).   a > 1 compresses the signal in time."""
        return Signal(self.t,
                      lambda tt, f=self.func, k=a: f(k * tt),
                      name="%s time-scaled by %g" % (self.name, a))

    def phase_shift(self, f0):
        """y(t) = x(t) * exp(+j 2 pi f0 t).

        "Shifting the phase by 2*pi*f0*t" means multiplying by this complex
        exponential.  In the frequency domain it slides the whole spectrum up
        by f0:   Y(f) = X(f - f0).
        """
        return Signal(self.t,
                      lambda tt, f=self.func, k=f0:
                          f(tt) * np.exp(2j * np.pi * k * tt),
                      name="%s phase-shifted by 2*pi*%g*t" % (self.name, f0))

    # -- algebra ------------------------------------------------------------
    def __add__(self, other):
        """x1(t) + x2(t), again by composing the definitions."""
        if not isinstance(other, Signal):
            return NotImplemented
        return Signal(self.t,
                      lambda tt, f=self.func, g=other.func: f(tt) + g(tt),
                      name="%s + %s" % (self.name, other.name))

    def __repr__(self):
        return "Signal(%s, %d samples)" % (self.name, self.t.size)


# ===========================================================================
#  SignalGenerator
# ===========================================================================
class SignalGenerator:
    """Factory that builds Signal objects on a shared time axis."""

    def __init__(self, t):
        self.t = np.asarray(t, dtype=float)

    def gaussian(self, a):
        """x(t) = exp(-a * t^2).

        `a` controls the width: larger a -> narrower pulse.
        (This is the method 22/B Part 1 asks us to add to the framework.)
        """
        return Signal(self.t,
                      lambda tt, k=a: np.exp(-k * tt ** 2),
                      name="gaussian(a=%g)" % a)

    def square(self, width=2.0, amplitude=1.0):
        """Rectangular pulse: `amplitude` for |t| <= width/2, else 0."""
        return Signal(self.t,
                      lambda tt, w=width, A=amplitude:
                          np.where(np.abs(tt) <= w / 2.0, A, 0.0),
                      name="square(width=%g)" % width)

    def triangle(self, width=4.0, amplitude=1.0):
        """Triangular pulse: peak `amplitude` at t = 0, zero at |t| = width/2."""
        return Signal(self.t,
                      lambda tt, w=width, A=amplitude:
                          np.where(np.abs(tt) <= w / 2.0,
                                   A * (1.0 - 2.0 * np.abs(tt) / w), 0.0),
                      name="triangle(width=%g)" % width)

    def cosine(self, omega, amplitude=1.0):
        """x(t) = amplitude * cos(omega * t)   (omega in rad/s)."""
        return Signal(self.t,
                      lambda tt, w=omega, A=amplitude: A * np.cos(w * tt),
                      name="%g cos(%g t)" % (amplitude, omega))

    def sine(self, omega, amplitude=1.0):
        """x(t) = amplitude * sin(omega * t)   (omega in rad/s)."""
        return Signal(self.t,
                      lambda tt, w=omega, A=amplitude: A * np.sin(w * tt),
                      name="%g sin(%g t)" % (amplitude, omega))

    def from_function(self, func, name="x(t)"):
        """Wrap an arbitrary callable as a Signal."""
        return Signal(self.t, func, name=name)


# ===========================================================================
#  CFTAnalyzer
# ===========================================================================
class CFTAnalyzer:
    """Continuous Fourier Transform and its inverse, by trapezoidal integration.

    Convention (no 2*pi in the exponent's variable, so forward and inverse are
    symmetric and no 1/(2*pi) factor is needed):

        X(f) = integral  x(t) e^{-j 2 pi f t} dt
        x(t) = integral  X(f) e^{+j 2 pi f t} df
    """

    def __init__(self, chunk=128):
        # The kernel is an (n_freq x n_time) matrix.  1000 frequencies against
        # 20000 time samples would be 20 million complex numbers (320 MB), so
        # it is built `chunk` frequencies at a time: same maths, bounded
        # memory, and faster because each block stays in cache.
        self.chunk = chunk

    # -- transforms ---------------------------------------------------------
    def cft(self, signal, frequencies):
        """X(f) for each f in `frequencies`.

        `signal` may be a Signal object or a raw (values, t) pair.
        """
        if isinstance(signal, Signal):
            values, t = signal.values, signal.t
        else:
            values, t = signal

        frequencies = np.asarray(frequencies, dtype=float)
        X = np.empty(frequencies.shape, dtype=complex)
        for i in range(0, frequencies.size, self.chunk):
            block = frequencies[i:i + self.chunk]
            kernel = np.exp(-2j * np.pi * np.outer(block, t))
            X[i:i + self.chunk] = trapz(values[np.newaxis, :] * kernel,
                                        x=t, axis=1)
        return X

    def icft(self, X, frequencies, t):
        """Inverse CFT: rebuild x(t) from X(f)."""
        X = np.asarray(X)
        frequencies = np.asarray(frequencies, dtype=float)
        t = np.asarray(t, dtype=float)

        x = np.empty(t.shape, dtype=complex)
        for i in range(0, t.size, self.chunk):
            block = t[i:i + self.chunk]
            kernel = np.exp(2j * np.pi * np.outer(block, frequencies))
            x[i:i + self.chunk] = trapz(X[np.newaxis, :] * kernel,
                                        x=frequencies, axis=1)
        return x

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def magnitude(X):
        return np.abs(X)

    @staticmethod
    def phase(X):
        return np.angle(X)

    @staticmethod
    def wrap(angles):
        """Fold an angle difference into (-pi, pi].

        Essential for any phase comparison: two phases that differ by exactly
        2*pi are the SAME phase, but plain subtraction reports 6.28.  Without
        wrapping, a perfectly correct result can produce an MSE in the
        thousands.
        """
        return np.angle(np.exp(1j * np.asarray(angles)))

    @staticmethod
    def mse(a, b):
        """Mean squared error between two real arrays."""
        return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))

    @staticmethod
    def phase_mse(phase_a, phase_b, mask=None):
        """MSE between two phase arrays, wrapped first.

        `mask` restricts the average to selected bins.  This matters: where the
        magnitude is ~0 the phase is pure numerical noise, and including those
        bins swamps the result with meaningless numbers.
        """
        d = CFTAnalyzer.wrap(np.asarray(phase_a) - np.asarray(phase_b))
        if mask is not None:
            d = d[mask]
        return float(np.mean(d ** 2))

    @staticmethod
    def significant(X, rel_threshold=0.01):
        """Boolean mask of bins where |X| is a real signal, not round-off."""
        m = np.abs(X)
        return m > rel_threshold * m.max()
