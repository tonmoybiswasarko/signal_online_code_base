"""
transforms.py  --  YOUR CODE GOES HERE.

The shared transform core used by BOTH tasks. Write it once; bigmul.py
(Task A) and image_conv.py (Task B) import it.

Nothing in this file may call numpy.fft, scipy.fft, numpy.convolve,
scipy.signal, or any other library routine that performs a Fourier
transform, a convolution or a correlation for you. NumPy is for array
arithmetic only.

A quick self-test you should run before touching either application:

    import numpy as np
    from transforms import DFTAnalyzer, FFTTransformer
    x = np.random.randn(64) + 1j * np.random.randn(64)
    d, f = DFTAnalyzer(), FFTTransformer()
    assert np.max(np.abs(d.transform(x) - f.transform(x))) < 1e-9
    assert np.max(np.abs(d.inverse(d.transform(x)) - x)) < 1e-9
"""

import numpy as np


def next_power_of_two(n):
    """
    Return the smallest power of two that is >= ``n`` (and at least 1).

    Both tasks need this to choose a transform length for the radix-2 FFT.
    """
    # TODO: implement this function
    if n <= 0:
        return 1

    next_power = 1 << (n-1).bit_length()
    return next_power
    


class DFTAnalyzer:
    """
    The Discrete Fourier Transform, computed straight from its definition.

        Analysis:   X[k] = sum_{n=0}^{N-1} x[n] * exp(-2j*pi*k*n/N)
        Synthesis:  x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+2j*pi*k*n/N)

    How you write it is up to you -- a literal double loop, a precomputed
    table of twiddle factors indexed by (k*n) % N, or a NumPy expression --
    as long as it computes these sums directly and is not secretly an FFT.
    """

    name = "dft"

    def transform(self, x):
        """
        Forward DFT.

        Parameters
        ----------
        x : 1D array_like, length N (real or complex)

        Returns
        -------
        numpy.ndarray of complex128, shape (N,)
        """
        # TODO: implement this method

        x = np.asarray(x)

        N = len(x)
        X_k = np.zeros(N, dtype = complex)

        for k in range(0, N):
            temp = 0
            for n in range(0,N):
                temp = temp + x[n] * np.exp((-2* 1j * np.pi * k * n)/N)
            X_k[k] = temp
        return X_k

                
    def inverse(self, spectrum):
        """
        Inverse DFT, including the 1/N factor.

        Parameters
        ----------
        spectrum : 1D array_like, length N (complex)

        Synthesis:  x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+2j*pi*k*n/N)

        Returns
        -------
        numpy.ndarray of complex128, shape (N,)
            Do NOT discard the imaginary part here -- the caller decides when
            it is safe to take .real.
        """
        # TODO: implement this method

        spectrum = np.asarray(spectrum)

        N = len(spectrum)
        x_n = np.zeros(N, dtype= complex)

        for n in range(0,N):
            temp = 0
            for k in range(0, N):
                temp = temp + spectrum[k] * np.exp((2* 1j * np.pi * k * n)/N)
            x_n[n] = (1/N) * temp

        return x_n

class FFTTransformer(DFTAnalyzer):
    """
    Radix-2 decimation-in-time (Cooley-Tukey) FFT, in O(N log N).

    It inherits from DFTAnalyzer so that both applications can treat the two
    interchangeably: they call ``engine.transform(...)`` and
    ``engine.inverse(...)`` without caring which engine they hold.

    Requirements:
      * Recursive or iterative (with bit-reversal permutation) -- your choice.
      * N must be a power of two; raise ValueError for any other length.
        The caller is responsible for zero-padding up to next_power_of_two.
      * The inverse must reuse the same butterfly machinery (conjugated
        twiddles, or conjugate-transform-conjugate), not a second copy of it.
      * Twiddle factors for a stage are computed once per stage, never once
        per butterfly.
    """

    name = "fft"

    def bit_reversal(self, x):
        N = len(x)
        bits = int(np.log2(N))
        temp_x = x.copy()

        for i in range(0,N):
            bin_n = np.binary_repr(i, bits)
            reversed_bin_n = bin_n[::-1]
            reversed = int(reversed_bin_n, 2)
            x[i] = temp_x[reversed]

        return x

    def iterative_transform(self, x, inverse):
        x = np.asarray(x, dtype= complex)

        N = len(x)

        if inverse not in (1,-1):
            raise ValueError("Inverse acts as a switch between DFT and IDFT")

        for s in range(1, int(np.log2(N)) + 1):
            M = 2 ** s
            W_M = np.exp((1j * inverse * 2 * np.pi)/ M)
            for l in range(0, N-M + 1, M):
                W = 1
                for k in range(0, M//2):
                    g = x[l+k]
                    h = W * x[l+k+ M//2]
                    x[l+k] = g + h
                    x[l + k + M//2] = g - h
                    W = W * W_M
        return x


    def transform(self, x):
        """Forward FFT. Same contract as DFTAnalyzer.transform."""
        # TODO: implement this method

        x_n = np.array(x, dtype= complex)
        N = len(x_n)

        if next_power_of_two(N) != N:
            raise ValueError("N must be a power of two")

        x_n = self.bit_reversal(x_n)

        return self.iterative_transform(x_n, -1)

    def inverse(self, spectrum):
        """Inverse FFT, including the 1/N factor."""
        # TODO: implement this method

        x_k = np.array(spectrum, dtype= complex)
        N = len(x_k)

        if next_power_of_two(N) != N:
            raise ValueError("N must be a power of two")

        x_k = self.bit_reversal(x_k)

        return (1/N) * self.iterative_transform(x_k, 1)

        
# ---------------------------------------------------------------------------
# BONUS (optional) -- arbitrary-length FFT.
#
# Delete this class if you are not attempting the bonus. If you do attempt it,
# run both tasks with --engine arbitrary and leave those output directories in
# your submission as the evidence.
# ---------------------------------------------------------------------------
class ArbitraryLengthFFT(FFTTransformer):
    """
    Bonus: an O(N log N) transform for ANY length N, not just powers of two.

    Bluestein's chirp-z algorithm is the usual route: rewrite the DFT as a
    convolution of two chirp sequences, and evaluate that convolution with a
    radix-2 FFT of length >= 2N-1. A mixed-radix Cooley-Tukey that factorises
    N is equally acceptable.

    With this engine, Task A no longer has to pad the digit arrays up to a
    power of two, and Task B no longer has to pad the image up to one.
    """

    name = "arbitrary"

    def chirp(self, N, indices):
        m = np.asarray(indices, dtype=np.int64)
        return np.exp(1j * np.pi * ((m * m) % (2 * N)) / N)

    def transform(self, x):
        # TODO (bonus): implement this method
        x_n = np.array(x, dtype= complex)
        N = len(x_n)

        if N ==0:
            return np.zeros(0, dtype= complex)

        if N == next_power_of_two(N):
            return super().transform(x)

        M = next_power_of_two(2*N - 1)

        c = self.chirp(N, np.arange(N))

        a = np.zeros(M, dtype=complex)
        a[:N] = x_n * np.conj(c)

        b = np.zeros(M, dtype = complex)
        b[:N] = c

        b[M-N+1:] = c[:0:-1]

        conv = super().inverse(super().transform(a) * super().transform(b))
        return np.conj(c) * conv[:N]


    def inverse(self, spectrum):
        # TODO (bonus): implement this method
        X_k = np.array(spectrum, dtype= complex)
        N = len(X_k)
        if N == 0:
            return np.zeros(0, dtype=complex)

        return np.conj(self.transform(np.conj(X_k))) / N
