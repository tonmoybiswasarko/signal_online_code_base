"""
CSE220 Online 2 (Step Response)

Instructions:
- Copy (or import) your completed Signal and LTI_System classes from Offline 1.
- Implement the TODO functions below.
- Do NOT use numpy.convolve / scipy.signal / any built-in convolution.
"""

import numpy as np
import matplotlib.pyplot as plt


# Paste/Import your Offline 1 implementations here
# from your_offline1_file import Signal, LTI_System

class Signal:
    """A finite-length discrete-time signal defined over n in [-INF, INF]."""
 
    def __init__(self, INF):
        # Initialize
        self.INF = INF
        self.values = np.zeros(2 * INF + 1)
 
    def _index(self, t):
        """Map time index t to the position of t inside self.values."""
        return t + self.INF
 
    def set_value_at_time(self, t, value):
        # Set the value at time index t
        if -self.INF <= t <= self.INF:
            self.values[self._index(t)] = value
 
    def get_value_at_time(self, t):
        """Value of the signal at time t (0 outside the supported range)."""
        if -self.INF <= t <= self.INF:
            return self.values[self._index(t)]
        return 0.0
 
    def shift(self, k):
        # Shift the signal and return the resultant signal: y(n) = x(n - k)
        shifted = Signal(self.INF)
        for n in range(-self.INF, self.INF + 1):
            shifted.set_value_at_time(n, self.get_value_at_time(n - k))
        return shifted
 
    def add(self, other):
        # Add two signals and return the resultant signal: y(n) = x1(n) + x2(n)
        INF = max(self.INF, other.INF)
        result = Signal(INF)
        for n in range(-INF, INF + 1):
            result.set_value_at_time(
                n, self.get_value_at_time(n) + other.get_value_at_time(n)
            )
        return result
 
    def multiply(self, scalar):
        # Multiply a constant value with the signal: y(n) = a * x(n)
        result = Signal(self.INF)
        result.values = self.values * scalar
        return result
 
    def plot(self, title="Discrete Signal"):
        # Plot the signal
        n = np.arange(-self.INF, self.INF + 1)
        plt.figure(figsize=(10, 4))
        plt.stem(n, self.values)
        plt.title(title)
        plt.xlabel("n")
        plt.ylabel("Amplitude")
        plt.axhline(0, color="black", linewidth=0.8)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()


class LTI_System:
    """A discrete-time LTI system characterized by its impulse response h(n)."""
 
    def __init__(self, impulse_response: Signal):
        # Initialize
        self.impulse_response = impulse_response
 
    def linear_combination_of_impulses(self, input_signal: Signal):
        # Decompose the signal into impulses and corresponding coefficients
        #   x(n) = sum_k x(k) * delta(n - k)
        impulses = []
        coefficients = []
        for k in range(-input_signal.INF, input_signal.INF + 1):
            unit_impulse = Signal(input_signal.INF)
            unit_impulse.set_value_at_time(0, 1)          # delta(n)
            impulses.append(unit_impulse.shift(k))         # delta(n - k)
            coefficients.append(input_signal.get_value_at_time(k))
        return np.array(impulses, dtype=object), np.array(coefficients)
 
    def output(self, input_signal: Signal):
        # Calculate and return the output signal
        #   y(n) = sum_k x(k) * h(n - k)
        impulses, coefficients = self.linear_combination_of_impulses(input_signal)
 
        INF = max(input_signal.INF, self.impulse_response.INF)
        y = Signal(INF)
        for i, coefficient in enumerate(coefficients):
            if coefficient == 0:
                continue
            k = i - input_signal.INF                       # time index of this impulse
            scaled_response = self.impulse_response.shift(k).multiply(coefficient)
            y = y.add(scaled_response)
        return y


def read_signal_from_file(filename: str, INF: int) -> Signal:
    sig = Signal(INF)
    with open(filename, "r", encoding="utf-8") as f:
        nstart, nend = map(int, f.readline().strip().split())
        vals = list(map(float, f.readline().strip().split()))
    assert len(vals) == (nend - nstart + 1)
    for i, v in enumerate(vals):
        sig.set_value_at_time(nstart + i, v)
    return sig


def first_difference(sig: Signal) -> Signal:
    """
    Returns Δsig[n] = sig[n] - sig[n-1] (assume outside range is 0).
    Must use Signal.shift/add/multiply.
    """
    # TODO
    temp_sig = sig.shift(1)
    temp_sig = temp_sig.multiply(-1)

    diff = sig.add(temp_sig)
    return diff

def impulse_from_step_response(step_response: Signal) -> Signal:
    """
    Given s[n], compute h[n] = s[n] - s[n-1] (with s[-1]=0).
    Must use only Signal operations.
    """
    # TODO
    return first_difference(step_response)


def output_using_step_response(x: Signal, step_response: Signal) -> Signal:
    """
    Compute y[n] using ONLY step response:
        y = (Δx * s)
    You must reuse your Offline 1 LTI_System machinery (linear combination of impulses).
    """
    # TODO
    system = LTI_System(step_response)
    diff = first_difference(x)
    return system.output(diff)
    

# Main (demo workflow)
if __name__ == "__main__":
    # Choose INF large enough for your signals
    INF = 50

    # ---- Load provided files ----
    s = read_signal_from_file("22\A\Conv_Online_A1_A2\step_response.txt", INF)
    x = read_signal_from_file("22\A\Conv_Online_A1_A2\input_signal.txt", INF)

    # ---- Part 1: recover impulse response ----
    h = impulse_from_step_response(s)

    s.plot("Step Response s[n]")
    h.plot("Recovered Impulse Response h[n] = s[n] - s[n-1]")

    # ---- Part 2: output using only step response ----
    dx = first_difference(x)
    y_s = output_using_step_response(x , s)

    x.plot("Input x[n]")
    dx.plot("First Difference Δx[n]")
    y_s.plot("Output y_s[n] computed via step response")

    # ---- Part 3: verify with impulse-response method ----
    sys_h = LTI_System(h)
    y_h = sys_h.output(x)
    y_h.plot("Output y_h[n] computed via impulse response")

    # Check if outputs match closely
    if np.allclose(y_s.values, y_h.values, atol=1e-6):
        print("Outputs match closely!")
    else:
        print("Outputs differ!")
