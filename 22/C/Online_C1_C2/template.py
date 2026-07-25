import numpy as np
import matplotlib.pyplot as plt

# Todo: Define Signal class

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


class SuperSignal:
    def __init__(self):
        self.components = []

    def add(self, signal: Signal, coefficient=1.0):
        self.components.append((coefficient, signal))
        
# Todo: Define LTI class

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

    # def output_super(self, sup_signal: SuperSignal):

    #     if len(sup_signal.components) == 0:
    #         raise ValueError("WTF")

    #     ans = sup_signal.components[0][1]
    #     ans = ans.multiply(sup_signal.components[0][0])

    #     i = 0
    #     for tup in sup_signal.components:
    #         if i == 0:
    #             i = 1
    #             continue
    #         temp_ans = tup[1]
    #         temp_ans = temp_ans.multiply(tup[0])
    #         ans = ans.add(temp_ans)

    #     return self.output(ans)

    def output_super(self, sup_signal: SuperSignal):
        if len(sup_signal.components) == 0:
            raise ValueError("WTF")

        coefficient, signal = sup_signal.components[0]
        ans = self.output(signal).multiply(coefficient)

        for coefficient, signal in sup_signal.components[1:]:
            y_i = self.output(signal)          # response to individual input
            y_i = y_i.multiply(coefficient)     # scale by its coefficient
            ans = ans.add(y_i)                  # sum the scaled outputs

        return ans

if __name__ == "__main__":
    INF = 10

    # Component signals
    x1 = Signal(INF)
    x1.set_value_at_time(0, 1)

    x2 = Signal(INF)
    x2.set_value_at_time(2, 1)

    # Todo: Create SuperSignal: x(n) = 2*x1(n) - x2(n)

    super_signal = SuperSignal()
    super_signal.add(x1, 2)
    super_signal.add(x2, -1)

    # Impulse response
    h = Signal(INF)
    h.set_value_at_time(0, 1)
    h.set_value_at_time(1, 0.5)

    system = LTI_System(h)
    ans = system.output_super(super_signal)
    ans.plot()

    # Todo: Output using superposition
