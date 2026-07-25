import numpy as np


def readable_time_ticks(time_values, max_labels=18):
    if len(time_values) <= max_labels:
        return time_values

    step = int(np.ceil(len(time_values) / max_labels))
    ticks = time_values[::step]

    if ticks[-1] != time_values[-1]:
        ticks.append(time_values[-1])

    return ticks



class DiscreteSignal:
    """Finite discrete-time signal with integer indices."""

    # Arguments: start_time and end_time are integers with start_time <= end_time.
    # Output: None; initialize start_time, end_time, and zero-valued stored samples.
    # Example: DiscreteSignal(-2, 3) represents samples for n = -2, -1, ..., 3.
    def __init__(self, start_time, end_time):

        if start_time > end_time:
            raise ValueError("Start Time cannot be bigger than End Time")

        self.start_time = start_time
        self.end_time = end_time
        self.values = np.zeros(end_time - start_time + 1)

    # Arguments: none.
    # Returns: int, the number of stored samples in this finite signal.
    # Example: len(DiscreteSignal(-2, 3)) should be 6.
    def __len__(self):
        return self.values.size

    # Arguments: none.
    # Returns: range of integer time indices covered by the signal.
    # Example: DiscreteSignal(-1, 2).times() should cover -1, 0, 1, 2.
    def times(self):
        t = np.arange(self.start_time, self.end_time + 1)
        return t

    # Arguments: t is an integer time index.
    # Returns: float, the signal value at t; return 0.0 if t is outside the range.
    # Example: if x[2] = 5, then x.get_value_at_time(2) should return 5.0.
    def get_value_at_time(self, t):
        if self.start_time <= t <= self.end_time:
            index = t - self.start_time
            return float(self.values[index])
        else:
            return 0.0

    # Arguments: t is an integer time index, value is the sample value to store.
    # Output: None; update the stored sample at t, or raise an error if t is outside.
    # Example: x.set_value_at_time(2, 5) makes x[2] equal to 5.
    def set_value_at_time(self, t, value):
        if self.start_time <= t <= self.end_time:
            index = t - self.start_time
            self.values[index] = value
        else:
            raise IndexError("Invalid Time-Index")

    # Arguments: k is an integer shift amount.
    # Returns: DiscreteSignal, a copy with indices shifted so y[n] = x[n - k].
    # Example: shifting a signal over 0..2 by 3 returns a signal over 3..5.
    def shift(self, k):
        shifted_signal = DiscreteSignal(self.start_time + k, self.end_time + k)

        for i in range(self.start_time , self.end_time + 1):
            shifted_signal.set_value_at_time(i + k, self.get_value_at_time(i))

        return shifted_signal


    # Arguments: other is another DiscreteSignal.
    # Returns: DiscreteSignal over the combined range with sample-wise sums.
    # Example: if x[0] = 2 and z[0] = 3, then x.add(z)[0] should be 5.
    def add(self, other):
        combined_start_time = min(other.start_time, self.start_time)
        combined_end_time = max(other.end_time, self.end_time)

        added_signal = DiscreteSignal(combined_start_time, combined_end_time)

        for i in range(combined_start_time, combined_end_time + 1):
            x_value = self.get_value_at_time(i)
            z_value = other.get_value_at_time(i)

            added_signal.set_value_at_time(i , x_value + z_value)

        return added_signal


    # Arguments: scalar is a number used to multiply every stored sample.
    # Returns: DiscreteSignal with the same time range and scaled sample values.
    # Example: if x[1] = 4, then x.multiply(0.5)[1] should be 2.
    def multiply(self, scalar):
        multiplied_signal = DiscreteSignal(self.start_time, self.end_time)

        for i in range(self.start_time , self.end_time + 1):
            multiplied_signal.set_value_at_time(i, self.get_value_at_time(i) * scalar)

        return multiplied_signal

    # Arguments: tolerance is the threshold below which values are treated as zero.
    # Returns: list of (time_index, value) tuples for samples with abs(value) > tolerance.
    # Example: values [1, 0, 3] starting at n = 0 should return [(0, 1), (2, 3)].
    def nonzero_samples(self, tolerance=1e-12):
        results = []
        for i in range(self.start_time , self.end_time + 1):
            x = self.get_value_at_time(i)

            if abs(x) > tolerance:
                results.append((i, x))
        return results
        

    def plot(self, title, save_path=None, ax=None):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()

        time_values = list(self.times())
        markerline, stemlines, baseline = ax.stem(time_values, self.values)
        markerline.set_markersize(6)
        baseline.set_color("black")
        baseline.set_linewidth(1)

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("n")
        ax.set_ylabel("value")
        ax.grid(True, alpha=0.35)
        ax.set_xticks(readable_time_ticks(time_values))
        ax.tick_params(axis="x", labelsize=9)

        if save_path is not None:
            plt.savefig(save_path, bbox_inches="tight", dpi=150)

        return ax


class LTISystem:
    """Discrete-time LTI system described by a finite impulse response."""

    # Arguments: impulse_response is a DiscreteSignal representing h[n].
    # Output: None; store the impulse response that defines this LTI system.
    # Example: LTISystem(impulse_identity()) creates the identity system.
    def __init__(self, impulse_response):
        self.impulse_response = impulse_response

    # Arguments: input_signal is a DiscreteSignal representing x[n].
    # Returns: (start, end) tuple for the convolution output y[n].
    # Example: x over 0..4 and h over 0..2 produce output range (0, 6).
    def output_range(self, input_signal):
        return (self.impulse_response.start_time + input_signal.start_time, self.impulse_response.end_time + input_signal.end_time)

    # Arguments: input_signal is a DiscreteSignal representing x[n].
    # Returns: list of (k, component_signal) for each nonzero input sample x[k].
    # Example: x[2] = 3 contributes the component 3*h[n - 2].
    def get_response_components(self, input_signal):
        nonzero_input_signal = input_signal.nonzero_samples()
        result = []

        for k, value in nonzero_input_signal:
            component_signal = self.impulse_response.shift(k).multiply(value)
            result.append((k, component_signal))

        return result

    # Arguments: input_signal is a DiscreteSignal representing x[n].
    # Returns: DiscreteSignal y[n], computed by adding all response components.
    # Example: for the identity impulse, the output should match the input signal.
    def output_by_superposition(self, input_signal):
        component_list = self.get_response_components(input_signal)
        range_tuple = self.output_range(input_signal)
        start_time = range_tuple[0]
        end_time = range_tuple[1]

        y = DiscreteSignal(start_time, end_time)

        for component_tuple in component_list:
            y = y.add(component_tuple[1])

        return y

    # Arguments: input_signal is a DiscreteSignal and n is one output time index.
    # Returns: list of (k, x_k, h_n_minus_k, product) nonzero contribution tuples.
    # Example: a term may look like (2, 3.0, 0.5, 1.5) for x[2]h[n - 2].
    def get_contributions_at_time(self, input_signal, n):
        result = []
        nonzero_tuples = input_signal.nonzero_samples()

        for k, x_k in nonzero_tuples:
            h_n_minus_k = self.impulse_response.get_value_at_time(n-k)

            product = x_k * h_n_minus_k

            if product != 0:
                result.append((k, x_k, h_n_minus_k, product))

        return result


    # Arguments: input_signal is a DiscreteSignal and n is one output time index.
    # Returns: float, the convolution-sum value y[n].
    # Example: output_at_time(x, 4) returns the scalar sample y[4].
    def output_at_time(self, input_signal, n):
        result = self.get_contributions_at_time(input_signal, n)
        total = 0.0

        for tup in result:
            total = total + tup[3]
        return float(total)


    # Arguments: input_signal is a DiscreteSignal representing x[n].
    # Returns: DiscreteSignal containing every output sample y[n].
    # Example: system.output(x) returns the full convolution result x[n] * h[n].
    def output(self, input_signal):
        tup = self.output_range(input_signal)

        y = DiscreteSignal(tup[0], tup[1])

        for i in range(tup[0], tup[1] + 1):
            ans = self.output_at_time(input_signal , i)
            y.set_value_at_time(i, ans)
        return y


# Stock Market Prices as a Python List
price_list = list(map(int, input("Stock Prices: ").split()))
n = int(input("Window size: "))

# price_list = [1, 2, 3, 4, 5, 6, 7, 8]
# n = 4

# Please determine uma and wma.

# ---------------------------------------------------------------------------
# Step 0: Relating the moving average to the convolution sum
#
#   y[m] = sum_k x[k] * h[m - k]
#
# The moving average of a window is exactly a weighted sum of the last n
# prices, so it IS a convolution as long as we pick x[n] and h[n] correctly:
#   * x[k]      -> the stock prices themselves (same signal for BOTH averages)
#   * h[m - k]  -> the sliding averaging window (this is what differs)
# Only the impulse response changes between the unweighted and weighted case.
# ---------------------------------------------------------------------------

# Step 1: Build the input signal x[k].
# The prices are indexed 0, 1, ..., len(price_list) - 1, so the signal lives on
# the range [0, len(price_list) - 1]. Values are stored one by one through the
# class API (set_value_at_time) instead of touching .values directly.
x = DiscreteSignal(0, len(price_list) - 1)
for k in range(len(price_list)):
    x.set_value_at_time(k, price_list[k])

# Step 2: Impulse response for the UNWEIGHTED moving average.
# Substituting i = m - k in the convolution sum gives
#       y[m] = sum_{i=0}^{n-1} h[i] * x[m - i]
# i.e. h[i] is the weight applied to the price that is i days BEFORE day m.
# For the simple average every one of the n days counts the same, so
#       h[i] = 1/n   for i = 0, 1, ..., n-1
# The support [0, n-1] makes the system causal: y[m] only looks backwards,
# which is exactly what a "last n days" window does.
h_unweighted = DiscreteSignal(0, n - 1)
for i in range(n):
    h_unweighted.set_value_at_time(i, 1.0 / n)

# Step 3: Impulse response for the WEIGHTED moving average.
# The last day of the window gets weight n, the day before it n-1, ..., the
# oldest day gets weight 1. Since i counts days back from the last day, the raw
# weight of h[i] is (n - i). Normalising by the sum 1+2+...+n = n(n+1)/2 makes
# the weights add up to 1, so the result stays on the scale of the prices.
# For n = 4 this gives h = [0.4, 0.3, 0.2, 0.1] as in the sample table.
weight_sum = n * (n + 1) / 2
h_weighted = DiscreteSignal(0, n - 1)
for i in range(n):
    h_weighted.set_value_at_time(i, (n - i) / weight_sum)

# Step 4: Run both signals through the LTI systems.
# LTISystem.output performs the full convolution sum x[n] * h[n] for us, so no
# library convolution function is used anywhere.
unweighted_system = LTISystem(h_unweighted)
weighted_system = LTISystem(h_weighted)

y_unweighted = unweighted_system.output(x)
y_weighted = weighted_system.output(x)

# Step 5: Keep only the outputs of COMPLETE windows.
# The convolution output spans [0, len(price_list) - 1 + n - 1]. The samples
# before m = n-1 use a window that hangs off the left edge of the data (they are
# only partial sums), and the samples after m = len(price_list) - 1 hang off the
# right edge. A full window first fits at m = n-1 and last fits at m = len-1,
# which yields exactly len(price_list) - n + 1 moving averages, matching the
# sample I/O (8 prices, n = 4 -> 5 values).
first_valid = n - 1
last_valid = len(price_list) - 1

# Unweighted Moving Averages as a Python list
uma = [y_unweighted.get_value_at_time(m) for m in range(first_valid, last_valid + 1)]

# Weighted Moving Averages as a Python list
wma = [y_weighted.get_value_at_time(m) for m in range(first_valid, last_valid + 1)]

# Print the two moving averages
print("Unweighted Moving Averages: " + ", ".join(f"{num:.2f}" for num in uma))
print("Weighted Moving Averages:   " + ", ".join(f"{num:.2f}" for num in wma))