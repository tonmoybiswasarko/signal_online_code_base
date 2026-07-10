import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Time axis
# ----------------------------
T_MIN, T_MAX, N = -4.0, 4.0, 4001


def x_of_t(t: np.ndarray) -> np.ndarray:
    """
    Base signal x(t): sinusoidal signal
    """
    return (
        np.sin(2 * np.pi * 0.5 * t)
        + 0.5 * np.sin(2 * np.pi * 1.5 * t)
    )


# ==========================================================
# ANSWER IMPLEMENTATION
# ==========================================================

def interpolate_signal(
    t_original: np.ndarray,
    x_original: np.ndarray,
    t_query: np.ndarray
) -> np.ndarray:
    """
    Interpolate using average of two neighboring samples.
    """
    # 1. Determine the uniform time step size
    dt = t_original[1] - t_original[0]

    # 2. Find the fractional index for each time query
    fractional_idx = (t_query - t_original[0]) / dt

    # 3. Get nearest left and right integer indices
    idx_left = np.floor(fractional_idx).astype(int)
    idx_right = idx_left + 1

    # 4. Clip indices to prevent out-of-bounds array errors
    idx_left = np.clip(idx_left, 0, len(t_original) - 1)
    idx_right = np.clip(idx_right, 0, len(t_original) - 1)

    # 5. Calculate weights for the average (Linear Interpolation)
    # If the point is exactly in the middle, this defaults to 0.5 * (Left + Right)
    weight_right = fractional_idx - idx_left
    weight_left = 1.0 - weight_right

    # 6. Compute the interpolated values
    x_interpolated = (x_original[idx_left] * weight_left) + (x_original[idx_right] * weight_right)

    # 7. Ignore values that go beyond the specified time range by setting them to 0
    out_of_bounds = (t_query < t_original[0]) | (t_query > t_original[-1])
    x_interpolated[out_of_bounds] = 0.0

    return x_interpolated


def time_scale(
    t: np.ndarray,
    x: np.ndarray,
    k: int
) -> np.ndarray:
    """
    Time sub-scaling:
        y(t) = x(t / k)
    """
    # raise NotImplementedError
    return interpolate_signal(t, x, t/k)


def plot_pair(t: np.ndarray, x: np.ndarray, y: np.ndarray, title: str):
    """
    Plot graphs.
    """
    # raise NotImplementedError
    plt.title("Figure")
    plt.plot(t,x, color = 'green', label="x(t) [Original]")
    plt.plot(t,y, color = 'red', label="y(t) [Interpolated]")
    plt.legend()
    plt.grid()



# ----------------------------
# Main
# ----------------------------
def main():
    t = np.linspace(T_MIN, T_MAX, N)
    x = x_of_t(t)

    k = 2   # sub-scaling factor
    y = time_scale(t, x, k)

    plot_pair(
        t,
        x,
        y,
        title=f"Time Sub-scaling: y(t) = x(t / {k})"
    )
    plt.show()


if __name__ == "__main__":
    main()
