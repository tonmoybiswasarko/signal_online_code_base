"""
bigmul_NTT.py  --  BONUS: exact multiplication with the Number Theoretic
Transform.
"""

import argparse
import os
import sys

import numpy as np

from bench_utils import plot_runtime_curve, time_best, timing_table_lines
from io_utils import random_decimal, read_operands, write_report, write_text
from transforms import next_power_of_two
import bigmul
from bigmul import from_limbs, to_limbs

sys.set_int_max_str_digits(2_000_000)

MOD = 998244353
ROOT = 3
MAX_NTT_LENGTH = 1 << 23


BASE_DIGITS = 2
BASE = 10 ** BASE_DIGITS


class NTTTransformer:
    name = "ntt"

    def bit_reversal(self, x):
        N = len(x)
        bits = int(np.log2(N))
        temp_x = x.copy()

        for i in range(0, N):
            bin_n = np.binary_repr(i, bits)
            reversed_bin_n = bin_n[::-1]
            reversed = int(reversed_bin_n, 2)
            x[i] = temp_x[reversed]

        return x

    def root_of_unity(self, M, inverse):
        W_M = pow(ROOT, (MOD - 1) // M, MOD)
        if inverse == 1:
            W_M = pow(W_M, MOD - 2, MOD)        # Fermat: the modular inverse
        return W_M

    def iterative_transform(self, x, inverse):
        N = len(x)

        if inverse not in (1, -1):
            raise ValueError("Inverse acts as a switch between NTT and INTT")

        for s in range(1, int(np.log2(N)) + 1):
            M = 2 ** s
            W_M = self.root_of_unity(M, inverse)
            for l in range(0, N - M + 1, M):
                W = 1
                for k in range(0, M // 2):
                    g = int(x[l + k])
                    h = (W * int(x[l + k + M // 2])) % MOD
                    x[l + k] = (g + h) % MOD
                    x[l + k + M // 2] = (g - h) % MOD
                    W = (W * W_M) % MOD
        return x

    def check_length(self, N):
        if next_power_of_two(N) != N:
            raise ValueError("N must be a power of two")
        if N > MAX_NTT_LENGTH:
            raise ValueError("N must divide 2^23 for this modulus")

    def transform(self, x):
        x_n = np.array(x, dtype=np.int64) % MOD
        N = len(x_n)

        self.check_length(N)

        x_n = self.bit_reversal(x_n)

        return self.iterative_transform(x_n, -1)

    def inverse(self, spectrum):
        x_k = np.array(spectrum, dtype=np.int64) % MOD
        N = len(x_k)

        self.check_length(N)

        x_k = self.bit_reversal(x_k)
        x_k = self.iterative_transform(x_k, 1)

        N_inverse = pow(N, MOD - 2, MOD)
        for n in range(0, N):
            x_k[n] = (int(x_k[n]) * N_inverse) % MOD

        return x_k


def multiply_transform(a, b, engine):
    N = len(a) + len(b) + 1
    N = next_power_of_two(N)

    a_padded = np.zeros(N, dtype=np.int64)
    a_padded[:len(a)] = a

    b_padded = np.zeros(N, dtype=np.int64)
    b_padded[:len(b)] = b

    transformed_a = engine.transform(a_padded)
    transformed_b = engine.transform(b_padded)

    # int64 is safe here: both factors are below MOD < 2^30, so the product
    # stays below 2^60.
    result = (transformed_a * transformed_b) % MOD

    coeffs = engine.inverse(result)
    return coeffs, N


def multiply(text_a, text_b, method):
    sign_a, limbs_a = to_limbs(text_a, BASE_DIGITS)
    sign_b, limbs_b = to_limbs(text_b, BASE_DIGITS)

    if method != "ntt":
        raise ValueError("This is not a correct Operation")

    result, result_size = multiply_transform(limbs_a, limbs_b, NTTTransformer())

    ans = from_limbs(sign_a * sign_b, result, BASE_DIGITS)
    return (ans, result_size, limbs_a, limbs_b)


def run_single(path, method, out_dir):
    text_a, text_b = read_operands(path)

    ans, N, limbs_a, limbs_b = multiply(text_a, text_b, method)

    expected_str = str(int(text_a) * int(text_b))

    verdict = "MISMATCH"
    if ans == expected_str:
        verdict = "MATCH"

    fft_ans, fft_N, _, _ = bigmul.multiply(text_a, text_b, "fft")

    cross_verdict = "MISMATCH"
    if ans == fft_ans:
        cross_verdict = "MATCH"

    print(f"VERDICT: {verdict}")
    print(f"NTT vs FFT: {cross_verdict}")
    write_text(os.path.join(out_dir, "product.txt"), ans)

    def count_digits(s):
        s = s.strip().lstrip("+-").lstrip("0")
        return len(s) if s else 1

    report_lines = []

    report_lines.append("Task A (bonus) -- exact big-integer multiplication with the NTT")
    report_lines.append(f"Input path:        {path}")
    report_lines.append(f"Method:         {method}")
    report_lines.append(f"Modulus / root: {MOD} / {ROOT}")
    report_lines.append(f"Digits of A/B: {count_digits(text_a)} / {count_digits(text_b)}")
    report_lines.append(f"Base : 10^{BASE_DIGITS}")
    report_lines.append(f"Limbs of A/B: {len(limbs_a)}/{len(limbs_b)}")
    report_lines.append(f"Transform length N: {N}")
    report_lines.append(f"Coefficient bound n*(B-1)^2: {max(len(limbs_a), len(limbs_b)) * (BASE - 1) ** 2} < {MOD}")
    report_lines.append(f"Digits of Product: {count_digits(ans)}")
    report_lines.append(f"Verification: {verdict}")
    report_lines.append(f"Cross-check against floating-point FFT (N = {fft_N}): {cross_verdict}")

    write_report(os.path.join(out_dir, "report.txt"), report_lines)

    return


NTT_SIZES = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
TIME_BUDGET = 20.0


def run_benchmark(out_dir):
    def measure(label, run, sizes):
        xs, ys = [], []
        print("%s:" % label)
        for digits in sizes:
            a = random_decimal(digits, seed=digits)
            b = random_decimal(digits, seed=digits + 1)
            seconds = time_best(lambda: run(a, b), repeats=2)
            xs.append(digits)
            ys.append(seconds)
            print("  %8d digits   %9.4f s" % (digits, seconds))
            if seconds > TIME_BUDGET:
                print("  (stopping this curve -- over the time budget)")
                break
        return xs, ys

    series = {}
    series["Radix-2 FFT (float)"] = measure(
        "radix-2 FFT", lambda a, b: bigmul.multiply(a, b, "fft"), NTT_SIZES)
    series["NTT (exact)"] = measure(
        "NTT", lambda a, b: multiply(a, b, "ntt"), NTT_SIZES)

    plot_path = os.path.join(out_dir, "runtime_bigmul_ntt.png")
    plot_runtime_curve(series, plot_path,
                       title="Task A bonus: floating-point FFT vs exact NTT",
                       xlabel="decimal digits per operand",
                       references=("n2", "nlogn"))
    write_report(os.path.join(out_dir, "report.txt"),
                 ["Task A (bonus) -- NTT runtime benchmark", ""]
                 + timing_table_lines(series, size_label="digits")
                 + ["", "plot: %s" % os.path.basename(plot_path)])
    print("wrote", plot_path)


def main():
    ap = argparse.ArgumentParser(description="Big-integer multiplication by NTT")
    ap.add_argument("input", nargs="?", help="input file with the two operands")
    ap.add_argument("--engine", default="ntt", choices=["ntt"])
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--benchmark", action="store_true",
                    help="run the timing study instead of a single multiplication")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.benchmark:
        run_benchmark(args.out_dir)
    else:
        if not args.input:
            ap.error("an input file is required unless --benchmark is given")
        run_single(args.input, args.engine, args.out_dir)


if __name__ == "__main__":
    main()