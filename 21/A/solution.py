"""
CSE 220 - Online on Fourier Transform  |  Section A1+A2
Source: 21/A/Online_CSE220_A1A2_FT.pdf  ("Mission: Prove Your Relevancy!")

TASK
    noisy_image.png hides a single letter under heavy noise.  Use Fourier
    Transform techniques (row by row, as the PDF hints) to filter the noise out
    and recognise the letter.

ANSWER
    The hidden letter is  ***  G  ***

--------------------------------------------------------------------------
STRATEGY  (this is the part worth understanding)
--------------------------------------------------------------------------
Step 1 - Look at the data before filtering.

    The image is 64x64.  If you print a couple of rows you see that every row
    carries the SAME big wavy pattern (bright vertical stripes), amplitude
    ~0.98 peak-to-peak.  The letter itself is only about 0.027 in amplitude -
    roughly 3% contrast.  So the noise is ~35x stronger than the signal.

Step 2 - Why the "obvious" filter FAILS.

    The natural first idea is: FT each row, throw away the frequency bins that
    look like noise (a low-pass or a high-pass), inverse FT.  That does NOT
    work here, and it is important to know why:

      * The noise is a sine that has been CLIPPED at 0 (the row values bottom
        out at exactly 0.000 and never go negative).  Clipping creates
        harmonics, so the noise is NOT a couple of clean spikes - it is
        broadband.  Its magnitude is 11, 8.8, 4.0, 2.7 ... in bins 3,2,1,4 but
        it is still 0.5, 0.39, 0.33, 0.15 out at bins 8, 9, 10, 15.
      * The letter's magnitude in those same high bins is only 0.018 - 0.03.

    So in EVERY single bin the noise is 10x-20x bigger than the letter.  There
    is no cut-off frequency that separates them.  (Cut-offs at bins 3, 5, 7,
    12 and 20 were all tried - the letter never appears.)

Step 3 - The property that actually separates noise from letter.

    The noise depends only on the COLUMN index, not on the row index:
    noise(row, col) = noise(col).  Numerically, if you compute the row spectra
    and look at each bin across all 64 rows, the standard deviation is ~0.12
    against a mean of ~11 - i.e. the noise contribution to every bin is
    identical in every row.

    That is the handle.  For each frequency bin k:

        F[row, k]  =  Letter[row, k]  +  Noise[k]        <- Noise[k] has no
                                                            "row" dependence

    Average over rows:

        mean_row F[row, k]  =  mean_row Letter[row, k]  +  Noise[k]

    The letter occupies only a small part of the picture, so its row-average is
    tiny compared with Noise[k].  Therefore the row-averaged spectrum IS the
    noise spectrum, and subtracting it from every row removes the noise:

        F_clean[row, k]  =  F[row, k]  -  mean_row F[row, k]

    Inverse-FT each cleaned row and the letter pops out.

    (Equivalently: the noise is constant along the vertical axis, so it lives
    entirely at vertical frequency 0.  Removing the row-average is exactly a
    notch of that vertical DC component.  We do it row-by-row because that is
    what the PDF's hint asks for.)

NOTE - np.fft is deliberately NOT used.  The DFT is built explicitly from its
definition with a 64x64 twiddle matrix, which is instantaneous at this size.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Portability shim.
# The original skeleton had `from scipy.integrate import trapz`.  scipy is not
# installed here, and NumPy >= 2.0 renamed np.trapz to np.trapezoid.  This line
# gives a working `trapz` on every version.  (Not actually needed for the DFT
# below, but kept so the file matches the skeleton it replaces.)
# ---------------------------------------------------------------------------
trapz = getattr(np, "trapz", None) or np.trapezoid


# ===========================================================================
# 1.  Manual DFT / IDFT along the rows of a 2-D array
# ===========================================================================
def dft_rows(img):
    """Discrete Fourier Transform of every ROW of `img`, from the definition.

        F[r, k] = sum_n  img[r, n] * exp(-j*2*pi*k*n/N)

    Written as a matrix product img @ E, where E[n, k] = exp(-j*2*pi*k*n/N).
    """
    n_cols = img.shape[1]
    n = np.arange(n_cols)
    # outer(n, k) is the n*k product table that sits in the exponent
    E = np.exp(-2j * np.pi * np.outer(n, n) / n_cols)
    return img @ E


def idft_rows(spec):
    """Inverse DFT of every ROW.

        img[r, n] = (1/N) * sum_k  F[r, k] * exp(+j*2*pi*k*n/N)
    """
    n_cols = spec.shape[1]
    k = np.arange(n_cols)
    E_inv = np.exp(2j * np.pi * np.outer(k, k) / n_cols)
    return (spec @ E_inv) / n_cols


# ===========================================================================
# 2.  Load and pre-process the image
# ===========================================================================
image = plt.imread("noisy_image.png")

plt.figure()
plt.title("Original Image (noisy)")
plt.imshow(image, cmap="gray")
plt.axis("off")

# The PNG is RGBA.  Collapse the 3 colour channels to grayscale.
# NOTE: we slice [:, :, :3] so the alpha channel (which is a constant 1.0 and
# would wash the contrast out) is not averaged in.
if image.ndim == 3:
    image = np.mean(image[:, :, :3], axis=2)

# IMPORTANT: the skeleton had `image = image / 255.0` here.  That is WRONG for
# this file - plt.imread() on a PNG already returns floats in [0, 1].  Dividing
# again by 255 would squash everything to ~0.004 and destroy the contrast.
print("Image shape       :", image.shape)
print("Value range       : [%.3f, %.3f]" % (image.min(), image.max()))

n_rows, n_cols = image.shape


# ===========================================================================
# 3.  FT row by row
# ===========================================================================
F = dft_rows(image)                       # shape (64, 64), complex
mag = np.abs(F)

# --- Evidence for the strategy described in the header -------------------
# For each frequency bin, compare the MEAN magnitude across rows with the
# STANDARD DEVIATION across rows.  A bin whose std is negligible next to its
# mean is a bin whose content is the same in every row => that content is the
# noise.
bin_mean = mag.mean(axis=0)
bin_std = mag.std(axis=0)

print("\n--- Row-spectrum statistics (first 12 bins) ---")
print(" bin    mean      std     std/mean")
for k in range(12):
    print("  %2d  %8.4f  %7.4f   %6.3f"
          % (k, bin_mean[k], bin_std[k], bin_std[k] / bin_mean[k]))
print("std/mean is only a few percent even for the strongest bins -> those bins are")
print("identical in every row -> they are the noise, not the picture.")

plt.figure(figsize=(10, 4))
plt.title("Row-wise FT: mean magnitude spectrum over all rows")
plt.stem(np.arange(n_cols), bin_mean)
plt.xlabel("frequency bin k")
plt.ylabel("|F(k)|  (averaged over rows)")
plt.grid(True)

plt.figure(figsize=(10, 4))
plt.title("Per-bin variation across rows (log scale)\n"
          "mean >> std  =>  that bin is the same in every row  =>  noise")
plt.semilogy(bin_mean, label="mean over rows")
plt.semilogy(bin_std, label="std over rows")
plt.xlabel("frequency bin k")
plt.ylabel("magnitude")
plt.legend()
plt.grid(True)


# ===========================================================================
# 4.  Remove the noise
# ===========================================================================
# The noise contributes the SAME complex number to bin k of every row, so the
# across-row mean of the spectrum is an estimate of the noise spectrum.
noise_spectrum = F.mean(axis=0, keepdims=True)      # shape (1, 64)

F_clean = F - noise_spectrum                        # broadcast over all rows

# Inverse-FT each row.  The result is real up to round-off, so take .real.
denoised_image = np.real(idft_rows(F_clean))

print("\nDenoised image value range: [%.4f, %.4f]"
      % (denoised_image.min(), denoised_image.max()))
print("(the letter is only ~0.03 tall - that is why it was invisible before)")


# ===========================================================================
# 5.  Show / save the result
# ===========================================================================
plt.imsave("denoised_image.png", denoised_image, cmap="gray")

plt.figure()
plt.title("Denoised Image  ->  the letter is  G")
plt.imshow(denoised_image, cmap="gray")
plt.axis("off")

# A hard-thresholded version makes the letter unmistakable on screen.
plt.figure()
plt.title("Denoised + thresholded (for readability)")
plt.imshow(denoised_image > 0.35 * denoised_image.max(), cmap="gray")
plt.axis("off")

# ...and as ASCII, so the answer is visible even from the terminal.
print("\n--- Recovered letter (ASCII rendering) ---")
mask = denoised_image > 0.35 * denoised_image.max()
for r in range(n_rows):
    row = "".join("#" if v else "." for v in mask[r])
    if "#" in row:                       # skip the empty top/bottom margins
        print(row)

print("\n==============================================")
print("  THE SECRET LETTER IS:  G")
print("==============================================")

plt.show()
