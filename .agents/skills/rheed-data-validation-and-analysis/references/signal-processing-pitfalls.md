# RHEED Signal & Image Processing Pitfalls and Validation Thresholds

## 1. Common Implementation Bugs in RHEED Software

| Pitfall | Failure Mechanism | Correct Approach |
| :--- | :--- | :--- |
| `np.nan in arr` validation | Always `False` on NumPy arrays (and unreliable on Python lists with distinct NaN objects) because `NaN != NaN` | Use `not np.all(np.isfinite(arr))` |
| `dt = (t[-1] - t[0]) / len(t)` | Underestimates `dt` by $(N-1)/N$, biasing FFT frequency high on short windows | Use `dt = (t[-1] - t[0]) / (len(t) - 1)` on uniform grids, or Lomb-Scargle on non-uniform timestamps |
| Fixed absolute PSD height threshold (e.g., `1.5`) | Normalized Lomb-Scargle power lies in $[0, 1]$, coherently normalized FFT power scales as $A^2$, and unnormalized `np.abs(rfft)**2` scales as $N^2 A^2$, so fixed thresholds miss valid peaks or trigger on noise | Use SNR / prominence relative to the band noise floor (`median(psd) + k * 1.4826 * MAD(psd)`) plus a relative sidelobe floor |
| Fixed index `distance` in `find_peaks` | Physical frequency separation changes whenever record duration $T$ or zero-padding changes | Convert physical minimum frequency spacing $\Delta f_{\min}$ (Hz) to bins: `max(1, int(round(df_min / df)))` |
| Sorting `(x1, x2)` and `(y1, y2)` independently for line ROIs | Destroys line orientation; a line from `(10, 90)` to `(90, 10)` becomes `(10, 10)` to `(90, 90)` | Keep ordered endpoints `(p1, p2)` and sample parametrically along $p(s) = p_1 + s(p_2 - p_1)$ |
| Swapping `(x, y)` vs `(row, col)` in OpenCV/NumPy | `cv2.line`/`cv2.ellipse` expect `(x, y) = (col, row)` whereas `array.shape` is `(height, width)` | Wrap shape/coordinate conversions in a dedicated typed coordinate utility tested on non-square images ($H \ne W$) |
| Analyzing resized or colormapped display images | Alters ROI pixel statistics on window zoom and maps scalar intensity non-monotonically through RGB LUTs | Keep an immutable raw-frame pipeline separate from display colormapping and scaling |
| Using `time.time()` (or Windows Py3.12 `time.monotonic()`) for frame intervals | `time.time()` is vulnerable to wall-clock/NTP jumps; on Windows Python 3.12, `time.monotonic()` has ~15.6 ms granularity | Use `time.perf_counter()` (or camera hardware timestamps); `time.monotonic()` is high-resolution on Windows from Python 3.13+ |
| Calling `cv2.VideoWriter` with measured `real_fps == 0` | Produces corrupt or unplayable video files when recording starts before FPS stabilizes | Fall back to configured/nominal FPS when `real_fps <= 0` and record sidecar frame timestamps (`.csv`/`.json`) |
| Failing to release GenICam/Spinnaker image buffers | Exhausts camera ring buffer after $N$ frames and stalls acquisition | Always release the native image handle (`spinImageRelease`) in a `try`/`finally` block immediately after copying the buffer (`spinImageGetData`) into an owned NumPy array |

## 2. Quantitative Validation Thresholds

Use these default thresholds when implementing automated data-quality warnings in FRHEED:

- **ROI Saturation Warning:** $> 1.0\%$ of ROI pixels at maximum bit-depth value (e.g., `255` for `uint8`, `4095` for 12-bit, `65535` for `uint16`).
- **Low-Signal / Dark Frame Warning:** ROI dynamic range `(max - min) < 5` counts for 8-bit ($\approx 2\%$ of full scale), or $< 0.5\%$ of full scale for 12/16-bit sensors.
- **Timestamp Jitter Warning:** Inter-frame interval coefficient of variation $\text{CV}_{\Delta t} = \sigma_{\Delta t} / \mu_{\Delta t} > 0.05$ (5%) triggers recommendation/switch to Lomb-Scargle or uniform resampling.
- **Dropped Frame Warning:** Any single gap $\Delta t_i > 1.8 \cdot \text{median}(\Delta t)$.
- **Spectral Resolution Check:** Require window duration $T \ge 3 / f_{\text{peak}}$ (at least 3 full cycles) before reporting high-confidence growth rate; raw half-bin uncertainty is $\pm \frac{1}{2T}$, while sub-bin refinement (zero-padding + log-parabolic fit or damped-sinusoid covariance error) narrows uncertainty well below $\pm 5\%$ at 3–5 cycles.
- **Spectral SNR Threshold:** In `frheed.core.analysis.detect_spectrum_peaks`, peaks require height $\ge \max(\text{median} + 5\,\sigma_{\text{MAD}},\, 0.01\,P_{\max})$ and prominence $\ge \max(5\,\sigma_{\text{MAD}},\, 0.01\,P_{\max})$ against the band-wide noise floor ($\sigma_{\text{MAD}} = 1.4826 \cdot \text{MAD}$). Because white-noise periodogram power follows an exponential ($\chi^2_2$) distribution rather than Gaussian, treat $5\,\sigma_{\text{MAD}}$ as an empirical heuristic rather than a Gaussian $5\sigma$ false-alarm threshold.

## 3. Frequency Refinement Math (Parabolic Interpolation)

Given a uniformly spaced spectrum $M[k]$ at frequency grid $f[k]$ (which may start at $f[0] > 0$ after band-slicing or in Lomb-Scargle) with discrete maximum at bin $k^*$ ($0 < k^* < N_{\text{bins}} - 1$) and bin spacing $\Delta f$:

$$
\delta = \frac{1}{2}\,\frac{M[k^* - 1] - M[k^* + 1]}{M[k^* - 1] - 2 M[k^*] + M[k^* + 1]}, \qquad
f_{\text{refined}} = f[k^*] + \delta\,\Delta f
$$

Using $\log M[k]$ (or equivalently $\log P[k]$ on the power spectrum, since $\log(M^2) = 2\log M$ cancels in $\delta$) is exact for a Gaussian-windowed sinusoid and
reduces bias for Hann-windowed signals by an order of magnitude without heavy
computational cost.

## 4. Recommended Scientific Storage Formats

When adding export/recording features beyond `.png` / `.avi`:
- **Lossless single frames:** 16-bit/8-bit grayscale `.tiff` or `.png` with metadata sidecar (beam voltage kV, azimuth, substrate, growth temp, camera exposure/gain, timestamp).
- **Time-series ROI & growth-rate data:** `.csv` or `.parquet` with monotonic elapsed time (`t_s`), UTC timestamp, ROI geometry/label, mean/sum/std/min/max intensity, and saturated pixel fraction.
- **Full RHEED video / multi-stream sessions:** HDF5 (`.h5`) or Zarr storing raw monochrome frame stacks `(N, H, W)`, per-frame timestamps `(N,)`, camera parameters, and ROI definitions for reproducible offline replay and analysis.
