---
name: rheed-data-validation-and-analysis
description: >-
  Quantitative data-validation checklist, signal-processing rules, and synthetic test
  fixture methodology for RHEED camera frames, ROI intensity oscillations, line
  profiles, kymographs (2D line scans), and MBE growth-rate extraction. Use when
  building, reviewing, debugging, or unit-testing FRHEED non-UI image/signal analysis
  code or validating experimental RHEED datasets.
---

# RHEED Data Validation and Analysis

Use this skill whenever designing, auditing, or testing FRHEED's non-UI data
acquisition, ROI extraction, spectral analysis, line-profile fitting, or growth-rate
pipelines. See [references/signal-processing-pitfalls.md](./references/signal-processing-pitfalls.md)
for the full bug catalog, default validation thresholds, statistical caveats ($\chi^2_2$
noise floor), parabolic refinement math, and archival storage formats.

## 1. Frame & Image Acquisition Validation Rules

1. **Always Analyze Raw Monochrome Intensity — Never Colormapped RGB:**
   - Apply display colormaps strictly in the view layer; ROI stats, line profiles, peak
     fitting, kymographs, and archival exports must operate on raw grayscale arrays
     (`uint8`, `uint16`, or `float32`).
2. **Coordinate Invariance Under Display Zoom:**
   - Store ROI coordinates in **native sensor pixel coordinates** (or normalized $[0, 1]$
     frame coordinates), never widget/screen coordinates, and never resample frames to
     viewport zoom before ROI extraction.
3. **Preserve Dynamic Range & Detect Saturation (Clipping):**
   - Avoid blind `.astype(np.uint8)` or per-frame auto-max rescaling (`arr *= 255 / arr.max()`),
     which destroys absolute intensity oscillations across 8/10/12/16-bit sensors.
   - Flag saturation per the threshold in `signal-processing-pitfalls.md` ($> 1\%$ of ROI
     pixels at ceiling). One-sided crest clipping injects spurious harmonics
     ($2f, 3f, \dots$), including a strong $2f$ component that can mimic dynamical
     frequency doubling.
4. **Monotonic, High-Resolution Timestamps:**
   - Stamp frames at capture time with `time.perf_counter()` (or camera hardware chunk
     timestamps), never `time.time()`. Reject non-monotonic timestamps ($\Delta t \le 0$)
     and monitor jitter and dropped/incomplete frames.

## 2. ROI & Line-Profile Extraction Validation Rules

1. **Strict Shape-Mask Geometry:**
   - **Rectangle / Ellipse ROIs:** Clip bounds to `[0, width)` and `[0, height)` in sensor
     space and require at least 1 valid pixel (raising `RoiError` on empty regions).
   - **Line Profiles (Streak Scans):**
     - Preserve endpoint directionality ($p_1 \to p_2$); never sort $x$ and $y$ independently.
     - Sample parametrically with `scipy.ndimage.map_coordinates` (bilinear `order=1` in
       `frheed.core.roi.extract_line_profile` / `LineRoi`, default `width_px=1.0`) and use
       a perpendicular **integration width** ($w \ge 3\text{ px}$, typically
       $3\text{--}15\text{ px}$) for streak scans to improve SNR.
2. **2D Kymograph (Line Scan vs. Time):**
   - Store the 1D elapsed-time vector `t` alongside the 2D array `(profile_len, n_frames)`
     and handle line-length changes explicitly (new scan epoch or explicit resampling)
     rather than silently discarding history.
3. **Sub-Pixel Peak Localization & FWHM:**
   - Locate streak peaks to sub-pixel precision via local Gaussian/Lorentzian/Voigt fitting
     (or 3-point parabolic interpolation) after subtracting a smooth diffuse background.
   - Propagate peak-center uncertainties $\sigma_{x_1}, \sigma_{x_2}$ into streak spacing
     $S = |x_2 - x_1|$ and relative lattice uncertainty
     $\sigma_a / a \approx \sqrt{\sigma_{S,\text{film}}^2/S_{\text{film}}^2 + \sigma_{S,\text{sub}}^2/S_{\text{sub}}^2}$.

## 3. RHEED Intensity Oscillation & Growth-Rate Validation

Follow this pipeline when computing oscillation frequency $f$ ($\text{ML/s}$) from $(t_i, I_i)$:

1. **Input Sanitization:**
   - Verify `len(t) == len(I) >= 8`, strictly increasing `t`, and finite values via
     `np.isfinite(...)` (never `np.nan in arr`).
   - Guard against constant signals (`np.std(I) > 0`; `compute_oscillation_spectrum`
     returns a zero-power `OscillationResult` with a warning and `dominant_frequency_hz=None`,
     while `fit_damped_sinusoid` raises `ValueError`).
2. **Detrending Before Spectral Estimation:**
   - Remove slow drift before spectral estimation to suppress $1/f$ leakage.
   - On uniform grids, detrend (`scipy.signal.detrend` or Savitzky-Golay) and apply a Hann
     or Blackman window before FFT. On non-uniform/gapped streams, detrend against elapsed
     time `t - t[0]` (`np.polyfit(t - t[0], I, deg)`) and do **not** window Lomb-Scargle
     inputs.
3. **Handle Non-Uniform Frame Rates Properly:**
   - **Option A (Uneven/gapped streams):** Run `compute_lombscargle_spectrum`
     (`scipy.signal.lombscargle` with angular frequencies $\omega = 2\pi f > 0$ and
     `normalize=True`).
   - **Option B (Fast live FFT):** Check uniformity with `check_sampling_uniformity`; if
     jitter or dropped-frame gaps exceed the thresholds in `signal-processing-pitfalls.md`,
     switch to `SpectrumMethod.LOMB_SCARGLE` or resample onto a uniform grid with
     $\Delta t = (t_{N-1} - t_0)/(N - 1)$, window + zero-pad (4x–8x), and run `np.fft.rfft`.
4. **Scale-Invariant Peak Detection & Frequency Refinement:**
   - Express minimum peak separation in **Hz** (never raw bin index) and detect peaks using
     relative SNR/prominence (`detect_spectrum_peaks`), never hardcoded power thresholds.
   - Refine peaks via log-parabolic interpolation around $f[k^*]$ (see
     `signal-processing-pitfalls.md`) or nonlinear damped-sinusoid fitting over elapsed time
     $\Delta t = t - t_0$ (never raw monotonic timestamps, which underflow $e^{-t/\tau}$):

     $$
     I(\Delta t) = I_0 + B e^{-\Delta t/\tau_b} + A e^{-\Delta t/\tau_d} \cos(2\pi f \Delta t + \phi)
     $$

5. **Physical Artifact & Sanity Checks:**
   - **Nyquist criterion:** Require $f < f_{\text{sample}} / 2$ (practically
     $\le 0.4\,f_{\text{sample}}$). Typical MBE rates ($0.05\text{--}3.0\text{ ML/s}$) need
     camera FPS $\ge 10\text{ Hz}$ (typically $10\text{--}30\text{ Hz}$).
   - **Minimum cycles:** Require $\ge 3\text{--}5$ complete cycles together with sub-bin
     refinement to reach $< 5\%$ frequency error (raw bin spacing is $\Delta f = 1/T$,
     Hann 3 dB width $\approx 1.44/T$).
   - **Substrate rotation artifacts:** Wafer rotation at $R_{\text{rpm}}$ injects
     $f_{\text{rot}} = R_{\text{rpm}}/60$ and sidebands $f_{\text{growth}} \pm k f_{\text{rot}}$;
     allow users to annotate or notch-filter known rotation frequencies.
   - **Dynamical frequency doubling:** Specular spots can oscillate at $2f_{\text{growth}}$
     under dynamical diffraction; expose top harmonic candidates ($f, f/2, 2f$).
   - **Ternary alloy composition check:** For $A_x B_{1-x} C$ in the group-III-limited
     regime with unity sticking (negligible desorption) and matching in-plane lattice
     spacing, validate $R_{ABC} = R_{AC} + R_{BC} \implies x = (R_{ABC} - R_{BC}) / R_{ABC}$.

## 4. Synthetic Test Fixtures for Unit Testing FRHEED

Use deterministic seeded generators (`np.random.default_rng(seed)`) for headless `pytest` suites:

- **Synthetic Oscillation Signal:**
  $I(\Delta t) = I_0 + B e^{-\Delta t/\tau_b} + A e^{-\Delta t/\tau_d}\cos(2\pi f_{\text{true}} \Delta t + \phi) + \epsilon(\Delta t)$
  with $\Delta t = t - t_0$.
  - For valid multi-cycle ($\ge 3\text{--}5$ cycles) signals across uniform sampling, jittered
    timestamps + dropped frames, exponential decay, low SNR, and moderate clipping, assert
    $|f_{\text{est}} - f_{\text{true}}| / f_{\text{true}} < 0.02$.
  - Separately verify edge cases: DC-only flatline returns `dominant_frequency_hz=None`
    with warning (or raises `ValueError` in `fit_damped_sinusoid`), `< 3` cycles emits a
    low-resolution warning, and `NaN`/`Inf` or non-monotonic `t` raises `ValueError`.
- **Synthetic RHEED Frames & Camera Pipeline:**
  Prefer the built-in `frheed.cameras.synthetic.SyntheticRheedCamera` (which already models
  integer and fractional reconstruction streaks, diffuse halo, shadow edge, oscillating
  specular spot, and Poisson + Gaussian readout noise with seeded RNG) for ROI extraction,
  streak-spacing calibration, and end-to-end camera $\to$ analysis tests without hardware.

## FRHEED API Mapping
- `frheed.core.models`: `Frame`, `RoiStats`, `LineProfileResult`, `OscillationResult`,
  `SpectrumMethod`.
- `frheed.core.image`: `get_image_shape`, `to_grayscale`, `normalize_uint8`,
  `list_builtin_colormaps`, `build_colormap_lut`, `apply_colormap_lut`.
- `frheed.core.roi`: `RoiBase` (`roi.stats(frame)`), `RectRoi`, `EllipseRoi`, `LineRoi`,
  `extract_rect_region`, `extract_ellipse_region`, `extract_line_profile`,
  `KymographBuffer`, `OverflowPolicy`, `RoiError`.
- `frheed.core.analysis`: `apply_cutoffs`, `check_sampling_uniformity`,
  `compute_fft_spectrum`, `compute_lombscargle_spectrum`, `compute_oscillation_spectrum`,
  `detect_spectrum_peaks`, `fit_damped_sinusoid`, `find_streak_peaks`,
  `DampedSinusoidFit`, `StreakPeak`, `StreakPeakResult`.
- `frheed.cameras.synthetic`: `SyntheticRheedCamera`, `SyntheticPixelFormat`.
