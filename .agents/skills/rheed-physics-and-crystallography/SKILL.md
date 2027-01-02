---
name: rheed-physics-and-crystallography
description: >-
  Domain reference for Reflection High-Energy Electron Diffraction (RHEED) physics,
  diffraction geometry, surface crystallography, lattice/strain calibration, and growth
  modes in Molecular Beam Epitaxy (MBE). Use when implementing RHEED calculations,
  material libraries, lattice-constant or strain tools, synthetic RHEED image/pattern
  generators, or validating physical interpretation of RHEED patterns in FRHEED.
---

# RHEED Physics and Crystallography

Use this reference when implementing physical calculations, calibration workflows,
crystallographic helpers, or test fixtures for FRHEED. Detailed material tables,
surface reconstructions, and literature citations are stored in the `references/`
files linked below.

## Core Equations and Physical Invariants

### 1. Relativistic Electron Wavelength and Wavevector
Typical RHEED electron guns operate at $V = 10\text{--}30\text{ kV}$. Always use the
relativistic de Broglie relation; the non-relativistic approximation overestimates
$\lambda$ by $0.49\%$ at $10\text{ kV}$ and $1.46\%$ at $30\text{ kV}$:

$$\lambda = \frac{h}{\sqrt{2 m_0 e V \left(1 + \frac{eV}{2 m_0 c^2}\right)}}, \qquad k = \frac{2\pi}{\lambda}$$

where $h = 6.62607015 \times 10^{-34}\text{ J}\cdot\text{s}$,
$m_0 = 9.1093837015 \times 10^{-31}\text{ kg}$,
$e = 1.602176634 \times 10^{-19}\text{ C}$, and
$c = 299\,792\,458\text{ m/s}$.
See [material-constants-and-reconstructions.md](./references/material-constants-and-reconstructions.md)
for exact lookup values at 10–30 kV for unit tests.

### 2. Grazing Incidence, Ewald Sphere, and Inner-Potential Refraction
- Typical glancing incidence angle: $\theta_i \approx 0.5^\circ\text{--}3^\circ$,
  yielding 1–5 monolayer (ML) surface sensitivity.
- Because $k \gg |\mathbf{G}|$ (e.g., $k \approx 63.2\text{ Å}^{-1}$ at 15 kV vs.
  $|\mathbf{G}| \approx 1\text{--}2\text{ Å}^{-1}$), the large-radius Ewald sphere
  intersects ideal 2D reciprocal lattice rods (relrods) in spots lying on concentric
  Laue circles (ZOLZ, FOLZ, SOLZ). Because real relrods have finite lateral width
  (from finite terrace coherence length $\xi$, disorder, or thermal diffuse scattering)
  and the incident beam has finite divergence, the nearly tangential grazing
  intersection ($\Delta k_\perp \approx \Delta k_\parallel / \theta_i$) elongates
  ZOLZ spots into vertical streaks.
- Electrons entering the crystal experience the attractive mean inner potential
  $V_0$ (typically $10\text{--}18\text{ eV}$ for semiconductors and metals), which
  refracts the beam toward the surface normal (with $\theta_i, \theta_{\text{internal}}$
  in radians, and $V_0$ and $eV$ in matching energy units, e.g. eV):

  $$
  \theta_{\text{internal}} \approx \sqrt{\theta_i^2 + \frac{V_0}{eV}}
  $$

  For large-angle non-relativistic refraction, `frheed.core.physics.refracted_angle_deg`
  implements the Snell-law form
  $\sin\theta_{\text{internal}} = \sqrt{(\sin^2\theta_i + V_0/(eV)) / (1 + V_0/(eV))}$
  (algebraically equivalent to $\cos\theta_{\text{internal}} = \cos\theta_i / \sqrt{1 + V_0/(eV)}$).
  For a planar potential $V_0(z)$, entry and exit refractions are symmetric
  ($\theta_f = \theta_i$) and lateral momentum $\mathbf{k}_\parallel$ is strictly
  conserved, so $V_0$ leaves both the geometric specular angle and lateral in-plane
  streak spacing **identically unchanged** (to all orders). Refraction shifts the
  out-of-plane Bragg condition (moving rocking-curve $I(\theta_i)$ maxima to lower
  external $\theta_i$), Kikuchi line positions, and vertical Bragg modulations along
  streaks.

### 3. Streak Spacing, Lattice Parameter, and Strain Calibration
In the small-angle approximation ($\tan\phi \approx \phi$), the screen spacing $S$
between adjacent integer-order streaks perpendicular to the beam is inversely
proportional to the real-space row spacing $d_\perp$:

$$S = \frac{L \lambda}{d_\perp} \iff d_\perp = \frac{L \lambda}{S}$$

where $L$ is the sample-to-phosphor-screen distance.

- **Relative (Substrate-Referenced) Calibration (Preferred in MBE):**
  Measuring $L$ and camera magnification absolutely is error-prone; instead,
  calibrate the camera constant $K = L_{\text{eff}}\lambda$ (in $\text{px}\cdot\text{Å}$,
  where $L_{\text{eff}}$ is the effective sample-to-screen distance scaled into
  sensor pixels) against a known substrate pattern at the same beam voltage and
  geometry:

  $$
  K = S_{\text{sub}} \cdot d_{\perp,\text{sub}}(T), \qquad
  d_{\perp,\text{film}} = \frac{K}{S_{\text{film}}} = d_{\perp,\text{sub}}(T)\,\frac{S_{\text{sub}}}{S_{\text{film}}}
  $$

  Account for thermal expansion $a(T) \approx a(300\text{ K})\,[1 + \alpha(T - 300\text{ K})]$
  when calibrating at growth temperature ($400\text{--}700^\circ\text{C}$ adds
  $\sim 0.2\text{--}0.4\%$ to III-V lattice constants).
- **In-Plane Strain and Relaxation:**

  $$
  \varepsilon_\parallel = \frac{a_\parallel - a_{\text{bulk}}}{a_{\text{bulk}}}, \qquad
  f = \frac{a_{\text{bulk}} - a_{\text{sub}}}{a_{\text{sub}}}, \qquad
  R = \frac{a_\parallel - a_{\text{sub}}}{a_{\text{bulk}} - a_{\text{sub}}}
  $$

  where $R = 0$ is fully strained (pseudomorphic) and $R = 1$ is fully relaxed.
- **Azimuthal Streak-Spacing Ratios (Quick Geometry Validation):**
  - Zinc Blende / Diamond / FCC $(001)$: $d_\perp([110]) = a/\sqrt{2}$,
    $d_\perp([100]) = a/2 \implies S_{[100]} / S_{[110]} = \sqrt{2} \approx 1.4142$.
  - Wurtzite $(0001)$: $d_\perp([11\bar{2}0]) = \frac{\sqrt{3}}{2}a$,
    $d_\perp([1\bar{1}00]) = a/2 \implies S_{[1\bar{1}00]} / S_{[11\bar{2}0]} = \sqrt{3} \approx 1.7321$.
  - Flat-screen perspective error: at deflection angle $\phi$, the exact screen
    position is $x = L \tan\phi$ while $k_\parallel = k \sin\phi$, introducing a
    $\sim \phi^2/2$ geometric distortion for wide-angle outer streaks or tilted cameras.

### 4. Streak Broadening (FWHM) and Surface Correlation Length
The lateral FWHM $\Delta S$ of a diffraction streak (converted to reciprocal space
$\Delta k_\parallel = \frac{2\pi}{L_{\text{eff}}\lambda}\,\Delta S$) reflects finite lateral
domain/terrace coherence length $\xi$ (after deconvolving instrumental broadening
$\Delta k_{\text{inst}}$, assuming Gaussian broadening):

$$
\Delta k_{\text{surf}} = \sqrt{\Delta k_{\text{meas}}^2 - \Delta k_{\text{inst}}^2}, \qquad
\xi \approx \frac{2\pi}{\Delta k_{\text{surf}}}
$$

Narrower streaks indicate longer atomically flat terraces and higher crystalline
order; broadening indicates increased step density, mosaicity, or disorder.

### 5. Monolayer (ML) Thickness Conventions
Growth rates extracted from RHEED oscillations are in $\text{ML/s}$. Converting
$\text{ML/s}$ to linear thickness rate ($\text{Å/s}$ or $\text{nm/min}$) requires
the crystal structure and growth plane:
- **Zinc Blende $(001)$** (GaAs, InAs, GaSb, AlSb, InSb, InP): $1\text{ ML} = a/2$ (1 cation + 1 anion plane).
- **Zinc Blende $(111)$**: $1\text{ bilayer (ML)} = a/\sqrt{3}$.
- **Wurtzite $(0001)$** (GaN, AlN, InN): $1\text{ bilayer (ML)} = c/2$.
- **Diamond $(001)$** (Si, Ge): $1\text{ atomic layer} = a/4$ (bilayer $a/2$ can dominate depending on azimuth and $(2\times1)/(1\times2)$ dimer-row alternation).
- **FCC $(001)$ / $(111)$** (Al, Cu): $a/2$ on $(001)$, $a/\sqrt{3}$ on $(111)$.

## Pattern Morphology and Growth-Mode Diagnostics

| Observed RHEED Pattern | Physical Surface State | Typical Growth Mode / Event |
| :--- | :--- | :--- |
| Sharp streaks + bright specular spot + Kikuchi lines | Atomically smooth 2D single crystal, high bulk perfection | Optimal substrate deoxidation / smooth buffer |
| Streaks with fractional-order lines ($1/2, 1/3, 1/4, 1/7$) | Ordered surface reconstruction, Wood notation $p(m\times n)$ or $c(m\times n)$ | Stoichiometry & temperature indicator (e.g., As-rich vs. Ga-rich) |
| Modulated / beaded streaks | Multilevel 2D roughness (rougher terraces, shallow islands) | Damped layer-by-layer or early roughening |
| Sharp 3D transmission spots (rectangular/hexagonal grid) | 3D islands penetrated by electron beam | Volmer–Weber or post-critical-thickness Stranski–Krastanov |
| Chevrons (`^`, `V`, or `X` / tilted streaks) | Faceted 3D islands (pyramids / quantum dots) | Symmetric facets inclined at $\alpha$ form full chevron apex opening angle $2\alpha$ around the vertical normal |
| Concentric arcs / rings above shadow edge | Polycrystalline grains with random in-plane azimuth | Polycrystalline film or poorly nucleated metal/oxide |
| Uniform diffuse glow / halo | Amorphous surface or native oxide layer | Pre-deoxidation native oxide or amorphous capping layer |
| Strong specular intensity oscillations | Periodic 2D island nucleation and coalescence | Frank–van der Merwe (layer-by-layer) growth |
| Smooth streaks with *no* oscillations during growth | Adatom diffusion length exceeds terrace width | Step-flow growth (high $T$ or vicinal/miscut substrate) |

## FRHEED Core API Mapping
- `frheed.core.physics`: `electron_wavelength_angstrom`, `electron_wavevector_inv_angstrom`,
  `refracted_angle_deg`, `camera_constant`, `lattice_spacing_from_streaks`,
  `in_plane_strain`, `lattice_mismatch`, `strain_relaxation`,
  `surface_correlation_length_angstrom`, `ternary_composition_from_rates`.
- `frheed.core.materials`: `CrystalStructure`, `CrystalPlane`, `Material`,
  `MATERIAL_LIBRARY`, `get_material`, `lattice_constant_at_temp`,
  `monolayer_height_angstrom`, `surface_row_spacing_angstrom`, `vegard_lattice_constant`.

## References
- Material lattice parameters, thermal expansion, $V_0$, reconstructions, and relativistic $\lambda(V)$ lookup table:
  [references/material-constants-and-reconstructions.md](./references/material-constants-and-reconstructions.md)
- Textbooks and key RHEED literature:
  [references/literature.md](./references/literature.md)
