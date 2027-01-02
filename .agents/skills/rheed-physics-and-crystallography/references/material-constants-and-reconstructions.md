# RHEED Material Constants, Wavelengths, and Surface Reconstructions

## 1. Relativistic Electron Wavelength Reference Table

Computed with CODATA 2018 constants ($h$, $e$, $c$ exact; $m_0$ measured — identical to $> 8$ significant figures in CODATA 2022):

| Voltage $V$ (kV) | $\lambda_{\text{rel}}$ (Å) | $\lambda_{\text{non-rel}}$ (Å) | Non-Rel Error | $k = 2\pi/\lambda_{\text{rel}}$ (Å⁻¹) |
| :---: | :---: | :---: | :---: | :---: |
| 10 | 0.12205 | 0.12264 | +0.49% | 51.482 |
| 12 | 0.11131 | 0.11196 | +0.59% | 56.450 |
| 15 | 0.09941 | 0.10014 | +0.73% | 63.205 |
| 20 | 0.08589 | 0.08672 | +0.97% | 73.158 |
| 25 | 0.07663 | 0.07757 | +1.22% | 81.989 |
| 30 | 0.06979 | 0.07081 | +1.46% | 90.029 |

Use these values as unit-test anchors for electron optics / camera-constant functions.

## 2. Semiconductor and MBE Material Lattice Parameters (300 K)

Primary sources: Adachi (2017) *Springer Handbook of Electronic and Photonic Materials* (Table 30.1);
Vurgaftman, Meyer, & Ram-Mohan (2001) *J. Appl. Phys.* 89, 5815; Ichimiya & Cohen (2004).

### III-V Zinc Blende Compounds (including the 6.1 Å Family)

| Material | $a$ at 300 K (Å) | Linear CTE $\alpha$ ($10^{-6}\text{ K}^{-1}$) | $(001)$ 1 ML = $a/2$ (Å) | $(001)$ $d_\perp([110]) = a/\sqrt{2}$ (Å) | Typical $V_0$ (eV) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AlN (ZB) | 4.380 | — | 2.190 | 3.097 | — |
| GaN (ZB) | 4.520 | — | 2.260 | 3.196 | — |
| InN (ZB) | 4.986 | — | 2.493 | 3.526 | — |
| GaP | 5.4508 | 4.65 | 2.7254 | 3.8543 | ~14.5 |
| AlP | 5.4635 | 4.5 | 2.7318 | 3.8633 | — |
| GaAs | 5.65330 | 5.73 | 2.82665 | 3.99749 | 14.3–14.5 |
| AlAs | 5.66139 | 5.20 | 2.83070 | 4.00321 | ~13.0 |
| InP | 5.8690 | 4.60 | 2.9345 | 4.1500 | ~14.0 |
| InAs | 6.0583 | 4.52 | 3.0292 | 4.2839 | ~14.5 |
| GaSb | 6.09593 | 7.75 | 3.04797 | 4.31047 | ~14.5 |
| AlSb | 6.1355 | 4.2 | 3.0678 | 4.3385 | — |
| InSb | 6.47937 | 5.37 | 3.23969 | 4.58161 | ~14.5 |

### III-V Wurtzite Compounds

Canonical `MATERIAL_LIBRARY` keys are `"AlN"`, `"GaN"`, and `"InN"` (the `"(WZ)"` labels below are accepted as aliases by `get_material()`).

| Material | $a$ at 300 K (Å) | $c$ at 300 K (Å) | $(0001)$ 1 ML = $c/2$ (Å) | $d_\perp([11\bar{2}0]) = \frac{\sqrt{3}}{2}a$ (Å) | $d_\perp([1\bar{1}00]) = a/2$ (Å) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| AlN (WZ) | 3.112 | 4.982 | 2.491 | 2.695 | 1.556 |
| GaN (WZ) | 3.1896 | 5.1855 | 2.5928 | 2.7623 | 1.5948 |
| InN (WZ) | 3.548 | 5.760 | 2.880 | 3.073 | 1.774 |

### Group IV, Metals/Superconductors, and Complex Oxides

| Material | Structure | $a$ at 300 K (Å) | Common Growth Plane | 1 ML Height (Å) | Typical $V_0$ (eV) |
| :--- | :--- | :---: | :--- | :---: | :---: |
| Si | Diamond | 5.43102 | $(001)$ / $(111)$ | $1.3578$ ($a/4$) / $3.1356$ ($a/\sqrt{3}$) | ~12.0 |
| Ge | Diamond | 5.6579 | $(001)$ | $1.4145$ ($a/4$) | ~14.5 |
| Al | FCC | 4.0495 | $(001)$ / $(111)$ | $2.0248$ ($a/2$) / $2.3380$ ($a/\sqrt{3}$) | ~13.0 |
| Nb | BCC | 3.3004 | $(001)$ / $(110)$ | $1.6502$ ($a/2$) / $2.3337$ ($a/\sqrt{2}$) | — |
| $\text{SrTiO}_3$ | Perovskite | 3.905 | $(001)$ | $3.905$ (1 u.c.) | ~14–16 |

### Ternary / Quaternary Alloy Interpolation (Vegard's Law)
For $A_x B_{1-x} C$ alloys (e.g., $\text{Al}_x\text{Ga}_{1-x}\text{As}$, $\text{In}_x\text{Ga}_{1-x}\text{As}$, $\text{In}_x\text{Al}_{1-x}\text{As}$):

$$
a(x) = x a_{AC} + (1 - x) a_{BC}
$$

For strained pseudomorphic epitaxial layers on a $(001)$ substrate with lattice constant
$a_{\text{sub}}$, the in-plane lattice constant locks to $a_\parallel = a_{\text{sub}}$, while the
out-of-plane lattice constant distorts tetragonally via the elastic stiffness constants $C_{11}, C_{12}$:

$$
a_\perp = a_{\text{bulk}} \left[ 1 - \frac{2 C_{12}}{C_{11}} \frac{a_\parallel - a_{\text{bulk}}}{a_{\text{bulk}}} \right]
$$

## 3. Common MBE Surface Reconstructions

For $(001)$ zinc-blende and diamond rows, **Primary Azimuth** is $[\bar{1}10]$ and **Orthogonal Azimuth** is $[110]$ (a RHEED beam along $\mathbf{u}$ observes real-space surface periodicity **perpendicular** to $\mathbf{u}$); non-$(001)$ surfaces specify their azimuths inline.

| Surface | Reconstruction | Conditions | Primary Azimuth Streaks | Orthogonal Azimuth Streaks |
| :--- | :--- | :--- | :--- | :--- |
| GaAs$(001)$ | $(2\times4)$ | As-rich, standard growth ($560\text{--}620^\circ\text{C}$) | $1/4$-order ($4\times$) | $1/2$-order ($2\times$) |
| GaAs$(001)$ | $c(4\times4)$ | High As flux / lower $T$ ($<520^\circ\text{C}$; also $1/4$-order along $\langle 100\rangle$) | $1/2$-order ($2\times$) | $1/2$-order ($2\times$) |
| GaAs$(001)$ | $(4\times2)$ / $c(8\times2)$ | Ga-rich / high $T$ or low As | $1/2$-order ($2\times$) | $1/4$-order ($4\times$) |
| InAs$(001)$ | $(2\times4)$ | As-rich, standard growth | $1/4$-order ($4\times$) | $1/2$-order ($2\times$) |
| InAs$(001)$ | $(4\times2)$ | In-rich / high $T$ | $1/2$-order ($2\times$) | $1/4$-order ($4\times$) |
| GaSb$(001)$ | $(1\times3)$ | Sb-rich, standard growth | $1/3$-order ($3\times$) | $1\times$ |
| GaSb$(001)$ | $(2\times5)$ / $c(2\times6)$ | High Sb / lower $T$ | $1/5$-order (or $1/3$) | $1/2$-order ($2\times$) |
| Si$(111)$ | $(7\times7)$ | Clean Si below $\sim 830^\circ\text{C}$ | $1/7$-order along $\langle 11\bar{2}\rangle$ & $\langle 1\bar{1}0\rangle$ | — |
| Si$(001)$ | $(2\times1)$ / $(1\times2)$ | Clean Si; two orthogonal domains on nominal wafer | $1/2$-order | $1/2$-order (if 2-domain) |
| GaN$(0001)$ | $(2\times2)$ | Ga-face; $\sim 0.25\text{ ML}$ Ga / moderate flux on cooling | $1/2$-order along $[11\bar{2}0]$ & $[1\bar{1}00]$ | — |
| GaN$(0001)$ | pseudo-$(1\times1)$ | Ga-face; excess Ga bilayer | $1\times$ along $[11\bar{2}0]$ & $[1\bar{1}00]$ (+ weak incommensurate satellites on cooling $< 350^\circ\text{C}$) | — |
| GaN$(000\bar{1})$ | $(3\times3)$, $(6\times6)$ | N-face under Ga-rich cooling | $1/3$-order (or $1/6$) along $[11\bar{2}0]$ & $[1\bar{1}00]$ | — |

> **Note on $[110]$ vs. $[\bar{1}10]$ Convention:** Because Zinc Blende lacks inversion symmetry,
> $[110]$ and $[\bar{1}10]$ are crystallographically non-equivalent on $(001)$: they align with
> orthogonal topmost dimer-bond orientations and mark the intersections of the polar $\{111\}\text{A}$
> (cation-terminated) vs. $\{111\}\text{B}$ (anion-terminated) planes (whereas $\{110\}$ cleavage
> planes themselves are non-polar). In the standard GaAs$(001)$-$(2\times4)$ convention (As dimer
> bonds along $[\bar{1}10]$ giving $2\times$ periodicity, with missing-dimer trenches running along
> $[\bar{1}10]$ and repeating with $4\times$ spacing along $[110]$), a RHEED beam along $[\bar{1}10]$ probes
> the $4\times$ spacing ($1/4$-order streaks) and a beam along $[110]$ probes the $2\times$ spacing
> ($1/2$-order streaks); some papers swap the $[110]/[\bar{1}10]$ axis labels. Always record the
> physical wafer flat/notch orientation alongside azimuth labels in FRHEED metadata.
