# RHEED Literature Reference List

## Core Textbooks
1. **Ichimiya, A., & Cohen, P. I. (2004 / 2010).** *Reflection High-Energy Electron Diffraction.* Cambridge University Press.
   - Authoritative reference for RHEED theory and experiment: relativistic electron optics, Ewald sphere geometry, reciprocal lattice rods, kinematic and dynamical scattering, inner-potential refraction, Kikuchi lines, spot-profile analysis (FWHM and surface correlation length), and growth oscillations.
2. **Braun, W. (1999).** *Applied RHEED: Reflection High-Energy Electron Diffraction During Crystal Growth.* Springer Tracts in Modern Physics, Vol. 154.
   - Essential practical guide for in-situ MBE RHEED: hardware and camera setups, oscillation phase shifts, damping, frequency doubling, dynamical interpretation, substrate rotation artifacts, and alloy growth monitoring.
3. **Larsen, P. K., & Dobson, P. J. (Eds.) (1988).** *Reflection High-Energy Electron Diffraction and Reflection Electron Imaging of Surfaces.* NATO ASI Series B, Vol. 188, Plenum Press.
   - Foundational papers on RHEED dynamics, surface step scattering, and quantitative intensity analysis.
4. **Hasegawa, S. (2012).** "Reflection High-Energy Electron Diffraction." In *Characterization of Materials*, 2nd ed., Wiley.
   - Concise modern overview of RHEED instrumentation, reconstructions, and growth monitoring.

## Foundational Papers
5. **Harris, J. J., Joyce, B. A., & Dobson, P. J. (1981).** "Oscillations in the surface structure of Sn-doped GaAs during growth by MBE." *Surface Science*, 103(1), L90–L96.
   - First observation of RHEED intensity oscillations during MBE growth.
6. **Neave, J. H., Joyce, B. A., Dobson, P. J., & Norton, N. (1983).** "Dynamics of film growth of GaAs by MBE from Rheed observations." *Applied Physics A*, 31(1), 1–8.
   - Established the monolayer-period relation between specular RHEED oscillations and 2D layer-by-layer nucleation/coalescence.
7. **Neave, J. H., Dobson, P. J., Joyce, B. A., & Zhang, J. (1985).** "Reflection high-energy electron diffraction oscillations from vicinal surfaces—a new approach to surface diffusion measurements." *Applied Physics Letters*, 47(2), 100–102.
   - Linked disappearance of oscillations at elevated temperature to the transition from 2D nucleation to step-flow growth.
8. **Zhang, J., Neave, J. H., Dobson, P. J., & Joyce, B. A. (1987).** "Effects of diffraction conditions and processes on RHEED intensity oscillations during the MBE growth of GaAs." *Applied Physics A*, 42(4), 317–326.
   - Demonstrated phase shifts, incidence-angle dependence, and frequency doubling in RHEED oscillations due to dynamical scattering.
9. **Adachi, S. (2017).** "III-V Ternary and Quaternary Compounds." *Springer Handbook of Electronic and Photonic Materials*, Ch. 30. DOI: `10.1007/978-3-319-48933-9_30`.
   - Source for III-V binary and alloy lattice parameters (cited in `src/frheed/core/materials.py`).
10. **Vurgaftman, I., Meyer, J. R., & Ram-Mohan, L. R. (2001).** "Band parameters for III–V compound semiconductors and their alloys." *Journal of Applied Physics*, 89(11), 5815–5875.
    - Standard reference for III-V lattice constants, bowing parameters, and thermal expansion coefficients.

## Related Open-Source Tools and Lab Context
11. **PyRHEED (Xiang, Y.).** Open-source Python tool for RHEED profile fitting (Gaussian/Voigt), 2D reciprocal space mapping, pole figures, and kinematic simulations.
12. **Rheedium.** End-to-end RHEED simulation from crystal structure files (CIF, POSCAR, XYZ).
13. **ML-Assisted & Autonomous MBE RHEED Pipelines.** Recent work on U-Net/autoencoder deoxidation and phase classification, Peak Sequence Transformers (PS-Transformer) for temporal tracking, PCA/K-means clustering of growth trajectories, and real-time edge inference for closed-loop MBE control.
14. **UCSB Palmstrøm Group MBE Context.** Epitaxial growth of 6.1 Å III-V heterostructures (InAs/GaSb/AlSb), Heusler and half-Heusler alloys, and cryogenic/superconductor–semiconductor hybrids (Al/InAs, Ta), where RHEED monitors deoxidation, strain relaxation, reconstruction transitions, and sub-monolayer flux calibration.
