# Further reading on physics and numerical methods

- **[Marti & Muller 1994](https://ui.adsabs.harvard.edu/abs/2003LRR.....6....7M/abstract)**: The relativistic shock-tube work that got me started. Andrew recommended I read it while learning relativistic hydrodynamics as a graduate student, and it remains a good entry point.
- **[Font 2007](https://ui.adsabs.harvard.edu/abs/2008LRR....11....7F/abstract)**: A review of numerical methods for relativistic magnetohydrodynamics.
- **[Andersson & Comer 2021](https://link.springer.com/article/10.1007/s41114-021-00031-6)**: A modern review of relativistic fluid dynamics with a particularly good introduction.
- **[Moseley et al. 2026](https://arxiv.org/abs/2604.23041)**: A method for evolving Lagrangian tracer particles in an Eulerian fluid simulation. I learned about this work directly from Romain Teyssier and found it very useful for SIMBI.
- **[Berberich et al. 2021](https://www.sciencedirect.com/science/article/pii/S0045793021000244#section-cited-by)**: A modern and generic technique for well-balanced evolution that is equation of state independent.
- **[Guillard & Viozat 1999](https://doi.org/10.1016/S0045-7930%2898%2900017-6)**: An asymptotic analysis showing why numerical viscosity in upwind schemes scales poorly at low Mach number.
- **[Chen, Lin, Li & Yan 2020](https://doi.org/10.1137/18M119032X)**: The HLLC+ solver used by SIMBI for low-Mach flows. It treats the normal velocity jump and transverse carbuncle instability separately; Appendix A gives concise pseudocode.
- **[Chen et al. 2022](https://doi.org/10.1016/j.jcp.2022.111027)**: A general presentation of the low-Mach correction for Rusanov, HLL, Roe, HLLC, and AUSM+ solvers.
- **[Fleischmann, Adami & Adams 2020](https://www.sciencedirect.com/science/article/pii/S0021999120305362)**: The HLLC-LM solver, which SIMBI previously included. Its signal-speed scaling also damps the pressure jump, an important distinction for hydrostatic problems.
- **[Quirk 1994](https://doi.org/10.1002/fld.1650180603)**: The source of the odd-even decoupling test used by SIMBI as a carbuncle regression.

---

[Previous · Checking an extension](symbi/verification.md)  |  [Next · Troubleshooting](support.md)
