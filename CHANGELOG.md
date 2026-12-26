# Changelog

## 0.2.0

- Eigenvalues for three or more species were wrong (symmetric: bad rotation; other matrices: Gershgorin disc data returned as eigenvalues), so unstable systems could be reported stable.
- A step that is too long no longer turns a population into zero; simulations report it as an error.
- `PerturbationTest` measures deviation relative to each population, and recovery means still inside tolerance at the end.
- NaN no longer passes equilibrium or convergence checks.
- Constructors, simulations, perturbation runs and phase portraits now return `Result`.
