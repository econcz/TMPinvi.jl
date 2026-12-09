# TMPinvi.jl — Interactive Tabular Matrix Problems via Pseudoinverse Estimation

**Interactive Tabular Matrix Problems via Pseudoinverse Estimation (TMPinvi)** is an interactive wrapper of the `tmpinv()` function of the [TMPinv.jl](https://github.com/econcz/TMPinv.jl) package. It extends `tmpinv()` with pre- and post-estimation processing and a streamlined way to pass prior cell information.

Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv) is a two-step estimation method that reformulates structured table-based systems — such as allocation problems, transaction matrices and input–output tables — as structured least-squares problems. Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSPModels.jl) framework, TMPinv solves systems with row and column constraints, block structure and optionally reduced dimensionality in two steps ([The Estimator](@ref the-estimator)): (1) it constructs a canonical constraint form and applies a pseudoinverse-based projection; (2) a convex-programming correction stage then selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense.

Bounds on the cells (e.g. non-negativity, upper limits or fixed cells) are enforced exactly by CLSP; the totals and the known cell values are fitted in least squares (see [How TMPinvi Works](@ref how-tmpinvi-works) and [Limitations](@ref limitations)). All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](@ref bibliography).

Version 1.0.0 of TMPinvi.jl is a port of version 3.1.0 of the R package [rtmpinvi](https://cran.r-project.org/package=rtmpinvi) to Julia, which implements the methodology of version 5.1.0 of the Python package [pytmpinvi](https://github.com/econcz/pytmpinvi) (and, through TMPinv.jl 1.0.0 and CLSPModels.jl 1.0.0, of pytmpinv 5.1.0 and pyclsp 5.1.0); the [Julia-specific differences](@ref julia-specific-differences) are listed below. Changes between versions are listed in [CHANGELOG.md](https://github.com/econcz/TMPinvi.jl/blob/main/CHANGELOG.md).

## [Installation](@id installation)

```julia
using Pkg
Pkg.add("TMPinvi")
```

The package requires Julia ≥ 1.10 and depends on [TMPinv.jl](https://github.com/econcz/TMPinv.jl) ≥ 1.0.0 and [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl) ≥ 1.0.0 (with JuMP and its solvers OSQP, Clarabel and HiGHS, installed automatically). The examples use the standard libraries `LinearAlgebra`, `Random` and `Printf` (the Quick Example also uses `erfinv()` of [SpecialFunctions.jl](https://github.com/JuliaMath/SpecialFunctions.jl), which a project must add itself):

```julia
Pkg.add("SpecialFunctions")
```

## Contents

```@contents
Pages = ["method.md", "examples.md", "reference.md", "troubleshooting.md", "versions.md", "citing.md", "api.md"]
Depth = 1
```
