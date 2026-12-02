# TMPinvi.jl — Interactive Tabular Matrix Problems via Pseudoinverse Estimation

**Interactive Tabular Matrix Problems via Pseudoinverse Estimation (TMPinvi)** provides an interactive wrapper for the `tmpinv()` function of the [TMPinv.jl](https://github.com/econcz/TMPinv.jl "Tabular Matrix Problems via Pseudoinverse Estimation") package, with options extending its functionality to pre- and post-estimation processing and streamlined incorporation of prior cell information. Tabular Matrix Problems via Pseudoinverse Estimation (TMPinv) is a two-step estimation method that reformulates structured table-based systems — such as allocation problems, transaction matrices and input–output tables — as structured least-squares problems. Based on the [Convex Least Squares Programming (CLSP)](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming") framework, TMPinv solves systems with row and column constraints, block structure and optionally reduced dimensionality by (1) constructing a canonical constraint form and applying a pseudoinverse-based projection, followed by (2) a convex-programming correction stage that selects, among the equally well-fitting solutions, the one closest to the pseudoinverse estimate in a Lasso, Ridge or Elastic Net sense. Bounds on the cells (e.g. non-negativity, upper limits or fixed cells) are enforced exactly by CLSP; the totals and the known cell values are fitted in least squares (see [How TMPinvi Works](#how-tmpinvi-works) and [Limitations](#limitations)). All calculations use `Float64` precision.

The method is described in Bolotov (2025), see [Bibliography](#bibliography). Version 1.0.0 of TMPinvi.jl is a port of version 3.0.0 of the R package [rtmpinvi](https://cran.r-project.org/package=rtmpinvi) to Julia, which implements the methodology of version 5.0.0 of the Python package [pytmpinvi](https://github.com/econcz/pytmpinvi) (and, through TMPinv.jl 1.0.0 and CLSP.jl 1.0.0, of pytmpinv 5.0.0 and pyclsp 5.0.0); the [Julia-specific differences](#julia-specific-differences) are listed below. Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

## Contents

- [Installation](#installation)
- [How TMPinvi Works](#how-tmpinvi-works): [What TMPinvi Adds](#what-tmpinvi-adds), [The Order of Operations](#the-order-of-operations), [Prior Cell Information (`ival`)](#prior-cell-information-ival), [Dynamic Bounds (`ibounds`)](#dynamic-bounds-ibounds), [Pre- and Post-Estimation Hooks](#pre--and-post-estimation-hooks), [`update`, `replace_value` and `replaced`](#update-replace_value-and-replaced)
- [Examples](#examples):
  [1. Completing a Panel of Trade Matrices](#1-quick-example-completing-a-panel-of-trade-matrices),
  [2. Prior Cell Information and `update`](#2-prior-cell-information-and-update),
  [3. Static, Programmatic and Callable Bounds](#3-static-programmatic-and-callable-bounds),
  [4. Pre- and Post-Estimation Hooks](#4-pre--and-post-estimation-hooks),
  [5. `replace_value`, `replaced` and `update`](#5-replace_value-replaced-and-update),
  [6. Reduced (Block-Wise) Models](#6-reduced-block-wise-models)
- [User Reference](#user-reference): [TMPinvi Keywords](#tmpinvi-keywords), [TMPinv Keywords](#tmpinv-keywords), [CLSP Keywords](#clsp-keywords), [Returns](#returns), [Methods](#methods)
- [Warnings and Troubleshooting](#warnings-and-troubleshooting)
- [Limitations](#limitations)
- [Julia-Specific Differences](#julia-specific-differences)
- [What's New in 1.0.0](#whats-new-in-100)
- [Citing](#citing)
- [Acknowledgements](#acknowledgements) · [Bibliography](#bibliography) · [License](#license)

## Installation

```julia
using Pkg
for p in ("CLSP.jl", "TMPinv.jl", "TMPinvi.jl")
    Pkg.add(url = "https://github.com/econcz/" * p)
end
```

The package requires Julia ≥ 1.10, [TMPinv.jl](https://github.com/econcz/TMPinv.jl) 1.0.0 and [CLSP.jl](https://github.com/econcz/CLSP.jl) 1.0.0 (with JuMP, OSQP, Clarabel and HiGHS, installed automatically).

## How TMPinvi Works

### What TMPinvi Adds

`tmpinvi()` estimates the same model as `TMPinv.tmpinv()` (an allocation problem, AP (TM), of CLSP with row and column totals, optional known values, bounds, a zero diagonal, symmetry or reduced blocks) and adds four options for interactive and repeated use, e.g. in loops over years, regions or iterations of a data-completion workflow:

- **Prior cell information** (`ival`): an m × p matrix of known cell values with `NaN` (or `missing`) for the missing cells, instead of a model matrix `M` and a vector `b_val`.
- **Dynamic bounds** (`ibounds`): cell-value bounds that can be computed from the data, created or filled in place by `preestimation()`, or supplied as a function `ibounds(ival)`.
- **Hooks** (`preestimation`, `postestimation`): functions called before and after the estimation, e.g. to prepare the inputs or to record the diagnostics of every fit.
- **Updating** (`update`): the matrix `ival` with its missing cells filled by the estimate, returned as `result.data`.

All other keywords (`b_row`, `b_col`, `S`, `i`, `j`, `zero_diagonal`, `reduced`, `sweep_limit`, `symmetric`, `replace_value`, `tolerance`, `iteration_limit`, `cond_tolerance`, `slack_sign`, `r`, `final`, `alpha`) are passed to `tmpinv()`, and the further keywords of CLSP (`Z`, `rcond`, `scale`, `solver`, solver attributes) are passed on by `tmpinv()` to `CLSP.clsp`. For the estimator itself — the canonical form, the exact enforcement of the bounds by bounded-variable least squares, Step 2, the zero diagonal, symmetry and the reduced models — see the documentation of [TMPinv.jl](https://github.com/econcz/TMPinv.jl "Tabular Matrix Problems via Pseudoinverse Estimation") and [CLSP.jl](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming").

### The Order of Operations

A call of `tmpinvi()` performs the following steps:

1. `ival` is converted to a `Matrix{Float64}` with `NaN` for the missing cells (`NaN`, `missing` or `nothing`) and checked (2-D, numeric, no `Inf`, the dimensions of the table (m, p) = (`length(b_row)`·`i`, `length(b_col)`·`j`)); if `ival` is supplied, `M` and `b_val` are discarded.
2. `preestimation(ival)` is called. It receives the matrix of step 1 (or `nothing`) and may change it in place (Julia arrays are mutable, as in pytmpinvi); its return value is ignored.
3. The known cells of `ival` (row-major, i.e. in the order of `vec(permutedims(ival))`) become the model rows: `M` is the corresponding row subset of the identity matrix and `b_val` their values. If all cells are missing, no model rows are passed.
4. `ibounds` is used as the bounds: if it is not `nothing`, `bounds` is discarded; if it is a function, it is called as `ibounds(ival)` after `preestimation()`, and its return value is used. An array passed as `ibounds` may have been filled in place by `preestimation()`.
5. `TMPinv.tmpinv(bounds = ibounds, M = M, b_val = b_val, ...)` is solved: `tmpinv()` normalizes the bounds, builds the CLSP problem(s), `CLSP.clsp(problem = "ap", ...)`, and applies `symmetric` and `replace_value`.
6. `postestimation(model)` is called with the `CLSPModel` of the full model, or `postestimation(model[i], i)` for each block fit (i = 1, 2, …) of the last sweep of the reduced model.
7. `result.data` is built: `ival` with the missing cells filled from `result.x` (`update = true`), or `result.x`.

### Prior Cell Information (`ival`)

The known cells of `ival` are model rows of CLSP, i.e. *least-squares rows* like the totals: if they are consistent with the totals and the bounds, they are reproduced exactly (up to rounding, Example 2); otherwise, they are traded off against the totals (Example 3). To impose a known value exactly, fix the cell through its bounds, low = high, e.g. with a function `ibounds` that returns `(v, v)` for the known cells (Example 3 (c)). In the reduced model, the known cells are mapped to the blocks (`M` is a row subset of the identity matrix, as required by `tmpinv()`) and fitted together with the totals by the block sweeps.

### Dynamic Bounds (`ibounds`)

`ibounds` accepts every form of `tmpinv(bounds = ...)`: a single pair `(low, high)` for all cells, a vector of one pair or of m·p pairs (row-major), or an (m·p) × 2 matrix. `nothing`, `NaN` and ±`Inf` denote an unbounded side, so that columns with missing bounds can be passed directly (`[lb ub]`, Example 1), and low = high fixes a cell. The bounds are enforced exactly by CLSP in both steps, also in the reduced model; malformed bounds throw a `TMPinvError`. "Dynamic" bounds can be supplied in three ways (Example 3):

- **static**: a pair, vector or matrix computed before the call, e.g. from a regression (Example 1);
- **programmatic**: a vector that `preestimation(ival)` fills in place (e.g. with `append!`), passed as `ibounds`;
- **callable**: a function `ibounds(ival)` that returns the bounds; it is called after `preestimation()` and receives the same `ival` (`nothing` if no `ival` is supplied). A return value of `nothing` leaves the cells unbounded.

### Pre- and Post-Estimation Hooks

`preestimation(ival)` is called once before the estimation; `postestimation(model)` is called after it with the fitted `CLSPModel` (`result.model`), or `postestimation(model[i], i)` for each block `i` of a reduced model (the block fits of the last sweep). The return values of both hooks are ignored. The `CLSPModel` holds the outcome of the fit (CLSP.jl 1.0.0), e.g. `model.status` (`"step1"`, `"final"`, `"solver"`, …), `model.rho` (the smallest residual attainable under the bounds), `model.residual`, `model.fixed` (the components at a bound at the end of Step 1), `model.zhat0`, `model.rank` and the goodness-of-fit statistics, so that a postestimation hook can log or check every fit (Example 4); results are collected outside the hook, e.g. in a `Dict` or a vector captured by the hook. `model.x` is the CLSP estimate before the symmetrization and the replacement of `tmpinv()`.

### `update`, `replace_value` and `replaced`

With `update = true`, `result.data` is `ival` with its missing cells replaced by the corresponding cells of `result.x`; the known cells keep their values from `ival`, even if the estimate differs from them (soft rows) or is symmetrized. Without `ival` or with `update = false`, `result.data` is `result.x`.

`replace_value` (`NaN` by default) applies only to the cells of a (full or block) model whose bounded Step 1 did not converge (`model.status["step1"]` starting with *"not converged"*) and to the cells that violate their bounds after the symmetrization (`symmetric = true` with asymmetric bounds), together with their mirror cells (so that the table stays symmetric); `nothing` keeps the estimate. The replaced cells are reported in the `Matrix{Bool}` `result.replaced` (copied from the result of `tmpinv()`), and they are carried into `result.data` only where `ival` is missing (Example 5). A replaced cell in `result.data` therefore marks a missing cell that could not be estimated reliably.

## Examples

Each example below is self-contained; the output shown was produced by running it with TMPinvi.jl 1.0.0, TMPinv.jl 1.0.0 and CLSP.jl 1.0.0 (Julia 1.13.4, macOS arm64; the last digits of solver-dependent values may differ across platforms and solver versions). The random tables are drawn with `Random.Xoshiro` and differ from those of the pytmpinvi and rtmpinvi examples.

### 1. Quick Example: Completing a Panel of Trade Matrices

```julia
using TMPinvi, LinearAlgebra, Random, Printf, SpecialFunctions

# Reproducibility
rng    = Xoshiro(123456789)

iso2   = ["CN", "DE", "JP", "NL", "US"]
T      = 10
year   = collect(2016:2016 + T - 1)
m      = length(iso2)

# Construct a panel: one row per (year, iso2), columns EX_CN ... EX_US, EX, IM
panel_year = repeat(year; inner = m)
panel_iso2 = repeat(iso2; outer = T)
EXc    = fill(NaN, T * m, m)                                 # EX_CN ... EX_US
EX     = fill(NaN, T * m)
IM     = fill(NaN, T * m)

X_true = Dict{Int, Matrix{Float64}}()

# Generate true transaction matrices and incomplete observations
for (t, y) in enumerate(year)
    scale = 1000.0 * 1.05^(t - 1)

    X = scale .* rand(rng, m, m)
    X[diagind(X)] .= 0.0

    X_true[y] = copy(X)

    rows = panel_year .== y
    EX[rows] = vec(sum(X; dims = 2))
    IM[rows] = vec(sum(X; dims = 1))

    X_obs = copy(X)
    X_obs[rand(rng, m, m) .> 0.5] .= NaN

    EXc[rows, :] = X_obs
end

# Construct upper bounds using linear models (EX_c ~ year * iso2, OLS)
cv     = sqrt(2) * erfinv(0.95)                              # 97.5% quantile of N(0, 1)
dummy  = Float64.(panel_iso2 .== permutedims(iso2[2:end]))   # iso2 dummies (CN: base)
D      = [ones(T * m) panel_year dummy panel_year .* dummy]  # design of year * iso2
LB     = zeros(T * m, m)
UB     = fill(NaN, T * m, m)
for c in 1:m
    obs  = .!isnan.(EXc[:, c])
    Do   = D[obs, :]
    G    = pinv(Do' * Do)
    beta = G * Do' * EXc[obs, c]
    s2   = sum(abs2, EXc[obs, c] - Do * beta) / (count(obs) - rank(Do))
    fit  = D * beta
    se   = sqrt.(s2 .* vec(sum((D * G) .* D; dims = 2)))
    ub   = fit .+ cv .* se
    ub[ub .< 0] .= NaN                                       # NaN: no upper bound
    UB[:, c] = ub
end

EX_out = copy(EXc)

# Iterative completion/refinement
fits   = Dict{Tuple{Int, Int}, Tuple{String, Float64}}()

for step in 1:2
    for y in year
        idx  = panel_year .== y

        ival = EX_out[idx, :]

        lb   = vec(permutedims(LB[idx, :]))                  # row-major
        ub   = vec(permutedims(UB[idx, :]))

        fit  = tmpinvi(
            ival           = ival,
            ibounds        = [lb ub],                        # (m * m) × 2, NaN = unbounded
            b_row          = EX[idx],
            b_col          = IM[idx],
            zero_diagonal  = "exact",                        # x_kk = 0 via bounds
            alpha          = 1.0,
            update         = true,
            postestimation = model -> (fits[(step, y)] = (model.status["step1"], model.rho)),
        )

        EX_out[idx, :] = fit.data
    end
end

# results
last   = findall(panel_year .== year[end])
println(" year iso2", join([lpad("EX_" * c, 8) for c in iso2]), lpad("EX", 8), lpad("IM", 8))
for r in last
    println(" ", panel_year[r], "   ", panel_iso2[r],
            join([lpad(@sprintf("%.1f", v), 8) for v in (EX_out[r, :]..., EX[r], IM[r])]))
end
println("missing cells left: ", count(isnan, EX_out))
X_hat  = Dict(y => EX_out[panel_year .== y, :] for y in year)
@printf("max |row sums - EX|: %.2e\n",
        maximum(maximum(abs.(sum(X_hat[y]; dims = 2) .- sum(X_true[y]; dims = 2))) for y in year))
@printf("max |col sums - IM|: %.2e\n",
        maximum(maximum(abs.(sum(X_hat[y]; dims = 1) .- sum(X_true[y]; dims = 1))) for y in year))
println("min(X_hat): ", minimum(minimum(X_hat[y]) for y in year),
        "  max |diag(X_hat)|: ", maximum(maximum(abs.(diag(X_hat[y]))) for y in year))
println("step 1 status: ", sort(unique(first(v) for v in values(fits))))
for step in 1:2
    println("rho, pass $step: ", join([@sprintf("%.1f", fits[(step, y)][2]) for y in year], " "))
end

x_true = vcat([vec(permutedims(X_true[y])) for y in year]...)
x_hat  = vcat([vec(permutedims(X_hat[y]))  for y in year]...)
@printf("R2_user_defined: %.4f\n",
        1 - sum(abs2, x_true - x_hat) / sum(abs2, x_true .- sum(x_true) / length(x_true)))
```

Output:

```text
 year iso2   EX_CN   EX_DE   EX_JP   EX_NL   EX_US      EX      IM
 2025   CN     0.0   314.6  1268.7   711.4   548.3  3024.6  3971.2
 2025   DE  1038.5     0.0   351.1   604.5   606.5  2586.2  3467.2
 2025   JP  1141.1   137.2     0.0   650.3   709.1  2514.0  3854.3
 2025   NL   957.8  1531.7   637.5     0.0   769.7  3786.1  3297.8
 2025   US   806.4  1744.7  1420.6  1111.7     0.0  5357.5  2677.9
missing cells left: 0
max |row sums - EX|: 3.10e+02
max |col sums - IM|: 4.53e+02
min(X_hat): 0.0  max |diag(X_hat)|: 0.0
step 1 status: ["converged"]
rho, pass 1: 200.1 199.7 266.2 477.8 413.1 341.9 117.6 195.8 290.2 264.4
rho, pass 2: 200.1 199.7 266.2 477.8 413.1 341.9 117.6 195.8 290.2 264.4
R2_user_defined: 0.8975
```

The panel contains ten 5 × 5 export matrices with a zero diagonal, of which about half of the cells are observed, together with the exports (`EX`, row totals) and imports (`IM`, column totals) of every country. The upper bounds of the cells are normal-approximation upper limits of 95% confidence intervals of the fitted means (the fitted mean plus 1.96 standard errors; the t-based limits of these regressions are somewhat wider) of a linear model by country and year (estimated by least squares on the observed cells; negative limits are set to `NaN`, i.e. no upper bound), and the lower bounds are 0; they are passed as an (m·m) × 2 matrix with `NaN` sides. These caps are upper confidence limits of a mean, not 95% upper limits of individual flows, and serve as illustrative assumptions. All missing cells are filled, and the fitted tables respect the bounds and the exact zero diagonal; the returned `data` keeps the observed values, which may lie above their upper bounds. In every year, however, the totals, the observed cells and the bounds cannot all be met (the totals and the bounds alone may still be compatible): the bounds are kept, and the totals and the observed cells are fitted in least squares with the smallest attainable residual ρ > 0 (recorded by the postestimation hook), so that the row and column sums deviate from `EX` and `IM`. In the second pass, all cells are known: `update = true` leaves `data` unchanged, and refitting the completed tables reproduces the fitted tables of the first pass: compared cell by cell, the two passes agree up to rounding (the largest difference is 4.7·10⁻¹²); the equal values of ρ alone would not show this. R² refers to all cells, including the observed ones, so that it does not measure the accuracy of the imputed cells alone.

### 2. Prior Cell Information and `update`

```julia
using TMPinvi, Random, Printf

# AP (TM) 4×5 table with known row and column sums, known cells (ival) and x ≥ 0

rng      = Xoshiro(9)

# sample (dataset)
m, p     = 4, 5                                              # matrix dimensions (m × p)
X_true   = round.(10 .* rand(rng, m, p); digits = 1)         # non-negative X_true
X_true[rand(rng, m, p) .< 0.4] .= 0.0                        # empty cells
ival     = copy(X_true)                                      # prior cell information
ival[rand(rng, m, p) .< 0.6] .= NaN                          # missing cells (NaN)

# model
result   = tmpinvi(
               ival    = ival,                               # known cells → M, b_val
               ibounds = (0, nothing),                       # x ≥ 0, enforced exactly
               b_row   = vec(sum(X_true; dims = 2)), b_col = vec(sum(X_true; dims = 1)),
               update  = true                                # fill the missing cells
           )
x_free   = tmpinvi(ival = ival, b_row = vec(sum(X_true; dims = 2)),   # without bounds
                   b_col = vec(sum(X_true; dims = 1))).x

# results
println("true X:");  display(X_true)
println("ival:");    display(ival)
println("result.data (ival with the missing cells filled):")
display(round.(result.data; digits = 4))
known    = .!isnan.(ival)
println("known cells: ", count(known), "  model rows: ",
        size(result.model.A, 1) - result.model.C_idx[1],
        "  cells at 0 in Step 1: ", count(result.model.fixed))
println("min(X_hat)             : ", minimum(result.x))
println("min(X_hat), unbounded  : ", round(minimum(x_free); digits = 4))
@printf("max |X_hat - X_true|   : %.2e\n", maximum(abs.(result.data .- X_true)))
@printf("max |known - ival|     : %.2e\n", maximum(abs.(result.x[known] .- ival[known])))
@printf("max |row sums - b_row| : %.2e\n",
        maximum(abs.(sum(result.data; dims = 2) .- sum(X_true; dims = 2))))
@printf("max |col sums - b_col| : %.2e\n",
        maximum(abs.(sum(result.data; dims = 1) .- sum(X_true; dims = 1))))
@printf("status: %s / %s, rho = %.2e, replaced = %d\n", result.model.status["step1"],
        result.model.status["final"], result.model.rho, count(result.replaced))
```

Output:

```text
true X:
4×5 Matrix{Float64}:
 0.0  0.0  4.5  2.7  2.1
 0.0  2.9  0.0  0.0  6.2
 0.0  0.0  9.8  9.9  1.1
 0.0  0.0  0.0  0.0  0.0
ival:
4×5 Matrix{Float64}:
 NaN    NaN      4.5  NaN    NaN
   0.0    2.9  NaN      0.0    6.2
   0.0    0.0    9.8    9.9  NaN
 NaN    NaN      0.0  NaN    NaN
result.data (ival with the missing cells filled):
4×5 Matrix{Float64}:
 0.0  0.0  4.5  2.7  2.1
 0.0  2.9  0.0  0.0  6.2
 0.0  0.0  9.8  9.9  1.1
 0.0  0.0  0.0  0.0  0.0
known cells: 10  model rows: 10  cells at 0 in Step 1: 3
min(X_hat)             : 0.0
min(X_hat), unbounded  : -0.6
max |X_hat - X_true|   : 2.58e-14
max |known - ival|     : 2.66e-14
max |row sums - b_row| : 2.13e-14
max |col sums - b_col| : 4.62e-14
status: converged / optimal, rho = 5.05e-14, replaced = 0
```

The 10 known cells of `ival` become 10 model rows (a row subset of the identity matrix). Without bounds, the minimum-norm estimate has negative cells (−0.6); with `ibounds = (0, nothing)`, 3 cells are at the bound 0 in Step 1, and the totals and the known cells, which are consistent, are reproduced up to rounding (ρ ≈ 0). Here, the totals, the known cells and x ≥ 0 identify the table: `result.data`, i.e. `ival` with the 10 missing cells filled, equals the true table up to rounding.

### 3. Static, Programmatic and Callable Bounds

```julia
using TMPinvi, Random, Printf

# AP (TM) 4×4 table with known totals and a noisy prior for the first row (ival):
# static, programmatic and callable bounds (ibounds)

rng      = Xoshiro(3)

# sample (dataset)
m, p     = 4, 4                                              # matrix dimensions (m × p)
X_true   = round.(1 .+ 8 .* rand(rng, m, p); digits = 1)     # positive X_true
ival     = fill(NaN, m, p)
ival[1, :] = round.(X_true[1, :] .* (0.7 .+ 0.6 .* rand(rng, p)); digits = 1)  # noisy prior
b_row    = vec(sum(X_true; dims = 2))                        # row sums (length m)
b_col    = vec(sum(X_true; dims = 1))                        # column sums (length p)
known    = .!isnan.(ival)
println("first row: true = ", X_true[1, :], ", prior = ", ival[1, :],
        ", b_row[1] = ", round(b_row[1]; digits = 1),
        ", sum(prior) = ", round(sum(ival[1, :]); digits = 1))

function report(label, result)
    @printf("%s: rho = %.4f, fixed = %d\n", label, result.model.rho, count(result.model.fixed))
    println("    first row: ", round.(result.x[1, :]; digits = 4),
            "  row sums - b_row: ", round.(vec(sum(result.x; dims = 2)) .- b_row; digits = 4))
end

# (a) static bounds: an (m * p) × 2 matrix, NaN = unbounded side
lohi     = [zeros(m * p) fill(NaN, m * p)]
res_a    = tmpinvi(ival = ival, ibounds = lohi, b_row = b_row, b_col = b_col)
report("(a) static, x ≥ 0              ", res_a)

# (b) programmatic bounds: a vector filled in place by preestimation(ival)
bounds   = Any[]
build_bounds!(ival) = append!(bounds, [isnan(v) ? (0, nothing) : (0.99v, 1.01v)  # prior ± 1%
                                       for v in vec(permutedims(ival))])
res_b    = tmpinvi(ival = ival, ibounds = bounds, preestimation = build_bounds!,
                   b_row = b_row, b_col = b_col)
report("(b) vector, prior ± 1%         ", res_b)

# (c) callable bounds: ibounds(ival) is called after preestimation()
res_c    = tmpinvi(ival = ival,
                   ibounds = v -> [isnan(x) ? (0, nothing) : (x, x)       # prior cells fixed
                                   for x in vec(permutedims(v))],
                   b_row = b_row, b_col = b_col)
report("(c) callable, prior cells fixed", res_c)
println("    prior cells reproduced exactly: ", all(res_c.x[known] .== ival[known]))
```

Output:

```text
first row: true = [7.0, 4.7, 7.3, 6.8], prior = [9.1, 3.8, 6.4, 5.5], b_row[1] = 25.8, sum(prior) = 24.8
(a) static, x ≥ 0              : rho = 0.4529, fixed = 0
    first row: [9.3051, 4.0051, 6.6051, 5.7051]  row sums - b_row: [-0.1795, 0.0256, 0.0256, 0.0256]
(b) vector, prior ± 1%         : rho = 0.8143, fixed = 4
    first row: [9.191, 3.838, 6.464, 5.555]  row sums - b_row: [-0.752, 0.1074, 0.1074, 0.1074]
(c) callable, prior cells fixed: rho = 1.0690, fixed = 4
    first row: [9.1, 3.8, 6.4, 5.5]  row sums - b_row: [-1.0, 0.1429, 0.1429, 0.1429]
    prior cells reproduced exactly: true
```

The prior values of the first row sum to 24.8, whereas the row total is 25.8, so that the known values and the totals are inconsistent. (a) With x ≥ 0 only (a matrix with `NaN` upper bounds), the prior cells are least-squares rows like the totals and are traded off against them (ρ = 0.4529). (b) The vector `bounds` is filled in place by `preestimation()` with a band of ±1% around the prior values (Julia arrays are mutable, as in pytmpinvi) and passed as `ibounds`: the four cells end at the upper ends of their bands (`fixed` = 4), and ρ = 0.8143. (c) The function `ibounds(ival)` fixes the prior cells through low = high: they are reproduced exactly, and the misfit is carried by the totals alone (ρ = 1.0690, the first row sum falls short of its total by 1.0).

### 4. Pre- and Post-Estimation Hooks

```julia
using TMPinvi, Random, Printf

# Three 5×5 tables with incomplete prior information (ival), estimated in a loop: the
# hooks log the share of missing cells and the outcome of each CLSP fit

rng      = Xoshiro(42)
log      = Dict{Symbol, Any}[]

pre(ival)   = push!(log, Dict{Symbol, Any}(:missing => count(isnan, ival) / length(ival)))

post(model) = merge!(log[end], Dict(:step1 => model.status["step1"],
                                    :final => model.status["final"],
                                    :solver => model.status["solver"], :rho => model.rho,
                                    :residual => model.residual,
                                    :fixed => count(model.fixed)))

local result
for t in 0:2
    X_true = 5 .* rand(rng, 5, 5) .* (rand(rng, 5, 5) .> 0.3)
    ival   = ifelse.(rand(rng, 5, 5) .< 0.4, X_true, NaN)
    global result = tmpinvi(ival = ival, ibounds = (0, nothing), preestimation = pre,
                            postestimation = post, update = true,
                            b_row = vec(sum(X_true; dims = 2)),
                            b_col = vec(sum(X_true; dims = 1)) .* (1 + 0.02t))  # inconsistent for t > 0
end

for (t, e) in enumerate(log)
    @printf("t = %d: missing = %.2f, step1 = %s, final = %s (%s), rho = %.4f, residual = %.4f, fixed = %d\n",
            t - 1, e[:missing], e[:step1], e[:final], e[:solver], e[:rho], e[:residual], e[:fixed])
end
display(summary(result))
```

Output:

```text
t = 0: missing = 0.56, step1 = converged, final = optimal (OSQP), rho = 0.0000, residual = 0.0000, fixed = 3
t = 1: missing = 0.52, step1 = converged, final = optimal (OSQP), rho = 0.2261, residual = 0.2261, fixed = 2
t = 2: missing = 0.48, step1 = converged, final = optimal (OSQP), rho = 0.6177, residual = 0.6177, fixed = 2
Estimator Configuration:
  Generalized inverse:   Moore-Penrose
  Iterations (r):                    1
  Tolerance:                 1.490e-08
  Final correction:               true
  Regularization (α):           1.0000
  Bounds (x):                 [0, inf]
  Slack sign (S ≥ 0):            false
  Column scaling:                false
  Fixed variables:                   2

Numerical Stability:
  kappaC:                       1.4142
  kappaB:                       1.0802
  kappaA:                      10.9030
  rank:                             22

Goodness of Fit:
  r2_partial:                   1.0000
  nrmse:                        0.0240
  nrmse_partial:             3.200e-15
  z_lower:        min= 0.000e+00  max=    4.0834  mean=    1.6226  sd=    1.5505
  z_upper:        min= 0.000e+00  max=    5.9438  mean=    2.3619  sd=    2.2569
  x_lower:        min= 0.000e+00  max=    4.0834  mean=    1.6226  sd=    1.5505
  x_upper:        min= 0.000e+00  max=    5.9438  mean=    2.3619  sd=    2.2569
  y_lower:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
  y_upper:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
```

The preestimation hook records the share of missing cells of each table, and the postestimation hook the outcome of each CLSP fit: the status of both steps and the solver of Step 2 (OSQP here; *"none (anchor feasible)"* when the unbounded anchor already satisfies the bounds, so that no solver is needed), ρ, the residual and the number of cells at the bound 0 in Step 1. The first table is consistent (ρ ≈ 0); the column totals of the second and third tables are scaled by 1.02 and 1.04, so that ρ > 0. `summary()` returns the configuration and the diagnostics of the last fit: the known cells are reproduced (`r2_partial` = 1, `nrmse_partial` ≈ 0), and the misfit is carried by the totals.

### 5. `replace_value`, `replaced` and `update`

```julia
using TMPinvi

# AP (TM) 3×3 symmetric table with an asymmetric cell-specific bound and a known cell:
# replace_value, replaced and update

X_true   = [0.0 2.0 1.0;
            2.0 0.0 3.0;
            1.0 3.0 0.0]
ival     = fill(NaN, 3, 3)
ival[2, 1] = 2.0                                             # a known cell (x_21)
lohi     = Any[(0, nothing) for _ in 1:9]                    # x ≥ 0
lohi[2]  = (0, 0.1)                                          # x_12 ≤ 0.1, but not x_21
local result
for replace_value in (NaN, nothing)
    global result = tmpinvi(ival = ival, ibounds = lohi, update = true, symmetric = true,
                            replace_value = replace_value,
                            b_row = vec(sum(X_true; dims = 2)),
                            b_col = vec(sum(X_true; dims = 1)))
    rc   = sort(Tuple.(findall(result.replaced)))            # replaced cells
    println("replace_value = ", replace_value, ": replaced cells = ",
            isempty(rc) ? "none" : join(string.(rc), " "))
    println("result.x:");    display(round.(result.x;    digits = 4))
    println("result.data:"); display(round.(result.data; digits = 4))
end
println("CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):")
display(round.(result.model.x; digits = 4))
```

Output:

```text
replace_value = NaN: replaced cells = (1, 2) (2, 1)
result.x:
3×3 Matrix{Float64}:
   0.8933  NaN       1.0567
 NaN         2.2267  1.7233
   1.0567    1.7233  1.22
result.data:
3×3 Matrix{Float64}:
 0.8933  NaN       1.0567
 2.0       2.2267  1.7233
 1.0567    1.7233  1.22
replace_value = nothing: replaced cells = none
result.x:
3×3 Matrix{Float64}:
 0.8933  1.05    1.0567
 1.05    2.2267  1.7233
 1.0567  1.7233  1.22
result.data:
3×3 Matrix{Float64}:
 0.8933  1.05    1.0567
 2.0     2.2267  1.7233
 1.0567  1.7233  1.22
CLSP estimate before the symmetrization (x_12 ≤ 0.1 holds):
3×3 Matrix{Float64}:
 0.8933  0.1     2.0067
 2.0     2.2267  0.7733
 0.1067  2.6733  1.22
```

The bound x_12 ≤ 0.1 holds in the CLSP estimate (`result.model.x`), but not after the symmetrization, since the mirror cell x_21 is not bounded: the average 1.05 violates the bound. With the default `replace_value = NaN`, both cells are replaced in `result.x` and marked in `result.replaced`. In `result.data`, only the missing cell x_12 carries the replacement, while the known cell x_21 keeps its value 2 from `ival`; with `replace_value = nothing`, the symmetric estimate is kept, and `result.data` is not symmetric, since the known cell keeps its prior value. Symmetric bounds (equal bounds for x_12 and x_21) avoid the conflict.

### 6. Reduced (Block-Wise) Models

```julia
using TMPinvi, LinearAlgebra, Random, Printf

# AP (TM) 12×12 trade matrix with a zero diagonal and 30% of known cells (ival),
# estimated as reduced models of (7, 7), i.e. 2×2 blocks of 6×6 cells

rng      = Xoshiro(123456789)

# sample (dataset)
m, p     = 12, 12                                            # matrix dimensions (m × p)
X_true   = abs.(randn(rng, m, p)) .* (1 .- I(m))             # zero diagonal
ival     = ifelse.(rand(rng, m, p) .< 0.3, X_true, NaN)      # 30% known cells

# model
blocks   = Dict{Int, Any}()
result   = tmpinvi(
               ival = ival, ibounds = (0, nothing), update = true,
               postestimation = (model, i) ->                # called for each block i
                   (blocks[i] = (size(model.x), model.status["step1"], model.residual)),
               b_row = vec(sum(X_true; dims = 2)), b_col = vec(sum(X_true; dims = 1)),
               zero_diagonal = "exact",                      # x_kk = 0 via bounds
               reduced = (7, 7)                              # reduced models of (7, 7)
           )

# results
for i in sort(collect(keys(blocks)))                         # last sweep
    d, s, r = blocks[i]
    @printf("block %d: dim = (%d, %d), step1 = %s, residual = %.1e\n", i, d..., s, r)
end
known    = .!isnan.(ival)
println("full: ", result.full, "  sweeps: ", result.sweeps)
println("min(X_hat) = ", minimum(result.x), "  max |diag(X_hat)| = ", maximum(abs.(diag(result.x))))
@printf("max |known - ival|: %.2e\n", maximum(abs.(result.x[known] .- ival[known])))
@printf("max |row sums - b_row|: %.1e\n",
        maximum(abs.(sum(result.x; dims = 2) .- sum(X_true; dims = 2))))
s1       = summary(result, 1)
println("summary(result, 1): n_fixed = ", s1["n_fixed"], ", rank = ", s1["rank"])

full     = tmpinvi(ival = ival, ibounds = (0, nothing), zero_diagonal = "exact",
                   b_row = vec(sum(X_true; dims = 2)), b_col = vec(sum(X_true; dims = 1)))
@printf("full model: max |row sums - b_row| = %.1e\n",
        maximum(abs.(sum(full.x; dims = 2) .- sum(X_true; dims = 2))))
@printf("max |X_hat - X_full|: %.4f\n", maximum(abs.(result.x .- full.x)))
```

Output:

```text
block 1: dim = (6, 6), step1 = converged, residual = 2.5e-14
block 2: dim = (6, 6), step1 = converged, residual = 2.8e-14
block 3: dim = (6, 6), step1 = converged, residual = 2.8e-14
block 4: dim = (6, 6), step1 = converged, residual = 3.0e-14
full: false  sweeps: 3
min(X_hat) = 0.0  max |diag(X_hat)| = 0.0
max |known - ival|: 4.44e-15
max |row sums - b_row|: 1.4e-14
summary(result, 1): n_fixed = 6, rank = 20
full model: max |row sums - b_row| = 2.4e-14
max |X_hat - X_full|: 0.4162
```

With `reduced = (7, 7)`, the 12 × 12 table is estimated as 4 blocks of 6 × 6 cells by block-coordinate sweeps (TMPinv.jl 1.0.0): in each sweep, every block is fitted by CLSP with the other blocks fixed, and the sweeps stop when the largest change of a cell falls below the tolerance (here, after 3 sweeps, `result.sweeps`). The postestimation hook is called once, with each block model of the last sweep and its index. Every block fit converged, the bounds (x ≥ 0 and the exact zero diagonal) hold, and both the known cells of `ival` and the totals are reproduced up to the convergence tolerance of the sweeps; `summary(result, 1)` returns the summary of the first block. The estimate is a least-squares fit of the full problem, but not the minimum-norm one selected by the full model, so that it differs from the full-model estimate (here, by up to 0.42 per cell). Use the reduced model when the full model is too large (see [Limitations](#limitations)).

## User Reference

For comprehensive information on the estimator's capabilities, advanced configuration options, and implementation details, please refer to the [TMPinv.jl package](https://github.com/econcz/TMPinv.jl "Tabular Matrix Problems via Pseudoinverse Estimation") and the [CLSP.jl package](https://github.com/econcz/CLSP.jl "Convex Least Squares Programming"), on which TMPinvi is based, and to `?tmpinvi`.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance * the largest singular value`.

```julia
using TMPinvi
result = tmpinvi(; ival = nothing, ibounds = nothing, preestimation = nothing,
                 postestimation = nothing, update = false, kwargs...)
summary(result, i = nothing)
```

### TMPinvi Keywords

`ival` : *AbstractMatrix* or `nothing`, default = `nothing`<br>
Prior information on known cell values, an m × p matrix with `NaN` (or `missing`) for the missing cells. If supplied and not entirely missing, `ival` is flattened (row-major) and used to construct `b_val` and the corresponding identity-subset model matrix `M` internally. If all entries of `ival` are missing, no prior information is used and `b_val` and `M` are not passed to `tmpinv()`. When `ival` is provided, it overrides any `b_val` or `M` keywords. The known values are least-squares rows, like the totals (see [Prior Cell Information](#prior-cell-information-ival)). `ival` must be a numeric 2-D array, must not contain `Inf` and, if `b_row` and `b_col` are given, must have the dimensions (`length(b_row)`·`i`, `length(b_col)`·`j`).

`ibounds` : `nothing`, a pair `(low, high)`, a vector of pairs, an *(m·p) × 2* matrix, or a *function*, default = `nothing`<br>
Dynamic cell-value bounds passed to `tmpinv(bounds = ...)`. A vector passed as `ibounds` may be filled in place by `preestimation()`. If a single pair such as `(low, high)` is provided, it is applied uniformly to all cells. Alternatively, a vector of m·p pairs (row-major) or a matrix with m·p rows and 2 columns may be supplied to specify cell-specific bounds; `nothing`, `NaN` and ±`Inf` denote an unbounded side, and low = high fixes a cell. If a function, it is called as `ibounds(ival)` after `preestimation()`, and its return value is used as the bounds. The bounds are enforced exactly by CLSP. When `ibounds` is not `nothing`, it overrides any `bounds` keyword. See [Dynamic Bounds](#dynamic-bounds-ibounds).

`preestimation` : *function* or `nothing`, default = `nothing`<br>
A function executed prior to model estimation. If supplied, it is called as `preestimation(ival)` and may perform arbitrary preparatory steps, such as constructing dynamic bounds or modifying `ival` in place. Its return value is ignored.

`postestimation` : *function* or `nothing`, default = `nothing`<br>
A function executed after model estimation. For a full model, it is called as `postestimation(model)`. For reduced (block-wise) models, it is called as `postestimation(model[i], i)` for each block index `i` (1-based; the block fits of the last sweep). The model is the fitted `CLSPModel` (with `x`, `status`, `rho`, `residual`, `fixed`, …), before the symmetrization and the replacement of `tmpinv()`. The return value is ignored.

`update` : *Bool*, default = `false`<br>
If `true` and `ival` is supplied, missing entries in `ival` are replaced by the corresponding fitted values from `result.x`. The updated matrix is returned in `result.data`. If `false`, `data` contains the fitted solution matrix `result.x`. Cells set to `replace_value` in `result.x` are carried into `result.data` only where `ival` is missing.

### TMPinv Keywords

The following keywords are passed to `TMPinv.tmpinv`; see the TMPinv.jl documentation for the details.

`S` : *AbstractMatrix* with `length(b_row)` + `length(b_col)` rows, optional<br>
A diagonal sign slack (surplus) matrix with entries in *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted):<br>
-   *0* enforces equality (== `b_row` or `b_col`),<br>
-  *1* enforces a lower-than-or-equal (≤) condition,<br>
- *–1* enforces a greater-than-or-equal (≥) condition.

The first `length(b_row)` rows correspond to the row totals, and the remaining `length(b_col)` rows to the column totals. The conditions are imposed through slacks y ≥ 0 (`slack_sign`, `true` by default when `S` is supplied): a total with S_kk = ±1 is free on its feasible side and remains a least-squares row on its infeasible side. Please note that, in the reduced model, `S` is ignored (with a warning).

`M` : *AbstractMatrix* (overridden by `ival`) of size *k × (m·p)*, optional<br>
A model matrix with entries in *{0, 1}*. Each row defines a linear restriction on the solution matrix stored row by row (row-major; cell (r, c) is column (r − 1)·p + c). The corresponding right-hand side values must be provided in `b_val`. This block is used to encode known cell values (least-squares rows, like the totals). Please note that, in the reduced model, `M` must consist of rows of an identity matrix (known cells; a cell may repeat).

`b_row` : *AbstractVector*<br>
Right-hand side vector of row totals (of row groups if `i` > 1). Please note that both `b_row` and `b_col` must be provided, with at least 2 finite entries each.

`b_col` : *AbstractVector*<br>
Right-hand side vector of column totals (of column groups if `j` > 1). A vector (also a matrix of one row or column) is accepted.

`b_val` : *AbstractVector* of length *k*<br>
Right-hand side vector of known cell values (finite).

`i` : *Integer*, default = *1*<br>
Number of rows in a row group: each entry of `b_row` is the sum of `i` consecutive rows, and the table has m = `length(b_row)` · `i` rows. Not supported in the reduced model.

`j` : *Integer*, default = *1*<br>
Number of columns in a column group: each entry of `b_col` is the sum of `j` consecutive columns, and the table has p = `length(b_col)` · `j` columns. Not supported in the reduced model.

`zero_diagonal` : *Bool* or `"exact"`, default = `false`<br>
If `true`, adds the soft model rows x_kk = 0 for the diagonal cells (least-squares rows, traded off against the totals in an inconsistent system). If `"exact"`, sets the bounds of the diagonal cells to (0, 0), which makes them exactly zero; their bounds in `bounds` must admit 0.

`reduced` : a pair of *Integer*s, optional<br>
Dimensions of the reduced problem. If specified, the problem is estimated by block-coordinate sweeps over contiguous submatrices of the original table. For example, `reduced = (6, 6)` implies *5×5* data blocks (edge blocks may be smaller). Each dimension must be at least 3. See [Reduced Models](https://github.com/econcz/TMPinv.jl#reduced-block-wise-models).

`sweep_limit` : *Integer*, default = *100*<br>
Maximum number of block sweeps in the reduced model (ignored in the full model). The sweeps stop when the largest change of a cell between two sweeps is below `tolerance` · max |x| (`tolerance` for a zero table); if this is not reached within `sweep_limit` sweeps, a warning is issued and the last table is returned. The number of sweeps performed is `result.sweeps`.

`symmetric` : *Bool*, default = `false`<br>
If `true`, enforces symmetry of the estimated solution matrix as x = 0.5 · (x + permutedims(x)), which requires m = p. Applies to `result.x` only (after the sweeps in the reduced model). For symmetry of `result.model`, add explicit symmetry constraints to `M` in a full-model solve instead.

`bounds` (overridden by `ibounds`) : `nothing`, a pair `(low, high)`, a vector of pairs or an *(m·p) × 2* matrix, default = `nothing`<br>
Bounds on cell values. If a single pair `(low, high)` is given, it is applied to all m·p cells. Example: `(0, nothing)`. A vector of one pair or of m·p pairs (row-major) is also accepted, as is a matrix with m·p rows and 2 columns. `nothing`, `NaN` and ±`Inf` denote an unbounded side, low = high fixes a cell, and low ≤ high is required. The bounds are enforced exactly by CLSP (see [Bounds](https://github.com/econcz/TMPinv.jl#bounds)); in the reduced model, they are mapped to the blocks.

`replace_value` : *Real*, `NaN` or `nothing`, default = `NaN`<br>
Replacement value for the cells of a full or block model whose bounded first step did not converge (`model.status["step1"]` starting with *"not converged"*), and for the cells that violate their bounds by more than `tolerance` after the symmetrization, together with their mirror cells (so that the table stays symmetric). If `nothing`, no cell is replaced. The replaced cells are marked in `result.replaced`. See [`replace_value`](https://github.com/econcz/TMPinv.jl#replace_value).

`tolerance` : *Real*, default = `sqrt(eps(Float64))`<br>
Tolerance passed to CLSP (the bound and KKT tolerances of the bounded first step, the convergence of the refinement for `r` > 1, the bound tolerance of the second-step verification sqrt(`tolerance`)·s_u, s_u = ‖zhat‖_∞ (else ‖zhat0‖_∞)), the tolerance of the bound check of `replace_value`, and the convergence tolerance of the sweeps of the reduced model.

`iteration_limit` : *Integer*, default = *50*<br>
Maximum number of passes of the bounded first step (after which the Clarabel fallback is used) and of iterations of the refinement loop (`r` > 1) in CLSP.

`slack_sign` : *Bool* or `nothing`, default = `nothing`<br>
If `true`, the slacks of `S` must be ≥ 0. If `nothing`, `true` if `S` is supplied, `false` otherwise. Ignored in the reduced model.

`cond_tolerance` : *Real* or `nothing`, default = `nothing`<br>
Singular-value cutoff for the custom condition number function. If `nothing`, the implementation uses an internal relative cutoff of `1e-14`.

### CLSP Keywords

The following keywords are passed to `CLSP.clsp` (of every block fit in the reduced model); see the CLSP.jl documentation for the details.

`r` : *Integer*, default = *1*<br>
Number of refinement iterations for the pseudoinverse-based estimator (used only with model rows `M`). For `r` > 1, the misfit of the model rows is moved into residual slacks, which changes the estimator. In the reduced model with more than one block, only `r` = 1 is supported (an input error otherwise).

`final` : *Bool* or `nothing`, default = `nothing` (`true`)<br>
If `true`, Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1 estimate.

`alpha` : *Real* or `nothing`, default = `nothing`<br>
Regularization parameter (weight) of Step 2, a single value in [0, 1]:<br>
- `α = 0`: Lasso (L1 norm), solved with Clarabel<br>
- `α = 1`: Tikhonov Regularization/Ridge (L2 norm), solved with OSQP (retried with Clarabel if needed)<br>
- `0 < α < 1`: Elastic Net, solved with Clarabel; its effect depends on the units of the table (e.g. thousands instead of units; see the limitations of CLSP.jl)<br>
If `nothing`, α = 1. A vector or tuple of candidates, `NaN`, `Inf` and values outside [0, 1] throw a `CLSPError` (the selection of α by NRMSE was removed in pyclsp 5.0.0; use `CLSP.cv_alpha(result.model)`).

`scale` : *Bool* or `nothing` (in `kwargs...`), default = `nothing` (`false`)<br>
If `true`, the columns of `A` are equilibrated in both steps (useful for totals of very different magnitudes); the minimum-norm selection is then made in the scaled variables.

`Z`, `rcond`, `solver`, `solver_options...` : optional (in `kwargs...`)<br>
Further keywords of `CLSP.clsp`: the projector `Z` (diagonal (0/1) with bounds; of use in the full model only), the cutoff `rcond` (`false`: sqrt(max(size(`A`))·eps), robust to the structural rank deficiency of AP (TM) problems; `true`: `tolerance`; or a number), the solver of Step 2 (*"OSQP"* or *"CLARABEL"*) and its attributes (e.g. `eps_abs`).

### Returns

A `TMPinviResult` with the fields:

`full` : *Bool*<br>
`true` if this result comes from the full (non-reduced) model.

`model` : *CLSPModel* or *Vector{CLSPModel}*<br>
A single `CLSPModel` in the full model, or a vector of `CLSPModel`s for each reduced block in the reduced model (row-block by row-block; the fits of the last sweep). Each model holds the CLSP results, e.g. `status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the condition numbers and the goodness-of-fit statistics, and can be passed to `CLSP.corr`, `CLSP.ttest` and `CLSP.cv_alpha`.

`x` : *Matrix{Float64}*<br>
Final estimated solution matrix of size *m × p* (symmetrized if `symmetric = true`, with `replace_value` in the replaced cells).

`data` : *Matrix{Float64}*<br>
Processed output matrix of size *m × p*. If `update = true` and `ival` is supplied, `data` contains `ival` with missing entries replaced by fitted values from `x`. Otherwise, `data` contains the fitted solution matrix `x`.

`replaced` : *Matrix{Bool}*<br>
Matrix of size *m × p* of the cells of `x` set to `replace_value` in `tmpinv()` (all `false` if none).

`sweeps` : *Int* or `nothing`<br>
Number of block sweeps in the reduced model (`nothing` in the full model), copied from the result of `tmpinv()`.

A fit is usable as intended if `model.status["step1"]` is *"converged"* or *"bvls fallback"* and `model.status["final"]` does not start with *"fallback"*.

### Methods

`display(result)`<br>
Shows the type of the model (with the number of blocks and sweeps of a reduced model), `data` and the number of replaced cells.

`summary(result, i = nothing)`<br>
Returns the summary of the underlying CLSP fit (a `CLSP.CLSPSummary`), where `i` is the (1-based) index of a reduced-block model in `result.model`, required in the reduced model.

## Warnings and Troubleshooting

Invalid inputs of `tmpinvi()` throw a `TMPinviError` (fields `message` and `code`; the counterpart of *TMPinviInputError* in pytmpinvi and `tmpinviError` in rtmpinvi); invalid arguments of `tmpinv()` (e.g. `ibounds`, `zero_diagonal`, the totals) throw a `TMPinvError` of TMPinv.jl, and invalid arguments of CLSP (e.g. `alpha`) a `CLSPError` of CLSP.jl. All three are exceptions and can be caught with `try … catch`. A numerical step that does not reach its target issues a warning (an `@warn` log record), and the result is still returned; the outcome is recorded in `model.status` (Example 4).

| Message | Cause and remedy |
|---|---|
| *TMPinviError*: ival must be a 2D numeric array. / ival must be a 2D array. / ival must not contain inf. | `ival` must be a numeric m × p matrix with `NaN` (or `missing`) for the missing cells. |
| *TMPinviError*: i must be a positive whole number. / j must be a positive whole number. | `i` or `j` is not a positive whole number (checked by `tmpinvi()` when `ival`, `b_row` and `b_col` are all given; otherwise TMPinv.jl throws the same message as a `TMPinvError`). |
| *TMPinviError*: Dimensions of ival and the table (b_row, b_col, i, j) do not match. / Dimensions of ival and result.x do not match. | `ival` must have the dimensions (`length(b_row)`·`i`, `length(b_col)`·`j`). |
| *TMPinviError*: preestimation must be callable. / postestimation must be callable. / update must be true or false. | A hook that is not a function, or an invalid `update`. |
| *TMPinviError*: preestimation must accept one argument (ival). / ibounds must accept one argument (ival). / postestimation must accept one argument (model). / postestimation must accept two arguments (model, i) in the reduced model. | A hook (or a function `ibounds`) without a method for the number of arguments it is called with, e.g. `preestimation = () -> nothing`; an error thrown inside a hook is passed on unchanged. |
| *TMPinviError*: Unknown keyword arguments of tmpinv(): …. | A keyword that is neither one of `tmpinvi()` nor of `tmpinv()` (or of `CLSP.clsp`). |
| *TMPinviError*: Reduced model: please supply the block index using i=#. / i must be in 1..n for reduced model. | `summary()` of a reduced model without or with an invalid block index. |
| *TMPinvError*: Both b_row and b_col must be provided. / Minimum length for b_row and b_col is 2. / b_row and b_col must not contain inf or NaN. | Missing, too short or non-finite totals. |
| *TMPinvError*: b_row must be real, not complex. / b_row must be a numeric vector. / S must be a numeric matrix. / M must be a numeric matrix. | Complex or non-numeric data (likewise `b_col`, `b_val`). |
| *TMPinvError*: b_row must be a vector (or a matrix of one row or column), got shape (…). (likewise `b_col`) | Totals of more than one dimension. |
| *TMPinvError*: i and j are too large: the table would have more than 2147483647 cells. | The m·p columns of the model are too many; a smaller table can still exceed the memory (see [Limitations](#limitations)). |
| *TMPinvError*: Bounds length … does not match number of variables …. / bounds must be nothing, a (low, high) pair, or a sequence of (low, high) pairs. / bounds must satisfy low ≤ high. | Malformed `bounds`: the number of pairs must be 1 or m·p, each pair must have 2 numeric (or `nothing`) sides. |
| *TMPinvError*: zero_diagonal must be true, false or "exact". / zero_diagonal = "exact" requires bounds that admit 0 on the diagonal. | Invalid `zero_diagonal`, or bounds of a diagonal cell that exclude 0. |
| *TMPinvError*: S must have … rows. / S must be a zero-padded subset of ±I. | `S` must have one row per total (`length(b_row)` + `length(b_col)`) and entries in {0, ±1}, at most one nonzero per row and column. |
| *TMPinvError*: Both M and b_val must be defined. / M must have exactly … columns. / b_val must not contain inf or NaN. / M and b_val must have the same number of rows: … vs …. | Inconsistent known values. |
| *TMPinvError*: reduced must be a pair of whole numbers (rows, columns), each ≥ 3. / Each reduced block must be at least (3, 3), i.e. 2×2 data blocks. / Grouped totals (i, j > 1) are not supported in the reduced model. / r > 1 (the residual-sign refinement) is not supported in the reduced model with more than one block; …. / M must consist of rows of the identity matrix in the reduced model. / sweep_limit must be a positive whole number. | Unsupported reduced-model inputs. `sweep_limit` is checked in the reduced model only (it is ignored in the full model). |
| *TMPinvError*: symmetric = true requires a square matrix (m == p). / symmetric must be true or false. | `symmetric = true` for a non-square table, or a non-Boolean flag. |
| *TMPinvError*: replace_value must be nothing, NaN or a number. | An invalid `replace_value`. |
| *CLSPError*: alpha must be a single value in [0, 1] …. | A vector or tuple of α, or an invalid α. |
| *CLSPError*: solver must be nothing or the name of a solver (a string). / tolerance must be a finite positive number. | An invalid `solver` or `tolerance`, also in the reduced model. |
| Warning: User-provided S is ignored in the reduced model. | `S` together with `reduced`. |
| Warning: Reduced model: the block sweeps did not converge in … sweeps (…); increase sweep_limit. | The last table is returned; it may not reproduce the totals. Increase `sweep_limit` or use larger blocks. |
| Warning: Bounded least-squares active set did not converge (…); using Clarabel BVLS | The result is a verified bounded least-squares solution (`status["step1"]` = *"bvls fallback"*); usually nothing to do. |
| Warning: Bounded least-squares active set did not converge (…); the last feasible estimate is kept | Not a verified least-squares solution: the cells of this (block) model are set to `replace_value`. Try `scale = true`, a larger `iteration_limit` or a larger `rcond`. |
| Warning: Step 2 failed (…); falling back to zhat | The Step 1 estimate (a bounded least-squares solution) is returned; try `scale = true` or the other solver (`solver = "CLARABEL"`). |

## Limitations

TMPinvi inherits the limitations of TMPinv.jl and CLSP.jl:

- **Soft totals and known values.** The totals, the known values and the rows of `zero_diagonal = true` are least-squares rows: in an inconsistent system, they are traded off against each other and are not met exactly (Examples 1, 3 and 4). Exact restrictions are available only as `bounds` (non-negativity, upper limits, fixed cells, `zero_diagonal = "exact"`); `S` with signed slacks makes a total an inequality only on its feasible side.
- **Reduced model.** If every block keeps the nonzero singular directions needed for its least-squares update (as with the default cutoff), the sweeps of a reduced model converge toward a least-squares fit of the full problem, but not necessarily the minimum-norm (Step 2) solution of the full model, so that the estimate differs from the full-model estimate when the least-squares solution is not unique (Example 6). The convergence is linear and can be slow (several dozen sweeps of one CLSP fit per block); a sweep limit reached issues a warning. `M` (i.e. the known cells of `ival`) must select cells, `r` > 1 (with more than one block), `S` and grouped totals are not supported, and `result.model` holds the block fits of the last sweep only. A cutoff `rcond` is applied to the singular values of each block, not of the full design, so that the sweeps then fit another objective than the full model with the same cutoff: a 4 × 4 table with unit totals, a known unit diagonal and x ≥ 0 gave 0.6213 on the diagonal with `rcond = 0.4` and `reduced = (3, 3)`, and a larger residual on the truncated full design than the full model. The result depends on the partition: `reduced = (3, 5)` recovered the identity and `reduced = (4, 4)` gave 0.4130 on three diagonal cells; with the default cutoff, the identity is recovered.
- **Symmetrization after the fit.** `symmetric = true` averages the estimate with its transpose after the fit: asymmetric bounds can then be violated (the cells are set to `replace_value`, Example 5), and known cells are preserved only if their mirror cells are known with the same values.
- **Step 2 needs active bounds.** Without bounds (and signed slacks), Step 2 returns the Step 1 estimate for every α.
- **Heuristic diagnostics.** The t-tests, the sensitivity bands and the correlogram of CLSP.jl are heuristic diagnostics without statistical coverage (see the CLSP.jl documentation).
- **Hooks are not sandboxed.** `preestimation()`, a function `ibounds` and `postestimation()` run arbitrary user code, e.g. changes of captured variables or of `ival` in place.
- **Dense matrices.** All matrices are dense, and the number of unknowns is m·p: the canonical matrix of a full model has (m + p + k) × m·p entries, and CLSP.jl computes its SVD and stores a (m·p) × (m·p) projector `Z`. A 40 × 40 table has 1600 unknowns in the full model (Example 5 of the TMPinv.jl README); much larger tables require the reduced model or another method (in rtmpinv's stress test, the full model exceeded 1 GB of memory from a 64 × 64 table on, while the reduced model completed 128 × 128 in about 200 MB).

## Julia-Specific Differences

TMPinvi.jl 1.0.0 is a port of rtmpinvi 3.0.0 and, like rtmpinvi, follows pytmpinvi 5.0.0 in its algorithm, defaults, results, statuses and errors. The differences are those of [TMPinv.jl](https://github.com/econcz/TMPinv.jl#julia-specific-differences) and [CLSP.jl](https://github.com/econcz/CLSP.jl#julia-specific-differences) and the following:

- **Hooks.** The hooks work as in pytmpinvi: Julia arrays are mutable, so `preestimation` may change `ival` and fill an `ibounds` vector in place, and its return value is ignored (rtmpinvi replaces `ival` by a returned matrix, since R objects are not modified in place).
- **Indexing.** The block index passed to `postestimation` and of `summary(result, i)` is 1-based (as in rtmpinvi).
- **Inputs.** Missing cells of `ival` are `NaN`, `missing` or `nothing`.
- **Errors.** Errors are thrown as `TMPinviError` (pytmpinvi: `TMPinviInputError`, rtmpinvi: `tmpinviError`), `TMPinvError` or `CLSPError`, with the messages of pytmpinvi.

`test/runtests.jl` (19 tests, `Pkg.test("TMPinvi")`) checks prior information, `update`, static, programmatic and function-valued bounds, the hooks, the errors and a table whose free set has a genuine small singular value. On 40 random tables (full and reduced models, 50% missing prior cells, α ∈ {0, 1}), TMPinvi.jl and pytmpinvi 5.0.0 gave the same sweeps and x and `data` within 7.3·10⁻¹².

```julia
using Pkg; Pkg.test("TMPinvi")
```

## What's New in 1.0.0

Version 1.0.0 is the first release: a Julia port of rtmpinvi 3.0.0 (the methodology of pytmpinvi 5.0.0) on TMPinv.jl 1.0.0 and CLSP.jl 1.0.0; the full list is in [CHANGELOG.md](CHANGELOG.md).

- `tmpinvi()`: a wrapper of `TMPinv.tmpinv` with prior cell values (`ival`), dynamic bounds (`ibounds`: static, filled in place by `preestimation`, or a function), pre- and post-estimation hooks and the update of the prior table with the estimates (`update`, `data`).
- `TMPinviResult` and `summary(result, i)`; `TMPinviError` with the messages of pytmpinvi.
- Test suite `test/runtests.jl` (19 tests), run by `Pkg.test`.

## Citing

If you use TMPinvi in your work, please cite the method:

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

and the version of the package you used (`pkgversion(TMPinvi)`):

TMPinvi.jl, version 1.0.0: Interactive Tabular Matrix Problems via Pseudoinverse Estimation [Julia package]. [https://github.com/econcz/TMPinvi.jl](https://github.com/econcz/TMPinvi.jl)

```bibtex
@article{bolotov2025clsp,
  author  = {Bolotov, I.},
  title   = {{CLSP}: Linear Algebra Foundations of a Modular Two-Step Convex
             Optimization-Based Estimator for Ill-Posed Problems},
  journal = {Mathematics},
  year    = {2025},
  volume  = {13},
  number  = {21},
  pages   = {3476},
  doi     = {10.3390/math13213476}
}

@manual{tmpinvijl,
  title   = {{TMPinvi.jl}: Interactive Tabular Matrix Problems via Pseudoinverse
             Estimation},
  note    = {Julia package version 1.0.0},
  url     = {https://github.com/econcz/TMPinvi.jl}
}
```

## Acknowledgements

The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

## Bibliography
Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*, *13*(21), 3476. [https://doi.org/10.3390/math13213476](https://doi.org/10.3390/math13213476)

## License
MIT License — see the [LICENSE](LICENSE) file.
