# [Examples](@id examples)

Each example below is self-contained; the output shown was produced by running it with TMPinvi.jl 1.0.0, TMPinv.jl 1.0.0 and CLSPModels.jl 1.0.0 (Julia 1.13.4, macOS arm64; the last digits of solver-dependent values may differ across platforms and solver versions). The random tables are drawn with `Random.Xoshiro` and differ from those of the rtmpinvi examples (R's random number generator) and of the pytmpinvi examples (NumPy's), so that the numbers below differ from theirs; on the random tables of the rtmpinvi examples, TMPinvi.jl gives the results of rtmpinvi (see [Julia-Specific Differences](@ref julia-specific-differences)). The outputs were produced with Julia 1.13; Julia's random-number streams can also differ between Julia versions (e.g. 1.10), so the random data, and the outputs that depend on them, can differ there as well.

## [1. Quick Example: Completing a Panel of Trade Matrices](@id 1-quick-example-completing-a-panel-of-trade-matrices)

A panel of ten 5 × 5 export matrices with a zero diagonal, about half of whose cells are observed, is completed year by year from the exports (`EX`, row totals), the imports (`IM`, column totals), the observed cells and regression-based upper bounds, in two passes.

```julia
using TMPinvi, LinearAlgebra, Random, Printf, SpecialFunctions

# Reproducibility
rng     = Xoshiro(123456789)

iso2    = ["CN", "DE", "JP", "NL", "US"]
n_years = 10
year    = collect(2016:2016 + n_years - 1)
m       = length(iso2)

# Panel: one row per year and exporter, columns EX_CN ... EX_US, EX and IM
panel_year = repeat(year; inner = m)
panel_iso2 = repeat(iso2; outer = n_years)
EXc     = fill(NaN, n_years * m, m)                       # EX_CN ... EX_US
EX      = fill(NaN, n_years * m)
IM      = fill(NaN, n_years * m)

X_true  = Dict{Int, Matrix{Float64}}()

# True transaction matrices (zero diagonal) and incomplete observations
for (t, y) in enumerate(year)
    scale = 1000.0 * 1.05^(t - 1)

    X = scale .* rand(rng, m, m)
    X[diagind(X)] .= 0.0

    X_true[y] = copy(X)

    rows     = panel_year .== y
    EX[rows] = vec(sum(X; dims = 2))
    IM[rows] = vec(sum(X; dims = 1))

    X_obs = copy(X)
    X_obs[rand(rng, m, m) .> 0.5] .= NaN

    EXc[rows, :] = X_obs
end

# Upper bounds: fitted mean + 1.95996 standard errors of a linear model by
# country and year (EX_c ~ year * iso2, least squares on the observed cells)
cv      = sqrt(2) * erfinv(0.95)                # 97.5% quantile of N(0, 1)
dummy   = Float64.(panel_iso2 .== permutedims(iso2[2:end]))  # CN: base
D       = [ones(n_years * m) panel_year dummy panel_year .* dummy]
LB      = zeros(n_years * m, m)
UB      = fill(NaN, n_years * m, m)
for c in 1:m
    obs  = .!isnan.(EXc[:, c])
    Do   = D[obs, :]
    G    = pinv(Do' * Do)
    beta = G * Do' * EXc[obs, c]
    s2   = sum(abs2, EXc[obs, c] - Do * beta) / (count(obs) - rank(Do))
    se   = sqrt.(s2 .* vec(sum((D * G) .* D; dims = 2)))
    ub   = D * beta .+ cv .* se
    ub[ub .< 0] .= NaN                          # NaN: no upper bound
    UB[:, c] = ub
end

# Two passes of completion: pass 1 fills the missing cells, pass 2 refits the
# completed tables
EX_out  = copy(EXc)
fits    = Dict{Tuple{Int, Int}, Tuple{String, Float64}}()
x_fit   = Dict{Tuple{Int, Int}, Matrix{Float64}}()

for step in 1:2
    for y in year
        idx = panel_year .== y

        lb  = vec(permutedims(LB[idx, :]))      # row-major
        ub  = vec(permutedims(UB[idx, :]))

        fit = tmpinvi(
            ival           = EX_out[idx, :],
            ibounds        = [lb ub],           # (m * m) × 2, NaN = unbounded
            b_row          = EX[idx],
            b_col          = IM[idx],
            zero_diagonal  = "exact",           # x_kk = 0 via bounds
            alpha          = 1.0,
            update         = true,
            postestimation = model -> (fits[(step, y)] =
                                           (model.status["step1"], model.rho))
        )

        x_fit[(step, y)] = fit.x                # fitted table
        EX_out[idx, :]   = fit.data             # completed data
    end
end

# results: fitted x (pass 2) and completed data vs. the true tables
tab(A, y) = A[panel_year .== y, :]
Xt      = [X_true[y] for y in year]
Xf      = [x_fit[(2, y)] for y in year]
Xd      = [tab(EX_out, y) for y in year]
miss    = [isnan.(tab(EXc, y)) for y in year]   # initially missing
off     = [k .& .!I(m) for k in miss]           # ... off-diagonal
cells   = [trues(m, m) for _ in year]           # all cells

sums(X, d) = maximum(maximum(abs.(sum(A; dims = d) .- sum(B; dims = d)))
                     for (A, B) in zip(X, Xt))
function r2(X, mask)
    e = reduce(vcat, [A[k] for (A, k) in zip(X, mask)])
    v = reduce(vcat, [A[k] for (A, k) in zip(Xt, mask)])
    1 - sum(abs2, v - e) / sum(abs2, v .- sum(v) / length(v))
end

println("missing cells left in the completed data: ",
        sum(count(isnan, A) for A in Xd))
for (name, X) in (("fitted x", Xf), ("completed data", Xd))
    @printf("%s: max |row sums - EX| = %.2e, max |col sums - IM| = %.2e\n",
            name, sums(X, 2), sums(X, 1))
end
println("fitted x: min = ", minimum(minimum.(Xf)), "  max |diagonal| = ",
        maximum(maximum(abs.(diag(A))) for A in Xf))
println("step 1 status: ", unique(first.(values(fits))))
println("rho, pass 1: ",
        join([@sprintf("%.1f", fits[(1, y)][2]) for y in year], " "))
@printf("max |x pass 2 - x pass 1| over all cells: %.1e\n",
        maximum(maximum(abs.(x_fit[(2, y)] - x_fit[(1, y)])) for y in year))
@printf("R2, all %d cells, completed data vs. true: %.4f\n",
        sum(sum.(cells)), r2(Xd, cells))
@printf("R2, all %d cells, fitted x vs. true: %.4f\n",
        sum(sum.(cells)), r2(Xf, cells))
@printf("R2, %d initially missing cells, completed data (= fitted x) vs. \
         true: %.4f\n", sum(sum.(miss)), r2(Xd, miss))
@printf("R2, %d initially missing off-diagonal cells, completed data vs. \
         true: %.4f\n", sum(sum.(off)), r2(Xd, off))
```

Output:

```text
missing cells left in the completed data: 0
fitted x: max |row sums - EX| = 2.21e+02, max |col sums - IM| = 1.41e+02
completed data: max |row sums - EX| = 3.10e+02, max |col sums - IM| = 4.53e+02
fitted x: min = 0.0  max |diagonal| = 0.0
step 1 status: ["converged"]
rho, pass 1: 200.1 199.7 266.2 477.8 413.1 341.9 117.6 195.8 290.2 264.4
max |x pass 2 - x pass 1| over all cells: 4.3e-12
R2, all 250 cells, completed data vs. true: 0.8975
R2, all 250 cells, fitted x vs. true: 0.8825
R2, 118 initially missing cells, completed data (= fitted x) vs. true: 0.7768
R2, 96 initially missing off-diagonal cells, completed data vs. true: 0.6666
```

**Bounds.** The upper bounds are normal-approximation upper confidence limits of the fitted mean of a linear model by country and year, estimated by least squares on the observed cells (the fitted mean plus 1.95996 standard errors, `sqrt(2) * erfinv(0.95)`; t-based limits would be somewhat wider). They bound a mean, not individual flows, and serve as illustrative assumptions; negative limits become `NaN` (no upper bound), and the lower bounds are 0. They are passed as an (m·m) × 2 matrix with `NaN` sides.

**Fit.** Every missing cell is filled, and the fitted tables respect the bounds and the exact zero diagonal.

- In every year, the totals, the observed cells and the bounds cannot all be met (ρ > 0, recorded by the postestimation hook; the totals and the bounds alone conflict in 2019 and 2020 only): the bounds are kept, and the totals and the observed cells are fitted in least squares, so that the row and column sums deviate from `EX` and `IM`.
- The completed data deviate more, because they keep the observed values, 11 of which (in seven years) lie above their caps (by up to 381.06).
- In pass 2, every cell is known, and the refit reproduces the pass-1 tables cell by cell, up to rounding (the printed maximum difference); the equal values of ρ alone would not show this.

**Accuracy.** The first two R² values cover all 250 cells, observed ones included, so they do not measure the accuracy of the imputation; the completed data score higher because their observed cells are the true values. The imputation is measured over the 118 initially missing cells (0.7768), where the completed data equal the fitted x, and over the 96 initially missing off-diagonal cells (0.6666), which exclude the diagonal zeros fixed by the bounds.

## [2. Prior Cell Information and `update`](@id 2-prior-cell-information-and-update)

```julia
using TMPinvi, Random, Printf

# AP (TM) 4×5 table with known row and column sums, known cells (ival) and x ≥ 0

rng      = Xoshiro(9)

# sample (dataset)
m, p     = 4, 5                                       # dimensions (m × p)
X_true   = round.(10 .* rand(rng, m, p); digits = 1)  # non-negative X_true
X_true[rand(rng, m, p) .< 0.4] .= 0.0                 # empty cells
ival     = copy(X_true)                               # prior cell information
ival[rand(rng, m, p) .< 0.6] .= NaN                   # missing cells (NaN)

# model
result   = tmpinvi(
               ival    = ival,                     # known cells → M, b_val
               ibounds = (0, nothing),             # x ≥ 0, enforced exactly
               b_row   = vec(sum(X_true; dims = 2)),
               b_col   = vec(sum(X_true; dims = 1)),
               update  = true                      # fill the missing cells
           )
# without bounds
x_free   = tmpinvi(ival = ival, b_row = vec(sum(X_true; dims = 2)),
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
@printf("max |known - ival|     : %.2e\n",
        maximum(abs.(result.x[known] .- ival[known])))
@printf("max |row sums - b_row| : %.2e\n",
        maximum(abs.(sum(result.data; dims = 2) .- sum(X_true; dims = 2))))
@printf("max |col sums - b_col| : %.2e\n",
        maximum(abs.(sum(result.data; dims = 1) .- sum(X_true; dims = 1))))
@printf("status: %s / %s, rho = %.2e, replaced = %d\n",
        result.model.status["step1"], result.model.status["final"],
        result.model.rho, count(result.replaced))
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
max |X_hat - X_true|   : 3.15e-14
max |known - ival|     : 1.78e-14
max |row sums - b_row| : 2.13e-14
max |col sums - b_col| : 3.02e-14
status: converged / optimal, rho = 3.87e-14, replaced = 0
```

The 10 known cells of `ival` become 10 model rows (a row subset of the identity matrix). Without bounds, the minimum-norm estimate has negative cells (−0.6). With `ibounds = (0, nothing)`, the totals and the known cells, which are consistent, are reproduced up to rounding (ρ ≈ 0).

The 3 cells printed as "cells at 0 in Step 1" are the final working set of Step 1 (`model.fixed`), not the zero cells: 12 cells of the fitted table are 0.

**Identification.** Here, the totals, the known cells and x ≥ 0 identify the table. Row 4 and column 1 sum to 0, so that x ≥ 0 fixes their five missing cells at 0; each of the other missing cells then follows in turn from a row or column total in which it is the only missing cell (rows 2 and 3, columns 2, 4 and 5). Hence `result.data`, i.e. `ival` with the 10 missing cells filled, equals the true table up to rounding. In general, recovering the true table in a simulation does not show identification ([Fitted Table and Completed Data](@ref fitted-table-and-completed-data-update-replace_value-replaced)).

## [3. Static, Programmatic and Callable Bounds](@id 3-static-programmatic-and-callable-bounds)

```julia
using TMPinvi, Random, Printf

# AP (TM) 4×4 table with known totals and a noisy prior for the first row
# (ival): static, programmatic and callable bounds (ibounds)

rng      = Xoshiro(3)

# sample (dataset)
m, p     = 4, 4                                    # dimensions (m × p)
# positive X_true
X_true   = round.(1 .+ 8 .* rand(rng, m, p); digits = 1)
ival     = fill(NaN, m, p)
ival[1, :] = round.(X_true[1, :] .* (0.7 .+ 0.6 .* rand(rng, p));
                    digits = 1)                    # noisy prior
b_row    = vec(sum(X_true; dims = 2))              # row sums (length m)
b_col    = vec(sum(X_true; dims = 1))              # column sums (length p)
known    = .!isnan.(ival)
println("first row: true = ", X_true[1, :], ", prior = ", ival[1, :],
        ", b_row[1] = ", round(b_row[1]; digits = 1),
        ", sum(prior) = ", round(sum(ival[1, :]); digits = 1))

function report(label, result)
    @printf("%s: rho = %.4f, fixed = %d\n", label, result.model.rho,
            count(result.model.fixed))
    println("    first row: ", round.(result.x[1, :]; digits = 4),
            "  row sums - b_row: ",
            round.(vec(sum(result.x; dims = 2)) .- b_row; digits = 4))
end

# (a) static bounds: an (m * p) × 2 matrix, NaN = unbounded side
lohi     = [zeros(m * p) fill(NaN, m * p)]
res_a    = tmpinvi(ival = ival, ibounds = lohi, b_row = b_row, b_col = b_col)
report("(a) static, x ≥ 0              ", res_a)

# (b) programmatic bounds: a vector filled in place by preestimation(ival)
bounds   = Any[]
# prior ± 1%
build_bounds!(ival) = append!(bounds, [isnan(v) ? (0, nothing) : (0.99v, 1.01v)
                                       for v in vec(permutedims(ival))])
res_b    = tmpinvi(ival = ival, ibounds = bounds, preestimation = build_bounds!,
                   b_row = b_row, b_col = b_col)
report("(b) vector, prior ± 1%         ", res_b)

# (c) callable bounds: ibounds(ival) is called after preestimation()
res_c    = tmpinvi(ival = ival,
                   ibounds = v -> [isnan(x) ? (0, nothing) : (x, x)  # fixed
                                   for x in vec(permutedims(v))],
                   b_row = b_row, b_col = b_col)
report("(c) callable, prior cells fixed", res_c)
println("    prior cells reproduced exactly: ",
        all(res_c.x[known] .== ival[known]))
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

The prior values of the first row sum to 24.8, whereas the row total is 25.8, so that the known values and the totals are inconsistent.

- **(a)** With x ≥ 0 only (a matrix with `NaN` upper bounds), the prior cells are least-squares rows like the totals and are traded off against them (ρ = 0.4529).
- **(b)** The vector `bounds` is filled in place by `preestimation()` with a band of ±1% around the prior values and passed as `ibounds`, which is read after the hook. The four cells end at the upper ends of their bands (`fixed` = 4), and ρ = 0.8143.
- **(c)** The function `ibounds(ival)` fixes the prior cells through low = high: they are reproduced exactly, and the misfit is carried by the totals alone (ρ = 1.0690, the first row sum falls short of its total by 1.0).

## [4. Pre- and Post-Estimation Hooks](@id 4-pre-and-post-estimation-hooks)

```julia
using TMPinvi, Random, Printf

# Three 5×5 tables with incomplete prior information (ival), estimated in a
# loop: the hooks log the share of missing cells and the outcome of each CLSP
# fit

rng      = Xoshiro(42)
log      = Dict{Symbol, Any}[]

pre(ival)   = push!(log, Dict{Symbol, Any}(:missing => count(isnan, ival) /
                                                       length(ival)))

post(model) = merge!(log[end], Dict(:step1 => model.status["step1"],
                                    :final => model.status["final"],
                                    :solver => model.status["solver"],
                                    :rho => model.rho,
                                    :residual => model.residual,
                                    :fixed => count(model.fixed)))

local result
for t in 0:2
    X_true = 5 .* rand(rng, 5, 5) .* (rand(rng, 5, 5) .> 0.3)
    ival   = ifelse.(rand(rng, 5, 5) .< 0.4, X_true, NaN)
    # b_col is scaled by 1 + 0.02t: inconsistent totals for t > 0
    global result = tmpinvi(ival = ival, ibounds = (0, nothing),
                            preestimation = pre, postestimation = post,
                            update = true,
                            b_row = vec(sum(X_true; dims = 2)),
                            b_col = vec(sum(X_true; dims = 1)) .* (1 + 0.02t))
end

for (t, e) in enumerate(log)
    @printf("t = %d: missing = %.2f, step1 = %s, final = %s (%s), \
             rho = %.4f, residual = %.4f, fixed = %d\n",
            t - 1, e[:missing], e[:step1], e[:final], e[:solver], e[:rho],
            e[:residual], e[:fixed])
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
  nrmse_partial:             1.006e-15
  z_lower:        min= 0.000e+00  max=    4.0834  mean=    1.6226  sd=    1.5505
  z_upper:        min= 0.000e+00  max=    5.9438  mean=    2.3619  sd=    2.2569
  x_lower:        min= 0.000e+00  max=    4.0834  mean=    1.6226  sd=    1.5505
  x_upper:        min= 0.000e+00  max=    5.9438  mean=    2.3619  sd=    2.2569
  y_lower:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
  y_upper:        min=       NaN  max=       NaN  mean=       NaN  sd=       NaN
```

The preestimation hook records the share of missing cells of each table, and the postestimation hook the outcome of each CLSP fit: the status of both steps and the solver of Step 2 (OSQP here; *"none (anchor feasible)"* when the unbounded anchor already satisfies the bounds, so that no solver is needed), ρ, the residual and the size of the final working set of Step 1 (`fixed`).

The first table is consistent (ρ ≈ 0); the column totals of the second and third tables are scaled by 1.02 and 1.04, so that ρ > 0. `summary()` returns the configuration and the diagnostics of the last fit: the known cells are reproduced (`r2_partial` = 1, `nrmse_partial` ≈ 0), and the misfit is carried by the totals.

## [5. `replace_value`, `replaced` and `update`](@id 5-replace_value-replaced-and-update)

```julia
using TMPinvi

# AP (TM) 3×3 symmetric table with an asymmetric cell-specific bound and a
# known cell: replace_value, replaced and update

X_true   = [0.0 2.0 1.0;
            2.0 0.0 3.0;
            1.0 3.0 0.0]
ival     = fill(NaN, 3, 3)
ival[2, 1] = 2.0                                # a known cell (x_21)
lohi     = Any[(0, nothing) for _ in 1:9]       # x ≥ 0
lohi[2]  = (0, 0.1)                             # x_12 ≤ 0.1, but not x_21
local result
for replace_value in (NaN, nothing)
    global result = tmpinvi(ival = ival, ibounds = lohi, update = true,
                            symmetric = true, replace_value = replace_value,
                            b_row = vec(sum(X_true; dims = 2)),
                            b_col = vec(sum(X_true; dims = 1)))
    rc   = sort(Tuple.(findall(result.replaced)))  # replaced cells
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

The bound x\_12 ≤ 0.1 holds in the CLSP estimate (`result.model.x`), but not after the symmetrization, since the mirror cell x\_21 is not bounded: the average 1.05 violates the bound.

- With the default `replace_value = NaN`, both cells are replaced in `result.x` and marked in `result.replaced`. In `result.data`, only the missing cell x\_12 carries the replacement, while the known cell x\_21 keeps its value 2 from `ival`.
- With `replace_value = nothing`, the symmetric estimate is kept, and `result.data` is not symmetric, since the known cell keeps its prior value.

Symmetric bounds (equal bounds for x\_12 and x\_21) avoid the conflict.

## [6. Reduced (Block-Wise) Models](@id 6-reduced-block-wise-models)

```julia
using TMPinvi, LinearAlgebra, Random, Printf

# AP (TM) 12×12 trade matrix with a zero diagonal and 30% of known cells (ival),
# estimated as reduced models of (7, 7), i.e. 2×2 blocks of 6×6 cells

rng      = Xoshiro(123456789)

# sample (dataset)
m, p     = 12, 12                                        # dimensions (m × p)
X_true   = abs.(randn(rng, m, p)) .* (1 .- I(m))         # zero diagonal
ival     = ifelse.(rand(rng, m, p) .< 0.3, X_true, NaN)  # 30% known cells

# model
blocks   = Dict{Int, Any}()
result   = tmpinvi(
               ival = ival, ibounds = (0, nothing), update = true,
               postestimation = (model, i) ->      # called for each block i
                   (blocks[i] = (size(model.x), model.status["step1"],
                                 model.residual)),
               b_row = vec(sum(X_true; dims = 2)),
               b_col = vec(sum(X_true; dims = 1)),
               zero_diagonal = "exact",            # x_kk = 0 via bounds
               reduced = (7, 7)                    # reduced models of (7, 7)
           )

# results
for i in sort(collect(keys(blocks)))               # last sweep
    d, s, r = blocks[i]
    @printf("block %d: dim = (%d, %d), step1 = %s, residual = %.1e\n",
            i, d..., s, r)
end
known    = .!isnan.(ival)
println("full: ", result.full, "  sweeps: ", result.sweeps, "  converged: ",
        result.converged)
@printf("check: change = %.1e, residual = %.1e (units of the tolerance)\n",
        result.check.change, result.check.residual)
println("min(X_hat) = ", minimum(result.x), "  max |diag(X_hat)| = ",
        maximum(abs.(diag(result.x))))
@printf("max |known - ival|: %.2e\n",
        maximum(abs.(result.x[known] .- ival[known])))
@printf("max |row sums - b_row|: %.1e\n",
        maximum(abs.(sum(result.x; dims = 2) .- sum(X_true; dims = 2))))
s1       = summary(result, 1)
println("summary(result, 1): n_fixed = ", s1["n_fixed"], ", rank = ",
        s1["rank"])

full     = tmpinvi(ival = ival, ibounds = (0, nothing), zero_diagonal = "exact",
                   b_row = vec(sum(X_true; dims = 2)),
                   b_col = vec(sum(X_true; dims = 1)))
@printf("full model: max |row sums - b_row| = %.1e\n",
        maximum(abs.(sum(full.x; dims = 2) .- sum(X_true; dims = 2))))
@printf("max |X_hat - X_full|: %.4f\n", maximum(abs.(result.x .- full.x)))
```

Output:

```text
block 1: dim = (6, 6), step1 = converged, residual = 1.2e-14
block 2: dim = (6, 6), step1 = converged, residual = 1.2e-14
block 3: dim = (6, 6), step1 = converged, residual = 1.0e-14
block 4: dim = (6, 6), step1 = converged, residual = 1.6e-14
full: false  sweeps: 3  converged: true
check: change = 2.1e-08, residual = 5.2e-09 (units of the tolerance)
min(X_hat) = 0.0  max |diag(X_hat)| = 0.0
max |known - ival|: 2.44e-15
max |row sums - b_row|: 7.1e-15
summary(result, 1): n_fixed = 6, rank = 20
full model: max |row sums - b_row| = 1.2e-14
max |X_hat - X_full|: 0.4162
```

With `reduced = (7, 7)`, the 12 × 12 table is estimated as 4 blocks of 6 × 6 cells by block-coordinate sweeps (TMPinv.jl 1.0.0). In each sweep, every block is fitted by CLSP with the other blocks fixed, and the sweeps stop when the change of every cell is within `tolerance` of its own scale (here, after 3 sweeps, `result.sweeps`). `result.converged` and `result.check` report that they settled (`change` ≤ 1) and that the totals and the known cells are met (`residual` ≤ 1), both in units of their tolerances. The postestimation hook is called once per block of the last sweep, with the block model and its index.

Every block fit converged with a residual below 10⁻¹³, the bounds (x ≥ 0 and the exact zero diagonal) hold, and both the known cells of `ival` and the totals are reproduced up to rounding; `summary(result, 1)` returns the summary of the first block. The estimate is a least-squares fit of the full problem, but not the minimum-norm one selected by the full model, so that it differs from the full-model estimate (here, by up to 0.42 per cell). Use the reduced model when the full model is too large (see [Limitations](@ref limitations)).
