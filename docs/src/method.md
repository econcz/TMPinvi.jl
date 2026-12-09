# [How TMPinvi Works](@id how-tmpinvi-works)

## [The Estimator](@id the-estimator)

TMPinv treats the table as an allocation problem, AP (TM), of [CLSP](https://econcz.github.io/CLSPModels.jl/stable/method/#how-clsp-works) and solves it in two steps:

1. **Step 1** finds the best least-squares fit of the totals and the known cells: the minimum-norm pseudoinverse solution or, with bounds on the cells, a bounded least-squares solution (bounded-variable least squares, BVLS).
2. **Step 2** (`final = true`, the default) keeps this fit and selects, among all tables that attain it, the one closest to the unbounded pseudoinverse estimate (`model.zhat0`) in a Lasso, Ridge or Elastic Net sense (α), subject to the bounds; it is solved by OSQP or Clarabel through JuMP and verified ([Step 2](https://econcz.github.io/CLSPModels.jl/stable/method/#step-2-convex-correction), [Solvers and Verification](https://econcz.github.io/CLSPModels.jl/stable/method/#solvers-and-verification)).

The properties that matter most in practice:

- **Soft rows, exact bounds.** The totals and the known cells are *least-squares rows*, met exactly only if they are consistent with each other and with the bounds ([Limitations](@ref limitations)). Bounds on the cells (non-negativity, upper limits, fixed cells) are enforced exactly in both steps.
- **ρ and `residual`.** ρ (`model.rho`) is the smallest residual attainable under the bounds on the *retained* system, i.e. after the singular-value cutoff `rcond`; ρ = 0 means feasibility within this numerical rank, not that the rows hold exactly. `model.residual` is the residual of the returned table on the original rows; it equals ρ up to solver accuracy unless singular values were discarded (a fallback to the Step 1 estimate has the same fit on the retained system).
- **α.** All values of α attain the same ρ and only select among the equally well-fitting tables; the default α = 1 (Ridge) gives the minimum-norm one (for `Z` = I). Without active bounds (or signed slacks), Step 2 returns the Step 1 estimate for every α.
- **Working set.** `model.fixed` reports the final working set of Step 1, i.e. the cells that the active-set method fixed at a bound; it is not the set of cells at a bound (Example 2).
- **Reduced models.** With `reduced`, the table is estimated by block-coordinate sweeps, one block at a time with the others fixed, until the change of every cell is within the tolerance of its own scale (TMPinv.jl's [Reduced Models](https://github.com/econcz/TMPinv.jl#reduced-block-wise-models)); the totals and known values are then checked (`result.check`, `result.converged`).

The canonical form, Step 2, the zero diagonal, symmetry and the reduced models are documented in [TMPinv.jl](https://github.com/econcz/TMPinv.jl) and [CLSPModels.jl](https://github.com/econcz/CLSPModels.jl).

## [What TMPinvi Adds](@id what-tmpinvi-adds)

`tmpinvi()` estimates the same model as `TMPinv.tmpinv()` (an allocation problem, AP (TM), of CLSP with row and column totals, optional known values, bounds, a zero diagonal, symmetry or reduced blocks) and adds four options for interactive and repeated use, e.g. in loops over years, regions or iterations of a data-completion workflow:

- **Prior cell information** (`ival`): an m × p matrix of known cell values with `NaN` (or `missing`) for the missing cells, instead of a model matrix `M` and a vector `b_val` ([details](@ref prior-cell-information-ival)).
- **Dynamic bounds** (`ibounds`): cell-value bounds that can be computed from the data, created or filled in place by `preestimation()` or supplied as a function `ibounds(ival)` ([details](@ref dynamic-bounds-ibounds)).
- **Hooks** (`preestimation`, `postestimation`): functions called before and after the estimation, e.g. to prepare the inputs or to record the diagnostics of every fit ([details](@ref pre-and-post-estimation-hooks)).
- **Updating** (`update`): the matrix `ival` with its missing cells filled by the estimate, returned as `result.data` ([details](@ref fitted-table-and-completed-data-update-replace_value-replaced)).

All other keywords (`b_row`, `b_col`, `S`, `i`, `j`, `zero_diagonal`, `reduced`, `sweep_limit`, `symmetric`, `replace_value`, `tolerance`, `iteration_limit`, `cond_tolerance`, `slack_sign`, `r`, `final`, `alpha`) are passed to `tmpinv()`, and the further keywords of CLSP (`Z`, `rcond`, `scale`, `solver`, solver attributes) are passed on by `tmpinv()` to `CLSPModels.clsp`. All arguments are keywords.

## [The Order of Operations](@id the-order-of-operations)

A call of `tmpinvi()` performs the following steps:

1. `ival` is converted to a `Matrix{Float64}` with `NaN` for the missing cells (`NaN`, `missing` or `nothing`) and checked (2-D, numeric, no `Inf` and, if `b_row` and `b_col` are given, the dimensions of the table (m, p) = (`length(b_row)`·`i`, `length(b_col)`·`j`)); if `ival` is supplied, the keywords `M` and `b_val` are discarded.
2. `preestimation(ival)` is called. It receives the matrix of step 1 (or `nothing`). Julia arrays are mutable, so that the hook may change this matrix in place (as in pytmpinvi; the caller's `ival` is not modified, since step 1 makes a copy); its return value is ignored.
3. The known cells of `ival` (row-major, i.e. in the order of `vec(permutedims(ival))`) become the model rows: `M` is the corresponding row subset of the identity matrix and `b_val` their values. If all cells are missing, no model rows are passed.
4. `ibounds` is used as the bounds: if it is not `nothing`, `bounds` is discarded; if it is a function, it is called as `ibounds(ival)` after `preestimation()`, and its return value is used as the bounds. An array passed as `ibounds` may have been filled in place by `preestimation()`.
5. `TMPinv.tmpinv(bounds = ibounds, M = M, b_val = b_val, ...)` is solved: `tmpinv()` normalizes the bounds, builds the CLSP problem(s), solves them with `CLSPModels.clsp(problem = "ap", ...)` and applies `symmetric` and `replace_value`.
6. `postestimation(model)` is called with the `CLSPModel` of the full model, or `postestimation(model[i], i)` for each block fit (i = 1, 2, …) of the last sweep of the reduced model.
7. `result.data` is built: `ival` with the missing cells filled from `result.x` (`update = true`), or `result.x`.

## [Prior Cell Information (`ival`)](@id prior-cell-information-ival)

The known cells of `ival` are model rows of CLSP, i.e. *least-squares rows* like the totals:

- **Consistent known cells** (with the totals and the bounds) are reproduced exactly up to rounding (Example 2), unless a cutoff `rcond` discards a direction needed to reproduce them (then ρ > 0, although a table meeting them exists).
- **Inconsistent known cells** are traded off against the totals (Example 3).
- **Exact values.** To impose a known value exactly, fix the cell through its bounds, low = high, e.g. with a function `ibounds` that returns `(v, v)` for the known cells (Example 3 (c)).
- **Reduced model.** The known cells are mapped to the blocks (`M` is a row subset of the identity matrix, as required by `tmpinv()`) and fitted together with the totals by the block sweeps.

## [Dynamic Bounds (`ibounds`)](@id dynamic-bounds-ibounds)

`ibounds` accepts every form of `tmpinv(bounds = ...)`: a single pair `(low, high)` for all cells, a vector of one pair or of m·p pairs (row-major; a pair may also be a vector such as `[0, nothing]`), or an (m·p) × 2 matrix.

- `nothing`, `NaN` and ±`Inf` denote an unbounded side, so that columns with missing bounds can be passed directly (`[lb ub]`, Example 1); low = high fixes a cell.
- The bounds are enforced exactly by CLSP in both steps, also in the reduced model; malformed bounds throw a `TMPinvError`.

"Dynamic" bounds can be supplied in three ways (Example 3):

- **static**: a pair, vector or matrix computed before the call, e.g. from a regression (Example 1);
- **programmatic**: a vector that `preestimation(ival)` fills in place (e.g. with `append!`), passed as `ibounds`: since the bounds are read only after `preestimation()`, its contents at that point are used;
- **callable**: a function `ibounds(ival)` that returns the bounds; it is called after `preestimation()` and receives the same `ival` (`nothing` if no `ival` is supplied). A return value of `nothing` leaves the cells unbounded.

## [Pre- and Post-Estimation Hooks](@id pre-and-post-estimation-hooks)

`preestimation(ival)` is called once before the estimation, and `postestimation(model)` after it with the fitted `CLSPModel` (`result.model`), or `postestimation(model[i], i)` for each block `i` of a reduced model (the block fits of the last sweep). The return values of both hooks are ignored (see [The Order of Operations](@ref the-order-of-operations)).

The `CLSPModel` holds the outcome of the fit (CLSPModels.jl 1.0.0), so that a postestimation hook can log or check every fit (Example 4):

- `model.status` (`"step1"`, `"final"`, `"solver"`, …), `model.rho` and `model.residual` (see [The Estimator](@ref the-estimator));
- `model.fixed`, the components in the final working set of Step 1, i.e. fixed at a bound;
- `model.zhat0`, `model.rank` and the goodness-of-fit statistics.

Results are collected outside the hook, e.g. in a `Dict` or a vector captured by the hook. `model.x` is the CLSP estimate before the symmetrization and the replacement of `tmpinv()`.

## [Fitted Table and Completed Data (`update`, `replace_value`, `replaced`)](@id fitted-table-and-completed-data-update-replace_value-replaced)

- **Fitted table.** `result.x` is the fitted table: every cell comes from the fit, including the cells that were observed in `ival`.
- **Completed data.** With `update = true` and `ival` supplied, `result.data` is `ival` with only its missing cells replaced by the corresponding cells of `result.x`, so that the known cells keep their values from `ival`, even where the fit differs from them (soft rows, Example 1) or is symmetrized (Example 5). Without `ival` or with `update = false`, `result.data` is `result.x`.
- **Identification.** A simulation in which `result.data` recovers the true table does not show that the totals, the known cells and the bounds identify the table: when several tables attain the same fit, the estimator selects one of them ([The Estimator](@ref the-estimator)). Example 2 shows why its table is identified.

`replace_value` (`NaN` by default; `nothing` keeps the estimate) applies only to

- the cells of a (full or block) model whose bounded Step 1 did not converge (`model.status["step1"]` starting with *"not converged"*) and
- the cells that violate their bounds after the symmetrization (`symmetric = true` with asymmetric bounds), together with their mirror cells, so that the table stays symmetric.

The replaced cells are reported in the `Matrix{Bool}` `result.replaced` (copied from the result of `tmpinv()`), and they are carried into `result.data` only where `ival` is missing (Example 5). A replaced cell in `result.data` therefore marks a missing cell that could not be estimated reliably.
