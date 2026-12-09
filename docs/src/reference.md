# [User Reference](@id user-reference)

For comprehensive information on the estimator's capabilities, advanced configuration options and implementation details, please refer to the [TMPinv.jl package](https://github.com/econcz/TMPinv.jl) and the [CLSPModels.jl package](https://github.com/econcz/CLSPModels.jl), on which TMPinvi is based, and to `?tmpinvi`.

To ensure cross-platform reproducibility, all CLSP implementations use a modified condition number function based on singular values, with a relative cutoff equal to `cond_tolerance * the largest singular value`.

```julia
using TMPinvi
result = tmpinvi(; ival = nothing, ibounds = nothing, preestimation = nothing,
                 postestimation = nothing, update = false, kwargs...)
summary(result, i = nothing)
```

All arguments of `tmpinvi()` are keywords; `kwargs...` are passed to `tmpinv()`.

## [TMPinvi Keywords](@id tmpinvi-keywords)

`ival` : *AbstractMatrix* or `nothing`, default = `nothing` \
Prior information on known cell values, an m × p matrix with `NaN`, `missing` or `nothing` for the missing cells. If supplied and not entirely missing, `ival` is flattened (row-major) and used to construct `b_val` and the corresponding identity-subset model matrix `M` internally. Missing entries are ignored. If all entries of `ival` are missing, no prior information is used and `b_val` and `M` are not passed to `tmpinv()`.

When `ival` is provided, it overrides the keywords `b_val` and `M`. The known values are least-squares rows, like the totals (see [Prior Cell Information](@ref prior-cell-information-ival)). `ival` must be a numeric 2-D array, must not contain `Inf` and, if `b_row` and `b_col` are given, must have the dimensions (`length(b_row)`·`i`, `length(b_col)`·`j`).

`ibounds` : `nothing`, a pair `(low, high)`, a vector of pairs, an *(m·p) × 2* matrix or a *function*, default = `nothing` \
Dynamic cell-value bounds passed to `tmpinv(bounds = ...)`. The object supplied to `ibounds` may be created or filled programmatically (for example within `preestimation()`; it is read after the hook). If a single pair such as `(low, high)` is provided, it is applied uniformly to all cells. Alternatively, a vector of m·p pairs (row-major) or a matrix with m·p rows and 2 columns may be supplied to specify cell-specific bounds; `nothing`, `NaN` and ±`Inf` denote an unbounded side, and low = high fixes a cell.

If a function, it is called as `ibounds(ival)` after `preestimation()`, and its return value is used as the bounds. The bounds are enforced exactly by CLSP. When `ibounds` is not `nothing`, it overrides the keyword `bounds`. See [Dynamic Bounds](@ref dynamic-bounds-ibounds).

`preestimation` : *function* or `nothing`, default = `nothing` \
A function executed prior to model estimation. If supplied, it is called as `preestimation(ival)` and may perform arbitrary preparatory steps, such as constructing dynamic bounds or modifying `ival` in place. Its return value is ignored.

`postestimation` : *function* or `nothing`, default = `nothing` \
A function executed after model estimation. For a full model, it is called as `postestimation(model)`. For reduced (block-wise) models, it is called as `postestimation(model[i], i)` for each block index `i` (1-based; the block fits of the last sweep). The model is the fitted `CLSPModel` (with `x`, `status`, `rho`, `residual`, `fixed`, …), before the symmetrization and the replacement of `tmpinv()`. The return value is ignored.

`update` : *Bool*, default = `false` \
If `true` and `ival` is supplied, missing entries in `ival` are replaced by the corresponding fitted values from `result.x`. The updated matrix is returned in the `result.data` field. If `false`, `result.data` is the fitted solution matrix `result.x`. Cells set to `replace_value` in `result.x` are carried into `result.data` only where `ival` is missing.

## [TMPinv Keywords](@id tmpinv-keywords)

The following keywords are passed to `TMPinv.tmpinv`; see the TMPinv.jl documentation for the details.

`b_row` : *AbstractVector* \
Right-hand side vector of row totals (of row groups if `i` > 1). Please note that both `b_row` and `b_col` must be provided, with at least 2 finite entries each.

`b_col` : *AbstractVector* \
Right-hand side vector of column totals (of column groups if `j` > 1). Please note that both `b_row` and `b_col` must be provided, with at least 2 finite entries each. A vector or a matrix of one row or column is accepted (likewise for `b_row`).

`S` : *AbstractMatrix* with `length(b_row)` + `length(b_col)` rows, optional \
A diagonal sign slack (surplus) matrix with entries in *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted): \
-   *0* enforces equality (== `b_row` or `b_col`), \
-  *1* enforces a lower-than-or-equal (≤) condition, \
- *–1* enforces a greater-than-or-equal (≥) condition.

The first `length(b_row)` rows correspond to the row totals, and the remaining `length(b_col)` rows to the column totals. The conditions are imposed through slacks y ≥ 0 (`slack_sign`, `true` by default when `S` is supplied): a total with S\_kk = ±1 is free on its feasible side and remains a least-squares row on its infeasible side. Please note that, in the reduced model, `S` is ignored (with a warning).

`M` : *AbstractMatrix* of size *k × (m·p)*, optional \
A model matrix whose rows are linear restrictions on the table stored row by row (cell (r, c) is column (r − 1)·p + c), e.g. the selection of known cells, with the right-hand side `b_val` (least-squares rows). Overridden by `ival`; in the reduced model, `M` must consist of rows of an identity matrix (a cell may repeat).

`b_val` : *AbstractVector* of length *k* \
Right-hand side vector of known cell values (finite). Overridden by `ival`.

`i` : *Integer*, default = *1* \
Number of rows in a row group: each entry of `b_row` is the sum of `i` consecutive rows, and the table has m = `length(b_row)` · `i` rows. Not supported in the reduced model.

`j` : *Integer*, default = *1* \
Number of columns in a column group: each entry of `b_col` is the sum of `j` consecutive columns, and the table has p = `length(b_col)` · `j` columns. Not supported in the reduced model.

`zero_diagonal` : *Bool* or `"exact"`, default = `false` \
If `true`, adds the soft model rows x\_kk = 0 for the diagonal cells (least-squares rows, traded off against the totals in an inconsistent system). If `"exact"`, sets the bounds of the diagonal cells to (0, 0), which makes them exactly zero; their bounds in `ibounds` must admit 0.

`reduced` : a pair of *Integer*s, optional \
Dimensions of the reduced problem. If specified, the problem is estimated by block-coordinate sweeps over contiguous submatrices of the original table: each block is fitted by CLSP with the other blocks fixed (Example 6). For example, `reduced = (6, 6)` implies *5×5* data blocks (edge blocks may be smaller). Each dimension must be at least 3. The known cells of `ival` and the bounds are mapped to the blocks. See [Limitations](@ref limitations).

`sweep_limit` : *Integer*, default = *100* \
Maximum number of block sweeps in the reduced model (ignored in the full model). The sweeps stop when the change of every cell between two sweeps is at most `tolerance` times its own scale (the larger of |x\_ij| and the terms of its smallest row, column or known value) plus a rounding floor, times q/(1 − q) while they contract slowly by a factor q (TMPinv.jl's [Reduced Models](https://github.com/econcz/TMPinv.jl#reduced-block-wise-models)); if this is not reached within `sweep_limit` sweeps, a warning is issued and the last table is returned (`result.converged` = `false`). The number of sweeps performed is `result.sweeps`.

`symmetric` : *Bool*, default = `false` \
If `true`, enforces symmetry of the estimated solution matrix as x = 0.5 · (x + permutedims(x)), which requires m = p. Applies to `result.x` only (after the sweeps in the reduced model). For symmetry of `result.model`, add explicit symmetry constraints to `M` in a full-model solve instead of using this flag.

`bounds` : `nothing`, a pair, a vector of pairs or a matrix, optional \
Bounds on cell values, in the forms of `ibounds` (except a function). Overridden by `ibounds` if `ibounds` is not `nothing`.

`replace_value` : *Real*, `NaN` or `nothing`, default = `NaN` \
Replacement value for the cells of a full or block model whose bounded first step did not converge (`model.status["step1"]` starting with *"not converged"*), and for the cells that violate their bounds by more than `tolerance` after the symmetrization, together with their mirror cells. If `nothing`, no cell is replaced. The replaced cells are marked in `result.replaced`. See [Fitted Table and Completed Data](@ref fitted-table-and-completed-data-update-replace_value-replaced).

`tolerance` : *Real*, default = `sqrt(eps(Float64))` \
Tolerance passed to CLSP (the bound and KKT tolerances of the bounded first step, the convergence of the refinement for `r` > 1, the bound tolerance of the second-step verification sqrt(`tolerance`)·s\_u, s\_u = ‖zhat‖\_∞ (else ‖zhat0‖\_∞)), the tolerance of the bound check of `replace_value`, and the tolerances of the stopping rule and the check of the sweeps of the reduced model.

`iteration_limit` : *Integer*, default = *50* \
Maximum number of passes of the bounded first step (after which the Clarabel fallback is used) and of iterations of the refinement loop (`r` > 1) in CLSP.

`slack_sign` : *Bool* or `nothing`, default = `nothing` \
If `true`, the slacks of `S` must be ≥ 0. If `nothing`, `true` if `S` is supplied, `false` otherwise. Ignored in the reduced model.

`cond_tolerance` : *Real* or `nothing`, default = `nothing` \
Singular-value cutoff for the custom condition number function. If `nothing`, the implementation uses an internal relative cutoff of `1e-14`.

## [CLSP Keywords](@id clsp-keywords)

The following keywords are passed by `tmpinv()` to `CLSPModels.clsp` (of every block fit in the reduced model); see the CLSPModels.jl documentation for the details.

`r` : *Integer*, default = *1* \
Number of refinement iterations for the pseudoinverse-based estimator (used only with model rows, e.g. the known cells of `ival`). For `r` > 1, the misfit of the model rows is moved into residual slacks, which changes the estimator. In the reduced model with more than one block, only `r` = 1 is supported (a `TMPinvError` otherwise).

`Z` : *AbstractMatrix* or `nothing` \
A symmetric idempotent matrix (projector) defining the subspace for Bott–Duffin pseudoinversion. If `nothing`, the identity matrix is used, reducing the Bott–Duffin inverse to the Moore–Penrose case. With bounds, `Z` must be diagonal (0/1). Of use in the full model only.

`rcond` : *Real*, *Bool* or `nothing` \
Relative cutoff on the singular values of `A`·`Z`: the singular values σ ≤ `rcond`·σ\_max are treated as zero in both steps (`model.rank`). If `nothing` or `false`, the cutoff sqrt(max(size(`A`))·eps) is applied, robust to the structural rank deficiency of AP (TM) problems; if `true`, a cutoff equal to `tolerance`.

`final` : *Bool* or `nothing`, default = `nothing` (`true`) \
If `true`, Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1 estimate.

`alpha` : *Real* or `nothing`, default = `nothing` (*1*) \
Regularization parameter (weight) of Step 2, a single value in [0, 1]: \
- `α = 0`: Lasso (L1 norm), solved with Clarabel \
- `α = 1`: Tikhonov regularization or Ridge (L2 norm), solved with OSQP (retried with Clarabel if needed) \
- `0 < α < 1`: Elastic Net, solved with Clarabel; its effect depends on the units of the table (e.g. thousands instead of units; see the limitations of CLSPModels.jl) \
If `nothing`, α = 1. A vector or tuple of candidates, `NaN`, `Inf` and values outside [0, 1] throw a `CLSPError` (the selection of α by NRMSE was removed in pyclsp 5.0.0; α can be chosen by cross-validation over the model rows with `CLSPModels.cv_alpha(result.model)`).

All values of α attain the same residual ρ; α only selects among the equally well-fitting tables, and without active bounds (or signed slacks), Step 2 returns the Step 1 estimate for every α.

`scale` : *Bool* or `nothing`, default = `nothing` (`false`) \
If `true`, the columns of `A` are equilibrated in both steps (useful for totals of very different magnitudes); the minimum-norm selection is then made in the scaled variables.

`solver`, further keywords : optional \
The solver of Step 2 (*"OSQP"* or *"CLARABEL"*) and further keywords, which are passed to it as attributes (e.g. solver tolerances such as `eps_abs`).

## [Returns](@id returns)

A `TMPinviResult` with the fields:

`full` : *Bool* \
`true` if this result comes from the full (non-reduced) model.

`model` : *CLSPModel* or *Vector{CLSPModel}* \
A single `CLSPModel` in the full model, or a vector of `CLSPModel`s for each reduced block in the reduced model (row-block by row-block; the fits of the last sweep). Each model holds the CLSP results, e.g. `status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the condition numbers and the goodness-of-fit statistics, and can be passed to `CLSPModels.corr`, `CLSPModels.ttest` and `CLSPModels.cv_alpha`.

`x` : *Matrix{Float64}* \
Fitted table of size *m × p*: every cell comes from the fit, including the known cells of `ival` (symmetrized if `symmetric = true`, with `replace_value` in the replaced cells).

`data` : *Matrix{Float64}* \
Completed data of size *m × p*. If `update = true` and `ival` is supplied, `data` is `ival` with only its missing entries replaced by the fitted values of `x`; the known cells keep their values from `ival`. Otherwise, `data` is the fitted table `x`.

`replaced` : *Matrix{Bool}* \
Matrix of size *m × p* of the cells of `x` set to `replace_value` in `tmpinv()` (all `false` if none).

`sweeps` : *Int* or `nothing` \
Number of block sweeps in the reduced model (`nothing` in the full model), copied from the result of `tmpinv()`.

`converged` : *Bool* or `nothing` \
Reduced model: `true` if the sweeps met their stopping rule within `sweep_limit`, every block fit of the last sweep converged and no cell was replaced (`nothing` in the full model), copied from the result of `tmpinv()`. The totals and the known values are not part of it (see `check`).

`check` : *NamedTuple* or `nothing` \
Reduced model: `(change, residual)`, where `change` is the stopping criterion of the last sweep and `residual` the largest residual of a total or known value of `x`, each in units of its tolerance (≤ 1: settled, met; `NaN` if a cell was replaced); `nothing` in the full model. Copied from the result of `tmpinv()`.

A fit is usable as intended if `model.status["step1"]` is *"converged"* or *"bvls fallback"* and `model.status["final"]` does not start with *"fallback"*.

## [Methods](@id methods)

`display(result)` \
Shows the type of the model (with the number of blocks and sweeps of a reduced model, and *not converged* if `converged` is `false`), `data`, the number of replaced cells and the statuses of the fit(s).

`summary(result, i = nothing)` \
Returns the summary of the underlying CLSP fit (a `CLSPModels.CLSPSummary`, shown by `display`), where `i` is the (1-based) index of a reduced-block model in `result.model`, required in the reduced model.
