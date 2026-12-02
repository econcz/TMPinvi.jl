"""
    TMPinvi

Interactive Tabular Matrix Problems via Pseudoinverse Estimation (TMPinvi):
a wrapper of [`TMPinv.tmpinv`](@ref) with prior cell values (`ival`),
dynamic bounds (`ibounds`), pre- and post-estimation hooks and the update
of the prior table with the estimates.

A Julia port of rtmpinvi 3.0.0 (the methodology of pytmpinvi 5.0.0); see
[`tmpinvi`](@ref).
"""
module TMPinvi

import CLSP
import CLSP: CLSPModel
import TMPinv

export TMPinviError, TMPinviResult, tmpinvi

"""
    TMPinviError(message = "An error occurred in TMPinvi"; code = nothing)

Exception type of the input errors of [`tmpinvi`](@ref) (pytmpinvi:
`TMPinviInputError`, rtmpinvi: `tmpinviError`).
"""
struct TMPinviError <: Exception
    message::String
    code::Union{Nothing, Int, String}
end
TMPinviError(message::AbstractString = "An error occurred in TMPinvi";
             code = nothing) = TMPinviError(String(message), code)
Base.showerror(io::IO, e::TMPinviError) =
    print(io, "TMPinviError: ", e.message,
          e.code === nothing ? "" : " [Code: $(e.code)]")

"""
    TMPinviResult

Result of [`tmpinvi`](@ref) (pytmpinvi: `TMPinviResult`): the fields of
`TMPinv.TMPinvResult` (`full`, `model`, `x`, `replaced`, `sweeps`) and
`data`, the prior table `ival` with its missing cells replaced by `x` if
`update`, else `x`.
"""
struct TMPinviResult
    full::Bool
    model::Union{CLSPModel, Vector{CLSPModel}}
    x::Matrix{Float64}
    data::Matrix{Float64}
    replaced::Matrix{Bool}
    sweeps::Union{Nothing, Int}
end

function Base.show(io::IO, ::MIME"text/plain", r::TMPinviResult)
    blocks = r.full ? "" : ", $(length(r.model)) blocks, $(r.sweeps) sweeps"
    println(io, "<TMPinvi: ", r.full ? "full" : "reduced", " model, ",
            size(r.x, 1), " × ", size(r.x, 2), " table", blocks, ">")
    println(io, "data:")
    show(io, MIME"text/plain"(), r.data)
    any(r.replaced) && print(io, "\nreplaced: ", count(r.replaced), " cells")
end
Base.show(io::IO, r::TMPinviResult) =
    print(io, "TMPinviResult(", r.full ? "full" : "reduced", ", ",
          size(r.x, 1), " × ", size(r.x, 2), ")")

"""
    summary(result::TMPinviResult, i = nothing)

The summary (`CLSP.CLSPSummary`) of the CLSP fit of the full model, or of
block `i` (1-based) of a reduced model.
"""
function Base.summary(result::TMPinviResult, i = nothing)
    result.model isa CLSPModel && return summary(result.model)
    i === nothing &&
        throw(TMPinviError("Reduced model: please supply the block index " *
                           "using i=#."))
    (i isa Integer && !(i isa Bool) && 1 <= i <= length(result.model)) ||
        throw(TMPinviError("i must be in 1..$(length(result.model)) for " *
                           "reduced model."))
    summary(result.model[i])
end

function _whole(x, name)
    (x isa Real && !(x isa Bool) && isfinite(x) && x >= 1 && x == round(x) &&
     x <= typemax(Int32)) ||
        throw(TMPinviError("$name must be a positive whole number."))
    Int(x)
end

# ival as a Matrix{Float64} with NaN for the missing cells (NaN or missing)
function _ival(ival)
    ival isa AbstractArray{<:Union{Missing, Complex}} &&
        eltype(ival) <: Complex &&
        throw(TMPinviError("ival must be a 2D numeric array."))
    ival isa AbstractArray ||
        throw(TMPinviError("ival must be a 2D numeric array."))
    ndims(ival) == 2 || throw(TMPinviError("ival must be a 2D array."))
    all(v -> v === missing || v === nothing || (v isa Real && !(v isa Bool)),
        ival) || throw(TMPinviError("ival must be a 2D numeric array."))
    out = [v === missing || v === nothing ? NaN : Float64(v) for v in ival]
    any(isinf, out) && throw(TMPinviError("ival must not contain inf."))
    out
end

_len(v) = v isa AbstractArray ? length(v) : nothing

"""
    tmpinvi(; ival = nothing, ibounds = nothing, preestimation = nothing,
            postestimation = nothing, update = false, kwargs...)

# TMPinvi Keywords
- `ival` (*AbstractMatrix* or `nothing`, default = `nothing`): Prior
  information on known cell values, an m × p matrix with `NaN` (or
  `missing`) for the missing cells. If supplied and not entirely missing,
  `ival` is flattened (row-major) and used to construct `b_val` and the
  corresponding identity-subset model matrix `M` internally. If all entries
  of `ival` are missing, no prior information is used and `b_val` and `M`
  are not passed to `tmpinv()`. When `ival` is provided, it overrides any
  `b_val` or `M` keywords. The known values are least-squares rows, like the
  totals (see [Prior Cell
  Information](https://github.com/econcz/TMPinvi.jl#prior-cell-information-ival)).
  `ival` must be a numeric 2-D array, must not contain `Inf` and, if `b_row`
  and `b_col` are given, must have the dimensions (`length(b_row)`·`i`,
  `length(b_col)`·`j`).
- `ibounds` (`nothing`, a pair `(low, high)`, a vector of pairs, an *(m·p) ×
  2* matrix, or a *function*, default = `nothing`): Dynamic cell-value
  bounds passed to `tmpinv(bounds = ...)`. A vector passed as `ibounds` may
  be filled in place by `preestimation()`. If a single pair such as `(low,
  high)` is provided, it is applied uniformly to all cells. Alternatively, a
  vector of m·p pairs (row-major) or a matrix with m·p rows and 2 columns
  may be supplied to specify cell-specific bounds; `nothing`, `NaN` and
  ±`Inf` denote an unbounded side, and low = high fixes a cell. If a
  function, it is called as `ibounds(ival)` after `preestimation()`, and its
  return value is used as the bounds. The bounds are enforced exactly by
  CLSP. When `ibounds` is not `nothing`, it overrides any `bounds` keyword.
  See [Dynamic
  Bounds](https://github.com/econcz/TMPinvi.jl#dynamic-bounds-ibounds).
- `preestimation` (*function* or `nothing`, default = `nothing`): A function
  executed prior to model estimation. If supplied, it is called as
  `preestimation(ival)` and may perform arbitrary preparatory steps, such as
  constructing dynamic bounds or modifying `ival` in place. Its return value
  is ignored.
- `postestimation` (*function* or `nothing`, default = `nothing`): A
  function executed after model estimation. For a full model, it is called
  as `postestimation(model)`. For reduced (block-wise) models, it is called
  as `postestimation(model[i], i)` for each block index `i` (1-based; the
  block fits of the last sweep). The model is the fitted `CLSPModel` (with
  `x`, `status`, `rho`, `residual`, `fixed`, …), before the symmetrization
  and the replacement of `tmpinv()`. The return value is ignored.
- `update` (*Bool*, default = `false`): If `true` and `ival` is supplied,
  missing entries in `ival` are replaced by the corresponding fitted values
  from `result.x`. The updated matrix is returned in `result.data`. If
  `false`, `data` contains the fitted solution matrix `result.x`. Cells set
  to `replace_value` in `result.x` are carried into `result.data` only where
  `ival` is missing.

# TMPinv Keywords

The following keywords are passed to `TMPinv.tmpinv`; see the TMPinv.jl
documentation for the details.
- `S` (*AbstractMatrix* with `length(b_row)` + `length(b_col)` rows,
  optional): A diagonal sign slack (surplus) matrix with entries in *{0,
  ±1}* (a zero-padded subset of ±I; zero columns may be omitted):
  - *0* enforces equality (== `b_row` or `b_col`),
  - *1* enforces a lower-than-or-equal (≤) condition,
  - *–1* enforces a greater-than-or-equal (≥) condition.

The first `length(b_row)` rows correspond to the row totals, and the
remaining `length(b_col)` rows to the column totals. The conditions are
imposed through slacks y ≥ 0 (`slack_sign`, `true` by default when `S` is
supplied): a total with S\\_kk = ±1 is free on its feasible side and remains a
least-squares row on its infeasible side. Please note that, in the reduced
model, `S` is ignored (with a warning).
- `M` (*AbstractMatrix* (overridden by `ival`) of size *k × (m·p)*,
  optional): A model matrix with entries in *{0, 1}*. Each row defines a
  linear restriction on the solution matrix stored row by row (row-major;
  cell (r, c) is column (r − 1)·p + c). The corresponding right-hand side
  values must be provided in `b_val`. This block is used to encode known
  cell values (least-squares rows, like the totals). Please note that, in
  the reduced model, `M` must consist of rows of an identity matrix (known
  cells; a cell may repeat).
- `b_row` (*AbstractVector*): Right-hand side vector of row totals (of row
  groups if `i` > 1). Please note that both `b_row` and `b_col` must be
  provided, with at least 2 finite entries each.
- `b_col` (*AbstractVector*): Right-hand side vector of column totals (of
  column groups if `j` > 1). A vector (also a matrix of one row or column)
  is accepted.
- `b_val` (*AbstractVector* of length *k*): Right-hand side vector of known
  cell values (finite).
- `i` (*Integer*, default = *1*): Number of rows in a row group: each entry
  of `b_row` is the sum of `i` consecutive rows, and the table has m =
  `length(b_row)` · `i` rows. Not supported in the reduced model.
- `j` (*Integer*, default = *1*): Number of columns in a column group: each
  entry of `b_col` is the sum of `j` consecutive columns, and the table has
  p = `length(b_col)` · `j` columns. Not supported in the reduced model.
- `zero_diagonal` (*Bool* or `"exact"`, default = `false`): If `true`, adds
  the soft model rows x\\_kk = 0 for the diagonal cells (least-squares rows,
  traded off against the totals in an inconsistent system). If `"exact"`,
  sets the bounds of the diagonal cells to (0, 0), which makes them exactly
  zero; their bounds in `bounds` must admit 0.
- `reduced` (a pair of *Integer*s, optional): Dimensions of the reduced
  problem. If specified, the problem is estimated by block-coordinate sweeps
  over contiguous submatrices of the original table. For example, `reduced =
  (6, 6)` implies *5×5* data blocks (edge blocks may be smaller). Each
  dimension must be at least 3. See [Reduced
  Models](https://github.com/econcz/TMPinv.jl#reduced-block-wise-models).
- `sweep_limit` (*Integer*, default = *100*): Maximum number of block sweeps
  in the reduced model (ignored in the full model). The sweeps stop when the
  largest change of a cell between two sweeps is below `tolerance` · max |x|
  (`tolerance` for a zero table); if this is not reached within `sweep_limit` sweeps, a warning is
  issued and the last table is returned. The number of sweeps performed is
  `result.sweeps`.
- `symmetric` (*Bool*, default = `false`): If `true`, enforces symmetry of
  the estimated solution matrix as x = 0.5 · (x + permutedims(x)), which
  requires m = p. Applies to `result.x` only (after the sweeps in the
  reduced model). For symmetry of `result.model`, add explicit symmetry
  constraints to `M` in a full-model solve instead.
- `bounds` (overridden by `ibounds`) (`nothing`, a pair `(low, high)`, a
  vector of pairs or an *(m·p) × 2* matrix, default = `nothing`): Bounds on
  cell values. If a single pair `(low, high)` is given, it is applied to all
  m·p cells. Example: `(0, nothing)`. A vector of one pair or of m·p pairs
  (row-major) is also accepted, as is a matrix with m·p rows and 2 columns.
  `nothing`, `NaN` and ±`Inf` denote an unbounded side, low = high fixes a
  cell, and low ≤ high is required. The bounds are enforced exactly by CLSP
  (see [Bounds](https://github.com/econcz/TMPinv.jl#bounds)); in the reduced
  model, they are mapped to the blocks.
- `replace_value` (*Real*, `NaN` or `nothing`, default = `NaN`): Replacement
  value for the cells of a full or block model whose bounded first step did
  not converge (`model.status["step1"]` starting with *"not converged"*),
  and for the cells that violate their bounds by more than `tolerance` after
  the symmetrization, together with their mirror cells (so that the table
  stays symmetric). If `nothing`, no cell is replaced. The replaced cells
  are marked in `result.replaced`. See
  [`replace_value`](https://github.com/econcz/TMPinv.jl#replace_value).
- `tolerance` (*Real*, default = `sqrt(eps(Float64))`): Tolerance passed to
  CLSP (the bound and KKT tolerances of the bounded first step, the
  convergence of the refinement for `r` > 1, the bound tolerance of the
  second-step verification sqrt(`tolerance`)·s\\_u, s\\_u = ‖zhat‖\\_∞ (else
  ‖zhat0‖\\_∞)), the tolerance of the bound check of `replace_value`, and the
  convergence tolerance of the sweeps of the reduced model.
- `iteration_limit` (*Integer*, default = *50*): Maximum number of passes of
  the bounded first step (after which the Clarabel fallback is used) and of
  iterations of the refinement loop (`r` > 1) in CLSP.
- `slack_sign` (*Bool* or `nothing`, default = `nothing`): If `true`, the
  slacks of `S` must be ≥ 0. If `nothing`, `true` if `S` is supplied,
  `false` otherwise. Ignored in the reduced model.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing`):
  Singular-value cutoff for the custom condition number function. If
  `nothing`, the implementation uses an internal relative cutoff of `1e-14`.

# CLSP Keywords

The following keywords are passed to `CLSP.clsp` (of every block fit in the
reduced model); see the CLSP.jl documentation for the details.
- `r` (*Integer*, default = *1*): Number of refinement iterations for the
  pseudoinverse-based estimator (used only with model rows `M`). For `r` >
  1, the misfit of the model rows is moved into residual slacks, which
  changes the estimator.
- `final` (*Bool* or `nothing`, default = `nothing` (`true`)): If `true`,
  Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1
  estimate.
- `alpha` (*Real* or `nothing`, default = `nothing`): Regularization
  parameter (weight) of Step 2, a single value in [0, 1]:
  - `α = 0`: Lasso (L1 norm), solved with Clarabel
  - `α = 1`: Tikhonov Regularization/Ridge (L2 norm), solved with OSQP
    (retried with Clarabel if needed)
  - `0 < α < 1`: Elastic Net, solved with Clarabel; its effect depends on
    the units of the table (e.g. thousands instead of units; see the
    limitations of CLSP.jl)
  If `nothing`, α = 1. A vector or tuple of candidates, `NaN`, `Inf` and
  values outside [0, 1] throw a `CLSPError` (the selection of α by NRMSE was
  removed in pyclsp 5.0.0; use `CLSP.cv_alpha(result.model)`).
- `scale` (*Bool* or `nothing` (in `kwargs...`), default = `nothing`
  (`false`)): If `true`, the columns of `A` are equilibrated in both steps
  (useful for totals of very different magnitudes); the minimum-norm
  selection is then made in the scaled variables.
- `Z`, `rcond`, `solver`, `solver_options...` (optional (in `kwargs...`)):
  Further keywords of `CLSP.clsp`: the projector `Z` (diagonal (0/1) with
  bounds; of use in the full model only), the cutoff `rcond` (`false`:
  sqrt(max(size(`A`))·eps), robust to the structural rank deficiency of AP
  (TM) problems; `true`: `tolerance`; or a number), the solver of Step 2
  (*"OSQP"* or *"CLARABEL"*) and its attributes (e.g. `eps_abs`).

# Returns

A `TMPinviResult` with the fields:
- `full` (*Bool*): `true` if this result comes from the full (non-reduced)
  model.
- `model` (*CLSPModel* or *Vector{CLSPModel}*): A single `CLSPModel` in the
  full model, or a vector of `CLSPModel`s for each reduced block in the
  reduced model (row-block by row-block; the fits of the last sweep). Each
  model holds the CLSP results, e.g. `status`, `rho`, `residual`, `zhat`,
  `zhat0`, `rank`, `fixed`, the condition numbers and the goodness-of-fit
  statistics, and can be passed to `CLSP.corr`, `CLSP.ttest` and
  `CLSP.cv_alpha`.
- `x` (*Matrix{Float64}*): Final estimated solution matrix of size *m × p*
  (symmetrized if `symmetric = true`, with `replace_value` in the replaced
  cells).
- `data` (*Matrix{Float64}*): Processed output matrix of size *m × p*. If
  `update = true` and `ival` is supplied, `data` contains `ival` with
  missing entries replaced by fitted values from `x`. Otherwise, `data`
  contains the fitted solution matrix `x`.
- `replaced` (*Matrix{Bool}*): Matrix of size *m × p* of the cells of `x`
  set to `replace_value` in `tmpinv()` (all `false` if none).
- `sweeps` (*Int* or `nothing`): Number of block sweeps in the reduced model
  (`nothing` in the full model), copied from the result of `tmpinv()`.

A fit is usable as intended if `model.status["step1"]` is *"converged"* or
*"bvls fallback"* and `model.status["final"]` does not start with
*"fallback"*.

# Methods

`display(result)`
Shows the type of the model (with the number of blocks and sweeps of a
reduced model), `data` and the number of replaced cells.

`summary(result, i = nothing)`
Returns the summary of the underlying CLSP fit (a `CLSP.CLSPSummary`), where
`i` is the (1-based) index of a reduced-block model in `result.model`,
required in the reduced model.

# Examples
```julia
using TMPinvi
ival = [missing 2.0 missing; 1.0 missing missing; missing missing 3.0]
result = tmpinvi(ival = ival, b_row = [6, 5, 6], b_col = [3, 6, 8],
                 ibounds = (0, nothing), update = true)
result.data
```
"""
function tmpinvi(; ival = nothing, ibounds = nothing, preestimation = nothing,
                 postestimation = nothing, update = false, kwargs...)
    # adjust and preprocess options
    (update isa Bool || (update isa Integer && update in (0, 1))) ||
        throw(TMPinviError("update must be true or false."))
    kw = Dict{Symbol, Any}(kwargs)
    if ival !== nothing
        ival = _ival(ival)
        n_row, n_col = _len(get(kw, :b_row, nothing)),
                       _len(get(kw, :b_col, nothing))
        if n_row !== nothing && n_col !== nothing &&
           size(ival) != (n_row * _whole(get(kw, :i, 1), "i"),
                          n_col * _whole(get(kw, :j, 1), "j"))
            throw(TMPinviError("Dimensions of ival and the table (b_row, " *
                               "b_col, i, j) do not match."))
        end
        delete!(kw, :b_val)
        delete!(kw, :M)
    end
    ibounds === nothing || delete!(kw, :bounds)
    preestimation === nothing || preestimation isa Base.Callable ||
        throw(TMPinviError("preestimation must be callable."))
    postestimation === nothing || postestimation isa Base.Callable ||
        throw(TMPinviError("postestimation must be callable."))
    preestimation === nothing || applicable(preestimation, ival) ||
        throw(TMPinviError("preestimation must accept one argument (ival)."))
    ibounds isa Function && !applicable(ibounds, ival) &&
        throw(TMPinviError("ibounds must accept one argument (ival)."))
    if postestimation !== nothing
        if get(kw, :reduced, nothing) === nothing
            hasmethod(postestimation, Tuple{CLSPModel}) ||
                throw(TMPinviError("postestimation must accept one " *
                                   "argument (model)."))
        else
            hasmethod(postestimation, Tuple{CLSPModel, Int}) ||
                throw(TMPinviError("postestimation must accept two " *
                                   "arguments (model, i) in the reduced " *
                                   "model."))
        end
    end

    # run preestimation function
    preestimation === nothing || preestimation(ival)

    # construct prior-information block
    if ival !== nothing && !all(isnan, ival)
        b_raw     = vec(permutedims(ival))             # row-major
        cells     = findall(!isnan, b_raw)
        M         = zeros(length(cells), length(b_raw))
        for (k, c) in enumerate(cells)
            M[k, c] = 1.0
        end
        kw[:b_val] = b_raw[cells]
        kw[:M]     = M
    end

    # construct dynamic bounds
    ibounds isa Function && (ibounds = ibounds(ival))

    # perform estimation
    ibounds === nothing || (kw[:bounds] = ibounds)
    result = try
        TMPinv.tmpinv(; kw...)
    catch e
        e isa MethodError && e.f === TMPinv.tmpinv &&
            throw(TMPinviError("Unknown keyword arguments of tmpinv(): " *
                               "$(sprint(showerror, e))."))
        rethrow()
    end

    # run postestimation function
    if postestimation !== nothing
        if result.full
            postestimation(result.model)
        else
            for (i, model_i) in enumerate(result.model)
                postestimation(model_i, i)
            end
        end
    end

    # generate, update, or replace data from result.x
    x = result.x
    if update && ival !== nothing
        size(ival) == size(x) ||
            throw(TMPinviError("Dimensions of ival and result.x do not " *
                               "match."))
        data          = copy(ival)
        missing_cells = isnan.(data)
        data[missing_cells] = x[missing_cells]
    else
        data = copy(x)
    end
    TMPinviResult(result.full, result.model, x, data, result.replaced,
                  result.sweeps)
end

end # module TMPinvi
