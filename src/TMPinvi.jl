"""
    TMPinvi

Interactive Tabular Matrix Problems via Pseudoinverse Estimation (TMPinvi):
a wrapper of `TMPinv.tmpinv` with prior cell values (`ival`),
dynamic bounds (`ibounds`), pre- and post-estimation hooks and the update
of the prior table with the estimates.

A Julia port of rtmpinvi 3.1.0 (the methodology of pytmpinvi 5.1.0) on
TMPinv.jl 1.0.0; see [`tmpinvi`](@ref).
"""
module TMPinvi

import CLSPModels
import CLSPModels: CLSPModel
import TMPinv

export TMPinviError, TMPinviResult, tmpinvi

"""
    TMPinviError(message = "An error occurred in TMPinvi"; code = nothing)

Exception type of the input errors of the Interactive Tabular Matrix
Problems via Pseudoinverse Estimation (TMPinvi) routines,
[`tmpinvi`](@ref) and `summary(result, i)` (the counterpart of
`TMPinviInputError` in the Python package pytmpinvi and of the condition
class `tmpinviError` in the R package rtmpinvi). It can be caught
selectively, e.g. with `try … catch e; e isa TMPinviError || rethrow(); …
end`.

# Fields
- `message::String`: the message (`"An error occurred in TMPinvi"` by
  default).
- `code::Union{Nothing, Int, String}`: an optional error code (`nothing`
  unless given). `showerror` prints `TMPinviError: message`, followed by
  ` [Code: code]` if a code is given.

Invalid arguments passed on to `TMPinv.tmpinv` (e.g. `ibounds`,
`zero_diagonal` or the totals) throw a `TMPinvError` of TMPinv.jl, and
invalid arguments of the CLSP estimator (e.g. `alpha`) a `CLSPError` of
CLSPModels.jl. Numerical steps that do not reach their target issue warnings
(`@warn` log records) and still return a result; the outcome is recorded
in the `status` field of the fitted `CLSPModel`(s).

# Messages and warnings

The messages are grouped by the exception type; "…" stands for the
variable part of a message. All three types are exceptions and can be
caught with `try … catch`. A numerical step that does not reach its target
issues a warning, and the result is still returned; the outcome is
recorded in `model.status`.

**Errors of `tmpinvi()` and `summary()` (`TMPinviError`)**
- `ival must be a 2D numeric array.` / `ival must be a 2D array.` /
  `ival must not contain inf.` `ival` must be a numeric m × p matrix with
  `NaN`, `missing` or `nothing` for the missing cells; complex, Boolean or
  other non-numeric entries and arrays of other dimensions are rejected.
- `i must be a positive whole number.` / `j must be a positive whole
  number.` `i` or `j` is not a single positive whole number (checked by
  `tmpinvi()` only when `ival`, `b_row` and `b_col` are all given;
  otherwise TMPinv.jl throws the same message as a `TMPinvError`).
- `Dimensions of ival and the table (b_row, b_col, i, j) do not match.` /
  `Dimensions of ival and result.x do not match.` `ival` must have the
  dimensions (`length(b_row)`·`i`, `length(b_col)`·`j`); totals given as a
  matrix of one row or column count their entries, and `i` or `j` above
  typemax(Int32) gives the first message.
- `update must be true or false.` An `update` other than `true`, `false`,
  `1` or `0` (e.g. `"no"`).
- `preestimation must be callable.` / `postestimation must be callable.`
  A hook that is not a function (or another callable object).
- `preestimation must accept one argument (ival).` / `ibounds must accept
  one argument (ival).` / `postestimation must accept one argument
  (model).` / `postestimation must accept two arguments (model, i) in the
  reduced model.` A hook (or a function `ibounds`) without a method for
  the arguments it is called with, e.g. `preestimation = () -> nothing`;
  it is checked before the estimation. An error thrown inside a hook is
  passed on unchanged.
- `Reduced model: please supply the block index using i=#.` / `i must be
  in 1..… for reduced model.` `summary()` of a reduced model without or
  with an invalid block index (not a whole number in range, e.g. `true`,
  `"1"`, `1.5` or `[1]`); "…" is the number of blocks.

**Errors passed on from TMPinv.jl (`TMPinvError`) and CLSPModels.jl
(`CLSPError`)**
- `Bounds length … does not match number of variables ….` / `bounds must
  be nothing, a (low, high) pair, or a sequence of (low, high) pairs.` /
  `bounds must satisfy low ≤ high.` / `bounds must be real, not complex.`
  Malformed `ibounds` (or return value of a function `ibounds`): the
  number of pairs must be 1 or m·p. As in rtmpinv 3.1.0, a complex side
  (also in a vector or a matrix) throws the last message.
- `zero_diagonal must be true, false or "exact".` / `zero_diagonal =
  "exact" requires bounds that admit 0 on the diagonal.` Invalid
  `zero_diagonal`, or bounds of a diagonal cell that exclude 0.
- `Both b_row and b_col must be provided.` / `Minimum length for b_row and
  b_col is 2.` / `b_row and b_col must not contain inf or NaN.` Missing,
  too short or non-finite totals.
- `… must be real, not complex.` / `… must be a numeric vector.` / `… must
  be a vector (or a matrix of one row or column), got shape ….` / `i and j
  are too large: the table would have more than … cells.` Complex or
  non-numeric totals (`b_row`, `b_col` or `b_val`), totals of more than
  one dimension or `i`, `j` for which the table would have more than
  typemax(Int32) cells (e.g. `i = 1e300`); with `ival`, the dimension
  check of `ival` comes first.
- `S must be a numeric matrix.` / `S must have … rows.` / `S must be a
  zero-padded subset of ±I.` / `symmetric = true requires a square matrix
  (m == p).` / `symmetric must be true or false.` Invalid `S`, or an
  invalid `symmetric` or `symmetric = true` for a non-square table; an `S`
  without columns (e.g. `zeros(4, 0)`) is `S = nothing`.
- `Both M and b_val must be defined.` / `M must be a numeric matrix.` /
  `M must have exactly … columns.` / `b_val must not contain inf or NaN.` /
  `M and b_val must have the same number of rows: … vs ….` Inconsistent
  known values given through `M` and `b_val` (without `ival`, which
  overrides them).
- `reduced must be a pair of whole numbers (rows, columns), each ≥ 3.` /
  `Each reduced block must be at least (3, 3), i.e. 2×2 data blocks.` /
  `Grouped totals (i, j > 1) are not supported in the reduced model.` /
  `r > 1 (the residual-sign refinement) is not supported in the reduced
  model with more than one block; use r = 1 or the full model.` / `M must
  consist of rows of the identity matrix in the reduced model.` /
  `sweep_limit must be a positive whole number.` Unsupported
  reduced-model inputs; `sweep_limit` is checked in the reduced model
  only.
- `replace_value must be nothing, NaN or a number.` An invalid
  `replace_value`.
- `alpha must be a single value in [0, 1], got ….` / `alpha must be a
  single value in [0, 1]; selection by NRMSE was removed in 5.0.0 — use
  cv_alpha().` (`CLSPError`) An invalid α, or a vector or tuple of
  candidates.
- `solver must be nothing or the name of a solver (a string).` /
  `tolerance must be a finite positive number.` (`CLSPError`) An invalid
  `solver` or `tolerance`; `tolerance = nothing` is the default.

**Warnings**
- `User-provided S is ignored in the reduced model.` `S` together with
  `reduced`.
- `Reduced model: the block sweeps did not converge in … sweeps (largest
  change of a cell … times its tolerance…); increase sweep_limit.` The
  last table is returned (`converged` = `false`); it may not reproduce the
  totals. Increase `sweep_limit` or use larger blocks.
- `Reduced model: after … sweeps, a total or known value of the table is
  unmet by … times its tolerance, although the row and column totals
  agree (known values or bounds that conflict with the totals, or sweeps
  that stopped far from the fit); compare with the full model.` Known
  cells of `ival` or bounds that conflict with the totals, or sweeps that
  stopped far from the fit (`check`). Compare with the full model
  (`reduced = nothing`), whose least-squares fit shows whether the data
  conflict.
- `Bounded least-squares active set did not converge (…); using Clarabel
  BVLS` The result is a verified bounded least-squares solution
  (`status["step1"]` = *"bvls fallback"*); usually nothing to do.
- `Bounded least-squares active set did not converge (…; Clarabel BVLS:
  …); the last feasible estimate is kept` Not a verified least-squares
  solution: the cells of this (block) model are set to `replace_value`
  (`result.replaced`). Try `scale = true`, a larger `iteration_limit` or a
  larger `rcond`.
- `Step 2 failed (…); falling back to zhat` The Step 1 estimate (a bounded
  least-squares solution) is returned; try `scale = true` or the other
  solver (`solver = "CLARABEL"`).
- `the rows of a connected block of A differ in scale by a factor of …
  (> …): its small rows are met only to the rounding of its large ones,
  and their fit may be inaccurate` (from CLSPModels.jl) Totals or known values
  of very different magnitudes in one connected part of a CLSP fit (e.g.
  cells of 10⁸ next to cells of 1); the small ones may be met only to the
  rounding of the large ones (in the reduced model, see `check`).

# Examples
```julia
using TMPinvi
err = try
    tmpinvi(ival = ones(2, 2), b_row = [2, 2, 2], b_col = [3, 3])
catch e
    e isa TMPinviError || rethrow()
    e
end
err.message   # "Dimensions of ival and the table (b_row, b_col, i, j) …"
sprint(showerror, TMPinviError("message"; code = 7))  # "… [Code: 7]"
```

# See also
[`tmpinvi`](@ref), [`TMPinviResult`](@ref), `TMPinv.TMPinvError`,
`CLSPModels.CLSPError`.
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

Result of [`tmpinvi`](@ref) (pytmpinvi: `TMPinviResult`; rtmpinvi: a list
of class `"tmpinvi"`): the fields of `TMPinv.TMPinvResult` (`full`,
`model`, `x`, `replaced`, `sweeps`, `converged`, `check`; copied from the
result of `tmpinv()`) and `data`, i.e. `ival` with its missing cells filled
from `x` (with `update = true` and `ival` supplied), else `x`. The fields
are positional in this order: `full`, `model`, `x`, `data`, `replaced`,
`sweeps`, `converged`, `check`.

# Fields
- `full::Bool`: `true` for the full model, `false` for the reduced model.
- `model::Union{CLSPModel, Vector{CLSPModel}}`: the CLSP fit of the full
  model, or the vector of block fits of the last sweep of the reduced
  model (row-block by row-block). Each holds the CLSP results, e.g.
  `status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the
  condition numbers and the goodness-of-fit statistics, and can be passed
  to `CLSPModels.corr`, `CLSPModels.ttest` and `CLSPModels.cv_alpha`. `model.x` is the CLSP
  estimate before the symmetrization and the replacement of `tmpinv()`.
- `x::Matrix{Float64}`: the fitted m × p table: every cell comes from the
  fit, including the known cells of `ival` (symmetrized if
  `symmetric = true`, with `replace_value` in the replaced cells).
- `data::Matrix{Float64}`: the completed data: with `update = true` and
  `ival` supplied, `ival` with only its missing cells replaced by the
  corresponding cells of `x`, so that the known cells keep their values
  from `ival` (also where the fit differs from them); otherwise a copy of
  `x`. Replaced cells of `x` are carried into `data` only where `ival` is
  missing.
- `replaced::Matrix{Bool}`: the m × p mask of the cells of `x` set to
  `replace_value` by `tmpinv()` (cells of a full or block model whose
  bounded Step 1 did not converge, and cells outside their bounds after
  the symmetrization, with their mirror cells); all `false` if none or if
  `replace_value = nothing`.
- `sweeps::Union{Nothing, Int}`: the number of block sweeps of the reduced
  model (`nothing` in the full model).
- `converged::Union{Nothing, Bool}`: reduced model: `true` if the sweeps
  met their stopping rule within `sweep_limit`, every block fit of the
  last sweep converged and no cell was replaced (`nothing` in the full
  model). The totals and the known values are not part of it (see
  `check`): an inconsistent table also converges.
- `check::Union{Nothing, NamedTuple{(:change, :residual)}}`: reduced model:
  `(change, residual)`, the stopping criterion of the last sweep and the
  largest residual of a total or known value of `x`, each in units of its
  tolerance (≤ 1: settled, met; `residual` is `NaN` if a cell was
  replaced); `nothing` in the full model.

A fit is usable as intended if `model.status["step1"]` is *"converged"* or
*"bvls fallback"* and `model.status["final"]` does not start with
*"fallback"* (for every block of a reduced model).

# Methods
- `display(result)` (the `text/plain` `show`): the header
  `<TMPinvi: full model, m × p table>` or `<TMPinvi: reduced model,
  m × p table, … blocks, … sweeps>` (followed by `, not converged` if
  `converged` is `false`), `data`, the number of replaced cells (if any)
  and the line `status: step1 = …, final = …` with the distinct statuses
  of the fit(s), separated by ` | `.
- `show(io, result)` (compact): `TMPinviResult(full, m × p)` or
  `TMPinviResult(reduced, m × p)`.
- `summary(result, i = nothing)`: the summary of a CLSP fit (see
  [`summary(::TMPinviResult)`](@ref)).

# Examples
```julia
using TMPinvi
ival   = [NaN 2.0 NaN; 1.0 NaN NaN; NaN NaN 3.0]
result = tmpinvi(ival = ival, b_row = [6, 5, 6], b_col = [3, 6, 8],
                 ibounds = (0, nothing), update = true)
result.full, result.sweeps, result.converged      # (true, nothing, nothing)
result.data[1, 2] == 2.0                          # a known cell is kept
display(result)
```

# See also
[`tmpinvi`](@ref), [`summary(::TMPinviResult)`](@ref),
[`TMPinviError`](@ref), `TMPinv.TMPinvResult`.
"""
struct TMPinviResult
    full::Bool
    model::Union{CLSPModel, Vector{CLSPModel}}
    x::Matrix{Float64}
    data::Matrix{Float64}
    replaced::Matrix{Bool}
    sweeps::Union{Nothing, Int}
    converged::Union{Nothing, Bool}
    check::Union{Nothing, NamedTuple{(:change, :residual),
                                     Tuple{Float64, Float64}}}
end

# the TMPinviResult of a TMPinv.TMPinvResult and the processed matrix data
# (converged and check: reduced model, nothing in the full model)
_result(result::TMPinv.TMPinvResult, data::AbstractMatrix) =
    TMPinviResult(result.full, result.model, result.x, data, result.replaced,
                  result.sweeps, result.converged, result.check)

function Base.show(io::IO, ::MIME"text/plain", r::TMPinviResult)
    blocks = r.full || r.sweeps === nothing ? "" :
             ", $(length(r.model)) blocks, $(r.sweeps) sweeps"
    println(io, "<TMPinvi: ", r.full ? "full" : "reduced", " model, ",
            size(r.x, 1), " × ", size(r.x, 2), " table", blocks,
            r.converged === false ? ", not converged" : "", ">")
    println(io, "data:")
    show(io, MIME"text/plain"(), r.data)
    any(r.replaced) && print(io, "\nreplaced: ", count(r.replaced), " cells")
    models = r.model isa CLSPModel ? [r.model] : r.model
    if !isempty(models)
        step1 = unique([string(v.status["step1"]) for v in models])
        fin   = unique([string(v.status["final"]) for v in models])
        print(io, "\nstatus: step1 = ", join(step1, " | "), ", final = ",
              join(fin, " | "))
    end
end
Base.show(io::IO, r::TMPinviResult) =
    print(io, "TMPinviResult(", r.full ? "full" : "reduced", ", ",
          size(r.x, 1), " × ", size(r.x, 2), ")")

"""
    summary(result::TMPinviResult, i = nothing)

Return the summary of the underlying CLSP fit (`CLSPModels.clsp`): of the full
model, or of block `i` of a reduced model (rtmpinvi: `summary.tmpinvi()`;
pytmpinvi: `TMPinviResult.summary()`).

# Arguments
- `result::TMPinviResult`: a result of [`tmpinvi`](@ref).
- `i` (*Integer* or `nothing`, default = `nothing`): the 1-based index of a
  block model in `result.model` (row-block by row-block, the fits of the
  last sweep); required in the reduced model and ignored in the full
  model. It must be a whole number in `1:length(result.model)` of an
  integer type: `nothing` in the reduced model throws the `TMPinviError`
  "Reduced model: please supply the block index using i=#.", and any
  other value (e.g. `0`, a number above the number of blocks, `1.5`,
  `true`, `"1"`, `[1]`, `NaN` or a function) the `TMPinviError` "i must be
  in 1..n for reduced model." with n the number of blocks.

# Returns
A `CLSPModels.CLSPSummary` of the CLSP fit, shown by `display` with the estimator
configuration (the generalized inverse, `r`, `tolerance`, `final`, α, the
bounds, the slack sign, the column scaling and the number of fixed
variables), the numerical stability (the condition numbers and the rank)
and the goodness of fit (`r2_partial`, `nrmse`, `nrmse_partial` and the
sensitivity bands of z, x and y, heuristic diagnostics without
statistical coverage). Its entries can be read by key, e.g.
`summary(result)["nrmse"]` or `summary(result, 1)["rank"]`.

# Examples
```julia
using TMPinvi
# 4 × 4 table with two known cells (NaN: unknown), x ≥ 0
iv = fill(NaN, 4, 4)
iv[1, 1] = 2.0
iv[3, 2] = 1.0
res = tmpinvi(ival = iv, b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5],
              ibounds = (0, nothing))
summary(res)                                    # full model

# reduced model: 4 blocks of at most 2 × 2 cells, summary of block 2
res = tmpinvi(ival = iv, b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5],
              ibounds = (0, nothing), reduced = (3, 3))
summary(res, 2)
```

# See also
[`tmpinvi`](@ref), [`TMPinviResult`](@ref), [`TMPinviError`](@ref),
`CLSPModels.clsp`.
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

# a scalar, finite, positive whole number as an Int (a Float64 above
# typemax(Int32), e.g. 1e300, for which the dimension check of ival fails,
# as in rtmpinvi)
function _whole(x, name)
    (x isa Real && !(x isa Bool) && isfinite(x) && x >= 1 && x == round(x)) ||
        throw(TMPinviError("$name must be a positive whole number."))
    x <= typemax(Int32) ? Int(x) : Float64(x)
end

# ival as a Matrix{Float64}, NaN for the missing cells (NaN, missing or
# nothing); Inf is rejected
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

# length of an array (nothing otherwise), for the dimension check of ival
_len(v) = v isa AbstractArray ? length(v) : nothing

"""
    tmpinvi(; ival = nothing, ibounds = nothing, preestimation = nothing,
            postestimation = nothing, update = false, kwargs...)

Solve an interactive tabular matrix estimation problem via Convex Least
Squares Programming (CLSP).

`tmpinvi()` estimates the same model as `TMPinv.tmpinv`, an allocation
problem, AP (TM), of CLSP with row and column totals, optional known
values, bounds, a zero diagonal, symmetry or reduced blocks. It adds four
options for interactive and repeated use, e.g. in loops over years,
regions or iterations of a data-completion workflow: prior cell values
(`ival`), dynamic bounds (`ibounds`), pre- and post-estimation hooks and
the completion of `ival` with the estimate (`update`). Bounds on the cells
are enforced exactly by CLSP; the totals and the known cell values are
fitted in least squares. The fitted table `result.x` (every cell from the
fit) differs from the completed data `result.data` (`ival` with only its
missing cells filled). See the README,
<https://github.com/econcz/TMPinvi.jl#how-tmpinvi-works>.

# TMPinvi Keywords
- `ival` (*AbstractMatrix* or `nothing`, default = `nothing`): Prior
  information on known cell values, an m × p matrix with `NaN`, `missing`
  or `nothing` for the missing cells. Its known cells (row-major) become
  model rows: `M` is the corresponding row subset of the identity matrix
  and `b_val` their values. If all cells are missing, no `M` and `b_val`
  are passed to `tmpinv()`. A supplied `ival` overrides the keywords `M`
  and `b_val`. The known values are least-squares rows, like the totals
  (see <https://github.com/econcz/TMPinvi.jl#prior-cell-information-ival>).
  `ival` must be a numeric 2-D array without `Inf` and, if `b_row` and
  `b_col` are given, of size (`length(b_row)`·`i`, `length(b_col)`·`j`).
- `ibounds` (`nothing`, a pair `(low, high)`, a vector of pairs, an
  *(m·p) × 2* matrix or a *function*, default = `nothing`): Dynamic
  cell-value bounds, passed to `tmpinv()` as `bounds`, which they
  override. A single pair applies to all cells; a vector of m·p pairs
  (row-major) or an (m·p) × 2 matrix gives cell-specific bounds.
  `nothing`, `NaN` and ±`Inf` denote an unbounded side, and low = high
  fixes a cell. A vector may be filled in place by `preestimation()`; a
  function is called as `ibounds(ival)` after `preestimation()`, and its
  return value is used. The bounds are enforced exactly by CLSP (see
  <https://github.com/econcz/TMPinvi.jl#dynamic-bounds-ibounds>).
- `preestimation` (*function* or `nothing`, default = `nothing`): Called
  as `preestimation(ival)` before the estimation, e.g. to construct
  dynamic bounds or to modify `ival` in place. Its return value is
  ignored.
- `postestimation` (*function* or `nothing`, default = `nothing`): Called
  after the estimation as `postestimation(model)` for a full model, or as
  `postestimation(model[i], i)` for each block `i` (1-based) of a reduced
  model (the block fits of the last sweep). `model` is the fitted
  `CLSPModel` (with `x`, `status`, `rho`, `residual`, `fixed`, …) before
  the symmetrization and the replacement of `tmpinv()`. Its return value
  is ignored.
- `update` (*Bool*, default = `false`): If `true` and `ival` is supplied,
  `result.data` is `ival` with its missing cells replaced by the
  corresponding cells of `result.x`; the known cells keep their values.
  Otherwise, `result.data` is `result.x`. Cells set to `replace_value` in
  `result.x` are carried into `result.data` only where `ival` is missing.

# TMPinv Keywords

The following keywords are passed to `TMPinv.tmpinv`; see the TMPinv.jl
documentation for the details.
- `S` (*AbstractMatrix* with `length(b_row)` + `length(b_col)` rows,
  optional): A diagonal sign slack (surplus) matrix with entries in
  *{0, ±1}* (a zero-padded subset of ±I; zero columns may be omitted):
  *0* encodes an equality (= `b_row` or `b_col`), *1* a ≤ condition and
  *−1* a ≥ condition. The first `length(b_row)` rows correspond to the
  row totals, the remaining `length(b_col)` rows to the column totals.
  The conditions are imposed through slacks y ≥ 0 (`slack_sign`, `true`
  by default when `S` is supplied): a total with S\\_kk = ±1 is free on
  its feasible side and remains a least-squares row on its infeasible
  side. In the reduced model, `S` is ignored (with a warning).
- `M` (*AbstractMatrix* of size *k × (m·p)*, optional; overridden by
  `ival`): A model matrix whose rows are linear restrictions on the table
  stored row by row (cell (r, c) is column (r − 1)·p + c), with the
  right-hand side `b_val`; typically rows of the identity matrix, which
  encode known cell values (least-squares rows, like the totals). In the
  reduced model, `M` must consist of rows of the identity matrix (known
  cells; a cell may repeat).
- `b_row` (*AbstractVector*): Right-hand side of the row totals (of row
  groups if `i` > 1). Both `b_row` and `b_col` must be provided, with at
  least 2 entries each, all finite.
- `b_col` (*AbstractVector*): Right-hand side of the column totals (of
  column groups if `j` > 1). A vector or a matrix of one row or column is
  accepted.
- `b_val` (*AbstractVector* of length *k*): Right-hand side of the rows of
  `M` (finite).
- `i`, `j` (*Integer*, default = *1*): Group sizes: each entry of `b_row`
  is the sum of `i` consecutive rows and each entry of `b_col` the sum of
  `j` consecutive columns, so that m = `length(b_row)`·`i` and
  p = `length(b_col)`·`j`. Not supported in the reduced model.
- `zero_diagonal` (*Bool* or `"exact"`, default = `false`): `true` adds the
  model rows x\\_kk = 0 for the diagonal cells (least-squares rows,
  traded off against the totals in an inconsistent system); `"exact"`
  sets the bounds of the diagonal cells to (0, 0), which makes them
  exactly zero (their `bounds` must admit 0).
- `reduced` (a pair of *Integer*s, optional): Block dimensions of the
  reduced model. The table is then estimated by block-coordinate sweeps
  over contiguous submatrices; e.g. `reduced = (6, 6)` gives *5 × 5* data
  blocks (edge blocks may be smaller). Each dimension must be at least 3.
  See <https://github.com/econcz/TMPinv.jl#reduced-block-wise-models>.
- `sweep_limit` (*Integer*, default = *100*): Maximum number of sweeps of
  the reduced model (ignored in the full model). The sweeps stop when the
  change of every cell between two sweeps is at most `tolerance` times its
  own scale (the larger of |x\\_ij| and the terms of its smallest row,
  column or known value) plus a rounding floor, times q/(1 − q) while they
  contract slowly by a factor q (see
  <https://github.com/econcz/TMPinv.jl#reduced-block-wise-models>);
  otherwise, a warning is issued and the last table is returned
  (`result.converged` = `false`). `result.sweeps` reports the number of
  sweeps performed.
- `symmetric` (*Bool*, default = `false`): If `true`, the estimate is
  symmetrized as x = 0.5·(x + permutedims(x)), which requires m = p. This
  applies to `result.x` only (after the sweeps in the reduced model); for
  a symmetric `result.model`, add symmetry rows to `M` in a full model.
- `bounds` (`nothing`, a pair `(low, high)`, a vector of pairs or an
  *(m·p) × 2* matrix, default = `nothing`; overridden by `ibounds`):
  Bounds on the cells, e.g. `(0, nothing)`. A single pair (or a vector of
  one pair) applies to all m·p cells; a vector of m·p pairs (row-major)
  or an (m·p) × 2 matrix gives cell-specific bounds. `nothing`, `NaN` and
  ±`Inf` denote an unbounded side; low = high fixes a cell, and
  low ≤ high is required (complex values throw a `TMPinvError`, also in
  `ibounds`). The bounds are enforced exactly by CLSP (see
  <https://github.com/econcz/TMPinv.jl#bounds>); in the reduced model,
  they are mapped to the blocks.
- `replace_value` (*Real*, `NaN` or `nothing`, default = `NaN`):
  Replacement value for 1) the cells of a full or block model whose
  bounded first step did not converge (`model.status["step1"]` starting
  with *"not converged"*); 2) the cells that violate their bounds by more
  than `tolerance` after the symmetrization, together with their mirror
  cells (so that the table stays symmetric). `nothing` replaces no cell.
  The replaced cells are marked in `result.replaced` (see
  <https://github.com/econcz/TMPinv.jl#replace_value>).
- `tolerance` (*Real*, default = `sqrt(eps(Float64))`): Tolerance of CLSP
  (the bound and KKT tolerances of the bounded first step, the
  convergence of the refinement for `r` > 1 and the bound tolerance
  tol\\_v = sqrt(`tolerance`)·s\\_u of the second-step verification,
  where s\\_u = ‖zhat‖\\_∞, else ‖zhat0‖\\_∞), of the bound check of
  `replace_value` and of the stopping rule and the check of the sweeps of
  the reduced model.
- `iteration_limit` (*Integer*, default = *50*): Maximum number of passes
  of the bounded first step (after which the Clarabel fallback is used)
  and limit of the refinement loop (`r` > 1) in CLSP.
- `slack_sign` (*Bool* or `nothing`, default = `nothing`): If `true`, the
  slacks of `S` must be ≥ 0; `nothing` means `true` if `S` is supplied and
  `false` otherwise. Ignored in the reduced model.
- `cond_tolerance` (*Real* or `nothing`, default = `nothing`): Relative
  singular-value cutoff of the condition numbers; `nothing` uses the
  internal cutoff `1e-14`.

# CLSP Keywords

The following keywords are passed to `CLSPModels.clsp` (to every block fit in
the reduced model); see the CLSPModels.jl documentation for the details.
- `r` (*Integer*, default = *1*): Number of refinement iterations of the
  first step (used only with model rows). For `r` > 1, the misfit of the
  model rows is moved into residual slacks, which changes the estimator.
  In the reduced model with more than one block, `r` > 1 throws a
  `TMPinvError`.
- `final` (*Bool* or `nothing`, default = `nothing` (`true`)): If `true`,
  Step 2 (the convex correction) is solved; if `false`, `x` is the Step 1
  estimate.
- `alpha` (*Real* or `nothing`, default = `nothing` (*1*)): Weight of the
  Step 2 objective, a single value in [0, 1]: α = 0 Lasso (L1 norm,
  solved with Clarabel); α = 1 Tikhonov regularization or Ridge (L2 norm,
  solved with OSQP and retried with Clarabel if needed); 0 < α < 1
  Elastic Net (solved with Clarabel), whose effect depends on the units
  of the table, e.g. thousands instead of units (see the limitations of
  CLSPModels.jl). A vector or tuple of candidates, `NaN`, `Inf` and values
  outside [0, 1] throw a `CLSPError` (the selection of α by NRMSE was
  removed in pyclsp 5.0.0; use `CLSPModels.cv_alpha(result.model)`).
- `scale` (*Bool* or `nothing`, default = `nothing` (`false`)): If `true`,
  the columns of `A` are equilibrated in both steps (useful for totals of
  very different magnitudes); the minimum-norm selection is then made in
  the scaled variables.
- `Z`, `rcond`, `solver`, `solver_options...` (optional): The projector `Z`
  (diagonal (0/1) with bounds; of use in the full model only), the cutoff
  `rcond` (`false`: sqrt(max(size(`A`))·eps), robust to the structural
  rank deficiency of AP (TM) problems; `true`: `tolerance`; or a number),
  the solver of Step 2 (*"OSQP"* or *"CLARABEL"*) and its attributes
  (e.g. `eps_abs`).

# Returns

A `TMPinviResult` with the fields:
- `full` (*Bool*): `true` for the full (non-reduced) model.
- `model` (*CLSPModel* or *Vector{CLSPModel}*): The `CLSPModel` of the full
  model, or the block models of a reduced model (row-block by row-block;
  the fits of the last sweep). Each holds the CLSP results, e.g.
  `status`, `rho`, `residual`, `zhat`, `zhat0`, `rank`, `fixed`, the
  condition numbers and the goodness-of-fit statistics, and can be passed
  to `CLSPModels.corr`, `CLSPModels.ttest` and `CLSPModels.cv_alpha`.
- `x` (*Matrix{Float64}*): The fitted m × p table, every cell from the fit
  (symmetrized if `symmetric = true`, with `replace_value` in the replaced
  cells).
- `data` (*Matrix{Float64}*): The m × p output table: with `update = true`
  and `ival` supplied, `ival` with its missing cells filled from `x`;
  otherwise `x`.
- `replaced` (*Matrix{Bool}*): The m × p mask of the cells of `x` set to
  `replace_value` by `tmpinv()` (all `false` if none).
- `sweeps` (*Int* or `nothing`): Number of sweeps of the reduced model
  (`nothing` in the full model), copied from the result of `tmpinv()`.
- `converged` (*Bool* or `nothing`): Reduced model: `true` if the sweeps
  met their stopping rule within `sweep_limit`, every block fit of the
  last sweep converged and no cell was replaced (`nothing` in the full
  model), copied from the result of `tmpinv()`. The totals and the known
  values are not part of it (see `check`).
- `check` (*NamedTuple* or `nothing`): Reduced model: `(change, residual)`,
  the stopping criterion of the last sweep and the largest residual of a
  total or known value of `x`, each in units of its tolerance (≤ 1:
  settled, met; `NaN` if a cell was replaced); `nothing` in the full
  model. Copied from the result of `tmpinv()`.

A fit is usable as intended if `model.status["step1"]` is *"converged"* or
*"bvls fallback"* and `model.status["final"]` does not start with
*"fallback"*. A `TMPinviError` (see [`TMPinviError`](@ref)) is thrown for
malformed inputs of `tmpinvi()`.

# Details

A call of `tmpinvi()` performs the following steps:
1. `ival` is converted to a `Matrix{Float64}` with `NaN` for the missing
   cells (`NaN`, `missing` or `nothing`) and checked (2-D, numeric, no
   `Inf` and, if `b_row` and `b_col` are given, the dimensions of the
   table (`length(b_row)`·`i`, `length(b_col)`·`j`)); if `ival` is
   supplied, the keywords `M` and `b_val` are discarded. The conversion
   makes a copy, so that the caller's matrix is never modified.
2. `preestimation(ival)` is called with the matrix of step 1 (or
   `nothing`). Julia arrays are mutable, so that the hook may change this
   matrix in place, e.g. add a known cell (as in pytmpinvi; rtmpinvi
   replaces `ival` by a returned matrix instead). Its return value is
   ignored.
3. The known cells of `ival` (row-major, i.e. in the order of
   `vec(permutedims(ival))`) become the model rows: `M` is the
   corresponding row subset of the identity matrix and `b_val` their
   values (the full identity matrix of size m·p is never built). If all
   cells are missing, no model rows are passed.
4. `ibounds` is used as the bounds after `preestimation()`: if it is not
   `nothing`, the keyword `bounds` is discarded; a vector passed as
   `ibounds` may have been filled in place by the hook (rtmpinvi relies on
   R's lazy evaluation instead), and a function is called as
   `ibounds(ival)`, whose return value is used as the bounds (`nothing`
   leaves the cells unbounded).
5. `TMPinv.tmpinv(bounds = ibounds, M = M, b_val = b_val, ...)` is solved:
   `tmpinv()` normalizes the bounds, builds the CLSP problem(s), solves
   them with `CLSPModels.clsp(problem = "ap", ...)` and applies `symmetric` and
   `replace_value`. Further keywords are passed on to `CLSPModels.clsp`, which
   passes the ones it does not know to the solver of Step 2 as attributes.
6. `postestimation(model)` is called with the `CLSPModel` of the full
   model, or, for each block `i` (1-based) of the reduced model,
   `postestimation(model[i], i)` (the block fits of the last sweep).
7. `data` is built: `ival` with its missing cells filled from `x`
   (`update = true`), or a copy of `x`.

The arguments of the hooks are checked before the estimation (step 2 is
not reached for a hook without a method for its arguments); an error
thrown inside a hook is passed on unchanged.

**Known cells.** The known cells of `ival` are least-squares rows like the
totals: they are reproduced exactly only if they are consistent with the
totals and the bounds (and no direction needed to reproduce them is
discarded by the cutoff `rcond`); otherwise, they are traded off against
the totals. To impose a known value exactly, fix the cell through its
bounds (low = high), e.g. with a function `ibounds` that returns `(v, v)`
for the known cells.

**Fitted table and completed data.** `x` is the fitted table: every cell
comes from the fit, including the observed cells of `ival`. `data` (with
`update = true`) is `ival` with only its missing cells filled from `x`, so
that the observed cells keep their observed values. A simulation in which
`data` recovers the true table does not show that the totals, the known
cells and the bounds identify the table: when several tables attain the
same fit, the estimator selects one of them.

**Reduced model.** As in `TMPinv.tmpinv`, the sweeps of a reduced model
(`reduced`, `sweep_limit`) stop when the change of every cell is within
`tolerance` of its own scale plus a rounding floor (times q/(1 − q) while
they contract slowly by a factor q), with a warning at `sweep_limit`
(default 100). The known values of `ival` and the totals are then checked
(`result.check`): a warning is issued if one is unmet while the row and
column totals agree (known values or bounds that conflict with the totals,
or sweeps that stopped far from the fit); totals that disagree are fitted
by least squares without a warning. `result.converged` and `result.check`
are copied from the result of `tmpinv()`.

Version 1.0.0 of TMPinvi.jl is a port of version 3.1.0 of the R package
rtmpinvi, which implements the methodology of version 5.1.0 of the Python
package pytmpinvi (and of pytmpinv and pyclsp 5.1.0 through TMPinv.jl and
CLSPModels.jl 1.0.0).

# Limitations

TMPinvi inherits the limitations of TMPinv.jl and CLSPModels.jl:
- **Soft totals and known values.** The totals, the known cells of `ival`
  and the rows of `zero_diagonal = true` are least-squares rows: in an
  inconsistent system, they are traded off against each other.
  Individual rows may still be met exactly. Exact restrictions are
  available only as bounds (non-negativity, upper limits, fixed cells via
  low = high, `zero_diagonal = "exact"`). A hard-constraint mode is not
  implemented in CLSP, and `S` with signed slacks makes a total an
  inequality only on its feasible side.
- **Reduced model.** With `r = 1`, the sweeps of a reduced model converge
  toward a least-squares fit of the full problem only if every block
  keeps the nonzero singular directions needed for its least-squares
  update (as with the default cutoff, which removes only numerically
  negligible singular values). The fit reached is not necessarily the
  minimum-norm (Step 2) solution of the full model, so that the estimate
  differs from the full-model estimate when the least-squares solution is
  not unique. The convergence is linear and can be slow (one CLSP fit per
  block and sweep): the stopping rule allows for a slow contraction, a
  sweep limit reached issues a warning and a total or known cell left
  unmet although the totals agree issues another (`check`). `M` (i.e. the
  known cells of `ival`) must select cells; `r` > 1 (with more than one
  block), `S` and grouped totals (`i`, `j` > 1) are not supported;
  `result.model` holds the block fits of the last sweep only.
- **Blockwise rank cutoffs.** `rcond` is applied to the singular values of
  each block separately, not of the full design, so that the result
  depends on the partition into blocks.
- **Units.** The tolerances of the sweeps scale with the cells, the totals
  and the known values, so that the units of the table hardly change the
  number of sweeps of a reduced model; for 0 < α < 1, the Elastic Net
  estimate of Step 2 depends on the units (in the full model as well).
- **Symmetrization after the fit.** `symmetric = true` averages the
  estimate with its transpose after the fit: asymmetric bounds can then
  be violated (the cells are set to `replace_value`), and known cells are
  preserved only if their mirror cells are known with the same values.
- **Step 2 needs active bounds.** Without bounds (and signed slacks) and
  with a diagonal `Z` (the default), Step 2 returns the Step 1 estimate
  for every α.
- **Heuristic diagnostics.** The t-tests (`CLSPModels.ttest`), the correlogram
  (`CLSPModels.corr`) and the sensitivity bands (in `summary()`) of CLSPModels.jl are
  heuristic diagnostics without statistical coverage (see the CLSPModels.jl
  documentation).
- **Hooks are not sandboxed.** `preestimation()`, a function `ibounds` and
  `postestimation()` run arbitrary user code, e.g. changes of captured
  variables or of `ival` in place.
- **Dense matrices.** All matrices are dense, and the number of unknowns
  is m·p: the canonical matrix of a full model has (m + p + k) × m·p
  entries, and CLSPModels.jl computes its SVD and stores an (m·p) × (m·p)
  projector `Z`. A 40 × 40 table has 1600 unknowns in the full model;
  much larger tables require the reduced model or another method. In
  rtmpinv's stress test (peak process memory, one run each), the full
  model exceeded 1 GB from a 64 × 64 table on, while the reduced model
  completed 128 × 128 in about 200 MB.

# Methods
- `display(result)`: shows the type of the model (with the number of
  blocks and sweeps of a reduced model, and *not converged* if
  `converged` is `false`), `data`, the number of replaced cells and the
  statuses of the fit(s).
- `summary(result, i = nothing)`: returns the summary of the CLSP fit (a
  `CLSPModels.CLSPSummary`); `i` is the 1-based index of a block model in
  `result.model`, required in the reduced model.

# Errors and Warnings

Invalid inputs of `tmpinvi()` throw a `TMPinviError`; invalid arguments of
`tmpinv()` (e.g. `ibounds`) throw a `TMPinvError` and invalid arguments of
CLSP (e.g. `alpha`) a `CLSPError`. A numerical step that does not reach
its target issues a warning (an `@warn` log record), and the result is
still returned. In the reduced model, these are "Reduced model: the block
sweeps did not converge in … sweeps (…); increase sweep_limit."
(`result.converged` = `false`) and "Reduced model: after … sweeps, a total
or known value of the table is unmet by … times its tolerance, although
the row and column totals agree (…); compare with the full model." Every
message and warning is listed in [`TMPinviError`](@ref).

# Examples
```julia
using TMPinvi

# AP (TM) 3 × 3 table with known row and column sums, three known cells
# (missing: unknown) and x ≥ 0; update fills the missing cells
ival   = [missing 2.0 missing; 1.0 missing missing; missing missing 3.0]
result = tmpinvi(ival = ival, b_row = [6, 5, 6], b_col = [3, 6, 8],
                 ibounds = (0, nothing), update = true)
result.data                      # ival with its missing cells filled
result.x                         # the fitted table (every cell)
```

```julia
using TMPinvi

# static, programmatic and callable bounds: a prior first row (sum 6.3)
# that is inconsistent with its row total (6)
prior = fill(NaN, 3, 3)
prior[1, :] = [1.8, 2.1, 2.4]
tot   = [6.0, 6.0, 6.0]

# (a) static: an (m * p) × 2 matrix, NaN = unbounded side (x ≥ 0)
res_a = tmpinvi(ival = prior, ibounds = [zeros(9) fill(NaN, 9)],
                b_row = tot, b_col = tot)

# (b) programmatic: a vector filled in place by preestimation (prior ± 1%)
lohi  = Any[]
band!(v) = append!(lohi, [isnan(x) ? (0, nothing) : (0.99x, 1.01x)
                          for x in vec(permutedims(v))])
res_b = tmpinvi(ival = prior, ibounds = lohi, preestimation = band!,
                b_row = tot, b_col = tot)

# (c) callable: ibounds(ival) fixes the prior cells (low = high)
fix(v) = [isnan(x) ? (0, nothing) : (x, x) for x in vec(permutedims(v))]
res_c = tmpinvi(ival = prior, ibounds = fix, b_row = tot, b_col = tot)
res_a.model.rho < res_b.model.rho < res_c.model.rho   # true
res_c.x[1, :]                    # the prior row, reproduced exactly
```

```julia
using TMPinvi

# hooks in a loop: the share of missing cells and the outcome of each fit
fits = NamedTuple[]
pre(v)  = push!(fits, (missing = count(isnan, v) / length(v),))
post(m) = (fits[end] = merge(fits[end], (step1 = m.status["step1"],
                                         rho = m.rho)))
for t in 0:2
    X  = [0.0 2 1; 2 0 3; 1 3 0] .+ t
    iv = [NaN X[1, 2] NaN; X[2, 1] NaN NaN; NaN NaN X[3, 3]]
    tmpinvi(ival = iv, ibounds = (0, nothing), preestimation = pre,
            postestimation = post, b_row = vec(sum(X; dims = 2)),
            b_col = vec(sum(X; dims = 1)) .* (1 + 0.02t))  # t > 0: rho > 0
end
fits
```

```julia
using TMPinvi

# symmetric = true with an asymmetric bound (x_12 ≤ 0.1, but not x_21) and
# a known cell x_21: replace_value, replaced and update
X    = [0.0 2.0 1.0; 2.0 0.0 3.0; 1.0 3.0 0.0]
iv   = fill(NaN, 3, 3)
iv[2, 1] = 2.0
lohi = Any[(0, nothing) for _ in 1:9]
lohi[2] = (0, 0.1)
for rv in (NaN, nothing)
    r = tmpinvi(ival = iv, ibounds = lohi, update = true, symmetric = true,
                replace_value = rv, b_row = vec(sum(X; dims = 2)),
                b_col = vec(sum(X; dims = 1)))
    println(rv, ": replaced = ", findall(r.replaced), ", data[2, 1] = ",
            r.data[2, 1])
end
```

```julia
using TMPinvi

# reduced model: an 8 × 8 table with a zero diagonal (exact) and half of
# its cells known, estimated as 4 blocks of 4 × 4 cells (reduced = (5, 5))
X      = [i == j ? 0.0 : Float64(i + j) for i in 1:8, j in 1:8]
iv     = [isodd(i + 2j) ? X[i, j] : NaN for i in 1:8, j in 1:8]
blocks = Int[]
result = tmpinvi(ival = iv, ibounds = (0, nothing), zero_diagonal = "exact",
                 b_row = vec(sum(X; dims = 2)), b_col = vec(sum(X; dims = 1)),
                 reduced = (5, 5), postestimation = (m, i) -> push!(blocks, i))
blocks                           # [1, 2, 3, 4], the blocks of the last sweep
result.converged, result.check   # settled, totals and known cells met
summary(result, 1)               # the CLSP fit of block 1
```

# References

Bolotov, I. (2025). CLSP: Linear Algebra Foundations of a Modular Two-Step
Convex Optimization-Based Estimator for Ill-Posed Problems. *Mathematics*,
*13*(21), 3476. <https://doi.org/10.3390/math13213476>

# See also
[`TMPinviResult`](@ref), [`summary(::TMPinviResult)`](@ref),
[`TMPinviError`](@ref), `TMPinv.tmpinv`, `CLSPModels.clsp`.
"""
function tmpinvi(; ival = nothing, ibounds = nothing, preestimation = nothing,
                 postestimation = nothing, update = false, kwargs...)
    # (options) Validate the options; ival replaces M and b_val, ibounds
    # replaces bounds, and the hooks must have the methods they are called with
    (update isa Bool || (update isa Integer && update in (0, 1))) ||
        throw(TMPinviError("update must be true or false."))
    update = Bool(update)                              # 1 was not a Bool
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

    # (ival) Run the preestimation hook, which may change ival in place
    preestimation === nothing || preestimation(ival)

    # (M), (b_val) The known cells of ival as model rows (identity rows)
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

    # (bounds) A function ibounds is evaluated after preestimation()
    ibounds isa Function && (ibounds = ibounds(ival))

    # (result) Estimate by tmpinv(); further keywords are passed on to
    # CLSPModels.clsp (solver attributes, as the ... of rtmpinvi)
    ibounds === nothing || (kw[:bounds] = ibounds)
    result = TMPinv.tmpinv(; kw...)

    # Run the postestimation hook on the full model or on each block model
    if postestimation !== nothing
        if result.full
            postestimation(result.model)
        else
            for (i, model_i) in enumerate(result.model)
                postestimation(model_i, i)
            end
        end
    end

    # (data) ival with its missing cells filled from x (update), else x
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
    _result(result, data)
end

end # module TMPinvi
# an extra line to even the total number
