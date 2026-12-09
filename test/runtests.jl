# Regression and acceptance tests for TMPinvi.jl 1.0.0, ported from
# tests/testthat of rtmpinvi 3.1.0 (itself ported from tests/test_tmpinvi.py
# of pytmpinvi 5.1.0). The references are computed with LinearAlgebra,
# TMPinv.tmpinv and CLSPModels.clsp only; the random tables are drawn with
# Random.Xoshiro only in the two tests whose assertions hold for any data
# (the preestimation and postestimation hooks: what the hooks receive and
# how often they are called); the inputs of all other tests are frozen in
# frozen.jl (the random-number streams of Julia differ between
# versions, e.g. 1.10 and 1.13). Fault injection replaces the CLSP fit of TMPinv (as the
# tests of rtmpinvi replace rclsp's internal .bvls()).
using TMPinvi
using TMPinv
using CLSPModels
using LinearAlgebra
using Logging
using Random
using Test

include("frozen.jl")

################################################################################
# Ancillary functions
################################################################################
const TOL     = 1e-8                                   # numerical tolerance
const X_AP    = [0.50 0.25 0.25;                       # known AP case
                 0.25 4.75 5.0;
                 0.25 5.0  4.75]
const B_ROW   = vec(sum(X_AP; dims = 2))               # [1, 10, 10]
const B_COL   = vec(sum(X_AP; dims = 1))               # [1, 10, 10]
const X_AP_NN = [0.0 0.50 0.50;                        # min-norm, x ≥ 0
                 0.50 4.75 4.75;
                 0.50 4.75 4.75]

eye(n)     = Matrix{Float64}(I, n, n)
vecr(X)    = vec(permutedims(X))                       # row-major vec
rowsums(X) = vec(sum(X; dims = 2))
colsums(X) = vec(sum(X; dims = 1))
quiet(f)   = with_logger(f, NullLogger())

function table(seed, m, p; empty = 0.3)                # random table
    rng = Xoshiro(seed)
    X   = 3 .* rand(rng, m, p)
    X[rand(rng, m, p) .< empty] .= 0.0
    X
end

function ival_na(X, share, seed)                       # X with missing cells
    ival = copy(X)
    ival[rand(Xoshiro(seed), size(X)...) .< share] .= NaN
    ival
end

function known(ival)                                   # M, b_val (row-major)
    v   = vecr(ival)
    idx = findall(!isnan, v)
    (M = eye(length(v))[idx, :], b_val = v[idx])
end

# a frozen table of frozen.jl (cells row by row) and its ival (NaN in miss)
frozen(t) = permutedims(reshape(t.x, t.p, t.m))
function frozen_ival(t)
    v = vecr(frozen(t))
    v[t.miss] .= NaN
    permutedims(reshape(v, t.p, t.m))
end

model_rows(model) = model.A[(model.C_idx[1] + 1):end, 1:model.C_idx[2]]

# NaN compares equal to NaN
isclose(a, b, tol = TOL) =
    size(a) == size(b) && isequal(isnan.(a), isnan.(b)) &&
    all(abs.(a[.!isnan.(a)] .- b[.!isnan.(b)]) .<= tol)

converged(model) = model.status["step1"] in ("converged", "bvls fallback") &&
                   !startswith(string(model.status["final"]), "fallback")

function warns(f)
    # value of f() and the messages of the warnings issued
    logs, val = Test.collect_test_logs(f; min_level = Logging.Warn)
    (value = val, msg = [string(l.message) for l in logs])
end

function reduced(; kw...)
    # tmpinvi(; kw...) and the messages of its "Reduced model" warnings (the
    # other warnings are dropped)
    out = warns(() -> tmpinvi(; kw...))
    (res = out.value, w = filter(v -> startswith(v, "Reduced model"), out.msg))
end

# an exception of type T whose message contains text
function throws(f, text, T = TMPinviError)
    try
        f()
    catch e
        e isa T || rethrow()
        return occursin(text, hasproperty(e, :message) ? e.message :
                              sprint(showerror, e))
    end
    false
end

function with_mocks(f; kw...)
    # replacements of internal functions of TMPinv (see TMPinv._MOCKS)
    for (k, v) in kw
        TMPinv._MOCKS[k] = v
    end
    try
        f()
    finally
        empty!(TMPinv._MOCKS)
    end
end

# a wrapper of CLSPModels.clsp reporting the non-convergence of Step 1 if fail()
function step1_fails(fail)
    function fit(; kw...)
        model = CLSPModels.clsp(; kw...)
        fail() && (model.status["step1"] = "not converged: test")
        model
    end
end

const D8 = diagm([1e8, 1.0, 1.0, 1.0])                 # mixed scales

@testset "TMPinvi.jl" begin

# 0. Package under test
@testset "the package under test has version 1.0.0" begin
    @test pkgversion(TMPinvi) == v"1.0.0"
    @test pkgversion(TMPinv) >= v"1.0.0" && pkgversion(TMPinv).major == 1
    @test pkgversion(CLSPModels) >= v"1.0.0" && pkgversion(CLSPModels).major == 1
    @test all(in(fieldnames(TMPinviResult)),
              (:full, :model, :x, :data, :replaced, :sweeps, :converged,
               :check))
end

# 1. Prior cell information (ival)
@testset "without ival, tmpinvi() equals tmpinv()" begin
    for bounds in (nothing, (0, nothing))
        res = tmpinvi(b_row = B_ROW, b_col = B_COL, bounds = bounds)
        ref = tmpinv(b_row = B_ROW, b_col = B_COL, bounds = bounds)
        @test res isa TMPinviResult && res.full && res.model isa CLSPModel
        @test res.x == ref.x && res.data == res.x
        @test size(res.replaced) == (3, 3) && !any(res.replaced)
        @test res.sweeps === nothing && res.converged === nothing &&
              res.check === nothing
    end
    @test isclose(tmpinvi(b_row = B_ROW, b_col = B_COL,
                          bounds = (0, nothing)).x, X_AP_NN)
end

@testset "the known cells of ival become model rows" begin
    X     = frozen(KNOWN)                              # table(1, 5, 6)
    ival  = frozen_ival(KNOWN)                         # ival_na(X, 0.5, 2)
    orig  = copy(ival)
    kn    = known(ival)
    kw    = (b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing))
    ref   = tmpinv(; kw..., kn...)
    res   = tmpinvi(; kw..., ival = ival)
    k     = .!isnan.(ival)
    @test res.x == ref.x && res.data == res.x
    @test model_rows(res.model) == kn.M                # identity subset
    @test isclose(res.x[k], X[k], 1e-7)                # consistent: exact
    @test isclose(rowsums(res.x), rowsums(X), 1e-7)
    @test converged(res.model)
    res   = tmpinvi(; kw..., ival = ival, update = true)
    @test res.data[k] == ival[k]                       # known: unchanged
    @test res.data[.!k] == res.x[.!k]
    @test !any(isnan, res.data)
    @test isequal(ival, orig)                          # input not modified
    # missing and nothing mark missing cells as well
    iv    = Union{Missing, Float64}[isnan(v) ? missing : v for v in ival]
    @test tmpinvi(; kw..., ival = iv).x == ref.x
    iv    = Union{Nothing, Float64}[isnan(v) ? nothing : v for v in ival]
    @test tmpinvi(; kw..., ival = iv).x == ref.x
end

@testset "an all-missing ival and the overrides of M and b_val" begin
    X    = frozen(ALLMISS)                             # table(3, 4, 4)
    kw   = (b_row = rowsums(X), b_col = colsums(X), bounds = (0, nothing))
    kn   = known(frozen_ival(ALLMISS))                 # ival_na(X, 0.5, 4)
    ref  = tmpinv(; kw...)
    res  = tmpinvi(; kw..., kn..., ival = fill(NaN, 4, 4), update = true)
    @test isequal(res.x, ref.x) && !any(isnan, res.x)
    @test size(model_rows(res.model), 1) == 0
    @test isequal(res.data, res.x) && !any(isnan, res.data)  # all filled
    ival = frozen_ival(ALLMISS_IVAL)                   # ival_na(X, 0.6, 5)
    res  = tmpinvi(; kw..., kn..., ival = ival)        # ival overrides M
    @test isequal(res.x, tmpinv(; kw..., known(ival)...).x)
    @test !any(isnan, res.x)
    res  = tmpinvi(; kw..., kn...)                     # M without ival
    @test isequal(res.x, tmpinv(; kw..., kn...).x) && !any(isnan, res.x)
end

@testset "inconsistent known values are soft rows" begin
    X    = frozen(SOFT)                                # table(6, 5, 5)
    ival = frozen_ival(SOFT)                           # ival_na(X, 0.5, 7)
    k    = .!isnan.(ival)
    ival[k] .+= 0.5                                    # noisy known values
    res  = tmpinvi(ival = ival, b_row = rowsums(X), b_col = colsums(X),
                   ibounds = (0, nothing), update = true)
    @test res.model.rho > 0.1                          # soft rows
    @test converged(res.model)
    @test minimum(res.x) >= 0                          # exact bounds
    @test res.data[k] == ival[k]
end

# 2. Dynamic bounds (ibounds)
@testset "ibounds: static forms and overrides" begin
    kw = (b_row = B_ROW, b_col = B_COL)
    for ibounds in ((0, nothing), (0, NaN), (0, Inf), [(0, nothing)],
                    fill((0, nothing), 9), Any[Any[0, nothing] for _ in 1:9],
                    [zeros(9) fill(NaN, 9)], [0 NaN])
        res = tmpinvi(; kw..., ibounds = ibounds)
        @test isclose(res.x, X_AP_NN)
        @test res.model.status["rho"] == "bvls"
    end
    for ibounds in ((nothing, nothing), (NaN, NaN), (-Inf, Inf),
                    fill(NaN, 9, 2))
        res = tmpinvi(; kw..., ibounds = ibounds)
        @test res.model.bounds === nothing
        @test res.x[1, 1] < 0
    end
    # ibounds overrides bounds
    @test isclose(tmpinvi(; kw..., ibounds = (0, nothing),
                          bounds = (nothing, 1)).x, X_AP_NN)
    @test isclose(tmpinvi(; kw..., bounds = (0, nothing)).x, X_AP_NN)
end

@testset "ibounds: cell-specific bounds with NaN and nothing sides" begin
    X    = frozen(CELLS)                               # table(8, 4, 5)
    v    = vecr(X)
    lb   = [x > 1 ? 0.5 : NaN for x in v]              # NaN: no lower bound
    ub   = [x < 2 ? x + 0.1 : NaN for x in v]          # NaN: no upper bound
    ref  = tmpinv(b_row = rowsums(X), b_col = colsums(X),
                  bounds = [(isnan(l) ? nothing : l, isnan(u) ? nothing : u)
                            for (l, u) in zip(lb, ub)])
    res  = tmpinvi(ibounds = [lb ub], b_row = rowsums(X), b_col = colsums(X))
    @test res.x == ref.x
    @test converged(res.model)
    x    = vecr(res.x)
    @test all(x[.!isnan.(lb)] .>= lb[.!isnan.(lb)])
    @test all(x[.!isnan.(ub)] .<= ub[.!isnan.(ub)])
end

@testset "ibounds are enforced exactly" begin
    for t in EXACT                                     # seeds 0:3
        X    = frozen(t)
        ival = frozen_ival(t)
        hi   = maximum(X)
        lohi = Any[(0, hi) for _ in 1:30]
        lohi[8] = (vecr(X)[8], vecr(X)[8])             # a fixed cell
        res  = tmpinvi(ival = ival, ibounds = lohi, b_row = rowsums(X),
                       b_col = colsums(X), update = true)
        @test minimum(res.x) >= 0 && maximum(res.x) <= hi
        @test vecr(res.x)[8] == vecr(X)[8]
        @test converged(res.model)
        @test isclose(rowsums(res.x), rowsums(X), 1e-7)  # feasible
        @test minimum(res.data) >= 0 && !any(res.replaced)
    end
    res = tmpinvi(ibounds = (0, 4.6), b_row = B_ROW, b_col = B_COL)
    @test minimum(res.x) >= 0 && maximum(res.x) <= 4.6   # infeasible
    @test abs(res.model.rho - 0.4899) < 1e-4
    @test converged(res.model)
end

@testset "ibounds: programmatic (preestimation) and function forms" begin
    X     = frozen(PROG)                               # table(9, 4, 4)
    ival  = frozen_ival(PROG)                          # ival_na(X, 0.5, 10)
    kw    = (b_row = rowsums(X), b_col = colsums(X))
    fix(v) = [isnan(x) ? (0, nothing) : (x, x) for x in vecr(v)]
    lohi  = Any[]                                      # filled in place
    res   = tmpinvi(; kw..., ival = ival, ibounds = lohi,
                    preestimation = v -> append!(lohi, fix(v)))
    k     = .!isnan.(ival)
    @test length(lohi) == 16
    @test minimum(res.x) >= 0 && converged(res.model)
    @test res.x[k] == ival[k]                          # fixed by bounds
    calls = Any[]
    res2  = tmpinvi(; kw..., ival = ival,
                    ibounds = v -> (push!(calls, copy(v)); fix(v)))
    @test length(calls) == 1 && isequal(calls[1], ival)
    @test res2.x == res.x
    order = String[]
    tmpinvi(; kw..., ival = ival, preestimation = v -> push!(order, "pre"),
            ibounds = v -> (push!(order, "ibounds"); nothing))
    @test order == ["pre", "ibounds"]
    res   = tmpinvi(ibounds = v -> nothing, bounds = (0, nothing),
                    b_row = B_ROW, b_col = B_COL)      # overrides
    @test res.model.bounds === nothing && res.x[1, 1] < 0
    res   = tmpinvi(ibounds = v -> v === nothing ? (0, nothing) : nothing,
                    b_row = B_ROW, b_col = B_COL)      # ival = nothing
    @test isclose(res.x, X_AP_NN)
end

# 3. Pre- and post-estimation hooks
@testset "preestimation receives ival and may change it in place" begin
    # random data: the assertions concern what the hook receives and how
    # ival is copied, which holds for any data
    X    = table(11, 4, 5)
    ival = ival_na(X, 0.5, 12)
    ival[1, 1] = NaN
    orig = copy(ival)
    seen = Any[]
    pre(v) = (push!(seen, copy(v)); v[1, 1] = X[1, 1])  # adds a known cell
    res  = tmpinvi(ival = ival, preestimation = pre, b_row = rowsums(X),
                   b_col = colsums(X), bounds = (0, nothing), update = true)
    @test length(seen) == 1 && isequal(seen[1], ival)
    @test size(model_rows(res.model), 1) == count(!isnan, ival) + 1
    @test res.data[1, 1] == X[1, 1]
    @test isequal(ival, orig)                          # a converted copy
    seen = Any[]
    tmpinvi(preestimation = v -> push!(seen, v), b_row = B_ROW, b_col = B_COL)
    @test length(seen) == 1 && seen[1] === nothing
    @test throws(() -> tmpinvi(preestimation = 1, b_row = B_ROW,
                               b_col = B_COL), "preestimation must be")
end

@testset "postestimation is called for the model or every block" begin
    seen = Any[]
    res  = tmpinvi(b_row = B_ROW, b_col = B_COL, ibounds = (0, nothing),
                   postestimation = m -> push!(seen, (m, nothing)))
    @test length(seen) == 1 && seen[1][1] === res.model
    @test seen[1][1].status["step1"] == "converged"
    @test seen[1][1].rho < TOL && seen[1][1].residual < TOL
    @test findall(seen[1][1].fixed) == [1]
    X    = table(13, 8, 8)       # random data: the hook calls only (any data)
    seen = Any[]
    res  = tmpinvi(b_row = rowsums(X), b_col = colsums(X),
                   ibounds = (0, nothing), reduced = (5, 5),
                   postestimation = (m, i) -> push!(seen, (m, i)))
    @test [s[2] for s in seen] == collect(eachindex(res.model))
    @test all(s[1] === mod for (s, mod) in zip(seen, res.model))
    @test throws(() -> tmpinvi(postestimation = "x", b_row = B_ROW,
                               b_col = B_COL), "postestimation must be")
end

# 4. replace_value and replaced
@testset "replaced cells after symmetrization: x, data and update" begin
    X    = [0.0 2 1; 2 0 3; 1 3 0]
    lohi = Any[(0, nothing) for _ in 1:9]
    lohi[2] = (0, 0.1)                                 # x_12 ≤ 0.1 only
    ival = fill(NaN, 3, 3)
    ival[2, 1] = 2.0                                   # a known mirror cell
    kw   = (b_row = rowsums(X), b_col = colsums(X), ibounds = lohi,
            symmetric = true)
    mask = falses(3, 3)
    mask[1, 2] = mask[2, 1] = true
    res  = tmpinvi(; kw..., ival = ival, update = true)
    ref  = tmpinv(M = eye(9)[4:4, :], b_val = [2.0], b_row = rowsums(X),
                  b_col = colsums(X), bounds = lohi, symmetric = true)
    @test res.replaced == mask == ref.replaced
    @test isequal(res.x, ref.x) && all(isnan, res.x[mask])
    @test isnan(res.data[1, 2]) && res.data[2, 1] == 2
    @test !any(isnan, res.data[.!mask])
    res  = tmpinvi(; kw..., ival = ival, update = true,
                   replace_value = nothing)
    @test !any(res.replaced) && !any(isnan, res.data)
    @test res.x[1, 2] > 0.1 && res.x == permutedims(res.x)
    res  = tmpinvi(; kw..., ival = ival, update = true, replace_value = -1)
    @test res.x[1, 2] == -1 && res.data[1, 2] == -1
end

@testset "replaced cells of non-converged fits" begin
    X    = frozen(FAIL)                                # table(14, 8, 8)
    ival = frozen_ival(FAIL)                           # ival_na(X, 0.5, 15)
    kw = (ival = ival, b_row = rowsums(X), b_col = colsums(X),
          ibounds = (0, nothing), update = true)
    k  = .!isnan.(ival)
    with_mocks(clsp = step1_fails(() -> true)) do
        res = tmpinvi(; kw...)
        @test res.model.status["step1"] == "not converged: test"
        @test all(res.replaced) && all(isnan, res.x)
        @test all(isnan, res.data[.!k])                # missing: replaced
        @test res.data[k] == ival[k]
        @test all(isfinite, res.model.x)               # model kept intact
        res = tmpinvi(; kw..., replace_value = nothing)
        @test !any(res.replaced) && minimum(res.x) >= 0
    end
    calls = Ref(0)
    out   = with_mocks(clsp = step1_fails(() -> (calls[] += 1;
                                                 calls[] % 4 == 2))) do
        warns(() -> tmpinvi(; kw..., reduced = (5, 5)))
    end
    res   = out.value
    mask  = falses(8, 8)
    mask[1:4, 5:8] .= true      # the second block fails in every sweep
    @test calls[] == 4 * res.sweeps
    @test all(occursin("sweep_limit", v)
              for v in filter(v -> startswith(v, "Reduced model"), out.msg))
    @test res.replaced == mask
    @test all(isnan, res.data[mask .& .!k])
    @test !any(isnan, res.data[.!mask])
end

@testset "the result object (internal constructor)" begin
    fit = tmpinv(b_row = [1, 2], b_col = [1, 2])
    r   = TMPinv.TMPinvResult(true, fit.model, [1.0 2; 3 4], falses(2, 2),
                              nothing, nothing, nothing)
    res = TMPinvi._result(r, r.x)
    @test res.x isa Matrix{Float64} && res.replaced isa Matrix{Bool}
    @test size(res.replaced) == (2, 2) && !any(res.replaced)
    @test res.sweeps === nothing
    @test res.converged === nothing && res.check === nothing
    # converged and check (rtmpinvi 3.1.0): copied from tmpinv()
    rep = falses(2, 2)
    rep[1, 1] = true
    r   = TMPinv.TMPinvResult(false, CLSPModel[], [NaN 2; 3 4], rep, 3,
                              false, (change = 0.5, residual = NaN))
    res = TMPinvi._result(r, r.x)
    @test res.replaced[1, 1] && count(res.replaced) == 1
    @test res.converged === false
    @test isequal(res.check, (change = 0.5, residual = NaN))
    @test occursin("3 sweeps, not converged>", repr(MIME"text/plain"(), res))
    r   = TMPinv.TMPinvResult(false, CLSPModel[], [1.0 2; 3 4], falses(2, 2),
                              3, true, (change = 0.5, residual = 0.1))
    res = TMPinvi._result(r, r.x)
    @test occursin("3 sweeps>", repr(MIME"text/plain"(), res))
end

# 5. Reduced model and summary()
@testset "reduced model: options passed through to tmpinv()" begin
    X    = frozen(RED10)          # table(16, 10, 10) .* (1 .- eye(10))
    ival = frozen_ival(RED10)     # ival_na(X, 0.7, 17)
    kn   = known(ival)
    kw   = (b_row = rowsums(X), b_col = colsums(X), reduced = (6, 6))
    ref  = quiet(() -> tmpinv(; kw..., kn..., bounds = (0, nothing),
                              zero_diagonal = "exact"))
    res  = quiet(() -> tmpinvi(; kw..., ival = ival, ibounds = (0, nothing),
                               zero_diagonal = "exact", update = true))
    k    = .!isnan.(ival)
    @test !res.full && length(res.model) == 4
    @test res.x == ref.x && res.sweeps == ref.sweeps
    @test res.converged == ref.converged && isequal(res.check, ref.check)
    @test minimum(res.x) >= 0 && all(diag(res.x) .== 0)
    @test all(converged, res.model)
    @test res.data[k] == ival[k] && res.data[.!k] == res.x[.!k]
    @test tmpinvi(b_row = B_ROW, b_col = B_COL).sweeps === nothing
    out  = warns(() -> tmpinvi(; kw..., ival = ival, sweep_limit = 1))
    @test any(occursin("sweep_limit", v) for v in out.msg)
    @test out.value.sweeps == 1 && out.value.converged === false
    @test throws(() -> tmpinvi(; kw..., sweep_limit = 0), "sweep_limit",
                 TMPinvError)
    @test throws(() -> tmpinvi(b_row = [1, 2, 3], b_col = [2, 2, 2], i = 2,
                               j = 2, reduced = (4, 4)), "Grouped totals",
                 TMPinvError)
end

@testset "a known diagonal cell and its soft zero row are both fitted" begin
    ival = fill(NaN, 2, 2)
    ival[1, 1] = 3.0
    ref  = [1.2 1.1; 1.1 0.6]
    for kw in ((;), (reduced = (3, 3),))
        out = reduced(; ival = ival, b_row = [2, 2], b_col = [2, 2],
                      zero_diagonal = true, kw...)
        @test isclose(out.res.x, ref, 1e-8)
        # the known value and the soft zero row are unmet, while the totals
        # agree: the check of the reduced model warns
        @test length(out.w) == length(kw)
        @test all(occursin("unmet", v) for v in out.w)
    end
end

@testset "repeated rows of M reach a one-block reduced model" begin
    kw = (b_row = [2, 2], b_col = [2, 2], M = eye(4)[[1, 1], :],
          b_val = [3.0, 0.0])
    for r in (1, 3)
        full = tmpinvi(; kw..., r = r)
        out  = reduced(; kw..., r = r, reduced = (3, 3))
        @test isclose(out.res.x, full.x, 1e-8)
        @test abs(out.res.model[1].rho - full.model.rho) < 1e-10
        # the repeated rows conflict, while the totals agree
        @test length(out.w) == 1 && occursin("unmet", out.w[1])
    end
end

@testset "summary() and display of the full and of a block model" begin
    res = tmpinvi(b_row = B_ROW, b_col = B_COL, ibounds = (0, nothing))
    out = summary(res)
    @test out isa CLSPModels.CLSPSummary
    @test occursin("Bounds (x)", repr(MIME"text/plain"(), out))
    s   = repr(MIME"text/plain"(), res)
    @test occursin("<TMPinvi: full model, 3 × 3 table>", s)
    @test occursin("status: step1 = converged, final = optimal", s)
    @test occursin("TMPinviResult(full, 3 × 3)", repr(res))
    X   = frozen(SUMMARY)                              # table(18, 8, 8)
    res = quiet(() -> tmpinvi(b_row = rowsums(X), b_col = colsums(X),
                              reduced = (5, 5)))
    @test summary(res, 4) isa CLSPModels.CLSPSummary
    @test summary(res, 1) isa CLSPModels.CLSPSummary
    @test res.converged
    @test occursin("reduced model, 8 × 8 table, 4 blocks, $(res.sweeps) " *
                   "sweeps>", repr(MIME"text/plain"(), res))
    @test throws(() -> summary(res), "block index")
    for i in (5, 0, 1.5, true, "1", [1], 1 + 0im, NaN, Inf, () -> 0)
        @test throws(() -> summary(res, i), "i must be in 1..4")
    end
end

# 6. Options passed to tmpinv and CLSP, error cases
@testset "options are passed to tmpinv() and CLSP" begin
    X    = frozen(OPTS)                                # table(19, 5, 5)
    ival = frozen_ival(OPTS)                           # ival_na(X, 0.6, 20)
    kn   = known(ival)
    kw   = (b_row = rowsums(X), b_col = colsums(X) .* 1.05)  # inconsistent
    S    = diagm([1, 1, 1, 1, 1, -1, -1, -1, -1, -1])
    for opts in ((zero_diagonal = "exact",), (zero_diagonal = true,),
                 (final = false,), (scale = true,), (r = 2,),
                 (rcond = true,), (alpha = 0,), (alpha = 0.5,),
                 (solver = "CLARABEL",), (tolerance = 1e-10,), (S = S,),
                 (S = S, slack_sign = false))
        res = quiet(() -> tmpinvi(; ival = ival, ibounds = (0, nothing),
                                  kw..., opts...))
        ref = quiet(() -> tmpinv(; kn..., bounds = (0, nothing), kw...,
                                 opts...))
        @test isclose(res.x, ref.x, 1e-10)
        @test res.model.status == ref.model.status
    end
    res  = tmpinvi(; ival = ival, ibounds = (0, nothing),
                   zero_diagonal = "exact", kw...)
    @test all(diag(res.x) .== 0)
    res  = tmpinvi(; ival = ival, ibounds = (0, nothing), final = false, kw...)
    @test res.model.status["final"] == "skipped"
end

@testset "alpha is a single value in [0, 1]" begin
    kw  = (b_row = B_ROW, b_col = B_COL, ibounds = (0, nothing))
    for alpha in ((0, 1), [0.5], 2, -0.1, NaN)
        @test throws(() -> tmpinvi(; kw..., alpha = alpha), "alpha",
                     CLSPError)
    end
    res = tmpinvi(; kw..., alpha = nothing)
    @test res.model.alpha == 1
    @test res.x == tmpinvi(; kw..., alpha = 1).x
    @test tmpinvi(; kw..., alpha = 0.25).model.alpha == 0.25
end

@testset "error cases" begin
    kw = (b_row = B_ROW, b_col = B_COL)
    bad(text, T = TMPinviError; a...) = throws(() -> tmpinvi(; kw..., a...),
                                               text, T)
    @test bad("2D"; ival = [1.0, 2.0])
    @test bad("2D"; ival = fill("a", 3, 3))
    @test bad("2D"; ival = fill(1.0 + 0im, 3, 3))
    @test bad("2D"; ival = fill(true, 3, 3))
    @test bad("inf"; ival = fill(Inf, 3, 3))
    @test bad("Dimensions"; ival = ones(3, 4))
    @test throws(() -> tmpinvi(ival = ones(2, 2), b_row = [1, 1],
                               b_col = [2, 2], i = 2, j = 2), "Dimensions")
    @test bad("length", TMPinvError; ibounds = fill((0, nothing), 8))
    @test bad("low ≤ high", TMPinvError; ibounds = (2, 1))
    @test bad("pair", TMPinvError; ibounds = "x")
    @test bad("pair", TMPinvError; ibounds = v -> fill((0, 1, 2), 9))
    @test bad("zero_diagonal", TMPinvError; zero_diagonal = "yes")
    @test throws(() -> tmpinvi(b_row = B_ROW), "Both", TMPinvError)
    # further keywords are solver attributes of CLSP (the ... of rtmpinvi)
    @test tmpinvi(; kw..., ibounds = (0, nothing),
                  eps_abs = 1e-9).model.status["final"] == "optimal"
    @test bad("update must be true or false"; update = "no")
    err = TMPinviError("message"; code = 7)
    @test sprint(showerror, err) == "TMPinviError: message [Code: 7]"
    @test err.code == 7
    @test TMPinviError().message == "An error occurred in TMPinvi"
end

@testset "complex ibounds throw a TMPinvError (rtmpinv 3.1.0)" begin
    # a complex side threw one of the other bound messages before (e.g. a
    # length mismatch)
    kw = (b_row = B_ROW, b_col = B_COL)
    for ib in ((0, 2 + 7im), [(0, 2 + 7im)], fill((0, 2 + 7im), 9),
               [zeros(9) fill(2 + 7im, 9)])
        @test throws(() -> tmpinvi(; kw..., ibounds = ib),
                     "bounds must be real, not complex.", TMPinvError)
        @test throws(() -> tmpinvi(; kw..., ibounds = v -> ib),
                     "bounds must be real, not complex.", TMPinvError)
    end
end

@testset "i and j must be positive whole numbers" begin
    ival = fill(NaN, 2, 2)
    for v in (1.9, 0, NaN)
        @test throws(() -> tmpinvi(ival = ival, b_row = [2, 2],
                                   b_col = [2, 2], i = v),
                     "i must be a positive whole number")
        @test throws(() -> tmpinvi(ival = ival, b_row = [2, 2],
                                   b_col = [2, 2], j = v),
                     "j must be a positive whole number")
    end
    @test throws(() -> tmpinvi(b_row = [2, 2], b_col = [2, 2], i = 1.9),
                 "i must be a positive whole number", TMPinvError)
end

@testset "empty ibounds are rejected" begin
    ival = fill(NaN, 2, 2)
    for bd in (Any[], Float64[], zeros(0, 2))
        @test throws(() -> tmpinvi(ival = ival, ibounds = bd, b_row = [2, 2],
                                   b_col = [2, 2]),
                     "Bounds length 0", TMPinvError)
        @test throws(() -> tmpinvi(ival = ival, ibounds = v -> bd,
                                   b_row = [2, 2], b_col = [2, 2]),
                     "Bounds length 0", TMPinvError)
    end
end

@testset "M holds only the identity rows of the observed cells" begin
    # the full identity of size (m p) × (m p) is never built (800 MB for a
    # 100 × 100 table, 65 GB for 300 × 300)
    seen = Ref{Any}(nothing)
    ival = fill(NaN, 300, 300)
    ival[8, 12]  = 2.0
    ival[300, 1] = 3.0
    @test with_mocks(clsp = (; kw...) -> (seen[] = kw;
                                          error("stop after capture"))) do
        throws(() -> tmpinvi(ival = ival, b_row = ones(300),
                             b_col = ones(300)),
               "stop after capture", ErrorException)
    end
    M = seen[][:M]
    @test size(M) == (2, 90000)
    @test findall(!iszero, M[1, :]) == [7 * 300 + 12]  # row-major
    @test findall(!iszero, M[2, :]) == [299 * 300 + 1]
    @test sum(M) == 2
    @test seen[][:b][end-1:end] == [2.0, 3.0]
end

@testset "ival fit equals tmpinv with explicit selection rows" begin
    ival = fill(NaN, 3, 3)
    ival[1, 1] = X_AP[1, 1]
    ival[2, 3] = X_AP[2, 3]
    idx  = findall(!isnan, vecr(ival))
    ref  = tmpinv(b_row = B_ROW, b_col = B_COL, M = eye(9)[idx, :],
                  b_val = vecr(ival)[idx])
    @test tmpinvi(ival = ival, b_row = B_ROW, b_col = B_COL).x == ref.x
end

@testset "update must be true or false" begin
    for u in ("no", "yes", 2, nothing, [true])
        @test throws(() -> tmpinvi(ival = fill(NaN, 2, 2), b_row = [1, 3],
                                   b_col = [3, 1], update = u),
                     "update must be true or false")
    end
    fit = tmpinvi(ival = fill(NaN, 2, 2), b_row = [1, 2], b_col = [1, 2],
                  ibounds = v -> (0, Inf), update = 1)
    @test all(fit.x .>= 0) && fit.data == fit.x
end

@testset "totals shape, huge groups and zero_diagonal" begin
    @test throws(() -> tmpinvi(b_row = zeros(2, 2, 2), b_col = [0, 0]),
                 "b_row must be a vector", TMPinvError)
    @test throws(() -> tmpinvi(b_row = [1, 2], b_col = [1, 2], i = 1e300),
                 "i and j are too large", TMPinvError)
    @test throws(() -> tmpinvi(b_row = [1, 2], b_col = [1, 2],
                               zero_diagonal = [true, false]),
                 "zero_diagonal must be true, false", TMPinvError)
    @test throws(() -> tmpinvi(ival = fill(NaN, 2, 2), b_row = [1, 2],
                               b_col = [1, 2], i = 1e300),
                 "Dimensions of ival and the table")
end

@testset "the dimensions of ival are checked for totals of any shape" begin
    # pytmpinvi 5.0.1: totals given as one-row or one-column arrays were
    # counted by their rows, so that a 1 × 4 ival passed the check for a
    # 2 × 2 table; length() counts the entries of such a matrix
    ival = [NaN 0.5 NaN NaN]
    for (br, bc) in (([1, 2], [1.5, 1.5]), ([1 2], [1.5 1.5]),
                     (reshape([1, 2], 2, 1), reshape([1.5, 1.5], 2, 1)))
        @test throws(() -> tmpinvi(ival = ival, b_row = br, b_col = bc,
                                   bounds = (0, nothing)),
                     "Dimensions of ival")
        ok = tmpinvi(ival = permutedims(reshape(vec(ival), 2, 2)),
                     b_row = br, b_col = bc, bounds = (0, nothing))
        @test isclose(ok.x, [0.5 0.5; 1.0 1.0])
    end
end

@testset "nothing tolerance and no slack columns" begin
    ref = tmpinvi(b_row = [1, 2], b_col = [1, 2])
    for kw in ((tolerance = nothing,), (S = zeros(4, 0),))
        out = warns(() -> tmpinvi(; b_row = [1, 2], b_col = [1, 2], kw...))
        @test isempty(out.msg)
        @test out.value.x == ref.x && !any(out.value.replaced)
        @test occursin("full model", repr(MIME"text/plain"(), out.value))
    end
end

@testset "reduced checks and callbacks that cannot take their arguments" begin
    kw = (b_row = [1, 2], b_col = [1, 2])
    @test throws(() -> tmpinvi(; kw..., reduced = (3.9, 3)),
                 "reduced must be a pair of whole numbers", TMPinvError)
    @test throws(() -> tmpinvi(; kw..., reduced = (3, 3),
                               sweep_limit = () -> 3),
                 "sweep_limit must be a positive whole number", TMPinvError)
    for (cb, text) in (((preestimation = () -> nothing,),
                        "preestimation must accept one argument (ival)"),
                       ((ibounds = () -> nothing,),
                        "ibounds must accept one argument (ival)"),
                       ((postestimation = () -> nothing,),
                        "postestimation must accept one argument (model)"),
                       ((postestimation = m -> nothing, reduced = (3, 3)),
                        "postestimation must accept two arguments (model, i)"))
        @test throws(() -> tmpinvi(; kw..., cb...), text)
    end
    # accepted, also with optional arguments that are not used
    for cb in ((preestimation = (v...) -> nothing,),
               (preestimation = (v, w = 0) -> nothing,),
               (ibounds = (v, w = 0) -> (0, nothing),),
               (postestimation = (m, i) -> nothing, reduced = (3, 3)),
               (postestimation = (m, i = 0) -> nothing,))
        @test all(isfinite, tmpinvi(; kw..., cb...).x)
    end
    @test throws(() -> tmpinvi(; kw...,
                               preestimation = v -> error("user error")),
                 "user error", ErrorException)          # passed on
end

@testset "bounded Ridge" begin
    m = tmpinvi(b_row = [1, 2], b_col = [1, 2],
                bounds = [(0, 0.1), (0, Inf), (0, Inf), (0, Inf)], alpha = 1)
    @test m.model.status["final"] == "optimal"
    @test isapprox(m.x, [0.1 0.9; 0.9 1.1]; atol = 1e-8)
end

@testset "a genuine small singular value of the free set" begin
    M = zeros(1, 9); M[1] = 2.0^-27; M[9] = 1.0
    lohi = [k in (1, 2, 4, 5) ? (nothing, nothing) : (0.0, 0.0) for k in 1:9]
    r = quiet(() -> tmpinvi(b_row = [1.0, 0.0, 0.0], b_col = [1.0, 0.0, 0.0],
                            M = M, b_val = [1.0], ibounds = lohi))
    @test r.model.residual <= 1e-6
    u = 1e-12                                          # Step 1, tiny units
    r = quiet(() -> tmpinvi(b_row = [u, 0.0, 0.0], b_col = [u, 0.0, 0.0],
                            M = M, b_val = [u], ibounds = lohi,
                            final = false))
    @test r.model.residual / u <= 1e-6
end

# 7. Stopping rule and check of the reduced model (rtmpinvi 3.1.0)
@testset "reduced model: the sweeps stop for cells of mixed scales" begin
    # diag(1e8, 1, 1, 1), every diagonal cell known: the sweeps stopped (at
    # tolerance·max|x|) far from the fit on the unit diagonal, without a
    # warning
    ival   = [i == j ? D8[i, j] : NaN for i in 1:4, j in 1:4]
    sweeps = Int[]
    for ib in ((0, nothing), (0, 2e8))
        out = reduced(ival = ival, ibounds = ib, update = true,
                      b_row = rowsums(D8), b_col = colsums(D8),
                      reduced = (3, 3))
        res = out.res
        @test all(abs.(diag(res.x) .- diag(D8)) .<= 1e-6 .* diag(D8))
        @test isempty(out.w)
        @test res.converged === true
        @test res.check.change <= 1 && res.check.residual <= 1
        @test isclose(res.data, D8, 1e-6)
        push!(sweeps, res.sweeps)
    end
    @test sweeps == [27, 27]                           # as in rtmpinvi
    res = tmpinvi(ival = ival, b_row = rowsums(D8), b_col = colsums(D8))
    @test res.converged === nothing && res.check === nothing  # full model
    # the same sweeps in units of 1e-9 and 1e6; above 1.3e154, the squared
    # norm of the totals overflowed (pytmpinv: one sweep, 25% off)
    for u in (1e-9, 1e6, 1e160)
        out = reduced(ival = ival .* u, ibounds = (0, nothing),
                      b_row = rowsums(D8) .* u, b_col = colsums(D8) .* u,
                      reduced = (3, 3))
        @test isempty(out.w)
        @test out.res.converged === true && out.res.sweeps > 1
        @test all(abs.(diag(out.res.x) .- diag(D8) .* u) .<=
                  1e-6 .* diag(D8) .* u)
        u == 1e160 || @test out.res.sweeps == sweeps[1]
    end
    # the limit warning: converged = false, change > 1
    out = reduced(ival = ival, ibounds = (0, nothing), b_row = rowsums(D8),
                  b_col = colsums(D8), reduced = (3, 3), sweep_limit = 26)
    @test out.res.converged === false && out.res.check.change > 1
    @test length(out.w) == 1 && occursin("sweep_limit", out.w[1])
    @test occursin("not converged>", repr(MIME"text/plain"(), out.res))
end

@testset "reduced model: a zero table and zero rows" begin
    out = reduced(b_row = zeros(4), b_col = zeros(4), ibounds = (0, nothing),
                  reduced = (3, 3))
    @test out.res.sweeps == 1 && out.res.converged === true
    @test isempty(out.w)
    @test out.res.check == (change = 0.0, residual = 0.0)
    @test all(out.res.x .== 0)
    # a zero row and column (cells ≥ 0): a false warning on 6 of 20
    # consistent tables (pytmpinv)
    for t in ZERO_ROWS                                 # seeds 5004:5008
        X   = frozen(t)
        @test all(X[1:3, 1:3] .== 0) && any(rowsums(X) .== 0)
        out = reduced(ival = frozen_ival(t), b_row = rowsums(X),
                      b_col = colsums(X), ibounds = (0, nothing),
                      reduced = (4, 4))
        @test isempty(out.w) && out.res.converged === true
        @test out.res.check.residual <= 1
        @test sum(out.res.x[rowsums(X) .== 0, :]) < 1e-11
        @test isclose(rowsums(out.res.x), rowsums(X), 1e-8)
    end
end

@testset "reduced model: the check policy and replaced cells" begin
    # totals that disagree: no warning, settled (converged)
    for t in DISAGREE                                  # seeds 13011:13015
        X    = frozen(t)
        ival = frozen_ival(t)
        kw   = (ival = ival, b_row = rowsums(X), ibounds = (0, nothing),
                b_col = t.b_col)
        out  = reduced(; kw..., reduced = (4, 4))
        @test isempty(out.w) && out.res.converged === true
        @test out.res.check.residual > 1
        k    = .!isnan.(ival)
        fit(x) = vcat(rowsums(x), colsums(x), x[k])
        @test isclose(fit(out.res.x), fit(quiet(() -> tmpinvi(; kw...)).x),
                      1e-6)
    end
    # a known value that conflicts with totals that agree: warned
    ival = fill(NaN, 3, 3)
    ival[1, 1] = 3.0
    out  = reduced(ival = ival, b_row = fill(2, 3), b_col = fill(2, 3),
                   ibounds = (0, nothing), reduced = (3, 3))
    @test out.res.converged === true
    @test length(out.w) == 1 && occursin("unmet", out.w[1])
    @test out.res.check.residual > 1
    # a block fit that did not converge in the last sweep: its cells are
    # replaced and the result is not converged (copied from tmpinv())
    X     = frozen(FAIL_RED)                           # table(14, 8, 8)
    calls = Ref(0)
    res   = with_mocks(clsp = step1_fails(() -> (calls[] += 1;
                                                 calls[] % 4 == 2))) do
        reduced(ival = frozen_ival(FAIL_RED), b_row = rowsums(X),
                b_col = colsums(X), ibounds = (0, nothing),
                reduced = (5, 5)).res
    end
    @test any(res.replaced)
    @test res.converged === false
    @test isnan(res.check.residual)
    @test res.check.change <= 1
end

@testset "converged and check survive the interactive machinery" begin
    # tmpinvi() with ival, a function ibounds, both hooks and update returns
    # the converged and check of tmpinv() with the equivalent M, b_val and
    # bounds
    for (t, rd) in zip(INTERACT, ((4, 4), (5, 5), (4, 6)))  # seeds 21:23
        X    = frozen(t)
        ival = frozen_ival(t)
        kw   = (b_row = rowsums(X), b_col = colsums(X) .* 1.01, reduced = rd)
        ref  = quiet(() -> tmpinv(; kw..., known(ival)...,
                                  bounds = (0, maximum(X))))
        nblk = Ref(0)
        res  = quiet(() -> tmpinvi(; kw..., ival = ival,
                                   ibounds = v -> (0, maximum(X)),
                                   preestimation = v -> nothing,
                                   postestimation = (m, i) -> (nblk[] += 1),
                                   update = true))
        @test nblk[] == length(res.model)
        @test isequal(res.x, ref.x) && !any(isnan, res.x)
        @test res.sweeps == ref.sweeps
        @test res.converged === ref.converged
        @test isequal(res.check, ref.check)
        @test res.check isa NamedTuple{(:change, :residual)}
    end
    # converged = false at sweep_limit, and check with NaN after a
    # replacement, are kept as well
    X   = frozen(RED8)                                 # table(24, 8, 8)
    kw  = (b_row = rowsums(X), b_col = colsums(X), reduced = (4, 4),
           sweep_limit = 1)
    ref = quiet(() -> tmpinv(; kw..., bounds = (0, nothing)))
    res = quiet(() -> tmpinvi(; kw..., ival = fill(NaN, 8, 8),
                              ibounds = (0, nothing), update = true))
    @test ref.converged === false && res.converged === false
    @test isequal(res.check, ref.check)
end

end
