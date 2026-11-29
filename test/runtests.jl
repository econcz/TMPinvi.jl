using TMPinvi
using CLSP
using Logging
using Test

rowmajor(x) = vec(permutedims(x))

@testset "TMPinvi.jl" begin

@testset "prior information and update (pytmpinvi 5.0.0 reference)" begin
    ival = [missing 2.0 missing; 1.0 missing missing; missing missing 3.0]
    r = tmpinvi(ival = ival, b_row = [6, 5, 6], b_col = [3, 6, 8],
                ibounds = (0, nothing), update = true)
    x = [1.1666666666666634, 2.0000000000000004, 2.8333333333333344,
         0.999999999999999, 1.83333333333333, 2.166666666666666,
         0.8333333333333347, 2.1666666666666665, 2.999999999999998]
    @test maximum(abs.(rowmajor(r.x) .- x)) < 1e-9
    @test r.data[1, 2] == 2.0 && r.data[2, 1] == 1.0 && r.data[3, 3] == 3.0
    @test r.data[1, 1] == r.x[1, 1]
    # NaN marks a missing cell as well; without update, data = x
    n = tmpinvi(ival = [NaN 2.0 NaN; 1.0 NaN NaN; NaN NaN 3.0],
                b_row = [6, 5, 6], b_col = [3, 6, 8], ibounds = (0, nothing))
    @test n.x ≈ r.x && n.data == n.x
    # a table without known cells: no prior information
    e = tmpinvi(ival = fill(NaN, 3, 3), b_row = [6, 5, 6], b_col = [3, 6, 8])
    @test e.model.C_idx == (6, 9) && size(e.model.A, 1) == 6
end

@testset "dynamic bounds and hooks" begin
    ival  = [missing 2.0 missing; 1.0 missing missing; missing missing 3.0]
    # (a) a function of ival: the known cells are fixed
    fix(iv) = [ismissing(v) || isnan(v) ? (0, nothing) : (v, v)
               for v in rowmajor(iv)]
    a = tmpinvi(ival = ival, ibounds = fix, b_row = [6, 5, 6],
                b_col = [3, 6, 8])
    @test a.x[1, 2] ≈ 2 && a.x[2, 1] ≈ 1 && a.x[3, 3] ≈ 3
    # (b) a vector filled in place by preestimation
    lohi = Any[]
    pre(iv) = append!(lohi, fix(iv))
    b = tmpinvi(ival = ival, ibounds = lohi, preestimation = pre,
                b_row = [6, 5, 6], b_col = [3, 6, 8])
    @test b.x ≈ a.x
    # postestimation: the model (full) or (model_i, i) for each block
    seen = Any[]
    tmpinvi(ival = ival, b_row = [6, 5, 6], b_col = [3, 6, 8],
            postestimation = m -> push!(seen, m.status["final"]))
    @test seen == ["optimal"]
    idx = Int[]
    r = tmpinvi(b_row = [4, 5, 6, 5], b_col = [5, 5, 5, 5],
                ibounds = (0, nothing), reduced = (3, 3),
                postestimation = (m, i) -> push!(idx, i))
    @test idx == [1, 2, 3, 4] && summary(r, 1)["nrmse"] isa Float64
end

@testset "errors" begin
    @test_throws TMPinviError tmpinvi(ival = [1.0 Inf; 1.0 1.0],
                                      b_row = [1, 2], b_col = [1, 2])
    @test_throws TMPinviError tmpinvi(ival = [1.0, 2.0], b_row = [1, 2],
                                      b_col = [1, 2])
    @test_throws TMPinviError tmpinvi(ival = ones(3, 3), b_row = [1, 2],
                                      b_col = [1, 2])
    @test_throws TMPinviError tmpinvi(ival = ones(2, 2), b_row = [1, 2],
                                      b_col = [1, 2], update = "yes")
    @test_throws TMPinviError tmpinvi(b_row = [1, 2], b_col = [1, 2],
                                      preestimation = () -> nothing)
    @test_throws TMPinviError tmpinvi(b_row = [1, 2], b_col = [1, 2],
                                      postestimation = (m, i) -> nothing)
    @test_throws TMPinviError tmpinvi(b_row = [1, 2], b_col = [1, 2],
                                      ibounds = () -> (0, 1))
    @test_throws TMPinviError tmpinvi(ival = fill(NaN, 2, 2),
                                      b_row = [1.0, 2.0],
                                      b_col = [1.0, 2.0], i = 1e30)
end

@testset "a genuine small singular value of the free set" begin
    M = zeros(1, 9); M[1] = 2.0^-27; M[9] = 1.0
    lohi = [k in (1, 2, 4, 5) ? (nothing, nothing) : (0.0, 0.0) for k in 1:9]
    r = with_logger(NullLogger()) do
        tmpinvi(b_row = [1.0, 0.0, 0.0], b_col = [1.0, 0.0, 0.0], M = M,
                b_val = [1.0], ibounds = lohi)
    end
    @test r.model.residual <= 1e-6
    # Step 1 in tiny units
    u = 1e-12
    r = with_logger(NullLogger()) do
        tmpinvi(b_row = [u, 0.0, 0.0], b_col = [u, 0.0, 0.0], M = M,
                b_val = [u], ibounds = lohi, final = false)
    end
    @test r.model.residual / u <= 1e-6
end

end
