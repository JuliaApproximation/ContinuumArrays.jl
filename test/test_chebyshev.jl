using ContinuumArrays, LinearAlgebra, QuasiArrays, ArrayLayouts, Base64, LazyArrays, InfiniteArrays, BlockArrays, Test
using FastTransforms
import ContinuumArrays: Basis, Weight, Map, LazyQuasiArrayStyle, TransformFactorization,
                        ExpansionLayout, checkpoints, MappedBasisLayout, MappedWeightedBasisLayout,
                        SubWeightedBasisLayout, WeightedBasisLayout, WeightLayout, basis, grammatrix, plotgrid

using IntervalSets: AbstractInterval
"""
This is a simple implementation of Chebyshev for testing. Use ClassicalOrthogonalPolynomials
    for the real implementation.
"""
struct Chebyshev <: Basis{Float64}
    n::Int
end

struct ChebyshevWeight <: Weight{Float64} end

struct NoIsRealBasis <: Basis{ComplexF64} end # does not overload isreal

Base.:(==)(::Chebyshev, ::Chebyshev) = true
Base.:(==)(::ChebyshevWeight, ::ChebyshevWeight) = true
Base.axes(T::Chebyshev) = (Inclusion(-1..1), Base.OneTo(T.n))
ContinuumArrays.grid(T::Chebyshev, ::Integer) = chebyshevpoints(Float64, T.n, Val(1))
Base.axes(T::ChebyshevWeight) = (Inclusion(-1..1),)

Base.getindex(::Chebyshev, x::Float64, n::Int) = cos((n-1)*acos(x))
Base.getindex(::ChebyshevWeight, x::Float64) = 1/sqrt(1-x^2)
Base.getindex(w::ChebyshevWeight, ::Inclusion) = w # TODO: make automatic

ContinuumArrays.plan_transform(L::Chebyshev, szs::NTuple{N,Int}, dims=1:N) where N = plan_chebyshevtransform(Array{eltype(L)}(undef, szs...), dims)
ContinuumArrays.basis_axes(::Inclusion{<:Any,<:AbstractInterval}, v) = Chebyshev(100)
function ContinuumArrays._sum(T::Chebyshev, dims)
    n = 2:size(T,2)-1
    [2; 0; @. ((1/(n+1) - 1/(n-1)) - ((-1)^(n+1)/(n+1) - (-1)^(n-1)/(n-1)))/2]'
end

Base.diff(T::Chebyshev, order...; dims=1) = T # not correct but just checks expansion works

# This is wrong but just for tests
QuasiArrays.layout_broadcasted(::Tuple{ExpansionLayout,Any}, ::typeof(*), a::ApplyQuasiVector{<:Any,typeof(*),<:Tuple{Chebyshev,Any}}, b::Chebyshev) = b * Matrix(I, 5, 5)
# Also wrong: returns an operator, which is not a strided matrix, as for banded multiplication matrices
QuasiArrays.layout_broadcasted(::Tuple{ExpansionLayout,Any}, ::typeof(*), a::ApplyQuasiVector{<:Any,typeof(*),<:Tuple{Chebyshev,AbstractVector{Int}}}, b::Chebyshev) = b * Diagonal(ones(5))

# Not real root finding: a predicate whose "roots" are prescribed, for testing findfirst/findlast via findall_layout
struct PrescribedRoots <: Function
    roots::Vector{Float64}
end
ContinuumArrays.findall_layout(::ExpansionLayout, f::PrescribedRoots, v; kwds...) = f.roots

function ContinuumArrays.grammatrix(A::Chebyshev)
    m = size(A,2)
    T = eltype(A)
    f = (k,j) -> isodd(j-k) ? zero(T) : -(((1 + (-1)^(j + k))*(-1 + j^2 + k^2))/(j^4 + (-1 + k^2)^2 - 2j^2*(1 + k^2)))
    f.(0:m-1, (0:m-1)')
end


struct QuadraticMap{T} <: Map{T} end
struct InvQuadraticMap{T} <: Map{T} end

QuadraticMap() = QuadraticMap{Float64}()
InvQuadraticMap() = InvQuadraticMap{Float64}()

Base.getindex(::QuadraticMap, r::Number) = 2r^2-1
Base.axes(::QuadraticMap{T}) where T = (Inclusion(0..1),)
Base.axes(::InvQuadraticMap{T}) where T = (Inclusion(-1..1),)
Base.getindex(d::InvQuadraticMap, x::Number) = sqrt((x+1)/2)
ContinuumArrays.invmap(::QuadraticMap{T}) where T = InvQuadraticMap{T}()
ContinuumArrays.invmap(::InvQuadraticMap{T}) where T = QuadraticMap{T}()

struct InfMap{T} <: Map{T}
    s
end
struct InvInfMap{T} <: Map{T}
    s
end

InfMap(s=1) = InfMap{Float64}(s)
InvInfMap(s=1) = InvInfMap{Float64}(s)

Base.getindex(m::InfMap, r::Number) = 1-2/(m.s * r+1)
Base.axes(m::InfMap{T}) where T = (Inclusion(m.s * (0..Inf)),)
Base.axes(::InvInfMap{T}) where T = (Inclusion(-1..1),)
Base.getindex(m::InvInfMap, x::Number) = m.s*( 2/(1-x) - 1)
ContinuumArrays.invmap(m::InfMap{T}) where T = InvInfMap{T}(m.s)
ContinuumArrays.invmap(m::InvInfMap{T}) where T = InfMap{T}(m.s)

struct BiInfMap{T} <: Map{T} end
struct InvBiInfMap{T} <: Map{T} end

BiInfMap() = BiInfMap{Float64}()
InvBiInfMap() = InvBiInfMap{Float64}()

Base.getindex(m::BiInfMap, y::Number) = iszero(y) ? y : (-1 + sqrt(1 + 4y^2))/(2y)
Base.axes(m::BiInfMap{T}) where T = (Inclusion(-Inf..Inf),)
Base.axes(::InvBiInfMap{T}) where T = (Inclusion(-1..1),)
Base.getindex(m::InvBiInfMap, x::Number) = x/(1-x^2)
ContinuumArrays.invmap(m::BiInfMap{T}) where T = InvBiInfMap{T}()
ContinuumArrays.invmap(m::InvBiInfMap{T}) where T = BiInfMap{T}()


struct FooDomain end

struct FooBasis  <: Basis{Float64} end
Base.axes(::FooBasis) = (Inclusion(-1..1), Base.OneTo(5))
Base.:(==)(::FooBasis, ::FooBasis) = true

"""
Infinite-dimensional Chebyshev for testing _sub_factorize with infinite parent.
"""
struct InfChebyshev <: Basis{Float64} end
Base.axes(::InfChebyshev) = (Inclusion(-1..1), Base.oneto(∞))
Base.:(==)(::InfChebyshev, ::InfChebyshev) = true
Base.getindex(::InfChebyshev, x::Float64, n::Int) = cos((n-1)*acos(x))
ContinuumArrays.grid(::InfChebyshev, n::Integer) = chebyshevpoints(Float64, n, Val(1))
ContinuumArrays.plan_transform(::InfChebyshev, szs::NTuple{N,Int}, dims=1:N) where N = plan_chebyshevtransform(Array{Float64}(undef, szs...), dims)

# Stand-in for an adaptive transform (as in ClassicalOrthogonalPolynomials.jl): Q \ (P \ F)',
# which arises from P \ F / Q', is computed by truncating to 5 coefficients in each variable.
# The inference barrier stops other tests from inferring this body, which otherwise takes minutes.
function ContinuumArrays.transform_ldiv_size(::Tuple{Any,ContinuumArrays.InfiniteCardinal{0}}, ::InfChebyshev,
        L::QuasiArrays.QuasiAdjoint{<:Any,<:ApplyQuasiMatrix{<:Any,typeof(\),<:Tuple{InfChebyshev,Any}}})
    _, F = LazyArrays.arguments(parent(L))
    LazyArrays.pad((Base.inferencebarrier(Chebyshev(5)) \ F / Chebyshev(5)')', ∞, ∞)
end


"""
Blocked Infinite-dimensional Chebyshev for testing _sub_factorize with blocks.
"""
struct InfBlockedChebyshev <: Basis{Float64} end
Base.axes(::InfBlockedChebyshev) = (Inclusion(-1..1), blockedrange(Ones{Int}(∞)))
Base.:(==)(::InfBlockedChebyshev, ::InfBlockedChebyshev) = true
Base.getindex(::InfBlockedChebyshev, x::Float64, n::Int) = cos((n-1)*acos(x))
ContinuumArrays.grid(::InfBlockedChebyshev, n::Integer) = chebyshevpoints(Float64, n, Val(1))
# ContinuumArrays.plan_transform(::InfBlockedChebyshev, szs::NTuple{N,Int}, dims=1:N) where N = ApplyPlan(f -> Blockedplan_chebyshevtransform(Array{Float64}(undef, szs...), dims)


@testset "Chebyshev" begin
    T = Chebyshev(5)
    w = ChebyshevWeight()
    wT = w .* T
    x = axes(T,1)

    @testset "basics" begin
        F = factorize(T)
        g = grid(F)
        @test T \ exp.(x) == F \ exp.(x) == chebyshevtransform(exp.(g), Val(1))
        @test all(checkpoints(T) .∈ Ref(axes(T,1)))

        @test T \ [exp.(x) cos.(x)] ≈ [F \ exp.(x) F \ cos.(x)]

        Q = Chebyshev(3)
        K = [1 + 2x - y + 3x*y for x in -1..1, y in -1..1]
        @test T \ K / Q' ≈ [1 -1 0; 2 3 0; zeros(3,3)]

        # transforms of values on the grid
        @test transform(T, exp.(g)) ≈ transform(T, exp) ≈ T \ exp.(x)
        @test transform(T, [exp.(g) cos.(g)], 1) ≈ T \ [exp.(x) cos.(x)]
        @test transform(T, exp.(g .+ 2g')) ≈ T \ [exp(x + 2y) for x in -1..1, y in -1..1] / T'

        # values on the grid from coefficients
        c = transform(T, exp)
        @test itransform(T, c) ≈ T[g,:] * c ≈ exp.(g)
        @test plan_itransform(T, c) \ exp.(g) ≈ c
        @test itransform(T, [c 2c], 1) ≈ [exp.(g) 2exp.(g)]
        X = randn(5, 2, 5)
        @test transform(T, itransform(T, X, (1,3)), (1,3)) ≈ X
    end

    @testset "Weighted" begin
        @test MemoryLayout(w) isa WeightLayout
        @test MemoryLayout(w[Inclusion(0..1)]) isa WeightLayout

        @test wT == wT

        wT2 = w .* T[:,2:4]
        wT3 = wT[:,2:4]
        @test MemoryLayout(wT) isa WeightedBasisLayout
        @test MemoryLayout(wT2) isa WeightedBasisLayout
        @test MemoryLayout(wT3) isa SubWeightedBasisLayout
        @test grid(wT) == grid(wT2) == grid(wT3) == grid(T)

        @test ContinuumArrays.unweighted(wT) ≡ T
        @test ContinuumArrays.unweighted(wT2) ≡ T[:,2:4]
        @test ContinuumArrays.unweighted(wT3) ≡ T[:,2:4]

        @test ContinuumArrays.weight(wT) ≡ ContinuumArrays.weight(wT2) ≡ ContinuumArrays.weight(wT3) ≡ w

        @test wT \ @.(exp(x) / sqrt(1-x^2)) ≈ T \ exp.(x)

        @test wT \ w ≈ [1; zeros(4)]
        K = [(1 + x*y)/sqrt(1-x^2) for x in -1..1, y in -1..1]
        @test wT \ K / T' ≈ Diagonal([1, 1, 0, 0, 0])

        @test (x .* wT)[0.1,:] ≈ 0.1 * wT[0.1,:]

        a = wT / wT \ @.(exp(x) / sqrt(1-x^2))
        @test wT \ (a .* T) == I # fake multiplication matrix

        # f .* wT == wT * M when f .* T == T * M
        f = T * [1.0; 2; zeros(3)]
        @test f .* wT isa ApplyQuasiMatrix
        @test wT \ (f .* wT) == I # fake multiplication matrix
        @test (a .* wT)[0.1,:] ≈ w[0.1] * wT[0.1,:] # fake multiplication matrix
        # also when M is an operator rather than strided
        fi = T * [1; 2; zeros(Int, 3)]
        @test fi .* T isa ApplyQuasiMatrix{<:Any,typeof(*),<:Tuple{Chebyshev,Diagonal}}
        @test fi .* wT isa ApplyQuasiMatrix
        @test wT \ (fi .* wT) == I # fake multiplication matrix
        # otherwise the broadcast is lazy
        @test f .* wT2 isa BroadcastQuasiMatrix
        @test (f .* wT2)[0.1,:] ≈ f[0.1] * wT2[0.1,:]
        # vector-valued f does not commute with the weight so the broadcast is lazy
        g = T * [[1.0,2], [3.0,4], zeros(2), zeros(2), zeros(2)]
        @test g .* wT isa BroadcastQuasiMatrix
        @test (g .* wT)[0.1,2] ≈ g[0.1] * wT[0.1,2]
    end
    @testset "Mapped" begin
        y = affine(0..1, x)

        @test summary(T[y,:]) == "Chebyshev affine mapped to $(0..1)"
        @test stringmime("text/plain", T[y,:]) == "Chebyshev(5) affine mapped to $(0..1)"
        @test MemoryLayout(wT[y,:]) isa MappedWeightedBasisLayout
        @test MemoryLayout(w[y] .* T[y,:]) isa MappedWeightedBasisLayout
        @test wT[y,:][[0.1,0.2],1:5] == (w[y] .* T[y,:])[[0.1,0.2],1:5] == (w .* T[:,1:5])[y,:][[0.1,0.2],:]
        @test MemoryLayout(wT[y,1:3]) isa MappedWeightedBasisLayout
        @test MemoryLayout(wT[y,1:3][:,1:2]) isa MappedWeightedBasisLayout
        @test wT[y,1:3][[0.1,0.2],1:2] == wT[y[[0.1,0.2]],1:2]

        @test T[y,:]'T[y,:] ≈ grammatrix(T[y,:]) ≈ (T'T)/2
        @test transform(T[y,:], exp.(grid(T[y,:]))) ≈ transform(T[y,:], exp)
        @test itransform(T[y,:], transform(T[y,:], exp)) ≈ exp.(grid(T[y,:]))
        @test plan_itransform(T[y,:], (5,5)) * Matrix(I,5,5) ≈ T[grid(T),:] * T[grid(T),:]'

        @testset "QuadraticMap" begin
            m = QuadraticMap()
            mi = InvQuadraticMap()
            @test 0.1 ∈ m
            @test -0.1 ∈ m
            @test 2 ∉ m
            @test 0.1 ∈ mi
            @test -0.1 ∉ mi

            @test m[findfirst(isequal(0.1), m)] ≈ 0.1
            @test m[findlast(isequal(0.1), m)] ≈ 0.1
            @test m[findall(isequal(0.1), m)] ≈ [0.1]

            @test m[Inclusion(0..1)] ≡ m
            @test_throws BoundsError m[Inclusion(-1..1)]
            T = Chebyshev(5)
            M = T[m,:]
            @test MemoryLayout(M) isa MappedBasisLayout
            @test MemoryLayout(M[:,1:3]) isa MappedBasisLayout
            @test M[0.1,:] ≈ T[2*0.1^2-1,:]
            x = axes(M,1)
            @test x == Inclusion(0..1)
            @test M \ exp.(x) ≈ T \ exp.(sqrt.((axes(T,1) .+ 1)/2))
        end

        @testset "InvMap" begin
            m = InfMap()
            mi = InvInfMap()
            @test 0.1 ∈ m
            @test -0.1 ∈ m
            @test 2 ∉ m
            @test 2 ∈ mi
            @test 0.1 ∈ mi
            @test -0.1 ∉ mi

            @test m[findfirst(isequal(0.1), m)] ≈ 0.1
            @test m[findlast(isequal(0.1), m)] ≈ 0.1
            @test m[findall(isequal(0.1), m)] ≈ [0.1]

            @test m[Inclusion(0..Inf)] ≡ m
            @test_throws BoundsError m[Inclusion(-1..1)]
            T = Chebyshev(5)
            M = T[m,:]
            @test MemoryLayout(M) isa MappedBasisLayout
            @test MemoryLayout(M[:,1:3]) isa MappedBasisLayout
            @test M[0.1,:] ≈ T[1-2/(0.1+1),:]
            x = axes(M,1)
            @test x == Inclusion(0..Inf)
            @test M \ exp.(-x) ≈ T \ exp.(-(2 ./ (1 .- axes(T,1)) .- 1))

            f = M/M\(1 .- exp.(-x))
            @test f[0.1] ≈ 1 - exp(-0.1) atol=1E-2

            @test f[searchsortedfirst(f, 0.5)] ≈ 0.5

            M = T[InfMap(-1),:]
            @test axes(M,1) == Inclusion(-Inf .. 0)
            x = axes(M,1)
            f = M/M\(exp.(x))
            @test f[-0.1] ≈ exp(-0.1) atol=1E-2
            @test f[searchsortedfirst(f, 0.5)] ≈ 0.5

            M = T[BiInfMap(),:]
            @test axes(M,1) == Inclusion(-Inf .. Inf)
            x = axes(M,1)
            f = M/M\(atan.(x))
            @test f[-0.1] ≈ atan(-0.1) atol=1E-2
            @test f[0] ≈ 0 atol=1E-10
            @test f[searchsortedfirst(f, 0.5)] ≈ 0.5
        end
    end

    @testset "Broadcasted" begin
        T = Chebyshev(5)
        F = factorize(T)
        x = axes(T,1)
        a = 1 .+ x .+ x.^2
        # The following are wrong, just testing dispatch
        @test T \ (a .* T) == I
        @test T \ (a .* (T * (T \ a))) isa Vector
        f = exp.(x) .* a # another broadcast layout
        @test T \ f == F \ f

        ã = T * (T \ a)
        @test T \ (ã .* ã) ≈ [1.5,1,0.5,0,0]

        @test T'*(a .* T) isa Matrix
        @test T'*(a .* (T * (T \ a))) isa Vector
        @test_broken T'f isa Vector
        @test T'ã isa Vector
        @test T'*(ã .* ã) isa Vector
        @test (2T)'*(a .* T) isa Matrix
        @test T'*(2T) isa Matrix
        @test T'*(2T*randn(5)) isa Vector
        @test (2T)'*(T*(1:5)) ≈ T'*(2T*(1:5)) ≈ T'BroadcastQuasiMatrix(*, 2, T*(1:5))
        @test T' * (a .* (T * (1:5))) ≈ T' * ((a .* T) * (1:5))
        @test T'BroadcastQuasiMatrix(*, 2, 2T) == 4*(T'T)

        @test LazyArrays.simplifiable(*, T', T*(1:5)) == Val(true)
        @test LazyArrays.simplifiable(*, T', (a .* (T * (1:5)))) == Val(true)
        @test LazyArrays.simplifiable(*, T', a .* T) == Val(true)
        @test LazyArrays.simplifiable(*, T', 2T) == Val(true)
        @test LazyArrays.simplifiable(*, T', BroadcastQuasiMatrix(*, 2, T*(1:5))) == Val(true)
        @test LazyArrays.simplifiable(*, T', BroadcastQuasiMatrix(*, 2, 2T)) == Val(true)
    end

    @testset "sum/dot/diff" begin
        @test sum(x) ≡ 2.0
        @test sum(exp.(x)) ≈ ℯ - 1/ℯ
        @test dot(x, x) ≈ 2/3
        @test dot(exp.(x), x) ≈ 2/ℯ
        @test diff(exp.(x))[0.1] ≈ exp(0.1)
        @test diff(exp.(x), 1)[0.1] ≈ diff(exp.(x), (1,))[0.1] ≈ diff(exp.(x), Val((1,)))[0.1] ≈ exp(0.1)
        @test laplacian(exp.(x))[0.1] ≈ laplacian(exp.(x), 1)[0.1] ≈ -abslaplacian(exp.(x))[0.1] ≈ exp(0.1)

        @test sum(exp.(x .* (1:2)'); dims=1) ≈ [ℯ - 1/ℯ (ℯ^2 - 1/ℯ^2)/2]
        @test diff(exp.(x .* (1:2)'); dims=1)[0.1,:] ≈ [exp(0.1), exp(0.2)]

        @test_throws ErrorException diff(wT[:,1:3])
        @test_throws ErrorException sum(wT[:,1:3]; dims=1)
        @test_throws ErrorException cumsum(x)
    end

    @testset "Expansion * Lazy" begin
        f = T * collect(1.0:5)
        @test (f * ones(1,4))[0.1,:] == fill(f[0.1],4)
        @test (f * BroadcastArray(exp, (1:4)'))[0.1,:] ≈ f[0.1] * exp.(1:4)
    end

    @testset "undefined domain" begin
        @test_throws ErrorException basis(Inclusion(FooDomain()))
    end

    @testset "Adjoint*Basis not defined" begin
        @test_throws ErrorException Chebyshev(5)'LinearSpline([-1,1])
        @test_throws ErrorException FooBasis()'FooBasis()
    end

    @testset "maximum/minimum/norm" begin
        T = Chebyshev(5)
        x = axes(T,1)
        @test_throws ErrorException maximum(exp.(x))
        @test_throws ErrorException minimum(exp.(x))
    end

    @testset "findall/findfirst/findlast" begin
        x = axes(Chebyshev(5),1)
        # lazy functions are expanded, and the test Chebyshev basis has no root finding
        @test_throws "Overload findall_layout" findall(iszero, exp.(x))
        @test_throws "Overload findall_layout" findfirst(iszero, exp.(x))
        @test_throws "Overload findall_layout" findlast(iszero, exp.(x))

        @test findall(PrescribedRoots([-0.5,0.5]), exp.(x)) == [-0.5,0.5]
        @test findfirst(PrescribedRoots([-0.5,0.5]), exp.(x)) == -0.5
        @test findlast(PrescribedRoots([-0.5,0.5]), exp.(x)) == 0.5
        @test findfirst(PrescribedRoots(Float64[]), exp.(x)) === nothing
        @test findlast(PrescribedRoots(Float64[]), exp.(x)) === nothing
    end

    @testset "generator" begin
        @test expand(exp(t) for t in -1..1)[0.1] ≈ [exp(t) for t in -1..1][0.1] ≈ exp(0.1)
        @test [exp(x*cos(y)) for x in Inclusion(0:0.5:1), y in Inclusion(1:0.5:2)][0.5,1.5] ≈ exp(0.5*cos(1.5))
    end

    @testset "Automatic two-dimensional expansion" begin
        F = [1+x+y+x*y for x in -1..1, y in -1..1]
        E = expand(F)
        @test basis(F) === basis(E) === (Chebyshev(100), Chebyshev(100))
        @test axes(E) == axes(F)
        @test E[0.1, 0.2] ≈ 1.32
        @test expand(E) === E

        C = zeros(100, 100)
        C[1:2, 1:2] .= 1
        @test coefficients(E) ≈ C

        column = view(F, :, 0.2)
        @test basis(column) === Chebyshev(100)
        @test expand(column)[0.1] ≈ E[0.1, 0.2]

        columns = view(F, :, [-0.3, 0.2])
        @test basis(columns) === Chebyshev(100)
        @test expand(columns)[0.1,:] ≈ F[0.1, [-0.3, 0.2]]
    end

    @testset "broadcast + with maps" begin
        T = Chebyshev(5)
        P = LinearSpline(range(0,1,10))[affine(-1..1,0..1),:]
        @test_throws ErrorException expand(T,exp) + expand(P,cos)
        @test_throws ErrorException expand(P,cos) + expand(T,exp)
    end

    @testset "isreal/iszero" begin
        T = Chebyshev(5)
        @test isreal(T)
        @test !iszero(T)
        @test_throws ErrorException isreal(NoIsRealBasis())
    end

    @testset "plotgrid of function" begin
        @test plotgrid(exp.(x)) == plotgrid(expand(exp.(x)))
    end

    @testset "sub_factorize with infinite parent" begin
        T∞ = InfChebyshev()
        T5 = Chebyshev(5)
        x = axes(T∞, 1)
        # _sub_factorize(::Tuple{Any,Any}, (kr,jr)::Tuple{Any,OneTo}, ...) → TransformFactorization
        @test factorize(T∞[:,Base.OneTo(5)]) isa ContinuumArrays.TransformFactorization
        @test T∞[:,Base.OneTo(5)] \ exp.(x) ≈ T5 \ exp.(x)
        # _sub_factorize(::Tuple{Any,Any}, (kr,jr), ...) → ProjectionFactorization
        @test factorize(T∞[:,2:5]) isa ContinuumArrays.ProjectionFactorization
        @test T∞[:,2:5] \ exp.(x) == (T∞[:,Base.OneTo(5)] \ exp.(x))[2:5]
        # ProjectionFactorization \ AbstractQuasiMatrix
        @test T∞[:,Base.OneTo(5)] \ [exp.(x) cos.(x)] ≈ [T5\exp.(x) T5\cos.(x)]
    end

    @testset "sub_factorize with blocks" begin
        T = Chebyshev(5)
        x = axes(T,1)
        Tblock = T[:,BlockRange((Base.OneTo(1),))]
        @test factorize(Tblock) isa ContinuumArrays.ProjectionFactorization
        @test Tblock \ exp.(x) ≈ T \ exp.(x)
        @test Tblock \ [exp.(x) cos.(x)] ≈ [T\exp.(x) T\cos.(x)]

        T∞ = InfBlockedChebyshev()
        T∞block = T∞[:,BlockRange((Base.OneTo(5),))]
        @test factorize(T∞block) isa ContinuumArrays.TransformFactorization
    end

    @testset "two-dimensional transforms with infinite bases" begin
        T∞, T5 = InfChebyshev(), Chebyshev(5)
        F = [1 + 2x - y + 3x*y for x in -1..1, y in -1..1]
        C = T∞ \ F / T∞'
        @test axes(C) == (axes(T∞,2), axes(T∞,2))
        @test C[1:3,1:3] ≈ [1 -1 0; 2 3 0; 0 0 0]
        @test iszero(C[6:10,1:10])

        # other right-hand sides with infinitely many columns, such as operators, are not transformed
        M = Hcat(Diagonal(1:5), Zeros(5, ∞))
        @test axes(T∞ \ (T5 * M)) == (axes(T∞,2), axes(M,2))
    end
end

# constants and x lie in the span of Chebyshev, which is not known by default
@test !ContinuumArrays.expandsexactly(Chebyshev(5), 1)
@test MemoryLayout(Chebyshev(5) * [1,2,3,0,0.] .+ 1) isa LazyArrays.BroadcastLayout
ContinuumArrays.expandsexactly(::Chebyshev, ::Union{Number,Inclusion}) = true

@testset "broadcasting expansions with numbers and polynomials" begin
    T = Chebyshev(5)
    x = axes(T,1)
    f = T * [1,2,3,0,0.]
    t = 0.3
    ft = f[t]
    for (g, v) in ((f .+ 1, ft + 1), (1 .+ f, 1 + ft), (f .- 1, ft - 1), (1 .- f, 1 - ft), (x .+ f, t + ft),
                   (f .- x, ft - t), (f .+ f .+ 2, 2ft + 2))
        @test MemoryLayout(g) isa ExpansionLayout
        @test basis(g) == T
        @test g[t] ≈ v
    end
    @test coefficients(f .+ 1) ≈ [2,2,3,0,0]

    # linear operations are always expansions
    @test MemoryLayout(-f) isa ExpansionLayout
    @test (-f)[t] ≈ -ft
    # a column of a matrix expansion is an expansion that is not a MulQuasiArray
    g = view(T * [1 2; 2 3; 3 4; 0 0; 0 0.], :, 1)
    @test MemoryLayout(g) isa ExpansionLayout
    @test MemoryLayout((-).(g)) isa ExpansionLayout
    @test (-).(g)[t] ≈ -ft
    @test (2 .* g)[t] ≈ 2ft
    @test (x .* g)[t] ≈ t * ft
    @test MemoryLayout(+f) isa ExpansionLayout
    @test broadcast(+, f) === f
    @test MemoryLayout(f .* 2) isa ExpansionLayout
    @test (f .* 2)[t] ≈ 2ft

    # multiplying by a function commutes
    @test MemoryLayout(f .* x) == MemoryLayout(x .* f)
    @test (f .* x)[t] ≈ t * ft

    # powers use multiplication, which is faked above for Chebyshev
    @test (f .^ 1) === f
    @test MemoryLayout(f .^ 2) isa ExpansionLayout
    @test coefficients(f .^ 2) == coefficients(f .* f)
    @test MemoryLayout(f .^ 0) isa LazyArrays.BroadcastLayout
    @test (f .^ 0)[t] ≈ 1

    # a subset of the columns uses the parent basis
    fs = ApplyQuasiArray(*, T[:,1:3], [1,2,3.]) # T[:,1:3] * c would simplify to an expansion in T
    @test MemoryLayout(basis(fs)) isa ContinuumArrays.SubBasisLayout
    @test ContinuumArrays.expandsexactly(basis(fs), 1)
    for (g, v) in ((fs .+ 1, fs[t] + 1), (x .+ fs, t + fs[t]))
        @test MemoryLayout(g) isa ExpansionLayout
        @test g[t] ≈ v
    end

    H = HeavisideSpline(0:0.5:1)
    h = H * [1.0, 2.0]
    @test MemoryLayout(h .+ 1) isa LazyArrays.BroadcastLayout
    @test (h .+ 1)[0.3] ≈ 2
    @test MemoryLayout(-h) isa ExpansionLayout
    @test (-h)[0.3] ≈ -1
end

using StaticArrays: SVector

"""
A vector-valued basis with columns `[T_k, 0]` and `[0, T_k]` for `T = Chebyshev(n)`, for testing `dot`.
"""
struct VectorChebyshev <: Basis{SVector{2,Float64}}
    n::Int
end
Base.:(==)(V::VectorChebyshev, W::VectorChebyshev) = V.n == W.n
Base.axes(V::VectorChebyshev) = (Inclusion(-1..1), Base.OneTo(2V.n))
Base.getindex(V::VectorChebyshev, x::Float64, j::Int) = (t = Chebyshev(V.n)[x, (j+1)÷2]; isodd(j) ? SVector(t, 0.0) : SVector(0.0, t))

# This is wrong but just for tests: when dot.(𝐚, V) is an expansion in Chebyshev, so should dot.(𝐚, V * c) be
QuasiArrays.layout_broadcasted(::Tuple{ExpansionLayout,Any}, ::typeof(dot), 𝐚::ApplyQuasiVector{<:Any,typeof(*),<:Tuple{VectorChebyshev,Any}}, V::VectorChebyshev) = Chebyshev(V.n) * Matrix(I, V.n, 2V.n)

@testset "dot of expansions" begin
    T = Chebyshev(5)
    x = axes(T,1)
    f = T * [1,2,3,0,0.]
    g = T * [1im,2,0,0,0]
    t = 0.3

    @testset "scalar-valued" begin
        # for real numbers dot is multiplication, which is faked above for Chebyshev
        @test MemoryLayout(dot.(f, f)) isa ExpansionLayout
        @test coefficients(dot.(f, f)) == coefficients(f .* f)
        @test MemoryLayout(dot.(2, f)) isa ExpansionLayout
        @test dot.(2, f)[t] ≈ 2f[t]
        @test dot.(im, f)[t] ≈ -im*f[t]
        # the first argument is conjugated
        @test dot.(g, f)[t] ≈ conj(g[t])*f[t]
        @test dot.(exp.(x), g)[t] ≈ exp(t)*g[t]
    end

    @testset "vector-valued" begin
        V = VectorChebyshev(5)
        𝐚 = V * [1, 2, 3, 4, 0, 0, 0, 0, 0, 0.]
        c = [1im, 0, 2, 1, 0, 3, 0, 0, 0, 0]
        𝐟 = V * c
        # dot is linear in its second argument, so dot.(𝐚, V * c) == dot.(𝐚, V) * c
        @test MemoryLayout(dot.(𝐚, 𝐟)) isa ExpansionLayout
        @test basis(dot.(𝐚, 𝐟)) == T
        @test coefficients(dot.(𝐚, 𝐟)) == Matrix(I, 5, 10) * c
        𝐱 = SVector.(x, 1 .- x)
        @test dot.(𝐱, 𝐟)[t] ≈ dot(𝐱[t], 𝐟[t])
        @test dot.(Ref(SVector(1,2im)), 𝐟)[t] ≈ dot(SVector(1,2im), 𝐟[t])
        @test_throws DimensionMismatch dot.(SVector.(Inclusion(0..1)), 𝐟)

        # coefficients that are not numbers cannot be pulled out of dot
        𝐠 = T * [SVector(1.,2.), SVector(3.,4.), SVector(0.,1.), SVector(0.,0.), SVector(0.,0.)]
        @test MemoryLayout(dot.(𝐚, 𝐠)) isa LazyArrays.BroadcastLayout
        @test dot.(𝐚, 𝐠)[t] ≈ dot(𝐚[t], 𝐠[t])
    end

    @testset "basis times an operator" begin
        V = VectorChebyshev(5)
        𝐚 = V * [1, 2, 3, 4, 0, 0, 0, 0, 0, 0.]
        D = Bidiagonal(collect(1.0:10), fill(2.0, 9), :U) # an operator, which is not a strided matrix, as for gradients
        G = ApplyQuasiMatrix(*, V, D)
        @test MemoryLayout(G) isa ApplyLayout{typeof(*)}
        # dot.(𝐚, V * D) == dot.(𝐚, V) * D, kept as a single product of the basis and an operator
        @test dot.(𝐚, G) isa ApplyQuasiMatrix{<:Any,typeof(*),<:Tuple{Chebyshev,Any}}
        @test basis(dot.(𝐚, G)) == T
        @test coefficients(dot.(𝐚, G)) == Matrix(I, 5, 10) * D
        @test_throws DimensionMismatch dot.(SVector.(Inclusion(0..1)), G)

        # as D need not have finite columns, the broadcast is kept when dot.(𝐱, V) does not simplify
        𝐱 = SVector.(x, 1 .- x)
        @test dot.(𝐱, G) isa BroadcastQuasiMatrix
        @test [dot.(𝐱, G)[t,j] for j in 1:3] ≈ [dot(𝐱[t], G[t,j]) for j in 1:3]

        # for numbers dot is (conjugated) multiplication
        H = ApplyQuasiMatrix(*, T, Bidiagonal(collect(1.0:5), fill(2.0, 4), :U))
        @test [dot.(g, H)[t,j] for j in 1:3] ≈ conj(g[t]) * H[t, 1:3]
    end
end
