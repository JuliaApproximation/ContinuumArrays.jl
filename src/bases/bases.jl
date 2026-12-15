abstract type Basis{T} <: LazyQuasiMatrix{T} end
abstract type Weight{T} <: LazyQuasiVector{T} end


abstract type AbstractWeightLayout <: AbstractQuasiLazyLayout end
struct WeightLayout <: AbstractWeightLayout end
struct MappedWeightLayout <: AbstractWeightLayout end
abstract type AbstractBasisLayout <: AbstractQuasiLazyLayout end
abstract type AbstractWeightedBasisLayout <: AbstractBasisLayout end
struct BasisLayout <: AbstractBasisLayout end
struct SubBasisLayout <: AbstractBasisLayout end
struct MappedBasisLayout <: AbstractBasisLayout end
struct WeightedBasisLayout{Basis} <: AbstractWeightedBasisLayout end
const SubWeightedBasisLayout = WeightedBasisLayout{SubBasisLayout}
const MappedWeightedBasisLayout = WeightedBasisLayout{MappedBasisLayout}

struct AdjointBasisLayout{Basis} <: AbstractQuasiLazyLayout end
const AdjointSubBasisLayout = AdjointBasisLayout{SubBasisLayout}

SubBasisLayouts = Union{SubBasisLayout,SubWeightedBasisLayout}
WeightedBasisLayouts = Union{WeightedBasisLayout,SubWeightedBasisLayout,MappedWeightedBasisLayout}
MappedBasisLayouts = Union{MappedBasisLayout,MappedWeightedBasisLayout}
AdjointMappedBasisLayouts = AdjointBasisLayout{<:MappedBasisLayouts}

MemoryLayout(::Type{<:Basis}) = BasisLayout()
MemoryLayout(::Type{<:Weight}) = WeightLayout()

adjointlayout(::Type, ::Basis) where Basis<:AbstractBasisLayout = AdjointBasisLayout{Basis}()
broadcastlayout(::Type{typeof(*)}, ::AbstractWeightLayout, ::Basis) where Basis<:AbstractBasisLayout = WeightedBasisLayout{Basis}()

sublayout(::AbstractWeightLayout, _) = WeightLayout()
sublayout(::AbstractWeightLayout, ::Type{<:Tuple{Map}}) = MappedWeightLayout()
sublayout(::AbstractBasisLayout, ::Type{<:Tuple{Map,AbstractVector}}) = MappedBasisLayout()

# copy with an Inclusion can not be materialized
copy(V::SubQuasiArray{<:Any,N,<:Basis,<:Tuple{AbstractQuasiVector,Vararg{Any}}, trfl}) where {N,trfl}  = V


## Weighted basis interface
unweighted(P::BroadcastQuasiMatrix{<:Any,typeof(*),<:Tuple{AbstractQuasiVector,AbstractQuasiMatrix}}) = last(P.args)
unweighted(V::SubQuasiArray) = view(unweighted(parent(V)), parentindices(V)...)
weight(P::BroadcastQuasiMatrix{<:Any,typeof(*),<:Tuple{AbstractQuasiVector,AbstractQuasiMatrix}}) = first(P.args)
weight(V::SubQuasiArray) = weight(parent(V))[parentindices(V)[1]]
weight(V::SubQuasiArray{<:Any,2,<:Any, <:Tuple{Inclusion,Any}}) = weight(parent(V))

unweighted(a::AbstractQuasiArray) = unweighted(MemoryLayout(a), a)
# Default is lazy
ApplyStyle(::typeof(pinv), ::Type{<:Basis}) = LazyQuasiArrayApplyStyle()
pinv(J::Basis) = apply(pinv,J)

# overload for Legendre
_all(::typeof(isone), ::Weight, ::Colon) = false

function equals_layout(::AbstractBasisLayout, ::AbstractBasisLayout, A, B)
    axes(A) == axes(B) && throw(ArgumentError("Override == to compare bases of type $(typeof(A)) and $(typeof(B))"))
    false
end

equals_layout(::SubBasisLayouts, ::SubBasisLayouts, A::SubQuasiArray, B::SubQuasiArray) = parentindices(A) == parentindices(B) && parent(A) == parent(B)
equals_layout(::MappedBasisLayouts, ::MappedBasisLayouts, A::SubQuasiArray, B::SubQuasiArray) = parentindices(A) == parentindices(B) && demap(A) == demap(B)
equals_layout(::AbstractWeightedBasisLayout, ::AbstractWeightedBasisLayout, A, B) = weight(A) == weight(B) && unweighted(A) == unweighted(B)
equals_layout(::AbstractWeightedBasisLayout, ::AbstractBasisLayout, A, B) = all(isone, weight(A)) && unweighted(A) == B

for op in (:+, :-)
    @eval begin
        @inline copy(L::Ldiv{<:AbstractBasisLayout,BroadcastLayout{typeof($op)}}) = basis_broadcast_ldiv_size($op, size(L), L.A, L.B)
        @inline copy(L::Ldiv{<:MappedBasisLayouts,BroadcastLayout{typeof($op)}}) = copy(Ldiv{BasisLayout,BroadcastLayout{typeof($op)}}(L.A, L.B))
        basis_broadcast_ldiv_size(::typeof($op), ::Tuple{Integer}, A, B) = transform_ldiv(A, B)
        basis_broadcast_ldiv_size(::typeof($op), sz::Tuple{Int,InfiniteCardinal{1}}, A, B) = basis_ldiv_size(sz, A, B)
    end
end

basis_broadcast_ldiv_size(::typeof(+), _, A, B) = +(broadcast(\,Ref(A),arguments(B))...)



@inline function basis_broadcast_ldiv_size(::typeof(-), _, A, B)
    a,b = arguments(B)
    (A\a)-(A\b)
end


# TODO: remove as Not type stable
simplifiable(L::Ldiv{<:AbstractBasisLayout,<:AbstractBasisLayout}) = Val(L.A == L.B)
@inline function copy(P::Ldiv{<:AbstractBasisLayout,<:AbstractBasisLayout})
    A, B = P.A, P.B
    A == B || throw(ArgumentError("Override copy for $(typeof(A)) \\ $(typeof(B))"))
    SquareEye{eltype(eltype(P))}((axes(A,2),)) # use double eltype for array-valued
end

simplifiable(L::Ldiv{<:SubBasisLayouts,<:SubBasisLayouts}) = Val(parent(L.A) == parent(L.B))
@inline function copy(P::Ldiv{<:SubBasisLayouts,<:SubBasisLayouts})
    A, B = P.A, P.B
    parent(A) == parent(B) ||
        throw(ArgumentError("Override copy for $(typeof(A)) \\ $(typeof(B))"))
    Eye{eltype(eltype(P))}((axes(A,2),axes(B,2)))
end

@inline function copy(P::Ldiv{<:MappedBasisLayouts,<:MappedBasisLayouts})
    A, B = P.A, P.B
    demap(A)\demap(B)
end

copy(P::Ldiv{<:MappedBasisLayouts}) = mapped_ldiv_size(size(P), P.A, P.B)
copy(P::Ldiv{<:MappedBasisLayouts, <:AbstractLazyLayout}) = mapped_ldiv_size(size(P), P.A, P.B)
copy(P::Ldiv{<:MappedBasisLayouts, <:AbstractBasisLayout}) = mapped_ldiv_size(size(P), P.A, P.B)
@inline copy(L::Ldiv{<:MappedBasisLayouts,ApplyLayout{typeof(hcat)}}) = mapped_ldiv_size(size(L), L.A, L.B)
copy(P::Ldiv{<:MappedBasisLayouts, ApplyLayout{typeof(*)}}) = copy(Ldiv{BasisLayout,ApplyLayout{typeof(*)}}(P.A, P.B))

mapped_ldiv_size(::Tuple{Integer}, A, B) = demap(A) \ B[invmap(basismap(A))]
mapped_ldiv_size(::Tuple{Integer,Int}, A, B) = demap(A) \ B[invmap(basismap(A)),:]
mapped_ldiv_size(::Tuple{Integer,Any}, A, B) = copy(Ldiv{BasisLayout,typeof(MemoryLayout(B))}(A, B))

# following allows us to use simplification
@inline copy(L::Ldiv{Lay,<:SubBasisLayouts}) where Lay<:AbstractBasisLayout = copy(Ldiv{Lay,ApplyLayout{typeof(*)}}(L.A, L.B))
@inline function copy(L::Ldiv{<:SubBasisLayouts,<:AbstractBasisLayout})
    P = parent(L.A)
    kr, jr = parentindices(L.A)
    layout_getindex(apply(\, P, L.B), jr, :) # avoid sparse arrays
end

# default to transform for expanding weights
copy(L::Ldiv{<:AbstractBasisLayout,<:AbstractWeightLayout}) = transform_ldiv(L.A, L.B)

simplifiable(L::Rdiv{<:AbstractLazyLayout,<:AdjointBasisLayout}) = simplifiable(\, L.B', L.A')
@inline function copy(P::Rdiv{<:AbstractLazyLayout,<:AdjointBasisLayout})
    A, B = P.A, P.B
    (B' \ A')'
end

@inline function copy(P::Rdiv{ApplyLayout{typeof(*)},<:AdjointBasisLayout})
    A, B = P.A, P.B
    (B' \ A')'
end

copy(L::Rdiv{<:AbstractFillLayout,<:AdjointBasisLayout}) = (L.B' \ L.A')'


# multiplication operators, reexpand in basis A
@inline function _broadcast_mul_ldiv(::Tuple{Any,AbstractBasisLayout}, A, B)
    a,b = arguments(B)
    @assert a isa AbstractQuasiVector # Only works for vec .* mat
    ab = (A * (A \ a)) .* b # broadcasted should be overloaded
    MemoryLayout(ab) isa BroadcastLayout && return transform_ldiv(A, ab)
    A \ ab
end

@inline function _broadcast_mul_ldiv(::Tuple{Any,ApplyLayout{typeof(*)}}, A, B)
    a,b = arguments(B)
    @assert a isa AbstractQuasiVector # Only works for vec .* mat
    args = arguments(*, b)
    *(A \ (a .* first(args)), tail(args)...)
end


function _broadcast_mul_ldiv(::Tuple{ScalarLayout,Any}, A, B)
    a,b = arguments(B)
    a * (A \ b)
end

function _broadcast_mul_ldiv(::Tuple{ScalarLayout,ApplyLayout{typeof(*)}}, A, B)
    a,b = arguments(B)
    a * (A \ b)
end

_broadcast_mul_ldiv(::Tuple{ScalarLayout,AbstractBasisLayout}, A, B) = _broadcast_mul_ldiv((ScalarLayout(),UnknownLayout()), A, B)
_broadcast_mul_ldiv(_, A, B) = copy(Ldiv{typeof(MemoryLayout(A)),UnknownLayout}(A,B))

copy(L::Ldiv{<:AbstractBasisLayout,BroadcastLayout{typeof(*)}}) = _broadcast_mul_ldiv(map(MemoryLayout,arguments(L.B)), L.A, L.B)
copy(L::Ldiv{<:MappedBasisLayouts,BroadcastLayout{typeof(*)}}) = _broadcast_mul_ldiv(map(MemoryLayout,arguments(L.B)), L.A, L.B)



# multiplication operators, reexpand in basis A
@inline function _broadcast_mul_adj(::Tuple{Any,AbstractBasisLayout}, Ac, B)
    a,b = arguments(B)
    @assert a isa AbstractQuasiVector # Only works for vec .* mat
    A = Ac'
    ab = (A * (A \ a)) .* b # broadcasted should be overloaded
    MemoryLayout(ab) isa BroadcastLayout && return Ac*transform_ldiv(A, ab)
    Ac*ab
end

@inline function _broadcast_mul_adj(::Tuple{Any,ApplyLayout{typeof(*)}}, Ac, B)
    a,b = arguments(B)
    @assert a isa AbstractQuasiVector # Only works for vec .* mat
    args = arguments(*, b)
    *(Ac*(a .* first(args)), tail(args)...)
end


function _broadcast_mul_adj(::Tuple{ScalarLayout,Any}, Ac, B)
    a,b = arguments(B)
    a * (Ac*b)
end

function _broadcast_mul_adj(::Tuple{ScalarLayout,ApplyLayout{typeof(*)}}, Ac, B)
    a,b = arguments(B)
    a * (Ac*b)
end

_broadcast_mul_adj(::Tuple{ScalarLayout,AbstractBasisLayout}, A, B) = _broadcast_mul_adj((ScalarLayout(),UnknownLayout()), A, B)
_broadcast_mul_adj(_, A, B) = copy(Mul{typeof(MemoryLayout(A)),UnknownLayout}(A,B))

_broadcast_mul_adj_simplifiable(_, ::AbstractBasisLayout) = Val(true)
_broadcast_mul_adj_simplifiable(_, ::ApplyLayout{typeof(*)}) = Val(true)
_broadcast_mul_adj_simplifiable(::ScalarLayout, _) = Val(true)
_broadcast_mul_adj_simplifiable(::ScalarLayout, ::ApplyLayout{typeof(*)}) = Val(true)
_broadcast_mul_adj_simplifiable(::ScalarLayout, ::AbstractBasisLayout) = Val(true)
_broadcast_mul_adj_simplifiable(_, _) = Val(false)

simplifiable(L::Mul{<:AdjointBasisLayout,BroadcastLayout{typeof(*)}}) = _broadcast_mul_adj_simplifiable(map(MemoryLayout,arguments(L.B))...)
copy(L::Mul{<:AdjointBasisLayout,BroadcastLayout{typeof(*)}}) = _broadcast_mul_adj(map(MemoryLayout,arguments(L.B)), L.A, L.B)


"""
    grid(P, n...)

Creates a grid of points. if `n` is unspecified it will
be sufficient number of points to determine `size(P,2)`
coefficients. If `n` is an integer or `Block` its enough points to determine `n`
coefficients. If `n` is a tuple then it returns a tuple of grids corresponding to a
tensor-product. That is, a 5⨱6 2D transform would be
```julia
(x,y) = grid(P, (5,6))
plan_transform(P, (5,6)) * f.(x, y')
```
and a 5×6×7 3D transform would be
```julia
(x,y,z) = grid(P, (5,6,7))
plan_transform(P, (5,6,7)) * f.(x, y', reshape(z,1,1,:))
```
"""
grid(P, n::Block{1}) = grid_layout(MemoryLayout(P), P, n...)
grid(P, n::Integer) = grid_layout(MemoryLayout(P), P, n...)
grid(L, B::Block) = grid(L, Block.(B.n)) # grid(L, Block(2,3)) == grid(L, (Block(2), Block(3))
grid(L, ns::Tuple) = grid.(Ref(L), ns)
grid(L) = grid(L, size(L,2))

grid_layout(_, P, n) = grid_axis(axes(P,2), P, n)

grid_axis(::OneTo, P, n::Block) = grid(P, size(P,2))
grid_axis(ax::BlockedOneTo, P, n::Block{1}) = grid(P, last(ax[n])) # fall back to integer

grid_layout(::MappedBasisLayout, P, n) = invmap(parentindices(P)[1])[grid(demap(P), n)]
grid_layout(::SubBasisLayout, P::AbstractQuasiMatrix, n) = grid(parent(P), parentindices(P)[2][n])
grid_layout(::WeightedBasisLayouts, P, n) = grid(unweighted(P), n)


# The basis evaluated on the grid, which maps coefficients to values
gridevaluate(L, n::Integer) = L[grid(L,n),OneTo(n)]
gridevaluate(L, n::Block{1}) = L[grid(L,n),Block.(OneTo(Int(n)))]
gridevaluate(L, ns) = map(n -> gridevaluate(L,n), ns)

# Default transform is just solve least squares on a grid
# note this computes the grid an extra time.
mapfactorize(L, n::Union{Integer,Block{1}}) = factorize(gridevaluate(L,n))
mapfactorize(L, ns) = map(n -> mapfactorize(L,n), ns)
function plan_transform_layout(lay, L, szs::NTuple{N,Union{Int,Block{1}}}, dims=ntuple(identity,Val(N))) where N
    dimsz = getindex.(Ref(szs), dims) # get the sizes of transformed dimensions
    InvPlan(mapfactorize(L, dimsz), dims)
end
plan_transform_layout(::MappedBasisLayout, L, szs::NTuple{N,Union{Int,Block{1}}}, dims=ntuple(identity,Val(N))) where N = plan_transform(demap(L), szs, dims)

"""
    plan_transform(basis, (n₁,…,nₘ), [dims])

plans a transform applying the transform to an array specified by the
sizes `(n₁,…,nₘ)`. If `nₖ` is an integer then this gives the size in that dimension.
If `nₖ` is a `Block` then the array in that dimension is specified by `axes(basis,1)[Block.(Base.oneto(nₖ)]`.
The array it acts on should correspond to samples on the points specified by `grid(basis, (n₁,…,nₘ))`.

If `dims` is an integer or tuple of integers then the transform is only applied to that dimension.
If `dims` is omitted then every dimension is transformed.
"""
plan_transform(L, szs::NTuple{N,Union{Int,Block{1}}}, dims=ntuple(identity,Val(N))) where N = plan_transform_layout(MemoryLayout(L), L, szs, dims)

"""
    plan_transform(basis, A::AbstractArray, [dims])

is equivalent to `plan_transform(basis, size(A), [dims])`.
"""
plan_transform(L, arr::AbstractArray, dims...) = plan_transform(L, size(arr), dims...)
plan_transform(L, lng::Union{Integer,Block{1}}, dims...) = plan_transform(L, (lng,), dims...)
plan_transform(L) = plan_transform(L, size(L,2))

plan_transform(L, B::Block, dims...) = plan_transform(L, Block.(B.n), dims...) # grid(L, Block(2,3)) == grid(L, (Block(2), Block(3))


# Default inverse transform is multiplication by the basis evaluated on the grid
function plan_itransform_layout(lay, L, szs::NTuple{N,Union{Int,Block{1}}}, dims=ntuple(identity,Val(N))) where N
    dimsz = getindex.(Ref(szs), dims) # get the sizes of transformed dimensions
    MulPlan(gridevaluate(L, dimsz), dims)
end
plan_itransform_layout(::MappedBasisLayout, L, szs::NTuple{N,Union{Int,Block{1}}}, dims=ntuple(identity,Val(N))) where N = plan_itransform(demap(L), szs, dims)

"""
    plan_itransform(basis, (n₁,…,nₘ), [dims])

plans an inverse transform, mapping an array of coefficients specified by the
sizes `(n₁,…,nₘ)` to values on the points specified by `grid(basis, (n₁,…,nₘ))`.
That is, it is the inverse of `plan_transform(basis, (n₁,…,nₘ), [dims])`.
If `nₖ` is an integer then this gives the size in that dimension.
If `nₖ` is a `Block` then the array in that dimension is specified by `axes(basis,2)[Block.(Base.oneto(nₖ))]`.

If `dims` is an integer or tuple of integers then the inverse transform is only applied to that dimension.
If `dims` is omitted then every dimension is transformed.

By default this multiplies by the basis evaluated on the grid.
"""
plan_itransform(L, szs::NTuple{N,Union{Int,Block{1}}}, dims=ntuple(identity,Val(N))) where N = plan_itransform_layout(MemoryLayout(L), L, szs, dims)

"""
    plan_itransform(basis, A::AbstractArray, [dims])

is equivalent to `plan_itransform(basis, size(A), [dims])`.
"""
plan_itransform(L, arr::AbstractArray, dims...) = plan_itransform(L, size(arr), dims...)
plan_itransform(L, lng::Union{Integer,Block{1}}, dims...) = plan_itransform(L, (lng,), dims...)
plan_itransform(L) = plan_itransform(L, size(L,2))

plan_itransform(L, B::Block, dims...) = plan_itransform(L, Block.(B.n), dims...)



plan_grid_transform(P, szs::NTuple{N,Union{Integer,Block{1}}}, dims=ntuple(identity,Val(N))) where N = grid(P, getindex.(Ref(szs), dims)), plan_transform(P, szs, dims)
plan_grid_transform(P, lng::Union{Integer,Block{1}}, dims=1) = plan_grid_transform(P, (lng,), dims)
plan_grid_transform(P, B::Block{N}, dims=ntuple(identity,Val(N))) where N = plan_grid_transform(P, Block.(B.n), dims)

_factorize(::AbstractBasisLayout, L, dims...; kws...) = TransformFactorization(plan_grid_transform(L, (size(L,2), dims...), 1)...)


"""
    ProjectionFactorization(F, inds)

projects a factorization to a subset of coefficients. That is, if `P` is a `ProjectionFactorization`
then `P \\ f` is equivalent to `(F \\ f)[inds]`
"""
struct ProjectionFactorization{T, FAC<:Factorization{T}, INDS} <: Factorization{T}
    F::FAC
    inds::INDS
end

\(a::ProjectionFactorization, b::AbstractQuasiVector) = (a.F \ b)[a.inds]
\(a::ProjectionFactorization, b::AbstractQuasiMatrix) = (a.F \ b)[a.inds,:]



# if parent is finite dimensional default to its transform and project down
_sub_factorize(::Tuple{Any,Int}, (kr,jr), L, dims...; kws...) = ProjectionFactorization(factorize(parent(L), dims...; kws...), jr)
_sub_factorize(::Tuple{Any,Int}, (kr,jr)::Tuple{Any,OneTo}, L, dims...; kws...) = ProjectionFactorization(factorize(parent(L), dims...; kws...), jr)

# ∞-dimensional parents need to use transforms. For now we assume the size of the transform is equal to the size of the truncation
_sub_factorize(::Tuple{Any,Any}, (kr,jr)::Tuple{Any,OneTo}, L, dims...; kws...) =
    TransformFactorization(plan_grid_transform(parent(L), (last(jr), dims...), 1)...)

# If jr is not OneTo we project
_sub_factorize(::Tuple{Any,Any}, (kr,jr), L, dims...; kws...) =
    ProjectionFactorization(factorize(parent(L)[:,OneTo(maximum(jr))], dims...), jr)

_factorize(::SubBasisLayout, L, dims...; kws...) = _sub_factorize(size(parent(L)), parentindices(L), L, dims...; kws...)

_sub_factorize(::Tuple{Any,Any}, (kr,jr)::Tuple{Any,BlockSlice{BlockRange1{OneTo{Int}}}}, L, dims...; kws...) =
    TransformFactorization(plan_grid_transform(parent(L), (last(jr.block), dims...), 1)...)

# ambiguity
_sub_factorize(::Tuple{Any,Int}, (kr,jr)::Tuple{Any,BlockSlice{BlockRange1{OneTo{Int}}}}, L, dims...; kws...) =
    ProjectionFactorization(factorize(parent(L), dims...; kws...), jr)



"""
    MappedFactorization(F, map)

remaps a factorization to a different domain. That is, if `M` is a `MappedFactorization`
then `M \\ f` is equivalent to `F \\ f[map]`
"""
struct MappedFactorization{T, FAC<:Factorization{T}, MAP} <: Factorization{T}
    F::FAC
    map::MAP
end

\(a::MappedFactorization, b::AbstractQuasiVector) = a.F \ view(b, a.map)
\(a::MappedFactorization, b::AbstractVector) = a.F \ b
\(a::MappedFactorization, b::AbstractQuasiMatrix) = a.F \ view(b, a.map, :)


function invmap end

function _factorize(::MappedBasisLayout, L, dims...; kws...)
    kr, jr = parentindices(L)
    P = parent(L)
    MappedFactorization(factorize(view(P,:,jr), dims...; kws...), invmap(parentindices(L)[1]))
end

# Axiom of Choice: choose a point in the set
_any_eltype(B::AbstractQuasiArray{Any}) = typeof(B[choice.(axes(B))...]) # assume types are same
_any_eltype(B) = eltype(B)
_plan_eltype(A,B) = promote_type(eltype(A), _any_eltype(B))

plan_ldiv(A, B::AbstractQuasiVector) = factorize(convert(AbstractQuasiMatrix{_plan_eltype(A,B)}, A))
plan_ldiv(A, B::AbstractQuasiMatrix) = factorize(convert(AbstractQuasiMatrix{_plan_eltype(A,B)}, A), size(B,2))

function transform_ldiv_size(_, A::AbstractQuasiArray{T}, B::AbstractQuasiArray{V}) where {T,V}
    pl = plan_ldiv(A, B)
    # try to work around case where V == Any
    pl \ convert(AbstractQuasiArray{_plan_eltype(A,B)}, B)
end
transform_ldiv(A, B) = transform_ldiv_size(size(A), A, B)


"""
    transform(A, f)

finds the coefficients of a function `f` expanded in a basis defined as the columns of a quasi matrix `A`.
It is equivalent to
```
A \\ f.(axes(A,1))
```
"""
transform(A, f) = A \ f.(axes(A,1))

"""
    transform(A, F::AbstractArray, [dims])

finds the coefficients from the values `F` on the points specified by `grid(A, size(F))`,
transforming only the dimensions `dims` if they are specified, as for `plan_transform`.
It is equivalent to
```
plan_transform(A, F, [dims]) * F
```
so to transform several arrays of the same size it is faster to call `plan_transform` once.
"""
transform(A, F::AbstractArray, dims...) = plan_transform(A, F, dims...) * F

"""
    itransform(A, C::AbstractArray, [dims])

finds the values on the points specified by `grid(A, size(C))` of the expansion with coefficients `C`,
transforming only the dimensions `dims` if they are specified, as for `plan_itransform`.
It is the inverse of `transform(A, F, [dims])` and is equivalent to
```
plan_itransform(A, C, [dims]) * C
```
so to transform several arrays of the same size it is faster to call `plan_itransform` once.
"""
itransform(A, C::AbstractArray, dims...) = plan_itransform(A, C, dims...) * C

"""
    expand(A, f)

expands a function `f` im a basis defined as the columns of a quasi matrix `A`.
It is equivalent to
```
A / A \\ f.(axes(A,1))
```
"""
expand(A, f) = A * transform(A, f)

"""
    expand(v)

Expand a quasi-vector in its natural basis. For a quasi-matrix with bases
`(P, Q) = basis(v)`, the expansion has the form `P * C * Q'`.
"""
expand(v) = expand_layout(MemoryLayout(v), v)

expand_layout(_, v) = basis_expand(basis(v), v)
basis_expand(P, v) = ApplyQuasiArray(*, P, tocoefficients(P \ v))
basis_expand((P,Q)::Tuple{Any,Any}, v) = ApplyQuasiArray(*, P, tocoefficients(P \ v / Q'), Q')


expand(g::Base.Generator{<:Inclusion}) = expand(g.f.(g.iter))
expand(g::Base.Generator{<:Domain}) = expand(Base.Generator(g.f, Inclusion(g.iter)))
expand(g::Base.Generator{<:Base.Iterators.ProductIterator{<:Tuple{Vararg{Domain}}}}) = expand(Base.Generator(g.f, ×(g.iter.iterators...)))


@inline copy(L::Ldiv{<:AbstractBasisLayout}) = basis_ldiv_size(size(L), L.A, L.B)
@inline copy(L::Ldiv{<:AbstractBasisLayout,<:AbstractLazyLayout}) = basis_ldiv_size(size(L), L.A, L.B)
@inline function copy(L::Ldiv{<:AbstractBasisLayout,ApplyLayout{typeof(*)}})
    simplifiable(\, L.A, first(arguments(*, L.B))) isa Val{true} && return copy(Ldiv{UnknownLayout,ApplyLayout{typeof(*)}}(L.A, L.B))
    basis_ldiv_size(size(L), L.A, L.B)
end
@inline copy(L::Ldiv{<:AbstractBasisLayout,ZerosLayout}) = QuasiArrays.fillsimilar(QuasiZeros{eltype(L)}(), axes(L)...)

@inline basis_ldiv_size(_, A, B) = copy(Ldiv{UnknownLayout,typeof(MemoryLayout(B))}(A, B))
@inline basis_ldiv_size(::Tuple{Integer}, A, B) = transform_ldiv(A, B)
@inline basis_ldiv_size(::Tuple{Integer,Int}, A, B) = transform_ldiv(A, B)
# Q \ (P \ F)' from P \ F / Q' with infinite bases. Other right-hand sides with infinitely
# many columns, such as operators P * C, are not transformed.
@inline basis_ldiv_size(::Tuple{Integer,InfiniteCardinal{0}}, A, B::QuasiAdjoint{<:Any,<:ApplyQuasiMatrix{<:Any,typeof(\)}}) = transform_ldiv(A, B)
@inline basis_ldiv_size(::Tuple{Integer,InfiniteCardinal{1}}, A, B) = ApplyQuasiMatrix(\, A, B)

getindex(L::Ldiv{<:AbstractBasisLayout,<:Any,<:Any,<:AbstractQuasiMatrix}, k::Integer, y::Number) =
    (L.A \ view(L.B, :, y))[k]

@inline copy(L::Ldiv{<:AbstractBasisLayout,ApplyLayout{typeof(hcat)}}) = basis_hcat_ldiv_size(size(L), L.A, L.B)
@inline basis_hcat_ldiv_size(::Tuple{Integer,Int}, A, B) = transform_ldiv(A, B)
@inline basis_hcat_ldiv_size(_, A, B) = hcat((Ref(A) .\ arguments(hcat, B))...)


"""
    WeightedFactorization(w, F)

weights a factorization `F` by `w`.
"""
struct WeightedFactorization{T, WW, FAC<:Factorization{T}} <: Factorization{T}
    w::WW
    F::FAC
end

_factorize(::WeightedBasisLayouts, wS, dims...; kws...) = WeightedFactorization(weight(wS), factorize(unweighted(wS), dims...; kws...))


\(F::WeightedFactorization, b::AbstractQuasiVecOrMat) = F.F \ (b ./ F.w)

##
# Algebra
##

struct ExpansionLayout{Lay} <: AbstractLazyLayout end
const CoefficientLayouts = Union{AbstractPaddedLayout,AbstractStridedLayout,ConjLayout{<:AbstractStridedLayout},ZerosLayout}
applylayout(::Type{typeof(*)}, ::Lay, ::CoefficientLayouts) where Lay <: AbstractBasisLayout = ExpansionLayout{Lay}()

tocoefficients(v) = tocoefficients_layout(MemoryLayout(v), v)
tocoefficients_layout(::CoefficientLayouts, v) = v
tocoefficients_layout(_, v) = tocoefficients_size(size(v), v)
tocoefficients_size(::NTuple{N,Int}, v) where N = Array(v)
tocoefficients_size(_, v) = v # the default is to leave it, even though we aren't technically making an ExpansionLayout

expand_layout(::ExpansionLayout, v) = v

"""
    basis(v)

Return a basis for expanding `v`. For a quasi-matrix with two continuous
axes, return the pair of bases in row and column order.
"""
basis(v) = basis_layout(MemoryLayout(v), v)

basis(d::Domain) = basis(Inclusion(d))
DomainSets.domain(d::Inclusion) = d.domain
DomainSets.domain(d::AbstractQuasiArray) = domain(axes(d,1))

basis_layout(::ExpansionLayout, v::ApplyQuasiArray{<:Any,N,typeof(*)}) where N = v.args[1]
basis_layout(lay::ApplyLayout{typeof(*)}, v) = basis(first(arguments(lay, v)))
basis_layout(lay::AbstractBasisLayout, v) = v
basis_layout(lay, v) = basis_axes(axes(v), v) # allow choosing a basis based on axes
basis_axes(ax::Tuple{Any}, v) = basis_axes(only(ax), v)
basis_axes(ax::Tuple{Any,AbstractVector}, v) = basis_axes(first(ax), v)
basis_axes(ax::Tuple, v) = basis_axes.(ax, Ref(v))
basis_axes(ax, v) = error("Overload for $ax")

coefficients(v::ApplyQuasiArray{<:Any,N,typeof(*),<:Tuple{Any,Any}}) where N = v.args[2]
coefficients(v::ApplyQuasiArray{<:Any,N,typeof(*),<:Tuple{Any,Any,Vararg{Any}}}) where N = coefficients_layout(MemoryLayout(v), v)
coefficients_layout(_, v) = ApplyArray(*, tail(v.args)...)

coefficients(B::Basis{T}) where T = SquareEye{T}((axes(B,2),))


function unweighted(lay::ExpansionLayout, a)
    wP,c = arguments(lay, a)
    unweighted(wP) * c
end

LazyArrays._mul_arguments(::ExpansionLayout, A) = LazyArrays._mul_arguments(ApplyLayout{typeof(*)}(), A)
copy(L::Ldiv{Lay,<:ExpansionLayout}) where Lay<:AbstractBasisLayout = copy(Ldiv{Lay,ApplyLayout{typeof(*)}}(L.A, L.B))
copy(L::Ldiv{Lay,<:ExpansionLayout}) where Lay<:MappedBasisLayouts = copy(Ldiv{Lay,ApplyLayout{typeof(*)}}(L.A, L.B))
copy(L::Mul{<:ExpansionLayout,Lay}) where Lay = copy(Mul{ApplyLayout{typeof(*)},Lay}(L.A, L.B))
copy(L::Mul{<:ExpansionLayout,Lay}) where Lay<:BandedLazyLayouts = copy(Mul{ApplyLayout{typeof(*)},Lay}(L.A, L.B))
copy(L::Mul{<:ExpansionLayout,Lay}) where Lay<:AbstractLazyLayout = copy(Mul{ApplyLayout{typeof(*)},Lay}(L.A, L.B))

function broadcastbasis_layout(::typeof(+), _, _, a, b)
    try
        a ≠ b && error("Overload broadcastbasis(::typeof(+), ::$(typeof(a)), ::$(typeof(b)))")
    catch
        error("Overload broadcastbasis(::typeof(+), ::$(typeof(a)), ::$(typeof(b)))")
    end
    a
end

function broadcastbasis_layout(::typeof(+), ::MappedBasisLayouts, _, a, b)
    a == demap(a) && return broadcastbasis(+, demap(a), b)
    broadcastbasis_layout(+, BasisLayout(), MemoryLayout(b), a, b)
end

function broadcastbasis_layout(::typeof(+), _, ::MappedBasisLayouts, a, b)
    b == demap(b) && return broadcastbasis(+, a, demap(b))
    broadcastbasis_layout(+, MemoryLayout(a), BasisLayout(), a, b)
end

broadcastbasis_layout(::typeof(+), ::MappedBasisLayouts, ::MappedBasisLayouts, a, b) = broadcastbasis(+, demap(a), demap(b))[basismap(a), :]
function broadcastbasis_layout(::typeof(+), ::SubBasisLayout, ::SubBasisLayout, a, b)
    kr_a,jr_a = parentindices(a)
    kr_b,jr_b = parentindices(b)
    @assert kr_a == kr_b # frist axes must match
    view(broadcastbasis(+, parent(a), parent(b)), kr_a, union(jr_a,jr_b))
end
broadcastbasis_layout(::typeof(+), ::SubBasisLayout, _, a, b) = broadcastbasis(+, parent(a), b)
broadcastbasis_layout(::typeof(+), _, ::SubBasisLayout, a, b) = broadcastbasis(+, a, parent(b))

broadcastbasis(::typeof(+), a, b) = broadcastbasis_layout(+, MemoryLayout(a), MemoryLayout(b), a, b)
broadcastbasis(::typeof(+), a, b, c...) = broadcastbasis(+, broadcastbasis(+, a, b), c...)

broadcastbasis(::typeof(-), a, b) = broadcastbasis(+, a, b)

@eval function layout_broadcasted(::NTuple{2,ExpansionLayout}, ::typeof(-), f, g)
    S,c = basis(f),coefficients(f)
    T,d = basis(g),coefficients(g)
    ST = broadcastbasis(-, S, T)
    ST * ((ST \ S) * c - (ST \ T) * d)
end

_plus_P_ldiv_Ps_cs(P, ::Tuple{}, ::Tuple{}) = ()
_plus_P_ldiv_Ps_cs(P, Q::Tuple, cs::Tuple) = tuple((P \ first(Q)) * first(cs), _plus_P_ldiv_Ps_cs(P, tail(Q), tail(cs))...)
function layout_broadcasted(::Tuple{Vararg{ExpansionLayout}}, ::typeof(+), fs...)
    Ps = map(basis, fs)
    cs = map(coefficients, fs)
    P = broadcastbasis(+, Ps...)
    P * +(_plus_P_ldiv_Ps_cs(P, Ps, cs)...)  # +((Ref(P) .\ (Ps .* cs))...)
end

function layout_broadcasted(::Tuple{Any,ExpansionLayout}, ::typeof(*), a, f)
    axes(a)[1] == axes(f)[1] || throw(DimensionMismatch())
    P,c = basis(f), coefficients(f) # f may be a view such as a column of a matrix expansion
    (a .* P) * c
end
layout_broadcasted(::Tuple{ScalarLayout,ExpansionLayout}, ::typeof(*), a, f) = basis(f) * (a .* coefficients(f))

layout_broadcasted(lays::NTuple{2,ExpansionLayout}, ::typeof(*), f, g) = invoke(layout_broadcasted, Tuple{Tuple{Any,ExpansionLayout},typeof(*),Any,Any}, lays, *, f, g)

# dot is linear in its second argument, so dot.(a, P * c) == dot.(a, P) * c when the coefficients c are numbers,
# e.g. for vector-valued bases. For numbers dot(a, b) == conj(a) * b, which reduces to multiplication.
function layout_broadcasted(lays::Tuple{Any,ExpansionLayout}, ::typeof(dot), a, f)
    eltype(a) <: Number && eltype(f) <: Number && return (eltype(a) <: Real ? a : conj.(a)) .* f
    P,c = basis(f), coefficients(f) # f may be a view such as a column of a matrix expansion
    eltype(c) <: Number || return invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, dot, a, f)
    isempty(axes(a)) || axes(a)[1] == axes(f)[1] || throw(DimensionMismatch()) # a may be a scalar such as Ref(𝐯)
    dot.(a, P) * c
end

# similarly dot.(a, P * M) == dot.(a, P) * M for an operator M with numbers as entries, e.g. dot.(𝐛, grad(Q)) when the
# gradient is a basis times an operator. As M need not have finite columns, this is only used when dot.(a, P)
# simplifies to a basis times coefficients, and the result is kept as a single product of the basis and an operator.
function layout_broadcasted(lays::Tuple{Any,ApplyLayout{typeof(*)}}, ::typeof(dot), a, B)
    eltype(a) <: Number && eltype(B) <: Number && return (eltype(a) <: Real ? a : conj.(a)) .* B
    P, Ms = first(arguments(B)), tail(arguments(B))
    all(M -> eltype(M) <: Number, Ms) || return invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, dot, a, B)
    isempty(axes(a)) || axes(a)[1] == axes(B)[1] || throw(DimensionMismatch())
    aP = dot.(a, P)
    isbasistimes(MemoryLayout(aP), aP) || return invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, dot, a, B)
    ApplyQuasiArray(*, basis(aP), *(coefficients(aP), Ms...))
end

_commutes(_, f, a) = false
_commutes(::typeof(*), f::AbstractQuasiVector{<:Number}, a::Union{Number,AbstractQuasiVector{<:Number}}) = true
# multiplying by a function commutes unless both are array-valued (a may also be, e.g., a basis)
function layout_broadcasted(lays::Tuple{ExpansionLayout,Any}, ::typeof(*), f, a)
    _commutes(*, f, a) || return invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, *, f, a)
    a .* f
end

layout_broadcasted(::Tuple{ExpansionLayout}, ::typeof(+), f) = f
layout_broadcasted(::Tuple{ExpansionLayout}, ::typeof(-), f) = (-1) .* f

"""
    expandsexactly(P, a)

returns whether `a`, e.g. a number or `x`, lies exactly in the span of the basis `P`, so that
broadcasting `a` with an expansion in `P` can return an expansion. This is decided by the layouts,
defaulting to `false`.
"""
expandsexactly(P, a) = expandsexactly_layout(MemoryLayout(P), MemoryLayout(a), P, a)
expandsexactly_layout(_, _, _, _) = false
expandsexactly_layout(::SubBasisLayout, _, P, a) = expandsexactly(parent(P), a)

"""
    exactexpansion(P, a)

returns the expansion of `a` in the basis `P` (or its parent for a subset of its columns), assuming `expandsexactly(P, a)`.
"""
exactexpansion(P, a) = exactexpansion_layout(MemoryLayout(P), P, a)
exactexpansion_layout(_, P, a) = P * (P \ a)
exactexpansion_layout(_, P, a::Number) = exactexpansion(P, QuasiFill(a, axes(P,1)))
exactexpansion_layout(::SubBasisLayout, P, a) = exactexpansion(parent(P), a)
exactexpansion_layout(::SubBasisLayout, P, a::Number) = exactexpansion(parent(P), a) # disambiguate

_isexpansion(a) = MemoryLayout(a) isa ExpansionLayout
_firstexpansion(a, b...) = _isexpansion(a) ? a : _firstexpansion(b...)

# broadcasting expansions with numbers or polynomials, e.g. f .+ 1 or x .- f, gives an expansion
# if the latter lie exactly in the span of the basis
function layout_broadcasted(lays::Tuple{Vararg{Union{ExpansionLayout,ScalarLayout,PolynomialLayout}}}, op::Union{typeof(+),typeof(-)}, args...)
    any(_isexpansion, args) || return invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, op, args...)
    P = basis(_firstexpansion(args...))
    all(a -> _isexpansion(a) || expandsexactly(P, a), args) || return invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, op, args...)
    broadcast(op, map(a -> _isexpansion(a) ? a : exactexpansion(P, a), args)...)
end

# integer powers of expansions, when multiplication gives an expansion
# (broadcasting wraps ^ and Val(k) in a Ref)
function layout_broadcasted(lays::Tuple{Any,ExpansionLayout,Any}, ::typeof(Base.literal_pow), p::Base.RefValue{typeof(^)}, f, v::Base.RefValue{Val{k}}) where k
    k isa Integer && k ≥ 1 || return invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, Base.literal_pow, p, f, v)
    k == 1 && return f
    g = f .* broadcast(Base.literal_pow, ^, f, Val(k-1))
    _isexpansion(g) ? g : invoke(layout_broadcasted, Tuple{Any,Any,Vararg{Any}}, lays, Base.literal_pow, p, f, v)
end

function layout_broadcasted(::Tuple{ExpansionLayout{<:AbstractWeightedBasisLayout},AbstractBasisLayout}, ::typeof(*), a, P)
    axes(a,1) == axes(P,1) || throw(DimensionMismatch())
    wQ,c = arguments(a)
    w,Q = weight(wQ),unweighted(wQ)
    uP = unweighted(a) .* P
    w .* uP
end

# f .* (w .* P) == w .* (f .* P) for scalar-valued f, so if f .* P == P * M then f .* (w .* P) == (w .* P) * M
layout_broadcasted(lays::Tuple{ExpansionLayout,AbstractWeightedBasisLayout}, ::typeof(*), f, wP) =
    expansion_broadcasted_mul_weighted(f, wP)

broadcastmulcommutes(::AbstractQuasiArray{<:Number}, ::AbstractQuasiArray{<:Number}) = true
broadcastmulcommutes(_, _) = false

# whether fP == basis(fP) * coefficients(fP), where the coefficients may be an operator, e.g. a banded multiplication matrix
isbasistimes(::ExpansionLayout, _) = true
isbasistimes(::ApplyLayout{typeof(*)}, fP) = length(arguments(fP)) == 2 && MemoryLayout(first(arguments(fP))) isa AbstractBasisLayout
isbasistimes(_, _) = false

function expansion_broadcasted_mul_weighted(f, wP)
    axes(f,1) == axes(wP,1) || throw(DimensionMismatch())
    w = weight(wP)
    broadcastmulcommutes(f, w)|| return layout_broadcasted((MemoryLayout(f), UnknownLayout()), *, f, wP)
    P = unweighted(wP)
    fP = f .* P
    isbasistimes(MemoryLayout(fP), fP) || return layout_broadcasted((MemoryLayout(f), UnknownLayout()), *, f, wP)
    wQ = basis(fP) == P ? wP : w .* basis(fP)
    wQ * coefficients(fP)
end

# disambiguate: unweighted(a) .* P uses the method above
layout_broadcasted(lays::Tuple{ExpansionLayout{<:AbstractWeightedBasisLayout},AbstractWeightedBasisLayout}, ::typeof(*), a, P) =
    expansion_broadcasted_mul_weighted(a, P)

# function layout_broadcasted(::Tuple{PolynomialLayout,MappedBasisLayouts}, ::typeof(*), x, P)
#     axes(a,1) == axes(P,1) || throw(DimensionMismatch())
#     wQ,c = arguments(a)
#     w,Q = arguments(wQ)
#     uP = unweighted(a) .* P
#     w .* uP
# end


function equals_layout(::ExpansionLayout, ::ExpansionLayout, f, g)
    S,c = arguments(f)
    T,d = arguments(g)
    ST = broadcastbasis(+, S, T)
    (ST \ S) * c == (ST \ T) * d
end

function QuasiArrays._mul_summary(::ExpansionLayout, io::IO, f)
    P,c = arguments(f)
    show(io, P)
    print(io, " * ")
    show(io, c)
end

##
# Multiplication for mapped and subviews x .* view(P,...)
##

function broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), x::Inclusion, C::SubQuasiArray{<:Any,2,<:Any,<:Tuple{<:AbstractAffineQuasiVector,<:Any}})
    T = promote_type(eltype(x), eltype(C))
    x == axes(C,1) || throw(DimensionMismatch())
    P = parent(C)
    kr,jr = parentindices(C)
    y = axes(P,1)
    Y = P \ (y .* P)
    X = kr.A \ (Y     - kr.b * I)
    P[kr, :] * view(X,:,jr)
end

function broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), x::Inclusion, C::SubQuasiArray{<:Any,2,<:Any,<:Tuple{<:AbstractAffineQuasiVector,<:Slice}})
    T = promote_type(eltype(x), eltype(C))
    x == axes(C,1) || throw(DimensionMismatch())
    P = parent(C)
    kr,_ = parentindices(C)
    y = axes(P,1)
    Y = P \ (y .* P)
    X = kr.A \ (Y     - kr.b * I)
    P[kr, :] * X
end


# function broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), f::AbstractQuasiVector, C::SubQuasiArray{<:Any,2,<:Any,<:Tuple{<:AbstractAffineQuasiVector,<:Slice}})
#     T = promote_type(eltype(f), eltype(C))
#     axes(f,1) == axes(C,1) || throw(DimensionMismatch())
#     P = parent(C)
#     kr,jr = parentindices(C)
#     (f[invmap(kr)] .* P)[kr,jr]
# end

# function broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), f::AbstractQuasiVector, C::SubQuasiArray{<:Any,2,<:Any,<:Tuple{<:AbstractAffineQuasiVector,<:Any}})
#     T = promote_type(eltype(f), eltype(C))
#     axes(f,1) == axes(C,1) || throw(DimensionMismatch())
#     P = parent(C)
#     kr,jr = parentindices(C)
#     (f[invmap(kr)] .* P)[kr,jr]
# end

broadcasted(::LazyQuasiArrayStyle{2}, ::typeof(*), f::Broadcasted, C::SubQuasiArray{<:Any,2,<:Any,<:Tuple{<:AbstractAffineQuasiVector,<:Any}}) =
    broadcast(*, materialize(f), C)

function layout_broadcasted(::Tuple{PolynomialLayout,WeightedBasisLayout}, ::typeof(*), x, C)
    x == axes(C,1) || throw(DimensionMismatch())
    weight(C) .* (x .* unweighted(C))
end


## materialize views

# materialize(S::SubQuasiArray{<:Any,2,<:ApplyQuasiArray{<:Any,2,typeof(*),<:Tuple{<:Basis,<:Any}}}) =
#     *(arguments(S)...)



# mass matrix
# y = p(x), dy = p'(x) * dx
# \int_a^b f(y) g(y) dy = \int_{-1}^1 f(p(x))*g(p(x)) * p'(x) dx



# we represent as a Mul with a banded matrix
# sublayout(::AbstractBasisLayout, ::Type{Tuple{Inclusion,Integer}}) = SubBasisLayout()
sublayout(::AbstractBasisLayout, ::Type{<:Tuple{Inclusion,AbstractVector}}) = SubBasisLayout()
sublayout(::AbstractBasisLayout, ::Type{<:Tuple{AbstractAffineQuasiVector,AbstractVector}}) = MappedBasisLayout()
sublayout(::WeightedBasisLayouts, ::Type{<:Tuple{AbstractAffineQuasiVector,AbstractVector}}) = MappedWeightedBasisLayout()
sublayout(::WeightedBasisLayout, ::Type{<:Tuple{Inclusion,AbstractVector}}) = SubWeightedBasisLayout()
# sublayout(::MappedWeightedBasisLayout, ::Type{<:Tuple{Inclusion,AbstractVector}}) = MappedWeightedBasisLayout() # not used
sublayout(lay::ExpansionLayout, ::Type{<:Tuple{Inclusion,Integer}}) = lay
sublayout(lay::ExpansionLayout, ::Type{<:Tuple{Inclusion,AbstractVector}}) = lay


sub_basis_layout(_, V) = basis_layout(MemoryLayout(V), V)
sub_basis_layout(::Union{AbstractBasisLayout,ExpansionLayout}, V) = basis(parent(V))
basis(V::SubQuasiArray{<:Any,N,<:Any,<:Tuple{Inclusion,Any}}) where N = sub_basis_layout(MemoryLayout(parent(V)), V)


sub_coefficients_layout(_, P, j) = coefficients(P)[:,j] # TODO: restrict to ExpansionLayout?
function coefficients(V::SubQuasiArray{<:Any, N, <:Any, <:Tuple{Inclusion,Any}}) where N
     P = parent(V)
    _,j = parentindices(V)
    sub_coefficients_layout(MemoryLayout(P), P, j)
end

@inline sub_materialize(::AbstractBasisLayout, V::AbstractQuasiArray) = V
@inline sub_materialize(::AbstractBasisLayout, V::AbstractArray) = V
@inline sub_materialize(::ExpansionLayout, V::AbstractQuasiArray) = basis(V) * coefficients(V)

demap(x) = x
demap(x::BroadcastQuasiArray) = BroadcastQuasiArray(x.f, map(demap, arguments(x))...)
demap(V::SubQuasiArray{<:Any,2,<:Any,<:Tuple{Any,Slice}}) = parent(V)
demap(V::SubQuasiArray{<:Any,1}) = parent(V)
function demap(V::SubQuasiArray{<:Any,2})
    kr, jr = parentindices(V)
    demap(parent(V)[kr,:])[:,jr]
end
function demap(wB::ApplyQuasiArray{<:Any,N,typeof(*)}) where N
    a = arguments(wB)
    *(demap(first(a)), tail(a)...)
end


basismap(x::SubQuasiArray) = parentindices(x)[1]
basismap(x::BroadcastQuasiArray) = basismap(x.args[1])


##
# SubLayout behaves like ApplyLayout{typeof(*)}

combine_mul_styles(::SubBasisLayouts) = combine_mul_styles(ApplyLayout{typeof(*)}())
_mul_arguments(::SubBasisLayouts, A) = _mul_arguments(ApplyLayout{typeof(*)}(), A)
arguments(::SubBasisLayouts, A) = arguments(ApplyLayout{typeof(*)}(), A)
call(::SubBasisLayouts, ::SubQuasiArray) = *

combine_mul_styles(::AdjointSubBasisLayout) = combine_mul_styles(ApplyLayout{typeof(*)}())
_mul_arguments(::AdjointSubBasisLayout, A) = _mul_arguments(ApplyLayout{typeof(*)}(), A)
arguments(::AdjointSubBasisLayout, A) = arguments(ApplyLayout{typeof(*)}(), A)
call(::AdjointSubBasisLayout, ::SubQuasiArray) = *

copy(M::Mul{AdjointSubBasisLayout,<:SubBasisLayouts}) = apply(*, arguments(M.A)..., arguments(M.B)...)

function arguments(::ApplyLayout{typeof(*)}, V::SubQuasiArray{<:Any,2,<:Any,<:Tuple{<:Inclusion,<:AbstractUnitRange}})
    A = parent(V)
    _,jr = parentindices(V)
    first(jr) ≥ 1 || throw(BoundsError())
    P = _BandedMatrix(Ones{Int}((Base.OneTo(1),axes(jr,1))), axes(A,2), first(jr)-1,1-first(jr))
    A,P
end

function arguments(::ApplyLayout{typeof(*)}, V::SubQuasiArray{<:Any,2,<:Any,<:Tuple{<:Inclusion,<:AbstractVector}})
    A = parent(V)
    _,jr = parentindices(V)
    first(jr) ≥ 1 || throw(BoundsError())
    P = Eye{Int}((axes(A,2),))[:,jr]
    A,P
end

####
# sum
####
sum_layout(::AbstractBasisLayout, Vm, dims) = error("Overload _sum(::$(typeof(Vm)), ::$(typeof(dims)))")

function sum_layout(::SubBasisLayout, Vm, dims)
    dims == 1 || error("not implemented")
    sum(parent(Vm); dims=dims)[:,parentindices(Vm)[2]]
end

sum_layout(::AdjointBasisLayout, Vm::AbstractQuasiMatrix, dims) = permutedims(sum(Vm'; dims=(isone(dims) ? 2 : 1)))


function sum_layout(::MappedBasisLayouts, V, dims)
    kr = basismap(V)
    @assert kr isa AbstractAffineQuasiVector
    sum(demap(V); dims=dims)/det(kr.A) # we assume integrals are oriented
end

maximum_layout(::ExpansionLayout, A, dims) = error("Overload")
minimum_layout(::ExpansionLayout, A, dims) = error("Overload")
sum_layout(::ExpansionLayout, A, dims) = sum_layout(ApplyLayout{typeof(*)}(), A, dims)
cumsum_layout(::ExpansionLayout, A, dims) = cumsum_layout(ApplyLayout{typeof(*)}(), A, dims)

###
# diff
###

diff_layout(::AbstractBasisLayout, a, order...; dims...) = basis_diff(a, order...; dims...)

basis_diff(Vm, order...; dims...) = error("Overload diff(::$(typeof(Vm)))")
function basis_diff(a, order::Int; dims...)
    order < 0 && throw(ArgumentError("order must be non-negative"))
    order == 0 && return a
    isone(order) ? diff(a) : diff(diff(a), order-1)
end

function diff_layout(::SubBasisLayout, Vm, order::Int; dims::Integer=1)
    dims == 1 || error("not implemented")
    diff(parent(Vm), order)[:,parentindices(Vm)[2]]
end

function diff_layout(::SubBasisLayout, Vm, order...; dims::Integer=1)
    dims == 1 || error("not implemented")
    diff(parent(Vm), order...)[:,parentindices(Vm)[2]]
end


function diff_layout(::WeightedBasisLayout{SubBasisLayout}, Vm, order...; dims::Integer=1)
    dims == 1 || error("not implemented")
    w = weight(Vm)
    V = unweighted(Vm)
    view(diff(w .* parent(V), order...), parentindices(V)...)
end

diff_layout(::MappedBasisLayouts, V, order::Int; dims...) = diff_mapped(basismap(V), V, order::Int; dims...)
diff_layout(::MappedBasisLayouts, V, order...; dims...) = diff_mapped(basismap(V), V, order...; dims...)

function diff_mapped(kr::AbstractAffineQuasiVector, V; dims...)
    D = diff(demap(V); dims...)
    view(basis(D), kr, :) * (kr.A*coefficients(D))
end

function diff_mapped(kr::AbstractAffineQuasiVector, V, order::Int; dims...)
    D = diff(demap(V), order; dims...)
    view(basis(D), kr, :) * (kr.A^order*coefficients(D))
end

diff_layout(::ExpansionLayout, A, order...; dims...) = diff_layout(ApplyLayout{typeof(*)}(), A, order...; dims...)


####
# Gram matrix
####

simplifiable(::Mul{<:AdjointBasisLayout, <:AbstractBasisLayout}) = Val(true)
@inline simplifiable(L::Mul{<:AdjointBasisLayout,ApplyLayout{typeof(*)}}) = simplifiable(*, L.A, first(arguments(*, L.B)))
function copy(M::Mul{<:AdjointBasisLayout, <:AbstractBasisLayout})
    A = (M.A)'
    A == M.B && return grammatrix(A)
    error("Not implemented")
end

grammatrix(A) = grammatrix_layout(MemoryLayout(A), A)
grammatrix_layout(_, A) = error("Not implemented")


function grammatrix_layout(::MappedBasisLayouts, P)
    Q = demap(P)
    kr = basismap(P)
    @assert kr isa AbstractAffineQuasiVector
    grammatrix(Q)/kr.A
end

"""
    abslaplacian(A, α=1)

computes ``|Δ|^α * A``. 
"""
abslaplacian(A, order...; dims...) = abslaplacian_layout(MemoryLayout(A), A, order...; dims...)
abslaplacian_layout(layout, A, order...; dims...) = abslaplacian_size(size(A), A, order...; dims...)
abslaplacian_size(sz, A, order...; dims...) = abslaplacian_axis(axes(A,1), A, order...; dims...)
abslaplacian_axis(::Inclusion{<:Number}, A, order=1; dims...) = -diff(A, 2order; dims...)

"""
    abslaplacian(A, k=1)

computes ``Δ^k * A``. 
"""
laplacian(A, order...; dims...) = laplacian_layout(MemoryLayout(A), A, order...; dims...)
laplacian_layout(layout, A, order...; dims...) = laplacian_size(size(A), A, order...; dims...)
laplacian_size(sz, A, order...; dims...) = laplacian_axis(axes(A,1), A, order...; dims...)
laplacian_axis(::Inclusion{<:Number}, A, order=1; dims...) = diff(A, 2order; dims...)


laplacian_layout(::ExpansionLayout, A, order...; dims...) = laplacian_layout(ApplyLayout{typeof(*)}(), A, order...; dims...)
abslaplacian_layout(::ExpansionLayout, A, order...; dims...) = abslaplacian_layout(ApplyLayout{typeof(*)}(), A, order...; dims...)

function abslaplacian_layout(::SubBasisLayout, Vm, order...; dims::Integer=1)
    dims == 1 || error("not implemented")
    abslaplacian(parent(Vm), order...)[:,parentindices(Vm)[2]]
end

function laplacian_layout(::SubBasisLayout, Vm, order...; dims::Integer=1)
    dims == 1 || error("not implemented")
    laplacian(parent(Vm), order...)[:,parentindices(Vm)[2]]
end

function laplacian_layout(LAY::ApplyLayout{typeof(*)}, V::AbstractQuasiVecOrMat, order...; dims=1)
    a = arguments(LAY, V)
    dims == 1 || throw(ArgumentError("cannot take laplacian a vector along dimension $dims"))
    *(laplacian(a[1], order...), tail(a)...)
end

function abslaplacian_layout(LAY::ApplyLayout{typeof(*)}, V::AbstractQuasiVecOrMat, order...; dims=1)
    a = arguments(LAY, V)
    dims == 1 || throw(ArgumentError("cannot take abslaplacian a vector along dimension $dims"))
    *(abslaplacian(a[1], order...), tail(a)...)
end



"""
    weaklaplacian(A)

represents the weak Laplacian.
"""
weaklaplacian(A) = weaklaplacian_layout(MemoryLayout(A), A)
weaklaplacian_layout(_, A) = weaklaplacian_axis(axes(A,1), A)
weaklaplacian_axis(::Inclusion{<:Number}, A) = -(diff(A)'diff(A))

function copy(M::Mul{<:AdjointMappedBasisLayouts, <:MappedBasisLayouts})
    A = M.A'
    kr = basismap(A)
    @assert kr isa AbstractAffineQuasiVector
    @assert kr == basismap(M.B)
    demap(A)'demap(M.B) / kr.A
end


#######
# reshape/vec
#######

function vec_layout(::ExpansionLayout, f)
    P,c = basis(f), coefficients(f)
    @assert isone(size(c,2))
    P * vec(c)
end


######
# real/zero
#####

isreal(::Basis{<:Real}) = true
isreal(P::Basis) = error("Overload isreal(::$(typeof(P)))")
_all(::typeof(iszero), ::Basis, ::Colon) = false # basis are linearly independent
_all(::typeof(isreal), P::Basis, ::Colon) = isreal(P)

for op in (:iszero, :isreal)
    @eval _all(::typeof($op), V::SubQuasiArray{T,N,<:Basis}, ::Colon) where {T,N} = isempty(V) || $op(parent(V))
end

layout_broadcasted(::Tuple{AbstractBasisLayout}, ::typeof(real), P) = isreal(P) ? convert(AbstractQuasiMatrix{real(eltype(P))}, P) : error("Overload real for $(typeof(P))")
layout_broadcasted(::Tuple{AbstractBasisLayout}, ::typeof(imag), P) = isreal(P) ? zero(real(P)) : error("Overload imag for $(typeof(P))")

function layout_broadcasted(::Tuple{ExpansionLayout}, ::typeof(real), f)
    P,c = basis(f),coefficients(f)
    if isreal(P)
        real(P) * real(c)
    else
        real(P)*real(c) - imag(P)*imag(c)
    end
end

function layout_broadcasted(::Tuple{ExpansionLayout}, ::typeof(imag), f)
    P,c = basis(f),coefficients(f)
    if isreal(P)
        real(P) * imag(c)
    else
        real(P)*imag(c) + imag(P)*real(c)
    end
end

for op in (:real, :imag)
    @eval begin
        layout_broadcasted(::Tuple{SubBasisLayout}, ::typeof($op), P) = view($op(parent(P)), parentindices(P)...)
        layout_broadcasted(::Tuple{MappedBasisLayouts}, ::typeof($op), P) = $op(demap(P))[basismap(P),:]
    end
end



include("basisconcat.jl")
include("basiskron.jl")
include("splines.jl")
