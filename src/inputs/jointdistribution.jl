"""
	JointDistribution{D<:Union{Copula,MultivariateDistribution}, M<:Union{RandomVariable,Symbol}}(d, m)

Represents a joint probability distribution, either via a copula and a vector of marginal random variables,
or a multivariate distribution and a vector of variable names.

# Constructors

- JointDistribution(d::Copula, m::Vector{RandomVariable}):
	- Use a copula `d` to combine the marginal distributions in `m` into a joint distribution.
	- The copula's dimension must match the length of `m`.
	- `m` must be a vector of `RandomVariable`.

- JointDistribution(m::Vector{RandomVariable}):
    - Use an independent copula to combine the marginal distributions in `m` into a joint distribution.
    - `m` must be a vector of `RandomVariable`.

- JointDistribution(d::MultivariateDistribution, m::Vector{Symbol}):
	- Use a multivariate distribution `d` with named components specified by `m`.
	- The distribution's dimension (number of variables) must match the length of `m`.
	- `m` must be a vector of `Symbol`.

# Examples

```jldoctest
julia> JointDistribution(GaussianCopula([1.0 0.71; 0.71 1.0]), [RandomVariable(Normal(), :x), RandomVariable(Uniform(), :y)])
JointDistribution{GaussianCopula{2, Matrix{Float64}}, RandomVariable}(GaussianCopula{2, Matrix{Float64}}(Σ = [1.0 0.71; 0.71 1.0])), RandomVariable{<:UnivariateDistribution}[RandomVariable{Normal{Float64}}(Normal(0.0, 1.0), :x), RandomVariable{Uniform{Float64}}(Uniform(0.0, 1.0), :y)])
```

```jldoctest
julia> JointDistribution([RandomVariable(Normal(), :x), RandomVariable(Uniform(), :y)])
JointDistribution{IndependentCopula{2}, RandomVariable}(IndependentCopula(), RandomVariable{<:UnivariateDistribution}[RandomVariable{Normal{Float64}}(Normal(0.0, 1.0), :x), RandomVariable{Uniform{Float64}}(Uniform(0.0, 1.0), :y)])
```

```jldoctest
julia> jd = JointDistribution(MultivariateNormal([1.0 0.71; 0.71 1.0]), [:x, :y]);

julia> names(jd) == [:x, :y]
true
```
"""
struct JointDistribution{
        D <: Union{<:Copulas.Copula, MultivariateDistribution}, M <: Union{RandomVariable, Symbol},
    } <: RandomUQInput
    d::D
    m::Vector{<:M}

    # Copula + RandomVariable
    function JointDistribution(c::Copulas.Copula, m::Vector{<:RandomVariable})
        if length(c) != length(m)
            throw(ArgumentError("Dimension mismatch between copula and marginals."))
        end
        if unique(names(m)) != names(m)
            throw(ArgumentError("Marginal names must be unique."))
        end
        return new{typeof(c), RandomVariable}(c, m)
    end

    # Copula + RandomVariable from Vector{<:RandomVariable}
    function JointDistribution(m::Vector{<:RandomVariable})
        return JointDistribution(IndependentCopula(length(m)), m)
    end

    # MultivariateDistribution + Symbol
    function JointDistribution(d::MultivariateDistribution, m::Vector{Symbol})
        if length(d) != length(m)
            throw(ArgumentError("Dimension mismatch between distribution and names."))
        end
        if unique(m) != m
            throw(ArgumentError("Marginal names must be unique."))
        end
        return new{typeof(d), Symbol}(d, m)
    end
end

function sample(jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}, n::Integer = 1)
    u = rand(jd.d, n)
    # ensure that u is a Matrix
    if n == 1
        u = reshape(u, (length(jd.d), 1))
    end

    samples = DataFrame()

    for (i, rv) in enumerate(jd.m)
        samples[!, rv.name] = quantile.(rv.dist, u[i, :])
    end

    return samples
end

function sample(jd::JointDistribution{<:MultivariateDistribution, <:Symbol}, n::Integer = 1)
    return DataFrame(permutedims(rand(jd.d, n)), jd.m)
end

function to_physical_space!(
        jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}, x::DataFrame
    )
    # correlated cdf space
    U = inverse_rosenblatt(
        jd.d, permutedims(cdf.(Normal(), Matrix{Float64}(x[:, names(jd)])))
    )
    # inverse transform for marginals
    for (i, rv) in enumerate(jd.m)
        x[!, rv.name] = quantile.(rv.dist, U[i, :])
    end
    return nothing
end

function to_standard_normal_space!(
        jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}, x::DataFrame
    )
    for rv in jd.m
        if isa(rv.dist, AbstractProbabilityBox)
            x[!, rv.name] = reverse_quantile.(rv.dist, x[:, rv.name])
        else
            x[!, rv.name] = cdf.(rv.dist, x[:, rv.name])
        end
    end
    U = quantile.(Normal(), rosenblatt(jd.d, permutedims(Matrix{Float64}(x[:, names(jd)]))))
    for (i, rv) in enumerate(jd.m)
        x[!, rv.name] = U[i, :]
    end
    return nothing
end

"""
    to_standard_normal_space!(jd::JointDistribution{<:TransportMapDistribution, Symbol}, df::DataFrame)

Transform the named physical-space columns of `df` to independent standard-normal
coordinates, converting from the map's native reference when needed.
"""
function to_standard_normal_space!(
        jd::JointDistribution{<:TransportMapDistribution, Symbol}, df::DataFrame
    )
    map = jd.d.map
    Z = if TransportMaps.forwarddirection(map) == :target
        TransportMaps.inverse(map, Matrix(df[!, names(jd)]))
    else
        TransportMaps.evaluate(map, Matrix(df[!, names(jd)]))
    end
    # transform reference to standard normal with helper functions
    Z = _to_standard_normal(TransportMaps._reference_marginal(map), Z)
    for (name, col) in zip(names(jd), eachcol(Z))
        df[!, name] = copy(col)
    end
    return nothing
end

"""
    to_physical_space!(jd::JointDistribution{<:TransportMapDistribution, Symbol}, df::DataFrame)

Transform the named standard-normal columns of `df` to physical coordinates.
"""
function to_physical_space!(
        jd::JointDistribution{<:TransportMapDistribution, Symbol}, df::DataFrame
    )
    X = _transport_to_physical(jd.d.map, Matrix(df[!, names(jd)]))
    for (name, col) in zip(names(jd), eachcol(X))
        df[!, name] = copy(col)
    end
    return nothing
end

function _transport_to_physical(map, Z)
    reference = TransportMaps._reference_marginal(map)
    U = _from_standard_normal(reference, Z)
    return _reference_to_physical(map, U)
end

function _reference_to_physical(map, U)
    if TransportMaps.forwarddirection(map) == :target
        return TransportMaps.evaluate(map, U)
    else
        return TransportMaps.inverse(map, U)
    end
end

# helper functions for transforming between arbitrary reference and standard normal
_to_standard_normal(reference::Normal, Z) = (Z .- mean(reference)) ./ std(reference)
_from_standard_normal(reference::Normal, Z) = mean(reference) .+ std(reference) .* Z
_to_standard_normal(reference, Z) = _marginal_transform.(Normal(), reference, Z)
_from_standard_normal(reference, Z) = _marginal_transform.(reference, Normal(), Z)

function to_standard_normal_space!(jd::JointDistribution, df::DataFrame)
    return error("Cannot map $(typeof(jd.d)) to standard normal space.")
end

function to_physical_space!(jd::JointDistribution, df::DataFrame)
    return error("Cannot map $(typeof(jd.d)) to physical space.")
end

function names(jd::JointDistribution{<:Copulas.Copula, <:RandomVariable})
    return vec(map(x -> x.name, jd.m))
end

function names(jd::JointDistribution{<:MultivariateDistribution, <:Symbol})
    return jd.m
end

mean(jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}) = mean.(jd.m)

function mean(jd::JointDistribution{<:MultivariateDistribution, <:Symbol})
    return mean(jd.d)
end

dimensions(jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}) = length(jd.d)

dimensions(jd::JointDistribution{<:MultivariateDistribution, <:Symbol}) = length(jd.d)

function bounds(
        jd::JointDistribution{
            <:Copulas.Copula, <:RandomVariable{<:Union{UnivariateDistribution, AbstractProbabilityBox}},
        },
    )
    b = map(bounds, filter(isimprecise, jd.m))

    return vcat(getindex.(b, 1)...), vcat(getindex.(b, 2)...)
end

var(jd::JointDistribution{<:MultivariateDistribution, <:Symbol}) = var(jd.d)

function pdf(
        jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}, x::AbstractVector{<:Real}
    )
    return pdf(jd.d, [cdf(jd.m[i], x[i]) for i in 1:length(jd.d)]) * prod([pdf(jd.m[i], x[i]) for i in 1:length(jd.d)])
end

function logpdf(
        jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}, x::AbstractVector{<:Real}
    )
    return logpdf(jd.d, [cdf(jd.m[i], x[i]) for i in 1:length(jd.d)]) + sum([logpdf(jd.m[i], x[i]) for i in 1:length(jd.d)])
end

function cdf(
        jd::JointDistribution{<:Copulas.Copula, <:RandomVariable}, x::AbstractVector{<:Real}
    )
    return cdf(jd.d, [cdf(jd.m[i], x[i]) for i in 1:length(jd.d)])
end

function pdf(
        jd::JointDistribution{<:MultivariateDistribution, <:Symbol}, x::AbstractVector{<:Real}
    )
    return pdf(jd.d, x)
end

function logpdf(
        jd::JointDistribution{<:MultivariateDistribution, <:Symbol}, x::AbstractVector{<:Real}
    )
    return logpdf(jd.d, x)
end

minimum(jd::JointDistribution{<:MultivariateDistribution, <:Symbol}) = minimum(jd.d)

maximum(jd::JointDistribution{<:MultivariateDistribution, <:Symbol}) = maximum(jd.d)

function _transport_bounds(bound, map::TransportMaps.AbstractTransportMap)
    layers = map isa ComposedMap ? map.layers : (map,)
    terminal = last(layers)
    if terminal isa MarginalMap && TransportMaps.forwarddirection(map) == :target
        return bound.(terminal.marginals)
    end

    reference = TransportMaps._reference_marginal(map)
    d = numberdimensions(map)
    endpoint = bound(reference)
    if isinf(endpoint)
        return fill(endpoint, d)
    elseif d == 1
        return vec(_reference_to_physical(map, fill(endpoint, 1, 1)))
    end

    # Triangular maps are monotone only in each component's own coordinate.
    affine = all(layers) do layer
        if layer isa TransportMaps.PolynomialMap
            return all(component -> TransportMaps.degree(component) <= 1, layer.components)
        end
        return layer isa TransportMaps.AbstractLinearMap
    end
    if !affine
        throw(
            ArgumentError(
                "Support bounds require an affine map for multidimensional bounded references."
            )
        )
    end

    # Start at the lower corner and move one coordinate at a time to its upper bound.
    lo, hi = extrema(reference)
    points = fill(lo, d + 1, d)
    for i in 1:d
        points[i + 1, i] = hi
    end
    physical = _reference_to_physical(map, points)

    # Each edge contributes independently to the requested affine extremum.
    origin = physical[1, :]
    result = copy(origin)
    for point in eachrow(@view physical[2:end, :])
        if bound === minimum
            result .+= min.(point .- origin, 0)
        else
            result .+= max.(point .- origin, 0)
        end
    end
    return result
end

minimum(jd::JointDistribution{<:TransportMapDistribution, Symbol}) =
    _transport_bounds(minimum, jd.d.map)

maximum(jd::JointDistribution{<:TransportMapDistribution, Symbol}) =
    _transport_bounds(maximum, jd.d.map)

function insupport(
        jd::JointDistribution{<:MultivariateDistribution, <:Symbol},
        x::Union{Vector{<:Real}, <:Real},
    )
    return insupport(jd.d, x)
end
