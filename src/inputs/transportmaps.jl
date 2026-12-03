"""
    TransportMap(map, target, quadrature, names, [optimizer], [options]; transform_density = nothing)
    TransportMap(map, samples, [optimizer], [options])

Fit a TransportMaps.jl map in place and return a [`JointDistribution`](@ref) backed by a
`TransportMaps.TransportMapDistribution`. The distribution shares the fitted map.

For density fitting, pass a `MapTargetDensity`, quadrature for the map's reference, and
the variable names. If `transform_density` contains continuous random variables, the
target density is in standard-normal coordinates and the returned distribution is in
those variables' physical coordinates.

For sample fitting, pass a DataFrame with one observation per row. Its column names
become the variable names. The samples are standardized with a linear map before fitting.
The default sample optimizer is selected by TransportMaps.jl for the map's reference.
"""
function TransportMap(
        transportmap::AbstractTriangularMap,
        target::MapTargetDensity,
        quadrature::AbstractQuadratureWeights,
        names::Vector{Symbol},
        optimizer::Optim.AbstractOptimizer = LBFGS(),
        options::Optim.Options = Optim.Options();
        transform_density::Union{Nothing, Vector{<:RandomVariable{<:UnivariateDistribution}}} = nothing,
    )
    if !isnothing(transform_density)
        Base.names(transform_density) == names ||
            throw(ArgumentError("Transformation variables must match the map's variable names and order."))
        all(rv -> rv.dist isa ContinuousUnivariateDistribution, transform_density) ||
            throw(ArgumentError("Density transformations require continuous marginals."))
    end

    TransportMaps.optimize!(
        transportmap, target, quadrature; optimizer = optimizer, options = options
    )

    fitted_map = if isnothing(transform_density)
        transportmap
    else
        marginals = ContinuousUnivariateDistribution[rv.dist for rv in transform_density]
        MarginalMap(marginals) ∘ transportmap
    end
    return JointDistribution(TransportMapDistribution(fitted_map), names)
end

function TransportMap(
        transportmap::AbstractTriangularMap,
        samples::DataFrame,
        optimizer::Union{Nothing, Optim.AbstractOptimizer} = nothing,
        options::Optim.Options = Optim.Options(),
    )
    target_samples = Matrix{Float64}(samples)
    linear_map = LinearMap(target_samples)
    optimizer_kwargs = isnothing(optimizer) ? (;) : (; optimizer)
    TransportMaps.optimize!(transportmap, target_samples, linear_map; options, optimizer_kwargs...)

    fitted_map = transportmap ∘ linear_map
    return JointDistribution(TransportMapDistribution(fitted_map), propertynames(samples))
end

"""
    variancediagnostic(jd, target, Z)

Estimate half the variance of the log ratio between the target and fitted densities.
Supply the target log-density as a `MapTargetDensity` in physical coordinates and
observations from standard-normal space in the named columns of `Z`.
"""
function variancediagnostic(
        jd::JointDistribution{<:TransportMapDistribution, Symbol},
        target::MapTargetDensity,
        Z::DataFrame,
    )
    X = _transport_to_physical(jd.d.map, Matrix(Z[!, names(jd)]))
    return 0.5 * var(logpdf(target, X) - logpdf(jd.d, permutedims(X)))
end

function _to_dataframe(X::AbstractMatrix{<:Real}, names::Vector{Symbol})
    return DataFrame(X, names)
end

function _to_dataframe(x::AbstractVector{<:Real}, names::Vector{Symbol})
    return DataFrame(permutedims(x), names)
end
