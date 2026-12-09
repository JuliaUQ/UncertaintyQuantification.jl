"""
    TransportMap(
        map, quadrature = SparseSmolyakWeights(3, map);
        optimizer = LBFGS(), optim_options = Optim.Options(),
        gradient = AutoFiniteDiff(), islog = true, transform_marginals = true,
    )

Configure a transport map for [`fit_transport_map!`](@ref) or [`bayesianupdating`](@ref).
The optional second positional argument supplies the quadrature. By default
it uses `SparseSmolyakWeights(3, map)` for the map's reference. The `optimizer`
and `optim_options` keywords configure the fit. Sample fitting with a Uniform
reference uses `IPNewton()` and warns if it replaces the configured optimizer.

For Bayesian updating, the gradient defaults to `AutoFiniteDiff()`, the
likelihood returns log densities by default, and `transform_marginals` enables
the marginal transformation by default.
"""
struct TransportMap <: AbstractBayesianMethod
    map::AbstractTriangularMap
    quadrature::AbstractQuadratureWeights
    optimizer::Optim.AbstractOptimizer
    optim_options::Optim.Options
    gradient::Union{ADTypes.AbstractADType, Function}
    islog::Bool
    transform_marginals::Bool

    function TransportMap(
            map::AbstractTriangularMap,
            quadrature::AbstractQuadratureWeights = TransportMaps.SparseSmolyakWeights(3, map);
            optimizer::Optim.AbstractOptimizer = LBFGS(),
            optim_options::Optim.Options = Optim.Options(),
            gradient::Union{ADTypes.AbstractADType, Function} = AutoFiniteDiff(),
            islog::Bool = true,
            transform_marginals::Bool = true,
        )
        if size(quadrature.points, 2) != numberdimensions(map)
            throw(DimensionMismatch("Quadrature and transport map dimensions must match."))
        end
        return new(map, quadrature, optimizer, optim_options, gradient, islog, transform_marginals)
    end
end

"""
    fit_transport_map!(
        method::TransportMap,
        target::MapTargetDensity,
        variable_names::Vector{Symbol},
        marginals::Vector{<:RandomVariable{<:UnivariateDistribution}},
    )

Fit the map in place to a target density in standard-normal coordinates.
Build a `MarginalMap` from the independent marginals to express the fitted
distribution in physical coordinates.

# Arguments
- `method` holds the map, quadrature, and optimizer settings.
- `target` provides the target log density and its gradient.
- `variable_names` gives the names in map coordinate order.
- `marginals` gives the continuous physical marginals, with names in the same order as `variable_names`.

# Returns
A [`JointDistribution`](@ref) in physical coordinates that shares the fitted map.
"""
function fit_transport_map!(
        method::TransportMap,
        target::MapTargetDensity,
        variable_names::Vector{Symbol},
        marginals::Vector{<:RandomVariable{<:UnivariateDistribution}},
    )
    if names(marginals) != variable_names
        throw(ArgumentError("Transformation variables must match the map's variable names and order."))
    end
    if !all(rv -> rv.dist isa ContinuousUnivariateDistribution, marginals)
        throw(ArgumentError("Density transformations require continuous marginals."))
    end
    marginal_map = MarginalMap(ContinuousUnivariateDistribution[rv.dist for rv in marginals])
    return fit_transport_map!(method, target, variable_names, marginal_map)
end

"""
    fit_transport_map!(
        method::TransportMap,
        target::MapTargetDensity,
        variable_names::Vector{Symbol},
        marginal_map::Union{Nothing, MarginalMap} = nothing,
    )

Fit the map in place to the target density. When given a `MarginalMap`,
compose it with the fitted map to reach physical coordinates.

# Arguments
- `method` holds the map, quadrature, and optimizer settings.
- `target` provides the log density and gradient in physical coordinates when
  `marginal_map` is `nothing` and in the marginal map's input coordinates otherwise.
- `variable_names` gives the names in map coordinate order.
- `marginal_map` optionally transforms the fitted map's output to physical coordinates.

# Returns
A [`JointDistribution`](@ref) in physical coordinates that shares the fitted map.
"""
function fit_transport_map!(
        method::TransportMap,
        target::MapTargetDensity,
        variable_names::Vector{Symbol},
        marginal_map::Union{Nothing, MarginalMap} = nothing,
    )
    map = method.map
    if length(variable_names) != numberdimensions(map)
        throw(ArgumentError("Dimension mismatch between map and names."))
    end
    if !allunique(variable_names)
        throw(ArgumentError("Variable names must be unique."))
    end

    TransportMaps.optimize!(map, target, method.quadrature; _transport_optimizer_options(method)...)

    fitted_map = isnothing(marginal_map) ? map : marginal_map ∘ map
    return JointDistribution(TransportMapDistribution(fitted_map), variable_names)
end

# use IPNewton for map fitting from samples on constrained space (== Uniform reference)
function _transport_optimizer_options(method::TransportMap; from_samples::Bool = false)
    options = method.optim_options
    optimizer = method.optimizer
    if from_samples && !(optimizer isa Optim.IPNewton) &&
            TransportMaps._reference_marginal(method.map) isa Uniform
        # The sample objective constrains the mapped training points to the Uniform support.
        @warn "Sample fitting with a Uniform reference requires IPNewton(). Using it for this fit." configured_optimizer = typeof(optimizer)
        optimizer = Optim.IPNewton()
    end
    return (; options, optimizer)
end

"""
    fit_transport_map!(method::TransportMap, samples::DataFrame)

Fit the map in place to samples after standardizing them with a linear map.
For a Uniform reference, the fit uses `IPNewton()` and warns if it replaces the
configured optimizer.

# Arguments
- `method` holds the map and optimizer settings.
- `samples` contains one observation per row and one named column per variable.

# Returns
A [`JointDistribution`](@ref) that shares the fitted map and uses the DataFrame column names.
"""
function fit_transport_map!(method::TransportMap, samples::DataFrame)
    map = method.map
    target_samples = Matrix{Float64}(samples)
    linear_map = LinearMap(target_samples)
    TransportMaps.optimize!(
        map, target_samples, linear_map; _transport_optimizer_options(method; from_samples = true)...
    )

    fitted_map = map ∘ linear_map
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
    return _variancediagnostic(jd, X -> logpdf(target, X), Z)
end

function _variancediagnostic(jd, logtarget, Z)
    X = _transport_to_physical(jd.d.map, Matrix(Z[!, names(jd)]))
    return 0.5 * var(logtarget(X) - logpdf(jd.d, permutedims(X)))
end
