"""
    bayesianupdating(prior, likelihood, method::TransportMap, models = UQModel[])

Fit a polynomial transport map to the posterior and return a [`JointDistribution`](@ref)
in physical coordinates. Supply the prior as a joint distribution or as a vector of
independent univariate random variables. The likelihood accepts a DataFrame and returns
one value per row. Configure the [`TransportMap`](@ref) with `islog` set to false for a
likelihood that returns densities. The prior
is always evaluated as a log density. Models may be omitted, supplied individually, or
passed as a vector.

By default, a `TransportMaps.MarginalMap` transforms standard-normal prior coordinates
to the independent continuous prior marginals before model and likelihood evaluation.
The fitted map is composed with the marginal map to produce the physical posterior.
Set the method's `transform_marginals` to false to fit directly in physical space, including
for correlated priors.

The fitting reference is determined by `map`, and the default quadrature adapts to a
Normal or Uniform reference. A custom gradient function must differentiate the log
target in the coordinates used for fitting. Fitting updates `map` in place.

# References

[marzoukSamplingMeasureTransport2016](@cite), [ramgraberTriangularTransport2025](@cite)
"""
function bayesianupdating(
        prior::JointDistribution, likelihood::Function, method::TransportMap,
        models::Vector{<:UQModel} = UQModel[],
    )

    if !(dimensions(prior) == numberdimensions(method.map))
        throw(DimensionMismatch("Prior and transport map dimensions must match."))
    end

    # optional transformation to make prior independent standard normal
    prior_map = if method.transform_marginals
        if !(prior.d isa IndependentCopula && all(rv -> rv.dist isa ContinuousUnivariateDistribution, prior.m))
            throw(ArgumentError("Prior transformation requires independent continuous marginals. Set transform_marginals to false for a dependent prior."))
        end
        MarginalMap(ContinuousUnivariateDistribution[rv.dist for rv in prior.m])
    else
        nothing
    end

    target = _transport_target(prior, likelihood, models, prior_map, method)
    return fit_transport_map!(method, target, names(prior), prior_map)
end

function bayesianupdating(
        prior::Vector{<:RandomVariable{<:UnivariateDistribution}},
        likelihood::Function, method::TransportMap, models::Vector{<:UQModel} = UQModel[],
    )
    return bayesianupdating(JointDistribution(prior), likelihood, method, models)
end

function bayesianupdating(
        prior::Union{JointDistribution, Vector{<:RandomVariable{<:UnivariateDistribution}}},
        likelihood::Function, method::TransportMap, model::UQModel,
    )
    return bayesianupdating(prior, likelihood, method, [model])
end

function _transport_target(prior, likelihood, models, prior_map, method::TransportMap)
    gradient = method.gradient
    optimizer = method.optimizer
    finite_difference = gradient isa Union{AutoFiniteDiff, AutoFiniteDifferences}
    if any(model -> model isa ExternalModel, models)
        @assert gradient isa Function || finite_difference "Unsupported gradient with ExternalModel. Supported are: AutoFiniteDiff, AutoFiniteDifferences or custom function."
        if optimizer isa Optim.FirstOrderOptimizer
            @warn "Using gradient-based optimizer with external model."
        end
    end

    @assert gradient isa Union{Function, AutoMooncake} || finite_difference "Unsupported gradient. Supported are: AutoFiniteDiff, AutoFiniteDifferences, AutoMooncake or custom function."

    target_density = _transport_logtarget(prior, likelihood, models, prior_map, method.islog)
    if gradient isa Function || finite_difference || optimizer isa Optim.ZerothOrderOptimizer
        return MapTargetDensity(target_density, gradient; isvectorized = true, threaded = false)
    end

    @warn "Setting up automatic differentiation. This may take a while."
    return MapTargetDensity(
        target_density, gradient, dimensions(prior); isvectorized = true, threaded = false
    )
end

function _transport_logtarget(prior, likelihood, models, prior_map, islog)
    # The correction targets standard-normal prior coordinates for any fitting reference.
    logprior = if isnothing(prior_map)
        x -> _transport_logprior(prior, x)
    else
        x -> logpdf(prior_map.reference, x)
    end

    variable_names = names(prior)
    function loglikelihood(x)
        physical = isnothing(prior_map) ? x : TransportMaps.evaluate(prior_map, x)
        points = physical isa AbstractVector ? permutedims(physical) : physical
        df = DataFrame(points, variable_names)
        if !isempty(models)
            evaluate!(models, df)
        end
        values = likelihood(df)
        return islog ? values : log.(values)
    end

    function target_density(x::AbstractVector)
        lp = logprior(x)
        return isfinite(lp) ? lp + only(loglikelihood(x)) : lp
    end

    function target_density(X::AbstractMatrix)
        lp = map(logprior, eachrow(X))
        if all(isfinite, lp)
            return lp .+ loglikelihood(X)
        end
        valid = findall(isfinite, lp)
        if !isempty(valid)
            lp[valid] .+= loglikelihood(X[valid, :])
        end
        return lp
    end

    return target_density
end

function _transport_logprior(prior::JointDistribution, x)
    supported = if prior.d isa Copulas.Copula
        all(i -> insupport(prior.m[i], x[i]), eachindex(x))
    else
        insupport(prior.d, x)
    end
    return supported ? logpdf(prior, x) : -Inf
end

"""
    variancediagnostic(posterior, Z, prior, likelihood, method::TransportMap, models = UQModel[])

Estimate half the variance of the log ratio between the unnormalized Bayesian
posterior and its fitted density. Models and densities are evaluated in physical
coordinates.

# Arguments
- `posterior` is the [`JointDistribution`](@ref) returned by [`bayesianupdating`](@ref).
- `Z` contains independent standard-normal observations in the named columns.
- `prior`, `likelihood`, and `method` are the inputs used for Bayesian updating.
- `models` can be a single model or a vector of models.
"""
function variancediagnostic(
        posterior::JointDistribution{<:TransportMapDistribution, Symbol}, Z::DataFrame,
        prior::Union{JointDistribution, Vector{<:RandomVariable{<:UnivariateDistribution}}},
        likelihood::Function, method::TransportMap,
        models::Union{UQModel, Vector{<:UQModel}} = UQModel[],
    )
    joint_prior = prior isa JointDistribution ? prior : JointDistribution(prior)
    if names(joint_prior) != names(posterior)
        throw(ArgumentError("Prior variable names and order must match the fitted posterior."))
    end
    logtarget = _transport_logtarget(joint_prior, likelihood, wrap(models), nothing, method.islog)
    return _variancediagnostic(posterior, logtarget, Z)
end
