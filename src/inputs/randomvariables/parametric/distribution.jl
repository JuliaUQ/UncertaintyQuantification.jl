function to_standard_normal_space!(
        rv::RandomVariable{<:UnivariateDistribution}, x::DataFrame
    )
    x[!, rv.name] = _marginal_transform.(Normal(), rv.dist, x[:, rv.name])
    return nothing
end

function to_physical_space!(rv::RandomVariable{<:UnivariateDistribution}, x::DataFrame)
    x[!, rv.name] = _marginal_transform.(rv.dist, Normal(), x[:, rv.name])
    return nothing
end

function to_standard_normal_space!(rv::RandomVariable{<:Normal}, x::DataFrame)
    μ, σ = params(rv.dist)
    # do nothing for standard normal rv
    if μ == 0.0 && σ == 1.0
        return nothing
    else
        x[!, rv.name] = (x[:, rv.name] .- μ) ./ σ
        return nothing
    end
end

function to_physical_space!(rv::RandomVariable{<:Normal}, x::DataFrame)
    μ, σ = params(rv.dist)
    # do nothing for standard normal rv
    if μ == 0.0 && σ == 1.0
        return nothing
    else
        x[!, rv.name] = x[:, rv.name] .* σ .+ μ
        return nothing
    end
end

function _marginal_transform(
        target_dist::UnivariateDistribution,
        source_dist::UnivariateDistribution,
        value,
    )
    return quantile(target_dist, cdf(source_dist, value))
end

# numerically more stable iso-probabilistic transform in log-space for continuous distribution
function _marginal_transform(
        target_dist::ContinuousUnivariateDistribution,
        source_dist::ContinuousUnivariateDistribution,
        value
    )
    # Use the smaller tail in log space to avoid losing tail information when the
    # ordinary CDF rounds to 0 or 1.
    log_lower_tail = logcdf(source_dist, value)
    if log_lower_tail <= log(0.5)
        return invlogcdf(target_dist, log_lower_tail)
    end

    log_upper_tail = logccdf(source_dist, value)
    return invlogccdf(target_dist, log_upper_tail)
end
