"""
    isimprecise(i::UQInput)

Returns `true` if input `i` is imprecise.
"""
isimprecise(_::UQInput) = false

isimprecise(rv::RandomVariable{<:AbstractProbabilityBox}) = true

isimprecise(i::IntervalVariable) = true

function isimprecise(jd::JointDistribution{<:Copulas.Copula, <:RandomVariable})
    return any(isimprecise.(jd.m))
end

"""
    isimprecise(m::UQModel)

Returns `true` if model `m` is imprecise.
"""
isimprecise(_::UQModel) = false

isimprecise(ipm::IntervalPredictorModel) = true

"""
    isimprecise(inputs::AbstractVector{<:UQInput}, models::AbstractVector{<:UQModel})

Returns `true` if any of the `inputs` or `models` is imprecise.
"""
function isimprecise(inputs::AbstractVector{<:UQInput}, models::AbstractVector{<:UQModel})
    return isimprecise(inputs) || isimprecise(models)
end

"""
    isimprecise(inputs::AbstractVector{<:UQInput})
    
Returns `true` if any of the `inputs` is imprecise.
"""
function isimprecise(inputs::AbstractVector{<:UQInput})
    return any(isimprecise.(inputs))
end
"""
    isimprecise(models::AbstractVector{<:UQModel})

Returns `true` if any of the `models` is imprecise.
"""
function isimprecise(models::AbstractVector{<:UQModel})
    return any(isimprecise.(models))
end

"""
    isdistributionfree(i::UQInput)

Returns `true` if input `i` is a distribution-free p-box random variable or a
joint distribution containing at least one such marginal.
"""
isdistributionfree(::UQInput) = false

isdistributionfree(::RandomVariable{<:AbstractProbabilityBox{MomentConstraints}}) = true

function isdistributionfree(jd::JointDistribution{<:Copulas.Copula, <:RandomVariable})
    return any(isdistributionfree, jd.m)
end

"""
    isdistributionfree(inputs::AbstractVector{<:UQInput})

Returns `true` if any input is or contains a distribution-free p-box.
"""
function isdistributionfree(inputs::AbstractVector{<:UQInput})
    return any(isdistributionfree, inputs)
end
