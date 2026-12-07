module UncertaintyQuantification

using ADTypes
using Bootstrap
using Clarabel
using Copulas
using CovarianceEstimation
using DataFrames
using Dates
using Dierckx
using DifferentiationInterface
using Distributed
using FastGaussQuadrature
using FiniteDifferences
using Format
using JuMP
using LinearAlgebra
using MeshAdaptiveDirectSearch
using Monomials
using Mooncake: Mooncake
using Mustache
using Optim
using ParameterHandling
using Primes
using QuadGK
using QuasiMonteCarlo
using Random
using Reexport
using Roots
using StatsBase
using TransportMaps
using RecipesBase

import NLSolversBase

@reexport using AbstractGPs
@reexport using Distributions

import AbstractGPs: sampleplot, sampleplot!
import Base: rand, names, copy, run, length, eltype
import Copulas: Copula
import DifferentiationInterface: derivative, jacobian, pullback, pushforward
import Distributions:
    cdf, quantile, pdf, logpdf, minimum, maximum, insupport, mean, var, sampler, std,
    median, kldivergence, mode, shape
import Statistics: mean, var, std
import TransportMaps: AbstractMapDensity, AbstractQuadratureWeights, logpdf, grad_logpdf, optimize!

abstract type UQInput end
abstract type DeterministicUQInput <: UQInput end
abstract type RandomUQInput <: UQInput end

"""
Abstract supertype for all model types
"""
abstract type UQModel end

abstract type AbstractBasis end

abstract type AbstractSimulation end
abstract type AbstractMonteCarlo <: AbstractSimulation end

"""
	AbstractBayesianMethod

Subtypes are used to dispatch to the different MCMC methods in [`bayesianupdating`](@ref).

Subtypes are:

- [`SingleComponentMetropolisHastings`](@ref)
- [`TransitionalMarkovChainMonteCarlo`](@ref)
"""
abstract type AbstractBayesianMethod end

"""
	AbstractBayesianPointEstimate

Subtypes are used to dispatch to the different point estimation methods in [`bayesianupdating`](@ref).

Subtypes are:

- [`MaximumAPosterioriBayesian`](@ref)
- [`MaximumLikelihoodBayesian`](@ref)
"""
abstract type AbstractBayesianPointEstimate end
abstract type AbstractDesignOfExperiments end

abstract type AbstractHPCScheduler end

abstract type AbstractTransportMap <: ContinuousMultivariateDistribution end

"""
    MomentConstraints

Abstract marker type identifying distribution-free p-boxes specified by moment
and support constraints. Used as the type parameter in
`AbstractProbabilityBox{MomentConstraints}`. Construct a [`MomentProbabilityBox`](@ref)
to store the checked moments and support.
"""
abstract type MomentConstraints end

"""
    AbstractProbabilityBox{T}

Abstract parent for p-boxes, parameterized by the information describing them.
[`ProbabilityBox`](@ref) uses a univariate distribution family as `T`;
[`MomentProbabilityBox`](@ref) uses [`MomentConstraints`](@ref).
Methods shared by both kinds of p-box dispatch on `AbstractProbabilityBox`.
"""
abstract type AbstractProbabilityBox{T} end

abstract type AbstractAcquisitionFunction end
abstract type AbstractGaussianProcessAcquisitionFunction <: AbstractAcquisitionFunction end
abstract type AbstractReliabilityAcquisitionFunction <: AbstractGaussianProcessAcquisitionFunction end


# Types
export AbstractAcquisitionFunction
export AbstractGaussianProcessAcquisitionFunction
export AbstractReliabilityAcquisitionFunction
export AbstractBayesianMethod
export AbstractBayesianPointEstimate
export AbstractDesignOfExperiments
export AbstractMonteCarlo
export AbstractProbabilityBox
export AbstractPowerSpectralDensity
export AbstractStochasticProcess
export AbstractSimulation
export AbstractTransportMap
export Copula
export DeterministicUQInput
export MomentConstraints
export RandomUQInput
export UQInput
export UQModel

# Structs
export AdvancedLineSampling
export AdaptiveGaussianProcess
export AdaptiveGaussianProcessMonteCarlo
export EmpiricalDistribution
export BackwardFiniteDifferences
export LinearBasisFunctionModel
export BinnedData
export BoxBehnken
export CentralComposite
export CentralFiniteDifferences
export CloughPenzien
export DeviationNumber
export DoubleLoop
export EmpiricalPSD
export ExternalModel
export SlurmInterface
export ExpectedFeasibility
export ExpectedImprovement
export ExpectedImprovementForGlobalFit
export Extractor
export FORM
export ForwardFiniteDifferences
export FractionalFactorial
export FullFactorial
export GaussianMixtureModel
export GaussianProcess
export GaussQuadrature
export HermiteBasis
export ImportanceSampling
export Interval
export IntervalVariable
export IntervalPredictorModel
export JointDistribution
export KanaiTajimi
export LaplaceEstimateBayesian
export LeastSquares
export WeightedApproximateFetekePoints
export LegendreBasis
export LineSampling
export SingleComponentMetropolisHastings
export MaximumAPosterioriBayesian
export MaximumLikelihoodBayesian
export MaximumLikelihoodEstimation
export MaximinDistance
export MaximumVariance
export Model
export MonomialBasis
export MonteCarlo
export Parameter
export PlackettBurman
export PolynomialChaosBasis
export PolynomialChaosExpansion
export PolyharmonicRadialBasis
export PolyharmonicSpline
export MomentProbabilityBox
export ProbabilityBox
export ProbabilityOfImprovement
export RadialBasedImportanceSampling
export GaussianRadialBasis
export RandomVariable
export RandomSlicing
export ResponseSurface
export ShinozukaDeodatis
export Solver
export SpectralRepresentation
export StochasticProcessModel
export SubSetInfinity
export SubSetInfinityAdaptive
export SubSetSimulation
export TransitionalMarkovChainMonteCarlo
export TransportMap
export TransportMapFromSamples
export TransportMapBayesian
export TwoLevelFactorial
export UpperConfidenceBound
export QuasiMonteCarloSampling

# Methods
export bayesianupdating
export count_rvs
export dimensions
export distribution_parameters
export doe_samples
export double_samples
export evaluate
export evaluate!
export gradient
export gradient_in_standard_normal_space
export isdistributionfree
export isimprecise
export linear_binning
export logpdf
export mapfromdensity
export mapfromsamples
export mean
export multivariate_indices
export optimize_hyperparameters
export pdf
export periodogram
export polynomialchaos
export probability_of_failure
export propagate_intervals!
export quadrature_nodes
export quadrature_weights
export rand
export refine!
export reliability
export sample
export sample!
export sobolindices
export kucherenkoindices
export to_physical_space!
export to_standard_normal_space!
export variancediagnostic
export verify

include("util/binning.jl")
include("util/fourier-transform.jl")
include("util/wrap.jl")
include("util/kde.jl")

include("inputs/empiricaldistribution.jl")
include("inputs/inputs.jl")
include("inputs/parameter.jl")

include("inputs/imprecise/interval.jl")
include("inputs/imprecise/p-box.jl")
include("inputs/imprecise/moment-p-box.jl")

include("inputs/randomvariables/randomvariable.jl")
include("inputs/randomvariables/distributionparameters.jl")
include("inputs/gaussianmixtures.jl")
include("inputs/jointdistribution.jl")
include("inputs/transportmaps.jl")

include("dynamics/psd.jl")
include("inputs/stochasticprocesses/spectralrepresentation.jl")
include("inputs/stochasticprocesses/models.jl")

include("models/basisfunctions/monomialbasis.jl")
include("models/basisfunctions/radialbasis.jl")
include("models/basisfunctions/basisfunctionmodels.jl")
include("models/external/solver.jl")
include("models/external/extractor.jl")
include("models/external/externalmodel.jl")
include("models/model.jl")
include("models/imprecise/propagation.jl")
include("models/polyharmonicspline.jl")
include("models/responsesurface.jl")
include("models/slicingmodel.jl")
include("models/gp/parameterization.jl")
include("models/gp/hyperparametertuning.jl")
include("models/gp/gaussianprocess.jl")
include("models/gp/adaptivegaussianprocess.jl")
include("models/gp/gp_acquisitionfunction.jl")
include("models/ipm.jl")
include("models/models.jl")

include("hpc/slurm.jl")

include("models/pce/pcebases.jl")
include("models/pce/polynomialchaosexpansion.jl")

include("modelupdating/bayesianMAP.jl")
include("modelupdating/bayesianTM.jl")
include("modelupdating/bayesianupdating.jl")

include("sensitivity/finitedifferences.jl")
include("sensitivity/gradient.jl")

include("simulations/doe.jl")
include("simulations/linesampling.jl")
include("simulations/montecarlo.jl")
include("simulations/adaptivegaussianprocessmontecarlo.jl")
include("simulations/radialbasedimportancesampling.jl")
include("simulations/subset.jl")

include("reliability/form.jl")
include("simulations/importancesampling.jl")
include("reliability/probabilityoffailure.jl")
include("reliability/probabilityoffailure_imprecise.jl")
include("sensitivity/sobolindices.jl")
include("sensitivity/kucherenkoindices.jl")

include("util/imprecise.jl")

include("plotting/plot_recipes.jl")
end
