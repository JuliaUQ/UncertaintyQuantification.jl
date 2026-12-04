using Copulas
using DataFrames
using Documenter
using DocumenterCitations
using DocumenterVitepress
using UncertaintyQuantification

format = MarkdownVitepress(;
    repo = "github.com/JuliaUQ/UncertaintyQuantification.jl", devbranch = "master", devurl = "dev"
)

DocMeta.setdocmeta!(
    UncertaintyQuantification,
    :DocTestSetup,
    :(
        using UncertaintyQuantification, Copulas, DataFrames, DisplayAs, Random;
        Random.seed!(8128)
    ),
)

bib = CitationBibliography(joinpath(@__DIR__, "references.bib"))

makedocs(;
    modules = [UncertaintyQuantification],
    plugins = [bib],
    format = format,
    sitename = "UncertaintyQuantification.jl",
    authors = "Jasper Behrensdorf and Ander Gray",
    pages = [
        "Home" => "index.md",
        "Manual" => [
            "Introduction" => "manual/introduction.md",
            "Getting Started" => "manual/gettingstarted.md",
            "Kernel Density Estimation" => "manual/kde.md",
            "Gaussian Mixture Models" => "manual/gaussianmixture.md",
            "Transport Maps" => "manual/transportmaps.md",
            "Reliability Analysis" => "manual/reliability.md",
            "Metamodelling" => "manual/metamodels.md",
            "Simulations" => "manual/simulations.md",
            "Markov Chain Monte Carlo" => "manual/markovchainmontecarlo.md",
            "Bayesian Updating" => "manual/bayesianupdating.md",
            "Parallelisation" => "manual/parallelisation.md",
            "Stochastic Dynamics" => "manual/dynamics.md",
            "High Performance Computing" => "manual/hpc.md",
        ],
        "Examples" => [
            "Gaussian Mixture Model" => "examples/inputs.md",
            "External Models" => "examples/external.md",
            "Metamodels" => "examples/metamodels.md",
            "Bayesian Updating" => "examples/bayesianupdating.md",
            "Stochastic Dynamics" => "examples/dynamics.md",
            "High Performance Computing" => "examples/hpc.md",
        ],
        "Benchmarks" => ["Subset Simulation" => "benchmarks/subset.md"],
        "API" => [
            "Inputs" => "api/inputs.md",
            "Models" => "api/models.md",
            "Reliability" => "api/reliability.md",
            "Basis Functions" => "api/basisfunctions.md",
            "ResponseSurface" => "api/responsesurface.md",
            "PolyharmonicSpline" => "api/polyharmonicspline.md",
            "Gaussian Processes" => "api/gaussianprocesses.md",
            "Simulations" => "api/simulations.md",
            "Bayesian Updating" => "api/bayesianupdating.md",
            "Maximum Likelihood" => "api/maximumlikelihood.md",
            "Transport Maps" => "api/transportmaps.md",
            "Power Spectral Density Functions" => "api/psd.md",
            "Stochastic Processes (Spectral Representation)" => "api/spectralrepresentation.md",
            "SlurmInterface" => "api/slurm.md",
            "Polynomial Chaos Expansions" => "api/polynomialchaos.md",
            "Statistics" => "api/statistics.md",
        ],
        "References" => "references.md",
    ],
    warnonly = false,
    checkdocs = :exports,
    draft = false,
    source = "src",
    build = "build",
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/JuliaUQ/UncertaintyQuantification.jl",
    target = joinpath(@__DIR__, "build"),
    branch = "gh-pages",
    devbranch = "master",
    push_preview = true,
)
