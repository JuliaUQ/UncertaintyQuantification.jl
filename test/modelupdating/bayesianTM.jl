@testsnippet TMBMU1 begin
    using TransportMaps
    prior = RandomVariable.([Uniform(-10, 10), Uniform(-10, 10)], [:x1, :x2])

    loglikelihood = (x1, x2) -> logpdf.(Normal(), x1) + logpdf.(Normal(), x2 - x1 .^ 2)

    logL = Model(df -> loglikelihood(df.x1, df.x2), :L)

    map = PolynomialMap(2, 2, Normal(), Softplus())
    quadrature = GaussHermiteWeights(3, 2)
end

@testitem "TM BMU - Transformations: With density transform" setup = [TMBMU1, TestSetup] begin
    fitted_map = deepcopy(map)
    method = TransportMap(fitted_map, quadrature)
    tm_result = bayesianupdating(prior, df -> df.L, method, logL)
    @test !iszero(getcoefficients(fitted_map))

    @test tm_result isa JointDistribution
    @test tm_result.d isa TransportMapDistribution
    @test length(tm_result.m) == 2

    posterior_samples = sample(tm_result, 10)
    @test nrow(posterior_samples) == 10
end

@testitem "TM BMU - Transformations: No density transform" setup = [TMBMU1, TestSetup] begin
    likelihood = df -> begin
        @assert all(abs.(df.x1) .<= 10) && all(abs.(df.x2) .<= 10)
        return df.L
    end
    method = TransportMap(deepcopy(map), quadrature; transform_marginals = false)
    tm_result = bayesianupdating(JointDistribution(prior), likelihood, method, [logL])
    @test !iszero(getcoefficients(tm_result.d.map))
end

@testitem "TM BMU - Normal and Uniform references" setup = [TestSetup] begin
    import Optim
    using TransportMaps

    prior = [RandomVariable(Normal(2.0, 1.5), :x)]
    model = Model(df -> 2 .* df.x, :prediction)
    observation = Normal(6.0, 1.6)
    posterior_variance = inv(1 / 1.5^2 + 1 / 0.8^2)
    posterior_mean = posterior_variance * (2 / 1.5^2 + 3 / 0.8^2)
    exact_posterior = Normal(posterior_mean, sqrt(posterior_variance))
    exact_target = MapTargetDensity(x -> logpdf(exact_posterior, x[1]))
    Z = DataFrame(x = [-1.0, -0.5, 0.0, 0.5, 1.0])

    for (reference, quadrature_weights, islog) in (
            (Normal(), GaussHermiteWeights, true),
            (Uniform(0, 1), GaussLegendreWeights, false),
            (Uniform(-1, 1), GaussLegendreWeights, true),
        )
        map = PolynomialMap(1, 5, reference)
        quadrature = quadrature_weights(12, map)
        options = Optim.Options(iterations = 250)
        method = TransportMap(map, quadrature; optimizer = Optim.LBFGS(), optim_options = options, islog)
        likelihood = islog ?
            df -> logpdf.(observation, df.prediction) : df -> pdf.(observation, df.prediction)
        posterior = bayesianupdating(prior, likelihood, method, model)

        @test method isa AbstractBayesianMethod
        @test method.quadrature === quadrature
        @test method.optim_options === options
        @test posterior.d.map.layers[end] isa MarginalMap
        @test only(mean(posterior.d; quad = quadrature)) ≈ posterior_mean atol = 0.03
        @test only(std(posterior.d; quad = quadrature)) ≈ sqrt(posterior_variance) atol = 0.05
        @test variancediagnostic(posterior, Z, prior, likelihood, method, model) ≈
            variancediagnostic(posterior, exact_target, Z) atol = 1.0e-12

        df = DataFrame(x = [2.0, 3.0])
        to_standard_normal_space!(posterior, df)
        @test all(isfinite, df.x)
        to_physical_space!(posterior, df)
        @test df.x ≈ [2.0, 3.0] atol = 1.0e-5
    end
end

@testitem "TM BMU - Correlated prior in physical space" setup = [TestSetup] begin
    using TransportMaps

    covariance = [1.0 0.5; 0.5 1.0]
    prior = JointDistribution(MvNormal([2.0, 1.0], covariance), [:x, :y])
    likelihood = df -> pdf.(Normal(3.0, 1.0), df.x) .* pdf.(Normal(0.0, 1.0), df.y)
    map = PolynomialMap(2, 1)
    method = TransportMap(map; islog = false, transform_marginals = false)
    posterior = bayesianupdating(prior, likelihood, method)

    precision = inv(covariance)
    posterior_covariance = inv(precision + [1.0 0.0; 0.0 1.0])
    posterior_mean = posterior_covariance * (precision * [2.0, 1.0] + [3.0, 0.0])
    @test posterior.d.map === map
    @test mean(posterior) ≈ posterior_mean atol = 1.0e-5
    @test cov(posterior.d) ≈ posterior_covariance atol = 1.0e-5
    Z = DataFrame(x = [-0.5, 0.0, 0.5, 1.0], y = [0.2, 1.0, -1.0, 0.5])
    @test variancediagnostic(posterior, Z, prior, likelihood, method) ≈ 0.0 atol = 1.0e-10
end

@testitem "TM BMU - Transformations: Invalid inputs" setup = [TMBMU1, TestSetup] begin
    method = TransportMap(map)
    @test_throws DimensionMismatch bayesianupdating(prior[1:1], df -> df.L, method, logL)
    @test_throws DimensionMismatch TransportMap(map, GaussHermiteWeights(3, 1))
    correlated = JointDistribution(MvNormal(zeros(2), [1.0 0.5; 0.5 1.0]), [:x1, :x2])
    @test_throws ArgumentError bayesianupdating(correlated, df -> df.L, method, logL)
    forward_mode = TransportMap(map, quadrature; gradient = AutoForwardDiff())
    @test_throws AssertionError bayesianupdating(prior, df -> df.L, forward_mode, logL)
end

@testitem "TM BMU - Transformations: External Model" setup = [TMBMU1, TestSetup] begin
    sourcedir = tempdir()
    sourcefile = ["radius.jl"]

    radius = Extractor(
        base -> begin
            return parse(Float64, readline(joinpath(base, "out.txt")))
        end, :r
    )

    binary = joinpath(Sys.BINDIR, "julia")
    solver = Solver(binary, "radius.jl")

    ext = ExternalModel(sourcedir, sourcefile, radius, solver)
    method = TransportMap(map, quadrature; gradient = AutoMooncake())
    @test_throws AssertionError bayesianupdating(prior, df -> df.L, method, ext)
end

@testsnippet TMBMU2 begin
    using TransportMaps
    N_binom = 15
    data_binom = [1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1] # p = 0.8

    N_normal = 25
    data_normal_var = [
        3.1170072530410713,
        5.793425513286137,
        3.019644523423345,
        4.198492885643784,
        4.3404411932408005,
        5.338786752835615,
        1.6563692415479587,
        3.496696575234516,
        5.093428444721792,
        5.091321607109399,
        4.994437068835541,
        4.285932709130585,
        1.6751627811539134,
        5.51537861306012,
        2.4998958266295026,
        7.065078073070958,
        5.005937831600564,
        3.9349403146434914,
        3.9340063190556913,
        4.400921498325048,
        5.276032641042012,
        4.034478885301326,
        7.5811254216258215,
        6.468279762464751,
        4.416669261547403,
    ] # μ = 4, σ² = 5

    data_normal_mean = [
        3.2447586269995603,
        7.31570639905421,
        2.9583720841640524,
        2.7006645805494793,
        -5.390670487961957,
        13.222284857030616,
        4.274588755848634,
        6.92516681771173,
        -14.259515860959095,
        2.8938242850671676,
        8.702867817886007,
        17.60466794732554,
        -3.791069613048381,
        3.8733459676840587,
        5.010069312798485,
        -1.8534537575475099,
        10.843101672796852,
        -1.7035437372547804,
        -1.8363450654785087,
        -2.929811781116549,
        -1.6820361524479646,
        -1.5074002658326515,
        1.2143899492909962,
        2.9977426550531416,
        3.9469743716484778,
    ] # μ = 4, σ = 5

    function binomialinferencebenchmark(method::TransportMap, prior::Beta{Float64})
        alpha0 = prior.α
        beta0 = prior.β

        alpha_posterior = alpha0 + sum(data_binom)
        beta_posterior = beta0 + N_binom - sum(data_binom)

        analytic_mean = alpha_posterior / (alpha_posterior + beta_posterior)
        analytic_var =
            alpha_posterior * beta_posterior /
            ((alpha_posterior + beta_posterior)^2 * (alpha_posterior + beta_posterior + 1))

        function loglikelihood(df)
            return [
                sum(logpdf.(Binomial.(N_binom, df_i.x), sum(data_binom))) for
                    df_i in eachrow(df)
            ]
        end

        tm = bayesianupdating([RandomVariable(prior, :x)], loglikelihood, method)

        return tm, analytic_mean, sqrt(analytic_var)
    end

    function normalmeanbenchmark(method::TransportMap, prior::Normal{Float64})
        std_fixed = 5     # Fixed

        prior_mean = prior.μ
        prior_std = prior.σ

        analytic_std = 1 / ((1 / prior_std^2) + (N_normal / std_fixed^2))
        analytic_mean =
            analytic_std * (prior_mean / prior_std^2 + sum(data_normal_mean) / std_fixed^2)

        function loglikelihood(df)
            return [
                sum(logpdf.(Normal.(df_i.x, std_fixed), data_normal_mean)) for
                    df_i in eachrow(df)
            ]
        end

        tm = bayesianupdating([RandomVariable(prior, :x)], loglikelihood, method)

        return tm, analytic_mean, analytic_std
    end

    function normalvarbenchmark(method::TransportMap, prior::InverseGamma)
        mean_fixed = 4     # Fixed

        prior_shape = prior.invd.α
        prior_scale = prior.θ

        posterior_shape = prior_shape + N_normal / 2
        posterior_scale = prior_scale + sum((data_normal_var .- mean_fixed) .^ 2) / 2

        posterior_exact = InverseGamma(posterior_shape, posterior_scale)

        function loglikelihood(df)
            return [
                sum(logpdf.(Normal.(mean_fixed, sqrt(df_i.x)), data_normal_var)) for
                    df_i in eachrow(df)
            ]
        end

        tm = bayesianupdating([RandomVariable(prior, :x)], loglikelihood, method)

        return tm, mean(posterior_exact), std(posterior_exact)
    end
end

@testitem "TM BMU - Benchmark: TM normalmeanbenchmark" setup = [TMBMU2] begin
    prior = Normal(2, 10)

    map = PolynomialMap(1, 2)
    quad = GaussHermiteWeights(10, map)

    tm_opt, analytic_mean, analytic_std = normalmeanbenchmark(TransportMap(map, quad), prior)

    tm_mean = only(mean(tm_opt))

    df = sample(tm_opt, 5000)
    tm_mean_samples = mean(df.x)

    @test tm_mean ≈ analytic_mean rtol = 0.1
    @test tm_mean_samples ≈ analytic_mean rtol = 0.1
    @test std(df.x) ≈ analytic_std rtol = 0.1
end

@testitem "TM BMU - Benchmark: TM binomialinferencebenchmark" setup = [TMBMU2] begin
    prior = Beta(1, 1)

    map = PolynomialMap(1, 2)
    quad = GaussHermiteWeights(10, map)

    tm_opt, analytic_mean, analytic_std = binomialinferencebenchmark(TransportMap(map, quad), prior)

    tm_mean = only(mean(tm_opt))

    df = sample(tm_opt, 5000)
    tm_mean_samples = mean(df.x)

    @test tm_mean ≈ analytic_mean rtol = 0.1
    @test tm_mean_samples ≈ analytic_mean rtol = 0.1
    @test std(df.x) ≈ analytic_std rtol = 0.1
end

@testitem "TM BMU - Benchmark: TM normalvarbenchmark " setup = [TMBMU2] begin
    prior = InverseGamma(30, 100)

    map = PolynomialMap(1, 2)
    quad = GaussHermiteWeights(10, map)

    tm_opt, analytic_mean, analytic_std = normalvarbenchmark(TransportMap(map, quad), prior)

    tm_mean = only(mean(tm_opt))

    df = sample(tm_opt, 5000)
    tm_mean_samples = mean(df.x)

    @test tm_mean ≈ analytic_mean rtol = 0.1
    @test tm_mean_samples ≈ analytic_mean rtol = 0.1
    @test std(df.x) ≈ analytic_std rtol = 0.1
end
