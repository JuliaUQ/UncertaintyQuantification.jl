@testitem "TransportMap from density" setup = [TestSetup] begin
    using TransportMaps

    # Define Target
    μ = [1.0, 2.0]
    Σ = [1.0 0.5; 0.5 2.0]
    target_dist = MvNormal(μ, Σ)

    log_dens = x -> logpdf(target_dist, x)
    grad_log_dens = x -> -Σ \ (x - μ)

    target = MapTargetDensity(log_dens, grad_log_dens)

    map = PolynomialMap(2, 1)
    quadrature = GaussHermiteWeights(3, 2)
    var_names = [:x1, :x2]

    method = TransportMap(map, quadrature)
    tm = fit_transport_map!(method, target, var_names)

    @test tm isa JointDistribution{TransportMapDistribution{PolynomialMap}, Symbol}
    @test tm.d.map === method.map
    @test names(tm) == var_names
    @test forwarddirection(tm.d.map) === :target

    samples = sample(tm, 100)
    @test nrow(samples) == 100
    @test all(names(samples) .== ["x1", "x2"])

    # Test pdf and logpdf
    x_test = [1.0, 2.0]
    p = pdf(tm, x_test)
    p2 = pdf(tm.d, x_test)
    @test isapprox(p, pdf(target_dist, x_test); atol = 1.0e-8)
    @test isapprox(p2, pdf(target_dist, x_test); atol = 1.0e-8)

    X_test = permutedims(Matrix(samples))
    p_vec = pdf(tm.d, X_test)
    @test length(p_vec) == 100
    @test all(p_vec .> 0)

    lp = logpdf(tm, x_test)
    lp2 = logpdf(tm.d, x_test)
    @test lp isa Float64
    @test lp ≈ log(p)
    @test lp2 ≈ log(p)

    # Test transformations
    Z = DataFrame(; x2 = randn(10), label = fill("keep", 10), x1 = randn(10))
    Z_copy = copy(Z)
    to_physical_space!(tm, Z)

    X = copy(Z)
    to_standard_normal_space!(tm, X)
    @test names(X) == names(Z_copy)
    @test X.label == Z_copy.label
    @test Matrix(X[:, var_names]) ≈ Matrix(Z_copy[:, var_names]) atol = 1.0e-8

    Z_diag = DataFrame(; x1 = randn(10), x2 = randn(10))
    vd = variancediagnostic(tm, target, Z_diag)
    @test isapprox(vd, 0; atol = 1.0e-8)

    # Test mean, var, std
    tm_mean = mean(tm.d)
    @test length(tm_mean) == 2
    @test isapprox(tm_mean, μ; atol = 1.0e-2)

    tm_var = var(tm.d)
    @test length(tm_var) == 2
    @test all(tm_var .> 0)
    @test isapprox(tm_var, [1.0, 2.0]; atol = 1.0e-1)

    tm_std = std(tm.d)
    @test length(tm_std) == 2
    @test all(tm_std .> 0)
    @test isapprox(tm_std, sqrt.([1.0, 2.0]); atol = 1.0e-1)
    @test isapprox(tm_std, sqrt.(tm_var); atol = 1.0e-10)

    # Test with custom quadrature
    quad_custom = GaussHermiteWeights(5, 2)
    tm_mean_custom = mean(tm.d; quad = quad_custom)
    @test length(tm_mean_custom) == 2
    @test isapprox(tm_mean_custom, μ; atol = 1.0e-2)

    # Sampling
    samp = rand(tm.d)
    @test length(samp) == 2
    @test insupport(tm, samp)
end

@testitem "TransportMap from samples" setup = [TestSetup] begin
    import Optim
    using TransportMaps
    # Generate samples from a known distribution
    μ = [0.5, 1.5]
    Σ = [1.5 0.3; 0.3 1.0]
    target_dist = MvNormal(μ, Σ)
    X_samples = rand(target_dist, 500)'
    X_df = DataFrame(; x1 = X_samples[:, 1], x2 = X_samples[:, 2])

    # Create transport map from samples
    map = PolynomialMap(2, 1)
    method = TransportMap(map, GaussHermiteWeights(3, map); optimizer = Optim.LBFGS())
    tm_samples = fit_transport_map!(method, X_df)

    @test names(tm_samples) == [:x1, :x2]
    @test tm_samples isa JointDistribution{TransportMapDistribution{ComposedMap}, Symbol}
    @test tm_samples.d.map.layers[end] === method.map
    @test forwarddirection(tm_samples.d.map) === :reference

    # Test sampling
    new_samples = sample(tm_samples, 50)
    @test nrow(new_samples) == 50
    @test all(names(new_samples) .== ["x1", "x2"])

    # Test pdf evaluation
    x_test = [0.5, 1.5]
    p = pdf(tm_samples, x_test)
    p2 = pdf(tm_samples.d, x_test)
    @test p isa Float64
    @test p > 0
    @test p2 > 0

    # Test pdf with matrix
    X_test = permutedims(X_samples[1:10, :])
    p_vec = pdf(tm_samples.d, X_test)
    @test length(p_vec) == 10
    @test all(p_vec .> 0)

    # Test logpdf
    lp = logpdf(tm_samples, x_test)
    lp2 = logpdf(tm_samples.d, x_test)
    @test lp isa Float64
    @test lp ≈ log(p)
    @test lp2 ≈ log(p)

    # Test transformations
    Z = DataFrame(; x1 = randn(10), x2 = randn(10))
    Z_copy = copy(Z)
    to_physical_space!(tm_samples, Z)

    X = copy(Z)
    to_standard_normal_space!(tm_samples, X)
    @test isapprox(Matrix(X), Matrix(Z_copy); atol = 1.0e-6)

    # Test mean, var, std
    tm_mean = mean(tm_samples.d)
    @test length(tm_mean) == 2
    @test isapprox(tm_mean, μ; atol = 2.0e-1)  # Approximation from samples

    tm_var = var(tm_samples.d)
    @test length(tm_var) == 2
    @test all(tm_var .> 0)
    @test isapprox(tm_var, [1.5, 1.0]; atol = 3.0e-1)  # Approximation from samples

    tm_std = std(tm_samples.d)
    @test length(tm_std) == 2
    @test all(tm_std .> 0)
    @test isapprox(tm_std, sqrt.([1.5, 1.0]); atol = 2.0e-1)  # Approximation from samples
    @test isapprox(tm_std, sqrt.(tm_var); atol = 1.0e-10)

    # Test with custom quadrature
    quad_custom = GaussHermiteWeights(5, 2)
    tm_mean_custom = mean(tm_samples.d; quad = quad_custom)
    @test length(tm_mean_custom) == 2

    samp = rand(tm_samples.d)
    @test length(samp) == 2
    @test insupport(tm_samples, samp)
end

@testitem "TransportMap with transform_density" begin
    using TransportMaps

    # Prior to transform density
    prior = RandomVariable.([Uniform(0, 5), Uniform(-2, 3)], [:x1, :x2])

    # Target in standard normal space
    target_density = x -> -0.5 * sum(x .^ 2)
    grad_target_density = x -> -x

    target = MapTargetDensity(target_density, grad_target_density)

    map = PolynomialMap(2, 1)

    tm = fit_transport_map!(TransportMap(map), target, names(prior), prior)

    @test tm.d.map.layers[end] isa MarginalMap
    @test minimum(tm) == [0.0, -2.0]
    @test maximum(tm) == [5.0, 3.0]

    # Test sampling in target space
    samples = sample(tm, 100)
    @test all(0 .<= samples.x1 .<= 5)
    @test all(-2 .<= samples.x2 .<= 3)

    # Test mean, var, std with transform_density
    tm_mean = mean(tm.d)
    @test length(tm_mean) == 2
    @test all(0 .<= tm_mean[1] .<= 5)  # Within bounds
    @test all(-2 .<= tm_mean[2] .<= 3)  # Within bounds

    tm_var = var(tm.d)
    @test length(tm_var) == 2
    @test all(tm_var .> 0)

    tm_std = std(tm.d)
    @test length(tm_std) == 2
    @test all(tm_std .> 0)
    @test isapprox(tm_std, sqrt.(tm_var); atol = 1.0e-10)

    # Test transformations
    df = sample(tm, 1000)
    to_standard_normal_space!(tm, df)
    @test isapprox(mean(df.x1), 0; atol = 3.0e-1)
    @test isapprox(mean(df.x2), 0; atol = 3.0e-1)
    to_physical_space!(tm, df)
    @test isapprox(mean(df.x1), tm_mean[1]; atol = 3.0e-1)
    @test isapprox(mean(df.x2), tm_mean[2]; atol = 3.0e-1)

    # Test pdf
    x_test = [-10.0, 0]
    @test pdf(tm, x_test) == 0
    @test logpdf(tm, x_test) == -Inf
    @test !insupport(tm, x_test)
    @test pdf(tm, [2, 0]) > 0

    # Sampling
    samp = rand(tm.d)
    @test length(samp) == 2
    @test insupport(tm, samp)
end

@testitem "TransportMap with mixed continuous marginals" begin
    using TransportMaps

    marginals = [RandomVariable(Normal(2.0, 1.0), :x), RandomVariable(Uniform(-2.0, 3.0), :y)]
    target = MapTargetDensity(x -> -0.5 * sum(abs2, x), x -> -x)
    method = TransportMap(PolynomialMap(2, 1))
    fitted = fit_transport_map!(method, target, [:x, :y], marginals)

    @test mean(fitted) ≈ [2.0, 0.5] atol = 1.0e-5
    @test minimum(fitted) == [-Inf, -2.0]
    @test maximum(fitted) == [Inf, 3.0]

    mixed_discrete = [marginals[1], RandomVariable(Bernoulli(0.3), :y)]
    @test_throws ArgumentError fit_transport_map!(method, target, [:x, :y], mixed_discrete)
end

@testitem "TransportMap with Uniform references" setup = [TestSetup] begin
    import Optim
    using TransportMaps

    samples = DataFrame(x = range(0.02, 0.98; length = 60))
    target = MapTargetDensity(x -> logpdf(Normal(), x[1]))
    z = [-2, 0, 1]

    for reference in (Uniform(0, 1), Uniform(-1, 1))
        density_map = PolynomialMap(1, 5, reference)
        quadrature = GaussLegendreWeights(5, density_map)
        from_density = fit_transport_map!(TransportMap(density_map, quadrature), target, [:x])
        sample_method = TransportMap(PolynomialMap(1, 2, reference))
        @test sample_method.quadrature isa SparseSmolyakWeights{GaussLegendreKnots}
        @test sample_method.optimizer isa Optim.LBFGS
        from_samples = @test_logs (
            :warn, "Sample fitting with a Uniform reference requires IPNewton(). Using it for this fit.",
        ) fit_transport_map!(sample_method, samples)
        @test sample_method.optimizer isa Optim.LBFGS

        for jd in (from_density, from_samples)
            df = DataFrame(x = z)
            native = reshape(quantile.(reference, cdf.(Normal(), z)), :, 1)
            map = jd.d.map
            physical = forwarddirection(map) === :target ?
                TransportMaps.evaluate(map, native) : TransportMaps.inverse(map, native)

            endpoints = reshape([minimum(reference), maximum(reference)], 2, 1)
            limits = jd === from_density ?
                TransportMaps.evaluate(map, endpoints) : TransportMaps.inverse(map, endpoints)
            @test minimum(jd) ≈ limits[1, :]
            @test maximum(jd) ≈ limits[2, :]

            to_physical_space!(jd, df)
            @test df.x ≈ vec(physical)
            to_standard_normal_space!(jd, df)
            @test df.x ≈ z atol = 2.0e-5
            @test size(sample(jd, 5)) == (5, 1)
            @test all(isfinite, mean(jd))
        end
    end

    map = PolynomialMap(1, 2, Uniform())
    sample_method = TransportMap(map; optimizer = Optim.IPNewton())
    @test_nowarn fit_transport_map!(sample_method, samples)
end

@testitem "Affine transport support with negative cross terms" setup = [TestSetup] begin
    using TransportMaps

    map = PolynomialMap(2, 1, Uniform())
    map.components[2].coefficients .= -1.0
    jd = JointDistribution(TransportMapDistribution(map), [:x, :y])
    corners = [0.0 0.0; 0.0 1.0; 1.0 0.0; 1.0 1.0]
    physical = TransportMaps.evaluate(map, corners)
    @test minimum(jd) ≈ vec(minimum(physical; dims = 1))
    @test maximum(jd) ≈ vec(maximum(physical; dims = 1))
end

@testitem "TransportMap sampling and support" setup = [TestSetup] begin
    using TransportMaps

    map = PolynomialMap(1, 1, Uniform())
    jd = JointDistribution(TransportMapDistribution(map), [:x])
    draw = sample(jd)
    @test propertynames(draw) == [:x]
    @test nrow(draw) == 1
    @test insupport(jd, draw.x)
    @test !insupport(jd, minimum(jd) .- 1)
    @test !insupport(jd, maximum(jd) .+ 1)
end

@testitem "TransportMap invalid samples" setup = [TestSetup] begin
    using TransportMaps

    for x in (Float64[], [1.0, missing], ones(4))
        method = TransportMap(PolynomialMap(1, 1))
        @test_throws ArgumentError fit_transport_map!(method, DataFrame(; x))
    end
end
