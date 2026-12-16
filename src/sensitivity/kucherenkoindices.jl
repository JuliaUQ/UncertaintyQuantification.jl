const _kucherenko_table_types = [Symbol[], Float64[], Float64[]]
const _kucherenko_table_header = [
    "Variables", "FirstOrder", "TotalEffect",
]

"""
    kucherenkoindices(models::Vector{<:UQModel}, inputs::Vector{<:UQInput}, output::Symbol, sim::AbstractMonteCarlo)

Computes first order and total effect Kucherenko indices for `output`. Unlike Sobol indices
these also work for dependent inputs, e.g. variables in a `JointDistribution`.

The conditional samples are drawn from the joint distribution, so with `N` samples in `sim`
and `M` random variables the models are evaluated `N * (2M + 1)` times.
Returns a `DataFrame` with the columns `Variables`, `FirstOrder` and `TotalEffect`.

Based on Kucherenko et al. (2012), doi:10.1016/j.cpc.2011.12.020.
"""
function kucherenkoindices(
        models::Vector{<:UQModel},
        inputs::Vector{<:UQInput},
        output::Symbol,
        sim::AbstractMonteCarlo
    )
    indices = DataFrame(_kucherenko_table_types, _kucherenko_table_header)

    samples = sample(inputs, sim)
    evaluate!(models, samples)

    # This limits currently to only one JointDistribution
    jd_list = filter(i -> isa(i, JointDistribution), inputs)
    jd = isempty(jd_list) ? nothing : first(jd_list)

    all_random_vars = Symbol[]
    for input in inputs
        if isa(input, JointDistribution)
            append!(all_random_vars, names(input))
        elseif isa(input, RandomVariable)
            push!(all_random_vars, input.name)
        end
    end

    jd_names = jd !== nothing ? Set(names(jd)) : Set()

    Y_orig = Vector(samples[:, output])
    total_var = var(Y_orig)

    all_cols = Set(Symbol.(names(samples)))
    non_jd_cols = setdiff(all_cols, union(jd_names, Set([output])))

    indep_rvs_by_name = Dict()
    for input in inputs
        if isa(input, RandomVariable) && input.name ∉ jd_names
            indep_rvs_by_name[input.name] = input
        end
    end

    for i in all_random_vars
        if i in jd_names
            cols_to_pass = union(Set([i]), non_jd_cols)
            i_cond_samples = sample(jd, samples[:, collect(cols_to_pass)])

            for (indep_name, indep_rv) in indep_rvs_by_name
                resampled_indep = sample(indep_rv, size(samples, 1))
                i_cond_samples[!, indep_name] = resampled_indep[!, indep_name]
            end
        else
            i_cond_samples = copy(samples)
            if jd !== nothing
                jd_cols = collect(jd_names)
                resampled_jd = sample(jd, size(samples, 1))
                i_cond_samples[!, jd_cols] = resampled_jd[!, jd_cols]
            end

            for (indep_name, indep_rv) in indep_rvs_by_name
                if indep_name != i
                    resampled_indep = sample(indep_rv, size(samples, 1))
                    i_cond_samples[!, indep_name] = resampled_indep[!, indep_name]
                end
            end
        end
        evaluate!(models, i_cond_samples)

        Y_cond = Vector(i_cond_samples[:, output])
        S_i = (mean(Y_orig .* Y_cond) - mean(Y_orig)^2) / total_var  # Kucherenko et. al. 2012  Eq. 5.3

        if i in jd_names
            other_jd_vars = setdiff(jd_names, [i])
            cols_to_pass = union(other_jd_vars, non_jd_cols)
            other_cond_samples = sample(jd, samples[:, collect(cols_to_pass)])
        else
            other_cond_samples = copy(samples)
            resampled_i = sample(indep_rvs_by_name[i], size(samples, 1))
            other_cond_samples[!, i] = resampled_i[!, i]
        end

        evaluate!(models, other_cond_samples)

        Y_cond = Vector(other_cond_samples[:, output])
        ST_i = mean((Y_orig .- Y_cond) .^ 2) / (2 * total_var) # Kucherenko et. al. 2012 Eq. 5.4

        push!(indices, [i, S_i, ST_i])
    end

    return indices
end

"""
    kucherenkoindices(models::Vector{<:UQModel}, inputs::Vector{<:UQInput}, outputs::Vector{Symbol}, sim::AbstractMonteCarlo)

Same as above, but for several outputs at once. Returns a `Dict` that maps each output name
to its `DataFrame` of indices.
"""
function kucherenkoindices(
        models::Vector{<:UQModel},
        inputs::Vector{<:UQInput},
        outputs::Vector{Symbol},
        sim::AbstractMonteCarlo
    )
    # Extract the JointDistribution to get variable names
    jd = first(filter(i -> isa(i, JointDistribution), inputs))
    random_names = names(jd)

    indices = Dict(
        [
            (name, DataFrame(_kucherenko_table_types, _kucherenko_table_header)) for name in outputs
        ]
    )

    for output in outputs

        output_indices = kucherenkoindices(models, inputs, output, sim)

        for (i, var_name) in enumerate(random_names)
            output_indices[i, :Variables] = var_name
        end

        indices[output] = output_indices
    end

    return length(outputs) > 1 ? indices : indices[outputs[1]]
end

function kucherenkoindices(
        models::Vector{<:UQModel},
        inputs::UQInput,
        outputs::Vector{Symbol},
        sim::AbstractMonteCarlo
    )
    return kucherenkoindices(models, [inputs], outputs, sim)
end


function kucherenkoindices(
        models::UQModel,
        inputs::Vector{<:UQInput},
        outputs::Symbol,
        sim::AbstractMonteCarlo
    )
    return kucherenkoindices([models], inputs, [outputs], sim)
end

function kucherenkoindices(
        models::Vector{<:UQModel},
        inputs::UQInput,
        outputs::Symbol,
        sim::AbstractMonteCarlo
    )
    return kucherenkoindices(models, [inputs], [outputs], sim)
end

function kucherenkoindices(
        models::UQModel,
        inputs::UQInput,
        outputs::Symbol,
        sim::AbstractMonteCarlo
    )
    return kucherenkoindices([models], [inputs], [outputs], sim)
end

function kucherenkoindices(
        models::UQModel,
        inputs::Vector{<:UQInput},
        outputs::Vector{Symbol},
        sim::AbstractMonteCarlo
    )
    return kucherenkoindices([models], inputs, outputs, sim)
end


"""
    kucherenkoindices(df::DataFrame, output_symbol::Symbol; min_bin_sample = nothing, min_bin_sample_multi_dims::Int = 25)

Estimates Kucherenko indices from samples you already have, without evaluating a model again.
Every column of `df` except `output_symbol` is treated as an input. The conditional
expectations are approximated by sorting the samples into bins.

- `min_bin_sample`: minimum number of samples per bin in one dimension. By default about
  100 bins are used, with at least 25 samples each.
- `min_bin_sample_multi_dims`: minimum number of samples per bin when binning over several
  dimensions (for the total effect). Around 10 to 25 works well.

This creates a good general idea with low amounts of samples but requires a lot of samples to converge to accurate numbers, so prefer the Monte Carlo version if you can
evaluate the model.
"""
function kucherenkoindices(df::DataFrame, output_symbol::Symbol; min_bin_sample = nothing, min_bin_sample_multi_dims::Int = 25)
    X, Y = Matrix(df[:, Not(output_symbol)]), Vector(df[:, output_symbol])
    n_samples, n_vars = size(X)

    num_bins = min_bin_sample === nothing ? min(100, floor(Int, n_samples / 25)) : floor(Int, n_samples / min_bin_sample)
    num_bins_multi = floor(Int, n_samples / min_bin_sample_multi_dims)

    if num_bins > 500
        @warn "More than 500 bins in single dimension: $num_bins"
    end
    if length(Y) != n_samples
        throw(ArgumentError("Number of output samples must match number of input samples"))
    end

    indices = DataFrame(_kucherenko_table_types, _kucherenko_table_header)
    input_names = Symbol.(names(df, Not(output_symbol)))
    total_var = var(Y)

    for i in 1:n_vars
        S_i = _compute_first_order_kucherenko_bins(X, Y, i, num_bins, total_var)

        ST_i = n_vars == 1 ? S_i : _compute_total_effect_kucherenko_bins(X, Y, i, num_bins_multi, total_var)

        push!(indices, [input_names[i], S_i, ST_i])
    end

    return indices
end

function _compute_first_order_kucherenko_bins(X::Matrix, Y::Vector, var_idx::Int, num_bins::Int, total_var::Float64)
    n_samples = length(Y)
    x_var = X[:, var_idx]

    quantiles = range(0, 1; length = num_bins + 1)
    bin_edges = quantile(x_var, quantiles)

    bin_means = Float64[]
    bin_weights = Float64[]

    for j in 1:num_bins
        if j == num_bins
            mask = (x_var .>= bin_edges[j]) .& (x_var .<= bin_edges[j + 1])
        else
            mask = (x_var .>= bin_edges[j]) .& (x_var .< bin_edges[j + 1])
        end

        n_bin = sum(mask)

        if n_bin > 0
            bin_mean = mean(Y[mask])
            push!(bin_means, bin_mean)
            push!(bin_weights, n_bin / n_samples)
        end
    end

    if isempty(bin_means)
        return 0.0
    end

    weighted_mean = sum(bin_weights .* bin_means)

    S_i = sum(bin_weights .* (bin_means .- weighted_mean) .^ 2) / total_var

    return S_i
end

function _compute_total_effect_kucherenko_bins(X::Matrix, Y::Vector, var_idx::Int, num_bins::Int, total_var::Float64)
    n_samples, n_vars = size(X)

    other_vars = setdiff(1:n_vars, var_idx)
    X_other = X[:, other_vars]

    bin_assignments = _assign_multidimensional_bins(X_other, num_bins)

    weighted_var_sum = 0.0
    total_weight = 0.0

    for bin_id in unique(bin_assignments)
        mask = bin_assignments .== bin_id
        n_bin = sum(mask)

        if n_bin > 1
            bin_var = var(Y[mask])
            weight = n_bin / n_samples
            weighted_var_sum += weight * bin_var
            total_weight += weight
        end
    end

    ST_i = total_weight > 0 ? weighted_var_sum / total_var : 0.0

    return ST_i
end

function _assign_multidimensional_bins(X::Matrix, num_bins::Int)
    n_samples, n_dims = size(X)
    bins_per_dim = floor(Int, num_bins^(1 / n_dims))

    quantile_edges = [quantile(X[:, j], range(0, 1; length = bins_per_dim + 1)) for j in 1:n_dims]

    bin_assignments = zeros(Int, n_samples)

    for i in 1:n_samples
        bin_id = 0
        for j in 1:n_dims
            edges = quantile_edges[j]
            x = X[i, j]
            bin_idx = searchsortedlast(edges, x)
            bin_idx = clamp(bin_idx, 1, bins_per_dim)
            bin_id += (bin_idx - 1) * (bins_per_dim^(j - 1))
        end
        bin_assignments[i] = bin_id + 1
    end

    return bin_assignments
end
