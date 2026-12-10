"""
    Model(f::Function, name::Symbol)

The function `f` must accept a `DataFrame` and return the result of the model for each row in the `DataFrame` as a vector. The `name` is used to add the output to the `DataFrame`.

"""
struct Model <: UQModel
    func::Function
    name::Symbol
end

"""
    ParallelModel(f::Function, name::Symbol)

The  `ParallelModel`  does what the `Model` does with a small difference. The function `f` is passed a `DataFrameRow` not the full `DataFrame`.
If workers (through `Distributed`) are present, the rows are evaluated in parallel.

"""
struct ParallelModel <: UQModel
    func::Function
    name::Symbol
end

function (m::Model)(df::DataFrame)
    return m.func(df)
end

function (m::ParallelModel)(df::DataFrame)
    return pmap(m.func, eachrow(df))
end

"""
    evaluate!(m::Model, df::DataFrame)

Calls `m.func` with `df` and adds the result to the `DataFrame` as a column `m.name`
"""
function evaluate!(m::Model, df::DataFrame)
    df[!, m.name] = m.func(df)
    return nothing
end

"""
    evaluate!(m::ParallelModel, df::DataFrame)

Calls `m.func` for each row of `df` and adds the result to the `DataFrame` as a column `m.name`.
If workers are added through `Distributed`, the rows will be evaluated in parallel.
"""
function evaluate!(m::ParallelModel, df::DataFrame)
    df[!, m.name] = pmap(m.func, eachrow(df))
    return nothing
end

function evaluate!(models::Vector{<:UQModel}, df::DataFrame; sim_folder::String = Dates.format(now(), "YYYY-mm-dd-HH-MM-SS"), subset_lvl = nothing, sample_folder = nothing, is_subsetinfinity = false, add_num = true)
    # use same working directory for all external models
    for m in models
        if isa(m, ExternalModel)
            evaluate!(m, df, sim_folder = sim_folder, subset_lvl = subset_lvl, sample_folder = sample_folder, is_subsetinfinity = is_subsetinfinity, add_num = add_num)
        else
            evaluate!(m, df)
        end
    end
    return nothing
end
