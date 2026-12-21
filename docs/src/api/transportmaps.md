# Transport Maps

```@meta
CurrentModule = UncertaintyQuantification
```

Transport maps for density transformation and variational inference.
For more information, refer to the [TransportMaps.jl documentation.](https://juliauq.github.io/TransportMaps.jl/stable/)

## Index

```@index
Pages = ["transportmaps.md"]
```

## Functions

```@docs
TransportMap
fit!(::TransportMap, ::MapTargetDensity, ::Vector{Symbol}, ::Vector{<:RandomVariable{<:UnivariateDistribution}})
fit!(::TransportMap, ::MapTargetDensity, ::Vector{Symbol}, ::Union{Nothing, MarginalMap} = nothing)
fit!(::TransportMap, ::DataFrame)
to_physical_space!(::JointDistribution{<:TransportMaps.TransportMapDistribution, Symbol}, ::DataFrame)
to_standard_normal_space!(::JointDistribution{<:TransportMaps.TransportMapDistribution, Symbol}, ::DataFrame)
variancediagnostic
```
