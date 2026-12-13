---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Julia
  language: julia
  name: julia
---

(diff_filters)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Differentiable Filters

```{index} single: Differentiable Filters
```

```{contents} Contents
:depth: 2
```

## Overview

Many problems in economics involve state-space models with unobserved states and noisy observations. For example, when estimating dynamic models an econometrician might have an unobserved TFP process and only observe noisy functions of aggregates such as capital and consumption from national accounts. Or within a model, an agent might have an unobserved state such as a belief about the state of the world, or a hidden match quality they are trying to learn -- as in {cite}`Jovanovic1979matching`'s model of job matching and turnover, {cite}`Jovanovic1982`'s model of firm selection and industry dynamics, and {cite}`Moscarini2005`'s equilibrium search model with learning about match quality.

The mathematical problem of estimating these unobserved states is called "filtering", where the {doc}`Kalman filter <../introduction_dynamics/kalman>` is the optimal filter given certain assumptions (e.g., a linear state-space model with Gaussian shocks).

One immediate application is estimation: the Kalman filter also computes the likelihood of a linear state-space model given observed data. If we can differentiate through the filter, we unlock gradient-based methods for estimation -- maximum likelihood via algorithms such as L-BFGS, Bayesian inference via [Hamiltonian Monte Carlo (HMC)](https://en.wikipedia.org/wiki/Hamiltonian_Monte_Carlo) or [variational inference](https://en.wikipedia.org/wiki/Variational_inference), and sensitivity analysis of filtered states with respect to model parameters. These techniques are used in {cite}`dssm`.

This lecture builds on {doc}`differentiable dynamics <differentiable_dynamics>` (differentiable simulation) and the {doc}`Kalman filter <../introduction_dynamics/kalman>` (filter theory). See {doc}`auto-differentiation <../more_julia/auto_differentiation>` for background on Enzyme.

Along the way, you will learn several patterns for writing high-performance numerical code that is both generic and AD-compatible:

* The **bang-bang (`!!`) convention** for writing a single algorithm for mutable arrays and small immutable arrays
* **Prototype-based allocation** for writing generic code that infers array types from inputs
* A **nonlinear state-space simulator** with callback-based transitions and observations, compatible with Enzyme
* A **Kalman filter** that reuses its workspace and supports both modes of AD
* Differentiating through linear solves (`ldiv!`) and Cholesky factorizations (`cholesky!`) in the log likelihood

```{caution}
This lecture assumes familiarity with in-place linear algebra and Enzyme's {ref}`activity annotations <enzyme-activity-rules>`.
```

```{code-cell} julia
---
tags: [remove-output]
---
using Pkg; pkgs = ["BenchmarkTools", "Enzyme", "EnzymeTestUtils", "Plots", "RecursiveArrayTools", "StaticArrays"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Random, Test, Enzyme, RecursiveArrayTools
using BenchmarkTools, EnzymeTestUtils, StaticArrays
using Plots
```

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
```



## The Bang-Bang Pattern for Generic Arrays

### Motivation

The best coding strategy for numerical algorithms depends on the size of the problem. Different array types and mutation patterns are appropriate at different scales.

For large vectors and matrices, allocating intermediate arrays can be costly.
Reusing preallocated buffers helps us control that cost (see {ref}`in-place-functions`).
Enzyme can also differentiate functions that allocate their own buffers, as we will see below.

For small, fixed-size problems, the compiler can often eliminate temporary arrays when we use `SVector` and `SMatrix` from [StaticArrays.jl](https://juliaarrays.github.io/StaticArrays.jl/stable/).
These types are immutable, so an operation must return a new value.
We would like to use the same algorithm for these types and for ordinary Julia vectors and matrices.

### The `!!` Convention

One approach is a pattern called the "bang-bang" convention.

A function `f!!` **always returns its result** and **tries to mutate in-place when possible**.

For the arrays we use below, `ismutable(Y)` distinguishes `Vector` and `Matrix` from `SVector` and `SMatrix`.
In the first case, we can call `mul!(Y, A, B)` and return `Y`.
In the second, we return `A * B`.
In either case, the caller writes `Y = mul!!(Y, A, B)`.

### Key `!!` Utilities

| Function | Mutable path | Immutable path | Use case |
|----------|-------------|----------------|----------|
| `mul!!(Y, A, B)` | `mul!(Y,A,B); return Y` | `return A*B` | Matrix/vector multiply |
| `mul!!(Y, A, B, alpha, beta)` | `mul!(Y,A,B,alpha,beta); return Y` | `return alpha*(A*B) + beta*Y` | $Y = \alpha A B + \beta Y$ |
| `muladd!!(Y, A, B)` | `mul!(Y,A,B,1.0,1.0); return Y` | `return Y + A*B` | `Y += A*B` |
| `copyto!!(Y, X)` | `copyto!(Y,X); return Y` | `return X` | Copy data |

```{code-cell} julia
@inline function mul!!(Y, A, B)
    if ismutable(Y)
        return mul!(Y, A, B)
    else
        return A * B
    end
end

@inline function mul!!(Y, A, B, alpha, beta)
    if ismutable(Y)
        return mul!(Y, A, B, alpha, beta)
    else
        return alpha * (A * B) + beta * Y
    end
end

@inline muladd!!(Y, A, B) = mul!!(Y, A, B, 1.0, 1.0)
```

We also define no-op specializations for `nothing` arguments. This lets us write generic code that handles optional components -- for example, a model with or without observation noise -- using a single code path. If `H = nothing`, then `muladd!!(y, H, v)` simply returns `y` unchanged without any branching at runtime.

```{code-cell} julia
@inline muladd!!(Y, ::Nothing, B) = Y
@inline muladd!!(Y, A, ::Nothing) = Y
@inline muladd!!(Y, ::Nothing, ::Nothing) = Y

@inline function copyto!!(Y, X)
    if ismutable(Y)
        copyto!(Y, X)
        return Y
    else
        return X
    end
end
```

### Prototype-Based Allocation

We use an existing array as a template for a workspace.
For ordinary arrays, `similar` returns uninitialized storage, so we write each entry before reading it.
For `SVector` and `SMatrix`, `similar` would give us a mutable array. We use an immutable zero of the desired shape instead.

```{code-cell} julia
@inline alloc_like(x::AbstractArray) = similar(x)
@inline alloc_like(x::Union{SVector, SMatrix}) = zero(x)

@inline alloc_like(x::AbstractArray, dims::Int...) = similar(x, dims...)
@inline alloc_like(::SVector{N, T}, n::Int) where {N, T} = zeros(SVector{n, T})
@inline function alloc_like(::SMatrix{N, M, T}, n::Int, m::Int) where {N, M, T}
    return zeros(SMatrix{n, m, T})
end
```

## High-Performance Nonlinear State-Space Simulation

Here we will make a variation on the simulation in {doc}`differentiable dynamics <differentiable_dynamics>`, but with a more flexible interface that supports arbitrary nonlinear state transitions and observation functions via callbacks, and is compatible with Enzyme.jl for AD.

### Arrays-of-Arrays Storage

With the `!!` pattern, the natural data structure is `Vector{Vector{Float64}}` or `Vector{SVector{N,Float64}}`. This enables a single simulation function for both mutable and static arrays.

### The `simulate_ssm!` Function

The model is

$$
x_{t+1} = f(x_t, w_{t+1}, p, t), \qquad y_t = g(x_t, p, t) + H v_t, \quad v_t \sim N(0, I)
$$

where $f$ and $g$ can be **arbitrary nonlinear functions**, but the observation noise is assumed **additive Gaussian** with $v_t \sim N(0, I)$.

To implement this for both static and preallocated arrays, the state transition callback `f!!(x_next, x, w, p, t)` implements the full $f(\cdot)$ (including process noise), while the observation callback `g!!(y, x, p, t)` implements only the deterministic component $g(\cdot)$. The simulator adds the Gaussian observation noise $H v_t$ separately via `muladd!!`. Both callbacks follow the `!!` convention -- they attempt to mutate the first argument in-place but always return the result. Passing `H = nothing` drops the observation noise entirely thanks to the no-op specializations above.

```{code-cell} julia
@inline function simulate_ssm!(x, y, f!!, g!!, x_0, w, v, H, p)
    T = length(w)

    # Initialize first state
    x[1] = copyto!!(x[1], x_0)

    @inbounds for t in 1:T
        x[t + 1] = f!!(x[t + 1], x[t], w[t], p, t - 1)
        y[t] = g!!(y[t], x[t], p, t - 1)
        y[t] = muladd!!(y[t], H, v[t])
    end

    # Final observation
    y[T + 1] = g!!(y[T + 1], x[T + 1], p, T)
    y[T + 1] = muladd!!(y[T + 1], H, v[T + 1])

    return nothing
end
```

### Linear State-Space Callbacks

As a concrete example, we define callbacks for the linear state-space model. The state transition callback implements $f(x_t, w_{t+1}) = Ax_t + Cw_{t+1}$, while the observation callback implements only the noiseless part $g(x_t) = Gx_t$. The full observation is $y_t = g(x_t) + Hv_t = Gx_t + Hv_t$, where the $Hv_t$ term is added by `simulate_ssm!`.

```{code-cell} julia
@inline function f_lss!!(x_p, x, w, p, t)
    x_p = mul!!(x_p, p.A, x)
    return muladd!!(x_p, p.C, w)
end

@inline function g_lss!!(y, x, p, t)
    return mul!!(y, p.G, x)
end
```

### Example: Small Linear State-Space Model

We set up a small $N=2$ model with two coupled states and two observables. The transition matrix $A$ has off-diagonal terms, so both states interact and move jointly. Both states receive independent shocks through $C$, and both are directly observed through $G = I$ with small measurement noise $H$.

```{code-cell} julia
Random.seed!(42)

A = [0.9 0.1; -0.1 0.8]    # coupled states: cross-feedback
C = [0.1 0.0; 0.0 0.1]     # independent shocks to each state
G = [1.0 0.0; 0.0 1.0]     # both states observed directly
H = [0.05 0.0; 0.0 0.05]   # small observation noise
model = (; A, C, G, H)

N = size(A, 1)     # state dimension
M = size(G, 1)     # observation dimension
K = size(C, 2)     # state noise dimension
L = size(H, 2)     # observation noise dimension
T = 50

x_0 = zeros(N)

# Generate noise sequences (arrays of arrays)
w = [randn(K) for _ in 1:T]
v = [randn(L) for _ in 1:(T + 1)]

# Allocate output arrays using prototypes
x = [alloc_like(x_0) for _ in 1:(T + 1)]
y = [alloc_like(x_0, M) for _ in 1:(T + 1)]

simulate_ssm!(x, y, f_lss!!, g_lss!!, x_0, w, v, H, model)

time = 0:T
plot(time, [x[t][1] for t in 1:(T + 1)], lw = 2, label = "x₁",
     xlabel = "t", ylabel = "state", title = "State Paths")
plot!(time, [x[t][2] for t in 1:(T + 1)], lw = 2, label = "x₂")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Simulation regression values" begin
    @test x[end][1] ≈ 0.10265193580241357
    @test x[end][2] ≈ 0.02444692249574301
    @test y[end][1] ≈ 0.028265020918149895
    @test y[end][2] ≈ -0.05342589068431139
end
```

### RecursiveArrayTools.jl

With this pattern, accessing and slicing arrays of arrays can be burdensome.

The `RecursiveArrayTools.jl` package helps by wrapping the arrays in a `VectorOfArray` type, which provides convenient indexing and slicing while preserving the underlying array types.

```{code-cell} julia
x_arr = VectorOfArray(x)
y_arr = VectorOfArray(y)

@show x_arr[:, 1], x_arr[1, 1]
@show x_arr[1, 5:10];
```

### Running with StaticArrays

With `SMatrix` and `SVector`, the callbacks return new values for the simulator to store in the state and observation paths.

```{code-cell} julia
A_s = SMatrix{N, N}(A)
C_s = SMatrix{N, K}(C)
G_s = SMatrix{M, N}(G)
H_s = SMatrix{M, L}(H)
model_s = (; A = A_s, C = C_s, G = G_s, H = H_s)

x_0_s = SVector{N}(x_0)
w_s = [SVector{K}(w[t]) for t in 1:T]
v_s = [SVector{L}(v[t]) for t in 1:(T + 1)]
x_s = [alloc_like(x_0_s) for _ in 1:(T + 1)]
y_s = [alloc_like(x_0_s, M) for _ in 1:(T + 1)]

simulate_ssm!(x_s, y_s, f_lss!!, g_lss!!, x_0_s, w_s, v_s, H_s, model_s)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Mutable vs Static simulation consistency" begin
    @test all(isapprox(x_s[t], x[t]; rtol = 1e-12) for t in 1:(T + 1))
    @test all(isapprox(y_s[t], y[t]; rtol = 1e-12) for t in 1:(T + 1))
end
```

### Benchmarks

We benchmark both versions on the same data. With the paths already allocated, neither simulation should allocate additional memory.

```{code-cell} julia
@btime simulate_ssm!($x, $y, f_lss!!, g_lss!!, $x_0, $w, $v, $H, $model)
```

```{code-cell} julia
@btime simulate_ssm!($x_s, $y_s, f_lss!!, g_lss!!, $x_0_s, $w_s, $v_s, $H_s,
                     $model_s)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Simulation zero allocations" begin
    simulate_ssm!(x, y, f_lss!!, g_lss!!, x_0, w, v, H, model)
    @test (@allocated simulate_ssm!(x, y, f_lss!!, g_lss!!, x_0, w, v, H, model)) == 0
end
```

### Forward-Mode AD: Perturbing the Shocks

Consider a perturbation to component $k$ of the first process shock $w_1$.
The initial state $x_0$ is unchanged. From $x_t = A x_{t-1} + C w_t$, the impulse response is

$$
\frac{\partial x_t}{\partial w_{k,1}} = A^{t-1} C e_k, \qquad t \geq 1,
$$

where $e_k$ is the $k$-th unit vector.
We write the component index first and the date second, so $w_{k,1}$ is stored in `w[1][k]`.
We seed `dw[1]` with $e_1$. The derivative at date $t$ is stored in `dx[t + 1]`.

As in {ref}`simm_lss_diff`, we give `x` and `y` shadows because they store values that depend on `w`.
The initial state, measurement errors and model are held fixed.

```{code-cell} julia
dx = Enzyme.make_zero(x)
dy = Enzyme.make_zero(y)
dw = Enzyme.make_zero(w)
dw[1][1] = 1.0  # unit perturbation to first shock element

autodiff(Forward, simulate_ssm!,
         Duplicated(x, dx), Duplicated(y, dy),
         Const(f_lss!!), Const(g_lss!!), Const(x_0),
         Duplicated(w, dw), Const(v), Const(H), Const(model))

plot(time, [dx[t][1] for t in 1:(T + 1)], lw = 2, label = "dx₁/dw₁₁",
     xlabel = "t", ylabel = "sensitivity",
     title = "Impulse Response via Forward AD")
plot!(time, [dx[t][2] for t in 1:(T + 1)], lw = 2, label = "dx₂/dw₁₁")
```

(kf_terminal_obs)=
### Reverse-Mode AD: Sensitivity of the Terminal Observation

Consider the first component of the terminal observation, $y_{1,T}$, stored in `y[end][1]`.
We want its derivatives with respect to $x_0$, every process shock $w_1,\ldots,w_T$ and the matrices $A,C,G,H$, holding the measurement shocks $v_0,\ldots,v_T$ fixed.

```{code-cell} julia
function terminal_observable(x_0, w, v, model)
    T = length(w)
    x = [alloc_like(x_0) for _ in 1:(T + 1)]
    y = [alloc_like(x_0, size(model.G, 1)) for _ in 1:(T + 1)]
    simulate_ssm!(x, y, f_lss!!, g_lss!!, x_0, w, v, model.H, model)
    return y[end][1]
end
```

A single reverse pass gives all these derivatives. In particular, `dw[t]` holds $\nabla_{w_t} y_{1,T}$ for each $t=1,\ldots,T$.

```{code-cell} julia
dx_0 = Enzyme.make_zero(x_0)
dw = Enzyme.make_zero(w)
dmodel = Enzyme.make_zero(model)

autodiff(Reverse, terminal_observable, Active,
         Duplicated(x_0, dx_0), Duplicated(w, dw),
         Const(v), Duplicated(model, dmodel))

@show dx_0 dw[1]
@show dmodel.A dmodel.G;
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Reverse AD terminal observable" begin
    @test dx_0[1] ≈ -7.010566685527678e-5
    @test dx_0[2] ≈ -0.0004130964112403158
    @test dmodel.A[1, 1] ≈ -1.442574419229336
    @test dmodel.G[1, 1] ≈ 0.10265193580241357
end
```

## The Kalman Filter

### Additional `!!` Utilities

We use the same convention for Cholesky factorization, linear solves and transposition.
Our innovation covariance is symmetric positive definite. Wrapping it in `Symmetric` lets the factorization use its upper triangle.

| Function | Mutable path | Immutable path |
|----------|-------------|----------------|
| `cholesky!!(S)` | `cholesky!(Symmetric(S))` | `cholesky(Symmetric(S))` |
| `ldiv!!(y, F, x)` | `ldiv!(y, F, x)` | `F \ x` |
| `ldiv!!(F, x)` | `ldiv!(F, x)` | `F \ x` |
| `transpose!!(Y, X)` | `transpose!(Y, X)` | `transpose(X)` |

```{code-cell} julia
@inline function cholesky!!(S)
    if ismutable(S)
        return cholesky!(Symmetric(S))
    else
        return cholesky(Symmetric(S))
    end
end

@inline function ldiv!!(y, F, x)
    if ismutable(y)
        ldiv!(y, F, x)
        return y
    else
        return F \ x
    end
end

@inline function ldiv!!(F, x)
    if ismutable(x)
        ldiv!(F, x)
        return x
    else
        return F \ x
    end
end

@inline function transpose!!(Y, X)
    if ismutable(Y)
        transpose!(Y, X)
        return Y
    else
        return transpose(X)
    end
end
```

### State-Space Model

The linear state-space model (see {doc}`linear models <../introduction_dynamics/linear_models>`) is

$$
\begin{aligned}
x_{t+1} &= A x_t + C w_{t+1}, & w_{t+1} &\sim N(0, I), \\
y_t &= G x_t + H v_t, & v_t &\sim N(0, I).
\end{aligned}
$$

### Kalman Filter Recursion

Let $\mu_t$ and $\Sigma_t$ denote the mean and covariance of $x_t$ given observations through date $t$.
Starting with the prior $x_0 \sim N(\mu_0,\Sigma_0)$, we observe $y_1,\ldots,y_T$.
As in the {doc}`Kalman filter <../introduction_dynamics/kalman>` lecture, the shocks are independent of one another and of $x_0$.

First predict the state at date $t$ using observations through $t-1$.

$$
\hat\mu_t = A \mu_{t-1}, \qquad P_t = A \Sigma_{t-1} A^{\top} + CC^{\top}.
$$

The innovation and its covariance are

$$
\nu_t = y_t - G\hat\mu_t, \qquad S_t = G P_t G^{\top} + HH^{\top}.
$$

Use the innovation to update the mean and covariance.

$$
K_t = P_t G^{\top} S_t^{-1}, \quad \mu_t = \hat\mu_t + K_t\nu_t, \quad \Sigma_t = P_t - K_t (P_t G^{\top})^{\top}.
$$

(kf_loglik)=
### Log-Likelihood

Conditional on the previous observations, $\nu_t \sim N(0,S_t)$.
Summing the conditional log densities of the $M$-dimensional observations $y_t$ over dates gives

$$
\ell = \log p(y_1,\ldots,y_T) = -\frac{1}{2}\sum_{t=1}^T
\left[M\log(2\pi) + \log\det S_t + \nu_t^{\top} S_t^{-1}\nu_t\right].
$$

We factor $S_t$ once per date.
With the Cholesky factorization `F`, `logdet(F)` gives $\log\det S_t$.
We solve $S_t z_t = \nu_t$ for the quadratic form and $S_t K_t^\top = (P_t G^\top)^\top$ for the gain.

### Workspace Cache

We store the entire path of filtered means and covariances.
The intermediate arrays are only needed for one date, so we reuse the same workspace at each step.
Each operation writes its result before the next one reads it.

```{code-cell} julia
function alloc_kalman_cache(mu_0, Sigma_0, model)
    N, M = length(mu_0), size(model.G, 1)
    return (; mu_pred = alloc_like(mu_0),
            sigma_pred = alloc_like(Sigma_0),
            A_sigma = alloc_like(Sigma_0),
            sigma_Gt = alloc_like(Sigma_0, N, M),
            innovation = alloc_like(mu_0, M),
            innovation_cov = alloc_like(Sigma_0, M, M),
            innovation_solved = alloc_like(mu_0, M),
            gain_rhs = alloc_like(model.G),
            gain = alloc_like(Sigma_0, N, M))
end
```

### The `kalman!` Function

At iteration `t`, `mu[t]` and `Sigma[t]` contain the estimates for date $t-1$.
After observing `y[t]` we write the date-$t$ estimates to `mu[t + 1]` and `Sigma[t + 1]`.

```{code-cell} julia
function kalman!(mu, Sigma, y, mu_0, Sigma_0, model, cache)
    (; A, C, G, H) = model
    mu[1] = copyto!!(mu[1], mu_0)
    Sigma[1] = copyto!!(Sigma[1], Sigma_0)
    loglik = zero(eltype(mu_0))

    @inbounds for t in eachindex(y)
        # predict the state mean and covariance
        mu_pred = mul!!(cache.mu_pred, A, mu[t])
        A_sigma = mul!!(cache.A_sigma, A, Sigma[t])
        P = mul!!(cache.sigma_pred, A_sigma, A')
        P = muladd!!(P, C, C')

        # innovation and its covariance
        nu = copyto!!(cache.innovation, y[t])
        nu = mul!!(nu, G, mu_pred, -1.0, 1.0)
        PGt = mul!!(cache.sigma_Gt, P, G')
        S = mul!!(cache.innovation_cov, G, PGt)
        S = muladd!!(S, H, H')

        # contribution of y[t] to the log likelihood
        F = cholesky!!(S)
        z = ldiv!!(cache.innovation_solved, F, nu)
        loglik -= (length(nu) * log(2 * pi) + logdet(F) + dot(nu, z)) / 2

        # solve for the transpose of the Kalman gain
        rhs = transpose!!(cache.gain_rhs, PGt)
        rhs = ldiv!!(F, rhs)
        K = transpose!!(cache.gain, rhs)

        # update the filtered mean and covariance
        mu[t + 1] = copyto!!(mu[t + 1], mu_pred)
        mu[t + 1] = muladd!!(mu[t + 1], K, nu)
        Sigma[t + 1] = copyto!!(Sigma[t + 1], P)
        Sigma[t + 1] = mul!!(Sigma[t + 1], K, PGt', -1.0, 1.0)
    end
    return loglik
end
```

### Running the Filter

The simulator includes the observation at date zero. Since the filter predicts $x_1$ before its first update, we pass it only $y_1,\ldots,y_T$.

```{code-cell} julia
# Generate synthetic observations using simulate_ssm!
Random.seed!(123)
T_kf = 20
mu_0 = zeros(N)
Sigma_0 = Matrix{Float64}(I, N, N)

x_0_kf = mu_0 + cholesky(Sigma_0).L * randn(N)
w_kf = [randn(K) for _ in 1:T_kf]
v_kf = [randn(L) for _ in 1:(T_kf + 1)]

x_true = [alloc_like(mu_0) for _ in 1:(T_kf + 1)]
y_sim = [alloc_like(mu_0, M) for _ in 1:(T_kf + 1)]
simulate_ssm!(x_true, y_sim, f_lss!!, g_lss!!, x_0_kf, w_kf, v_kf, H, model)
y_obs = y_sim[2:end]

# Run our kalman! filter
mu_kf = [alloc_like(mu_0) for _ in 1:(T_kf + 1)]
Sigma_kf = [alloc_like(Sigma_0) for _ in 1:(T_kf + 1)]
cache_kf = alloc_kalman_cache(mu_0, Sigma_0, model)

loglik = kalman!(mu_kf, Sigma_kf, y_obs, mu_0, Sigma_0, model, cache_kf)
println("Log-likelihood: ", loglik)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Kalman filter regression values" begin
    @test loglik ≈ 27.730288943556513
    @test mu_kf[end][1] ≈ 0.0762196388106457
    @test mu_kf[end][2] ≈ 0.127537526021965
end
```

### Plot: Filtered vs True States

```{code-cell} julia
time_kf = 0:T_kf
plot(time_kf, [x_true[t][1] for t in 1:(T_kf + 1)], lw = 2,
     label = "true state x₁",
     xlabel = "t", ylabel = "state", title = "Filtered vs True States",
     ls = :dash)
plot!(time_kf, [mu_kf[t][1] for t in 1:(T_kf + 1)], lw = 2,
      label = "filtered μ₁")
plot!(time_kf, [x_true[t][2] for t in 1:(T_kf + 1)], lw = 2,
      label = "true state x₂",
      ls = :dash)
plot!(time_kf, [mu_kf[t][2] for t in 1:(T_kf + 1)], lw = 2,
      label = "filtered μ₂")
```

## Performance

In this section we check important performance characteristics of our Kalman filter implementation, including type stability, zero allocations, and speed benchmarks. We also compare the mutable version against a static version using `StaticArrays` to see the tradeoffs in speed and flexibility.

### Type Stability

```{code-cell} julia
@inferred kalman!(mu_kf, Sigma_kf, y_obs, mu_0, Sigma_0, model, cache_kf)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Kalman zero allocations" begin
    kalman!(mu_kf, Sigma_kf, y_obs, mu_0, Sigma_0, model, cache_kf)
    @test (@allocated kalman!(mu_kf, Sigma_kf, y_obs, mu_0, Sigma_0, model, cache_kf)) == 0
end
```

### Benchmarks: Small Static vs Mutable

```{code-cell} julia
@btime kalman!($mu_kf, $Sigma_kf, $y_obs, $mu_0, $Sigma_0, $model, $cache_kf)
```

```{code-cell} julia
# Static version -- alloc_like infers SVector/SMatrix from prototypes
mu_0_s = SVector{N}(mu_0)
Sigma_0_s = SMatrix{N, N}(Sigma_0)
y_obs_s = [SVector{M}(y_obs[t]) for t in 1:T_kf]
mu_kf_s = [alloc_like(mu_0_s) for _ in 1:(T_kf + 1)]
Sigma_kf_s = [alloc_like(Sigma_0_s) for _ in 1:(T_kf + 1)]
cache_kf_s = alloc_kalman_cache(mu_0_s, Sigma_0_s, model_s)

@btime kalman!($mu_kf_s, $Sigma_kf_s, $y_obs_s, $mu_0_s, $Sigma_0_s, $model_s,
               $cache_kf_s)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Static vs mutable Kalman consistency" begin
    loglik_mut = kalman!(mu_kf, Sigma_kf, y_obs, mu_0, Sigma_0, model, cache_kf)
    loglik_sta = kalman!(mu_kf_s, Sigma_kf_s, y_obs_s, mu_0_s, Sigma_0_s, model_s, cache_kf_s)
    @test loglik_mut ≈ loglik_sta rtol = 1e-10
    for t in 1:(T_kf + 1)
        @test mu_kf[t] ≈ Vector(mu_kf_s[t]) rtol = 1e-10
    end
end
```

### Benchmark: Larger Model

```{code-cell} julia
Random.seed!(42)
N_big, M_big, K_big, L_big, T_big = 5, 2, 5, 2, 100

A_big_raw = randn(N_big, N_big)
A_big = 0.5 * A_big_raw / maximum(abs.(eigvals(A_big_raw)))
C_big = 0.1 * randn(N_big, K_big)
G_big = randn(M_big, N_big)
H_big = 0.1 * randn(M_big, L_big)
model_big = (; A = A_big, C = C_big, G = G_big, H = H_big)

mu_0_big = zeros(N_big)
Sigma_0_big = Matrix{Float64}(I, N_big, N_big)

y_big = [randn(M_big) for _ in 1:T_big]
mu_big = [alloc_like(mu_0_big) for _ in 1:(T_big + 1)]
Sigma_big = [alloc_like(Sigma_0_big) for _ in 1:(T_big + 1)]
cache_big = alloc_kalman_cache(mu_0_big, Sigma_0_big, model_big)

@btime kalman!($mu_big, $Sigma_big, $y_big, $mu_0_big, $Sigma_0_big,
               $model_big, $cache_big)
```

(diff_kalman_filter)=
## Differentiating the Kalman Filter

### Forward Mode: Sensitivity of Prior Mean

We seed the first component of $\mu_0$ with one to compute $\partial \mu_t/\partial \mu_{1,0}$ at every date.
We hold the observations fixed and supply shadows for both paths and the workspace.
The covariance recursion is independent of the prior mean, so the tangent of `Sigma` is zero.

```{code-cell} julia
mu_fwd = [alloc_like(mu_0) for _ in 1:(T_kf + 1)]
Sigma_fwd = [alloc_like(Sigma_0) for _ in 1:(T_kf + 1)]
cache_fwd = alloc_kalman_cache(mu_0, Sigma_0, model)
dmu_fwd = Enzyme.make_zero(mu_fwd)
dSigma_fwd = Enzyme.make_zero(Sigma_fwd)
dcache_fwd = Enzyme.make_zero(cache_fwd)

dmu_0_fwd = zeros(N)
dmu_0_fwd[1] = 1.0  # seed: perturb first state element

autodiff(Forward, kalman!,
         Duplicated(mu_fwd, dmu_fwd),
         Duplicated(Sigma_fwd, dSigma_fwd),
         Const(y_obs),
         Duplicated(mu_0, dmu_0_fwd),
         Const(Sigma_0),
         Const(model),
         Duplicated(cache_fwd, dcache_fwd))

plot(time_kf, [m[1] for m in dmu_fwd], lw = 2, label = "State 1",
     xlabel = "t", ylabel = "Derivative",
     title = "Sensitivity of the filtered mean to mu_0[1]")
plot!(time_kf, [m[2] for m in dmu_fwd], lw = 2, label = "State 2")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Forward AD Kalman" begin
    @test dmu_fwd[2][1] ≈ 0.0026986591710206342
    @test dmu_fwd[2][2] ≈ -0.00033662401251287333
end
```

### Reverse Mode: Gradient of Log-Likelihood

We now compute $\nabla_{\mu_0}\ell$ and the derivatives of $\ell$ with respect to $A,C,G,H$ in one reverse pass, holding the data and $\Sigma_0$ fixed.
As with `terminal_observable`, we allocate the paths and workspace inside the function. Enzyme handles their shadows internally.
(To differentiate with respect to a covariance matrix such as $\Sigma_0$, parameterize it via a factor $\Sigma_0 = L_0 L_0^\top$ so routines that read only one triangle—such as `Symmetric` Cholesky and `BLAS.syrk!` inside `mul!(P, C, C', 1.0, 1.0)`—receive symmetric tangents; for immutable `StaticArrays` inputs like `mu_0_s` and `model_s`, use `Active` rather than `Duplicated` in reverse mode.)

```{code-cell} julia
function kalman_loglik(y, mu_0, Sigma_0, model)
    T_k = length(y)
    mu = [alloc_like(mu_0) for _ in 1:(T_k + 1)]
    Sigma = [alloc_like(Sigma_0) for _ in 1:(T_k + 1)]
    cache = alloc_kalman_cache(mu_0, Sigma_0, model)
    return kalman!(mu, Sigma, y, mu_0, Sigma_0, model, cache)
end
```

We use the larger model with $N=5$. The derivatives accumulate in `dmu_0_rev` and `dmodel_rev`.

```{code-cell} julia
Random.seed!(456)
y_big_obs = [randn(M_big) for _ in 1:T_big]

dmu_0_rev = Enzyme.make_zero(mu_0_big)
dmodel_rev = Enzyme.make_zero(model_big)

autodiff(Reverse, kalman_loglik, Active,
         Const(y_big_obs), Duplicated(mu_0_big, dmu_0_rev),
         Const(Sigma_0_big), Duplicated(model_big, dmodel_rev))

@show round.(dmu_0_rev; digits = 4)
@show round.(dmodel_rev.A[1, :]; digits = 4);
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Reverse AD Kalman" begin
    @test dmu_0_rev[1] ≈ 1.6721830873364025
    @test dmu_0_rev[2] ≈ 0.2633813155252313
    @test dmodel_rev.A[1, 1] ≈ 682.6313556982908
end
```

### AD Correctness: EnzymeTestUtils

We compare both modes with finite differences on a small model. We run `kalman!` once to initialize the arrays.
As in {ref}`simm_lss_checks`, we return every argument that `kalman!` mutates.
This lets `test_forward` check the derivatives of the log likelihood, both filtered paths and the workspace.

```{code-cell} julia
N_test, M_test, T_test = 2, 2, 2

A_test = [0.8 0.1; -0.1 0.7]
C_test = [0.1 0.0; 0.0 0.1]
G_test = [1.0 0.0; 0.0 1.0]
H_test = [0.1 0.0; 0.0 0.1]
model_test = (; A = A_test, C = C_test, G = G_test, H = H_test)

mu_0_test = zeros(N_test)
Sigma_0_test = Matrix{Float64}(I, N_test, N_test)
y_test = [[0.5, 0.3], [0.2, 0.1]]

mu_et = [alloc_like(mu_0_test) for _ in 1:(T_test + 1)]
Sigma_et = [alloc_like(Sigma_0_test) for _ in 1:(T_test + 1)]
cache_et = alloc_kalman_cache(mu_0_test, Sigma_0_test, model_test)
kalman!(mu_et, Sigma_et, y_test, mu_0_test, Sigma_0_test, model_test, cache_et)

function test_forward_kalman!(mu, Sigma, y, mu_0, Sigma_0, model, cache)
    loglik = kalman!(mu, Sigma, y, mu_0, Sigma_0, model, cache)
    return loglik, mu, Sigma, cache
end

test_forward(test_forward_kalman!, Duplicated,
             (mu_et, Duplicated),
             (Sigma_et, Duplicated),
             (y_test, Duplicated),
             (mu_0_test, Duplicated),
             (Sigma_0_test, Const),
             (model_test, Duplicated),
             (cache_et, Duplicated);
             testset_name = "Kalman filter in forward mode");
```

In reverse mode, `test_reverse` seeds the mutated arrays directly.
We call `kalman!` with return activity `Active` to include the log likelihood.

```{code-cell} julia
test_reverse(kalman!, Active,
             (mu_et, Duplicated),
             (Sigma_et, Duplicated),
             (y_test, Duplicated),
             (mu_0_test, Duplicated),
             (Sigma_0_test, Const),
             (model_test, Duplicated),
             (cache_et, Duplicated);
             testset_name = "Kalman filter in reverse mode");
```
