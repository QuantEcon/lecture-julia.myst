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

Along the way, you will learn practical patterns for writing clean, generic numerical code that is both fast and AD-compatible:

* Writing **generic state-space code** in core Julia that runs unchanged on standard mutable `Array`s and small immutable [`StaticArrays.jl`](https://juliaarrays.github.io/StaticArrays.jl/stable/) (`SVector`, `SMatrix`)
* A **nonlinear state-space simulator** with callback-based transitions and observations, compatible with Enzyme
* A **Kalman filter** that computes filtered state paths and the log-likelihood using `Symmetric` Cholesky factorizations (`cholesky`) and triangular solves (`\` and `/`)
* Differentiating simulations and filters with Enzyme's `gradient` and `autodiff` interfaces and checking derivatives with `EnzymeTestUtils`

```{caution}
This lecture assumes familiarity with Enzyme's {ref}`activity annotations <enzyme-activity-rules>`.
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

## Generic Code for Mutable and Static Arrays

The right array type for a numerical algorithm depends on the size of the problem.

For large state spaces, preallocating buffers and using in-place linear algebra (as in {doc}`auto-differentiation <../more_julia/auto_differentiation>` and {ref}`in-place-functions`) helps control memory and garbage-collection overhead. At the same time, Enzyme can differentiate functions that allocate temporary arrays directly, which keeps moderate-sized code close to the math.

For small, fixed-size state spaces, [`StaticArrays.jl`](https://juliaarrays.github.io/StaticArrays.jl/stable/) provides immutable `SVector` and `SMatrix` types that avoid heap allocations and let the compiler unroll small matrix operations. Because these types are immutable, operations return new values rather than mutating buffers in place.

Writing standard out-of-place expressions such as `A * x + C * w`, `cholesky(Symmetric(S))`, `F \ nu`, and `PGt / F` lets Julia's multiple dispatch run the **exact same function** on both ordinary `Array`s and `StaticArrays` -- with no custom wrappers or workspace caches.

## Nonlinear State-Space Simulation

Here we build a variation on the simulation in {doc}`differentiable dynamics <differentiable_dynamics>` with a flexible callback interface that supports arbitrary nonlinear state transitions and observation functions, while remaining compatible with both `StaticArrays` and Enzyme.jl.

### Arrays-of-Arrays Storage

We store trajectories as `Vector{Vector{Float64}}` or `Vector{SVector{N, Float64}}`. With `similar(w, typeof(x_0), T + 1)`, the simulator allocates a matching container of state or observation vectors directly from its inputs, so the same code works for both mutable and static arrays.

### The `simulate_ssm` Function

The model is

$$
x_{t+1} = f(x_t, w_{t+1}, p, t), \qquad y_t = g(x_t, p, t) + H v_t, \quad v_t \sim N(0, I)
$$

where $f$ and $g$ can be **arbitrary nonlinear functions**, and the observation noise is **additive Gaussian** with $v_t \sim N(0, I)$.

The state transition callback `f(x, w, p, t)` returns the next state $x_{t+1}$ (including process noise), while the observation callback `g(x, p, t)` returns only the deterministic component $g(x_t, p, t)$. A two-line helper `add_obs_noise` uses multiple dispatch to add $H v_t$ when `H` is provided and omit observation noise when `H = nothing`.

```{code-cell} julia
add_obs_noise(y, H, v, t) = y + H * v[t]
add_obs_noise(y, ::Nothing, v, t) = y

function simulate_ssm(f, g, x_0, w, v, H, p)
    T = length(w)
    y_0 = add_obs_noise(g(x_0, p, 0), H, v, 1)
    x = similar(w, typeof(x_0), T + 1)
    y = similar(w, typeof(y_0), T + 1)
    x[1] = copy(x_0)
    y[1] = y_0

    @inbounds for t in 1:T
        x[t + 1] = f(x[t], w[t], p, t - 1)
        y[t + 1] = add_obs_noise(g(x[t + 1], p, t), H, v, t + 1)
    end
    return (; x, y)
end
```

### Linear State-Space Callbacks

As a concrete example, we define callbacks for the linear state-space model. The transition callback implements $f(x_t, w_{t+1}) = A x_t + C w_{t+1}$, while the observation callback implements the noiseless part $g(x_t) = G x_t$. The simulator adds $H v_t$ to form $y_t = G x_t + H v_t$.

```{code-cell} julia
f_lss(x, w, p, t) = p.A * x + p.C * w
g_lss(x, p, t) = p.G * x
```

### Example: Small Linear State-Space Model

We set up a small $N = 2$ model with two coupled states and two observables. The transition matrix $A$ has off-diagonal terms, so both states interact and move jointly. Both states receive independent shocks through $C$, and both are directly observed through $G = I$ with small measurement noise $H$.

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

# generate noise sequences (arrays of arrays)
w = [randn(K) for _ in 1:T]
v = [randn(L) for _ in 1:(T + 1)]

(; x, y) = simulate_ssm(f_lss, g_lss, x_0, w, v, H, model)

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
    sim_no_noise = simulate_ssm(f_lss, g_lss, x_0, w, nothing, nothing, model)
    @test sim_no_noise.y[end] ≈ G * x[end]
end
```

### RecursiveArrayTools.jl

With arrays of arrays, slicing across dates can be inconvenient.

The `RecursiveArrayTools.jl` package helps by wrapping the vectors in a `VectorOfArray`, which provides matrix-style indexing and slicing while preserving the underlying storage.

```{code-cell} julia
x_arr = VectorOfArray(x)
y_arr = VectorOfArray(y)

@show x_arr[:, 1], x_arr[1, 1]
@show x_arr[1, 5:10];
```

### Running with StaticArrays

Passing `SMatrix` and `SVector` inputs runs the exact same `simulate_ssm`, `f_lss`, and `g_lss` definitions with no code changes.

```{code-cell} julia
A_s = SMatrix{N, N}(A)
C_s = SMatrix{N, K}(C)
G_s = SMatrix{M, N}(G)
H_s = SMatrix{M, L}(H)
model_s = (; A = A_s, C = C_s, G = G_s, H = H_s)

x_0_s = SVector{N}(x_0)
w_s = [SVector{K}(w[t]) for t in 1:T]
v_s = [SVector{L}(v[t]) for t in 1:(T + 1)]

x_s, y_s = simulate_ssm(f_lss, g_lss, x_0_s, w_s, v_s, H_s, model_s);
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Mutable vs Static simulation consistency" begin
    @test all(isapprox(x_s[t], x[t]; rtol = 1e-12) for t in 1:(T + 1))
    @test all(isapprox(y_s[t], y[t]; rtol = 1e-12) for t in 1:(T + 1))
    @inferred simulate_ssm(f_lss, g_lss, x_0, w, v, H, model)
    @inferred simulate_ssm(f_lss, g_lss, x_0_s, w_s, v_s, H_s, model_s)
    @inferred simulate_ssm(f_lss, g_lss, x_0_s, w_s, nothing, nothing, model_s)
end
```

### Benchmarks

We benchmark both versions on the same data. With `StaticArrays`, only the two output path containers `x` and `y` are allocated (4 allocations total in Julia 1.13: each `Vector` allocates a header plus its backing `Memory` buffer); every arithmetic step inside the loop stays on the stack.

```{code-cell} julia
@btime simulate_ssm(f_lss, g_lss, $x_0, $w, $v, $H, $model);
```

```{code-cell} julia
@btime simulate_ssm(f_lss, g_lss, $x_0_s, $w_s, $v_s, $H_s, $model_s);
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

As in {ref}`simm_lss_diff`, we hold the initial state, measurement errors, and model fixed. Because `simulate_ssm` returns `(; x, y)` directly, we ask `autodiff(Forward, ...)` for `Duplicated` return activity (unwrapping the returned 1-tuple with `only`) and unpack `dsim.x` without setting up output shadows beforehand.

```{code-cell} julia
dw = Enzyme.make_zero(w)
dw[1][1] = 1.0  # unit perturbation to first shock element

dsim = only(autodiff(Forward, simulate_ssm, Duplicated,
                     Const(f_lss), Const(g_lss), Const(x_0),
                     Duplicated(w, dw), Const(v), Const(H), Const(model)))
dx = dsim.x

plot(time, [dx[t][1] for t in 1:(T + 1)], lw = 2, label = "dx₁/dw₁₁",
     xlabel = "t", ylabel = "sensitivity",
     title = "Impulse Response via Forward AD")
plot!(time, [dx[t][2] for t in 1:(T + 1)], lw = 2, label = "dx₂/dw₁₁")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Forward AD simulation consistency" begin
    dw_s = Enzyme.make_zero(w_s)
    dw_s[1] = SVector(1.0, 0.0)
    dsim_s = only(autodiff(Forward, simulate_ssm, Duplicated,
                           Const(f_lss), Const(g_lss), Const(x_0_s),
                           Duplicated(w_s, dw_s), Const(v_s),
                           Const(H_s), Const(model_s)))
    @test all(isapprox(dsim_s.x[t], dx[t]; rtol = 1e-12) for t in 1:(T + 1))
end
```

(kf_terminal_obs)=
### Reverse-Mode AD: Sensitivity of the Terminal Observation

Consider the first component of the terminal observation, $y_{1,T}$, stored in `y[end][1]`.
We want its derivatives with respect to $x_0$, every process shock $w_1,\ldots,w_T$, and the matrices $A,C,G,H$, holding the measurement shocks $v_0,\ldots,v_T$ fixed.

```{code-cell} julia
function terminal_observable(x_0, w, v, model)
    (; y) = simulate_ssm(f_lss, g_lss, x_0, w, v, model.H, model)
    return y[end][1]
end
```

A single call to `gradient(Reverse, ...)` returns all these derivatives without manually creating shadows. In particular, `dw[t]` holds $\nabla_{w_t} y_{1,T}$ for each $t=1,\ldots,T$.

```{code-cell} julia
dx_0, dw, _, dmodel = gradient(Reverse, terminal_observable,
                               x_0, w, Const(v), model)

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
    dx_0_s, dw_s, _, dmodel_s = gradient(Reverse, terminal_observable,
                                         x_0_s, w_s, Const(v_s), model_s)
    @test isapprox(dx_0_s, dx_0; rtol = 1e-11)
    @test isapprox(dw_s[1], dw[1]; rtol = 1e-11)
    @test isapprox(dmodel_s.A, dmodel.A; rtol = 1e-11)
    @test isapprox(dmodel_s.G, dmodel.G; rtol = 1e-11)
end
```

## The Kalman Filter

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

Because $S_t$ is symmetric positive definite, we wrap it in `Symmetric` and compute its Cholesky factorization `F = cholesky(Symmetric(G * PGt + R))` once per date. Then `logdet(F)` gives $\log\det S_t$, `F \ nu` solves $S_t z_t = \nu_t$ for the quadratic form, and right-division `PGt / F` computes the Kalman gain $K_t = P_t G^{\top} S_t^{-1}$.

### The `kalman_filter` Function

At iteration `t`, `mu[t]` and `Sigma[t]` contain the estimates for date $t-1$.
After observing `y[t]` we store the date-$t$ estimates in `mu[t + 1]` and `Sigma[t + 1]`.

```{code-cell} julia
function kalman_filter(y, mu_0, Sigma_0, model)
    (; A, C, G, H) = model
    Q = C * C'
    R = H * H'
    T_k = length(y)
    mu = similar(y, typeof(mu_0), T_k + 1)
    Sigma = similar(y, typeof(Sigma_0), T_k + 1)
    mu[1] = copy(mu_0)
    Sigma[1] = copy(Sigma_0)
    loglik = 0.0

    @inbounds for t in eachindex(y)
        # predict the state mean and covariance
        mu_pred = A * mu[t]
        P = A * Sigma[t] * A' + Q

        # innovation and its covariance
        nu = y[t] - G * mu_pred
        PGt = P * G'
        F = cholesky(Symmetric(G * PGt + R))

        # contribution of y[t] to the log likelihood
        loglik -= (length(nu) * log(2 * pi) + logdet(F) +
                   dot(nu, F \ nu)) / 2

        # Kalman gain and filtered state update
        K = PGt / F
        mu[t + 1] = mu_pred + K * nu
        Sigma[t + 1] = P - K * PGt'
    end
    return (; loglik, mu, Sigma)
end

kalman_loglik(y, mu_0, Sigma_0, model) =
    kalman_filter(y, mu_0, Sigma_0, model).loglik
```

### Running the Filter

The simulator includes the observation at date zero. Since the filter predicts $x_1$ before its first update, we pass it only $y_1,\ldots,y_T$.

```{code-cell} julia
# generate synthetic observations using simulate_ssm
Random.seed!(123)
T_kf = 20
mu_0 = zeros(N)
Sigma_0 = Matrix{Float64}(I, N, N)

x_0_kf = mu_0 + cholesky(Sigma_0).L * randn(N)
w_kf = [randn(K) for _ in 1:T_kf]
v_kf = [randn(L) for _ in 1:(T_kf + 1)]

x_true, y_sim = simulate_ssm(f_lss, g_lss, x_0_kf, w_kf, v_kf, H, model)
y_obs = y_sim[2:end]

# run the Kalman filter
loglik, mu_kf = kalman_filter(y_obs, mu_0, Sigma_0, model)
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

In this section we check type stability and benchmark `kalman_filter` on mutable `Array`s and immutable `StaticArrays`, as well as on a larger model.

### Type Stability

```{code-cell} julia
@inferred kalman_loglik(y_obs, mu_0, Sigma_0, model)
```

### Benchmarks: Small Static vs Mutable

```{code-cell} julia
@btime kalman_filter($y_obs, $mu_0, $Sigma_0, $model);
```

```{code-cell} julia
# Static version -- the exact same kalman_filter runs on SVector/SMatrix
mu_0_s = SVector{N}(mu_0)
Sigma_0_s = SMatrix{N, N}(Sigma_0)
y_obs_s = [SVector{M}(y_obs[t]) for t in 1:T_kf]

@btime kalman_filter($y_obs_s, $mu_0_s, $Sigma_0_s, $model_s);
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Static vs mutable Kalman consistency" begin
    kf_mut = @inferred kalman_filter(y_obs, mu_0, Sigma_0, model)
    kf_sta = @inferred kalman_filter(y_obs_s, mu_0_s, Sigma_0_s, model_s)
    @test kf_mut.loglik ≈ kf_sta.loglik rtol = 1e-10
    for t in 1:(T_kf + 1)
        @test kf_mut.mu[t] ≈ Vector(kf_sta.mu[t]) rtol = 1e-10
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

@btime kalman_filter($y_big, $mu_0_big, $Sigma_0_big, $model_big);
```

For small fixed dimensions, `StaticArrays` eliminates inner-loop heap allocations completely (allocating only the output path vectors). For moderate dimensions, ordinary out-of-place `Array` operations remain concise and practical with Enzyme because matrix factorizations and reverse-mode taping dominate the runtime. Preallocating workspace caches with `mul!` and `ldiv!` (see {doc}`auto-differentiation <../more_julia/auto_differentiation>`) and in-place factorizations pays off mainly for much larger dense state spaces inside long optimization or sampling loops, or in batched forward mode.

(diff_kalman_filter)=
## Differentiating the Kalman Filter

### Forward Mode: Sensitivity of Prior Mean

We seed the first component of $\mu_0$ with one to compute $\partial \mu_t/\partial \mu_{1,0}$ at every date, holding the observations, $\Sigma_0$, and model fixed.
The covariance recursion is independent of the prior mean, so the tangent of `Sigma` is zero.

```{code-cell} julia
dmu_0_fwd = zeros(N)
dmu_0_fwd[1] = 1.0  # seed: perturb first state element

dkf_fwd = only(autodiff(Forward, kalman_filter, Duplicated,
                        Const(y_obs), Duplicated(mu_0, dmu_0_fwd),
                        Const(Sigma_0), Const(model)))
dmu_fwd = dkf_fwd.mu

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
    dkf_fwd_s = only(autodiff(Forward, kalman_filter, Duplicated,
                              Const(y_obs_s),
                              Duplicated(mu_0_s, SVector(1.0, 0.0)),
                              Const(Sigma_0_s), Const(model_s)))
    @test isapprox(dkf_fwd_s.mu[end], dmu_fwd[end]; rtol = 1e-12)
    gf = gradient(Forward, kalman_loglik,
                  Const(y_obs), mu_0, Const(Sigma_0), Const(model))
    gr = gradient(Reverse, kalman_loglik,
                  Const(y_obs), mu_0, Const(Sigma_0), Const(model))
    @test isapprox(gf[2], gr[2]; rtol = 1e-10)
end
```

### Reverse Mode: Gradient of Log-Likelihood

We now compute $\nabla_{\mu_0}\ell$ and the derivatives of $\ell$ with respect to $A, C, G, H$ in one reverse pass using `gradient(Reverse, ...)`, holding the data and $\Sigma_0$ fixed.
(To differentiate with respect to a covariance matrix such as $\Sigma_0$, parameterize it via a factor $\Sigma_0 = L_0 L_0^\top$: because routines such as `Symmetric` Cholesky read only one triangle, reverse mode yields an asymmetric cotangent `dSigma_0` whose individual off-diagonals are not valid elementwise gradients, whereas parameterizing via $L_0$ keeps $\Sigma_0$ PSD and yields valid Euclidean gradients with respect to $L_0$.)

We use the larger model with $N = 5$.

```{code-cell} julia
Random.seed!(456)
y_big_obs = [randn(M_big) for _ in 1:T_big]

_, dmu_0_rev, _, dmodel_rev = gradient(Reverse, kalman_loglik,
                                       Const(y_big_obs), mu_0_big,
                                       Const(Sigma_0_big), model_big)

@show round.(dmu_0_rev; digits = 4)
@show round.(dmodel_rev.A[1, :]; digits = 4);
```

The exact same `gradient(Reverse, ...)` call works directly on immutable `StaticArrays` inputs (whereas low-level `autodiff(Reverse, ...)` expects `Active` rather than `Duplicated` for immutable arrays):

```{code-cell} julia
_, dmu_0_s, _, dmodel_s = gradient(Reverse, kalman_loglik,
                                   Const(y_obs_s), mu_0_s,
                                   Const(Sigma_0_s), model_s)

@show round.(dmu_0_s; digits = 4)
@show round.(dmodel_s.A; digits = 4);
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Reverse AD Kalman" begin
    @test dmu_0_rev[1] ≈ 1.6721830873364025
    @test dmu_0_rev[2] ≈ 0.2633813155252313
    @test dmodel_rev.A[1, 1] ≈ 682.6313556982908
    _, dmu_0_m, _, dmodel_m = gradient(Reverse, kalman_loglik,
                                       Const(y_obs), mu_0,
                                       Const(Sigma_0), model)
    @test isapprox(dmu_0_s, dmu_0_m; rtol = 1e-10)
    @test isapprox(dmodel_s.A, dmodel_m.A; rtol = 1e-10)
    @test isapprox(dmodel_s.C, dmodel_m.C; rtol = 1e-10)
    @test isapprox(dmodel_s.G, dmodel_m.G; rtol = 1e-10)
    @test isapprox(dmodel_s.H, dmodel_m.H; rtol = 1e-10)
end
```

### AD Correctness: EnzymeTestUtils

We compare both modes against finite differences on a small model. In forward mode, `kalman_filter` returns `(; loglik, mu, Sigma)`, so `test_forward` checks the derivatives of the log-likelihood and both filtered paths directly.

```{code-cell} julia
N_test, M_test = 2, 2

A_test = [0.8 0.1; -0.1 0.7]
C_test = [0.1 0.0; 0.0 0.1]
G_test = [1.0 0.0; 0.0 1.0]
H_test = [0.1 0.0; 0.0 0.1]
model_test = (; A = A_test, C = C_test, G = G_test, H = H_test)

mu_0_test = zeros(N_test)
Sigma_0_test = Matrix{Float64}(I, N_test, N_test)
y_test = [[0.5, 0.3], [0.2, 0.1]]

test_forward(kalman_filter, Duplicated,
             (y_test, Duplicated),
             (mu_0_test, Duplicated),
             (Sigma_0_test, Const),
             (model_test, Duplicated);
             testset_name = "Kalman filter in forward mode");
```

In reverse mode, we test the scalar `kalman_loglik` with return activity `Active`.

```{code-cell} julia
test_reverse(kalman_loglik, Active,
             (y_test, Duplicated),
             (mu_0_test, Duplicated),
             (Sigma_0_test, Const),
             (model_test, Duplicated);
             testset_name = "Kalman log-likelihood in reverse mode");
```
