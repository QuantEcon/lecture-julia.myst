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

(diff_dynamics)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Differentiating Models of Economic Dynamics

```{index} single: Differentiating Models of Economic Dynamics
```

```{contents} Contents
:depth: 2
```


## Overview

Many problems in macroeconomics involve simulating dynamic models — whether to explore quantitative counterfactuals and perform numerical experiments (e.g., impulse response and conditional moments) or to estimate structural parameters.

We will use automatic differentiation (AD) to compute how the simulated paths change with the shocks and the model parameters.
We can use these derivatives in calibration, optimization and [Hamiltonian Monte Carlo](https://en.wikipedia.org/wiki/Hamiltonian_Monte_Carlo).

Building on the {doc}`linear state space model <../introduction_dynamics/linear_models>` and the {doc}`Kalman filter <../introduction_dynamics/kalman>`, we use [Enzyme.jl](https://enzymead.github.io/Enzyme.jl/stable/) to differentiate simulations. See {doc}`automatic differentiation <../more_julia/auto_differentiation>` for background on Enzyme.

Along the way, you will learn practical patterns for high-performance differentiable code:

* Writing **clean simulations close to the math** and differentiating them with Enzyme's `gradient` and `autodiff`
* Choosing between **forward mode** (efficient for impulse responses and few-parameter sensitivities) and **reverse mode** (efficient for gradients of all structural model parameters with scalar objectives like loss functions)
* Using **batch tangents** to compute multiple derivatives in a single pass
* Checking return types with `@inferred`, measuring allocations with `@btime` and comparing derivatives with finite differences using `EnzymeTestUtils`
* **Calibrating economic models** by plugging AD gradients into optimization routines (e.g., L-BFGS via `Optimization.jl`)

The same techniques apply to nonlinear dynamics and heterogeneous agent models.
We assume familiarity with Julia's array operations and the distinction between forward and reverse mode.


```{code-cell} julia
---
tags: [remove-output]
---
using Pkg; pkgs = ["BenchmarkTools", "Enzyme", "EnzymeTestUtils", "Optimization", "OptimizationOptimJL", "Plots", "SciMLBase"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Random, Test, Enzyme, Statistics
using Optimization, OptimizationOptimJL, EnzymeTestUtils
using SciMLBase: successful_retcode
using BenchmarkTools
using Plots
```

(simm_lss)=
## Simulating a Linear State Space Model

Take the following parameterization of a linear state space model.

$$
x_{t+1} = A x_t + C w_{t+1}, \qquad
y_t = G x_t + H v_t
$$

The shocks $w_{t+1} \in \mathbb R^K$ and $v_t \in \mathbb R^L$ are independent standard normal vectors, independent across time.
For $t=0,\ldots,T$, column `t + 1` of `x` and `y` stores $x_t \in \mathbb R^N$ and $y_t \in \mathbb R^M$.
There are $T$ transitions and $T+1$ observations, so `w` has $T$ columns and `v` has $T+1$.

We advance the state one column at a time and then compute all observations as $Y = G X + H V$.

```{code-cell} julia
@inline function simulate_lss(model, x_0, w, v)
    (; A, C, G, H) = model
    x = zeros(length(x_0), size(w, 2) + 1)
    x[:, 1] = x_0
    for t in axes(w, 2)
        x[:, t + 1] = A * x[:, t] + C * w[:, t]
    end
    y = G * x + H * v
    return (; x, y)
end
```

```{code-cell} julia
Random.seed!(1234)

N, M, K, L = 3, 2, 2, 2
T = 10

A = [0.8 0.1 0.0
     0.0 0.7 0.1
     0.0 0.0 0.6]
C = 0.1 .* randn(N, K)
G = [1.0 0.0 0.0
     0.0 1.0 0.3]
H = 0.05 .* randn(M, L)
model = (; A, C, G, H)

x_0 = randn(N)
w = randn(K, T)
v = randn(L, T + 1)

(; x, y) = simulate_lss(model, x_0, w, v)

time = 0:T
plot(time, x', lw = 2, xlabel = "t", ylabel = "state", label = ["x1" "x2" "x3"],
     title = "State Paths")
```

```{code-cell} julia
plot(time, y', lw = 2, xlabel = "t", ylabel = "observation",
     label = ["y1" "y2"], title = "Observation Paths")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Simulation deterministic output" begin
    @test size(x, 2) == T + 1 == size(y, 2)
    @test size(v, 2) == T + 1
    @test size(A) == (N, N)
    @test size(G) == (M, N)
    @test size(C, 1) == N
    @test size(H, 1) == M
    @test length(x_0) == N
    @test x[1, end] ≈ 0.27597784589218405
    @test x[2, end] ≈ 0.4164300190792034
    @test x[3, end] ≈ -0.3079828870279393
    @test y[1, end] ≈ 0.32136061393561194
    @test y[2, end] ≈ 0.31677784739948384
end
```

(simm_lss_diff)=
### Differentiating the Simulation

We perturb the first component of $w_1$ and hold the initial state, model and all other shocks fixed.
Because `simulate_lss` returns `(; x, y)` directly, passing `Duplicated` after the function name asks Enzyme for the tangent of both output paths (unwrapping the returned 1-tuple with `only`), without preallocating output shadows.

```{code-cell} julia
dw = Enzyme.make_zero(w)
dw[1, 1] = 1.0

dsim = only(autodiff(Forward, simulate_lss, Duplicated,
                     Const(model), Const(x_0), Duplicated(w, dw), Const(v)))
dx = dsim.x
dx[:, 1:3]
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Forward-mode AD (w perturbation)" begin
    @test dx[1, 2] ≈ -0.03597289068234817
    @test dx[2, 2] ≈ 0.10872084924285859
    @test dx[1, 3] ≈ -0.017906227621592677
end
```

Batch tangents let us differentiate with respect to $A_{11}$ and $A_{21}$ in one call.
Enzyme returns both tangent paths as a tuple.

```{code-cell} julia
dmodels = (Enzyme.make_zero(model), Enzyme.make_zero(model))
dmodels[1].A[1, 1] = 1.0
dmodels[2].A[2, 1] = 1.0

dbatch = only(autodiff(Forward,
                       simulate_lss,
                       BatchDuplicated,
                       BatchDuplicated(model, dmodels),
                       Const(x_0),
                       Const(w),
                       Const(v)))
display(dbatch[1].y)
display(dbatch[2].y)
```

The first column of each output is zero because $y_0 = Gx_0 + Hv_0$ does not depend on $A$.

### Differentiating Functions of Simulation

Often we care about scalars of the simulated paths. For example, the average of the first observable is

$$
g(w, v) = \frac{1}{T+1} \sum_{t=0}^T y_{1,t}.
$$

One reverse call to `gradient(Reverse, ...)` gives $\nabla_w g$ and $\nabla_v g$ with the model and initial state fixed, setting up all shadows automatically.

```{code-cell} julia
@inline mean_first_obs(model, x_0, w, v) =
    mean(simulate_lss(model, x_0, w, v).y[1, :])

_, _, dw_rev, dv_rev = gradient(Reverse, mean_first_obs,
                                Const(model), Const(x_0), w, v)

@show mean_first_obs(model, x_0, w, v)

dw_rev # sensitivity wrt evolution shock
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Reverse-mode AD (mean first observation)" begin
    g_val = mean_first_obs(model, x_0, w, v)
    @test g_val ≈ -0.14416898118888172
    @test dw_rev[1, 1] ≈ -0.0033941452461219487
    @test dw_rev[2, 1] ≈ 0.032381219205478144
end
```

The same function also gives derivatives with respect to all model matrices, the initial state, and both shock sequences in one call.
Here we display the derivatives with respect to the entries of $A$.

```{code-cell} julia
dmodel, dx_0, dw, dv = gradient(Reverse, mean_first_obs, model, x_0, w, v)
dmodel.A
```


### Calibration

Suppose we want to choose $a = A_{11}$ so the sample mean of the first observable is close to a target $y^*$.
Holding the simulated shocks fixed, we minimize

$$
L(a) = \left(\frac{1}{T+1} \sum_{t=0}^T y_{1,t}(a) - y^*\right)^2.
$$

In [Optimization.jl](https://github.com/SciML/Optimization.jl), `u` contains the variables we optimize over and `p` holds the fixed inputs.
Only `A` depends on `u`. The other three matrices in `model` are fixed, so `model = (; A, C, G, H)` mixes active and constant fields.
Marking both `mean_first_obs` and `simulate_lss` with `@inline` lets the compiler unpack `model` before Enzyme analyzes activity (for larger non-inlined simulators, pass active matrices separately from `Const` ones).

```{code-cell} julia
function loss(u, p)
    (; x_0, w, v, y_target, C, G, H) = p
    A = [u[1] 0.1 0.0
         0.0 0.7 0.1
         0.0 0.0 0.6]
    model = (; A, C, G, H)
    return (mean_first_obs(model, x_0, w, v) - y_target)^2
end
```

We use `AutoEnzyme()` for the derivative and L-BFGS to minimize the loss.

```{code-cell} julia
y_target = 0.0
p = (; x_0, w, v, y_target, C, G, H)
u_0 = [0.8]

optf = OptimizationFunction(loss, AutoEnzyme())
prob = OptimizationProblem(optf, u_0, p)
sol = solve(prob, OptimizationOptimJL.LBFGS())
successful_retcode(sol) || error("Failed to converge")
(; a = sol.u[1], initial_loss = loss(u_0, p), final_loss = sol.objective)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Calibration (scalar-parameterized A)" begin
    @test sol.u[1] ≈ -0.3793575810829518 rtol = 1e-4
    @test loss(sol.u, p) ≈ 0.0006086293962801094 rtol = 1e-4
    @test loss(sol.u, p) < 0.01
    @test sol.objective ≈ loss(sol.u, p) rtol = 1e-8
end
```

## Verifying High-Performance Differentiable Code

We can check type stability, measure runtime and allocations, and compare the derivatives with finite differences.

### Type Stability

For the simulation in {ref}`simm_lss`, `@inferred` checks that Julia infers a concrete return type.

```{code-cell} julia
@inferred simulate_lss(model, x_0, w, v);
```

### Benchmarking

Next we benchmark `simulate_lss`. Slicing columns and forming intermediate products allocates inside the loop; for large state spaces inside tight loops, `@views`, `mul!`, and preallocated workspaces (see {doc}`automatic differentiation <../more_julia/auto_differentiation>`) avoid heap allocations.

```{code-cell} julia
@btime simulate_lss($model, $x_0, $w, $v);
```

(simm_lss_checks)=
### AD Correctness with Finite Differences

For complicated functions such as simulations, we cannot assume that Enzyme (or any AD system) will necessarily produce correct derivatives. The `EnzymeTestUtils` package provides utilities that automatically check AD results against finite-difference approximations using the appropriate seeding.

#### Forward Mode

Because `simulate_lss` returns `(; x, y)` directly, `test_forward` can compare the tangents of both returned paths against finite differences with no wrapper function.
Here we perturb the initial state.

```{code-cell} julia
test_forward(simulate_lss,
             Duplicated,
             (model, Const),
             (x_0, Duplicated),
             (w, Const),
             (v, Const);
             testset_name = "State and observation paths");
```

#### Reverse Mode

For `test_reverse` we use the scalar mean `mean_first_obs` and mark its return value `Active`.
We first differentiate with respect to the shocks, then with respect to the model and the initial state.

```{code-cell} julia
test_reverse(mean_first_obs,
             Active,
             (model, Const),
             (x_0, Const),
             (w, Duplicated),
             (v, Duplicated);
             testset_name = "Mean with respect to shocks");

# Or with a different set of active arguments
test_reverse(mean_first_obs,
             Active,
             (model, Duplicated),
             (x_0, Duplicated),
             (w, Const),
             (v, Const);
             testset_name = "Mean with respect to model and initial state");
```
