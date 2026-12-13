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

Building on the {doc}`linear state space model <../introduction_dynamics/linear_models>` and the {doc}`Kalman filter <../introduction_dynamics/kalman>`, we use [Enzyme.jl](https://enzymead.github.io/Enzyme.jl/stable/) to differentiate simulations. See {doc}`automatic differentiation <../more_julia/auto_differentiation>` for background on in-place operations and Enzyme wrappers.

Along the way, you will learn practical patterns for high-performance differentiable code:

* Reusing storage in **in-place simulations**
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
using Pkg; pkgs = ["BenchmarkTools", "Enzyme", "EnzymeTestUtils", "Optimization", "OptimizationOptimJL", "Plots"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Random, Test, Enzyme, Statistics
using Optimization, OptimizationOptimJL, EnzymeTestUtils
using BenchmarkTools
using Plots
```

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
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

The three-argument form `mul!(Y, A, X)` writes $AX$ into $Y$.
The five-argument form `mul!(Y, A, X, 1.0, 1.0)` adds $AX$ to the current contents of $Y$.
We advance the states one column at a time, then compute all observations at once as $Y = GX + HV$.

```{code-cell} julia
@inline function simulate_lss!(x, y, model, x_0, w, v)
    (; A, C, G, H) = model
    x[:, 1] .= x_0
    @views for t in axes(w, 2)
        mul!(x[:, t + 1], A, x[:, t])
        mul!(x[:, t + 1], C, w[:, t], 1.0, 1.0)
    end
    mul!(y, G, x)
    mul!(y, H, v, 1.0, 1.0)
    return nothing
end
```

The simulation writes into the preallocated arrays `x` and `y`. The macro `@views` lets the matrix-vector products use the columns directly.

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

x = zeros(N, T + 1)
y = zeros(M, T + 1)

simulate_lss!(x, y, model, x_0, w, v)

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
A single forward pass gives the responses of both $x_t$ and $y_t$ at every date.

```{code-cell} julia
dx = Enzyme.make_zero(x)
dy = Enzyme.make_zero(y)
dw = Enzyme.make_zero(w)
dw[1, 1] = 1.0

autodiff(Forward, simulate_lss!,
         Duplicated(x, dx), Duplicated(y, dy),
         Const(model), Const(x_0), Duplicated(w, dw), Const(v))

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
Enzyme writes the two paths of derivatives into separate shadow arrays.

```{code-cell} julia
dx_batch = (Enzyme.make_zero(x), Enzyme.make_zero(x))
dy_batch = (Enzyme.make_zero(y), Enzyme.make_zero(y))
dmodels = (Enzyme.make_zero(model), Enzyme.make_zero(model))
dmodels[1].A[1, 1] = 1.0
dmodels[2].A[2, 1] = 1.0

autodiff(Forward,
         simulate_lss!,
         BatchDuplicated(x, dx_batch), # batch duplicated to match dmodels
         BatchDuplicated(y, dy_batch),
         BatchDuplicated(model, dmodels),
         Const(x_0),
         Const(w),
         Const(v))
display(dy_batch[1])
display(dy_batch[2])
```

The first column of each output is zero because $y_0 = Gx_0 + Hv_0$ does not depend on $A$.

### Differentiating Functions of Simulation

Often we care about scalars of the simulated paths. For example, the average of the first observable is

$$
g(w, v) = \frac{1}{T+1} \sum_{t=0}^T y_{1,t}.
$$

One reverse pass gives $\nabla_w g$ and $\nabla_v g$ with the model and initial state fixed.

```{code-cell} julia
mean_first_observation(y) = mean(@view y[1, :])

function g(x, y, model, x_0, w, v)
    simulate_lss!(x, y, model, x_0, w, v)
    return mean_first_observation(y)
end

x_rev = zeros(N, T + 1)
y_rev = zeros(M, T + 1)
dx_rev = Enzyme.make_zero(x_rev)
dy_rev = Enzyme.make_zero(y_rev)
dw_rev = Enzyme.make_zero(w)
dv_rev = Enzyme.make_zero(v)

autodiff(Reverse,
         g,
         Duplicated(x_rev, dx_rev), # output/buffer
         Duplicated(y_rev, dy_rev), # output/buffer
         Const(model),
         Const(x_0),
         Duplicated(w, dw_rev),   # active shocks
         Duplicated(v, dv_rev))

@show g(x, y, model, x_0, w, v)

dw_rev # sensitivity wrt evolution shock
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Reverse-mode AD (mean first observation)" begin
    g_val = g(x, y, model, x_0, w, v)
    @test g_val ≈ -0.14416898118888172
    @test dw_rev[1, 1] ≈ -0.0033941452461219487
    @test dw_rev[2, 1] ≈ 0.032381219205478144
end
```

The arrays `x_rev` and `y_rev` carry derivatives from the shocks to the mean, so both require shadows.
We can also allocate the arrays inside the function and let `gradient` set up the shadows for us.
Here we differentiate with respect to the model matrices, the initial state and both shock sequences.
We display the derivatives with respect to the entries of $A$.

```{code-cell} julia
@inline function g2(model, x_0, w, v)
    T = size(w, 2)
    x = similar(model.A, length(x_0), T + 1)
    y = similar(model.A, size(model.G, 1), T + 1)
    simulate_lss!(x, y, model, x_0, w, v)
    return mean_first_observation(y)
end

dmodel, dx_0, dw, dv = gradient(Reverse, g2, model, x_0, w, v)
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
Marking both `g2` and `simulate_lss!` with `@inline` lets the compiler unpack `model` before Enzyme analyzes activity (for larger non-inlined simulators, pass active matrices separately from `Const` ones).

```{code-cell} julia
function loss(u, p)
    (; x_0, w, v, y_target, C, G, H) = p
    A = [u[1] 0.1 0.0
         0.0 0.7 0.1
         0.0 0.0 0.6]
    model = (; A, C, G, H)
    return (g2(model, x_0, w, v) - y_target)^2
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

We can check how much memory the simulation allocates and compare the derivatives with finite differences.

### Type Stability

For the simulation in {ref}`simm_lss`, `@inferred` checks that Julia infers the return type `Nothing`.

```{code-cell} julia
@inferred simulate_lss!(x, y, model, x_0, w, v)
```

### Allocation Checking

Next we check that the simulation does not allocate any memory during execution.

```{code-cell} julia
@btime simulate_lss!($x, $y, $model, $x_0, $w, $v)
```

(simm_lss_checks)=
### AD Correctness with Finite Differences

For complicated functions such as simulations, we cannot assume that Enzyme (or any AD system) will necessarily produce correct derivatives. The `EnzymeTestUtils` package provides utilities that automatically check AD results against finite-difference approximations using the appropriate seeding.

#### Forward Mode

In {ref}`simm_lss_diff`, `autodiff` writes the tangents into `dx` and `dy` even though `simulate_lss!` returns `nothing`.
The function `test_forward` compares the tangents of the **return value** with finite differences.
We therefore wrap the simulation and return both arrays it mutates, `x` and `y`.
Here we perturb the initial state.

```{code-cell} julia
function test_forward_simulate_lss!(x, y, model, x_0, w, v)
    simulate_lss!(x, y, model, x_0, w, v)
    return x, y
end

test_forward(test_forward_simulate_lss!,
             Duplicated,
             (x, Duplicated),
             (y, Duplicated),
             (model, Const),
             (x_0, Duplicated),
             (w, Const),
             (v, Const);
             testset_name = "State and observation paths");
```

#### Reverse Mode

For `test_reverse` we use the scalar mean `g` and mark its return value `Active`.
We first differentiate with respect to the shocks, then with respect to the model and the initial state.

```{code-cell} julia
x_rev = zeros(N, T + 1)
y_rev = zeros(M, T + 1)

test_reverse(g,
             Active,
             (x_rev, Duplicated),
             (y_rev, Duplicated),
             (model, Const),
             (x_0, Const),
             (w, Duplicated),
             (v, Duplicated);
             testset_name = "Mean with respect to shocks");

# Or with a different set of active arguments
test_reverse(g,
             Active,
             (x_rev, Duplicated),
             (y_rev, Duplicated),
             (model, Duplicated),
             (x_0, Duplicated),
             (w, Const),
             (v, Const);
             testset_name = "Mean with respect to model and initial state");
```
