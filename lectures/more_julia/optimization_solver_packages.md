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

(optimization_solver_packages)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Optimization and Nonlinear Solvers

```{contents} Contents
:depth: 2
```

## Overview

In this lecture we introduce a few of the Julia libraries for solving optimization problems, systems of equations, and finding fixed points.

See {doc}`auto-differentiation <../more_julia/auto_differentiation>` for more on calculating gradients and Jacobians for these types of algorithms.


```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["BenchmarkTools", "DifferentiationInterface", "Enzyme", "FixedPointAcceleration", "ForwardDiff", "LinearSolve", "NonlinearSolve", "Optimization", "OptimizationNLopt", "OptimizationOptimJL", "SciMLBase", "StaticArrays"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Statistics, BenchmarkTools
using DifferentiationInterface, LinearSolve, StaticArrays
import Enzyme, ForwardDiff
using FixedPointAcceleration, NonlinearSolve
using Optimization, OptimizationNLopt, OptimizationOptimJL
using SciMLBase: successful_retcode
```

## Optimization.jl Meta-Package

The [Optimization.jl](https://github.com/SciML/Optimization.jl) package provides a unified SciML interface to a variety of optimization packages in Julia, separating the decision variable `u` from fixed parameters `p` and integrating cleanly with automatic differentiation.

Algorithms require loading one of the [supported solver backends](https://docs.sciml.ai/Optimization/stable/#Overview-of-the-solver-packages-in-alphabetical-order), such as `OptimizationOptimJL.jl` (wrapping `Optim.jl` algorithms) or `OptimizationNLopt.jl` (wrapping `NLopt.jl` algorithms).

We start with derivative-free multivariate optimization of the Rosenbrock function:

```{code-cell} julia
rosenbrock(u, p) = (p.a - u[1])^2 + p.b * (u[2] - u[1]^2)^2
u0 = zeros(2)
p = (; a = 1.0, b = 100.0)

prob = OptimizationProblem(rosenbrock, u0, p)
sol = solve(prob, NelderMead())
successful_retcode(sol) || error("Failed to converge")
println("minimum = $(sol.objective) with argmin = $(sol.u)")
sol.stats
```

Always check convergence with `successful_retcode(sol)` (imported via `using SciMLBase: successful_retcode`). If the check fails, `||` evaluates the right-hand side and throws an error.

### Gradients and Automatic Differentiation

Derivative-free methods like `NelderMead()` require many function evaluations. For smooth problems, pass an AD backend via `OptimizationFunction` to use gradient-based algorithms such as `LBFGS()` or `BFGS()`. See {doc}`auto-differentiation <../more_julia/auto_differentiation>` for choosing among AD backends such as `AutoForwardDiff()` and `AutoEnzyme()`.

```{code-cell} julia
f_fd = OptimizationFunction(rosenbrock, AutoForwardDiff())
prob_fd = OptimizationProblem(f_fd, u0, p)
sol_fd = solve(prob_fd, LBFGS())
successful_retcode(sol_fd) || error("Failed to converge")
println("minimum = $(sol_fd.objective) with argmin = $(sol_fd.u) " *
        "in $(sol_fd.stats.iterations) iterations")
```

Or use `Enzyme.jl`, which has longer compilation times but scales well to larger decision vectors `u`:

```{code-cell} julia
f_enzyme = OptimizationFunction(rosenbrock, AutoEnzyme())
prob_enzyme = OptimizationProblem(f_enzyme, u0, p)
sol_enzyme = solve(prob_enzyme, BFGS())
successful_retcode(sol_enzyme) || error("Failed to converge")
println("minimum = $(sol_enzyme.objective) with argmin = $(sol_enzyme.u) " *
        "in $(sol_enzyme.stats.iterations) iterations")
```

When an objective is smooth enough for gradient-based optimizers (`LBFGS()`, `BFGS()`) but calls non-differentiable or external code, pass `AutoFiniteDiff()` to approximate gradients with finite differences (using a looser tolerance such as `abstol = 1e-6` to match finite-difference accuracy):

```{code-cell} julia
f_fin = OptimizationFunction(rosenbrock, AutoFiniteDiff())
prob_fin = OptimizationProblem(f_fin, u0, p)
sol_fin = solve(prob_fin, LBFGS(); abstol = 1e-6)
successful_retcode(sol_fin) || error("Failed to converge")
println("minimum = $(sol_fin.objective) with argmin = $(sol_fin.u) " *
        "in $(sol_fin.stats.iterations) iterations")
```

You can also supply an analytical in-place gradient `grad!(G, u, p)`:

```{code-cell} julia
function rosenbrock_grad!(G, u, p)
    G[1] = -2.0 * (p.a - u[1]) - 4.0 * p.b * (u[2] - u[1]^2) * u[1]
    G[2] = 2.0 * p.b * (u[2] - u[1]^2)
    return nothing
end

f_grad = OptimizationFunction(rosenbrock; grad = rosenbrock_grad!)
prob_grad = OptimizationProblem(f_grad, u0, p)
sol_grad = solve(prob_grad, LBFGS())
successful_retcode(sol_grad) || error("Failed to converge")
println("minimum = $(sol_grad.objective) with argmin = $(sol_grad.u) " *
        "in $(sol_grad.stats.iterations) iterations")
```

For non-smooth or multimodal problems, `OptimizationOptimJL` also exposes stochastic global methods such as `SimulatedAnnealing()` and `ParticleSwarm()` (though these typically require many more iterations to converge).

### Box-Constrained and Univariate Optimization

Pass box bounds via `lb` and `ub` in `OptimizationProblem`, and set `sense = MaxSense` to maximize an objective directly rather than passing its negation to a minimizer. For derivative-free bounded problems (including 1D objectives), `NLopt.LN_BOBYQA()` from `OptimizationNLopt.jl` is fast and robust.

```{warning}
`OptimizationNLopt.jl` maps `solve`'s `abstol` and `reltol` only to *objective* tolerances (`ftol_abs` and `ftol_rel`), and forwards extra keyword arguments to `NLopt.nlopt_set_param`. Passing `xtol_rel = 1e-8` directly to `solve` is therefore silently ignored (and bare `NLopt.LN_BOBYQA()` runs until floating-point roundoff). To set a stopping tolerance on the decision variable `u`, construct `opt = Opt(:LN_BOBYQA, length(u0))`, set `opt.xtol_rel = 1e-8`, and pass `opt` to `solve(prob, opt)`.
```

```{code-cell} julia
f_1d(u, p) = (u[1] - p.a)^2
p_1d = (; a = 0.25, b = 1.0)

prob_min = OptimizationProblem(f_1d, [0.0], p_1d; lb = [-2.0], ub = [1.0])
sol_min = solve(prob_min, NLopt.LN_BOBYQA())
successful_retcode(sol_min) || error("Failed to converge")
xmin = sol_min.u[1]
fmin = sol_min.objective
```

```{code-cell} julia
g_1d(u, p) = p.b - (u[1] - p.a)^2
prob_max = OptimizationProblem(g_1d, [0.0], p_1d;
                               lb = [-2.0], ub = [1.0], sense = MaxSense)
opt = Opt(:LN_BOBYQA, 1)
opt.xtol_rel = 1e-8
sol_max = solve(prob_max, opt)
successful_retcode(sol_max) || error("Failed to converge")
xmax = sol_max.u[1]
fmax = sol_max.objective
```

See the [Optimization.jl documentation](https://docs.sciml.ai/Optimization/stable/) for additional solvers and general equality/inequality constraints.

```{note}
Standalone packages such as [Optim.jl](https://github.com/JuliaNLSolvers/Optim.jl) (for univariate and multivariate optimization) and [BlackBoxOptim.jl](https://github.com/robertfeldt/BlackBoxOptim.jl) (for derivative-free global optimization) also exist as direct alternatives.  We standardize on `Optimization.jl` across these lectures, wrapping backends such as `OptimizationOptimJL.jl` and `OptimizationNLopt.jl` (for `NLopt.jl`).
```

## JuMP.jl

The [JuMP.jl](https://github.com/JuliaOpt/JuMP.jl) package is an ambitious implementation of a modelling language for optimization problems in Julia.

In that sense, it is more like an AMPL (or Pyomo) built on top of the Julia
language with macros, and able to use a variety of different commercial and open-source solvers.

If you have a linear, quadratic, conic, mixed-integer linear, etc. problem then this will likely be the ideal "meta-package" for calling various solvers.

For nonlinear problems, the modelling language may make things difficult for complicated functions (as it is not designed to be used as a general-purpose nonlinear optimizer).

See the [quick start guide](http://www.juliaopt.org/JuMP.jl/0.18/quickstart.html) for more details on all of the options.

The following is an example of calling a linear objective with a nonlinear constraint (provided by an external function).

Here `Ipopt` stands for `Interior Point OPTimizer`, a [nonlinear solver](https://github.com/JuliaOpt/Ipopt.jl) in Julia

```{code-block} julia
using JuMP, Ipopt
# solve
# max( x[1] + x[2] )
# st sqrt(x[1]^2 + x[2]^2) <= 1

function squareroot(x) # pretending we don't know sqrt()
    z = x # Initial starting point for Newton’s method
    while abs(z * z - x) > 1e-13
        z = z - (z * z - x) / (2z)
    end
    return z
end
m = Model(Ipopt.Optimizer)
# need to register user defined functions for AD
JuMP.register(m, :squareroot, 1, squareroot, autodiff = true)

@variable(m, x[1:2], start=0.5) # start is the initial condition
@objective(m, Max, sum(x))
@NLconstraint(m, squareroot(x[1]^2 + x[2]^2)<=1)
@show JuMP.optimize!(m)
```

And this is an example of a nonlinear objective

```{code-block} julia
# solve
# min (1-x)^2 + (100(y-x^2)^2)
# st x + y == 10

using JuMP, Ipopt
m = Model(Ipopt.Optimizer) # settings for the solver
@variable(m, x, start=0.0)
@variable(m, y, start=0.0)

@NLobjective(m, Min, (1 - x)^2+100(y - x^2)^2)

JuMP.optimize!(m)
println("x = ", value(x), " y = ", value(y))

# adding a (linear) constraint
@constraint(m, x + y==10)
JuMP.optimize!(m)
println("x = ", value(x), " y = ", value(y))
```


## NonlinearSolve.jl Meta-Package
Within the [SciML](https://sciml.ai/) ecosystem, the [NonlinearSolve.jl](https://github.com/SciML/NonlinearSolve.jl) package provides a unified interface for univariate root-finding, nonlinear systems of equations, and fixed-point problems. It builds on top of other SciML packages and offers advanced features such as automatic differentiation, various solver algorithms, and support for large-scale problems.  Furthermore, as with `Optimization.jl`, it has convenient integration with automatic differentiation (as well as implementing AD for the solver itself, with respect to parameters).

In general, we suggest using this meta-package where possible as it provides a well-maintained interface amenable to switching out solvers in the future. 

### Basic Examples

Here we adapt examples directly from the [documentation](https://docs.sciml.ai/NonlinearSolve/stable/).

First we can solve a system of equations as a closure over a constant `c`.

```{code-cell} julia
c = 2.0
f(u, p) = u .* u .- c # p ignored
u0 = [1.0, 1.0]
prob = NonlinearProblem(f, u0) # defaults to p = nothing
sol = solve(prob, NewtonRaphson())
```
In this case, the `p` argument (which can hold parameters) is ignored, but needs to be present in SciML problems.

The `NewtonRaphson()` method is a built-in solver, and not an external package.  We can access the results through `sol.u` and see other information such as the return code

```{code-cell} julia
@show sol.u
@show sol.retcode
sol.stats
```


We can see further details on the algorithm itself, and see that it uses `ForwardDiff.jl` by default since `NewtonRaphson()` requires a Jacobian.

```{code-cell} julia
sol.alg
```

You can see the performance of this algorithm in this context, which uses a large number of allocations relative to the simplicity of the problem.

```{code-cell} julia
@benchmark solve($prob, NewtonRaphson())
```

### Using Parameters and Inplace Functions
SciML interfaces prefer to cleanly separate a function argument and a parameter argument, which makes it easier to handle parameterized problems and ensure flexible code.

To use this, we rewrite our example above to use the previously ignored parameter `p`.

```{code-cell} julia
f(u, p) = u .* u .- p
u0 = [1.0, 1.0]
p = 2.0
prob = NonlinearProblem(f, u0, p) # pass the `p`
```

Note that `prob` shows `In-place: false`.

Benchmarking this version.

```{code-cell} julia
@btime solve($prob, NewtonRaphson())
```

This may or may not have better performance than the previous version which used the closure.

Regardless, it will still have many allocations, which can be a significant fraction of the runtime for problems small or large.

To support this, the SciML ecosystem has a bias towards in-place functions.  Here we add another version of the function `f!(du, u, p)` to be in-place, modifying the first argument, which the solver detects.

```{code-cell} julia
function f!(du, u, p)
    du .= u .* u .- p
end
prob = NonlinearProblem(f!, u0, p)
@btime solve($prob, NewtonRaphson())
```

Note the decrease in allocations, and possibly time depending on your system.

### Patterns for Parameters

The `p` argument can be anything, including named tuples, vectors, or a single value as above.

A common pattern appropriate for more complicated code is to use a named tuple packing and unpacking.

```{code-cell} julia
function f_nt(u, p)
    (; c) = p # unpack any arguments in the named tuple
    return u .* u .- c
end

p_nt = (c = 2.0,) # named tuple
prob_nt = NonlinearProblem(f_nt, u0, p_nt)
@btime solve($prob_nt, NewtonRaphson())
```


### Small Systems
For small systems, the solver is able to use [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl) which can further improve performance.  These fixed-size arrays require using the out-of-place formulation, but otherwise require no special handling.

```{code-cell} julia
using StaticArrays
f_SA(u, p) = SA[u[1] * u[1] - p, u[2] * u[2] - p] # rewrote without broadcasting
u0_static = SA[1.0, 1.0] # static array
prob = NonlinearProblem(f_SA, u0_static, p)
```

Note that the problem shows that this is `In-place: false` and operates on the `SVector{2, Float64}` type.

Next we can benchmark this version, where we can use a simpler non-allocating solver designed for small systems, `SimpleNewtonRaphson()`.  See [the docs](https://docs.sciml.ai/NonlinearSolve/stable/native/simplenonlinearsolve/) for more details on solvers optimized for non-allocating algorithms.

```{code-cell} julia
@btime solve($prob, SimpleNewtonRaphson())
```

Depending on your system, you may find this is 100 to 1000x faster than the original version using closures and allocations.

```{note}
In principle it should be equivalent to use our previous `f` instead of `f_SA`, but depending on package and compiler versions it may not achieve the full 0 allocations.  Regardless, try the generic function first before porting over to a new function.  The `SimpleNewtonRaphson()` function is also specialized to avoid any internal allocations for small systems, but you will even see some benefits with `NewtonRaphson()`.
```

### Using Other Solvers and Fixed Points
While it has some pre-built solvers, as we used above, it is primarily intended as a meta-package.  To use one of the many [external solver packages](https://docs.sciml.ai/NonlinearSolve/stable/solvers/nonlinear_system_solvers/) you simply need to ensure the package is in your Project file and then include it.

For fixed-point problems $T(u, p) = u$, pass the residual $g(u, p) = T(u, p) - u$ to `NonlinearProblem`.  Using `T(u, p) - u` lets derivative-free quasi-Newton, fixed-point acceleration, and derivative-based solvers run on the exact same problem:

* **`Broyden(; alpha = -1.0)`**: default derivative-free solver for small to medium fixed points (setting `alpha = -1.0` matches the negative diagonal of $J_{T-I}$ and makes the first step $u_1 = T(u_0)$).
* **`FixedPointAccelerationJL(; m = 5)`** (from [FixedPointAcceleration.jl](https://github.com/s-baumann/FixedPointAcceleration.jl)): Anderson acceleration for large derivative-free grids; pass `algorithm = :Simple` for naive iteration $u_{k+1} = u_k + g(u_k, p)$.
* **`NewtonRaphson()`** / **`NewtonRaphson(; linsolve = KrylovJL_GMRES())`**: derivative-based dense or matrix-free Newton-Krylov methods (via `LinearSolve.jl`) for differentiable operators, using `ForwardDiff.jl` (`AutoForwardDiff()`) by default unless another backend is passed via `autodiff` (such as `AutoEnzyme()` or `AutoFiniteDiff()`).

```{code-cell} julia
f_fp(u, p) = -0.25 .* (u .* u .- p)
prob_fp = NonlinearProblem(f_fp, u0, p)

for (name, alg) in (("Broyden", Broyden(; alpha = -1.0)),
                    ("Simple", FixedPointAccelerationJL(; algorithm = :Simple)),
                    ("Anderson", FixedPointAccelerationJL(; m = 5)),
                    ("NewtonRaphson", NewtonRaphson()),
                    ("Newton-Krylov",
                     NewtonRaphson(; linsolve = KrylovJL_GMRES())))
    sol = solve(prob_fp, alg; abstol = 1e-8)
    successful_retcode(sol) || error("Failed to converge")
    println("$name: u = $(round.(sol.u; digits = 6)), " *
            "max |r| = $(round(maximum(abs, sol.resid); sigdigits = 2)), " *
            "nf = $(sol.stats.nf)")
end
```

As above, check convergence with `successful_retcode(sol)`.

### Bracketing Solvers and Rootfinding Problems

The `NonlinearProblem` type is intended for algorithms which use an initial condition (and may or may not use derivatives).

For one-dimensional problems on a sign-changing interval $[a, b]$, use an `IntervalNonlinearProblem` with [bracketing methods](https://docs.sciml.ai/NonlinearSolve/stable/solvers/bracketing_solvers/#bracketing).

For example, from the [documentation](https://docs.sciml.ai/NonlinearSolve/stable/tutorials/getting_started/#Problem-Type-2:-Solving-Interval-Rootfinding-Problems-with-Bracketing-Methods),

```{code-cell} julia
f_bracketed(u, p) = u * u - p
uspan = (1.0, 2.0) # brackets
p = 2.0
prob = IntervalNonlinearProblem(f_bracketed, uspan, p)
sol = solve(prob)
successful_retcode(sol) || error("Failed to converge")
sol.u
```

As another example, consider finding the root of

```{math}
:label: root_f

f(x) = \sin(4 (x - 1/4)) + x + x^{20} - 1
```

on $[0, 1]$, which the plot below shows is approximately `0.408`:

```{figure} /_static/figures/sine-screenshot-2.png

```

```{code-cell} julia
f_sine(x, p) = sin(4 * (x - 1 / 4)) + x + x^20 - 1
prob = IntervalNonlinearProblem(f_sine, (0.0, 1.0))
sol = solve(prob)
successful_retcode(sol) || error("Failed to converge")
sol.u
```

```{note}
Standalone packages such as [Roots.jl](https://github.com/JuliaMath/Roots.jl) (for 1D root-finding) and [NLsolve.jl](https://github.com/JuliaNLSolvers/NLsolve.jl) (for nonlinear systems and fixed points) also exist as alternatives.  We standardize on `NonlinearSolve.jl` across these lectures for its unified `Problem`/`solve` interface, automatic differentiation integration, and solver ecosystem.
```

## Differentiable Solvers

Passing model parameters explicitly through `p` lets SciML differentiate through `solve` with respect to `p`, yielding derivatives of both the optimal value (`sol.objective`) and the solution (`sol.u`). We use [DifferentiationInterface.jl](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface/stable/) (`derivative`, `gradient`, and `jacobian`, wrapping fixed inputs in `Constant`) so the AD backend is swappable; see {doc}`auto-differentiation <../more_julia/auto_differentiation>` for more details.

For fixed points and nonlinear systems, `derivative` differentiates the solution across every state on the grid at once with respect to $\beta$, even when solved with derivative-free `Broyden`:

```{code-cell} julia
T_asset(v, p) = p.d .+ p.beta .* (p.P * v)

function asset_price(p; alg = Broyden(; alpha = -1.0),
                     abstol = 1e-10, maxiters = 500)
    prob = NonlinearProblem((v, p) -> T_asset(v, p) .- v,
                            zeros(length(p.d)), p)
    sol = solve(prob, alg; abstol, maxiters)
    successful_retcode(sol) || error("Failed to converge")
    return sol.u
end

p_asset = (; beta = 0.95,
           P = [0.7 0.2 0.1; 0.1 0.8 0.1; 0.1 0.2 0.7],
           d = [1.0, 2.0, 3.0])
v_star = asset_price(p_asset)
backend = AutoForwardDiff()
dv_dbeta = derivative((beta, p) -> asset_price((; p..., beta)),
                      backend, p_asset.beta, Constant(p_asset))
@show v_star
@show dv_dbeta;
```

For optimization problems, consider a consumer choosing a two-good bundle $x$ to maximize quasilinear utility net of expenditure given prices and preference weights in `p`:

```{code-cell} julia
function consumer_surplus(x, p)
    (; prices, alpha, rho, gamma) = p
    u = (alpha[1] * x[1]^rho + alpha[2] * x[2]^rho)^(gamma / rho) / gamma
    return u - dot(prices, x)
end

function solve_demand(p; x_iv = [0.5, 0.5], lb = [1e-4, 1e-4],
                      ub = [20.0, 20.0], alg = LBFGS(),
                      abstol = 1e-10, reltol = 1e-10, maxiters = 500)
    optf = OptimizationFunction(consumer_surplus, AutoForwardDiff())
    prob = OptimizationProblem(optf, x_iv, p; lb, ub, sense = MaxSense)
    sol = solve(prob, alg; abstol, reltol, maxiters)
    successful_retcode(sol) || error("Failed to converge")
    return (; x = sol.u, value = sol.objective)
end

p_demand = (; prices = [1.0, 1.5], alpha = [0.6, 0.4],
            rho = 0.5, gamma = 0.7)
demand = solve_demand(p_demand)

# Envelope condition: ∇_prices V*(prices, α) = -x*(prices, α)
dV_dprices = gradient(
    (prices, p) -> solve_demand((; p..., prices)).value,
    backend, p_demand.prices, Constant(p_demand))
@show demand.x, -dV_dprices

# Jacobians of the optimal bundle x* wrt prices and preference weights α
dx_dprices = jacobian(
    (prices, p) -> solve_demand((; p..., prices)).x,
    backend, p_demand.prices, Constant(p_demand))
dx_dalpha = jacobian(
    (alpha, p) -> solve_demand((; p..., alpha)).x,
    backend, p_demand.alpha, Constant(p_demand))
@show dx_dprices
@show dx_dalpha;
```
