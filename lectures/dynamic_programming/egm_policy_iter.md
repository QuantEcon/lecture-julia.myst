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

(egm_policy_iter)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# {index}`Optimal Growth III: The Endogenous Grid Method <single: Optimal Growth III: The Endogenous Grid Method>`

```{contents} Contents
:depth: 2
```

## Overview

We solved the stochastic optimal growth model using

1. {doc}`value function iteration <../dynamic_programming/optgrowth>`
1. {doc}`Euler-equation-based time iteration <../dynamic_programming/coleman_policy_iter>`

We found time iteration to be significantly more accurate at each step.

In this lecture we'll look at an ingenious twist on the time iteration technique called the **endogenous grid method** (EGM).

EGM is a numerical method for implementing policy iteration invented by [Chris Carroll](http://www.econ2.jhu.edu/people/ccarroll/).

It is a good example of how a clever algorithm can save a massive amount of computer time.

(Massive when we multiply saved CPU cycles on each implementation times the number of implementations worldwide)

The original reference is {cite}`Carroll2006`.

## Key Idea

Let's start by reminding ourselves of the theory and then see how the numerics fit in.

### Theory

Take the model set out in {doc}`the time iteration lecture <../dynamic_programming/coleman_policy_iter>`, following the same terminology and notation.

The Euler equation is

```{math}
:label: egm_euler

(u'\circ c^*)(y)
= \beta \int (u'\circ c^*)(f(y - c^*(y)) z) f'(y - c^*(y)) z \phi(dz)
```

As we saw, the Coleman operator is a nonlinear operator $K$ engineered so that $c^*$ is a fixed point of $K$.

It takes as its argument a continuous strictly increasing consumption policy $g \in \Sigma$.

It returns a new function $Kg$,  where $(Kg)(y)$ is the $c \in (0, y)$ that solves

```{math}
:label: egm_coledef

u'(c)
= \beta \int (u' \circ g) (f(y - c) z ) f'(y - c) z \phi(dz)
```

### Exogenous Grid

As discussed in {doc}`the lecture on time iteration <../dynamic_programming/coleman_policy_iter>`, to implement the method on a computer we need numerical approximation.

In particular, we represent a policy function by a set of values on a finite grid.

The function itself is reconstructed from this representation when necessary, using interpolation or some other method.

{doc}`Previously <../dynamic_programming/coleman_policy_iter>`, to obtain a finite representation of an updated consumption policy we

* fixed a grid of income points $\{y_i\}$
* calculated the consumption value $c_i$ corresponding to each
  $y_i$ using {eq}`egm_coledef` and a root finding routine

Each $c_i$ is then interpreted as the value of the function $K g$ at $y_i$.

Thus, with the points $\{y_i, c_i\}$ in hand, we can reconstruct $Kg$ via approximation.

Iteration then continues...

### Endogenous Grid

The method discussed above requires a root finding routine to find the
$c_i$ corresponding to a given income value $y_i$.

Root finding is costly because it typically involves a significant number of
function evaluations.

As pointed out by Carroll {cite}`Carroll2006`, we can avoid this if
$y_i$ is chosen endogenously.

The only assumption required is that $u'$ is invertible on $(0, \infty)$.

The idea is this:

First we fix an *exogenous* grid $\{k_i\}$ for capital ($k = y - c$).

Then we obtain  $c_i$ via

```{math}
:label: egm_getc

c_i =
(u')^{-1}
\left\{
    \beta \int (u' \circ g) (f(k_i) z ) \, f'(k_i) \, z \, \phi(dz)
\right\}
```

where $(u')^{-1}$ is the inverse function of $u'$.

Finally, for each $c_i$ we set $y_i = c_i + k_i$.

It is clear that each $(y_i, c_i)$ pair constructed in this manner satisfies {eq}`egm_coledef`.

With the points $\{y_i, c_i\}$ in hand, we can reconstruct $Kg$ via approximation as before.

The name EGM comes from the fact that the grid $\{y_i\}$ is  determined **endogenously**.

## Implementation

Let's implement this version of the Coleman operator and see how it performs.

### The Operator

Here's an implementation of $K$ using EGM as described above.


```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["BenchmarkTools", "Interpolations", "LaTeXStrings", "NonlinearSolve", "Plots", "SciMLBase"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using Statistics
using BenchmarkTools, Interpolations, LaTeXStrings, Random, NonlinearSolve
using SciMLBase: successful_retcode
using Plots
```

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
```

```{code-cell} julia
function coleman_egm(g, k_grid, beta, u_prime, u_prime_inv, f, f_prime,
                     shocks)

    # Allocate memory for value of consumption on endogenous grid points
    c = similar(k_grid)

    # Solve for updated consumption value
    for (i, k) in enumerate(k_grid)
        vals = u_prime.(g.(f(k) * shocks)) .* f_prime(k) .* shocks
        c[i] = u_prime_inv(beta * mean(vals))
    end

    # Determine endogenous grid
    y = k_grid + c  # y_i = k_i + c_i

    # Update policy function and return
    # Anchor at (0, 0) so linear interpolation on (0, y[1]) stays feasible
    Kg = linear_interpolation([zero(eltype(y)); y], [zero(eltype(c)); c],
                             extrapolation_bc = Line())
    Kg_f(x) = Kg(x)
    return Kg_f
end
```

Note the lack of any root finding algorithm.

We'll also run our original implementation, which uses an exogenous grid and requires root finding, so we can perform some comparisons

```{code-cell} julia
function euler_residual(c, p)
    (; y, beta, u_prime, f, f_prime, shocks, g_func) = p
    vals = u_prime.(g_func.(f(y - c) * shocks)) .* f_prime(y - c) .* shocks
    return u_prime(c) - beta * mean(vals)
end

function K(g, grid, beta, u_prime, f, f_prime, shocks;
           opt_lb = 1e-10, alg = ModAB(), abstol = 1e-12, maxiters = 1000)
    g_func = linear_interpolation(grid, g, extrapolation_bc = Line())
    Kg = similar(g)

    # solve for updated consumption value
    for (i, y) in enumerate(grid)
        p = (; y, beta, u_prime, f, f_prime, shocks, g_func)
        prob = IntervalNonlinearProblem(euler_residual,
                                        (opt_lb, y - opt_lb), p)
        sol = solve(prob, alg; abstol, maxiters)
        successful_retcode(sol) || error("Failed to converge")
        Kg[i] = sol.u
    end
    return Kg
end
```

Let's test out the code above on some example parameterizations.

### Testing on the Log / Cobb--Douglas case

As we {doc}`did for value function iteration <../dynamic_programming/optgrowth>` and {doc}`time iteration <../dynamic_programming/coleman_policy_iter>`, let's start by testing our method with the log-linear benchmark.

The first step is to bring in the model that we used in the {doc}`time iteration lecture <../dynamic_programming/coleman_policy_iter>`.

```{code-cell} julia
isoelastic(c, gamma) = isone(gamma) ? log(c) : (c^(1 - gamma) - 1) / (1 - gamma)
function growth_model(; alpha = 0.65,            # Productivity parameter
                      beta = 0.95,             # Discount factor
                      gamma = 1.0,             # Risk aversion
                      mu = 0.0,                # First parameter in lognorm(mu, s)
                      s = 0.1,                 # Second parameter in lognorm(mu, s)
                      grid_min = 1e-6,         # Smallest grid point
                      grid_max = 4.0,          # Largest grid point
                      grid_size = 200,         # Number of grid points
                      grid = range(grid_min, grid_max, length = grid_size),
                      u = c -> isoelastic(c, gamma),  # utility function
                      u_prime = c -> c^(-gamma),  # marginal utility
                      f = k -> k^alpha,        # production function
                      f_prime = k -> alpha * k^(alpha - 1))
    return (; alpha, beta, gamma, mu, s, grid_min, grid_max, grid_size, grid,
            u, u_prime, f, f_prime)
end
```

Next we generate an instance

```{code-cell} julia
mlog = growth_model(); # Log Linear model
```

We also need some shock draws for Monte Carlo integration

```{code-cell} julia
Random.seed!(42); # For reproducible behavior.

shock_size = 250     # Number of shock draws in Monte Carlo integral
shocks = exp.(mlog.mu .+ mlog.s * randn(shock_size));
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Shocks Test" begin
    @test shocks[3] ≈ 0.9689921220372906
    @test shocks[19] ≈ 1.4354948252431825
end
```

As a preliminary test, let's see if $K c^* = c^*$, as implied by the theory

```{code-cell} julia
c_star(y) = (1 - mlog.alpha * mlog.beta) * y

# some useful constants
ab = mlog.alpha * mlog.beta
c1 = log(1 - ab) / (1 - mlog.beta)
c2 = (mlog.mu + mlog.alpha * log(ab)) / (1 - mlog.alpha)
c3 = 1 / (1 - mlog.beta)
c4 = 1 / (1 - ab)

v_star(y) = c1 + c2 * (c3 - c4) + c4 * log(y)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Fixed-Point Tests" begin
    @test [c1, c2, c3, c4] ≈
          [-19.22053251431091, -0.8952843908914377, 19.999999999999982,
           2.61437908496732]
end
```

```{code-cell} julia
function verify_true_policy(m, shocks, c_star)
    (; grid, beta, u_prime, f, f_prime) = m
    c_star_new = coleman_egm(c_star, grid, beta, u_prime, u_prime, f, f_prime,
                             shocks)

    plt = plot()
    plot!(plt, grid, c_star.(grid), lw = 2, label = L"optimal policy $c^*$")
    plot!(plt, grid, c_star_new.(grid), lw = 2, label = L"Kc^*")
    plot!(plt, legend = :topleft)
end
```

```{code-cell} julia
verify_true_policy(mlog, shocks, c_star)
```

```{code-cell} julia
---
tags: [remove-cell]
---
# This should look like a 45-degree line.
```

Notice that we're passing `u_prime` to `coleman_egm` twice.

The reason is that, in the case of log utility, $u'(c) = (u')^{-1}(c) = 1/c$.

Hence `u_prime` and `u_prime_inv` are the same.

We can't really distinguish the two plots.

In fact it's easy to see that the difference is essentially zero:

```{code-cell} julia
c_star_new = coleman_egm(c_star, mlog.grid, mlog.beta, mlog.u_prime,
                         mlog.u_prime, mlog.f, mlog.f_prime, shocks)
maximum(abs(c_star_new(g) - c_star(g)) for g in mlog.grid)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Discrepancy Test" begin
    # check that the error is the same as it was before
    @test maximum(abs(c_star_new(g) - c_star(g)) for g in mlog.grid) <
          1.3322676295501878e-13
    # test that the error is objectively very small
    @test maximum(abs(c_star_new(g) - c_star(g)) for g in mlog.grid) < 1e-5
    # canary: EGM fixed-point discrepancy should be near machine epsilon
    @test maximum(abs(c_star_new(g) - c_star(g)) for g in mlog.grid) < 1e-14
end
```

Next let's try iterating from an arbitrary initial condition and see if we
converge towards $c^*$.

Let's start from the consumption policy that eats the whole pie: $c(y) = y$

```{code-cell} julia
function check_convergence(m, shocks, c_star, g_init; n_iter = 15)
    (; grid, beta, u_prime, f, f_prime) = m
    g = g_init
    plt = plot()
    plot!(plt, grid, g.(grid),
          color = RGBA(0, 0, 0, 1), lw = 2, alpha = 0.6,
          label = L"initial condition $c(y) = y$")
    for i in 1:n_iter
        new_g = coleman_egm(g, grid, beta, u_prime, u_prime, f, f_prime,
                            shocks)
        g = new_g
        plot!(plt, grid, new_g.(grid), alpha = 0.6,
              color = RGBA(0, 0, (i / n_iter), 1),
              lw = 2, label = "")
    end

    plot!(plt, grid, c_star.(grid),
          color = :black, lw = 2, alpha = 0.8,
          label = L"true policy function $c^*$")
    plot!(plt, legend = :topleft)
end
```

```{code-cell} julia
check_convergence(mlog, shocks, c_star, identity, n_iter = 15)
```

We see that the policy has converged nicely, in only a few steps.

## Speed

Now let's compare the clock times per iteration for the standard Coleman
operator (with exogenous grid) and the EGM version.

We'll do so using the CRRA model adopted in the exercises of the {doc}`Euler equation time iteration lecture <../dynamic_programming/coleman_policy_iter>`.

Here's the model and some convenient functions

```{code-cell} julia
mcrra = growth_model(; alpha = 0.65, beta = 0.95, gamma = 1.5)
u_prime_inv(c) = c^(-1 / mcrra.gamma)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "U Prime Tests" begin
    # test that the behavior of this function is invariant
    @test u_prime_inv(3) ≈ 0.4807498567691361
end
```

Here's the result

```{code-cell} julia
function coleman(m, shocks; sim_length = 20)
    (; grid, beta, u_prime, f, f_prime) = m
    g = grid
    for i in 1:sim_length
        g = K(g, grid, beta, u_prime, f, f_prime, shocks)
    end
    return g
end
function egm(m, shocks, g = identity,
             u_prime_inv = c -> c^(-1 / m.gamma); sim_length = 20)
    (; grid, beta, u_prime, f, f_prime) = m
    for i in 1:sim_length
        g = coleman_egm(g, grid, beta, u_prime, u_prime_inv, f, f_prime,
                        shocks)
    end
    return g.(grid)
end
```

```{code-cell} julia
@benchmark coleman($mcrra, $shocks)
```

```{code-cell} julia
@benchmark egm($mcrra, $shocks)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "EGM CRRA Canary" begin
    # canary: converged CRRA policy depends on all prior computations
    g_crra = egm(mcrra, shocks)
    @test g_crra[100] ≈ 0.5974943831299212
    @test g_crra[end] ≈ 1.067786554505152
    @test all(0 .< g_crra .< mcrra.grid)
    @test maximum(abs, g_crra .- coleman(mcrra, shocks)) < 1e-3
    @test coleman(mcrra, shocks; sim_length = 5) !=
          coleman(mcrra, shocks; sim_length = 20)
    @test egm(mcrra, shocks; sim_length = 5) !=
          egm(mcrra, shocks; sim_length = 20)
    @test maximum(abs, egm(mlog, shocks) .- c_star.(mlog.grid)) < 1e-4
end
```

We see that the EGM version is much faster, because it replaces numerical root finding with direct inversion of $u'$ (trading root-finding costs for interpolation error on the endogenous grid).

