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

(ifp)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# {index}`Optimal Savings III: Occasionally Binding Constraints <single: Optimal Savings III: Occasionally Binding Constraints>`

```{contents} Contents
:depth: 2
```

## Overview

Next we study an optimal savings problem for an infinitely lived consumer---the "common ancestor" described in {cite}`Ljungqvist2012`, section 1.3.

This is an essential sub-problem for many representative macroeconomic models

* {cite}`Aiyagari1994`
* {cite}`Huggett1993`
* etc.

It is related to the decision problem in the {doc}`stochastic optimal growth model <../dynamic_programming/optgrowth>` 
and yet differs in important ways.

For example, the choice problem for the agent includes an additive income term that leads to an occasionally binding constraint.

Our presentation of the model will be relatively brief.

* For further details on economic intuition, implication and models, see {cite}`Ljungqvist2012`
* The primary source for the technical details discussed below is {cite}`ma2020income`

To solve the model we will use Euler equation based time iteration, similar to {doc}`this lecture <../dynamic_programming/coleman_policy_iter>`, combined with the endogenous grid method from {doc}`this lecture <../dynamic_programming/egm_policy_iter>`.

This method turns out to be

* Globally convergent under mild assumptions, even when utility is unbounded (both above and below).
* More efficient numerically than value function iteration.

### References

Other useful references include {cite}`Deaton1991`, {cite}`DenHaan2010`, {cite}`Kuhn2013`, {cite}`Rabault2002`,  {cite}`Reiter2009`  and {cite}`SchechtmanEscudero1977`.

## The Optimal Savings Problem

```{index} single: Optimal Savings; Problem
```

Let's write down the model and then discuss how to solve it.

### Set Up

Consider a household that chooses a state-contingent consumption plan $\{c_t\}_{t \geq 0}$ to maximize

$$
\mathbb{E} \, \sum_{t=0}^{\infty} \beta^t u(c_t)
$$

subject to

```{math}
:label: eqst

a_{t+1} = R (a_t - c_t) + Y_{t+1}
\quad 0 \leq c_t \leq a_t,
\quad a_t \geq 0
\quad t = 0, 1, \ldots
```

Here

* $\beta \in (0,1)$ is the discount factor
* $a_t$ is asset holdings at time $t$, with borrowing constraint $a_t \geq 0$
* $c_t$ is consumption
* $Y_t$ is non-capital income (wages, unemployment compensation, etc.)
* $R := 1 + r$, where $r > 0$ is the interest rate on savings

The timing here is as follows:

1. At the start of period $t$, the household observes current asset holdings $a_t$.
1. The household chooses current consumption $c_t$.
1. Savings $s_t := a_t - c_t$ earns interest at rate $r$.
1. Labor income $Y_{t+1}$ is realized and time shifts to $t+1$.

Non-capital income $Y_t$ is given by $Y_t = y(Z_t)$, where

* $\{Z_t\}$ is an exogenous state process, and
* $y$ is a function taking values in $\mathbb{R}_+$.

We take $\{Z_t\}$ to be a finite state
Markov chain taking values in $\mathsf Z$ with Markov matrix $\Pi$.

```{note}
A more standard household budget constraint is $a_{t+1} + c_t \leq R a_t + Y_t$.

This setup, which is pervasive in quantitative economics, was developed for discretization.

It means that the control variable is also the next period state $a_{t+1}$,
which makes it straightforward to restrict assets to a finite grid.
```

We further assume that

1. $\beta R < 1$
1. $u$ is smooth, strictly increasing and strictly concave with $\lim_{c \to 0} u'(c) = \infty$ and $\lim_{c \to \infty} u'(c) = 0$
1. $y(z) = \exp(z)$

The asset space is $\mathbb R_+$ and the state is the pair $(a,z) \in \mathsf S := \mathbb R_+ \times \mathsf Z$.

A **feasible consumption path** from $(a,z) \in \mathsf S$ is a consumption
sequence $\{c_t\}$ such that $\{c_t\}$ and its induced asset path $\{a_t\}$ satisfy

1. $(a_0, z_0) = (a, z)$
1. the feasibility constraints in {eq}`eqst`, and
1. adaptedness, which means that $c_t$ is a function of random
   outcomes up to date $t$ but not after.

The meaning of the third point is just that consumption at time $t$
cannot be a function of outcomes that are yet to be observed.

In fact, for this problem, consumption can be chosen optimally by taking it to
be contingent only on the current state.

Optimality is defined below.

### Value Function and Euler Equation

The **value function** $V \colon \mathsf S \to \mathbb{R}$ is defined by

```{math}
:label: eqvf

V(a, z) := \max \, \mathbb{E}
\left\{
\sum_{t=0}^{\infty} \beta^t u(c_t)
\right\}
```

where the maximization is over all feasible consumption paths from $(a,z)$.

An **optimal consumption path** from $(a,z)$ is a feasible consumption path from $(a,z)$ that maximizes {eq}`eqvf`.

To pin down such paths we can use a version of the Euler equation, which in the present setting is

```{math}
:label: ee00

u' (c_t) \geq \beta R \,  \mathbb{E}_t  u'(c_{t+1})
```

with

```{math}
:label: ee01

c_t < a_t
\; \implies \;
u' (c_t) = \beta R \,  \mathbb{E}_t  u'(c_{t+1})
```

When $c_t$ hits the upper bound $a_t$, the
strict inequality $u' (c_t) > \beta R \,  \mathbb{E}_t  u'(c_{t+1})$
can occur because $c_t$ cannot increase sufficiently to attain equality.

The case $c_t = 0$ never arises along the optimal path because $u'(0) = \infty$.

### Optimality Results

As shown in {cite}`ma2020income`,

1. For each $(a,z) \in \mathsf S$, a unique optimal consumption path from $(a,z)$ exists
1. This path is the unique feasible path from $(a,z)$ satisfying the
   Euler equations {eq}`ee00`-{eq}`ee01` and the transversality condition

```{math}
:label: eqtv

\lim_{t \to \infty} \beta^t \, \mathbb{E} \, [ u'(c_t) a_{t+1} ] = 0
```

Moreover, there exists an **optimal consumption policy**
$\sigma^* \colon \mathsf S \to \mathbb R_+$ such that the path
from $(a,z)$ generated by

$$
(a_0, z_0) = (a, z),
\quad
c_t = \sigma^*(a_t, Z_t)
\quad \text{and} \quad
a_{t+1} = R (a_t - c_t) + Y_{t+1}
$$

satisfies both the Euler equations {eq}`ee00`-{eq}`ee01` and {eq}`eqtv`, and hence is the unique optimal
path from $(a,z)$.

Thus, to solve the optimization problem, we need to compute the policy $\sigma^*$.

(ifp_computation)=
## Computation

```{index} single: Optimal Savings; Computation
```

We solve for the optimal consumption policy using time iteration and the
endogenous grid method, which were previously discussed in

* {doc}`../dynamic_programming/coleman_policy_iter`
* {doc}`../dynamic_programming/egm_policy_iter`

### Solution Method

We rewrite {eq}`ee01` to make it a statement about functions rather than
random variables:

```{math}
:label: eqeul1

(u' \circ \sigma)  (a, z)
= \beta R \, \sum_{z'} (u' \circ \sigma)
        [R (a - \sigma(a, z)) + y(z'), \, z'] \, \Pi(z, z')
```

Here

* $(u' \circ \sigma)(s) := u'(\sigma(s))$,
* primes indicate next period states (as well as derivatives), and
* $\sigma$ is the unknown function.

The equality {eq}`eqeul1` holds at all interior choices, meaning $\sigma(a, z) < a$.

We aim to find a fixed point $\sigma$ of {eq}`eqeul1`.

To do so we use the EGM.

Below we use the relationships $a_t = c_t + s_t$ and $a_{t+1} = R s_t + Y_{t+1}$.

We begin with an exogenous savings grid $s_0 < s_1 < \cdots < s_m$ with $s_0 = 0$.

We fix a current guess of the policy function $\sigma$.

For each exogenous savings level $s_i$ with $i \geq 1$ and current state $z_j$, we set

```{math}
:label: cfequ

c_{ij} := (u')^{-1}
    \left[
        \beta R \, \sum_{z'}
        u' [ \sigma(R s_i + y(z'), z') ] \, \Pi(z_j, z')
    \right]
```

The Euler equation holds here because $i \geq 1$ implies $s_i > 0$ and hence consumption is interior.

For the boundary case $s_0 = 0$ we set

$$
c_{0j} := 0  \quad \text{for all j}
$$

We then obtain a corresponding endogenous grid of current assets via

$$
a_{ij} := c_{ij} + s_i.
$$

Notice that, for each $j$, we have $a_{0j} = c_{0j} = 0$.

This anchors the interpolation at the correct value at the origin, since,
without borrowing, consumption is zero when assets are zero.

Our next guess of the policy function, which we write as $K\sigma$, is the linear interpolation of
the interpolation points

$$
\{(a_{0j}, c_{0j}), \ldots, (a_{mj}, c_{mj})\}
$$

for each $j$.

(The number of one-dimensional linear interpolations is equal to the size of $\mathsf Z$.)

## Implementation

```{index} single: Optimal Savings; Programming Implementation
```

We use the CRRA utility specification

$$
u(c) = \frac{c^{1 - \gamma}} {1 - \gamma}
$$

### Set Up

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
```

```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["Distributions", "Interpolations", "Plots"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Statistics, Random
using Distributions, Interpolations, Plots

```

Here's the code for a named-tuple constructor called `ifp_model` that stores the model primitives.

The exogenous state process $\{Z_t\}$ defaults to a two-state Markov chain
with transition matrix $\Pi$.

```{code-cell} julia
# non-capital income y(z) = exp(z)
y(z) = exp(z)

function ifp_model(; r = 0.01,
                   beta = 0.96,
                   gamma = 1.5,
                   Pi = [0.6 0.4; 0.05 0.95],
                   z_grid = [-10.0, log(2.0)],
                   savings_grid_max = 16,
                   savings_grid_size = 200)
    R = 1 + r
    s = range(0, savings_grid_max, length = savings_grid_size)

    return (; R, beta, gamma, Pi, z_grid, s)
end
```

### Solver

Here is the operator $K$ that transforms current guess $\sigma$ into next period
guess $K\sigma$.

In practice, it takes in

* a guess of optimal consumption values $c_{ij}$, stored as `c_in`
* and a corresponding set of endogenous grid points $a_{ij}$, stored as `a_in`

These are converted into a consumption policy $a \mapsto \sigma(a, z_j)$ by
linear interpolation of $(a_{ij}, c_{ij})$ over $i$ for each $j$.

Since there are no shocks to integrate out in this version of the model, we can compute {eq}`cfequ` directly by summing over the finite state space $\mathsf Z$.

```{code-cell} julia
function K(c_in, a_in, ifp)
    (; R, beta, gamma, Pi, z_grid, s) = ifp
    u_prime(c) = c^(-gamma)
    u_prime_inv(c) = c^(-1 / gamma)

    # σ(a, z_k) for each k, interpolated on the endogenous grid
    sigma = [linear_interpolation(a_in[:, k], c_in[:, k];
                                  extrapolation_bc = Flat())
             for k in eachindex(z_grid)]

    c_out = zeros(length(s), length(z_grid))  # c = 0 at the first savings level s = 0
    for i in 2:length(s)  # positive savings levels
        for j in eachindex(z_grid)
            # ∑_{z'} u'(σ(R s_i + y(z'), z')) Π[z_j, z']
            expectation = sum(u_prime(sigma[k](R * s[i] + y(z_grid[k]))) *
                              Pi[j, k] for k in eachindex(z_grid))
            c_out[i, j] = u_prime_inv(beta * R * expectation)
        end
    end
    a_out = c_out .+ s  # endogenous grid a_{ij} = c_{ij} + s_i
    return c_out, a_out
end
```

To solve the model we use a simple while loop.

```{code-cell} julia
function solve_model(ifp, c_init, a_init; tol = 1e-5, max_iter = 1_000)
    c_in, a_in = c_init, a_init
    i = 0
    error = tol + 1

    while error > tol && i < max_iter
        c_out, a_out = K(c_in, a_in, ifp)
        error = maximum(abs, c_out - c_in)
        i += 1
        c_in, a_in = c_out, a_out
    end

    return c_in, a_in
end
```

Let's road test the EGM code.

```{code-cell} julia
ifp = ifp_model()
(; R, Pi, z_grid, s) = ifp

# initial conditions -- agent consumes everything
a_init = repeat(s, 1, length(z_grid))
c_init = a_init

# solve from these initial conditions
c_vec, a_vec = solve_model(ifp, c_init, a_init);
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
    @test c_vec[50, 1] ≈ 1.2150567354966795
    @test a_vec[end, 2] ≈ 18.77385531287279
    @test c_vec[end, end] ≈ 2.7738553128727883  # canary: top of the grid, good state
end
```

Here's a plot of the optimal consumption policy for each $z$ state

```{code-cell} julia
plot(a_vec[:, 1], c_vec[:, 1], label = "bad state", xlabel = "assets",
     ylabel = "consumption")
plot!(a_vec[:, 2], c_vec[:, 2], label = "good state")
```

### Dynamics

To begin to understand the long run asset levels held by households under the
default parameters, let's look at the
45 degree diagram showing the law of motion for assets under the optimal consumption policy.

```{code-cell} julia
# E[Y' | z_k] = ∑_{z'} y(z') Π[z_k, z']
y_bar(k) = dot(y.(z_grid), Pi[k, :])

plt = plot(xlabel = "current assets", ylabel = "next period assets")
for (k, label) in enumerate(("low income", "high income"))
    # consumption policy on the savings grid
    sigma = linear_interpolation(a_vec[:, k], c_vec[:, k];
                                 extrapolation_bc = Flat())
    plot!(plt, s, R * (s .- sigma.(s)) .+ y_bar(k); label)
end
plot!(plt, s, s, linestyle = :dash, color = :black, label = "")
```

The unbroken lines show the update function for assets at each $z$, which is

$$
a \mapsto R (a - \sigma^*(a, z)) + \bar{y}(z)
$$

where

$$
\bar{y}(z) := \sum_{z'} y(z') \Pi(z, z')
$$

is the expected labor income conditional on current state $z$.

The dashed line is the 45 degree line.

The figure suggests that, on average, the dynamics will be stable --- assets do
not diverge even in the highest state.

This turns out to be true: there is a unique stationary distribution of assets.

* For details see {cite}`ma2020income`

This stationary distribution represents the long run dispersion of assets across
households when households have idiosyncratic shocks.

### A Sanity Check

One way to check our results is to

* set labor income to zero in each state and
* set the gross interest rate $R$ to unity.

In this case, our income fluctuation problem is just a CRRA cake eating problem.

Then the value function and optimal consumption policy are given by

```{code-cell} julia
c_star(x, beta, gamma) = (1 - beta^(1 / gamma)) * x
v_star(x, beta, gamma) = (1 - beta^(1 / gamma))^(-gamma) * (x^(1 - gamma) / (1 - gamma))
```

Let's see if we match up:

```{code-cell} julia
ifp_cake_eating = ifp_model(; r = 0.0, z_grid = [-Inf, -Inf])
c_cake, a_cake = solve_model(ifp_cake_eating, c_init, a_init)

plot(a_cake[:, 1], c_cake[:, 1], label = "numerical", xlabel = "assets",
     ylabel = "consumption")
plot!(a_cake[:, 1],
      c_star.(a_cake[:, 1], ifp_cake_eating.beta, ifp_cake_eating.gamma),
      linestyle = :dash, label = "analytical")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
    @test c_cake[end, 1] ≈ 0.4417674751619153
    @test maximum(abs, c_cake[:, 1] - c_star.(a_cake[:, 1], 0.96, 1.5)) < 1e-3
end
```

This looks pretty good.

## Simulation

Let's return to the default model and study the stationary distribution of assets.

Our plan is to run a large number of households forward for $T$ periods and then
histogram the cross-sectional distribution of assets.

Set `num_households = 50_000, T = 500`.

The following function runs each household forward in time and records
the final value of assets.

The function takes a solution pair `c_vec` and `a_vec`, understanding them
as representing an optimal policy associated with a given model `ifp`

```{code-cell} julia
function compute_asset_stationary(c_vec, a_vec, ifp; num_households = 50_000,
                                  T = 500)
    (; R, Pi, z_grid, s) = ifp

    # σ(a, z_k) for each k, interpolated on the endogenous grid
    sigma = [linear_interpolation(a_vec[:, k], c_vec[:, k];
                                  extrapolation_bc = Flat())
             for k in eachindex(z_grid)]
    Pi_dist = [Categorical(Pi[k, :]) for k in eachindex(z_grid)]

    # start with assets = savings_grid_max / 2 in the first exogenous state
    assets = fill(s[end] / 2, num_households)
    for m in 1:num_households
        a, z_idx = assets[m], 1
        for t in 1:T
            z_next_idx = rand(Pi_dist[z_idx])  # draw z' from Π[z, z']
            a = R * (a - sigma[z_idx](a)) + y(z_grid[z_next_idx])  # a' = R (a - c) + Y'
            z_idx = z_next_idx
        end
        assets[m] = a
    end
    return assets
end
```

Now we call the function, generate the asset distribution and histogram it:

```{code-cell} julia
Random.seed!(42)
assets = compute_asset_stationary(c_vec, a_vec, ifp)

histogram(assets, nbins = 20, alpha = 0.5, normalize = true, legend = false,
          xlabel = "assets", title = "Cross-sectional distribution of wealth")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
    @test mean(assets) ≈ 7.287789521072668
    @test maximum(assets) ≈ 8.982050821680645  # canary: top of the stationary distribution
end
```

The wealth distribution looks very different to a typical wealth distribution in
the data.

For one thing it is left-skewed rather than right-skewed.

In fact there is essentially no right-hand tail, even though real-world wealth
distributions have long right-hand tails.
