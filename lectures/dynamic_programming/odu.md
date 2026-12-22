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

(odu)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Job Search III: Search with Learning

```{contents} Contents
:depth: 2
```

## Overview

In this lecture we consider an extension of the {doc}`previously studied <../dynamic_programming/mccall_model>` job search model of McCall {cite}`McCall1970`.

In the McCall model, an unemployed worker decides when to accept a permanent position at a specified wage, given

* his or her discount rate
* the level of unemployment compensation
* the distribution from which wage offers are drawn

In the version considered below, the wage distribution is unknown and must be learned.

* The following is based on the presentation in {cite}`Ljungqvist2012`, section 6.6.

### Model features

* Infinite horizon dynamic programming with two states and one binary control.
* Bayesian updating to learn the unknown distribution.


## Model

```{index} single: Models; McCall
```

Let's first review the basic McCall model {cite}`McCall1970` and then add the variation we want to consider.

### The Basic McCall Model

```{index} single: McCall Model
```

Recall that, {doc}`in the baseline model <../dynamic_programming/mccall_model>`, an unemployed worker is presented in each period with a
permanent job offer at wage $W_t$.

At time $t$, our worker either

1. accepts the offer and works permanently at constant wage $W_t$
1. rejects the offer, receives unemployment compensation $c$ and reconsiders next period

The wage sequence $\{W_t\}$ is iid and generated from known density $h$.

The worker aims to maximize the expected discounted sum of earnings $\mathbb{E} \sum_{t=0}^{\infty} \beta^t y_t$
The function $V$ satisfies the recursion

```{math}
:label: odu_odu_pv

V(w)
= \max \left\{
\frac{w}{1 - \beta}, \, c + \beta \int V(w')h(w') dw'
\right\}
```

The optimal policy has the form $\mathbf{1}\{w \geq \bar w\}$, where
$\bar w$ is a constant called the *reservation wage*.

### Offer Distribution Unknown

Now let's extend the model by considering the variation presented in {cite}`Ljungqvist2012`, section 6.6.

The model is as above, apart from the fact that

* the density $h$ is unknown
* the worker learns about $h$ by starting with a prior and updating based on wage offers that he/she observes

The worker knows there are two possible distributions $F$ and $G$ --- with densities $f$ and $g$.

At the start of time, "nature" selects $h$ to be either $f$ or
$g$ --- the wage distribution from which the entire sequence $\{W_t\}$ will be drawn.

This choice is not observed by the worker, who puts prior probability $\pi_0$ on $f$ being chosen.

Update rule: worker's time $t$ estimate of the distribution is $\pi_t f + (1 - \pi_t) g$, where $\pi_t$ updates via

```{math}
:label: odu_pi_rec

\pi_{t+1}
= \frac{\pi_t f(w_{t+1})}{\pi_t f(w_{t+1}) + (1 - \pi_t) g(w_{t+1})}
```

This last expression follows from Bayes' rule, which tells us that

$$
\mathbb{P}\{h = f \,|\, W = w\}
= \frac{\mathbb{P}\{W = w \,|\, h = f\}\mathbb{P}\{h = f\}}
{\mathbb{P}\{W = w\}}
\quad \text{and} \quad
\mathbb{P}\{W = w\} = \sum_{\psi \in \{f, g\}} \mathbb{P}\{W = w \,|\, h = \psi\} \mathbb{P}\{h = \psi\}
$$

The fact that {eq}`odu_pi_rec` is recursive allows us to progress to a recursive solution method.

Letting

$$
h_{\pi}(w) := \pi f(w) + (1 - \pi) g(w)
\quad \text{and} \quad
q(w, \pi) := \frac{\pi f(w)}{\pi f(w) + (1 - \pi) g(w)}
$$

we can express the value function for the unemployed worker recursively as
follows

```{math}
:label: odu_mvf

V(w, \pi)
= \max \left\{
\frac{w}{1 - \beta}, \, c + \beta \int V(w', \pi') \, h_{\pi}(w') \, dw'
\right\}
\quad \text{where} \quad
\pi' = q(w', \pi)
```

Notice that the current guess $\pi$ is a state variable, since it affects the worker's perception of probabilities for future rewards.

### Parameterization

Following  section 6.6 of {cite}`Ljungqvist2012`, our baseline parameterization will be

* $f$ is $\operatorname{Beta}(1, 1)$ scaled (i.e., draws are multiplied by) some factor $w_m$
* $g$ is $\operatorname{Beta}(3, 1.2)$ scaled (i.e., draws are multiplied by) the same factor $w_m$
* $\beta = 0.95$ and $c = 0.6$

With $w_m = 2$, the densities $f$ and $g$ have the following shape

```{code-cell} julia
---
tags: [remove-cell]
---
using Test # At the head of every lecture.
```

```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["Distributions", "FastGaussQuadrature", "FixedPointAcceleration", "Interpolations", "LaTeXStrings", "NonlinearSolve", "Plots", "SciMLBase"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Statistics
using Distributions, LaTeXStrings, Plots, Interpolations, FastGaussQuadrature
using FixedPointAcceleration, NonlinearSolve
using SciMLBase: successful_retcode
using Random
```

```{code-cell} julia
w_max = 2
x = range(0, w_max, length = 200)

G = Beta(3, 1.2)
F = Beta(1, 1)
plot(x, pdf.(G, x / w_max) / w_max, label = L"g")
plot!(x, pdf.(F, x / w_max) / w_max, label = L"f")
```

```{code-cell} julia
---
tags: [remove-cell]
---
# Just eyeball these plots.
```

(looking_forward)=
### Looking Forward

What kind of optimal policy might result from {eq}`odu_mvf` and the parameterization specified above?

Intuitively, if we accept at $w_a$ and $w_a \leq w_b$, then --- all other things being given --- we should also accept at $w_b$.

This suggests a policy of accepting whenever $w$ exceeds some threshold value $\bar w$.

But $\bar w$ should depend on $\pi$ --- in fact it should be decreasing in $\pi$ because

* $f$ is a less attractive offer distribution than $g$
* larger $\pi$ means more weight on $f$ and less on $g$

Thus larger $\pi$ depresses the worker's assessment of her future prospects, and relatively low current offers become more attractive.

**Summary:**  We conjecture that the optimal policy is of the form
$\mathbb 1\{w \geq \bar w(\pi) \}$ for some decreasing function
$\bar w$.

## Take 1: Solution by VFI

Let's set about solving the model and see how our results match with our intuition.

We begin by solving via value function iteration (VFI), which is natural but ultimately turns out to be second best.

The code is as follows.

(odu_vfi_code)=
```{code-cell} julia
function SearchProblem(; beta = 0.95, c = 0.6, F_a = 1, F_b = 1,
                       G_a = 3, G_b = 1.2, w_max = 2.0,
                       w_grid_size = 40, pi_grid_size = 40)
    F = Beta(F_a, F_b)
    G = Beta(G_a, G_b)

    # scaled pdfs
    f(x) = pdf.(F, x / w_max) / w_max
    g(x) = pdf.(G, x / w_max) / w_max

    pi_min = 1e-3  # avoids instability
    pi_max = 1 - pi_min

    w_grid = range(0, w_max, length = w_grid_size)
    pi_grid = range(pi_min, pi_max, length = pi_grid_size)

    s, w = FastGaussQuadrature.gausslegendre(21)
    nodes = 0.5 * w_max .* (s .+ 1)
    weights = 0.5 * w_max .* w

    return (; beta, c, F, G, f,
            g, n_w = w_grid_size, w_max,
            w_grid, n_pi = pi_grid_size, pi_min,
            pi_max, pi_grid = pi_grid, quad_nodes = nodes,
            quad_weights = weights)
end

function q(sp, w, pi_val)
    new_pi = 1.0 / (1 + ((1 - pi_val) * sp.g(w)) / (pi_val * sp.f(w)))

    # Return new_pi when in [pi_min, pi_max] and else end points
    return clamp(new_pi, sp.pi_min, sp.pi_max)
end

function T(v, sp)
    (; f, g, beta, c, quad_nodes, quad_weights, w_grid, pi_grid) = sp
    vf = extrapolate(interpolate((w_grid, pi_grid), v, Gridded(Linear())),
                     Flat())
    new_v = similar(v)
    policy = similar(v, Bool)

    for (w_i, w) in enumerate(w_grid)
        v1 = w / (1 - beta)
        for (pi_j, _pi) in enumerate(pi_grid)
            vals = vf.(quad_nodes, q.(Ref(sp), quad_nodes, _pi))
            density = _pi * f.(quad_nodes) + (1 - _pi) * g.(quad_nodes)
            v2 = c + beta * dot(quad_weights, vals .* density)
            new_v[w_i, pi_j] = max(v1, v2)
            policy[w_i, pi_j] = v1 > v2
        end
    end
    return (; v = new_v, policy)
end

function res_wage_operator(phi, sp)
    (; f, g, beta, c, pi_grid, quad_nodes, quad_weights) = sp
    phi_f = LinearInterpolation(pi_grid, phi, extrapolation_bc = Line())
    out = similar(phi)

    for (i, _pi) in enumerate(pi_grid)
        vals = max.(quad_nodes, phi_f.(q.(Ref(sp), quad_nodes, _pi)))
        density = _pi * f.(quad_nodes) + (1 - _pi) * g.(quad_nodes)
        out[i] = (1 - beta) * c + beta * dot(quad_weights, vals .* density)
    end
    return out
end
```

The type `SearchProblem` is used to store parameters and methods needed to compute optimal actions.

The Bellman operator is implemented as the method `T(v, sp)`, returning `(; v, policy)`.

We will omit a detailed discussion of the code because there is a more efficient solution method.

These ideas are implemented in the `res_wage_operator(phi, sp)` method.

Before explaining it let's look at solutions computed from value function iteration.

Here's the value function:

```{code-cell} julia
# Set up the problem and initial guess, solve by VFI
sp = SearchProblem(; w_grid_size = 100, pi_grid_size = 100)
v_init = fill(sp.c / (1 - sp.beta), sp.n_w, sp.n_pi)
prob = NonlinearProblem((v, p) -> T(v, p).v .- v, v_init, sp)
sol = solve(prob, FixedPointAccelerationJL(; m = 5); abstol = 1e-8)
successful_retcode(sol) || error("Failed to converge")
v = sol.u
(; policy) = T(v, sp)

# Make functions for the linear interpolants of these
vf = extrapolate(interpolate((sp.w_grid, sp.pi_grid), v, Gridded(Linear())),
                 Flat())
pf = extrapolate(interpolate((sp.w_grid, sp.pi_grid), policy,
                             Gridded(Linear())), Flat())

function plot_value_function(; w_plot_grid_size = 100,
                             pi_plot_grid_size = 100)
    pi_plot_grid = range(0.001, 0.99, length = pi_plot_grid_size)
    w_plot_grid = range(0, sp.w_max, length = w_plot_grid_size)
    Z = [vf(w_plot_grid[j], pi_plot_grid[i])
         for j in 1:w_plot_grid_size, i in 1:pi_plot_grid_size]
    p = contour(pi_plot_grid, w_plot_grid, Z, levels = 15, alpha = 0.6,
                fill = true, size = (400, 400), c = :lightrainbow)
    plot!(xlabel = L"\pi", ylabel = L"w", xguidefont = font(12))
    return p
end

plot_value_function()
```

(odu_pol_vfi)=
The optimal policy:

```{code-cell} julia
function plot_policy_function(; w_plot_grid_size = 100,
                              pi_plot_grid_size = 100)
    pi_plot_grid = range(0.001, 0.99, length = pi_plot_grid_size)
    w_plot_grid = range(0, sp.w_max, length = w_plot_grid_size)
    Z = [pf(w_plot_grid[j], pi_plot_grid[i])
         for j in 1:w_plot_grid_size, i in 1:pi_plot_grid_size]
    p = contour(pi_plot_grid, w_plot_grid, Z, levels = 1, alpha = 0.6,
                fill = true,
                size = (400, 400), c = :coolwarm)
    plot!(xlabel = L"\pi", ylabel = "wage", xguidefont = font(12), cbar = false)
    annotate!(0.4, 1.0, "reject")
    annotate!(0.7, 1.8, "accept")
    return p
end

plot_policy_function()
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "VFI Value Function and Policy" begin
    # Canary: mid-grid value depends on entire VFI convergence
    @test v[50, 50] ≈ 32.13518832831757
    # Corner: highest wage, lowest pi => accept immediately, v = w_max/(1-β) = 40
    @test v[end, 1] ≈ 40.0 atol = 1e-10
    # Canary: low wage, high pi (pessimistic prior)
    @test v[1, end] ≈ 31.019488537886197
    # Policy: total accept cells on 100×100 grid
    @test sum(policy) == 1999
    # Policy spot checks
    @test policy[50, 50] == false
    @test policy[100, 100] == true
end
```

The code takes several minutes to run.

The results fit well with our intuition from section {ref}`looking forward <looking_forward>`.

* The boundary between the two regions in the figure above corresponds to the function $\bar w(\pi)$ introduced there.
* It is decreasing as expected.

## Take 2: A More Efficient Method

Our implementation of VFI can be optimized to some degree.

But instead of pursuing that, let's consider another method to solve for the optimal policy.

We will use iteration with an operator that has the same contraction rate as the Bellman operator, but

* one dimensional rather than two dimensional
* no maximization step

As a consequence, the algorithm is orders of magnitude faster than VFI.

This section illustrates the point that when it comes to programming, a bit of
mathematical analysis goes a long way.

### Another Functional Equation

To begin, note that when $w = \bar w(\pi)$, the worker is indifferent
between accepting and rejecting.

Hence the two choices on the right-hand side of {eq}`odu_mvf` have equal value:

```{math}
:label: odu_mvf2

\frac{\bar w(\pi)}{1 - \beta}
= c + \beta \int V(w', \pi') \, h_{\pi}(w') \, dw'
```

Together, {eq}`odu_mvf` and {eq}`odu_mvf2` give

```{math}
:label: odu_mvf3

V(w, \pi) =
\max
\left\{
    \frac{w}{1 - \beta} ,\, \frac{\bar w(\pi)}{1 - \beta}
\right\}
```

Combining {eq}`odu_mvf2` and {eq}`odu_mvf3`, we obtain

$$
\frac{\bar w(\pi)}{1 - \beta}
= c + \beta \int \max \left\{
    \frac{w'}{1 - \beta} ,\, \frac{\bar w(\pi')}{1 - \beta}
\right\}
\, h_{\pi}(w') \, dw'
$$

Multiplying by $1 - \beta$, substituting in $\pi' = q(w', \pi)$ and using $\circ$ for composition of functions yields

```{math}
:label: odu_mvf4

\bar w(\pi)
= (1 - \beta) c +
\beta \int \max \left\{ w', \bar w \circ q(w', \pi) \right\} \, h_{\pi}(w') \, dw'
```

Equation {eq}`odu_mvf4` can be understood as a functional equation, where $\bar w$ is the unknown function.

* Let's call it the *reservation wage functional equation* (RWFE).
* The solution $\bar w$ to the RWFE is the object that we wish to compute.

### Solving the RWFE

To solve the RWFE, we will first show that its solution is the
fixed point of a [contraction mapping](https://en.wikipedia.org/wiki/Contraction_mapping).

To this end, let

* $b[0,1]$ be the bounded real-valued functions on $[0,1]$
* $\| \psi \| := \sup_{x \in [0,1]} | \psi(x) |$

Consider the operator $Q$ mapping $\psi \in b[0,1]$ into $Q\psi \in b[0,1]$ via

```{math}
:label: odu_dq

(Q \psi)(\pi)
= (1 - \beta) c +
\beta \int \max \left\{ w', \psi \circ q(w', \pi) \right\} \, h_{\pi}(w') \, dw'
```

Comparing {eq}`odu_mvf4` and {eq}`odu_dq`, we see that the set of fixed points of $Q$ exactly coincides with the set of solutions to the RWFE.

* If $Q \bar w = \bar w$ then $\bar w$ solves {eq}`odu_mvf4` and vice versa.

Moreover, for any $\psi, \phi \in b[0,1]$, basic algebra and the
triangle inequality for integrals tells us that

```{math}
:label: odu_nt

|(Q \psi)(\pi) - (Q \phi)(\pi)|
\leq \beta \int
\left|
\max \left\{w', \psi \circ q(w', \pi) \right\} -
\max \left\{w', \phi \circ q(w', \pi) \right\}
\right|
\, h_{\pi}(w') \, dw'
```

Working case by case, it is easy to check that for real numbers $a, b, c$ we always have

```{math}
:label: odu_nt2

| \max\{a, b\} - \max\{a, c\}| \leq | b - c|
```

Combining {eq}`odu_nt` and {eq}`odu_nt2` yields

```{math}
:label: odu_nt3

|(Q \psi)(\pi) - (Q \phi)(\pi)|
\leq \beta \int
\left| \psi \circ q(w', \pi) -  \phi \circ q(w', \pi) \right|
\, h_{\pi}(w') \, dw'
\leq \beta \| \psi - \phi \|
```

Taking the supremum over $\pi$ now gives us

```{math}
:label: odu_rwc

\|Q \psi - Q \phi\|
\leq \beta \| \psi - \phi \|
```

In other words, $Q$ is a contraction of modulus $\beta$ on the
complete metric space $(b[0,1], \| \cdot \|)$.

Hence

* A unique solution $\bar w$ to the RWFE exists in $b[0,1]$.
* $Q^k \psi \to \bar w$ uniformly as $k \to \infty$, for any $\psi \in b[0,1]$.

#### Implementation

These ideas are implemented in the `.res_wage_operator()` method from `odu.jl` as shown above.

The method corresponds to action of the operator $Q$.

The following exercise asks you to exploit these facts to compute an approximation to $\bar w$.

## Exercises

(odu_ex1)=
### Exercise 1

Use the default parameters and the `.res_wage_operator()` method to compute an optimal policy.

Your result should coincide closely with the figure for the optimal policy {ref}`shown above <odu_pol_vfi>`.

Try experimenting with different parameters, and confirm that the change in
the optimal policy coincides with your intuition.

## Solutions

### Exercise 1

This code solves the "Offer Distribution Unknown" model by iterating on
a guess of the reservation wage function. You should find that the run
time is much shorter than that of the value function approach in
`examples/odu_vfi_plots.jl`.

```{code-cell} julia
sp = SearchProblem(pi_grid_size = 50)

phi_init = ones(sp.n_pi)
prob = NonlinearProblem((x, p) -> res_wage_operator(x, p) .- x, phi_init, sp)
sol = solve(prob, Broyden(; alpha = -1.0); abstol = 1e-10)
successful_retcode(sol) || error("Failed to converge")
w_bar = sol.u

plot(sp.pi_grid, w_bar, linewidth = 2, color = :black,
     fillrange = 0, fillalpha = 0.15, fillcolor = :blue)
plot!(sp.pi_grid, 2 * ones(length(w_bar)), linewidth = 0, fillrange = w_bar,
      fillalpha = 0.12, fillcolor = :green, legend = :none)
plot!(ylims = (0, 2),
      annotations = [(0.42, 1.2, "reject"),
          (0.7, 1.8, "accept")])
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Reservation Wage (RWFE)" begin
    # Canary: endpoints and midpoint of w_bar on 50-point pi grid
    @test w_bar[1] ≈ 1.6621015443934533
    @test w_bar[25] ≈ 1.6072467334823612
    @test w_bar[end] ≈ 1.5503726080138507
    # w_bar should be decreasing in pi (higher pi = more weight on worse dist)
    @test all(diff(w_bar) .< 0)

    # Non-uniform F regression: quadrature weights and swap symmetry
    let
        sp_fg = SearchProblem(; F_a = 2, F_b = 4, G_a = 3, G_b = 1.2,
                              w_grid_size = 20, pi_grid_size = 25)
        sp_gf = SearchProblem(; F_a = 3, F_b = 1.2, G_a = 2, G_b = 4,
                              w_grid_size = 20, pi_grid_size = 25)
        mass_f = dot(sp_fg.quad_weights, sp_fg.f.(sp_fg.quad_nodes))
        @test sum(sp_fg.quad_weights) ≈ sp_fg.w_max
        @test mass_f ≈ 1.0 atol = 1e-3

        prob_fg = NonlinearProblem((x, p) -> res_wage_operator(x, p) .- x,
                                   ones(sp_fg.n_pi), sp_fg)
        prob_gf = NonlinearProblem((x, p) -> res_wage_operator(x, p) .- x,
                                   ones(sp_gf.n_pi), sp_gf)
        res_fg = solve(prob_fg, Broyden(; alpha = -1.0); abstol = 1e-10)
        res_gf = solve(prob_gf, Broyden(; alpha = -1.0); abstol = 1e-10)
        @test successful_retcode(res_fg)
        @test successful_retcode(res_gf)
        w_bar_fg = res_fg.u
        w_bar_gf = res_gf.u
        @test w_bar_fg ≈ reverse(w_bar_gf)

        v0 = [w / (1 - sp_fg.beta) + _pi
              for w in sp_fg.w_grid, _pi in sp_fg.pi_grid]
        v1_fg = T(v0, sp_fg).v
        v1_gf = T(reverse(v0, dims = 2), sp_gf).v
        @test v1_fg ≈ reverse(v1_gf, dims = 2)
    end
end
```

The next piece of code is not one of the exercises from QuantEcon -- it's
just a fun simulation to see what the effect of a change in the
underlying distribution on the unemployment rate is.

At a point in the simulation, the distribution becomes significantly
worse. It takes a while for agents to learn this, and in the meantime
they are too optimistic, and turn down too many jobs. As a result, the
unemployment rate spikes.

The code takes a few minutes to run.

```{code-cell} julia
# Determinism and random objects.
using Random
Random.seed!(42)

# Set up model and compute the function w_bar
sp = SearchProblem(pi_grid_size = 50, F_a = 1, F_b = 1)
phi_init = ones(sp.n_pi)
prob = NonlinearProblem((x, p) -> res_wage_operator(x, p) .- x, phi_init, sp)
sol = solve(prob, Broyden(; alpha = -1.0); abstol = 1e-10)
successful_retcode(sol) || error("Failed to converge")
w_bar_vals = sol.u
w_bar = extrapolate(interpolate((sp.pi_grid,), w_bar_vals,
                                Gridded(Linear())), Flat())

# Holds the employment state and beliefs of an individual agent.
mutable struct Agent{TF <: AbstractFloat, TI <: Integer}
    _pi::TF
    employed::TI
end

Agent(_pi = 1e-3) = Agent(_pi, 1)

function update!(ag, H)
    if ag.employed == 0
        w = rand(H) * sp.w_max   # account for scale in julia
        if w >= w_bar(ag._pi)
            ag.employed = 1
        else
            ag._pi = 1.0 ./
                     (1 .+ ((1 - ag._pi) .* sp.g(w)) ./ (ag._pi * sp.f(w)))
        end
    end
    nothing
end

num_agents = 5000
separation_rate = 0.025  # Fraction of jobs that end in each period
separation_num = round(Int, num_agents * separation_rate)
agent_indices = collect(1:num_agents)
agents = [Agent() for i in 1:num_agents]
sim_length = 600
H = sp.G                 # Start with distribution G
change_date = 200        # Change to F after this many periods
unempl_rate = zeros(sim_length)

for i in 1:sim_length
    if i % 20 == 0
        println("date = $i")
    end

    if i == change_date
        H = sp.F
    end

    # Randomly select separation_num agents and set employment status to 0
    shuffle!(agent_indices)
    separation_list = agent_indices[1:separation_num]

    for agent in agents[separation_list]
        agent.employed = 0
    end

    # update agents
    for agent in agents
        update!(agent, H)
    end
    employed = Int[agent.employed for agent in agents]
    unempl_rate[i] = 1.0 - mean(employed)
end

plot(unempl_rate, linewidth = 2, label = "unemployment rate")
vline!([change_date], color = :red, label = "")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Unemployment Simulation" begin
    # Pre-change mean unemployment (periods 1–200, distribution G)
    @test mean(unempl_rate[1:200]) ≈ 0.045484 atol = 1e-6
    # Post-change mean unemployment (periods 201–600, distribution F is worse)
    @test mean(unempl_rate[201:600]) ≈ 0.086135 atol = 1e-6
    # Spot checks at specific periods
    @test unempl_rate[100] ≈ 0.0498
    @test unempl_rate[300] ≈ 0.0938
    # Post-change unemployment should be higher on average
    @test mean(unempl_rate[201:600]) > mean(unempl_rate[1:200])
end
```
