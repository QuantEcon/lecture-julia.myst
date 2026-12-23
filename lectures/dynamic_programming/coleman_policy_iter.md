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

(coleman_policy_iter)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# {index}`Optimal Growth II: Time Iteration <single: Optimal Growth II: Time Iteration>`

```{contents} Contents
:depth: 2
```

## Overview

In this lecture we'll continue our {doc}`earlier study <../dynamic_programming/optgrowth>` of the stochastic optimal growth model.

In that lecture we solved the associated discounted dynamic programming problem using value function iteration.

The beauty of this technique is its broad applicability.

With numerical problems, however, we can often attain higher efficiency in specific applications by deriving methods that are carefully tailored to the application at hand.

The stochastic optimal growth model has plenty of structure to exploit for this purpose, especially when we adopt some concavity and smoothness assumptions over primitives.

We'll use this structure to obtain an **Euler-equation-based** method that's more efficient than value function iteration for this and some other closely related applications.

In a {doc}`subsequent lecture <../dynamic_programming/egm_policy_iter>` we'll see that the numerical implementation part of the Euler equation method can be further adjusted to obtain even more efficiency.

## The Euler Equation

Let's take the model set out in {doc}`the stochastic growth model lecture <../dynamic_programming/optgrowth>` and add the assumptions that

1. $u$ and $f$ are strictly increasing, strictly concave, and continuously differentiable on $(0, \infty)$
1. $f(0) = 0$
1. $\lim_{c \to 0} u'(c) = \infty$ and $\lim_{c \to \infty} u'(c) = 0$
1. $\lim_{k \to 0} f'(k) = \infty$ and $\lim_{k \to \infty} f'(k) = 0$

The last two conditions are usually called **Inada conditions**.

Recall the Bellman equation

```{math}
:label: cpi_fpb30

v^*(y) = \max_{0 \leq c \leq y}
    \left\{
        u(c) + \beta \int v^*(f(y - c) z) \phi(dz)
    \right\}
\quad \text{for all} \quad
y \in \mathbb R_+
```

Let the optimal consumption policy be denoted by $c^*$.

We know that $c^*$ is a $v^*$ greedy policy, so that $c^*(y)$ is the maximizer in {eq}`cpi_fpb30`.

The conditions above imply that

* $c^*$ is the unique optimal policy for the stochastic optimal growth model
* the optimal policy is continuous, strictly increasing and also **interior**, in the sense that $0 < c^*(y) < y$ for all strictly positive $y$, and
* the value function is strictly concave and continuously differentiable, with

```{math}
:label: cpi_env

(v^*)'(y) = u' (c^*(y) ) := (u' \circ c^*)(y)
```

The last result is called the **envelope condition** due to its relationship with the [envelope theorem](https://en.wikipedia.org/wiki/Envelope_theorem).

To see why {eq}`cpi_env` might be valid, write the Bellman equation in the equivalent
form

$$
v^*(y) = \max_{0 \leq k \leq y}
    \left\{
        u(y-k) + \beta \int v^*(f(k) z) \phi(dz)
    \right\},
$$

differentiate naively with respect to $y$,  and then  evaluate at the optimum.

Section 12.1 of [EDTC](http://johnstachurski.net/edtc.html) contains full proofs of these results, and closely related discussions can be found in many other texts.

Differentiability of the value function and interiority of the optimal policy
imply that optimal consumption satisfies the first order condition associated
with {eq}`cpi_fpb30`, which is

```{math}
:label: cpi_foc

u'(c^*(y)) = \beta \int (v^*)'(f(y - c^*(y)) z) f'(y - c^*(y)) z \phi(dz)
```

Combining {eq}`cpi_env` and the first-order condition {eq}`cpi_foc` gives the famous **Euler equation**

```{math}
:label: cpi_euler

(u'\circ c^*)(y)
= \beta \int (u'\circ c^*)(f(y - c^*(y)) z) f'(y - c^*(y)) z \phi(dz)
```

We can think of the Euler equation as a functional equation

```{math}
:label: cpi_euler_func

(u'\circ \sigma)(y)
= \beta \int (u'\circ \sigma)(f(y - \sigma(y)) z) f'(y - \sigma(y)) z \phi(dz)
```

over interior consumption policies $\sigma$, one solution of which is the optimal policy $c^*$.

Our aim is to solve the functional equation {eq}`cpi_euler_func` and hence obtain $c^*$.

### The Coleman Operator

Recall the Bellman operator

```{math}
:label: fcbell20_coleman

Tw(y) := \max_{0 \leq c \leq y}
\left\{
    u(c) + \beta \int w(f(y - c) z) \phi(dz)
\right\}
```

Just as we introduced the Bellman operator to solve the Bellman equation, we
will now introduce an operator over policies to help us solve the Euler
equation.

This operator $K$ will act on the set of all $\sigma \in \Sigma$
that are continuous, strictly increasing and interior (i.e., $0 < \sigma(y) < y$ for all strictly positive $y$).

Henceforth we denote this set of policies by $\mathscr P$.

1. The operator $K$ takes as its argument a $\sigma \in \mathscr P$ and
1. returns a new function $K\sigma$,  where $K\sigma(y)$ is the $c \in (0, y)$ that solves

```{math}
:label: cpi_coledef

u'(c)
= \beta \int (u' \circ \sigma) (f(y - c) z ) f'(y - c) z \phi(dz)
```

We call this operator the **Coleman operator** to acknowledge the work of {cite}`Coleman1990`  (although many people have studied this and other closely related iterative techniques).

In essence, $K\sigma$ is the consumption policy that the Euler equation tells
you to choose today when your future consumption policy is $\sigma$.

The  important thing to note about $K$ is that, by
construction, its fixed points coincide with solutions to the functional
equation {eq}`cpi_euler_func`.

In particular, the optimal policy $c^*$ is a fixed point.

Indeed, for fixed $y$, the value $Kc^*(y)$ is the $c$ that
solves

$$
u'(c)
= \beta \int (u' \circ c^*) (f(y - c) z ) f'(y - c) z \phi(dz)
$$

In view of the Euler equation, this is exactly $c^*(y)$.

### Is the Coleman Operator Well Defined?

In particular, is there always a unique $c \in (0, y)$ that solves
{eq}`cpi_coledef`?

The answer is yes, under our assumptions.

For any $\sigma \in \mathscr P$, the right side of {eq}`cpi_coledef`

* is continuous and strictly increasing in $c$ on $(0, y)$
* diverges to $+\infty$ as $c \uparrow y$

The left side of {eq}`cpi_coledef`

* is continuous and strictly decreasing in $c$ on $(0, y)$
* diverges to $+\infty$ as $c \downarrow 0$

Sketching these curves and using the information above will convince you that they cross exactly once as $c$ ranges over $(0, y)$.

With a bit more analysis, one can show in addition that $K \sigma \in \mathscr P$
whenever $\sigma \in \mathscr P$.

## Comparison with Value Function Iteration

How does Euler equation time iteration compare with value function iteration?

Both can be used to compute the optimal policy, but is one faster or more
accurate?

There are two parts to this story.

First, on a theoretical level, the two methods are essentially isomorphic.

In particular, their corresponding policy iterates coincide under a change of variables (though the value and policy operators need not share the same sup-norm contraction rate).

We'll prove this in just a moment.

The other side to the story is the speed of the numerical implementation.

It turns out that, once we actually implement these two routines, time iteration is more accurate than value function iteration (and, once combined with the endogenous grid method in the {doc}`next lecture <../dynamic_programming/egm_policy_iter>`, much faster as well).

More on this below.

### Equivalent Dynamics

Let's talk about the theory first.

To explain the connection between the two algorithms, it helps to understand
the notion of equivalent dynamics.

(This concept is very helpful in many other contexts as well).

Suppose that we have a function $g \colon X \to X$ where $X$ is a given set.

The pair $(X, g)$ is sometimes called a **dynamical system** and we
associate it with trajectories of the form

$$
x_{t+1} = g(x_t), \qquad x_0 \text{ given}
$$

Equivalently, $x_t = g^t(x_0)$, where $g^t$ is the $t$-th
composition of $g$ with itself.

Here's the picture

```{figure} /_static/figures/col_pol_composition.png
:width: 40%
```

Now let $h \colon Y \to Y$ be another function where $Y$ is another set.

Suppose further that

* there exists a bijection $\tau$ from $X$ to $Y$
* the two functions **commute** under $\tau$, which is to say that
  $\tau(g(x)) = h (\tau(x))$ for all $x \in X$

The last statement can be written more simply as

$$
\tau \circ g = h \circ \tau
$$

or, by applying $\tau^{-1}$ to both sides

```{math}
:label: cpi_ghcom

g = \tau^{-1} \circ h \circ \tau
```

Here's a commutative diagram that illustrates {eq}`cpi_ghcom`.

```{figure} /_static/figures/col_pol_bij1.png
:width: 50%
```

Here's a similar figure that traces out the action of the maps on a point
$x \in X$.

```{figure} /_static/figures/col_pol_bij2.png
:width: 50%
```

Now, it's easy to check from {eq}`cpi_ghcom` that $g^2 = \tau^{-1} \circ h^2 \circ \tau$ holds.

In fact, if you like proofs by induction, you won't have trouble showing that

$$
g^n = \tau^{-1} \circ h^n \circ \tau
$$

is valid for all $n$.

What does this tell us?

It tells us that the following are equivalent

* iterate $n$ times with $g$, starting at $x$
* shift $x$ to $Y$ using $\tau$,  iterate $n$ times with $h$ starting at $\tau(x)$, and shift the result $h^n(\tau(x))$ back to $X$ using $\tau^{-1}$

We end up with exactly the same object.

### Back to Economics

Have you guessed where this is leading?

What we're going to show now is that the operators $T$ and $K$
commute under a certain bijection.

The implication is that exact iterates of $T$ and $K$ correspond step-for-step in policy space.

To make life a little easier, we'll assume in the following analysis (although not
always in our applications) that $u(0) = 0$.

#### A Bijection

Let $\mathscr V$ be all continuous functions $v$ mapping $\mathbb R_+$ to itself that are strictly concave and continuously differentiable on $(0, \infty)$, and satisfy $v(0) = 0$ and $v'(y) > u'(y)$ for all positive $y$.

For $v \in \mathscr V$ let

$$
M v := h \circ v' \qquad \text{where } h := (u')^{-1}
$$

Although we omit details, for any $v \in \mathscr V$, the policy $\sigma := M(Tv)$ is actually the unique $v$-greedy policy (and at the fixed point $v^*$, $M v^* = c^*$).

* See proposition 12.1.18 of [EDTC](http://johnstachurski.net/edtc.html)

Setting $(Mv)(0) := 0$, it turns out that $M$ is a bijection from $\mathscr V$ onto the set of policies $\sigma \in \mathscr P$ satisfying $\int_0^y u'(\sigma(x)) \, dx < \infty$ for all $y > 0$.

A (solved) exercise below asks you to confirm this.

#### Commutative Operators

It is an additional solved exercise (see below) to show that $T$ and $K$ commute under $M$, in the sense that

```{math}
:label: cpi_ed_tk

M \circ T = K \circ M
```

In view of the preceding discussion, this implies that

$$
T^n = M^{-1} \circ K^n \circ M
$$

Hence, iterating $T$ from $v_0$ and mapping to policy space via $M$ produces the exact same sequence of policies $M(T^n v_0) = K^n(M v_0)$ as iterating $K$ from $M v_0$ (even though $\|T^n v_0 - v^*\|_\infty$ and $\|K^n(M v_0) - c^*\|_\infty$ can contract at different rates, e.g., $\beta$ versus $\alpha\beta$ in the log-linear benchmark below).

## Implementation

We've just shown that in exact arithmetic $T$ and $K$ generate identical policy iterates under $M$.

However, it turns out that, once numerical approximation is taken into account, significant differences arise.

In particular, the image of policy functions under $K$ can be approximated with much greater accuracy than the image of value functions under $T$.

Our intuition for this result is that

* the Coleman operator exploits more information because it uses first order and envelope conditions
* policy functions generally have less curvature than value functions, and hence admit more accurate approximations based on grid point information

### The Operator

Here's some code that implements the Coleman operator.


```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["BenchmarkTools", "Interpolations", "LaTeXStrings", "NonlinearSolve", "Optimization", "OptimizationNLopt", "Plots", "SciMLBase"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using Statistics
using BenchmarkTools, Interpolations, LaTeXStrings, Plots, NonlinearSolve
using SciMLBase: successful_retcode
using Optimization, OptimizationNLopt, Random
```

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
```

```{code-cell} julia
using BenchmarkTools, Interpolations, Plots, NonlinearSolve
```

```{code-cell} julia
function euler_residual(c, p)
    (; y, beta, u_prime, f, f_prime, shocks, g_func) = p
    vals = u_prime.(g_func.(f(y - c) * shocks)) .* f_prime(y - c) .* shocks
    return u_prime(c) - beta * mean(vals)
end

function K(g, grid, beta, u_prime, f, f_prime, shocks;
           opt_lb = 1e-10, alg = ModAB(), abstol = 1e-12, maxiters = 1000)
    g_func = LinearInterpolation(grid, g, extrapolation_bc = Line())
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

It has some similarities to the code for the Bellman operator in our {doc}`optimal growth lecture <../dynamic_programming/optgrowth>`.

For example, it evaluates integrals by Monte Carlo and approximates functions using linear interpolation.

Here's that Bellman operator code again, which needs to be executed because we'll use it in some tests below

```{code-cell} julia
using Optimization, OptimizationNLopt

function bellman_objective(c, p)
    (; y, beta, u, f, shocks, w_func) = p
    return u(c[1]) + beta * mean(w_func.(f(y - c[1]) .* shocks))
end

function T(w, grid, beta, u, f, shocks; opt_lb = 1e-10, xtol_rel = 1e-8)
    # apply linear interpolation to w
    w_func = LinearInterpolation(grid, w, extrapolation_bc = Line())
    Tw = similar(w)
    sigma = similar(w)

    # OptimizationNLopt ignores xtol_rel as a solve kwarg; set it on Opt
    opt = Opt(:LN_BOBYQA, 1)
    opt.xtol_rel = xtol_rel

    # set Tw[i] = max_c { u(c) + beta E w(f(y - c) z)}
    for (i, y) in enumerate(grid)
        p = (; y, beta, u, f, shocks, w_func)
        prob = OptimizationProblem(bellman_objective, [0.5 * y], p;
                                   lb = [opt_lb], ub = [y - opt_lb],
                                   sense = MaxSense)
        sol = solve(prob, opt)
        successful_retcode(sol) || error("Failed to converge")
        sigma[i] = sol.u[1]
        Tw[i] = sol.objective
    end
    return (; w = Tw, sigma)
end
```

### Testing on the Log / Cobb--Douglas case

As we {doc}`did for value function iteration <../dynamic_programming/optgrowth>`, let's start by
testing our method in the presence of a model that does have an analytical
solution.

Here's an object containing parameters for the log-linear growth model

```{code-cell} julia
isoelastic(c, gamma) = isone(gamma) ? log(c) : (c^(1 - gamma) - 1) / (1 - gamma)
function Model(; alpha = 0.65,            # Productivity parameter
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
m = Model();
```

We also need some shock draws for Monte Carlo integration

```{code-cell} julia
using Random
Random.seed!(42) # for reproducible results.

shock_size = 250 # number of shock draws in Monte Carlo integral
shocks = exp.(m.mu .+ m.s * randn(shock_size)); # generate shocks
```

As a preliminary test, let's see if $K c^* = c^*$, as implied by the
theory

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Shock Tests" begin
    @test shocks[4] ≈ 0.9693541634296934
    @test length(shocks) == 250 == shock_size
end
```

```{code-cell} julia
function verify_true_policy(m, shocks, c_star)
    # compute (Kc_star)
    (; grid, beta, u_prime, f, f_prime) = m
    c_star_new = K(c_star, grid, beta, u_prime, f, f_prime, shocks)

    # plot c_star and Kc_star
    plot(grid, c_star, label = L"optimal policy $c^*$")
    plot!(grid, c_star_new, label = L"Kc^*")
    plot!(legend = :topleft)
end
```

```{code-cell} julia
c_star = (1 - m.alpha * m.beta) * m.grid # true policy (c_star)
verify_true_policy(m, shocks, c_star)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Verify True Policy Tests" begin
    m_test = Model(grid_size = 50, grid_max = 2.0)
    @test length(m_test.grid) == 50
    @test last(m_test.grid) == 2.0
    c_star_new = K(c_star, m.grid, m.beta, m.u_prime, m.f, m.f_prime, shocks)
    @test maximum(abs, c_star_new .- c_star) < 1e-13
    @test c_star[4] ≈ 0.023065703366834174
    @test c_star[200] ≈ 1.5300000000000002
    @test length(c_star) == 200
    # The plot should look like a 45-degree line.
end
```

We can't really distinguish the two plots, so we are looking good, at least
for this test.

Next let's try iterating from an arbitrary initial condition and see if we
converge towards $c^*$.

The initial condition we'll use is the one that eats the whole pie: $c(y) = y$

```{code-cell} julia
function check_convergence(m, shocks, c_star, g_init; n_iter = 15)
    (; grid, beta, u_prime, f, f_prime) = m
    g = g_init
    plot(grid, g, lw = 2, alpha = 0.6,
         label = L"initial condition $c(y) = y$")
    for i in 1:n_iter
        new_g = K(g, grid, beta, u_prime, f, f_prime, shocks)
        g = new_g
        plot!(grid, g, lw = 2, alpha = 0.6, label = "")
    end
    plot!(grid, c_star, color = :black, lw = 2, alpha = 0.8,
          label = L"true policy function $c^*$")
    plot!(legend = :topleft)
end
```

```{code-cell} julia
check_convergence(m, shocks, c_star, m.grid, n_iter = 15)
```

We see that the policy has converged nicely, in only a few steps.

Now let's compare the accuracy of iteration using the Coleman and Bellman operators.

We'll generate

1. $K^n g_0$ starting from $g_0(y) = y$
1. the $T^{n-1} w_0$-greedy policy $M(T^n w_0)$ starting from $w_0(y) = \ln y$

In each case we'll compare the resulting policy to $c^*$.

Although $g_0(y) = y$ is not interior and $M^{-1}$ does not apply at $0$, we still have $g_0 = (u')^{-1} \circ w_0'$ on $(0, \infty)$; by the first-order and envelope conditions, equivalent dynamics implies that in exact arithmetic both methods yield the same policy function for every $n \ge 1$.

But in fact we expect the first method to be more accurate for reasons
discussed above

```{code-cell} julia
function iterate_updating(func, arg_init; sim_length = 20)
    arg = arg_init
    for i in 1:sim_length
        new_arg = func(arg)
        arg = new_arg
    end
    return arg
end

function compare_error(m, shocks, g_init = m.grid, w_init = m.u.(m.grid);
                       sim_length = 20)
    @assert isone(m.gamma)
    @assert sim_length >= 1
    (; alpha, beta, grid, u, u_prime, f, f_prime) = m
    c_star = (1 - alpha * beta) * grid

    bellman_single_arg(w) = T(w, grid, beta, u, f, shocks).w
    coleman_single_arg(g) = K(g, grid, beta, u_prime, f, f_prime, shocks)

    g = iterate_updating(coleman_single_arg, g_init; sim_length)
    w = iterate_updating(bellman_single_arg, w_init;
                         sim_length = sim_length - 1)
    vf_g = T(w, grid, beta, u, f, shocks).sigma

    pf_error = c_star - g
    vf_error = c_star - vf_g

    plot(grid, zero(grid), color = :black, lw = 1, label = "")
    plot!(grid, pf_error, lw = 2, alpha = 0.6, label = "policy iteration error")
    plot!(grid, vf_error, lw = 2, alpha = 0.6, label = "value iteration error")
    return plot!(legend = :bottomleft)
end
```

```{code-cell} julia
compare_error(m, shocks, m.grid, m.u.(m.grid), sim_length = 20)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Coleman Convergence Canary" begin
    (; grid, beta, u_prime, f, f_prime) = m
    coleman_single_arg(g) = K(g, grid, beta, u_prime, f, f_prime, shocks)
    g_converged = iterate_updating(coleman_single_arg, m.grid, sim_length = 20)
    # canary: 20-step log-linear policy depends on all prior K iterations
    @test g_converged[100] ≈ 0.7611865109825631
    @test g_converged[200] ≈ 1.5300613882221752
end
```

As you can see, time iteration is much more accurate for a given
number of iterations.

## Exercises

### Exercise 1

Show that {eq}`cpi_ed_tk` is valid.  In particular,

* Let $v \in \mathscr V$ (so $v$ is strictly concave and continuously differentiable on $(0, \infty)$ with $v'(y) > u'(y)$), and assume $Tv \in \mathscr V$
* Fix $y \in (0, \infty)$ and show that $MTv(y) = KMv(y)$

### Exercise 2

Show that $M$ (extended by $(Mv)(0) := 0$) is a bijection from $\mathscr V$ onto the set of policies $\sigma \in \mathscr P$ satisfying $\int_0^y u'(\sigma(x)) \, dx < \infty$ for all $y > 0$.

### Exercise 3

Consider the same model as above but with the CRRA utility function

$$
u(c) = \frac{c^{1 - \gamma} - 1}{1 - \gamma}
$$

Iterate 20 times with Bellman iteration and Euler equation time iteration

* start time iteration from $c(y) = y$
* start value function iteration from $v(y) = u(y)$
* set $\gamma = 1.5$

Compare the resulting policies and check that they are close.

### Exercise 4

Do the same exercise, but now, rather than plotting results, benchmark both approaches with 20
iterations.

## Solutions

### Solution to Exercise 1

Let $T, K, M, v$ and $y$ be as stated in the exercise.

Using the envelope theorem, one can show that $(Tv)'(y) = u'(c(y))$
where $c(y)$ solves

```{math}
:label: cpi_foo

u'(c(y))
= \beta \int v' (f(y - c(y)) z ) f'(y - c(y)) z \phi(dz)
```

Hence $MTv(y) = (u')^{-1} (u'(c(y))) = c(y)$.

On the other hand, $KMv(y)$ is the $c(y)$ that solves

$$
\begin{aligned}
    u'(c(y))
    & = \beta \int (u' \circ (Mv)) (f(y - c(y)) z ) f'(y - c(y)) z \phi(dz)
    \\
    & = \beta \int (u' \circ ((u')^{-1} \circ v'))
        (f(y - c(y)) z ) f'(y - c(y)) z \phi(dz)
    \\
    & = \beta \int v'(f(y - c(y)) z ) f'(y - c(y)) z \phi(dz)
\end{aligned}
$$

We see that $c(y)$ is the same in each case.

### Solution to Exercise 2

We need to show that $M$ (extended by $(Mv)(0) := 0$) is a bijection from $\mathscr V$ onto the set of policies $\sigma \in \mathscr P$ satisfying $\int_0^y u'(\sigma(x)) \, dx < \infty$ for all $y > 0$.

To see this, first observe that, in view of our assumptions above, $u'$ is a strictly decreasing continuous bijection from $(0,\infty)$ to itself.

It [follows](https://math.stackexchange.com/questions/672174/continuity-of-an-inverse-function) that $h$ has the same properties.

Moreover, for fixed $v \in \mathscr V$, the derivative $v'$ is
a continuous, strictly decreasing function.

Hence, for fixed $v \in \mathscr V$, the map $M v = h \circ v'$
is strictly increasing and continuous, taking values in $(0, \infty)$.

Moreover, interiority holds because $v'$ strictly dominates $u'$, implying that

$$
(M v)(y) = h(v'(y)) < h(u'(y)) = y
$$

In particular, setting $(Mv)(0) := 0$ (as required by $0 < (Mv)(y) < y$ as $y \downarrow 0$), $\sigma := Mv$ belongs to $\mathscr P$ and satisfies $\int_0^y u'(\sigma(x)) \, dx = \int_0^y v'(x) \, dx = v(y) < \infty$.

To see that each $\sigma \in \mathscr P$ satisfying $\int_0^y u'(\sigma(x)) \, dx < \infty$ has a preimage $v \in \mathscr V$ with $Mv = \sigma$, fix any such $\sigma$.

Let $v(y) := \int_0^y u'(\sigma(x)) \, dx$ for $y > 0$ with $v(0) = 0$.

With a small amount of effort you will be able to show that $v \in \mathscr V$ and $Mv = \sigma$.

It's also true that $M$ is one-to-one on $\mathscr V$.

To see this, suppose that  $v$ and $w$ are elements of $\mathscr V$
satisfying $Mv = Mw$.

Then $v(0) = w(0) = 0$ and $v' = w'$ on $(0, \infty)$.

The fundamental theorem of calculus then implies that $v = w$ on $\mathbb R_+$.

### Solution to Exercise 3

Here's the code, which will execute if you've run all the code above

```{code-cell} julia
# Model instance with risk aversion = 1.5
# others are the same as the previous instance
m_ex = Model(gamma = 1.5);
```

```{code-cell} julia
function exercise3(m, shocks, g_init = m.grid, w_init = m.u.(m.grid);
                   sim_length = 20)
    @assert sim_length >= 1
    (; grid, beta, u, u_prime, f, f_prime) = m
    bellman_single_arg(w) = T(w, grid, beta, u, f, shocks).w
    coleman_single_arg(g) = K(g, grid, beta, u_prime, f, f_prime, shocks)

    g = iterate_updating(coleman_single_arg, g_init; sim_length)
    w = iterate_updating(bellman_single_arg, w_init;
                         sim_length = sim_length - 1)
    vf_g = T(w, grid, beta, u, f, shocks).sigma

    plot(grid, g, lw = 2, alpha = 0.6, label = "policy iteration")
    plot!(grid, vf_g, lw = 2, alpha = 0.6, label = "value iteration")
    return plot!(legend = :topleft)
end
```

```{code-cell} julia
exercise3(m_ex, shocks, m_ex.grid, m_ex.u.(m_ex.grid), sim_length = 20)
```

The policies are indeed close.

### Solution to Exercise 4

Here's the code.

It assumes that you've just run the code from the previous exercise

```{code-cell} julia
function bellman(m, shocks; sim_length = 20)
    @assert sim_length >= 1
    (; grid, beta, u, f) = m
    bellman_single_arg(w) = T(w, grid, beta, u, f, shocks).w
    w = iterate_updating(bellman_single_arg, u.(grid);
                         sim_length = sim_length - 1)
    return T(w, grid, beta, u, f, shocks).sigma
end
function coleman(m, shocks; sim_length = 20)
    @assert sim_length >= 1
    (; grid, beta, u_prime, f, f_prime) = m
    coleman_single_arg(g) = K(g, grid, beta, u_prime, f, f_prime, shocks)
    return iterate_updating(coleman_single_arg, grid; sim_length)
end
```

```{code-cell} julia
@benchmark bellman($m_ex, $shocks)
```

```{code-cell} julia
@benchmark coleman($m_ex, $shocks)
```

Because exogenous-grid time iteration requires numerical root-finding at every grid point, we turn next to the {doc}`endogenous grid method <../dynamic_programming/egm_policy_iter>`, which eliminates the root-finding step altogether.

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Exercise Coleman CRRA Canary" begin
    # canary: 20-step CRRA policy depends on all prior K iterations
    g_ex = coleman(m_ex, shocks)
    @test g_ex[100] ≈ 0.5975132315136478
    @test g_ex[200] ≈ 1.0678117763817763
    @test coleman(m, shocks; sim_length = 5) !=
          coleman(m, shocks; sim_length = 20)
    @test bellman(m, shocks; sim_length = 5) !=
          bellman(m, shocks; sim_length = 20)
    @test maximum(abs, bellman(m_ex, shocks) .- coleman(m_ex, shocks)) < 1e-3
end
```

