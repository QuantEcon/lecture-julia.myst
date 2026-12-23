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

(mccall_with_sep)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Job Search II: Search and Separation

```{index} single: An Introduction to Job Search
```

```{contents} Contents
:depth: 2
```

## Overview

Previously {doc}`we looked <../dynamic_programming/mccall_model>` at the McCall job search model {cite}`McCall1970` as a way of understanding unemployment and worker decisions.

One unrealistic feature of the model is that every job is permanent.

In this lecture we extend the McCall model by introducing job separation.

Once separation enters the picture, the agent comes to view

* the loss of a job as a capital loss, and
* a spell of unemployment as an *investment* in searching for an acceptable job



```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["Distributions", "LaTeXStrings", "NonlinearSolve", "Plots", "SciMLBase"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Statistics
using Distributions, LaTeXStrings, NonlinearSolve, Plots
using SciMLBase: successful_retcode
```

## The Model

The model concerns the life of an infinitely lived worker and

* the opportunities he or she (let's say he to save one character) has to work at different wages
* exogenous events that destroy his current job
* his decision making process while unemployed

The worker can be in one of two states: employed or unemployed.

He wants to maximize

```{math}
:label: objective

{\mathbb E} \sum_{t=0}^\infty \beta^t u(Y_t)
```

The only difference from the {doc}`baseline model <../dynamic_programming/mccall_model>` is that
we've added some flexibility over preferences by introducing a utility function $u$.

It satisfies $u'> 0$ and $u'' < 0$.

### Timing and Decisions

Here's what happens at the start of a given period in our model with search and separation.

If currently *employed*, the worker consumes his wage $w$, receiving utility $u(w)$.

If currently *unemployed*, he

* receives and consumes unemployment compensation $c$
* receives an offer to start work *next period* at a wage $w'$ drawn from a known distribution $p_1, \ldots, p_n$

He can either accept or reject the offer.

If he accepts the offer, he enters next period employed with wage $w'$.

If he rejects the offer, he enters next period unemployed.

When employed, the agent faces a constant probability $\alpha$ of becoming unemployed at the end of the period.

(Note: we do not allow for job search while employed---this topic is taken
up in a {doc}`later lecture <../dynamic_programming/jv>`)

## Solving the Model using Dynamic Programming

Let

* $V(w)$ be the total lifetime value accruing to a worker who enters the current period *employed* with wage $w$.
* $U$ be the total lifetime value accruing to a worker who is *unemployed* this period.

Here *value* means the value of the objective function {eq}`objective` when the worker makes optimal decisions at all future points in time.

Suppose for now that the worker can calculate the function $V$ and the constant $U$ and use them in his decision making.

Then $V$ and $U$  should satisfy

```{math}
:label: bell1_mccall

V(w) = u(w) + \beta [(1-\alpha)V(w) + \alpha U ]
```

and

```{math}
:label: bell2_mccall

U = u(c) + \beta \sum_i \max \left\{ U, V(w_i) \right\} p_i
```

Let's interpret these two equations in light of the fact that today's tomorrow is tomorrow's today.

* The left hand sides of equations {eq}`bell1_mccall` and {eq}`bell2_mccall` are the values of a worker in a particular situation *today*.
* The right hand sides of the equations are the discounted (by $\beta$) expected values of the possible situations that worker can be in *tomorrow*.
* But *tomorrow* the worker can be in only one of the situations whose values *today* are on the left sides of our two equations.

Equation {eq}`bell2_mccall` incorporates the fact that a currently unemployed worker will maximize his own welfare.

In particular, if his next period wage offer is $w'$, he will choose to remain unemployed unless  $U < V(w')$.

Equations {eq}`bell1_mccall` and {eq}`bell2_mccall` are the Bellman equations
for this model.

Equations {eq}`bell1_mccall` and {eq}`bell2_mccall` provide enough information to solve out for both $V$ and $U$.

Before discussing this, however, let's make a small extension to the model.

### Stochastic Offers

Let's suppose now that unemployed workers don't always receive job offers.

Instead, let's suppose that unemployed workers only receive an offer with probability $\gamma$.

If our worker does receive an offer, the wage offer is drawn from $p$ as before.

He either accepts or rejects the offer.

Otherwise the model is the same.

With some thought, you  will be able to convince yourself that $V$ and $U$  should now satisfy

```{math}
:label: bell01_mccall

V(w) = u(w) + \beta [(1-\alpha)V(w) + \alpha U ]
```

and

```{math}
:label: bell02_mccall

U = u(c) +
  \beta (1 - \gamma) U +
  \beta \gamma \sum_i \max \left\{ U, V(w_i) \right\} p_i
```

### Solving the Bellman Equations

We'll use the same iterative approach to solving the Bellman equations that we
adopted in the {doc}`first job search lecture <../dynamic_programming/mccall_model>`.

Here this amounts to

1. make guesses for $U$ and $V$
1. plug these guesses into the right hand sides of {eq}`bell01_mccall` and {eq}`bell02_mccall`
1. update the left hand sides from this rule and then repeat

In other words, we are iterating using the rules

```{math}
:label: bell1001

V_{n+1} (w_i) = u(w_i) + \beta [(1-\alpha)V_n (w_i) + \alpha U_n ]
```

and

```{math}
:label: bell2001

U_{n+1} = u(c) +
    \beta (1 - \gamma) U_n +
    \beta \gamma \sum_i \max \{ U_n, V_n(w_i) \} p_i
```

starting from some initial conditions $U_0, V_0$.

Formally, we can define a "Bellman operator" $T$ on $(V, U)$ which maps:

```{math}
:label: bellman_operator

\begin{aligned}
    (TV)(w) &= u(w) + \beta [(1-\alpha)V(w) + \alpha U] \\
    TU &= u(c) + \beta (1 - \gamma) U + \beta \gamma \sum_i \max \{ U, V(w_i) \} p_i
\end{aligned}
```

In which case we are searching for a fixed point

```{math}
:label: bellman_operator_fp

T(V^*, U^*) = (V^*, U^*)
```

As before, the system always converges to the true solutions---in this case,
the $V$ and $U$ that solve {eq}`bell01_mccall` and {eq}`bell02_mccall`.

A proof can be obtained via the Banach contraction mapping theorem.

## Implementation

Let's implement the Bellman operator and solve for its fixed point:

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
```

```{code-cell} julia

# Bellman operator: TV(w) = u(w) + β[(1 - α)V(w) + α U],
#                   TU    = u(c) + β(1 - γ)U + β γ ∑_i max(U, V(w_i)) p_i
function T(x, params)
    (; alpha, beta, gamma, u_w, u_c, p) = params
    V = @view x[1:(end - 1)]
    U = x[end]
    V_p = u_w .+ beta .* ((1 - alpha) .* V .+ alpha * U)
    U_p = u_c + beta * (1 - gamma) * U + beta * gamma * dot(max.(U, V), p)
    return [V_p; U_p]
end

function solve_mccall_model(mcm; U_iv = 1.0, V_iv = ones(length(mcm.w)),
                            alg = NewtonRaphson(), abstol = 1e-10,
                            maxiters = 500)
    (; alpha, beta, c, gamma, w, u, p) = mcm

    # parameter validation
    @assert c > 0.0
    @assert minimum(w) > 0.0 # perhaps not strictly necessary, but useful here

    # solve fixed point T(x, params) = x
    params = (; alpha, beta, gamma, u_w = u.(w), u_c = u(c), p)
    prob = NonlinearProblem((x, params) -> T(x, params) .- x,
                            [V_iv; U_iv], params)
    sol = solve(prob, alg; abstol, maxiters)
    successful_retcode(sol) || error("Failed to converge")
    V = sol.u[1:(end - 1)]
    U = sol.u[end]

    # compute the reservation wage
    w_bar_index = searchsortedfirst(V .- U, 0.0)
    if w_bar_index > length(w) # if this is true, you never want to accept
        w_bar = Inf
    else
        w_bar = w[w_bar_index] # otherwise, return the number
    end

    # return a NamedTuple, so we can select values by name
    return (; V, U, w_bar)
end
```

Rather than iterating $T$ directly, `solve_mccall_model` finds the fixed point by solving $T(x) - x = 0$ with `NonlinearSolve.jl`.

Let's plot the approximate solutions $U$ and $V$ to see what they look like.

We'll use the default parameterizations found in the code above.

```{code-cell} julia
u_crra(c, sigma) = (c^(1 - sigma) - 1) / (1 - sigma)

function mccall_model(; alpha = 0.2,
                      beta = 0.98, # discount rate
                      gamma = 0.7,
                      c = 6.0, # unemployment compensation
                      sigma = 2.0,
                      u = c -> u_crra(c, sigma),
                      w = range(10, 20, length = 60), # wage values
                      dist = BetaBinomial(59, 600, 400)) # wage distribution
    p = pdf.(dist, support(dist))
    return (; alpha, beta, gamma, c, sigma, u, w, dist, p)
end
```

```{code-cell} julia
# plots setting

mcm = mccall_model()
(; V, U) = solve_mccall_model(mcm)
U_vec = fill(U, length(mcm.w))

plot(mcm.w, [V U_vec], lw = 2, alpha = 0.7, label = [L"V" L"U"])
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "First Plot Tests" begin
    @test U ≈ 45.62368379729247 atol = 1e-3 # U value
    @test V[3] ≈ 45.5811085926348 atol = 1e-3 # Arbitrary V
    @test V[end] ≈ 45.797410960576535 atol = 1e-3 # Canary: endpoint of V
    @test solve_mccall_model(mcm).w_bar ≈ 11.525423728813559 # Canary: reservation wage
end
```

The value $V$ is increasing because higher $w$ generates a higher wage flow conditional on staying employed.

At this point, it's natural to ask how the model would respond if we perturbed the parameters.

These calculations, called comparative statics, are performed in the next section.

## The Reservation Wage

Once $V$ and $U$ are known, the agent can use them to make decisions in the face of a given wage offer.

If $V(w) > U$, then working at wage $w$ is preferred to unemployment.

If $V(w) < U$, then remaining unemployed will generate greater lifetime value.

Suppose in particular that $V$ crosses $U$ (as it does in the preceding figure).

Then, since $V$ is increasing, there is a unique smallest $w$ in the set of possible wages such that $V(w) \geq U$.

We denote this wage $\bar w$ and call it the reservation wage.

Optimal behavior for the worker is characterized by $\bar w$

* if the  wage offer $w$ in hand is greater than or equal to $\bar w$, then the worker accepts
* if the  wage offer $w$ in hand is less than $\bar w$, then the worker rejects

If $V(w) < U$ for all $w$, then the function returns `Inf`.

Let's use it to look at how the reservation wage varies with parameters.

In each instance below we'll show you a figure and then ask you to reproduce it in the exercises.

### The Reservation Wage and Unemployment Compensation

First, let's look at how $\bar w$ varies with unemployment compensation.

In the figure below, we use the default parameters in the `mccall_model` tuple, apart from
$c$ (which takes the values given on the horizontal axis)

```{figure} /_static/figures/mccall_resw_c.png
:width: 100%
```

As expected, higher unemployment compensation causes the worker to hold out for higher wages.

In effect, the cost of continuing job search is reduced.

### The Reservation Wage and Discounting

Next let's investigate how $\bar w$ varies with the discount factor.

The next figure plots the reservation wage associated with different values of
$\beta$

```{figure} /_static/figures/mccall_resw_beta.png
:width: 100%
```

Again, the results are intuitive: More patient workers will hold out for higher wages.

### The Reservation Wage and Job Destruction

Finally, let's look at how $\bar w$ varies with the job separation rate $\alpha$.

Higher $\alpha$ translates to a greater chance that a worker will face termination in each period once employed.

```{figure} /_static/figures/mccall_resw_alpha.png
:width: 100%
```

Once more, the results are in line with our intuition.

If the separation rate is high, then the benefit of holding out for a higher wage falls.

Hence the reservation wage is lower.

## Exercises

### Exercise 1

Reproduce all the reservation wage figures shown above.

### Exercise 2

Plot the reservation wage against the job offer rate $\gamma$.

Use

```{code-cell} julia
gamma_vals = range(0.05, 0.95, length = 25)
```

Interpret your results.

## Solutions

### Exercise 1

Using the solve_mccall_model function mentioned earlier in the lecture,
we can create an array for reservation wages for different values of $c$,
$\beta$ and $\alpha$ and plot the results like so

```{code-cell} julia
c_vals = range(2, 12, length = 25)

models = [mccall_model(c = cval) for cval in c_vals]
sols = solve_mccall_model.(models)
w_bar_vals = [sol.w_bar for sol in sols]

plot(c_vals,
     w_bar_vals,
     lw = 2,
     alpha = 0.7,
     xlabel = "unemployment compensation",
     ylabel = "reservation wage",
     label = L"$\overline{w}$ as a function of $c$")
```

Note that we could've done the above in one pass (which would be important if, for example, the parameter space was quite large).

```{code-cell} julia
w_bar_vals = [solve_mccall_model(mccall_model(c = cval)).w_bar
              for cval in c_vals];
# doesn't allocate new arrays for models and solutions
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Solutions 1 Tests" begin
    @test w_bar_vals[10] ≈ 11.35593220338983
    @test c_vals[1] == 2 && c_vals[end] == 12 && length(c_vals) == 25
    @test w_bar_vals[17] - c_vals[17] ≈ 4.72316384180791
    # Just a sanity check on how these things relate.
end
```

```{code-cell} julia
beta_vals = range(0.8, 0.99, length = 25)
w_bar_beta = [solve_mccall_model(mccall_model(beta = bval)).w_bar
              for bval in beta_vals]

plot(beta_vals, w_bar_beta, lw = 2, alpha = 0.7,
     xlabel = "discount factor", ylabel = "reservation wage",
     label = L"$\overline{w}$ as a function of $\beta$",
     legend = :topleft)
```

```{code-cell} julia
alpha_vals = range(0.05, 0.5, length = 25)
w_bar_alpha = [solve_mccall_model(mccall_model(alpha = aval)).w_bar
               for aval in alpha_vals]

plot(alpha_vals, w_bar_alpha, lw = 2, alpha = 0.7,
     xlabel = "job separation rate", ylabel = "reservation wage",
     label = L"$\overline{w}$ as a function of $\alpha$",
     legend = :topright)
```

### Exercise 2

Similar to above, we can plot $\bar w$ against $\gamma$ as follows

```{code-cell} julia
gamma_vals = range(0.05, 0.95, length = 25)

models = [mccall_model(gamma = gammaval) for gammaval in gamma_vals]
sols = solve_mccall_model.(models)
w_bar_vals = [sol.w_bar for sol in sols]

plot(gamma_vals, w_bar_vals, lw = 2, alpha = 0.7, xlabel = "job offer rate",
     ylabel = "reservation wage",
     label = L"$\overline{w}$ as a function of $\gamma$")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Solutions 2 Tests" begin
    @test w_bar_vals[17] ≈ 11.35593220338983 # same as w_bar_vals[10] before.
    @test gamma_vals[1] ≈ 0.05 && gamma_vals[end] ≈ 0.95 && length(gamma_vals) == 25
end
```

As expected, the reservation wage increases in $\gamma$.

This is because higher $\gamma$ translates to a more favorable job
search environment.

Hence workers are less willing to accept lower offers.

