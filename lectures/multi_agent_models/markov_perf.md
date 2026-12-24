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

(markov_perf)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Markov Perfect Equilibrium

```{index} single: Markov Perfect Equilibrium
```

```{contents} Contents
:depth: 2
```

## Overview

```{index} single: Markov Perfect Equilibrium; Overview
```

This lecture describes the concept of Markov perfect equilibrium.

Markov perfect equilibrium is a key notion for analyzing economic problems involving dynamic strategic interaction, and a cornerstone of applied game theory.

In this lecture we teach Markov perfect equilibrium by example.

We will focus on settings with

* two players
* quadratic payoff functions
* linear transition rules for the state

Other references include chapter 7 of {cite}`Ljungqvist2012`.

```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["LaTeXStrings", "MatrixEquations", "Plots"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra
using LaTeXStrings, MatrixEquations, Plots
```

## Background

```{index} single: Markov Perfect Equilibrium; Background
```

Markov perfect equilibrium is a refinement of the concept of Nash equilibrium.

It is used to study settings where multiple decision makers interact non-cooperatively over time, each seeking to pursue its own objective.

The agents in the model face a common state vector, the time path of which is influenced by -- and influences -- their decisions.

In particular, the transition law for the state that confronts each agent is affected by decision rules of other agents.

Individual payoff maximization requires that each agent solve a dynamic programming problem that includes  this transition law.

Markov perfect equilibrium prevails when no agent wishes to revise its policy, taking as given the policies of all other agents.

Well known examples include

* Choice of price, output, location or capacity for firms in an industry (e.g., {cite}`ericson1995markov`, {cite}`ryan2012costs`, {cite}`doraszelski2010computable`).
* Rate of extraction from a shared natural resource, such as a fishery (e.g., {cite}`levhari1980great`, {cite}`van2011dynamic`).

Let's examine a model of the first type.

### Example: A duopoly model

Two firms are the only producers of a good the demand for which is governed by a linear inverse demand function

```{math}
:label: game2

p = a_0 - a_1 (q_1 +  q_2)
```

Here $p = p_t$ is the price of the good, $q_i = q_{it}$ is the output of firm $i=1,2$ at time $t$ and $a_0 > 0, a_1 >0$.

In {eq}`game2` and what follows,

* the time subscript is suppressed when possible to simplify notation
* $\hat x$ denotes a next period value of variable $x$

Each firm recognizes that its output affects total output and therefore the market price.

The one-period payoff function of firm $i$ is price times quantity minus adjustment costs:

```{math}
:label: game1

\pi_i = p q_i - \gamma (\hat q_i - q_i)^2, \quad \gamma > 0 ,
```

Substituting the inverse demand curve {eq}`game2` into {eq}`game1` lets us express the one-period payoff as

```{math}
:label: game3

\pi_i(q_i, q_{-i}, \hat q_i) = a_0 q_i - a_1 q_i^2 - a_1 q_i q_{-i} - \gamma (\hat q_i - q_i)^2 ,
```

where $q_{-i}$ denotes the output of the firm other than $i$.

The objective of the firm is to maximize $\sum_{t=0}^\infty \beta^t \pi_{it}$.

Firm $i$ chooses a decision rule that sets next period quantity $\hat q_i$ as a function $f_i$ of the current state $(q_i, q_{-i})$.

An essential aspect of a Markov perfect equilibrium is that each firm takes the decision rule of the other firm as known and given.

Given $f_{-i}$, the Bellman equation of firm $i$ is

```{math}
:label: game4

v_i(q_i, q_{-i}) = \max_{\hat q_i}
   \left\{\pi_i (q_i, q_{-i}, \hat q_i) + \beta v_i(\hat q_i, f_{-i}(q_{-i}, q_i)) \right\}
```

**Definition**  A *Markov perfect equilibrium* of the duopoly model is a pair of value functions $(v_1, v_2)$ and a pair of policy functions $(f_1, f_2)$ such that, for each $i \in \{1, 2\}$ and each possible state,

* The value function $v_i$ satisfies the Bellman equation {eq}`game4`.
* The maximizer on the right side of {eq}`game4` is equal to $f_i(q_i, q_{-i})$.

The adjective "Markov" denotes that the equilibrium decision rules depend only on the current values of the state variables, not other parts of their histories.

"Perfect" means complete, in the sense that the equilibrium is constructed by backward induction and hence builds in optimizing behavior for each firm at all possible future states.

* These include many states that will not be reached when we iterate forward on the pair of equilibrium strategies $f_i$ starting from a given initial state.

> 

### Computation

One strategy for computing a Markov perfect equilibrium is iterating to convergence on pairs of Bellman equations and decision rules.

In particular, let $v_i^j,f_i^j$ be the value function and policy function for firm $i$ at the $j$-th iteration.

Imagine constructing the iterates

```{math}
:label: game6

v_i^{j+1}(q_i, q_{-i}) = \max_{\hat q_i}
   \left\{\pi_i (q_i, q_{-i}, \hat q_i) + \beta v^j_i(\hat q_i, f^{j+1}_{-i}(q_{-i}, q_i)) \right\}
```

These iterations can be challenging to implement computationally.

However, they simplify for the case in which the one-period payoff functions are quadratic and the transition laws are linear --- which takes us to our next topic.

## Linear Markov perfect equilibria

```{index} single: Linear Markov Perfect Equilibria
```

As we saw in the duopoly example, the study of Markov perfect equilibria in games with two players leads us to an interrelated pair of Bellman equations.

In linear quadratic dynamic games, these "stacked Bellman equations" become "stacked Riccati equations" with a tractable mathematical structure.

We'll lay out that structure in a general setup and then apply it to some simple problems.

### Coupled linear regulator problems

We consider a general linear quadratic regulator game with two players.

For convenience, we'll start with a finite horizon formulation, where $t_0$ is the initial date and $t_1$ is the common terminal date.

Player $i$ takes the decision rule of the other player as given and minimizes

```{math}
:label: orig-1

\sum_{t=t_0}^{t_1 - 1}
\beta^{t - t_0}
\left\{
    x_t' R_i x_t +
    u_{it}' Q_i u_{it} +
    u_{-it}' S_i u_{-it} +
    2 x_t' W_i u_{it} +
    2 u_{-it}' M_i u_{it}
\right\}
```

while the state evolves according to

```{math}
:label: orig-0

x_{t+1} = A x_t + B_1 u_{1t} + B_2 u_{2t}
```

Here

* $x_t$ is an $n \times 1$ state vector and  $u_{it}$ is a $k_i \times 1$ vector of controls for player $i$
* $R_i$ is $n \times n$
* $S_i$ is $k_{-i} \times k_{-i}$
* $Q_i$ is $k_i \times k_i$
* $W_i$ is $n \times k_i$
* $M_i$ is $k_{-i} \times k_i$
* $A$ is $n \times n$
* $B_i$ is $n \times k_i$

### Computing Equilibrium

We formulate a linear Markov perfect equilibrium as follows.

Player $i$ employs linear decision rules $u_{it} = - F_{it} x_t$, where $F_{it}$ is a $k_i \times n$ matrix.

A Markov perfect equilibrium is a pair of sequences $\{F_{1t}, F_{2t}\}$ over $t = t_0, \ldots, t_1 - 1$ such that

* $\{F_{1t}\}$ solves player 1's problem, taking $\{F_{2t}\}$ as given, and
* $\{F_{2t}\}$ solves player 2's problem, taking $\{F_{1t}\}$ as given

If we take $u_{2t} = - F_{2t} x_t$ and substitute it into {eq}`orig-1` and {eq}`orig-0`, then player 1's problem becomes minimization of

```{math}
:label: eq_mpe_p1p

\sum_{t=t_0}^{t_1 - 1}
\beta^{t - t_0}
    \left\{
    x_t' \Pi_{1t} x_t +
    u_{1t}' Q_1 u_{1t} +
    2 u_{1t}' \Gamma_{1t} x_t
    \right\}
```

subject to

```{math}
:label: eq_mpe_p1d

x_{t+1} = \Lambda_{1t} x_t + B_1 u_{1t},
```

where

* $\Lambda_{it} := A - B_{-i} F_{-it}$
* $\Pi_{it} := R_i + F_{-it}' S_i F_{-it}$
* $\Gamma_{it} := W_i' - M_i' F_{-it}$

This is an LQ dynamic programming problem that can be solved by working backwards.

The policy rule that solves this problem is

```{math}
:label: orig-3

F_{1t}
= (Q_1 + \beta B_1' P_{1t+1} B_1)^{-1}
(\beta B_1' P_{1t+1} \Lambda_{1t} + \Gamma_{1t})
```

where $P_{1t}$ solves the matrix Riccati difference equation

```{math}
:label: orig-4

P_{1t} =
\Pi_{1t} -
(\beta B_1' P_{1t+1} \Lambda_{1t} + \Gamma_{1t})' (Q_1 + \beta B_1' P_{1t+1} B_1)^{-1}
(\beta B_1' P_{1t+1} \Lambda_{1t} + \Gamma_{1t}) +
\beta \Lambda_{1t}' P_{1t+1} \Lambda_{1t}
```

Similarly, the policy that solves player 2's problem is

```{math}
:label: orig-5

F_{2t} =
(Q_2 + \beta B_2' P_{2t+1} B_2)^{-1}
(\beta B_2' P_{2t+1} \Lambda_{2t} + \Gamma_{2t})
```

where $P_{2t}$ solves

```{math}
:label: orig-6

P_{2t} =
\Pi_{2t} - (\beta B_2' P_{2t+1} \Lambda_{2t} + \Gamma_{2t})' (Q_2 + \beta B_2' P_{2t+1} B_2)^{-1}
(\beta B_2' P_{2t+1} \Lambda_{2t} + \Gamma_{2t}) +
\beta \Lambda_{2t}' P_{2t+1} \Lambda_{2t}
```

Here in all cases $t = t_0, \ldots, t_1 - 1$ and the terminal conditions are $P_{it_1} = 0$.

The solution procedure is to use equations {eq}`orig-3`, {eq}`orig-4`, {eq}`orig-5`, and {eq}`orig-6`, and "work backwards" from time $t_1 - 1$.

Since we're working backwards, $P_{1t+1}$ and $P_{2t+1}$ are taken as given at each stage.

Moreover, since

* some terms on the right hand side of {eq}`orig-3` contain $F_{2t}$
* some terms on the right hand side of {eq}`orig-5` contain $F_{1t}$

we need to solve these $k_1 + k_2$ equations simultaneously.

#### Key insight

A key insight is that  equations  {eq}`orig-3` and {eq}`orig-5` are linear in $F_{1t}$ and $F_{2t}$.

After these equations have been solved, we can take  $F_{it}$ and solve for $P_{it}$ in {eq}`orig-4` and {eq}`orig-6`.

#### Infinite horizon

We often want to compute the solutions of such games for infinite horizons, in the hope that the decision rules $F_{it}$ settle down to be time invariant as $t_1 \rightarrow +\infty$.

In practice, we usually fix $t_1$ and compute the equilibrium of an infinite horizon game by driving $t_0 \rightarrow - \infty$.

This is the approach we adopt in the next section.

### Implementation

The function `nnash`, adapted from [QuantEcon.jl's `nnash`](https://github.com/QuantEcon/QuantEcon.jl/blob/master/src/lqnash.jl), computes a Markov perfect equilibrium of the infinite horizon linear quadratic dynamic game in the manner described above.

Starting from $P_1 = P_2 = 0$, each step solves {eq}`orig-3` and {eq}`orig-5` jointly for the stacked policies and then updates {eq}`orig-4` and {eq}`orig-6`, until the policies settle down.

As the stopping rule uses only the policies, entries of $P_i$ which do not affect them (e.g., the one for the constant in the state) need not have converged, and with $\beta = 1$ that entry grows without bound.

```{code-cell} julia
function nnash(A, B1, B2, R1, R2, Q1, Q2, S1, S2, W1, W2, M1, M2;
               beta = 1.0, abstol = 1e-8, maxiters = 1000)
    n, k1, k2 = size(A, 1), size(B1, 2), size(B2, 2)
    P1, P2 = zeros(n, n), zeros(n, n)
    F1, F2 = fill(Inf, k1, n), fill(Inf, k2, n) # no convergence on the first step
    for i in 1:maxiters
        F1_old, F2_old = F1, F2

        # policies: linear system in [F1; F2]
        F = [(Q1 .+ beta * B1' * P1 * B1) (beta * B1' * P1 * B2 .+ M1');
             (beta * B2' * P2 * B1 .+ M2') (Q2 .+ beta * B2' * P2 * B2)] \
            [beta * B1' * P1 * A .+ W1'; beta * B2' * P2 * A .+ W2']
        F1, F2 = F[1:k1, :], F[(k1 + 1):end, :]

        # Riccati updates, given both policies
        Lambda1, Lambda2 = A - B2 * F2, A - B1 * F1
        Gamma1, Gamma2 = W1' .- M1' * F2, W2' .- M2' * F1
        P1 = R1 + F2' * S1 * F2 - (beta * B1' * P1 * Lambda1 .+ Gamma1)' * F1 +
             beta * Lambda1' * P1 * Lambda1
        P2 = R2 + F1' * S2 * F1 - (beta * B2' * P2 * Lambda2 .+ Gamma2)' * F2 +
             beta * Lambda2' * P2 * Lambda2

        if maximum(abs, F1 - F1_old) + maximum(abs, F2 - F2_old) < abstol
            return (; F1, F2, P1, P2)
        end
    end
    error("Failed to converge")
end
```

## Application

```{index} single: Markov Perfect Equilibrium; Applications
```

Let's use these procedures to treat some applications, starting with the duopoly model.

### A duopoly model

To map the duopoly model into  coupled linear-quadratic dynamic programming problems, define the state
and controls as

$$
x_t :=
\begin{bmatrix}
    1 \\
    q_{1t} \\
    q_{2t}
\end{bmatrix}
\quad \text{and} \quad
u_{it} :=
q_{i,t+1} - q_{it}, \quad i=1,2
$$

If we write

$$
x_t' R_i x_t + u_{it}' Q_i u_{it}
$$

where $Q_1 = Q_2 = \gamma$,

$$
R_1 :=
\begin{bmatrix}
   0              & -\frac{a_0}{2}  & 0 \\
   -\frac{a_0}{2} &  a_1            &  \frac{a_1}{2} \\
   0              &   \frac{a_1}{2} & 0
\end{bmatrix}
\quad \text{and} \quad
R_2 :=
\begin{bmatrix}
   0              & 0             & -\frac{a_0}{2} \\
   0              & 0             & \frac{a_1}{2} \\
   -\frac{a_0}{2} & \frac{a_1}{2} & a_1
\end{bmatrix}
$$

then we recover the negative of the one-period payoffs in expression {eq}`game3`.

The law of motion for the state $x_t$ is $x_{t+1} = A x_t + B_1 u_{1t} + B_2 u_{2t}$ where

$$
A :=
\begin{bmatrix}
   1 & 0 & 0 \\
   0 & 1 & 0 \\
   0 & 0 & 1
\end{bmatrix},
\quad
B_1 :=
\begin{bmatrix}
       0 \\
       1 \\
       0
\end{bmatrix},
\quad
B_2 :=
\begin{bmatrix}
            0 \\
            0 \\
            1
\end{bmatrix}
$$

The optimal decision rule of firm $i$ will take the form $u_{it} = - F_i x_t$, inducing the following closed loop system for the evolution of $x$ in the Markov perfect equilibrium:

```{math}
:label: eq_mpe_cle

x_{t+1} = (A - B_1 F_1 - B_2 F_2 ) x_t
```

### Parameters and Solution

Consider the previously presented duopoly model with parameter values of:

* $a_0 = 10$
* $a_1 = 2$
* $\beta = 0.96$
* $\gamma = 12$

From these we compute the infinite horizon MPE using the following code

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
```

```{code-cell} julia
# parameters
a0 = 10.0
a1 = 2.0
beta = 0.96
gamma = 12.0

# in LQ form
A = I + zeros(3, 3)
B1 = [0.0, 1.0, 0.0]
B2 = [0.0, 0.0, 1.0]

R1 = [0.0 -a0/2.0 0.0;
      -a0/2.0 a1 a1/2.0;
      0.0 a1/2.0 0.0]

R2 = [0.0 0.0 -a0/2.0;
      0.0 0.0 a1/2.0;
      -a0/2.0 a1/2.0 a1]

Q1 = Q2 = gamma
S1 = S2 = W1 = W2 = M1 = M2 = 0.0

# solve for the Markov perfect equilibrium
F1, F2, P1, P2 = nnash(A, B1, B2, R1, R2, Q1, Q2, S1, S2, W1, W2, M1, M2,
                       beta = beta)

# display policies
println("Computed policies for firm 1 and firm 2:")
println("F1 = $F1")
println("F2 = $F2")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test F1 ≈ [-0.6684661455442794 0.295124817744414 0.07584666305807419]
  @test F2 ≈ [-0.6684661455442794 0.07584666305807419 0.295124817744414]
  @test P1[2, 2] ≈ 5.441368457863285  # canary: Riccati solution converged correctly
  @test P2[1, 3] ≈ -13.283701011340527  # canary: cross-player Riccati term
end
```

Running the code produces the following output.

One way to see that $F_1$ is indeed optimal for firm 1 taking $F_2$ as given is to solve firm 1's problem as a single-agent LQ problem.

In particular, let's take F2 as computed above, plug it into {eq}`eq_mpe_p1p` and {eq}`eq_mpe_p1d` to get firm 1's problem and solve its Riccati equation using `ared` from MatrixEquations.jl, as in {doc}`the LQ lecture <../dynamic_programming/lqcontrol>`.

We hope that the resulting policy will agree with F1 as computed above

```{code-cell} julia
Lambda1 = A - (B2 * F2)
P1_ih, _, F1_ih = ared(sqrt(beta) * Lambda1, sqrt(beta) * B1, Q1, R1)
F1_ih
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test P1_ih[2, 2] ≈ 5.441368459897164
  @test Lambda1[1, 1] ≈ 1.0 && Lambda1[3, 2] ≈ -0.07584666305807419
  @test F1_ih ≈ [-0.6684661291052371 0.29512481789806305 0.07584666292394007]
  @test isapprox(F1, F1_ih, atol=1e-7) # Make sure the test below comes up true.
end
```

This is close enough for rock and roll, as they say in the trade.

Indeed, isapprox agrees with our assessment

```{code-cell} julia
isapprox(F1, F1_ih, atol = 1e-7)
```

### Dynamics

Let's now investigate the dynamics of price and output in this simple duopoly model under the MPE policies.

Given our optimal policies $F1$ and $F2$, the state evolves according to {eq}`eq_mpe_cle`.

The following program

* imports $F1$ and $F2$ from the previous program along with all parameters
* computes the evolution of $x_t$ using {eq}`eq_mpe_cle`
* extracts and plots industry output $q_t = q_{1t} + q_{2t}$ and price $p_t = a_0 - a_1 q_t$

```{code-cell} julia
AF = A - B1 * F1 - B2 * F2
n = 20
x = zeros(3, n)
x[:, 1] = [1 1 1]
for t in 1:(n - 1)
    x[:, t + 1] = AF * x[:, t]
end
q1 = x[2, :]
q2 = x[3, :]
q = q1 + q2         # total output, MPE
p = a0 .- a1 * q     # price, MPE

plt = plot(0:(n - 1), q, color = :blue, lw = 2, alpha = 0.75, label = "total output")
plot!(plt, 0:(n - 1), p, color = :green, lw = 2, alpha = 0.75, label = "price")
plot!(plt, title = "Output and prices, duopoly MPE")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test p[4] ≈ 3.590643786682385 # Near the intersection.
  @test q[4] ≈ 3.2046781066588075
end
```

Note that the initial condition has been set to $q_{10} = q_{20} = 1.0$.

To gain some perspective we can compare this to what happens in the monopoly case.

The first panel in the next figure compares output of the monopolist and industry output under the MPE, as a function of time.

The second panel shows analogous curves for price

(mpe_vs_monopolist)=
```{figure} /_static/figures/mpe_vs_monopolist.png

```

Here parameters are the same as above for both the MPE and monopoly solutions.

The monopolist initial condition is $q_0 = 2.0$ to mimic the industry initial condition $q_{10} = q_{20} = 1.0$ in the MPE case.

As expected, output is higher and prices are lower under duopoly than monopoly.

## Exercises

### Exercise 1

Replicate the {ref}`pair of figures <mpe_vs_monopolist>` showing the comparison of output and prices for the monopolist and duopoly under MPE.

Parameters are as in the duopoly model above and you can use that code to compute MPE policies under duopoly.

The optimal policy in the monopolist case can be computed by solving a single-agent LQ problem with `ared`, as above.

### Exercise 2

In this exercise we consider a slightly more sophisticated duopoly problem.

It takes the form of infinite horizon linear quadratic game proposed by Judd {cite}`Judd1990`.

Two firms set prices and quantities of two goods interrelated through their demand curves.

Relevant variables are defined as follows:

* $I_{it}$ = inventories of firm $i$ at beginning of $t$
* $q_{it}$ = production of firm $i$ during period $t$
* $p_{it}$ = price charged by firm $i$ during period $t$
* $S_{it}$ = sales made by firm $i$ during period $t$
* $E_{it}$ = costs of production of firm $i$ during period $t$
* $C_{it}$ = costs of carrying inventories for firm $i$ during $t$

The firms' cost functions are

* $C_{it} = c_{i1} + c_{i2} I_{it} + 0.5 c_{i3} I_{it}^2$
* $E_{it} = e_{i1} + e_{i2}q_{it} + 0.5 e_{i3} q_{it}^2$ where $e_{ij}, c_{ij}$ are scalars with $e_{i3}, c_{i3} > 0$

Inventories obey the laws of motion

$$
I_{i,t+1} = (1 - \delta) (I_{it} + q_{it} - S_{it})
$$

Demand is governed by the linear schedule

$$
S_t = D p_t + b
$$

where

* $S_t = \begin{bmatrix} S_{1t} & S_{2t} \end{bmatrix}'$ and $p_t = \begin{bmatrix} p_{1t} & p_{2t} \end{bmatrix}'$
* $D$ is a $2\times 2$ negative definite matrix and
* $b$ is a vector of constants

Firm $i$ maximizes the undiscounted long-run average

$$
\lim_{T \to \infty}\ {1 \over T}\   \sum^T_{t=0}\   \left( p_{it} S_{it} - E_{it} - C_{it} \right)
$$

We can convert this to a linear quadratic problem by taking

$$
u_{it} =
\begin{bmatrix}
    q_{it} \\
    p_{it}
\end{bmatrix}
\quad \text{and} \quad
x_t =
\begin{bmatrix}
    I_{1t} \\
    I_{2t} \\
    1
\end{bmatrix}
$$

Decision rules for quantity and price take the form $u_{it} = -F_i  x_t$.

The Markov perfect equilibrium of Judd’s model can be computed by filling in the matrices appropriately.

The exercise is to calculate these matrices and compute the following figures.

The first figure shows the dynamics of inventories for each firm when the parameters are

```{code-cell} julia
delta = 0.02
D = [-1 0.5;
     0.5 -1]
b = [25, 25]
c1 = c2 = [1, -2, 1]
e1 = e2 = [10, 10, 3]
```

```{figure} /_static/figures/judd_fig2.png
:width: 70%
```

Inventories trend to a common steady state.

If we increase the depreciation rate to $\delta = 0.05$, then we expect steady state inventories to fall.

This is indeed the case, as the next figure shows

```{figure} /_static/figures/judd_fig1.png
:width: 70%
```

## Solutions

### Exercise 1

First let's compute the duopoly MPE under the stated parameters

```{code-cell} julia
# parameters
a0 = 10.0
a1 = 2.0
beta = 0.96
gamma = 12.0

# in LQ form
A = I + zeros(3, 3)
B1 = [0.0, 1.0, 0.0]
B2 = [0.0, 0.0, 1.0]

R1 = [0.0 -a0/2.0 0.0;
      -a0/2.0 a1 a1/2.0;
      0.0 a1/2.0 0.0]

R2 = [0.0 0.0 -a0/2.0;
      0.0 0.0 a1/2.0;
      -a0/2.0 a1/2.0 a1]

Q1 = Q2 = gamma
S1 = S2 = W1 = W2 = M1 = M2 = 0.0

# solve for the Markov perfect equilibrium
F1, F2, P1, P2 = nnash(A, B1, B2, R1, R2, Q1, Q2, S1, S2, W1, W2, M1, M2,
                       beta = beta);
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test F1[2] ≈ 0.295124817744414
  @test F2[1] ≈ -0.6684661455442794
  @test P1[1, 2] ≈ -13.28370101134053
  @test P2[2, 1] ≈ 2.435873888234417
end
```

Now we evaluate the time path of industry output and prices given
initial condition $q_{10} = q_{20} = 1$

```{code-cell} julia
---
tags: [hide-output]
---
AF = A - B1 * F1 - B2 * F2
n = 20
x = zeros(3, n)
x[:, 1] = [1  1  1]
for t in 1:(n-1)
    x[:, t+1] = AF * x[:, t]
end
q1 = x[2, :]
q2 = x[3, :]
q = q1 + q2       # Total output, MPE
p = a0 .- a1 * q   # Price, MPE
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test p[3] ≈ 4.061490827306079
  @test q[3] ≈ 2.9692545863469606
end
```

Next let's have a look at the monopoly solution.

For the state and control we take

$$
x_t = q_t - \bar q
\quad \text{and} \quad
u_t = q_{t+1} - q_t
$$

To convert to an LQ problem we set

$$
R = a_1
\quad \text{and} \quad
Q = \gamma
$$

in the loss function $x_t' R x_t + u_t' Q u_t$, which is the negative of the payoff up to a constant when $\bar q = a_0 / (2 a_1)$, and

$$
A = B = 1
$$

in the law of motion $x_{t+1} = A x_t + B u_t$.

We solve for the optimal policy $u_t = - Fx_t$ and track the
resulting dynamics of $\{q_t\}$, starting at $q_0 = 2.0$.

```{code-cell} julia
---
tags: [hide-output]
---
R = a1
Q = gamma
A = B = 1
P, _, F = ared(sqrt(beta) * [A;;], sqrt(beta) * [B;;], Q, [R;;])  # as 1x1 matrices
q_bar = a0 / (2.0 * a1)
qm = zeros(n)
qm[1] = 2
x0 = qm[1]-q_bar
x = x0
for i in 2:n
    x = A * x - B * F[1] * x
    qm[i] = float(x) + q_bar
end
pm = a0 .- a1 * qm
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test pm[4] ≈ 5.318386130957389
  @test pm[12] ≈ 5.015048683853457
  @test pm[end] ≈ 5.000711283764278
  @test length(pm) == 20
  @test F[1] ≈ 0.31716142533659736  # canary: monopolist policy
end
```

Let's have a look at the different time paths

```{code-cell} julia
plt_q = plot(0:(n - 1), qm, color = :blue, lw = 2, alpha = 0.75,
             label = "monopolist output")
plot!(plt_q, 0:(n - 1), q, color = :green, lw = 2, alpha = 0.75,
      label = "MPE total output")
plot!(plt_q, xlabel = "time", ylabel = "output", ylim = (2, 4),
      legend = :topleft)

plt_p = plot(0:(n - 1), pm, color = :blue, lw = 2, alpha = 0.75,
             label = "monopolist price")
plot!(plt_p, 0:(n - 1), p, color = :green, lw = 2, alpha = 0.75,
      label = "MPE price")
plot!(plt_p, xlabel = "time", ylabel = "price", legend = :topright)

plot(plt_q, plt_p, layout = (2, 1), size = (700, 600))
```

### Exercise 2

We treat the case $\delta = 0.02$

```{code-cell} julia
delta = 0.02
D = [-1 0.5;
     0.5 -1]
b = [25, 25]
c1 = c2 = [1, -2, 1]
e1 = e2 = [10, 10, 3]
delta_1 = 1 - delta
```

Recalling that the control and state are

$$
u_{it} =
\begin{bmatrix}
    q_{it} \\
    p_{it}
\end{bmatrix}
\quad \text{and} \quad
x_t =
\begin{bmatrix}
    I_{1t} \\
    I_{2t} \\
    1
\end{bmatrix}
$$

we set up the matrices as follows, so that {eq}`orig-1` is the negative of the payoff:

```{code-cell} julia
# create matrices needed to compute the Nash feedback equilibrium
A = [delta_1 0 -delta_1*b[1];
     0 delta_1 -delta_1*b[2];
     0 0 1]

B1 = delta_1 * [1 -D[1, 1];
                0 -D[2, 1];
                0 0]
B2 = delta_1 * [0 -D[1, 2];
                1 -D[2, 2];
                0 0]

R1 = [0.5*c1[3] 0 0.5*c1[2];
      0 0 0;
      0.5*c1[2] 0 c1[1]+e1[1]]

R2 = [0 0 0;
      0 0.5*c2[3] 0.5*c2[2];
      0 0.5*c2[2] c2[1]+e2[1]]

Q1 = [0.5*e1[3] 0;
      0 -D[1, 1]]
Q2 = [0.5*e2[3] 0;
      0 -D[2, 2]]

S1 = zeros(2, 2)
S2 = copy(S1)

W1 = [0.0 0.0;
      0.0 0.0;
      0.5*e1[2] -b[1]/2.0]
W2 = [0.0 0.0;
      0.0 0.0;
      0.5*e2[2] -b[2]/2.0]

M1 = [0.0 0.0;
      0.0 -D[1, 2]/2.0]
M2 = copy(M1)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test M1 ≈ [0.0 0.0; 0.0 -0.25]
  @test M2 ≈ [0.0 0.0; 0.0 -0.25]
  @test Q1 ≈ [1.5 0.0; 0.0 1.0]
  @test Q2 ≈ [1.5 0.0; 0.0 1.0]
end
```

We can now compute the equilibrium using `nnash` with its default `beta = 1`, which gives the limit of the finite horizon policies without discounting

```{code-cell} julia
F1, F2, P1, P2 = nnash(A, B1, B2, R1, R2, Q1, Q2, S1, S2, W1, W2, M1, M2)

println("\nFirm 1's feedback rule:\n")
println(F1)

println("\nFirm 2's feedback rule:\n")
println(F2)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test F1[3] ≈ 0.02723606266195122
  @test F2[1] ≈ 0.027236062661951208
  @test P1[1, 2] ≈ 0.03907919510094898
  @test P2[2, 1] ≈ 0.03907919510094898
  @test P2[2, 3] ≈ -16.175157671662866
end
```

Now let's look at the dynamics of inventories, and reproduce the graph
corresponding to $\delta = 0.02$

```{code-cell} julia
AF = A - B1 * F1 - B2 * F2
n = 25
x = zeros(3, n)
x[:, 1] = [2 0 1]
for t in 1:(n - 1)
    x[:, t + 1] = AF * x[:, t]
end
I1 = x[1, :]
I2 = x[2, :]

plot(0:(n - 1), I1, color = :blue, lw = 2, alpha = 0.75,
     label = "inventories, firm 1")
plot!(0:(n - 1), I2, color = :green, lw = 2, alpha = 0.75,
      label = "inventories, firm 2")
plot!(title = L"\delta = 0.02")
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset begin
  @test I1[10] ≈ 1.2469115281955268
  @test I2[5] ≈ 1.2116937821313627
  @test AF[1, 2] ≈ 0.028667796322072864
end
```

