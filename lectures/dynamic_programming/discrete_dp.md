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

(discrete_dp)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# {index}`Discrete State Dynamic Programming <single: Discrete State Dynamic Programming>`

```{contents} Contents
:depth: 2
```

## Overview

In this lecture we discuss a family of dynamic programming problems with the following features:

1. a discrete state space and discrete choices (actions)
1. an infinite horizon
1. discounted rewards
1. Markov state transitions

We call such problems discrete dynamic programs, or discrete DPs.

Discrete DPs are the workhorses in much of modern quantitative economics, including

* monetary economics
* search and labor economics
* household savings and consumption theory
* investment theory
* asset pricing
* industrial organization, etc.

When a given model is not inherently discrete, it is common to replace it with a discretized version in order to use discrete DP techniques.

This lecture covers

* the theory of dynamic programming in a discrete setting, plus examples and
  applications
* a set of routines for solving discrete DPs

### How to Read this Lecture

We use dynamic programming in many applied lectures, such as

* The {doc}`shortest path lecture <../introduction_dynamics/short_path>`
* The {doc}`McCall search model lecture <../dynamic_programming/mccall_model>`
* The {doc}`optimal growth lecture <../dynamic_programming/optgrowth>`

The objective of this lecture is to provide a more systematic and theoretical treatment, including algorithms and implementation, while focusing on the discrete case.

### References

For background reading on dynamic programming and additional applications, see, for example,

* {cite}`Ljungqvist2012`
* {cite}`HernandezLermaLasserre1996`, section 3.5
* {cite}`puterman2005`
* {cite}`StokeyLucas1989`
* {cite}`Rust1996`
* {cite}`MirandaFackler2002`
* [EDTC](http://johnstachurski.net/edtc.html), chapter 5

(discrete_dps)=
## Discrete DPs

Loosely speaking, a discrete DP is a maximization problem with an objective
function of the form

```{math}
:label: dp_objective

\mathbb{E}
\sum_{t = 0}^{\infty} \beta^t r(s_t, a_t)
```

where

* $s_t$ is the state variable
* $a_t$ is the action
* $\beta$ is a discount factor
* $r(s_t, a_t)$ is interpreted as a current reward when the state is $s_t$ and the action chosen is $a_t$

Each pair $(s_t, a_t)$ pins down transition probabilities $Q(s_t, a_t, s_{t+1})$ for the next period state $s_{t+1}$.

Thus, actions influence not only current rewards but also the future time path of the state.

The essence of dynamic programming problems is to trade off current rewards
vs favorable positioning of the future state (modulo randomness).

Examples:

* consuming today vs saving and accumulating assets
* accepting a job offer today vs seeking a better one in the future
* exercising an option now vs waiting

### Policies

The most fruitful way to think about solutions to discrete DP problems is to compare *policies*.

In general, a policy is a randomized map from past actions and states to
current action.

In the setting formalized below, it suffices to consider so-called *stationary Markov policies*, which consider only the current state.

In particular, a stationary Markov policy is a map $\sigma$ from states to actions

* $a_t = \sigma(s_t)$ indicates that $a_t$ is the action to be taken in state $s_t$

It is known that, for any arbitrary policy, there exists a stationary Markov policy that dominates it at least weakly.

* See section 5.5 of {cite}`puterman2005` for discussion and proofs.

In what follows, stationary Markov policies are referred to simply as policies.

The aim is to find an optimal policy, in the sense of one that maximizes {eq}`dp_objective`.

Let's now step through these ideas more carefully.

### Formal definition

Formally, a discrete dynamic program consists of the following components:

1. A finite set of *states* $S = \{0, \ldots, n-1\}$
1. A finite set of *feasible actions* $A(s)$ for each state $s \in S$, and a corresponding set of *feasible state-action pairs*
   
   $$
   \mathit{SA} := \{(s, a) \mid s \in S, \; a \in A(s)\}
   $$
   
1. A *reward function* $r\colon \mathit{SA} \to \mathbb{R}$
1. A *transition probability function* $Q\colon \mathit{SA} \to \Delta(S)$, where $\Delta(S)$ is the set of probability distributions over $S$
1. A *discount factor* $\beta \in [0, 1)$

We also use the notation $A := \bigcup_{s \in S} A(s) = \{0, \ldots, m-1\}$ and call this set the *action space*.

A *policy* is a function $\sigma\colon S \to A$.

A policy is called *feasible* if it satisfies $\sigma(s) \in A(s)$ for all $s \in S$.

Denote the set of all feasible policies by $\Sigma$.

If a decision maker uses  a policy $\sigma \in \Sigma$, then

* the current reward at time $t$ is $r(s_t, \sigma(s_t))$
* the probability that $s_{t+1} = s'$ is $Q(s_t, \sigma(s_t), s')$

For each $\sigma \in \Sigma$, define

* $r_{\sigma}$ by $r_{\sigma}(s) := r(s, \sigma(s))$
* $Q_{\sigma}$ by $Q_{\sigma}(s, s') := Q(s, \sigma(s), s')$

Notice that $Q_\sigma$ is a {ref}`stochastic matrix <finite_dp_stoch_mat>` on $S$.

It gives transition probabilities of the *controlled chain* when we follow policy $\sigma$.

If we think of $r_\sigma$ as a column vector, then so is $Q_\sigma^t r_\sigma$, and the $s$-th row of the latter has the interpretation

```{math}
:label: ddp_expec

(Q_\sigma^t r_\sigma)(s) = \mathbb E [ r(s_t, \sigma(s_t)) \mid s_0 = s ]
\quad \text{when } \{s_t\} \sim Q_\sigma
```

Comments

* $\{s_t\} \sim Q_\sigma$ means that the state is generated by stochastic matrix $Q_\sigma$
* See {ref}`this discussion <finite_mc_expec>` on computing expectations of Markov chains for an explanation of the expression in {eq}`ddp_expec`

Notice that we're not really distinguishing between functions from $S$ to $\mathbb R$ and vectors in $\mathbb R^n$.

This is natural because they are in one to one correspondence.

### Value and Optimality

Let $v_{\sigma}(s)$ denote the discounted sum of expected reward flows from policy $\sigma$
when the initial state is $s$.

To calculate this quantity we pass the expectation through the sum in
{eq}`dp_objective` and use {eq}`ddp_expec` to get

$$
v_{\sigma}(s) = \sum_{t=0}^{\infty} \beta^t (Q_{\sigma}^t r_{\sigma})(s)
\qquad (s \in S)
$$

This function is called the *policy value function* for the policy $\sigma$.

The *optimal value function*, or simply *value function*, is the function $v^*\colon S \to \mathbb{R}$ defined by

$$
v^*(s) = \max_{\sigma \in \Sigma} v_{\sigma}(s)
\qquad (s \in S)
$$

(We can use max rather than sup here because the domain is a finite set)

A policy $\sigma \in \Sigma$ is called *optimal* if $v_{\sigma}(s) = v^*(s)$ for all $s \in S$.

Given any $w \colon S \to \mathbb R$, a policy $\sigma \in \Sigma$ is called $w$-greedy if

$$
\sigma(s) \in \operatorname*{arg\,max}_{a \in A(s)}
\left\{
    r(s, a) +
    \beta \sum_{s' \in S} w(s') Q(s, a, s')
\right\}
\qquad (s \in S)
$$

As discussed in detail below, optimal policies are precisely those that are $v^*$-greedy.

### Two Operators

It is useful to define the following operators:

- The *Bellman operator* $T\colon \mathbb{R}^S \to \mathbb{R}^S$
  is defined by

$$
(T v)(s) = \max_{a \in A(s)}
\left\{
    r(s, a) + \beta \sum_{s' \in S} v(s') Q(s, a, s')
\right\}
\qquad (s \in S)
$$

- For any policy function $\sigma \in \Sigma$, the operator $T_{\sigma}\colon \mathbb{R}^S \to \mathbb{R}^S$ is defined by

$$
(T_{\sigma} v)(s) = r(s, \sigma(s)) +
    \beta \sum_{s' \in S} v(s') Q(s, \sigma(s), s')
\qquad (s \in S)
$$

This can be written more succinctly in operator notation as

$$
T_{\sigma} v = r_{\sigma} + \beta Q_{\sigma} v
$$

The two operators are both monotone

* $v \leq w$  implies $Tv \leq Tw$ pointwise on $S$, and
  similarly for $T_\sigma$

They are also contraction mappings with modulus $\beta$

* $\lVert Tv - Tw \rVert \leq \beta \lVert v - w \rVert$ and similarly for $T_\sigma$, where $\lVert \cdot\rVert$ is the max norm

For any policy $\sigma$, its value $v_{\sigma}$ is the unique fixed point of $T_{\sigma}$.

For proofs of these results and those in the next section, see, for example, [EDTC](http://johnstachurski.net/edtc.html), chapter 10.

### The Bellman Equation and the Principle of Optimality

The main principle of the theory of dynamic programming is that

- the optimal value function $v^*$ is a unique solution to the *Bellman equation*,
  
  $$
  v(s) = \max_{a \in A(s)} \left\{ r(s, a) + \beta \sum_{s' \in S} v(s') Q(s, a, s') \right\} \qquad (s \in S),
  $$
  or in other words, $v^*$ is the unique fixed point of $T$, and
- $\sigma^*$ is an optimal policy function if and only if it is $v^*$-greedy

By the definition of greedy policies given above, this means that

$$
\sigma^*(s) \in \operatorname*{arg\,max}_{a \in A(s)}
    \left\{
    r(s, a) + \beta \sum_{s' \in S} v^*(s') Q(s, a, s')
    \right\}
\qquad (s \in S)
$$

## Solving Discrete DPs

Now that the theory has been set out, let's turn to solution methods.

Below we write code for solving discrete DPs, adapted from [ddp.jl](https://github.com/QuantEcon/QuantEcon.jl/blob/master/src/markov/ddp.jl) in QuantEcon.jl.

It implements the three most important solution methods for discrete dynamic programs, namely

- value function iteration
- policy function iteration
- modified policy function iteration

Let's briefly review these algorithms and their implementation.

### Value Function Iteration

Perhaps the most familiar method for solving all manner of dynamic programs is value function iteration.

This algorithm uses the fact that the Bellman operator $T$ is a contraction mapping with fixed point $v^*$.

Hence, iterative application of $T$ to any initial function $v^0 \colon S \to \mathbb R$ converges to $v^*$.

The details of the algorithm can be found in {ref}`the appendix <ddp_algorithms>`.

### Policy Function Iteration

This routine, also known as Howard's policy improvement algorithm, exploits more closely the particular structure of a discrete DP problem.

Each iteration consists of

1. A policy evaluation step that computes the value $v_{\sigma}$ of a policy $\sigma$ by solving the linear equation $v = T_{\sigma} v$.
1. A policy improvement step that computes a $v_{\sigma}$-greedy policy.

In the current setting policy iteration computes an exact optimal policy in finitely many iterations.

* See theorem 10.2.6 of [EDTC](http://johnstachurski.net/edtc.html) for a proof

The details of the algorithm can be found in {ref}`the appendix <ddp_algorithms>`.

### Modified Policy Function Iteration

Modified policy iteration replaces the policy evaluation step in policy iteration with "partial policy evaluation".

The latter computes an approximation to the value of a policy $\sigma$ by iterating $T_{\sigma}$ for a specified number of times.

This approach can be useful when the state space is very large and the linear system in the policy evaluation step of policy iteration is correspondingly difficult to solve.

The details of the algorithm can be found in {ref}`the appendix <ddp_algorithms>`.

(ddp_eg_gm)=
## Example: A Growth Model

Let's consider a simple consumption-saving model.

A single household either consumes or stores its own output of a single consumption good.

The household starts each period with current stock $s$.

Next, the household chooses a quantity $a$ to store and consumes $c = s - a$

* Storage is limited by a global upper bound $M$
* Flow utility is $u(c) = c^{\alpha}$

Output is drawn from a discrete uniform distribution on $\{0, \ldots, B\}$.

The next period stock is therefore

$$
s' = a + U
\quad \text{where} \quad
U \sim U[0, \ldots, B]
$$

The discount factor is $\beta \in [0, 1)$.

### Discrete DP Representation

We want to represent this model in the format of a discrete dynamic program.

To this end, we take

* the state variable to be the stock $s$
* the state space to be $S = \{0, \ldots, M + B\}$
    * hence $n = M + B + 1$
* the action to be the storage quantity $a$
* the set of feasible actions at $s$ to be $A(s) = \{0, \ldots, \min\{s, M\}\}$
    * hence $A = \{0, \ldots, M\}$ and $m = M + 1$
* the reward function to be $r(s, a) = u(s - a)$
* the transition probabilities to be

```{math}
:label: ddp_def_ogq

Q(s, a, s')
:=
\begin{cases}
    \frac{1}{B + 1} & \text{if } a \leq s' \leq a + B
    \\
     0 & \text{ otherwise}
\end{cases}
```

### Defining the Discrete DP in Code

To set up this problem in code we use the following objects

1. An $n \times m$ reward array $R$
1. An $n \times m \times n$ transition probability array $Q$
1. A discount factor $\beta$

For $R$ we set $R[s, a] = u(s - a)$ if $a \leq s$ and $-\infty$ otherwise.

For $Q$ we follow the rule in {eq}`ddp_def_ogq`.

Note:

* The feasibility constraint is embedded into $R$ by setting $R[s, a] = -\infty$ for $a \notin A(s)$.
* Probability distributions for $(s, a)$ with $a \notin A(s)$ can be arbitrary.

The following code sets up these objects for us.


```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["BenchmarkTools", "LaTeXStrings", "Plots"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using BenchmarkTools, LaTeXStrings, LinearAlgebra, Plots, SparseArrays
```

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
```

```{code-cell} julia
simple_og(; B = 10, M = 5, alpha = 0.5, beta = 0.9) = (; B, M, alpha, beta)

function transition_matrices(g)
    (; B, M, alpha, beta) = g
    u(c) = c^alpha
    n = B + M + 1
    m = M + 1

    R = zeros(n, m)
    Q = zeros(n, m, n)

    for a in 0:M
        Q[:, a + 1, (a:(a + B)) .+ 1] .= 1 / (B + 1)
        for s in 0:(B + M)
            R[s + 1, a + 1] = (a <= s ? u(s - a) : -Inf)
        end
    end

    return (; Q, R)
end
```

Let's run this code and create an instance of `simple_og`

```{code-cell} julia
g = simple_og();
Q, R = transition_matrices(g);
```

In case the preceding code was too concise, we can see a more verbose form

```{code-cell} julia
---
tags: [output_scroll]
---
function verbose_matrices(g)
    (;B, M, alpha, beta) = g
    u(c) = c^alpha

    #Matrix dimensions. The +1 is due to the 0 state.
    n = B + M + 1
    m = M + 1

    R = fill(-Inf, n, m) #Start assuming nothing is feasible
    Q = zeros(n,m,n) #Assume 0 by default

    #Create the R matrix
    #Note: indexing into matrix complicated since Julia starts indexing at 1 instead of 0
    #but the state s and choice a can be 0
    for a in 0:M
         for s in 0:(B + M)
            if a <= s #i.e. if feasible
                R[s + 1, a + 1] = u(s - a)
            end
        end
    end

    #Create the Q multi-array
    for s in 0:(B+M) #For each state
        for a in 0:M #For each action
            for sp in 0:(B+M) #For each state next period
                if( sp >= a && sp <= a + B) # The support of all realizations
                    Q[s + 1, a + 1, sp + 1] = 1 / (B + 1) # Same prob of all
                end
            end
            @assert sum(Q[s + 1, a + 1, :]) ≈ 1 #Optional check that matrix is stochastic
         end
    end
return (;Q,R)
end
```

Our solvers work with a list of state-action pairs, where pair `i` has state `s_indices[i]`, action `a_indices[i]`, reward `R[i]` and transition probabilities `Q[i, :]`.

Listing all $n \times m$ pairs only requires reshaping the arrays above, and we collect everything in a named tuple

```{code-cell} julia
n, m = size(R)
ddp = (; R = vec(R), Q = reshape(Q, n * m, n), beta = g.beta,
       s_indices = repeat(1:n, m), a_indices = repeat(1:m, inner = n));
```

The following function applies the Bellman operator $T$ to `v`.

Along with $Tv$, it returns the $v$-greedy policy `sigma` and the index `idx[s]` of the maximizing pair in each state `s`, so that `R[idx]` is $r_{\sigma}$ and `Q[idx, :]` is $Q_{\sigma}$.

```{code-cell} julia
function bellman_operator(ddp, v; vals = similar(ddp.R))
    (; R, Q, beta, s_indices, a_indices) = ddp
    mul!(vals, Q, v)
    vals .= R .+ beta .* vals  # value of each state-action pair

    # maximize over the pairs belonging to each state
    Tv = fill(-Inf, length(v))
    idx = zeros(Int, length(v))
    for i in eachindex(vals)
        s = s_indices[i]
        if vals[i] > Tv[s]
            Tv[s] = vals[i]
            idx[s] = i
        end
    end
    return (; v = Tv, sigma = a_indices[idx], idx)
end
```

The three solution methods follow the steps listed in {ref}`the appendix <ddp_algorithms>`, with ties between maximizing actions going to the first one.

Value and policy iteration start from $v^0(s) = \max_{a \in A(s)} r(s, a)$, while modified policy iteration starts from the constant $\min_{(s, a) \in \mathit{SA}} r(s, a) / (1 - \beta)$, which ensures that $T v^0 \geq v^0$.

```{code-cell} julia
function value_iteration(ddp; epsilon = 1e-3, maxiters = 250)
    (; R, Q, beta) = ddp
    vals = similar(R)
    v = bellman_operator(ddp, zeros(size(Q, 2)); vals).v  # max_a r(s, a)
    for i in 1:maxiters
        v_old = v
        v = bellman_operator(ddp, v_old; vals).v
        if norm(v - v_old, Inf) < epsilon * (1 - beta) / (2 * beta)
            (; sigma, idx) = bellman_operator(ddp, v; vals)
            return (; v, sigma, num_iter = i, Q_sigma = Q[idx, :])
        end
    end
    error("Failed to converge")
end

function policy_iteration(ddp; maxiters = 250)
    (; R, Q, beta) = ddp
    vals = similar(R)
    Q_t = copy(Q')  # selecting columns of a sparse matrix is faster than rows
    v = bellman_operator(ddp, zeros(size(Q, 2)); vals).v  # max_a r(s, a)
    (; sigma, idx) = bellman_operator(ddp, v; vals)
    for i in 1:maxiters
        sigma_old = sigma
        Q_sigma = copy(Q_t[:, idx]')
        v = (I - beta * Q_sigma) \ R[idx]
        (; sigma, idx) = bellman_operator(ddp, v; vals)
        if sigma == sigma_old
            return (; v, sigma, num_iter = i, Q_sigma)
        end
    end
    error("Failed to converge")
end

function modified_policy_iteration(ddp; epsilon = 1e-3, k = 20, maxiters = 250)
    (; R, Q, beta) = ddp
    vals = similar(R)
    Q_t = copy(Q')  # selecting columns of a sparse matrix is faster than rows
    v = fill(minimum(R[R .> -Inf]) / (1 - beta), size(Q, 2))
    for i in 1:maxiters
        v_old = v
        (; v, sigma, idx) = bellman_operator(ddp, v_old; vals)
        R_sigma = R[idx]
        Q_sigma = copy(Q_t[:, idx]')
        lb, ub = extrema(v - v_old)
        if ub - lb < epsilon * (1 - beta) / beta
            v = v .+ beta / (1 - beta) * (lb + ub) / 2
            return (; v, sigma, num_iter = i, Q_sigma)
        end
        for _ in 1:k
            v = R_sigma + beta * (Q_sigma * v)
        end
    end
    error("Failed to converge")
end
```

Now we can solve `ddp` as follows

```{code-cell} julia
results = policy_iteration(ddp)
```

Let's see what we've got here

```{code-cell} julia
keys(results)
```

The most important attributes are `v`, the value function, and `sigma`, the optimal policy

```{code-cell} julia
results.v
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Value Function Tests" begin
    @test results.v[2] ≈ 20.017402216959912
    @test results.v[4] ≈ 20.749453024528787
    @test results.v[end] ≈ 23.277617618874903 # Also an implicit length check
end
```

```{code-cell} julia
results.sigma .- 1
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Optimal Policy Tests" begin
    @test results.sigma .- 1 == [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 5, 5, 5, 5]
end
```

Here 1 is subtracted from results.sigma because we added 1 to each state and action to create valid indices.

Since we've used policy iteration, these results are exact, and the function raises an error if it hits the iteration bound `maxiters`.

Let's see how many iterations were needed

```{code-cell} julia
results.num_iter
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Iteration Tests" begin
    @test results.num_iter == 3
end
```

In this case we converged in only 3 iterations.

Another interesting object is `results.Q_sigma`, which is the transition matrix $Q_{\sigma^*}$ of the controlled chain, where $\sigma^*$ is the optimal policy.

In other words, it gives the dynamics of the state when the agent follows the optimal policy.

Since this object is a stochastic matrix, we can compute its stationary distribution with the function `stationary_distributions` from {doc}`this lecture <../introduction_dynamics/finite_markov>`

```{code-cell} julia
function stationary_distributions(P)
    ev = eigen(Matrix{Float64}(P'))
    idxs = findall(x -> isapprox(x, 1), ev.values)
    dists = Vector{Vector{Float64}}()
    for idx in idxs
        v = real.(ev.vectors[:, idx])
        push!(dists, vec(v ./ sum(v)))
    end
    return dists
end

stationary_distributions(results.Q_sigma)[1]
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Stationary Distributions Test" begin
    @test stationary_distributions(results.Q_sigma)[1][10] ≈ 0.09090909090909091
    @test stationary_distributions(results.Q_sigma)[1][14] ≈ 0.033169533169533166
    @test stationary_distributions(results.Q_sigma)[1][5] ≈ 0.08095823095823096 # canary
end
```

Here's the same information in a bar graph

```{figure} /_static/figures/finite_dp_simple_og.png
:width: 80%
```

What happens if the agent is more patient?

```{code-cell} julia
g_2 = simple_og(; beta = 0.99);
Q_2, R_2 = transition_matrices(g_2);

ddp_2 = (; ddp..., R = vec(R_2), Q = reshape(Q_2, n * m, n), beta = g_2.beta)

results_2 = policy_iteration(ddp_2)

std_2 = stationary_distributions(results_2.Q_sigma)[1]
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Patience Shock Tests" begin
    @test std_2[3] ≈ 0.031477880408361684
    @test results_2.v[end] ≈ 219.71447857378442 # canary
end
```

```{code-cell} julia
bar(std_2, label = "stationary dist")
```

We can see the rightward shift in probability mass.

### State-Action Pair Formulation

The list of state-action pairs above includes the infeasible ones, which have reward $-\infty$.

Alternatively, we can list only the feasible pairs and construct the arrays directly.

One of the advantages of this alternative set up is that it permits use of a sparse matrix for `Q`.

(An example of using sparse matrices is given in the exercises below)

The problem is again a named tuple `(; R, Q, beta, s_indices, a_indices)` where

* `s_indices` and `a_indices` are arrays of equal length `L` enumerating all feasible state-action pairs
* `R` is an array of length `L` giving corresponding rewards
* `Q` is an `L x n` transition probability array

Here's how we could set up these objects for the preceding example

```{code-cell} julia
B = 10
M = 5
alpha = 0.5
beta = 0.9
u(c) = c^alpha
n = B + M + 1
m = M + 1

s_indices = Int64[]
a_indices = Int64[]
Q = zeros(0, n)
R = zeros(0)

b = 1 / (B + 1)

for s in 0:(M + B)
    for a in 0:min(M, s)
        s_indices = [s_indices; s + 1]
        a_indices = [a_indices; a + 1]
        q = zeros(1, n)
        q[(a + 1):((a + B) + 1)] .= b
        Q = [Q; q]
        R = [R; u(s - a)]
    end
end

ddp = (; R, Q, beta, s_indices, a_indices);
results = policy_iteration(ddp)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "State-Action Pair Tests" begin
    @test results.v[4] ≈ 20.749453024528787
    @test results.sigma == [1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 6]
end
```

## Exercises

In the {doc}`stochastic optimal growth lecture <../dynamic_programming/optgrowth>`, we solve a
{ref}`benchmark model <benchmark_growth_mod>` that has an analytical solution to check we could replicate it numerically.

The exercise is to replicate this solution using the discrete DP methods above.

## Solutions

These were written jointly by Max Huber and Daisuke Oyama.

### Setup

Details of the model can be found in {doc}`the
lecture <optgrowth>`. As in the lecture,
we let $f(k) = k^{\alpha}$ with $\alpha = 0.65$,
$u(c) = \log c$, and $\beta = 0.95$.

```{code-cell} julia
alpha = 0.65
f(k) = k .^ alpha
u_log(x) = log(x)
beta = 0.95
```

Here we want to solve a finite state version of the continuous state
model above. We discretize the state space into a grid of size
`grid_size = 500`, from $10^{-6}$ to `grid_max=2`.

```{code-cell} julia
grid_max = 2
grid_size = 500
grid = range(1e-6, grid_max, length = grid_size)
```

We choose the action to be the amount of capital to save for the next
period (the state is the capital stock at the beginning of the period).
Thus the state indices and the action indices are both `1`, ...,
`grid_size`. Action (indexed by) `a` is feasible at state (indexed
by) `s` if and only if `grid[a] < f(grid[s])` (zero consumption is
not allowed because of the log utility).

Thus the Bellman equation is:

$$
v(k) = \max_{0 < k' < f(k)} u(f(k) - k') + \beta v(k'),
$$

where $k^{\prime}$ is the capital stock in the next period.

The transition probability array `Q` will be highly sparse (in fact it
is degenerate as the model is deterministic), so we formulate the
problem with state-action pairs, to represent `Q` in sparse matrix
format.

We first construct indices for state-action pairs:

```{code-cell} julia
C = f.(grid) .- grid'
coord = repeat(collect(1:grid_size), 1, grid_size) #coordinate matrix
s_indices = coord[C .> 0]
a_indices = transpose(coord)[C .> 0]
L = length(a_indices)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "SAP Tests 2" begin
    @test L == 118841
    @test a_indices[14] == 1
end
```

Now let's set up $R$ and $Q$

```{code-cell} julia
R = u_log.(C[C .> 0]);
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "R Tests" begin
    @test R[4] ≈ -2.873514275079717
    @test length(R) == 118841
end
```

```{code-cell} julia
Q = spzeros(L, grid_size)

for i in 1:L
    Q[i, a_indices[i]] = 1
end
```

We're now in a position to define the discrete DP
corresponding to the growth model.

```{code-cell} julia
ddp = (; R, Q, beta, s_indices, a_indices);
```

### Solving the Model

```{code-cell} julia
results = policy_iteration(ddp)
v, sigma, num_iter = results.v, results.sigma, results.num_iter
num_iter
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Results Test" begin
    @test v[4] ≈ -42.30138186736594
    @test sigma[4] == 10
    @test num_iter <= 10
end
```

Let us compare the solution of the discrete model with the exact
solution of the original continuous model. Here's the exact solution:

```{code-cell} julia
c = f(grid) - grid[sigma]

ab = alpha * beta
c1 = (log(1 - alpha * beta) +
      log(alpha * beta) * alpha * beta / (1 - alpha * beta)) /
     (1 - beta)
c2 = alpha / (1 - alpha * beta)

v_star(k) = c1 + c2 * log(k)
c_star(k) = (1 - alpha * beta) * k .^ alpha
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Comparison Tests" begin
    @test c2 ≈ 1.699346405228758
    @test c_star(c2) ≈ 0.5399016884304844
    @test ab ≈ 0.6174999999999999
end
```

Let's plot the value functions.

```{code-cell} julia
plot(grid, [v v_star.(grid)], ylim = (-40, -32), lw = 2,
     label = ["discrete" "continuous"])
```

They are barely distinguishable (although you can see the difference if
you zoom).

Now let's look at the discrete and exact policy functions for
consumption.

```{code-cell} julia
plot(grid, [c c_star.(grid)], lw = 2, label = ["discrete" "continuous"],
     legend = :topleft)
```

These functions are again close, although some difference is visible and
becomes more obvious as you zoom. Here are some statistics:

```{code-cell} julia
maximum(abs(x - v_star(y)) for (x, y) in zip(v, grid))
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Error Tests" begin
    @test maximum(abs(x - v_star(y)) for (x, y) in zip(v, grid)) ≈ 121.49819147053378
end
```

This is a big error, but most of the error occurs at the lowest
gridpoint. Otherwise the fit is reasonable:

```{code-cell} julia
maximum(abs(v[idx] - v_star(grid[idx])) for idx in 2:lastindex(v))
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Truncated Error Tests" begin
    @test maximum(abs(v[idx] - v_star(grid[idx])) for idx in 2:lastindex(v)) ≈ 0.012681735127500815
end
```

The value function is monotone, as expected:

```{code-cell} julia
all(x -> x >= 0, diff(v))
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Monotonicity Test" begin
    @test all(x -> x >= 0, diff(v))
    @test v[end] ≈ -33.6080334907116 # canary: depends on full grid solution
    @test sigma[250] == 155 # canary: mid-grid policy check
end
```

### Comparison of the solution methods

Let's try different solution methods. The results below show that policy
function iteration and modified policy function iteration are much
faster than value function iteration.

```{code-cell} julia
results = policy_iteration(ddp)
@benchmark policy_iteration($ddp)
```

```{code-cell} julia
res1 = value_iteration(ddp; maxiters = 500, epsilon = 1e-4)
@benchmark value_iteration($ddp; maxiters = 500, epsilon = 1e-4)
```

```{code-cell} julia
res1.num_iter
```

```{code-cell} julia
sigma == res1.sigma
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Equivalence Test" begin
    @test sigma == res1.sigma
    @test res1.num_iter == 294
    @test res1.v[250] ≈ -34.78936888602684 # canary
end
```

```{code-cell} julia
res2 = modified_policy_iteration(ddp; maxiters = 500, epsilon = 1e-4)
@benchmark modified_policy_iteration($ddp; maxiters = 500, epsilon = 1e-4)
```

```{code-cell} julia
res2.num_iter
```

```{code-cell} julia
sigma == res2.sigma
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Other Equivalence Test" begin
    @test sigma == res2.sigma
    @test res2.num_iter == 16
    @test res2.v[250] ≈ -34.78939851310221 # canary
end
```

### Replication of the figures

Let's visualize convergence of value function iteration, as in the
lecture.

```{code-cell} julia
w_init = 5log.(grid) .- 25  # Initial condition
n = 50

ws = []
colors = []
w = w_init
for i in 0:(n - 1)
    w = bellman_operator(ddp, w).v
    push!(ws, w)
    push!(colors, RGBA(0, 0, 0, i / n))
end

plot(grid,
     w_init,
     ylims = (-40, -20),
     lw = 2,
     xlims = extrema(grid),
     label = "initial condition")

plot!(grid, ws, label = "", color = reshape(colors, 1, length(colors)), lw = 2)
plot!(grid, v_star.(grid), label = "true value function", color = :red, lw = 2)
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Plots Test" begin
    @test ws[4][5] ≈ -37.93858578025213
    @test v_star.(grid)[4] ≈ -42.29801689484901
end
```

We next plot the consumption policies along the value iteration. First
we write a function to generate and record the policies at given
stages of iteration.

```{code-cell} julia
function compute_policies(n_vals...)
    c_policies = []
    w = w_init
    for n in 1:maximum(n_vals)
        w = bellman_operator(ddp, w).v
        if n in n_vals
            sigma = bellman_operator(ddp, w).sigma
            c_policy = f(grid) - grid[sigma]
            push!(c_policies, c_policy)
        end
    end
    return c_policies
end
```

Now let's generate the plots.

```{code-cell} julia
true_c = c_star.(grid)
c_policies = compute_policies(2, 4, 6)
plot_vecs = [c_policies[1] c_policies[2] c_policies[3] true_c true_c true_c]
l1 = "approximate optimal policy"
l2 = "optimal consumption policy"
labels = [l1 l1 l1 l2 l2 l2]
plot(grid,
     plot_vecs,
     xlim = (0, 2),
     ylim = (0, 1),
     layout = (3, 1),
     lw = 2,
     label = labels,
     size = (600, 800),
     title = ["2 iterations" "4 iterations" "6 iterations"])
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "New Tests" begin
    @test true_c[5] ≈ 0.026055057901168556
    @test c_policies[1][5] ≈ 0.016012616069698123
    @test c_policies[2][5] ≈ 0.02402864412581035
    @test c_policies[3][5] ≈ 0.02402864412581035
end
```

### Dynamics of the capital stock

Finally, as in {ref}`Exercise 1 of the optimal growth lecture <og_ex1>`, let us
plot the trajectories of the capital stock for three different discount
factors, $0.9$, $0.94$, and $0.98$, with initial
condition $k_0 = 0.1$.

Since the model is deterministic, the path follows from applying the optimal policy repeatedly.

```{code-cell} julia
discount_factors = (0.9, 0.94, 0.98)
k_init = 0.1

k_init_ind = findfirst(collect(grid) .>= k_init)

sample_size = 25

k_paths = []
labels = []

for beta in discount_factors
    res0 = policy_iteration((; R, Q, beta, s_indices, a_indices))
    k_path_ind = fill(k_init_ind, sample_size)
    for t in 1:(sample_size - 1)
        k_path_ind[t + 1] = res0.sigma[k_path_ind[t]]
    end
    k_path = grid[k_path_ind]
    push!(k_paths, k_path)
    push!(labels, L"\beta = %$beta")
end

plot(k_paths,
     xlabel = "time",
     ylabel = "capital",
     ylim = (0.1, 0.3),
     lw = 2,
     markershape = :circle,
     label = reshape(labels, 1, length(labels)))
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "Final Tests" begin
    @test k_init_ind == 26
    @test k_paths[3][2] ≈ 0.14428950501002005
    @test k_paths[2][5] ≈ 0.20841772945891784
    @test k_paths[1][7] ≈ 0.20440971543086173
end
```

(ddp_algorithms)=
## Appendix: Algorithms

This appendix covers the details of the solution algorithms implemented above.

We will make use of the following notions of approximate optimality:

* For $\varepsilon > 0$, $v$ is called an  $\varepsilon$-approximation of $v^*$ if $\lVert v - v^*\rVert < \varepsilon$
* A policy $\sigma \in \Sigma$ is called $\varepsilon$-optimal if $v_{\sigma}$ is an $\varepsilon$-approximation of $v^*$

### Value Iteration

The function `value_iteration` implements value function iteration as
follows

1. Choose any $v^0 \in \mathbb{R}^n$, and specify $\varepsilon > 0$; set $i = 0$.
1. Compute $v^{i+1} = T v^i$.
1. If $\lVert v^{i+1} - v^i\rVert <  [(1 - \beta) / (2\beta)] \varepsilon$,
   then go to step 4; otherwise, set $i = i + 1$ and go to step 2.
1. Compute a $v^{i+1}$-greedy policy $\sigma$, and return $v^{i+1}$ and $\sigma$.

Given $\varepsilon > 0$, the value iteration algorithm

* terminates in a finite number of iterations
* returns an $\varepsilon/2$-approximation of the optimal value function and an $\varepsilon$-optimal policy function

(While not explicit, in the actual implementation each algorithm
raises an error if it has not converged after `maxiters` iterations)

### Policy Iteration

The function `policy_iteration` runs as follows

1. Choose any $v^0 \in \mathbb{R}^n$ and compute a $v^0$-greedy policy $\sigma^0$; set $i = 0$.
1. Compute the value $v_{\sigma^i}$ by solving
   the equation $v = T_{\sigma^i} v$.
1. Compute a $v_{\sigma^i}$-greedy policy
   $\sigma^{i+1}$, with ties going to the first maximizing action.
1. If $\sigma^{i+1} = \sigma^i$, then return $v_{\sigma^i}$
   and $\sigma^{i+1}$; otherwise, set $i = i + 1$ and go to
   step 2.

The policy iteration algorithm terminates in a finite number of
iterations.

It returns an optimal value function and an optimal policy function.

### Modified Policy Iteration

The function `modified_policy_iteration` runs as follows:

1. Choose any $v^0 \in \mathbb{R}^n$, and specify $\varepsilon > 0$ and $k \geq 0$; set $i = 0$.
1. Compute a $v^i$-greedy policy $\sigma^{i+1}$.
1. Compute $u = T v^i$ ($= T_{\sigma^{i+1}} v^i$). If $\mathrm{span}(u - v^i) < [(1 - \beta) / \beta] \varepsilon$, then go to step 5; otherwise go to step 4.
    * Span is defined by $\mathrm{span}(z) = \max(z) - \min(z)$
1. Compute $v^{i+1} = (T_{\sigma^{i+1}})^k u$ ($= (T_{\sigma^{i+1}})^{k+1} v^i$); set $i = i + 1$ and go to step 2.
1. Return $v = u + [\beta / (1 - \beta)] [(\min(u - v^i) + \max(u - v^i)) / 2] \mathbf{1}$ and $\sigma^{i+1}$.

Given $\varepsilon > 0$, provided that $v^0$ is such that
$T v^0 \geq v^0$, the modified policy iteration algorithm
terminates in a finite number of iterations.

It returns an $\varepsilon/2$-approximation of the optimal value function and an $\varepsilon$-optimal policy function.

