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

(diff_perturbations)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Differentiable Perturbations

```{index} single: Differentiable Perturbations
```

```{contents} Contents
:depth: 2
```

## Overview

We often approximate nonlinear macroeconomic models by linearizing or log-linearizing their equilibrium conditions around a nonstochastic steady state.
We will solve the resulting system in Julia and use {doc}`Automatic Differentiation <../more_julia/auto_differentiation>` to differentiate its impulse responses.

We use the canonical form in {cite}`schmittgrohe2004` and solve the linearized model with the generalized Schur method in {cite}`klein2000`.
Dynare provides a more comprehensive system for solving and estimating these models {cite}`juillard1996dynare,barillas2010practicing`.
Under [Dynare's default timing convention](https://www.dynare.org/manual/the-model-file.html#predetermined_variables), capital used in production at date $t$ is `k(-1)`. Here we write it as $k_t$.

We use the canonical real business cycle (RBC) model to illustrate a simplified version of the approach in {cite}`dssm`.
Given observations of consumption and output, we will compute two log posterior gradients.
First, we integrate out the productivity shocks with the Kalman filter from {ref}`Differentiable Filters <diff_kalman_filter>` and differentiate the marginal log posterior for the parameters.
Then we differentiate the joint log posterior with respect to both the parameters and the entire sequence of shocks.
We implement {ref}`Hamiltonian Monte Carlo (HMC) <hmc-sampling>` to show how a gradient-based sampler uses these derivatives.

```{code-cell} julia
---
tags: [remove-output]
---
using Pkg; pkgs = ["DifferentiationInterface", "Distributions", "Enzyme", "ForwardDiff", "LaTeXStrings", "MatrixEquationsAD", "Plots"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LaTeXStrings, LinearAlgebra, Plots, Random
using Distributions: Beta, Gamma, Normal, Truncated, logpdf, truncated
using MatrixEquationsAD: klein_map
using DifferentiationInterface: AutoEnzyme, AutoForwardDiff, Constant, jacobian,
                                prepare_gradient, value_and_gradient
import Enzyme, ForwardDiff
```

## First-Order Perturbation

Let $x_t \in \mathbb R^{n_x}$ denote the states, $y_t \in \mathbb R^{n_y}$ the controls, and $p$ the parameters.
Write the $n_x+n_y$ equilibrium conditions as

$$
\mathbb E_t \mathcal H(y_{t+1}, y_t, x_{t+1}, x_t; p) = 0.
$$

The nonstochastic steady state $(\bar x,\bar y)$ solves $\mathcal H(\bar y,\bar y,\bar x,\bar x;p)=0$.
Write $\hat x_t=x_t-\bar x$ and $\hat y_t=y_t-\bar y$.
For a log-linearization, express the relevant positive variables in logs before computing deviations and derivatives.

Given the shock loading matrix $\eta$, we seek a linear policy and transition law

$$
\hat y_t = g_x(p)\hat x_t, \qquad
\hat x_{t+1} = h_x(p)\hat x_t + \eta\varepsilon_{t+1}, \qquad
\mathbb E_t\varepsilon_{t+1}=0.
$$

To find the matrices $g_x$ and $h_x$, linearize the equilibrium conditions at the steady state.
With states ordered before controls, this gives

$$
\underbrace{\begin{bmatrix}\mathcal H_{x'} & \mathcal H_{y'}\end{bmatrix}}_{A}
\mathbb E_t \begin{bmatrix}\hat x_{t+1} \\ \hat y_{t+1}\end{bmatrix}
+ \underbrace{\begin{bmatrix}\mathcal H_x & \mathcal H_y\end{bmatrix}}_{B}
\begin{bmatrix}\hat x_t \\ \hat y_t\end{bmatrix} = 0.
$$

Subscripts denote partial derivatives at the steady state. For example, $\mathcal H_{x'}$ and $\mathcal H_x$ are the derivatives with respect to $x_{t+1}$ and $x_t$.
See {cite}`schmittgrohe2004` for the derivation and {doc}`Linear State Space Models <../introduction_dynamics/linear_models>` for the resulting dynamics.

## A Real Business Cycle Model

The states are capital $k_t$ and log productivity $a_t$. The control is consumption $c_t$.
With log utility, discount factor $\beta$, and depreciation rate $\delta$, the resource constraint, productivity process, and Euler equation are

$$
\begin{aligned}
c_t + k_{t+1} &= e^{a_t} k_t^\alpha + (1-\delta) k_t, \\
a_{t+1} &= \rho a_t + \sigma \varepsilon_{t+1}, \qquad
    \varepsilon_{t+1} \overset{\mathrm{iid}}{\sim} N(0,1), \\
\frac{1}{c_t} &= \beta \mathbb E_t \left[
    \frac{1-\delta + \alpha e^{a_{t+1}} k_{t+1}^{\alpha-1}}{c_{t+1}}\right].
\end{aligned}
$$

At the nonstochastic steady state, $\bar a=0$ and the Euler equation gives $1-\delta+\alpha\bar k^{\alpha-1}=\beta^{-1}$.
Hence

$$
\bar k = \left(\frac{\alpha}{\beta^{-1}-1+\delta}\right)^{1/(1-\alpha)},
\qquad \bar c = \bar k^\alpha - \delta\bar k.
$$

We use log deviations for capital and consumption, so

$$
\hat x_t = \begin{bmatrix}\log(k_t/\bar k) \\ a_t\end{bmatrix}
         = \begin{bmatrix}\hat k_t \\ a_t\end{bmatrix}, \qquad
\hat y_t = \hat c_t = \log(c_t/\bar c), \qquad
\eta = \begin{bmatrix}0 \\ \sigma\end{bmatrix}.
$$

Substitute $k_t \approx \bar k(1+\hat k_t)$, $c_t \approx \bar c(1+\hat c_t)$ and $e^{a_t}\approx 1+a_t$.
Keeping first-order terms and using that $k_{t+1}$ is chosen at $t$ gives

$$
\begin{aligned}
\hat k_{t+1} &= \beta^{-1}\hat k_t + \bar k^{\alpha-1} a_t
                  - \frac{\bar c}{\bar k}\hat c_t,\\
\mathbb E_t a_{t+1} &= \rho a_t,\\
\mathbb E_t \hat c_{t+1} - \hat c_t
    &= \beta\alpha\bar k^{\alpha-1}
       \left[(\alpha-1)\hat k_{t+1} + \mathbb E_t a_{t+1}\right].
\end{aligned}
$$

Move all terms to the left and order the columns as $(\hat k,a,\hat c)$.
The coefficients on next-period variables form $A$ and those on current variables form $B$.
We use $p = (\alpha,\beta,\delta,\rho)$ and keep $\sigma$ in the shock loading $\eta$.

```{code-cell} julia
function rbc_matrices(p)
    alpha, beta, delta, rho = p
    k_bar = (alpha / (1 / beta - 1 + delta))^(1 / (1 - alpha))
    c_bar = k_bar^alpha - delta * k_bar
    beta_mpk = beta * alpha * k_bar^(alpha - 1)
    A = [1.0                    0.0       0.0
         0.0                    1.0       0.0
         beta_mpk*(1 - alpha)  -beta_mpk  1.0]
    B = [-1/beta  -k_bar^(alpha - 1)  c_bar/k_bar
          0.0     -rho                0.0
          0.0      0.0               -1.0]
    return A, B
end

p = [0.30, 0.998, 0.025, 0.90]
A, B = rbc_matrices(p);
```

## Computing the Policy

Following {cite}`klein2000`, compute the generalized Schur (QZ) decomposition $A=QSZ^\top$ and $B=QTZ^\top$.
A mode with time multiplier $\lambda$ satisfies $(\lambda A+B)v=0$.
For the generalized eigenvalue pairs $(s_i,t_i)$ stored in `F.alpha` and `F.beta`, the time multiplier is $-t_i/s_i$.
Thus $|t_i|<|s_i|$ selects stable time paths, even though the corresponding generalized eigenvalues $s_i/t_i$ lie outside the unit circle.

A unique stable solution requires one stable mode per state, two in our model.
Like `klein_map`, we include roots on the unit circle and allow a small numerical tolerance. Here all roots are well away from the cutoff.

```{code-cell} julia
F = schur(A, B)
threshold = 1.0e-6
stable = abs.(F.alpha) .>= (1 - threshold) .* abs.(F.beta)
n_x = 2
@assert count(stable) == n_x  # Blanchard-Kahn condition
```

Move the selected modes to the front. Partition $S$, $T$ and $Z$ after the first $n_x$ rows and columns.
The first $n_x$ columns of $Z$ span the stable subspace. Writing $W$ for the map from states to stable coordinates gives

$$
Z^\top\begin{bmatrix} I \\ g_x \end{bmatrix}
= \begin{bmatrix} W \\ 0 \end{bmatrix}, \qquad
S_{11} W h_x = -T_{11} W.
$$

With $Z_{22}$, $W$ and $S_{11}$ nonsingular, solving these block equations gives

$$
g_x = -(Z_{22}^\top)^{-1} Z_{12}^\top,\qquad
W = Z_{11}^\top + Z_{21}^\top g_x,\qquad
h_x = -W^{-1} S_{11}^{-1} T_{11} W.
$$

```{code-cell} julia
ordschur!(F, stable)
states = 1:n_x
controls = (n_x + 1):size(A, 1)
Z11, Z12 = F.Z[states, states], F.Z[states, controls]
Z21, Z22 = F.Z[controls, states], F.Z[controls, controls]
g_x = -(Z22' \ Z12')
W = Z11' + Z21' * g_x
h_x = -(W \ (F.S[states, states] \ (F.T[states, states] * W)))
(; g_x, h_x)
```

[MatrixEquationsAD.jl](https://github.com/QuantEcon/MatrixEquationsAD.jl) provides differentiable solvers for this problem and for the [discrete Lyapunov equation](https://quantecon.github.io/MatrixEquationsAD.jl/stable/lyapd/).
With states ordered first, `klein_map` infers their number from the stable root count and returns both matrices.

```{code-cell} julia
policy = klein_map(A, B)
isapprox(policy.g_x, g_x), isapprox(policy.h_x, h_x)
```

## Impulse Response Functions (IRF)

Immediately before time zero, capital and productivity are at their nonstochastic steady state.
An impulse $\varepsilon_0$ at time zero gives $\hat x_0=\eta\varepsilon_0$.
With $\varepsilon_t=0$ for $t>0$, the consumption impulse response in log deviations is

$$
\mathrm{IRF}_c(t,\varepsilon_0;p) = g_x(p)\,h_x(p)^t\,\eta\varepsilon_0,
\qquad t=0,\ldots,T.
$$

We set $\sigma=0.005$ and $\varepsilon_0=1$, so the impulse raises total factor productivity (TFP) by about $0.5\%$ on impact.

```{code-cell} julia
function consumption_irf(p, sigma; epsilon_0 = 1.0, T = 40)
    A, B = rbc_matrices(p)
    (; g_x, h_x) = klein_map(A, B)
    x = [0.0, sigma * epsilon_0]  # impulse at time 0
    response = zeros(eltype(p), T + 1)
    for t in 0:T
        response[t + 1] = only(g_x * x)
        x = h_x * x
    end
    return response
end

sigma = 0.005
irf = consumption_irf(p, sigma)
horizons = 0:(length(irf) - 1)
plot(horizons, irf, xlabel = L"t", ylabel = L"\mathrm{IRF}_c(t,1;p)",
     legend = false, lw = 2)
```

## Differentiating the Impulse Response

Holding $\varepsilon_0=1$ and $\sigma$ fixed, we want the Jacobian

$$
J_{t+1,i} = \frac{\partial\,\mathrm{IRF}_c(t,1;p)}{\partial p_i},
\qquad t=0,\ldots,T,\quad i=1,\ldots,4.
$$

Changing the sign of a Schur vector leaves the stable subspace and hence the policy unchanged.
The [`klein_map` rule](https://quantecon.github.io/MatrixEquationsAD.jl/stable/klein_map/) implicitly differentiates the linearized equilibrium conditions after substituting the policy and transition law, so the derivative of $(A,B)\mapsto(g_x,h_x)$ is independent of the choice of Schur vectors.

We use [DifferentiationInterface.jl](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface/stable/) so the same code and sampler can switch between `AutoForwardDiff()` in low dimension and `AutoEnzyme()` in high dimension while Enzyme manages internal array shadows automatically.
Here we use forward mode for the IRF Jacobian, calling both ForwardDiff and Enzyme as in the [parameters-to-policy example](https://quantecon.github.io/MatrixEquationsAD.jl/stable/klein_map/#Quick-start:-parameters-to-policy).

```{code-cell} julia
---
tags: [remove-output]
---
J = jacobian(consumption_irf, AutoForwardDiff(), p, Constant(sigma))
J_enzyme = jacobian(consumption_irf, AutoEnzyme(mode = Enzyme.Forward), p,
                    Constant(sigma));
```

```{code-cell} julia
isapprox(J, J_enzyme)
```

Since $p_4=\rho$, the fourth column gives $\partial\,\mathrm{IRF}_c(t,1;p)/\partial\rho$ at each horizon.

```{code-cell} julia
plot(horizons, J[:, 4], xlabel = L"t",
     ylabel = L"\partial\,\mathrm{IRF}_c(t,1;p)/\partial\rho",
     legend = false, lw = 2)
```

For these parameter values, the derivative is positive on impact, so greater persistence increases the initial consumption response.
For other sensitivities of simulated paths, see {ref}`Differentiating the Simulation <simm_lss_diff>`.

## Observations and Priors

Let $d_t$ contain the observed log deviations of consumption and output from steady state.
Since $\hat c_t=g_x\hat x_t$ and log output deviates by $\alpha\hat k_t+a_t$, the observation equation is

$$
d_t = G\hat x_t + \tau v_t, \qquad
G = \begin{bmatrix}(g_x)_{11} & (g_x)_{12}\\ \alpha & 1\end{bmatrix}, \qquad
v_t \overset{\mathrm{iid}}{\sim} N(0,I_2),
$$

where the measurement errors are independent of the productivity shocks.
In the notation of {doc}`Differentiable Dynamics <differentiable_dynamics>`, the state-space matrices $(A, C, G, H)$ and observations $y_t$ correspond here to $(h_x, \eta, G, \tau I_2)$ and $d_t$ (since $A, B$ and $y_t$ already denote the linearized equilibrium matrices and controls).
We set the measurement error standard deviation to $\tau=0.0005$, or about $0.05\%$ in levels.
With $\hat x_0=0$ and no measurement error, $T$ productivity shocks would determine all $2T$ observations at given parameter values.
The data distribution would be singular and the joint posterior would be confined to paths that fit the data exactly.

We hold $\delta$, $\sigma$ and $\tau$ fixed and estimate three parameters

$$
\theta = (\alpha,\beta_{\mathrm{draw}},\rho), \qquad
\beta_{\mathrm{draw}} = 100(\beta^{-1}-1).
$$

We assign independent priors

$$
\begin{aligned}
\alpha &\sim N(0.30,0.025^2) \text{ truncated to } [0.20,0.50], \\
\beta_{\mathrm{draw}} &\sim \mathrm{Gamma}(6.25,0.04), \\
\rho &\sim \mathrm{Beta}(2.625,2.625).
\end{aligned}
$$

The Gamma parameters are shape and scale, giving mean $0.25$ and standard deviation $0.10$.
The Beta prior has mean $0.50$ and standard deviation $0.20$.

```{code-cell} julia
priors = (; alpha = truncated(Normal(0.30, 0.025), 0.20, 0.50),
          beta_draw = Gamma(6.25, 0.04), rho = Beta(2.625, 2.625))

function logprior(theta, priors)
    alpha, beta_draw, rho = theta
    return logpdf(priors.alpha, alpha) + logpdf(priors.beta_draw, beta_draw) +
           logpdf(priors.rho, rho)
end
```

We differentiate with respect to $\beta_{\mathrm{draw}}$ itself. To solve the model, we recover $\beta = (1 + \beta_{\mathrm{draw}}/100)^{-1}$.

```{code-cell} julia
function rbc_state_space(theta, fixed)
    alpha, beta_draw, rho = theta
    (; delta, sigma, tau) = fixed
    beta = 1 / (1 + beta_draw / 100)
    A, B = rbc_matrices((alpha, beta, delta, rho))
    (; g_x, h_x) = klein_map(A, B)
    @assert size(h_x, 1) == 2  # verify two stable modes
    G = [g_x; [alpha 1.0]]
    eta = [0.0, sigma]
    return (; h_x, G, eta, tau)
end
```

The simulation and both posteriors condition on $\hat x_0=0$.
At each date $t=1,\ldots,T$, we update $\hat x_t = h_x\hat x_{t-1} + \eta\varepsilon_t$ and then observe $d_t$.
Column $t$ of `eta * shocks'` starts at $\eta\varepsilon_t$, and we add $h_x\hat x_0$ at $t=1$ and $h_x\hat x_{t-1}$ for $t \geq 2$ (returning columns $\hat x_1,\ldots,\hat x_T$ without storing $\hat x_0$).

```{code-cell} julia
function rbc_states(h_x, eta, shocks, x_0)
    x = eta * shocks'
    x[:, 1] += h_x * x_0
    for t in 2:length(shocks)
        x[:, t] += h_x * x[:, t - 1]
    end
    return x
end

alpha, beta, delta, rho = p
theta = [alpha, 100 * (1 / beta - 1), rho]
fixed = (; delta, sigma, tau = 0.0005, priors)
(; h_x, G, eta, tau) = rbc_state_space(theta, fixed)
rng = Xoshiro(123)
T = 80
x_0 = zeros(2)
shocks = randn(rng, T)
x = rbc_states(h_x, eta, shocks, x_0)
observations = G * x + tau * randn(rng, 2, T)
plot(1:T, observations', label = ["Consumption" "Output"],
     xlabel = L"t", ylabel = "Log deviation")
```

## The Marginal Posterior for the Parameters

Let $\pi(\theta)$ be the prior density and $\ell(\theta)=\log p_\theta(d_{1:T}\mid\hat x_0=0)$ the log likelihood.
By Bayes' rule, the log posterior $\log\pi(\theta\mid d_{1:T})$ is, up to an additive constant,

$$
\mathcal{L}(\theta) = \log\pi(\theta) + \ell(\theta).
$$

To compute $\ell(\theta)$, we integrate out the unobserved productivity shocks.

The {doc}`Kalman filter <../introduction_dynamics/kalman>` gives the forecast mean $\hat\mu_t$ and covariance $P_t$ of $\hat x_t$ conditional on $d_{1:t-1}$.
Since $\hat x_1=\eta\varepsilon_1$, we start with $\hat\mu_1=0$ and $P_1=\eta\eta^\top$.
The forecast error and its covariance are

$$
\nu_t = d_t-G\hat\mu_t, \qquad S_t = G P_t G^\top+\tau^2 I_2.
$$

As in {ref}`Differentiable Filters <kf_loglik>`, the log likelihood sums the conditional log densities

$$
\begin{aligned}
\ell_t(\theta) &= \log p_\theta(d_t\mid d_{1:t-1},\hat x_0=0) \\
&= -\frac{1}{2}\left[2\log(2\pi)+\log\det S_t+\nu_t^\top S_t^{-1}\nu_t\right], \\
\ell(\theta) &= \sum_{t=1}^T \ell_t(\theta).
\end{aligned}
$$

At the start of iteration $t$, `mu` and `P` hold the mean and covariance of the state forecast for date $t$.
We use one Cholesky factorization of $S_t$ for $\ell_t$ and the Kalman gain $K_t=P_t G^\top S_t^{-1}$, then update with $d_t$ and forecast date $t+1$.

```{code-cell} julia
function kalman_loglik(theta, observations, fixed)
    (; h_x, G, eta, tau) = rbc_state_space(theta, fixed)
    mu = zeros(eltype(theta), 2)
    Q = eta * eta'
    P = Q
    loglik = zero(eltype(theta))
    for obs in eachcol(observations)
        # Forecast error nu_t and covariance S_t
        nu = obs - G * mu
        PGt = P * G'
        chol = cholesky(Symmetric(G * PGt + tau^2 * I))
        # Accumulate ell_t(theta)
        loglik -= (length(obs) * log(2 * pi) + logdet(chol) +
                   dot(nu, chol \ nu)) / 2
        # Update with K_t and forecast x_{t+1}
        K = PGt / chol
        mu = h_x * (mu + K * nu)
        P = h_x * (P - K * PGt') * h_x' + Q
    end
    return loglik
end
```

Differentiating the log posterior gives

$$
\nabla_\theta\mathcal{L}(\theta)
= \nabla_\theta\log\pi(\theta) + \sum_{t=1}^T\nabla_\theta\ell_t(\theta).
$$

We evaluate the gradient at the generating parameters, holding $d_{1:T}$, $\delta$, $\sigma$ and $\tau$ fixed.
With only three parameters, we can use ForwardDiff.

```{code-cell} julia
function kalman_logpost(theta, observations, fixed)
    return logprior(theta, fixed.priors) +
           kalman_loglik(theta, observations, fixed)
end

logpost, grad = value_and_gradient(kalman_logpost, AutoForwardDiff(), theta,
                                   Constant(observations), Constant(fixed))
logpost
```

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
@testset "AutoEnzyme on kalman_logpost" begin
    lp_fwd, grad_fwd = value_and_gradient(kalman_logpost,
                                          AutoEnzyme(mode = Enzyme.Forward),
                                          theta, Constant(observations),
                                          Constant(fixed))
    lp_rev, grad_rev = value_and_gradient(kalman_logpost,
                                          AutoEnzyme(mode = Enzyme.Reverse),
                                          theta, Constant(observations),
                                          Constant(fixed))
    @test lp_fwd ≈ logpost rtol = 1e-10
    @test lp_rev ≈ logpost rtol = 1e-10
    @test grad_fwd ≈ grad rtol = 1e-9
    @test grad_rev ≈ grad rtol = 1e-9
end
```

## The Joint Posterior for Parameters and Shocks

We now treat the standardized shocks $\varepsilon_{1:T}$ as unknowns alongside $\theta$.
Their prior is the product of $T$ standard normal densities.
For each candidate $(\theta,\varepsilon_{1:T})$, the state recursion determines $\hat x_t$ and hence the measurement residual $r_t=d_t-G\hat x_t$ at every date.
Omitting the same normalizing constant, the joint log posterior $\log\pi(\theta,\varepsilon_{1:T}\mid d_{1:T})$ is

$$
\mathcal{L}_J(\theta,\varepsilon_{1:T})
= \log\pi(\theta) + \sum_{t=1}^T \log\phi(\varepsilon_t)
 + \sum_{t=1}^T \log\phi_{\tau^2 I_2}(r_t),
$$

where $\phi$ and $\phi_{\tau^2 I_2}$ are the densities of $N(0,1)$ and $N(0,\tau^2 I_2)$.
Integrating the joint posterior density over the shocks gives the marginal posterior for $\theta$,

$$
\pi(\theta\mid d_{1:T})
= \int_{\mathbb R^T}\pi(\theta,\varepsilon_{1:T}\mid d_{1:T})\,d\varepsilon_{1:T}.
$$

As in the {ref}`terminal-observation example in Differentiable Filters <kf_terminal_obs>`, we differentiate with respect to every process shock in one reverse pass.
Here the input and the corresponding gradient are

$$
u = \begin{bmatrix}\theta \\ \varepsilon_{1:T}\end{bmatrix},
\qquad
\nabla_u\mathcal{L}_J =
\begin{bmatrix}
\nabla_\theta\mathcal{L}_J \\ \nabla_{\varepsilon_{1:T}}\mathcal{L}_J
\end{bmatrix}.
$$

```{code-cell} julia
function joint_logpost(u, observations, fixed)
    theta, shocks = u[1:3], u[4:end]
    (; h_x, G, eta, tau) = rbc_state_space(theta, fixed)
    x = rbc_states(h_x, eta, shocks, zeros(2))
    residuals = observations - G * x  # columns r_t
    # Sum log phi(epsilon_t) over t
    log_shocks = -(length(shocks) * log(2 * pi) + sum(abs2, shocks)) / 2
    # Sum log phi_{tau^2 I_2}(r_t) over t
    log_obs = -(length(residuals) * log(2 * pi * tau^2) +
                sum(abs2, residuals) / tau^2) / 2
    return logprior(theta, fixed.priors) + log_shocks + log_obs
end
```

We evaluate both blocks at the parameters and shocks that generated the data, holding $d_{1:T}$ fixed.
In reverse mode, the rule for `klein_map` maps derivatives with respect to $(g_x,h_x)$ back to derivatives with respect to $(A,B)$.

```{code-cell} julia
u = [theta; shocks]
backend = AutoEnzyme(mode = Enzyme.Reverse)
joint_value, joint_grad = value_and_gradient(joint_logpost, backend, u,
                                             Constant(observations),
                                             Constant(fixed))
joint_value
```

```{code-cell} julia
---
tags: [remove-cell]
---
@testset "rbc_states x_0 and joint_logpost AD" begin
    x_0_nz = [0.1, -0.05]
    x_nz = rbc_states(h_x, eta, shocks, x_0_nz)
    x_ref = similar(x_nz)
    x_prev = x_0_nz
    for t in 1:T
        x_prev = h_x * x_prev + eta * shocks[t]
        x_ref[:, t] = x_prev
    end
    @test x_nz ≈ x_ref rtol = 1e-12
    jv_fd, jg_fd = value_and_gradient(joint_logpost, AutoForwardDiff(), u,
                                      Constant(observations), Constant(fixed))
    @test jv_fd ≈ joint_value rtol = 1e-10
    @test jg_fd ≈ joint_grad rtol = 1e-9
end
```

For $t=1,\ldots,T$, `joint_grad[3 + t]` gives $\partial\mathcal{L}_J/\partial\varepsilon_t$.
We plot $\varepsilon_t$ above the corresponding derivative, with a separate color scale for each row.

```{code-cell} julia
function shock_strip(values, title; xticks = true)
    limit = maximum(abs, values)
    return heatmap(permutedims(values); title, yticks = false, xticks,
                   color = :RdBu, clims = (-limit, limit))
end

draws = shock_strip(shocks, L"\varepsilon_t"; xticks = false)
grads = shock_strip(joint_grad[4:end],
                    L"\partial\mathcal{L}_J/\partial\varepsilon_t")
plot!(grads, xlabel = L"t")
plot(draws, grads, layout = (2, 1), size = (720, 300))
```

Even at the true parameters and shocks, simulated measurement noise leaves $r_s = \tau v_s \neq 0$, and because $\varepsilon_t$ propagates to future states via $h_x^{s-t}\eta$, reverse-mode AD accumulates $\partial\mathcal{L}_J/\partial\varepsilon_t = -\varepsilon_t + \tau^{-2}\sum_{s=t}^T (G h_x^{s-t}\eta)^\top r_s$ backward in time.
Scaling by $\tau^{-2}$ amplifies the magnitude relative to $\varepsilon_t$, while the persistence of $h_x$ smooths the gradient across adjacent dates.

(hmc-sampling)=
## Gradient-Based Sampling from the Posterior

We use Hamiltonian Monte Carlo (HMC) to sample from both posteriors.
[Hoffman and Gelman (2014)](https://jmlr.org/papers/volume15/hoffman14a/hoffman14a.pdf#page=3) describe fixed-step HMC in Algorithm 1 and introduce the No-U-Turn Sampler (NUTS).
We implement Algorithm 1 with an identity mass matrix.

Gradient-based samplers typically work in unbounded coordinates $q$ so that steps can move freely in any direction.
Before evaluating the model, we transform each $q_i$ to the support of its prior.
For the two-sided truncated normal and Beta priors, let $a$ and $b$ be the bounds and set $s_i=1/(1+e^{-q_i})$.

For each coordinate, `constrain` returns the parameter value $\theta_i$ and the adjustment $\log(d\theta_i/dq_i)$.

$$
\begin{array}{c|cc}
\text{Parameter} & \text{Value} & \text{Log density adjustment} \\ \hline
\alpha,\ \rho & a+(b-a)s_i & \log((b-a)s_i(1-s_i)) \\
\beta_{\mathrm{draw}} & e^{q_i} & q_i
\end{array}
$$

Adding the three adjustments to $\mathcal L$ or $\mathcal L_J$ preserves probability under the change of coordinates.
The shocks already range over $\mathbb R$ and need no adjustment.
AD differentiates the resulting log density $\widetilde{\mathcal L}(q)$, including the adjustments.
In practice, [TransformVariables.jl](https://github.com/tpapp/TransformVariables.jl) and Turing's [Bijectors.jl](https://turinglang.org/Bijectors.jl/stable/) can compute both the transformation and the log density adjustment for us.

```{code-cell} julia
function constrain(prior::Union{Truncated, Beta}, q)
    a, b = extrema(prior)
    s = 1 / (1 + exp(-q))
    return a + (b - a) * s, log((b - a) * s * (1 - s))
end

constrain(::Gamma, q) = (exp(q), q)

function unconstrain(prior::Union{Truncated, Beta}, x)
    a, b = extrema(prior)
    return log((x - a) / (b - x))
end

unconstrain(::Gamma, x) = log(x)

function logdensity(q, logpost, observations, fixed)
    (; priors) = fixed
    alpha, l1 = constrain(priors.alpha, q[1])
    beta_draw, l2 = constrain(priors.beta_draw, q[2])
    rho, l3 = constrain(priors.rho, q[3])
    u = [alpha; beta_draw; rho; q[4:end]]
    return logpost(u, observations, fixed) + (l1 + l2 + l3)
end
```

At each iteration, start at $z_0=q$ and draw a fresh momentum $v_0\sim N(0,I)$, the initial velocity of the proposal.
Take $L$ leapfrog steps of size $h$ (`step`). For $j=0,\ldots,L-1$,

$$
\begin{aligned}
v_{j+1/2} &= v_j + \frac{h}{2}\nabla\widetilde{\mathcal L}(z_j), \\
z_{j+1} &= z_j + h v_{j+1/2}, \\
v_{j+1} &= v_{j+1/2} + \frac{h}{2}\nabla\widetilde{\mathcal L}(z_{j+1}).
\end{aligned}
$$

The first half step reuses the gradient `g`. The second uses the gradient at the new position.
Compute the Hamiltonian $H(z,v)=v^\top v/2-\widetilde{\mathcal L}(z)$ at both endpoints.
Draw $U\sim\mathrm{Uniform}(0,1)$ and replace $q$ by $z_L$ if

$$
\log U < H(z_0,v_0)-H(z_L,v_L).
$$

Otherwise keep $q$. In either case record $q$ and discard the momentum.

```{code-cell} julia
function hmc(rng, logpost, backend, q, observations, fixed; step, L, n = 2500,
             burn = 500)
    args = (Constant(logpost), Constant(observations), Constant(fixed))
    prep = prepare_gradient(logdensity, backend, q, args...)
    value, grad = value_and_gradient(logdensity, prep, backend, q, args...)
    draws = zeros(length(q), n)
    accepted = 0
    for i in 1:n
        z, lp, g = copy(q), value, grad
        v = randn(rng, length(q))
        H0 = dot(v, v) / 2 - value
        for _ in 1:L
            v .+= (step / 2) .* g
            z .+= step .* v
            lp, g = value_and_gradient(logdensity, prep, backend, z, args...)
            v .+= (step / 2) .* g
        end
        HL = dot(v, v) / 2 - lp
        if log(rand(rng)) < H0 - HL
            q, value, grad = z, lp, g
            accepted += 1
        end
        draws[:, i] = q
    end
    return draws[:, (burn + 1):end], accepted / n
end
```

We use `unconstrain` to initialize both chains at the parameters that generated the data.
For the joint chain, we also start the shocks at their simulated values to keep burn-in short under an unadapted identity mass matrix (in empirical applications the true shocks are unobserved, so chains initialize at zeros or smoothed estimates and adapt a mass matrix during warmup).
We use ForwardDiff for the three parameters of the marginal posterior and Enzyme in reverse mode for all $3+T$ inputs of the joint posterior.
We report the acceptance rate over all 2,500 iterations and discard the first 500 draws.

```{code-cell} julia
rng = Xoshiro(42)
q0 = unconstrain.(values(priors), theta)

q_marginal, acc_m = hmc(rng, kalman_logpost, AutoForwardDiff(), q0,
                        observations, fixed;
                        step = 0.06, L = 8)
q_joint, acc_j = hmc(rng, joint_logpost, AutoEnzyme(mode = Enzyme.Reverse),
                     [q0; shocks], observations, fixed; step = 0.0075, L = 90)
(; acc_m, acc_j)
```

The joint posterior needs a smaller step size here. Too large a step leads to rejections, while too few steps can leave successive draws highly correlated.
In practice, implementations of [NUTS](https://mc-stan.org/docs/reference-manual/mcmc.html#nuts-and-its-configuration) tune the step size during warmup and choose the trajectory length at each iteration.

To obtain draws from the marginal posterior for the parameters, we can simply ignore the shock draws and keep the first three rows of `q_joint`.
We transform both chains back to parameter values and overlay their histograms.
The dashed line marks the value used to generate the data.

```{code-cell} julia
function parameter_histogram(prior, q, truth, label)
    samples = first.(constrain.(Ref(prior), q))
    bins = range(extrema(samples)..., length = 26)
    stephist(samples; bins, normalize = :pdf, label = ["Kalman" "Joint"],
             color = [:steelblue :darkorange], fill = (0, 0.35), lw = 1.5)
    vline!([truth], color = :black, ls = :dash, lw = 1.5, label = false,
           xlabel = label)
end

labels = [L"\alpha", L"\beta_{\mathrm{draw}}", L"\rho"]
panels = [parameter_histogram(priors[i], [q_marginal[i, :] q_joint[i, :]],
                              theta[i], labels[i]) for i in 1:3]
plot(panels..., layout = (1, 3), size = (860, 270),
     legend = [:topleft false false])
```

In this linear Gaussian model, the Kalman filter integrates out the latent shocks exactly.
If we only want the posterior for $\theta$, we can therefore skip sampling the shocks.

In nonlinear or non-Gaussian models, this integration is often intractable.
When the joint log density is differentiable, sampling the parameters and shocks together is an alternative to estimating the likelihood with a particle filter.
See {cite}`dssm` for examples.
