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

When productivity rises temporarily, how much does a household raise consumption today?
How does its answer change if productivity is more persistent?

We will answer both questions in a real business cycle (RBC) model.
A first-order perturbation gives us a linear approximation to the household's policy near the deterministic steady state.
We will work through Klein's generalized Schur method {cite}`klein2000`, then use [MatrixEquationsAD.jl](https://github.com/QuantEcon/MatrixEquationsAD.jl) to differentiate the consumption response.
Finally, we will use the same consumption and output data to differentiate two likelihoods. The Kalman filter integrates over productivity shocks. The joint likelihood treats the entire shock sequence as an input alongside the model parameters.

```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["DataFrames", "DifferentiationInterface", "Enzyme", "ForwardDiff", "MatrixEquationsAD", "Plots"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Plots, Random
using DataFrames: DataFrame
using MatrixEquationsAD: klein_map
using DifferentiationInterface: AutoEnzyme, AutoForwardDiff, Constant, jacobian, value_and_gradient
import Enzyme, ForwardDiff
```

## First-Order Perturbation

Let $x_t$ collect the $n_x$ states known when the household makes its decision, and $y_t$ the $n_y$ controls it chooses.
Stack them as $z_t = (x_t', y_t')'$.
Many models can be written as a system of equilibrium conditions with parameters $p$,

$$
\mathbb E_t f(z_{t+1}, z_t; p) = 0.
$$

Choose coordinates for $z_t$, taking logs of any positive variables we want to measure in proportional deviations.
At a deterministic steady state $\bar z$, we have $f(\bar z, \bar z; p) = 0$.
Write $\hat z_t = z_t - \bar z$ in these coordinates.
Let $A$ and $B$ be the Jacobians of $f$ with respect to its first and second arguments at the steady state.
The first-order equilibrium conditions are

$$
A \mathbb E_t \hat z_{t+1} + B \hat z_t = 0.
$$

Suppose the solution has a policy $y_t = g(x_t)$ and a state transition $x_{t+1} = h(x_t) + \eta \varepsilon_{t+1}$.
Their Jacobians at the steady state, $g_x$ and $h_x$, give the first-order solution

$$
\hat y_t = g_x \hat x_t, \qquad
\hat x_{t+1} = h_x \hat x_t + \eta \varepsilon_{t+1},
$$

where $\varepsilon_{t+1}$ has conditional mean zero and $\eta$ gives the shock loadings.
Once we have $g_x$ and $h_x$, this is the {doc}`linear state space model <../introduction_dynamics/linear_models>`.
For a general treatment of perturbation see {cite}`schmittgrohe2004`.

## A Real Business Cycle Model

A household with log utility discounts future utility by $\beta$.
Capital $k_t$ and log productivity $a_t$ are known at date $t$.
Output is $e^{a_t} k_t^\alpha$ and a fraction $\delta$ of capital depreciates each period.
The resource constraint, productivity process, and consumption Euler equation are

$$
\begin{aligned}
c_t + k_{t+1} &= e^{a_t} k_t^\alpha + (1-\delta) k_t, \\
a_{t+1} &= \rho a_t + \sigma \varepsilon_{t+1}, \qquad
    \varepsilon_{t+1} \overset{\mathrm{iid}}{\sim} N(0,1), \\
\frac{1}{c_t} &= \beta \mathbb E_t \left[
    \frac{1-\delta + \alpha e^{a_{t+1}} k_{t+1}^{\alpha-1}}{c_{t+1}}\right].
\end{aligned}
$$

At the steady state $\bar a=0$, the Euler equation gives the marginal product of capital
$m = \alpha \bar k^{\alpha-1} = 1/\beta - 1 + \delta$.
Output per unit of capital is $s = m/\alpha$, so consumption per unit of capital is $s-\delta$.

Define $\hat k_t = \log(k_t/\bar k)$ and $\hat c_t = \log(c_t/\bar c)$.
Using $1-\delta+\alpha s=1/\beta$, the three equations become, to first order,

$$
\begin{aligned}
\hat k_{t+1} &= \beta^{-1}\hat k_t + s a_t - (s-\delta)\hat c_t,\\
\mathbb E_t a_{t+1} &= \rho a_t,\\
\mathbb E_t \hat c_{t+1} - \hat c_t
    &= \beta m \left[(\alpha-1)\hat k_{t+1} + \mathbb E_t a_{t+1}\right].
\end{aligned}
$$

Capital for next period is chosen at $t$, which is why $\hat k_{t+1}$ is already known in the Euler equation.
With columns ordered as $(\hat k_t, a_t, \hat c_t)$, we can read off $A$ and $B$ one row at a time.
We use the parameter order $p = (\alpha,\beta,\delta,\rho)$. The shock scale $\sigma$ enters only through $\eta = (0,\sigma)'$ at first order.

```{code-cell} julia
function rbc_matrices(p)
    alpha, beta, delta, rho = p
    m = 1 / beta - 1 + delta
    s = m / alpha
    A = [1.0                 0.0      0.0
         0.0                 1.0      0.0
         beta*m*(1-alpha)   -beta*m   1.0]
    B = [-1/beta  -s    s-delta
          0.0     -rho  0.0
          0.0      0.0 -1.0]
    return A, B
end

p = [0.36, 0.99, 0.025, 0.90]
A, B = rbc_matrices(p);
```

## Computing the Policy

Klein's method selects the paths that converge back to the steady state when future shocks are zero.
First take the generalized Schur (QZ) decomposition $A=QSZ'$ and $B=QTZ'$.
With our sign convention, a mode with time multiplier $\lambda$ satisfies $(\lambda A+B)v=0$.
Julia stores the generalized eigenvalue pairs $(s_i,t_i)$ of $(A,B)$ in `F.alpha` and `F.beta`. The time multiplier is $-t_i/s_i$, so we select $|t_i|<|s_i|$.
A unique stable policy requires one stable mode per state (the Blanchard-Kahn count), two in this model.

```{code-cell} julia
F = schur(A, B)
stable = abs.(F.beta) .< abs.(F.alpha)
count(stable)
```

Reorder the stable modes to the front and denote the leading $n_x \times n_x$ blocks of $S$ and $T$ by $S_{11}$ and $T_{11}$.
A convergent path has zero coordinates in the unstable block of $Z'\hat z_t$. Let $w_t$ collect its stable coordinates.
Partition the stable columns of $Z$ into state rows $Z_x$ and control rows $Z_y$.
Then $\hat x_t = Z_x w_t$, $\hat y_t = Z_y w_t$, and $S_{11}\mathbb E_t w_{t+1} = -T_{11}w_t$.
If $Z_x$ is invertible, the solution in the model's own coordinates is

$$
g_x = Z_y Z_x^{-1}, \qquad
h_x = -Z_x S_{11}^{-1} T_{11} Z_x^{-1}.
$$

```{code-cell} julia
F = ordschur(F, stable)
states = 1:2
Z_x = F.Z[states, states]
Z_y = F.Z[3:3, states]
g_x = Z_y / Z_x
h_x = -Z_x * (F.S[states, states] \ F.T[states, states]) / Z_x
(; g_x, h_x)
```

The second entry of $g_x$ gives the immediate consumption response to log productivity at fixed capital.
The second row of $h_x$ recovers the productivity law $(0,\rho)$.
With states ordered first, `klein_map` infers their number from the stable root count and returns both matrices.

```{code-cell} julia
policy = klein_map(A, B)
isapprox(policy.g_x, g_x), isapprox(policy.h_x, h_x)
```

## A Productivity Impulse

Start at the steady state and let productivity rise by one standard deviation at date zero.
Capital is fixed on impact, so $\hat x_0 = \eta = (0,\sigma)'$.
With all later shocks set to zero, the consumption impulse response at horizon $j$ is $g_x h_x^j \hat x_0$.
We compute the path by advancing the state one period at a time.

```{code-cell} julia
function consumption_irf(p; sigma = 0.01, H = 40)
    A, B = rbc_matrices(p)
    (; g_x, h_x) = klein_map(A, B)
    x = [0.0, sigma]
    response = similar(p, H + 1)
    for j in eachindex(response)
        response[j] = only(g_x * x)
        x = h_x * x
    end
    return response
end

irf = consumption_irf(p)
horizons = 0:(length(irf) - 1)
plot(horizons, 100 * irf, xlabel = "Periods after shock",
     ylabel = "Consumption change (%)", legend = false, lw = 2)
```

With $\sigma=0.01$, a one-standard-deviation shock raises productivity by about one percent and consumption by about $0.21$ percent on impact.
Consumption then rises for several periods as the household accumulates capital.

## Differentiating the Impulse Response

What happens to this curve if we raise persistence $\rho$ while holding the size of the shock fixed?
Both the consumption policy $g_x$ and the state transition $h_x$ depend on $\rho$.
The natural place for an AD rule is the whole mapping $(A,B) \mapsto (g_x,h_x)$. Many choices of Schur vectors describe the same stable subspace and hence the same policy.

To see why, stack the policies as $\Psi = [I; g_x]$.
Substituting $\hat z_t = \Psi \hat x_t$ into the linear equilibrium conditions gives
$A\Psi h_x + B\Psi = 0$.
For small changes $dA$ and $dB$, its derivative is a linear equation for the policy changes $dg_x$ and $dh_x$,

$$
A\Psi\,dh_x + A\,d\Psi\,h_x + B\,d\Psi
= -dA\,\Psi\,h_x - dB\,\Psi, \qquad d\Psi = [0; dg_x].
$$

With $n_x$ stable roots, no roots on the unit circle, and $Z_x$ invertible, this linear system has a unique solution for $dg_x$ and $dh_x$.
Following the implicit differentiation approach of {cite}`dssm`, the [`klein_map` rule](https://quantecon.github.io/MatrixEquationsAD.jl/stable/klein_map/) solves this system directly.
The package also differentiates the [discrete Lyapunov equation](https://quantecon.github.io/MatrixEquationsAD.jl/stable/lyapd/), which gives the stationary state covariance from $P_\infty = h_x P_\infty h_x' + \eta\eta'$.

For the IRF we differentiate the whole calculation, from the coefficients in `rbc_matrices` through `klein_map` to the simulated path.
Each row of the Jacobian is a horizon and each column is a parameter.
As in the [parameters-to-policy example](https://quantecon.github.io/MatrixEquationsAD.jl/stable/klein_map/#Quick-start:-parameters-to-policy), we can choose the AD backend through DifferentiationInterface.

```{code-cell} julia
---
tags: [hide-output]
---
J = jacobian(consumption_irf, AutoForwardDiff(), p)
J_enzyme = jacobian(consumption_irf, AutoEnzyme(mode = Enzyme.Forward), p);
```

```{code-cell} julia
isapprox(J, J_enzyme)
```

The fourth column gives the slope of the consumption response with respect to persistence at each horizon.

```{code-cell} julia
plot(horizons, 100 * J[:, 4], xlabel = "Periods after shock",
     ylabel = "IRF slope (pp per unit of rho)", legend = false, lw = 2)
```

At impact the slope is about $1.22$ percentage points per unit of $\rho$. Increasing $\rho$ from $0.90$ to $0.91$ therefore raises the consumption response by $0.01 \times 1.22 \approx 0.012$ percentage points to first order.
The household consumes more immediately because the same productivity gain now lasts longer.

For other sensitivities of simulated paths, see [Differentiating the Simulation](https://julia.quantecon.org/differentiable_economics/differentiable_dynamics.html#simm-lss-diff).

## A Likelihood for Consumption and Output

Suppose we observe consumption and output in log deviations from steady state, each with independent measurement error of standard deviation $\tau>0$.
The consumption policy gives the first row of the observation matrix $G$. Log production, $\alpha \hat k_t + a_t$, gives the second.
Our observation equation is

$$
d_t = G\hat x_t + \tau v_t, \qquad
G = \begin{bmatrix}g_{x,1} & g_{x,2}\\ \alpha & 1\end{bmatrix}, \qquad
v_t \overset{\mathrm{iid}}{\sim} N(0,I_2),
$$

with $v_t$ independent of the productivity shocks. Adding the productivity shock scale $\sigma$ and the measurement-error scale $\tau$ gives $\theta = (\alpha,\beta,\delta,\rho,\sigma,\tau)$.
For the simulation and both likelihoods, fix the initial state at the deterministic steady state, $\hat x_0=0$. The first observation is taken after the first productivity shock, so $\hat x_1=\eta\varepsilon_1$.

```{code-cell} julia
function rbc_state_space(theta)
    A, B = rbc_matrices(theta[1:4])
    (; g_x, h_x) = klein_map(A, B)
    alpha, sigma, tau = theta[1], theta[5], theta[6]
    G = vcat(g_x, [alpha 1.0])
    eta = [0.0, sigma]
    return (; h_x, G, eta, tau)
end
```

Each column of `eta * shocks'` gives the innovation to the state at one date. Starting at date two, add the part inherited from the previous state. We keep the standardized productivity shocks so we can evaluate the joint likelihood on the same simulated history.

```{code-cell} julia
function rbc_states(h_x, eta, shocks)
    x = eta * shocks'
    for t in 2:length(shocks)
        x[:, t] += h_x * x[:, t - 1]
    end
    return x
end

theta = [p; 0.01; 0.002]
(; h_x, G, eta, tau) = rbc_state_space(theta)
rng = Xoshiro(123)
T = 80
shocks = randn(rng, T)
x = rbc_states(h_x, eta, shocks)
observations = G * x + tau * randn(rng, 2, T)
plot(1:T, 100 * observations', label = ["Consumption" "Output"],
     xlabel = "Period", ylabel = "Observed deviation (%)")
```

The {doc}`Kalman filter <../introduction_dynamics/kalman>` gives the state mean $\mu_t$ and covariance $P_t$ conditional on observations through $t-1$. Since $\hat x_0=0$ is known, its first forecast has $\mu_1=0$ and $P_1=Q=\eta\eta'$.
The next observation has forecast error $\nu_t=d_t-G\mu_t$ and covariance $S_t=G P_t G' + \tau^2 I_2$. Independent measurement errors keep $S_t$ nonsingular even though the two series share one productivity shock.
Following the [log-likelihood calculation in Differentiable Filters](https://julia.quantecon.org/differentiable_economics/differentiable_filters.html#log-likelihood), we accumulate the Gaussian log densities of these errors,

$$
\ell(\theta) = \log p_\theta(d_{1:T}\mid\hat x_0=0)
= -\frac{1}{2}\sum_{t=1}^T
\left[2\log(2\pi) + \log\det S_t + \nu_t' S_t^{-1}\nu_t\right].
$$

One Cholesky factorization per period gives the log determinant and the solves for the forecast error and the Kalman gain. Here $K_t=P_t G' S_t^{-1}$ updates the current state estimate, and multiplication by $h_x$ forecasts the next period.

```{code-cell} julia
function kalman_loglik(theta, observations)
    (; h_x, G, eta, tau) = rbc_state_space(theta)
    mu = zeros(eltype(theta), 2)
    Q = eta * eta'
    P = Q
    R = Diagonal([tau^2, tau^2])
    loglik = zero(eltype(theta))
    for obs in eachcol(observations)
        nu = obs - G * mu
        PGt = P * G'
        F = cholesky(Symmetric(G * PGt + R))
        loglik -= (length(obs) * log(2 * pi) + logdet(F) + dot(nu, F \ nu)) / 2
        K = (F \ PGt')'
        mu = h_x * (mu + K * nu)
        P = h_x * (P - K * PGt') * h_x' + Q
    end
    return loglik
end
```

The gradient of $\ell$ is the **score**. Since the log likelihood is a scalar, reverse mode gives all six partial derivatives in one backward pass. We evaluate them at the generating parameters, holding the observed log deviations fixed as the policy and forecasts change with $\theta$.

```{code-cell} julia
backend = AutoEnzyme(mode = Enzyme.Reverse)
loglik, score = value_and_gradient(kalman_loglik, backend, theta, Constant(observations))
loglik
```

The sample score can be nonzero even though its expectation at the generating parameters is zero. A maximum likelihood optimizer can use the sample score directly.

## A Joint Likelihood for Parameters and Shocks

Given a candidate parameter vector $\theta$ and productivity shocks $\varepsilon_{1:T}$, the transition determines every state from $\hat x_0=0$. The discrepancies $d_t-G\hat x_t$ are then the measurement errors. The joint log density is

$$
\ell_J(\theta,\varepsilon_{1:T})
= \log p_\theta(d_{1:T},\varepsilon_{1:T}\mid\hat x_0=0)
= \sum_{t=1}^T \left[
    \log\phi(\varepsilon_t) + \log\phi_{\tau^2 I_2}(d_t-G\hat x_t)
  \right],
$$

where $\phi$ is the standard normal density and $\phi_{\tau^2 I_2}$ is the centered bivariate normal density with covariance $\tau^2 I_2$. The shocks have unit variance. Their scale $\sigma$ enters the state transition through $\eta$.

Childers et al. {cite}`dssm` use this formulation for Bayesian estimation. Adding the log prior on $\theta$ gives the joint log posterior up to a constant. Hamiltonian Monte Carlo can then sample parameters and shocks together, a filter-free alternative to particle-filter-based estimation in nonlinear models. In our linear Gaussian example, integrating the joint density over the shocks gives the Kalman likelihood above.

```{code-cell} julia
function joint_loglik(u, observations)
    theta, shocks = u[1:6], u[7:end]
    (; h_x, G, eta, tau) = rbc_state_space(theta)
    x = rbc_states(h_x, eta, shocks)
    residuals = observations - G * x
    log_shocks = -(length(shocks) * log(2 * pi) + sum(abs2, shocks)) / 2
    log_obs = -(length(residuals) * log(2 * pi * tau^2) +
                sum(abs2, residuals) / tau^2) / 2
    return log_shocks + log_obs
end
```

The [terminal-observation example in Differentiable Filters](https://julia.quantecon.org/differentiable_economics/differentiable_filters.html#reverse-mode-ad-sensitivity-of-the-terminal-observation) differentiates the first component of the final observation with respect to every process shock, the initial state, and the model parameters in one reverse pass. Here we hold the initial state fixed and differentiate $\ell_J$ at the parameters and shocks that generated the data. In an application the shock path is latent.

```{code-cell} julia
u = [theta; shocks]
joint_value, joint_score = value_and_gradient(joint_loglik, backend, u, Constant(observations))
joint_value
```

The first six derivatives correspond to the four structural parameters, the productivity shock scale, and the measurement-error scale. The joint column holds the simulated shock path fixed. The Kalman score averages the joint parameter score over shock paths conditional on the observations at the same $\theta$.

```{code-cell} julia
DataFrame(parameter = [:alpha, :beta, :delta, :rho, :sigma, :tau],
          kalman_score = round.(score; digits = 2),
          joint_score = round.(joint_score[1:6]; digits = 2))
```

The remaining $T$ entries give $\partial\ell_J/\partial\varepsilon_t$ at each date. A shock affects the predicted observations from its date onward. Its own log density also contributes $-\varepsilon_t$ to its derivative. The top strip shows the shocks and the bottom strip shows how the joint log density changes with each shock. Each has its own color scale.

```{code-cell} julia
function shock_strip(values, title)
    limit = maximum(abs, values)
    return heatmap(0.5:(length(values) + 0.5), [0.5, 1.5], permutedims(values),
                   title = title, yticks = false, color = :RdBu, clims = (-limit, limit))
end

draws = shock_strip(shocks, "Standardized productivity shocks")
slopes = shock_strip(joint_score[7:end], "Joint log density gradient by shock")
plot!(slopes, xlabel = "Shock date")
plot(draws, slopes, layout = (2, 1), size = (720, 300))
```
