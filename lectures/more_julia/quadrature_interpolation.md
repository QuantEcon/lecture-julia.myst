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

(quadrature_interpolation)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Quadrature and Interpolation

```{contents} Contents
:depth: 2
```

## Overview

In this section we will explore the related concepts of quadrature, interpolation, and discretization of continuous functions and distributions.


```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["Distributions", "FastGaussQuadrature", "Interpolations", "Plots", "QuadGK", "QuantEcon", "SpecialFunctions"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Statistics, Distributions
using QuadGK, FastGaussQuadrature, SpecialFunctions
using Interpolations, Plots
using QuantEcon
```

## Numerical Integration

Many applications require directly calculating a numerical derivative and calculating expectations.

### General Packages

Julia's [Integrals.jl](https://github.com/SciML/Integrals.jl) provides a unified interface to many quadrature backends and is differentiable with common AD systems (e.g. Zygote, ForwardDiff, Enzyme), which can be useful when an integral appears inside an optimization or learning problem.

### Adaptive Quadrature

A high accuracy solution for calculating numerical integrals is [QuadGK](https://github.com/JuliaMath/QuadGK.jl).

```{code-cell} julia
using QuadGK
@show value, tol = quadgk(cos, -2π, 2π);
```

This is an adaptive Gauss-Kronrod integration technique that's relatively accurate for smooth functions.

However, its adaptive implementation makes it slow and not well suited to inner loops.

### Gauss Legendre

Alternatively, many integrals can be done efficiently with (non-adaptive) [Gaussian quadrature](https://en.wikipedia.org/wiki/Gaussian_quadrature).

For example, using [FastGaussQuadrature.jl](https://github.com/ajt60gaibb/FastGaussQuadrature.jl)

```{code-cell} julia
x, w = FastGaussQuadrature.gausslegendre(100_000); # i.e. find 100,000 nodes

# integrates f(x) = x^2 from -1 to 1
f(x) = x^2
@show dot(w, f.(x)); # calculate integral
```

With the `FastGaussQuadrature` package you may need to deal with affine transformations to the non-default domains yourself.


### Gauss Jacobi

Another commonly used quadrature well suited to random variables with bounded support is [Gauss–Jacobi quadrature](https://en.wikipedia.org/wiki/Gauss–Jacobi_quadrature).

It provides nodes $s_n\in[-1,1]$ and weights $\omega_n$ for

$$
\int_{-1}^1 g(s)\,(1-s)^{a}(1+s)^{b}\,ds \;\approx\; \sum_{n=1}^N \omega_n\, g(s_n).
$$

For $X\sim\mathrm{Beta}(\alpha,\beta)$,

$$
\mathbb{E}[f(X)] = \int_0^1 f(x)\,\frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}\,dx,
$$

with the change of variables $s=2x-1$ (so $x=(s+1)/2$, $dx=ds/2$). This yields Gauss–Jacobi exponents $a=\beta-1$, $b=\alpha-1$ and a factor $C=2^{-(\alpha+\beta-1)}/B(\alpha,\beta)$:

$$
\mathbb{E}[f(X)] \;\approx\; C\sum_{n=1}^N \omega_n\, f\!\left(\tfrac{s_n+1}{2}\right).
$$

```{code-cell} julia
function gauss_jacobi(F::Beta, N)
    s, wj = FastGaussQuadrature.gaussjacobi(N, F.β - 1, F.α - 1)
    x = (s .+ 1) ./ 2
    C = 2.0^(-(F.α + F.β - 1.0)) / SpecialFunctions.beta(F.α, F.β)
    w = C .* wj
    return x, w
end

N = 32
F = Beta(2, 2)
F2 = Beta(0.5, 1.2)
x, w = gauss_jacobi(F, N)
x2, w2 = gauss_jacobi(F2, N)
f(x) = x^2
@show dot(w, f.(x)), mean(f.(rand(F, 1000)))
@show dot(w2, f.(x2)), mean(f.(rand(F2, 1000)));
```

## Gauss Hermite

Many expectations are of the form $\mathbb{E}\left[f(X)\right]\approx \sum_{n=1}^N w_n f(x_n)$ where $X \sim N(0,1)$.  Alternatively, integrals of the form $\int_{-\infty}^{\infty}f(x) exp(-x^2) dx$.

Gauss-hermite quadrature provides weights and nodes of this form, where the `normalize = true` argument provides the appropriate rescaling for the normal distribution.

Through a change of variables this can be used to calculate expectations of $N(\mu,\sigma^2)$ variables, through

```{code-cell} julia
function gauss_hermite_normal(N::Integer, mu::Real, sigma::Real)
    s, w = FastGaussQuadrature.gausshermite(N; normalize = true)

    # X ~ N(mu, sigma^2), X \sim mu + sigma N(0,1) we transform the standard-normal nodes
    x = mu .+ sigma .* s
    return x, w
end

N = 32
x, w = gauss_hermite_normal(N, 1.0, 0.1)
x2, w2 = gauss_hermite_normal(N, 0.0, 0.05)
f(x) = x^2
@show dot(w, f.(x)), mean(f.(rand(Normal(1.0, 0.1), 1000)))
@show dot(w2, f.(x2)), mean(f.(rand(Normal(0.0, 0.05), 1000)));
```

## Gauss Laguerre

Another quadrature scheme appropriate integrals defined on $[0,\infty]$ is Gauss Laguerre, which approximates integrals of the form $\int_0^{\infty} f(x) x^{\alpha} \exp(-x) dx \approx \sum_{n=1}^N w_n f(x_n)$.

One application is to calculate expectations of exponential variables.  The PDF of an exponential distribution with parameter $\theta$ is $f(x;\theta) = \frac{1}{\theta}\exp(-x/\theta)$.  With a change of variables we can use Gauss Laguerre quadrature

```{code-cell} julia
function gauss_laguerre_exponential(N, theta)
    #   E[f(X)] = \int_0^\infty f(x) (1/theta) e^{-x/theta} dx = \int_0^\infty f(theta*y) e^{-y} dy.
    s, w = FastGaussQuadrature.gausslaguerre(N)  # alpha = 0 (default)
    x = theta .* s
    return x, w
end

N = 64
theta = 0.5
x, w = gauss_laguerre_exponential(N, theta)
f(x) = x^2 + 1
@show dot(w, f.(x)), mean(f.(rand(Exponential(theta), 1_000)))
```

Similarly, the Gamma distribution with shape parameter $\alpha$ and scale $\theta$ has PDF $f(x; \alpha, \theta) = \frac{x^{\alpha-1} e^{-x/\theta}}{\Gamma(\alpha) \theta^\alpha}$ for $x > 0$ with $\Gamma(\cdot)$ the Gamma special function.

Using a change of variable and Gauss Laguerre quadrature

```{code-cell} julia
function gauss_laguerre_gamma(N, alpha, theta)
    # For Gamma(shape=alpha, scale=theta) with pdf
    #   x^{alpha-1} e^{-x/theta} / (Gamma(alpha) theta^alpha)
    # change variable y = x/theta -> x = theta*y, dx = theta dy
    # E[f(X)] = 1/Gamma(alpha) * ∫_0^∞ f(theta*y) y^{alpha-1} e^{-y} dy
    # FastGaussQuadrature.gausslaguerre(N, a) returns nodes/weights for
    # ∫_0^∞ g(y) y^a e^{-y} dy, so pass a = alpha - 1.

    s, w = FastGaussQuadrature.gausslaguerre(N, alpha - 1)
    x = theta .* s
    w = w ./ SpecialFunctions.gamma(alpha)
    return x, w
end

N = 256
alpha = 7.0
theta = 1.1
x, w = gauss_laguerre_gamma(N, alpha, theta)
f(x) = x^2 + 1
@show dot(w, f.(x)), mean(f.(rand(Gamma(alpha, theta), 100_000)))
```

## High-Dimensional Integration and Monte Carlo

Tensor-product Gaussian quadrature over $N$ independent shocks $X \sim \mathcal{N}(0, I_N)$ requires $K^N$ nodes (e.g., $3^N$ for 3-point Gauss–Hermite), making product grids infeasible beyond small $N$ {cite}`Judd1998`.
For smooth $1/N$-scaled functions $f : \mathbb{R}^N \to \mathbb{R}$, Gaussian concentration of measure implies $\mathrm{Var}(f(X)) = O(1/N)$, so even small-$M$ Monte Carlo avoids the curse of dimensionality ({cite}`vershynin2018high`, Theorem 5.2.2; {cite}`wainwright2019high`, Theorem 2.26).

Choosing between Gaussian draws and discrete cubature stencils introduces a **bias–variance tradeoff**: matching low-order coordinate sample moments cuts estimator variance from $O(N^{-1} M^{-1})$ to $O(N^{-2} M^{-1})$ on smooth integrands, while introducing non-vanishing bias as $M \to \infty$ (especially on non-smooth functions).

To estimate $\mathbb{E}[f(X)]$, stack $M$ draw vectors $X^{(1)}, \dots, X^{(M)} \in \mathbb{R}^N$ as the columns of $W = [X^{(1)} \;\cdots\; X^{(M)}] \in \mathbb{R}^{N \times M}$ (so entry $W_{n,m} = X^{(m)}_n$ is coordinate $n$ of draw $m$) and form the sample average $\hat{\mu}_M = \frac{1}{M}\sum_{m=1}^M f(X^{(m)})$:

* **Raw Monte Carlo (`:raw`):** draws $W_{n,m} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$; unbiased with variance $O(N^{-1} M^{-1})$ {cite}`Rust1997,glasserman2003monte`.
* **Antithetic variates (`:antithetic`, $2 \mid M$):** draws $Z \in \mathbb{R}^{N \times (M/2)}$ with i.i.d. $\mathcal{N}(0, 1)$ entries and pairs $W = [Z \;\; -Z]$; unbiased, cancels all odd coordinate sample moments identically (exact for linear $f(X)$ even at $M = 2$), and lowers constants while keeping $O(N^{-1} M^{-1})$ variance on general nonlinear $f$ ({cite}`hammersley1956new`; {cite}`glasserman2003monte`, Section 4.2).
* **Stratified Rademacher (`:rademacher`, $2 \mid M$):** draws $Z \in \{-1, +1\}^{N \times (M/2)}$ uniformly and pairs $W = [Z \;\; -Z]$; fixes coordinate sample moments 1–3 identically ($W_{n,m}^2 \equiv 1$), cutting variance on smooth $1/N$-scaled functions to $O(N^{-2} M^{-1})$ while adding bias from fourth-moment mismatch ($1 \neq 3$) and discrete support ({cite}`hutchinson1990stochastic`, Proposition 1; {cite}`stroud1971approximate`; {cite}`vershynin2018high`, Theorem 6.2.1).
* **Stratified 3-point Gauss–Hermite (`:hermite3`, $6 \mid M$):** partitions $M$ into $S = M/6$ six-draw blocks over $\{-\sqrt{3}, 0, +\sqrt{3}\}$ with weights $\{1/6, 2/3, 1/6\}$, assigning every coordinate one $+\sqrt{3}$, one $-\sqrt{3}$, and four $0$s per block by placing a random $\pm\sqrt{3}$ in one of 3 slots in $Z$ and pairing $W = [Z \;\; -Z]$. This fixes coordinate sample moments 1–5 identically to $(0, 1, 0, 3, 0)$, achieving $O(N^{-2} M^{-1})$ variance and eliminating fourth-moment bias on smooth functions, though bias persists on non-smooth functions ({cite}`duersch2024projective`, Theorem 3.1; {cite}`golub1969calculation,Judd1998,mckay1979comparison`).

Coordinatewise stratification across draws is essential for the $O(N^{-2} M^{-1})$ variance rate.
Unpaired i.i.d. Rademacher draws leave coordinate sample means $\frac{1}{M}\sum_{m=1}^M W_{n,m}$ random, while i.i.d. draws from $\{-\sqrt{3}, 0, +\sqrt{3}\}$ with probabilities $\{1/6, 2/3, 1/6\}$ (even paired as $[Z \;\; -Z]$) leave the count of zeros per coordinate random so $\frac{1}{M}\sum_{m=1}^M W_{n,m}^2$ fluctuates.
Both unstratified variants revert to $O(N^{-1} M^{-1})$ variance while still incurring discrete-support bias.

```{code-cell} julia
using Random

function draw_samples(N, M, scheme = :raw)
    if scheme == :raw
        return randn(N, M)
    elseif scheme == :antithetic
        @assert iseven(M)
        Z = randn(N, M ÷ 2)
        return [Z -Z]
    elseif scheme == :rademacher
        @assert iseven(M)
        Z = rand((-1.0, 1.0), N, M ÷ 2)
        return [Z -Z]
    elseif scheme == :hermite3
        @assert M % 6 == 0
        S = M ÷ 6
        Z = zeros(N, 3 * S)
        for s in 1:S, n in 1:N
            Z[n, 3 * (s - 1) + rand(1:3)] = rand((-1.0, 1.0)) * sqrt(3.0)
        end
        return [Z -Z]
    else
        error("Unknown scheme: $scheme")
    end
end

Random.seed!(42)
w = randn(128)
@show abs(mean(draw_samples(128, 2, :antithetic)' * w))  # 0.0 for linear f
W_h3 = draw_samples(100, 6, :hermite3)
@show [maximum(abs.(mean(W_h3 .^ p, dims = 2) .- target))
       for (p, target) in enumerate((0.0, 1.0, 0.0, 3.0, 0.0))]
```

### Test Functions and Control-Variate Baselines

We compare the four schemes on two $1/N$-scaled test functions $f : \mathbb{R}^N \to \mathbb{R}$ of the form $f(x) = g(\bar{y}(x))$, where $\bar{y}(x) = \frac{1}{N}\sum_{n=1}^N y(x_n)$ has a known analytical mean $\mu_y = \mathbb{E}[y(X_n)]$ under $X \sim \mathcal{N}(0, I_N)$.
To measure small biases accurately without millions of Monte Carlo draws, we define the first-order control-variate integrand

$$
f_{\text{cv}}(x) = f(x) - g'(\mu_y)\bigl(\bar{y}(x) - \mu_y\bigr), \qquad \mathbb{E}[f_{\text{cv}}(X)] = \mathbb{E}[f(X)].
$$

Because $\mathbb{E}[\bar{y}(X) - \mu_y] = 0$, subtracting this first-order Taylor term around $\mu_y$ keeps the baseline estimator unbiased while canceling the leading $O(1/N)$ variance, allowing $M_{\text{base}} = 4000$ antithetic draws to yield tight baseline expectations.

#### Scaled Shifted Norm

Shifting $x$ by $+1$ breaks even symmetry $f(-x) = f(x)$ (which would otherwise double `:antithetic` variance and give `:rademacher` zero variance):

$$
f_{\text{norm}}(x) = \frac{\|x + \mathbf{1}_N\|_2}{\sqrt{N}} = \sqrt{\bar{y}_{\text{norm}}(x)}, \qquad \bar{y}_{\text{norm}}(x) = \frac{1}{N}\sum_{n=1}^N (x_n + 1)^2 = f_{\text{norm}}(x)^2.
$$

With $g(u) = \sqrt{u}$ and $\mu_{\text{norm},y} = \mathbb{E}[(X_n + 1)^2] = 2$, we have $g'(2) = \frac{1}{2\sqrt{2}}$, giving

$$
f_{\text{norm,cv}}(x) = f_{\text{norm}}(x) - \frac{f_{\text{norm}}(x)^2 - 2}{2\sqrt{2}}.
$$

```{code-cell} julia
f_norm(x) = sqrt(mean(v -> (v + 1.0)^2, x))

function f_norm_cv(x)
    f_val = f_norm(x)
    return f_val - (f_val^2 - 2.0) / (2 * sqrt(2))
end
```

#### Generalized Mean with Pointwise Max

For $\nu > 0$ (setting $\nu = 0.75$), the pointwise $\max$ introduces a non-smooth kink at zero:

$$
f_{\text{gm}}(x; \nu) = \left(\bar{y}_{\text{gm}}(x; \nu)\right)^{1/\nu}, \qquad \bar{y}_{\text{gm}}(x; \nu) = \frac{1}{N}\sum_{n=1}^N \max(0, x_n)^\nu = f_{\text{gm}}(x; \nu)^\nu.
$$

For $X_n \sim \mathcal{N}(0, 1)$, the exact inner moment is

$$
\mu_y(\nu) = \mathbb{E}[\max(0, X_n)^\nu] = \frac{2^{\nu/2 - 1}}{\sqrt{\pi}}\,\Gamma\!\left(\frac{\nu + 1}{2}\right)
$$

and $g(u) = u^{1/\nu}$ has $g'(\mu_y(\nu)) = \frac{\mu_y(\nu)^{1/\nu - 1}}{\nu}$, giving

$$
f_{\text{gm,cv}}(x; \nu) = f_{\text{gm}}(x; \nu) - \frac{\mu_y(\nu)^{1/\nu - 1}}{\nu}\bigl(f_{\text{gm}}(x; \nu)^\nu - \mu_y(\nu)\bigr).
$$

```{code-cell} julia
f_gm(x, nu = 0.75) = mean(v -> max(0.0, v)^nu, x)^(1 / nu)
mu_y(nu = 0.75) = 2.0^(nu / 2 - 1) / sqrt(pi) * gamma((nu + 1) / 2)

function f_gm_cv(x, nu = 0.75)
    f_val = f_gm(x, nu)
    mu = mu_y(nu)
    return f_val - (mu^(1 / nu - 1) / nu) * (f_val^nu - mu)
end
```

### Variance, Bias, and RMSE Experiments

We compute the baseline expectations using $M_{\text{base}} = 4000$ antithetic draws with `f_norm_cv` and `f_gm_cv`, and define `mc_stats` to evaluate sample variance, absolute bias, and RMSE across schemes.

```{code-cell} julia
function mc_stats(N, M, scheme, R, mu_norm, mu_gm)
    est_norm = zeros(R)
    est_gm = zeros(R)
    for r in 1:R
        X = draw_samples(N, M, scheme)
        est_norm[r] = mean(f_norm, eachcol(X))
        est_gm[r] = mean(f_gm, eachcol(X))
    end
    var_norm = var(est_norm)
    var_gm = var(est_gm)
    bias_norm = abs(mean(est_norm) - mu_norm)
    bias_gm = abs(mean(est_gm) - mu_gm)
    rmse_norm = sqrt(bias_norm^2 + var_norm)
    rmse_gm = sqrt(bias_gm^2 + var_gm)
    return (; var_norm, var_gm, bias_norm, bias_gm, rmse_norm, rmse_gm)
end

Ns = [32, 64, 128, 256, 512, 1024, 2048]
schemes = (:raw, :antithetic, :rademacher, :hermite3)

M_base = 4000
base_norm = zeros(length(Ns))
base_gm = zeros(length(Ns))
for j in eachindex(Ns)
    X = draw_samples(Ns[j], M_base, :antithetic)
    base_norm[j] = mean(f_norm_cv, eachcol(X))
    base_gm[j] = mean(f_gm_cv, eachcol(X))
end
```

First we fix $M = 6$ and vary dimension $N$:

```{code-cell} julia
R = 400
res_N = [[mc_stats(Ns[j], 6, schemes[i], R, base_norm[j], base_gm[j])
          for j in eachindex(Ns)] for i in 1:4]

function plot_schemes(xs, res, metric, title, xlabel, ylabel;
                      legend = :topright, ylims = :auto)
    colors = (:steelblue, :darkorange, :forestgreen, :crimson)
    markers = (:circle, :square, :diamond, :utriangle)
    labels = ("Raw MC", "Antithetic", "Rademacher", "Hermite-3")
    p = plot(; title, xlabel, ylabel, xscale = :log2, yscale = :log10,
             xticks = (xs[1], string.(xs[1])), legend, ylims,
             titlefontsize = 10, guidefontsize = 9, tickfontsize = 8,
             legendfontsize = 7)
    for i in 1:4
        plot!(p, xs[i], metric.(res[i]); label = labels[i], color = colors[i],
              marker = markers[i], lw = 2, ms = 3.5)
    end
    return p
end

xs_N = fill(Ns, 4)
p1 = plot_schemes(xs_N, res_N, r -> r.var_norm,
                  "Var: Scaled Norm (M = 6)", "", "Variance";
                  legend = :bottomleft)
plot!(p1, Ns, 1.8 * res_N[1][1].var_norm .* (Ns[1] ./ Ns);
      label = "O(1/N)", color = :black, ls = :dash)
plot!(p1, Ns, 0.5 * res_N[4][1].var_norm .* (Ns[1] ./ Ns) .^ 2;
      label = "O(1/N^2)", color = :gray40, ls = :dot)

p2 = plot_schemes(xs_N, res_N, r -> r.var_gm,
                  "Var: Gen. Mean (M = 6)", "", "";
                  legend = :bottomleft)
plot!(p2, Ns, 1.8 * res_N[1][1].var_gm .* (Ns[1] ./ Ns);
      label = "O(1/N)", color = :black, ls = :dash)
plot!(p2, Ns, 0.5 * res_N[3][1].var_gm .* (Ns[1] ./ Ns) .^ 2;
      label = "O(1/N^2)", color = :gray40, ls = :dot)

p3 = plot_schemes(xs_N, res_N, r -> max(r.bias_norm, 1e-7),
                  "Abs. Bias: Scaled Norm (M = 6)", "Dimension N",
                  "Absolute Bias";
                  legend = :topright, ylims = (3e-7, 3e-1))
plot!(p3, Ns, 1.8 * res_N[3][1].bias_norm .* (Ns[1] ./ Ns);
      label = "O(1/N)", color = :black, ls = :dash)

p4 = plot_schemes(xs_N, res_N, r -> max(r.bias_gm, 1e-7),
                  "Abs. Bias: Gen. Mean (M = 6)", "Dimension N", "";
                  legend = (0.58, 0.72), ylims = (1e-5, 4e-1))

plot(p1, p2, p3, p4; layout = (2, 2), size = (920, 680))
```

Both `:rademacher` and stratified `:hermite3` cut variance from $O(1/N)$ to $O(1/N^2)$; on the smooth shifted norm `:hermite3` also slashes `:rademacher`'s $O(1/N)$ fourth-moment bias, whereas on the kinked generalized mean both discrete schemes retain a persistent $O(1)$ bias.

Next we fix $N = 256$ and vary sample size $M$ (using multiples of $6$ for `:hermite3`):

```{code-cell} julia
Ms_all = [2, 4, 6, 12, 24, 48, 96]
Ms_grid = [Ms_all, Ms_all, Ms_all, [6, 12, 24, 48, 96]]
res_M = [[mc_stats(256, M, schemes[i], R, base_norm[4], base_gm[4])
          for M in Ms_grid[i]] for i in 1:4]

q1 = plot_schemes(Ms_grid, res_M, r -> r.var_norm,
                  "Var: Scaled Norm (N = 256)", "", "Variance";
                  legend = (0.62, 0.42))
plot!(q1, Ms_all, 1.8 * res_M[1][1].var_norm .* (Ms_all[1] ./ Ms_all);
      label = "O(1/M)", color = :black, ls = :dash)

q2 = plot_schemes(Ms_grid, res_M, r -> r.var_gm,
                  "Var: Gen. Mean (N = 256)", "", "";
                  legend = (0.62, 0.42))
plot!(q2, Ms_all, 1.8 * res_M[1][1].var_gm .* (Ms_all[1] ./ Ms_all);
      label = "O(1/M)", color = :black, ls = :dash)

q3 = plot_schemes(Ms_grid, res_M, r -> r.rmse_norm,
                  "RMSE: Scaled Norm (N = 256)", "Sample Size M", "RMSE";
                  legend = (0.62, 0.42))
plot!(q3, Ms_all, 1.6 * res_M[1][1].rmse_norm .* sqrt.(Ms_all[1] ./ Ms_all);
      label = "O(1/sqrt(M))", color = :black, ls = :dash)

q4 = plot_schemes(Ms_grid, res_M, r -> r.rmse_gm,
                  "RMSE: Gen. Mean (N = 256)", "Sample Size M", "";
                  legend = (0.60, 0.64))
plot!(q4, Ms_all, 1.6 * res_M[1][1].rmse_gm .* sqrt.(Ms_all[1] ./ Ms_all);
      label = "O(1/sqrt(M))", color = :black, ls = :dash)

plot(q1, q2, q3, q4; layout = (2, 2), size = (920, 680))
```

All four schemes reduce variance at $O(1/M)$, but in RMSE the biased discrete schemes plateau at their bias floor—most starkly on the kinked generalized mean—while unbiased `:antithetic` and `:raw` continue converging at $O(1/\sqrt{M})$.

```{code-cell} julia
---
tags: [remove-cell]
---
using Test
@testset "High-Dimensional Monte Carlo" begin
    @test abs(mean(draw_samples(128, 2, :antithetic)' * w)) < 1e-14
    for (p, target) in enumerate((0.0, 1.0, 0.0, 3.0, 0.0))
        @test maximum(abs.(mean(W_h3 .^ p, dims = 2) .- target)) < 1e-12
    end
    @test res_N[4][4].var_norm < res_N[2][4].var_norm < res_N[1][4].var_norm
    @test res_N[4][4].var_gm < res_N[2][4].var_gm < res_N[1][4].var_gm

    @test isapprox(mu_y(1.0), 1 / sqrt(2 * pi); atol = 1e-12)
    X_cv = draw_samples(256, 2000, :raw)
    @test var(f_norm_cv.(eachcol(X_cv))) < 1e-2 * var(f_norm.(eachcol(X_cv)))
    @test var(f_gm_cv.(eachcol(X_cv))) < 1e-2 * var(f_gm.(eachcol(X_cv)))
    @test isapprox(mean(f_norm_cv, eachcol(X_cv)), base_norm[4]; atol = 5e-4)
    @test isapprox(mean(f_gm_cv, eachcol(X_cv)), base_gm[4]; atol = 5e-4)
    @test isapprox(mean(f_norm, eachcol(X_cv)), base_norm[4]; atol = 1e-2)
    @test isapprox(mean(f_gm, eachcol(X_cv)), base_gm[4]; atol = 1e-2)
end
```


## Interpolation

In economics we often wish to interpolate discrete data (i.e., build continuous functions that join discrete sequences of points).

The package we usually turn to for this purpose is [Interpolations.jl](https://github.com/JuliaMath/Interpolations.jl).

There are a variety of options, but we will only demonstrate the convenient notations.

### Univariate with a Regular Grid

Let's start with the univariate case.

We begin by creating some data points, using a sine function

```{code-cell} julia
using Interpolations
using Plots

x = -7:7 # x points, coase grid
y = sin.(x) # corresponding y points

xf = -7:0.1:7        # fine grid
plot(xf, sin.(xf), label = "sin function")
scatter!(x, y, label = "sampled data", markersize = 4)
```

To implement linear and cubic [spline](https://en.wikipedia.org/wiki/Spline_%28mathematics%29) interpolation

```{code-cell} julia
li = LinearInterpolation(x, y)
li_spline = CubicSplineInterpolation(x, y)

@show li(0.3) # evaluate at a single point

scatter(x, y, label = "sampled data", markersize = 4)
plot!(xf, li.(xf), label = "linear")
plot!(xf, li_spline.(xf), label = "spline")
```

### Univariate with Irregular Grid

In the above, the `LinearInterpolation` function uses a specialized function
for regular grids since `x` is a `Range` type.

For an arbitrary, irregular grid

```{code-cell} julia
x = log.(range(1, exp(4), length = 10)) .+ 1  # uneven grid
y = log.(x) # corresponding y points

interp = LinearInterpolation(x, y)

xf = log.(range(1, exp(4), length = 100)) .+ 1 # finer grid

plot(xf, interp.(xf), label = "linear")
scatter!(x, y, label = "sampled data", markersize = 4, size = (800, 400))
```

At this point, `Interpolations.jl` does not have support for cubic splines with irregular grids, but there are plenty of other packages that do (e.g. [Dierckx.jl](https://github.com/kbarbary/Dierckx.jl)  and [GridInterpolations.jl](https://github.com/sisl/GridInterpolations.jl)).

### Multivariate Interpolation

Interpolating a regular multivariate function uses the same function

```{code-cell} julia
f(x, y) = log(x + y)
xs = 1:0.2:5
ys = 2:0.1:5
A = [f(x, y) for x in xs, y in ys]

# linear interpolation
interp_linear = LinearInterpolation((xs, ys), A)
@show interp_linear(3, 2) # exactly log(3 + 2)
@show interp_linear(3.1, 2.1) # approximately log(3.1 + 2.1)

# cubic spline interpolation
interp_cubic = CubicSplineInterpolation((xs, ys), A)
@show interp_cubic(3, 2) # exactly log(3 + 2)
@show interp_cubic(3.1, 2.1) # approximately log(3.1 + 2.1);
```

See [Interpolations.jl documentation](https://github.com/JuliaMath/Interpolations.jl#convenience-notation) for more details on options and settings.


## Discretization of Stochastic Processes

In many cases a stochastic process is defined on a continuous space, but numerical algorithms are ideal if the space is discretized.

For a Markov process in discrete time, this leads to a Markov chain.  See {doc}`Finite Markov Chains <../introduction_dynamics/finite_markov>` for more details.
### Discretizing an AR(1) Process

Markov chains are routinely generated as discrete approximations to {doc}`AR(1) processes <../introduction_dynamics/ar1_processes>` of the form

$$
X_{t+1} = \rho X_t + \mu + \sigma W_{t+1}
$$

Here $W_{t+1}$ is assumed to be i.i.d. and $N(0, 1)$.

When $|\rho| < 1$, the process is stationary with unconditional mean $\mu_X$ and standard deviation $\sigma_X$:

$$
\mu_X = \frac{\mu}{1-\rho}, \quad \sigma_X = \frac{\sigma}{\sqrt{1 - \rho^2}}
$$

The goal of a discretization is to find a set of discrete states, $\{x_1, \ldots, x_N\}$, and a stochastic transition matrix $P$ which best approximates the continuous dynamics.

Typically, these approximations adapt the grid of states to the variance of the stationary distribution to ensure sufficient coverage. This is usually parameterized by choosing $m > 0$ standard deviations on both sides of the stationary distribution to cover.

### Tauchen's Method (1986)

Tauchen's method {cite}`Tauchen1986` is the most common method for approximating this process with a finite state Markov chain.

Standard implementations often simplify the calculation by discretizing the zero-mean process $Z_t = X_t - \mu_X$ first, and then shifting the resulting grid.  This is equivalent due to the linearity of the AR(1) process.

The zero-mean dynamics are:

$$
Z_{t+1} = \rho Z_t + \sigma W_{t+1}
$$

The grid for $Z$, denoted $z := \{z_1, \ldots, z_N\}$, is constructed to cover $[-m \sigma_X, + m \sigma_X]$. The points are evenly spaced with step size $d$:

$$
d = \frac{z_N - z_1}{N-1}
$$

We associate each state $z_j$ with the interval $[z_j - d/2, z_j + d/2]$. To construct the transition matrix $P$, we calculate the probability of moving from $z_n$ to the interval associated with $z_j$.

Let $F$ be the CDF of the standard normal distribution.

Since $Z_{t+1} | Z_t = z_n \sim \mathcal{N}(\rho z_n, \sigma^2)$, we standardize with $\sigma$.

1. For interior points $j = 2, \ldots, N-1$:

$$
P_{nj} \approx \mathbb{P}(z_j - d/2 \leq Z_{t+1} \leq z_j + d/2\,|\,Z_t = z_n) = F\left(\frac{z_j + d/2 - \rho z_n}{\sigma}\right) - F\left(\frac{z_j - d/2 - \rho z_n}{\sigma}\right)
$$

2. For the left boundary $j = 1$:

$$
P_{n1} \approx \mathbb{P}(Z_{t+1} \leq z_1 + d/2\,|\,Z_t = z_n) = F\left(\frac{z_1 + d/2 - \rho z_n}{\sigma}\right)
$$

3. For the right boundary $j = N$:

$$
P_{nN} \approx \mathbb{P}(Z_{t+1} \geq z_N - d/2\,|\,Z_t = z_n) = 1 - F\left(\frac{z_N - d/2 - \rho z_n}{\sigma}\right)
$$

Finally, the state vector for the original process $X$ is recovered by shifting the grid: $x_n = z_n + \mu_X$.

The following code implements this procedure using Julia's vectorization syntax.

```{code-cell} julia
function tauchen(N, rho, sigma, mu, m = 3)
    @assert abs(rho) < 1
    mu_X = mu / (1 - rho)
    sigma_X = sigma / sqrt(1 - rho^2)

    # zero-centered grid and midpoints as cutoffs
    z = range(-m*sigma_X, m*sigma_X, length = N)
    d = step(z)
    midpoints = (z[1:(end - 1)] .+ d/2)'
    means = rho .* z
    Z_scores = (midpoints .- means) ./ sigma

    # Construct P: [Left Tail, Interval Diffs, Right Tail]
    F = cdf.(Normal(), Z_scores)
    P = [F[:, 1] diff(F, dims = 2) (1 .- F[:, end])]
    x = z .+ mu_X
    return (; P, mu_X, sigma_X, x)
end
```

As an example, consider the AR(1) process with parameters $\rho = 0.9$, $\mu = 0.2$, and $\sigma = 0.1$.

We can check that all rows of the transition matrix sum to one, and inspect the transition probabilities from a particular state.

```{code-cell} julia
rho = 0.9
mu = 0.2
sigma = 0.1
N = 5
(; P, x) = tauchen(N, rho, sigma, mu)
@show x
println("Row sums of P: ", sum(P, dims = 2))

state_index = 3
println("Transition probabilities from state x = $(x[state_index]):")
for j in 1:N
    println("  to x = $(x[j]): P = $(P[state_index, j])")
end
```

```{code-cell} julia
---
tags: [remove-cell]
---
using Test, QuantEcon
@testset "Tauchen vs QuantEcon" begin
    mc_qe = QuantEcon.tauchen(N, rho, sigma, mu)
    P_qe = mc_qe.p
    x_qe = mc_qe.state_values
    @test maximum(abs.(P - P_qe)) < 1e-10
    @test maximum(abs.(x - x_qe)) < 1e-10
    @test P[3, 3] ≈ 0.914679835764538  # canary: central transition probability
end
```


Note that the majority of the mass is concentrated around the diagonal, reflecting the high persistence of the AR(1) process with $\rho = 0.9$.

We can visualize these sorts of transition matrices as a heatmap to get a better sense of the structure.

Below we add more states to make it closer to the continuous process and increase the persistence.

```{code-cell} julia
N = 100
rho = 0.98
mu = 0.1
(; P, x) = tauchen(N, rho, sigma, mu)

heatmap(x, x, P,
        xlabel = "To State", ylabel = "From State",
        title = "Transition Matrix Heatmap", colorbar_title = "Probability")
```

Note that the transition matrix is highly concentrated close to the diagonal.

The exception are those close to the first and last rows, which are at the boundaries of the truncated state space.

Below we see that the majority of the transition probabilities are close to zero.

```{code-cell} julia
threshold = 1E-6
num_nonzero = sum(P .> threshold)
println("Proportion of transitions > $threshold: ", num_nonzero / (N^2))
```
