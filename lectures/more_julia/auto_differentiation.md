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

(auto_differentiation)=
```{raw} html
<div id="qe-notebook-header" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Automatic Differentiation

```{contents} Contents
:depth: 2
```

## Overview

In this lecture we introduce forward- and reverse-mode automatic differentiation in Julia using ForwardDiff.jl and Enzyme.jl.

```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["BenchmarkTools", "Enzyme", "ForwardDiff"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Random
using ForwardDiff, Enzyme, Test
using BenchmarkTools
```

## Introduction to Differentiable Programming

Suppose we have a Julia function that simulates a model and returns an outcome of interest.
How can we calculate the derivative of that outcome with respect to the model parameters?

* Analytic or symbolic differentiation
    * Derive a formula for the derivative by hand or with a computer algebra system.
    * Simplifying the formula can make it much cheaper to evaluate.
* Finite differences
    * For $f : \mathbb R^N \to \mathbb R^M$, forward differences use one evaluation at $x$ and one more per input to approximate the Jacobian.
    * A large step $\Delta$ increases truncation error. A very small step can amplify roundoff error.
    * Packages such as [FiniteDiff.jl](https://docs.sciml.ai/FiniteDiff/stable/) help choose the step size.

$$
\frac{\partial f(x)}{\partial x_i} \approx \frac{f(x + \Delta e_i) - f(x)}{\Delta},
$$

where $e_i$ is the $i$-th unit vector.

* Automatic differentiation (AD)
    * Start with derivative rules for elementary operations, such as $d\sin(x) = \cos(x)\,dx$.
    * Apply the chain rule numerically as we evaluate the program.

For $y = f(w)$ and $w = g(x)$, the [chain rule](https://en.wikipedia.org/wiki/Chain_rule) gives

$$
\frac{dy}{dx} = \frac{dy}{dw} \cdot \frac{dw}{dx}
$$

**Forward mode** starts with a change in $x$ and propagates it through $w$ to $y$.
**Reverse mode** first evaluates the function, then works back from $y$ through $w$ to $x$.

* For $f : \mathbb R \to \mathbb R^M$, one forward pass gives all $M$ derivatives.
* For $f : \mathbb R^N \to \mathbb R$, one reverse pass after the function evaluation gives the entire gradient.

Consider the function

$$
f(x_1, x_2) = x_1 x_2 + \sin(x_1)
$$

We can write it as a sequence of elementary operations.

```{code-cell} julia
function f(x_1, x_2)
    w_1 = x_1
    w_2 = x_2
    w_3 = w_1 * w_2
    w_4 = sin(w_1)
    w_5 = w_3 + w_4
    return w_5
end
```

Here we can identify all of the underlying functions (`*, sin, +`), and see if each has an
intrinsic derivative.  While these are obvious, with Julia we could come up with all sorts of differentiation rules for arbitrarily
complicated combinations and compositions of intrinsic operations.  In fact, there is even [a package](https://github.com/JuliaDiff/ChainRules.jl) for registering more.

### Forward-Mode Automatic Differentiation

In forward mode we choose an input direction, called the **seed**.
For the partial derivative with respect to $x_1$, the seed is $(1,0)$.
We compute the value and derivative of each intermediate variable together.

$$
\begin{array}{l|l}
f(x_1, x_2) &
\frac{\partial f(x_1,x_2)}{\partial x_1}
\\
\hline
w_1 = x_1 &
\frac{\partial  w_1}{\partial  x_1} = 1 \text{ (seed)}\\
w_2 = x_2 &
\frac{\partial   w_2}{\partial  x_1} = 0 \text{ (seed)}
\\
w_3 = w_1 \cdot w_2 &
\frac{\partial  w_3}{\partial x_1} = w_2 \cdot \frac{\partial   w_1}{\partial  x_1} + w_1 \cdot \frac{\partial   w_2}{\partial  x_1}
\\
w_4 = \sin w_1 &
\frac{\partial   w_4}{\partial x_1} = \cos w_1 \cdot \frac{\partial  w_1}{\partial x_1}
\\
w_5 = w_3 + w_4 &
\frac{\partial  w_5}{\partial x_1} = \frac{\partial  w_3}{\partial x_1} + \frac{\partial  w_4}{\partial x_1}
\end{array}
$$

For $f : \mathbb R^N \to \mathbb R^M$ with Jacobian $J$, a seed $v$ gives the directional derivative $Jv$.
Setting $v$ to the $i$-th unit vector gives column $i$ of $J$.
We need $N$ such directions for the full Jacobian, and we can process several directions together.

How can you implement forward-mode AD?  It turns out to be fairly easy with a generic programming language to make a simple example (while the devil is in the details for
a high-performance implementation).

### Forward-Mode with Dual Numbers

One way to implement forward-mode AD is to use [dual numbers](https://en.wikipedia.org/wiki/Dual_number).

Instead of working with just a real number, e.g. $x$, we will augment each with an infinitesimal $\epsilon$ and use $x + \epsilon$.

From Taylor's theorem,

$$
f(x + \epsilon) = f(x) + f'(x)\epsilon + O(\epsilon^2)
$$

where we will define the infinitesimal such that $\epsilon^2 = 0$.

With this definition, we can write a general rule for differentiation of $g(x,y)$ as the chain rule for the total derivative

$$
g(x + \epsilon, y + \epsilon) = g(x, y) + (\partial_x g(x,y) + \partial_y g(x,y))\epsilon
$$

But, note that if we keep track of the constant in front of the $\epsilon$ terms (e.g. a $x'$ and $y'$)

$$
g(x + x'\epsilon, y + y'\epsilon) = g(x, y) + (\partial_x g(x,y)x' + \partial_y g(x,y)y')\epsilon
$$

This is simply the chain rule.  A few more examples

$$
\begin{aligned}
        (x + x'\epsilon) + (y + y'\epsilon) &= (x + y) + (x' + y')\epsilon\\
(x + x'\epsilon)\times(y + y'\epsilon) &= (xy) + (x'y + y'x)\epsilon\\
\exp(x + x'\epsilon) &= \exp(x) + (x'\exp(x))\epsilon\\
        \end{aligned}
$$

Using the generic programming in Julia, it is easy to define a new dual number type which can encapsulate the pair $(x, x')$ and provide a definitions for
all of the basic operations.  Each definition then has the chain-rule built into it.

With this approach, the "seed" process is simply the creation of the $\epsilon$ for the underlying variable.

So if we have the function $f(x_1, x_2)$ and we wanted to find the derivative $\partial_{x_1} f(3.8, 6.9)$, we would seed them with the dual numbers $x_1 \to (3.8, 1)$ and $x_2 \to (6.9, 0)$.

If you then follow all of the same scalar operations above with a seeded dual number, it will calculate both the function value and the derivative in a single "sweep" and without modifying any of your (generic) code.

### ForwardDiff.jl

Dual-numbers are at the heart of one of the AD packages we have already seen.

```{code-cell} julia
Random.seed!(1234)
h(x) = sin(x[1]) + x[1] * x[2] + sinh(x[1] * x[2])
x = [1.4, 2.2]
@show ForwardDiff.gradient(h, x) # use AD, seeds from x

f(x) = sum(sin, x) + prod(tan, x) * sum(sqrt, x)
g(x) = ForwardDiff.gradient(f, x)
g(rand(5))
```

We can even auto-differentiate complicated functions with embedded iterations.

```{code-cell} julia
function squareroot(x)
    z = x
    while abs(z * z - x) > 1e-13
        z = z - (z * z - x) / (2z)
    end
    return z
end
squareroot(2.0)
```

```{code-cell} julia
dsqrt(x) = ForwardDiff.derivative(squareroot, x)
dsqrt(2.0)
```

### Reverse-Mode AD

For a vector-valued function with Jacobian $J$, reverse mode starts from an output seed $u$ and computes $J^\top u$.
If $u$ selects one output, this gives the corresponding row of $J$ as a column vector.
For a scalar loss we seed the output with $1$ to obtain the gradient with respect to all inputs.

Julia packages for reverse mode include [ReverseDiff.jl](https://github.com/JuliaDiff/ReverseDiff.jl), [Zygote.jl](https://github.com/FluxML/Zygote.jl), [Mooncake.jl](https://github.com/chalk-lab/Mooncake.jl) and [Enzyme.jl](https://enzymead.github.io/Enzyme.jl/stable/).
We use Enzyme for the simulations and filters in later lectures because it supports mutation and both modes of AD.

## Introduction to Enzyme

[Enzyme.jl](https://enzymead.github.io/Enzyme.jl/stable/) differentiates the intermediate representation that Julia generates for the LLVM compiler.
This lets us differentiate through loops and in-place array operations.
For calls to external libraries, Enzyme needs access to the implementation or a derivative rule for the operation.

### Comparison to the Python Ecosystem

JAX and PyTorch also support automatic differentiation.
In [JAX](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html), an array update such as `x.at[i].set(a)` returns a new array, and the compiler can often reuse the original storage.
With Enzyme, we can differentiate Julia code that writes directly into an array using `x[i] = a`.

### Lux.jl: Neural Networks in Julia

[Lux.jl](https://lux.csail.mit.edu/stable/) passes the parameters and state of a neural network explicitly.
This lets us choose the parameters to differentiate while holding other inputs fixed, just as we do with model parameters and simulated shocks in {doc}`differentiable dynamics <../differentiable_economics/differentiable_dynamics>`.

### Reactant.jl: The Bridge to TPUs and XLA

[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) compiles Julia functions and their Enzyme derivatives using MLIR and XLA.
Like JAX, it can target CPUs, GPUs and TPUs.
See the [Lux.jl documentation](https://lux.csail.mit.edu/stable/) for an example.

### Writing Enzyme-Differentiable Code

Enzyme can differentiate functions that allocate temporary arrays, as in its [box model example](https://enzymead.github.io/Enzyme.jl/stable/generated/box/#Define-forward-functions).
When a calculation is repeated many times, preallocating temporary arrays can reduce the cost of each call.
A common pattern is `f!(out, inputs..., params, cache)`, where `cache` holds the work arrays.

Here are some useful in-place linear algebra operations.

- `mul!(y, A, x)` implements the out-of-place math `y = A * x` without allocating
- `mul!(Y, A, B, alpha, beta)` computes $Y = \alpha A B + \beta Y$ in place (see [mul!](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.mul!))
- Given a factorization `F` of `A`, `ldiv!(y, F, x)` solves $Ay=x$ (see [ldiv!](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.ldiv!))
- Use `@views` when slicing to avoid copies

```{code-cell} julia
# in-place linear step with an explicit workspace
function step!(x_next, x, A, cache)
    mul!(cache.tmp, A, x)
    for i in eachindex(cache.tmp)
        cache.tmp[i] += 0.1 * i
    end
    copyto!(x_next, cache.tmp)
    return nothing
end

A = [0.9 0.1 0.0
     0.0 0.8 0.1
     0.0 0.0 0.7]
x = randn(3)
x_next = similar(x)
cache = (; tmp = zeros(3))

step!(x_next, x, A, cache)
x_next
```

We use `@inferred` to check that Julia correctly infers the return type and `@btime` to measure allocations.
Interpolating the inputs with `$` keeps global variable lookups out of the benchmark.

```{code-cell} julia
@inferred step!(x_next, x, A, cache)
@btime step!($x_next, $x, $A, $cache)
```

The step reuses its workspace and should allocate zero bytes.

### Activity Analysis Pitfalls

A workspace can carry derivatives even if its initial contents have no effect on the answer.
For example, in `step!` the product `A * x` passes through `cache.tmp` on its way to `x_next`.
When we differentiate with respect to `x`, Enzyme needs [storage for the derivative of this intermediate result](https://enzymead.github.io/Enzyme.jl/stable/faq/#Activity-of-temporary-storage).

#### The "Runtime Activity" Error

Suppose `x` and `y` are vectors of the same size and type. Only `x` carries derivatives.
With `z = flag ? x : y`, the activity of `z` depends on `flag`. Enzyme may report "Detected potential need for runtime activity."

If we only need the values, we can allocate `z = similar(x)` before the branch and call `copyto!(z, x)` in one branch and `copyto!(z, y)` in the other.
Now `z` has its own storage, so changing `z` leaves `x` and `y` unchanged.
The [Enzyme FAQ](https://enzymead.github.io/Enzyme.jl/stable/faq/#faq-runtime-activity) explains how Enzyme can also track activity at run time and what this means for mutable results.

### Core Concepts & Terminology

The low-level `autodiff` interface lets us specify which inputs to differentiate and where to store their derivatives.

### The Primal vs. The Shadow

* The **primal** is a value used in the original calculation, such as `x`.
* The **shadow** holds the corresponding tangent in forward mode or adjoint in reverse mode, such as `dx`.


(enzyme-activity-rules)=
### Fundamental Rules of Activity
The choice of wrapper depends on the derivative we want.

* Use `Const(x)` for data held fixed throughout the calculation.
* For a scalar input, use `Duplicated(x, dx)` with a seed `dx` in forward mode and `Active(x)` to return its derivative in reverse mode.
* For an array of inputs, use `Duplicated(x, dx)`. In forward mode we supply the direction in `dx`. In reverse mode Enzyme adds the gradient to `dx`, so start with a zero shadow for each independent gradient.
* Give each output or workspace that carries derivatives a shadow. In `step!` we pass `Duplicated(x_next, dx_next)` and `Duplicated(cache, dcache)`.

We can also specify the activity of the return value immediately after the function name.
For example, in `autodiff(Reverse, f, Active, ...)`, `Active` marks the scalar output whose gradient we want.
Enzyme can often infer this annotation.

The function `step!` returns `nothing`. In forward mode with `A` fixed, Enzyme writes `A * dx` into both `dcache.tmp` and `dx_next`.
In [reverse mode](https://enzymead.github.io/Enzyme.jl/stable/generated/autodiff/#Reverse-mode), we seed the output shadow. To differentiate `sum(x_next)` with respect to `x`, we initialize `dx_next` to ones and both `dx` and `dcache.tmp` to zeros.

To check the forward tangents with [`EnzymeTestUtils.test_forward`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeTestUtils.test_forward-Tuple%7BAny,%20Any,%20Vararg%7BAny%7D%7D), we wrap the function and return every argument it mutates, here `x_next` and `cache`.
We use this pattern in {ref}`simm_lss_checks`.

### Argument Wrappers (Quick Reference)

| Wrapper | Typical use | Derivative storage |
| :--- | :--- | :--- |
| [`Const(x)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.Const) | Fixed inputs | None |
| [`Active(x)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.Active) | Scalar input in reverse mode | Returned by `autodiff` |
| [`Duplicated(x, dx)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.Duplicated) | Arrays, workspaces or forward seeds | `dx` |
| [`DuplicatedNoNeed(x, dx)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.DuplicatedNoNeed) | Write-only output whose primal we can discard | `dx` |
| [`BatchDuplicated`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.BatchDuplicated) | Several directions at once | A tuple of shadows |

---

### Examples

### Convenience Functions
Enzyme's [convenience functions](https://enzymead.github.io/Enzyme.jl/stable/) can set up the shadows for us.
For example, `gradient` computes the gradient of the Rosenbrock function, and `ReverseWithPrimal` also returns its value.

```{code-cell} julia
rosenbrock(x) = (1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2

# Use Reverse-mode AD
x = [1.0, 2.0]
@show gradient(Reverse, rosenbrock, x)
# Return a tuple with the "primal" (i.e., function value) and grad
@show gradient(ReverseWithPrimal, rosenbrock, x);
```

With a preallocated gradient vector, we can use an in-place version
```{code-cell} julia
dx = Enzyme.make_zero(x)
gradient!(Reverse, dx, rosenbrock, x)
@show dx;
```

Forward mode gives the same gradient using one seed per input. Enzyme can batch these seeds.

```{code-cell} julia
@show gradient(Forward, rosenbrock, [1.0, 2.0])
@show gradient(ForwardWithPrimal, rosenbrock, [1.0, 2.0]);
```

For vector-valued functions, forward seeds select columns of the Jacobian and reverse seeds select rows.

```{code-cell} julia
f(x) = [(1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2;
        x[1] * x[2]]
@show jacobian(Forward, f, x)
@show jacobian(Reverse, f, x)
@show jacobian(ReverseWithPrimal, f, x);
```

See the [Enzyme documentation](https://enzymead.github.io/Enzyme.jl/stable/#Hessian-Vector-Product-Convenience-functions) for examples of Hessian-vector products.

### Forward Mode

For $f(x,y) = x^\top y$, holding $y$ fixed and perturbing $x$ in direction $dx$ gives $y^\top dx$.

```{code-cell} julia
f(x, y) = dot(x, y)

x = [1.0, 2.0, 3.0]
y = [0.5, 1.0, 1.5]

dx = ones(length(x))
result = autodiff(Forward, f, Duplicated(x, dx), Const(y))
only(result)
```

With a seed of ones, the directional derivative is $\sum_i y_i = 3$.

### Reverse Mode

For the scalar function $f(x,y) = \sum_i (x_i^2 + y_i)$, the two gradients are $2x$ and a vector of ones.
We can compute both in one reverse pass.

```{code-cell} julia
calc(x, y) = sum(x .^ 2 .+ y)

x = [1.0, 2.0, 3.0]
y = [0.5, 0.5, 0.5]

dx = Enzyme.make_zero(x)
dy = Enzyme.make_zero(y)
autodiff(Reverse, calc, Duplicated(x, dx), Duplicated(y, dy))

@show dx
@show dy;
```

With `ReverseWithPrimal` we can also recover the function value. We start with fresh zero shadows.

```{code-cell} julia
dx = Enzyme.make_zero(x)
dy = Enzyme.make_zero(y)
autodiff(ReverseWithPrimal, calc, Duplicated(x, dx), Duplicated(y, dy))
```

### Handling Mutation and Buffers

Suppose we evaluate $L(A,x) = \sum_i (Ax)_i$ using `y` to store $Ax$.
Although we only want derivatives with respect to `A` and `x`, the derivative passes through `y`.
We therefore give `y` a shadow as well.

```{code-cell} julia
function compute_loss!(y, A, x)
    mul!(y, A, x)
    return sum(y)
end

A = [2.0 0.0; 0.0 3.0]
x = [1.0, 1.0]
y = zeros(2)
dx = Enzyme.make_zero(x)
dA = Enzyme.make_zero(A)
dy = Enzyme.make_zero(y)

autodiff(Reverse, compute_loss!, Active,
         Duplicated(y, dy), Duplicated(A, dA), Duplicated(x, dx))

@show dx
@show dA;
```

## Exercises

### Exercise 1

Implementing forward-mode auto-differentiation is very easy in Julia since it is generic. In this exercise, you will fill in a few of the operations required for a simple AD implementation.

First, we need to provide a type to hold the dual.

```{code-cell} julia
struct DualNumber{T} <: Real
    val::T
    deriv::T
end
```

Here we have made it a subtype of `Real` so that it can pass through functions expecting Reals.

We can add a variety of chain rule definitions by importing the appropriate functions and adding DualNumber versions. For example

```{code-cell} julia
import Base: +, *, -, ^, exp
+(x::DualNumber, y::DualNumber) = DualNumber(x.val + y.val, x.deriv + y.deriv)
+(x::DualNumber, a::Number) = DualNumber(x.val + a, x.deriv)
+(a::Number, x::DualNumber) = x + a
```

With that, we can seed a dual number and find simple derivatives,

```{code-cell} julia
f(x, y) = 3.0 + x + y

x = DualNumber(2.0, 1.0)  # x -> 2.0 + 1.0\epsilon
y = DualNumber(3.0, 0.0)  # i.e. y = 3.0, no derivative

# seeded calculates both the function and the d/dx gradient!
f(x, y)
```

For this assignment:

1. Add AD rules for the other operations: `*`, `-`, `^`, `exp`.
2. Come up with some examples of univariate and multivariate functions combining those operations and use your AD implementation to find the derivatives.
