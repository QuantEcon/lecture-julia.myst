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

In this lecture, we discuss auto-differentiation in Julia and introduce some key packages.

```{code-cell} julia
---
tags: [hide-output]
---
using Pkg; pkgs = ["BenchmarkTools", "DifferentiationInterface", "Enzyme", "ForwardDiff"]; all(haskey.(Ref(Pkg.project().dependencies), pkgs)) || Pkg.add(pkgs)
using LinearAlgebra, Random
using ForwardDiff, Enzyme, Test
```

## Introduction to Differentiable Programming

Differentiable programming extends automatic differentiation (AD, sometimes called algorithmic differentiation) to complicated computer programs.
For example, we can differentiate a simulation of an economic model with respect to its parameters.

Stepping back, there are three ways to calculate the gradient or Jacobian

* Analytic derivatives / Symbolic differentiation
    * You can sometimes calculate the derivative on pen-and-paper, and potentially simplify the expression.
    * In effect, repeated applications of the chain rule, product rule, etc.
    * It is sometimes the most accurate and fastest option if there are algebraic simplifications.
    * Sometimes, symbolic computation on the computer is a good solution if the package can handle your functions. Doing algebra by hand is tedious and error-prone, but sometimes invaluable.
* Finite differences
    * For $f : \mathbb R^N \to \mathbb R^M$, forward differences use one evaluation at $x$ and one more per input to approximate the Jacobian.
    * A large step $\Delta$ increases truncation error. A very small step can amplify roundoff error.
    * Packages such as [FiniteDiff.jl](https://docs.sciml.ai/FiniteDiff/stable/) help choose the step size.
    * If a function is $\mathbb R^N \to \mathbb R$ for a large $N$, this requires $O(N)$ function evaluations.

$$
\partial_{x_i}f(x_1,\ldots x_N) \approx \frac{f(x_1,\ldots x_i + \Delta,\ldots x_N) - f(x_1,\ldots x_i,\ldots x_N)}{\Delta}
$$

* Automatic Differentiation
    * Apply the **chain rule** numerically as we evaluate the program.
    * Just as with analytic derivatives, we can establish rules for individual functions, such as $d\sin(x) = \cos(x)\,dx$.

AD has two basic approaches, forward and reverse mode, which differ in the order of evaluating the chain rule. Mixed mode is also possible.

* For $f : \mathbb R \to \mathbb R^M$, one forward pass gives all $M$ derivatives.
* For $f : \mathbb R^N \to \mathbb R$, one reverse pass after the function evaluation gives the entire gradient.

We will explore two types of automatic differentiation in Julia (and discuss a few packages which implement them).  For both, remember the [chain rule](https://en.wikipedia.org/wiki/Chain_rule)

$$
\frac{dy}{dx} = \frac{dy}{dw} \cdot \frac{dw}{dx}
$$

**Forward mode** starts with a change in $x$ and propagates it through $w$ to $y$.
**Reverse mode** first evaluates the function, then works back from $y$ through $w$ to $x$.

Consider the function

$$
f(x_1, x_2) = x_1 x_2 + \sin(x_1)
$$

And rewrite this as a function which contains a sequence of simple operations and temporaries.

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

In forward-mode AD, you first choose an input direction (called *seeding*), and then evaluate the chain rule from inputs to outputs.

For example, with our $f(x_1, x_2)$ example above, if we wanted to calculate the derivative with respect to $x_1$ then
we can seed the setup accordingly.  $\frac{\partial  w_1}{\partial  x_1} = 1$ since we are taking the derivative of it, while $\frac{\partial  w_2}{\partial  x_1} = 0$.

Following through with these, redo all of the calculations for the derivative in parallel with the function itself.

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

Since these two could be done at the same time, we say there is "one pass" required for this calculation.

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

Using the generic programming in Julia, it is easy to define a new dual number type which can encapsulate the pair $(x, x')$ and provide definitions for
all of the basic operations.  Each definition then has the chain-rule built into it.

With this approach, the "seed" process is simply the creation of the $\epsilon$ for the underlying variable.

So if we have the function $f(x_1, x_2)$ and we wanted to find the derivative $\partial_{x_1} f(3.8, 6.9)$, we would seed them with the dual numbers $x_1 \to (3.8, 1)$ and $x_2 \to (6.9, 0)$.

If you then follow all of the same scalar operations above with a seeded dual number, it will calculate both the function value and the derivative in a single "sweep" and without modifying any of your (generic) code.

### ForwardDiff.jl

Dual-numbers are at the heart of one of the AD packages we have already seen.

```{code-cell} julia
Random.seed!(1234)
h(x) = sin(x[1]) + x[1] * x[2] + sinh(x[1] * x[2]) # multivariate
x = [1.4, 2.2]
@show ForwardDiff.gradient(h, x) # use AD, seeds from x

# A function of many variables
f(x) = sum(sin, x) + prod(tan, x) * sum(sqrt, x)
g(x) = ForwardDiff.gradient(f, x) # g returns the gradient of f
g(rand(5)) # gradient at a random point
# ForwardDiff.hessian(f, x) gives the Hessian at x
```

We can even auto-differentiate complicated functions with embedded iterations.

```{code-cell} julia
function squareroot(x) #pretending we don't know sqrt()
    z = x # Initial starting point for Newton's method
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

Efficient implementations of reverse mode differ in how they store or recompute intermediate values for the backward pass.

Many reverse-mode packages are connected to machine-learning packages, since the efficient gradients of $\mathbb R^N \to \mathbb R$ loss functions are necessary for the gradient descent optimization algorithms used in machine learning.

Some options in Julia are

- [ReverseDiff.jl](https://github.com/JuliaDiff/ReverseDiff.jl), which can record and reuse a sequence of operations.
- [Zygote.jl](https://github.com/FluxML/Zygote.jl), widely used with Flux.jl, with [limitations on array mutation](https://fluxml.ai/Zygote.jl/stable/limitations/).
- [Mooncake.jl](https://github.com/chalk-lab/Mooncake.jl), a Julia-native reverse-mode AD package.
- [Enzyme.jl](https://enzymead.github.io/Enzyme.jl/stable/), which supports both forward and reverse mode and can differentiate in-place functions.

We use Enzyme for the simulations and filters in later lectures.

## Introduction to Enzyme

[Enzyme.jl](https://enzymead.github.io/Enzyme.jl/stable/) differentiates the intermediate representation that Julia generates for the LLVM compiler.
This lets us differentiate through loops and in-place array operations.
For calls to external libraries, Enzyme needs access to the implementation or a derivative rule for the operation.

```{note}
Enzyme.jl is under active development. Some of the patterns shown here may change in future releases. Compilation times can be very slow, and performance intuition is not always straightforward. When diagnosing an error, try isolating the smallest calculation that reproduces it.
```

However, this power does make usage somewhat more challenging, as you need to ensure the compiler-generated code conforms to certain patterns.

Enzyme supports **forward mode** for problems with few inputs, **reverse mode** for gradients of scalar loss functions, and nested differentiation for computing Hessians.

While `ForwardDiff.jl` is often easier for simple problems, Enzyme is capable of high-performance differentiation typically used in scientific computing and scientific machine learning (e.g., differentiable simulations and sensitivity analysis of differential equations).

### Comparison to the Python Ecosystem

JAX and PyTorch also support automatic differentiation. A practical difference for our examples is how we update arrays in place.

```{note}
In [JAX](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html), an array update such as `x.at[i].set(a)` returns a new array, and the compiler can often reuse the original storage.
With Enzyme, we can differentiate Julia code that writes directly into an array using `x[i] = a`.
[Flax NNX](https://flax.readthedocs.io/en/latest/nnx_basics.html) also lets us work with mutable model state in JAX.
```

### Lux.jl: Neural Networks in Julia

Enzyme can be paired with frameworks like [Lux.jl](https://github.com/LuxDL/Lux.jl) to implement neural networks.

[Lux.jl](https://lux.csail.mit.edu/stable/) passes the parameters and state of a neural network explicitly.
This lets us choose the parameters to differentiate while holding other inputs fixed, just as we do with model parameters and simulated shocks in {doc}`differentiable dynamics <../differentiable_economics/differentiable_dynamics>`.
This is consistent with the split/merge pattern in [Flax NNX](https://flax.readthedocs.io/en/latest/guides/performance.html#functional-training-loop).

### Reactant.jl: The Bridge to TPUs and XLA

[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl) compiles Julia code for CPUs, GPUs and TPUs.

In particular, Reactant lowers Julia code and its Enzyme derivatives to MLIR (Multi-Level Intermediate Representation) and StableHLO.
Like JAX, it can then use the XLA compiler to optimize operations such as matrix multiplication and convolution.

See [the Lux.jl documentation](https://github.com/LuxDL/Lux.jl?tab=readme-ov-file#reactant--enzyme) for an example combining Lux, Reactant, and Enzyme for a single Neural Network.

### Writing Enzyme-Differentiable Code

For small-to-medium problems, ordinary non-mutating functions (and `StaticArrays` for small fixed dimensions) work directly with `gradient` and `autodiff`, as in {doc}`differentiable dynamics <../differentiable_economics/differentiable_dynamics>` and {doc}`differentiable filters <../differentiable_economics/differentiable_filters>` (and with `jacobian` via `DifferentiationInterface` in {doc}`differentiable perturbations <../differentiable_economics/differentiable_perturbations>`). For larger numerical routines or hot loops, we often mutate preallocated buffers, avoid hidden allocations, and keep inputs type-stable.
Enzyme can differentiate functions that allocate temporary arrays, as in its [box model example](https://enzymead.github.io/Enzyme.jl/stable/generated/box/#Define-forward-functions).

In general, these practices also lead to very high-performance Julia code, so making code Enzyme-differentiable and high-performance often go hand-in-hand. However, these tend to be more advanced patterns than an introductory Julia user might be used to.

A common pattern when preallocating buffers is `f!(out, inputs..., params, cache)` where `params` holds model parameters (often as a named tuple) and `cache` holds temporary work arrays passed last.

In many cases the biggest change is to use in-place linear algebra. Julia provides in-place versions of many optimized BLAS and LAPACK routines.

- `mul!(y, A, x)` implements the out-of-place math `y = A * x` without allocating
- Use the five-argument form `mul!(Y, A, B, alpha, beta)` to compute $Y = \alpha A B + \beta Y$ in place (see [mul! docs](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.mul!))
- Given a factorization `F` of `A`, use `ldiv!(y, F, x)` for the in-place solve corresponding to `y = A \ x` (see [ldiv! docs](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.ldiv!))
- Access matrices column by column and use `@views` when slicing to avoid copies
- Pass buffers explicitly. Even a simple `cache = (; tmp = similar(x))` lets us reuse a temporary array across calls.
- When in doubt, use a loop.  Since it operates on compiled Julia code, Enzyme can differentiate through loops efficiently.

```{code-cell} julia
# in-place linear step with an explicit workspace
function step!(x_next, x, A, cache)
    mul!(cache.tmp, A, x) # cache.tmp = A * x
    @inbounds for i in eachindex(cache.tmp)
        # loops are encouraged, but be careful to avoid temp allocations
        cache.tmp[i] += 0.1 * i
    end
    # Copy the workspace into the output without allocating a new vector.
    copyto!(x_next, cache.tmp)
    return nothing
end

A = [0.9 0.1 0.0
     0.0 0.8 0.1
     0.0 0.0 0.7]
x = randn(3)
x_next = similar(x)
# Pass preallocated buffers as individual arguments, in a named tuple,
# or in a struct. Here we use a named tuple.
cache = (; tmp = zeros(3))

step!(x_next, x, A, cache)
x_next
```

Even without Enzyme, checking type-stability and allocations helps catch AD pain points early.

```{code-cell} julia
using BenchmarkTools
# warm-up
step!(x_next, x, A, cache)

# Check that Julia infers the return type correctly
@show @inferred step!(x_next, x, A, cache)

# Interpolate inputs so the benchmark measures the step itself
@btime step!($x_next, $x, $A, $cache)
```
This should show that 0 bytes are allocated.

The same patterns apply to more complex routines. Keep buffers explicit, avoid temporary copies of slices, and rely on in-place linear algebra to minimize allocations.

### Activity Analysis Pitfalls

Enzyme performs static activity analysis to determine which values affect derivatives.

A workspace can carry derivatives even if its initial contents have no effect on the answer.
For example, in `step!` the product `A * x` passes through `cache.tmp` on its way to `x_next`.
When we differentiate with respect to `x`, Enzyme needs [storage for the derivative of this intermediate result](https://enzymead.github.io/Enzyme.jl/stable/faq/#Activity-of-temporary-storage).

#### The "Runtime Activity" Error

You may encounter the error "Detected potential need for runtime activity."
This occurs when Enzyme cannot statically determine whether a piece of memory will carry derivatives.

Suppose `x` and `y` are vectors of the same size and type. Only `x` carries derivatives.
With `z = flag ? x : y`, the activity of `z` depends on `flag`.

If we only need the values, we can allocate `z = similar(x)` before the branch and call `copyto!(z, x)` in one branch and `copyto!(z, y)` in the other.
Now `z` has its own storage, so changing `z` leaves `x` and `y` unchanged.

When tracking down the error, check for

- Branches that return either a `Const` array or a `Duplicated` array
- Closures capturing mutable state whose activity is unclear

In these lectures we restructure the code to make the activity clear and leave runtime activity disabled.
The [Enzyme FAQ](https://enzymead.github.io/Enzyme.jl/stable/faq/#faq-runtime-activity) explains the runtime option and the extra care needed when a mutable result and its shadow share storage.

#### General Tips
- Keep array operations explicit when mixing `Const` and `Duplicated` arguments
- Pass parameters and workspaces as arguments so their activity is explicit
- Test with `EnzymeTestUtils.test_reverse` / `test_forward` to verify correctness
- When in doubt, use a loop—Enzyme differentiates through loops efficiently

### Core Concepts & Terminology

The low-level `autodiff` interface lets us specify which inputs to differentiate and where to store their derivatives.

#### The Primal vs. The Shadow

* The **primal** is a value used in the original calculation, such as `x`.
* The **shadow** holds the corresponding tangent in forward mode or adjoint in reverse mode, such as `dx`.


(enzyme-activity-rules)=
#### Fundamental Rules of Activity

When calling `autodiff`, every argument needs an "Activity" wrapper to tell Enzyme how to handle it.

1.  **Are you differentiating with respect to this argument?**
    * For data held fixed throughout the calculation, use `Const(x)`.
    * For an immutable value—such as a scalar, a named tuple of floating-point parameters, or a `StaticArray` (`SVector`, `SMatrix`)—use `Active(x)` in reverse mode to return the derivative. In forward mode, use `Duplicated(x, dx)` with the input direction `dx`.
    * For a mutable `Array` (or a container of mutable `Array`s), use `Duplicated(x, dx)`. In forward mode, `dx` supplies the direction. In reverse mode, Enzyme adds the gradient to `dx`, so initialize it to zero for each independent gradient.

2.  **Is the argument mutated (written to) inside the function?**
    * Give each buffer that carries derivatives a shadow, even if we have no interest in its initial value.
    * In `step!`, `cache` is a named tuple containing a mutable array. We use `Duplicated(cache, dcache)` because the function writes to `cache.tmp` and then reads it back.
    * If the buffer is write-only and we can discard its final primal value, we can also use `DuplicatedNoNeed(x, dx)`.

We can also specify the activity of the return value immediately after the function name.
For example, in `autodiff(Reverse, f, Active, ...)`, `Active` marks the scalar output whose gradient we want.
Enzyme can often infer this annotation.

The function `step!` returns `nothing`. In forward mode with `A` fixed, Enzyme writes `A * dx` into both `dcache.tmp` and `dx_next`.
In [reverse mode](https://enzymead.github.io/Enzyme.jl/stable/generated/autodiff/#Reverse-mode), we seed the output shadow. To differentiate `sum(x_next)` with respect to `x`, we initialize `dx_next` to ones and both `dx` and `dcache.tmp` to zeros.

We can verify forward and reverse derivatives against finite differences with [`EnzymeTestUtils.test_forward`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeTestUtils.test_forward-Tuple%7BAny,%20Any,%20Vararg%7BAny%7D%7D) and `test_reverse`. For value-returning functions without a workspace `cache`, see {ref}`simm_lss_checks`.

#### Argument Wrappers (Quick Reference)

| Wrapper | Typical use | Derivative storage |
| :--- | :--- | :--- |
| [`Const(x)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.Const) | Fixed inputs | None |
| [`Active(x)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.Active) | Immutable values (scalars, tuples of floats, `StaticArray`s) in reverse mode | Returned by `autodiff` |
| [`Duplicated(x, dx)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.Duplicated) | Mutable arrays, workspaces or forward seeds | `dx` |
| [`DuplicatedNoNeed(x, dx)`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.DuplicatedNoNeed) | Write-only output whose primal we can discard | `dx` |
| [`BatchDuplicated`](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeCore.BatchDuplicated) | Several directions at once | A tuple of shadows |

---

### Examples

#### Convenience Functions
Enzyme provides [convenience functions](https://enzymead.github.io/Enzyme.jl/stable/) to create zero-initialized shadows for us and to call `autodiff` with common patterns.

Following that documentation, we define a scalar valued function of a vector input.
Reverse mode first evaluates the function. With `ReverseWithPrimal` we can request both its value and the gradient.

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
# zeros(size(x)) also works here. make_zero preserves the type of x.
dx = Enzyme.make_zero(x)
gradient!(Reverse, dx, rosenbrock, x)
@show dx;
```

Similarly, we can execute forward-mode AD to get the gradient. We need one seed per input, and Enzyme can batch these seeds.

```{code-cell} julia
@show gradient(Forward, rosenbrock, [1.0, 2.0])
@show gradient(ForwardWithPrimal, rosenbrock, [1.0, 2.0]);
```

In the case of vector-valued functions, we can fill a Jacobian matrix. Each forward seed along a coordinate axis selects a column, and each reverse seed along an output axis selects a row.

```{code-cell} julia
f(x) = [(1.0 - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2;
        x[1] * x[2]]
@show jacobian(Forward, f, x)
@show jacobian(Reverse, f, x)
@show jacobian(ReverseWithPrimal, f, x);
```

See the [Enzyme documentation](https://enzymead.github.io/Enzyme.jl/stable/#Hessian-Vector-Product-Convenience-functions) for examples of Hessian-vector products.

#### Forward Mode

Forward mode propagates derivatives alongside the primal calculation. It is ideal for low-dimensional inputs.

For $f(x,y) = x^\top y$, holding $y$ fixed and perturbing $x$ in direction $dx$ gives $y^\top dx$.
In forward mode, `dx` is the **input tangent** (seed direction) and `autodiff` returns a 1-tuple containing the directional derivative.
In reverse mode, the gradient with respect to the input vector is **accumulated into** `dx`.

```{code-cell} julia
f(x, y) = dot(x, y)

x = [1.0, 2.0, 3.0]
y = [0.5, 1.0, 1.5]

# In forward mode, dx is the input tangent (seed direction).
# Seed with ones to get directional derivative in direction of all-ones
dx = ones(size(x))

# only unwraps the 1-tuple returned by autodiff
result = only(autodiff(Forward, f, Duplicated(x, dx), Const(y)))

# Directional derivative dot(y, dx) = 3.0
@show result;
```

For individual partial derivatives we need different seed vectors, such as the coordinate vectors.
This is why reverse mode is often preferred for gradients of scalar-valued functions with many inputs.

#### Reverse Mode

Reverse mode computes the gradient of a scalar output with respect to *all* active inputs in a single reverse pass.
For $f(x,y) = \sum_i (x_i^2 + y_i)$, the two gradients are $2x$ and a vector of ones.

```{code-cell} julia
# Define function
calc(x, y) = sum(x .^ 2 .+ y)

x = [1.0, 2.0, 3.0]
y = [0.5, 0.5, 0.5]

# 1. Initialize Shadows with Zeros
dx = Enzyme.make_zero(x) # The gradient with respect to x accumulates here
dy = Enzyme.make_zero(y) # The gradient with respect to y accumulates here

# 2. Call autodiff
# In this case we find the gradient for all arguments
autodiff(Reverse, calc, Duplicated(x, dx), Duplicated(y, dy))

@show dx  # Should be 2*x -> [2.0, 4.0, 6.0]
@show dy; # Should be a vector of ones -> [1.0, 1.0, 1.0]
```

Since the forward pass calculates the primal value, we can request it with `ReverseWithPrimal` and then examine the shadows.
We start with fresh zero shadows for this call.

```{code-cell} julia
dx = Enzyme.make_zero(x)
dy = Enzyme.make_zero(y)
autodiff(ReverseWithPrimal, calc, Duplicated(x, dx), Duplicated(y, dy))
```

#### Handling Mutation and Buffers

If a function modifies an output or workspace that carries derivatives, both its primal and its shadow must be available.

Suppose we evaluate $L(A,x) = \sum_i (Ax)_i$ using `y` to store $Ax$.
Although we only want derivatives with respect to `A` and `x`, the derivative passes through `y`.
We therefore give `y` a shadow as well.

```{code-cell} julia
# 1. Store the matrix-vector product in y
function matvec!(y, A, x)
    mul!(y, A, x)
    return nothing
end

# 2. Loss calls the mutating function, but returns a scalar (the loss).
function compute_loss!(y, A, x)
    matvec!(y, A, x)
    return sum(y) # We want the gradient of THIS scalar
end

# Setup Data
A = [2.0 0.0; 0.0 3.0]
x = [1.0, 1.0]
y = zeros(2)

# Setup Shadows
# The reverse pass needs a shadow for y to pass derivatives to A and x
dx = Enzyme.make_zero(x)
dA = Enzyme.make_zero(A)
dy = Enzyme.make_zero(y)

# 3. Calculate Gradient
#    We differentiate 'compute_loss!'.
#    Enzyme automatically seeds the scalar return value (Active) with 1.0.
autodiff(Reverse, compute_loss!, Active,
         Duplicated(y, dy),   # Intermediate buffer and its shadow
         Duplicated(A, dA),   # Gradient with respect to the matrix
         Duplicated(x, dx))   # Gradient with respect to the vector

@show dx   # A' * ones(2) = [2.0, 3.0]
@show dA;  # ones(2) * x' = [1.0 1.0; 1.0 1.0]
```

During the reverse pass, `sum` contributes a vector of ones to `dy`.
The reverse of `mul!` uses those ones to accumulate the gradients in `dx` and `dA`.
Since `mul!` overwrites `y`, the loss is independent of its initial contents and `dy` is zero on return.

## Common Interface: DifferentiationInterface.jl

[DifferentiationInterface.jl](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface/stable/) provides a common API across AD backends (used across SciML and in {doc}`differentiable perturbations <../differentiable_economics/differentiable_perturbations>`) for functions of a single active input and fixed `Constant` arguments.
For multiple active inputs or structured `NamedTuple` arguments, use Enzyme's native `gradient` and `autodiff` directly.

```{code-cell} julia
using DifferentiationInterface: AutoEnzyme, AutoForwardDiff, Constant,
                                prepare_gradient, value_and_gradient
import DifferentiationInterface as DI

loss(x, a) = (a - x[1])^2 + 100.0 * (x[2] - x[1]^2)^2
x = [1.0, 2.0]

@show value_and_gradient(loss, AutoForwardDiff(), x, Constant(1.0))
@show value_and_gradient(loss, AutoEnzyme(mode = Enzyme.Forward), x,
                         Constant(1.0))
@show value_and_gradient(loss, AutoEnzyme(mode = Enzyme.Reverse), x,
                         Constant(1.0));
```

Inside loops (such as optimization or MCMC), `prepare_gradient` sets up backend workspaces once for reuse across evaluations:

```{code-cell} julia
backend = AutoEnzyme(mode = Enzyme.Reverse)
prep = prepare_gradient(loss, backend, x, Constant(1.0))
DI.gradient(loss, prep, backend, x, Constant(1.0))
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
# Add the values and their derivatives for two dual numbers
+(x::DualNumber, y::DualNumber) = DualNumber(x.val + y.val, x.deriv + y.deriv)
# Adding a scalar leaves the derivative unchanged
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
