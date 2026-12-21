# Shared AI Code Instructions

This repository builds QuantEcon Julia lectures using JupyterBook + MyST Markdown + MyST-NB execution.

## Quick Reference

**Install version-free Julia kernel (one-time setup):**
```bash
julia -e 'using Pkg; Pkg.add("IJulia"); using IJulia; installkernel("Julia", "--project=@.", specname="julia")'
```

**Build lectures:**
```bash
source .venv/bin/activate
jb build lectures
```

**Run Julia directly:**
```bash
julia --project=lectures
```

**Error logs location:**
```
lectures/_build/html/reports/<subpath>/<notebook>.err.log
```

## Auto-Approved Commands

The following commands are safe to run without confirmation:
- `source .venv/bin/activate`
- `jb build lectures`
- `julia --project=lectures`
- Reading/viewing files in `lectures/_build/html/reports/`

## Workflow: After Editing Lectures

After editing any lecture `.md` file, always verify the build:
1. Activate environment: `source .venv/bin/activate`
2. Build: `jb build lectures`
3. Check for warnings/errors in output
4. If failures occur, inspect logs in `lectures/_build/html/reports/`

---

## Julia Code Style

Follow the [SciML Style Guide](https://github.com/SciML/SciMLStyle) and local [style.md](style.md). Use SciML formatting conventions: ~80-character line margin, 4-space indentation, YAS-style multi-line argument nesting, spaces around `=` in keyword arguments, no `::Any` on untyped fields, and ASCII identifiers.

### Naming and Functions
- Non-mutating vs. mutating: `f` vs. `f!`
- Use short-form `f(x) = x^2` for one-liners
- **Never** use `begin` blocks for function definitions
- **Never** use `f = x -> x^2` unless the lambda is not bound to a name
- Explicit `using` statements
- Use fixed seeds for reproducibility

### Control Flow and Loops
- Prefer `if` conditionals over `&&`: `if phi > remaining; continue; end` not `phi > remaining && continue`
- Prefer `for i in 1:N` over `for i = 1:N`

### Performance
- Use `@inbounds` and `@views` where appropriate
- Use broadcasting, comprehensions, vectorization where appropriate

### Parameters and Return Values
Following SciML style, use a standardized `p` argument for parameters:
```julia
f(x, p) = p.alpha * x^2  # p is a named tuple
```

**Named tuples over structs for parameters:**
```julia
p = (; alpha = 0.5, n = 10)
```

**Unpack in functions:**
```julia
function f(x, p)
    (; alpha, n) = p
    # ...
end
```

**Use shorthand for return named tuples:**
```julia
# Good
function f(x)
    a = x^2
    b = x + 1
    return (; a, b)
end

# Avoid
function f(x)
    a = x^2
    b = x + 1
    return (; a = a, b = b)
end
```

### Variable Naming
Reuse variable names across scopes where possible:
```julia
# Good
f(x) = x^2
x = 5
y = f(x)

# Avoid
f(x) = x^2
x_val = 5
y = f(x_val)
```

When unsure, imitate existing notebooks in `lectures/`.

---

## Differentiable Code (Enzyme.jl)

Default to clean, type-stable core-Julia code close to the math and high-level `Enzyme.gradient` / `Enzyme.jacobian` (or `DifferentiationInterface`), using `StaticArrays` (`SVector`, `SMatrix`) when dimensions are small and fixed. Reserve `@views`, `mul!`, and preallocated `cache` workspaces for larger dense problems or hot loops where profiling shows allocation/GC overhead matters.

**Primary AD targets:** Enzyme.jl (main), ForwardDiff.jl (occasional)

**Documentation:** https://enzymead.github.io/Enzyme.jl/stable/

### Core Guidelines
- Functions must be type-stable
- Keep array operations explicit when mixing `Const` and `Duplicated` arguments
- Avoid closures or comprehensions that capture mixed active and `Const` state
- When preallocating buffers for hot loops, pass them explicitly as `cache`

### Function Signature Convention (When Preallocating)
```julia
function name!(out, inputs..., params, cache)
```
Place the `cache` (workspace) argument **last**.

### Workspace Caches (Named Tuple or Struct)
When preallocating buffers, group temporaries in a named tuple (e.g., `cache = (; tmp = zeros(n))`) or a struct rather than passing many loose arrays:
```julia
struct SimCache{T}
    tmp_vec::Vector{T}
    tmp_mat::Matrix{T}
end

alloc_cache(n) = SimCache(zeros(n), zeros(n, n))
```

### Enzyme Compatibility
- Ensure in-place code is compatible with `Enzyme.autodiff`
- User will pass `Duplicated(cache, dcache)` for workspace
- Cache containers must hold mutable fields (Arrays) matching input precision
- Use `Enzyme.make_zero(x)` to create shadow copies for gradients

### Runtime Activity Errors
**Never** fix "Detected potential need for runtime activity" errors by enabling runtime activity flags. Always find a code modification that avoids the error. Common fixes:
- Avoid branches that return either a `Const` array or a `Duplicated` array
- Avoid closures or comprehensions that capture mixed active and `Const` state
- Make type annotations explicit where inference fails
- Use pre-allocated buffers or explicit loops if aliasing confuses activity analysis

### Complete Enzyme Example
Default to clean non-mutating code with `gradient` and `only(autodiff(Forward, ...))`:
```julia
using Enzyme, LinearAlgebra

simulate(x, p) = p.A * x + p.b
loss(x, p) = sum(abs2, simulate(x, p))

p = (; A = [0.9 0.1; 0.0 0.8], b = [0.2, -0.1])
x = [1.0, 2.0]

# Reverse-mode gradient (handles shadows automatically)
dx, = gradient(Reverse, loss, x, Const(p))

# Forward-mode tangent of a returned array/named tuple (unwrap 1-tuple with only)
v = [1.0, 0.0]
dy = only(autodiff(Forward, simulate, Duplicated, Duplicated(x, v), Const(p)))
```

When profiling shows allocation/GC overhead matters in large hot loops, preallocate a mutable workspace `cache` and pass `Duplicated(cache, dcache)`:
```julia
function simulate!(out, x, cache)
    @. cache.tmp = x * x + 2
    @. out = cache.tmp^2
    return nothing
end

x, out, cache = rand(100), zeros(100), (; tmp = zeros(100))
dx = Enzyme.make_zero(x)
dout = Enzyme.make_zero(out)
dcache = Enzyme.make_zero(cache)
dout .= 1.0  # Seed for gradient of sum(out)
autodiff(Reverse, simulate!,
         Duplicated(out, dout), Duplicated(x, dx), Duplicated(cache, dcache))
```

### Testing Type Stability and Allocations
```julia
using Test

@testset "Type Stability" begin
    @inferred stable_func(1.0)  # Passes if return type is inferred
end

@testset "Allocations" begin
    out = zeros(10)
    x = rand(10)
    compute!(out, x)  # Warmup
    @test @allocated(compute!(out, x)) == 0
end
```

### Testing with Finite Differences
Use EnzymeTestUtils to compare AD against finite differences. Value-returning functions can be tested directly (`Active` for scalar reverse mode, `Duplicated` for forward mode):
```julia
using Enzyme, EnzymeTestUtils, Test

test_forward(simulate, Duplicated, (x, Duplicated), (p, Const))
test_reverse(loss, Active, (x, Duplicated), (p, Const))
```

For mutating functions with workspaces, mark `out` and `cache` as `Duplicated` even if you only care about the `x` gradient:
```julia
test_reverse(simulate!, Const,
             (out, Duplicated), (x, Duplicated), (cache, Duplicated))
test_forward(simulate!, Const,
             (out, Duplicated), (x, Duplicated), (cache, Duplicated))
```

**EnzymeTestUtils docs:**
- [test_forward](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeTestUtils.test_forward-Tuple%7BAny,%20Any,%20Vararg%7BAny%7D%7D)
- [test_reverse](https://enzymead.github.io/Enzyme.jl/stable/api/#EnzymeTestUtils.test_reverse-Tuple{Any,%20Any,%20Vararg{Any}})

---

## In-Place Coding Guidelines

For zero-allocation in-place code, follow these patterns:

### Matrix Multiplication (`mul!`)
Avoid `*` when a destination buffer exists:
```julia
mul!(C, A, B)           # C = A*B
mul!(y, A, x)           # y = A*x
mul!(Y, A, B, alpha, beta)  # Y = alpha*A*B + beta*Y (no temp allocation)
```

### Linear Solves (`ldiv!`)
Avoid `\` inside hot loops. Pre-factorize outside:
```julia
F = lu(A)       # or cholesky(A)
ldiv!(F, b)     # Solve in-place, overwrites b
ldiv!(y, F, x)  # Solve, keep x intact, write to y
```

### Quadratic Forms (`dot`)
Avoid `x' * A * x` (allocates intermediate). Use 3-argument dot:
```julia
dot(x, A, y)    # x'*A*y without allocating A*y
dot(x, A, x)    # Quadratic form x'*A*x
```

### Symmetrization
For covariance matrices where numerical errors destroy symmetry:
- **Preferred:** Wrap with `Symmetric(A)` or `Hermitian(A)`
- **Materialize:** Use `LinearAlgebra.copytri!(A, 'U')` (Upper→Lower) or `'L'`
- **Averaging:** Use explicit loop for $(A + A^T)/2$ to avoid allocation

### Array Views
Slicing (`A[1:5, :]`) allocates. Use views:
```julia
@views A[1:5, :]        # SubArray, no copy
view(A, :, 1)           # Programmatic control
```
Organize algorithms for column-major access when using views.

### Transposition
Avoid `B = A'` if it materializes. Use:
```julia
transpose!(B, A)
adjoint!(B, A)
```

### Broadcasting
```julia
@. dest = f(args)                    # Fused, writes to dest
broadcast!(f, dest, args...)         # Explicit form
map!(f, dest, src)                   # Element-wise mapping
```

### Buffer Management
- Use in-place `f!(out, x)` for functions returning vectors
- Pass pre-allocated workspace as arguments (last position)
- Never allocate inside hot loops

---

## Repository Structure

```
lectures/
    topic_1/
        notebook_1.md
        notebook_2.md
    intro.md
    Manifest.toml
    Project.toml
    _config.yml
    _toc.yml
style.md
requirements.txt
```

Do not change folder structure or modify `_config.yml` unless explicitly asked.

---

## MyST Notebook Editing

- Preserve mystnb execution blocks
- Preserve input/output tags (e.g., `hide-output`, `remove-input`)
- Maintain anchors, index directives, labels, and roles
- Use fenced code blocks with correct language identifiers
- Do not mix Markdown and code execution in ambiguous ways

---

## Documentation Text

- Keep the pedagogical tone of existing lectures
- Use clean math notation:
  - Inline: `$x_t = \rho x_{t-1} + \sigma \varepsilon_t$`
  - Display: `$$ ... $$`
- Prefer concise explanations

---

## Environment Notes

Do **not** manually add package activation code like:
```julia
import Pkg; Pkg.activate(...)
```
The environment is handled automatically by JupyterBook or via `julia --project=lectures`.

---

## Commit Behavior

- Keep commits small and targeted
- Avoid mass rewrites
- Maintain full compatibility with the JupyterBook build

## Default Behaviors

When uncertain:
- Follow patterns already present in similar notebooks
- Test execution with `jb build lectures`
- Prefer conservative, minimally invasive edits
- Prioritize correctness of executed notebooks

## Allowed Tasks

- Fix failing notebook cells
- Improve explanations, math, and MyST structure
- Propose small utility Julia functions
- Improve clarity or reproducibility

## Tasks to Avoid

- Change folder structure
- Modify `_config.yml` unless asked
- Convert markdown notebooks to `.ipynb`
- Reorder large sections or rewrite whole lectures
- Add new dependencies without explicit instruction

---

## Reference

- [Style guide](style.md)
- [MyST-NB docs](https://myst-nb.readthedocs.io/)
