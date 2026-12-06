# Ariadne Integration

[![Format Status](https://github.com/ariadne-cps/integration/actions/workflows/format.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/format.yml)
[![macOS Status](https://github.com/ariadne-cps/integration/actions/workflows/macos.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/macos.yml)
[![Ubuntu Status](https://github.com/ariadne-cps/integration/actions/workflows/ubuntu.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/ubuntu.yml)
[![Windows Status](https://github.com/ariadne-cps/integration/actions/workflows/win.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/win.yml)
[![Sanitizers Status](https://github.com/ariadne-cps/integration/actions/workflows/sanitizers.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/sanitizers.yml)
[![Coverage Status](https://github.com/ariadne-cps/integration/actions/workflows/coverage.yml/badge.svg)](https://github.com/ariadne-cps/integration/actions/workflows/coverage.yml)
[![codecov](https://codecov.io/gh/ariadne-cps/integration/branch/main/graph/badge.svg)](https://codecov.io/gh/ariadne-cps/integration)

Ariadne Integration is the standalone C++20 integration layer used by Ariadne. It provides validated and approximate ODE integrators, flow bounders and inclusion integration on top of Ariadne Function.
Although independently maintained and usable, this repository is also part of the [Ariadne repository structure](https://github.com/ariadne-cps/ariadne/blob/main/doc/structure.md).

## Approximate steps with external time

`RungeKutta4Integrator::step(field, state, time, duration)` evaluates a field
with arguments `[state, time]` at each of the four RK stages. The returned state
has its original dimension; no differential clock is added. The autonomous
three-argument overload shares the same stage algorithm. These are numerical
approximations, not validated enclosures. The timed overload's Python exposure
is deferred with the remaining tutorial/binding migration.

Validated step parameter domains describe fixed numerical conditioning within
that solver step. Callers retain original model-parameter maps across steps;
an explicit clock chart can additionally condition a step on its source time
without creating a physical state or trajectory-constant model parameter.

## Preconditioned validated flows with time and constant parameters

Configure any compatible native validated solver through
`set_affine_preconditioning(strategy, physical_error)` and call
`step(ValidatedIntegrationRequest(...))`. IDENTITY centres the state,
QR also rotates its coordinates; no preconditioning is the default.
For `f(x,t,p)` and `f(x,p)` only state coordinates change:
`x=c+A*y`, `y'=A^-1*f(c+A*y,t,p)`. The common result retains physical
reach and endpoint maps, the original parameter domain and a typed affine
continuation. No differential clock or parameter state is added.

For correlated local-initial continuation, use
`ValidatedIntegrationRequest::with_conditioning(field, initial_map, initial_time_map, constant_parameter_map, suggest(h))`.
Continue using the previous result instead of the initial map, advance
the external clock by the returned duration and reuse the parameter map.
Exactly stationary physical components retain their original maps.
The numerical certificate, bounding coordinates and endpoint evaluation
are explicitly configurable, subject to the backend's capabilities.
Fixed-order autonomous GradedTaylorSeriesIntegrator supports SERIES,
GRONWALL and GRONWALL_WITH_SERIES_FALLBACK. Unsupported combinations
are rejected rather than silently selecting a different algorithm.

Tests cover IDENTITY/QR, nonzero time origins, autonomous parameters,
time-only and joint fields, nonpolynomial fields, full tubes and endpoints,
correlated repeated steps, stationary components, polymorphic/common-adapter
continuation, physical error rejection and invalid domains/dimensions.

## Layout

Public headers live under `include/integration`, implementations under `src`, C++ tests under `tests`, benchmarks under `benchmarks`, Python bindings and tests under `python`, and standalone C++ and Python examples under `tutorial`.

The umbrella header is `include/ariadne-integration.hpp`.

## Dependencies

Integration depends directly on:

- [ariadne-cps/function](https://github.com/ariadne-cps/function), included as Git submodule `ss/fun`.
- [ariadne-cps/build](https://github.com/ariadne-cps/build), used for shared build configuration.
- [ariadne-cps/testing](https://github.com/ariadne-cps/testing), pinned as the test-only submodule `ss/tst` for fixture-local assertions and diagnostics.

Function supplies Geometry, Algebra, and the lower Ariadne layers transitively. The configuration submodule is pinned to the same commit used by Function. Unit tests use Ariadne Testing fixtures, including variants for each integrator and logging-verbosity setting.

## Build

```bash
git clone --recurse-submodules https://github.com/ariadne-cps/integration.git
cd integration
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel --target everything
ctest --test-dir build --output-on-failure
```

## Common validated step API

Every native validated solver derives from `IntegratorBase`, which owns the
function-patch factory used by clients. `IntegratorInterface` is the abstract
contract; `SingleFlowIntegratorBase` adds the specialized `flow_step` API for
algorithms that certify a single ordinary flow patch. Exponential and posterior
solvers and native inclusion solvers do not inherit that restriction.
The approximate Runge–Kutta solver remains outside the validated hierarchy.

Include `ariadne-integration.hpp` and use `IntegratorInterface::step`
with a `ValidatedIntegrationRequest`. Every successful call returns a
`ValidatedIntegrationStep` with physical start/end times and independently
certified `reach()` and `evolve()` boxes.

A request with a duration and a state bound asks for an exact step. For an
adaptive autonomous equation, pass `suggest(maximum_step)` without a state bound
(optionally with an absolute initial time). The same solver chooses its bound
and may reduce the step for accuracy. The adapter caps a longer returned flow
at the requested maximum; `time_step()` on the result is the certified duration.
`step_size_is_maximum()` and `has_bounding_box()` distinguish the requests;
accessing a missing bound throws `std::logic_error`. Adaptive continuation keeps
the previous endpoint map and uncertainty coordinates. Explicit-time and
inclusion requests still require exact steps and explicit bounds. Python exposes
the adaptive constructors as `ValidatedIntegrationRequest.with_maximum_step(...)`.

| Adapter | Numerical field | Structured result |
|---|---|---|
| `SingleFlowIntegratorBase` implementations | Single-valued, autonomous or explicit time with fixed parameters | Reach patches and endpoint map |
| `TaylorMultifunctionIntegrator` | Validated autonomous or timed multifunction | Taylor reach and endpoint maps |
| `SelectedParametricMultifunctionIntegrator` | Multifunction with the chosen backend's structural capability | Reach patches and endpoint map |

Construct the chosen integrator explicitly. For structured inclusions,
configure exactly one reach approximation and one evolve approximation through
`SelectedParametricMultifunctionIntegrator`; they are never ranked or replaced
by an implicit fallback. `ZeroApproximation` and `ConstantApproximation` support
reach; the five approximation families remain available for endpoint evolution.

A continuation request takes the previous step and preserves its original state
coordinates, fixed parameters and accumulated input coordinates. Its time layout
continues the previous request; changing the field's argument layout is outside
this continuation contract. `reach_sections(absolute_time)` returns validated
state patches with the time coordinate removed. Native inclusion solvers return
structured certificates; interval boxes are projections of the same result.
Reach and evolve can use different input coordinates; their domains need not be
identical. Declared fixed-parameter domains must match both maps.

Single-valued function handles are stored by value in requests, including
implicit conversions from effective functions. Polymorphic multifunction fields
are borrowed from named C++ objects, which must outlive the requests. Borrowing a temporary field is
rejected at compilation. Python wrappers retain these dependencies automatically;
returned boxes and patches are independent values.

Unsupported capabilities or inconsistent domains raise `std::invalid_argument`
(`ValueError` in Python). A failed numerical certificate raises a flow exception
(`RuntimeError` in Python); it does not select another solver. The C++ and Python
[tutorials](tutorial) demonstrate two-step equation and inclusion integration,
structured output, and explicit failure handling.

## Python bindings

When a compatible Python development environment is available, import `pyariadne_integration`. It combines the Function bindings (including their transitive dependencies) and Integration bindings, including the common validated step API and the explicit first-order and structured inclusion adapters.

## Contribution guidelines

If you would like to contribute to Ariadne Integration, please contact the developer:

- Luca Geretti <luca.geretti@univr.it>
