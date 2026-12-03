# Symbolic Taylor flow continuation

## 2026-12-02 — Initial integration milestone

Function's static remainder policies, nonlinear composition, DP/MP Python
bindings and native benchmarks were completed and formatted at fd2bb43.
The pre-wrapper interval baseline showed no observed regression on the
four measured workloads. Update the Function gitlink to that commit.

Integration main now contains the common ValidatedIntegrationStep and
FlowStepIntegratorAdapter from the merged multifunction work. Reuse
them. The symbolic continuation layer is an opt-in numerical operation,
not another integrator, a new bounder, or a new evolution algorithm.
No edits to the existing ordinary interval flow path.

A SymbolicTaylorFlowStep owns a native symbolic reach tube and an
independently composed endpoint over the original parameters. The tube
appends the step's time coordinate. Compose the local certified DP Taylor
patch with the lifted previous polynomial and its remainder, using the
Function policy implementation. Lift the remainder with an identity
block and zero rows for time and any existing fixed parameters. Fixed
parameters retain their original coordinates (after the original state
coordinates), as in the ordinary common adapter. This does not introduce
fresh independent parameter values on successive steps. Reject unsupported
local patch types, dimensions and time layout; never silently box.

For adaptive autonomous steps, obtain the local certified flow and its
actual duration via FlowStepIntegratorAdapter with a fresh request.
For prescribed autonomous steps, use the existing bounded flow_step
and validated_integration_step. The caller retains the original solver's
state-bound certification responsibility. The physical initial box
contains both the polynomial range and the polynomial range plus
the coordinate remainder hull, ensuring the sufficient segment-domain
condition for Function's symbolic composition. This can be conservative.

Compose the endpoint independently, not by slicing the composed tube:
the latter's uniform error over the whole time interval can be much
larger. The local flow solver, its order, sweeper, step selection and
local error calculation remain unchanged. The native remainder survives
between calls to evolve_model(); materialize() explicitly returns an
ordinary common result for consumers requiring independent bounds.
Absolute reach sections account for the original time offset.

This first API supports one ordinary native DP Taylor reach patch and
endpoint. Existing integrators use DP; no new MP integrator is proposed.
The local composition helper accepts fixed-parameter/time metadata from
the common adapter, but the convenience integration overloads are
autonomous. Multi-patch inclusion continuation, hybrid transitions,
reconditioning, runtime dispatch at algorithm entry and persistence
inside Evolution remain subsequent work. No special-case dynamics,
invariants, or benchmark-specific algorithms. No exponential integrator
has been implemented.

Tests use exact synthetic affine flow maps with a shared generator,
two-step correlation retention, original domains, reach sections and
explicit boxing, then an actual TaylorSeriesIntegrator fixed and
adaptive continuation. They are not the Higgins-Sel'kov benchmark.
New tests have not been compiled or run by the assistant; CI pending.


## 2026-12-02 — Fix transitive spectral header compatibility

Integration benchmark compilation on Clang exposed shadowing of the
namespace-level attribute generators `order` and `size` in Algebra's
Schur and spectrum headers. Algebra eafec49 renames the corresponding
parameter and loop variable without changing the algorithms. Geometry
4fc50dd and Function 7f9cc5b propagate the corrected dependency pins.
Update ss/fun accordingly. Keep -Wshadow and -Werror enabled. This
addresses the reported diagnostics only; further CI failures must be
investigated before the symbolic continuation milestone is complete.


## 2026-12-03 — Canonical transcendental alias in Numeric

The previous dependency update restored all nine Clang/AppleClang
functional checks, including sanitizers and macOS coverage. GCC and
MSVC still failed to build. The supplied MSVC benchmark diagnostics
identify C2386 at numeric/complex.hpp:280: TranscendentalType was
redeclared after numeric/operators.hpp had defined the same alias
with a potentially different overload lookup context.
Numeric f60b0b4 removes the duplicate alias and explicitly includes
operators.hpp. The user-formatted Numeric tip is 1eae77a.
Propagate through Interval 91b8142, Algebra 284f18a (also removes an
obsolete include-order workaround comment), Geometry 53b3559 and
Function bd58c32. Update ss/fun to bd58c32. No numerical algorithm
changes or compiler warning suppressions. The header inclusion order
must not be imposed; retain alphabetical formatting. All compiler
checks on the new Integration commit remain to be verified. The
separate GCC failure diagnostics have not been supplied; the alias
conflict is a plausible shared cause but not yet confirmed.


## 2026-12-03 — Remove test-local alias shadowing on MSVC

Integration ce458ea passed 16 of 18 functional checks, including all
GCC, Clang, AppleClang, sanitizer and coverage jobs and both MSVC
Release benchmark builds. The two MSVC Debug builds remain failing.
The supplied x86 log identifies C4459 in instantiated upstream templates:
the anonymous-namespace alias `R` in test_symbolic_flow_step.cpp is
shadowed by template-local declarations in Numeric, Algebra and Function.
Remove the namespace-scope alias and use SymbolicTaylorState::Remainder
at its only construction site. Do not edit the upstream templates,
change diagnostics, or change test scenarios or numerical expectations.
CI verification of this correction remains pending.
