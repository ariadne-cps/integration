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


## 2026-12-03 — Functional CI restored; timed and nonlinear continuation

Integration 337ea2e completed all 18 functional checks, including both
MSVC Debug builds; Format remains the user's responsibility.

Add a prescribed-duration nonautonomous symbolic overload. Delegate the
local solver and time metadata to FlowStepIntegratorAdapter with a fresh
timed request, then compose using the existing symbolic helper. The
constant parameter domain is checked against the original state arguments.
No changes to ordinary autonomous integration, bounder contracts, or
function policy algorithms. Tests use x'=y^2, y'=0 with a shared generator
and a certified difference projection, and x'=t+a with a fixed uncertain
parameter retained across two steps, absolute reach sections, and explicit
materialization. These manufactured solutions are generic tests, not
special cases implemented in the solver.

Add benchmark_symbolic_flow_step using native Benchmarking Report and
Table. Precompute actual TaylorSeriesIntegrator (order 8, tolerance 1e-6)
local flow on [-1/4,1/4]^2, h=1/32, for stable rotating affine and
quadratic fields; [-1/2,1/2]^2 is a sufficient state bound by the speed
bound 65/64 and the margin 1/4. Both policies compose the same local reach
and independent endpoint over 32 steps, seven samples, with the same
degree-four carried sweeper and initial coordinate errors 1/64.
Compare native interval and symbolic budgets 0,8,32,194. Time only
continuation, not local solver calls or common step construction.
Report four remainder supports, centre coordinate widths, and retained
generator count. The largest budget is a diagnostic cap, not a proof of
uncompressed propagation. No fabricated local errors, Python benchmarks,
or system-specific invariants. Execution and functional CI of this
new milestone remain pending. End-to-end variable-domain comparisons
and measurements on stiff systems belong to later integration validation;
exponential integrators are still unimplemented.


## 2026-12-03 — MSVC benchmark compilation

Integration acedcfe passed 16/18 functional checks, including all Debug
jobs, both sanitizers and both coverage jobs. Both MSVC Release jobs
failed building benchmarks. The supplied x86 log identifies C4189:
`local` is unused in the ordinary TaylorPatch instantiation of the
benchmark loop because the native tube and endpoint are extracted
before timing. Explicitly discard the unused reference only in this
compile-time branch. The measured workload, solver, maps, policy
budgets, and reporting are unchanged; keep /WX enabled. New CI and
actual benchmark measurements remain pending.


## 2026-12-03 — Symbolic functional CI complete

Integration bb292ca passed all 18 functional checks, including MSVC
Release benchmark compilation. Format remains the user's responsibility.
Benchmark performance/quality measurements have not yet been supplied.
Proceed with the independent affine exponential kernel documented in
affine_exponential_step_design.md; no changes to the symbolic algorithm.


## 2026-12-03 — Piecewise symbolic continuation

Integration 029f202 passed all 18 functional CI checks, including both
MSVC Release builds, sanitizers and coverage. The benchmark degree
conversion and label formatting diagnostics are resolved.

Generalize SymbolicTaylorFlowStep to a collection of native symbolic
Taylor reach maps. The local ValidatedIntegrationStep already certifies
time coverage. Compose each local slab independently with the SAME
carried state; slabs are restrictions of a local flow, not successive
steps. Preserve the original arguments, fixed parameters, time offset,
and generator policy. Compose the local endpoint separately, without
accumulating the uniform error of the reach slabs.

Expose reach_models() and reach_sections(t) (all certificates including
overlapping slab boundaries). Retain reach_model() for single-patch
callers, explicitly rejecting ambiguous multi-patch access; reach_section(t)
returns the first containing slab in collection order. Materialization
converts every patch separately and constructs the hull of their ranges.
It does not replace the native symbolic endpoint. The same DP Taylor
representation/dimension checks and certified composition remain required.

Tests: exact two-slab translation with nonzero absolute start, overlap
boundary, exact shared-generator cancellation, section in later slab,
endpoint, materialization, out-of-range and single-patch accessor
rejection. Actual affine exponential two-step continuation of a
contractive system, with a carried shared generator; preserve analytic
endpoint, correlation and original domain across the two steps.

No new test execution claimed until CI completes. No dependency or
Evolution changes. Next: verify new tests; proceed to ExponentialBounder
and nonlinear exponential series certification. The affine benchmark
interpretation is recorded in affine_exponential_step_design.md.


## 2026-12-03 — Explicit separation of scientific provenance

Document the RTSS 2016 paper by X. Chen and S. Sankaranarayanan,
Section III, equations (1)-(2), Algorithm 1 and Theorem III.1,
in the Doxygen of compose_symbolic_flow_step. This is the cross-step
propagation of previous remainders and newly certified local errors;
it is not the local candidate validation of Section II-A. The
symbolic continuation consumes the common step contract and native
Taylor patches independently of the method that generated them.
No algorithmic change here; generalization of the local time index
for timed parametric steps remains pending.


## 2026-12-03 — Local time-index independent symbolic continuation

The local flow argument order is no longer assumed to be [state,time,a].
Use the common reach_time_index to insert the exact time coordinate
at the corresponding output position in the lifted local arguments.
Fixed parameters use the original carried coordinates immediately
following the original states. The lift still has identity rows only
for physical states, with zero rows for all fixed parameters and time.
The output reach appends time to the original carried domain regardless
of the local order; independent endpoint composition remains unchanged.

Provide overloads accepting ValidatedStepIntegratorInterface for an
adaptive autonomous step and prescribed timed/parametric step. This
permits exponential, ordinary Taylor via its adapter, or another
compatible local solver without selecting or changing symbolic policy.
The previous IntegratorInterface overloads are retained. The generic
ordinary composition helper is distinct from this symbolic algorithm;
it does not materialize or discard a symbolic state implicitly.

The timed exponential regression uses x'=t+a with a nonzero carried
symbolic radius and two successive steps. It checks analytic tube
sections, endpoint corners, parameter dependence, remainder support,
absolute-time metadata and materialization. The existing Taylor timed
test covers the other local time order. CI for this change is pending.

## 2026-12-04 — Shared-map nonlinear stiff propagation comparison

benchmark_posterior_integrators prepares the same certified local map
for the interval and symbolic/32 policy of each solver. Full tube and
independent endpoint are carried to a fixed horizon. No artificial
local errors, box restart, or change of solver step between policies.
See doc/posterior_integrator_benchmarks.md for settings and metrics.
No numerical results yet; the benchmark does not establish a speedup.

## 2026-12-04 — Long-horizon comparison

Extend benchmark_posterior_integrators with optional fixed-h and fixed-T
trajectories through 256 steps and logarithmic prefix measurements.
Shared maps isolate remainder propagation; fresh maps recompute the
local solver on the actual carried domain at every step. Record prefix
failures, directional remainder supports, polynomial/generator counts,
point and endpoint range widths, and separate cumulative stage timings.
See doc/posterior_integrator_benchmarks.md. No changes to the symbolic
policy or numerical solver. CI and measurements pending.

## 2026-12-04 — Budget sensitivity experiment

At lambda=128 and h=1/64, the existing 32-generator propagation
improves the fast-direction (1,1) remainder support substantially
through eight steps, then the relative benefit decreases as the
budget stays saturated. With fresh maps the final improvement at
T=4 is below 1%, despite the substantial initial benefit. This is
consistent with but does not prove loss of correlation through
reduction. The posterior benchmark now accepts --generator-budget N
for long-horizon runs, leaving all numerical algorithms unchanged.
Compare 8..256 generators under shared maps first; a different budget
must be preserved throughout the native continuation, with actual
counts checked at every prefix. Evaluate fresh maps separately because
the changed remainder may affect the next local certification domain.
Do not infer reachable-set accuracy from a directional remainder
support alone, nor infer a general result from the rotated quadratic
workload. See posterior_integrator_benchmarks.md for commands and data.

## 2026-12-05 — Single symbolic integration entry point

The common-interface alias made the old adaptive and timed overloads
identical to the newer overloads. Remove the duplicates and use
IntegratorInterface::step directly for all three request kinds, including
prescribed autonomous steps. Add absolute-start metadata to fresh fixed
ordinary requests without changing field arity or explicit-time semantics.
Keep the state-bound check and the independent composition of every reach
slab and endpoint. Exercise fixed autonomous exponential continuation at a
nonzero origin and the same request metadata through Python for all three
ordinary solver families. No changes to the symbolic propagation arithmetic.
