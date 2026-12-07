# Common validated numerical integration interface

## 2026-12-05 — Phase 1: unify the public polymorphic contract

The old IntegratorInterface exposes five virtual single-patch flow_step
overloads. The validated step API was introduced to retain arbitrary
certified time slabs, an independently certified endpoint, actual
duration and field/time/parameter capabilities. Keeping two public
polymorphic families prevents using the exponential solver in the
current continuous evolver. A reverse conversion to FlowStepModelType
would lose representation or certification information.

Adopt IntegratorInterface as the common base, with step(request)
returning ValidatedIntegrationStep. The old ValidatedStepIntegratorInterface
name is temporarily a type alias, including in Python, not a second
class or a second registration. Preserve clone and configuration output.
Expose ExponentialSeriesIntegrator and PosteriorTaylorIntegrator,
including their public configuration enums, in the module umbrella
header and Python. The approximate RK4 solver is outside this validated
contract.

For compatibility, keep the old virtual single-flow methods temporarily
on IntegratorInterface. Their default rejects unsupported single-flow
requests explicitly. The default step implementation is exactly the
previous FlowStepIntegratorAdapter bridge, dispatching to the same
native virtual methods in the same order, including restriction and
continuation. Legacy Taylor, Picard, affine and preconditioned backends
inherit this operation; their numerical construction is unchanged.
The forward adapter delegates to the common step operation. Exponential
and posterior methods override step directly; never collapse their slabs.

FirstOrderMultifunctionIntegrator and SelectedParametricMultifunctionIntegrator
also implement the common base. Their step methods delegate to the
existing box and structured inclusion bridges respectively. The
older specialized multiflow interfaces and adapters remain during the
transition for compatibility. In particular a box-only adapter must
not silently start returning a structured map just because the backend
also supports one. The existing field-capability checks, parameter
maps and failure behavior remain in force. No solver selection or
retry-policy changes.

The three compatibility adapters still borrow lvalues at construction
(Python keeps the source alive). A polymorphic clone owns a backend
clone, preserves the wrapper's numerical semantics, and remains usable
after source destruction. The legacy box adapter cannot clone an
external backend which has no common clone contract; it rejects such
cloning explicitly, without slicing or retaining a dangling reference.
Native solvers have configuration-preserving clones.

Tests exercise direct and adapter calls, clone lifetime, exact equality
of deterministic reach/endpoint boxes, independent model availability,
unsupported legacy calls, Python type identity and native solver access.
Keep all existing analytic, continuation, adaptive and inclusion tests.
No numerical arithmetic, sweepers, error budgets, candidate selection,
or defaults changed. The experimental output compression remains opt-in.

Next phase, after functional tests: migrate ContinuousTimeEvolver
to consume the common result rather than requiring a legacy single
flow. Retain all time slabs and the independent endpoint; preserve
the specialized carried preconditioning path and rigorous inclusion
capabilities. Use the actual accepted duration and preserve existing
state/parameter/time conventions, explicit solver selection, splitting
and reconditioning. Audit the other clients, bindings and tutorials
of the legacy methods before removing them from the common base.
Keep a temporary legacy capability where the specialized implementation
actually needs it; do not broaden the public API with lossy conversions.
Eventually remove the compatibility alias and wrappers, and propagate
all affected dependency paths only after validation. Evolution and
higher repositories are not modified in this phase.

## 2026-12-05 — Distinguish the carried preconditioning operation

Reserve `step(request)` for the common validated contract. Rename the two
explicit carried-state operations of PreconditionedGradedTaylorSeriesIntegrator
to `preconditioned_step`, including timed and constant-parameter propagation.
Do not add a compatibility overload or suppress overloaded-virtual diagnostics.
The numerical implementations are unchanged. Exercise the common request directly
on the concrete preconditioned solver in addition to the existing adapter test.
Downstream carried-state callers must migrate to the new operation name.

## 2026-12-05 — Separate the common base from the single-flow capability

IntegratorInterface is abstract: step, clone, function_factory and output.
IntegratorBase supplies the shared factory configuration for all native
validated solvers. SingleFlowIntegratorBase implements ordinary single-patch
integration and the existing request dispatch; bounded and classical Taylor
algorithms derive from it. Exponential, posterior and inclusion solvers
inherit IntegratorBase without pretending to support a single-flow method.
InclusionIntegratorFactory and SelectedParametricMultifunctionIntegrator
explicitly require the single-flow capability used by their existing algorithms.
Remove the obsolete interface alias and the ordinary/structured forwarding
adapters. Retain the box-only adapter as a distinct explicit capability choice
for structured backends or externally supplied multiflow implementations.
No inverse conversion of arbitrary certified tubes is introduced. Preserve
numerical algorithms and benchmark workloads. The default common factory is
DP Taylor with threshold 1e-10; it is client/enclosure configuration and does
not change the specialized exponential/posterior numerical arithmetic.

## 2026-12-05 — Stream output contract

The new SingleFlowIntegratorBase static type exposed the generic writable
operator in Utility, which returns the result of _write(os). Align the
common integrator virtual operation and all native overrides with its
OutputStream& return contract. Preserve the existing configuration text.
Test chained output through the interface, both bases and the concrete
Taylor solver. No numerical changes.

## 2026-12-06 — Native Taylor inclusion results

Rename FirstOrderMultifunctionIntegrator to TaylorMultifunctionIntegrator.
Its common step now provides native Taylor reach and independent endpoint
maps. The first-order numerical certificate is unchanged; the structured
result retains the incoming map and adds mean-velocity enclosure axes.
The explicit MultiflowStepIntegratorAdapter remains a lossy compatibility
projection, not the native solver's continuation path. Do not add a
separate box-only affine continuation for this solver.

## 2026-12-06 — No compatibility box-only solver contract

Remove MultifunctionIntegratorInterface, TimedMultifunctionIntegratorInterface,
ValidatedMultiflowStep, MultiflowStepIntegratorAdapter and the associated
lossy solver methods and result conversion. Both native multifunction
integrators implement IntegratorInterface directly through IntegratorBase.
Box field extensions remain valid numerical inputs; output maps remain
structured. Interval projections of structured certificates are not an
alternative solver interface. No alias or downstream compatibility shim.

## 2026-12-06 — Configuration and reconditioning ownership

The public configuration must expose every numerical and geometric
choice introduced by this campaign in C++ and Python. Integration owns
the numerical method, accuracy and step control, input approximations,
optional affine preconditioning, optional directional certification,
remainder representation/propagation and compatible reconditioning
strategy (HOW to recondition, including representation-specific
generator reduction). Evolution owns the reconditioning activation
policy (WHETHER and WHEN to recondition: enablement, cadence and
thresholds) and splitting. Evolution must not duplicate the integration
configuration or infer activation from a concrete integrator type.

Function implements the mathematical primitives for each representation.
Integration exposes the configured reconditioning operation through a
common contract, independently of the concrete numerical solver.
Evolution invokes that operation according to its policy and coordinates
the same parameter transformation across state, clock, fixed parameter,
dwell-time and constraint maps. Preserve shared generators, certified
directional correlations and the applicable UPPER/LOWER enclosure
semantics. No implicit activation/deactivation or numerical fallback
based on preconditioning, directional certification or remainder choice.
Reject and document genuinely unsupported combinations explicitly.

Document defaults and ensure clone() preserves every configuration
choice. Exercise compatible strategy combinations through the public
integrator/evolver APIs, not only helper functions. The carried
preconditioning operation is not complete until it is accessible from
the configured integrator without manual orchestration. This is a
design requirement for subsequent migration, not a claim that the
configuration API has already been implemented.

## 2026-12-06 — Configured affine common-step dispatch

The common IntegratorBase::step now dispatches optional configured
affine continuation around the native _unconditioned_step. No default
behavior change: the affine configuration is absent by default.
set_affine_preconditioning selects IDENTITY (centering) or QR, an
explicit physical maximum error, and an outer minimum step (default
DEFAULT_MINIMUM_STEP_SIZE); clear_affine_preconditioning disables it.
Expose these operations in C++ and Python. Preserve the configuration
through clone; the local backend clone disables only the outer affine
orchestration so it cannot recurse. It retains the numerical backend
and its own step control and local error budget. The clone overhead
is not yet measured. Store the affine continuation as a typed immutable
object on the common result and copy its ownership to continuation
requests. Reuse its frame for the same orientation, refactor the physical
endpoint if the orientation changes, and ignore the frame when disabled.
Do not store evolving state in the solver.

This first public dispatch covers autonomous equations, including
adaptive and prescribed requests. A prescribed request uses an
independently certified local bound for the widened initial domain,
must accept exactly the requested duration, and must satisfy the
supplied physical bound. It may conservatively fail even when another
bound strategy could certify that duration. Explicit-time equations,
correlated conditioning maps and multifunctions still need their
configured local bound path: reject them explicitly with affine
configuration enabled, rather than silently bypassing it. Existing
low-level numerical flow_step and explicit field overloads are
not the configured common request entry point. They are unchanged in
this increment; do not mark the overall configuration campaign complete.

Regression compares configured two-step rotation propagation against
the existing carried-frame helper for both orientations, checks
clone, analytic endpoint, retained domain, prescribed duration and
disabling the policy. Python exercises public configuration and
prescribed continuation. No numerical certificate, dependency,
default, or assistant build/test changes.

## 2026-12-06 — Complete affine configuration dispatch

Connect all six existing preconditioned_flow_step overloads to the
common configured IntegratorBase::step in one architectural change.
The timed equation path uses a clone-owned configurable affine bounder
(default: the numerical bounded solver's own bounder, otherwise Euler).
The request carries optional external clock and parameter maps by value;
the factory methods for initial maps and preceding results preserve the
original domain and affine continuation. Conditioned results use elapsed
time as before; the caller advances/embeds its external maps. Ordinary
requests and disabled preconditioning retain their previous behavior.
This initial version required affine continuation for externally
conditioned requests.

Prescribed inclusion requests carry a physical bound. Its inverse
affine image is only a local candidate, not a certificate. An explicit
per-request local box can instead be supplied (in current-frame
coordinates). Independently certify the entire widened local initial
box by the strict interval continuation test, with the original field
domain checked by the existing affine adapter. Reject unsuitable boxes
rather than shorten a prescribed step or silently choose another solver.
The resulting physical reach and endpoint must fit the supplied bound.
The simple inverse-box proposal can fail conservatively in rotated
charts near the field-domain boundary; the explicit local box is the
escape hatch. No change to numerical methods or affine propagation
proofs; the new bound check just establishes the helper's precondition.

Expose the conditioning requests, local-bound data and Euler bounder
configuration in Python. Reuse existing analytic regression cases for
timed and correlated equations, timed/autonomous and correlated
high-order inclusions, and first-order Taylor multifuntion integration,
routing through public configuration and retaining their existing
assertions. Extend Python's timed inclusion scenario to both affine
orientations and add a timed equation smoke case. Retain low-level
helper tests for rejection and stationary components. Do not mark the
migration validated before CI. The specialized Graded path is unchanged.
No dependency or default numerical method change; no assistant build/test.
Batch source, tests and journals into one commit rather than one per
field capability.

### Autonomous affine bounding and native numerical evaluation

The common step orchestration owns the affine continuation and result
composition. An integrator may supply a protected bounded local
numerical capability that receives the original field and certified
physical and local flow boxes, rather than requiring it to reconstruct
a field expression from scratch. This is not a second public step
interface. The autonomous PHYSICAL bounding configuration obtains a
new bound for the full physical image of the widened affine local
initial set and takes its validated inverse image; NATIVE retains the
default solver path. Original-Procedure fixed-order SERIES is an
explicit graded numerical configuration, independent of geometry.
It evaluates the actual field in original coordinates, transforms
graded coefficients and uses the common retry/acceptance/composition
pipeline. Both settings are available in C++ and Python and cloned.
Unsupported affine requests are rejected. The existing generic
autonomous, timed and inclusion defaults are unchanged. The
legacy representation and certification cannot be assumed equivalent:
complete the numerical-equivalence audit before retiring it.

### Order of physical endpoint evaluation

Preserve native independently certified endpoints by default.
An autonomous single-flow backend explicitly advertises that its
endpoint is the terminal section of its sole flow patch, enabling
the opt-in PHYSICAL_FLOW_SECTION endpoint evaluation in the common
affine configuration. This reconstructs the physical local flow,
restores certified stationary components, evaluates time locally,
then composes and factors the endpoint independently of the carried
reach. No generic inference from a single slab or discarded native
endpoint of other backends; unsupported requests are rejected.
Both error budgets and the existing reach/endpoint semantics remain.

### Retire the specialized graded solver

The common configured step is the public affine continuation contract.
Remove PreconditionedGradedTaylorSeriesIntegrator and
PreconditionedTaylorSeriesStep without compatibility aliases. Preserve
PreconditionedState, AffineContinuation, shared affine helpers, numerical
configuration and the genuine-field certificate. The historical diagonal
unit-box flow overload is not a second public affine step interface.
Direct numerical flow_step remains the ordinary backend API. No change
to the default configuration, Function dependency or Evolution.

### Post-retirement regression contracts

Changing the configured affine orientation refactors the last physical
endpoint while retaining its original parameter domain and absolute time;
it must agree with a fresh request on that same endpoint. Clones retain
their affine error/minimum-step configuration and bounder override when
the source configuration is cleared. A prescribed physical bound is
checked both against the initial map and against the actual validated
reach/endpoint result. Regression tests exercise these contracts without
reinstating the retired integrator or comparative probes.

### Public configuration and tutorial consolidation

The design journals document geometry, bounding, endpoint evaluation,
correction, candidate construction, recurrence evaluation and residual degree
as separate configuration axes, with supported combinations and unchanged
defaults. Keep the README introductory and link to doc/ for design details.
The C++ and Python tutorials demonstrate carried QR through the common API
and fixed-parameter timed continuation; both construct correlated clock
and parameter maps through the patch factory. Direct flow_step remains a
native operation, not a carried affine request. Document the distinction
between ordinary absolute time and externally conditioned local elapsed time.
No numerical implementation or regression-test changes. The Function patch
factory binding and Integration factory accessor expose the existing C++
operations, without introducing a second representation.

## Consolidated API reference

### Common validated step API

Every native validated solver derives from `IntegratorBase`, which owns the
function-patch factory used by clients. `IntegratorInterface` is the abstract
contract; `SingleFlowIntegratorBase` adds the specialized `flow_step` API for
algorithms that certify a single ordinary flow patch. Exponential and posterior
solvers and native inclusion solvers do not inherit that restriction.
The approximate Runge–Kutta solver remains outside the validated hierarchy.

Include `ariadne-integration.hpp` and use `IntegratorInterface::step`
with a `ValidatedIntegrationRequest`. Every successful call returns a
`ValidatedIntegrationStep` with start/end time metadata and certified
`reach()` and `evolve()` boxes. The endpoint may have its own certificate;
for correlated external clocks the time metadata is local elapsed time.

A request with a duration and a state bound asks for an exact step. For an
adaptive equation, pass `suggest(maximum_step)` without a state bound. The
solver chooses its bound and may reduce the step. Supply the absolute initial
time and fixed parameter domain for an explicit-time equation. The certified
duration is available through `time_step()`. Adaptive continuation keeps the
previous endpoint map, uncertainty coordinates and time metadata.
`step_size_is_maximum()` and `has_bounding_box()` distinguish the requests;
accessing a missing bound throws `std::logic_error`. Inclusion requests still
use an exact duration and a supplied bound. Python exposes adaptive equation
requests as `ValidatedIntegrationRequest.with_maximum_step(...)`, with a
`constant_parameters` argument for native timed equations.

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
this continuation contract. `reach_sections(time)` returns validated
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
[tutorials](../tutorial) demonstrate two-step equation and inclusion integration,
structured output, configured affine continuation, timed equations with fixed
parameters, and explicit failure handling.

### Continuation coverage and remaining work

At `5ef1396`, the common step supports all eight combinations of directional
certification, QR and interval or symbolic remainder for autonomous equations
with native DP Taylor maps. The same result exposes the physical maps and the
available affine, symbolic and directional continuations. All native solvers
return structured reach and endpoint maps. In particular,
`TaylorMultifunctionIntegrator` retains the incoming map and adds coordinates
for its mean-velocity enclosure.

| Request or representation | Current coverage | Remaining work |
| --- | --- | --- |
| Autonomous equation with native DP Taylor maps | All eight combinations | Keep the configuration and two-step correlation regressions. |
| Native equation with explicit time or fixed parameters | Prescribed and adaptive steps, with directional, QR and both remainder representations | Keep the absolute-time and fixed-parameter regressions across accepted durations. |
| Equation with caller-supplied clock and parameter maps | Adaptive steps with all eight combinations on native DP Taylor maps | Keep the two-step correlation regressions and verify additional patch types as their validated operations become available. |
| Autonomous and timed structured inclusion, including correlated conditioning where available | Structured interval steps with directional certification and optional affine preconditioning on the supported paths | Carry the old symbolic remainder jointly with the fresh input coordinates in reach and endpoint maps. |
| Reparameterization between integration steps | A new request can carry a reparameterized symbolic endpoint. The directional proof uses one parameterization for the reach slabs of a step. | Define how to transport a certified scalar endpoint through the same reparameterization and when to refactor the affine frame. |
| Caller-selected directional observable | A state Jacobian proposes a near-null row. A failed proposal leaves the physical certificate available. | Accept an explicit physical row for cases where the heuristic supplies none and run the same validated proof. |
| Rectangular or rank-deficient state map | Affine centring with identity orientation as the QR fallback | Select an orientation from the span of the validated linear part, complete it to a state-space frame and certify its inverse. |
| Compatible function factories and patch types beyond native DP Taylor maps | Common step carries the structured results supported by the solver | Identify the projection, linearisation, error and composition capabilities used by each continuation. Reuse existing validated operations and add tests for each supported patch family. |

Start with native prescribed equations. Use the state block of the Jacobian to
suggest the physical row. Bound its action on the field over each certified
state slab, its absolute time and the fixed parameter domain. Obtain absolute
time by adding the reported offset to the slab coordinate. Insert that
coordinate at the reported index when lifting the carried scalar endpoint.
Native timed equations now support this path with either a prescribed or
adaptive duration. The regressions cover time-dependent drift and
parameter-only fields over two steps, with time both before and after the
fixed parameters. They check that the directional proof and continuation
use the shorter certified duration when the solver reduces a suggestion.

Reach slabs are ordered by nondecreasing start time and cover the whole
step. Overlaps, equal starts and point sections are allowed. The
directional proof uses a linear scan for consecutive slabs and a disjoint
temporal partition when the slabs overlap. It retains the order of the
physical maps and requires a shared parameter domain.

Externally conditioned equations certify a numerical step over elapsed
time with an independent enclosing box for the clock and parameter values.
Both interval and symbolic composition substitute the original maps over
their common domain. In the directional proof, the clock and parameters
are composed over that same domain before taking the projected derivative
range on each slab. This retains cancellations between their maps.

For structured inclusions, certify the range of the projected admissible
velocities over each slab. Structured field data preserves shared free
inputs through the projection. A box extension supplies a conservative
bound when only component intervals are available. The carried scalar
map uses the incoming parameter coordinates. The reach and endpoint maps
extend those coordinates independently with their own fresh inputs.
The proof bounds every admissible selection over time and the scalar
certificate remains valid across those new coordinates.

For symbolic inclusion composition, distinguish old parameters from fresh
input axes and reduce the generator budget after reconstruction in physical
coordinates.

Close each row against the requests actually accepted by the common solvers.
Check both native inclusion integrators, adaptive and prescribed equations
where supported, continuation across two steps, and the argument domains and
time metadata of both reach and endpoint. Cover QR and remainder selection
independently, and verify that an unavailable directional certificate leaves
the valid numerical result accessible. Evolution migration follows this
coverage work in Integration.

### Configured remainder representation

The common `IntegratorBase` configuration uses `IntervalRemainderPolicy()`
by default. Select `SymbolicRemainderPolicy(max_generators)` via
`set_remainder_policy` to carry correlated remainders between common equation
steps. Use the same `ValidatedIntegrationRequest` and
`ValidatedIntegrationStep` types. The symbolic path requires structured native
DP Taylor patches. Autonomous and native explicit-time equations,
including fixed parameters, support prescribed and adaptive durations.
Equations with external conditioning use adaptive durations. Each of these
requests can produce a directional certificate with or without affine
preconditioning.

With affine preconditioning, the full symbolic state is mapped through a
validated inverse into the local frame. Both the polynomial and remainder
are mapped back to physical coordinates before the generator budget is
applied. The native symbolic endpoint and the next affine frame are
retained for continuation. External clock and parameter maps are substituted
on the original domain during the same composition.

`symbolic_continuation()` exposes the symbolic reach patches and independent
endpoint. The existing physical accessors give interval materializations for
ordinary clients. A request using the previous step retrieves its native
symbolic endpoint. A request using only the ordinary endpoint patch starts
from its scalar errors. A change to the generator budget applies to the
carried remainder and cannot reconstruct previously reduced correlations.

The solver certifies the local numerical flow over the carried state's
perturbation domain. The common continuation then composes each slab and the
endpoint independently with the symbolic state. Reconditioning remains a
separate configuration and operation as described above.

### Configured reconditioning strategy

`ReconditioningStrategy::KUHN` is the current default strategy, exposed
by `set_reconditioning_strategy` in C++ and Python. It selects the complete
operation in `Enclosure::recondition`, with Kuhn reduction followed by the
exposure of remaining uniform errors. The solver's clone retains the
selection, which enclosure clients can read through `IntegratorInterface`.

Function provides the same term removal and remainder exposure operations
for interval and affine Taylor remainders. Each exposed direction adds
one argument. The new-argument limit applies to the complete enclosure
and unexposed contributions remain in the validated remainder.

A caller can supply a reparameterized symbolic map in a
`ValidatedIntegrationRequest` with the symbolic remainder policy.
The solver continues on the supplied parameter domain with the
remaining correlations. Adaptive autonomous and prescribed equation
steps support this entry point.

Integration's `step` certifies the numerical step. Evolution owns the
trigger and the operation on the complete enclosure. Its common-step
migration connects the selector and the optional budget to that operation.
The same parameter-domain change applies to the state and its remainder,
clock, fixed parameters, dwell time, constraints and any carried
directional data.

### Configured directional continuation

Enable `set_directional_continuation(true)` on a native solver and submit
an autonomous or timed equation via `step(ValidatedIntegrationRequest(...))`.
Both accept an exact duration or a maximum duration. Timed steps also support fixed
parameters and parameter-only fields lifted to the timed signature.
Directional continuation supports native DP Taylor patches with interval
or symbolic remainders. With affine preconditioning, including QR,
directional certification runs on the reconstructed physical maps. It
preserves the affine continuation and accepted step. With symbolic
propagation, the scalar projection transforms the shared generator
columns before obtaining a scalar interval error. The native symbolic
maps remain available to subsequent steps.

On the first certified step, a point Jacobian suggests a physical row
`l`. Over the already certified physical tube, apply `l` to the field
before taking interval ranges. Integrating `l*f` on each slab provides
signed partial increments for the tube and a separate full increment for
the endpoint. A partition formed from all slab endpoints counts each time
interval once. Overlapping certificates on the shared chart tighten the
derivative bound by intersection, and the partial increments are returned
in physical slab order. The evaluation uses the reported slab time plus
its offset and the fixed parameter domain for timed fields. Each scalar map shares the
original arguments of its physical counterpart, including the reported
position of time. When the integral estimate has a larger uniform remainder,
the direct scalar projection provides the certified map instead.

`directional_continuation()` gives the physical row, the corresponding
scalar reach maps in slab order, and the independent scalar endpoint.
The scalar reach maps use the step's existing time index and offset.
Continue with the previous step to reuse both the physical endpoint and
the separately certified scalar endpoint. A request supplied with a
box or a caller-owned interval or symbolic map starts a fresh directional
proof. A failed proof or an unsupported tube structure leaves the validated
step available with empty directional data. The directional scalar
map is a value enclosure on its slab.

### Configured affine continuation

The orientation is selected by `AffinePreconditioningStrategy` in C++
and Python. `AffinePreconditioning` aliases the same strategy type.

Affine preconditioning is an optional configuration of a native validated
solver, not a separate integrator class. Enable it with
`set_affine_preconditioning(strategy, physical_error)` and use the common
`step(ValidatedIntegrationRequest(...))` API. Direct calls to `flow_step`
remain native numerical operations and do not carry the affine frame.

| Geometry | Meaning |
|---|---|
| Disabled (default) | Ordinary numerical step |
| `IDENTITY` | Centre the state without rotating it |
| `QR` | Centre and choose an affine orientation from the parameterised state |

The current factorisation uses native DP Taylor patches; rectangular or
rank-deficient linear parts retain the identity fallback. Only physical state
coordinates change: for `x=c+A*y`, the equation becomes
`y'=A^-1*f(c+A*y,t,p)`. The original uncertainty coordinates, clock and fixed
parameters are not rotated or turned into differential states.

Pass the previous result, rather than its endpoint box, to continue without
discarding parameter correlations or the carried frame. A change of orientation
refactors the physical endpoint; clearing the configuration disables affine
continuation. The result retains physical reach and endpoint maps.
The physical error budget is distinct from the numerical solver's local error
budget; neither is relaxed implicitly.

### Time and fixed parameters

For a prescribed equation step with field arguments `[x,t,p]`, supply its
absolute initial time, duration, fixed parameter domain and physical bound.
A parameter-only field `f(x,p)` is also accepted and lifted to the explicit
time signature without changing the equation. Continue from the previous result
with the same fixed parameter coordinates. Native affine bounding is required
for these timed requests; use a compatible numerical backend. The affine
bounder may be overridden explicitly.

For correlated external conditioning, use
`ValidatedIntegrationRequest::with_conditioning(field, initial_map, initial_time_map, constant_parameter_map, suggest(h))`.
All maps share the original uncertainty domain. The clock gives the
absolute time at the beginning of the step, and the parameter map gives the
values held fixed during it. A native symbolic initial state is also
accepted with the symbolic remainder policy. For each next step, pass the
previous result, advance the external clock map by the certified duration
and reuse the parameter map. The result uses local elapsed time and carries
the available affine, symbolic and directional continuations. The
conditioned inclusion overloads currently use prescribed durations and
interval affine continuation.

### Approximate steps with external time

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

See the [numerical configuration reference](exponential_series_integrator_design.md#numerical-configuration-reference) for graded Taylor correction, candidate construction, recurrence evaluation and residual degree.

## Continuation configuration comparison

Compare the eight combinations of no affine preconditioning / QR,
interval / symbolic, and disabled / enabled directional continuation
for each of GradedTaylorSeriesIntegrator and ExponentialSeriesIntegrator
on ROBE25, LALO20 and CVDP (48 trajectories for one instance per problem).
All use the public step(request) contract with identical initial maps,
problem tolerances, proposal caps and history within each problem.
Graded uses fixed spatial/temporal orders 5/5, DIRECT candidate,
transformed-function recurrence, native bounding and native endpoint;
ROBE25 uses Gronwall with SERIES fallback and residual degree 15,
CVDP strict Gronwall, LALO20 SERIES. Exponential uses spatial degree 6,
slab degree 8, residual degree 3, graded residual construction with
baseline and graded candidates, and the existing 4096 patch limit.
These are fixed family settings, not identical orders between different
algorithms. No new numerical tuning. Symbolic generator budget defaults
to 32. The optional continuation-reference-comparison retains the four
Graded QR combinations with the prior problem-specific affine settings.

Report accepted duration, steps, slabs, combined numerical cost,
physical widths and endpoint coordinate-hull remainder, native generator
count and actual directional certificate count. Report final direction,
its direct projected width and certified width when available.
ROBE25 retains the historical componentwise mass check and separately
reports direct joint projection and certified mass width over the full
parameter domain. Use the directional certificate for mass only if its
row is exactly a nonzero multiple of (1,1,1). LALO20 checks the strict
safety limit over every physical reach patch. Directional absence does
not invalidate the physical result.

Initial bounded screening (from build directory):

```sh
benchmarks/benchmark_robe25 --integrator continuation-comparison --policy all --instance 3 --horizon 1/8 --time-budget 10 --trajectory-samples 1 --progress 1
benchmarks/benchmark_LALO20 --integrator continuation-comparison --policy all --instance 1 --horizon 1/8 --time-budget 10 --trajectory-samples 1 --progress 1
benchmarks/benchmark_CVDP --integrator continuation-comparison --policy all --horizon 1/8 --time-budget 10 --trajectory-samples 1 --progress 1
```

The budget limits cumulative measured numerical work per trajectory,
checked between accepted steps, not inside a solver call. A single call
may exceed it. Time-limited prefixes are not full-horizon results and
must not be treated as equal-horizon speedups. One measured trajectory
per case is a screening, not a statistically robust performance study.
### User measurements, 2026-12-07

Measured on commit be4e063, one trajectory per configuration, with
symbolic budget 32, no additional tuning. ROBE25-3 and CVDP use the
commands above. For LALO20-W001 the initial run encountered a roughly
90--102 second third step, despite a 10 second budget. The shortened
screening used --horizon 1/32 --max-step 1/64 --max-steps 2.
The time limit is checked between complete calls, not within a call.
A completed horizon can therefore also exceed the budget.

Each row below represents two configurations (directional disabled /
enabled). Remainder is the maximum component uniform error of the
materialized endpoint; it is not the width of the full reachable set.
For different reached times, compare progress, not endpoint accuracy.

| System | Family | QR | Remainder policy | Reached T (off/on) | Steps (off/on) | Time in seconds (off/on) | Endpoint remainder (off/on) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ROBE25-3 | Graded | no | interval | .0384934/.0379897 | 324/320 | 10.0039/10.0023 | 1.842e-7/1.806e-7 |
| ROBE25-3 | Graded | no | symbolic | .0372345/.0364792 | 314/308 | 10.0267/10.0251 | 2.490e-9/2.478e-9 |
| ROBE25-3 | Graded | yes | interval | .00911297/.00911297 | 90/90 | 10.0067/10.0518 | 2.031e-9/2.031e-9 |
| ROBE25-3 | Graded | yes | symbolic | .00886260/.00886260 | 88/88 | 10.0326/10.0826 | 2.027e-9/2.027e-9 |
| ROBE25-3 | Exponential | no | interval | .053125/.053125 | 77/77 | 10.1052/10.1613 | 1.465e-9/1.465e-9 |
| ROBE25-3 | Exponential | no | symbolic | .041125/.041125 | 74/74 | 10.1566/10.2213 | 1.465e-9/1.465e-9 |
| ROBE25-3 | Exponential | yes | interval | .00040625/.00040625 | 32/32 | 10.0462/10.0643 | 6.125e-11/6.125e-11 |
| ROBE25-3 | Exponential | yes | symbolic | .000398437/.000398437 | 31/31 | 10.4660/10.4515 | 6.064e-11/6.064e-11 |
| LALO20-W001 | Graded | no | interval | .03125/.03125 | 2/2 | .466118/.464009 | 1.019e-8/1.019e-8 |
| LALO20-W001 | Graded | no | symbolic | .03125/.03125 | 2/2 | .427492/.427287 | 1.001e-8/1.001e-8 |
| LALO20-W001 | Graded | yes | interval | .03125/.03125 | 2/2 | 23.1617/23.1969 | 1.282e-8/1.282e-8 |
| LALO20-W001 | Graded | yes | symbolic | .03125/.03125 | 2/2 | 28.2083/28.2366 | 1.111e-8/1.111e-8 |
| LALO20-W001 | Exponential | no | interval | .015625/.015625 | 1/1 | 12.0221/12.0035 | 3.430e-8/3.430e-8 |
| LALO20-W001 | Exponential | no | symbolic | .015625/.015625 | 1/1 | 12.1109/12.0830 | 3.430e-8/3.430e-8 |
| LALO20-W001 | Exponential | yes | interval | .015625/.015625 | 1/1 | 83.6083/83.7896 | 3.445e-8/3.445e-8 |
| LALO20-W001 | Exponential | yes | symbolic | .015625/.015625 | 1/1 | 87.3601/86.8274 | 3.430e-8/3.430e-8 |
| CVDP | Graded | no | interval | .125/.125 | 11/11 | 5.11703/5.13324 | 9.333e-7/9.333e-7 |
| CVDP | Graded | no | symbolic | .125/.125 | 11/11 | 5.64818/5.64682 | 5.451e-7/5.451e-7 |
| CVDP | Graded | yes | interval | .08125/.08125 | 7/7 | 10.3858/10.3648 | 1.174e-6/1.174e-6 |
| CVDP | Graded | yes | symbolic | .07125/.07125 | 6/6 | 12.4699/12.6184 | 4.978e-7/4.978e-7 |
| CVDP | Exponential | no | interval | .025/.025 | 5/5 | 12.9895/12.9811 | 2.789e-8/2.789e-8 |
| CVDP | Exponential | no | symbolic | .025/.025 | 5/5 | 13.0582/13.0614 | 2.785e-8/2.785e-8 |
| CVDP | Exponential | yes | interval | .01/.01 | 2/2 | 11.9898/11.9891 | 1.813e-8/1.813e-8 |
| CVDP | Exponential | yes | symbolic | .01/.01 | 2/2 | 19.6334/19.5780 | 1.110e-8/1.110e-8 |

Only the eight LALO Graded trajectories and four CVDP Graded
trajectories without QR completed their respective target horizon.
All ROBE trajectories, all Exponential LALO/CVDP trajectories and
the QR Graded CVDP trajectories stopped at the time limit.
ROBE detected the exact mass direction (1,1,1) and certified it on
every accepted step in all eight enabled cases. The final direct
projection versus independently certified mass widths were:

| Family | QR | Policy | Direct width | Certified width |
| --- | --- | --- | --- | --- |
| Graded | no | interval | 3.67455e-7 | 1.42109e-13 |
| Graded | no | symbolic | 5.12050e-9 | 1.36779e-13 |
| Graded | yes | interval | 4.11771e-9 | 3.99680e-14 |
| Graded | yes | symbolic | 4.10862e-9 | 3.90799e-14 |
| Exponential | no | interval | 2.96731e-9 | 3.41949e-14 |
| Exponential | no | symbolic | 2.95807e-9 | 3.28626e-14 |
| Exponential | yes | interval | 1.76552e-10 | 1.42109e-14 |
| Exponential | yes | symbolic | 1.76400e-10 | 1.37668e-14 |

The full-horizon mass verification flag remains false for all ROBE
runs because of the time limit, not necessarily a failure of the
mass bound. No directional certificates were obtained in any enabled
LALO or CVDP run. This demonstrates a limitation of the current
near-null heuristic on these examples, not of directional certificates
in general; the exact reasons for candidate absence or proof failure
have not been isolated. All eight LALO Graded runs proved the safety
bound on the shortened horizon, not the ARCH horizon 20. The other
LALO runs established the reported reach upper bounds on their
shorter prefixes, not full-horizon verification.

In this screening QR is expensive for both families. LALO's first
Exponential step alone costs about 69 times the corresponding
ordinary Graded step without QR. Graded QR's second LALO step costs
about 22--27 seconds. Polynomial densification and composition
are plausible contributors, but the stage-specific costs are not
established. CVDP Graded symbolic without QR reduces the remainder
by 41.6% at 10.4% more cost over the same eleven steps. Exponential QR
symbolic reduces it by 38.8% at 63.8% more cost over the same two steps.
These gains concern numerical remainder, not necessarily total set
width. One sample, short horizons, different reached prefixes and
different fixed numerical settings across families prevent universal
rankings or long-term wrapping conclusions. Do not repeat this
screening merely for documentation.

## Direction selection for certified linear observables

The agreed design has three complementary, combinable selection modes.
This is a roadmap, not a claim that the new modes are implemented.

* Dynamic: propose directions from the dynamics, including the existing
  approximate left-null direction of the point Jacobian. A nearly
  conserved observable is a useful candidate, not an assumed invariant.
* Geometric: propose directions of small width of the state enclosure
  or its correlated remainder. Treat these as separate geometric
  criteria: a small remainder width need not mean a small state-set
  width. Candidate selection may use the available native representation
  and linear-algebra heuristics; certification remains rigorous and
  independent of the quality of that heuristic.
* Explicit: accept physical linear directions supplied by the caller,
  without requiring a near-null Jacobian direction. This supports
  property-oriented certification, for example the fourth coordinate
  of LALO20. Integration receives directions, not safety thresholds or
  system properties.

Generalize the current single observable to a collection of physical
rows (equivalently a matrix A with one row per observable). Use the same
validated scalar certificate machinery for each row, independently
retaining successful certificates. All accepted rows must be finite,
nonzero and dimensionally compatible with the physical state. A failed
certificate must not invalidate an otherwise valid numerical step or
other successful certificates. Preserve the association of each row
with its ordered reach slabs and independent endpoint. Continue a row
with its own carried scalar endpoint when the row and parameterization
remain compatible. A newly selected row must start from a certified
projection of the current physical state, not reuse an unrelated scalar
certificate. Define transport of these maps under reparameterization
before relying on it; preserve the distinction between reach and endpoint.

For an exact fixed row d, certify d*f on the validated reach slabs and
integrate its signed enclosure, as in the current scalar method. A
selected direction is a candidate for an improvement, not a guarantee
of a tighter observable. Compare the certified scalar map with the direct
projection; do not infer a bound on the other components or shrink the
physical state merely because a scalar certificate is available. The
directional data may later support a constrained representation in
Evolution, but this design does not yet implement such feedback.
Rows for a property A*x <= b may be requested by Evolution or another
verification client; those clients own the thresholds b and the proof
of the property. QR, symbolic remainder and directional certification
remain independently configurable.

Implement explicit multiple-row selection first, retaining the existing
dynamic mode, then introduce automatic geometric selection. Define
candidate deduplication, selection budgets and policy combinations as
part of that design. Keep common-step and Python/C++ interfaces aligned.
Function retains purely mathematical operations and no solver or
property-selection concepts. No production code, defaults, dependencies
or regression tests are changed by this journal update.
