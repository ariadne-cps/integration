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

Integration's `step` currently certifies the numerical step; the existing
Evolution implementation owns the reconditioning trigger and operation.
This ownership of the trigger is historical, not the target architecture.
As decided on 2026-12-09 (activity 11b), Integration owns the numerical
reconditioner policy, including `maximum_spacial_error` and the decision
when and how to recondition in coordination with QR. Evolution executes
the resulting operation consistently on the complete enclosure, including
state and its remainder, clock, fixed parameters, dwell time, constraints
and any carried directional data. Keep spatial reconditioning criteria
distinct from temporal errors and new-step numerical accuracy budgets.

### Configured directional continuation

Enable `set_dynamic_directional_continuation(true)` on a native solver and submit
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

`directional_continuations()` gives the collection of certified physical rows.
Each certificate contains scalar reach maps in slab order and its independent scalar endpoint.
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
| `TRANSLATE` | Centre the state without rotating it |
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
### Corrected Release screening, 2026-12-07

The original screening recorded in bf4449b used a non-Release build
(as identified by the user after recompilation). It is superseded
for all performance conclusions and time-budget-limited horizons.
The CVDP QR DIRECT reference confirmed the diagnosis: the original
generic reference at 0627418 took 1.871971877 s; the subsequent slow
build took 19.071868334 s; after recompilation the current reference
took 1.863932082 s. All three have 13 accepted steps, 14 Gronwall
candidates, one rejection, endpoint remainder 2.5478510121e-6 and
maximum endpoint width .52544450092 at T=1/8. The historical versus
recompiled centre proposal times are .953683501/.948677541 s and
Gronwall certificate times .633626334/.630223209 s. No evidence of
a regression in this tested numerical path remains. Source inspection
found no changed ordinary QR factorization, transformed field,
ordinary composition or production DIRECT Gronwall arithmetic.
The exact compiler flags were not independently inspected.

The user reran all 48 configurations in Release using the three
commands above, with T=1/8 for every problem (including LALO), a
10-second between-step budget, one measured trajectory per case,
and symbolic generator budget 32. No numerical tuning or changes
to production code were made. The benchmark revision is inferred
from the current branch and earlier comparison commit; the logs
do not print a revision or compiler flags. Each row represents
two configurations (directional disabled / enabled). Endpoint
remainder is the maximum component uniform error of the materialized
endpoint, not the width of the full state set. Different reached
times cannot be used for equal-horizon endpoint accuracy comparisons.

| System | Family | QR | Remainder policy | Reached T (off/on) | Steps (off/on) | Time in seconds (off/on) | Endpoint remainder (off/on) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ROBE25-3 | Graded | no | interval | .125/.125 | 1006/1006 | 2.736247/2.773629 | 2.4026038146e-6/2.4026038146e-6 |
| ROBE25-3 | Graded | no | symbolic | .125/.125 | 1006/1006 | 2.880616/2.960624 | 3.9534265930e-9/3.9534265930e-9 |
| ROBE25-3 | Graded | yes | interval | .125/.125 | 1006/1006 | 8.332480/8.461944 | 3.9534044041e-9/3.9534044041e-9 |
| ROBE25-3 | Graded | yes | symbolic | .125/.125 | 1006/1006 | 8.788710/8.929472 | 3.9534112373e-9/3.9534112373e-9 |
| ROBE25-3 | Exponential | no | interval | .125/.125 | 95/95 | 1.635347/1.638439 | 1.4517812565e-9/1.4517812565e-9 |
| ROBE25-3 | Exponential | no | symbolic | .125/.125 | 95/95 | 1.842307/1.855636 | 1.4465545220e-9/1.4465545220e-9 |
| ROBE25-3 | Exponential | yes | interval | .003546874756/.003531249757 | 350/349 | 10.022387/10.017009 | 9.1168866076e-11/9.1168587870e-11 |
| ROBE25-3 | Exponential | yes | symbolic | .003109374786/.003093749787 | 322/321 | 10.024717/10.015441 | 9.1110538602e-11/9.1110751105e-11 |
| LALO20-W001 | Graded | no | interval | .073587127159/.073587127159 | 3/3 | 18.255340/18.558757 | 1.0082567664e-7/1.0082567664e-7 |
| LALO20-W001 | Graded | no | symbolic | .073587127159/.073587127159 | 3/3 | 20.186044/20.229599 | 9.3698078518e-8/9.3698078518e-8 |
| LALO20-W001 | Graded | yes | interval | .125/.125 | 6/6 | 9.817344/9.774964 | 4.2875760608e-7/4.2875760608e-7 |
| LALO20-W001 | Graded | yes | symbolic | .073587127159/.073587127159 | 3/3 | 213.520973/214.231172 | 1.2532465954e-7/1.2532465954e-7 |
| LALO20-W001 | Exponential | no | interval | .03125/.03125 | 2/2 | 133.313560/133.262212 | 6.3493776367e-8/6.3493776367e-8 |
| LALO20-W001 | Exponential | no | symbolic | .03125/.03125 | 2/2 | 134.489168/133.822393 | 6.3493776792e-8/6.3493776792e-8 |
| LALO20-W001 | Exponential | yes | interval | .015625/.015625 | 1/1 | 61.917755/62.319314 | 3.4451135615e-8/3.4451135615e-8 |
| LALO20-W001 | Exponential | yes | symbolic | .015625/.015625 | 1/1 | 62.614263/64.447635 | 3.4295639773e-8/3.4295639773e-8 |
| CVDP | Graded | no | interval | .125/.125 | 11/11 | .512269/.496978 | 9.3330506159e-7/9.3330506159e-7 |
| CVDP | Graded | no | symbolic | .125/.125 | 11/11 | .545189/.540030 | 5.4507199976e-7/5.4507199976e-7 |
| CVDP | Graded | yes | interval | .125/.125 | 13/13 | 1.925233/1.917540 | 2.5478510121e-6/2.5478510121e-6 |
| CVDP | Graded | yes | symbolic | .125/.125 | 13/13 | 2.608010/2.581022 | 1.0033915556e-6/1.0033915556e-6 |
| CVDP | Exponential | no | interval | .125/.125 | 26/26 | 6.768177/6.789583 | 1.2298473453e-7/1.2298473453e-7 |
| CVDP | Exponential | no | symbolic | .125/.125 | 26/26 | 6.994721/6.886454 | 1.1566916602e-7/1.1566916602e-7 |
| CVDP | Exponential | yes | interval | .07/.07 | 14/14 | 10.414377/10.519033 | 4.5952335702e-7/4.5952335702e-7 |
| CVDP | Exponential | yes | symbolic | .04/.04 | 8/8 | 10.024254/10.050031 | 4.6656608799e-8/4.6656608799e-8 |

26 of 48 trajectories complete the target (ROBE 12, LALO 2,
CVDP 12); the remaining 22 are time-limited, not numerical
verification failures. All complete ROBE runs verify mass and
both complete LALO runs verify x4 < 4.5 on [0,1/8], not on the
ARCH horizon 20. LALO reach upper is 2.4107671611 for both
complete configurations, endpoint x4 width .022771574780.
The 26 Exponential CVDP steps without QR include the final
1.9081958236e-17 exact-clock closing step. All symbolic cases
retain 32 generators except the one-step LALO Exponential QR
cases (25). All LALO and CVDP enabled cases have zero certified
directional steps. No observed change in physical endpoint
quality with DIR on/off for identical accepted trajectories.

ROBE DIR certifies the exact mass row (1,1,1) at every accepted
step in all eight enabled cases. The final direct joint projection
versus independently certified mass widths are:

| Family | QR | Policy | Reached T | Direct width | Certified width |
| --- | --- | --- | --- | --- | --- |
| Graded | no | interval | .125 | 4.9188669360e-6 | 4.4675374511e-13 |
| Graded | no | symbolic | .125 | 8.4750804152e-9 | 4.4675374511e-13 |
| Graded | yes | interval | .125 | 8.4746879514e-9 | 4.4675374511e-13 |
| Graded | yes | symbolic | .125 | 8.4748164042e-9 | 4.4675374511e-13 |
| Exponential | no | interval | .125 | 2.9844121618e-9 | 4.2188474936e-14 |
| Exponential | no | symbolic | .125 | 2.9721283212e-9 | 4.2188474936e-14 |
| Exponential | yes | interval | .003531249757 | 1.8250290168e-10 | 1.5498713424e-13 |
| Exponential | yes | symbolic | .003093749787 | 1.8238766053e-10 | 1.4255263636e-13 |

The last two rows concern only the accepted prefix. Full-horizon
mass verification is false there because of the time limit.
The other six certify the full horizon. For complete ROBE pairs
measured DIR overhead is 0.19--2.78%; one sample is insufficient
to separate very small overhead from timing variability.

#### Existing ARCH reference for LALO20

The user reported the existing ARCH benchmark with TaylorPicardIntegrator
on the entire horizon T=20, including orbit computation and property
checking:

| W | Total elapsed seconds | Final x4 width |
| --- | ---: | ---: |
| 0.01 | 6.154 | 0.0037915051 |
| 0.05 | 43.016 | 0.021137666 |
| 0.1 | 246.845 | 0.087407899 |

These are user-reported end-to-end ARCH measurements, not controlled
measurements of the isolated Integration solver. The exact ARCH revision,
build flags, numerical settings and reconditioning schedule have not yet
been checked. In contrast the native Graded QR interval screening takes
9.817 s for W001 at T=1/8, only 0.625% of the ARCH horizon. Do not treat
that configuration as the established LALO performance baseline.
TaylorPicardIntegrator is the relevant existing solver reference;
preserve the distinction between local integration, carried composition
and Evolution's enclosure/reconditioning policy. Before attributing the
gap to any one component, inspect the ARCH configuration and compare
matching numerical and enclosure settings. Do not rerun the full
factorial screening or extrapolate the short trajectory to T=20.

#### Targeted ordinary LALO comparison

The ARCH configuration is confirmed in suite/nln/LALO20.hpp
(arch revision ba05a24562204e14b731d1b8cbef37fd5596661d):
TaylorPicardIntegrator(1e-7), maximum enclosure radius 1.0,
maximum step 0.2, maximum spatial error 1e-4, T=20.
The ordinary Evolution path enables reconditioning by default
(evolution revision 71e75d665fe9e22d1bce1e8253eda334b8dd29d5);
the actual dependency revisions of the reported ARCH run remain
unconfirmed. The Integration carried harness retains the initial
parameterization and is not an end-to-end replica of Evolution.

Use the new ordinary-comparison selector (or run any one of
taylor-picard, graded-taylor-picard, graded-taylor-series,
exponential-series independently). All use the original LALO
box, tolerance 1e-7, the same step proposal and the interval
remainder, without QR, symbolic remainder or directional proof.
TaylorPicard uses its defaults, GradedTaylorPicard uses total
degree 8 (a starting configuration, not an optimized order),
GradedTaylorSeries uses spatial/temporal orders 5/5 and DIRECT,
Exponential uses 6/8 and residual order 3 as in the screening.

Start in Release with W001, a short horizon and a single accepted
step, using the same options for each solver:

    benchmarks/benchmark_LALO20 --integrator ordinary-comparison --policy interval --instance 1 --horizon 1/8 --max-steps 1 --time-budget 10 --trajectory-samples 1 --profile 1 --progress 2

Then remove the one-step limit to study carried composition.
Use individual selectors for expensive cases. The time budget
is checked between steps and is not a hard timeout.
The ordinary step profile reports inclusive local-attempt
(including adaptive bounds and retries), composition (including
argument construction) and flow-assembly (validated reach and
endpoint extraction). Existing nested numerical profiles are not
additive with these inclusive timings. Progress level 2 with
profiling also reports endpoint total terms, maximum total degree
and remainder outside the combined numerical timer. The ordinary
harness still checks every reach patch; a prefix is not an ARCH
verification. Compare the full horizon only through a matching
Evolution configuration after the initial diagnosis. No new
measurements have been recorded yet.

#### Ordinary LALO profiling and carried sweeper experiment

User-reported Release measurements at W001, T=1/8, tolerance
1e-7, original degree-6 carried sweeper, no QR/symbolic/DIR,
one measured sample (112c96b):

| Solver | First accepted h | First step seconds | Endpoint terms | Max degree | Endpoint remainder |
| --- | ---: | ---: | ---: | ---: | ---: |
| TaylorPicard | .024529042386 | .157432 | 61 | 2 | 1.99429809e-7 |
| GradedTaylorPicard | .09375 | 2.873406 | 519 | 4 | 7.84949947e-8 |
| GradedTaylorSeries | .024529042386 | .072820 | 104 | 3 | 5.39087412e-8 |
| ExponentialSeries | .015625 | 8.842230 | 868 | 5 | 3.42956423e-8 |

| Solver | Reached T | Steps | Combined s | Local-attempt s | Composition s | Flow-assembly s | Endpoint terms | Max degree | Endpoint remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TaylorPicard | .098116169545 | 4 | 19.013572 | .172467 | 18.760983 | .079097 | 11116 | 6 | 7.79060917e-7 |
| GradedTaylorPicard | .125 | 2 | 21.734869 | 3.746715 | 17.935656 | .051979 | 12001 | 6 | 7.91293257e-8 |

The first run hits the between-step budget; the second completes
the short horizon. Composition accounts for 98.67% and 82.52%
of the measured combined times respectively. TaylorPicard endpoint
terms grow 61, 546, 6779, 11116. The fourth step takes about
18.675 s. GradedTaylorSeries is faster than TaylorPicard on the
matched first accepted duration; do not conclude that it is
intrinsically slower on LALO. Exponential is expensive even on
the first step. The accumulated remainder and the full physical
width are distinct quantities. There is no full-horizon speedup
or safety comparison with ARCH yet.

The original carried identity uses GradedSweeper(dp, 6u), which
has no coefficient threshold. TaylorPicard's default is a
ThresholdSweeper at tolerance/8 = 1.25e-8, and Evolution uses
the integrator's function factory for its initial enclosure.
In the pinned Function submodule (5ba50b3), scaled-patch
composition unscales the inner models and evaluates the outer
expansion on them by Horner evaluation, retaining validated
remainders. The carried-map sweeper can therefore affect
intermediate polynomial arithmetic, not just output compression.
This is the next controlled experiment, not a confirmed diagnosis
of the entire ARCH performance gap.

LALO's new --carried-sweeper accepts graded6 (unchanged default),
threshold-picard (the actual TaylorPicard default),
graded-threshold-1e-10, graded-threshold-1e-9 and
graded-threshold-picard (degree 6, threshold tolerance/8).
Alternative sweepers are restricted to ordinary selectors;
local solver configuration and the original parameter domain
are unchanged. With --profile 1 --progress 2, the initial and
actual endpoint sweeper are printed alongside term counts.
Use TaylorPicard and GradedTaylorSeries first. Keep W001,
T=1/8, the same step proposal and the existing 10 s budget;
compare reached horizon, time, composition, term counts, final
x4 width, remainder and full-prefix safety. Do not compare
endpoint widths across differing horizons as if equal-time.
Extend the horizon only after confirming effective sweeping
and acceptable rigorous enclosure quality. This experiment
does not reproduce Evolution's reconditioning or its separate
reach/endpoint application path.

#### Threshold sweeping: measured ordinary LALO baseline

User-reported Release runs on 4dcc38d, W001, 1e-7 local
tolerance, maximum proposal .2, history strategy (growth interval
4), no affine frame, interval remainder, no directional
certificates and no reconditioning. One sample per configuration.
All rows completed their requested horizon and verified x4 < 4.5
throughout that horizon.

| T | Solver | Carried sweeper | Steps | Combined s | Local-attempt s | Composition s | Final terms | Max degree | Endpoint remainder | Final x4 width | Reach x4 upper |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| .125 | TaylorPicard | threshold-picard | 6 | .189878 | .182803 | .003708 | 89 | 2 | 2.270945153e-6 | .022773974127 | 2.4107672581 |
| .125 | TaylorPicard | graded-threshold-picard | 6 | .175709 | .168724 | .003668 | 89 | 2 | 2.270945153e-6 | .022773974127 | 2.4107672581 |
| .125 | GradedTaylorSeries | threshold-picard | 6 | .149689 | .140322 | .006190 | 88 | 2 | 1.773022962e-6 | .022773197948 | 2.4107671611 |
| .125 | GradedTaylorSeries | graded-threshold-picard | 6 | .149839 | .140220 | .006335 | 88 | 2 | 1.773022962e-6 | .022773197948 | 2.4107671611 |
| 1 | TaylorPicard | graded-threshold-picard | 35 | .619169 | .554466 | .036594 | 203 | 2 | 7.169650801e-5 | .038945021454 | 2.4107672581 |
| 1 | GradedTaylorSeries | graded-threshold-picard | 31 | .656646 | .574181 | .057661 | 208 | 2 | 5.759794701e-5 | .038916560759 | 2.4107671611 |
| 4 | TaylorPicard | graded-threshold-picard | 122 | 1.80840 | 1.545281 | .146296 | 233 | 2 | .008351493768 | .075529424197 | 3.9606185801 |
| 4 | GradedTaylorSeries | graded-threshold-picard | 102 | 2.15866 | 1.831838 | .228316 | 240 | 2 | .006741182298 | .072343821336 | 3.9590273236 |

At the same fourth accepted TaylorPicard step (T=.098116169545),
the original degree-only run takes 19.013572 s and stores 11116
terms; degree-plus-threshold takes .165238 s and stores 80
terms, with remainder 1.521485753e-6 instead of 7.790609165e-7.
This is about 115x faster with a 1.95x increase in the
materialized endpoint remainder. The threshold-only and
degree-plus-threshold results coincide numerically at T=.125.
The latter is retained as a controlled reference, not a new
global production default. Through T=4 the effective degree
stays at 2; composition is no longer dominant. The integrated
remainder grows by about 116-117x from T=1 to T=4. Its scalar
reported magnitude is not necessarily the exact Evolution
reconditioning criterion; the latter uses component errors.
Neither solver has yet been evaluated at T=20 with this policy.
Small differences in one-sample runtime do not establish a
general ranking.

#### Ordinary symbolic remainder comparison

The next experiment isolates remainder representation, retaining
the identical local solver, original domain, carried sweeper,
step proposal policy, horizon and safety check. LALO ordinary
selectors now accept --policy interval or --policy symbolic.
The latter uses --generator-budget (default 32), without QR
or directional certificates. The historical continuation matrix
still requires --policy all and other affine selectors remain
interval-only. The ordinary symbolic path already exists:
it computes a local step without carried history, composes
each reach and the endpoint separately, and retains the native
symbolic result for the next request. Function 5ba50b3 uses
unchecked scaled composition on the inner polynomial after
validating the full perturbation segment, and transfers scalar
composition/sweeping errors into the symbolic remainder.
No numerical algorithm or reduction policy is changed here.
The budget bounds explicit generators, not the total enclosure
error; residual axes can still carry uncertainty.

With profiling, composition now includes symbolic reach and
endpoint propagation; flow-assembly includes materializing
the symbolic step. Local flow-assembly measurements may be
nested in local-attempt and other numerical stages, so stage
totals are not all additive. At progress 2, the materialized
endpoint diagnostic is accompanied by native polynomial term
count, actual native sweeper and generator count. The reported
endpoint remainder is still the materialized scalar error and
must not be mistaken for an individual symbolic generator or
a complete description of its correlations.

Run this four-case comparison in Release before changing QR,
reconditioning or generator budget:

    for integrator in taylor-picard graded-taylor-series; do
      for policy in interval symbolic; do
        benchmarks/benchmark_LALO20 --integrator "$integrator" --policy "$policy" --carried-sweeper graded-threshold-picard --generator-budget 32 --instance 1 --horizon 4 --time-budget 30 --trajectory-samples 1 --profile 1 --progress 2
      done
    done

Check the native sweeper, bounded generator count, completed
horizon, elapsed time, materialized remainder, x4 endpoint
width and reach upper bound. Do not equate smaller remainder
with better physical enclosure without checking the width.
#### Measured symbolic continuation results

Release, 0b49eec, one measured sample per configuration,
GradedThresholdSweeper(6, tolerance/8), original parameter
domain, no QR, no directional certificates, no reconditioning.
T=4 repeats the interval runs with identical numerical results.
Composition and local-attempt are inclusive profile stages;
the combined timer excludes the external safety observations.

| T | Solver | Policy | Steps | Combined s | Local-attempt s | Composition s | Final terms | Final degree | Endpoint remainder | Final x4 width | Reach x4 upper |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | TaylorPicard | interval | 122 | 1.75022 | 1.495381 | .141969 | 233 | 2 | .008351493768 | .075529424197 | 3.9606185801 |
| 4 | TaylorPicard | symbolic-32 | 108 | 1.83321 | 1.475405 | .286264 | 248 | 2 | .000278583709 | .059459779887 | 3.9527409502 |
| 4 | GradedTaylorSeries | interval | 102 | 2.11637 | 1.795521 | .224280 | 240 | 2 | .006741182298 | .072343821336 | 3.9590273236 |
| 4 | GradedTaylorSeries | symbolic-32 | 102 | 2.38867 | 1.855337 | .420492 | 246 | 2 | .000194702131 | .059294676467 | 3.9524826896 |

At T=4 symbolic reduces the materialized remainder by
29.98x (Picard) and 34.62x (Series), with runtime increases
of 4.7% and 12.9%, and x4 width reductions of 21.3% and
18.0%. All four cases verify x4 < 4.5.

Full T=20, same configuration, symbolic-32 only:

| Instance | Solver | Steps | Combined s | Local-attempt s | Composition s | Final terms | Final degree | Endpoint remainder | Final x4 width | Reach x4 upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W001 | TaylorPicard | 395 | 5.16935 | 4.017137 | .918998 | 156 | 2 | .000518607985 | .003595534082 | 4.2537675493 |
| W001 | GradedTaylorSeries | 387 | 8.21489 | 6.517249 | 1.336820 | 151 | 2 | .000399567722 | .003349398092 | 4.2536686154 |
| W005 | TaylorPicard | 817 | 15.239297 | 7.196948 | 7.448560 | 336 | 3 | .003361169312 | .020337322394 | 4.3837963021 |
| W005 | GradedTaylorSeries | 659 | 20.308048 | 10.498460 | 9.004583 | 354 | 3 | .002620368695 | .018838682517 | 4.3831336936 |
| W01 | TaylorPicard | 1021 | 56.390174 | 12.330914 | 43.103983 | 798 | 4 | .013820692280 | .057506765755 | 4.5753946804 |
| W01 | GradedTaylorSeries | 769 | 61.359098 | 13.599218 | 46.571323 | 833 | 4 | .010534173793 | .050996556254 | 4.5741268421 |

All six reach T=20 exactly, retain 32 final generators and
verify the original strict reach upper limits (4.5 for W001
and W005, 5 for W01). Some runs have a final tiny positive
dyadic step to close the horizon; retain it in reported counts.
The reference ARCH runs are 6.154, 43.016, 246.845 seconds
(total 296.015), with x4 widths .0037915051, .021137666,
.087407899. Integration TaylorPicard totals 76.799 s,
GradedTaylorSeries 89.882 s. These are ratios of measured
times, not certified end-to-end speedups: ARCH includes
Evolution operations and verification excluded from the
Integration combined timer. All six final x4 widths are
narrower than the supplied ARCH widths. The exact ARCH
dependency revision and repeated timings remain unavailable.

Composition accounts for 17.8%, 16.3% (W001), 48.9%, 44.3%
(W005), and 76.4%, 75.9% (W01), respectively. W01 again
requires optimizing composition rather than only local flow
generation. A smaller endpoint remainder need not imply
smaller width in every coordinate or tighter full reach tube.

#### Controlled QR comparison after sweeping

The new graded-taylor-series-qr selector uses the same graded
5/5 direct series family as graded-taylor-series, with native
bounding/endpoint and transformed-field QR path, no directional
continuation. QR also invokes the existing local physical
error acceptance test (1e-7), so accepted time steps need not
match ordinary steps. It is an end-to-end strategy comparison,
not an isolated measurement of a rotation at fixed h.
Both selectors accept interval and symbolic policies. Existing
factorial and reference selectors retain their prior CLI rules.

A configured initial interval QR frame formerly used the
numerical integrator's factory even for an explicitly supplied
Taylor mapping with a different sweeper. Its normalized map
could therefore start with the wrong carried policy. Factor
the native initial map using a factory made from its own
properties; keep the local solver/transition factory unchanged.
Symbolic frame construction already uses the carried polynomial
for its linear image. Both use validated composition and
retain original parameter domains. The new two-step regression
checks physical and normalized sweeper preservation and
analytic containment for both remainder policies. No numerical
acceptance tolerances or symbolic reduction rules are changed.
Run the regression before performance measurements.

At progress 2, inspect actual physical and normalized
sweepers and term counts; for symbolic QR also inspect the
native local polynomial's sweeper and local generator count.
The local symbolic frame may contain more than 32 columns:
the policy limits physical generators, and local reduction is
deliberately delayed until the physical image is formed.
Do not interpret the local count as a budget violation.

Start with W001 and T=1 (30 s between-step budget; one local
step can overshoot); then W005/W01 and longer horizons only
when the short comparison is numerically and computationally
credible:

    for integrator in graded-taylor-series graded-taylor-series-qr; do
      for policy in interval symbolic; do
        benchmarks/benchmark_LALO20 --integrator "$integrator" --policy "$policy" --carried-sweeper graded-threshold-picard --generator-budget 32 --instance 1 --horizon 1 --time-budget 30 --trajectory-samples 1 --profile 1 --progress 2
      done
    done

Evaluate full-prefix safety, reached time, accepted steps,
physical enclosure widths, materialized error, actual carried
sweeper and the composition/reconstruction/transition profiles.
#### Measured native QR comparison

User-reported Release, b96e2f5, W001, requested T=1, carried
GradedThreshold(6, tolerance/8), graded direct series 5/5,
one sample, 30 s budget checked between accepted steps.

| Frame | Policy | Reached T | Steps | Combined s | Series recurrence s | Composition s | Final terms | Endpoint remainder | Final x4 width |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | interval | 1 | 31 | .658872 | .568098 | .058003 | 208 | 5.759794701e-5 | .038916560759 |
| none | symbolic-32 | 1 | 31 | .719844 | .561398 | .116713 | 222 | 1.248399624e-5 | .038830673602 |
| QR | interval | .251422684458 | 12 | 30.6842 | 30.474078 | .033062 | 177 | 8.217122227e-6 | .025338552666 |
| QR | symbolic-32 | .251422684458 | 12 | 30.5632 | 30.315481 | .074287 | 152 | see log | .025340412687 |

Both QR runs stop on the time budget, not a safety violation;
their full requested horizon is not proved. Both preserve the
carried sweeper in the physical and normalized maps. The
symbolic frame has 46 local generators and 32 physical
generators at step 12, consistent with delayed reduction.
The two completed ordinary runs verify x4 < 4.5. All four
observed prefix upper bounds are 2.4107671611. Endpoint
widths at differing horizons are not directly comparable.
The QR recurrence alone accounts for over 99% of combined
time. This is not a failure of carried sweeping. A plausible
cause is densification of the sparse quadratic LALO field
under the rotated coordinates; test the existing original
procedure evaluation before rejecting QR generally. The
original local-attempt profile double-counted nested same-stage
timers (roughly 61 s on a 30 s run).

#### Unified sweeper experiment and profiling correction

The benchmark now accepts two additional values of its existing
--carried-sweeper option: unified-threshold and
unified-graded-threshold. They configure both the local solver
and the carried initial mapping from the same actual sweeper:
Threshold at tolerance/8, or GradedThreshold at degree 6 and
tolerance/8, respectively. Only explicit TaylorPicard and
GradedTaylorSeries selectors (including the controlled QR
selector) are enabled for this experiment. GradedTaylorPicard
and ExponentialSeries have distinct internal order constraints;
do not claim a universal configuration for these solvers yet.
Historical modes retain their defaults and numerical settings.
GradedTaylorSeries uses its set_sweeper accessor, which updates
both the internal sweeper and function factory. TaylorPicard
uses the existing explicit constructor with the original
Lipschitz tolerance and temporal order range 0..12.
Report the local factory policy as well as the actual initial
and carried policies. A common patch policy does not replace
the recurrence's algorithmic spatial and temporal orders.
Applying an overall degree cap to the local flow can affect
accepted steps and error, so measure before making it the
production default.

The inclusive profiler now counts an enclosing same-stage
interval once, with separate call counts for disjoint intervals.
Different stages remain inclusive (e.g. recurrence contains
flow assembly); do not add all stage totals. A deterministic
nested-timer test checks the call counts and balanced depths.

Start with ordinary symbolic W001, T=4, and compare the prior
graded-threshold-picard baseline with each unified mode.
Extend to T=20 and W005/W01 only once the shorter runs are
credible. Then revisit QR original-procedure evaluation.
#### Measured unified sweeping at tolerance/8

User-reported Release, 8818eb1, W001, T=4, ordinary
symbolic-32, one sample, same history policy and tolerance.
Both local and carried policy diagnostics agree throughout
the new runs. The degree cap is 6 for GradedThreshold.

| Solver | Sweeper mode | Steps | Combined s | Local-attempt s | Composition s | Final terms | Endpoint remainder | Final x4 width | Reach x4 upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TaylorPicard | unified-threshold | 108 | 1.841812 | 1.484366 | .285930 | 248 | 2.785837090e-4 | .059459779887 | 3.9527409502 |
| TaylorPicard | unified-graded-threshold | 108 | 1.813104 | 1.455913 | .285281 | 248 | 2.785837090e-4 | .059459779887 | 3.9527409502 |
| GradedTaylorSeries | unified-threshold | 558 | 10.8922 | 9.648248 | .988749 | 199 | 6.761023066e-4 | .060090075866 | 3.9528059323 |
| GradedTaylorSeries | unified-graded-threshold | 558 | 10.7868 | 9.543076 | .987512 | 199 | 6.761023066e-4 | .060090075866 | 3.9528059323 |

All four complete T=4 and verify x4 < 4.5.
Within each solver the two unified modes produce the same
reported endpoint statistics. Picard matches the previous
mixed-policy result numerically. Series needs 558 rather than
102 steps, with about 4.52x the combined time and 3.47x the
endpoint remainder of the mixed-policy baseline. Its default
local ThresholdSweeper uses tolerance/1024 (9.765625e-11
here), not tolerance/8 as in Picard. The first accepted step
shrinks by a factor of four under the unified tolerance/8
policy. The degree cap alone cannot explain this result,
since the threshold-only mode behaves identically.
A likely cause is additional local sweeping error and
consequent reduction of accepted step lengths.

#### Unified lower-threshold experiment

Retain a single sweeper policy per experiment, not necessarily
a universal threshold for all integrators. Extend the existing
--carried-sweeper values with unified-graded-threshold-series
(tolerance/1024), unified-graded-threshold-1e-10 (absolute),
and unified-graded-threshold-1e-9 (absolute). All use the same
degree cap 6, passed to both the local solver and initial
carried map by the existing unified configuration path.
Keep the historical mixed-policy modes and production defaults
unchanged. Compare first the native Series threshold and 1e-9
on W001 at T=4, with ordinary symbolic-32 and unchanged
history, tolerance and orders. The 1e-10 mode is available but
nearly duplicates tolerance/1024 for the current tolerance;
it is not essential for the first comparison.

    for sweeper in unified-graded-threshold-series unified-graded-threshold-1e-9; do
      benchmarks/benchmark_LALO20 --integrator graded-taylor-series --policy symbolic --carried-sweeper "$sweeper" --generator-budget 32 --instance 1 --horizon 4 --time-budget 30 --trajectory-samples 1 --profile 1 --progress 2
    done

Evaluate step count and reached time, local and composition
cost, polynomial terms, materialized remainder, x4 width and
safety. A smaller threshold can recover local acceptance
but make the carried representation denser. Do not select
the production default until full-horizon and wider initial
sets are measured. No new low-threshold results yet.

#### Measured lower unified thresholds and full LALO horizon

User-reported Release, ebcde7e, W001, T=4, ordinary symbolic-32,
degree cap 6, one sample, same history policy and tolerance.

| Unified threshold | Steps | Combined s | Local s | Composition s | Final terms | Endpoint remainder | Final x4 width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tolerance/1024 | 102 | 4.09986 | 1.897191 | 2.071280 | 749 | 1.242245188e-5 | .058968527885 |
| 1e-9 | 103 | 2.64494 | 1.838487 | .715865 | 402 | 4.032925419e-5 | .059020292764 |

Both Series runs complete and verify the safety property. The
mixed-policy reference (102 steps, 2.38867 s, 1.947021309e-4
remainder) has lower cost but a larger remainder.

Full horizon T=20, same commit, one sample each, verified from
the six supplied logs. Picard uses unified GradedThreshold
(tolerance/8), Series unified GradedThreshold (1e-9).
Both use degree cap 6 and symbolic budget 32.

| Width | Solver | Steps | Combined s | Local s | Composition s | Max terms | Final terms | Endpoint remainder | Final x4 width |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| .01 | Picard | 395 | 5.12225 | 3.976524 | .915759 | 249 | 156 | 5.186079850e-4 | .0035955340818 |
| .01 | Series | 396 | 8.77551 | 6.487942 | 1.982098 | 414 | 253 | 8.348483248e-5 | .0027219411941 |
| .05 | Picard | 817 | 15.3785 | 7.264186 | 7.522656 | 698 | 336 | .003361169312 | .020337322394 |
| .05 | Series | 736 | 53.6655 | 11.219363 | 41.650136 | 1461 | 888 | .000519950151 | .014725447525 |
| .10 | Picard | 1021 | 55.9991 | 12.037499 | 43.008455 | 1395 | 798 | .013820707982 | .057506797161 |
| .10 | Series | 829 | 265.469 | 13.916159 | 250.242424 | 3351 | 2042 | .002048965688 | .034363162606 |

All six verify the instance-specific x4 bound. Picard is
essentially unchanged from its mixed-policy reference.
Series gains accuracy but pays strongly increasing composition
cost with width. One sample per configuration; do not treat
small timing differences as statistically significant.

#### Targeted composition diagnosis

Function directional-slabs c81ffe9 is a direct child of the
previous pinned Function 5ba50b3, containing temporary
composition instrumentation only (not Function main).
Update ss/fun to that revision and collect the profile under
the existing --profile option in the common continuation
benchmark. Reset per measured round; collect only symbolic
composition. Report segment, polynomial, gradient, generator
transport, assembly, scalar errors, reduction and sweeping,
plus actual direct/dense/dense-cutoff/sparse product dispatch,
separated by 7/8/other arguments. Product and sweep times
overlap polynomial; scalar errors and reduction overlap
assembly. Do not add inclusive totals. No new CLI flag,
numerical algorithm or production default. Compare W01 at T=4
with prior mixed and unified policies; if the short prefix
does not exercise the costly degree regime, extend the horizon.
Remove temporary Function instrumentation after diagnosis.

#### Sweeping policy: accuracy-driven automatic configuration

The purpose of the tool is not to expose a matrix of
benchmark-tuned thresholds. The user specifies an accuracy
target and resource constraints; the integrator chooses step
and order, and the representation chooses how to spend its
error budget. A shared sweeper is a useful default, not a
mathematical requirement. Separate local and carried policies
may be internally selected, without requiring the user to
supply two thresholds. Existing explicit sweeper configuration
remains an advanced override. Benchmark selectors are
diagnostic only and should not become public production options.

A per-coefficient threshold is not an error budget: on the
normalized unit domain the upward absolute sum of omitted
coefficients is a bound on the discarded polynomial, and
many individually small coefficients can consume a large
fraction of a local tolerance. Both threshold and total-degree
cutoff, arithmetic roundoff, and propagating pre-existing
errors must be included. Measure actual sweep charges separately
from total Taylor errors. The local target constrains the
accepted flow enclosure, including all error sources, not just
truncation. Existing validation and acceptance tests must
remain unchanged. A locally rejected attempt may be retried
with a smaller truncation budget before reducing the time step
when sweep error is identified as the cause. This is a proposed
controller, not a new acceptance criterion.

The transported map has a different error role: sweeping
adds irreversible uncertainty to the carried enclosure.
Do not equate step maximum error with a global error target,
or require the total state width to be below a numerical error
tolerance (physical initial uncertainty may dominate).
A future continuation/evolution accuracy contract should
specify a representation-error target or an allowable added
enclosure width and choose per-step budgets using certified
transport amplification and the remaining horizon, or an
explicit local representation target when no global target is
available. Observed cost and growth can guide selection but
cannot substitute for validated error bounds. Use the actual
coefficient tail (per output, at the relevant normalization)
and the remaining budget to derive a threshold; choose the
largest admissible discarded tail under that budget, rather
than tuning a constant per problem. Degree and generator
compression must obey the same accounting. Existing error
already absorbed into a remainder cannot be recovered by
lowering a future threshold. Trial operations must restart
from the unswept/pre-attempt input, not a previously degraded
representation.

Research order: (1) diagnose and optimize composition without
changing its enclosure contract; (2) measure certified sweep
charges, local rejection causes and carried amplification;
(3) design and test budget-based sweep selection against the
same accuracy goal, not just compare wall time at different
accuracy; (4) validate on LALO, CVDP, ROBE and other problems
without problem-specific constants. No auto-policy
implementation or universal threshold is claimed yet. The
current fixed-threshold experiments are evidence to guide
this controller, not the desired final user interface.

#### Interpretation of corrected screening

ROBE: Graded symbolic without QR reduces the remainder by about
608 times at 5.3% measured additional cost. QR interval gives
essentially the same remainder but costs 3.05 times as much as
ordinary Graded interval. Combining QR and symbolic brings no
material benefit here. This exact initial state is rank deficient:
the affine path can use an identity orientation fallback, so the
improvement cannot be attributed to QR rotation alone. The most
efficient full-horizon candidate with DIR is Exponential interval
without QR: 1.638 s, 95 steps, 182 slabs, remainder 1.4518e-9,
certified mass width 4.2188e-14. Symbolic lowers that remainder
by only .36% with about 13% additional cost. Exponential QR
reaches less than 3% of the target in the budget; its shorter
prefix is not a valid comparison of endpoint accuracy.

LALO: Graded QR interval is the only strategy to complete T=1/8
in the budget, with or without DIR. The current native transformed
function configuration takes 9.817 s versus the historical
original-Procedure physical bounding/endpoint configuration's
2.393 s (both six steps). The different numerical settings prevent
attributing this difference to a regression. The earlier reference
configuration remains relevant. Graded without QR has a third-step
cost of about 18.1 s (interval) or 20.1 s (symbolic); QR symbolic
has a third-step cost about 209.5 s, and Exponential without QR
has a second-step cost about 124.6 s. These large overruns persist
in Release because the time budget is checked only between steps.
They are evidence of a computational bottleneck, not proof that
composition or symbolic arithmetic alone causes it. The native
Graded symbolic/no-QR remainder improves 7.1% over the same
three steps with 10.6% more measured time; Exponential symbolic
changes the remainder negligibly on the matched two-step prefix
without QR, and by .45% on the matched one-step QR prefix.
Do not rerun this expensive full screening just to diagnose it.

CVDP: Graded symbolic without QR reaches the target in .545 s
with 41.6% lower remainder at 6.4% extra cost relative to
Graded interval without QR. Graded QR interval costs 3.76 times
more and has a 2.73 times larger remainder than Graded interval
without QR. With QR, symbolic reduces the remainder by 60.6%
at 35.5% extra cost, but both QR Graded configurations are
dominated by the no-QR Graded symbolic configuration on these
two metrics. Exponential without QR achieves a substantially
smaller remainder, but is much slower; symbolic adds 3.3%
cost for a 5.9% reduction. The endpoint widths of all complete
CVDP trajectories are close to .52544. The current QR DIRECT
reference agrees with the historical one after recompilation;
the earlier non-Release timing is not evidence of regression.

The three problems support independent numerical solver, affine
preconditioning, remainder representation and directional
selection rather than a universal combination. Short horizons
and one sample cannot establish long-term wrapping behaviour,
universal rankings or statistically robust speedups. Keep the
agreed directional roadmap below. For any further performance
investigation use a targeted profile of the problematic step,
not another full 48-case screening. A hard wall-clock budget
would require isolated process termination or cooperative
cancellation; the present between-step limit is not such a
budget. No production code, defaults, dependencies or regression
tests changed by this correction.

## Direction selection for certified linear observables

The agreed design has three complementary, combinable selection modes.
Explicit multiple-row selection and dynamic selection are implemented as described below; geometric selection remains a roadmap.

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

Explicit multiple-row selection is implemented through
`IntegratorBase::set_directional_directions(A)` and
`clear_directional_directions()`.
`set_dynamic_directional_continuation(bool)` toggles the dynamic heuristic only;
`directional_continuation_enabled()` reports either active mode.
`dynamic_directional_continuation_enabled()` reports just the heuristic.
Exact nonzero finite rows are validated on configuration, and their
physical dimension is checked at common step dispatch. Results expose
`directional_continuations()` (successful certificates in selection
order), including the empty and single-row cases. There is no singular
accessor. The dynamic candidate is first, if certified;
explicit rows follow in caller order, skipping identical already
certified rows. No rescaling of requested observables is performed.
Each certificate records whether it was dynamically selected; the next
step continues the previous dynamic row and matches explicit rows by
exact coefficients, including when reordered. No previous scalar is
used for a different row. Failed optional proofs are isolated.
The C++ and Python interfaces expose the same selection and result
operations. Automatic geometric selection is the next extension. Define
candidate deduplication, selection budgets and policy combinations as
part of that design. Keep common-step and Python/C++ interfaces aligned.
Function retains purely mathematical operations and no solver or
property-selection concepts. Defaults and dependency pins are unchanged.
The multiple-row implementation adds C++ and Python regressions; no local
build or test execution by the assistant.

## 2026-12-08 — Compact accumulator baseline and extended campaign

The user applied format in Function 2e26a49 and updated Integration
to f371a68. The baseline and extended archives dated 2026-12-07 are
`baseline_compact_20261207_215359.tar.gz` and
`extended_baseline_20261207_222156.tar.gz`. The latter records both
exact revisions. The former does not record build revision separately.
All comparisons use one measured trajectory, profiling disabled.
Earlier pre-compact LALO timings included profiling. ARCH timing
also includes property verification and is not an isolated solver
comparison.

### LALO T=20, symbolic budget 32, no QR

All nine cases finish and prove the ARCH safety property.
Picard unified means degree 6 and tolerance/8; Series mixed means
native local threshold and carried degree 6 tolerance/8; Series unified
means degree 6 and absolute threshold 1e-9 in both stages.

| Width | Solver | Steps | Combined s | Final x4 width |
| --- | --- | ---: | ---: | ---: |
| .01 | Picard unified | 395 | 2.62782 | .003595535818 |
| .01 | Series mixed | 387 | 8.23313 | .003349398092 |
| .01 | Series unified | 396 | 8.40068 | .0027219411941 |
| .05 | Picard unified | 817 | 7.06975 | .020337325559 |
| .05 | Series mixed | 659 | 16.2438 | .018838682517 |
| .05 | Series unified | 736 | 22.4624 | .014725447525 |
| .10 | Picard unified | 1021 | 16.0999 | .057506812019 |
| .10 | Series mixed | 769 | 29.1935 | .050996556254 |
| .10 | Series unified | 829 | 48.7793 | .034363162606 |

The two original W01 unprofiled reruns independently reported about
30.089 and 49.420 seconds for Series mixed and unified respectively.
The largest benefit is at high polynomial dimension; the previous
step counts are unchanged in the nine cases. Small Picard remainder
differences are not evidence of bitwise equivalence.

### Extended experiments

W01, T=20, unified degree 6, symbolic budget 32 except as specified:

| Solver | Threshold | Budget | Seconds | Final x4 width |
| --- | --- | ---: | ---: | ---: |
| Picard | 1e-9 | 32 | 35.4617 | .033727448136 |
| Series | tolerance/8 | 32 | 103.882 | .12812243560 |
| Series | tolerance/1024 | 32 | 96.2158 | .031193316235 |
| Picard | tolerance/8 | 8 | 16.380 | .11890027781 |
| Picard | tolerance/8 | 64 | 16.394 | .048091011773 |
| Series | 1e-9 | 8 | 48.667 | .042319161327 |
| Series | 1e-9 | 64 | 49.476 | .033003400954 |

At the shared 1e-9 setting, Picard is faster and slightly narrower
than Series on W01. Series at tolerance/8 is both slower and wider:
the local threshold is not interchangeable between numerical methods.
Increasing the symbolic budget from 32 to 64 costs under 2% in the
single observed runs and narrows the endpoint. This is not a universal
default recommendation. Both interval variants are time-limited at
approximately T=6.459 (Picard) and 7.875 (Series), with no full safety
proof. QR Series on W001 T=1 with the mixed sweeper remains time-limited:
39 steps, approximately 90.9 s, reached .56338/.55993 for
interval/symbolic. Do not equate these incomplete trajectories with
full-horizon comparisons.

The short continuation matrices on ROBE25-3 and CVDP (T=1/8,
10-second between-step budget) remain mostly stable; 8 of 32 cases
time-limit (Exponential QR). ROBE directional mass certificates
are preserved. CVDP Graded QR interval has a repeated performance
regression: about 2.449, 2.424, 2.443 seconds compared with 1.925233
before the compact changes, accompanied by a smaller remainder.
This needs a matched investigation if it becomes a priority; the
cause is not established.

At T=40 ROBE25-1 GradedPicard interval/symbolic completes with
109.742/111.509 s, mass widths about 4.191e-7/1.155e-8.
ROBE25-3 Exponential interval/symbolic completes with
129.565/138.523 s, mass widths about 1.985e-7/1.654e-7.
GradedSeries interval reaches T=40 but fails the mass criterion;
symbolic is externally terminated.
ROBE25-2 short T=1/8 tests of GradedSeries, GradedPicard and
Exponential Graded all prove the mass criterion in both policies.
CVDP GradedPicard and PosteriorTaylor, each interval/symbolic at
T=7, are all externally terminated at 140 s. Last logged checkpoints
are 4.1291/4.80723 and 3.53/3.53 respectively, not final states.
Composition is the dominant measured cost in the Picard prefixes.

The baseline has 48 complete and 8 time-limited configurations.
The extended campaign has 42 complete and 17 incomplete
configurations including five external kills, across 29 invocations
and approximately 2314 seconds of wall time. Completion does not imply
a proof. These are screening results, not statistically robust estimates.

### Consolidation and next phase

Integration 2a7a8b1 pins Function e9e36b9 (temporary composition/dispatch
instrumentation removed, numerical paths unchanged). The corresponding
benchmark instrumentation is removed only; Integration step profiling,
benchmark selectors and existing scientific regression tests are kept.

Next instrument actual discarded coefficient charges and early
product tails, initially without changing numerical decisions.
Keep local flow, reach composition and endpoint composition
separate. A sum of intermediate charges is workload telemetry,
not an endpoint error bound. In particular, never infer roundoff
by subtracting that sum from an endpoint remainder. A local
acceptance tolerance is not a guaranteed global accuracy target.
Design a budget-based sweeper and correlated vector sweeping only
after these observations; no new numerical user knobs at this stage.

## 2026-12-08 — Sweeping diagnostics and experimental absolute budgets

The native-precision Algebra diagnostics distinguish degree, magnitude,
other and early-cutoff charges. Integration records disjoint local-flow,
reach, endpoint, interval-composition, assembly and other stages when
profiling is enabled. These are intermediate workload sums, not a
decomposition of the endpoint error. Do not infer the propagated error
from their ratios. The early-cutoff ablation is available only for
ordinary symbolic TaylorPicard/GradedTaylorSeries LALO20 runs: on
(default), local-off, off. The LALO20 W01 T=4 screening motivated retaining
the production early cutoff; the optimization trades a conservative
absolute omitted-pair bound against full aggregation and cancellation.

The new experimental unified-error-budget selector shares an
ErrorBudgetSweeper with the local integrator and the carried polynomial,
using the existing degree-six cap. The explicit --sweep-budget is an
absolute charge budget per ordinary sweep (including the early product
tail where applicable), not a step or trajectory tolerance. Mandatory
degree removal overrides the budget, suppresses optional magnitude
removals and increments mandatory_budget_exceeded. The error enclosure
remains valid; no adaptive controller is implied. Log budget_sweeps and
mandatory_budget_exceeded in each stage. Keep all existing defaults.
The initial screening should compare budgets relative to the existing
1e-7 solver tolerance, with fixed symbolic generator count, horizon
and degree. These are diagnostic experiments, not final user-facing
tuning parameters. Full build, tests and numerical results pending.

### Error-budget screening: composition domain failure

All eight W01 T=4 ordinary symbolic error-budget experiments terminated
with composition-domain (segment outside outer domain), including both
solvers and budgets 1e-10 through 1e-7. The reached times range from
approximately 0.03518 to 0.08254. No valid full-horizon comparison is
possible. The prior generic identity/zero-row linear_image for argument
lifting promoted residual radii into generators, reordering outward sums
and potentially reducing the generator set again. Replace it with direct
structural padding of the existing centre, generator columns and residual
radii. Transfer any scalar errors of the extended polynomial to the
corresponding residual radii without reordering old columns or allocating
a new generator. Preserve the strict segment inclusion check. On failure,
report reach/endpoint stage, offending coordinates, exact segment/outer
endpoints and the original segment before lifting. The regression checks
tight domain preservation with a saturated generator budget and nonzero
residual radii. This addresses a concrete enclosure-representation issue;
whether it explains all observed failures is pending a rerun.

### Corrected unified-budget screening and independent policies

Function 5733ee1 removes the implicit cleanup/sweep from TaylorModel
embedding and skips exactly zero range contributions. Integration
950cfff structurally pads affine remainders and reports exact endpoints
on domain failures. Before the Function fix, the W01 Picard budget 1e-9
third reach failed on state coordinate 4 (zero-based), one DP ulp
outside each endpoint; the pre-lift interval exactly matched the
outer domain. Integration 6f7c7ba pins the Function fix. No weakened
domain checks or arbitrary padding.

Archive budget_results_v3.tar.gz, W01, T=4, symbolic 32, degree 6,
early cutoff on, tolerance 1e-7, profiling on, one sample. Eleven of
twelve runs reached T=4 and certified x4 < 5; Series budget 1e-7
was time-limited at T=1.21624627914, not a composition-domain failure.
Columns: policy, seconds, accepted steps, maximum endpoint terms,
final scalar remainder (last accepted step for incomplete run).

| Policy | Seconds | Steps | Max terms | Remainder |
|---|---:|---:|---:|---:|
| Picard threshold 1.25e-8 | 5.82401 | 328 | 1380 | 4.02624596e-3 |
| Picard threshold 1e-9 | 12.2908 | 181 | 3474 | 4.79304105e-4 |
| Picard budget 1e-7 | 7.74835 | 640 | 1346 | 9.67564701e-3 |
| Picard budget 1e-8 | 12.5848 | 179 | 5170 | 7.09750071e-4 |
| Picard budget 1e-9 | 27.618 | 173 | 8434 | 1.09263957e-4 |
| Picard budget 1e-10 | 52.1988 | 179 | 10413 | 3.55965720e-5 |
| Series threshold 1.25e-8 | 28.5476 | 1193 | 931 | 7.99520894e-3 |
| Series threshold 1e-9 | 16.3577 | 246 | 3158 | 5.68111996e-4 |
| Series budget 1e-7 (incomplete) | 120.007 | 6545 | 199 | 8.33899281e-3 |
| Series budget 1e-8 | 23.1249 | 484 | 3609 | 1.17620044e-3 |
| Series budget 1e-9 | 32.861 | 217 | 8015 | 1.25177961e-4 |
| Series budget 1e-10 | 58.4977 | 217 | 10220 | 3.857451997e-5 |

Picard budget 1e-10 local attempt 1.31773 s, composition 50.19247 s.
Compared with threshold 1e-9, final x4 width decreases from
0.65434253171 to 0.65349328536 (only about 0.13%), despite a
13.5-fold smaller remainder. Avoid tuning by remainder alone.
The per-sweep allowance is not a bound for an entire composition;
intermediate errors may be amplified or attenuated. The frequency of
mandatory overruns does not quantify their magnitude or propagated
effect. No reason yet to raise the degree cap.

Structural audit (Function 5733ee1): patch copy, join and set_properties
preserve existing Taylor models without explicit sweeping. Model
construction from a raw expansion still calls cleanup, which can be
necessary to sort/unique input and is deliberately not changed globally.
Arithmetic add/sub/FMA and series composition sweep as intended.
This is a targeted audit of the carried construction path, not a
proof that every operation in Function is sweep-free.

Next isolate local versus carried policy with the benchmark-only
--local-sweeper override (graded-threshold-picard, graded-threshold-1e-9,
error-budget with --local-sweep-budget). The carried-only error-budget
selector uses --sweep-budget and leaves the local default unless an
explicit local override is supplied. Unified selectors retain their
previous behavior and reject overrides. All new experiments require
explicit ordinary symbolic Picard or Series, no QR. Keep both degree
caps 6 by explicitly choosing local and carried policies. The existing
comparison prints actual local factory and carried properties. Existing
non-LALO benchmark callers and solver defaults are unchanged.
First cross threshold 1e-9 and budget 1e-9 in both directions, for each
solver; use the two matching unified controls above. Compare stage
counters, step acceptance, carried term count, endpoint width, safety
and time. Only after isolating these effects design a propagated
composition error budget; no additional production settings.
Build and numerical verification of the new experimental selectors pending.

### Independent local/carried policies and composition boundary profile

Re-read mixed_sweeping_results.tar.gz and budget_results_v3.tar.gz.
All eight configurations below completed W01 to T=4 and verified
x4 < 5. T = GradedThresholdSweeper, B = ErrorBudgetSweeper; first
letter local, second carried. Both parameters 1e-9, degree six,
symbolic generator cap 32, early cutoff on, one profiled sample.
The log factory/initial properties confirm the intended policies.

| Integrator | Local/carried | Seconds | Composition s | Steps | Max terms | Endpoint remainder | x4 width |
|---|---|---:|---:|---:|---:|---:|---:|
| Picard | T/T | 12.2908 | 10.883200917 | 181 | 3474 | 4.79304105272e-4 | 0.65434253171 |
| Picard | T/B | 26.4987 | 24.960469531 | 181 | 8176 | 1.20412909441e-4 | 0.65366129025 |
| Picard | B/T | 12.5692 | 11.050453706 | 173 | 3616 | 4.66627739961e-4 | 0.65431991255 |
| Picard | B/B | 27.618 | 25.960537208 | 173 | 8434 | 1.09263957051e-4 | 0.65363841486 |
| Series | T/T | 16.3577 | 11.733057376 | 246 | 3158 | 5.68111995906e-4 | 0.65450901993 |
| Series | T/B | 30.7959 | 26.509223080 | 217 | 8014 | 1.34421754688e-4 | 0.65368865309 |
| Series | B/T | 16.3464 | 12.013818629 | 227 | 3245 | 5.28825876046e-4 | 0.65443303544 |
| Series | B/B | 32.861 | 28.431101003 | 217 | 8015 | 1.25177960732e-4 | 0.65366993068 |

The carried policy dominates term counts, time and scalar remainder
in this experiment; local policy affects step acceptance, but the
Series step counts also depend on carried policy. B/T improves step
counts without a clear timing advantage over T/T (single sample).
B/B versus B/T roughly doubles time while reducing physical x4 width
by only 0.10% (Picard) or 0.12% (Series). Parameter equality is an
experimental convention, not equivalence of the two sweeping policies.

Pin Function df46bd9 and attach its opt-in scalar Taylor composition
diagnostics to the existing six disjoint sweeping stages. Emit
composition-error-profile alongside sweeping-profile using --profile 1;
existing scopes restore both collectors on exit, including exceptions.
Report counts and maxima of normalized input, outer scalar, Horner and
result scalar errors, plus cumulative FMA product-roundoff and
propagated-error charges. These maxima may refer to different scalar
outputs or steps; the FMA totals are not propagated endpoint contributions.
The Horner bound includes normalization error propagated through the
evaluation and excludes the outer scalar remainder; in symbolic
composition it excludes transport of the independent carried affine
remainder. It does not isolate all roundoff or optional sweeping error.
Endpoint and reach stages can contain more than one scalar composition
per step. Existing profile-off path, integrator policies, certificates
and public settings remain unchanged.

Next measure Picard T/T, B/T and B/B at the same parameters to compare
Horner bounds by stage. Verify unchanged results relative to previous
logs and profile off, and execute the Function and Integration regression
tests. Profile maxima alone do not characterize the distribution or
identify the largest-error component; before a controller is implemented,
retain per-component, per-attempt bounds and derive a physical-unit
allocation from the requested accuracy. No adaptive controller yet.


### Pointwise symbolic continuation profile, 2026-12-08

Pin Function 6c9cde5. The preceding aggregate measurements motivate a
controller for the physical endpoint rather than another uniform-budget
sweep. Before introducing a controller, capture the scalar boundaries
and affine hulls at each ordinary symbolic reach/endpoint composition.
Enable pointwise capture only for symbolic, non-affine benchmark cases
with both --profile 1 and --progress 2. Aggregate profiles are unchanged
when detailed progress is off. Emit symbolic-composition-detail records
outside the numerical step timer and clear the completed samples after
each public step request. Label by public step number, initial time,
proposed duration, accepted duration (zero if the request failed),
request status, stage and stage-local composition ordinal. A completed
composition in a failed request is still a useful observation. These
ordinals are not internal local-solver retry identifiers. Input indices
refer to lifted arguments (reach includes the extra time argument);
output indices refer to physical state coordinates. Emit the native
DP bounds exactly as dyadics, including asymmetric remainder hulls.
The transported hull excludes new scalar errors and generator reduction;
the final hull includes them. Do not subtract these hulls to infer
independent contributions. QR/mapped output and symbolic outer cases
are outside this experiment. Detailed capture adds overhead within
composition, so do not compare its timing directly with profile-off.
The regression checks stage/sample counts, output term counts and the
existing diagnosed/undiagnosed endpoint range equivalence. No solver
policy, acceptance rule or production configuration changes. CI and
new numerical results are pending.


### Pointwise Picard B/T results and endpoint budget design

Analyse pointwise_picard_BT(2).log, LALO20 W01, T=4, degree six,
local error-budget 1e-9, carried graded threshold 1e-9, early cutoff on,
32 generators, local requested step accuracy 1e-7. The trajectory
completed all 173 steps in 12.9405 s with endpoint remainder
4.6662773996e-4, x4 width 0.65431991255 and certified reach upper
4.2574914826 < 5. The step count, remainder and physical width reproduce
the previous B/T result at the reported precision. Detailed logging time
is not directly comparable to profile-off execution.

There are 1211 scalar output records in each stage (173 x 7). The
Horner/outer and Horner/final-remainder ratios below compare certified
bounds for the same component and composition; the latter is not a
fraction of actual error or an attribution of the final enclosure.

| Stage | Median Horner | Maximum Horner | Median Horner/outer | Horner > outer | Median Horner/final radius |
|---|---:|---:|---:|---:|---:|
| Reach | 5.70012e-7 | 1.85598e-6 | 38.15 | 99.42% | 4.11% |
| Endpoint | 2.08535e-7 | 7.60316e-7 | 10.64 | 98.02% | 1.57% |

| Physical output | Endpoint median Horner | Endpoint maximum Horner | Median Horner/outer |
|---|---:|---:|---:|
| x1 | 1.07859e-7 | 1.76423e-7 | 10.12 |
| x2 | 1.65287e-7 | 3.08133e-7 | 8.07 |
| x3 | 3.06839e-7 | 5.36296e-7 | 17.43 |
| x4 | 3.81774e-7 | 7.10680e-7 | 14.34 |
| x5 | 4.21029e-7 | 7.60316e-7 | 7.44 |
| x6 | 6.58846e-8 | 1.31955e-7 | 10.79 |
| x7 | 2.73779e-7 | 4.75427e-7 | 11.94 |

The median endpoint Horner bound grows from 9.73e-8 for start times
in [0,1) to 4.56e-7 for [3,4), while the median Horner/final-radius
ratio decreases from 5.74% to 0.79%. x5 has the largest Horner bound,
whereas x4 has the largest final remainder. Thus local error generation
and subsequent dynamical amplification are distinct. Neither summing
Horner bounds over time nor subtracting remainder hulls is a certified
final-error attribution.

A naive endpoint budget equal to the requested local tolerance 1e-7
would be exceeded by 934/1211 scalar outputs and at least one output in
166/173 steps. A budget equal to the outer scalar error would trigger
171/173 steps. At 2e-7, 3e-7 and 5e-7, the corresponding scalar/step
counts are 618/154, 408/126 and 167/66. These are replay counts on the
unchanged trajectory, not predictions of adaptive trajectories.

Proposed first controller experiment: endpoint-only ordinary symbolic
composition, independent of the local-flow and reach policies. Use a
physical absolute per-output bound (initial experimental target equal
to the requested local accuracy, 1e-7 here), with the Horner error as
the acceptance certificate. This is an accuracy allocation for one
composition, not a global trajectory error guarantee. Avoid a strict
relative budget tied to the realized outer error or accumulated hull.
Start from the existing policy; retry only offending outputs if feasible,
with less optional sweeping, retaining the hard degree limit. Always
restart the polynomial evaluation and any policy-dependent normalization
from immutable inputs; do not re-sweep the stored carried polynomial.
The outer scalar error, mandatory degree tail and arithmetic floor must
not be hidden by subtraction. Use a bounded retry strategy and report
budget failure explicitly; no silent increase of the target or endless
retry. Propagate the original affine remainder only after accepting the
polynomial evaluation, then add scalar errors once. Do not retain the
experimental retry policy as a new default carried policy. Record cost,
retry counts, actual per-output bounds, physical width and safety, not
just the final remainder. A later trajectory-level guarantee requires
separate validated propagation of the error allocations. No mapped
outputs or new public production settings in the first experiment.

This entry starts from Integration aa87f65 after apply-format. No
source changes or dependency gitlink updates in this documentation
commit; the controller remains a design proposal.


### Endpoint composition budget experiment wiring, 2026-12-08

Wire Function baa7555 only to the independently composed ordinary
symbolic endpoint, not reach, local flow or QR. The internal RAII
trajectory scope and LALO20-only --endpoint-composition-budget option
require ordinary symbolic Picard/Series and a carried graded-threshold
sweeper. Failed certification terminates the trajectory with status
composition-budget at the previous accepted endpoint; no implicit step
reduction, relaxation or fallback. Log per-output attempts at progress 2
(and on failure) and summary counts independently of profiling. The
numerical timer includes retries.

Dependency updates are frozen. Keep all gitlinks unchanged. A temporary
dependent-type availability check supports the pinned build and rejects
the enabled experiment before benchmarking if Function lacks its
primitive. For a combined local test, check out baa7555 in ss/fun without
staging or committing the gitlink, then rebuild. The regression checks
scope restoration, exact affine endpoint, unchanged reach range and
shared remainder with the new Function; the pinned build checks explicit
rejection. Remove the shim when the dependency is deliberately advanced.
No new production settings. Compilation and CI pending, including the
combined checkout. First test B/T with target 1e-7; early failure is a
useful result rather than a reason to silently increase the target.


### Pin the required endpoint composition primitive

Advance only ss/fun from 6c9cde5 to baa7555, the Function revision
required by the endpoint composition experiment. The previous frozen
pin prevented the benchmark from enabling the controller. All other
gitlinks, including transitive pins within Function, remain unchanged
by this Integration change. The compatibility check is retained for
now; the normal recursive checkout now includes the primitive.


### Long-horizon endpoint budget campaign, 2026-12-08

Read all 20 logs in endpoint_long_results.tar.gz. W005 (instance 2)
and W01 (instance 3), local error-budget 1e-9, degree six, ordinary
symbolic continuation, generator cap 32, early cutoff on, target T=20,
one profiled sample and a 120 s between-step computational limit.
BT and BT10 use carried graded thresholds 1e-9 and 1e-10; BB uses
carried error-budget 1e-9. A5/A2 use BT with endpoint-only Horner
targets 5e-7/2e-7. The unchanged local factory and actual carried
properties are printed in the logs. All 17 completed trajectories
certify safety; three W01 runs hit the time limit. There are no
composition-budget failures in this campaign. Total numerical time
1187.1029 s; logging and setup are excluded.

| Instance | Solver | Mode | T | Seconds | Steps | Max carried terms | Endpoint remainder | Endpoint x4 width |
|---|---|---|---:|---:|---:|---:|---:|---:|
| W005 | Picard | BT | 20 | 15.6813 | 549 | 1621 | 3.7944971750e-4 | 0.014446740156 |
| W005 | Picard | BT10 | 20 | 31.1711 | 559 | 2965 | 1.2062899166e-4 | 0.013945152620 |
| W005 | Picard | BB | 20 | 33.0486 | 556 | 3613 | 1.2977232501e-4 | 0.013963843725 |
| W005 | Picard | A5 | 20 | 15.6599 | 549 | 1621 | 3.7944971739e-4 | 0.014446740156 |
| W005 | Picard | A2 | 20 | 49.7727 | 542 | 9038 | 2.3118769152e-4 | 0.014155876084 |
| W005 | Series | BT | 20 | 23.4643 | 657 | 1474 | 5.0510293124e-4 | 0.014697260557 |
| W005 | Series | BT10 | 20 | 39.1025 | 646 | 2716 | 1.5231790936e-4 | 0.014008089122 |
| W005 | Series | BB | 20 | 41.4053 | 654 | 3126 | 1.6139065091e-4 | 0.014026680014 |
| W005 | Series | A5 | 20 | 23.3992 | 657 | 1474 | 5.0510293107e-4 | 0.014697260557 |
| W005 | Series | A2 | 20 | 43.9544 | 657 | 6041 | 4.1257766305e-4 | 0.014512924879 |
| W01 | Picard | BT | 20 | 42.7869 | 604 | 3874 | 1.5069068673e-3 | 0.033287799499 |
| W01 | Picard | BT10 | 20 | 78.5492 | 570 | 7426 | 4.0924780923e-4 | 0.031142211472 |
| W01 | Picard | BB | 20 | 100.81 | 572 | 9124 | 2.8898199217e-4 | 0.030907343388 |
| W01 | Picard | A5 | 20 | 71.5793 | 599 | 9606 | 1.0681562992e-3 | 0.032424226769 |
| W01 | Picard | A2 | 19.51536 | 120.091 | 549 | 12012 | 2.1890814609e-4 | 0.041140170666 |
| W01 | Series | BT | 20 | 54.6771 | 770 | 3425 | 1.9788447893e-3 | 0.034224739415 |
| W01 | Series | BT10 | 20 | 96.3305 | 763 | 6863 | 5.2368402469e-4 | 0.031368458470 |
| W01 | Series | BB | 19.89085 | 120.007 | 737 | 8674 | 3.7004519028e-4 | 0.033257467735 |
| W01 | Series | A5 | 20 | 65.5436 | 799 | 5451 | 1.7669231365e-3 | 0.033793903401 |
| W01 | Series | A2 | 13.87832 | 120.069 | 582 | 12012 | 3.9344130579e-4 | 0.103991233920 |

Incomplete endpoint widths/remainders refer to the reached time, not
T=20. Safety is not proved for the full horizon in these three runs,
despite reach upper bounds below 5 on their computed prefixes.
The static BT10 improves W01 x4 endpoint width by 6.45% (Picard)
and 8.35% (Series) relative to BT, versus only 2.59% and 1.26%
for A5. W005 BT10 is faster and narrower than BB and A2.
A5 has zero retries on W005 and matches BT width at the reported
precision. Static comparisons affect both reach and endpoint, unlike
the experimental controller, so do not attribute all differences
solely to endpoint allocation.

| Instance | Solver | Mode | Scalar outputs attempted | Retries | Median initial Horner of retried outputs | Median retry Horner | Maximum retry Horner |
|---|---|---|---:|---:|---:|---:|---:|
| W005 | Picard | A2 | 3794 | 1422 | 3.08289e-7 | 6.91802e-11 | 1.84687e-9 |
| W005 | Series | A2 | 4599 | 958 | 2.82605e-7 | 1.37660e-10 | 7.12986e-10 |
| W01 | Picard | A5 | 4193 | 1091 | 7.26284e-7 | 1.79040e-8 | 1.48608e-7 |
| W01 | Series | A5 | 5593 | 502 | 6.81237e-7 | 2.75180e-8 | 7.41163e-8 |
| W01 | Picard | A2 | 3843 | 3408 | 6.13440e-7 | 2.82627e-9 | 1.71759e-7 |
| W01 | Series | A2 | 4074 | 3303 | 5.87719e-7 | 5.79906e-9 | 1.20317e-7 |

All 10684 retries succeed; the median post-retry bounds often lie
orders of magnitude below their target. This identifies the
degree-only retry as excessively conservative in retaining terms.
The high retained term counts also increase later reach evaluation
cost; a single-step controller must account for carried complexity.
Next improve the Function prototype with an intermediate nonzero
threshold, guided heuristically by observed certified Horner error
relative to target, and a bounded degree-only fallback. Recompute
normalization from the immutable polynomial at each trial policy;
certify actual physical Horner error, never assume its dependence
on threshold is linear or monotonic. Record attempted thresholds,
radii and terms. Consider per-output reuse of prior successful
thresholds only after measuring the intermediate-retry behavior.
Keep static BT10 as the efficiency/accuracy comparator. Avoid new
sweeper or global trajectory policy until this experiment is tested.
No code or gitlink changes in this journal entry.


### Calibrated endpoint retry telemetry, 2026-12-08

Integration 490220d advances only ss/fun to Function c028125, which
implements the positive intermediate threshold before degree-only
fallback. Remove the obsolete availability shim. Consume the native
Function report directly, preserving the existing per-attempt fields
and summary outputs/retries/failures semantics. Append kind (baseline,
calibrated, fallback), exact dyadic threshold and resulting scalar term
count. Count retry evaluations separately from outputs needing retries;
record attempted and accepted intermediate and fallback evaluations and
baseline accepts. A final failed output counts as a failure, not an
acceptance. Reports remain trajectory-scoped and logging outside the
numerical timer. The exact-flow regression checks baseline telemetry;
a synthetic accounting test distinguishes the four outcomes without
changing the actual mathematical retry tests in Function. No additional
gitlink or numerical algorithm changes. User applies formatting.


### Calibrated retry short-horizon campaign, 2026-12-08

Parsed all eight logs in calibrated_budget_results.tar.gz and matched
the original eight W01 logs in endpoint_budget_results.tar.gz.
Function c028125, Integration 17df6b9, local error-budget 1e-9,
carried graded threshold 1e-9, degree six, symbolic generator cap 32,
early cutoff on, target T=4. Single profiled runs. All seven completed
trajectories certify safety. The strict Picard case remains incomplete.

| Solver | Target | T | Seconds old/new | Max carried terms old/new | Steps new | Final endpoint remainder new | x4 width new |
|---|---:|---:|---:|---:|---:|---:|---:|
| Picard | 5e-7 | 4 | 17.4402 / 13.3897 | 6915 / 4083 | 173 | 4.4271500462e-4 | 0.65428056063 |
| Picard | 3e-7 | 4 | 28.8699 / 16.1137 | 10622 / 4828 | 173 | 3.2843276606e-4 | 0.65406949246 |
| Picard | 2e-7 | 4 | 36.5135 / 18.2493 | 10622 / 5906 | 173 | 2.5368817686e-4 | 0.65392418442 |
| Picard | 1e-7 | 3.68813124 | 40.7756 / 20.1394 | 12012 / 7234 | 163 | 1.3559577558e-4 | 0.62140644593 |
| Series | 5e-7 | 4 | 19.2484 / 17.1208 | 5376 / 3458 | 227 | 5.1932837196e-4 | 0.65441967511 |
| Series | 3e-7 | 4 | 31.6057 / 19.5565 | 9344 / 4093 | 227 | 4.0361583366e-4 | 0.65420966325 |
| Series | 2e-7 | 4 | 42.0139 / 21.1070 | 10579 / 5131 | 217 | 3.0398674110e-4 | 0.65402258481 |
| Series | 1e-7 | 4 | 50.7258 / 25.2185 | 12012 / 7130 | 217 | 1.9761830420e-4 | 0.65381717214 |

Picard 1e-7 old reached only T=3.59008156, so its time and endpoint
metrics are not a same-horizon comparison. Total new numerical time
150.8949 s. The new endpoint remainder is larger than in the old
controller at the same target, as expected from retaining fewer terms;
the completed x4 widths differ by less than 0.0004 in absolute value.
At T=4 the physical improvement relative to baseline BT is still small.

| Solver | Target | Calibrated attempts | Calibrated accepts | Fallback attempts | Fallback accepts | Median accepted calibrated error / target |
|---|---:|---:|---:|---:|---:|---:|
| Picard | 5e-7 | 117 | 117 | 0 | 0 | 0.67234 |
| Picard | 3e-7 | 427 | 427 | 0 | 0 | 0.68740 |
| Picard | 2e-7 | 655 | 641 | 14 | 14 | 0.70327 |
| Picard | 1e-7 | 896 | 839 | 57 | 56 | 0.72855 |
| Series | 5e-7 | 84 | 84 | 0 | 0 | 0.63756 |
| Series | 3e-7 | 452 | 452 | 0 | 0 | 0.68509 |
| Series | 2e-7 | 760 | 759 | 1 | 1 | 0.72190 |
| Series | 1e-7 | 1176 | 1135 | 41 | 41 | 0.74871 |

Total 10994 attempted outputs, 4567 requiring retries, 4680 additional
evaluations; 4454 calibrated successes (97.53%), 112 fallback successes
out of 113. Median calibrated acceptance is 64-75% of the target, rather
than orders of magnitude below it. The remaining Picard failure is
output index 3 (x4), attempted step 164 at T=3.688131240467358,
proposal h=0.0338474153165354. Horner bounds baseline 7.7320088905e-7,
calibrated 1.6022593900e-7 (threshold 6.4666247424e-11), fallback
1.0192628131e-7. Term counts 1415, 1662, 1716. The fallback exceeds the
budget by 1.93%; no accepted map for that request. This does not isolate
the mandatory degree tail from other propagated arithmetic error.

Before further retry tuning, repeat selected T=20 experiments comparing
calibrated 2e-7 with static BT10 and the previous long-horizon logs.
Series 1e-7 may also be informative; Picard 1e-7 already fails before
T=4. A later solver-level response to a composition-budget failure may
require step reduction or a degree-policy change, but neither is
implemented here. No new algorithm or dependency changes in this entry.


### Extended calibrated endpoint campaign, 2026-12-08

Read the actual calibrated_extended_results.tar.gz archive: 60 logs
and status.txt, all 60 processes exit zero. Numerical status and safety
must be read from the log, not process exit status. Three LALO20
instances, Picard/GradedSeries, horizon 20, local error-budget 1e-9,
carried degree six, generator cap 32, early cutoff on, 120 s between-step
computational limit. One profiled trajectory per configuration; small
timing differences do not establish a performance advantage.
Total numerical time 1912.6598 s, 31204 accepted steps.
57 completed trajectories certify safety; two composition-budget
failures and one time-limit. No full-horizon safety claim for the
three incomplete trajectories. Maximum certified reach upper among
completed runs: 4.253638 (W001), 4.382265 (W005), 4.570549 (W01);
strict limits 4.5, 4.5, 5 respectively.

Table cells below are numerical seconds / endpoint x4 width / maximum
carried term count. A numeric mode denotes the calibrated per-output
endpoint Horner target with carried graded threshold 1e-9; BT, BT10
and BB are static carried graded threshold 1e-9, threshold 1e-10
and error-budget 1e-9. All cells refer to T=20 except the three
explicitly marked partial trajectories.

| Mode | W001 Picard | W001 Series | W005 Picard | W005 Series | W01 Picard | W01 Series |
|---|---|---|---|---|---|---|
| BT | 3.19639 / .002670798183 / 516 | 8.55600 / .002718158691 / 415 | 15.6877 / .014446740156 / 1621 | 23.5787 / .014697260557 / 1474 | 42.9623 / .033287799499 / 3874 | 54.5284 / .034224739415 / 3425 |
| BT10 | 4.50263 / .002620350858 / 794 | 9.94548 / .002641835851 / 754 | 31.1440 / .013945152620 / 2965 | 39.1739 / .014008089122 / 2716 | 78.5196 / .031142211472 / 7426 | 96.3996 / .031368458470 / 6863 |
| BB | 3.83167 / .002636374583 / 665 | 9.34044 / .002661296715 / 581 | 33.0298 / .013963843725 / 3613 | 41.4567 / .014026680014 / 3126 | 100.637 / .030907343388 / 9124 | 120.109 / .033257467735 / 8674 (T=19.890848, time-limit) |
| 1e-5 | 3.20028 / .002670798182 / 516 | 8.55809 / .002718158691 / 415 | 15.6869 / .014446740156 / 1621 | 23.4495 / .014697260557 / 1474 | 42.7776 / .033287799499 / 3874 | 54.6602 / .034224739415 / 3425 |
| 5e-7 | 3.20075 / .002670798182 / 516 | 8.50884 / .002718158691 / 415 | 15.6701 / .014446740156 / 1621 | 23.5778 / .014697260557 / 1474 | 47.5268 / .033137207980 / 4478 | 57.2329 / .034053786020 / 3757 |
| 4e-7 | 3.20784 / .002670798182 / 516 | 8.51060 / .002718158691 / 415 | 16.3349 / .014446740156 / 1621 | 23.4828 / .014697260557 / 1474 | 54.1606 / .032637422255 / 5067 | 61.7295 / .033810503946 / 4190 |
| 3e-7 | 3.19937 / .002670798182 / 516 | 8.54587 / .002718158691 / 415 | 15.7904 / .014472967185 / 1662 | 23.4391 / .014697260557 / 1474 | 59.6564 / .032231534885 / 5749 | 70.3044 / .032958151097 / 4762 |
| 2e-7 | 3.20269 / .002670798182 / 516 | 8.50017 / .002718158691 / 415 | 18.2823 / .014403488643 / 1925 | 24.9355 / .014669179693 / 1599 | 69.5237 / .031783584054 / 6879 | 79.2503 / .032400307892 / 6207 |
| 1.5e-7 | 3.19790 / .002670798182 / 516 | 8.50738 / .002718158691 / 415 | 20.2734 / .014292827550 / 2107 | 27.3094 / .014521102197 / 1750 | 76.5715 / .031475858719 / 7607 | 87.3028 / .031985694910 / 6709 |
| 1e-7 | 3.20056 / .002671059481 / 521 | 8.53735 / .002718158691 / 415 | 23.5440 / .014199858097 / 2347 | 31.3464 / .014360788856 / 1999 | 19.6307 / .621406445930 / 7234 (T=3.688131, budget) | 30.5329 / .682084208900 / 7130 (T=4.727024, budget) |

The static BT10 is still a strong cost/accuracy reference. Calibrated
targets give useful intermediate Pareto points, not uniform dominance.
On W01 2e-7 both solvers now complete (previous degree-only retry
hit 120 s), with 4.52%/5.33% narrower final x4 than BT. At 1.5e-7
they complete with 5.44%/6.54% improvements, compared to BT10's
6.45%/8.35%. Picard at 1.5e-7 is almost as expensive as BT10 and
has a larger maximum carried polynomial. On W005, 1e-7 completes
with 1.71%/2.29% narrower x4 at lower time than BT10, which improves
width by 3.47%/4.69%. The W005 Picard 3e-7 width is slightly larger
than BT, so tighter composition target does not guarantee a narrower
final enclosure. Reach and endpoint static policies differ from the
endpoint-only controller. Do not equate final Horner or remainder
radius with the physical width of a trajectory.

| Stage | Evaluations | Within budget |
|---|---:|---:|
| Baseline | 151348 | 119189 |
| Calibrated | 32159 | 31378 |
| Degree-only fallback | 781 | 779 |

All 184288 individual attempt records match summary counters:
151348 outputs and 32940 extra evaluations. Calibrated acceptance
97.571%, accepted error/target median .645921, 10th/90th percentiles
.519941/.843260, 99th .976744. Fallback acceptance 779/781.
In W01 Picard 1e-7, attempted step 164 at T=3.688131240467358,
output index 3, baseline/calibrated/fallback error 7.7320088905e-7,
1.6022593900e-7, 1.0192628131e-7; final term count 1716.
In W01 Series 1e-7, attempted step 251 at T approximately 4.727024,
same output, error/target ratios 6.756931, 1.517023, 1.002062;
term counts 1488/1672/1716. Both failures are after degree-only
fallback, not calibration failures alone. Full degree-six occupancy
is a clue, not attribution of the error to the mandatory tail.

Persistence measured by joining output index and consecutive accepted
step ordinals within each run. Among 30621 consecutive calibrated
acceptance pairs, threshold ratio (new/old) lies within a symmetric
factor 1.1 in 93.45%, 1.25 in 98.26%, 1.5 in 99.84%; median
1.000349, 5th/95th percentiles .958979/1.067048. In a separate join,
31368 baseline evaluations follow a calibrated acceptance in the
previous successfully accepted step: 30675 (97.79%) fail and 693 pass.
This motivates using the previous accepted positive threshold as a
candidate rather than always paying for baseline failure. Up to
30675 evaluations (16.65% of observed scalar attempts) could be
avoided in an idealized replay, not an actual predicted speedup.
Trajectory and retained polynomial can change with a different
policy. The measured persistence cannot certify a proposed threshold.

The timing profile provides combined composition, not separate
reach and endpoint wall times. For W01 Picard BT/2e-7/1.5e-7,
composition time 38.2218/64.6216/71.6184 s; total time
42.9623/69.5237/76.5715 s. Series composition times
40.3447/65.0752/73.0748 s; totals 54.5284/79.2503/87.3028 s.
Median carried terms Picard 3125/4824/5554, Series
2863.5/4179/4771. This increases the workload of later reach
composition; FMA and early-pair counters are not wall-clock
attribution. Do not sum overlapping phase timings.

Next investigate a bounded suggested-step rejection/retry at
Integration level, from the same immutable accepted carried state,
with no publication of the failed candidate's reach or endpoint.
Do not shorten an exact requested step silently. Test whether a
smaller local step actually reduces the physical Horner radius;
mandatory degree and arithmetic floors need not decrease monotonically.
No implicit target relaxation or unbounded retry. Independently
investigate an optional per-component threshold predictor using only
accepted prior steps, with renewed a posteriori certification,
bounded fallbacks, ability to increase threshold again, and reset
when its context changes. Do not put mutable trajectory history
inside the Algebra sweeper or Function mathematical object.
Compare with the current calibrated controller and static BT10.
No numerical changes or gitlink updates in this journal entry.


### Accepted-step threshold predictor, 2026-12-08

Integration 1ceaafd pins Function db3ae21. Add opt-in LALO20
--endpoint-threshold-prediction on (default off), requiring the existing
endpoint composition budget. Each trajectory scope owns per-output
suggestions; no mutable policy or Function history. After a successful
public step, use the accepted positive threshold multiplied by 0.7 B/e,
clamped to [0.5,2], with zero error allowing a doubling. At the ordinary
threshold or above it, suggest zero (ordinary start). After degree-only
acceptance, suggest half of the last positive threshold if representable.
A missing or ambiguous report resets history. A rejected request never
publishes its partial report into the history. This benchmark uses fixed
output order, carried policy and physical frame. All proposed thresholds
are independently certified by Function with bounded retries. Count
predicted starts and their first-attempt successes separately; preserve
retry-evaluations and output counts. Tests exercise transactional history,
threshold increase and decrease, fallback and reset, plus accounting.
No further gitlink changes, no production settings, no temporal rejection
policy in this change. CI and numerical comparison pending.


### Final paired threshold campaign, 2026-12-08

Parsed all 142 logs, commands and status records from
final_threshold_results.tar.gz, recorded Integration ca2e378
(the validated rational goal and MSVC shadowing fix), arm64 Darwin.
The metadata's git ls-tree output for ss/fun is empty, probably
because the command was run from the build directory; the repository
revision pins Function db3ae21. Executable checksum recorded.
All 142 process exit codes are zero; 133 trajectories complete
their requested horizon and certify safety, 9 stop with
composition-budget, none with time-limit. Numerical time 4905.6842 s
and summed per-process integer wall times 6108 s. The safety upper
ranges among completed trajectories are W001 4.253356--4.253638,
W005 4.381655--4.382265, W01 4.257289--4.570549 (limits 4.5,4.5,5).
These are one profiled trajectory per log; 24 extra logs are
replicates, not distinct configurations.

All individual attempt records match summary counters. Totals
including incomplete and replicated runs:

| Metric | Prediction off | Prediction on |
|---|---:|---:|
| Outputs attempted | 200100 | 192006 |
| Scalar evaluations | 267548 | 192735 |
| Extra evaluations | 67448 | 729 |
| Outputs needing retries | 65300 | 723 |
| Baseline accepts | 134800 | 126142 |
| Predicted starts | 0 | 65439 |
| Predicted accepts | 0 | 65141 |
| Calibrated attempts | 65300 | 723 |
| Calibrated accepts | 63152 | 717 |
| Degree-only attempts | 2148 | 6 |
| Degree-only accepts | 2145 | 0 |
| Failed output | 3 | 6 |

The equal-horizon comparison is 52 of 58 on/off pairs. Exclude
all incomplete pairs from performance and final-width comparisons.
Extra evaluations 52477 -> 644 (-98.77%); total evaluations
236038 -> 184478 (-21.84%); total numerical time 1673.0870 ->
1541.4955 s (-7.87%). Of these, 30 pairs have off-policy retry
activity; all reduce retry evaluations and aggregate time drops
9.71%. The other 22 pairs have no retries and aggregate time rises
0.034%; the six negative controls with target 1e-5 show -0.092%,
both compatible with timing noise. Across completed pairs, final
width changes range -0.536% to +0.178%, endpoint remainder changes
-5.39% to +3.30%; 19 improve, 22 unchanged and 11 worsen in each
metric. Do not equate final Horner accuracy with a trajectory bound.
65,141/65,439 (99.54%) predicted starts meet the budget immediately.
Accepted predicted error/target median .699853; p10 .669166, p90
.722471, p1 .556324, p99 .905279. No evidence that further tuning
the 0.7 goal is needed. No accepted over-budget output in telemetry.

W01, T=20, median [min,max] seconds for the three repetitions:

| Solver | Mode | Off or static | On |
|---|---|---|---|
| Picard | BT | 42.770 [42.708,44.672] | - |
| Picard | BT10 | 78.205 [78.193,82.301] | - |
| Picard | 2e-7 | 69.353 [69.320,69.391] | 59.909 [59.851,60.012] |
| Picard | 1.5e-7 | 76.489 [76.473,76.510] | incomplete T=4.822020, all three |
| Series | BT | 54.669 [54.592,54.785] | - |
| Series | BT10 | 96.155 [95.820,96.467] | - |
| Series | 2e-7 | 78.991 [78.872,79.860] | 71.010 [70.976,71.240] |
| Series | 1.5e-7 | 87.302 [87.165,88.893] | 76.085 [75.927,76.180] |

Identical numerical summaries across repetitions for each policy.
Completed reductions 13.62%, 10.10%, 12.85% respectively for
Picard 2e-7, Series 2e-7 and Series 1.5e-7. Combined composition
median time respectively 64.469 -> 54.985, 64.821 -> 56.604,
73.210 -> 61.892 s, explaining essentially the time reductions.
Profile does not isolate reach/endpoint wall-clock time.

W01 T=20 first repetition, seconds / final physical x4 width /
maximum carried terms. Incomplete cases excluded:

| Mode | Picard off/static | Picard on | Series off/static | Series on |
|---|---|---|---|---|
| BT | 44.672/.033287799/3874 | - | 54.592/.034224739/3425 | - |
| 5e-7 | 47.240/.033137208/4478 | 45.926/.033158065/4618 | 57.123/.034053786/3757 | 56.436/.034050173/3757 |
| 4e-7 | 53.990/.032637422/5067 | 49.092/.032628900/5140 | 61.875/.033810504/4190 | 58.978/.033629408/4187 |
| 3e-7 | 59.437/.032231535/5749 | 53.087/.032246595/5684 | 70.395/.032958151/4762 | 63.786/.032992307/4767 |
| 2e-7 | 69.391/.031783584/6879 | 59.909/.031787668/6756 | 78.872/.032400308/6207 | 70.976/.032388611/5618 |
| 1.5e-7 | 76.510/.031475859/7607 | incomplete | 87.302/.031985695/6709 | 75.927/.031968415/6336 |
| BT10 | 82.301/.031142211/7426 | - | 96.155/.031368458/6863 | - |
| BB | 102.952/.030907343/9124 | - | 120.239/.031065108/8674 | - |

BT10 and BB retain tighter final widths and are valid static
references; BB now completes both solvers within the 180 s cap.
W005 target 1e-7 with prediction completes both solvers: Picard
23.648 -> 20.703 s, Series 31.286 -> 27.816 s. W001 nearly all
targets inactive; tighter static BT10 gives a larger accuracy gain.
Polynomial peak counts alone do not measure complexity: for
W01 Picard 2e-7 median terms 4824 -> 4832, peak 6879 -> 6756;
Series 2e-7 median 4179 -> 4206, peak 6207 -> 5618. Median term
counts across consecutive quarters of accepted step indices
(not equal intervals of physical time) for Picard BT
2212/3806/3542/2483, 2e-7 predicted 2819/6450/6191/3925.
For Series BT 2128/3370/3230/2314, 2e-7 predicted
2644/5504/5246/3286.

All nine unsuccessful trajectories fail at output index 3
and 1716 terms after degree-only fallback. Distinct T=20 failures:

| Solver | Target | Prediction | Attempted step | Start T | Final error/target |
|---|---|---|---:|---:|---:|
| Picard | 1e-7 | off | 164 | 3.688131240467358 | 1.0192628131 |
| Picard | 1e-7 | on | 162 | 3.620436409834287 | 1.0018117447 |
| Picard | 1.5e-7 | on | 200 | 4.822019653571293 | 1.0022056393 |
| Series | 1e-7 | off | 251 | 4.727023784036257 | 1.0020615999 |
| Series | 1e-7 | on | 246 | 4.608163176065982 | 1.0172180808 |

The first two also occur at T=4; the new Picard 1.5e-7
failure reproduces in all three repetitions (off completes).
At that failure the predicted and calibrated thresholds are
7.459220198989170e-14 and 3.717894013588910e-14; errors
1.5047269042e-7, 1.5040130331e-7, 1.5033084590e-7 and terms
1715,1716,1716. The fallback exceeds the budget by 0.22056%.
No false acceptance; the changed carried trajectory can change
the future attainable radius. Degree saturation does not prove
that the remaining error arises solely from the mandatory tail.

Close predictor calibration experiments, retain optional mode.
Do not declare universal dominance or enable it by default.
W01 2e-7 is a useful shared experimental reference, not a
general-purpose budget. Next investigate bounded temporal
rejection/retry from the unchanged accepted state, keeping both
controllers and testing whether smaller local steps actually
reduce the bound. Do not relax the budget or silently shorten an
exact request; do not assume monotonically improved error.
The final campaign does not test temporal retry. CI for ca2e378
verified successful on Ubuntu, macOS, Windows, Coverage and
Sanitizers. No code or dependency changes in this entry.


### Bounded endpoint temporal rejection, 2026-12-08

Opt-in --endpoint-step-retries N (0..16, default zero), requiring the
existing physical endpoint budget. Implement in IntegratorBase::_symbolic_step,
not the benchmark trajectory loop. Only suggested ordinary symbolic requests
may retry. Catch only EndpointCompositionBudgetExceeded during composition;
halve the actual failed local duration (round down to DP), require strict
reduction, positivity and DEFAULT_MINIMUM_STEP_SIZE. Rebuild local flow and
both carried maps from the same immutable previous state; no change to the
budget, degree, caller request or accepted predictor history. A prescribed
request still throws on failure. External conditioning/QR are not extended.
The benchmark publishes predictor history only after public step success;
rejected reports are archived separately, so a recovered step uses just its
final report. Count all evaluations and temporal retries/recoveries. Logs
include temporal-attempt and local-h, explicit rejected duration/next cap;
rejected candidate pointwise reach samples are discarded (aggregate profile
costs remain). Analytic quadratic-flow test exercises actual mandatory degree
tail, successful halving, disabled/exact request rejection, exhaustion,
physical enclosure and history publication. CI pending. No gitlink changes.
Do not assume halving necessarily reduces the attainable error or resolves
the entire LALO20 trajectory. First target the five known failing scenarios.


### Targeted temporal retry campaign, 2026-12-08

Read all seven logs and revision/status records from
temporal_retry_results.tar.gz, Integration 53a093e. W01, T=20,
local error-budget 1e-9, carried graded-threshold degree six 1e-9,
generator cap 32, early cutoff on, history growth interval four,
temporal retry limit four, numerical time cap 180 s. All seven
complete with certified safety (strict reach limit x4 < 5).
Exact decimal last start plus accepted duration equals 20 in all
seven logs. All process exits zero. Total numerical time 572.3263 s,
4967 accepted steps. Table uses rounded combined_s in progress
summary; one timing per configuration.

| Solver | Target | Prediction | Seconds | Accepted steps | Recovered steps | Max terms | Endpoint remainder | Final x4 width | Reach upper |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Picard | 1e-7 | off | 98.3127 | 696 | 45 | 8607 | 5.13163360095e-4 | .031349637870 | 4.5682710307 |
| Picard | 1e-7 | on | 83.6303 | 705 | 47 | 8067 | 5.21005525376e-4 | .031365071661 | 4.5682544692 |
| Picard | 1.5e-7 | on | 68.2842 | 610 | 6 | 7420 | 5.88922920983e-4 | .031497814516 | 4.5686679730 |
| Series | 1e-7 | off | 100.575 | 784 | 13 | 7474 | 6.45595082807e-4 | .031613670209 | 4.5682486778 |
| Series | 1e-7 | on | 87.9359 | 792 | 17 | 7343 | 6.26399133147e-4 | .031574786210 | 4.5682247260 |
| Picard | 2e-7 | on | 60.6423 | 603 | 0 | 6756 | 7.37657758552e-4 | .031787668496 | 4.5701205082 |
| Series | 2e-7 | on | 72.9459 | 777 | 0 | 5618 | 1.04326575661e-3 | .032388611106 | 4.5693874765 |

46,463 scalar attempt records match summary output and retry
counts. All 128 terminal scalar failures are on output index 3,
all trigger one temporal retry and all recover with exactly
half the actual failed local duration. No second halving,
exhausted retry limit or terminal trajectory failure. Across
predicted starts 20,781/21,003 (98.94%) pass immediately.
Each ratio below is accepted bound at the smaller step divided
by the last (degree-only) failed bound at the larger step.
These compare actual adaptive evaluations, not matched thresholds.

| Solver | Target | Prediction | Rejection T range | Median bound ratio | Min--max ratio |
|---|---|---|---|---:|---|
| Picard | 1e-7 | off | 3.688131--10.152641 | .503007 | .499696--.985876 |
| Picard | 1e-7 | on | 3.620436--10.223458 | .573602 | .502377--.695158 |
| Picard | 1.5e-7 | on | 4.822020--5.245112 | .533400 | .501446--.650521 |
| Series | 1e-7 | off | 4.727024--5.440187 | .957980 | .934341--.992071 |
| Series | 1e-7 | on | 4.608163--5.559048 | .655922 | .500439--.692721 |

Overall median ratio .583025, range .499696--.992071. All observed
ratios < 1 but this is not a monotonicity theorem. Rejections are
recurrent in the critical physical time windows, not a single
exception, and no longer occur later in these runs. The 1e-7
Picard cases recover 6.47%/6.67% of accepted steps; Series
1.66%/2.15%. The 1.5e-7 Picard predictor case recovers .98%.
Prediction at 1e-7 reduces time 14.93% Picard, 12.57% Series;
extra scalar evaluations 5266 -> 169 and 5549 -> 61 (these
include rejected candidates). Final x4 width changes +.0492%
and -.1230% relative to off; different trajectories, not a
fixed-map comparison. Do not equate retries with scalar evaluations.

Directly compared the two 2e-7 negative controls against
T20_i3_{solver}_2e-7_on_r1.log in final_threshold_results.tar.gz.
All 4269 and 5464 individual scalar attempts respectively are
identical after removing the new temporal-attempt and local-h
fields. Every endpoint term/remainder record and reach safety
record is identical. Thus the optional retry code preserves the
observed numerical path when inactive. Timing is not identical.

The tighter budget is now usable on W01. Static BT10 and BB
remain competitive, and the 1e-7 budget is not universally optimal.
Picard predicted 1.5e-7 is a particularly useful intermediate
reference, with six recoveries and lower runtime than static
BT10 (prior median 78.205 s), but slightly wider final enclosure.
The retry experiment is sufficiently validated for the observed
failure modes. Keep finite retry cap and exact-request semantics;
do not infer universal recovery. Next consolidate sweeping policy
in Algebra and work toward coordinated local/reach/endpoint
error allocation, rather than tuning the predictor or repeating
large LALO20 matrices. CI for 53a093e verified Ubuntu, macOS,
Windows, Sanitizers, Coverage successful. No code or gitlink
changes in this journal entry.


### Roadmap from experimental sweeping to Evolution, 2026-12-08

Maintain this checklist as the cross-repository roadmap. Update status
and record the corresponding revisions and evidence after each stage.
The individual Algebra and Function journals retain implementation
details. Preserve the existing numerical reference configurations
until end-to-end equivalence and coordinated error allocation have
been established; do not remove legacy paths prematurely.

#### Phase A — Unified policy and coordinated accuracy

- [x] 1. Algebra: introduce stateless GradedPolicySweeper with mandatory
  degree cap and independent DegreeOnly, Threshold and ErrorBudget
  modes. Preserve validated charging, tie order, and early-tail
  semantics. Algebra ea220a6: all six CI workflows successful.
- [x] 2. Geometry: propagate only the necessary Algebra gitlink
  (Geometry 5b71349).
- [x] 3. Function: propagate the necessary Geometry gitlink (f02353e).
- [x] 4. Function: support the unified policy in Taylor arithmetic,
  early degree cutoff, shared early-tail budget and certified symbolic
  composition, including predicted, calibrated and degree-only trials.
  Preserve the distinct legacy analytic-series semantics.
- [x] 5. Function: verify the DP/MP and product-oracle regressions and
  formatting. Function 5dd1914: all six CI workflows successful
  (Format, macOS, Ubuntu, Windows, Coverage, Sanitizers).
- [x] 6. Integration: pin the verified Function revision and migrate
  local and carried sweeper construction and threshold-history queries
  to the unified policy. Keep the legacy experimental reference
  selectable for comparison. No unrelated gitlink updates.
- [x] 7. End-to-end numerical and performance equivalence on representative
  LALO20 configurations. The initial paired campaign established
  numerical equivalence, including recovered failures and inactive
  controls; the subsequent diagnostic-fix campaign (2026-12-09)
  confirmed that the Threshold performance regression is resolved.
  Algebra be1401c, Geometry 43f397f, Function 075e4e7. All sixteen
  follow-up trajectories reach T=20 and certify safety; ordered
  numerical telemetry agrees within each legacy/unified pair, and
  observed time differences range from -1.16% to +0.91%.
  See the journal entries below for scope and limitations.
- [ ] 8. Validate the existing coordinated accuracy allocation and
  experimental bounded controller for local flow, reach and endpoint.
  Exercise independently optional reach/endpoint targets, retry,
  transactional prediction, exact-duration failure and inactive controls
  against the established numerical and performance references. Do not
  extend the numerical controller or actively coordinate local solver
  tolerances in this activity; defer production coordination to 11.
  Distinguish mandatory degree
  truncation, optional sweeping, Horner evaluation, independent outer
  error and transported symbolic remainder; do not add diagnostic
  quantities as if they were disjoint error terms. Keep all accepted
  maps certified in physical coordinates. Do not equate a per-sweep
  budget or per-output Horner target with a global trajectory error
  guarantee. Preserve exact-duration semantics and explicit failure.
  Validate the design against the established reference before
  changing defaults.

#### Phase B — Production consolidation (after activity 8)

- [x] 9. Algebra (formatted 20787ff, all six CI workflows successful;
  propagated through Geometry e51de03, also six workflows successful):
  consolidate common sweeping implementation and
  configuration; decide which old concrete types remain compatibility
  wrappers and which can be retired. Affine is degree-one truncation;
  assess threshold-only, relative and degree-dependent thresholds
  separately. Preserve the optimized trivial and distinct null
  semantics. Audit public consumers before removing types.
- [x] 10. Function (formatted 3cd2b03, all six CI workflows successful;
  Integration pin verified): replace
  concrete sweeper RTTI queries with explicit
  numerical capabilities where appropriate (hard degree, optional
  policy, early-tail charging and construction of conservative
  trials). Keep legacy analytic-series behavior unless separately
  reviewed. Keep Function stateless and independent of trajectories.
- [ ] 11. Integration: implement the coordinated production numerical
  controller, promoting the experimental endpoint/reach/local allocation
  to explicit configuration and per-continuation state. Coordinate local
  solver accuracy, carried composition, step selection and retries under
  their distinct certified contracts. Remove thread-local numerical policy and experiment-specific
  exceptions/dispatch when replaced. Retain finite retry limits,
  independent re-certification and transactional publication of
  accepted history; separate policy from diagnostics. Define cloning,
  reset, subdivision, reconditioning and context-change semantics.
  Validate the existing autonomous allocation/controller (activity 8),
  then consolidate Algebra and Function (9--10) before implementing
  and extending the production controller. The following subactivities are
  Integration prerequisites to final API stabilization and Evolution adoption:
  - [ ] 11a. Ordinary timed equations and fixed parameters: preserve
    time-coordinate placement, parameter correlations and independent
    reach/endpoint certificates. Validate multi-slab and exact-duration
    semantics and prediction reset rules.
  - [ ] 11b. Coordinated adaptive reconditioning and affine/QR
    preconditioning: Integration owns the numerical reconditioner policy,
    including `maximum_spacial_error`, and decides when and how to
    recondition in coordination with QR. Keep this spatial criterion
    distinct from new-step local/reach/endpoint accuracy budgets and
    from clock or dwell-time errors. Preserve the independence of the
    reconditioner strategy, integrator and remainder policy, including
    disabled reconditioning. Define a reusable operation/contract for
    applying the same parameter-domain change to all enclosure maps;
    Evolution executes that operation on the complete enclosure, not
    an independent numerical reconditioning heuristic. Preserve protected
    parameter axes and correlations. Certify new numerical errors in
    physical output coordinates, including transformation arithmetic.
    For a local scalar error vector e, an outward bound |A|e is a
    starting point, not a complete physical certificate. Account for
    output mapping errors and distinguish transported history. Reset or
    safely transform prediction history after changes of frame or
    parameterization. Validate adaptive reconditioning and QR together
    in Integration, independently of Evolution.
  - [ ] 11c. Correlated initial state, time and parameters: preserve
    their common parameterization in ordinary and supported affine
    paths. Distinguish fresh composition arithmetic from inherited
    uncertainty; avoid double charging, preserve elapsed/absolute
    time semantics and reject unsupported configurations explicitly.
  - [ ] 11d. Supported differential inclusions: distinguish intrinsic
    set-valued uncertainty from controllable numerical error. First
    establish meaningful certified numerical budgets for each supported
    inclusion backend; preserve prescribed-duration semantics and do
    not silently impose equation-specific retries or accuracy contracts.
  Validate each extension with analytic/regression tests and representative
  performance comparisons before activity 12. Unsupported configurations
  must fail explicitly; no global trajectory error guarantee is implied.
- [ ] 12. Public configuration and bindings: expose coherent accuracy
  tolerances, structural limits and adaptive strategy, with optional
  advanced controls. Expose the Integration reconditioner configuration
  including `maximum_spacial_error`. Define units, scope and failure contracts.
  Audit C++ and Python API parity, compatibility and defaults;
  do not promise an unimplemented global error bound.
- [ ] 13. Benchmarks, diagnostics and tests: separate production
  benchmarks, scientific ablations and correctness regressions.
  Retire obsolete experimental selectors/scopes after equivalent
  replacements; preserve reproducibility of reported campaigns and
  useful opt-in telemetry. Keep semantic tests, including failures.
- [ ] 13a. Comparative integrator assessment and selective retirement:
  before final Integration consolidation, benchmark every available
  integrator on a diverse representative suite of systems, covering
  different dimensions, nonlinearities, stiffness/time scales,
  coupling, autonomous/timed/parametric equations and supported
  differential inclusions as applicable. Include specialized methods
  on their intended problem classes; record unsupported combinations
  explicitly rather than treating them as numerical failures. Compare
  validated methods at matched certified accuracy and problem scope,
  with consistent initial sets, horizons, resource limits and carried
  policies where supported; also assess reasonable method-specific
  settings. Measure repeated unprofiled runtimes, completion and
  certification rates, accepted step counts, enclosure tightness,
  accumulated remainder and resource/representation cost. Distinguish
  intrinsic inclusion uncertainty from numerical error; do not infer
  equal global accuracy from equal local tolerances. Build accuracy/cost
  trade-off curves and identify candidates dominated by alternatives
  across their supported use cases, not merely slower on one benchmark
  or at one tolerance. Preserve methods with unique capabilities,
  robustness or meaningful performance advantages. Document reproducible
  evidence, limitations and the retain/retire decision for every integrator.
  Review public C++/Python APIs, downstream consumers, specialized
  capabilities and migration paths before removing demonstrably redundant
  implementations, with explicit approval of the retirement list and
  regression verification. Complete the assessment and any approved
  removals before activity 14 and final Evolution API adoption.
- [ ] 14. Repository consolidation: review API documentation,
  Doxygen, tutorials, design journals, bindings, targeted/full tests
  and multiplatform CI; user runs apply-format. Propagate necessary
  verified gitlinks and decide explicitly when to merge directional-slabs
  into main in dependency order. Do not merge or update unrelated
  dependencies merely because this checklist exists.

#### Phase C — Evolution migration and removal of duplicated numerical decisions (after stable production contract)

- [ ] 15. Audit and migrate the continuous validated equation path in
  Evolution. Its current main 71e75d6 pins Integration b1d4f08 and
  already uses the common ValidatedIntegrationRequest/Step contract,
  AdaptiveStepProposal and the enclosure bridge (see Evolution
  doc/common_integration_interface_design.md and
  src/continuous_integration.cpp). It also has an existing carried
  preconditioning path. Align dependencies deliberately after Phase B.
  First support ordinary continuous UPPER equations with symbolic
  carried state and explicit controller history, then assess further
  supported configurations. Audit the existing bridge's local-map
  composition versus already-carried maps: do not compose a certified
  carried endpoint again, lose symbolic generators through premature
  materialization, or reuse a certificate after a change of chart.
- [ ] 16. Integrate with Evolution work-item lifecycle: one controller
  state per continuation, no global mutable numerical history.
  Preserve fixed model parameters, correlated clocks, constraints and
  auxiliary maps. Define safe resets after subdivision, reconditioning,
  discrete reset, recombination and chart or policy changes. Advance
  time by the accepted duration and publish every certified reach slab
  and the independent endpoint only after success. Preserve
  horizon clipping and coordinate metadata. Evolution must not
  independently implement Integration's numerical retry or reconditioning
  decisions. Apply Integration's reconditioning operation coherently to
  state, time, dwell time, constraints, fixed parameters and other carried
  maps; remove duplicate `maximum_spacial_error` ownership and checks in
  the evolvers. Retain the enclosure lifecycle and event semantics.
- [ ] 17. Adopt the supported timed/conditioned and QR equation
  paths, including coordinated adaptive reconditioning, whose numerical
  contracts have already been implemented and validated in activities
  11a--11c, and assess hybrid equation paths. Hybrid event analysis currently requires one structured
  reach patch; multiple-slab guard/event analysis is separate work.
  Handle guards, shortened physical continuation, branching and
  resets without invalidating the numerical contract. Inclusion,
  LOWER and approximate/discrete-time semantics must not be silently
  changed or assumed covered by ordinary UPPER equation results.
- [ ] 18. Evolution verification: analytic orbit tests, independent
  endpoint/reach and time/parameter correlation checks, controller
  isolation, failed-step transactionality, subdivision/reconditioning
  and hybrid event regressions for supported cases. C++ and Python
  configuration/tutorial parity and representative performance/safety
  comparisons. Adopt production defaults only after evidence supports
  them. Evolution work takes place on main; no Evolution source or
  dependency changes in this roadmap entry.

The split of responsibility is deliberate: Algebra selects and charges
removed terms; Function evaluates and certifies compositions; Integration
decides how to continue numerically (accuracy allocation, step selection,
acceptance, retries and coordinated reconditioning/QR); Evolution decides
where to continue (reachable-set/orbit lifecycle, branching, events and
horizon) and executes the enclosure-wide reconditioning operation.
The local-to-carried bridge and lifecycle are genuine integration work,
not merely a dependency bump. Completion of activities 1--14 does not
by itself certify a full Evolution orbit or a hybrid trajectory.


### Activity 6: Integration unified policy migration, 2026-12-08

Integration 3a93923 pins Function 5dd1914 with all six CI workflows
successful. Add LALO20 --sweeper-implementation legacy|unified,
legacy by default until the equivalence campaign. Select only the
implementation of explicit graded carried and independent local policies
(degree-only, threshold, error-budget); retain the same degree, threshold,
budget and numerical settings. Historical unified-* carried selectors
still mean use the same policy for local and carried, independently of
this new selector. The threshold-only Picard selector and implicit
native local policies are unchanged (no mandatory degree cap inferred).
The benchmark header identifies the chosen implementation. Publish
accepted predictor history through the actual carried policy, recognizing
both legacy and unified Threshold mode; unsupported policies clear
history. No change to prediction, calibration or temporal retry. Run the
existing endpoint composition and analytic temporal retry scenarios for
both implementations, including history extraction from the actual
accepted result. Activity 6 source changes implemented; CI pending.
Activity 7 will compare identical settings under both implementations
and the archived reference; keep legacy as default and retain all
previous selectors until that comparison is complete. No additional
gitlink or production API changes.


### Activity 7: paired LALO20 equivalence campaign, 2026-12-08

Analyzed the actual unified_equivalence_results.tar.gz archive:
Integration 82aaea4 (formatted), Function 462d2fc. All CI workflows
for 82aaea4, including Format, successful. The two MSVC global
degree-shadowing corrections are Function 462d2fc and Integration
6595b36; Integration a2fe380 pins the former. Activity 6 complete.

All 20 commands exit zero, all 20 trajectories reach the configured
horizon and prove reach safety. W01, independent local ErrorBudget
1e-9, degree six, generator cap 32, early cutoff on, history growth
interval four. B/D uses T=1; other cases T=20. Adaptive cases use
carried Threshold 1e-9, prediction on, temporal retry limit four.

| Solver | Case | Steps | Max endpoint terms | Legacy s | Unified s | Change |
|---|---|---:|---:|---:|---:|---:|
| Picard | BD | 41 | 12012 | 23.9561 | 24.1543 | +0.83% |
| Picard | BT | 604 | 3874 | 43.7476 | 70.6391 | +61.47% |
| Picard | BB | 572 | 9124 | 104.507 | 104.490 | -0.02% |
| Picard | adaptive 2e-7 | 603 | 6756 | 63.7784 | 98.1530 | +53.90% |
| Picard | adaptive 1e-7 | 705 | 8067 | 83.2920 | 130.823 | +57.07% |
| Series | BD | 58 | 12012 | 29.3146 | 29.3896 | +0.26% |
| Series | BT | 770 | 3425 | 55.1683 | 83.5261 | +51.40% |
| Series | BB | 740 | 8674 | 120.444 | 120.809 | +0.30% |
| Series | adaptive 2e-7 | 777 | 5618 | 71.6121 | 107.981 | +50.79% |
| Series | adaptive 1e-7 | 792 | 7343 | 88.4547 | 134.247 | +51.77% |

All ten pairs have identical ordered numerical telemetry: 5662
accepted step/proposal records, 164198 symbolic composition detail
records, 20698 scalar budget attempts, 64 rejected-step records, 60
sweeping-profile records and final quality tables per implementation.
Endpoint term/remainder records identical after removing the sweeper
class label. Profile call counts identical, timing excluded. Confirmed
actual local and carried sweeper class labels. Adaptive 1e-7 recovers
47 Picard and 17 Series steps, adaptive 2e-7 has zero rejections.
These are equality of recorded values, not a proof of internal
coefficient-by-coefficient identity or global trajectory accuracy.

Also compared the eight full-horizon legacy runs to the actual archived
references: BT/BB T20_i3_{solver}_{mode}_static_r1.log in
final_threshold_results.tar.gz, adaptive {solver}_{target}_on.log in
temporal_retry_results.tar.gz. Exact agreement of proposal, symbolic
composition detail, endpoint, budget attempt/rejection/summary (when
present), safety and sweeping-profile records in all eight comparisons.
BD has no matching archived reference in this comparison.

Numerical total 684.2748 s legacy vs 904.2121 s unified (+32.14%),
1588.4869 s combined. All six Threshold-carried pairs are 50.79--61.47%
slower; BD and BB within 1%. The composition profile accounts for
nearly all excess: e.g. Picard BT 38.948 -> 65.802 s, Series BT
40.836 -> 69.180 s, while local-attempt and assembly essentially
unchanged. Single measured sample per case, profiling enabled;
do not infer the same overhead with diagnostics off.

Source audit: Algebra sweeper.tpl.hpp discard_reason performs RTTI
for every discarded term under active diagnostics. Legacy
GradedThreshold matches the first cast, unified policy the last after
five failed casts. Picard adaptive 1e-7 alone reports 262397913
reach and 57265468 endpoint magnitude removals. Strong candidate
for the diagnostic-path regression, not yet experimentally isolated.
Fix by resolving discard classification once per sweep rather than
per discarded term; preserve charge, reason precedence, discard order
and disabled-collector behavior. Recheck DP/MP diagnostics and
targeted LALO20 pairs, including profiling off as a control, after
verified dependency propagation. Keep legacy default. Numerical
equivalence passed but activity 7 remains open for performance;
defer coordinated allocation (activity 8). No production algorithm
or configuration change in this journal entry.


### Activity 8c: componentwise scalar accuracy allocation, 2026-12-08

Integration a7cc118 pins Function 075e4e7, providing independent native
physical-output Horner targets. Add a pure internal per-patch allocation
and composition helper in src/coordinated_accuracy_allocation.hpp. For
each output, the caller provides a finite nonnegative total scalar target
B. Read the actual independent local outer error L from the certified
Taylor patch, reject L>B before any Horner work, and compute the residual
H=down(B-L). Zero residual is allowed. Call the existing calibrated
componentwise primitive with H; distinguish local budget failure from
Horner failure (including degree-only fallback failure). Independently
check up(L+accepted Horner error)<=B. Keep both the allocation and the
composition report; the independent outer radius is transferred by
Function exactly once. Transported history, generator reduction and
physical frame transformations are not covered by this certificate.
Reach and endpoint are independent branches, not two sequential charges;
allocate separately for every reach slab and the independent endpoint.
Tests cover unequal allocations, exact zero residual, downward rounding,
local rejection before composition, invalid vectors, mandatory degree
tail failure, and retention of preexisting symbolic uncertainty for
both legacy and unified carried sweepers. No changes to the default
step path, prediction, retry, benchmark CLI or public API in this commit.
Next wire the helper into an opt-in coordinated step with independent
reach/endpoint records, then implement transactional bounded retry.
CI pending; no further gitlink changes.


### Activity 8d: explicit independent reach and endpoint composition, 2026-12-08

Keep the coordinated candidate composition explicit and internal. Reuse
compose_symbolic_maps in symbolic_flow_step.cpp for certified domain
checks, argument lifting, all reach slabs and the separate endpoint.
CoordinatedAccuracyTargets carries two physical per-component total
scalar budget vectors; validate both before starting numerical work.
Each reach slab allocates against its own local outer radius, with the
same reach target vector and immutable previous state. Endpoint uses its
own vector and actual independent local endpoint radius. No sum of the
reach and endpoint allowances is taken. Retain ordered candidate-local
reports including the attempted branch on failure, and reset reports at
candidate entry. A failed reach never attempts the endpoint; failure of
either branch returns no SymbolicTaylorFlowStep. No new thread-local
state or public controller settings. Reject concurrent use of the older
endpoint-only experiment rather than silently selecting a contract.
Neither affine output transformations nor external conditioning is
implemented by this explicit entry point. Tests exercise two exact
slabs of the same analytic translation, unequal local radii, zero
residual, independent endpoint budget, preserved history, reach and
endpoint rejection and report reset, and both carried sweeper types.
The ordinary public symbolic step is unchanged; 8e will integrate the
bounded step retry and accepted history before exposing benchmark options.
User defers apply-format until Integration is ready to hand off to Evolution.
No gitlink changes. Numerical CI pending.


### Activity 8d follow-up: independently optional branch constraints, 2026-12-08

The reach tube already encloses the final-time flow, but this does not
certify the independent endpoint polynomial's scalar error. The endpoint
is propagated into subsequent steps; the reach is not. Therefore make
each total scalar target vector optional. An absent vector uses the
ordinary validated symbolic composition for that branch, with no
additional constraint and no allocation record. An engaged empty vector
is invalid for nonempty output dimension; a zero-valued vector is a real
constraint, not a disabled option. Both vectors are validated before
composition when present. Keep the conflict check against the older
endpoint-only experiment. Tests cover all four combinations, compare
uncontrolled reach sections and endpoints against the ordinary path,
and retain both-control rejection and multi-slab tests for both sweeper
types. No new retry, prediction, production setting, or gitlink change.
Format remains deferred by user request. Numerical CI pending.


### Activity 8e.1: explicit bounded coordinated temporal retry, 2026-12-08

Add a trajectory-owned internal CoordinatedAccuracyController with no
new thread-local scope or mutable solver settings. Its explicit step
entry validates both enabled target vectors and restricts use to
ordinary autonomous physical symbolic equations with no directional
or affine conditioning. Reuse IntegratorBase::_symbolic_step and the
same native local solve, assembly and immutable previous state. The
ordinary public path and older endpoint-only experiment remain intact.
Only a typed CompositionAccuracyExceeded permits a coordinated retry:
halve the actual failed local duration downward, require strict decrease
and the existing minimum duration, and respect the configured limit
(0..16). A prescribed-duration request is never shortened. Reject
ordinary solver/domain failures normally. Archive rejected records
with duration, next cap, failure cause and output; reset per-request
records at entry; clear rejected pointwise profiling samples but keep
aggregate costs. Neither branch is silently relaxed. Tests extend the
exact quadratic local backend to reach-only, endpoint-only and both
constraints, fixed-duration rejection, exhausted retry and inactive
control, using both sweeper implementations. Threshold prediction is
not yet added; it will be a separate transactional update. No gitlink
or default change. Format deferred, numerical CI pending.


### Activity 8e.2: transactional branch threshold prediction, 2026-12-08

Opt-in prediction on the explicit CoordinatedAccuracyController uses
only accepted componentwise Horner certificates and their residual
allowances, not the total scalar target. Reuse the 0.7 goal and
[0.5,2] factor bounds of the earlier experiment, and half the last
positive threshold after degree-only fallback. Zero is the baseline
sentinel, never a request to discard the hard degree cap. For each
reach component take the smallest positive proposed threshold across
all accepted slabs (zero represents the carried cap); the endpoint
has an independent vector. Do not match slabs by index between steps.
Pass these read-only suggestions into each candidate, including retries.
Publish both next vectors only after _symbolic_step returns the complete
accepted result. No rejected candidate updates history; provide an
explicit reset for a changed continuation context. The caller owns one
controller per uninterrupted trajectory. Function still independently
certifies every trial and caps starting suggestions. Add tests for
residual-driven proposals, fallback, multi-slab minimum, actual branch
suggestion routing, and preserved history after a failed fixed-duration
request. Prediction is off by default; no new thread-local state or
gitlink update. Format deferred, numerical CI pending.


### Production extension ordering, 2026-12-08

Decision: finish and validate activity 8 for autonomous physical symbolic
equations, consolidate the sweeping and composition interfaces in 9--10,
then extend the explicit production controller within activity 11 in the
order timed/fixed-parameter equations, affine/QR, external conditioning,
and supported differential inclusions. Complete their numerical contracts
and tests before API/binding stabilization (12), cleanup (13--14), and
Evolution adoption (15--18). Integration owns numerical certification;
Evolution owns continuation lifecycle and event/branch semantics. Inclusion
support in Integration does not automatically authorize a change to
Evolution's inclusion or LOWER semantics. Defer Integration apply-format
until the handoff to Evolution, as agreed. This entry changes the roadmap
only, not the numerical implementation or defaults.


### Roadmap clarification and reconditioning ownership, 2026-12-09

Decision: activity 8 validates the existing allocation and experimental
controller, not further numerical coordination. Consolidate primitives in
9--10 and implement the coordinated production controller in 11. Activity
11b combines adaptive reconditioning and QR; no separate 11e is needed.
Evolution decides where to continue evolution; Integration decides how to
continue it numerically. `maximum_spacial_error` belongs to Integration's
reconditioner, not to Evolution or the new-step accuracy controller.
Evolution executes the reconditioning operation consistently on the whole
enclosure, including dwell time and constraints. Activities 15--18 remove
duplicate numerical decisions in Evolution. This clarifies the previous
roadmap entry without changing implementation or defaults.

At b59259c all five functional/coverage workflows passed; Format remains
intentionally deferred. Codecov reported 83.70% project and 78.59% patch
coverage, with 390 uncovered patch lines; address semantic gaps before
handoff. Activity 7 remains open for measured performance after the
already-propagated diagnostic fix; activity 8 remains open for validation.
No code or gitlink changes in this entry.

### Activity 7 closure: paired LALO20 diagnostic-fix verification, 2026-12-09

Analyzed the uploaded diagnostic_fix_results.tar.gz, containing sixteen
logs. Campaign prescribed at Integration 8d403e6, with the diagnostic
classification fix propagated through Algebra be1401c, Geometry 43f397f
and Function 075e4e7. The logs do not themselves embed a Git revision
or process exit code. W01 (instance 3), T=20, independent local
ErrorBudget 1e-9, carried Threshold 1e-9, degree six, generator cap 32,
early cutoff on, history growth interval four. BT is static; A1 uses
the existing endpoint-only Horner target 1e-7, prediction on and
temporal retry limit four. One trajectory per configuration; profiling
off and on, legacy and unified, both ordinary solvers.

| Solver | Mode | Profile | Legacy s | Unified s | Change |
|---|---|---:|---:|---:|---:|
| Picard | BT | off | 38.4976 | 38.0961 | -1.04% |
| Picard | A1 | off | 74.3171 | 73.6146 | -0.95% |
| Series | BT | off | 49.6011 | 50.0523 | +0.91% |
| Series | A1 | off | 79.4348 | 79.3765 | -0.07% |
| Picard | BT | on | 38.4657 | 38.4870 | +0.06% |
| Picard | A1 | on | 74.5639 | 74.7799 | +0.29% |
| Series | BT | on | 50.6859 | 50.0968 | -1.16% |
| Series | A1 | on | 80.7743 | 80.8456 | +0.09% |

Total numerical seconds: off 241.8506 legacy vs 241.1395 unified
(-0.29%); on 244.4898 vs 244.2093 (-0.11%). Combined 971.6892 s.
The earlier profiled Threshold overhead of 50.79--61.47% is absent
in these representative pairs. Composition stage costs now agree
closely (Picard BT 33.7529 vs 33.7484 s; Picard A1 69.1255 vs
69.2964 s; Series BT 36.2914 vs 35.9492 s; Series A1 65.8281 vs
65.8232 s). Single samples do not establish a statistically
significant speedup or a universal performance bound.

All sixteen logs end with status ok at T=20 and reach safety verified.
Compared 122633 ordered legacy trajectory/profile records with the
corresponding unified records across eight pairs, removing only
timings and sweeper labels/metadata; all agree, including detailed
composition and budget records where enabled. Final quality tables
also agree. Common numerical records agree between profiling on/off.

| Solver | Mode | Steps | Peak endpoint terms | Recovered steps | Final x4 width | Reach x4 upper |
|---|---|---:|---:|---:|---:|---:|
| Picard | BT | 604 | 3874 | 0 | .033287799499 | 4.5705492630 |
| Picard | A1 | 705 | 8067 | 47 | .031365071661 | 4.5682544692 |
| Series | BT | 770 | 3425 | 0 | .034224739415 | 4.5697518515 |
| Series | A1 | 792 | 7343 | 17 | .031574786210 | 4.5682247260 |

Step counts and peak terms match the previous journal reference.
Picard A1 has 169 extra scalar evaluations; Series A1 has 61.
No coefficient-by-coefficient identity or global trajectory error
guarantee is claimed. The previous archive was not re-read for this
follow-up; comparison to it is via the recorded journal evidence.

Close activity 7. Next validate the existing explicit coordinated
accuracy allocation/controller in activity 8. This campaign used the
older endpoint-only experiment, not the new coordinated controller.
Expose only the experimental benchmark routing and diagnostics needed
for validation, including inactive, reach-only, endpoint-only and
both-target cases. Do not change numerical coordination, defaults, or
retire the reference path here. No code or gitlink changes in this entry.

### Activity 9 implementation and validation handoff, 2026-12-09

The user reports that the activity 8 validation passage was already
performed in the previous conversation and explicitly requests moving
on. Do not repeat that campaign without new evidence of a need. Its
original numerical records are not accessible in this session; keep
the activity 8 checkbox open as an evidence/documentation gap rather
than inventing results. Operational work advances to activity 9.

Algebra directional-slabs 52be7af consolidates the shared ordinary
validated sweep and exposes optional hard_degree_cap,
absolute_sweep_threshold and ordinary_sweep_budget capabilities.
Retain legacy concrete types, constructors, default policies and
stream labels; current Function consumers still require them.
Preserve the relative, degree-dependent, trivial and null contracts.
Add DP/MP capability and affine/trivial/null semantic tests. Details
are in Algebra doc/sweeping_policy_design.md, stage 3.

Next operational step: verify Algebra functional CI, address any
regressions, user runs apply-format and verify formatting, then
propagate only the necessary Algebra/Geometry pins and proceed to
activity 10 Function consumer migration. Do not change the production
controller or Evolution. No Integration source or dependency changes
in this journal entry.

### Dependency-ordered architecture plan, 2026-12-09

The user requires clean architectural boundaries, not avoidance of
repository revisits at the cost of duplicated or misplaced operations.
The earlier activity 9 closure was premature: inspect downstream
consumers and planned numerical capabilities before declaring a layer
complete, then validate, format and propagate once its scoped contract
is complete. If an actual upstream defect or missing abstraction is
found, fix it at its proper layer. No convenience-driven workaround.

Audited branch heads: Algebra 4f60604 and Geometry 95081d8 (both six
workflows green), Function f22115e, Integration 37dd82c, Evolution main
71e75d6. Integration still pins Function 075e4e7. No source changes
in Geometry or Evolution are made in this entry.

**Algebra (9, revised):** the previously verified read-only capability
queries do not express immutable retuning or certified early-tail
consumption. Commit bcfd8b1 implements same-family absolute threshold
and budget retuning, graded threshold support and degree-only trial,
budgeted early-tail operation, and separate legacy analytic-series
hints. These are needed for Function's multiplication, series and
Horner evaluation, and Integration's adaptive proposals. The original
policy remains immutable; unsupported operations fail. Keep the
legacy/unified reference types until numerical comparison and public
consumer review justify retirement. Functional CI and user formatting
are required before the new pin is propagated.

**Geometry:** reuse AffineRemainder's certified linear_image, support,
Minkowski sum, and reduction. The audited QR/conditioning needs do not
currently identify a missing geometric primitive. Propagate Algebra
only after validation, without unrelated changes.

**Function (10 plus numerical prerequisites of 11):** first migrate
hard-degree, early-tail, tolerance and analytic-series queries and
Horner trial construction to the Algebra contract. Preserve existing
analytic-series defaults and original family in conservative trials.
Existing DP/MP and product-oracle tests remain mandatory. Then establish
stateless composition evidence for ordinary, timed and externally
conditioned argument maps, and mapped-output composition. Distinguish
outer/local scalar charge, Horner charge, new output transformation
arithmetic, and transported remainder. For affine maps certify physical
output budgets including the arithmetic of the output map; |A|e alone
is not sufficient. Reuse certified Geometry transport, avoiding early
compression before the physical output map. Evaluate proposals from
immutable inputs; no trajectory policy or accepted history in Function.

Also provide reusable validated parameter-map operations required by
reconditioning: inspect existing discard_variables, embed_error,
restriction, embedding, symbolic exposure and term discard before
adding APIs. Preserve sorted retained axes, common domain extension,
protected parameter coordinates, error charging and cross-component
correlation where representable. Integration chooses which axes and
error directions to expose or discard; Function performs the certified
map transformation. Evolution applies that same plan to all enclosure
maps. Test exact examples, bounds, protected axes, independent versus
shared error axes, and DP/MP where supported. Do not copy the existing
Evolution Kuhn selection heuristic into Function. Finish these Function
prerequisites and validation before advancing to Integration.

**Integration (11--14):** own explicit per-continuation accuracy
configuration/history, bounded retries, solver-local proposals,
reach and endpoint allowances, and separate independent reconditioner
configuration/plan including maximum_spacial_error. Integrate with
existing AdaptiveStepProposal without duplicate history. Existing
request/step interfaces already represent timed, parameterized,
externally conditioned, affine and inclusion charts; extend their
certification rather than introducing parallel system-specific APIs.
Define accepted versus rejected evidence, physical-coordinate budgets,
exact duration, failure and reset semantics before public bindings.
Coordinate QR and reconditioning without treating historical error as
new-step error. Preserve independent endpoint and all reach slabs.
For inclusions distinguish intrinsic uncertainty from controllable
numerical error. Complete C++/Python APIs, diagnostics, benchmark
reproducibility and full validation before Evolution adoption.

**Evolution (15--18):** retain ownership of work items, events,
subdivision, horizon and constraints; use Integration's numerical
controller and reconditioning plan. Execute a common parameter-domain
change on state, absolute time, dwell, constraints, fixed parameter
maps and applicable auxiliary maps; preserve reduced domains and
variable-kind metadata. Avoid duplicate numerical decisions, double
composition of carried maps, loss of symbolic remainder and stale
history. Ordinary continuous UPPER first; timed/conditioned/QR next;
hybrid event and inclusion support require their own verified contracts.
The spatial threshold is Integration-owned and is not a time threshold.

Immediate next gate: verify Algebra bcfd8b1 and formatting, then
propagate through Geometry and complete Function as a whole. Activity 8
validation evidence remains a documentation gap, not an instruction to
repeat the prior campaign. This entry changes the work plan only.

### Activity 9 closure and Function handoff review, 2026-12-09

Algebra 20787ff and Geometry e51de03 each passed Format, Ubuntu,
macOS, Windows, Coverage and Sanitizers. Function 4de6d29 pins that
Geometry revision. Close activity 9 with legacy/reference sweeper
families retained deliberately; no retirement is required for the
production controller. Function migrated the Taylor consumers in
7cf6df8 (shadowing correction efd0665), introduced physical affine
composition evidence in 2c2b7ef (all six workflows passed), common
parameter changes in e39837e, and separated fresh conditioning error
from inherited transport in 151aecd. The sanitizer defect in the
ordinary conditioned path was fixed by ab1f92a, using a distinct null
pointer guard. On ab1f92a, Ubuntu, macOS, Windows, Coverage and
Sanitizers all completed successfully; Format is intentionally deferred
until the user applies formatting. No source or dependency changes in
this journal entry. Integration still pins the earlier Function.

Handoff review: the existing ordinary componentwise allocation can use
compose_with_budget without changing its established acceptance rule.
The generic argument domain supports time and parameter coordinates;
Integration remains responsible for ordering, lifting and segment
construction. compose_conditioned_with_budget and
compose_affine_with_budget report fresh physical totals independently
of inherited transport. The caller must separate fresh input error from
history before invoking either operation; the certificate is not a
global trajectory bound. The physical report does not select local
targets or accept a physical budget. Integration must do that, including
output arithmetic, with explicit failure and bounded retries.

TaylorParameterChange and reparameterize supply domain projection and
scalar, vector and symbolic map transformations. Retained axes and
protected coordinates are common; discarded dependencies are relaxed
conservatively. Shared monomial directions within a symbolic vector are
retained where representable. Independent exposed errors need distinct
axis assignments, including across associated maps; this responsibility
belongs to the Integration plan, applied enclosure-wide by Evolution.
There is no claim of preserving arbitrary correlations between separate
remainder objects. Existing symbolic exposure and transport are reused.
The new low-level C++ primitives suffice for the currently scoped
handoff; public configuration and binding parity are reviewed at 12.

The next implementation is activity 11 in Integration, after user
formatting and verification of Function. Use the existing explicit
CoordinatedAccuracyController and AdaptiveStepProposal as starting
points; establish one continuation-owned history with independent
candidate evidence and accepted-state transactionality. Provide
backend-local accuracy/retuning capability in Integration: current
solver accessors differ (including TaylorPicard, GradedTaylorPicard
and the TaylorSeries families), so the production controller must not
assume a common concrete setter or silently claim unsupported accuracy
control. Algebra supplies immutable policy retuning. Function supplies
certified evaluation; no numerical controller is moved into Function.
This review does not pre-empt the backend-specific inclusion audit in
11d. Activity 8 remains an evidence gap, not a repeated campaign.

### Function formatted handoff and activity 11 implementation order, 2026-12-09

The user applied Function formatting in 3cd2b03. The commit diff
against ab1f92a changes only whitespace in taylor_parameter_change.hpp,
taylor_remainder_policy.hpp and test_taylor_remainder_policy.cpp.
Format passed on 3cd2b03; the five functional workflows passed on
ab1f92a and are being rerun on the formatted commit. Pin Function
3cd2b03 now, since the inspected change is formatting-only. Leave the
activity 10 checkbox open until the exact formatted revision has
passed all workflows. No other dependency or source changes here.

Implement activity 11 in dependency order within Integration:

1. Establish an explicit numerical configuration and continuation-owned
   state on the existing CoordinatedAccuracyController and
   AdaptiveStepProposal foundations. Keep the existing ordinary
   componentwise allocation as the numerical reference. Separate
   immutable configuration, candidate records and accepted history;
   failed assembly must not publish history. Retain the native step
   entry point when the controller is disabled. Start with ordinary
   autonomous symbolic equations; reject unsupported combinations
   explicitly. Design the record and reset contract for subsequent
   time/parameter, affine, conditioning and inclusion extensions.
2. Define backend-local accuracy capability and immutable trial
   configuration at Integration's solver boundary. Review actual
   step_maximum_error semantics in TaylorPicard, GradedTaylorPicard,
   TaylorSeries, TaylorSeriesBounder and GradedTaylorSeries before
   implementing overrides. A solver setting is a proposal, not proof
   of local reach/endpoint radii. Keep the original solver, factory and
   sweeper immutable; synchronize the trial sweeper and patch factory.
   Unsupported retuning must fail explicitly. Use Algebra's capability
   queries and retuning operations, not concrete sweeper RTTI.
3. Coordinate local solve and carried composition within a single finite
   candidate loop. Certify the actual local outer errors, allocate
   residual Horner allowances downward, and independently check the
   combined certificate upward for every reach slab and endpoint.
   Permit bounded accuracy retuning before shortening a maximum-duration
   request; prescribed-duration requests are never silently shortened.
   Preserve native solver and domain failures unless their contract
   explicitly permits a numerical retry. Keep rejection evidence and
   only accept a step after full assembly. Do not retry merely to reduce
   inherited uncertainty. Replace experimental numerical thread-local
   scopes once the equivalent explicit configuration exists.
4. Extend the same contract through 11a--11d; keep reconditioner
   selection and spatial trigger separate from fresh error budgets,
   use Function's physical composition evidence and parameter change
   primitives, and account for inclusion uncertainty per backend.
   Do not expose a parallel controller for each chart type. Then
   stabilize public APIs, bindings and defaults in 12--14 after
   numerical validation. Evolution migration remains downstream.

This is a handoff and implementation sequence, not a claim that the
production controller is implemented. No new experiments are required
for the already reported activity 8 validation.

The living [coordinated accuracy controller design](coordinated_accuracy_controller_design.md)
consolidates the current architecture, certificate contracts and Mermaid
candidate-loop diagram. Keep it synchronized with controller changes;
this journal retains chronological implementation and validation evidence.

### Activity 11.1: separate configuration, candidate evidence and accepted history, 2026-12-09

Function 3cd2b03 has now passed all six workflows; Integration
6e79db2 pins that exact revision. Close activity 10. Begin activity 11
on the existing ordinary autonomous physical symbolic controller.

CoordinatedAccuracyConfiguration owns the branch targets, finite retry
limit, threshold prediction flag and optional AdaptiveStepProposal
configuration. The controller owns an immutable accepted-history
snapshot and a separate last-attempt report. Its per-call candidate
context borrows const configuration and accepted history and permits
only candidate evidence mutation by the integrator. Do not retain
this context in a step or solver. The report distinguishes requested,
initial dispatched and last completed local durations; accepted is
set only after full result assembly and successful construction of
the replacement history. Rejected records remain diagnostic data.
The original integrator/request/state remain immutable. Copying a
controller forks history: immutable snapshots may be shared but
replacement/reset is independent. Reset clears both predictors while
retaining last-attempt evidence. The opt-in duration configuration
reuses AdaptiveStepProposal, including its existing accepted-duration
growth rule; without it the old numerical dispatch is preserved.
Prescribed requests bypass the duration predictor and do not update
it, including successful prescribed requests. All results are checked
against the dispatched duration before history publication. Scalar
threshold prediction now consumes Algebra capabilities rather than
concrete sweeper RTTI. Native local-solver settings and numerical
composition/retry algorithms are otherwise unchanged. Existing
analytic mandatory-tail tests retain the old experiment comparisons
and additionally check duration adaptation, request immutability,
fork/reset isolation, failed and successful prescribed requests and
transactional publication. Unsupported chart types remain explicit
errors. This is the internal 11.1 contract, not the final public API
or the local accuracy coordination of 11.2--11.3. CI pending;
formatting remains deferred until the Integration block is complete.

### Activity 11.2: native local accuracy trial capability, 2026-12-09

On 9ce2944, Ubuntu, macOS, Coverage and Sanitizers passed; Windows
was still running. Format remains deferred. Introduce a common native
solver capability, LocalAccuracySettings, and immutable trial request,
LocalAccuracyProposal. Native step tolerance is not a certificate of
reach/endpoint radii: Picard checks the model before restriction,
TaylorSeries checks after series construction, GradedTaylorSeries
uses its candidate/correction checks, and TaylorSeriesBounder uses
its suggested-step range and strict accuracy acceptance. The future
controller must independently certify the actual returned patches.

IntegratorBase::with_local_accuracy validates a positive finite native
tolerance and at most one optional sweeping parameter. Algebra retunes
the original sweeper family and mandatory cap. A virtual backend hook
updates only a clone, including its native factory when the sweeper is
changed. Unsupported backends and externally installed factories are
explicitly rejected, rather than replacing arbitrary patch factories.
Native factory provenance is tracked at construction and at explicit
factory installation; existing native sweeper setters restore that
provenance. No original solver or shared configuration is mutated.

TaylorPicard, GradedTaylorPicard, TaylorSeries and GradedTaylorSeries
implement the hook; TaylorSeriesBounder inherits the TaylorSeries hook.
Remove the duplicate native tolerance in TaylorSeriesBounder so its
suggested-step algorithm, getter, inherited setter and clone use one
source of truth. GradedTaylorPicard now retains its original legacy
threshold family through a Sweeper handle, with one stored threshold
rather than an additional ApproximateDouble copy. Its order setter
rebuilds the legacy policy with the currently configured threshold.
Preserve the other solver settings and all numerical defaults. Enabling
an absent TaylorSeries tolerance is permitted on a clone. AffineIntegrator
and inclusion-specific backends do not advertise this capability until
their separate contracts have been established.

Add tests for all five supported solvers, original immutability, family
cap and threshold, native patch factory synchronization, budget retuning,
absent tolerance, unsupported and conflicting proposals, and the bounder
subclass's inherited tolerance. No changes to the candidate loop yet;
11.3 will consume this capability with finite retuning, actual local
certificate checks and separate accepted proposal history. CI pending.

### Activity 11.2: explicit overrides for Clang, 2026-12-09

On e9f6ab5 the new local-accuracy overrides exposed existing implicit
overrides in TaylorPicardIntegrator, GradedTaylorPicardIntegrator and
TaylorSeriesIntegrator under Clang's -Winconsistent-missing-override
with -Werror. Add override to clone, _write and both native flow_step
signatures in each affected class (12 declarations). The signatures and
virtual dispatch are otherwise unchanged. Windows passed on e9f6ab5;
Ubuntu's GCC jobs passed, while its Clang build jobs failed. macOS,
Sanitizers and Coverage also failed in build stages involving Clang.
Revalidate on the corrected revision; no test, dependency, numerical
policy or formatting changes in this correction.

### Activity 11.3: coordinate native local accuracy with composition and duration, 2026-12-09

On 90daea6, Ubuntu, macOS, Coverage and Sanitizers passed. Windows
was still running. Format remains deferred. Extend the explicit
controller with optional independent local scalar accuracy control.
The local maximum bounds every actual native reach and endpoint
Taylor error, not the entire physical or trajectory error. It is
separate from reach/endpoint total targets and may be enabled alone.
The native proposal takes the minimum of the positive local limit,
existing solver tolerance, half each positive controlled branch total
and the previous accepted proposal when enabled. Zero branch targets
are still checked exactly, not converted to zero native tolerances.
The historical 1/1024 ratio caps the initial native sweep parameter;
this is a heuristic, not a local-error proof. Retuning preserves the
solver family, degree cap, orders, bounder and factory contract of 11.2.
An unsupported solver/factory fails explicitly before numerical work.

The candidate loop clones the original solver for each local proposal,
inspects and records every actual native patch radius before carried
composition, and retains the existing independent downward allocation
and upward total certificate. On typed scalar failure, a positive
local contribution permits a bounded same-cap retuning (halve native
tolerance and supported sweep parameter downward). A zero local radius
cannot benefit from that retuning. On exhaustion or no improvement
possible in the proposal, the existing independent bounded duration
retry is available for maximum-duration requests only. A prescribed
request may retune but is never shortened. Native solver/domain failures
retain their original exception semantics: no broad retry on such
failures. The final failed candidate remains in the attempt report;
retried candidates are archived with reason, retry type, actual local
duration, next cap, local proposal and patch radii. The local retuning
limit is per whole requested step, not per duration. An accepted local
proposal can seed the next step, independently of carried thresholds
and duration prediction, and is published in the same immutable history
transaction. Reset clears it. It is deliberately conservative reuse,
not a claim of optimal tuning or a global trajectory guarantee.

Extend the existing analytic mock backend with an opt-in conservative
local error larger than its requested tolerance. Check rejection,
same-prescribed-duration retuning, independent actual reach/endpoint
certificates, original solver immutability, accepted proposal reuse,
reset and exhaustion without publishing history. Existing ordinary
allocation and temporal retry tests retain their original semantics.
This is the first coordinated local-control implementation; additional
real-backend validation, joint budget cases and experimental numerical
scope retirement remain in 11.3--11.4. Timed, affine, conditioned and
inclusion support remains in 11a--11d. CI pending.

### Activity 11.3: repair controller declarations, 2026-12-09

The 9b72235 header edit accidentally omitted the closing braces and
semicolons of RejectedCoordinatedAccuracyStep and
CoordinatedAccuracyHistory. This caused invalid nested declarations,
shadowing diagnostics and namespace errors in subsequent includes.
Restore both terminators. Verify balanced scopes and compare the
header against the previous revision; no other header changes.
No numerical policy, test or dependency changes. Revalidate CI.

### Activity 11: consolidated controller design reference, 2026-12-09

Add coordinated_accuracy_controller_design.md, including the Mermaid
candidate loop, explicit history transaction boundary, local and branch
certificate rules, implemented heuristics and outstanding validation.
Document the current implementation at cf8ccf6, not future chart support.
This is a documentation-only change; no numerical or dependency changes.

### Activity 11.3: real native solver joint-budget regression, 2026-12-09

All five functional workflows on cf8ccf6 passed; Format remains
intentionally deferred. The documentation-only successor ec4d9cf was
still in CI. Add test_coordinated_native_solvers to test_symbolic_flow_step.
Exercise TaylorPicard, GradedTaylorPicard, TaylorSeries,
TaylorSeriesBounder and GradedTaylorSeries on x'=y^2,y'=0. Use the same
shared inherited remainder as the existing symbolic tests, a degree-two
carried threshold policy and a separate degree-eight native policy. The
reach has a nonzero mandatory cubic Horner tail (time times y squared);
the independent endpoint can retain the quadratic term. All three
fresh allowances are enabled, with separate reach and endpoint targets
smaller than the inherited error. Inspect each native radius and verify
the exact directed-rounding allocation and upward scalar certificate
for every reach and the endpoint. Check analytic samples for both
extremes of the inherited generator at intermediate and final times,
first with a prescribed step and then an adaptive symbolic continuation.
Check native baseline immutability, carried degree and threshold,
original request duration and accepted predictor evidence. No mock
backend is used for this regression. Existing mock retuning, failure
and slab regressions are unchanged. CI pending; do not infer performance
or numerical-default readiness. Update the living controller design;
its Mermaid graph is unchanged because this is validation only.

### Activity 11.3: explicit coordinated LALO20 benchmark path, 2026-12-09

Integration 8243390 was published; Ubuntu, macOS and Sanitizers passed
its native solver regression, Windows and Coverage were still running.
Expose the actual explicit controller in the carried LALO20 benchmark,
without changing the historical endpoint-only Horner budget semantics.
The three optional selectors are --coordinated-local-limit,
--coordinated-reach-total and --coordinated-endpoint-total. Local limits
must be positive; branch totals may be zero. The same scalar limit is
expanded to the seven physical outputs for this benchmark. Use ordinary
symbolic TaylorPicard or GradedTaylorSeries, a graded-threshold carried
policy when composition is controlled, and no experimental numerical
scope. Local and temporal retries default to 2 each and are independently
set by --coordinated-local-retries and --coordinated-step-retries (0..16).
--coordinated-prediction on/off controls accepted native and carried
accuracy proposal reuse; --step-strategy history/maximum separately
controls duration history. A fresh explicit controller is constructed
per trajectory and per benchmark round. In coordinated mode, only its
AdaptiveStepProposal owns duration history; the harness supplies the
rounded remaining horizon cap and checks the actual accepted duration.

Example short screening commands (from the built benchmark directory;
use the existing B/T or T/T native policy selections as appropriate):

```sh
./benchmark_LALO20 --integrator taylor-picard --policy symbolic \\
  --carried-sweeper graded-threshold-1e-9 --horizon 1 \\
  --coordinated-local-limit 1e-7 --coordinated-reach-total 1e-6 \\
  --coordinated-endpoint-total 1e-6 --progress 2 --profile 1
./benchmark_LALO20 --integrator graded-taylor-series --policy symbolic \\
  --carried-sweeper graded-threshold-1e-9 --horizon 1 \\
  --coordinated-local-limit 1e-7 --coordinated-reach-total 1e-6 \\
  --coordinated-endpoint-total 1e-6 --progress 2 --profile 1
```

The limits are candidate screening values, not tuned defaults. Report
requested/dispatched/actual duration, each rejected candidate and reason,
retune versus shorter cap, native settings and inspected radii, independent
reach/endpoint Horner attempts and accepted scalar totals. Diagnostic
logging is outside the measured step. Historical option names and output
remain unchanged when the controller is disabled. Compare physical
quality, safety, retries, cost and retained terms before retiring the
legacy experiment; do not compare a Horner-only target to a fresh total
as if they were equal. No benchmark measurements have been collected in
this change. The controller algorithm and Mermaid flow are unchanged;
update the design reference. CI and benchmark build/run validation pending.

### Activity 11.3: first LALO20 coordinated TaylorPicard screening, 2026-12-09

User-provided complete benchmark log (one measured round, W001, T=1,
legacy Threshold native / GradedThreshold degree 6 carried, symbolic
32 generators, duration history, early cutoff on, prediction on).
The log does not embed a commit SHA; its configuration and telemetry
match the explicit benchmark introduced in 6dae01b. At the recorded
CI check on that revision, Ubuntu, macOS, Coverage and Sanitizers
passed; Windows was running and Format was intentionally deferred.

Requested limits: local 1e-7, reach total 1e-6, endpoint total 1e-6.
17 accepted steps and 17 reach patches; exact dyadic durations sum to 1.
Zero rejected candidates, local retunings, controller duration retries,
and Horner retries. All 238 Horner evaluations used the baseline carried
threshold 1e-9. The 238 native radii, allocations and accepted totals
were independently matched by step, branch, slab and output, using
exact rational parsing of the printed dyadic values and binary64
directed rounding. Every H = down(B-L), C <= H, total = up(L+C),
total <= B and L <= local limit check passed, with no missing keys.

| Maximum observed | Reach | Endpoint |
| --- | ---: | ---: |
| Native radius | 5.5858255500e-8 | 5.5858255691e-8 |
| Horner error | 2.3082557054e-7 | 6.9455337831e-8 |
| Fresh scalar total | 2.6942209887e-7 | 1.1919983558e-7 |

Measured combined time 2.132674959 s; local attempt 1.995784164 s,
composition 0.107780124 s, assembly 0.027709376 s. One profiled sample,
not a performance comparison. Maximum endpoint terms 344, final 343;
final remainder 1.4870817573e-6, maximum endpoint width 0.038813863417.
Reach x4 upper 2.4122912878 < 4.5, safety verified. Endpoint remainder
includes accumulated uncertainty and is not constrained by the fresh
per-step budget. Accepted duration history attempted growth on steps
6 and 12; native solver shortened some proposals, independently of
controller accuracy retries. The local tolerance stayed 1e-7, with
native sweep threshold 9.765625e-11 rather than baseline 1.25e-8
(factor 128); no accuracy proposal changed during the trajectory.

This confirms the real benchmark acceptance path, but the limits do
not exercise adaptive accuracy recovery. Next run the same screening
with GradedTaylorSeries; also repeat TaylorPicard with reach and
endpoint totals 2e-7, preserving the initial local tolerance heuristic
(half each positive total is still 1e-7). The observed reach maximum
exceeded this tighter limit, making it a targeted stress case rather
than an optimized default. Compare against identical baseline settings
before optimizing native sweeping or making timing claims. No numerical
policy changes in this evidence entry. Mermaid remains unchanged.

### Activity 11.3: tighter Picard and GradedTaylorSeries screening, 2026-12-09

User-provided archive LALO20_results.tar.gz contains complete measured
logs for Picard tight and GradedTaylorSeries. Both W001, T=1, symbolic
32, carried graded-threshold degree 6 at 1e-9, history and prediction
on, early cutoff on. One profiled sample per run; logs do not embed a
commit SHA. The latest verified head 775ac30 has all five functional
workflows green; Format remains deliberately deferred.

| Metric | Picard initial | Picard tight | GradedTaylorSeries |
| --- | ---: | ---: | ---: |
| Native local limit | 1e-7 | 1e-7 | 1e-7 |
| Reach/endpoint fresh totals | 1e-6 | 2e-7 | 1e-6 |
| Accepted steps / patches | 17 / 17 | 17 / 17 | 31 / 31 |
| Combined seconds | 2.132674959 | 2.129356083 | 0.766502957 |
| Extra Horner evaluations | 0 | 4 | 0 |
| Rejected outer candidates | 0 | 0 | 0 |
| Peak endpoint terms | 344 | 344 | 334 |
| Final remainder | 1.4870817573e-6 | 1.4870817573e-6 | 2.3899214030e-6 |
| Max endpoint width | 0.038813863417 | 0.038813863417 | 0.038815492082 |
| Reach x4 upper | 2.4122912878 | 2.4122912878 | 2.4107671611 |
| Safety x4 < 4.5 | yes | yes | yes |

Both new logs reach T=1 exactly by summing dyadic durations. Audit
238 Picard and 434 Series certificates by step/candidate/branch/slab/
output. Every native radius matches the recorded allocation, every
H=down(B-L), C<=H, total=up(L+C), total<=B and L<=local limit check
passes using exact rational parsing and directed binary64 rounding.
The four extra evaluations also retain the same allocations.

| Maximum observed | Tight Picard reach | Tight Picard endpoint | Series reach | Series endpoint |
| --- | ---: | ---: | ---: | ---: |
| Native radius | 5.5858255500e-8 | 5.5858255691e-8 | 9.9328364264e-8 | 9.9328364535e-8 |
| Accepted Horner error | 1.8496605004e-7 | 6.9455337831e-8 | 2.0941476482e-7 | 6.9064154478e-8 |
| Fresh scalar total | 1.9883032290e-7 | 1.1919983558e-7 | 3.0551962840e-7 | 1.6446569479e-7 |

Picard step 6 reach outputs 2,3,4,6 (zero-based) each exceed their
residual Horner allowance initially and recover in one extra trial.
48/119 reach outputs accept below the carried baseline threshold;
119/119 endpoint outputs retain baseline. Compared directly against
the original user-provided Picard log, all 17 coordinated-step lines,
17 native proposal lines, 238 endpoint symbolic-composition-detail
lines and 34 endpoint summary lines are textually identical. This is
strong evidence that the reach-only adaptation did not perturb the
carried endpoint in this case. No native retuning or outer duration
retry occurs in either run. Series native radii approach 99.33% of
the local allowance, whereas Picard tight reaches 99.42% of the reach
allowance. All Series compositions accept at baseline. Series native
factory threshold already equals the proposed 9.765625e-11; Picard
starts from 1.25e-8 and uses the tighter proposed threshold. Timings
are single samples: the apparent 2.78x Series/Picard ratio is not a
statistical speedup claim. Series internal profile stages overlap;
do not sum nested timings as disjoint costs.

Next isolate prediction benefit by repeating Picard tight with
--coordinated-prediction off, and compare the ordinary uncontrolled
Picard baseline using the same initial/carried policy, duration
strategy and profiling. This measures the cost/quality effect of the
whole native controller path, not the isolated cost of a single
heuristic. Outer recovery is already tested by analytic regressions;
no claim of real-benchmark outer recovery is made. Preserve the old
Horner-only semantics until migration is deliberately decided.
No numerical policy or Mermaid changes in this evidence entry.

### Activity 11.3: prediction ablation and unrestricted baseline, 2026-12-09

User-provided LALO20_comparison.tar.gz contains complete W001 Picard
logs at T=1, carried degree-six threshold 1e-9, symbolic 32, duration
history, early cutoff on. One profiled sample per run; no embedded
commit SHA. Compare against the earlier tight Picard log in
LALO20_results.tar.gz, excluding macOS metadata entries.

| Metric | Uncontrolled | Tight prediction on | Tight prediction off |
| --- | ---: | ---: | ---: |
| Steps / patches | 35 / 35 | 17 / 17 | 17 / 17 |
| Combined seconds | 0.669467795 | 2.129356083 | 2.133869538 |
| Native local attempt seconds | 0.538424290 | 1.985962830 | 1.984643583 |
| Composition seconds | 0.105024374 | 0.114893461 | 0.120788837 |
| Assembly seconds | 0.024322249 | 0.027497957 | 0.027466123 |
| Extra Horner evaluations | n/a | 4 | 13 |
| Peak endpoint terms | 316 | 344 | 344 |
| Final remainder | 1.0437580315e-5 | 1.4870817573e-6 | 1.4870817573e-6 |
| Maximum endpoint width | 0.038830149296 | 0.038813863417 | 0.038813863417 |
| Reach x4 upper | 2.4107672581 | 2.4122912878 | 2.4122912878 |
| Safety x4 < 4.5 | yes | yes | yes |

Both new logs reach T=1 by exact summation of printed dyadic durations.
Prediction-off: all 238 native radii, allocations and accepted scalar
certificates match by step, branch, slab, candidate and output. All
251 Horner attempts have exact downward-rounded allocations; all
accepted results satisfy the residual and upward-rounded total bounds
and the local limit. No rejected outer candidates. The 13 extra trials
are confined to reach outputs (step 6: 2,3,4,6; step 12: 3,4,6;
step 13: 3,4,6; steps 14,15,16: 3, zero-based). Prediction reduces
extra evaluations by 69.23%. Reach accepted below baseline threshold:
48/119 on versus 13/119 off. Accepted reach term counts summed over
outputs/steps: 12734 on versus 12648 off. The maximum fresh reach
scalar certificate is 1.9883032290e-7 on versus 1.9228641107e-7 off.
The 17 step records, 374 endpoint/native coordinated records,
238 endpoint symbolic composition records and 34 endpoint summary
records match exactly as parsed key-value records. Prediction changes
only reach composition in this comparison. Measured composition time
is 4.88% lower on, total time 0.21% lower; single-sample timings are
not statistical speedup evidence.

Audit unrestricted baseline's 245 reach and 245 endpoint output
records against the tight limits (counterfactual, not a bug in the
uncontrolled path). Native radii exceed 1e-7 in 171/245 on each branch,
with at least one violation on every one of the 35 steps. Fresh scalar
errors exceed 2e-7 in 108/245 reach records (33 steps) and 70/245
endpoint records (31 steps). Maximum native radii 2.5290634689e-7
reach and 2.5290634709e-7 endpoint; maximum fresh totals
3.5169140280e-7 reach and 2.8732119842e-7 endpoint. The coordinated
path costs 3.18x the unrestricted baseline, but reduces final remainder
by 85.75% (factor 7.02) and endpoint width by only 0.042% at T=1.
99.15% of the measured incremental time is in local attempt stages.
The baseline is not an equal-accuracy reference. Preserve carried
prediction; investigate the native sweep proposal separately from
local error acceptance. In particular, expose or ablate the fixed
1/1024 initial sweep cap while preserving all certificates, budgets,
retry semantics and duration history, then assess quality and cost at
longer horizons. No algorithm or Mermaid changes in this evidence entry.

### Activity 11.3: configurable initial native sweep cap, 2026-12-09

Expose an optional positive integer initial_sweep_divisor in the local
accuracy configuration, default 1024. When present, cap the initial
native threshold or budget at down(tolerance/divisor), as before.
When absent, start from the native parameter, still bounded by any
accepted prior proposal. Both modes retain the same bounded retuning,
local/branch certificates, duration history and transaction semantics.
Reject zero divisors. No changes to defaults or acceptance rules.
LALO20 exposes --coordinated-sweep-divisor with positive integer or
native, and logs the choice in its parameter header. Add regression
coverage of the alternative proposals, native initialization, subsequent
retuning and invalid zero using the existing analytic local failure.
Compare 32, 128 and native against the existing 1024 tight Picard run,
with all other options unchanged. These are screening values, not
optimized defaults. Design updated; Mermaid candidate loop unchanged.
CI and experimental validation pending.

### Activity 11.3: disambiguate invalid-divisor regression, 2026-12-09

On 8cacc89, Release builds passed, but Debug and sanitizer builds
failed while compiling the zero-divisor regression. The exception
macro expands its argument as a statement, so the parenthesized
construction was parsed as a declaration of a default-constructed
variable named invalid (-Wvexing-parse). Cast the constructed temporary
to void to force expression parsing. The same invalid configuration
is still supplied to the same constructor; the exception expectation
is unchanged. No production code, numerical defaults, certificates,
other tests or Mermaid diagram changes. Revalidate functional CI.

### Activity 11.3: divisor sensitivity and opt-in native recovery, 2026-12-09

Reopened user archive LALO20_divisors.tar.gz. Exact rational audit of
accepted records and directed binary64 rounding: 238, 266 and 588
certificates (1,092 total), every H=down(B-L), C<=H,
certified=up(L+C)<=B and L<=local limit. Each accepted duration is
positive and within the dispatched/requested cap; sums exactly 1.
Same tight W001 Picard budgets and carried settings as divisor 1024.

| Metric | 1024 | 128 | 32 | native |
| --- | ---: | ---: | ---: | ---: |
| Steps | 17 | 17 | 19 | 42 |
| Outer local retunings | 0 | 1 | 1 | 2 |
| Extra Horner trials | 4 | 6 | 4 | 0 |
| Local-attempt seconds | 1.985962830 | 1.577909084 | 0.991581998 | 1.148239960 |
| Max accepted local radius | 5.5858255691e-8 | 9.2659189826e-8 | 9.5580922234e-8 | 6.1862337365e-8 |
| Max accepted reach total | 1.9883032290e-7 | 1.9262098057e-7 | 1.9765077609e-7 | 1.5966017533e-7 |
| Max accepted endpoint total | 1.1919983558e-7 | 1.0573013032e-7 | 1.3703508835e-7 | 9.8401534795e-8 |
| Final remainder | 1.4870817573e-6 | 1.7796531080e-6 | 2.5668136998e-6 | 4.2433750163e-6 |
| Maximum endpoint width | 0.038813863417 | 0.038814480225 | 0.038815931498 | 0.038818910132 |
| Safety x4 < 4.5 | yes | yes | yes | yes |

128 retunes at step 6, 32 at step 1, native twice at step 1. All
rejections are typed local failures, with unchanged cap, and all
subsequent steps accept. Final native tolerance proposals 5e-8, 5e-8,
2.5e-8 respectively. No controller temporal retry. Single profiled
samples, no embedded git SHA. Divisor 32 is a promising screening
point, not a selected default. The corrected head e96c518 has Ubuntu,
macOS, Coverage and Sanitizers green, Windows pending at inspection.

Add opt-in recover to local configuration, requiring predict. On
successful publication record headroom only if no outer candidate was
rejected and all local and controlled fresh scalar certificates are
within down(3/4 limit). At next initialization relax prior tolerance
and supported sweep parameter by down(5/4 prior), then cap as before.
No change to the actual acceptance checks, retry logic or initial
caps. Preserve last accepted proposal semantics, immutable snapshot,
fork and reset. Recovery defaults off; expose and log
--coordinated-local-recovery on/off. Analytic regression exercises
suppression after rejection, recovery at exact 3/4 margin, suppression
at 15/16 margin, fork/reset and invalid configuration. Design and
Mermaid updated. CI and comparative benchmark validation pending.

### Activity 11.3: native recovery screening, 2026-12-09

User-provided LALO20_recovery.tar.gz, W001, T=1, TaylorPicard,
symbolic 32, carried degree-six threshold 1e-9, local limit 1e-7,
reach and endpoint totals 2e-7, history growth interval 4, prediction
and early cutoff on, local recovery on. Compared directly with the
corresponding files in LALO20_divisors.tar.gz. One profiled sample
per configuration; neither archive embeds the revision SHA.

| Metric | 128 off | 128 on | 32 off | 32 on | native off | native on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined seconds | 1.707288958 | 1.692836248 | 1.108276001 | 1.340040499 | 1.313282085 | 1.271963667 |
| Steps | 17 | 17 | 19 | 19 | 42 | 43 |
| Local retunings | 1 | 1 | 1 | 2 | 2 | 3 |
| Extra Horner trials | 6 | 6 | 4 | 3 | 0 | 0 |
| Peak endpoint terms | 342 | 342 | 333 | 332 | 287 | 288 |
| Final remainder | 1.779653108e-6 | 1.782877807e-6 | 2.566813700e-6 | 2.334361155e-6 | 4.243375016e-6 | 5.254919081e-6 |
| Endpoint coordinate width | 0.038814480225 | 0.038814487064 | 0.038815931498 | 0.038815493872 | 0.038818910132 | 0.038820834483 |
| Safety x4 < 4.5 | yes | yes | yes | yes | yes | yes |

Recovery-on exact rational audit: 238, 266 and 602 accepted component
certificates, respectively (1,106 total). Match native radii, all
Horner allocations and accepted totals by step/candidate/branch/slab/
output. Verify H=down(B-L), C<=H and total=up(L+C)<=B, L<=local
limit for all accepted outputs. All 1,115 Horner attempts have matching
allocations. All accepted durations are positive, within the dispatched
and requested caps, and sum exactly to 1 in each run. Verify all 76
inter-step initial proposals using the actual preceding accepted radii,
controlled totals, rejected outer candidates, down(3/4 limit) test,
down(5/4 prior) growth and baseline/divisor caps. All checks pass;
7 effective tolerance increases (1, 2, 4 respectively).

| Recovery-on metric | 128 | 32 | native |
| --- | ---: | ---: | ---: |
| Local-attempt seconds | 1.564511374 | 1.220771790 | 1.097236750 |
| Composition seconds | 0.102048791 | 0.095070666 | 0.136521332 |
| Assembly seconds | 0.025062835 | 0.023156708 | 0.035486874 |
| Max accepted local radius | 9.265918983e-8 | 9.195232348e-8 | 9.175421673e-8 |
| Max accepted reach total | 1.926209806e-7 | 1.986579875e-7 | 1.742235810e-7 |
| Max accepted endpoint total | 1.057301303e-7 | 1.153389314e-7 | 1.232042540e-7 |

All outer rejections are local retunings, not temporal retries. At 128,
retune at step 6 and increase from 5e-8 to 6.25e-8 at step 16. At 32,
retune at step 1 to 5e-8, recover at step 3 to 6.25e-8, then retune
at step 6 to 3.125e-8 and recover at step 16 to 3.90625e-8. At native,
two retunings at step 1 give 2.5e-8; recovery at steps 3, 4, 28 and 38,
with another retuning at step 32. The 32 case shows a limitation:
a speculative increase followed by halving can be more restrictive
than the value before the increase. Its measured total cost increases
20.91%; the other two changes (-0.85%, -3.15%) are too small for a
robust speedup inference from single samples. No default changes.
Keep recovery opt-in; before further tuning compare longer-horizon
runs at the same certified budgets, using 1024 off and 32 off/on as
reference points. No numerical code or Mermaid changes in this entry.
At inspection, 7b2fba1 has Ubuntu, macOS, Coverage and Sanitizers
passing; Windows pending and Format intentionally deferred.

### Activity 11.3: long-horizon equal-budget screening, 2026-12-09

User-provided LALO20_T20.tar.gz contains three complete W001 Picard
logs at T=20, symbolic 32, carried degree-six threshold 1e-9, local
limit 1e-7, both fresh branch totals 2e-7, history growth interval 4,
carried prediction and early cutoff on. One profiled sample per
configuration, no embedded revision SHA.

| Metric | 1024 off | 32 off | 32 on |
| --- | ---: | ---: | ---: |
| Combined seconds | 13.808033755 | 7.699186910 | 8.037992216 |
| Local-attempt seconds | 11.804453924 | 6.093478345 | 6.460096329 |
| Composition seconds | 1.653145293 | 1.338303040 | 1.317050085 |
| Assembly seconds | 0.332952868 | 0.249582257 | 0.242915280 |
| Steps | 268 | 287 | 289 |
| Local retunings | 0 | 1 | 6 |
| Extra Horner trials | 29 | 23 | 22 |
| Controller temporal retries | 0 | 0 | 0 |
| Peak endpoint terms | 503 | 509 | 491 |
| Final endpoint terms | 254 | 254 | 255 |
| Final remainder | 4.5152181078034204e-5 | 6.9006655217584978e-5 | 7.6314826551904247e-5 |
| Peak endpoint remainder | 6.798844836541917e-5 | 9.642878248827813e-5 | 9.387362707435898e-5 |
| Final x4 width | 2.6461458613e-3 | 2.6936444528e-3 | 2.7080685110e-3 |
| Reach x4 upper | 4.2535883507 | 4.2534865667 | 4.2534833960 |
| Safety x4 < 4.5 | yes | yes | yes |

Exact rational audit of every accepted step: 3752, 4018 and 4046
component certificates respectively (11,816 total), with 3781, 4041
and 4068 Horner attempts (11,890 total). Match candidate/branch/slab/
output records and accepted composition details. Check L<=local limit,
H=down(B-L), C<=H and certified=up(L+C)<=B. Every accepted duration
is positive, within the dispatched/requested caps, matches local h,
and the ordered exact durations sum to 20 in each run. Each finishes
with a tiny positive residual-duration step to reach the exact horizon
(approximately 3.47e-18 or 5.20e-18); not a controller temporal retry.
The 841 inter-step initial proposal transitions match the configured
baseline, prior and divisor caps, including the recovery headroom and
5/4 downward-rounded growth. There are 21 effective initial tolerance
increases in the recovery-on case. The six outer rejections occur at
steps 1, 6, 30, 74, 109, 210, all local retunings. No rejected outer
candidate escapes as an accepted result.

| Maximum accepted radius | 1024 off | 32 off | 32 on |
| --- | ---: | ---: | ---: |
| Native local | 9.991694979747254e-8 | 9.717797200415428e-8 | 9.195232348049830e-8 |
| Reach total | 1.9972431213387564e-7 | 1.9935241013170913e-7 | 1.9977978561371282e-7 |
| Endpoint total | 1.4590369581887854e-7 | 1.9577491147197352e-7 | 1.503191404364431e-7 |

32/off is 44.24% cheaper (1.79x ratio) than 1024/off in this sample,
with a 52.83% larger final remainder and 1.80% larger final x4 width.
32/on costs 4.40% more than 32/off and increases final remainder by
10.59%. All three satisfy identical per-step certificates; these are
not global trajectory-error limits. No statistical speedup claim.
Recommend explicit 32/off for this Picard benchmark, retain generic
1024 default, carried prediction on for the benchmark and recovery
off. End the ordinary heuristic screening here; outer temporal retry
remains covered by analytic regressions rather than this campaign.
Next Activity 11.4: retire legacy numerical scopes without silently
redefining old Horner-only limits or early-cutoff ablation semantics.
At inspection all five functional workflows of ad07794 pass; Format
is deliberately deferred. No code or Mermaid changes in this entry.

### Activity 11.4a: retire the legacy endpoint-only numerical scope

Delete ScopedEndpointCompositionBudget and its separate composition,
retry, prediction and benchmark telemetry paths. Uncontrolled symbolic
composition now always calls ordinary compose; accuracy retries belong
only to the explicit controller. Remove the three LALO20 endpoint-only
CLI selectors (endpoint-composition-budget, endpoint-threshold-prediction,
endpoint-step-retries). They are intentionally not aliases: Horner-only
limits differ from fresh local-plus-Horner total certificates. Historical
runs and commands above refer to their original revisions. The new
controller's diagnostic records retain individual scalar attempts,
thresholds, terms and rejected candidates; remove duplicate legacy
aggregate accounting and its scope-specific test. Migrate the analytic
endpoint-only zero-local-error test to CoordinatedSymbolicComposition
with equivalent allowance, preserving unchanged reach, baseline trials,
endpoint values and correlated remainder oracle for both sweepers.
The existing explicit retry regression retains the mandatory-tail oracle,
fixed-duration failure, exhaustion and transaction/fork/reset checks;
add a no-retry failure case and zero-Horner-error prediction growth
coverage. Delete only scope-specific checks and duplicate legacy retry
and prediction paths. No change to numerical defaults or controlled
acceptance, no changes to Mermaid topology. Early cutoff ablation is a
separate Function-owned mechanism; retire it independently after auditing
its callers and regression coverage. CI pending.

### Activity 11.4b: retire Integration's early-cutoff ablation

Remove ScopedEarlyCutoffExperiment, ScopedLocalEarlyCutoff and the
LALO20 --early-cutoff selector. Construct the independent local flow
directly, without a numerical thread-local scope in Integration; carried
composition is unchanged. The shared benchmark driver no longer installs
a scope, and LALO20, CVDP and ROBE25 use the production cutoff. Retain the
existing on label in benchmark output for comparison with archived
production runs, and retain all early-cutoff charge/pair profiling.
The historical on/local-off/off commands refer to their original
revisions. There is no replacement public numerical option.

Delete only the Integration scope-restoration test. At the pinned Function
revision 3cd2b03, tests/test_taylor_model.cpp retains the certified early
degree cutoff test, full-aggregation comparisons, budget accounting,
legacy/unified comparisons and the scope restoration assertion. Keep
Function's internal diagnostic control and its tests untouched; no
submodule change. The existing Integration numerical and coordinated
regressions remain unchanged. No change to acceptance, retry policy,
numerical defaults or Mermaid topology. CI pending. Proceed to 11a
after functional validation of this retirement; Format remains deferred.

### Activity 11a: ordinary timed and fixed-parameter coordinated accuracy

Lift the controller's autonomous-only guard for ordinary physical
symbolic equations. The existing shared composition already inserts
the fixed parameter coordinates and slab-local time at the backend's
native index, then restores the original continuation domain with time
appended to reach only. No duplicate controller, certificate or
predictor is needed. Validate native local step metadata and prescribed
or adaptive duration before any accuracy retry. Parameter-only requests
retain the timed lifting used by the native solver. Retuning still
requires native support; external conditioning, affine, directional
and inclusion requests remain rejected. The caller resets history after
field/chart/parameter-domain changes, not merely after advancing time.

Add an analytic TaylorSeries regression for x'=t+a and x'=a with
parameter-dependent initial polynomial, inherited symbolic radius,
nonzero start, prescribed step then adaptive continuation, all local
and composition certificates and history reset. Add a synthetic
two-slab timed regression for both local time-axis orders, absolute
and elapsed clocks, failure of only the second slab at the original
cap, half-duration retry and fixed-duration rejection. Keep independent
endpoint construction and existing autonomous tests. No changes to
numerical defaults or retry topology. CI pending; wider backend and
performance validation remain open under 11a.

### Activity 11a: correct the timed-slab regression fixture

The reported test run of 922d7dd passed 20 of 21 symbolic-flow cases;
coordinated_timed_slabs raised "Composition budget requires a carried
sweeper supporting graded threshold trials". The synthetic native
patches may use the trivial sweeper, but the carried state in this
controlled test must use a supported graded threshold sweeper.
Configure it with degree cap six and threshold 2^-20, preserving the
exact local maps, injected radii, independent budgets, both time charts
and duration expectations. Require the prescribed-duration failure to
be the typed LocalError at output zero, not an arbitrary exception.
No production change or relaxation of the oracle. CI pending.

### Activity 11a: timed backend matrix

At inspection c8373b0 passes Ubuntu, macOS, Windows, Sanitizers and
Coverage; Format remains deferred. The synthetic two-slab regression
and real TaylorSeries timed/parameter-only continuation are validated.
Extend the same real analytic oracle to TaylorPicard, GradedTaylorPicard,
TaylorSeriesBounder and ordinary GradedTaylorSeries, preserving the
local/reach/endpoint targets and checking that retuning does not change
the native solver settings. Exercise ExponentialSeries and
PosteriorTaylor with the same reach/endpoint targets and their own
native tolerance: both use elapsed time in local patches, and neither
exposes native retuning through the controller. Check explicit rejection
of local retuning for both, then validate their supported composition
control. All seven retain nonzero initial clock, correlated fixed
parameter, inherited radius, two-step analytic samples, parameter
separation, per-slab directed-rounding certificates and reset rules.
No production changes. Expanded matrix CI pending; the zero-parameter
timed case and representative performance comparisons remain open.

### Activity 11a: fix backend matrix shadow warnings

The reported GCC 13 build of d9e5269 fails under -Werror=shadow:
the two inspected native radii shadow the inherited symbolic radius.
Rename only the two local variables and their uses. All certificate
assertions, numerical settings and backend coverage are unchanged.
Functional validation remains pending.

### Activity 11a: zero-parameter timed backend matrix

At inspection 4185631 passes Ubuntu, macOS, Sanitizers and Coverage;
Windows is still running and Format remains deferred. The expanded
seven-backend timed/parameter-only matrix passes these four workflows.
Extend that matrix with a third analytic case, x'=t, on a one-dimensional
original state domain and an empty fixed-parameter domain. Keep the two
previous cases and all native settings, certificate checks and analytic
oracles. The third case retains the inherited symbolic radius, nonzero
initial clock, independent reach/endpoint allowances and the prescribed
then adaptive sequence. Check three original-state samples, separation of
the extreme state samples, time coordinate placement, endpoint domain
and local accepted duration. Use the common result-based adaptive request
constructor for this case and verify its timed metadata. Explicitly reset
history after changing field and parameter domain, not between the two
steps of one continuation. No production changes. Expanded matrix CI
and representative performance comparisons remain open.

### Activity 11a: representative rate-scaled LALO20 screening

All five functional workflows pass at 3f3bc3a (also at 4185631);
Format remains deferred. The full seven-backend, three-equation matrix
is validated. For representative nonlinear performance screening, reuse
the LALO20 carried benchmark and its existing controller telemetry.
Introduce an explicit --equation-chart selector: autonomous (unchanged
ARCH default), timed (1+t/64)*f(x), parametric p*f(x), timed-parametric
p*(1+t/64)*f(x). The variants start at absolute time 1/2 and have
elapsed horizon, with independent original-domain parameter
p in [15/16,17/16] where applicable. These are synthetic rate-scaled
variants, not additional ARCH instances; do not apply the original
ARCH reach-safety criterion at the modified elapsed horizon. The
positive rate preserves the underlying nonlinear vector field and
provides a controlled extension of the previously screened workload.
Use ordinary symbolic Picard or GradedSeries only. The shared driver
constructs the timed request on the original state/parameter map, then
uses result-based continuation, verifies absolute initial time, timed
metadata and unchanged parameter domain, and reports elapsed T.
Historical autonomous commands and labels retain their meaning.

Initial screening: each chart at elapsed T=1, W001, max step 1/8,
carried degree-six threshold 1e-9, symbolic generator cap 32, growth
interval 4, local limit 1e-7, both fresh branch totals 2e-7. Compare
Picard and Series with initial sweep divisor 32 and prediction on,
recovery off; compare Picard 32 against 1024 and prediction off on the
combined chart at identical budgets. Run unrestricted references
without the three coordinated limits, with profile and progress 2,
and audit the actual outer/Horner errors rather than claiming an
equal-accuracy speedup. Use exact dyadic logs for accepted durations
and all component certificates. Compare timings separately from
profiling, with repeated unprofiled samples when making speed claims.

Example command (repeat with chart timed, parametric and with integrator
graded-taylor-series):

```sh
./benchmark_LALO20 --equation-chart timed-parametric --integrator taylor-picard \
  --policy symbolic --carried-sweeper graded-threshold-1e-9 \
  --horizon 1 --max-step 1/8 --coordinated-local-limit 1e-7 \
  --coordinated-reach-total 2e-7 --coordinated-endpoint-total 2e-7 \
  --coordinated-sweep-divisor 32 --progress 2 --profile 1
```

Benchmark build and numerical screening pending. No change to
production arithmetic, controller policy, or autonomous defaults.

### Activity 11a: exact structural coordinates in symbolic composition

The first timed-parametric LALO20 Picard run (32/off, T=1, W001)
accepted one step of duration 0.0302289774309307812671931969816796481609344482421875.
The next native flow was certified on the absolute clock interval
[0.5302289774309307812671931969816796481609344482421875,
0.54534346614639617190078979547251947224140167236328125].
The lifted DP physical clock coordinate produced a conservative segment
outside that interval by about 2.22e-16 below and 1.11e-16 above.
The strict Function domain check correctly rejected it. This is an
Integration lifting defect, not an exhausted accuracy allowance.
When an independent non-singleton structural coordinate has the same
source and outer interval but its physical DP model has roundoff or
a range outside that interval, retain the exact normalized coordinate
and relabel only that axis of the outer patch to [-1,1]. The existing
normalized coefficients and certified local scalar errors are copied
without modification. The carried argument domain remains physical.
Apply the same reasoning to fixed parameter axes, but never to general
state maps or external conditioning maps. No tolerance on the domain
check, no enlargement of the certified physical region, and no removal
of genuine propagated remainder. Retain the old physical path for
already exact in-domain coordinates. Add a regression with the logged
clock endpoints and a parameter interval with a rounded midpoint;
verify both ordinary and coordinated symbolic composition. CI and
benchmark rerun pending.

### Activity 11a: completed timed and fixed-parameter screening

All five functional workflows (Ubuntu, macOS, Windows, Sanitizers,
Coverage) pass at 1011e9e (exact structural chart correction); Format
remains deferred. The failed pre-fix log is excluded from successful
screening totals. Eight post-fix coordinated W001 runs at elapsed T=1
and initial time 1/2, plus one uncontrolled reference, completed.
The six primary chart/backend combinations use the requested initial
sweep divisor 32, prediction on, recovery off, max step 1/8, carried
graded degree-six threshold 1e-9, generator cap 32, local limit 1e-7
and independent reach/endpoint fresh totals 2e-7. The two additional
combined Picard runs change the divisor to 1024 or disable prediction.
The reference omits all three coordinated limits.

| Chart | Backend / configuration | Steps | Combined s | Retunes | Horner retries | Final max width | Final remainder |
|---|---|---:|---:|---:|---:|---:|---:|
| timed | Picard 32 | 27 | 1.051487 | 1 | 0 | 0.039076543267 | 2.9289969339e-6 |
| timed | Series 32 | 35 | 0.817903 | 0 | 0 | 0.039075380524 | 2.3425699081e-6 |
| parametric | Picard 32 | 51 | 6.368826 | 2 | 16 | 0.090270709379 | 1.1477833656e-5 |
| parametric | Series 32 | 40 | 3.939937 | 0 | 15 | 0.090267229889 | 8.3556405424e-6 |
| timed-parametric | Picard 32 | 67 | 6.115485 | 2 | 20 | 0.09017345 | 1.495117e-5 |
| timed-parametric | Series 32 | 48 | 4.613510 | 0 | 22 | 0.09016780 | 9.60599e-6 |
| timed-parametric | Picard 1024 | 18 | 15.738411 | 0 | 17 | 0.09016163 | 4.25235e-6 |
| timed-parametric | Picard 32 prediction off | 67 | 8.513084 | 59 | 344 | 0.090176134706 | 1.6902771190e-5 |
| timed-parametric | Picard uncontrolled | 265 | 4.142400 | n/a | n/a | 0.090254532866 | 8.3613168502e-5 |

Series denotes ordinary GradedTaylorSeries. All coordinated runs
retain 32 generators at the endpoint. The accepted scalar certificate
counts are 378, 490, 714, 560, 938, 672, 252 and 938 in table order
(4,942 across 353 accepted steps). Read every accepted candidate's
native radius, last Horner trial and certified total, checking
the logged DP values using exact rational arithmetic and adjacent
binary64 values for directed rounding. All satisfy the local limit,
downward residual allocation, accepted Horner allowance and upward
sum within the branch total. No temporal controller retries; 64 local
retunings and 434 extra Horner trials. The four isolated chart runs
have exact cumulative accepted durations 1, with no discontinuity.
Their maximum accepted local/reach-total/endpoint-total errors are,
respectively:

| Chart/backend | Max local (either branch) | Max reach total | Max endpoint total |
|---|---:|---:|---:|
| timed Picard | 6.90372022e-8 | 1.94058262e-7 | 1.05933029e-7 |
| timed Series | 6.32537340e-8 | 1.68474530e-7 | 9.41685311e-8 |
| parametric Picard | 9.57539070e-8 | 1.97808905e-7 | 1.79220716e-7 |
| parametric Series | 9.71758306e-8 | 1.99466132e-7 | 1.99690974e-7 |

The uncontrolled run has 1,855 scalar error records per branch:
1,088 native local radii exceed the reference local limit in each
branch, 870 reach totals and 212 endpoint totals exceed the reference
total limit, and 232 steps exceed at least one branch total. Its
maximum local radius is 1.70277407e-7, maximum fresh reach total
3.22360614e-7 and endpoint total 2.33468912e-7. This is a comparison
against hypothetical limits, not a failure of validated integration.

Combined Picard 32 versus 1024 reduces observed cost by 61.14%,
but produces a 3.52 times larger accumulated remainder. Prediction on
versus off reduces observed cost by 28.16%, local retunes from 59 to
2 and Horner retries from 344 to 20, with 67 accepted steps in both.
Series has lower observed cost and smaller accumulated remainder than
Picard 32 in all three chart variants. The requested divisor is not a
guarantee of identical native sweep thresholds across backends: Series
starts at 9.765625e-11 for the logged 1e-7 native tolerance, whereas
Picard 32 starts at 3.125e-9. No equal-global-accuracy or statistically
established speedup is claimed. These are single profiled samples;
repeated unprofiled timing measurements remain open for performance
characterization. The uncontrolled comparison also changes native
sweep thresholds and accepted durations, so its cost difference is
not an isolated controller overhead.

Activity 11a is functionally complete: analytic coverage across seven
backends, multi-slab and exact-duration semantics, normalized structural
clock/parameter axes and representative nonlinear screening. Retain
production defaults (divisor 1024, prediction on, local recovery off).
Proceed to 11b (coordinated adaptive reconditioning and affine/QR
preconditioning); no further heuristic screening is needed first.

### Activity 11b: shared parameter-domain operation

Inspection of Evolution's Enclosure::kuhn_recondition shows duplicated
Taylor term abstraction, explicit uniform-error exposure and construction
of common domains for state, clock, dwell, constraints and fixed parameter
maps. Function already implements discard_variables, embed_error and
structural embed with upward error charging. Start 11b in Integration
with an immutable ReconditioningPlan (native DP scalar/vector Taylor
patches). Accept sorted discarded indices and an optional protected-axis
mask; retain other indices in original order. Project the source or
reduced domain and append independent [-1,1] error axes. Use Function's
primitives to transform each map with an optional explicit error slot.
The operation never changes a retained interval, and does not rescale
the retained coefficients. A vector rejects duplicate error slots;
allocation of distinct slots across maps is the enclosure-wide caller's
contract. Errors not exposed remain uniform, including discarded-term
charges. This preserves retained correlations while deliberately
enlarging dependencies on discarded axes; it does not claim exact
correlation of independent exposed uncertainties. No implicit decision
to discard protected axes, no change to default stepping, and no
Evolution modification. Add regression coverage for common state/clock/
parameter domains, reduced-domain projection, analytic samples, retained
fixed axes, exposure-only, identity and invalid plans.
CI pending. Next: independent numerical spatial policy and selection of
discard/slot plans, native symbolic-state handling, then coordination
with the affine frame and physical-coordinate fresh error certificates.

### Activity 11b: independent adaptive spatial policy

At inspection 662bd5e passes Ubuntu, macOS, Sanitizers and Coverage;
Windows is still running and Format remains deferred. Add an opt-in
AdaptiveReconditioningPolicy independent of integrator, remainder policy,
QR and coordinated fresh-error budgets. The ordinary physical DP state
provides the maximum accumulated uniform coordinate error (strictly
greater than maximum_spacial_error triggers); optional total parameter
cap provides a separate structural trigger. No clock/dwell error or
physical enclosure width is compared with this spatial limit. Equality
does not trigger. A disabled policy returns no operation.

Expose nonzero post-abstraction state errors using distinct appended
slots. If the dimension would exceed the cap, rank unprotected source
axes by maximum certified error after single-axis abstraction, then
recompute the actual joint abstraction and slots for each successive
prefix until retained plus appended axes fit. Ties use increasing source
index. This heuristic does not claim optimal subset selection; a blocked
decision supplies no plan and never violates the cap or discards protected
axes. Other maps can apply the same plan without exposing their errors;
enclosure-wide extra exposure is future work. The state is not mutated
by decision or by applying its immutable plan.

Test quiet/equality/disabled decisions, pure exposure, independent
structural pressure, joint abstraction, exact slot accounting, protected
parameter preservation, deterministic ties, blocked cap and invalid input.
No changes to default integration or Evolution. Symbolic-state support,
enclosure-wide slot planning, QR coupling and history reset remain open.
CI pending.

### Activity 11b: correct adaptive ranking comparator type

The reported Clang 16 build of 1b3c6f0 fails because the ranking
lambda deduces bool for source-index comparison and Ariadne::Boolean
for FloatDP comparison. Specify bool as the comparator return type
and explicitly convert the FloatDP ordering result. Scores are finite
and nonnegative by construction; ordering and source-index tie breaking
are unchanged. No change to numerical policy or test expectations.
Compilation and functional CI remain pending.

### Activity 11b: symbolic adaptive reconditioning

At inspection 62fe244 passes Ubuntu, macOS and Coverage; Windows and
Sanitizers are running, Format remains deferred. Extend the immutable
plan to abstract discarded normalized monomials jointly, using Function's
discard_terms with a temporary unlimited generator budget. Projection of
the remaining polynomial is structural. Then expose all nonzero shared
generator directions and independent residual axes with Function's
existing exposure operation, keeping the deterministic centre and
restoring the original symbolic policy. Extra plan axes may be unused
by the state. Insufficient slots are rejected; there is no implicit
materialization or generator compression to meet a parameter cap.
The spatial trigger uses the outward centered remainder radius, not the
centre or the full state enclosure width. Reuse the ordinary decision
loop for both representations and keep the ordinary ranking semantics.
A symbolic decision's state_error_slots is empty because the plan
assigns shared generator/residual axes, not independent output slots.

Regression checks shared inherited and discarded directions with a
generator budget of one, exact cancellation after exposure, common
protected parameter map, analytic samples, cap blocked without boxing,
input immutability and deterministic-centre nontrigger. No stepping
default changes. Full enclosure-wide slots, QR and history coordination
remain open. Compilation and CI pending.

### Activity 11b: enclosure-wide error-slot planning

At inspection 419c0cd functional workflows remain in progress; Format
is deferred. Extend ordinary and symbolic decisions with an ordered
list of scalar auxiliary maps. Every map shares the original domain.
Each can independently request exposure and optionally specify its own
strict uniform-error trigger (which requires exposure). Clock and dwell
do not inherit maximum_spacial_error; constraints and fixed parameter
components can retain uniform errors or request explicit exposure.
Rank using state radii alone, preserving the existing heuristic and
avoiding comparisons across physical units. At each joint abstraction,
allocate state slots or shared symbolic directions first, then distinct
nonzero auxiliary slots in input order. Include all slots in the
parameter cap; no auxiliary request is silently omitted to meet it.
The caller supplies the protected mask for all fixed dependencies.
A blocked decision contains no plan or allocation. No changes to
the enclosure owner or default integrator paths.

Regression covers auxiliary-only activation, equality, disabled
policy, protection, complete cap accounting, retained constraint
error, exact sampled state/clock/dwell/parameter values, disjoint
symbolic/auxiliary slots and incompatible map/trigger rejection.
Compilation and functional CI pending. Next: affine/QR coupling,
physical-coordinate acceptance and explicit prediction reset.

### Activity 11b: explicit affine restart after physical reconditioning

At inspection aed30b5 and 419c0cd pass Ubuntu, macOS, Coverage and
Sanitizers; Windows remains in progress and Format is deferred.
Introduce prepare_reconditioning overloads returning the decision,
optional replacement physical state and optional fresh affine
continuation. Select the plan on the accepted physical map, never on
the old normalized representation, and construct any requested
orientation only after applying that plan. IDENTITY, QR or no frame
are independent choices. For symbolic input choose orientation from the
replacement polynomial and construct the native symbolic frame without
boxing its correlated remainder as the replacement state. Inactive and
blocked decisions return no replacement or new frame. The caller
supplies the carried factory and commits all auxiliary maps on the
same new domain before starting another step. Discard old frame and
prediction history after a committed chart change. This preparation
boundary is opt-in; no automatic step reconditioning or controller
mutation yet. A changed parameter prefix is not a valid legacy timed
chart without remapping; use transformed conditioning maps.

Add an ordinary and symbolic restart regression: one original parameter
and one newly exposed error direction, two physical outputs, nonzero
clock, optional no-frame and disabled cases, both affine orientations,
analytic samples of the physical replacement and subsequent generic
affine step, unchanged source maps. No change to fresh step budgets.
Compilation and functional CI pending; coordinated physical-coordinate
acceptance, history reset and integrated benchmarks remain open.

### Activity 11b: affine physical composition candidate certificates

At inspection a03b2a2 passes Ubuntu, macOS and Coverage; Windows and
Sanitizers remain running, Format deferred. Function already supplies
compose_affine_with_budget with separately reported physical local,
Horner, mapped combined scalar, output arithmetic, conditioning and
transport evidence. Reuse it rather than reconstructing errors from
the accumulated remainder. Integration allocates native Horner targets
conservatively from each physical row's downward residual after the
upward mapped native charge, reserving half for output arithmetic.
The final acceptance checks actual physical totals, not the proposal.
Separate native trial indices from physical row evidence by retaining
a dedicated affine record; no ordinary predictor consumes it. Local
Horner failures index the native output, while mapped-local and final
physical failures index the physical row.

Compose each reach slab and the independent native endpoint through
the shared lifting path, with independent physical targets and an
unchanged uncontrolled branch path. Regression uses a nonunit diagonal
frame, independent slab radii, nonzero translation, inherited shared
uncertainty larger than the endpoint target, exact durations, a later
slab failure and a zero-budget translation-rounding failure.
No changes to ordinary controller dispatch, retry or defaults. Next
wire this candidate into the affine solver loop and define native
retuning, physical rejection and frame-aware history publication.
Compilation and functional CI pending.

### Activity 11b: native affine controller dispatch and shared retry policy

At inspection adae040 passes Ubuntu, macOS, Coverage and Sanitizers;
Windows remains in progress and Format is deferred. Enable the
coordinated controller for native autonomous/timed symbolic affine
equations, using the existing common affine setup, native local solve,
physical local tolerance check and carried transition. Allocate and
certify physical reach/endpoint branches through compose_affine.
Extract the ordinary candidate's retuning and duration-retry decisions
into the shared CoordinatedAccuracyCandidate; both chart types use
the same bounds, archive operation and profile cleanup. The affine
loop retains the immutable initial frame across candidate retries,
clones native settings for retuning, and never shortens a prescribed
request for coordinated accuracy. Native solver failure semantics and
ordinary non-coordinated behavior remain unchanged.

Distinguish native local/Horner indices from physical mapped-local and
final-total row indices. Archive the dedicated affine records and
coordinate tag on rejected attempts. Use mapped local charge to
decide if physical-row failures may benefit from native retuning.
For native Horner failures coupled physical allocation can depend on
several native radii. Do not treat a native column as a physical row.
The final physical budget failure has its own PhysicalError reason.
Conservatively clear native proposals at affine transitions rather than
reusing them across unverified frames; retain accepted physical duration
history. No history is published on failure. Specialized original
Procedure, physical bounding, physical-flow-section endpoints, external
conditioning, inclusion and directional continuations are excluded.
Add deterministic injected-radius temporal and same-cap retuning
tests, prescribed failure, duration history transaction checks, and
two successive native QR steps on a real TaylorSeries solver.
Timed matrix, frame-aware history/explicit reconditioning restart,
integrated benchmarking and CI remain open.

### Activity 11b: native affine timed and fixed-parameter validation matrix

At inspection cd30493 passes Ubuntu, macOS and Coverage; Windows and
Sanitizers remain running, Format deferred. Reuse the existing 11a
analytic matrix, without changing its ordinary case, for IDENTITY and
QR on all seven native solvers. Each orientation exercises x'=t+p,
x'=p and x'=t, nonzero start, inherited symbolic radius and independent
physical reach/endpoint limits. Prescribed first step, adaptive
result-based continuation (including fixed parameters) carries the
accepted affine frame. Inspect native radii when retuning is supported,
the local Horner allocation, mapped local contribution, actual physical
total including arithmetic, zero conditioning charge, original domain,
clock/parameter metadata and the analytic state samples. Confirm
native threshold/tolerance proposals remain empty for affine steps
and native solver settings are unchanged. The two nonretunable
backends retain explicit rejection of local retuning requests.

Add a two-dimensional timed translation with sheared initial map,
oppositely correlated inherited generator, non-diagonal initial QR
and a second accepted carried frame. Independently recompute the
outward mapped local radii using the frame consumed by each step and
verify analytic reach/endpoint samples. The scalar matrix alone cannot
test cross-coordinate coupling. Planned additional coverage: 84 scalar
affine steps plus two rotated timed steps. No production changes.
Compilation and functional CI pending; reconditioning transaction
integration, frame-aware history and benchmark remain open.

### Activity 11b: transactional reconditioning before the next step

At inspection 02e47c5 passes Ubuntu, macOS, Coverage and Sanitizers;
Windows is running, Format deferred. Add opt-in step_reconditioned
on the existing controller. Prepare the replacement physical input,
optional affine frame and every supplied auxiliary map on one common
domain. Preserve field, clock, duration, bound and parameter metadata.
For fixed parameters protect the complete legacy state/parameter
prefix, including the preceding state-coordinate axes, to avoid
changing the positions of constant parameters. More general charts
belong to the external conditioning extension. Return no step for a
blocked plan. Disabled and NotRequired run the unchanged request.
For Ready, reset all proposals on a private controller fork and solve
the next step from the new chart. Publish its history only after the
result and transformed maps are assembled. Failed solves preserve
the previous accepted snapshot and retain failed attempt evidence.
Do not modify previously accepted reach maps or advance auxiliary
maps in time: the enclosure owner remains responsible for their
physical evolution. No automatic reconditioning in the usual step.

Regression exercises ordinary and QR timed fixed-parameter continuation
with a shared inherited direction and auxiliary clock radius; blocked
prefix cap, inactive and disabled paths, failed physical bound after
preparation, preservation of old proposals, new chart and clock/parameter
metadata, sample containment, and restart of duration proposals.
Compilation and functional CI pending. Frame-aware prediction transfer
and integrated benchmark remain open.

### Activity 11b: opt-in native predictions across exactly compatible affine frames

At inspection 0ff4183 passes Ubuntu, macOS, Coverage and Sanitizers;
Windows is running, Format deferred. Add predict_compatible_affine,
default false, for an explicit comparison with the existing reset
strategy. Record the actual consumed symbolic affine chart. Publish
native predictions only if the outgoing chart has exactly the same
linear map, strategy, parameter domain, physical generator budget and
graded-trial threshold metadata. Reuse at the next request requires
a carried symbolic frame with that key and the last accepted final
clock. Translation/local bounds may change; a sign change, permutation,
nonidentical rotation or fresh request restarts native proposals.
The caller still resets for changed field/solver/carried policy.
A successful reconditioning resets the entire history. Failed
attempts do not publish a key or proposals.

Share the ordinary Horner predictor's arithmetic using the accepted
native Horner allowances/trial records; never use physical totals as
native-index observations. Native tolerance recovery additionally
checks physical branch margins. All candidate certificates remain
mandatory, even with compatible predictions. Add synthetic unequal
row/column predictor evidence, rejection of incomplete/unaccepted
physical evidence, stable identity continuation with same-cap
retuning only on its first step, fresh request reset and exact-key
mismatch checks. No change to numerical defaults. Compilation,
functional CI and representative performance comparisons pending.

### Activity 11b: guard nullable affine prediction history

The reported Sanitizers run at 98be7f3 fails in the existing
test_coordinated_affine_controller on the first request:
symbolic_flow_step.cpp:891 dereferences a null AffineContinuation.
The mixed logical expression includes nullable frame/history guards
and the exact numeric clock comparison. Replace it with sequential
existence checks using built-in bool operands, then compare the clock,
strategy, symbolic policy and exact frame key separately. This avoids
relying on short-circuit behavior of overloaded numerical logic.
The existing regression already exercises an initial request without
a carried frame, opt-in compatible continuation and a fresh request
with accepted history. Preserve all those assertions and the
transactional history semantics. No changes to budgets, defaults,
retry rules or numerical acceptance. CI pending.

### Activity 11b: integrated LALO20 screening driver

At inspection 52038f5 passes Ubuntu, macOS, Coverage and Sanitizers;
Windows remains running, Format deferred. Extend the existing explicit
symbolic Picard/Series benchmark with --affine-geometry none|identity|qr
and --affine-prediction on|off. Keep the native transformed-function,
native bounding and native endpoint path. Add optional
--maximum-spacial-error and --reconditioning-parameter-cap, using
step_reconditioned before each step, checking its actual accepted
target domain, and terminating explicitly if the plan is blocked.
Without these selectors retain historical commands and settings.
Log accepted and rejected native trial and physical row evidence,
prediction reuse/publication, reconditioning decisions and parameter
dimensions; report the number of committed reconditionings.
No production arithmetic or numerical defaults changed.

Screen first at T=1 W001 on the timed-parametric chart with the 11a
budgets (native 1e-7, both fresh physical totals 2e-7), carried
degree-six threshold 1e-9, generator cap 32 and requested divisor 32.
Compare ordinary, IDENTITY and QR with reconditioning disabled and
affine prediction off, then opt in to compatible prediction. Treat
native tolerance versus physical branch targets distinctly. After this
baseline, choose a spatial trigger and dimension cap using observed
physical carried errors and parameter counts, not arbitrary tuning
to suppress rejected plans. Compare with and without reconditioning
and verify all changed domains and exact elapsed durations. A blocked
plan is an outcome, not successful completion. Use repeated unprofiled
samples for speed claims. Benchmark compilation and screening pending.

### Activity 11b: affine screening and sparse field construction

The first complete timed-parametric LALO20 W001 SERIES matrix at 2c9d4be
reaches T=1 in every geometry, with 8 parameters and 32 carried generators.
Reconditioning and compatible affine prediction are off. Requested
divisor 32, native local limit 1e-7, both fresh physical targets 2e-7,
degree-six carried threshold 1e-9. Single profiled samples:

| Geometry | Steps | Combined s | Local s | Composition s | Final width | Final remainder |
|---|---:|---:|---:|---:|---:|---:|
| none | 48 | 4.540923 | 3.26414 | 1.15794 | 0.090167799282 | 9.6059886128e-6 |
| identity | 48 | 20.148118 | 17.37777 | 2.10260 | 0.090164004440 | 6.7400307802e-6 |
| QR | 142 | 764.553008 | 723.422206 | 38.079804 | 0.090225631084 | 4.5463482301e-5 |

QR is 168 times slower in this sample, with larger accumulated remainder.
The QR profile assigns 723.112919 s to series recurrence, nested within
local attempts; do not sum nested timings as disjoint stages. There are
12 physical reach rejections. Accepted certificate checks report no
budget violations; the logs lack the full affine matrices for independent
reconstruction of mapped contributions. This is not a general conclusion
about QR or an equal-global-accuracy comparison.

Inspect precondition_vector_field: it explicitly builds dense input and
output linear combinations even when the coefficients are exact zeros
or units. Return the original field for the exact identity chart without
translation/signature insertion; bypass inverse and output reconstruction
for a translated identity; omit singleton zeros and simplify singleton
+/-1 in the general chart. Retain all nonsingleton inverse coefficients
as validated bounds, and all time and parameter arguments. No numerical
budget, frame policy, recurrence algorithm or default changes. Add analytic
nonlinear timed/parametric identity and signed sparse orientation checks
alongside existing shear and lifted parameter-only checks. Compilation
and short paired performance measurements pending. Existing
ORIGINAL_PROCEDURE recurrence already avoids the dense transformed field
for autonomous fixed-order SERIES; generalization to timed/parametric
native bounds is the next optimization candidate, not yet implemented.
Add the requested 13a comparative integrator dominance assessment to
the roadmap before repository consolidation.

### Activity 11b: sparse-field follow-up and original Procedure SERIES

The supplied paired follow-up logs (historical selector IDENTITY/identity)
reach exactly T=1 with the same reported final widths, remainders and
accepted step counts as the preceding screening. Single profiled samples:

| Geometry | Steps | Combined s | Local s | Recurrence s | Composition s |
|---|---:|---:|---:|---:|---:|
| IDENTITY | 48 | 5.640307 | 3.284463 | 3.279031 | 2.097285 |
| QR | 142 | 755.834223 | 715.469051 | 715.161570 | 37.363123 |

Relative to the preceding samples the translation time falls 72.0%,
QR falls 1.14%. Native recurrence cost per attempt (56 versus 178)
is 0.05855 s versus 4.01776 s, about 68.6 times greater for QR.
Exact rational parsing of accepted-h and physical certificate records
checks 672 and 1988 physical rows respectively, with no total-target
violations, no undercharge relative to logged mapped-scalar plus output
arithmetic plus conditioning, and exact elapsed horizons. Maximum reach
and endpoint target utilization: 92.2664%/70.2306% translation,
99.9376%/85.0141% QR. QR still has 12 rejected physical reach candidates,
nine accepted steps with retries. Matrices are not logged, so this is not
an independent reconstruction of native-to-physical mapped charges.
These single samples do not establish equal global accuracy or a robust
speedup estimate. No new ordinary reference run was supplied.

Rename the public affine orientation IDENTITY to TRANSLATE (benchmark
selector identity to translate); no alias and no numerical change due
to the rename. Historical journal results retain their original names.
TRANSLATE centres the state, while disabled preconditioning bypasses
the entire affine chart. Do not confuse this with the identity matrix.

Extend the existing fixed-order original-Procedure SERIES recurrence to
absolute-time and fixed-parameter jets. The physical Procedure receives
c+A*y in its state arguments, with unchanged time and parameters. Advance
the clock jet by one and parameter jets by zero, preserving their spatial
derivatives. Keep the validated inverse and physical bounding values;
for native bounding conservatively map the complete certified local box
to physical coordinates. Project the outputs to the state jet before
flow assembly. Use the same native and physical error checks and common
coordinated acceptance/retry transaction. Native direct SERIES supports
both timed and autonomous coordinated paths. External conditioning,
physical bounding/flow-section with the controller and timed Gronwall
remain excluded. The pre-existing autonomous Gronwall fallback retains
its explicit path. Add the original fixed-order solver to the existing
analytic timed/parametric matrix, rotated timed regression and autonomous
controller continuation. Add opt-in LALO20 --affine-evaluation
transformed-function|original-procedure, default unchanged; use
--affine-geometry translate|qr for the paired comparison. Compilation,
functional CI and paired performance validation of the new kernel pending.

### Activity 11b: original Procedure SERIES screening and next comparison

Commit 4868d9f passes Ubuntu, macOS, Windows, Sanitizers and Coverage;
Format remains deferred to repository consolidation. The two supplied
original-Procedure LALO20 W001 timed-parametric logs use exactly the same
reported configuration as the corresponding sparse transformed-function
runs: T=1, cap 1/8, history growth interval 4, generator cap 32, carried
degree-six legacy threshold 1e-9, native target 1e-7, both fresh physical
targets 2e-7, requested divisor 32, two local and two duration retries,
ordinary coordinated prediction on, compatible affine prediction and
local recovery off, and no adaptive reconditioning. One profiled sample
per geometry. Final parameter dimension 8 in all four runs.

| Geometry | Evaluation | Steps | Combined s | Local s | SERIES recurrence s | Composition s | Flow assembly s |
|---|---|---:|---:|---:|---:|---:|---:|
| TRANSLATE | transformed (sparse) | 48 | 5.640307 | 3.284463 | 3.279031 | 2.097285 | 2.398895 |
| TRANSLATE | original | 48 | 6.284593 | 4.059752 | 3.933881 | 2.072966 | 2.362451 |
| QR | transformed (sparse) | 142 | 755.834223 | 715.469051 | 715.161570 | 37.363123 | 143.603775 |
| QR | original | 142 | 253.672087 | 214.035722 | 213.450813 | 37.174997 | 141.801327 |

The original Procedure gives 2.98x observed combined and 3.35x
recurrence speedups for QR; TRANSLATE combined cost rises by 11.42%.
Recurrence calls remain 56 and 178 respectively. Flow assembly is an
inclusive measurement with 104 and 344 calls; its measurements include
nested flow construction, so do not sum it with recurrence or infer an
exclusive assembly fraction without finer instrumentation. QR original
Procedure preparation is only 0.014919 s in the sample. QR remains
55.86x slower than the historical ordinary reference (4.540923 s).
Do not change the default evaluation or draw a general QR conclusion.

Exact rational parsing of all four logs confirms identical ordered
accepted step durations, requested/dispatched caps and retry counts
within each geometry and identical rejected candidate identifiers and
statuses. Both new runs have exact accepted duration sum 1. Check 672
and 1988 accepted physical rows and final native Horner attempts with
zero target violations, all accepted branch flags true and no physical
total below the sum of logged mapped-scalar, output arithmetic and
conditioning charges. TRANSLATE has 48 accepted and no rejected
candidates; QR has 142 accepted and 12 rejected candidates. Maximum
reach/endpoint target utilization is 92.2664%/70.2306% for TRANSLATE and
99.9376%/85.0141% for QR. Maximum absolute differences between matching
physical totals are 4.90e-18 and 7.94e-22 respectively, not bitwise
equivalence. Final maximum widths 0.090164004440 and 0.090225631084,
and endpoint remainders 6.7400307802e-6 and 4.5463482301e-5, agree with
the respective transformed runs at reported precision. Full affine
matrices are absent, preventing independent reconstruction of mapped
charges. This is a fixed-local-budget screening, not an equal-global-
accuracy comparison or a statistically established speedup.

Next use the existing LALO20 taylor-picard selector, independently for
none, translate and qr, with the same explicit coordinated settings,
profile and progress options. Keep affine prediction and reconditioning
off, and the default transformed-function evaluation. This tests whether
the geometry penalty is specific to SERIES or also appears in Picard;
the earlier ordinary SERIES run is not a Picard reference. Do not
change order settings, bounds, tolerances or controller logic to equalize
accepted durations. Follow with compatible affine prediction on/off
and adaptive reconditioning based on observed accumulated spatial error
and parameter counts. A finer exclusive assembly profile is a separate
optimization investigation only if useful. Activity 11b remains open.

Reproduce from the build directory (no new binary required for this
documentation-only update):

```sh
for geometry in none translate qr; do
    ./benchmarks/benchmark_LALO20 \
        --integrator taylor-picard \
        --equation-chart timed-parametric \
        --instance 1 --horizon 1 --max-step 1/8 \
        --policy symbolic --generator-budget 32 \
        --carried-sweeper graded-threshold-1e-9 \
        --sweeper-implementation legacy \
        --coordinated-local-limit 1e-7 \
        --coordinated-reach-total 2e-7 \
        --coordinated-endpoint-total 2e-7 \
        --coordinated-sweep-divisor 32 \
        --coordinated-local-retries 2 --coordinated-step-retries 2 \
        --coordinated-prediction on --coordinated-local-recovery off \
        --affine-geometry "$geometry" --affine-prediction off \
        --step-strategy history --growth-interval 4 \
        --trajectory-samples 1 --profile 1 --progress 2 \
        2>&1 | tee "11b_picard_${geometry}_baseline.log"
done
```

### Activity 11b: Picard geometry screening and timed retry diagnostics

The unrestricted baseline LALO20 W001 timed-parametric Picard logs
use the previous SERIES budgets and geometry settings. NONE and
TRANSLATE complete T=1 with 67 accepted steps each. QR was manually
interrupted after 1706 accepted steps at T=0.19203075994929042
(149.441043679 combined numerical seconds). Its last accepted
duration is 5.90409715446e-5 and the final carried remainder of
this prefix is 1.69852243548e-4. The completed NONE and TRANSLATE
endpoint remainders are 1.4951166866e-5 and 1.2803049634e-5;
their minimum durations are both 8.5018999024e-3. Do not treat
the partial QR trajectory as a completed run or extrapolate its
runtime. A severe duration collapse occurs without corresponding
explicit controller rejections. Neither the bounder's responsibility
nor the numerical kernel's responsibility is established by these
logs alone.

Instrument the shared adaptive timed certification loop using the
existing opt-in affine profiler. Count bounder calls, returned
bounds shorter than the current cap, downward clock rounding,
native FlowTimeStepException and actual internal halvings. Keep
the existing physical reconstruction rejection counts distinct.
The detailed benchmark reports per-request counter differences
outside the numerical timer, and reports aggregate counters at
the end of a completed or budget-limited trajectory. A bounder
reduction count is per call, not the number of internal Euler
contraction iterations. A halving count is not an explicit
coordinated retry count; the same request may include both.
No change to the numerical decision path, tolerance or default.
Add a deterministic timed backend rejection test, a restrictive
bounder case and a disabled-profile comparison. Functional CI
and the short diagnostic rerun remain pending.

Investigate independent bounding and integration coordinates.
The existing autonomous noncoordinated PHYSICAL policy uses a
validated enclosure of the full affine local initial box in
physical coordinates, computes a physical flow bound on the
original field and maps it back through a validated inverse.
Extend this policy to timed/fixed-parameter coordinated requests
only after reviewing the local bound contract and testing the
diagnostic baseline. Preserve the clock and parameter domains;
never replace the full local box by a narrower carried image.
Physical and native interval boxes need not be equally tight:
the extra boxing can worsen the local proof. A more general
affine or weighted-norm bounder is a separate alternative.
No new bounding policy is enabled by this diagnostic commit.

Next rerun the QR Picard prefix with profile=1, progress=2,
max-steps=100 and time-budget=30, redirecting output directly
to a file. Retain all other previous settings. Compare the
per-request counts with the actual durations before choosing
the next bounding experiment. Keep TRANSLATE prediction and
adaptive reconditioning screening pending.

### Activity 11b: isolate the physical-local guard from coordinated branch budgets

Diagnostic commit 5bb8927 passes all five functional workflows
(Ubuntu, macOS, Windows, Sanitizers, Coverage); Format remains deferred.
The supplied QR Picard diagnostic run stops at the 100-step limit:
T=0.095882537788726796, combined numerical time 28.148841916 s,
137 bound calls, 2 returned bound reductions, 7 downward clock
roundings, 6 native backend rejections and 28 internal halvings.
There are 22 legacy physical reach rejections and no physical endpoint
rejections, in addition to 9 explicit coordinated retries. After the
first two steps all internal halvings in this prefix are due to the
legacy reach guard. Bounds take 0.81246842 s, inclusive local attempts
26.183560915 s, reconstruction 0.144418958 s, composition 0.657305836 s,
transition 0.220167622 s. These results identify a dominant mechanism
for internal halvings, not the cost of each rejected candidate or the
cause of every small step throughout the full trajectory.

The old independent physical-local maximum error (1e-7 in this
experiment) is checked on an intermediate reconstructed patch before
the actual coordinated symbolic composition (reach and endpoint fresh
physical targets 2e-7 each). This can reject valid native candidates
before the physical row certificate is computed. In coordinated
symbolic equations only, a configured physical branch target now
supersedes the intermediate legacy physical-local radius guard on
that branch. A branch without a target retains the guard, as do
all noncoordinated paths. Retain native local accuracy inspection,
validated reconstruction and stationary-component proof, exact
duration and supplied physical bound checks, and the same frame
construction and transactional publication. Actual symbolic physical
outputs must pass the complete allocated certificate, including
mapped native radius, Horner and affine arithmetic; transported
history remains separate. This is a deliberate accuracy-contract
change for targeted branches, not a weakening of mathematical
enclosure validity, nor a claim that the intermediate patch meets
the former limit. Existing public configuration documentation now
states the precedence. A failing actual physical target enters
the existing shared coordinated retry path, not an unconditional
acceptance. No bounder or numerical tolerance changes.

Regression cases reuse the analytic radius-controlled solver:
a prescribed candidate exceeding the intermediate legacy cap but
within both explicit targets must succeed; reach-only, endpoint-only
and noncoordinated calls retain the untargeted guards; a stricter
coordinated target rejects. Retain the prior independent local
retuning, physical rejection and analytic containment tests.
Compilation and functional CI of this change pending.

Repeat the exact 100-step/30 numerical-second QR Picard diagnostic
after rebuilding, with the same horizon, caps, local target,
physical targets, prediction and remainder policies. Compare
elapsed time, native failures, coordinated rejections and certified
physical totals; zero legacy physical reach/endpoint rejection
events on fully controlled branches is expected but is not by
itself evidence of a useful speedup. If the prefix improves, assess
completion with a finite resource limit and repeat the SERIES QR
comparison. Do not change the default bounding coordinates based
only on the old partial run. Independent physical bounding remains
a candidate later experiment.

### Activity 11b: independent scalar affine prediction

The controlled-branch guard comparison on LALO20 W001 Picard QR
stops at the numerical time limit after 12 steps, T=0.11335866536598982,
combined time 30.314590457 s. There are 35 bound calls, 2 bound
reductions, 5 clock roundings, 10 native backend failures and 10
internal halvings; no legacy physical reconstruction rejections.
Local attempts take 29.795455502 s, bounds 0.191827254 s. The previous
100-step prefix reached only T=0.095882537788726796 in 28.148841916 s.
The evidence supports removal of the redundant guard, but does not
establish competitive QR performance or long-horizon behavior.
Repeated local retuning remains costly when the native frame changes.

Add opt-in predict_affine_scalar to the common coordinated controller.
The existing predict_compatible_affine retains its exact-frame contract.
The scalar alternative publishes only the accepted uniform numerical
step tolerance across an orientation change within the same continuation
context (strategy, parameter domain, dimensions, carried generator cap
and threshold metadata). It binds the proposal to the outgoing frame
and accepted final time. On consumption require a matching carried
frame, not merely a fresh request at the same clock. Reset on a new
context, reconditioning or transition to nonaffine continuation.
Without exact-frame prediction, do not transfer the sweep threshold,
sweep budget, native Horner columns or previous recovery margin.
Recompute sweep settings using the existing baseline and divisor.
If both options are enabled, exact-frame prediction can retain its
existing full proposal; otherwise only scalar transfer is permitted.
The original solver baseline still bounds the proposal. This is a
heuristic, never a reused numerical certificate. All native and physical
budgets are freshly inspected and retries/history publication remain
transactional. Default off. Independent benchmark selector
--affine-scalar-prediction on/off requires coordinated local prediction
and affine geometry; report reuse and publication separately.

Regression coverage includes the controlled analytic-radius solver
(accepted tolerance reuse, absence of Horner/sweep transfer, fresh
restart and reset) and a coupled analytic SERIES equation with a
nonidentity QR transition and independent containment checks.
No LALO20 or Picard-specific decision logic, coefficients or thresholds
are introduced in the controller. Functional CI pending.

General development criterion: use LALO20 as a diagnostic example,
not as an optimization objective. Implement solver-independent
mechanisms in shared infrastructure whenever the mathematical contract
permits; keep backend-specific numerical algorithms separate. A
general mechanism does not imply a general performance benefit.
Do not enable new production defaults or retire methods until the
diverse comparative assessment in 13a. After the bounded scalar
prediction screening, continue the pending SERIES/TRANSLATE and
adaptive reconditioning validations, then 11c and 11d; avoid
unbounded tuning of this single example.

### Activity 11b: scalar prediction screening results and remaining validation

The supplied Picard QR scalar-prediction run (f4ff145) stops at
the numerical time limit after 17 accepted steps, T=0.15114488715465302
in 31.348693791 combined numerical seconds. All 17 steps publish
scalar proposals; 16 continuations reuse them. Full affine prediction
remains disabled. The two native retunings occur in steps 1 and 2;
the accepted solver tolerance is 5e-8 on step 1 and 2.5e-8 on all
remaining steps (local limit 1e-7). There are 27 bound calls,
2 reductions, 5 downward clock roundings, 8 native failures and 8
internal halvings; zero legacy physical guard failures.
Inclusive local-attempt time is 30.662827293 s, bounds 0.145577124 s,
composition 0.408136707 s, transition 0.050683335 s.
Compared with the preceding guard-only prefix, the exact accepted
durations of the first 12 steps match. At their common T=0.11335866536598982,
combined time decreases from 30.314590457 to 22.821136916 s
(-24.72%), and materialized remainder from 1.8249960005434218e-6 to
1.5226947400748259e-6 (-16.56%). Across the unequal completed prefixes,
advancement per numerical second increases by 28.94%; this is not
a full-horizon speedup. Scalar prefix final remainder is
2.3111373321782480e-6. Exact-rational checks of printed diagnostics:
238 accepted physical totals within their matching targets, all
branch acceptance flags true, totals cover mapped scalar plus
arithmetic plus conditioning and local plus Horner, 238 final
Horner trials within their targets, all accepted native radii
within the configured local limit. Maximum physical utilization
reach 89.3696564%, endpoint 64.2140547%. The logs do not independently
reconstruct all certificates from the affine matrices.
The test-only FloatDP constructor correction bc48c1f passes
Ubuntu and macOS; remaining functional workflows pending at inspection.
Format stays deferred. Do not select scalar prediction as a default
from a single problem/backend experiment.

Next screen the original-Procedure graded-taylor-series QR backend
on the current code, paired scalar off/on with exact-frame prediction
off, identical prior W001 timed-parametric budgets and a 100-step/
30 numerical-second cap. Compare accepted common prefixes as well as
advancement per second; avoid attributing the earlier guard change
to scalar prediction. Then run TRANSLATE full-horizon paired full
prediction off/on (scalar off), keeping original Procedure for SERIES.
Use independent analytic regressions and subsequent reconditioning
screening to assess continuation and history invalidation, not another
round of LALO-specific tuning. Keep physical bounding as a separate
experiment if warranted by broader evidence. No new defaults.

### Activity 11b: paired SERIES QR scalar screening

The paired current-code SERIES QR original-Procedure screening
(scalar off/on, exact-frame prediction off, same W001 timed-parametric
settings and 100-step/30 numerical-second cap) ends at 17/19 accepted
steps, T=0.2116028420165151358/0.2267173307319804154 and
31.107804749/30.808840876 combined seconds. The common first 17
accepted durations and start times match exactly. At their common
horizon the on run takes 28.218119209 s (-9.29%), with materialized
remainder 2.1282583924087106e-6 versus 2.1246330250690448e-6
(+0.17%), 444 endpoint terms, degree four and 32 generators in both.
Advancement per second over the unequal prefixes increases 8.18%.
Both runs have 27 bound calls, one returned reduction, three clock
roundings, six native failures/halvings and zero legacy physical
guard failures. Explicit physical retunings occur twice at step 12
in both runs and twice at step 17 only with scalar off. The accepted
tolerance changes from 1e-7 to 2.5e-8 at step 12; with scalar on it
remains 2.5e-8 thereafter. Scalar on publishes 19 proposals and reuses
18. The off/on total local-attempt times are 29.834405168/29.609343834 s
(27 calls each, unequal horizons), recurrence 29.759086088/29.538264161 s,
composition 0.975181292/0.898150581 s (21 calls each).
Exact rational checks of printed diagnostics find zero violations
across 238/266 accepted physical rows, matching final Horner trials
and native radii. Maximum native radius is 3.0573370712481695e-8
in both; maximum physical reach/endpoint utilization is
96.4196281%/61.7590044% in both. All physical totals cover the
printed mapped scalar, arithmetic and conditioning contributions,
and physical local plus Horner. This verifies consistency of the
recorded charges, not independent reconstruction of the full
enclosure from its affine matrices. Accepted step duration equality
does not imply equal arithmetic or certificates.
The single profiled pair supports benefit across two backend
implementations, not general performance dominance. Keep opt-in.

Next validate full exact-frame prediction in TRANSLATE on both
Picard and original-Procedure SERIES, paired off/on, scalar off,
T=1, same budgets and settings, maximum 100 steps and 30 numerical
seconds as protective limits. Compare complete horizons where
available, actual prediction reuse and accepted quality, not just
runtime. Then evaluate adaptive reconditioning and proceed to 11c/11d.

### Activity 11b: exact-frame TRANSLATE prediction screening

The paired TRANSLATE original-Procedure SERIES runs (full affine
prediction off/on, scalar prediction off) both complete T=1 with
48 accepted steps and exactly matching rational start times and
durations. Numerical runtime is 6.326336085/5.626157665 s (-11.07%),
inclusive local-attempt time 4.079488088/4.052974498 s (56 calls each),
composition 2.093825583/1.422386335 s (-32.07%, 48 calls each).
Native tolerance remains 1e-7 throughout, with zero controller retries
in both runs. Bound calls 56, reductions 4, clock roundings 7 and
native rejections/halvings 8 in both. Full prediction publishes
48 proposals and reuses 47 with prediction enabled. Recorded Horner
attempts are 1134/701, including 672 final accepted rows in each run;
additional trials decline from 462 to 29 (reach 300/19, endpoint
162/10). This identifies a composition benefit distinct from
scalar tolerance reuse. Final materialized remainder is
6.7400307801612769e-6/6.9088434258013365e-6 (+2.50%), maximum final
width 0.090164004440/0.090164286977, polynomial terms 711/710,
degree five, 32 generators and eight parameters in both.
Exact-rational log checks: 672 physical totals and 672 final
Horner trials per run meet matching targets, all branch flags true,
no native radius exceeds 1e-7, and all physical totals cover the
printed mapped scalar plus arithmetic and conditioning, and local
plus Horner. Maximum native radii 9.691174138112896e-8/
9.691177804279887e-8, reach utilization 92.2663574%/85.4552311%,
endpoint 70.2305929%/70.1835706%. These checks concern recorded
charges, not independent reconstruction of full enclosures.
The single profiled pair supports a composition speedup, not
general dominance; retain both modes and unchanged defaults.

Both Picard TRANSLATE invocations stopped before integration:
the supplied common command incorrectly passed --affine-evaluation
original-procedure to taylor-picard, a SERIES-only selector.
Rerun Picard only, omitting that selector (default transformed-function)
and keeping all other settings unchanged. No Picard performance
conclusion can be drawn from the rejected commands.

After the corrected paired Picard runs, proceed to adaptive
reconditioning screening as previously planned.

### Completed Picard TRANSLATE prediction screening

The corrected paired runs both complete T=1 in 67 steps, with identical
exact rational start times and durations. Full prediction off/on:
9.041420673/6.764692499 numerical seconds, 59/2 controller retries,
138/81 bound calls, 12/12 internal halvings and zero legacy physical
rejections. Additional accepted-candidate Horner trials 655/24.
Full prediction reused in 66/66 continuations. Accepted native
proposals off: 43 at 5e-8, 16 at 1e-7, 8 at 2.5e-8; on: first
5e-8 then 66 at 2.5e-8. Final remainder 1.2803049634468877e-5/
1.0880250356226639e-5; width 0.090171565379/0.090169236290;
659/660 terms, degree five, eight parameters. Exact-rational checks
of 938 physical totals and 938 final Horner trials per run find no
budget or printed charge consistency violations. Maximum native
radius 9.912911419354202e-8/9.650380698663085e-8; maximum reach
utilization 89.1795139%/77.6847357%, endpoint 68.3376234%/63.9221798%.
Runtime decreases 25.18%, remainder 15.02%. These are single profiled
runs on one system, not general dominance. Close prediction screening
for 11b; retain both independent opt-in policies and defer defaults
to 13a. Next screen adaptive reconditioning using the same timed
parametric chart and controlled budgets, with TRANSLATE full prediction
and QR scalar prediction; verify committed domain changes, protected
parameter prefix, history invalidation, blocked-plan behavior and
fresh certificates. Choose a diagnostic spatial trigger 2e-6 and cap
64, not production defaults. Compare against corresponding no-
reconditioning baselines; no additional LALO-specific tuning.

### Activity 11b: bounded adaptive reconditioning screening

The supplied Picard TRANSLATE/QR logs use the same timed-parametric
W001 chart and respective full/scalar prediction settings as the
previous baselines, with spatial trigger 2e-6 and total parameter cap
64. Before the first reconditioning all printed controller step,
candidate and materialized endpoint records match the respective
baseline exactly (first 19/16 steps). At that common prefix:
TRANSLATE T=0.30228977430930781267, baseline/reconditioning times
2.586488458/2.539409372 s; QR T=0.14358764279692037835,
26.793574624/26.733909667 s. Single profiled runs do not establish
a speedup from the inactive policy.

Both first reconditionings retain all eight source axes and expose
39 nonzero state-error directions, giving 47 parameters. TRANSLATE
does so at step 20 and QR at step 17. Materialized endpoint remainder
before/after the reconditioning step: TRANSLATE
2.0541464906820295e-6/1.3067754567330780e-7, QR
2.1496316624514122e-6/1.3144986377167100e-7. The reduction transfers
uncertainty into explicit parameters, not removal of physical
uncertainty. These endpoint comparisons also include the ensuing
integration step. Both full/scalar proposals are correctly not reused
on the changed chart and are republished; reuse resumes next step.
Duration history is reset as well; dispatched cap returns to 1/8.
The retained prefix includes the original state and fixed parameter.
Logs report the counts, not the full parameter maps.

TRANSLATE stops with reconditioning-blocked on attempt 34, with
33 accepted steps at T=0.54103974316881453532, combined 8.434902829 s,
remainder 2.0897379999773591e-6, 717 endpoint terms, 47 parameters.
The blocked attempt has zero duration and no published prediction,
and the last accepted endpoint remains the result. QR stops at
the numerical time limit with 18 accepted steps at
T=0.17152080175070272272, 32.108590417 s, remainder
2.8903766158272504e-7, 551 terms, 47 parameters. Local-attempt
inclusive times 4.803886583/31.055840375 s, composition
3.426744918/0.755594872 s; unequal horizons and differing coordinate
strategies, so no direct runtime ranking. Both have 12 native
failures/halvings; bound calls 48/34 and explicit retunings 3/4.
No legacy physical guard rejection.

Exact-rational checks of all accepted durations and printed
certificates: 462/252 physical rows, equal numbers of matching
final Horner rows and native radii, no violations of targets,
native limit or printed charge inequalities. All branch flags true.
Maximum reach utilization 87.5091555%/88.4732979%, endpoint
70.1771145%/64.2140547%; maximum native radius
9.650380698663085e-8 in both. The checks do not reconstruct entire
affine enclosures independently. The logs exercise successful
reconditioning and the blocked policy; preservation of internal
history after a blocked request is covered by code/test contracts,
not inferred from a terminating trajectory alone.

The cap is strict; the spatial limit is a trigger checked before
a step, not an invariant on every subsequent endpoint. Current
symbolic abstraction uses an unlimited intermediate generator policy
and exposes every nonzero shared direction and residual coordinate.
Discarding a parameter may introduce one or more generators, so it
need not reduce the resulting dimension. The deterministic greedy
prefix search has exhausted its candidates in the blocked case;
this does not prove that no alternative certified reconditioning
strategy could fit the cap. A future general constrained generator
reduction or different abstraction strategy would need its own
explicit accuracy/correlation contract; do not silently box, relax
the cap, or tune a LALO-specific heuristic.

For the remaining repeated-reconditioning positive-path check,
repeat TRANSLATE Picard with the same trigger and omit the optional
parameter cap, retaining the 100-step/30 numerical-second limits.
This isolates repeated exposure from the strict-cap negative case.
No production default or numerical algorithm change; record
dimension growth and cost as limitations. Then proceed to 11c
and 11d, with resource/accuracy tradeoffs revisited in 13a.

### Activity 11c: terminology clarification

Use "Correlated initial state, time and parameters" as the activity
title, rather than "External conditioning". The capability concerns
the common parameterization of initial state x0(s), absolute initial
clock t0(s), and constant model parameters p(s). The flow is indexed
by the original parameter s and elapsed time tau, with physical clock
t0(s)+tau. Model parameters remain constant along each trajectory.
This extends the independent fixed-parameter and scalar-clock support
of 11a to correlated maps, not a new class of differential equations
or a numerical preconditioning strategy. Preserve dependencies rather
than replacing the common image by independent intervals in the
carried representation; independent boxes may still be used for
certified local bounding. Distinguish fresh composition error from
inherited uncertainty. Historical references to external conditioning
and current API names retain their existing meaning. Review public
API naming and compatibility as part of 11c implementation; this
terminology change does not rename API symbols or alter numerical code.

### Activity 11b: repeated uncapped reconditioning screening

The supplied Picard TRANSLATE run with full affine prediction and
spatial trigger 2e-6, no parameter cap, completes three reconditionings
and 49 accepted steps at T=0.8287088292673896461337790242396295070648193359375.
The exact rational accepted durations sum to this value and all start
times are contiguous. Reconditioning at steps 20, 34 and 49 retains
all source axes and appends 39 state-error axes each time, so dimension
grows 8 -> 47 -> 86 -> 125. Before/after endpoint materialized remainders:
2.0541464906820295e-6 / 1.3067754567330780e-7;
2.0897379999773591e-6 / 1.1178008629819658e-7;
2.0483420049011158e-6 / 1.2745852973061744e-7.
These comparisons include the subsequent integration step and do not
imply reduction of the underlying physical uncertainty. Final endpoint
has 1170 polynomial terms, degree five, 32 symbolic generators, width
0.089867095273 and 125 parameters. Full prediction is published on
every accepted step; reused on 45, with no reuse on the initial step
or the three reconditioned steps. Ten controller retries: six local
retunings, two physical retunings and two physical shorter-duration
retries. Bound calls 79, reductions 12, clock roundings 19, native
failures/halvings 20, no legacy physical guard failures.

The trajectory terminates at the numerical time limit, but the
limit is checked between accepted steps and is not a hard deadline.
Combined time 208.079556293 s, first 48 steps 23.82005646 s,
last step 184.259499833 s. Composition takes 199.24895754 s
(53 calls, 95.76% of combined time), inclusive local attempts
8.528264289 s (79 calls), bounds 0.01899875 s. Step 49 includes two
native retunings and a physical reach rejection followed by a
shorter-duration accepted candidate. The last-step cost cannot be
assigned exclusively to reconditioning or to one particular trial.
The uncontrolled dimension increase and expensive composition
are a practical limitation, not evidence that the enclosure is invalid.

Exact-rational checks of 686 accepted physical totals, 686 final
Horner trials and 686 native radii find no violations of matching
targets or native 1e-7 limit. All physical branch flags true, all
physical totals cover mapped scalar plus arithmetic and conditioning,
and physical local plus Horner. Maximum native radius
9.650380698663085e-8; maximum reach/endpoint utilization
92.8451323% / 70.1771145%. These are consistency checks of the printed
charges, not independent reconstruction of full affine enclosures.

Close the 11b functional screening: successful repeated exposure,
strict-cap blocking, affine continuation and prediction reset are
exercised. Retain the opt-in policy and document its practical
limitation. Do not select uncapped repeated reconditioning as a default.
A general dimension-constrained, certified generator reduction strategy
with explicit accounting for loss of correlation is a separate
development item; evaluate it with diverse systems in the comparative
phase, rather than tuning to LALO20. Independent physical bounding
remains a separate deferred experiment. Next address 11c, correlated
initial state, time and parameters, before 11d.

### Activity 11c: ordinary coordinated correlated equations

First extend the ordinary physical symbolic equation path, using the
existing with_conditioning request factory and common parameter maps.
Do not resample the clock or model parameters in the carried state.
The existing conditioned field takes independent local bounding axes
for initial absolute clock and model parameters and an elapsed-time
axis; it evaluates the original field at clock plus elapsed time.
Reuse that local chart, and route the local solve, native inspection,
reach/endpoint composition, typed accuracy retries and transactional
publication through the shared ordinary symbolic candidate loop.
Preserve existing noncoordinated behavior. The result remains indexed
by elapsed time, with the original carried parameter domain and no
additional independent clock/parameter axes. Caller advances the
clock map by the accepted duration for continuation. Local duration
configuration and retry cap apply to the elapsed duration.

Supplied scalar map radii are inherited uncertainty, not fresh local
integration error. Native patch join and argument embedding copy
models without numerical substitution; the symbolic argument lift
moves input map radii to independent residuals. Native local and Horner
fresh charges use the existing independent budgets, with inherited
transport outside those totals. Do not silently drop input radii or
charge them again. This stage does not introduce numerical clock-map
updates inside the integrator or claim a certificate for arithmetic
performed by the caller when constructing those maps.

Add an independent analytic x'=t+p regression on Picard and Series,
with x0(s)=s, t0(s)=2+s and p(s)=1-s, both exact and with supplied
independent uniform clock/parameter radii. Verify reach sections,
endpoint, two-step continuation, original domain, elapsed metadata,
and fresh certificates separately from inherited uncertainty.
Keep affine correlated equations, correlated-map reconditioning and
inclusions explicitly unsupported in the coordinated path until their
contracts and tests are implemented. Affine continuation time identity
must not compare successive elapsed clocks as absolute times.
API terminology review remains pending; no public name change in
this first implementation. Functional CI pending.

The first functional CI reports a width check failure in the correlated
regression. The analytic pointwise radius is 2*r*elapsed, but symbolic
partial evaluation preserves the uniform slab remainder. At h=1/32,
r=1/64, the excess width at the midpoint is 1/1024, exactly the old
strict slack, even before fresh errors. Retain the pointwise containment
checks and all fresh certificates; check the upper width using the
accepted step's final elapsed time for inherited uncertainty, including
for a midpoint section. The endpoint remains independently composed.
For this analytic field, d(flow)/dx=1; allow one fresh target per step
and one additional test-only target for section/sample arithmetic, not
as a new controller budget. This is still a stringent cancellation
check, not a resampling allowance. Functional CI of the correction pending.

### Architecture review and sequencing decision

Complete the currently planned 11c and 11d extensions first, preserving
the existing numerical contracts and avoiding speculative architecture
changes. Subsequently undertake a separate common-path refactoring.
The target is one semantic continuation contract for Evolution,
independent of autonomous/timed/parametric/correlated representations,
with one jointly parameterized enclosure of state, clock and constant
parameters (including their dependencies and validated uncertainty).
Evolution must not select a different propagation algorithm or manually
adapt numerical data solely because the integrator uses a different
internal chart, remainder policy or affine strategy. In particular,
clock advancement, persistent parameter maps and reconditioning must
have consistent semantics. A scalar absolute-time section and an
elapsed-time section of a correlated clock are genuinely different
queries; do not identify them or conceal unsupported capabilities.
Equation and inclusion certificates retain their mathematical
distinctions (including fresh input axes and intrinsic uncertainty).
Unify request/result semantics, argument lifting, composition,
orchestration and reconditioning where possible. Retain or introduce
specialized internal execution paths where they preserve the common
contract, have validated equivalence tests and provide measurable
benefits. Do not force augmented time/constant variables into numerical
recurrences or sacrifice existing efficient kernels merely for uniformity.
Add equivalence tests for alternative representations of the same
problem and an Evolution-facing continuation regression. No broad
refactor or API removal is undertaken in this implementation.

### Activity 11c: native affine correlated equations

Extend the existing native physical-budget composition with the same
conditioning argument lift as the ordinary path. The timed numerical
chart uses elapsed time starting at zero and bounds the full initial
clock and parameter ranges; their supplied radii are inherited, not
fresh physical conditioning charges. Use the existing timed native
candidate and bounder, including original Procedure direct SERIES where
configured, then independently compose each reach and endpoint in
physical coordinates and retain the affine continuation. Noncoordinated
conditioned stepping retains its existing behavior. Keep the adaptive,
no supplied bound and native bounding/endpoint restrictions.

Do not compare final elapsed time from the previous step against zero
of the next step as an absolute clock identity. Disable both affine
native-column and scalar prediction publication/reuse for correlated
clock requests until the common continuation contract can carry that
identity. Duration prediction and certified retries remain available.
This conservative restriction does not reset or discard the actual
carried frame. The analytic correlated regression now also exercises
TRANSLATE and QR on Picard and Series, with exact and uncertain maps,
physical row certificates, elapsed metadata, and two-step continuation.
The ordinary regression is retained. Functional CI pending. Correlated
map reconditioning remains the next activity before inclusions.

### Activity 11c: reconditioning correlated clock and parameters

Extend step_reconditioned to include the request-owned native DP clock
and parameter maps in the common plan, following caller-supplied
auxiliary maps. Conservatively protect every axis occurring in their
polynomial expansions, in addition to the caller's mask. This avoids
independent abstraction of a shared dependency. On a Ready decision
expose their independent scalar errors in distinct auxiliary slots
after the state directions; include every slot in the common dimension
cap. No new auxiliary error trigger is imposed on these maps, and no
clock or parameter error is charged to the fresh integration budgets.
A tight cap can therefore block reconditioning rather than silently
remove a protected dependency.

Transform the state, optional affine frame, clock, parameters and
caller auxiliary maps before the private numerical step. Return the
start-clock and constant-parameter maps on the accepted step's domain
in ReconditionedAccuracyStep; the caller advances that clock by the
accepted elapsed duration before continuation. Disabled/NotRequired
return the original maps, ParameterLimitBlocked returns none. Preserve
transactional history publication and restart all proposals only on
successful Ready reconditioning. This does not reconstruct correlations
between previously independent uniform state and clock/parameter
residuals, or change the current caller-owned clock arithmetic.

Add a three-step analytic regression for Picard and Series, ordinary,
TRANSLATE and QR, with independent state, clock and parameter errors.
Check blocked and inactive cases, common domain and distinct slots,
retained parameter dependence, duration restart, analytic containment
and continuation using the returned maps. Functional CI pending.
Next implement coordinated inclusions (11d); defer the common contract
refactoring and naming review until the planned extensions are complete.

### Activity 11d: inclusion backend audit and ordinary first-order coordination

Functional CI for both correlated affine and correlated reconditioning
commits (0bf2d45 and 9f8f30d) passed Ubuntu, macOS, Windows, Sanitizers
and Coverage. Format remains outstanding.

The first-order TaylorMultifunctionIntegrator certifies a velocity box
over the supplied continuation bound and constructs x(s)+tau*v and
x(s)+h*v. Non-singleton mean velocities become fresh independent axes,
not Taylor error radii. The velocity box includes intrinsic uncertainty
and any overestimation of interval field evaluation; the latter is not
a controllable Taylor error. The native local map radius certifies its
numerical Taylor representation, while the subsequent Horner budget
covers fresh polynomial composition. Inherited symbolic remainder
transport is outside this fresh budget. This is not a bound on the
inclusion approximation quality or the width of the velocity box.

Reuse the ordinary coordinated candidate loop for this backend only.
Require a prescribed duration and supplied state bound; no native
retuning or adaptive shortening. Construct local maps on the full
carried perturbation domain. Append the new mean velocity coordinates
after all old parameters, followed by time for reach, preserving the
endpoint's parameter order in every time section. Certify the
independently constructed endpoint. Require the local reach and
endpoint velocity domains to coincide. Carry the symbolic endpoint
through inclusion continuation requests. Reject affine and correlated
first-order inclusion modes, reconditioning of inclusion requests,
and other inclusion backends explicitly at this stage. Timed fixed
parameters retain their ordinary positional contract.

The selected high-order backend is not equivalent to this contract.
InclusionIntegratorImpl computes the approximation error for admissible
time-varying input functions separately, then adds it to the native
flow radius before composing. Piecewise approximations also compose
two numerical stages. A meaningful numerical-only certificate must
retain that provenance before addition and propagate it through all
compositions and time sections; it cannot be recovered by subtracting
the approximation radius from the final mixed patch error. Audit and
implement this separately before supporting coordinated high-order
steps. Keep reach and endpoint methods independent, including their
potentially different fresh input axes. No equation-style tolerance
claim or temporal retry is introduced for that backend.

Regression: constant inclusion x' in [-1,1], two prescribed steps,
independent velocity coordinates per step, conditional analytic
endpoint and reach-section containment, small fresh budgets despite
large intrinsic uncertainty, and explicit rejection of native
retuning. Functional CI pending. Further affine/correlated first-order
and high-order inclusion work remains in 11d.

The first functional run of the first-order regression rejected the
threshold-only default IntegratorBase factory: graded Horner budget
trials require a carried sweeper supporting them. Configure an explicit
native DP Taylor patch factory with GradedPolicySweeper for the positive
case and retain the default configuration as a negative case. This
uses the existing composition contract without changing production
defaults, numerical targets, or analytic checks. CI of the correction
pending.

### Activity 11d: native affine first-order inclusions

The graded-factory correction 05ac8a1 passed Ubuntu, macOS, Coverage
and Sanitizers; Windows was pending at the start of this extension.
Format remains outstanding.

Extend the ordinary first-order symbolic argument lift to native
affine composition. Keep prescribed duration, full local continuation
bound and final physical bound checks. Certify the native Taylor radii
and fresh composition/reconstruction in physical row budgets using
the existing affine composition records, without charging independent
velocity axes or inherited remainder transport. Preserve the actual
absolute start and elapsed-time offset for autonomous steps. Reuse
the timed fixed-parameter local certificate when applicable. Select
the next frame from the physical local transition, but carry the
certified symbolic endpoint, not the independently rounded transition.
The legacy uncoordinated paths and their stationary-row restoration
are unchanged. For the coordinated path, stationarity specialization
is used only to select the frame; no uncertified replacement of the
budgeted output is performed.

Extend the two-step constant inclusion regression to TRANSLATE and QR,
including physical certificate checks, preserved input axes, sections
and frame retention. The field domain is wider than the prescribed
bound to accommodate outward affine geometry widening. This scalar
regression does not test a nontrivial multidimensional rotation;
timed and coupled physical tests remain to be added. Native retuning,
correlated inclusion requests and high-order coordinated inclusion
methods remain unsupported. Functional CI pending.

### Activity 11d: correlated first-order continuation without new carried inputs

Clarify the first-order contract: evaluating the interval-coefficient
multifunction over the continuation box already accounts for all
admissible coefficient values. There is no new model input parameter
for the resulting velocity box. The numerical first-order algorithm
itself remains unchanged.

For coordinated steps, keep the temporary native velocity coordinates
through the existing numerical and physical composition certificates,
then abstract exactly those newly introduced coordinates into the
symbolic output remainder using ReconditioningPlan::abstract_symbolic.
Do not expose that remainder into new coordinates. Keep the original
domain, all previously carried parameters and the reach time. This
conservative abstraction is inclusion uncertainty, not a new
composition-error budget: the reported numerical certificates concern
the representation before abstraction. The reach remainder is uniform
over the slab, so a section may be wider than its exact pointwise
velocity enclosure, including at the initial time. The endpoint remains
independently composed and uses the prescribed duration. The legacy
uncoordinated native maps still expose velocity coordinates; reconcile
their representation explicitly in the common-contract refactoring,
rather than silently changing the existing directional and structured
continuation contracts in this commit.

Enable correlated clock and parameter requests for first-order
coordination, both without preconditioning and with native affine
preconditioning. Reuse ClockedTimedInclusion and the full symbolic
conditioning box, with zero initial elapsed time. The input field box
evaluation can lose clock/parameter cancellation; this is a limitation
of the first-order enclosure, not a new Taylor error. Preserve the
native symbolic endpoint in the conditioned continuation factory.
The clock and parameter maps retain the original carried domain.
No duration retries or local tolerance retuning.

Update the constant inclusion test to check all independent extreme
choices at fixed original initial coordinates, width and fixed domain
over two steps, for none/TRANSLATE/QR. Add a timed correlated analytic
case x'=t+p+u, t0(s)=2+s, p(s)=1-s, |u|<=1/8; verify the analytic
extremes, elapsed metadata, fixed domain and numerical certificates
over two steps. The first-order box need not reproduce the exact
cancellation. Both tests are scalar; a nontrivial multidimensional
rotation regression remains outstanding. Functional CI pending.

### Activity 11d: multidimensional first-order verification and high-order error provenance

Functional CI at bf67617 passed Ubuntu, macOS, Windows, Sanitizers and
Coverage; Format remains outstanding.

Add a two-dimensional timed first-order regression with a sheared initial
map, a genuinely non-diagonal initial QR frame, correlated clock and
parameter maps, and a shared time-varying input. Test two successive
steps with none, TRANSLATE and QR, asymmetric physical row budgets,
native-radius mapping against the actual consumed frame, analytic
containment for independent input choices across steps, fixed carried
domain and elapsed-time sections. Do not require the first-order box
extension to preserve the shared input cancellation. This test checks
the existing implementation rather than changing its numerical method.

For the selected high-order backend, separate the single-stage surrogate
Taylor flow from the input-approximation radius at its source, before
add_errors or composition with the carried state. InclusionLocalApproximation
owns both certificates and indicates whether the approximation is valid
over the whole reach slab or only at its endpoint. The existing
single-stage reach path consumes this payload and merges the errors as
before, preserving its legacy behavior. Piecewise remains on its existing
two-stage path and explicitly rejects the single-stage certificate API.
Do not infer a numerical-only radius by subtracting an input radius
from a mixed Taylor model. Add a source-level regression for all four
single-stage approximations, including an input error larger than the
numerical radius and containment after the legacy merge.

This is preparatory infrastructure, not yet support for coordinated
SelectedParametricMultifunctionIntegrator. Next compose the separated
local certificates with the carried symbolic state, allowing independent
reach and endpoint input domains, and add the approximation uncertainty
outside the fresh numerical budget. Piecewise requires stage-by-stage
certification; timed and affine paths must preserve physical row
provenance. No new numerical backend or input approximation is introduced.
Functional CI pending.

The initial separated-certificate regression used a capped order-eight
TaylorSeriesIntegrator for every approximation. Its sinusoidal surrogate
correctly fails the 1e-8 tolerance (reported native radius about 0.03052).
Retain this as a negative test, then inspect the uncapped certificate
with the same order and sweeper, verifying that the excessive numerical
radius remains numerical and is not moved into the input-approximation
error. The other three single-stage methods retain the strict tolerance.
Check finiteness, nonnegativity and the existing merged-enclosure
containment for all four. This does not change any production tolerance,
method, or acceptance rule. Functional CI pending.

MSVC /W4 /WX rejects the single-stage Piecewise template instantiation with C4702 after the unconditional throw. Put the single-stage implementation in the discarded `else` of the `if constexpr`, preserving rejection of Piecewise and all other numerical behavior. Windows CI pending.

### Activity 11d: autonomous single-stage high-order coordinated inclusion

The Windows fix 273b0d7 passed all functional CI jobs; Format remains
outstanding. Add the first coordinated high-order path for autonomous
prescribed-duration requests without affine preconditioning or native
retuning. Obtain the configured reach and endpoint surrogate flows before
merging input-approximation errors, reusing a single solve for identical
strategies. Compose each branch using its own fresh input axes and the
existing symbolic numerical budget allocation, then add its certified
input-approximation radii independently to the symbolic remainder.
Retain these radii separately in the attempt report, including for
uncontrolled branches. They are not charged as numerical errors.
No model parameters are invented: retained high-order axes are the
coefficients of the selected temporal input approximations. The reach
time index is derived from the reach chart rather than the endpoint
dimension; sections retain the reach chart, not the endpoint chart.
Neither branch is padded with the other's unused input parameters.

Add a two-step regression for x'=u, |u|<=1/8, pairing Zero/Constant
reach with Zero/Constant/Affine endpoints, verifying independent chart
dimensions, preserved carried prefix, analytic enclosure, numerical
budgets and separate input-approximation evidence. Piecewise, timed,
correlated, affine and reconditioned high-order coordination remain
unsupported in this increment. Sinusoidal uses the same single-stage
implementation, but its coordinated accuracy acceptance is not yet
covered by this new regression; the earlier local certificate test
covers its numerical rejection. No local build performed; CI pending.

Build correction: use indexed access to Ariadne Vector<ErrorType> for both input-approximation evidence lists; this vector does not expose range-for iterators. No numerical or certificate semantics change. CI verification pending.

### Activity 11d: method-independent local high-order certificate

Remove the explicit Piecewise rejection from the selected integrator.
The backend now returns the same separated local surrogate certificate
for all input approximation methods. For Piecewise it solves both
half-step surrogate equations, composes the second with the first
endpoint while sharing the same input axes, and keeps the whole-step
input approximation radius separate until after numerical composition.
The controller sees a composed numerical surrogate and checks its
accumulated numerical radius (including stage composition), rather than
assuming the per-stage numerical tolerance is a whole-step tolerance.
The Piecewise source covers only the second half and is endpoint-only;
the existing whole-tube rigor requirement remains independent of the
approximation's identity. No method-specific dispatch in the controller.

Extend the local certificate test to Piecewise, including the second-half
time domain and comparison with the existing merged endpoint, and the
two-step coordinated regression to Piecewise endpoints. Preserve the
strict single-stage numerical checks and the sinusoidal rejection test.
This is a backend-composed certificate, not a per-stage budget allocator;
native retuning, timed/correlated and preconditioned high-order paths
remain future work. At preparation, macOS and Ubuntu on 9bb8824 passed,
other functional workflows were running, and Format remained red.
No local compilation; new CI pending.

### Activity 11d: coordinated timed high-order inclusions

Extend the same high-order numerical certificate to timed fields with
persistent independent constant parameters. Reuse the backend's clock
and parameter lifting (clock'=1, parameter'=0), restrict the initial
clock coordinate to the known start time and project to physical state
rows before coordinated composition. Keep the numerical error from
restriction in the numerical budget and the physical input approximation
error separate. Local charts use [state, fixed parameters, time, fresh
inputs]; composition retains the existing carried state/parameter prefix,
appends only new input axes and places reach time last. No approximation
method-specific controller dispatch. Test two consecutive steps for
x'=t+p+u at a nonzero start, with Zero reach and Constant/Piecewise
endpoints, checking analytic bounds, pointwise fixed-parameter dependence,
chart dimensions and budgets. External clock/parameter conditioning,
affine frames, reconditioning and native retuning remain open. No local
build performed; CI pending.

### Activity 11d: coordinated correlated high-order inclusions

Reuse ClockedTimedInclusion and conditioning_box for correlated
high-order steps, rather than introducing another field-lifting scheme.
The numerical request starts at elapsed time zero, with the initial
clock and fixed parameters in its local conditioning chart. The
original symbolic state remains the carried map; the joined clock
and parameter maps are substituted through flow_arguments, including
their dependencies on original carried coordinates and fresh-input
embedding. Output metadata follows the existing elapsed-time
contract: no separate absolute clock or fixed parameter axis is
introduced. Reach and endpoint retain only their respective fresh
input coordinates. Input approximation errors remain independent
of the numerical accuracy budgets. Test two consecutive steps of
x'=t+p+u, t0(s)=2+s, p(s)=1-s, with Zero reach and Constant/Piecewise
endpoints, exercising pointwise cancellation and shared parameter
domains, old and new input coefficients, elapsed sections and
separate certificates. Preconditioning, inclusion reconditioning
and native retuning remain open. No local compilation; CI pending.

### Activity 11d: high-order native affine preconditioning

Extend the common high-order composition to a native symbolic frame.
Reuse the existing affine inclusion bound certification and controller
transaction for autonomous, timed and correlated requests. Compose
each surrogate with the carried local map, certify numerical error
in physical rows using the same affine allocator as equations, then
map the independent input-approximation remainder to physical space
and add it outside the numerical budget. Report physical input-error
radii separately. Select the next orientation from the fresh numerical
endpoint, and construct the next frame from the accepted physical
symbolic endpoint rather than the independently rounded orientation
patch. Keep separate reach and endpoint input charts. No method-specific
dispatch. Add a genuinely rotated two-state correlated regression with
asymmetric physical targets and nonzero intrinsic errors, for ordinary,
TRANSLATE and QR. Native retuning and inclusion reconditioning remain
open. No local compilation; new CI pending.

### Activity 11d: common inclusion reconditioning

Enable the existing transactional physical symbolic reconditioning path
for both supported inclusion backends, with or without native affine
preconditioning. Preserve prescribed duration and physical bound,
fixed-parameter prefix, protected clock and parameter dependencies, and
common independent error slots. No separate inclusion policy.
Accumulated input-approximation uncertainty belongs to the carried
physical remainder, not a fresh numerical budget. The parameter cap
applies at the reconditioning boundary before integration; high-order
endpoints may append fresh input axes. Returned auxiliary/clock/parameter
maps live on the prepared initial chart; embed them over any new
endpoint axes before continuing, and advance the clock by the accepted
duration. Regression covers blocked, disabled and Ready decisions,
both inclusion backends, ordinary/TRANSLATE/QR, inherited uncertainty,
and pointwise correlated clock/parameter cancellation. No local build;
CI pending.

### Activity 11d: cross-representation semantic regression

Test the same inclusion x'=t+p+u, |u|<=1/8, in three representations:
an autonomous lifted state (x,c), c'=1, c0=t0+p; an explicit-time
field with persistent parameter p; and the same timed field with
external clock and parameter maps on the original joint domain.
Use both inclusion backends, ordinary and QR frames, two prescribed
steps, fixed-parameter endpoint samples and intermediate reach sections.
Check the analytic physical enclosure for every representation, including
the lifted clock row, carried argument counts, elapsed versus absolute
metadata, and the fresh numerical budget in each physical row.
The comparison is semantic, not equality of Taylor coefficients or
enclosure widths: lifting and first-order boxing may lose different
dependencies. For high-order endpoints integrate over all retained
input-coefficient axes when comparing the physical set. No production
algorithm changes. This is a representative regression, not a proof of
equivalence for arbitrary nonlinear systems or all approximation
strategies. Reconditioning has its own preceding transaction regression.
At preparation all functional jobs on a7b173b were green; on 77e4be7
Ubuntu/macOS/Coverage/Sanitizers passed, Windows was still running.
Format remains outstanding. New CI pending; no local build.

### Common-path review: shared coordinated branch allocation

Start the architecture refactoring with the duplicated ordinary and
affine branch allocation in symbolic_flow_step.cpp. Use one internal
overload per numerical coordinate kernel for equations and both
inclusion backends, selecting reach/endpoint allowance, suggestions
and evidence in the shared helper. Uncontrolled branches still use
the same validated composition. Share first-order velocity abstraction
between ordinary and affine paths. Keep the two numerical kernels,
certificate record types, high-order input-error addition, domain
lifting and native solve orchestration unchanged in this increment.
No change to the public API, numerical operations, branch ordering,
retry decisions or tests is intended. Existing branch, reconditioning
and representation-equivalence regressions provide coverage.
At preparation d33cb5e passed Ubuntu, macOS and Sanitizers; Coverage
and Windows were running. Format remains outstanding. New CI pending;
no local build. Next audit: shared local-chart composition and
certificate provenance, then native orchestration and Evolution-facing
contracts; compare performance before eliminating useful specialized
kernels.

### Common-path review: local chart composition

Extract a shared internal compose_local_chart helper for equation,
first-order and high-order symbolic composition. Each caller supplies
its own fresh input domain and optional local time index. Centralize
carried argument lifting, external conditioning, conditional
normalization and composition-domain diagnostics. Keep branch-specific
input-axis validation (including the first-order common velocity
domain), endpoint selection and intrinsic uncertainty handling outside
this helper. Avoid rebuilding an unchanged outer Taylor chart.
High-order branch composition now also uses the existing reach/endpoint
sweeping-stage profiling scopes. No intended change to numerical
certificates or public API. Existing cross-representation regressions
cover the paths; no local compilation, CI pending.


### 2026-12-10 — Resume common-path review at verified functional baseline

At resumption, directional-slabs HEAD 7d3ad6e is 226 commits ahead
and zero behind main (86 changed files). The last five milestones
(a7b173b, 77e4be7, d33cb5e, 9bbf968, 7d3ad6e) passed Ubuntu, macOS,
Windows, Coverage and Sanitizers; Format failed separately on each.
See https://github.com/ariadne-cps/integration/actions?query=branch%3Adirectional-slabs.
The common branch allocator and chart lifting are implemented. The
first-/high-order inclusion paths retain their mathematical distinctions,
including intrinsic input error and different fresh input charts.

The controller design journal now records a source-level certificate
provenance audit and the remaining native-orchestration / Evolution
contract work. In particular, do not introduce inclusion retry or
retuning without defining the transaction lifecycle of intrinsic
input-error evidence. Existing supported inclusion requests remain
prescribed, with a bound and without native retuning. No production
algorithm or API change in this checkpoint; no local build or apply-format.

Benchmark evidence carried forward (not measurements of 7d3ad6e):

- LALO20 W001: bounded TRANSLATE with cap 64 blocked at attempt 34
  (33 accepted steps, T=0.5410397431688145); uncapped TRANSLATE reached
  T=0.8287088292673896 in 49 steps, three reconditionings, 125 axes,
  208.079556293 s combined, 199.24895754 s composition. The last step
  includes retries; its cost is not attributable exclusively to
  reconditioning. All printed accepted charges passed the documented
  consistency checks. See coordinated_accuracy_controller_design.md.
- CVDP at T=2, all six methods: symbolic/128 reduced endpoint remainder
  by 6.70--26.97% with observed mean combined overhead 0.76--3.28%.
  Exponential graded was fastest in that comparison (5.816515336 s
  interval, 6.007285411 s symbolic), not necessarily the most accurate.
  See cvdp_benchmark.md for full settings, metrics and provenance.
- ROBE25-3: the retired redundant-coordinate intra-step experiment
  increased final mass width from 3.5554011957e-9 to 4.1826498931e-9
  at T=1/8 and from 1.5456162905e-8 to 2.0167441495e-8 at T=1.
  The fixed-chart experiment is a separate continuation investigation,
  not an Evolution-ready FunctionPatch. See robe25_benchmark.md and
  exponential_series_integrator_design.md; no new result inferred.

Keep the benchmark-specific journals as the authoritative raw settings
and results. Re-run matched local and composition profiles on the
common-path baseline before attributing any performance change to the
refactor. Proceed incrementally on directional-slabs; no merge to main
or propagation to Evolution in this checkpoint.


### 2026-12-10 — Share numerical certificate inspection

Introduce a borrowed internal view of the existing ordinary and affine
branch certificates, with explicit ordinary acceptance after every
physical total is checked. Share recovery-headroom inspection and native
Horner prediction without collapsing native columns into physical rows.
Reject incomplete evidence, including an affine physical arithmetic
certificate exceeding its target. Keep the existing branch ordering,
separate endpoint, disabled-target behavior, numerical kernels and
retry policy. Intrinsic input error stays separate. Extend semantic
regressions for partial reach/endpoint failure and predictor evidence.
See coordinated_accuracy_controller_design.md. No local compilation,
formatting, dependency changes or benchmark measurement; CI pending.


### 2026-12-10 — Transactional intrinsic input-error evidence

Publish a complete physical high-order input-radius vector only after
the corresponding symbolic branch is assembled. Archive and clear both
vectors on common candidate rejection; distinguish absent evidence from
an exact zero vector. Terminal failures retain the current partial
report. No change to numerical allowances or prescribed inclusion
capabilities. Add a quadratic high-order endpoint failure regression
and exercise archival/reset on the resulting partial report, plus a
synthetic second rejection with both vectors. See the controller design
journal. No local build, apply-format or new benchmark measurement.
Functional CI pending; proceed to native orchestration after validation.


### 2026-12-10 — Share outer native trial state

Ordinary symbolic and affine candidate loops now share an internal
request-local CoordinatedNativeTrials object for initial proposals,
retuned clones, trial settings evidence, and bounded outer retry state.
Keep ordinary unretuned execution on the original solver and affine
execution on a private configuration-stripped clone. Preserve native
bounder retries, duration policies, exception boundaries, chart
construction, numerical kernels and history publication. Test the
common state directly for exhausted, prescribed, minimum-duration and
uncontrolled cases; retain all numerical regressions. See the
controller design journal. No new benchmark, local build or formatting;
functional CI pending. Next: conditioned request/metadata preparation.


### 2026-12-10 — Share conditioned numerical request preparation

Centralize joined clock/parameter chart and numerical box preparation
for ordinary and affine paths. Merge the private conditioned inclusion
entry points while preserving both backend-specific execution paths,
field lifetime, fixed-domain and state-bound checks, elapsed-time
semantics and independent numerical/intrinsic certificates. Simplify
the controller's dispatch without changing supported requests. Extend
cross-representation regressions with clock and parameter domain
rejections before a successful continuation. See controller design.
No public API or numerical kernel change, local compilation, formatting
or new benchmark measurements. Functional CI pending.


### 2026-12-10 — Share native result metadata validation

Use one internal validator for twelve ordinary/coordinated and affine
local result boundaries. Explicit Exact/AtMost contracts distinguish
prescribed local duration from adaptive caps. Compare origin, explicit
time and fixed numerical coordinates before physical composition;
preserve independent patch consistency checks and arbitrary valid slab
partitions/offsets. Retain the autonomous affine short prescribed step
FlowTimeStepException and all existing diagnostics and retry boundaries.
Add direct contract regressions for mismatched metadata and elapsed vs
absolute origins. See the controller design journal. High-order
surrogates unchanged. No public API change, local build, apply-format or
new measured timings; CI pending. Next: shared continuation assembly.


### 2026-12-10 — Share symbolic continuation assembly

Unify symbolic affine result assembly across equations and both
inclusion backends: orientation comes from the existing fresh transition
heuristic, while the next frame carries the certified physical symbolic
endpoint. Preserve transition selection and profiling. Construct the
high-order symbolic result directly with its physical metadata, removing
the redundant intermediate materialization used only for metadata.
The final common ValidatedIntegrationStep construction still validates
all physical maps, coverage and hulls. Extend equivalence regressions
with materialized metadata/bounds and carried frame checks. No public
API or numerical kernel change; no local build, formatting or measured
performance improvement. CI pending. See the controller design journal.


### 2026-12-10 — Close scoped native orchestration refactoring

Reuse the prepared carried state and symbolic flow domain in the
conditioned high-order backend. All high-order callers now explicitly
provide their numerical chart, state and domain; affine uses the native
symbolic domain, not the widened frame box. Share the coordinated affine
inclusion dispatch for autonomous, timed and correlated clocks while
retaining backend-specific mathematical certificates and bound checks.
Extend equivalence and carried-bound failure regressions. No public
API or numerical kernel change. Native orchestration implementation
is complete within the documented scope, pending CI of this increment.
No local compilation, formatting or new benchmark results. Next define
the common continuation contract before Evolution integration; retain
performance regression as a separate validation stage.


### 2026-12-10 — Common continuation contract: endpoint map lifting

Audit Evolution main at 71e75d6, in particular src/continuous_integration.hpp,
src/continuous_integration.cpp and doc/common_integration_interface_design.md.
Evolution already distinguishes STATE and PARAMETERS charts, independently
applies reach/endpoint maps, adds new input axes to each branch, and keeps
box fallback explicitly governed by evolution semantics. Its clocked path
constructs a local elapsed-time field and composes an external argument map.
Hybrid event analysis currently requires one structured reach patch; do not
silently merge slabs or replace the independent endpoint by a reach section.
Do not duplicate the whole ValidatedIntegrationStep in a new wrapper or
move system classification, guards, enclosure constraints or workload policy
into Integration. Evolution remains unchanged in this increment.

Use the existing public ValidatedIntegrationStep as the numerical result and
owner of native symbolic, affine and directional continuation. Add an exact
endpoint_added_parameter_domain operation: verify the caller's complete carried
initial domain is a prefix of the actual endpoint chart, and return only the
independent suffix. Scalar/vector lift_map_to_endpoint_domain preserves existing map
and error dependencies; no embedding operation is needed for an empty suffix.
endpoint_clock_map lifts the caller's absolute start clock and adds the actual
certified duration, not the local final_time (which may be elapsed). Reject
box-only endpoints and incompatible domains rather than reconstructing a map.
Domain equality does not establish provenance: only the caller knows these
maps describe the same carried trajectory. Use the transformed start maps
returned by reconditioning, never the stale pre-plan chart. Existing
with_conditioning(previous, ...) retains native state/frame data.

Add a direct test of the public lifting contract with independent endpoint
axes, nonzero time origin, parameter/clock correlation and invalid prefixes
and box-only results. Use the helpers in the existing two-step conditioned
high-order regression and in ordinary/TRANSLATE/QR inclusion reconditioning;
verify the lifted transformed maps and run a third actual continuation. The
reach domain need not equal the endpoint domain. A future increment should
provide branch-local lifting and elapsed-time normalization for reach maps,
then review controller exposure and Evolution's enclosure integration.
No solver or controller policy changes, no dependency update. At preparation
bfcae08 and 87cdedd passed all five functional workflows; Format failed.
New CI pending; no local build, apply-format or benchmark measurement.


### 2026-12-10 — Clarify declarative continuation API names

Rename the newly introduced public methods before downstream adoption:
advance_clock -> endpoint_clock_map, lift_endpoint_map ->
lift_map_to_endpoint_domain (both overloads), endpoint_parameter_extension ->
endpoint_added_parameter_domain. The clock method returns a map describing
the physical clock at an already certified endpoint; it does not advance
integration, mutate the source or update a controller. Map lifting extends
the argument domain, not the trajectory or time. The domain query returns
the independent suffix, not the entire endpoint chart. Document parameters,
return semantics, preconditions, exceptions, provenance, reconditioning
and non-mutating behavior in Doxygen for every overload. Keep the numerical
contract unchanged; test repeated clock queries and unchanged input and step.
No compatibility aliases for this unadopted branch API; Evolution unchanged.

The macOS build diagnostic for 192255b identified the invalid
FloatDP(1e-8, dp) construction in test_endpoint_continuation_maps.
Commit 7d5fff2 uses FloatDP(ExactDouble(1e-8), dp), retaining the same
binary64 threshold and all semantic assertions. The invoke diagnostic is a
consequence of the malformed test predicate. Ubuntu, macOS and Coverage
passed 7d5fff2; Windows was running. Sanitizers compiled but failed in
the Test stage for both ASan/UBSan and TSan (run 48540781302). The
available connector does not expose the test log, so the cause is not
yet established. Format remains outstanding. Do not treat this as a
validated new baseline or proceed with reach API implementation until
the sanitizer failures have been investigated. No local build,
apply-format or new benchmark measurement.


### 2026-12-10 — Guard endpoint domain validation before projection

The supplied ASan log for 7d5fff2 reports a heap-buffer-overflow in
endpoint_parameter_extension (now endpoint_added_parameter_domain),
called by the existing oversized-prefix rejection test. The mixed native
and validated logical disjunction evaluates the box projection even when
the native dimension check rejects it. This is a production API bug, not
an invalid test. Separate the native dimension guard and compare each
prefix interval only after the guard, then extract the valid suffix.
Use definite equality, not approximate containment. Preserve the existing
exception type and all valid continuation behavior. Retain the original
regression and exercise oversized scalar/vector maps and endpoint clocks,
as well as a mismatched last coordinate of an equal-dimensional prefix.
No change to the numerical kernels or public names. Ubuntu, macOS, Windows
and Coverage passed 7d5fff2; the supplied ASan run passed 18/19 tests,
failing only test_validated_integration_step. The separate TSan failure
has not been diagnosed from its own log. New CI pending; no local build,
apply-format or new benchmark measurement. For subsequent reach APIs,
separate dimension/index/optional guards before validated comparisons.


### 2026-12-10 — Common continuation contract: slab-specific non-time domains

The endpoint prefix safety correction 2842616 passed Ubuntu, macOS,
Coverage and Sanitizers (ASan/UBSan and TSan); Windows was running at
preparation, Format still failed. Extend the public numerical result,
not the solver, with reach_parameter_domain(slab),
reach_added_parameter_domain(slab, carried_domain) and scalar/vector
lift_map_to_reach_parameter_domain(slab, map). The slab index is zero-based
in the existing chronological list. Remove exactly the common numerical
time index from each slab's domain, preserving the remaining order.
Do not require equal slab or endpoint domains. Share exact prefix
validation with the endpoint, retaining the separate native dimension
guard before any interval comparison. Reject absent maps and invalid slab
indices explicitly, before accessing them.

The lifting operations return maps on the non-time domain only. They
are not time sections, full tube clock maps or state-flow compositions.
They preserve independent suffix coordinates without resampling the
original dependencies. The caller establishes provenance on the carried
chart after reconditioning. The separate next increment will define
elapsed-time normalization and a clock map on the full reach domain;
no change to numerical offsets or the existing native reach maps here.
Doxygen specifies arguments, return domain, exceptions and non-mutation.

Extend the existing analytic overlapping-slab regression (late input
coordinate after time) with exact non-time domains, independent suffixes,
scalar/vector lifting, preserved correlation and invalid index, oversized
prefix, wrong interval and box-only cases. Retain all section and endpoint
assertions. No solver changes, dependency updates, local compilation,
apply-format or new benchmark measurement. New CI pending.


### 2026-12-10 — Common continuation contract: native reach clock maps

Add scalar/vector lift_map_to_reach_domain(slab, map) for full native
reach charts, distinct from non-time parameter-domain lifting. Validate
the carried prefix first. Append the independent suffix when the time
coordinate follows the carried axes; use a leading embedding when time
is first, and validated coordinate projection composition for a time
coordinate interior to the carried axes. The last case may add validated
arithmetic remainder; it is not claimed to be an exact coefficient
permutation. Keep the original state patch, coordinate order and slab
partition unchanged. Share checked slab access before any indexing.

Expose reach_elapsed_time_map(slab) on the original full slab domain:
q[time_index] + reach_time_offset() - initial_time(). This normalizes
the value of the time map to elapsed time since the start of the entire
step, not just the slab. It does not construct a new state parameterization.
reach_clock_map(slab, initial_clock) adds that map to the lifted absolute
physical start clock. This is valid for absolute and elapsed numerical
charts and arbitrary valid offsets; a conditioned numerical origin of zero
is not an absolute physical clock. The endpoint remains independent.
All queries are const and documented in Doxygen with domain, provenance,
exceptions and non-mutation. Do not infer the physical clock from the
numerical origin or change the existing reach_sections API.

Extend the heterogeneous overlapping-slab test with full-domain clock
and parameter maps and rejection of an oversized prefix. Add a direct
contract regression for time at each of four positions, zero/nonzero
and full-origin offsets, beginning/middle/end sections, independent fresh
input and a correlated physical clock distinct from numerical origin.
Check physical values, tight correlations and unchanged source domains.
At preparation 2842616 passed all five functional workflows, including
ASan/UBSan and TSan. a2ad742 passed macOS; other functional workflows
running. Format failed. No local compilation, apply-format or benchmark
measurement. New CI pending. Next: check the controller-facing contract.


### 2026-12-10 — Common continuation contract: public numerical controller

Expose CoordinatedIntegrationController through the public module umbrella
and integration/coordinated_integration_controller.hpp. It owns a private
implementation of the existing coordinated accuracy controller, not a
second solver or an alternative policy. Copy construction and assignment
fork accepted history and the current diagnostics; the existing immutable
history snapshots can be shared until a successful publication. No public
native Horner trial records, affine prediction frame identity, or mutable
candidate history. The caller still owns the integrator, field, trajectory,
physical clock and decisions about when to reset history.

Move the single definitions of numerical targets, configuration and typed
CompositionAccuracyExceeded (including its coordinate-system discriminator)
to integration/coordinated_accuracy.hpp. Move the reconditioned-step result
to the public controller header. Internal aliases refer to the same types;
existing experiments, tests and numerical algorithms remain unchanged.
The facade forwards step, step_reconditioned, reset_history and the
non-mutating maximum-duration query. Reconditioning returns START maps;
use the result's reach/endpoint queries on these maps, never advance twice.

Expose last_attempt_summary by value: requested/dispatched/local duration,
whole-step acceptance, number of archived retries, controlled branch
targets and complete certified physical charges, independent intrinsic
input radii. A failed branch can have no complete charge vector; report
the configured target even when ordinary allocation failed before storing
it. A complete branch alone does not establish whole-step acceptance.
Uncontrolled branches are absent, not zero-error certificates. Detailed
rejected candidate records and native suggestions remain internal.
The public exception preserves native versus physical output coordinates.
The summary is built only on query, with no copying of native trial logs.

Add a dedicated CTest executable using the public umbrella only, exercising
the existing analytic radius solver in ordinary and affine execution,
temporal retry, physical certificate summaries, prescribed failure,
independent copied history and a reconditioned continuation with disabled
policy. Existing internal regressions remain intact. Public methods and
contracts are documented in Doxygen. 14d1269 passed all five functional
workflows; Format failed. No changes to Evolution, numerical kernels,
dependencies or benchmark settings. No local build, apply-format or new
benchmark measurements. New functional CI pending. Next review the complete
continuation contract, including public high-order and active reconditioning
consumer regressions, before performance screening and migration.


### 2026-12-10 — Preserve public report lifetimes in test predicates

The supplied macOS diagnostic for 69ff078 identifies three references
returned from temporary attempt summaries by ARIADNE_TESTING_PROVE's
parenthesized decltype(auto) predicate. Store each queried summary in a
named const local before testing its fields, including the initial
negative assertions for consistency. This preserves report-by-value
semantics and every existing assertion, including the fresh query on
the fork after the original controller fails. Do not expose a borrowed
internal report or suppress the compiler warning. No production code,
numerical tolerance, scenario, dependency or benchmark change. New CI
pending; no local build or apply-format.


### 2026-12-10 — Public continuation consumer regression

Extend the public-header-only controller executable with a three-step
conditioned inclusion, using the previously validated analytic field
x' = t + p + u, t_start = 2 + x0, p = 1 - x0 and inherited radius 1/64.
Exercise first-order and high-order (Zero reach, Constant endpoint)
backends in ordinary and QR coordinates. Use the same physical numerical
budgets and prescribed duration as the internal inclusion reconditioning
regression; preserve that regression rather than replacing it. The
consumer test uses public result maps, not private Horner or controller
records or a manually reconstructed continuation chart.

Check complete physical certificates for every reach slab and independent
endpoint, and verify that high-order intrinsic reach radii may exceed
the numerical target without violating the separate fresh-error budget.
First-order intrinsic vectors remain absent. A blocked parameter cap
must publish no accepted step or auxiliary replacements; its diagnostic
is unaccepted and contains no completed numerical branches. An independent
copy retains its earlier accepted report. Then perform active reconditioning
and verify the common target domain of clock, fixed parameters and one
caller-supplied auxiliary coordinate. On the full native reach chart,
check elapsed time, the correlated physical clock plus fixed parameter,
auxiliary lifting and analytic reach containment, including inherited
and input uncertainty. At the endpoint, lift the transformed auxiliary
and parameter maps and obtain the physical clock from the transformed
START clock, using the actual duration. Pass that result and those maps
directly into the third numerical request, keeping the native frame
when configured. No private diagnostic access or fresh-axis reconstruction.

No new public API or solver policy is needed for this consumer scenario.
Scope remains supported prescribed inclusions and supported physical
symbolic frames; not a claim that arbitrary Evolution hybrid/event or
directional continuation is already supported. Public map lifting is
validated, not necessarily a lossless arithmetic transformation.
At preparation the 42706a5 lifetime fix passed Ubuntu and macOS;
Windows, Coverage and Sanitizers were still running; Format failed.
The new test has not yet been executed. No local build, apply-format,
dependency update, Evolution change or new benchmark measurement.
After functional validation, review benchmark baselines and compare
matched configurations before migration. Do not infer a quantitative
performance improvement from the earlier refactoring.


### 2026-12-10 — Common-path performance validation (local only)

Compare 7d3ad6ee5755bb19fe4270c75ed13af8492055b5 (pre-review baseline)
against 0b142c58565468faff1b3ba890e664d66ca33e4a (candidate, 17 commits
ahead). The benchmark sources and direct dependency gitlinks are identical.
The public three-step consumer regression passed Ubuntu, macOS, Windows,
Coverage and Sanitizers. The subsequent Apply format commit is 8491454;
its functional and Format checks are not assumed complete.

Build both revisions separately in Release on the same local machine,
using the same compiler and dependencies, with Python bindings disabled.
Use external local Bash scripts only to launch native C++ benchmark
executables and save their complete reports. No parsing, timing
aggregation, GitHub-hosted benchmark workflow or versioned orchestration
script. Routine functional CI is unchanged.

Actual configurations: LALO20 W001 timed-parametric Taylor Picard,
symbolic/32, graded-threshold-1e-9, legacy sweeper, native limit 1e-7,
reach/endpoint 2e-7, divisor 32, two local and two step retries, carried
prediction on, local recovery and affine scalar prediction off, step cap
1/8 and history growth 4. NONE, TRANSLATE and QR use T=1/8 with affine
prediction off. Reconditioning uses TRANSLATE with affine prediction on,
spatial trigger 2e-6 and cap 64 at T=3/8. CVDP graded-series symbolic/128
and ROBE25 instance 3 graded-series symbolic/32 use T=1/8, history growth
4, and unchanged native tolerance and maximum step defaults.

Each executable performs one warm-up and five measured trajectories,
with native median/min/max/count, at most 10000 steps, profiling and
progress disabled. Run baseline then candidate per case in the first
campaign; reverse this order for QR, reconditioning and ROBE25 in the
second campaign. No concurrent benchmark processes, external timing
aggregation, diagnostic profiling run or machine-dependent numerical
time cutoff. The developer supplied the raw local archives:

- common-path-results.zip (12 reports), SHA-256
  652380bf294df99551fb5baf2e158be01f44228cd86ac7bec43af65728ba2185
- common-path-rerun.zip (6 reports), SHA-256
  090a6e9e8f961a22d5489456a34c2fd7d00401d988cafebc56f3565d347e3d61

Native combined medians in seconds (rounded):

| Case | First baseline | First candidate | Rerun baseline | Rerun candidate | Selected change |
| --- | ---: | ---: | ---: | ---: | ---: |
| LALO20 NONE | 1.228 | 1.241 | - | - | +1.08% |
| LALO20 TRANSLATE | 1.378 | 1.381 | - | - | +0.19% |
| LALO20 QR | 32.601 | 107.378 | 34.875 | 34.648 | -0.65% |
| LALO20 reconditioning | 16.039 | 13.463 | 5.049 | 4.960 | -1.77% |
| CVDP | 9.264 | 9.356 | - | - | +0.99% |
| ROBE25-3 | 1.499 | 4.620 | 1.504 | 1.514 | +0.65% |

The first QR candidate changed from 32.607 to about 108 seconds within
the same process; the first reconditioning candidate varied between
4.744 and 15.867 seconds. The first ROBE25 slowdown affected both local
and composition costs. The reversed-order rerun did not reproduce those
differences: QR ranges were 34.605-35.119 / 33.835-34.723, reconditioning
4.973-5.138 / 4.876-5.042 and ROBE25 1.498-1.513 / 1.487-1.517 seconds
(baseline / candidate). Unstable execution conditions are a plausible
explanation, not an identified cause. Retain the original observations;
use the rerun for the three affected cases, not a pooled median.

All six paired numerical quality reports agree at printed precision,
including the repeated three cases, with successful completion at the
requested horizons. Steps/patches are respectively 7/7, 7/7, 14/14,
23/23, 21/21, 992/992. Reconditioning occurs once at step 20 with 47
final parameters; ROBE25 mass is verified with width 9.9438130063e-8.
The selected timing differences are all within 2%; do not claim a
quantitative speedup or a general performance guarantee. This supports
migration for the reviewed common paths, not a characterization of
inclusion performance or proof of bitwise or mathematical equivalence.
Keep the raw archives local; no new numerical production changes.


### 2026-12-29 — G4e dependency adoption and compatibility baseline

Function-side G4a–G4d was functionally qualified at 7992629 (18/18).
At the maintainer's explicit request, pin the newer Function main
b89ee3fc5fa1ae6cd1fdb60cf2be1960e5a16bc8, whose sole change since that qualified tip is
ss/geo propagation of the Numeric FloatMP performance campaign. The
Function tip's CI is pending, not qualified at entry. The existing
Integration baseline e028f160 was green (18/18). Verified the Foundation
and Build gitlink chains required by CMake remain consistent with Tree;
no unrelated submodule changes. Migrate the profile include to the renamed
function/taylor_composition_evidence.hpp; keep temporary diagnostics.
No replay activated yet, no change to numerical policy or workflows.
Qualify the new Integration dependency baseline before G4e production
adoption. Subsequent Function work on Bernstein is independent; keep this
exact pin until an explicit dependency update. No local builds or timings.


### 2026-12-29 — G4e matched Taylor evidence qualification experiment

The new dependency baseline 1b280b1 is functionally green (18/18).
The maintainer requests evaluating the existing Taylor implementation
before generalizing it. Keep Function pinned and leave production unchanged.
The existing native evidence is not a generic analytic-field evaluation
certificate and its Function qualification does not establish basis-neutral
coverage. Add a standalone Integration benchmark using native physical
Taylor substitution. Compare identical input sequences in A ordinary,
B capture plus ordinary continuation, and C capture plus guarded replay
with ordinary fallback. Include zero reuse, 1/4/16 opportunities, mixed
polynomial-identity misses, degree 2/6 and DP53/MP53/MP128. Time all
required compositions, output construction and evidence destruction;
check captured initial result, exact expansion, native radii, independent
interior enclosure samples and actual hit counts outside timing. Direct CSV
output and rotated median timing; execution exclusively on maintainer's
machine. This measures native substitution, not full Picard trajectories,
not generic analytic evaluation, not budgeted symbolic/interval transport.
Those are distinct subsequent qualifications; no general API, production
activation, speedup or G4 closure claimed. No dependency/workflow changes.


### G4e — Budgeted composition cost discriminator

Add a local matched affine interval/symbolic benchmark with and without actual threshold retries, 0/1/4/16 reuse opportunities and DP53 first, MP53/MP128 secondary. Compare ordinary, capture-only and guarded replay, checking physical reports and output quality. No production activation, Function changes or CI timing. End-to-end DP benefit remains the decision gate before generalization.


### G4e — Scoped affine evidence experiment

Add opt-in candidate composition interception at the common physical allocator for interval and symbolic Taylor states, including scoped corrections. One bounded certificate per policy, with guarded replay and capture on miss; ordinary remains default. Counters distinguish calls, captures, hits and misses. All physical allocation, acceptance and correction attachment remain unchanged. This first increment exposes an internal experiment scope; actual trajectory driver and measurement remain outstanding. No Function or dependency changes. Parent CI 18/18.


### G4e — DP trajectory experiment driver

Add a matched 16-step DP graded Picard trajectory driver for linear and quadratic fields, interval and symbolic affine continuation, with ordinary/capture/replay modes and seven rotated samples. Report actual allocator calls, captures, hits, misses, reach count and endpoint radius. Require complete fixed-duration steps and actual experiment activation. Local execution only; no speedup or generalization claimed.


### G4e — Separate reach and endpoint evidence

After zero hits in the first DP trajectory campaign, retain one certificate per branch and remainder policy. Classify misses as fixed-operand, budget or replay certification rejection. Keep the existing guarded fallback and physical acceptance. This is diagnostic, not production activation. No Function changes.


### G4e — Primary recurrence opportunity measurement

After zero affine replay hits even with separate reach and endpoint slots, measure the actual primary graded Picard recurrence instead. Opt-in timing of field composition (including join), count mandatory/refinement evaluations, unchanged consecutive point inputs and existing fixed-image skips. No replay or approximation of generic fields. DP trajectory driver compares uninstrumented and instrumented runs; unchanged-field time is only an optimistic upper bound, not a predicted speedup. No Function changes or CI timing.


### G4 follow-up — Profile remaining certification costs

Maintainer DP primary recurrence measurements show limited optimistic replay savings (about 1–6.5% on the measured workloads); affine trajectories had no hits. Defer generic replay and basis generalization of evidence. Extend the existing matched common-producer trajectory driver with the existing inclusive affine stage profiler, reporting call counts and times per sample, including auxiliary integrals, defect construction/ranges, Jacobian and point range. Do not sum nested stages or infer exclusive cost. No new numerical algorithm, Function change or CI timing. Use the results to prioritize remaining graded Picard optimization.
