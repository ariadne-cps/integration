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
External conditioning is currently an affine continuation capability:
the new external requests are explicitly rejected when that capability
is disabled, not silently resampled.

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
