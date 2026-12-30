# Coordinated numerical accuracy controller

## Scope and status

This is the living design reference for activity 11 and its extensions.
The [integration interface design journal](integrator_interface_design.md)
records the implementation history, validation evidence and roadmap.
As of `7d3ad6e` (2026-12-10), activities 11a--11d cover the
implemented ordinary, timed/fixed-parameter, correlated-clock, native
affine and first-/high-order inclusion paths, subject to the backend
capabilities and restrictions recorded below. All five functional CI
workflows passed; Format remains outstanding. The common-path review
is in progress. Local accuracy coordination is opt-in and the ordinary
uncontrolled path remains available. Inclusion native retuning and a
common Evolution-facing continuation contract are still open.

## Responsibilities and state

- `CoordinatedAccuracyConfiguration`: independent reach and endpoint
  target vectors, optional native local limit, finite retry limits and
  optional predictors. Configuration is independent of trajectory history.
- `CoordinatedAccuracyHistory`: immutable snapshot of accepted native
  trial proposals, carried threshold suggestions and `AdaptiveStepProposal`.
- `CoordinatedAccuracyAttemptReport`: requested/dispatched/actual durations,
  native trial settings, local patch radii, composition certificates and
  rejected attempts. Partial failure evidence is not an accepted certificate.
- `CoordinatedAccuracyCandidate`: step-local borrowed context with const
  configuration and history and writable attempt evidence.
- `IntegratorBase::with_local_accuracy`: native solver capability that
  creates a private clone, preserving its numerical method, bounds, orders
  and sweeper family. External factories and unsupported backends are
  rejected, not silently replaced.

One controller belongs to one uninterrupted continuation. Copying forks
the history; reset discards the three predictors but retains attempt
diagnostics. Changing field, chart, carried policy or parameterization
requires resetting the history. In a timed continuation, advancing the
same absolute clock does not require reset; changing the clock chart,
field or fixed parameter domain does. The caller owns this reset.
Integration owns numerical decisions;
Function owns certified map arithmetic and Algebra owns sweep primitives.
Evolution will own continuation/event semantics and execute enclosure-wide
reparameterization plans selected by Integration.

## Candidate loop and transaction boundary

The following diagram describes the coordinated path. The historical
Horner-only endpoint experiment was retired in Activity 11.4. Reach slabs are independent
restrictions of the same flow, not successive integration steps. They
are processed before the independently constructed endpoint.

```mermaid
flowchart TD
    A[Request, configuration and accepted history] --> B[Validate supported request and targets]
    B --> C[Select dispatched cap and native proposal with optional bounded recovery]
    C --> D[Prepare immutable carried state and numerical domain]
    D --> E[Native solver or retuned private clone]
    E --> F[Compute validated local flow]
    F --> G{Local control enabled?}
    G -->|No| I[Compose each reach slab independently]
    G -->|Yes| H{All actual local radii within local limit?}
    H -->|Yes| I
    H -->|Typed accuracy failure| R{Local retuning possible?}
    I -->|Success| J[Compose independent endpoint]
    I -->|Typed accuracy failure| R
    J -->|Success| K[Assemble validated result]
    J -->|Typed accuracy failure| R
    R -->|Positive local contribution and retry available| S[Archive failure and tighten native proposal]
    S --> E
    R -->|No| T{Maximum-duration request and shorter valid cap available?}
    T -->|Yes| U[Archive failure and halve actual duration downward]
    U --> E
    T -->|No| V[Propagate failure; preserve accepted history]
    K --> L[Check duration and prepare next history including native headroom]
    L --> M[Publish history and mark attempt accepted]
    B -. Invalid request .-> V
    E -. Unsupported retuning .-> V
    F -. Native solver failure .-> V
    I -. Domain or other failure .-> V
    J -. Domain or other failure .-> V
    K -. Assembly failure .-> V
    L -. Validation or prediction failure .-> V
```

Both retry types rebuild from the same immutable previous state. Local
retuning preserves the current cap, not necessarily the actual duration
chosen by an adaptive native backend. A prescribed-duration request
may retune but must never be shortened. Native solver/domain exceptions
are not caught as generic accuracy failures by this loop. Each retry
counter is bounded for the entire requested step, rather than reset
when the other retry type is used. A temporal retry halves the actual
certified duration downward and must be positive, strictly smaller
than both the actual duration and current cap, and above or equal to
the minimum step. The tightened local proposal is retained on a
temporal retry. History changes only after assembly, duration checks
and successful construction of the replacement snapshot.

## Independent error certificates

For each controlled reach slab or endpoint and output i, let L_i be
the returned native outer Taylor error and B_i the configured total
fresh scalar allowance. If native local control is enabled, inspect
every returned reach and endpoint radius for finiteness, nonnegativity
and L_i <= L_max, irrespective of branch targets. For a controlled
composition branch, require L_i <= B_i and allocate

$$ H_i = \operatorname{rd}_{\downarrow}(B_i-L_i). $$

Function certifies its Horner error C_i <= H_i and Integration independently
checks the upward-rounded total:

$$ \operatorname{rd}_{\uparrow}(L_i+C_i) \le B_i. $$

No budget is shared between slabs or between reach and endpoint. Zero
branch targets are valid exact constraints; an absent target disables
that branch's extra constraint, not validation of its enclosure. The
native local allowance is not added to B_i: the actual L_i is charged
once. Transported inherited symbolic uncertainty is outside the fresh
scalar certificate. These bounds are not global trajectory-error
guarantees and do not yet certify affine output arithmetic or fresh
external conditioning; those require the physical certificates in
Function and the subsequent controller extensions.

## Current heuristics (not certificates)

The initial positive native tolerance is the minimum of the local
limit, the native baseline if configured, half of each positive
controlled branch allowance (downward rounded, ignoring underflow to
zero), and a positive accepted prior proposal when present. The
initial sweep parameter is capped by the baseline, the tolerance divided
by an optional positive integer (default 1024), rounded downward, and
any applicable prior proposal. An absent divisor omits the tolerance-based
cap but retains baseline and prior-history limits. Both paths permit
subsequent bounded retuning; neither relaxes any certificate. Unsupported sweep
retuning modes retain their baseline. A zero composition target is
not converted to a zero native solver tolerance.

On a typed scalar failure, a positive local contribution at the failing
output permits retuning if the configured count allows it and at least
one parameter can be strictly reduced. Halve the native tolerance and
supported sweep parameter downward; keep the tolerance positive, allow
a zero sweep parameter. A Horner failure with zero local contribution
does not trigger native retuning. This is a conservative heuristic,
not a proof of improvement. Native prediction by default reuses accepted
settings without automatic relaxation. Optional recovery requires native
prediction and an accepted step without rejected outer candidates. Every
actual local radius and every controlled fresh branch certificate must
be at most down(3/4 of its own limit), including all reach slabs and the
endpoint. Store this headroom decision in the immutable accepted history.
At the next request, multiply each prior positive tolerance or supported
sweep parameter by 5/4 downward before applying the existing initial
caps. An exact zero sweep parameter remains zero. This never exceeds the
initial tolerance cap, native sweep baseline or configured sweep ratio.
Absent headroom, retain the previous conservative reuse. Failed attempts
cannot publish a new margin decision; forks and reset obey the same
transaction boundary. The factors are heuristics, not certificates or
promises of a cheaper solve. Local recovery is off by default and
LALO20 exposes --coordinated-local-recovery on/off. The carried threshold
predictor is independent and uses accepted Horner evidence. The duration predictor
is optional and bypassed for prescribed steps. These choices must be
evaluated on real backends before numerical defaults are stabilized.

## Validation and evolution of the design

Regression tests cover the ordinary allocation, independent reach/endpoint
certification, mandatory Horner tails, adaptive and prescribed durations,
fork/reset isolation, same-cap local retuning, rejected candidate reports
and accepted-proposal reuse. The native solver capability is tested for
the five Taylor solver classes. The new local controller tests use an
analytic mock with deliberately conservative local radii. A new
`test_coordinated_native_solvers` exercises all five real Taylor solver
classes with simultaneous local/reach/endpoint limits, a deliberately
nonzero mandatory reach Horner tail, a tighter independent endpoint
allowance and inherited uncertainty larger than either fresh budget.
It checks every actual radius and the directed-rounding certificate,
analytic reach/endpoint samples through a prescribed step followed by
an adaptive symbolic continuation, and preservation of both the native
solver and carried sweeper configurations. This regression passed on Ubuntu, macOS and Sanitizers at 8243390;
Windows and Coverage were pending at the recorded check. It is not a
benchmark or evidence of optimal heuristics. The LALO20 harness now
offers a distinct opt-in coordinated mode (see the journal for commands).
The legacy Horner-only endpoint experiment is not numerically equivalent
to the new total fresh endpoint budget and was retired in Activity 11.4a.
Activity 11.4b removes Integration's early-cutoff ablation; Function's
internal arithmetic regression control is independent. No global
performance claim is made.

The first user-provided LALO20-W001 screening log (TaylorPicard, T=1)
contains 17 accepted steps and 238 componentwise certificates, all
independently checked against exact directed rounding. No local,
Horner or controller temporal retry occurred; this validates the
acceptance path and duration history, not the recovery mechanism on
this benchmark. See the journal entry for numerical maxima and the
next stress case. The aggressive native sweep cap and conservative
proposal reuse remain heuristics, not optimized defaults.

Two subsequent user-provided W001 screening logs at T=1 establish
the tighter reach recovery path on TaylorPicard (four extra Horner
evaluations at step 6) and ordinary acceptance on GradedTaylorSeries.
All 672 componentwise certificates in the two logs passed exact
directed-rounding checks. The tightened Picard run retains exactly the
same duration and endpoint numerical records as the initial screening,
with no native retuning or controller duration retry. These runs
support independent branch control, not a claim of optimal tuning.
Real-backend recovery at the outer candidate level was not exercised;
analytic regression coverage remains separate. See the journal.

The subsequent prediction-off and uncontrolled TaylorPicard comparisons
confirm the value of carried threshold history (13 extra Horner
evaluations without prediction versus 4 with prediction, identical
duration and endpoint records). The uncontrolled path is substantially
cheaper but violates the coordinated local and branch limits when
audited against them. Almost all measured incremental cost is in
native local flow construction, not composition. The formerly fixed
1/1024 initial native sweep cap is now configurable for an isolated
sensitivity study before default selection. LALO20 exposes
--coordinated-sweep-divisor (positive integer or native). Do not equate unrestricted baseline
performance with performance at the same certified accuracy.
See the journal for exact checks and quantitative results.

The divisor sensitivity study (128, 32, native against 1024) reached T=1
with 1,092 newly accepted scalar certificates checked by exact arithmetic.
It exercised four successful same-cap native retunings in total and
no controller temporal retry. Divisor 32 was fastest in the single
screening samples, but a retuned tolerance persisted through the rest
of the trajectory. The new opt-in recovery addresses that persistence
without changing acceptance or the default. Its performance and
longer-horizon behavior remain to be established. See the journal.

The subsequent recovery-on screening at T=1 verified 1,106 accepted
component certificates and all 76 inter-step native proposal transitions
using exact directed rounding. Recovery does not consistently improve
cost: with divisor 32 a speculative increase causes another rejection
and the subsequent halving leaves a tighter proposal than the pre-growth
value. Retain recovery off by default. This is a heuristic limitation,
not a certificate failure. A longer-horizon equal-budget comparison
should precede further tuning or selection of numerical defaults. See
the journal.

The equal-budget T=20 Picard campaign completes the ordinary numerical
screening: 844 accepted steps and 11,816 component certificates across
1024/off, 32/off and 32/on, checked by exact rational arithmetic.
Divisor 32/off reduces measured cost by 44.24% relative to 1024/off,
with a larger carried remainder but only 1.80% larger final x4 width.
Recovery on adds five local retunings and increases both measured time
and final remainder relative to 32/off. Retain recovery off; use 32/off
as the preferred explicit LALO20 Picard configuration, not a universal
default inferred from one system and single timing samples. Preserve the
current default until broader evidence supports a change. The ordinary
controller's certificates and history semantics are established; proceed
to explicit ownership and retirement of the legacy numerical scopes
(Activity 11.4), then extend the same architecture to other chart types.
No additional heuristic tuning is required before these extensions.

Activity 11.4 retires the endpoint-only numerical scope and its
benchmark selectors. The former --endpoint-composition-budget meant
Horner error alone; --coordinated-endpoint-total includes the native
outer radius and is deliberately not an alias. Historical experiments
remain reproducible from the archived revisions and commands. Ordinary
uncontrolled composition has no numerical scope. Only the explicit
controller can perform accuracy-driven local or temporal retries.
Component attempt records remain available for diagnostics. Profiling
does not select numerical policy.

Activity 11.4b removes Integration's early-cutoff experiment and its
benchmark selector. Local flow and carried composition now both use
Function's production arithmetic without an Integration-owned numerical
scope. Early-cutoff charge and pair diagnostics remain available, and
Function retains its own internal on/off regression oracle. Neither the
coordinated acceptance certificates nor the default numerical policy
change. Historical ablations remain reproducible at their original
revisions; the former --early-cutoff selector is no longer accepted.

Activity 11a uses the same candidate loop for timed equations and
parameter-only fields lifted by the request into the timed chart.
Fixed parameters remain original-domain coordinates, not new independent
choices at each step. Each slab lifts the carried polynomial and remainder
into its native argument ordering (time before or after parameters);
endpoint lifting appends parameters without time. The common output
chart appends time to the original domain and preserves the native
absolute/elapsed offset. Before scalar certification or retries, verify
local initial time, explicit-time flag, constant parameter domain and
duration against the dispatched numerical request. Metadata failures
are not accuracy failures. The same independent scalar budgets and
transaction semantics apply. Backend capabilities, including native
retuning, remain unchanged; no new affine or conditioning support.
Analytic real TaylorSeries and synthetic two-slab regressions passed
all five functional workflows at c8373b0. The expanded regression matrix
covers the five retunable Taylor backends and the two native posterior/
exponential backends with composition control only. Local retuning on
the latter remains explicitly unsupported. The parameterized matrix
passed Ubuntu, macOS, Sanitizers and Coverage at 4185631, with Windows
still running at inspection. The same matrix now also exercises timed
equations with an empty fixed-parameter domain and result-based adaptive
continuation. All five functional workflows passed at 3f3bc3a.
Representative performance validation uses opt-in rate-scaled LALO20
timed and fixed-parameter variants with the original nonlinear state
field, a nonzero initial clock and the same ordinary certificate
telemetry. See the journal for commands and screening design. The initial timed-parametric Picard run exposed a structural-coordinate
lifting defect for arbitrary binary64 time intervals. Where an exact
independent axis would otherwise introduce a spurious physical rounding
remainder, compose in that axis's identical normalized chart, retaining
the stored outer polynomial and error. The same applies to fixed
parameter coordinates; genuine uncertain maps remain unchanged. Strict
domain and scalar budget checks are preserved. See the journal for the
failure and regression. All five functional workflows pass at 1011e9e.
The completed rate-scaled screening contains eight coordinated runs,
353 accepted steps and 4,942 scalar certificates checked by exact
rational arithmetic, with no budget violations and exact elapsed
horizons. Both backends pass each of the three chart variants. The
uncontrolled Picard reference reaches the same horizon but exceeds
reference total limits on 232 of 265 steps. Prediction is beneficial
in the combined Picard chart; divisor 32 remains an explicit screening
choice, not a universal default. See the journal for numerical results
and timing limitations. Activity 11a is functionally complete; proceed
to 11b without further heuristic tuning. Repeated unprofiled timing
measurements remain future performance characterization, not a gate
for the next architectural extension.

Activity 11b begins with a separate immutable ReconditioningPlan for
native DP Taylor maps. It has one source domain, sorted retained and
discarded axes, a protection mask at construction, and a common appended
unit-error domain. It delegates term abstraction and error exposure to
Function's existing certified primitives; state, time, dwell, parameter
and constraint maps can use the same plan with independent error slots
or retain their uniform errors. Projection of the reduced domain retains
the original restrictions on surviving axes. The caller must protect
all fixed-parameter dependencies and assign distinct error slots across
the complete enclosure. This is a conservative enlargement, not a
correlation-preserving invertible transformation on discarded axes.
An independent opt-in AdaptiveReconditioningPolicy now decides on an
ordinary physical DP Taylor state using the maximum accumulated uniform
coordinate error and an optional total parameter cap. The spatial
threshold is a strict trigger, not a global accuracy or width bound.
Neither clock/dwell errors nor new-step certificates enter it. If needed,
rank unprotected axes by maximum certified single-axis abstraction
radius, then recompute joint abstraction and required nonzero error
slots for each selected prefix. Ties use source order. The cap counts
both retained and appended axes; failure to fit the selected prefix
returns ParameterLimitBlocked (no plan), not a silent cap violation.
Disabled and NotRequired also carry no plan. This is a deterministic
heuristic, not a proof of optimality or impossibility over all subsets.
The complete enclosure caller applies the plan and protects fixed
dependencies. The symbolic overload uses the centered physical
remainder radius (sum of absolute generator entries and residual radius,
rounded outward), not the known centre. Discarded normalized monomials
are abstracted jointly using Function's symbolic discard_terms, under an
unlimited temporary generator policy to prevent premature compression.
The retained polynomial is then projected, and each nonzero generator
is exposed as one shared unit parameter, followed by independent
residual axes. The original generator budget is restored after exposure;
the centre remains in the remainder. The dimension cap counts all
these directions, and failure to fit the chosen prefix returns a blocked
decision, never implicit boxing. Ordinary and symbolic decisions share
the same ranking and cap loop. ReconditioningAuxiliaryMap extends that
loop to any ordinary scalar map of the same enclosure. An auxiliary map
can request exposure and independently specify a strict uniform-error
trigger; a trigger requires exposure. No auxiliary tolerance inherits
the state's spatial threshold. Rank discarded axes using only state
radii (different maps can have different physical units), but count
all requested post-abstraction nonzero auxiliary errors in the common
cap at every prefix. State slots or shared symbolic directions occupy
the first appended coordinates; auxiliary slots follow in caller
order. Maps not requesting exposure retain their certified uniform
errors. Fixed parameter dependencies remain protected by the caller's
mask; vector-valued auxiliary maps can be supplied componentwise.
The complete enclosure owner applies the same plan and allocated slots
to every map and the reduced domain. prepare_reconditioning now
provides an explicit physical-endpoint preparation boundary for ordinary
and symbolic states, optionally constructing a new TRANSLATE or QR
AffineContinuation on the replacement domain. Selection and abstraction
are performed before orientation, on the accepted physical state, never
on the old normalized map. For symbolic states choose the orientation
from the new polynomial and construct the frame from the native
symbolic replacement. Neither inactive nor blocked decisions return
replacement maps or a frame. The caller commits the complete enclosure
change atomically and invalidates the old frame and accepted predictions.
Ordinary stepping and solver configuration defaults are unchanged.
The generic affine flow API can consume the prepared frame. Fixed
parameter positions in a changed domain must be handled through the
transformed conditioning maps rather than assumed to retain a legacy
state/parameter prefix. Integrated controller reset remains subsequent 11b work.
The affine composition candidate now allocates native Horner allowances
from physical row targets. Reserve the upward mapped native radius
sum_j |A_ij| e_j, then allocate half the downward residual divided by
max(1,sum_j |A_ij|) to each affected native output, taking the minimum
over its rows (and the maximum physical target as an initial ceiling).
This is a conservative proposal, not an optimal allocation. Function's
compose_affine_with_budget returns the actual mapped combined scalar
error, output arithmetic including translation, and inherited transport
separately. Check every actual fresh physical total against its target;
the transported remainder is not charged again. The affine branch
record is separate from ordinary scalar evidence; a completed numerical
certificate is not an accepted budget certificate until all rows pass.
Independent reach slabs and native endpoint are supported, with optional
uncontrolled branches. The controller dispatches native affine autonomous and timed equation
requests to the existing common affine orchestration. The same
CoordinatedAccuracyCandidate owns ordinary and affine retuning and
shorter-duration retry decisions; native bounds/physical-local tolerance
failures retain the existing numerical solver semantics. Prescribed
requests cannot take a shorter coordinated retry. The accepted and
rejected affine evidence remains distinct from ordinary scalar records;
failures explicitly distinguish native columns and physical rows.
A mapped local failure or final physical failure can retune only if
its row has positive mapped local charge; a native Horner failure can
retune when positive native charge may release a coupled allowance.
Do not feed physical rows into native-index predictors. By default clear
native threshold and tolerance proposals on affine transitions.
Opt-in predict_compatible_affine uses accepted native Horner columns
and independently inspected native local radii. Publish only if the
consumed and outgoing symbolic frames have identical linear entries,
strategy, parameter domain, physical generator policy and graded-trial
threshold metadata. Reuse requires a carried compatible frame at the
previous accepted final time. Establish presence of the request frame
and history before any numerical clock comparison; do not rely on mixed
overloaded logical expressions to guard nullable objects.
Translation and local bounds may change;
the proposals are heuristic and all certificates are recomputed. No
permutation, sign change, approximate rotation or fresh request is
treated as a compatible continuation. Native recovery also checks
the actual physical totals against their margins. Physical duration
history is still published only on full acceptance.
An explicit step_reconditioned operation prepares the physical input
and all supplied auxiliary maps before the next step, retaining the
old result and its reach certificates unchanged. A Ready plan replaces
the carried chart and optional affine frame on a private request and
resets all native and duration proposals on a private controller fork.
Only after successful step assembly are the fork's accepted history and
the transformed maps published. Failure preserves the previous accepted
history, while a blocked plan returns no step. Disabled and NotRequired
use the unchanged request and existing history. For fixed-parameter
equations protect the entire positional state/parameter prefix; more
general remapping needs the external-conditioning contract. Auxiliary
maps returned by this operation describe the reconditioned input domain,
not automatically advanced clock, dwell or constraint values. The
ordinary step API and numerical defaults remain unchanged. Exact-frame
prediction transfer is opt-in; performance validation remains open. External conditioning, specialized
original-Procedure kernels, physical bounding and physical-flow-section
certificates are explicitly unsupported by this controller extension.
The native timed validation matrix reuses the ordinary analytic oracles
for x'=t+p, x'=p and x'=t under both IDENTITY and QR, with prescribed
then result-based adaptive continuation across all seven native
backends. Local retuning is requested only for the five supporting it.
Check every physical branch certificate separately from the native
radii, unchanged time and parameter metadata, original domain,
inherited error containment and cleared affine native proposals.
A two-dimensional sheared initial state with timed translation tests
non-diagonal QR mapping, independently recomputes physical local
charges and checks the subsequent carried frame. Scalar QR alone is
not evidence of cross-coordinate coupling. Matrix CI is pending.

Future changes to this controller must update this reference, including
the Mermaid control flow and certificate definitions when their contracts
change. Keep commit-specific CI and benchmark evidence in the journal.
The extensions in 11a--11d should reuse the same transaction and retry
architecture, not introduce independent controllers per chart type.

The 11b LALO20 driver now exposes the native affine geometry, opt-in
compatible prediction and separate adaptive reconditioning policy.
It reports native trials and physical row certificates separately,
tracks the committed parameter domain and explicitly stops on blocked
plans. Historical selectors retain their defaults. See the journal
for the staged screening protocol; benchmark compilation and results
remain pending.

The first integrated LALO20 SERIES matrix shows a severe observed cost
increase for QR (764.55 s versus 4.54 s ordinary), predominantly inside
the local series recurrence, despite meeting accepted branch targets.
Simplify exact structural affine coefficients in field construction,
including the translated identity path. Preserve validated interval
inverse entries, time/parameter signatures and all certification.
Benchmark and CI validation of this change remain pending; do not
infer a general QR performance conclusion or change defaults.

The affine orientation formerly named IDENTITY is now TRANSLATE:
centring without rotation, not the identity affine transformation.
Original-Procedure fixed-order direct SERIES may use the common native
coordinated path for autonomous and timed/fixed-parameter equations.
Time and parameter jets are retained and advanced independently of the
state transformation; the certified native flow box is mapped outward
for physical Procedure range evaluation. No new tolerance or controller
is introduced. Unsupported external conditioning and nonnative controller
geometry remain rejected. See the interface journal for the paired sparse
field screening and pending tests of the new kernel.

At 4868d9f the five functional workflows pass, including Sanitizers.
The original-Procedure SERIES extension is validated by the fixed-order
analytic tests and the supplied LALO20 pair: every accepted physical
row and final native Horner attempt respects its target, exact elapsed
duration is 1, and each geometry retains its prior accepted step and retry
sequence. The earlier exclusion of original-Procedure kernels applies
to the pre-extension state; the supported direct fixed-order native
SERIES case is now an exception. See the interface journal for detailed
results, limits of the certificate audit and the next Picard geometry
screening. No controller contract or numerical default changes here.

The unrestricted Picard QR experiment reaches only T=0.19203
after 1706 accepted steps before manual interruption, unlike
NONE and TRANSLATE (67 steps to T=1). See the interface journal.
Add opt-in timed bounder, clock rounding, native backend rejection
and internal halving counters to separate the shared timed
certification loop from the coordinated composition retry logic.
The existing physical reconstruction rejection counters remain
distinct. Detailed per-request deltas are emitted outside the
numerical timer. No changes to the controller decision policy.
Physical-coordinate bounding remains unsupported in the coordinated
timed path; generalizing the existing autonomous PHYSICAL policy
is a candidate experiment, not yet implemented.

The QR Picard diagnostic prefix identifies 22 legacy physical reach
rejections versus 6 native backend failures, accounting for all 28
internal halvings in the observed 100 accepted steps. Only two
bounder calls reduce their input cap. The preexisting physical-local
patch tolerance is independent of the coordinated physical row
targets and can preempt evaluation of the actual symbolic output.

For a coordinated symbolic affine equation, an explicit reach or
endpoint target now supersedes the legacy intermediate physical-local
radius guard on that branch only. Untargeted branches and all
noncoordinated paths retain that guard. The native local allowance,
validated intermediate geometry, stationary proof, actual allocated
physical fresh-error certificate and transactional retry/publication
are unchanged. No new accuracy guarantee for the intermediate
patch is implied. See the interface journal for regression cases
and the bounded repeat experiment. CI of the precedence change is
pending.

Add independent opt-in predict_affine_scalar: an accepted uniform
solver tolerance may survive a change of orientation between input
and outgoing affine frames in the same continuation context.
The history is still keyed to the exact outgoing frame and final
time on consumption. Scalar-only transfer excludes native Horner
columns, sweeping proposals and recovery margins. Same-frame full
prediction remains independently configurable. Fresh requests,
context changes and reconditioning reset proposals as before.
The existing local and physical certificates and bounded retry
policy apply to every candidate. No solver-specific or problem-specific
heuristic is introduced. Defaults remain unchanged. Separate
publication/reuse diagnostics and analytic regressions are added;
see the interface journal for the benchmark and general validation
criterion.

Scalar QR Picard screening f4ff145: 16/16 continuations reuse scalar
proposal; two local retunings total, none after step 2. At the common
12-step horizon of the guard-only comparison, numerical time decreases
24.72% and endpoint remainder 16.56%. All 238 printed accepted physical
and final Horner certificates pass exact-rational consistency checks
against their targets; accepted native radii also respect the local
limit. This is a bounded single-example performance observation,
not general dominance or evidence for a new default. Test constructor
correction bc48c1f passes Ubuntu and macOS. Next paired SERIES QR and
TRANSLATE experiments must use the current code for both variants.

### Paired SERIES QR scalar screening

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


### Exact-frame TRANSLATE prediction screening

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


### Common-path review: certificate provenance and verified baseline

Resume from 7d3ad6e (2026-12-10). Ubuntu, macOS, Windows, Coverage
and Sanitizers all completed successfully on this commit and each of
9bbf968, d33cb5e, 77e4be7 and a7b173b. Format failed on all five.
See https://github.com/ariadne-cps/integration/actions?query=branch%3Adirectional-slabs.
No local build, apply-format or new benchmark measurement was performed.

Source audit of symbolic_flow_step.cpp, coordinated_accuracy_allocation.hpp,
coordinated_symbolic_composition.hpp and coordinated_accuracy_controller.hpp:

- Ordinary controlled composition records upward-rounded local plus
  Horner errors in physical output rows. Affine composition records
  native column proposals separately from independently certified
  physical row totals, including output arithmetic. Keep the two
  numerical kernels and record types distinct; an affine native failure
  index is not a physical row index.
- A reach slab has an independent allowance and record; the endpoint
  is independently certified. Missing branch targets do not mean zero
  uncertainty. Uncontrolled validated composition creates no budget record.
- Inherited remainder and the supplied clock/constant-parameter maps
  belong to the carried enclosure, not a new local solver charge.
  First-order inclusion abstracts its common fresh velocity axes after
  composition; high-order reach and endpoint can have different fresh
  input domains. The high-order intrinsic approximation radii are added
  after numerical composition (mapped through the affine frame when
  present). The reported physical input-error radii are separate from
  the numerical allowance; neither is a global trajectory error bound.
- The controller currently requires prescribed duration, supplied bound
  and no native retuning for either inclusion backend. The high-order
  evidence vectors are candidate-local and reset at the start of step;
  reject_step archives numerical records but does not archive or clear
  these input-error vectors. This is not a demonstrated current retry
  defect under the supported high-order restrictions. Before enabling
  inclusion retries, define their partial-evidence lifecycle explicitly
  and test rejection after successful reach composition followed by
  endpoint rejection. Do not silently reuse or append stale radii.
- Accepted history remains transactional. Retain the distinction between
  elapsed sections and absolute-time sections; correlated clocks still
  disable native affine proposal transfer. A common Evolution-facing
  contract must not erase these distinctions or the independent endpoint.

Next implementation increment: audit native solve/continuation orchestration
and define a shared branch-evidence access contract (coordinate system,
branch role, completion status, numerical charge, intrinsic input error).
Prefer a small internal read-only abstraction with semantic regression
coverage before changing retry decisions or exposing a new public API.
Test partial failure, zero and absent targets, multiple reach slabs and
rotated affine rows. Then exercise the common continuation contract with
state, clock and parameter maps across multiple accepted steps and
reconditioning. Do not replace efficient specialized numerical kernels
without measured benefit.

Performance baseline: retain the existing LALO20 W001 timed-parametric
screening and the CVDP/ROBE25 benchmark records. No measurement of the
latest common-path refactors is available. The uncapped LALO20 TRANSLATE
run demonstrates a dimension/cost problem (8 -> 47 -> 86 -> 125 axes,
208.079556293 s total; 199.24895754 s composition), not an invalid
certificate. Do not default to uncapped repeated reconditioning. Use
matched settings, accepted horizons, certificate checks and separate
local/composition timings when measuring subsequent refactors.


### Common-path review: shared numerical certificate view

Introduce an internal borrowed CompositionCertificateView for ordinary
and affine controlled branch records. The view exposes physical target
and total vectors separately from native local radii, Horner allowances
and trial evidence. Ordinary records now explicitly mark acceptance
only after the full upward-rounded scalar sum has been checked. An
empty or rejected record is not a complete certificate; in particular,
Function's affine physical_certified alone does not imply acceptance.
The reach/endpoint role remains encoded by the ordered reach records
and optional endpoint record, and absent targets still create no record.

Use the common view for local recovery headroom and threshold prediction.
Prediction checks complete physical totals but continues to predict only
native Horner columns. Preserve the existing headroom factors, proposal
formulas, arithmetic kernels, duration and retry decisions for valid
records. No public API change or new allocation in the view. Intrinsic
input approximation and inherited uncertainty remain outside the view;
the rejected-attempt lifecycle of intrinsic evidence is a separate task.

Extend the existing analytic multi-slab tests to distinguish accepted
and rejected reach/endpoint records, including affine output arithmetic
failure after Function has supplied its certificate. Extend the predictor
fixture with a complete ordinary record, explicit rejection and an
out-of-budget physical total; retain the distinct two-row/one-column
affine regression. Existing zero-target and disabled-branch tests remain.
At preparation 2bc2f26 passed Ubuntu and macOS, with other functional
workflows still running; Format failed. No local build, apply-format or
new measured timings. Functional CI pending for this increment.


### Common-path review: intrinsic input-error evidence transaction

Keep the two physical input-approximation radius vectors separate from
ordinary and affine numerical records, native proposals, and inherited
uncertainty. A high-order branch publishes its entire radius vector only
after the corresponding symbolic state with the added intrinsic
remainder has been constructed. Replace the vector rather than append.
An empty vector means no completed input-error evidence; a populated
zero vector means a completed exact input-error certificate. These
vectors do not imply acceptance of the complete integration step.

Archive both vectors along with numerical records in reject_step, then
clear the current vectors. A terminal failure retains its partial report
as before, and the next requested step starts with empty evidence. No
changes to accepted history publication, numerical budgets, arithmetic,
input charts, or the prescribed inclusion duration/no-native-retuning
restrictions. This resolves the lifecycle issue identified in the
baseline audit without enabling inclusion retries.

Add a real high-order regression with x'=y^2+u, y'=0, Zero approximation
on both branches and a degree-one carried polynomial. Uncontrolled
reach assembly must succeed and retain nonzero input radius, while the
zero-budget endpoint rejects the quadratic dependence. Repeat the
prescribed request to check independent evidence, then exercise the
common rejection transaction directly on the partial report. A second
synthetic rejection checks archival of both vectors, including exact
zero radii, without claiming native inclusion retry support. Existing
rotated and timed inclusion regressions retain their physical checks.
At preparation 8b98dcf passed Ubuntu and macOS; Windows, Coverage and
Sanitizers were running, Format failed. All five functional workflows
passed 2bc2f26. New CI pending; no local build, apply-format or new
benchmark measurements. Next audit: shared native solve orchestration.


### Common-path review: shared outer native trial state

Extract CoordinatedNativeTrials from the ordinary symbolic numerical
loop (also used by correlated equations and first-order inclusions)
and the affine outer loop. One request-local object owns initial native
proposal, temporal/local retry counters and the adaptive retry limit.
The caller retains its numerical duration cap and minimum; both paths
use the same retry_accuracy implementation. The helper supplies a
retuned private clone only when a proposal exists. Ordinary execution
otherwise uses the original solver; affine execution still requires
its own clone with affine/directional continuation disabled and an
interval remainder policy. Preserve the existing order of trial
settings recording relative to clone preparation and numerical solve.
No accepted history is owned or published by the helper.

Keep the two numerical orchestration loops for now: they have different
request construction, bounder/solver retry semantics, profiling and
frame assembly. Only CompositionAccuracyExceeded enters the shared
outer accuracy retry. Do not catch FlowTimeStepException or domain
errors at this boundary, conflate inner and outer retries, or introduce
inclusion retuning. Prescribed requests retain zero temporal retries.

Add a direct shared-state regression for retry exhaustion, fixed
steps, the minimum duration and a missing controller; the existing
analytic endpoint temporal/local retry and affine controller tests
continue to exercise actual numerical solves. No numerical formulas,
public API, dependencies, benchmark settings or formatting changes.
At preparation 8b98dcf passed all five functional workflows; e1023eb
passed Ubuntu/macOS, Windows/Coverage/Sanitizers were running. Format
failed separately. New CI pending; no local build or benchmark results.
Next inspect common conditioned request preparation and native result
metadata validation without changing field ownership or chart semantics.


### Common-path review: shared conditioned request preparation

Introduce an internal ConditioningChart holding the joined carried clock
and parameter mapping together with its certified numerical box. Use one
preparation operation for ordinary and affine equations and inclusions;
retain the existing symbolic widened DP and interval range extraction
choices. The box is only the numerical domain, never a substitute for
the correlated map. Keep existing arity, frame/domain checks and the
ClockedTimedInclusion field-domain checks at their original boundaries.

Merge the private ordinary conditioned first-/high-order inclusion
entry points: one carried-state/domain/bound preparation and one
borrowed elapsed-time numerical request, dispatched to the existing
symbolic numerical solve or high-order surrogate/error path. Keep the
clocked field and conditioning map alive for the entire synchronous
solve. The backend-specific fresh-input charts, numerical algorithms,
independent endpoint, intrinsic uncertainty, and prescribed-duration
contract are unchanged. The high-order backend still performs its
existing carried-state preparation; eliminating that redundant work is
not part of this increment. Clarify controller dispatch by choosing
frame first, then external conditioning and backend. No public API
change; two private member functions become one.

Extend the existing cross-representation regression for both inclusion
backends and ordinary/QR execution: after one successful conditioned
step, reject clock 4 with positive elapsed duration on the field's
[1,4] time domain and parameter 2 outside its declared fixed range.
Require no completed local solve, no retry and no intrinsic evidence;
then execute the original valid second step and retain its analytic
containment/metadata checks. At preparation e1023eb passed all five
functional workflows, a3933da passed Ubuntu/macOS with the others
running. Format failed separately. No local build, apply-format or
new measured timings. Next audit native result metadata validation.


### Common-path review: shared local result metadata validation

Introduce the internal local_step_metadata.hpp validation operation
and explicit Exact/AtMost duration contracts. Apply it at twelve
existing local-result boundaries in ordinary coordinated composition,
conditioned equations and affine equation/inclusion execution. Compare
the actual dispatched numerical chart (origin, explicit time flag,
fixed domain and exact duration or cap), not the external physical
request after clock composition. Positive duration and self-consistency
of reach/endpoint maps are already enforced by the result constructor.
Do not require a fixed reach time index/offset, slab count or fresh
input dimension. High-order surrogate construction does not return the
same native step metadata and is not changed by this extraction.

Preserve the distinction between adaptive ordinary results and the exact
local duration accepted by timed affine bounders. The autonomous affine
path checks AtMost first, then retains its separate FlowTimeStepException
for a shorter-than-prescribed result. Do not turn that exception into a
metadata mismatch or alter backend-specific retry boundaries. Preserve
call-site diagnostic messages, profiling scopes and evidence publication.
No numerical algorithm, public API, acceptance or history change.

Add a direct contract regression for full and shorter durations, excess
duration, wrong origin, explicit-time flag, changed fixed domain (including
same dimension/different interval), missing fixed domain, elapsed chart
origin zero and autonomous origin nonzero. Existing structured result and
representation equivalence regressions remain unchanged. At preparation
all five functional workflows passed a3933da; 50a14b6 passed Ubuntu and
macOS with Windows/Coverage/Sanitizers still running. Format failed.
New CI pending, no local compilation, formatting or new benchmark results.
Next: audit continuation assembly without merging distinct native frames.


### Common-path review: shared symbolic continuation assembly

Use one internal assemble_symbolic_preconditioned_flow operation for
symbolic equations (controlled or not), coordinated first-order and
high-order inclusions. The existing per-backend transition selection
remains unchanged, including stationarity specialization where already
supported. Only its centre and linear map determine the next frame;
the actual carried enclosure is the retained certified physical symbolic
endpoint, not the fresh transition seed. Preserve the existing ordering
of physical result materialization and frame selection and equation
profiling stages. Do not combine the non-symbolic mapping paths.

Add a private SymbolicTaylorFlowStep constructor taking the certified
branch metadata directly. Ordinary/affine local-step construction
delegates to it with unchanged metadata. High-order inclusion now
assembles its physical symbolic branches directly rather than
materializing both to construct an intermediate ValidatedIntegrationStep
solely as metadata, then materializing again. The final common
materialization still constructs and validates the full physical result
including slab coverage, parameter domains, hulls and independent
endpoint; use the same zero time offset and original clock semantics.
No surrogate is exposed as a validated physical step. Move the two
completed symbolic branches into the result rather than copying them.
This removes redundant operations, not a measured speedup.

Extend the existing autonomous/timed/conditioned inclusion equivalence
regression with exact agreement of materialized physical bounds and
metadata, preserved endpoint chart, and affine frame physical mapping
range agreement. Retain the pointwise analytic containment checks across
both backends and ordinary/QR execution over two steps. At preparation
50a14b6 passed all five functional workflows; 8d3e9d0 passed Ubuntu,
macOS, Coverage and Sanitizers with Windows running. Format failed.
New CI pending; no local build, apply-format or benchmark measurement.
Next review residual orchestration duplication and validation boundaries.


### Common-path review: residual native orchestration and closure

Pass the already prepared symbolic state and its symbolic_flow_domain
into the private high-order numerical routine. In the conditioned ordinary
path the same carried state and domain now serve the bound check, the
surrogate solve and both branch compositions; do not reconstruct the
state or recompute its domain. The ordinary unconditioned caller prepares
these once. The affine caller deliberately uses the native symbolic
state and its symbolic flow domain, not the widened frame.local_domain()
used for the enclosing affine numerical request. Retain the high-order
bound validation. Borrow these objects only for the synchronous call;
no change to remainder reduction, clock/parameter lifts or fresh axes.
The high-order routine takes the actual numerical request by reference;
its duration is prescribed and identical to the dispatched duration.

Share the coordinated affine inclusion dispatch after chart-specific
field transformation and physical bound certification. Autonomous,
explicit-time and externally conditioned charts each construct one
numerical request; the common dispatch selects the high-order surrogate
path or the first-order native solve, metadata check and composition.
Keep field lifetimes, physical stationarity checks and frame selection
unchanged. Uncontrolled affine paths are not changed. The specialized
inner bounder loops, ordinary/affine arithmetic, and endpoint and
intrinsic uncertainty kernels remain separate by design; do not merge
those merely to eliminate textual duplication.

Extend the representation-equivalence regression with actual local
duration and first-/high-order input-evidence distinctions. Add a
carried-bound failure to the correlated high-order continuation test,
followed by the existing successful continuation and analytic checks.
The narrow bound includes the original argument domain but cannot
contain the advanced carried enclosure. Require failure before local
solve and no numerical/intrinsic evidence. At preparation 87cdedd passed
Ubuntu, macOS, Coverage and Sanitizers, Windows running; Format failed.
8d3e9d0 passed all five functional workflows. No local build, apply-format
or benchmark measurement. This closes the scoped native orchestration
implementation, subject to CI. Next define an Evolution-facing common
continuation contract, including clock/parameter maps, independent
reach/endpoint domains, frame retention and reconditioning boundaries.
Performance of these refactors remains to be measured with matched
settings; do not infer a quantitative speedup from fewer operations.


### Common continuation contract: endpoint extension and clock advancement

Expose endpoint_added_parameter_domain, scalar/vector lift_map_to_endpoint_domain and
endpoint_clock_map on ValidatedIntegrationStep, rather than adding a second
result owner. The certified endpoint chart must retain the full supplied
initial domain as exact prefix; lift only the independent suffix and
advance the original physical clock by time_step(). No reach/box fallback.
Use transformed start maps after a reconditioning plan. Preserve native
symbolic/affine continuation through existing with_conditioning(previous,...).
Update inclusion regressions to use this public contract across first-/high-
order backends and ordinary/TRANSLATE/QR frames, including a third step
following reconditioning. The existing reconditioned report still exposes
start maps, not already advanced maps; callers must not advance twice.
Evolution 71e75d6 audit and next steps are in integrator_interface_design.md.
Native orchestration now validated on bfcae08 (5/5 functional workflows).
Format outstanding; new CI pending; no new local build or benchmark result.


### Common continuation contract: declarative naming and test build fix

Use endpoint_clock_map, lift_map_to_endpoint_domain and
endpoint_added_parameter_domain; replace the initial experimental names.
These are queries on an existing certified step, not integration or clock
updates. Doxygen specifies each overload and provenance requirements.
The repeated-clock regression checks non-mutation and identical results.
Commit 7d5fff2 fixes the invalid FloatDP(double, dp) constructor in the
endpoint regression using an explicit ExactDouble, without changing its
threshold. Ubuntu, macOS and Coverage passed; sanitizer Test failures
remain undiagnosed. See integrator_interface_design.md. No new benchmark.


### Common continuation contract: safe endpoint prefix validation

ASan on 7d5fff2 exposed an out-of-bounds projection during the intended
oversized-domain rejection. Do not mix bounds guards and validated logical
comparisons in one expression: overloaded logical operators are not
short-circuiting. Guard dimensions before indexing and check each interval
for definite equality. Retain and expand the rejection regression through
both map-lifting overloads and endpoint_clock_map. No numerical changes;
ASan/UBSan and TSan validation of the correction pending. See the interface
journal for the diagnostic. No new benchmark.


### Common continuation contract: reach parameter-domain lifting

Use the existing chronological slab index and remove only its numerical
time axis to obtain its own non-time domain. Expose slab-specific domain,
added-parameter suffix and scalar/vector lifting queries on the numerical
result; share guarded exact prefix comparison with the endpoint. The
lifted maps deliberately exclude time and are not physical tube clock
maps. No mutation, new solver or endpoint fallback. Doxygen and analytic
heterogeneous-slab regressions cover the contract and safe rejection.
2842616 passed Sanitizers as well as Ubuntu/macOS/Coverage; Windows was
running. No new benchmark; CI pending. Next: elapsed-time normalization.


### Common continuation contract: full reach-domain clock queries

Add full-domain scalar/vector lifting alongside non-time lifting. Retain
the original time position and use guarded prefix validation. Express
elapsed time as a scalar map on the native slab chart (coordinate plus
numerical offset minus step origin); the physical reach clock adds this
to the lifted absolute start clock. No flow reparameterization, time
update or state mutation. Interior coordinate projection is validated,
not asserted to be lossless. Document all new methods and test different
slab charts, time positions, offsets and correlated clock/parameters.
2842616 fully passed functional CI; new validation pending. No new
benchmark. See integrator_interface_design.md.


### Common continuation contract: public controller boundary

Expose CoordinatedIntegrationController as a public owning facade over
the existing private controller. Share the actual numerical configuration,
typed failures and reconditioned result types rather than translating or
duplicating policy. Keep candidate records, native threshold proposals
and affine prediction internals private. A detached last_attempt_summary
reports controlled physical branch targets and complete charges, durations,
acceptance, retry count and separate intrinsic input radii; no incomplete
charge is advertised as a certificate. History remains transactional and
copyable. Add public-header-only regression for ordinary/affine retries,
failure, history forks and inactive reconditioning. Existing internal
regressions remain. See integrator_interface_design.md. 14d1269 passed
all five functional workflows; Format failed. No new benchmark; CI pending.


### Public controller regression: attempt summary lifetime

Fix the macOS compilation diagnostic on 69ff078 by retaining the public
by-value report in a named const local before testing its members.
The testing predicate returns decltype(auto); a parenthesized member
access on a temporary would return a dangling reference. Preserve all
assertions and fresh queries at their original transaction boundaries.
No change to the public interface or numerical implementation. CI pending;
no new benchmark. See the interface design journal.


### Common continuation contract: three-step public consumer

Add a public-header-only integration regression for first-/high-order
conditioned inclusions in ordinary and QR frames. Query physical branch
certificates and separate intrinsic radii; exercise blocked and active
reconditioning, independent copied reports, transformed clock, parameters
and auxiliary map, full reach clock/elapsed maps and analytic containment,
independent endpoint lifting and a third step using the returned native
continuation. Preserve the existing internal tests and numerical settings.
No public interface or algorithm change. 42706a5 passed Ubuntu/macOS
at preparation; other functional workflows running. New test CI pending.
See the interface journal. No new benchmark or Evolution modification.


### Common-path review: completed local benchmark validation

The exact 7d3ad6e baseline and 0b142c5 candidate were compared in six
native C++ cases, using one warm-up and five measurements per executable.
The three cases with unstable first-run timing (QR, reconditioning,
ROBE25-3) were repeated with candidate-first order. All printed numerical
quality fields agree in both campaigns; selected median differences are
within 2%. Reconditioning occurs once at step 20 with 47 final
parameters, and ROBE25 mass remains verified. No demonstrated
performance regression or speedup on the tested common paths. See
integrator_interface_design.md for the exact configurations, both
campaigns and limitations. This is not inclusion performance evidence.
External Bash scripts launch the native benchmarks and retain reports
locally; no Python, parser, hosted benchmark workflow or tracked
orchestration script. The validation supports proceeding to the
Evolution consumer migration.

### 2026-12-10 — Expose the prepared physical source map to event consumers

The shared Evolution reconditioning bridge needs the exact materialized
physical START map of the prepared symbolic chart, not an independently
abstracted version of the old materialized state. Hybrid source predicates
and guard creep query this map before any elapsed-time propagation. Return
it as initial_state in ReconditionedAccuracyStep only for a successful
Ready decision. A blocked or unchanged decision has no replacement map;
the caller retains its original source. Avoid extra materialization on
unchanged charts. This is a materialization of the already prepared native state, not another
reconditioning operation, numerical solve or controller history. The native
symbolic state remains the continuation used by the integrator. Verify the
changed chart and point evaluations against the existing plan's symbolic
operation in the correlated inclusion regression. No numerical policy,
accuracy targets, defaults, or benchmark changes.


### 2026-12-11 — Clock-only correlated inclusion conditioning

Evolution cc50d40's new hybrid inclusion continuation regression aborts
in ClockedTimedInclusion::evaluate (validated_step_integrator.cpp:1033).
A valid autonomous inclusion with no constant physical parameters still
uses the carried absolute clock. Its conditioning dimension is one,
and the generator constructor for the projected zero-dimensional box
asserts n != 0. Allocate the parameter box by dimension and copy the
physical suffix explicitly, including the empty suffix. The original
field receives the same clock, states and parameters as before for
nonempty parameter spaces. This is a numerical adapter defect, not an
invalid test or a change to the integration policy. The existing new
Evolution regression exercises this case without changing its assertions,
inputs, accuracy or durations. No apply-format or local build; exact-SHA
functional CI must verify the fix.


### 2026-12-11 — Compose directional continuation and coordinated accuracy

Start from a0c6909, including the maintainer's latest formatted changes.
Directional certification and numerical accuracy control are orthogonal.
Remove their mutual exclusion, validate explicit row dimensions as on a
standalone step, and attach optional directional evidence exactly once
on the accepted physical result, after native retries and before history
publication. Both inclusion kernels and all supported affine strategies
use the same attachment. No additional integration, retry policy, error
budget, or semantics-specific branch. The uncoordinated path is unchanged.
A Ready reconditioning plan transforms each previous directional endpoint
on the prepared chart, using the existing scalar map transformation with
uniform error and no additional error slots. Retired reach slabs are not
reused. The accepted history and old maps remain transactional.

Add two focused public regressions by reusing the existing retry and
conditioned inclusion scenarios with directional enabled, preserving the
original tests and their assertions. Check independent observable precision
after retries and continuation; check per-slab/endpoint directional maps
through active reconditioning for both inclusion solvers and QR/off.
No coverage campaign, apply-format or Evolution dependency update. The
maintainer will format and push before Evolution consumes the new tip.


### 2026-12-11 — Standalone carried inclusion kernels

23cf42e passed all six workflows. Remove the remaining artificial controller
requirement in symbolic inclusion dispatch. Use the same high-order
surrogate composition and independent intrinsic input errors with an
optional accuracy candidate; first-order composition uses the existing
velocity abstraction with absent targets. Affine symbolic inclusion uses
the same kernel with or without a controller. Correlated interval inclusion
composes the native reach and endpoint on the caller's clock and parameter
maps, preserving each independent input suffix. No implicit controller,
new numerical retry or change to accepted defaults. One targeted regression
exercises two carried steps and directional certificates for both inclusion
solvers, interval/symbolic remainder and QR/off. CI pending. Evolution is
not updated until the maintainer formats and pushes this increment.


### 2026-12-11 — Closure I1: common reconditioning transaction

Start from da3a9d3. Extract the preparation of a reconditioned numerical
request into IntegratorBase, shared by its standalone step_reconditioned
and the existing coordinated controller. Return a neutral
ReconditionedIntegrationStep (preserve ReconditionedAccuracyStep as an
alias). Native interval and symbolic states use their existing respective
reconditioning plans, with the same auxiliary/clock/parameter and
optional directional endpoint transformation. The controller alone forks,
resets and commits accuracy history. No implicit controller or new
numerical kernel. The interval nonconditioned legacy state prefix remains
protected until the general chart contract is completed in I3. The
caller-supplied affine local bound cannot survive a change of frame; its
existing explicit restriction is retained. CI pending. No apply-format,
coverage campaign or Evolution changes.


### 2026-12-11 — Closure I2: heterogeneous directional reach slabs

b8341ce passed all five functional workflows. Integrate inclusion
observables over the physical time partition, using each slab's own
certified physical range. Do not equate independent input suffixes across
slabs or with the independently certified endpoint. The carried prefix
is still checked when each observable is lifted onto its actual chart;
equations retain their exact shared-domain requirement. Overlapping
slabs must each enclose all admitted trajectories over their time interval,
so intersecting their derivative bounds remains valid. Add a single
regression using a first-order certified inclusion, overlapping slabs,
and a second slab reparameterized with the average of two independent
velocity coordinates, across two successive steps. No change to native
integration, coverage campaign or Evolution. CI pending.


### 2026-12-11 — I2 sanitizer correction

The 796b2a7 change passed a null common-domain pointer intentionally for
heterogeneous inclusion slabs. A combined pointer/domain predicate used
Ariadne's overloaded logical operator, so the null pointer was still
dereferenced. UBSan reported this in both the new heterogeneous inclusion
regression and the existing standalone conditioned inclusion regression.
Separate the pointer guard from the validated domain comparison. The
optional common-domain check remains unchanged for equations, and both
regressions retain their original scenarios and assertions. No new test,
numerical change, apply-format or Evolution update. CI pending.


### 2026-12-11 — Closure I3: general carried charts

The I2 sanitizer fix passed Ubuntu, macOS, Coverage and Sanitizers;
Windows was still running. General ordinary maps no longer require a
physical state-coordinate prefix. Requests preserve the entire map and
use its physical range; the legacy fixed-parameter positional contract
remains explicit. Retain the old continuation_domain query for callers.
Remove artificial argument-count guards from ordinary composition and
preconditioning when no fixed parameters are present. For selected
inclusions retain the native legacy composition when its prefix is
usable; otherwise certify the same local method on the physical image
and compose all slabs and the independent endpoint with the original
map. Reconditioning need only protect the explicit legacy fixed-parameter
prefix or the dependencies of external conditioning. Add one regression
for a two-state one-axis chart, directional rows and two consecutive
steps, for equations and both inclusion methods, NONE and QR. CI pending.
No format, coverage campaign or Evolution changes.


### 2026-12-11 — I3 regression compilation correction

The new general-chart regression used a nonexistent three-argument
TaylorSeriesIntegrator constructor. Use the existing four-argument
constructor with explicit tolerance, sweeper, Lipschitz tolerance and
order. Bind the endpoint domain locally before its prefix assertion.
The regression scenarios and expectations are unchanged. The remaining
invoke diagnostics may be cascading from the invalid solver declaration;
functional CI must confirm. No production change, new test or format.


### 2026-12-11 — Closure I4a: shared dispatch and duration-only coordination

Use IntegratorBase::_dispatch_step for both ordinary requests and the
controlled symbolic candidate, including the same high-order inclusion
preparation. Duration-only coordination is independent of the remainder
representation and now uses the ordinary interval dispatch with the
controller's cap; the duration history remains transactional, and
prescribed durations bypass the proposal. Reconditioning uses the same
common preparer in both policies. No symbolic conversion is implicit.
Fresh composition budgets, native retuning and affine prediction still
require the symbolic error decomposition; interval fresh-error evidence
is not certified by this change. The new regression exercises interval
duration coordination with directional continuation and TRANSLATE on/off,
including a second step through the reconditioning API. CI pending.
No format, coverage campaign or Evolution changes.


### 2026-12-11 — Closure I4b(1): interval native local accuracy

The controller must support the numerical impact of either carried
remainder policy, without converting interval to symbolic. I4a passed
Ubuntu, macOS and Sanitizers; other workflows were still running.
For interval equations, inspect native local reach and endpoint radii
before ordinary carried composition, using CoordinatedNativeTrials and
the existing typed local/temporal retry policy. Reuse the existing
ordinary/conditioned composition and affine numerical path. Directional
publication remains outside the retry loop. Local predictions can use
an interval native affine frame; frame identity distinguishes it from
symbolic budget zero. No composition budget is claimed yet for interval
remainders: it requires separate fresh versus inherited accounting.
Add one regression with known native radius, inherited error larger
than the local allowance, temporal retry, continuation and affine off/on.
CI pending. No format, coverage campaign or Evolution changes.


### 2026-12-11 — I4b(1) regression compilation correction

The interval local-accuracy regression compared the abstract patch's
ErrorType directly with FloatDP. Inspect the native endpoint's actual
scalar Taylor radius through its typed model instead. Keep the original
strict comparison with the local allowance, ensuring inherited error is
not charged to the current native solve. No production change or weaker
assertion. CI pending.

### 2026-12-11 — Closure I4b(2a): interval equation composition accuracy

Function c9748ef contains the native interval budget kernels and the
corrected degree-only affine reconstruction after accepted Horner trials.
Ubuntu, macOS, Coverage, Sanitizers and Format passed; Windows was in
progress at preparation time. Integration's maintainer updated the
Function gitlink in cebf2da before this increment.

Use the existing ordinary and conditioned interval argument lifting and
independent reach/endpoint assembly. A controlled branch invokes Function's
native budget kernel through the shared scalar allocator; native affine
branches use the original local polynomial and the actual physical output
map, not the independently reconstructed intermediate patch. Share the
physical allocator, typed failures, bounded native/temporal retries and
transactional prediction history with symbolic composition. Uncontrolled
branches retain the existing numerical path and legacy affine guard.
Clock/parameter radii in the supplied maps are inherited; a separate fresh
conditioning certificate is not yet available for interval. No symbolic
conversion, extra axes or changed native solver. An actual controlled
composition requires the carried graded threshold trial capability.
Interval inclusion composition remains explicitly unsupported pending its
own native branch assembly and intrinsic-input error accounting.

Extend the existing interval local-accuracy scenario with a separate
composition test: both reach and endpoint targets, inherited error above
the target, temporal retry, two steps, directional evidence, TRANSLATE
off/on, complete public certificates and a prescribed rejection preserving
history. Keep the previous local-only scenario. No dependency update,
apply-format or coverage campaign; no Evolution changes. CI pending.

### 2026-12-11 — Closure I4b(2b): interval inclusion composition accuracy

829a0aa passed Ubuntu, macOS and Sanitizers; Coverage and Windows were
still running when this increment was prepared. Use the same native
interval scalar and physical affine allocators for prescribed inclusions.
First-order mean-velocity coordinates remain explicit, as in the existing
interval representation; each reach slab and independent endpoint keeps
its own input suffix. For selected high-order inclusions consume the local
surrogate and intrinsic input radius separately, before carried
composition, using the same native approximations as the symbolic path.
Map each intrinsic radius outward through the absolute physical output
matrix, add it exactly once to the interval model, and report it separately
from the numerical composition certificate. Do not convert to symbolic.
Use exact normalized coordinates when physical scaling of independent
input/time/parameter coordinates would leave the certified local chart.
Conditioned and unconditioned requests use the same numerical composition.
The affine orientation comes from the fresh transition; the next interval
frame is reconstructed from the accepted physical endpoint, not an
independently composed surrogate. Preserve legacy uncontrolled paths.
No native inclusion retuning, temporal shortening or new default.
The separate fresh conditioning certificate remains future work.

One targeted public regression exercises both inclusion methods, inherited
radius exceeding the budget, intrinsic input evidence, correlated clock
and parameter maps across two steps (disabled reconditioning), explicit
fixed-parameter timed continuation, directional rows and TRANSLATE off/on.
No dependency update, apply-format, coverage campaign or Evolution changes.
Functional CI must qualify this increment.

### 2026-12-11 — I4b(3a): exact argument lifting and conditioning provenance

Integration 227b9e1 and Function 08b471e passed Ubuntu, macOS,
Sanitizers and Coverage; Windows remained in progress at preparation.
Do not update the Function gitlink until its functional qualification.
Audit the actual argument lifting: native embed and join are structural;
supplied clock and parameter scalar radii are inherited. Independent
physical coordinate construction can introduce rounding and can even
leave the outer domain although the exact coordinate is admissible.
Symbolic and interval inclusion already have the exact normalization
remedy; interval equation branches still used the older physical lift.
Extract one common structural coordinate helper and reuse the native
interval chart preparation for all controlled equation and inclusion
branches, ordinary and affine, including correlated clocks. Leave the
uncontrolled path unchanged. An exact common coordinate does not
produce a fresh conditioning error; never manufacture one by treating
its representation error as inherent physical uncertainty. Controlled
affine equation endpoints now also seed the next interval frame from
the actual accepted physical endpoint, avoiding an independent legacy
composition that would bypass the normalized chart and accepted Horner
terms. Orientation still comes from the fresh transition.

Extend the existing rounded-coordinate regression (actual binary64
endpoints of the LALO20 failure) to the native interval controller,
using the same independently certified reach and endpoint, and check
accepted certificates, chart/time metadata and analytic sections.
The Function fresh-input API remains to be connected when an explicitly
identified additional input increment is available; no existing clock
radius is reclassified. No gitlink changes, format or coverage campaign.

### 2026-12-11 — I4b(3a) regression compilation correction

710e84c failed functional CI compilation: the native common
ValidatedIntegrationStep exposes reach_sections, not the single-section
symbolic convenience method reach_section. Require one section for this
single-slab fixture, check its domain, and evaluate that patch at the
same original analytic sample points. The existing reach and independent
endpoint assertions are unchanged. No production modification.
Close Integration, including remaining I4b work and functional CI,
before starting any further Evolution changes. No format or gitlink update.

### 2026-12-11 — Integration completion review

The complete functional matrix passed on c093a1a. Function's speculative
fresh-input addition was reverted; fcfc550 pins the latest Function
4ab783e (tree identical to qualified c9748ef; Format passed). No extra
fresh-input API is required: argument lifting is structural, independent
coordinates are normalized exactly, and supplied clock and parameter
uncertainty is inherited. Do not introduce a new charge or modify a
lower-level repository to complete this work.

The remaining concrete parity gap was high-order interval evidence when
no numerical target was configured. Route that case through the existing
candidate and retain intrinsic reach/endpoint radii, without creating
numerical branch certificates or shortening prescribed durations. Share
the local surrogate solve and independent endpoint section between native
interval and symbolic high-order inclusion paths. Their distinct remainder
transport remains intentional. No change to uncoordinated paths, defaults,
unsupported native inclusion retuning, prescribed inclusion bounds or
caller-supplied affine local-bound contracts.

Extend the existing native interval public regression with active and
blocked reconditioning, returned source maps and common chart, a third
correlated directional step, and no-budget intrinsic evidence. Preserve
all previous scenarios. Together with the existing equation, inclusion,
heterogeneous slab, general-chart and symbolic regressions, this is the
functional completion criterion. No further speculative features or
refactoring are required for closure. Qualify functional CI and format
before closing Integration; do not touch Evolution until then. No
apply-format, dependency changes or benchmark/coverage campaign here.

The completion-review commit ddfb004 failed compilation because its new
private local-step structure used ErrorType, an alias declared in
inclusion_integrator.hpp rather than visible from integrator_base.hpp.
Use FloatDPError directly, exactly the type of the existing intrinsic
error vector, without introducing an inclusion-header dependency. No
numerical, test or dependency changes; functional CI pending.

### Prepared composition without local retuning (DP/MP)

The shared prepared-composition capability is selected by a reach and/or endpoint
composition target, independently of the optional local accuracy policy. Without
a local policy, the original producer tolerance and factory are retained; only
permitted temporal retries can be spent. DP and MP use the same capability
predicate and completion/restart contract. The existing mapped equation,
representation, affine and request compatibility checks still apply. The LALO20
ordinary paired comparison no longer requires a synthetic local limit when the
requested accuracy policy controls only composition. Functional regression covers
both LALO20 configurations and a constant-field DP continuation with interval
and symbolic remainders in ordinary and translated affine frames. This does not
establish full application parity or a performance result.
