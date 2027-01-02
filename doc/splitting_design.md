# Numerical splitting in Integration

# NON-NEGOTIABLE ARCHITECTURAL REQUIREMENT: SPLITTING AND RECOMBINATION MUST WORK FOR EVERY INTEGRATOR

**READ THIS FIRST, IN EVERY NEW SESSION, BEFORE PLANNING OR IMPLEMENTING ANY CHANGE IN THIS CAMPAIGN. THIS IS A BINDING MAINTAINER REQUIREMENT, NOT A SUGGESTION OR A FUTURE EXTENSION.**

## ACTIVE IMPLEMENTATION SCOPE — common candidate and certification architecture (2026-12-19)

**LATEST MAINTAINER DECISION: generalize the numerical interface to all
applicable validated integrators, including a posteriori methods. Minimal
changes to concrete integrators are explicitly authorized to expose their
native numerical operations through the common contract.** This supersedes
the previous absolute prohibition on editing concrete integrators. It does
NOT authorize solver-specific splitting, recombination or temporal retry
policies, replacement of native mathematical proofs or changes to tolerances.

The architectural objective is broader than splitting: separate generation,
certification, acceptance and assembly, and make intermediate numerical
evidence observable. The common layer must not need to know whether a
certificate is obtained a priori or a posteriori. Retain the current native
pairings of generation and certification. Independent selection of compatible
generators and certifiers is a future design opportunity, not a requirement
to implement every combination or change the defaults now.

### Maintainer decision — retire piecewise input approximation (2026-12-20)

Remove PiecewiseApproximation entirely rather than introduce dependent
surrogate composition for it. The four remaining input approximations
all expose one surrogate equation; no sequential producer framework is
required for this campaign. This does not remove piecewise reach slabs,
symbolic continuation, or other unrelated piecewise numerical features.
Historical journal entries about the removed approximation are superseded.

### Active completion plan — structural orthogonality (2026-12-20)

The common Accept implementation is already independent of the numerical
method and partition-unaware producers. End-to-end orthogonality is not
yet established: the qualification gate in IntegratorBase::_dispatch_step
currently bypasses ordinary preparation and rejects advanced configurations.
The remaining work is not a series of compatibility implementations.

1. Complete the missing native candidate/proof/assembly operations through
   the existing producer interface, including timed selected inclusions.
   Reuse existing clock/parameter lifting and preserve original carried
   coordinates. Do not introduce a sequential producer framework for the
   removed PiecewiseApproximation.
2. Integrate the existing transaction at the shared numerical boundary of
   ordinary preparation, conditioning, and continuation. Preserve the
   original carried chart (or an explicitly justified chart transformation)
   and the native proof domain. Establish one owner of duration retries,
   candidate acceptance and atomic publication. Coordinate local numerical
   and subsequent composition accuracy obligations without charging
   inherited or intrinsic uncertainty as fresh numerical error.
3. Qualify the resulting shared path through public regressions. Integrator
   family, native proposal/proof strategy, TRANSLATE/QR, interval/symbolic
   remainder, fixed/correlated time and parameters, coordinated accuracy,
   directional continuation and reconditioning are test dimensions, not
   separate splitting implementations. Test chart transport and independent
   input suffixes, as well as root acceptance, refinement, recombination,
   exhausted budget, prescribed failure, adaptive retry and rollback.
4. Only after qualification, activate the ordinary common path and retire
   redundant legacy orchestration. Preserve all supported configurations
   and their native numerical semantics; no silent fallback.
5. Run the comparative benchmarks after the common path is qualified.

The source audit identifies a real integration boundary, not a missing
splitting algorithm. The current qualification gate calls
_accept_numerical_producer before conditioning and symbolic preparation.
Several ordinary local paths call _unconditioned_step directly, and affine
helpers may call public step on a transformed rectangle or the original
Procedure primitive. Merely moving the gate or replacing those calls
would be insufficient: some local requests explicitly discard inherited
partition and mapping, and the coordinated symbolic inclusion path uses
separate surrogate radii before intrinsic error attachment. Preserve
these mathematical distinctions at the shared boundary. In particular,
a proof on a transformed local rectangle must not be mistaken for a
proof on an original carried fibre, or vice versa.

CoordinatedNativeTrials and the affine duration loops currently own
additional retries. A composition or physical accuracy failure must not
publish an accepted partition or controller history prematurely, and
must not become an artificial splitting trigger. The common transaction
must retain the distinction between native proof failure and downstream
composition obligations. Do not add a second covering transaction or
duplicate per-configuration acceptance to bridge these paths.

### Deferred maintainer decision — duration-normalized accuracy (2026-12-20)

After the current cross-integrator splitting migration and qualification,
investigate a `maximum_error_per_second` accuracy setting. Do not implement
it in this campaign increment or change the meaning, defaults, or existing
values of `step_maximum_error`, examples, or regression tests.

The motivation is that a fixed per-step error budget can be met simply
by reducing the duration, without requiring the same accuracy per unit
of physical time. With a configured error rate rho and a trial duration
h > 0, the proposed acceptance constraint is

    E(h) / h <= rho, equivalently E(h) <= rho * h.

Here E(h) is the certified local numerical error (not inherited or
accumulated trajectory uncertainty). For additive errors it is the
maximum over the applicable components, reach slabs, endpoint and final
covering leaves, with the existing native accuracy semantics. The
effective error budget must be recomputed at every temporal retry,
using validated arithmetic. A spatial split does not change h or the
budget. Accept the first adequate candidate; do not minimize the error
or split further solely to obtain a smaller error. The intended benefit
is to make reducing the step less of a trivial escape from the requested
accuracy and encourage spatial certification or other native numerical
improvements when they are useful.

This is not a guarantee that splitting will be necessary: for a local
error of order O(h^(p+1)), p > 0, the normalized error still decreases
as h decreases. Conversely, duration-independent arithmetic error can
make an excessively short step harder to accept. A local error-rate
bound does not by itself guarantee a global trajectory error bound,
because earlier errors can be amplified by the dynamics.

In the later design phase, specify the exact reach/endpoint and
multi-slab budget semantics, compatibility with existing strict/non-strict
comparisons, and the relationship between the new setting and the legacy
per-step setting (including defaults and migration). Pass the effective
duration-dependent budget consistently to both common Accept and any
native proposal/proof that uses the tolerance internally (e.g. posterior
and exponential correction balls and reference budgets). Do not merely
change the final comparison while leaving these native budgets stale.
Evaluate the effect on step lengths, splitting, recombination, candidate
orders and accumulated error in controlled benchmarks. Preserve the
current fixed-budget behavior as a baseline for that comparison.

### Responsibilities and numerical contract

| Operation | Responsibility |
| --- | --- |
| Generate | Produce one global fixed-duration candidate and retain the evidence needed by its native numerical proof. |
| Certify | Evaluate the existing mathematical proof on a supplied observation domain; return certified local errors and opaque evidence, or inconclusiveness. |
| Accept | Common infrastructure compares against the existing native accuracy budget, selects refinement and recombination, manages the partition budget and decides temporal retries. |
| Assemble | Use the accepted covering certificates and native representation operations to publish one sound global result and its continuation metadata. The common transaction owns aggregation and publication. |

The candidate may be an opaque representation rather than an exact
polynomial. Its identity, coordinates, duration, slabs and endpoint must
remain consistent across every leaf of a trial. Generation and certification
are logically distinct even if a native algorithm interleaves them (e.g.
Picard iteration or adaptive order selection); retain the necessary
dependencies and native numerical invariants. A new candidate invalidates
all certificates belonging to the old one. Do not generate independently
on leaves. Do not introduce a mandatory bounder or a universal residual
theorem. The proof producer supplies the meaning and coordinates of its
error certificate and all non-accuracy obligations; the common controller
does not reconstruct the mathematical theorem.

For a priori methods, expose domain-sensitive coefficient/remainder
evidence before it is collapsed to a uniform radius. For a posteriori
methods, retain the reference candidate, initial defect, residual and data
needed for the native correction proof. Evaluate the relevant observations
on the carried leaf and certify the whole forward interval. For example,
the scalar contractive posterior proof uses bounds B_i = E0_i + h D_i
and Q_i = h L_i. Given a valid correction ball of radius r with Q_i < 1
and B_i + Q_i r < r, the error is bounded by the native contractive radius
(in particular B_i/(1-Q_i), with validated arithmetic). A leaf can improve
defect and Jacobian bounds without regenerating the reference. Exponential
or componentwise comparison proofs may instead return independent radii
per slab, component and endpoint. These are examples of native numerical
evidence, not separate splitting algorithms.

Reuse NativeParameterErrorProof and NativeParameterErrorEnvelope where
applicable; retain the distinction between Certified, AboveTolerance and
Inconclusive. A finite bound greater than the accuracy target is not a
failed existence proof. Conversely, an unsuccessful contraction or
inclusion test does not establish that the true error exceeds the target.
A proof may depend on the target through its trial ball or other native
conditions; retain those conditions rather than force it to return a
finite radius. In particular PosteriorTaylorIntegrator currently uses a
trial correction radius of three quarters of its tolerance. Exposing
defect and contraction evidence must not silently enlarge that ball.
Expose reach and independent endpoint errors, including applicable
arithmetic contributions. Do not charge inherited composition uncertainty
against a native local budget or claim a local step tolerance bounds
accumulated trajectory error. For additive radii on the same global map,
the componentwise maximum over a complete covering is sound; other native
representations must supply their sound assembly semantics.

### Proposed four-phase API (maintainer-approved direction, 2026-12-19)

Keep the public `IntegratorInterface::step(const ValidatedIntegrationRequest&)`
contract unchanged. Introduce a uniform protected producer interface at
`IntegratorBase` and a private, non-virtual acceptance operation. The
following is the proposed C++ interface, not a declaration of types already
implemented or a compilation-ready header. Names and the type-erasure
implementation may be refined without changing the four responsibilities.

```cpp
class NumericalCandidate {
public:
    virtual ~NumericalCandidate() = default;
    virtual StepSizeType time_step() const = 0;
    virtual const ValidatedVectorMultivariateFunctionPatch&
        splitting_map() const = 0;
};

struct NumericalCertificate {
    NativeParameterErrorEnvelope errors;
    std::any evidence;
};

struct LeafCertificate {
    ExactBoxType domain;
    NumericalCertificate certificate;
};

struct CoveringCertificate {
    std::vector<LeafCertificate> leaves;
};

struct AcceptedNumericalCandidate {
    std::unique_ptr<const NumericalCandidate> candidate;
    CoveringCertificate certificate;
    ParameterPartition partition;
};

class IntegratorBase : public IntegratorInterface {
public:
    ValidatedIntegrationStep step(
        const ValidatedIntegrationRequest& request) const final;

protected:
    virtual std::unique_ptr<const NumericalCandidate> _generate(
        const FixedNumericalRequest& request) const = 0;

    virtual std::optional<NumericalCertificate> _certify(
        const NumericalCandidate& candidate,
        const ExactBoxType& domain) const = 0;

    virtual NativeParameterStepMaps _assemble(
        const NumericalCandidate& candidate,
        const CoveringCertificate& certificate) const = 0;

private:
    AcceptedNumericalCandidate _accept(
        const ValidatedIntegrationRequest& request) const;
};
```

This is a non-virtual orchestration interface with three mandatory native
operations: **Generate, Certify and Assemble are uniformly exposed by
every integrator; Accept is both uniformly exposed internally and
implemented exactly once in the common infrastructure.** Derived
integrators do not override Accept. The four phases describe logical
responsibilities, not four consecutive one-shot calls: acceptance invokes
generation and certification as needed and assembly follows a complete
accepted covering.

```text
step(request)
    |
    v
Accept (common transaction)
    |-- Generate(fixed request)       [native, once per candidate]
    |-- Certify(candidate, leaf)      [native, repeated observations]
    |-- compare with existing accuracy budget
    |-- refine / certify parent / retry duration
    |
    v
Assemble(candidate, final certificates)  [native representation]
    |
    v
common validation and atomic publication
    |
    v
ValidatedIntegrationStep
```

**Phase 1 — Generate.** A FixedNumericalRequest is the proposed
policy-free view of the numerical request, with an exact duration, field,
time and constant parameters, the required native coordinate context
and its relation to the original carried chart, any existing supplied
bound, and the numerical settings needed by the method. It must not
expose inherited partition geometry, the refinement budget or temporal
retry decisions. Preserve the existing accuracy configuration; the
tolerance may be an input to a mathematical proof. Reuse existing request
and chart machinery rather than duplicate it unnecessarily. A null
candidate means a genuinely duration-wide inability to construct a
candidate; a failed leaf-dependent bound or proof is not such a failure.
One immutable candidate is shared by all leaf observations. The
splitting_map is the existing common geometric input on the carried
chart, not necessarily the candidate flow or an already certified
solution. The candidate may contain private native data and multiple
time slabs; no common layer assumes a particular polynomial theorem.

**Phase 2 — Certify.** The domain argument identifies one subdomain of
the original carried chart. The proof must cover its complete native
argument image and every required forward slab and independent endpoint,
including all independent input coordinates introduced by the method.
Return a NumericalCertificate only when the mathematical validity
conditions have been established. Its error envelope is the complete
certified local numerical error, with the same meaning and coordinates
as the existing native accuracy budget, not an estimate of actual error
or an accumulated trajectory error. Retain the native evidence needed
for assembly. A certificate may exceed the tolerance; nullopt means
inconclusive. Use existing NativeParameterErrorEnvelope,
NativeParameterErrorProof and NativeParameterProofStatus semantics.
Reach radii are indexed by slab then component, and endpoint radii by
component. Arithmetic contributions to the local budget, including
independent endpoint evaluation, must be included. If an integrator
has no configured error target, do not invent one; its native
mathematical proof obligations still apply. The proof must not decide
the partition or shorten the duration.

**Phase 3 — Accept.** Reuse certify_native_parameter_step,
ParameterPartition and the existing common covering transaction, rather
than introducing a second implementation. The common layer supplies the
fixed request, reads the native tolerance and minimum duration, preserves
the distinction between fixed and adaptive requests, and owns inherited
geometry, comparison, refinement, recombination and temporal retry.
A finite certified error above the target and an inconclusive proof
are distinct rejection reasons. Apply the agreed requested-duration-first
contract and policy-specific recombination rules below. Only current
final-leaf certificates may reach assembly. A rejected candidate must
not publish history or certificates. Keep diagnostics of numerical
failure distinct from programming/configuration errors.

**Phase 4 — Assemble.** The native operation returns the existing
NativeParameterStepMaps (or an equivalent common representation contract)
using the immutable candidate and complete accepted covering. For additive
radii referring to the same global map, reuse covering_parameter_errors
to take componentwise maxima separately for each reach slab and endpoint.
Non-additive representations retain their sound native assembly
operations. No new leaf integration, duration selection or partition
policy belongs here. Any domain-dependent numerical rejection condition
must be evaluated before acceptance; assembly roundoff required by
the local budget must be certified as well. The common layer validates
the resulting maps, time metadata and chart provenance, constructs
the ValidatedIntegrationStep, and publishes accepted geometry and
continuation atomically only after the whole result is valid.

#### Independence from a bounder

A bounder is an optional mathematical primitive used by some native
certifiers, not an API prerequisite or the mechanism that selects
splitting. A priori coefficient bounds, Picard inclusion, posterior
defect/contraction and exponential correction can all feed the same
Certify/Accept boundary. In particular PosteriorTaylorIntegrator does
not need an a priori bounder: retain its candidate, residual and initial
defect once, evaluate the native proof on each carried observation, and
apply the unchanged correction-ball conditions. Splitting can improve
the defect and Jacobian bounds without regenerating the reference.
There is no guarantee that a subdivision improves every proof or its
cost. Do not equate this general carried-chart mechanism with the
already implemented auxiliary bounding subdivision on the native
rectangular state domain.

#### Implementation details to settle without weakening the contract

- Prefer a checked typed adapter over pervasive dynamic casts and
  unchecked std::any access: candidate and evidence types remain
  specific to the producer, erased only at the common transaction
  boundary. The sketch illustrates the virtual contract; the concrete
  adapter design and ownership details are not yet fixed.
- Preserve native order/iteration adaptation and candidate selection
  (including exponential reference alternatives). The contract must
  allow a new global candidate at the same duration where the existing
  numerical method requires it. Common acceptance owns the decision to
  proceed/retry and invalidates all certificates of the old candidate.
  The first implementation uses a finite ordered sequence of native
  proposal slots at each duration. Common acceptance tries each candidate's
  complete configured covering transaction before moving to the next slot.
  An unavailable slot does not exclude other slots. All proofs and failed
  refinement geometry are discarded between candidates. Only exhaustion
  permits temporal retry. Rejected-slot numerical feedback is available
  to a transaction-local proposal cursor; it distinguishes unavailable
  candidates, unobserved roots, inconclusive roots and finite errors.
  Do not silently remove native alternatives or switch candidates on leaves.
- Preserve method-specific numerical constraints used during proof,
  including the existing posterior trial radius. AboveTolerance is not
  a mathematical counterexample; Inconclusive is not a finite certified
  radius. Do not substitute residuals or estimates for certificates.
- Reconcile this contract with the existing affine, symbolic, directional,
  inclusion and coordinated-accuracy dispatch boundaries, which may
  change charts or compose maps. Do not bypass these semantics by
  accepting a certificate in the wrong coordinates. Existing default
  behavior remains until the corresponding common path is qualified.
- The intended final mandatory contract applies to every applicable
  validated IntegratorBase implementation, not approximate solvers
  outside that hierarchy. Retain the legacy native entry points during
  the transition as needed; do not count a legacy completed-step wrapper
  as a genuine implementation of Generate/Certify. No new public
  partition switch or independent generator/certifier hierarchy is
  required at this stage.

### Implementation and qualification

Reuse the existing common fixed-duration transaction in
native_parameter_step.hpp and IntegratorBase::_certify_native_function
rather than invent a new splitter. Concrete changes are limited to
exposure of native candidate preparation, domain proof, assembly and
accuracy configuration, and delegation of acceptance/retry to that
transaction. Prefer shared numerical primitives and a uniform contract,
not per-backend orchestration. Keep all existing default paths and proof
semantics intact until the corresponding common path is qualified.
No solver may choose or inspect a partition policy.

The completion criterion is coverage of **all applicable validated
integrators derived from IntegratorBase**, not only SERIES and POSTERIOR.
Exercise real producers through the public step path with materially
different proof methods, then verify every applicable integrator and
supported configuration. Tests must distinguish accepted root, successful
refinement at unchanged duration, exhausted budget, fixed-duration failure,
temporal retry and certified recombination, with analytic or otherwise
independent enclosure checks as applicable. Preserve existing tests and
cross-platform CI. Record unsupported configurations or missing proof
primitives explicitly; do not silently fall back to a different proof or
claim that a fixture demonstrates production support. Do not enable
general production splitting or request policy benchmarks before the
common path is connected and qualified.

At this revision the common typed producer transaction is wired through
public step under an internal qualification gate for ordinary autonomous
PosteriorTaylorIntegrator, TaylorSeriesIntegrator and the DIRECT/SERIES
configuration of GradedTaylorSeriesIntegrator (fixed or adaptive orders),
its fixed-order DIRECT Gronwall and Gronwall-with-SERIES-fallback
configurations, TaylorSeriesBounderIntegrator, TaylorPicardIntegrator
with positive fixed or adaptive iteration budgets, positive-order
GradedTaylorPicardIntegrator, and ExponentialSeriesIntegrator (constant,
interpolated or graded forcing, without output compression). The default
dispatch remains unchanged.
The full cross-integrator and configuration qualification is incomplete.
The four-phase direction is binding, not a claim of universal support.

## Previous implementation scope — transfer historical bounding first (2026-12-19)

**HISTORICAL MAINTAINER DECISION: implement the historical Evolution numerical
bound subdivision in BoundedIntegratorBase for now; defer identification
of opportunities for other integrators until after that refactoring.**
This explicitly supersedes the earlier prohibition on modifying
BoundedIntegratorBase and the requirement that all proof families be
qualified before this first transfer. It does NOT authorize changes to
any concrete integrator or its numerical proof. The then-current general
IntegratorBase-only objective was not a gate for this bounded transfer;
the current authorization is stated in the active scope above.

The historical operation covers the entire native rectangular initial
state box, not merely the image of the carried parameter chart. This
auxiliary proof subdivision is explicitly distinct from a persistent
partition of the original carried chart. Retain all independent constant
parameters and the entire requested time interval. Reuse ParameterPartition
for failed-region refinement, take the hull of certified swept bounds
only if every leaf succeeds, then run the ordinary global flow construction.
No local solves, no extra tolerance, no solver-specific logic, no guard
criterion. Latest maintainer decision: **first descend with the native
unsplit bounder until a certified duration is obtained; then ascend
with covering certification.** Keep the last fully certified bound
and duration. Continue increasing duration whenever the current
covering is certified within the configured budget, including when
its actual maximum leaf depth equals that budget. Reaching maximum
depth in a successful covering does NOT terminate the ascent. Stop at
the caller's cap, when no larger representable proposal exists, or
return the preceding certificate at the first larger trial that cannot
be certified within the budget.
Carry the accepted native bounding partition (boxes and binary
split axes) and ascent level into the next numerical request. Always
obtain a fresh unsplit baseline first. Warm-start at the inherited
level on the new duration ladder. If that first trial fails, descend
through untested intermediate levels until a proof succeeds or the
baseline is reached. Otherwise ascend until the first failed trial
or the cap. Reuse boxes only on an unchanged root without a change of
coordinates; for ANY preconditioning, or a changed root, replay the
split tree on the new rectangle. Every trial needs fresh proofs. A
failed native baseline propagates its original failure; without it
there is no ascent. This supersedes both the one-shot fallback and the exhaustive
descending covering policy. Keep default behavior unchanged unless
explicitly enabled. Do not equate this with
a general pre-uniform error certificate or imply it transfers persistent
carried-chart recombination, which the historical bound routine did not
perform. No further work on non-bounded numerical methods in this phase.


**SPLITTING AND RECOMBINATION BELONG TO THE COMMON INTEGRATION INFRASTRUCTURE, NEVER TO AN INDIVIDUAL INTEGRATOR OR NUMERICAL FAMILY. SERIES IS NOT THE TARGET ARCHITECTURE, THE DEFAULT PROOF METHOD, OR A PRIVILEGED FIRST-CLASS CASE.**

## BINDING ABSTRACTION: CERTIFY THE FUNCTION, NOT THE IMPLEMENTATION

**THE SPLITTING/RECOMBINATION MECHANISM MUST BE COMPLETELY INDEPENDENT OF HOW THE GLOBAL FUNCTION IS PRODUCED AND HOW ITS NUMERICAL VALIDITY IS CERTIFIED.** This is the maintainer's explicit clarification of 2026-12-19.

**BINDING SCOPE LIMIT (updated 2026-12-19): SPLITTING POLICY AND ORCHESTRATION BELONG ONLY TO THE COMMON INFRASTRUCTURE.** Concrete integrators may receive the minimal numerical-interface changes authorized in the active scope above. They expose existing native operations without choosing a partition, splitting strategy or retry policy. This replaces the earlier base-only editing prohibition; its historical entries below remain a record, not current instructions.


The common layer receives one fixed-duration function candidate (or an opaque handle to it), its original parameter chart, and an operation that establishes the required numerical certificate on a supplied subdomain. It reasons about the certified error relative to the native accuracy target, proof inconclusiveness and the covering domains; it does not select, inspect, reconstruct or specialize the mathematical proof. The result must cover the entire forward reach and independent endpoint. Successful certification of a covering partition permits the ordinary global result to be accepted; successful certification of a parent permits recombination. A new duration needs a new candidate and new certificates.

**No splitting logic specialized to a bounder, a remainder formula, an integrator family, QR, a remainder representation, an accuracy controller or a dispatch branch.** These are not separate splitting work packages. They are implementation details behind the numerical certification contract and combinations to exercise in regressions. A bounder is neither a prerequisite for certification nor the universal certificate. Do not introduce a mandatory bounder, extra numerical proof or solver-specific split adapter. Do not move splitting to Evolution or perform independent integrations of leaves.

The historical Evolution SPRE22 code demonstrates that a covering-domain certification can be orchestrated without knowing the proof implementation: comparison_flow_bounds subdivided on failure of the requested-duration bound and used the aggregate bound for one global flow construction. The shared-map range/guard checks were a different operation. Neither is a reason to identify all numerical certification with bounding. A bound covering only a carried image cannot certify arbitrary points of a larger native rectangle. These mathematical obligations remain inside the proof producer, not in the partition algorithm.

**Implementation priority:** establish and use the actual common production function-certification contract. Reuse the existing ParameterPartition and fixed-duration transaction; do not add another independent orchestration path or a bounding-only campaign. Do not count test-injected proof callbacks as automatic production certification. If the current function abstraction has already discarded the information needed for a sound subdomain certificate, identify the precise interface/representation boundary and refactor it without changing native proof semantics. Do not recover a smaller remainder by merely restricting an already uniform remainder. The absence of a common existing hook must be reported concretely, not used to restart a per-integrator or per-configuration campaign.



- The final design MUST support every applicable existing integrator and numerical proof strategy, independently of bounder, affine preconditioning, remainder representation and optional accuracy controller. Do not equate integrator independence with using the same mathematical proof for all methods.
- There MUST be one common fixed-duration transaction and one common implementation of splitting, recombination, temporal retry, covering-certificate association, global result assembly and atomic history/partition publication. Numerical backends supply only their native candidate construction and method-specific proof/assembly primitives through a uniform contract. They must not own or know the partition policy.
- The ONLY trigger for splitting is inability to certify the requested numerical duration using the actual native numerical conditions. Test inherited leaves at that exact duration before any temporal reduction. Keep one immutable global candidate; no per-leaf integration, model materialization, artificial observation/guard/width condition, or replacement of a native proof by another method.
- **NO BACKEND-BY-BACKEND MIGRATION CAMPAIGN. ORTHOGONALITY MUST BE STRUCTURAL.** Implement splitting and recombination once, at the common numerical certification level; integrators must not know whether partitioning exists or is enabled. Do not organize the work as separate backend-specific splitting implementations. All applicable validated integrators must implement the same numerical contract and be qualified before claiming completion. The proof-site inventory and the SERIES/POSTERIOR experiments are evidence for locating the shared abstraction, not a migration roadmap. Reuse the actual shared pre-uniform certification operations and common dispatch seam; add only the minimal producer-interface connections where the existing interface cannot expose the required evidence. If a necessary common hook is missing, establish this from the source and identify the minimal shared refactoring needed; do not assume that a universal hook already exists, silently substitute a different mathematical proof, or claim orthogonality without demonstrating it. Validate the shared mechanism through the public path with substantially different numerical methods. No solver-specific production splitting dispatch.
- The existing SERIES experiments are useful proof primitives and regressions, NOT a mandate to finish a separate SERIES pipeline first. Retain them only insofar as they serve the common design. The previous revert of backend-specific PosteriorTaylorIntegrator splitting is a precedent that MUST NOT be repeated in another backend.
- Preserve the native mathematical proof and error tolerances, the original carried parameter chart, all existing policies and default behavior. A numerical certificate must cover the entire forward reach and independent endpoint. Do not enable production partitioning or request CVDP23/SPRE22 benchmarks until the common numerical path is actually connected and tested.
- At the start of each continuation, reread this section and the current binding contract below, inspect the remote HEAD and CI, and check the proposed increment against ALL these requirements. If an historical journal entry or previously proposed next step conflicts with this section, this section takes precedence. Do not treat historical experiments as approved architecture.

## Binding current contract — requested numerical duration first (2026-12-18)

This section supersedes the later experimental supplemental acceptance and guard
benchmark entries below. Those entries record historical work, not approved
design. The maintainer explicitly reaffirmed that the only trigger for
numerical splitting is failure to certify the requested numerical time step.
A safety guard, observation region, physical width/volume or failure of a
property check on an already validated map is not that trigger.

For each numerical request, start at the requested duration h and the last
accepted partition on the original parameter chart (the full root initially).
Prepare one global candidate for exactly h. Check the actual numerical
certification conditions on each inherited leaf, before allowing the solver
to choose a shorter duration. If any leaf fails, refine only failed leaves
using the existing radius-weighted Jacobian column criterion; keep successful
certificates of the SAME candidate. If the partition cannot certify h within
the permitted depth or the policy disallows further refinement, reject the
entire candidate and retry h/2 from the last accepted geometry. Prescribed
durations must either certify exactly h or fail. No partial step publication.

If all inherited leaves certify, REACTIVE_ONE_LEVEL_RECOMBINATION may prove
each original sibling pair's parent independently, once, and prune only
certified parents. Do not coarsen after refinement in the same attempt.
REACTIVE_REFINEMENT_ONLY omits recombination. STATIC refines until the first
accepted partition on the chart, including a successful root, then never
changes that geometry; a later failure goes directly to temporal reduction.
An unsuccessful first trial never freezes the partition.

One global map, no local integration or materialization, no geometric
threshold, no leaf-count cap, no time-axis splitting. The numerical method
provides its own fixed-duration candidate and sound domain-dependent proof
evidence; the common infrastructure owns all partition policy, the retry
decision and the association of the final covering certificates. Do not
change a method's mathematical proof, tolerances or replace it with a
different method under the name of splitting. The proof must be obtained
before the relevant domain-dependent quantity becomes a global uniform
remainder. In particular a native solve on the hull of all carried initial
states must not be certified using bounds that cover only a subset of that
hull. A local chart is not the original parameter chart. A global bound
or remainder must be sound for all covered fibres and all time slabs,
including the independent endpoint.

The optional accuracy controller, affine working chart, remainder policy,
and bounding method must not select or own the splitting policy. No changes
required to any pre-campaign public API or its default behavior. Work on
Integration/main. Do not run or request further CVDP/SPRE policy benchmarks
until the fixed-duration numerical certificate path is actually wired and
tested. Use benchmarks/ as executable prefix in reproduction commands.


## 2026-12-17 — Numerical benchmark migration

Source: [Evolution splitting c644381](https://github.com/ariadne-cps/evolution/commit/c64438110d6d128da36b4d8ae5a3dfa9fe83137b).
The old branch and its [design journal](https://github.com/ariadne-cps/evolution/blob/c64438110d6d128da36b4d8ae5a3dfa9fe83137b/doc/splitting_design.md) remain historical references. Do not merge the Enclosure changes.

Numerical partitioning belongs in Integration; hybrid guards, resets, genealogy and semantic branching remain in Evolution. This increment is a benchmark harness, not a production partitioned request/result API.

Both benchmarks carry the native ValidatedIntegrationStep intact. Autonomous groups own separate charts; shared groups use one chart and many subdomains. CVDP23 uses mu=1, b'=0 with b in [1,3], ARCH radius partition, order 5/5, QR, 1e-7 step error, interval policy and history-based 0.02 cap. The existing benchmark_CVDP uses a different fixed-parameter instance and is unchanged. SPRE22 transfers only approaching-mode native QR/symbolic continuation (32 generators, 8e-5, default orders, directional continuation disabled), x/y partitioning and strict x<-100 guard. Its default horizon is 10, observation window 1. No hybrid automaton, prescribed-step composition diagnostic, plotting or recombination is imported. No successful full approaching run is assumed.

Initial charts use the integrator's FunctionPatch factory. CVDP autonomous child identities are created directly; SPRE uses restriction of the parent identity. The exact dyadic clock is retained, the dispatched cap rounded downward, and returned reach/endpoint parameter domains checked. A failure in any group rejects the common observation window. SPRE retains the legacy apply guard gate independently of the diagnostic bounding method.

Function supports range(domain, BoundingMethod::Native), Bernstein and Combined on polymorphic patches. Legacy apply is distinct from Native, whose subbox bound uses validated pullback. No diagnostic bounding result is fed back to the integrator. Each selected method observes the same native reach slabs and endpoint. Combined uses Function's intersection implementation.

## Reproduction

From the Integration build directory:

    cmake --build . --target benchmark_cvdp23 benchmark_spre22 -j 16

    ./benchmarks/benchmark_cvdp23 --mode both --duration 0.5 --range-evaluation all --concurrency 16 --samples 1 --warmups 0 --csv cvdp-t05-bounds.csv

    ./benchmarks/benchmark_spre22 --mode both --duration 10 --fixed-step 1 --partition-depth 2 --range-evaluation all --concurrency 16 --samples 1 --warmups 0 --csv spre-t10-bounds.csv

First run short smoke tests (duration 0.02 for CVDP and 1 for SPRE, partition-depth 1). Default range-evaluation is apply. The all setting runs apply, Native, and Bernstein/Combined at binary depths 0, 2, 4. A single Bernstein/Combined depth is selected with --bernstein-depth N. In SPRE apply is always evaluated as a separate row for the guard gate. Other options include --mode, --parallel-patches, --step-maximum-error, --qr-tolerance, --spatial-order, --temporal-order, --symbolic-remainder and --require-safe. Order zero selects the integrator default (SPRE). No --plot flag.

CSV has one row per sample, representation and bounding strategy. Widths are componentwise maxima of local box widths, not widths of the hull of all local images. Final widths/errors refer to the last fully accepted observation window; maxima/work can include a failed window. Native metrics and campaign_total_ms are repeated on all strategy rows; do not sum them over rows. Range work sums per-group elapsed strategy times (overlapping for autonomous groups), not CPU time. In shared mode it includes elapsed parallel batch evaluation/reduction. Campaign total includes all selected methods; a separate apply-only run is needed for exclusive wall-clock baseline.

Historical CVDP23 T=0.5: 467.435 s autonomous and 264.681 s shared; x2 final max local widths 0.110893 and 0.127289 respectively. Shared symbolic32 and order6 did not close the gap. These are historical measurements, not qualification of the new Function revision or migration.

Baseline revision: 10d8cd8596c84b2949da6b29b7425d405519adfd; Function d163749; Threading dbaf62b. All five functional Integration/splitting workflows passed on the baseline, before this migration. Functional workflows are enabled for splitting.

Validation of the migrated benchmarks: static source review only. No local build or benchmark executed. Verify numerical reproduction and exact coordinate mapping before choosing production partition and adaptive bounding policies. No production solver modifications in this increment.

## 2026-12-17 — Tree dependency and partition representation decision

Use Ariadne Tree's existing generic `DerivationTree<Object, Metadata>` (Tree main 3cc3bc0) for the numerical partition, with a binary invariant imposed by Integration. Node objects describe exact parameter boxes; metadata can record the selected split axis. Only the leaves form the current partition. The generic Boolean `BinaryTreeNode` has different membership and automatic reduction semantics and is not used. No new tree container, trajectory genealogy, autonomous model materialization or multiple-model abstraction is required.

Replace the direct Threading dependency with Tree, which already depends on the same Threading revision dbaf62b and the same Foundation revision 6fab105 as the Function chain. Logging remains transitive through Tree/Threading. The CMake dependency checks explicitly enforce compatible Build, Foundation and Logging revisions. This increment changes dependency wiring only; it does not yet introduce the production partition API or change step certification. Cross-platform build and CI remain to be verified.

### Python binding dependency closure

The installed Integration extension failed to import on Ubuntu with an undefined `tree_module(pybind11::module&)` symbol. Build generates the extension entry point from all registered Python modules, but the Integration binding interface still linked only Function after the C++ Tree dependency was introduced. Link `pyariadne-tree` through `pyariadne-integration` and explicitly require its target during configuration. This propagates Tree's registration and binding objects through the existing interface mechanism, without separately registering modules or duplicating Foundation. Add a Python regression exercising Tree creation, metadata, children and pruning through the combined Integration extension. Verify both build-tree and installed-extension imports in existing CI. No C++ algorithm changes.

## 2026-12-18 — Adaptive partition contract and isolated implementation

All five functional workflows passed at Integration 88d0405 after the Tree Python linking fix. The partition is a numerical certification aid, never a set of independently evolved models. Start with the root box only. The sole refinement limit is `maximum_partition_depth` (root depth zero; zero disables refinement). No total-leaf budget, predefined partition, quadtree, geometric threshold or local model materialization. A failed leaf at the maximum depth rejects the entire candidate. The original Enclosure zeroth-order split criterion chooses the largest radius-weighted sum of Jacobian column magnitudes on the failed box; ties select the first positive maximum. No positive score or no strict bisection means the leaf cannot be refined by this criterion.

`ParameterPartition` wraps `DerivationTree<ExactBoxType, PartitionMetadata>` with a binary invariant. Root and leaf queries expose only exact boxes. The shared immutable partition is copied by handle; a trial copies only the tree geometry and metadata into private storage. Node IDs are never exposed or transferred between owners. The certification callback must evaluate all required local conditions on the same immutable numerical candidate; a false return is a failure to prove, not a proof of invalidity. The shared state map is used only for the axis heuristic. No local function patch is constructed. The original derivative interface is obtained once if refinement is required.

On every trial first certify inherited leaves. If all succeed, independently certify the parent of each original pair of sibling leaves and prune only successful parents. Newly formed pairs are not reconsidered until another step. A failed coarsening does not reject the candidate. Otherwise refine only failed leaves; never recertify successful leaves of the same candidate and never attempt coarsening in that trial. Depth exhaustion, inability to bisect, or a propagated error leaves the input partition unchanged. A rejected candidate must not replace the previously accepted partition. A new duration or new candidate needs fresh certificates. This isolated layer is sequential; independent certificate evaluation can later be parallelized without concurrent tree mutation.

The caller establishes chart provenance and chooses the state map relevant to the candidate. The isolated API does not yet change the integrator, request/result or controller; it cannot reduce a time step itself. The next increment must identify exactly which existing numerical certificates can benefit from subdivision, pass the certified candidate's immutable map and domain predicate, and publish the partition only with the accepted step/history. Handle chart changes explicitly, rather than silently reusing boxes in a different coordinate system. No default positive depth is selected yet.

Tests exercise root-only success, axis selection and deterministic ties, uneven reactive refinement, partial and one-level coarsening, changed splitting direction after regrowth, depth-zero rejection, failed trial rollback, predicate exceptions, incompatible charts and singleton coordinates. Static source verification only; the new tests and actual numerical integration are not yet executed.

## 2026-12-18 — Common structured-step partition and range contract

All five functional workflows passed on d0c6a1b. Extend the existing common result and continuation request rather than introduce a parallel result family. A reach range query inserts the slab's complete time interval at the reported time index, preserves all non-time coordinates, and bounds the original map on the resulting subbox with the selected Function range method (initially Bernstein depth zero). The endpoint query uses the independent endpoint model. Both reject invalid subboxes; neither constructs a local map or changes the global native bound. The numerical time axis is never a partition axis.

The common result can record a partition only after an explicitly supplied domain-sensitive certificate succeeds for the same fixed candidate. Its inherited partition is copied into every previous-step request constructor, including externally conditioned continuations. A fresh request carries no partition. All reach parameter domains must exactly match the endpoint chart for this initial partition certification contract; no implicit handling of added coordinates. Reconditioning that retires a chart and local numerical restarts must clear the inherited metadata. A failed supplemental certificate leaves the result and inherited partition unchanged. No extra automatic acceptance condition or public controller predicate is configured here.

Important integration boundary: the existing CoordinatedAccuracyController charges uniform certified native local radii, Horner errors and fresh physical error bounds. A subdivision of the original carried parameter chart cannot in general reduce those already assigned remainders. The native local solver may operate on a different physical or affine chart. Do not retry the same uniform-radius check on each partition, nor treat a narrower enclosure of a previously certified flow as a new ODE proof. A useful next numerical certificate must bound a domain-sensitive defect, inclusion or error contribution before it becomes a uniform remainder, on the shared carried chart. Only then should depth exhaustion trigger a temporal retry in the controller. No new positive default depth, native acceptance condition, or artificial width target is introduced by this increment.

Regression: a shared polynomial tube x(t,p)=p-p^2+t (p in [0,1], t in [0,1/8], time in coordinate zero) and its independent endpoint. The root Bernstein control hull cannot prove the supplemental bound [-1/8,7/16], whereas both halves can. Test depth-zero failure, successful reactive bisection, inheritance, failure rollback, certified coarsening, original map identity, range-domain errors and rejection of box-only results. This is a mathematical range-certificate regression, not evidence that native step acceptance has become partition-aware. New tests require CI verification.

## 2026-12-18 — Selectable adaptation policies

Keep the numerical splitting infrastructure independent of CoordinatedAccuracyController. The native integrator owns certification and temporal retries; the optional controller continues to coordinate accuracy, never a prerequisite for splitting. The next native configuration belongs to IntegratorBase, not CoordinatedAccuracyConfiguration.

The previously agreed strategy is now the explicit default ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION. Add REACTIVE_REFINEMENT_ONLY as an alternative useful for isolating the cost and benefit of recombination; it preserves inherited certified leaves and still refines failures. The same geometry, original radius-weighted Jacobian axis selection, depth cap, certificate and transaction rules are used for both policies. No policy can accept an uncertified leaf or prune without proving the parent. Policy is selected per candidate, independent of stored geometry, and passed through ValidatedIntegrationStep::certify_parameter_partition. The enum is a closed set of implemented strategies, not a user callback capable of bypassing proof. More strategies can be added here without changing the tree representation. Unrecognized values are rejected before invoking the predicate. Existing callers retain the one-level policy by default. Regression checks the different certification call sequences, policy changes on the same inherited partition, selective refinement and depth rejection under refinement-only, invalid policy and forwarding through the common step interface. No automatic native partition acceptance or new integrator configuration knob is introduced until the native certificate consumes it.

### STATIC adaptation policy

Add STATIC: start with the root and refine failed leaves only until the first successfully certified candidate, within the same depth cap. Preserve that accepted partition on the same chart thereafter: no further splitting and no recombination, even if more depth is available or a coarser partition would certify. Reevaluate the inherited leaves for every candidate; a single failure returns no certified partition, so the numerical caller must reject the duration and retry at a shorter duration if adaptive (a prescribed step must fail). A failed first trial does not freeze the geometry; the first accepted step may still refine on a subsequent duration attempt. A first successful root-only certification also freezes the root. Record successful certification separately from tree shape to distinguish the fresh root from an accepted root; immutable copies preserve this marker. Switching from either reactive policy to STATIC freezes the already certified geometry. A fresh chart starts a fresh partition. No change to the default policy, axis criterion, maximum depth, global model, or controller independence. Tests cover failed initial certification, initial refinement, later rejection below the depth cap, unchanged geometry on successful retry, root-only freezing, switching policy, and a real Bernstein range certificate through the common step API. Actual temporal retries will be connected at the native numerical certification site; the present layer reports failure without changing duration. CI not yet verified for this increment.

## 2026-12-18 — Revert backend-specific certification; common physical acceptance contract

The three policy revisions passed all five functional workflows. Revert 7b92a08 with 721d3be (tree identical to verified 467e220): do not implement splitting in PosteriorTaylorIntegrator or repeat that implementation in each backend. Splitting orchestration must be independent of integration method, affine preconditioning, remainder policy, optional coordinated accuracy and bounding method. Native methods must not know the partition policy.

The current common numerical dispatch receives fully validated reach/endpoint maps, not an unvalidated candidate with a uniform proof interface. Native Gronwall, Picard, posterior and inclusion proof obligations differ; a narrower range of an already valid map cannot be represented as a new native ODE certificate or a smaller uniform numerical radius. A future native-proof contract must expose domain-sensitive evidence before the corresponding uniform bound, without placing the tree or retry policy inside a solver. This increment does not invent a universal native proof.

Implement a single optional common physical step acceptance layer. The caller explicitly supplies a domain-sensitive predicate for the complete immutable validated step, a maximum depth and a policy on the request. This is a supplemental acceptance condition (for example certified containment in a requested observation region), not a new local solver, a hidden width threshold or a waiver of native accuracy. The native dispatch is unchanged and runs without the outer condition, including in working-coordinate subrequests and retuned clones. No per-backend capabilities or dynamic type checks are introduced. A fresh continuation inherits only the accepted geometry; explicitly choose the current condition on each request. Keeping the condition at request scope avoids retaining callbacks or accidentally applying a physical condition to cloned local integrators. No default positive depth is selected.

The common dispatcher certifies the inherited partition or fresh root against the completed physical reach and endpoint. On failure it halves the actual returned duration (downward rounded, positive, above the existing minimum), retries from the original immutable request and inherited partition, and publishes only a successful complete result. Exact requests reject rather than shorten. Native failures and other exceptions propagate. All three policies use this same loop, including STATIC after the first acceptance. The existing common-chart requirement still applies; no silent projection or chart relabeling. The controller, if present, only supplies the initial cap and its existing native evidence: discard rejected per-candidate evidence before retrying and keep accepted history immutable. Report partition retries separately from native accuracy retries; suppress immediate recovery after such a retry. The no-controller path calls the same dispatcher. No new controller.

Regression uses two actual native Taylor-series backends and the analytic global map p-p^2+t. An explicitly required physical range condition fails for the root Bernstein hull at h=1/8 but passes on both halves; root-only must halve. A later real physical bound forces halving even with splitting, and a relaxed bound permits only the recombining policy to merge. Check the original chart, immutable inherited geometry, prescribed-step failure and disabled path. No performance result yet; CI required. This is a functional benchmark foundation for explicit parameter-sensitive common step conditions, not evidence that native local integration time/accuracy has improved. Extending the native proof contract remains a separate unresolved architectural task.

Publication review: the restored 721d3be revision passed all five functional workflows. Correct the prescribed regression to use an existing continuation request constructor. Add a public controller regression for a constant drift and an explicit physical bound, covering ordinary and QR execution, interval and symbolic remainders, standalone dispatch, duration-only coordination and active composition targets. Expect one outer halving, separate retry evidence, retained original chart and continuation types, and unchanged accepted history after a prescribed failure. These tests are not a benchmark of intrinsic native integration accuracy and have not yet been executed.

## 2026-12-18 — Common policy benchmark on main

Rebase and fast-forward merge into main at b4a70b3; tree identical to green splitting 722917c, Function gitlink unchanged. Continue on main only. Add benchmark_parameter_partition, a controlled experiment for the common physical acceptance layer, not a test of native remainder reduction. The fixed timed workload is x'=a(1-a)(1-3t/2), a in [0,1], x0 in [-1/128,1/128], T=5/4; exact solution x0+a(1-a)(t-3t^2/4) stays inside the same physical observation box [-1/32,7/32] for the entire horizon. Compare root-only Bernstein, STATIC, REACTIVE_REFINEMENT_ONLY and REACTIVE_ONE_LEVEL_RECOMBINATION with identical native solver settings, same time cap (default 1), same observation box and same horizon. Exact polynomial Bernstein hull on the full first unit slab may be wider than the target while both parameter halves fit; actual native step choices may differ, so no claimed step count or speedup before execution. Use TaylorSeries and GradedTaylorSeries, optionally QR and symbolic remainder, without a controller. Analytic sample checks and static geometry invariance checked independently of timing. CSV includes raw sample wall time, common step time (including partition/certificate cost), predicate time, calls including rejected trials, range query count, accepted durations, partition retry count for successful calls, leaf/depth statistics, accepted prefix, final uniform endpoint error and failure text. Root-only failure is retained, not restarted; all campaigns run even if a policy does not complete. Rotate policy order, use standard Benchmarking runner for warmups/samples. No change to production kernels, no artificial native accuracy target, no change to default integration behavior. Native method-specific proof obligations still need a shared pre-uniform evidence contract to exploit the partition for local error certification; the present benchmark only measures actual common containment and adaptation. New executable requires build/run verification.

## 2026-12-18 — CVDP23 adaptive guard benchmark

The developer ran partition.csv and partition_qr_symbolic.csv (24 rows each, 3 samples, 2 solvers, 4 policies). All 48 runs completed T=1.25 in 6 accepted steps; 0 partition retries, 0 failed certificates, 1 leaf and depth 0 throughout. The final endpoint error was 1.1174120045221682e-15 for interval and 7.3552275381416621e-16 for QR/symbolic. The workload did not discriminate adaptation because the native bounder capped the first step at 0.2 (maximum accepted step approximately 0.2173913). Timing differences do not establish an adaptation benefit.

Reuse the existing uncertain-coupling CVDP23 workload and ARCH safety guard y1,y2<2.75, factoring the field/domain/guard into a shared benchmark header without changing the historical comparison. Add benchmark_cvdp23_adaptive on main. The benchmark uses a single shared chart, GradedTaylorSeriesIntegrator, QR and the same order/error defaults and duration proposal cap 0.02 as the previous CVDP23 campaign. The root and three policies use exactly the same Bernstein depth-zero guard over every complete reach slab. No artificial bound on physical width, volume, native accuracy or number of leaves. Start at the root; retry a shorter duration if the actual guard cannot be proved under the policy and depth limit. The benchmark retains incomplete prefixes and records certificate work including rejected attempts; the accepted-step trace records geometry changes, retries and final endpoint ranges. Record widths and products of four dynamic-coordinate bounding-box widths (exclude fixed b), for the hull and individual leaves. These are diagnostics, not the actual reachable-set volume or a refinement criterion; different leaf images can overlap. Extra endpoint range diagnostics have separate timing. No native solver or API changes. A full cycle may be expensive or fail due to native uniform error or the guard; start with short smoke runs. The varying volume alone does not establish a need for subdivision, and the guard may remain inactive. Do not claim improvement of native integration accuracy from this benchmark. Need the common pre-uniform numerical evidence contract for that objective. CI/build/run of the new executable pending.

## 2026-12-18 — Correct the native certification boundary

Parent b091674 (all five functional workflows passed). The maintainer rejected
the additional physical-acceptance condition as a splitting trigger and
reaffirmed the requested-duration-first diagram. The common dispatch at
722917c (rebased b4a70b3) and the two subsequent policy benchmarks are not
implementations of that requirement. The timed analytic workload and the
CVDP23 guard runs kept one leaf; their results do not qualify splitting.
Remove the three erroneous increments at the content level, using the
verified three-policy tree c97980d8 (rebased ed68a5d) as the base. Keep this
journal, the original reference benchmarks, the Tree/Function dependencies,
and all earlier partition/range/continuation tests. Only the additional
predicate-dispatch API and diagnostics introduced by the rejected increment
are withdrawn; no API present before the campaign is removed. No reset of main.

Introduce src/native_parameter_step.hpp as an internal numerical orchestration
contract, not a public alternate solver. One fixed-h preparation, one shared
candidate with a state map on the original chart, and an actual numerical
proof callback returning typed evidence on a subdomain. Existing
ParameterPartition selects all refinement/recombination decisions. Final
evidence is taken only from the successful covering leaves, discarding
proofs for a rejected duration and children pruned by a certified parent.
The existing minimum duration is supplied by the caller; no added arbitrary
retry cap. Prescribed duration never shrinks. Reject a provider that already
shortens h. No exception masking, automatic new accuracy target, per-backend
capability flag or controller dependency. The driver is generic in evidence
type and proof algorithm; the original solver's numerical obligations must
be preserved. Only after a complete certificate may the caller assemble
one sound global result and publish history.

New test_native_parameter_step uses an actual numerical defect proof with
the existing posterior correction theorem for x'=a(1-a), x(0)=a and a
single constant-in-time point polynomial p(a,t)=a. Its root Bernstein
defect at h=1/2 is 1/4; both halves prove 1/8 against the same trial radius
3/16. Root-only must halve; the three policies initially accept the
requested h with one prepared candidate. Test prescribed-step behavior,
static freezing, reactive one-level recombination with current parent
evidence rather than pruned child evidence, inheritance and minimum-duration
failure, and rejection of a provider that silently shortens the request.
The test uses the theorem as a real numerical proof example, not as the
common algorithm or a replacement for existing integration methods.

Remaining blocker: the existing native kernels are still monolithic in
different ways. EulerBounder::_compute selects and can reduce h before the
native solve; bounded and single-flow integrators also retry internally;
Taylor/Picard/graded, posterior and exponential kernels establish different
proof obligations before returning validated maps. The common dispatcher
cannot recover unvalidated fixed-h evidence from such results. Next
migrate the existing numerical preparation and proof sites to this
contract, including the bounder stage and the original carried chart,
without putting adaptation in a backend. Do not enable production
partitioning until those actual proof paths are connected. This increment
does not yet increase a native integrator's accepted time step.
Static source review only; functional CI and native benchmark execution
remain pending. No dependency, pre-campaign API or numerical kernel change.


## 2026-12-18 — Expose fixed-duration bounding proofs

Parent 653f882. The five functional workflows were still running when
this increment began. The first premature temporal decision in several
existing integration paths is bounding, not the uniform remainder test.
Expose a non-pure BounderInterface::try_compute_fixed operation for
exactly h with the original field convention and a typed optional bound.
Both built-in Euler and Exponential bounders implement it using their
existing numerical conditions. The handle forwards it. A custom bounder
that only implements the old adaptive interface remains source-compatible;
its new fixed-duration operation explicitly reports unavailable rather
than calling compute and silently retrying. No policy or partition state
enters either bounder.

Extract the Euler Lipschitz cap and single expansion/refinement proof from
_compute. The existing adaptive API preserves its initial cap, original
retry recurrence, widening, contraction and refinement counts. The new
entry point tests the same Lipschitz limit at h and then makes exactly
one proof attempt. Extract the exponential duration-independent
linearization preparation; both entry points use the existing
certify_bound theorem unchanged. The adaptive exponential path retains
its original halving loop and error propagation. The fixed path converts
only a numerical BoundingNotFoundException into an inconclusive proof.
No artificial acceptance condition or alternate integrator.

Test through the common native_parameter_step driver using the real Euler
bounder for x'=-x^2 and one shared initial state map x0=p(1-p).
The original parameter chart is [0,1]; root Bernstein state upper bound
1/2 gives an initial Lipschitz cap of 1/2, whereas each half gives 1/4
and cap 1. At requested h=3/4 root-only must halve, while a partition
can retain h. No local flow model is generated. This certifies the
a priori bound stage, not the full integration error. Test the identical
bound returned by each built-in fixed and adaptive entry point when the
latter accepts h, handle forwarding and dimension errors. Keep all
previous bounder and partition regressions unchanged.

This is a numerical proof stage, not a production partitioned step.
Leaf flow bounds apply to their mapped initial fibres only; they cannot
be passed as global rectangular flow bounds to certify a solver over a
larger physical initial hull. Still need to connect the actual candidate
construction/defect and other method-specific numerical acceptance
checks on the shared original chart, assemble a single certified
reach/endpoint result, and publish geometry atomically. No production
splitting setting enabled yet. No benchmark or dependency changes.
Static source verification; CI/build/run not yet established.


## 2026-12-18 — Separate the existing SERIES derivative evidence

Parent ef390e3. All five functional workflows passed both 653f882 and
ef390e3, including the numerical correction and fixed-duration bounding
regressions. Keep the requested-duration-first contract at the top of
this journal. Do not introduce any additional triggering condition.

The ordinary Taylor and GradedTaylor SERIES kernels currently combine
centre coefficients and validated derivative ranges immediately into a
Taylor model with a uniform error. Extract these existing numerical
operations in internal src/series_flow_evidence.hpp. The fixed reference
chart (state, absolute forward time, fixed parameters) is distinguished
from a carried parameter chart. The centre jet is independent of the
range jet; the latter can now be computed without constructing a local
flow model. Existing classical assembly and graded flow_differential /
flow_function remain the production assembly, with the same orders,
sweepers, acceptance tolerances and numerical method. The ordinary
TaylorSeriesBounder path shares the classical range and assembly code.
The graded centre proposal reuses the centre recurrence. The original
affine Procedure recurrence still evaluates the physical Procedure and
retains separate local and physical flow bounds; split its centre and
range branches and reuse the same graded assembly. No partition tree,
policy, or temporal adaptation is introduced into an integrator.

Important mathematical precondition: Taylor derivative ranges must cover
the trajectories involved in the Taylor remainder theorem, including
interpolation from the fixed global expansion centre. A range bound of a
carried leaf alone does not establish that precondition. Do not assemble
a full native rectangular flow patch from derivative evidence valid
only on carried leaf fibres. The next step is a common error certificate
for one immutable selected polynomial on the original carried chart,
with each leaf's actual derivative evidence (and corresponding
interpolation-region proof), followed by sound global assembly. In
particular, the point coefficients selected by legacy global assembly
depend on the derivative intervals. They cannot be selected separately
for each leaf and treated as the same polynomial. The existing SERIES
point selection and acceptance are unchanged in this refactor; no
alternate selection policy is enabled.

Regression exercises the actual ordinary and graded numerical recurrences
for x'=x^2, compares the separated full-domain assembly with the existing
public flow_step and checks analytic inclusion at a nonzero endpoint.
It also obtains a narrower classical derivative range with the same
centre recurrence and no restricted flow model. Existing functional,
affine, symbolic, and adaptive regressions remain unchanged. No
production splitting setting enabled, no benchmark requested, and no
API or dependency change. Static source verification only; CI required
for the new commit. Remaining native Picard, posterior and exponential
proof sites still need to be connected to the common fixed-h transaction.


## 2026-12-18 — Fixed-reference SERIES coefficient certification

Parent 041db7e. Ubuntu and macOS passed, Windows/Coverage/Sanitizers
were still running at preparation. Follow the binding contract above.
The existing SERIES method represents its Taylor remainder using
interval-valued coefficients, then selects their midpoints and collapses
their radii and swept terms to one uniform error. A domain-specific
certificate can use the same coefficient intervals before that collapse.

Expose classical_series_coefficients and graded_series_coefficients
using exactly the native normalized differential scaling and the existing
centre/range degree selection. The evidence is a collection of interval
coefficients on the fixed symmetric reference chart, not a local model
or a validated flow on that rectangle. Select one point reference using
the existing native assembly and sweeper with supplied reference range
data, then discard the unproved uniform radius only as a point proposal.
Do not select a different polynomial when a leaf fails. For each
observation, compare every coefficient interval with the corresponding
retained point coefficient, including coefficients discarded by cleanup
and absent terms. Sum outward upper bounds of the coefficient differences
weighted by the supremum magnitudes of the normalized monomials on the
observation. This is the original interval Taylor series representation,
not a residual-based replacement of the native mathematical method.
The reference polynomial and derivative coefficient chart must match
exactly. Nonfinite evidence rejects; invalid inputs throw. This utility
does not select a partition, alter a duration, or use property checks.

Regression uses the real order-two classical SERIES recurrence for
x'=-x^2, x0=p(1-p), p in [0,1]. The global reference initial domain is
[0,1/2], centre 1/4, with a valid supplied reference bound [-1/2,1/2].
The fixed point is selected by existing assembly; for each leaf obtain
actual derivative ranges over the analytically certified positive
forward-invariant interpolation box [0,max(x0,1/4)]. At h=1/8 the
root-only coefficient error exceeds the native tolerance 1/32;
both halves certify h against that same tolerance. Root-only halves;
the common driver keeps one reference when refining. After full cover
compose that point once on the carried chart and attach the maximum
component error, checking the forward reach and independently evaluated
endpoint against the exact solution and the same tolerance. The
rectangular native chart is NOT published as a certified flow. The
graded regression uses the original recurrence and an existing threshold
sweeper and checks that swept terms are accounted for. No local integration.

This connects real SERIES coefficient proof evidence and global assembly
in a targeted regression. It is not yet a production partitioned request:
the general interpolation-region bounding, reference selection when root
bounding cannot certify, graded adaptive orders, Picard/other numerical
providers, common conditioning/continuation/controller assembly and
publication still require wiring. In particular do not infer general
proof of the interpolation region from a leaf's state image alone.
No default behavior, public API, benchmark, dependency or integration
policy change. Static verification only; CI required for this increment.


## 2026-12-18 — Correct the classical SERIES regression's order

The de671ff functional CI failed on all five platforms because
test_native_parameter_step/classical_series_partition_proof accepted the
root at h=1/8, contrary to its expected h/2. The test described a
degree-two flow but supplied a degree-two field jet. Algebra's
Vector<Differential<X>>::_flow constructs a flow jet with degree
min(min(df.degree(),dt0a.degree())+1,dx0.degree()); the existing
classical_series_centre_derivatives and range_derivatives thus returned
degree THREE in this test. The centre/range assembly takes the degree
of the flow jet, so the actual remainder terms differed from the
degree-two analysis. This is a regression setup/expectation error,
not evidence of an adaptation error. Correct the field jet degree
to one, explicitly assert the actual centre/range flow degree is two,
and check the numerical radii directly before any policy invocation:
root at 1/8 above 1/32, both halves at 1/8 at most 1/32, root at 1/16
at most 1/32. Keep the same equation, chart, initial map, global
reference box, numerical tolerance, requested and expected accepted
durations, depth, preparation count and analytic reach/endpoint
inclusion checks. No production code, policy or tolerance change.
Static verification only; new CI required.

## 2026-12-18 — Certify the SERIES interpolation region at fixed duration

Parent 70303ae; all five functional workflows passed. Connect the existing
fixed-duration bounder proof to the missing SERIES remainder precondition.
For a state observation inside the fixed reference chart, form the exact
rectangular hull with the global expansion centre. Bound all trajectories
from this enlarged initial box for the original absolute forward interval
and the full fixed-parameter domain. This covers the spatial interpolation
segments required by the existing classical and graded recurrences; a bound
only on the observed initial fibres does not. Autonomous and parameter-only
fields are projected to the timed convention without changing the equation.
The configured bounder supplies its own proof; no shorter duration, local
flow model, independent partition policy or alternate numerical method.
Invalid geometry throws; an inconclusive fixed-duration proof remains nullopt.
The resulting bound is not valid for arbitrary initial values in the reference
rectangle. Existing coefficient and partition regressions remain unchanged.

New regression uses the real Euler bounder at nonzero initial time on
x'=-x^2: a small observation admits h=3/4 by itself, but its hull with centre
1/2 fails the existing Lipschitz condition. With centre 1/4 the same h is
certified, and the bound agrees with direct bounding of the interpolation
hull for both field conventions. Also use a numerical interpolation bound
in the existing classical coefficient proof and check analytic inclusion
at a nonzero endpoint, without declaring the reference polynomial globally
certified. Static verification only; CI required. The next increment must
connect this evidence to a complete fixed-duration SERIES candidate,
including reference selection when root bounding fails and sound global
carried reach/endpoint assembly. No production dispatch, public API,
policy, dependency or benchmark change.

## 2026-12-18 — Classical SERIES fixed-duration candidate and leaf proof

Parent 377ecdf; Ubuntu, macOS, Coverage and Sanitizers passed, Windows
was still in progress at initial inspection. Connect the classical fixed-order
recurrence to the common native parameter step driver without enabling
production dispatch. Prepare one immutable point, with the original
reference chart, field, configured order, sweeper and error budget.
If the full reference bound is available, retain the native point
selection. Otherwise use the centre jet for the range input of the same
midpoint/sweep assembly, strictly as a point proposal. This fallback is
necessary because the legacy midpoint of an unavailable global range
cannot be selected. It is not a new proof method: never treat the centre
jet as a validated remainder, and never replace the point on a leaf.
This explicit proposal choice is confined to the internal candidate.

For every carried leaf, evaluate the initial state image with Bernstein
(depth zero), certify its interpolation region for exactly the requested
interval using the configured bounder, compute the original classical
range derivatives and compare their coefficients to the fixed point.
Reject an inconclusive bound or error exceeding the supplied native
budget. The result retains both the interpolation bound and component
radii; an identical reference observation reuses the root proof result.
No partition or retry logic in the provider and no local integration.

New regression uses x'=-x^2, x0=p(1-p), p in [0,1], h=3/4, with the
existing Euler bounding limit and a deliberately nonbinding numerical
error tolerance 1 to isolate the bounding condition. The preceding
regression with tolerance 1/32 still independently tests the SERIES
error trigger. Root-only must halve; the two leaves must certify the
prescribed h with one preparation even though the global bound failed.
Check analytic solution inclusion with the same point and each leaf
radius; at a new smaller duration recombination requires the current
parent proof, while refinement-only retains the original leaves.
No production API or default, benchmark, dependency or policy changes.
This is still a fixed-order classical provider, not a fully assembled
carried integration result; global reach/endpoint composition, graded
order selection and production conditioning/continuation remain open.
Static review only; new CI required.

## 2026-12-18 — Cross-backend proof-site audit and common assembly contract

Parent 7193057. Follow the NON-NEGOTIABLE requirement at the top; stop
vertical SERIES work. At inspection 885de3c passed Ubuntu, macOS and
Coverage; remaining runs pending. The documentation-only 7193057 run
had an Ubuntu ARM Clang Debug CMake configuration failure (other Ubuntu
jobs passed); the reason was not established from job metadata. No
numerical failure was observed in those jobs. Do not mask the failure.

### Inventory of existing numerical methods (source at 7193057)

| Method or capability | Actual proof site | Required pre-uniform evidence / migration boundary |
|---|---|---|
| EulerBounder, ExponentialBounder | bounder.cpp: _lipschitz_step, _certify_duration; exponential_bounder.cpp: prepare_bound, certify_bound | Existing fixed-h bound operations; prove whole necessary interpolation/correction region, not only a narrower state image. |
| TaylorPicardIntegrator | integrator.cpp: _flow_step, compose/antiderivative iterations and final error | Separate point recurrence from validated enclosure propagation. Preserve centred auxiliary time interval and original a priori proof; carry domain-sensitive errors before composition, integration and sweeping collapse them. No substitution by a posterior or SERIES theorem. |
| GradedTaylorPicardIntegrator | integrator.cpp: _flow_step, validation pass, refinement loop and error budget | Same, additionally prove original validation/error refinement conditions; no local Picard solves or replacement of its iteration strategy. |
| TaylorSeriesIntegrator | integrator.cpp: classical derivatives, coefficient assembly, flow_step | Fixed reference polynomial, valid interpolation region, interval coefficients and native tolerance. Existing experimental primitive is reusable. |
| TaylorSeriesBounderIntegrator | integrator.cpp: flow_step, proposed widened box, refines(phi.range(), bndbx), strict error condition | Expose self-inclusion on the full required region as well as native coefficient error; do not silently substitute Euler bounding or relax strict inequality. |
| GradedTaylorSeriesIntegrator SERIES and AffineIntegrator | integrator.cpp: graded_series_flow_step, order selection, original_affine_series_step | Shared coefficient proof but preserve native spatial/temporal order search, affine Procedure recurrence and separate local/physical bounds. AffineIntegrator delegates to fixed-order graded series. |
| GradedTaylorSeriesIntegrator GRONWALL and GRONWALL fallback | integrator.cpp: certify_graded_gronwall_candidate, try_graded_gronwall_step | Initial defect, actual residual, Jacobian hull and row bounds, existing component Gronwall error; preserve candidate construction variants and native fallback at same h, never choose a new reference on a leaf. |
| PosteriorTaylorIntegrator | posterior_taylor_integrator.cpp: _step | One point candidate, initial defect and residual patches, correction-domain Jacobian, B=E0+hD and Q=h eta, strict contraction/self-inclusion; independent endpoint evaluation and tolerance including rounding. Current _unconditioned_step retries before composition. |
| ExponentialSeriesIntegrator | exponential_series_integrator.cpp: _step, certify_reference | Reference selection and forcing interpolation, slab-wise defect, state Jacobian, scalar/sequential/comparison correction proof, independent endpoint radii, semigroup/reference arithmetic and optional output compression. Candidate selection and time-slab geometry fixed per proof; preserve native iteration selection. |
| Affine exponential / exponential polynomial kernels | affine_exponential_step.cpp: affine_slab, polynomial_slab, assemble_exponential_step | Matrix/semigroup enclosures, slab and endpoint error, time-slab budget and numerical representability. Existing time slabs are not parameter splitting axes. |
| TaylorMultifunctionIntegrator | multifunction_integrator.cpp: certify_first_order_inclusion, first_order_inclusion_maps | Native velocity enclosure, strict tube inclusion and independent mean-velocity coordinates; not necessarily additive error certificates. One global map with sound velocity ranges/axes; don't infer deterministic ODE proof. |
| SelectedParametricMultifunctionIntegrator and InclusionIntegratorImpl | selected_inclusion_integrator.cpp: structured_step, local_approximations and selected reach/evolve; inclusion_integrator.cpp: ApproximationErrorProcessor, local_approximation | Native surrogate solver proof plus input approximation error; separately selected reach/endpoint, piecewise stages, rigorous vs endpoint-only validity and new independent input coordinates. Preserve full uncertainty of those coordinates on each carried leaf. |
| RungeKutta4Integrator | runge_kutta_integrator.cpp: approximate step/evolve | Nonvalidated approximate solver, outside certified numerical splitting until a genuine native validation contract exists. Do not silently add an unrelated proof or report it as validated. |

Common dispatch boundary: IntegratorBase::_dispatch_step in
validated_step_integrator.cpp currently receives already validated local
maps; _interval_equation_step, _conditioned_equation_step, _symbolic_step,
_affine_step, _high_order_inclusion_local_step and native preconditioned /
timed helpers must preserve the original carried chart. Existing local
retry loops cannot be wrapped as fixed-h preparation. The controller's
retuned clone and fresh error/history accounting must participate in the
same transaction, not create another partition policy. Reconditioning
requires explicit chart retirement; independent newly added coordinates
require an explicit lift of covering geometry before the next request.
Directional continuations are auxiliary certificates, not splitting triggers.

### Uniform internal prepare / prove / assemble transaction

The existing native_parameter_step.hpp already provides typed candidate
and evidence via callbacks without a solver tag. Extend it with a single
assembly boundary: a method supplies global reach patches, independent
endpoint and existing time/parameter/representation metadata from the
immutable candidate and final covering certificates. The common layer
checks candidate duration, chart and leaf association, computes physical
boxes, checks complete ordered time coverage with ValidatedIntegrationStep
and validates original carried prefix using existing domain helpers.
Return the step and accepted partition together as private trial data;
no history or result publication in this layer. Native composition and
error attachment remain method primitives. No requirement that native
proofs have a common mathematical form. A reusable optional componentwise
maximum reducer supports additive radii per slab and separately for the
endpoint; it is NOT mandatory for inclusion, other structured proof data
or symbolic remainder representations. A provider must prove all numeric
conditions, including any relevant composition/endpoint arithmetic, before
accepting a leaf; assembly cannot invent a proof or request a new duration.

Use the common boundary in the existing real classical SERIES coefficient
regression and in a new analytic posterior-contraction regression using
certify_contractive_correction, including split, recombination, exact-step
failure, assembly failure rollback, independent endpoint, and distinct
slab radii. This demonstrates cross-proof-family contract use but is not
yet migration of the actual PosteriorTaylorIntegrator::_step candidate
and residual preparation. Next extract that existing native proof site
and verify the common contract against it, then other proof families
before enabling dispatch. In particular do not continue a separate
SERIES-only pipeline. No public API/default, dependency, production
dispatch, policy or benchmark change. Static verification only; CI required.

## 2026-12-18 — Reuse the production posterior proof through the common transaction

Parent 5d0878a. Reread the binding generality requirement. macOS passed;
Coverage (Ubuntu GCC) and Sanitizers (ASan/UBSan) failed at Configure
CMake, before tests; the other jobs in those workflows succeeded.
Ubuntu and Windows were pending at inspection. The earlier document-only
7193057 had CMake configuration failures on Ubuntu and Windows; all five
functional workflows on code parent 885de3c passed. No precise CMake
failure cause established; do not claim a green baseline.

Extract the existing posterior point and independent defect construction
into PosteriorFlowEvidence, and the actual fixed-duration Picard
correction into posterior_flow_radius. Keep the existing point recurrence,
post-differentiation sweep, B=E0+hD, Q=h eta, trial radius 3/4 of tolerance,
strict self-inclusion, contraction theorem and separate endpoint budget.
The ordinary PosteriorTaylorIntegrator::_step calls these same primitives
with the original full-domain range method and diagnostics; it does not
learn any partition policy. For explicit native observations, evaluate
shared defect and point patches on the requested state/parameter subbox
and full elapsed interval using Bernstein, and keep the original full
fixed-parameter domain for the Jacobian. Numerical proof failure returns
nullopt only in this observation path. No restriction/materialization of
local flow patches. The radius is a path correction, not by itself a
complete native step acceptance condition. All existing ordinary solver
regressions remain in place, including the endpoint roundoff test.

The new cross-backend regression exercises the actual production
candidate and proof (rather than an analytic proposal) through the
unchanged common certify_and_assemble_native_step transaction. Use x'=x,
x0=p(1-p), p in [0,1], order one, tolerance 1/4, requested h=1/2. The
native polynomial is x0*(1+s). Root and half Bernstein upper bounds of
x0 are 1/2 and 1/4; Q=1/2, B=1/8 and 1/16 respectively; only the halves
satisfy strict self-inclusion at the same trial radius 3/16. Without
splitting the actual ordinary native solver rejects h, and common
adaptation halves; with splitting it accepts prescribed h. The test
composes the point and independently evaluated endpoint once on the
original carried chart, accounts for arithmetic, attaches the maximum
current radius once, checks analytic inclusion and recombines at h/2.

This is a method primitive refactor and cross-family contract regression,
not a posterior-specific dispatch or splitting implementation. Production
partitioning remains disabled, public API and default solver policy
unchanged. A remaining common issue is how to report truly duration-wide
inconclusive candidate preparation (where no finite point exists) without
confusing it with a leaf failure or a programming error. Also require a
shared adapter for the complete carried coordinate and endpoint budgets,
not one duplicated per backend. Next check the actual CI and migrate
other proof families, especially Picard's pre-uniform error propagation
and inclusion evidence; do not pursue a vertical posterior-only pipeline.
Static review only; no local build or benchmark.

## 2026-12-18 — Common preparation failure and additive branch assembly

Parent 80f1a26: all five functional workflows passed (Ubuntu, macOS,
Windows, Coverage, Sanitizers). Reread the binding generality requirement.
The common driver accepts either a definite candidate or an optional
candidate. Empty preparation explicitly means no usable global candidate
exists for this duration, not a failed root or any proof which a partition
could discharge. No proof or geometry change is possible without a point.
The same existing retry path handles this case (exact request fails,
adaptive halves subject to minimum, last accepted partition preserved).
No broad catch of numerical/programming exceptions and no implicit
backend duration selection. Existing direct-candidate callers unchanged.
Regression distinguishes explicit absence from leaf rejection and thrown
errors; asserts no proof on absent candidate, no temporal change for an
exact request, minimum handling and immutable inherited geometry.

Add one optional common additive-Taylor adapter for composing explicitly
supplied global branch arguments with native reference points, retaining
all existing arithmetic. The independent endpoint and each reach slab
are composed once per candidate, not per leaf. The method remains
responsible for defining its native argument order, proving that those
argument observations are covered and selecting the applicable budget
(native/local versus carried/physical); no new universal tolerance.
Use exactly the same outward FloatDPError addition when checking each
leaf's radii and when attaching covering maxima on copies of the maps.
Component and slab shape checks, finite nonnegative radii, independent
endpoint error and existing error retention are common. The adapter does
not require that set-valued, symbolic or other native proofs use additive
Taylor radii; these continue to use the general maps/evidence contract.

Use the adapter in the actual SERIES coefficient regression and actual
POSTERIOR kernel regression, replacing their duplicated composition,
error budget and attachment code. For SERIES take the endpoint directly
from the native polynomial before composition, then account for endpoint
arithmetic independently; preserve the discriminating native coefficient
radius assertions and analytic reach/endpoint inclusion. Test distinct
slab and endpoint errors, endpoint-only budget rejection and immutable
composed maps. The budget in these regressions is explicitly selected by
the test; no production tolerance changes. Shared argument coordinate
lifting for timed, conditioned, symbolic and inclusion paths still needs
connection to existing composition helpers; this adapter consumes the
explicit argument maps rather than inventing chart conventions.

No production dispatch, public API, default, dependency or policy change.
No benchmarks. Static review only; new CI required.

**Correction of the proposed next step (maintainer reaffirmation):** the
previous recommendation to migrate remaining numerical families one by one
is withdrawn. The next step is a source-based audit of shared numerical
certification and composition primitives and their common dispatch, followed
by implementation at that level. In particular, do not start a dedicated
Picard, Exponential or inclusion splitting migration. The existing native
proof experiments establish different mathematical requirements, not a
reason to duplicate orchestration or gate benchmarks on a backend checklist.
Benchmark readiness is established by actual common-path numerical splitting
and recombination, including the QR/remainder/controller configurations used
by the workloads, with the original numerical tolerances and carried chart.
Report any genuine missing common abstraction as an explicit design obstacle,
with source evidence, instead of reverting to a per-integrator campaign.

## 2026-12-18 — Shared production coordinate construction and actual proof boundary

Parent 33047dd (documentation only). Its CI was still running. Code
parent 112c881 had widespread Debug/test build failures; Release jobs
inspected succeeded. The job log endpoint is unavailable to the connector.
Static inspection found a concrete compilation defect: the new tests
called .raw() on the type-erased function patch's error() (declared as
PositiveValidatedUpperNumber in Function at the pinned revision), rather
than the concrete DP Taylor model error. Correct the five offending
assertions by inspecting the actual concrete DP model, without changing
any expected bound, numerical tolerance or discriminating scenario.
Further build/test errors cannot be ruled out until new CI completes.

### Source-based architectural finding (not a backend migration plan)

The common public IntegratorBase::step -> _dispatch_step is a continuation
and configuration boundary, not currently a pre-uniform numerical proof
boundary. For example _interval_equation_step calls _unconditioned_step
before coordinated->inspect_local and compose_interval_flow_step;
SingleFlowIntegratorBase::_unconditioned_step calls flow_step before
constructing the carried result. In integrator.cpp, TaylorPicard's
compose/antiderivative iterations already propagate Taylor model error
before the phi.error() acceptance test; classical/graded Taylor series
collapse coefficient ranges in native assembly before the error test.
Posterior and exponential proofs reduce residual evidence independently.
Consequently wrapping _dispatch_step or evaluating reach_range after
acceptance cannot recover the lost pre-uniform data, and replacing these
proofs with one unrelated residual theorem would change native methods.
There is no existing universal pre-uniform proof hook at this boundary.
This is a concrete common-design obstacle, not justification for a
backend-by-backend splitting campaign. A valid shared proof abstraction
must preserve native domain-dependent evidence at its point of reduction,
not infer it from accepted maps. Do not claim production splitting works
until that abstraction actually feeds the common transaction. Do not gate
benchmark readiness on visiting every class individually.

### Implementation at the existing common coordinate level

Move the production inclusion/controlled-interval argument construction
from validated_step_integrator.cpp into flow_argument_coordinates.hpp as
carried_flow_arguments. It already handled the general case (fixed
parameters, optional independent clock at the native time index, external
conditioning, and fresh input suffixes). Reuse it for ordinary/conditioned
equation branches, affine transition composition and SingleFlow's ordinary
continuation, replacing duplicated coordinate construction. The SingleFlow
bridge retains its original explicit forward time domain. The interval
embedding overload in Function delegates to the same one-axis box embedding.
Keep controlled normalization unchanged and do not infer new independent
coordinates for trajectory-constant parameters. These changes are to common
production composition, not to an individual numerical integrator.

Expose carried_argument_observation: evaluate the same global argument
map on a carried leaf, verifying its original chart prefix and leaving
ALL newly appended axes at full range. This is not a guard or a certified
flow; it supplies domain evidence before numerical proof reduction. Use
the shared coordinate builder in the existing SERIES/POSTERIOR additive
regressions and the observation primitive in their proofs. No separate
chart convention, leaf integration or local materialization. Add a common
coordinate regression with a nontrivial carried map, fixed parameter,
interior time index, fresh independent inputs and independently conditioned
endpoint, including rejection of incompatible chart geometry. Do not force
symbolic/set-valued proofs into the optional additive adapter.

No production partition enablement, public API, integrator-specific
splitting, policy or dependency change; no benchmark. Next work must
resolve the common pre-uniform certification boundary demonstrated above,
not add another dedicated backend adapter. Static inspection only; new CI
required, including existing ordinary/affine/conditioned/inclusion tests.

## 2026-12-18 — Preserve the certified forward slab in common point composition

Parent 046fe23. Maintainer reported test_native_parameter_step: 13 passed,
1 unhandled exception in classical_series_partition_proof after the
covering radius check. The reported root/half/reduced radii are unchanged
and discriminate the intended numerical acceptance (root 0.033203125,
leaves 0.015869140625, reduced root 0.01611328125, tolerance 0.03125).
This is a common chart/assembly regression, not a failed SERIES proof.
Source verification: series_reference_domain uses the symmetric
forwards_backwards_time_domain, whereas the leaf coefficient certificate
covers reference_chart.time, i.e. the forward interval. The 046fe23
native_additive_branch mistakenly lifted the whole point.domain(),
including the auxiliary negative-time part. ValidatedIntegrationStep
correctly rejected that reach patch as outside the accepted step.

Require an explicit certified forward time slab in the common additive
branch helper, expressed in the native point's time coordinates; reject
missing, out-of-domain, nonpositive, or endpoint-only time slabs. Keep
the entire reference point and its scaling immutable, narrow only the
argument time domain before composition, and keep the independent endpoint
untimed. Both SERIES and POSTERIOR test callers use the same contract.
Assert the symmetric reference is unchanged and the composed reach is
exactly the forward interval, before assembly; exercise an independent
nonzero-time common branch and invalid slab arguments. No changes to
native numerical evidence, tolerances, policies or expected acceptance.
Do not weaken ValidatedIntegrationStep's full time coverage checks.
No benchmark or production splitting enablement. Static verification only;
CI required. The common pre-uniform certification boundary remains open.

## 2026-12-19 — Common fixed-duration proof program at public dispatch

Parent f959528: all five functional workflows passed (Ubuntu, macOS,
Windows, Coverage, Sanitizers). Reread the binding orthogonality contract.
There is no universal native pre-uniform proof operation in the current
solver sources; the earlier source audit established this explicitly.
Do not invent a universal mathematical theorem or initiate a migration
of integrator classes. The missing common boundary is between the native
numerical proof program and the transaction that consumes it. Erase the
whole typed transaction at that boundary, keeping its native evidence
typed. A proof program is a fixed-request preparation callable, a native
proof callable and an assembly callable, with no numerical method tag.
The shared driver owns the entire geometry and retry decision; preparation
receives neither the inherited partition nor the policy and receives an
exact duration, even on adaptive requests. No provider-specific dispatch.

Bind the proof program internally to one request and enter it via the
existing IntegratorBase::step/_dispatch_step. Do not expose a public
switch, configure any existing numerical class to enable partitioning
by default, or preserve the program in continuation metadata. The
ordinary interval path is connected for explicitly supplied programs;
reject attempts to bypass affine, symbolic, correlated conditioning,
directional or coordinated accuracy semantics until those common paths
can submit a proof program at their correct numerical/composition
boundary. Also reject request-bound programs before reconditioning or
duration-only coordination can change the numerical chart or dispatch
contract without rebuilding the program. This is not a claim that those
configurations work already.
Check the assembled result against the request metadata before publishing
the accepted partition in the result. Extend geometry across explicitly
independent new endpoint axes by extending every tree node by the full
suffix, retaining its original split metadata and static-freeze state;
no certificate from the previous candidate is inherited. A chart
replacement is not an independent suffix lift.

Extend the existing real SERIES coefficient and POSTERIOR defect/kernel
regressions to invoke the same public IntegratorBase::step seam, supplying
their native callbacks internally. This exercises the common dispatch
and publication rather than a direct call to the test-only transaction.
For POSTERIOR also construct a genuine subsequent numerical request from
the accepted result, use its actual uncertain endpoint map and clock as
the initial data of a new native proof at h=1/16, verify recombination vs
refinement-only and analytic inclusion, and verify independent endpoint
suffix geometry propagation and STATIC freezing on the lifted chart.
These are native proof fixtures, not a
production provider installed on either integrator class. No numerical
kernel, tolerance, bounder, default policy, dependency or existing public
API behavior changed. The actual shared numerical proof producers still
need to supply the common program automatically at the pre-uniform
boundary, and all existing configuration paths must participate without
bypassing their numerical checks. Do not start per-backend migrations or
run benchmarks yet. Static review only; functional CI required.

## 2026-12-19 — Common duration controller and unchanged-chart continuation

Parent 349f0f8. At inspection macOS, Ubuntu, Coverage and Sanitizers
passed; Windows was in progress. Reread the binding orthogonality
contract. No method-specific dispatch, proof theorem or new per-integrator
adapter. The existing common proof program is now usable through the
actual CoordinatedIntegrationController duration-only branch: the
controller proposes the cap, common dispatch prepares a fixed candidate
at exactly that cap, and the existing partition driver is the only owner
of splitting, recombination and numerical halving. The controller's
accepted duration history is published only after the step and partition
are completely assembled and checked. Prescribed requests retain their
existing exact-duration semantics. No new history owner or retry loop.

The controller's local and physical composition targets are a separate
contract. They require fresh native and composition error evidence, not
the total carried remainder. A bound numerical program without that
contract is still rejected, as are unsupported affine/symbolic paths;
no accuracy policy is silently bypassed. Reconditioning now permits a
blocked decision without entering numerical dispatch and Disabled or
NotRequired decisions on the unchanged chart. Ready still rejects a
request-bound program because a captured observation on the old chart
cannot safely be reused; the later numerical producer must bind a fresh
program to the transformed chart. No change to existing ordinary
reconditioning or duration-controller behavior for unbound requests.

Extend the existing actual native posterior-kernel regression through
the public controller: requested maximum 1, cap 1/2; depth zero accepts
1/4 and lowers history, depth one accepts 1/2 and preserves history.
Check one common candidate per duration, accepted partition, proposal
metadata, unchanged-chart continuation/recombination, rejection at the
minimum duration, chart retirement/blocked-decision history preservation,
and refusal of an unsupported fresh composition target. No change in
numerical proof, tolerance or existing regression expectations.

Remaining structural obstacle: the actual solvers still reduce their
native evidence at different points before returning a validated map.
There is no sound automatic extraction from the existing uniform
remainder, and no universal shared pre-uniform operation has been found.
The request-bound program is an internal integration seam, not automatic
production evidence. Further work must address the native numerical
proof producer boundary and retain the actual affine/symbolic/local and
fresh-error conditions. Do not count this controller increment as
benchmark readiness or start a backend-by-backend migration. No public
switch, kernel or dependency change; no benchmark. Static review only;
CI required.

## 2026-12-19 — Maintainer clarification: independence from function production AND certification

The discussion following 11579ee corrected the proposed bounding-first
direction: not every integrator uses a bounder, and the mechanism must
not depend on the presence or type of one. The historic Evolution
bounding experiment is a useful example of the abstract certification
contract, not the target architecture. The proposed standalone
IntegratorBase::certify_flow_bound increment was not published and is
not the next milestone. Withdraw the previous list of QR, symbolic
remainder and controller-specific splitting work packages. Their
ordinary proof semantics must be preserved, and their combinations
tested, without the partition machinery knowing about them.

The binding section at the top defines the revised implementation
priority. No new numerical or dispatch code in this documentation
correction. The existing experimental request-bound proof program is
not evidence that ordinary production requests already use the common
certification contract.

## 2026-12-19 — Remove the experimental request-specific numerical dispatch

Parent bb1ba36, documentation-only; five functional workflows were
running at inspection. The functional parent 11579ee passed all five.
The maintainer's instruction is a refactoring, not a new numerical
certification method. Retain the single existing ParameterPartition /
fixed-duration transaction. Remove the request-bound proof program and
its alternative dispatch branch, including its configuration-specific
rejections from coordinated accuracy and chart reconditioning. These
were the wrong location for a common mechanism. Neither request nor
controller should contain a numerical proof program or know about
its implementation.

Move the existing complete transaction and validated-result publication
into IntegratorBase::_certify_native_function, invoked at the ordinary
native function's numerical proof boundary. The producer supplies the
actual chart and its existing prepare/certify/assemble operations.
Only the common base owns the depth and policy. Candidate preparation
receives exactly the requested duration, not inherited geometry;
certificate evaluation remains unchanged. No type check on a bounder,
solver, affine frame, remainder or controller. The ordinary virtual
numerical dispatch is unchanged, and accepted geometry is published
only with the fully assembled and metadata-checked result. This removes
the old type-erasure and special dispatch rather than adding a second
mechanism. The common policy is protected/internal, with a root-only
default until actual numerical producers use it.

Adapt the previous real SERIES and POSTERIOR proof regressions to use
an ordinary test numerical producer calling this common function
through the normal virtual step interface. No program is injected into
a request. Retain the original analytic inclusion, duration,
recombination, independent suffix, STATIC, rollback and controller
checks. For local-controller and changed-chart failure tests, the
analytic fixture rejects the unsupported chart at its own numerical
precondition instead of a blanket common dispatch restriction. Existing
blocked and unchanged reconditioning checks still apply. These are
test numerical producers using real native proof routines, not
evidence of automatic certification in the concrete solver classes.

The exact remaining obstacle is the current native function interface:
IntegratorBase::_unconditioned_step and the SingleFlow flow_step
interface return an already validated map or throw; they cannot return
the same unaccepted function with a domain-sensitive numerical
certificate operation when global acceptance fails. Moving an already
validated map or re-evaluating its uniform error is not equivalent to
that operation. The common entry point now lives at the correct
boundary without request-specific dispatch, but the actual function
producer interface must still expose its existing numerical validity
operation there. Do not add a second algorithm or a backend/configuration
migration campaign. No concrete solver, tolerance, dependency or default
behavior changed; no benchmark or production splitting enablement.
Static review only; functional CI required.

## 2026-12-19 — Native function producers call the same common operation

Parent db2b829. Ubuntu and macOS passed at inspection; the other three
workflows were in progress. The Function revision d163749 exposes
range(subbox), restriction and the existing uniform error, not a generic
operation that re-establishes the numerical validity of a failed ODE
candidate. The native proof must be used before uniformization; no
subdomain range query on an already validated map can replace it.

The common IntegratorBase operation already exists. Reuse it directly
from the two actual native proof producers whose domain-sensitive
numerical operations are already extracted (classical coefficient proof
and posterior residual proof). This is a demonstration of the common
contract, not a plan to implement splitting for each solver. There is
no splitting/recombination or duration-policy selection in either
producer. Both supply their original preparation and mathematical
proof to one optional additive-map convenience function, which reuses
the existing common map composition, envelope, partition transaction
and result publication. Preparation can explicitly report a genuinely
unavailable global point, e.g. the native posterior representability
failure; the same transaction, not the numerical producer, then retries. The local numerical budget is not replaced
with a budget on inherited composition error. The caller's supplied
bound and native endpoint condition are retained as applicable. The
ordinary default numerical path is unchanged; the policy remains
protected/internal, and is configured only by the regression. No
public production opt-in or benchmark qualification.

Add regressions using the actual TaylorSeriesIntegrator and
PosteriorTaylorIntegrator through ordinary step(), without test
proof callbacks: requested h vs reduced h at depth zero vs one,
analytic inclusion, a genuine subsequent posterior step with
recombination, and the ordinary duration controller with the same
concrete producer (no special dispatch). Keep all existing tests, including their analytic
coefficient and real-bounder checks. The two existing proof routines
are reused; no new numerical theorem, second algorithm or dispatch
branch for QR/remainder/controller. The classical derived bounder
proposal variant and other proof producers/configurations are not
qualified by these tests; do not activate the internal policy on them
or claim that ordinary integration as a whole supports it. Static
review only, CI required.

## 2026-12-19 — Restore base-only implementation scope

The maintainer explicitly prohibits modifying any concrete integrator.
Commit 37b3401 violated this scope by introducing separate entry points
in TaylorSeriesIntegrator and PosteriorTaylorIntegrator, even though
partition orchestration itself was shared. Withdraw that entire code
increment, including the additive convenience function and policy flag
added for those entry points and their corresponding new regressions.
Restore all non-journal files byte-for-byte to db2b829. Preserve the
historical journal entry as a record of the rejected experiment, not an
approved implementation or a benchmark milestone.

The inventory at the Evolution benchmark revision c644381 (Integration
submodule b94b486) and at 37b3401 contains the same ten concrete validated
integrators derived from IntegratorBase. There is no new solver family
justifying a migration campaign. Future implementation must be limited
to the common base and its shared infrastructure, with unchanged concrete
integrators. Before further code, reconcile the historical Evolution
certification operation with the actual base interface and the current
one-candidate numerical contract. Do not claim that a method returning
an already validated map or throwing can expose a failed candidate's
lost numerical evidence without a sound common mechanism. No benchmark.
The preceding experiment's CI was still running when withdrawn. No
local compilation; verify the restored baseline and new CI separately.

## 2026-12-19 — Explicit authorization to refactor the common base interface

The maintainer authorizes necessary changes to IntegratorBase, including
its interface, not to BoundedIntegratorBase or individual integrators.
This clarifies the permitted location of the refactoring; it does not
relax the one-candidate, fixed-duration or native-certification contract.
At remote parent 1348222 all five workflows passed. The previous
documentation-only audit commit 7729620 was not published.

Rechecked the source of the precise interface limitation. The current
IntegratorBase::_unconditioned_step (integrator_base.hpp:180) returns
ValidatedIntegrationStep. Its caller (validated_step_integrator.cpp:
2131–2183) cannot observe native candidate construction or its failed
numerical evidence. FlowTimeStepException (integrator_interface.hpp:
72–74) carries a diagnostic, not a candidate or certification operation.
For example, the fixed-h SERIES implementation (integrator.cpp:
1835–1843) discards its model on tolerance failure; the posterior
implementation (posterior_taylor_integrator.cpp:305–369) holds its
candidate and proof data locally, and may shorten the duration before
returning. These are counterexamples establishing the common-interface
limitation, not a list of concrete classes to migrate.

A changed signature alone cannot create a usable operation: making a
new candidate-preparation virtual function pure would leave existing
derived classes abstract; a default virtual implementation wrapping
_unconditioned_step still cannot recover the unreturned evidence.
The existing _certify_native_function already implements the common
partition transaction given the requisite native operations. Adding
another unused interface or callback is not progress.

The historical Evolution SPRE operation (c644381,
benchmark_spre22.cpp:415–445) certifies an a priori bound over a
covering subdivision of the native rectangle. It is not a universal
function-proof operation. It can be moved into a common implementation
for an explicitly supplied bound proof, but this alone would not meet
the maintainer's universal, non-bounded-base requirement. The other
historical shared-map observations occur after numerical acceptance.

A genuine solution must expose the existing domain-dependent numerical
proof at a point already shared by the producers, or revisit one of the
other constraints explicitly. No such common operation has been found
in the current IntegratorBase interface or implementation. Do not
substitute separate solves on the leaves, additional mandatory proof
methods, an altered tolerance, post-validation range checks or
individual-solver branches. No functional change is claimed by this
entry. The next code change must demonstrate the actual shared
operation and be confined to IntegratorBase/common infrastructure;
do not publish speculative implementation scaffolding.

## 2026-12-19 — Transfer the historical covering bound into BoundedIntegratorBase

Parent cc39b35: four workflows passed, Windows in progress at initial
inspection; restored functional code 1348222 passed all five. Reread
the opening and recorded the maintainer's explicit revision of scope
at the top. All concrete integrators remain unchanged.

Reuse the native bounder selected by BoundedIntegratorBase. Its opt-in
set_bounding_partition_depth (zero by default) installs an immutable
covering-bound adapter that is visible through the existing bounder()
and default affine bounder accessors. All three flow_bounds overloads
now use that accessor. No QR, remainder, or controller-specific branch.
An independently overridden affine bounder is not changed. The wrapper
uses the built-in fixed-duration proof (Euler and Exponential) instead
of the older SPRE adaptive call on each leaf, avoiding wasted shorter
bound computations. Custom bounders must implement the fixed proof
before enabling this option.

First try the full native rectangle at h. On failure, use the existing
ParameterPartition failed-leaf refinement with an identity state map,
which covers the complete native initial rectangle as required by the
ordinary flow theorem. Do not recertify the root. Aggregate swept bounds
only on successful covering refinement, otherwise discard the partial
hull. This is not a partition of the carried chart, and no geometry is
retained between different native rectangles. The adaptive fallback
is the original bounder.compute, preserving its own step-selection and
minimum-duration settings; later native numerical error checks are
unchanged. No independent local integrations or additional flow proof.

Regression uses the actual Euler bounder and TaylorSeriesIntegrator
on x'=x(1-x), D=[0,1], h=11/32; root contraction must fail and both
halves must certify at that same h. Check aggregate equality to the
native hull, ordinary flow_bounds and step, analytic logistic endpoint,
timed/parameter bounding, default affine accessor, failed-partition
fallback, clone, bounder replacement and disabling. This new regression
isolates bounding with the existing no-local-tolerance solver constructor.
The discriminating duration is based on the Euler interval contraction
formula, not a measured CI result yet. No benchmark or local build.
The historic bounding-only refactoring does not implement persistent
recombination or guarantee recovery from truncation/residual failure.

### Benchmark switch (same bounded transfer)

The existing CVDP23/SPRE22 comparison executable already shares one
configuration path in benchmarks/splitting_comparison.hpp. Add
--bounding-partition-depth (default 0, accepted 0–16) to configure the
bounded base, and record its actual value in the CSV. This option is
independent of --partition-depth, which defines the initial diagnostic
domains. Do not change any workload, order, tolerance, range method,
QR/remainder policy or controller. The base is inherited by the
GradedTaylorSeriesIntegrator already used by both benchmarks.
Compare shared mode with depth 0 against depth 1, 2, etc., holding
the other options fixed. Only after the new real numerical regression
passes should either campaign be run. The comparison can quantify
the accepted duration, step count, integration cost, error and
safety; it cannot yet quantify persistent carried-chart recombination.
No benchmark was run in this increment.


## 2026-12-19 — SPRE22 static comparison and discriminating bounded-base regression

Parent 91c7b0c: all five functional workflows reported failure; Release
jobs on Ubuntu, macOS and Windows passed, while Debug test jobs failed.
The maintainer supplied the test_native_parameter_step diagnostic:
bounded_base_partition fails at left.has_value() (line 625). The fixture's
assumption that both logistic half-boxes certify h=11/32 is false. This
failure occurs in the unwrapped native Euler proof, before the common
adapter is exercised. Do not loosen a production tolerance or change the
bounder to satisfy this expectation.

Replace the analytic fixture with the triangular polynomial field
x'=0, y'=x(1-x)^2, initial x in [0,1], y in [-1/4,1/4], h=3/8.
Natural interval evaluation of its only nonzero Jacobian entry,
(1-x)^2-2x(1-x), has magnitude 2 on the root and at most 1 on each
x half, giving a predicted discriminating native Lipschitz cap of 1/4
versus at least 1/2. The actual native fixed-duration swept proofs are
still required on both halves. The identity partition selects x (larger
radius); the exact solution is x(t)=x0, y(t)=y0+t*x0*(1-x0)^2.
Retain all direct root/leaf, hull, ordinary adaptive fallback, one-global
step, timed/parameter, affine accessor, clone and disabling checks;
check both analytic endpoint components across the rectangle. No
production implementation, default, tolerance or concrete solver
changes. This fixture is statically reasoned, not yet executed.

### Supplied local SPRE22 static evidence

The two CSVs spre_unsplit(1).csv and spre_static(1).csv contain one
sample per configuration: T=10, window/maximum step 1, apply range,
24 threads, parallel patches enabled, local/QR tolerance 8e-5,
default orders and symbolic remainder capacity 32. All three rows
have bounding_partition_depth=0, completed=1, safe=1, ten accepted
windows, and no possible violations. These data are NOT measurements
of adaptive bounding or persistent parameter recombination.

| Metric | Unsplit shared | Static shared | Static autonomous |
| --- | ---: | ---: | ---: |
| Initial observation depth | 0 | 2 | 2 |
| Domains / models | 1 / 1 | 4 / 1 | 4 / 4 |
| Native calls / steps | 66 / 66 | 66 / 66 | 276 / 276 |
| Campaign wall ms | 3656 | 3670 | 4206 |
| Native step work ms (sum) | 3653 | 3653 | 16628 |
| Range work ms (sum) | 1 | 15 | 4 |
| Max endpoint error | 8.32103e-4 | 8.32103e-4 | 5.44462e-4 |
| Max endpoint x width | 51.10476 | 26.30734 | 26.30777 |
| Max endpoint y width | 51.05499 | 26.26851 | 26.26738 |
| Max reach x width | 53.76709 | 29.26439 | 28.86578 |
| Max reach y width | 52.22236 | 27.73110 | 27.47024 |
| Final x width | 42.65257 | 22.04481 | 22.04427 |
| Final y width | 41.40557 | 21.40037 | 21.39980 |

These widths are maxima over observation patches, not the width of
their union hull. The shared static comparison keeps exactly the
printed native error vector, call counts and native work of unsplit:
the approximately 48% improvement in final per-patch widths comes from
range observation on four smaller domains of the same global map.
Autonomous uses 4.18 times as many native steps and 4.55 times as much
summed numerical work as shared; wall time is 14.6% higher with parallel
execution. Its maximum endpoint error is 34.6% smaller, but final
position widths differ by less than 0.003% and maximum reach position
widths improve only about 1%. Shared wall time is 0.38% above unsplit
in this single sample; neither timing ratio is a statistical conclusion.

The earlier reported lack of adaptive improvement is not evidenced by
these CSVs: they contain no positive bounding partition depth. After
functional CI passes, isolate numerical subdivision by comparing shared
mode at the same observation depth and bounding depths 0, 1, 2, etc.
Measure actual root failures, successful coverings and native fallback
separately from accepted duration and range tightness before concluding
whether the bounder is the limiting operation on SPRE. A successful root
has no reason to split, and a failed covering may still fall back to the
same duration selection. A subsequent global numerical error check can
also limit the accepted step. Do not introduce a property-driven
splitting criterion or claim that static range improvements establish a
numerical integration benefit. Keep the raw local data; no new run or
local build in this increment.


## 2026-12-19 — Identify the actual unsplit SPRE bottleneck

Parent 19ea4336: all five functional workflows passed (Ubuntu, macOS,
Windows, Coverage, Sanitizers). The local unsplit SPRE T=100 CSV (16
threads, symbolic capacity 32, depth zero for both partitions) completed
100 windows with 1064 native calls/steps, no possible guard violations,
44378 ms numerical step work versus 44416 ms total, and maximum physical
endpoint remainder 0.01377179415. This certifies the benchmark guard,
not equal geometric resolution, a fixed-duration h=1 numerical proof,
or a bound on global error of 8e-5. Native adaptive retries are internal
and the reported calls alone cannot establish their cause. The local
static shared 16-domain result has the same 1064 steps and remainder;
observing subdomains does not modify the global integration.

Reuse the existing thread-local affine profiler; add observational
counters in the native Euler bounder, common bounded base and covering
adapter, and common autonomous affine retry. Do not change any numerical
condition, duration policy, bound or concrete integrator. Distinguish the
Euler adaptive call's accepted original cap, Lipschitz cap reductions,
failed contraction attempts, and fixed-duration proof failures. Count
covering root outcomes, non-root region calls/failures (including refined
intermediate regions), complete coverings, rejected coverings and adaptive
fallback. Count native bounded flow attempts and FlowTimeStepException
rejections, independently of affine reconstruction reach/endpoint
rejections and outer retries. Counters are nested, not mutually exclusive;
Euler events are specific to that bounder, not every possible proof.
Time common bounded calls using the existing Bounds stage. Existing
LocalAttempt includes this and other nested stages: do not sum stage
measurements to obtain a total or equate summed worker work with CPU time.

Add opt-in --profile-csv PATH to the existing comparison benchmark, without
changing the ordinary CSV schema. Each measured sample/mode has one row
per attempted observation window, not per evaluator or individual native
trial. The profiler is installed in each worker around the actual step
call; merge only after join. Requested and returned durations are summed
over model requests (not elapsed physical time); steps include structurally
valid results even if a subsequent guard fails. Minimum/maximum durations
are blank without a returned step. Include inclusive phase times and calls,
events, per-window maximum endpoint error and end-of-window per-component
error and width from the first range plan (apply for SPRE). Failed windows
retain partial counters; their common final fields are blank. A missing
completed step does not make its profiling counters zero. Timings with
profiling enabled are diagnostic, not replacement unprofiled performance
samples. Add checks in the green bounded-base regression for the ordinary
reduction, recovered covering and unsuccessful covering/fallback, without
removing existing mathematical assertions. No local build/run; new CI
required, including benchmark compilation.

First compare no initial splitting with bounded depth 0 against depth 2,
then static shared/autonomous with 16 initial domains and depth 0, keeping
all other settings equal. Start at T=10 and extend to T=100 after validation.
If covering failures dominate, distinguish Lipschitz vs contraction; if
covering recovers duration but accepted step remains unchanged, inspect
subsequent native and affine error rejection. If neither limits precision,
inspect carried remainder growth separately from enclosure width. A guard
or observation threshold is not a native numerical splitting trigger.


## 2026-12-19 — SPRE diagnostic evidence and profile-label regression

Parent aeb96bd. The maintainer supplied the macOS failure in
test_preconditioned_integrator::affine_profile_labels; Ubuntu, macOS and
Coverage workflows failed at inspection, Windows and Sanitizers still
running. The expanded event enum has 29 values, but the test's explicitly
sized std::array retained only the original ten labels; the remaining
string_views were default-initialized. The production label
"euler-adaptive-calls" is correct. Extend the independent expected list
with all nineteen new labels in enum order; deduce both array sizes from
their initializers and statically assert their correspondence to the enum
counts so future omissions fail at compile time. Keep all existing label
and unknown-value checks. Verified both complete ordered lists against
the source statically (12 stages, 29 events). No production or numerical
change. Full CI still required.

### Local diagnostic results (T=10)

The six maintainer-supplied CSV files (spre_diag_unsplit, spre_diag_adaptive,
spre_diag_static and the corresponding _profile files) record one sample
per mode, 16 threads, observation window and cap 1, apply, symbolic
capacity 32, local/QR tolerances 8e-5. Unsplit and adaptive both have
observation depth 0; adaptive has bounding depth 2, the other modes
bounding depth 0. Static shared/autonomous have 16 observation domains.
All complete and certify the approaching guard. Aggregate events across
all ten windows:

| Metric | Unsplit | Adaptive | Static shared | Static autonomous |
| --- | ---: | ---: | ---: | ---: |
| Accepted native steps | 66 | 66 | 66 | 1372 |
| Bounded flow attempts | 66 | 66 | 66 | 1914 |
| Bound reductions | 55 | 55 | 55 | 1172 |
| Euler adaptive calls | 66 | 55 | 66 | 1914 |
| Euler adaptive root accepted | 11 | 0 | 11 | 742 |
| Adaptive Lipschitz reductions | 55 | 55 | 55 | 1172 |
| Adaptive contraction rejections | 18 | 18 | 18 | 362 |
| Fixed Euler calls | 0 | 231 | 0 | 0 |
| Fixed Lipschitz rejections | 0 | 220 | 0 | 0 |
| Fixed contraction rejections | 0 | 0 | 0 | 0 |
| Covering root rejections | 0 | 55 | 0 | 0 |
| Covering region calls/rejections | 0 | 165/165 | 0 | 0 |
| Successful coverings | 0 | 0 | 0 | 0 |
| Failed coverings/fallbacks | 0 | 55/55 | 0 | 0 |
| Bounded native flow rejections | 0 | 0 | 0 | 0 |
| Physical reach rejections | 0 | 0 | 0 | 542 |
| Physical endpoint rejections | 0 | 0 | 0 | 0 |
| Affine autonomous retries | 0 | 0 | 0 | 542 |
| Total wall ms | 3649 | 3845 | 3702 | 5327 |
| Native work ms | 3646 | 3842 | 3673 | 81971 |
| Bounds stage ms | 73.93 | 203.74 | 74.23 | 3173.69 |
| Series recurrence stage ms | 3454.66 | 3517.51 | 3478.87 | 74481.01 |

Unsplit/adaptive agree exactly at CSV precision on per-window native
step counts, sums and extrema of durations, phase call counts,
component error maxima and final errors/widths. Static shared has the
same numerical counts. The 55 adaptive root failures and all 165
attempted descendant regions fail the fixed-duration Lipschitz test.
The covering traversal can stop early; these are attempted regions,
not evidence that every depth-two leaf was tested. All 55 failed
coverings invoke the original adaptive fallback. None of the 231
fixed-duration calls fail the contraction proof after passing the
Lipschitz gate. The original adaptive bounder does encounter 18
contraction failures, all in the first two windows, after applying its
duration limit. The current subdivision never reaches these contraction
opportunities on the failed fixed-duration requests. No native SERIES
flow or physical reconstruction error rejection for shared at T=10.
Lipschitz limits the accepted time step, but series recurrence dominates
work (94.76% of unsplit native step time; inclusive profiling stages).
Adaptive wall time is 5.37% higher in this single diagnostic sample;
do not infer a statistically stable overhead.

In autonomous mode, 542 of 1914 attempts are rejected by the physical
reach error tolerance (28.3%); each is followed by an affine retry,
starting in window [6,7]. No native flow or physical endpoint rejection.
Thus smaller initial boxes do not monotonically improve this carried
QR numerical proof. The data do not establish which reconstruction
terms cause these failures. Do not equate physical local rejection
with the accumulated physical endpoint remainder. The latter is
approximately 8.32e-4 shared versus 1.41e-3 autonomous at T=10.
The maximum accepted shared duration is approximately 0.173089;
tiny residual window-closing steps are included in the observed
minimum and must not be interpreted as a stability requirement.

Next obtain the same paired profiles at T=100 (and static depth 4),
before changing a mathematical criterion. A nearly linear field may
have a Lipschitz cap largely insensitive to spatial subdivision; this
is consistent with, but not proven by, these counts. Examine the native
affine Jacobian and its norm, actual Lipschitz cap and contraction
attempt durations on failed root/leaf proofs, and the physical reach
rejection margin if needed. Do not increase the tolerance or introduce
a guard-driven splitting policy merely to obtain a positive result.
No new benchmark run, local project build, concrete-integrator change,
dependency update or numerical algorithm modification in this increment.


## 2026-12-19 — Retry the complete covering proof at every duration

The maintainer explicitly rejects the previous one-shot covering followed
by opaque native adaptive fallback. The T=10 diagnosis shows 55 failed
initial coverings and 18 later contraction failures which were not offered
splitting. Replace the fallback with a common BounderBase adaptive-proof
loop accepting an opaque fixed-duration complete-domain proof callback.
The BoundedIntegratorBase covering adapter supplies the existing root
and ParameterPartition transaction, starting a fresh tree for each
duration. No concrete integrator or mathematical proof is changed.
Every trial, including the native first cap and all subsequent retries,
must pass that same callback. Abort at the configured retry floor;
retain the Euler native first-cap exception below the floor, followed
by no further below-floor trials. The default unpartitioned path is
untouched. Older standalone custom BounderInterface implementations
must implement the adaptive-proof contract to opt into splitting;
unsupported configurations fail explicitly rather than hiding retries.

Native duration selection remains available through two small proposal
hooks: the first native duration (anchor), and the native sequence at
and below it. Euler supplies its original Lipschitz cap and alternating
3/4, 2/3 DP-rounded proposals; Exponential uses the common dyadic sequence.
Since a full-domain Lipschitz cap need not limit a covering proof, try
dyadic probes between the original request and that anchor, then try
the anchor itself. This avoids jumping directly past a recoverable
duration while retaining the original proposal sequence at and below
the anchor. Extra probes can increase bounding work and do not guarantee
a strictly longer accepted duration. The split budget is per trial,
not per evolution. No partition survives failed duration certification.
Still one global native flow on the full rectangle, with complete
constant-parameter and time coverage. This is the bounded proof stage,
not the general pre-uniform error-certification refactoring. Subsequent
native integration/affine error retries retain their existing semantics.

Keep old covering-fallback CSV event label (zero in new runs); append
covering-temporal-retry to count every strictly smaller candidate.
Update the independent ordered profiler label test in the same commit.
Add a real numerical regression using the existing triangular polynomial:
3/4 fails on root and at least one half; 3/8 fails on root but both halves
certify. A successful retry must recover 3/8, not the smaller unsplit
native duration; verify the exact hull, no opaque fallback, timed/parameter
path, actual single global step and analytic endpoints. Check a linear
case where no splitting benefit exists, configured retry floor behavior,
and Exponential root compatibility. Existing depth-zero and clone checks
remain. No local build/run; new functional CI required.

Repeat the SPRE diagnostic comparisons with depths 0 and 2 at T=10 and
T=100. Compare accepted durations, contraction and Lipschitz rejections,
successful coverings and temporal retry counts, native work and final
errors. Do not compare the meanings of EulerAdaptiveCalls directly across
the old and new positive-depth paths (the new path uses fixed proofs).
No expected speedup is asserted before measurement.


## 2026-12-19 — Explicit native first-cap trial and SPRE retry measurements

Parent b6a7cbf. The maintainer reported bounded_base_partition raising
"Flow bound not found above the configured minimum step" at the
limited-Euler comparison on macOS Debug. The diagnostic does not show
the candidate durations or the result of the same limited native
bounder. The previous regression compared a restricted-minimum call
with an unrestricted native result, which does not by itself prove
that the native first cap is certifiable with that minimum. Separate
optional probes strictly above the native anchor from the explicit
anchor trial and from native retries below it. The floor restricts
optional probes and subsequent retries, not the original requested
duration or the native first cap. Every trial still calls the same
covering proof; no native compute fallback. This removes the implicit
anchor exception from the mixed retry loop. Compare the limited
linear case against the same limited native bounder (including
failure), and independently test a genuine certified below-floor
first cap for the linear shear x'=0,y'=x and a floor-exhaustion case
with Exponential and finite-time blow-up x'=x^2. Keep the prior
unrestricted linear and successful-after-retry polynomial checks.
The root cause of the platform exception is not fully established
from the supplied trace alone; no local build or execution available.
The correction and regression require CI verification.

### Measured effect of repeated covering trials

Read all eight supplied spre_retry_t{10,100}_b{0,2}[ _profile].csv
files (suffix _profile without a space). One sample, shared, one
observation domain, 16 threads, symbolic capacity 32, apply, duration
cap/window 1, local and QR tolerances 8e-5. All four campaigns complete
the requested horizon and certify safety.

| Metric | T10 b0 | T10 b2 | T100 b0 | T100 b2 |
| --- | ---: | ---: | ---: | ---: |
| Accepted steps | 66 | 65 | 1064 | 1036 |
| Bounded native attempts | 66 | 65 | 1367 | 1293 |
| Bound reductions | 55 | 55 | 958 | 932 |
| Euler adaptive Lipschitz reductions | 55 | 0 | 921 | 0 |
| Euler adaptive contraction rejections | 18 | 0 | 1381 | 0 |
| Euler fixed calls | 0 | 624 | 0 | 14607 |
| Euler fixed Lipschitz rejections | 0 | 484 | 0 | 7956 |
| Euler fixed contraction rejections | 0 | 71 | 0 | 5326 |
| Covering root accepted | 0 | 64 | 0 | 1283 |
| Covering root rejected | 0 | 139 | 0 | 3323 |
| Covering region calls | 0 | 421 | 0 | 10001 |
| Covering region rejected | 0 | 416 | 0 | 9959 |
| Covering accepted | 0 | 1 | 0 | 10 |
| Covering rejected / temporal retries | 0 | 138 | 0 | 3313 |
| Covering fallback | 0 | 0 | 0 | 0 |
| Native flow error rejections | 0 | 0 | 0 | 0 |
| Physical reach rejections / affine retries | 0 | 0 | 303 | 257 |
| Physical endpoint rejections | 0 | 0 | 0 | 0 |
| Wall ms | 3571 | 3903 | 42683 | 52984 |
| Native work ms | 3569 | 3901 | 42650 | 52947 |
| Bounds stage ms | 73.49 | 419.50 | 1802.02 | 11311.14 |
| Series recurrence ms | 3379.22 | 3370.25 | 38991.52 | 39759.62 |
| Maximum endpoint error | 0.000832102808 | 0.000816805362 | 0.013771794152 | 0.012988732951 |
| Final error x | 0.000788136582 | 0.000774514235 | 0.010801750962 | 0.009989285194 |
| Final error y | 0.000832102808 | 0.000816805362 | 0.010007744942 | 0.009180117621 |
| Final width x | 42.65257406 | 42.65254693 | 7.05880607 | 7.05718839 |
| Final width y | 41.40556963 | 41.40553901 | 5.19990850 | 5.19825702 |

All ten successful covering events at T100 occur in windows [0,1]
(one), [24,25] (five), [25,26] (two), and [61,62] (two). They certify
a duration the root failed to certify, but are bound-stage events,
not necessarily ten individually accepted outer integration steps.
The T10 event is the [0,1] event. No opaque fallback. The per-window
profiles do not associate root/region rejection reasons with each
individual successful covering, so they cannot prove whether all
recoveries resolve contraction or Lipschitz. T100 accepted steps
decrease 2.63%, maximum endpoint remainder 5.69%, physical reach
rejections 15.18%, but wall time increases 24.13% and bounding
work increases from 1.802 to 11.311 s (9.509 s of 10.301 s wall
difference). Successful covering fraction among rejected roots
is 0.30% (10/3323). Global final width changes are below 0.04%.
T10 steps decrease 1.52%, maximum error 1.84%, wall time rises 9.30%.
The physical reach rejection first appears in [58,59] in both T100
campaigns. These counters establish that repeated subdivision can
recover real bounding failures and that the current proposal search
is expensive on SPRE; they do not prove causation of the downstream
error or step-count changes, nor a statistical performance ratio.
Fixed-proof rejection counters include root and descendant regions;
the baseline adaptive counters have different aggregation semantics.
A better duration-proposal mechanism using numerical cap evidence,
without bypassing the covering proof, is the next optimization to
investigate after validation. No tolerance, solver or benchmark
configuration change in this correction.


## 2026-12-19 — Native descent followed by budget-limited covering ascent

The maintainer requests a different search direction after the T100
results (3323 failed roots, ten successful covering proofs and 24.13%
wall-time overhead): first use the original unsplit adaptive bounder
to obtain an actually certified baseline, and only then increase its
duration with splitting. The baseline precedes the first covering
attempt; it is retained with its complete swept bound, never re-proved
or discarded when a larger candidate fails. If the baseline equals the
caller cap, no covering is attempted. If the native bounder cannot
certify any duration under its configured retry semantics, propagate
that failure; this policy does not search for a split-only baseline.

Use a 3/2 geometric ascent, clipped to the original request, rounding
intermediate durations down to the native binary64 clock. This is an
initial proposal-policy choice, not a numerical theorem or an estimate
of the optimal factor. Stop at the first inconclusive covering and
keep the last certified pair, without bisecting the remaining gap;
stop immediately on successful covering whose maximum leaf depth equals
the budget; also stop at the request cap or if no larger representable
proposal exists. While a larger trial succeeds strictly below the
budget, ascend again, each time starting a fresh proof transaction
over the full native rectangle. No stale certificates, no local flow
solves, no extra tolerance, no changes to concrete integrators. This
is a greedy search, not a proof of maximal certifiable h.
The depth budget is per covering, not a cumulative trial count.

The original native compute operation supplies the certified baseline
and retains the native minimum semantics, including the Euler initial
Lipschitz cap exception. Remove the short-lived compute_with_proof and
retry-proposal hooks from BounderInterface/BounderBase/EulerBounder;
their native mathematical proofs and adaptive algorithms revert exactly
to f27975d's versions. PartitionedFlowBounder now owns only the ascent
and uses ParameterPartition::maximum_depth() from the accepted tree.
Its fixed-duration interface still certifies the exact requested
duration, without ascent or descent. Depth zero remains the original
native path. Append baseline accepted, ascent attempt, ascent accepted
and budget reached profiler events. Historical fallback and temporal
retry fields remain zero. Native Euler counters again include descent.

Keep the real triangular polynomial regression: native baseline 1/4,
first ascent to 3/8 with depth one (stop at exact budget even if the
request is 3/4), depth two permits a second ascent to cap 1/2, or a
failed ascent to 9/16 with cap 3/4 (retain the 3/8 certificate). Verify
certified leaf hulls, native versus split duration, timed/parameter
and one global flow with analytic endpoint checks. Preserve linear
no-improvement, floor exhaustion, clone, disabled and Exponential
comparisons. For the limited positive case, test an initially requested
duration below the retry floor; compare the limited native baseline
directly rather than infer the result from a different configuration.

At inspection of b4f2b10, macOS Debug and some Ubuntu Debug jobs still
failed; the connector did not expose their logs or annotations, so the
exact remaining assertion could not be identified. The new policy
removes the intervening minimum-retry implementation; no claim that
the previous CI failure is reproduced or fixed until tested. No local
build or benchmark run. Repeat the same SPRE profiles after new CI,
compare the four new counters, total failed coverings, work and
accepted step distribution against the previous descending search.


## 2026-12-19 — Continue ascent after a successful full-depth covering

The maintainer supersedes the exact-budget stopping rule from bcacc3f.
The depth limit constrains each covering transaction, not the number of
ascent trials or the growth of every branch. A successful covering with
one maximum-depth leaf may still allow larger durations with additional
refinement elsewhere, or a different covering. Keep proposing larger
durations (same 3/2 proposal policy, same cap), irrespective of the depth
of the last successful proof. Stop at the first inconclusive covering,
retaining the last fully certified pair, or at the cap/representability
limit. Each duration still has a fresh proof and partition; this does not
introduce a search over alternative splitting axes or guarantee a maximal
certifiable duration. The historical covering-budget-reached event counts
successful ascent trials at maximum depth, not termination events; multiple
such events per baseline are now allowed.

Regression: with depth one, the triangular field certifies h=3/8 and
then h=1/2 (when the latter is the request cap), both at maximum depth.
With request 3/4, after success at 3/8 it must try and reject 9/16 and
return the previous certified hull. Keep the corresponding depth-two
success and failure checks. No bounder, numerical proof, split-axis
policy, tolerance, or concrete-integrator changes. No local build/run;
CI required. The previous benchmark commands remain applicable.


## 2026-12-19 — Carry bounding-search geometry and ascent level

Maintainer clarification: preconditioning in general, not just QR,
requires replay of the tree of binary split operations on the new
native rectangle. ParameterPartition already stores the boxes and
axis at every internal node. Add replay_splits: recreate child boxes
by the same bisections on the new root, prune degenerate subtrees,
reset the certified marker. No coordinate transform of old leaves,
no reuse of certificates. If unconditioned and the exact root is
unchanged, share the immutable original geometry; even unconditioned
roots can change during evolution and then require replay. Dimension
or depth-budget incompatibility starts a fresh tree. Preserve the
ordinary split axis heuristic for new refinements.

BoundingPartitionHistory is separate from the carried parameter
partition. It holds the immutable geometry, accepted ascent level,
native baseline duration and bounding duration. Copy it through
continuation constructors/factories. ScopedBoundingSearch bridges
the synchronous common dispatch and its internal local solver
calls; it is stack-owned, with a thread-local pointer only for the
duration of the dispatch, never mutable solver/clone history. Each
native bound search reads the inherited accepted hint and publishes
its own candidate hint only after obtaining a full bound; the outer
successful step alone retains the latest hint. If downstream flow
or affine retry shortens the returned duration, lower the temporal
hint to the largest ladder level not exceeding the returned
duration; geometry is still only a search hint. An unsuccessful
outer dispatch publishes nothing. Direct flow_bounds calls have
no continuation context. An absent successful bounding call does
not copy old history.

Rebuild the duration ladder from the current unsplit certificate
using the existing 3/2 proposal and cap. Jump to the inherited
level (clipped to the available ladder). If this first trial fails,
try each skipped lower level in descending order; stop at its first
success or return the baseline. Otherwise keep ascending until
failure/cap, even at full depth. Every trial re-certifies root or
inherited leaves and refines failures transactionally; a failed trial
does not overwrite geometry. Successful root proofs may reset the
tree. No separate alternative-tree search or one-level coarsening
introduced here. The budget remains per trial; the level is a
prediction, not a certificate. Profile warm-start, backtrack, reused
geometry and replayed geometry independently. Test actual native
continuation with a warm-start failure and intermediate recovery,
fresh-request isolation, asymmetric tree replay and degenerate-axis
pruning. No mathematical proof or concrete integrator change.
Parent 530f59c: Ubuntu, macOS and Coverage passed at inspection;
Windows failed and Sanitizers was running. No local build/run of
this increment; new CI required. Benchmark commands unchanged.


## 2026-12-19 — Qualify integer search-level comparisons

Parent 68d0ca6. The supplied macOS Release build reports no matching
max for two SizeType (unsigned long) arguments in the warm-start level
clamp in src/integrator.cpp. These are ordinary integer indices, not
Ariadne numerical quantities. Explicitly use std::min and std::max
and include <algorithm>. Leave the validated duration arithmetic and
all search, geometry and proof semantics unchanged. No local build;
CI must confirm the fix and the continuation regressions.


## 2026-12-19 — Short-circuit the empty bounding-search candidate guard

Parent 593f5c6. The supplied ASan/UBSan log reports invalid bool loads
in Integer::negative via Dyadic comparison, all through
ScopedBoundingSearch::accepted at line 46, in six test executables.
The pinned Numeric dyadic.hpp returns Ariadne::Boolean from operator>,
and pinned Foundation logical.hpp defines operator||(Bool, Boolean).
Thus the mixed expression !_candidate || actual > _candidate->bounded_duration
invokes an overloaded logical operator and evaluates the right operand
also when the optional is disengaged. Split the engagement guard from
the duration comparison. This is a defect in Integration, not evidence
of a broken Integer implementation. Check the other newly introduced
optional/pointer guards for the same mixed logical-type pattern. Add a
direct regression for an empty search and for recorded candidates with
accepted, oversized and shortened durations. Retain all existing
numerical tests, including the actual warm-start continuation test.
No mathematical proof, splitting policy or dependency changes. No local
full build; the reported sanitizer suites must be rerun in CI.


## 2026-12-19 — Structured local error evidence in the common transaction

Parent 15aacca: Ubuntu, macOS, Coverage and Sanitizers passed; Windows
failed at inspection. The maintainer directed the minimum common interface
refactoring to exploit the native local step error budget. Extend the existing
native_parameter_step.hpp driver, without any concrete solver modification.
NativeParameterErrorProof carries opaque native assembly evidence and finite
componentwise full local error bounds for every reach slab and independent
endpoint; a returned value can exceed the target. An absent proof means
inconclusive. The common driver uses the native local_accuracy_settings()
step_maximum_error where present; no additional splitting tolerance. Legacy
optional evidence is still accepted only under its existing contract of having
already discharged all native numerical obligations. Preserve the same tree,
recombination, fixed-duration and retry semantics. Count inconclusive and
above-target proof calls separately, including rejected durations. Keep only
successful current final-leaf evidence for assembly. Reuse common envelope
validation and provide outward augmented-error reporting using the same
arithmetic as existing additive attachment. The error coordinates and any
non-error proof conditions remain the responsibility of the numerical proof.
Extract evaluate_classical_series_leaf from the existing shared SERIES proof
helper to return evidence before its tolerance check; keep the old wrapper
and its behavior. This is not a new SERIES proof or a concrete class change.
Adapt the existing discriminating SERIES proof regression to return complete
error evidence and let the common transaction test the same budget, including
through the public fixture's local accuracy settings. Check the distinct
statuses, independent endpoint and reach slabs, equality with the limit,
malformed evidence, and absent tolerance. No production solver has yet been
connected to this contract; existing native adaptive paths still own their
internal proof reduction and rejection. No benchmark or public enabling knob,
no changes to bounding, default behavior, or mathematical proof. No local
build/run; CI required. The next necessary seam is the actual common
production pre-uniform error evidence boundary, not a per-solver splitting
adapter or a smaller error inferred from a completed uniform remainder.


## 2026-12-19 — Exhaustive proof-status switch with explicit default

Parent 6569dcc. GCC 13 Debug rejects the new proof-status switch with
-Werror=switch-default, even though all declared enumerators are handled.
Add an explicit default that throws logic_error on an unknown status,
rather than allowing unrecognized evidence to enter the accepted cache.
No numerical semantics, tolerances, tests or solver changes. No local
full build; CI must confirm compilation and the new regressions.


## 2026-12-19 — Avoid shadowing Ariadne::two in bounding regression

Parent b110323. MSVC /W4 /WX rejects the local variable `two` in
`test_native_parameter_step.cpp` (C4459), because it hides the global
Ariadne::two declared in numeric/twoexp.hpp. Rename the requested
blow-up duration to `blowup_cap` at its declaration and both uses.
Preserve its value, both exception checks and all profiling assertions.
No production code changes. Windows CI compilation remains to be verified.


## 2026-12-19 — Observe the actual native coefficient-reduction boundary

Parent 854b3d7. Ubuntu, macOS and Sanitizers passed at inspection; Windows
and Coverage were still in progress. Resume local-error work without changing
Function or the other dependency pins: the pinned Function main's Numeric
revision still includes Ariadne::two; the dependency update was not published.
The earlier interface exists, but no concrete solver has exposed the
pre-uniform numerical evidence through it. The shared coefficient assembly
is an actual reduction site, used by the ordinary classical and graded
series operations. Factor its scaling and coefficient selection into common
operations also used by the existing subdomain proof. Allow the existing
native assembly to optionally return the exact interval coefficient stream
before uniformization/cleanup and the retained zero-error point on the
original symmetric chart before restriction. No second recurrence or model
selection. The default observer is a no-op and allocates no evidence.
Keep the native midpoint selection, outward error accumulation, sweeper,
term ordering, forward restriction and tolerances unchanged. No concrete
integrator class or policy changes, no new proof theorem or splitter.
Extend the existing real-kernel regression to compare captured and
reevaluated coefficients and check the analytic flow using the captured
point and error proof for both classical and graded paths. This establishes
a production coefficient-evidence seam, not a universal proof operation:
Picard and residual methods still reduce different native evidence, and
ordinary dispatch does not yet invoke the error-driven partition transaction.
Do not claim production splitting or request benchmarks on this increment.
No local build/run; CI required.


## 2026-12-19 — Avoid shadowing Ariadne::degree in shared coefficient helpers

Parent e02e04d. MSVC Release /W4 /WX rejects the local variable `degree`
in both new derivative scaling helpers (C4459); Utility declares a global
Ariadne::degree attribute. Rename both locals and the related coefficient
visitor parameter to `truncation_degree`, preserving every degree query,
comparison and scaling operation. No numerical or test behavior changes.
No local full build; CI must verify compilation.


## 2026-12-19 — Maintainer approves general candidate/certificate separation

Parent 13f1d73. All five functional CI workflows passed at the preceding
inspection. The maintainer explicitly authorizes minimal native producer
interface changes, requires coverage of all applicable validated integrators,
and approves the common generation / certification / acceptance / assembly
architecture, including a posteriori proofs. Updated the binding scope at
the head of this document to supersede the earlier absolute base-only edit
restriction while retaining structural orthogonality. Potential independent
selection of compatible generators and certifiers is a future design goal,
not an immediate change of algorithms. Documentation only; no implementation,
configuration, test, or dependency changes in this increment.


## 2026-12-19 — Record the proposed four-phase producer API

Parent 1fce880. The maintainer agreed to the proposed uniform interface
with native Generate, Certify and Assemble operations and a single common
non-virtual Accept operation. Recorded the C++ sketch, candidate and
certificate types, responsibilities, bounder independence and remaining
same-duration candidate/coordinate/type-erasure design questions in the
active scope. This is a documentation increment only; no source, test,
configuration or dependency changes, and no new production qualification.


## 2026-12-19 — First typed numerical producer boundary and posterior qualification

Parent 1cd4af5. Introduce an internal checked typed producer adapter exposing
Generate, Certify and Assemble. FixedNumericalRequest is a read-only view
with no partition or adaptive-policy access. A single common dispatch
operation delegates acceptance to the existing certify_native_parameter_step
transaction and publishes via the existing assembly/metadata validation.
Native tolerance and optional native retry cap are inputs, independent of
accuracy-retuning capability. The adapter checks candidate and evidence types
at the erased boundary; no solver-specific policy in the common layer.

Connect PosteriorTaylorIntegrator's real native candidate, initial defect,
residual and contractive correction proof for ordinary autonomous equations
without supplied bounds, including an ordinary carried Taylor map. Preserve
the three-quarter correction trial radius and native 64-retry cap. Evaluate
observations on the carried leaf using the existing helper. Keep independent
endpoint arithmetic in the local budget before carried composition; inherited
map uncertainty is not charged. Attach maxima of the accepted correction
radii to the same global composed maps. No independent leaf integration.
The candidate's native rectangle encloses both the ordinary map range and
the root observation. The common path is accessible only through an internal
qualification gate; default native behavior is unchanged. The new regression
uses the actual posterior solver through public step, checking temporal retry,
refinement at unchanged duration, retry-floor exhaustion, analytic
reach/endpoint enclosures and continuation recombination. Preserve the
native finite corrected-range check on the global maps before acceptance;
this check does not compare the error with the tolerance. Timed/supplied-bound/affine/symbolic/directional/
coordinated paths and all other concrete integrators are not yet migrated;
explicit qualification rejects unsupported dispatch, not silently falls back.
Same-duration alternative candidate protocol remains open. No build/test run
locally; CI must qualify this increment before enabling production splitting.


## 2026-12-19 — Connect the classical a priori SERIES producer

Parent a8ab910. Ubuntu, macOS and Coverage succeeded at inspection;
Windows and Sanitizers were still running. Add the second real producer
through the same common typed transaction (no new acceptance algorithm).
Use prepare_classical_series_candidate and evaluate_classical_series_leaf
with the configured fixed-duration bounder, original centre/range jets,
coefficient selection and sweeper. The interpolation certificate includes
the fixed global expansion centre. A missing global bound is not a failed
generation: the existing centre-only point proposal remains available.
The native error envelope includes forward restriction and independent
endpoint arithmetic before inherited-map composition. Assembly attaches
the maximum covering radii on the single carried map. The original
native tolerance is optional; do not manufacture one for the unlimited
constructor. No default dispatch changes.

Qualification initially supports ordinary autonomous equations without
supplied bounds or auxiliary bounding subdivision; the latter remains
an independent historical mechanism. The common requested-duration-first
halving search uses the default minimum and the legacy 63 permitted
flow-error reductions; the ordinary native adaptive entry point with
its existing 3/4, 2/3 reductions and bounder semantics is unchanged.
TaylorSeriesBounderIntegrator explicitly does not inherit this producer:
its native self-bounding existence proof needs a separate migration.
The new production regression uses an odd cubic carried chart and x'=x,
requires a finite root error strictly larger than both finite leaf errors,
selects a test tolerance between them, and checks root acceptance without
a tolerance, temporal reduction with depth zero, unchanged duration with
refinement, time metadata and independent analytic enclosures. No solver
policy or tolerance defaults changed, no dependency updates, no local
build/test or benchmark; CI must verify this increment. Same-duration
candidate alternatives, the remaining proof families and other dispatch
configurations remain open.


## 2026-12-19 — Complete override annotations on the self-bounding integrator

Parent b5ed0dc. The supplied macOS Release build reports three
-Werror=inconsistent-missing-override diagnostics in
TaylorSeriesBounderIntegrator after adding its numerical producer override.
Mark the existing clone, _write and adaptive flow_step declarations override
and remove their redundant virtual specifiers. All three signatures already
override base virtual functions. No implementation, proof, tolerance, test,
configuration or dependency changes. No local build/run; CI must verify
compilation and the classical SERIES producer regression.


## 2026-12-19 — Ordered same-duration numerical alternatives

Parent b898a08. Ubuntu and macOS passed at inspection; Windows, Coverage
and Sanitizers were still running. Generalize the existing common covering
transaction to a finite ordered sequence of native proposal slots. Native
configuration supplies the number and order of slots; indexed generation
may return an unavailable slot. The common layer performs the existing
partition transaction for each available immutable candidate, then tries
the next candidate at the SAME duration only if that covering fails.
It restarts from the last published geometry and a fresh proof cache on
each candidate. Only exhaustion allows temporal halving; fixed requests
never shorten. First implementation decision: candidate-major ordering
(full spatial budget for each proposal), not root-first across all proposals.
This preserves the existing one-candidate behavior. No candidate receives
partition policy, no leaf selects its own candidate. The finite sequence
is an initial protocol for configured order ranges/reference alternatives;
feedback-driven incremental generation remains to be designed where needed.
The typed adapter and public qualification dispatch both use this protocol.
Add an explicitly synthetic zero-field regression through the typed public
step path and common driver: unavailable slot, partial proof failure,
new candidate with fresh root/leaf proofs, single assembly, exhaustion,
retry restarting at slot zero, and exact-duration failure. Existing native
producers still have one slot. No new concrete solver migration or default
configuration, proof, tolerance or dependency changes. No local build/run;
CI must qualify the new regression.


## 2026-12-19 — Fixed-order graded SERIES through the common producer

Parent d2c34ec. macOS passed at inspection; the other workflows were
still running. The native graded adaptive order search is NOT a simple
ordered enumeration: after a rejected order, it compares current error
with previous error (factor four), increases spatial order and resets
temporal order if improvement is insufficient, otherwise increases temporal
order. The finite-slot protocol alone cannot express this faithfully
without introducing feedback or recomputing rejected candidates. Do not
replace that numerical heuristic with a lexicographic enumeration.

First connect fixed-order DIRECT/SERIES, using the existing graded
Procedure recurrence, original coefficient assembly and interpolation
proof. Keep a single immutable symmetric reference; retain a centre-only
proposal if the global bound is unavailable, and evaluate the existing
range jet on the hull of each observed state box with the global centre.
Reuse the classical additive composition, local arithmetic accounting and
covering assembly in one shared ordinary SERIES adapter. Neither the
classical proof nor its policy changes. The common layer still owns all
accuracy comparisons and partition/time decisions. No native defaults
changed. The new real-solver test distinguishes finite above-tolerance
root evidence from accepted leaf evidence, verifies unchanged duration
with splitting, temporal reduction without it, continuation recombination
and analytic reach/endpoint enclosures. Adaptive orders, Gronwall modes
and original affine Procedure evaluation explicitly remain unqualified;
ordinary legacy behavior is unchanged. Feedback from failed proposals,
and its interaction with the common spatial search, is the next required
protocol extension. Timed/supplied-bound/affine/symbolic/directional/
coordinated paths are not migrated here. No local build/run, benchmarks
or dependency changes; CI must qualify this increment.


## 2026-12-19 — Include the vector Procedure specialization before instantiation

Parent adac835. The new by-value Vector<Procedure<ValidatedNumber>> member
in GradedSeriesStepCandidate requires the complete partial specialization
from function/procedure.hpp, not merely the forward declaration of Procedure
and the primary algebra Vector template. The integrator.cpp include of
procedure.hpp occurred later, after the evidence header. The supplied macOS
log therefore reports missing result_size, argument_size, temporaries_size
and vector-function constructors throughout existing graded code. The
pinned function dependency defines all of these in its specialization.
Include procedure.hpp directly in series_flow_evidence.hpp before its use;
no change to native procedures, numerical proofs, tests or gitlinks.
All five workflows of d2c34ec succeeded; all five of adac835 failed.
No local compile/run; new CI must verify the include-order fix and tests.


## 2026-12-20 — Rejected-slot feedback and native graded adaptive order selection

Parent 69e4dd2; all five workflows passed. Extend indexed generation with
optional numerical feedback from the immediately preceding rejected slot.
The common driver reports whether a candidate existed, and the status and
complete local error envelope of a root proof if it was actually performed.
No extra root proof, geometry, budgets, or stale certificates are passed.
Feedback is absent at each new duration; generation may use a cursor owned
by the transaction-local producer, not by the integrator or a clone.

Connect ordinary autonomous DIRECT/SERIES with adaptive graded orders.
Retain the native error comparison (factor four) and spatial increment /
temporal reset, sharing the transition with legacy graded_series_flow_step.
Where the global interpolation bound exists, the original native forward
patch error is computed from the same wide model before stripping its
remainder. It is an order-selection metric only: acceptance still uses
complete reach/endpoint certificates on the original carried chart. The
first increment is temporal unless already maximal. When either compared
native metric is unavailable/nonfinite, no finite metric is invented;
try the temporal increment first, then spatial at the temporal maximum.
This is a new choice for a previously unhandled situation (no global bound
but splitting can certify a candidate). A finite grid upper bound limits
slots; unused trailing slots do not generate numerical candidates. The
candidate-major covering order remains unchanged. No native default path
or tolerance changed. Gronwall and nonordinary configurations still reject
qualification. Regression checks actual native metric against legacy
assembly, real higher-order acceptance at unchanged duration, analytic
reach and endpoint, and feedback for unavailable/inconclusive/unobserved/finite
roots, resetting on temporal retry. No local compilation or tests run;
CI must qualify this increment.


## 2026-12-20 — Graded DIRECT Gronwall and SERIES fallback

Parent dd5cbf7; macOS, Ubuntu, Windows and Sanitizers passed at inspection,
Coverage still running. Separate the existing graded Gronwall point,
initial defect and residual patches from the componentwise theorem and
attachment. The original proof arithmetic and residual sweeper are shared
with the legacy wrapper, which keeps its ordinary unobserved ranges and
tolerance comparison. In the new path observe the same global defect and
point on each carried state image and full forward slab; use the configured
fixed-duration Euler proof on that image, and the hull of the certified
solution bound with the point range for the original Jacobian theorem.
DIRECT generation does not require successful global bounding. No new
correction ball or tolerance. Retain the componentwise correction and
charge reach/independent endpoint arithmetic before carried composition.
The ordinary additive adapter shares assembly with both SERIES methods.

For GRONWALL_WITH_SERIES_FALLBACK the producer exposes two ordered slots
at each duration: the direct Gronwall candidate followed by the original
fixed-order SERIES candidate. The existing common driver exhausts the
configured covering of the first before considering the second; never mix
certificates between the proofs. This is the established candidate-major
choice, not a new solver-specific splitting policy. Both proofs are
kept distinct in the native variant. TAYLOR_PATCH and PHYSICAL_AFFINE_PATCH
construction, explicit supplied bounds, affine/time/parameter and other
nonordinary configurations remain unqualified; no silent substitution of
DIRECT for those proposal methods. New regression checks finite root/leaf
error separation on the actual solver, fixed-duration failure, temporal
retry, refinement, recombination, Gronwall preference, and a narrow
positive state chart separating the two actual native proofs to require
fallback at the same duration, with analytic reach/endpoint enclosures.
The narrow-chart separation is a numerical test hypothesis to be checked
by CI, not a claim of a measured benchmark. The internal test-access shim
constructs prescribed requests without a supplied bound exactly as the
common driver constructs its private fixed requests; no public constructor
or default dispatch is added. No local compilation/run or
dependency changes; legacy default dispatch unchanged.


## 2026-12-20 — Native self-bounding SERIES and strict accuracy

Parent f5218c6; macOS, Ubuntu, Coverage and Sanitizers passed at inspection;
Windows still running. Expose TaylorSeriesBounderIntegrator's native
centre-series widened proposal and range self-inclusion, not Euler or
another external existence theorem. Share the widened state/time proposal
construction with the legacy adaptive path (state radius doubled, time
extent 3h/2). One global bound proposal and one immutable point reference
per duration. Observe the widened proposal on each leaf's interpolation
hull with the fixed global centre. Evaluate the original conditional range
jet on that proposed box; certify the whole interpolation hull and forward
slab by the native refines(enclosure, proposed_box) test before returning
any coefficient error proof. Only then evaluate the smaller leaf error.
No independent leaf flow patch or local recurrence of the centre series;
no external bounder invocation. The global point is selected using the
native global proposed range jet where finite. A nonfinite proposal is not
itself a certificate. No proof is inferred from a failed inclusion.

Preserve the native strict error inequality (< rather than <=) as a
numerical comparison property of the producer, applied by common Accept
on every reach/endpoint component. The default comparison remains <=.
The ordinary additive adapter and common covering/retry/assembly are
unchanged apart from carrying this property. Legacy native retry sequence
and public defaults unchanged. The new qualification test uses a deliberately
restrictive external Euler bounder, requires finite root/leaf error
separation, tests exact equality rejection, fixed-duration failure,
refinement, retry, continuation recombination and analytic enclosures.
A separate narrow positive state chart with a loose tolerance must reject
an inadequate widened proposal on existence grounds. The numerical test
separations and the new implementation are not locally compiled or run;
CI must qualify them. Nonordinary configurations and historical auxiliary
bounding subdivision remain unqualified. No dependency changes.


## 2026-12-20 — Fixed-iteration Taylor Picard evidence

Parent e90fa26; all five workflows passed. The native Taylor Picard
algorithm starts with a certified solution box and propagates validated
enclosures through a finite compose/antiderivative recurrence on a
symmetric auxiliary time chart. It is not a posterior fixed-point proof.
First qualify configurations for which the native previous-error
early-stop rule cannot shorten the iteration count. Retain the original
global validated recurrence, factory and sweeper (native DP Taylor factory
required). For each update retain its previous point P_k and a validated
patch for d_k = x + integral f(P_k) - P_{k+1}, including arithmetic and
swept terms. This is an additional global point-only evaluation per
iteration, not a separate candidate or a leaf solve.

Certify existence with the configured fixed-duration bounder on the
observed state image (no interpolation-centre hull needed). A global
bound is valid as a fallback for any leaf. Without a global bound, the
initial box seeds proposal generation only, and the global uniform error
is NOT a certificate. On each leaf start with the distance between its
certified solution box and P_0. The finite Picard induction gives
componentwise e_{k+1,i} <= sup|d_{k,i}| + h sum_j L_{k,ij} e_{k,j},
where L bounds the field Jacobian on the hull of the certified solution
box and the observed P_k range. This explicitly bounds the composition
error in the original Picard induction; it is a new domain-sensitive
numerical estimate, not the legacy uniform Taylor arithmetic itself.
No residual contraction or Gronwall theorem, no local Picard iteration
of maps. Where the original global validated recurrence is certified,
its uniform error is an independent cap for the same final point.
Use outward arithmetic and the full forward slab; the common additive
adapter accounts for independent endpoint arithmetic and carried maps.
Rename the internal ordinary SERIES adapter to ordinary additive to
reflect its use by Picard, without changing its orchestration.

New actual-solver regression requires finite root/leaf error separation,
fixed-duration failure, temporal reduction, splitting, recombination,
analytic reach/endpoint enclosures and rejection of an uncertified
proposal despite loose tolerance. Adaptive early stopping remains
unqualified: the legacy rule examines the PREVIOUS iteration's error
and performs one more iteration before stopping; do not silently replace
it with first acceptable candidate selection. Graded Picard validation
and refinement are also not migrated. The additional global evaluation
has not been benchmarked. No local compile/run, no dependency changes,
no changes to default tolerances or dispatch. CI must qualify this step.


## 2026-12-20 — Preserve adaptive Taylor Picard iteration selection

Parent 5791d70; all five workflows passed. Share the original native
iteration-selection predicate between the legacy loop and the retained
Picard recurrence. It examines the PREVIOUS global validated enclosure
on the symmetric auxiliary chart, using a strict error comparison and
the zero-based minimum iteration index, and still performs one update
before stopping. The configured maximum remains a hard iteration cap.
This is a numerical proposal-selection criterion, not step acceptance.
The final candidate is still certified and compared with the complete
local reach/endpoint budget by common Accept, with the original
non-strict final comparison. No additional candidate slots, no second
adaptive driver, no change to the finite Picard leaf proof or assembly.

When the global bound is unavailable, the seed and its uniform error
are not validated solution enclosures. Do not use that error to stop
early; run up to the configured maximum and let the existing leaf
certifier prove existence and propagate error. This is a conservative
choice for a situation not handled by the legacy recurrence. A zero
maximum iteration count remains unqualified. The new path preserves
the native global early-stop heuristic, not a new leaf-driven stopping
heuristic. It does not yet exploit successful leaf certificates to
reduce the number of global Picard iterations; that would require a
covering-aware proposal-selection protocol and an explicit policy
choice. Default dispatch and native tolerances unchanged.

Keep the fixed-iteration splitting regression and exercise the same
scenario with an adaptive minimum. Add a separate real-solver test
comparing the selected point with the legacy flow_step and known fixed
iteration counts, distinguishing the mandatory extra update, equality
at the strict previous-error threshold and the minimum-order index.
Check distinct adjacent-order points and analytic reach/endpoint
inclusion. No dependency changes, no local build or benchmark; CI must
qualify the new regression and numerical test separations.


## 2026-12-20 — Graded Picard integral inclusion and refinement evidence

Parent 01c12ba; all five workflows passed. GradedTaylorPicardIntegrator
is a SingleFlowIntegratorBase, not a BoundedIntegratorBase. Its ordinary
adaptive path seeds the graded Picard recurrence with the initial state
box. Do not introduce an external bounder or assume that seed is a
certified solution enclosure. Retain the native configured graded
recurrence, mandatory validation update, mandatory first refinement,
relative-improvement criterion and refinement cap (zero means unlimited).
Share the refinement predicate with the legacy path. The global error
metrics used for proposal selection are not certificates of existence.

The legacy validation compares component errors of successive patches.
A decrease of radii around different polynomial centres is not by
itself a proof of Picard self-inclusion. Retain the point P and trial
radii r after the configured graded iterations. Compute a validated
integral defect T(P)-P on the symmetric chart, using an auxiliary
unswept evaluation to retain terms removed by the native graded sweeper.
This does not change the selected native polynomial or its sweeper.
For each carried observation on the forward slab, enclose the trial
tube in a state box, bound the field Jacobian there, and certify
sup|T(P)-P| + h L r <= r componentwise with outward arithmetic.
This proves invariance of the actual trial tube. Under the usual local
Lipschitz assumptions Picard convergence (factorial estimate on the
finite interval) gives existence and uniqueness; no separate contraction
threshold or correction-ball inflation is imposed. Propagate the tighter
certified radii to the actual native validation point and require its
component radii to be no larger than the original trial radii. Then
propagate through every retained global refinement update. No leaf
integrates its own map. The shared finite Picard propagation helper is
also used by the already migrated TaylorPicardIntegrator.

This explicit integral inclusion is a stronger, domain-sensitive proof
obligation than the legacy scalar error comparison, not a claim that the
old comparison alone proved inclusion. Global scalar validation failure
is not an early generation rejection: the observed inclusion and
validation update may succeed on a covering. The global refinement
heuristic still selects the candidate before local acceptance, including
its historical unlimited mode. It is not a new covering-driven refinement
heuristic. Generalize the ordinary additive adapter to accept both
bounded and non-bounded integrators; preserve rejection of auxiliary
bounding subdivision where that configuration exists.

New actual-solver regression requires finite root and leaf certificates
with a strict error separation, fixed-duration failure, temporal retry,
refinement, recombination, analytic reach/endpoint inclusion and rejection
of an inadequate trial tube even with loose tolerance. Exercise both
capped and unlimited native refinement. The numerical separation and
inclusion hypotheses are not locally tested. Diagnostics, zero order,
supplied bounds and nonordinary configurations remain unqualified.
No dependencies or default tolerances changed. No local build/run or
benchmark; CI must qualify this increment.


## 2026-12-20 — Fix non-bounded producer lambda capture warning

Parent 154f817. Clang 16 with -Werror,-Wunused-lambda-capture rejects
make_ordinary_additive_producer for GradedTaylorPicardIntegrator because
its non-bounded specialization discards the only use of the captured
solver in the if constexpr branch. Explicitly mark the capture used in
the non-bounded branch. Keep the existing runtime auxiliary bounding
subdivision check for bounded solvers, and do not impose it on
non-bounded solvers. No change to numerical generation, certification,
acceptance, assembly, tests, configuration or dependencies. The supplied
Sanitizers log establishes the compilation failure; no full local build
or test run. CI must qualify this fix and the graded Picard regression.


## 2026-12-20 — Remove solver hierarchy dependency from the additive adapter

Parent 605acf6. The unused capture fix exposed a layering issue: the
ordinary additive adapter inspected the concrete solver hierarchy solely
to reject the historical auxiliary bounding subdivision during partial
qualification. Remove the Solver template parameter, solver argument,
capture and is_base_of test entirely. The adapter now receives only the
native numerical callbacks, accuracy relation and proposal count. Move
the temporary configuration check to a shared bounded-producer helper,
called explicitly at construction of Taylor Picard, classical SERIES,
graded SERIES (including Gronwall), and self-bounding SERIES producers.
Graded Picard does not call it. The check is not a permanent distinction
in the common protocol and must be revisited when the interaction with
the old auxiliary subdivision is qualified. Its rejection occurs at
producer construction rather than generation; ordinary legacy dispatch
and numerical algorithms are unchanged. Keep existing tests and add a
bounded-producer rejection/reset regression. No dependency changes or
local full build/run; CI must qualify this change and graded Picard.


## 2026-12-20 — Exponential references and first-adequate candidate selection

Parent 46e1642; all five workflows passed. User decision: step_maximum_error
is an acceptance constraint, not a minimization objective. Do not add a
best-error selection policy to common Accept. For the new exponential
producer stop at the first candidate with an adequate covering, even if a
later reference could have a smaller error. This deliberately differs
from the historical exponential best-of-all-successful-candidates loop;
retain that legacy dispatch as the comparison baseline during qualification.
No solver hierarchy checks or changes to the common driver. Preserve the
configured constant baseline, INTERPOLATION refinement count and GRADED
BASELINE_AND_GRADED / GRADED_ONLY options as ordered proposal slots. The
transaction-local interpolation cursor retains the preceding reference,
not its nonlinear certificate, and resets at every new duration. If a
reference cannot be built, dependent interpolation slots are unavailable;
independent graded slots remain available. If a reference exists but its
defect proof fails, it can still seed interpolation. This is a deliberate
proposal/proof separation rather than reuse of a rejected certificate.

Extract the native constant and graded forcing construction, validated
slab defect patches and correction-radius calculation for reuse by the
legacy wrapper and new producer. Generate the same immutable global
reference, including its validated semigroup representation errors and
independently computed endpoint. Retain the global defect patches before
range reduction. On each observed state image use Bernstein ranges on the
same slabs and reevaluate the Jacobian on the expanded correction domain.
Preserve the scalar global contraction, sequential slab transfer and
componentwise comparison proofs, with their original outward arithmetic
and trial radius 3/4 of tolerance and reference budget 1/8. The temporal
slabs are not splitting axes. Local certificates report all reach and
endpoint errors; carried composition is separate from the local budget.
Assemble componentwise covering maxima on the same global carried maps.
No local reference generation or independent slab restarts. Since the
native trial ball is tolerance-dependent, failed self-inclusion can drive
splitting even when no finite above-budget error is available. The
qualification test searches a bounded dyadic tolerance grid with the
actual same-tolerance certificates, requiring a rejected root and two
accepted leaves before exercising the public step, retry and recombination.

Additional regressions check early termination using native reference and
forcing profile counters, recovery at the same duration through both
interpolation and graded proposals, GRADED_ONLY, stiff multi-slab reach
and independent endpoint inclusion. Preserve legacy best-candidate tests.
The new producer's profile is not yet a complete substitute for the legacy
attempt/certified-stage accounting; no timing claims. Output compression,
timed/parametric, supplied-bound, symbolic and directional paths remain
unqualified. No default dispatch, tolerance or dependency changes. No
local compilation/run or benchmark; CI must qualify this increment and
the numerical test hypotheses.


## 2026-12-20 — Fix exponential slab-index shadowing

Parent 70db4db. The supplied GCC 13 Ubuntu build log reports -Werror=shadow
in certify_reference_radii: the retained-defect traversal counter and the
later local_radii lambda parameter share the name slab_index. Rename only
the traversal counter to defect_index, including its indexing and increment.
No change to the proof, candidate selection, error budget, tests or dependencies.
The source diff is identifier-only; full build and numerical qualification
remain subject to CI. Do not mix this fix with the pending inclusion migration.


## 2026-12-20 — First-order multifunction producer

Parent 3f7b23a; all five workflows passed. Expose TaylorMultifunctionIntegrator
through the common producer for prescribed-duration requests with a supplied
state bound. Retain one global mean-velocity enclosure F(B), independent
velocity axes and the original carried map. Certify strict continuation
on each carried observation with D_i + [0,h] F(B) inside B. Assemble the
same global maps; no independent leaf integration or velocity selection.
The velocity spread is physical uncertainty, not a numerical error radius.
Report finite local Taylor arithmetic separately from inherited map errors;
there is no native step_maximum_error and no invented tolerance. Fixed
requests cannot trigger temporal retry. With fixed B and F(B), splitting
can only improve the observation range estimate, not the velocity bound.
The native field capability dispatch stays inside the producer. No changes
to the common driver, default dispatch or dependencies. Regression exercises
an overestimated nonlinear carried chart, strict continuation, preservation
of independent velocity coordinates and rejection of an insufficient bound.
The test separation and compilation remain to be verified by CI. Timed
producer support is exposed but not separately qualified in this increment.
Selected high-order inclusion and specialized dispatch remain pending.


## 2026-12-20 — Separate inclusion input-error evaluation

Parent fa9a3a6; all five workflows passed. Expose the existing input
approximation theorem through the inclusion handle independently of
surrogate integration. Reuse the same processor in the legacy paths.
The supplied tube must already enclose the trajectories required by the
native theorem; a restricted initial image is not such a tube. This is
an incremental prerequisite, not a migrated selected-inclusion producer.
No change to the surrogate solver, acceptance, default dispatch or budgets.
Full compilation and tests remain subject to CI.


## 2026-12-20 — Fix validated box predicates in input-error accessor

Parent 2383d8a. Clang 16 rejects the direct Boolean combination of
UpperBoxType emptiness and boundedness predicates: they return different
validated Kleenean types, not bool. Inspect the exact box of the supplied
outward enclosure, following the existing bound validation idiom, and
retain the positive-duration and finite/nonempty checks. Pass the original
validated box to the unchanged error processor. This fixes the reported
compilation error without relaxing the guard or changing the numerical
method. No local full build; CI must qualify this fix.


## 2026-12-20 — Expose inclusion surrogate equations before solving

Parent fba8a89; all five workflows passed. Separate construction of a
single-stage surrogate equation and its independent parameter domain from
both numerical integration and the input approximation theorem. Reuse the
same proposal in the legacy local approximation; the factory can solve
it independently with its configured integrator and supplied state bound.
The piecewise approximation explicitly has no single-stage proposal: its
second stage depends on the first endpoint and shares the input chart.
Keep both stages unchanged until their common producer is designed.
Extend the existing separated-approximation regression to compare the
independent solver and error evaluator with the original local result,
including the sinusoidal proposal that exists but exceeds the capped
solver's accuracy. This is a prerequisite for the selected inclusion
producer, not its completed migration. No default dispatch, numerical
budget or dependency changes. Compilation and regression execution are
subject to CI.

## 2026-12-20 — Retire the redundant affine Taylor integrator

Parent 9501006; all five functional workflows passed. Maintainer decision:
remove AffineIntegrator rather than migrate it into the common producer.
Its flow_step delegated to fixed-order graded SERIES even for nonlinear
fields; its separate formal flow_derivative operation has no retained
consumer in Integration. Delete the class, implementation and accessors,
and the class-specific derivative and configuration assertions. Preserve
the linear, nonlinear, timed and parameter-only enclosure scenarios as
fixed-order graded SERIES regressions, with an explicit loose test-only
accuracy limit (the retired class had no such limit). Do not change
production tolerances, native proofs, preconditioning or affine
exponential kernels. Historical inventory entries remain historical.
The selected-inclusion producer is still the next numerical task.
A dedicated affine exponential integrator remains a separate design
opportunity, not part of this removal. No dependency change or local
build; functional CI must qualify this increment.

## 2026-12-20 — Native timed SERIES subproblems for selected inclusion

Parent 084981a: Ubuntu, macOS and Coverage passed at preparation;
Windows and Sanitizers remained in progress. The selected inclusion
surrogate is a timed equation with independent input parameters. The
existing ordinary additive producer rejected both explicit time and a
supplied bound, so it could not expose the native surrogate proof.
Extend its chart adapter for classical and DIRECT graded SERIES,
including the existing graded proposal cursor. Preserve the native
absolute time chart, fixed parameter domain, forward restriction and
independent endpoint. Other additive proof families retain their existing
qualification gate. No solver type inspection or new acceptance driver.

A supplied state tube is an admissible envelope in this qualification
path, not an automatic proof of surrogate existence. Use the existing
fixed-duration interpolation bounder on the complete native parameter
domain and the hull from the observed initial image to the fixed
expansion centre; reject inconclusively if its certified box does not
fit the supplied tube. This is conservative, not a claim that failure
disproves the caller's tube. Legacy supplied-bound flow_step is unchanged.
The future inclusion input-error theorem still needs a tube certified
for the original inclusion; a surrogate bound alone is insufficient.

The internal fixed request view can also borrow an outer state mapping
while treating the numerical parameter axes as fresh independent axes.
The native proof covers their entire domain on every leaf; the shared
carried chart contains only the incoming map coordinates. Use the same
native producer and additive composition, not a nested acceptance or
leaf integration. The outer selected-inclusion producer will consume
these native operations directly. Add an analytic nonzero-clock,
fixed-parameter public two-step regression and prescribed insufficient
tube rejection, plus direct native subproblem covering/assembly for both
SERIES families with full independent input axes. This qualifies a
prerequisite, not the selected-inclusion producer or all timed methods.
No default dispatch, dependency, production tolerance or benchmark
changes. No local full build; CI must qualify this increment.

## 2026-12-20 — Compose single-stage selected inclusion native producers

Parent 41d7463: Ubuntu and macOS passed; other workflows in progress
at preparation. The affine Taylor integrator removal passed all five
functional workflows. Connect selected autonomous prescribed inclusion
steps to the actual common producer transaction. Borrow the configured
surrogate integrator's protected numerical operations through its
factory; do not call its step or legacy flow_step during certification.
At one duration generate one global surrogate per distinct selected
method, share it when the methods coincide, and retain every new input
axis on every carried leaf. Both native certificates cover the complete
surrogate forward interval and independent endpoint. The original
inclusion tube is independently checked on the observed initial image
with the existing first-order continuation enclosure primitive, shared
without changing that primitive. Together with native surrogate tube
proofs this justifies evaluating the unchanged input-error theorem on
the supplied tube. Its intrinsic radii are not numerical tolerance
charges.

Expose the optional carried arithmetic envelope through the checked
native certificate adapter. It is not a second accuracy target. Check
finite addition of intrinsic radii before acceptance, while reporting
the complete native local budgets of both surrogate methods. Assemble
each native source once from its accepted covering; keep only the
rigorous reach and independently selected endpoint, and attach their
respective intrinsic errors once. Preserve all original carried axes,
absolute solver time and outer autonomous metadata. No extra acceptance,
partition policy, per-leaf integration or default dispatch change.

Initial scope: native single-slot timed SERIES subproblems (classical and
fixed DIRECT graded SERIES). Explicitly reject a multi-slot backend
until independent proposal cursor feedback can be preserved, and reject
piecewise endpoint proposals and timed outer inclusion requests in the
qualification path. Legacy paths remain intact. New regressions use the
same global candidate on both halves, independent input axes across
two steps, distinct and shared approximations, analytic inclusion ranges,
endpoint-only affine approximation, insufficient original tube and
finite above-tolerance rejection. Successful real splitting and
recombination, alternative selection, piecewise stages, timed lifting and
remaining native backends still require qualification. No local full
build, formatting, dependency or benchmark change; CI is required.

## 2026-12-20 — Correct prescribed surrogate tube certification

Parent 783450c: Ubuntu and macOS reported failure in
native_selected_single_stage_producer. The last completed check 13.52
is the intentional insufficient-tube exception after both zero/constant
backend trials. The next unguarded step uses the affine endpoint
surrogate. Source inspection identifies a spurious adaptive Euler
Lipschitz restriction in the supplied-tube SERIES adapter: the affine
input has clock derivative 3*(1-p0^2)*p1/h, which at p0=0, p1=1 and
h=1/32 gives 96, so the complete Jacobian step limit rejects h even
though the surrogate is state-independent in this test and a wide
tube exists. The legacy prescribed SERIES flow_step does not impose
that adaptive proposal limit on a supplied tube.

Keep ordinary fixed-duration bounding and its tight evidence when
successful. For a supplied tube only, if that evidence is unavailable
or outside the tube, use the existing forward self-inclusion primitive
on the state observation joined with the global expansion centre,
evaluating the actual surrogate over the entire supplied tube,
absolute time interval and full independent parameter domain. This
independently proves existence on the supplied tube; it is not an
unchecked bypass or a new numerical tolerance. If it fails, return
inconclusiveness. The unchanged native SERIES coefficient proof follows.
The unsupplied path, original inclusion tube proof, all acceptance
policies and production settings remain unchanged.

Retain the original failing scenario, all tolerances and expected
enclosures. Add explicit affine candidate and proof assertions before
public acceptance. Add an independent steep-clock analytic regression
for both SERIES families, checking the historical bounder rejection,
successful supplied-tube proof, full forward/endpoint maps and rejection
of an insufficient supplied tube. This is a source-derived diagnosis;
full execution and verification of the fix remain subject to CI.

## 2026-12-20 — Selected inclusion covering and shared native alternatives

Parent 3c7ed45 passed all five functional workflows, including the
original affine endpoint regression and the steep-clock supplied-tube
regressions. Add a public-step qualification of genuine selected
inclusion refinement. Use the same nonlinear carried chart as the
existing SERIES error-driven regression, with a nonzero independent
input and distinct zero/constant reach/endpoint approximations.
Establish a finite root error strictly above the two leaf errors before
choosing the test-only separating tolerance. Verify fixed-duration
failure without refinement, successful common refinement, extension of
the accepted geometry by the new input axis, and fresh short-duration
recombination versus retention under the refinement-only policy.
Analytic constant-input trajectories independently check the global
reach and endpoint fibres, including two independent input choices.
The incoming nonlinear map is a constructed endpoint fixture, not a
claim that another solver generated it. No injected numerical proof.

For coincident selected methods the numerical proposal and complete
local error envelope are already shared. Pass the common rejected-slot
feedback and proposal index through unchanged, and expose the native
candidate count instead of rejecting an adaptive order configuration.
No new acceptance or retry logic; the native graded order cursor is
unchanged. Distinct selected methods with more than one native slot
still require a joint cursor and explicitly reject that configuration.
Add a real adaptive graded SERIES regression requiring another native
order at the prescribed duration, independent analytic reach and
endpoint checks, and explicit rejection of the remaining distinct
multi-slot configuration.

No production tolerance, default dispatch, dependency, formatting or
benchmark change. Local build and the new regressions have not been
executed; CI must qualify this increment.

## 2026-12-20 — Compose independent native proposal sequences

Parent 21d96cf: Ubuntu, macOS, Sanitizers and Coverage passed;
Windows remained in progress at preparation. The public selected
inclusion regression establishes successful numerical refinement,
independent suffix lift and fresh recombination. Extend independent
single-stage reach and endpoint methods to adaptive native orders.

Introduce an internal ordered product of two independent producer
cursors. The common Accept requests slots exactly as before; the
product enumerates first-source rows and second-source columns,
retaining the immutable first-source candidate within a row and
restarting the second cursor when the row advances. Check the product
count for overflow. Missing first proposals exclude their row, missing
second proposals exclude only their pair. This conservative enumeration
may attempt more pairs than a future evidence-guided proposal order,
but it does not skip a valid pair or assume that a root failure excludes
a covering. Coincident methods retain the original single sequence.

Feed each native cursor only its own generation availability and root
numerical feedback when the common covering actually observes that
root. Both native proofs are evaluated on that observation even when
one is inconclusive. An unobserved branch root stays unobserved. The
composite result still reports the full native local error envelope to
common Accept; the native proofs, limits and intrinsic radii are
unchanged. No cached leaf or root certificate survives a rejected
pair. Only immutable proposal data and diagnostic feedback survive.
No independent acceptance, geometry selection or duration retry is
performed by the product.

Add a real graded SERIES regression for distinct zero/constant sources:
check the 6-by-6 proposal product, unchanged reach error during the
first row, independently improved endpoint, then independently
improved reach with the endpoint reset. Public acceptance at the
prescribed duration and analytic checks of both maps exercise the
actual producer and retain every independent input coordinate. The
shared-method regression remains intact. Piecewise, timed outer
inclusions and other native surrogate families remain unqualified.
No local build, dependency, production tolerance, default dispatch,
formatting or benchmark changes; CI must qualify this increment.

## 2026-12-20 — Expose dependent piecewise surrogate equations

Parent dac5ed7: Ubuntu, macOS, Sanitizers and Coverage passed;
Windows was still in progress at the initial audit. The next missing
numerical boundary is sequential surrogate composition. The legacy
piecewise method solves two half-interval equations, with the second
initial enclosure obtained from the first numerical endpoint. Both
equations use the same pair of input coefficient vectors, with
opposite signs of the second coefficient contribution. A Cartesian
product of fresh per-stage input axes would change the approximation
theorem and is not authorized.

Expose one piecewise proposal descriptor with two fields, two
consecutive absolute time intervals and a single shared input domain.
It implies no certificate and does not invoke a solver. Both existing
piecewise integration entry points consume this descriptor; preserve
their different composition and intrinsic-error attachment order,
the native per-stage accuracy settings and the endpoint-only
rigor of the result. Single-stage proposals remain unchanged.

Add checks for exact stage intervals, shared parameter domain, signs
of both surrogate fields at nonzero coefficients and nonzero clock,
and independent analytic trajectory checks using the existing solver
and the legacy composed endpoint. Preserve all prior assertions.
This is a prerequisite, NOT a native piecewise producer. The missing
operation is a dependent candidate composition: certify the first
stage's endpoint and propagate its numerical error through the second
stage on the same global carried chart and shared input axes without
solving or accepting independent leaves. The native tolerance applies
to each stage as before, not to the total propagated uncertainty;
the intrinsic approximation theorem is whole-step. Do not turn two
already accepted legacy integrations into a covering certificate.

No default dispatch, numerical tolerance, partition policy, dependency
or benchmark change. No local full build or apply-format. CI pending.

## 2026-12-20 — Retire PiecewiseApproximation

Parent 7052b9a: Ubuntu, macOS, Coverage and Sanitizers passed at
preparation; Windows was still in progress. Maintainer explicitly
removed the piecewise input approximation to keep the architecture
simple. It was endpoint-rigorous only, not a valid whole-tube reach
strategy. Delete its C++ type, error-processor specializations,
Python binding, factory dispatch, both legacy stage-composition paths
and the recently introduced dependent proposal descriptor. Do not
introduce a sequential producer abstraction. The four remaining
strategies have a single mandatory surrogate equation; simplify the
recent optional single_stage_surrogate interface to surrogate_equation.
Preserve the indices, parameter domains, numerical and intrinsic
error formulas, native limits and selection of the remaining methods.
Remove only retired-strategy assertions. In timed and correlated
coordinated regressions replace the retired two-coefficient endpoint
with the supported affine endpoint to retain independent two-axis
coverage, without changing fields, durations, targets or assertions.
Keep switching-input enclosure tests and unrelated piecewise
reach/symbolic/exponential features. External references in Evolution
and Examples require separate maintainer authorization; no changes
outside Integration. No dependency, default dispatch, benchmark or
format change. No local build; CI must qualify this increment.

## 2026-12-20 — Audit the shared dispatch boundary before completion

The maintainer reaffirmed structural orthogonality: compatibility with
existing features must follow from the common architecture, not separate
feature-specific splitting campaigns. The active completion plan above
supersedes any earlier task ordering that suggests otherwise.

Source audit on the prepared removal commit 4a7cd46:
- validated_step_integrator.cpp: _dispatch_step, _accept_numerical_producer,
  _conditioned_equation_step, _conditioned_inclusion_step,
  _interval_equation_step and native_preconditioned_flow_step.
- symbolic_flow_step.cpp: _symbolic_step, _symbolic_numerical_step,
  _high_order_inclusion_local_step and _symbolic_high_order_step.
- coordinated_accuracy_controller.hpp: CoordinatedNativeTrials.

The next implementation is the minimal shared numerical boundary
refactoring, with missing native operations completed through the same
interface. Do not build configuration-specific splitting adapters.
No numerical code, defaults, tolerances, dependencies or tests changed
by this planning increment. Remote main was still 7052b9a with all five
functional workflows successful. The removal commit 4a7cd46 exists but
its ref update was not authorized; it must be published and qualified
before subsequent numerical changes are published. This journal update
is prepared on that commit, not a claim that main already contains it.

## 2026-12-20 — Timed selected surrogate proof on the original chart

Prepared on unpublished 8cdd9d9. Remote main remains 7052b9a with
all five functional workflows passing. Reuse the existing autonomous
clock/parameter lift for the intrinsic input-error theorem, including
its original augmented bound. Share the lift with both legacy callers.
For the numerical surrogate, substitute the exact physical clock and
solver clock by the same native time coordinate, retain fixed model
parameters as the native persistent prefix and append fresh input
parameters as a suffix. Certify only the physical state equations,
using the existing timed SERIES proof on the full native parameter
domain and physical supplied tube. This avoids treating known clock
and stationary parameter rows as uncertain state coordinates requiring
a strict augmented continuation box. The original timed inclusion
tube is checked separately on each carried observation as before.

Extend the existing fixed numerical request view with a persistent
parameter prefix count; the shared carried-flow argument construction
already supports independent suffixes. No new producer abstraction,
partition or retry policy. Preserve native local accuracy, independent
reach/endpoint selection and the intrinsic error theorem. Add a
two-step analytic timed regression with a nonzero clock, persistent
parameter, zero reach and constant/affine endpoints, direct two-leaf
proof and independent fresh input choices. Correlated external
conditioning remains a shared dispatch qualification task, not a
special splitting implementation. No default dispatch, dependency,
formatting or production tolerance changes. This increment is not
published or compiled; qualify the removal commit before publishing
subsequent numerical work.

## 2026-12-20 — Share timed Picard argument and tube evidence

Parent f02d7dc passed all five functional workflows by the final
tree audit. The timed selected inclusion and piecewise removal
regressions are included in these runs.

The bounded and graded Picard producers already use the common
additive transaction, but their retained integral proof was limited
to autonomous state-only arguments. Reuse the native Picard clock
and parameter projection in both recurrences and their actual
point-update defects. Evaluate the state Jacobian over the complete
native clock and parameter domains; propagate only state-column
uncertainty. The same integral induction and graded invariant-tube
proof remain in force. No SERIES coefficient proof is substituted.

Extract the existing prescribed-tube continuation evidence from the
SERIES interpolation helper. SERIES still supplies the hull with its
fixed expansion centre; bounded Picard supplies its observed initial
region. For prescribed tubes use the native supplied seed, and require
independent continuation evidence before using a global Picard cap.
Graded Picard retains its own invariant-tube proof and checks that
the proved tube fits a supplied admissible envelope. This matters for
surrogate error theorems; no new splitting condition is introduced.
Unsupplied autonomous proposal/iteration settings are unchanged.

Extend the existing analytic timed additive regression to both
Picard families, retaining all SERIES checks, including independent
parameter suffixes, two-step persistent parameters, leaf evidence and
rejection of an insufficient prescribed tube. No new dispatch or
partition abstraction, default change, dependency, tolerance or
format change. The new paths are uncompiled locally; CI is required.

## 2026-12-20 — Share carried native equation coordinates across proof families

Parent 37d9e08: macOS passed, remaining functional jobs in progress
during preparation. The native posterior and exponential kernels already
construct timed candidates and certify their native defects. Their
qualification wrappers, not the native theorems, were rejecting these
requests. Reuse the original timed proposal paths and the same common
additive covering assembly. Factor the initial chart construction out
of the additive adapters and observe native [state, persistent parameter]
domains through one carried-coordinate helper. Persistent parameters are
exact original chart coordinates, never new axes; the state observation
retains its dependence on the carried map. Native state-Jacobian proof
domains still include the complete fixed parameter range. No candidate
or defect is regenerated on a leaf.

Both a posteriori producers retain their original elapsed-time native
coordinates and metadata. Preserve the existing supplied state bound
condition on the complete corrected local reach patch, including every
exponential slab, before carried composition. This is conservative
with respect to a smaller observed fibre, but retains the legacy
returned-local-tube requirement; it is not an unrelated width or guard
criterion. The independent endpoint and all native accuracy budgets
are unchanged. Both carry the arithmetic envelope already computed
during proof. No mandatory bounder is introduced.

Extend the shared timed analytic regression to posterior and exponential
methods, including graded and interpolated reference construction,
persistent parameter leaves, supplied-bound rejection and two-step
continuation. Keep the existing fresh-input regressions for the four
SingleFlow methods; the two a posteriori integrators are IntegratorBase
implementations, not configured surrogate SingleFlow backends. Output
compression, other native strategies and the ordinary dispatch
integration remain unqualified. No default, dependency, production
tolerance, formatting or benchmark change; CI must qualify this work.

## 2026-12-20 — Optional compression on the accepted numerical output

The exponential output compression is an existing certified arithmetic
representation operation, not a numerical candidate or an acceptance
condition. Remove its qualification guard. Apply the existing compressor
to the corrected LOCAL maps obtained from the complete covering, before
the ordinary carried composition, using exactly the existing compression
threshold and native error budget. The uncompressed assembled carried maps
remain the valid fallback. Compression that exceeds the budget, supplied
state envelope, or yields a nonfinite composed range does not select a
different proposal, refine the geometry or retry the duration. This also
avoids charging inherited trajectory error to a fresh local error budget.
The covering certificates describe the uncompressed native proof; the
optional validated sweep accounts independently for its additional error
within the same native limit.

Reuse the existing coefficient-level compression regression through both
legacy and common public dispatch, preserving its exact coefficient and
error checks. Also check a prescribed continuation of the compressed
endpoint, its chart, partition and analytic reach/endpoint enclosure.
No new splitting mechanism, dependency, production tolerance, default
dispatch or format change. No local build; qualify through CI.

## 2026-12-20 — Fix compression regression variable shadowing

Parent 7196162: macOS, Windows and Sanitizers succeeded; Ubuntu and
Coverage failed. GCC with -Werror=shadow rejects the local solver name
sparse because the existing coefficient verification lambda declares a
pointer with the same name. Rename only the outer solver and its uses
to compressed_solver. Preserve every regression assertion and all
production numerical code. No local build or format run.

## 2026-12-20 — Expose existing materialized Gronwall proposals

Parent 36adeff passed all five functional workflows. Reuse the native
TAYLOR_PATCH proposal construction in the common Gronwall/optional
SERIES fallback producer, keeping the exact original field in the
residual and Jacobian proof. The ordinary DIRECT path remains unchanged.
A materialized proposal requires a finite global domain: use the
prescribed admissible tube or the existing native global solution bound.
If no such domain is available, this proposal slot is unavailable;
do not generate separate materializations on individual leaves or
silently substitute DIRECT. With a prescribed domain, continuation
still requires the shared solution-bound proof on each observation.
Use the same solution-bound primitive as bounded Picard; no additional
bounder or partition policy. SERIES fallback remains a separate native
candidate at the same duration, certified on the original field.

The legacy Gronwall theorem supports fixed orders and autonomous
equations only. Do not invent timed or adaptive-order Gronwall support
as part of the migration. PHYSICAL_AFFINE_PATCH and ORIGINAL_PROCEDURE
depend on the existing affine preparation context and belong at the
shared dispatch boundary; they are not new splitting variants.

Keep all existing DIRECT refinement/fallback regressions. Replace the
obsolete TAYLOR_PATCH qualification rejection with a genuine unsupported
physical-affine proposal rejection. Add a nonlinear analytic regression
for both ordinary proposal constructions, prescribed and unsupplied
tubes, one global candidate and two leaf certificates, continuation
and rejection of an insufficient prescribed tube. No default, tolerance,
dependency, formatting or benchmark changes. No local build.

## 2026-12-20 — Move completion inside the common numerical transaction

Parent 82ebf4f passed all five functional workflows. Ordinary Gronwall
and materialized proposals are qualified in the tested configurations.
Start the structural dispatch migration without adding a second
acceptance driver. The existing common covering transaction now
supports an explicit downstream completion operation on a tentative,
assembled step. A false result means a downstream numerical rejection,
not a failed leaf proof. It can exhaust native alternatives and retry
duration only through the existing driver; no further refinement of
an already proved covering, no leaked geometry or certificates.
Exceptions still propagate rather than being misclassified as numerical
inconclusiveness. Prescribed duration stays exact. Validation and
attachment of the lifted partition occur on tentative results before
completion, with publication only after successful completion.

Move the ordinary qualification call to the existing ordinary dispatch
boundary, after request preparation and validation. Ordinary directional
continuation now uses the same completion as the legacy ordinary path,
not a producer-specific adapter. The directional operation is optional
and never adds a new splitting condition. Retain the guards for affine,
symbolic, correlated and coordinated requests until their existing
preparation and composition operations are connected to the same
transaction. This increment does not yet transport affine/symbolic
charts or coordinate controller retuning; the next step is to expose the
prepared chart and completion context instead of duplicating native
proofs. No changes to the mathematical kernels, defaults, dependencies
or tolerances. Regression covers explicit rejection after a complete
covering, STATIC geometry rollback, exact-duration failure and ordinary
directional continuation over two steps. No local build or format run.


## 2026-12-20 — Expose prepared numerical coordinates to common Accept

Parent bdaf274 passed Ubuntu, macOS, Windows, Sanitizers and Coverage.
Introduce a transaction-local prepared numerical context. It separates the
request in native coordinates from the original carried chart and inherited
immutable geometry. Ordinary dispatch constructs the same context from its
unchanged request; a prepared equation can instead borrow a state map on
the original chart while the numerical request describes a local rectangle.
Only the existing driver receives inherited geometry. The fixed request
view passes the carried map to the unchanged producer operations, keeping
native fixed parameters as original independent axes. No new proof or
retry policy, no solver-specific splitting adapter, and no inferred chart
replacement.

The tentative result already carries its accepted partition before
completion. Recheck the duration and original chart after a successful
completion, and attach the same lifted partition even if completion
replaces the result representation. A rejected completion still discards
all tentative geometry. A chart mismatch is a contract error, not a
numerical rejection or a new refinement condition.

Add a regression through the real posterior producer and shared transaction
on a two-axis carried chart and a distinct one-dimensional numerical box.
Use an affine state-map fixture, inherited STATIC split geometry, analytic
reach and endpoint values, completion rejection and a completion attempting
to publish the wrong chart. The inherited geometry is a constructed test
fixture; this is not public affine-dispatch qualification. This boundary
now transports ordinary prepared state maps and geometry; correlated
conditioning, symbolic remainder composition, native affine dispatch and
coordinated retuning still require their existing operations to consume it.
Do not replace symbolic correlations by a materialized interval map or
introduce independent axes for correlated parameters. No default, native
kernel, tolerance, dependency, benchmark or format change. No local build;
CI must qualify this increment.


## 2026-12-20 — Carry correlated numerical arguments through common Accept

Extend the prepared context with the existing joined clock/parameter map.
For qualified adaptive interval equations, the ordinary conditioning
preparation now feeds the common transaction. The local request retains
its elapsed-time field and full fixed parameter domain for native generation;
the assembled output retains the original chart and outer metadata, with no
new independent axes for clock or fixed parameters. The common partition
criterion uses the joined state and conditioning maps when these are present,
without changing the radius-weighted Jacobian column-norm algorithm.

The native candidate owns its conditioning data. Reuse carried_flow_arguments
in the existing additive composition and the existing interval composition
for optional exponential compression. Observe the correlated parameters on
original leaves with the shared range operation. Keep the complete native
parameter domain for SERIES interpolation coefficients and continuation
bounds; use the leaf observation only in the final polynomial error.
Picard observes the same global iterates on the leaf tube; posterior and
exponential use the existing observed defect and correction proofs. No local
candidate is generated on a leaf, and no inherited uncertainty is charged
to the local numerical error budget. The outer Jacobian and other native
conservative full-domain obligations are not relaxed.

Add a public two-step regression with correlated state, nonconstant clock
and parameter maps across the four timed SERIES/Picard methods and the two
a posteriori methods. Check observed parameter intervals, analytic reach and
endpoint fibres, original chart, inherited geometry and elapsed-time metadata.
No claim of forced splitting in this analytic fixture. Correlated inclusions,
symbolic remainder composition, affine dispatch and coordinated retuning
remain guarded. Existing unsupported timed numerical methods stay unsupported.
No defaults, dependency, production tolerance, benchmark or format change.
No local build; qualify via CI before further migration.


## 2026-12-21 — Retain symbolic state through the common numerical covering

Parent 1fe513d passed Ubuntu, macOS, Windows, Coverage and Sanitizers.
Connect non-affine symbolic equation dispatch to the same prepared context
and acceptance transaction. Materialize the carried state only as an
observation map for the existing leaf proofs; keep the actual symbolic
state (including shared generators) alive independently. The native
proposal rectangle also includes the unperturbed polynomial-to-remainder
segments required for symbolic composition. Do not equate this larger
rectangle with the original carried parameter chart.

The common additive assembly uses the existing symbolic branch chart
construction on the globally defined numerical point maps, with their
arithmetic errors. Only after symbolic composition, add the covering's
native correction radii as fresh independent output error. A correction
certified on the union of carried leaf images is NOT a certificate of a
flow on the full native rectangle. In particular do not present a
fibre-certified local patch to an arbitrary downstream local solver.
Preserve the actual symbolic result when assembling its materialized
ordinary maps and publish it together with the original partition.
The local native tolerance remains independent of inherited uncertainty.

Both ordinary and correlated symbolic equations use this boundary; the
existing conditioning lift retains the native clock and parameter maps.
The exponential optional compression combination is explicitly rejected
in qualification until its symbolic composition is integrated; no silent
fallback or default change. Affine, coordinated, and inclusion dispatch
remain guarded. In particular the affine transition and physical accuracy
must consume the scoped native proof without assuming a globally certified
local flow. Add a public two-step regression on six ordinary producers
with shared symbolic generators, a nonzero start, analytic enclosures and
support in the difference direction; this does not force leaf refinement
or qualify the correlated symbolic combination. No local build, format,
dependency, tolerance or benchmark changes. CI must qualify this increment.


## 2026-12-21 — Fix symbolic assembly return-type lookup

Parent c821581 failed Clang compilation in symbolic_flow_step.cpp:
the leading return type of the out-of-namespace definition of
IntegrationDetail::PreparedSymbolicComposition::assemble must itself
be qualified with IntegrationDetail. Qualify that type; the function
body, declaration, native proofs, tests and numerical behaviour are
unchanged. No local build; rerun the functional CI on this correction.


## 2026-12-21 — Check symbolic continuation on the certified duration

Parent 4beb6f0 compiles, but the prepared_symbolic_equation regression
reports an out-of-range symbolic reach section. The fixture requests an
adaptive suggestion h, then samples initial_time+h/2 irrespective of the
accepted duration. The common assembly checks that ordinary and symbolic
time metadata agree. The reported failure therefore indicates a shorter
accepted step, not evidence that the reach-section range check is wrong.
The particular native proof rejection has not been independently measured.

Check positive duration at most h and matching symbolic/ordinary times.
Sample all symbolic reach sections at the actual certified midpoint, and
check analytic state enclosures as well as the existing difference support.
Do not silently waive requested-duration-first acceptance: for each skipped
larger dyadic trial, repeat the prescribed-duration transaction with the
same solver, symbolic input, observation chart and inherited STATIC tree;
require FlowTimeStepException. Check that the accepted duration belongs to
the retry sequence. Keep the two-step fixture, all six solvers, field,
accuracy limits and correlation checks unchanged. This distinguishes a
legitimate inconclusive/above-budget native proof from an avoidable adaptive
shortening; it does not assert that a mathematically simple field must be
proved at every duration by a finite numerical proof. No production code,
dependency or configuration changes. No local execution; CI must qualify.


## 2026-12-21 — Isolate symbolic allocation failure by backend and native stage

Parent fe10646 reports std::bad_alloc after a completed two-step solver
iteration, last check second.initial_time() == first.final_time(). The
single aggregate case did not identify which subsequent backend or step
failed. By the check count the posterior boundary is a suspect, not a
confirmed diagnosis. Ubuntu, Sanitizers and macOS report failure; job
logs and the GCC backtrace artifact are not readable through the current
GitHub connector, and local checkout is unavailable.

Keep the original two-step fixture, all six configurations, analytic
checks, support checks and retry replay. Register the six invocations
as individually named cases, with distinct first/second public-step
allocation diagnostics and an explicit symbolic continuation prerequisite.
Add separately registered posterior and exponential native-stage probes
on the identical two-dimensional constant drift: ordinary generation,
proof and assembly, then prepared symbolic generation, proof and assembly.
Check the fixed requested duration at this simple analytic fixture; a
failed proof is not assembled and cannot be reported as a successful
step. This isolates an existing local kernel fault from the prepared
symbolic adapter or common transaction. A bad_alloc remains a failing
case, never a numerical rejection, retry or passing test. No production
change or unverified claim of a fix; no local build. Use CI diagnostics
before modifying a numerical kernel or advancing affine migration.


## 2026-12-21 — Preserve optional carried evidence in posterior and exponential certificates

The sanitizer trace for 1ece6e0 identifies undefined behaviour in
ExponentialSeriesIntegrator's first public symbolic step, at the return
of the native Certify operation (exponential_series_integrator.cpp:1047).
The symbolic path deliberately leaves the interval carried envelope
empty, but the return expression dereferenced it to construct another
optional. This is undefined behaviour and explains the invalid vector
address and earlier bad_alloc. Posterior Taylor has the same source-level
defect even though the supplied trace is from Exponential. The common
additive SERIES/Picard path already moves the optional itself correctly.

Move the optional itself in both posterior and exponential certificates,
retaining nullopt for symbolic composition and the actual envelope for
ordinary interval composition. The native proof and its local error
budget are unchanged; symbolic assembly still uses the original symbolic
state and fresh covering corrections. The type-erased certificate and
covering already preserve optional carried evidence without dereferencing
it. Extend the existing two stage probes to explicitly check optional
presence in the ordinary branch and absence in the symbolic branch.
Keep all analytic, correlation and adaptive retry checks, with no change
to the solver configuration, dependencies or tolerances. No local build;
require sanitizer and functional CI qualification before affine migration.


## 2026-12-21 — Expose covering-scoped fresh evidence to affine completion

Parent e5aa6ef passed all five workflows, including Sanitizers. Begin the
native affine integration at the completion boundary: a fresh additive
certificate retains the original point maps and covering correction,
separately from the assembled carried interval or symbolic result. The
common transaction transports this evidence privately to a completion
operation, alongside the tentative accepted partition. Ordinary completion
and evidence-aware completion are mutually exclusive; both are owned by the
same acceptance driver. Rejection discards tentative geometry and evidence.
The evidence does not become a public step representation, and no corrected
local patch is represented as a globally validated rectangular flow.

Add a physical fresh-error primitive using existing affine point
reconstruction and outward absolute-matrix transport of the covering
correction for every slab and independent endpoint. Reconstruction
arithmetic on the native points is included; inherited carried error is
not a fresh numerical budget. Nonfinite corrections cannot certify. The
six uncompressed additive equation producers (including symbolic assembly)
retain their evidence; optional exponential compression deliberately does
not promise this evidence. No new proof, partition or retry policy.

Add a signed affine scale fixture with distinct reach and endpoint radii,
and exercise evidence-aware completion with the real posterior producer
on a different original chart and inherited STATIC covering. Check
analytic endpoint, native versus carried arguments, physical error
acceptance and downstream rejection/rollback. This increment does not yet
change public affine dispatch, stationary restoration, physical output
composition or next-frame selection; those must use this scoped boundary
rather than treating a covering correction as a global native flow. No
coordinated retuning, default, dependency, format or benchmark changes.
No local build; qualify via CI before the next dispatch increment.


## 2026-12-21 — Fix explicit construction of the physical test tolerance

Parent 98d22ed fails Clang compilation of test_native_parameter_step.cpp
at the new fresh affine completion callback. FloatDP does not accept a
raw double with a precision argument; wrap the same binary64 literal in
ExactDouble, as required by the numerical API. The subsequent callback
conversion and testing invoke diagnostics are cascading errors from the
ill-formed return expression. Preserve the tolerance, test scenario and
all checks. No production code change. No local build; qualify via CI.


## 2026-12-21 — Route qualified autonomous interval affine equations through common Accept

Use the existing affine frame preparation and transformed equation, and
pass the normalized mapping and original inherited geometry to the common
prepared numerical transaction. Respect prescribed versus suggested
duration and the larger of the native and affine minimum retry durations.
There is no nested adaptive solver in this qualified branch. The existing
legacy dispatch is unchanged until qualification is complete.

Completion reconstructs the already certified carried reach and endpoint
in physical coordinates. Prove stationarity on the complete physical tube;
restore the original stationary components and evaluate the fresh physical
error on the scoped evidence, using the initial affine expression rather
than an ODE correction for proved stationary rows. Check the supplied
physical bound, if present, before publishing any continuation. Use the
fresh endpoint points only as an orientation heuristic (not as a certified
rectangular flow), then normalize the entire certified physical endpoint
in that frame with the carried map's existing factory. Attach the next
frame and directional data in the same transaction. The common driver
retains ownership of retries and geometry. No outer affine retry loop.

Add a public two-step regression with the posterior producer, translated
and QR frames, nontrivial carried mapping, nonzero start, moving and
stationary components, analytic reach/endpoint and reconstructed next
frame. Check an exact-duration success and rejection by an insufficient
physical bound with the predecessor's geometry unchanged. The fixture
checks chart preservation, not forced leaf refinement. Other affine
configurations (timed/correlated, symbolic, inclusion, original Procedure,
physical bounding/section endpoint, custom affine bounder and coordinated
retuning) remain guarded. Optional exponential compression still does not
provide the required fresh evidence. No changes to defaults, dependencies,
production tolerances or benchmarks. No local build; qualify via CI.


## 2026-12-21 — Extend qualified affine interval acceptance to timed and correlated equations

Parent 63ed9c7 passed Ubuntu, macOS, Windows, Coverage and Sanitizers.
Reuse the qualified affine interval transaction, with the existing timed
field lift or correlated elapsed-time field and joined conditioning map.
Fixed independent parameters keep their original axes and absolute-time
metadata. External clock/parameter maps are composed on the original
chart and retain elapsed-time output metadata; the native parameter box
is only a proof domain. No nested adaptive solver or new retry policy.

Physical completion uses the same reconstruction, fresh error transport,
stationarity restoration, physical-bound check and next-frame selection.
For external conditioning, the stationary derivative proof evaluates the
clocked physical field on the physical tube, elapsed time and complete
conditioning box, not on the elapsed-time output's empty parameter domain.
For fixed parameters, retain the absolute-time and independent parameter
metadata. The native point endpoint still selects only the next frame;
the complete certified physical endpoint is normalized in that frame.

Add a public two-step regression for both kinds of timed coordinates,
with Posterior Taylor, TRANSLATE and QR, correlated initial state, moving
and stationary rows, analytic reach/endpoint, next-frame reconstruction,
clock progression and independent parameter versus elapsed-time metadata.
The second independent timed step prescribes its duration and physical
bound. This does not force leaf refinement or qualify other producers.
No change to the legacy dispatch, defaults, dependencies or tolerances.
Affine symbolic, inclusions, special affine policies and coordinated
retuning remain guarded. No local build; qualify via CI.


## 2026-12-21 — Use the named ConditioningChart members in affine dispatch

Parent 410a9fa fails compilation because the qualified affine branch
accesses ConditioningChart as a pair. The existing aggregate has named
members mapping and domain. Replace the two first and four second
accesses with their corresponding named members. This fixes the reported
six diagnostics without altering coordinate semantics, proof obligations,
configuration or regressions. No local build; qualify via CI.


## 2026-12-21 — Reconstruct autonomous affine symbolic flows inside common Completion

Extend the qualified affine path to autonomous symbolic equations. Retain
its native symbolic frame in PreparedNumericalStep; the normalized
materialized map remains only the observation used by native leaf proofs.
The local symbolic generator budget remains unbounded until physical
reconstruction. Apply the validated linear image and translation to the
already composed symbolic branches, including their covering corrections,
then apply the physical generator policy. No corrected local rectangular
flow is fabricated, and no correlated remainder is replaced by its box.
The physical continuation and next frame are published with the covering
through the same acceptance transaction. The fresh endpoint still selects
only the frame orientation. Reuse the existing symbolic PreconditionedState
constructor to carry the complete physical endpoint in that frame.

The physical fresh-error check remains independent of inherited uncertainty.
Do not apply the interval stationary-row replacement to symbolic branches:
that operation cannot restore their joint remainder. In this increment
symbolic rows must pass the full physical error budget, even if stationary;
the stationarity proof still informs the orientation heuristic. This is
conservative and does not qualify exact symbolic stationary restoration.
Timed and externally conditioned affine symbolic requests stay guarded;
qualify their combined coordinate operations separately. Compression and
other previously guarded policies remain unchanged.

Add a two-step prescribed-duration regression for Posterior Taylor with
TRANSLATE and QR, a rotated initial Jacobian, shared generator, nonzero
start, analytic branch enclosures, physical difference-direction support,
physical generator policy, reconstructed next symbolic frame and inherited
STATIC geometry. No changes to defaults, dependencies or benchmarks.
No local build; qualify via CI before further migration.


## 2026-12-21 — Combine timed and correlated affine symbolic preparation

Allow the existing prepared affine transaction to consume symbolic state
for timed independent-parameter and externally conditioned equations.
Use the existing symbolic conditioning domain construction when a symbolic
state is present: the native rectangle must include the composition
segments of the conditioning polynomial and error, not merely its value
range. Leaf observations still use the actual carried maps and the original
partition. Reuse the same symbolic assembly, physical reconstruction,
fresh error check and next-frame construction. No independent clock axes
are introduced for externally conditioned results. No new proof or retry
mechanism. The same guard on special affine policies, coordinated trials,
inclusions and compression remains. Exact symbolic stationary restoration
remains deferred; do not waive its fresh physical error.

Add a public two-step regression with Posterior Taylor, TRANSLATE and QR,
independent fixed parameters and correlated clock/parameter maps, shared
state remainder generator, analytic time-dependent common drift, absolute
versus elapsed time metadata, original chart, inherited geometry and
physical generator policy. Check analytic fibres at reach and endpoint,
materialized output and the reconstructed next symbolic frame, and the
support in the difference direction. Independent timed steps prescribe
both durations and physical bounds; correlated steps use actual accepted
durations and explicit clock progression. The clock and parameter maps
in the fixture are exact affine maps, not uncertain conditioning maps.
No forced splitting or cross-producer qualification in this fixture.
No local build, dependency, default, tolerance or benchmark changes.
Qualify via CI before further migration.

## 2026-12-21 — Qualify timed symbolic affine completion across native producers

Parent 6035427 passed Windows, macOS, Ubuntu, Coverage and Sanitizers.
Reuse the existing combined timed and correlated symbolic affine fixture
without changing its mathematical scenario, prescribed durations,
tolerances, physical generator policy, analytic fibre checks or inherited
STATIC covering checks. Parameterize it by an IntegratorBase prototype
and clone separately for TRANSLATE and QR. Keep the existing Posterior
Taylor test and register independent tests for classical SERIES, graded
SERIES, Taylor Picard, graded Picard and Exponential SERIES, with the
native configurations already used in the ordinary correlated regression.

This checks the shared preparation and completion rather than introducing
any producer-specific affine or splitting adapter. Native self-bounding
SERIES and autonomous-only graded Gronwall are not applicable to this
timed fixture. Optional compression, other affine policies, coordinated
accuracy, uncertain conditioning maps and forced refinement remain open.
No production, dependency, default, tolerance or benchmark changes.
No local build; qualify these cases via CI before further migration.

## 2026-12-21 — Restore stationary physical rows by joint symbolic composition

Prepare on b72676d. At inspection its macOS, Ubuntu and Coverage workflows
passed; Windows and Sanitizers had not finished. This increment must not
be published before the preceding qualification is complete.

A stationary derivative proved over the complete carried physical tube
justifies exact restoration of the original physical coordinate, but
does not justify pairing columns of two independently transformed
remainders. The Function and Geometry sources at the pinned dependency
commits confirm that linear images may promote residual axes and add
roundoff, Minkowski sums concatenate independent directions, and budget
reduction may discard columns. A row-wise splice of those representations
would therefore be unsound. Instead use the existing symbolic remainder
exposure and joint monomial abstraction operations. Give each original
generator and residual axis a common temporary unit coordinate, retaining
the original remainder centre separately. Recompose the same scoped
certified global point and correction, with the original physical state
normalized in the existing frame. The native time index is retained in
the private symbolic fresh evidence; do not infer it from the carried
tube, whose time is always last. Embed any external conditioning maps
on the extended chart without introducing new conditioning uncertainty.
Restore the original stationary polynomial and centre on that common
temporary chart; fresh remainder rows are zero there. Abstract only
the temporary axes jointly, preserving their common monomials and
retaining all original parameters and time. Apply the physical generator
budget afterwards. Mixed monomials are conservatively abstracted; the
temporary dimension and composition cost can grow with the number of
generators and should be measured during qualification. A temporary
chart that cannot be certified inside the native point rejects the
tentative completion, without a second solver or covering proof.

After successful restoration the usual physical error check can use the
stationary mask. It still includes arithmetic of the local affine
initial expression, conservatively as in the interval path. The native
proof obligations, original chart, retry policy and publication remain
owned by the same transaction. No new splitting or retry policy.

Add an autonomous two-step Posterior Taylor regression with TRANSLATE
and QR, a genuinely rotated starting chart, nonzero remainder centre,
shared generator, independent stationary residual, and x'=y, y'=0.
Require exact stationary fibre enclosures, analytic moving and stationary
corners, both difference-direction support bounds (to detect boxing),
the original carried domain and inherited STATIC geometry, and the next
frame's retained physical map and symbolic support. No production
defaults, dependency changes or tolerance changes. This fixture does
not independently qualify timed/correlated stationary equations, forced
refinement or other producers. No local build; qualify via CI.

## 2026-12-21 — Prepare stationary composition segments before native generation

Parent 00331e4 fails the new stationary regression on Ubuntu and macOS:
the reported exception is "Certified numerical covering failed prescribed
step completion", not a native proof or partition failure. The aggregate
message does not identify which orientation, step or downstream obligation
failed. The broad supplied physical bound and small linear fixture make
a temporary chart domain failure a leading hypothesis, not a confirmed
runtime diagnosis.

Source audit establishes a preparation defect independently of the
diagnostic: the original physical remainder is exposed and normalized
only after the numerical rectangle is fixed. Equivalent symbolic
representations can have different outward-rounded polynomial/perturbation
segment hulls; no inclusion of the new segments in the old rectangle
was established. Prepare the exposed and normalized maps before native
generation and widen the proposal rectangle by their certified segment
hull. Reuse exactly that prepared normalization in completion. Keep the
original carried chart, original observation map and leaf proof domains:
the temporary axes are composition coordinates, not splitting axes.
The scoped correction still certifies the actual original carried
fibres, not arbitrary points of the widened rectangle. No new proof,
retry or tolerance. Preparation currently applies to qualified symbolic
affine equations even if the subsequent tube has no stationary row;
measure overhead and optimize only after qualification.

Preserve the common completion rejection and ordered proposal semantics,
but report the last affine rejection reason if the transaction ultimately
throws FlowTimeStepException. Distinguish stationary composition domain,
fresh physical error and supplied physical bound. Identify the frame and
first/second prescribed step in the regression, and add explicit checks
of the prepared domain inclusions for both frames. Keep all original
analytic, stationary equality, correlation and geometry checks, the
prescribed duration and the supplied bound. No defaults, dependencies or
benchmark changes. No local build; qualify via CI before further work.

## 2026-12-21 — Carry correlated interval inclusion coordinates through common Accept

Prepare on 17d5477. Ubuntu and macOS pass the stationary symbolic
regression; the other workflows were still running at first inspection.
Publish this increment only after successful predecessor qualification.

Reuse ClockedTimedInclusion and the existing prepared coordinate
boundary for prescribed, non-affine, interval inclusion requests. The
first-order producer retains its global velocity enclosure and local
arithmetic proof; it publishes elapsed time and no independent clock
or fixed parameter axes. Selected input approximations pass the actual
conditioning map to their existing native surrogate producers. The
ordinary additive proof observes the conditioned persistent prefix on
each original leaf while keeping the complete fresh input suffix.
The existing carried argument construction already composes the prefix
and appends the independent input coordinates. Distinct reach/endpoint
suffixes and intrinsic input-error accounting remain unchanged. The
common acceptance transaction owns geometry, proof and publication.
No nested solver, new proof, splitting or retry policy.

Add one public two-step regression with first-order Taylor inclusion
and selected Zero reach / Constant or Affine endpoint, with a carried
clock and parameter that cancel in the exact drift. Check analytic
fibres, prescribed duration, elapsed metadata, independent suffixes,
explicit clock and parameter lifting, and inherited STATIC covering.
First-order proof intentionally retains the full global mean-velocity
enclosure. This increment does not qualify symbolic or affine inclusion
preparation, coordinated retuning, additional surrogate backend
configurations or forced refinement in the correlated scenario.
No defaults, dependency, tolerance or benchmark changes. No local build;
qualify via CI before further migration.

## 2026-12-21 — Retain symbolic history in correlated first-order inclusion acceptance

Prepare on 33c58cd, which is not yet qualified. At inspection its parent
17d5477 had passed Ubuntu, macOS, Coverage and Sanitizers; Windows was
still running. Do not advance main past an unqualified predecessor.

Extend only the non-affine correlated TaylorMultifunctionIntegrator
case with a symbolic carried state. The original state observation
remains its materialized enclosure, used for the same leaf-wise
first-order tube proof. Generate the same global mean-velocity map
from the actual carried polynomial rather than the materialized map.
Keep the independent velocity coordinates before time in the temporary
symbolic reach chart. After certification, add the unchanged joint
inherited remainder once to every branch and reuse the existing joint
velocity-axis abstraction. The elapsed time and original chart remain
unchanged; no new persistent velocity axis, no independent copy of the
clock or parameters, no extra composition or numerical proof. The
first-order velocity box intentionally includes the whole native
conditioning rectangle. It is not sharpened by inventing a leaf-wise
velocity model. The selected high-order symbolic and affine inclusion
dispatches remain guarded.

Add a public two-step regression starting from a zero-flow symbolic
equation continuation with a shared generator, then evolving a
two-component correlated-clock inclusion with a stationary neighbour.
Verify analytic fibres for extreme inputs and shared remainder signs,
both difference-direction support bounds, elapsed-time metadata,
retained generator policy, the original chart and inherited STATIC
partition. The test distinguishes retaining the inherited joint
remainder from re-boxing the state. No changes to existing test
scenarios, defaults, dependencies or tolerances. No local build;
qualify through CI before further migration.

## 2026-12-21 — Retain symbolic selected inclusion branches through native surrogate acceptance

Prepare on 7ae742e, after the interval and first-order symbolic
increments. Main is still 33c58cd at initial inspection; its CI is
running. Do not publish this increment before both predecessors qualify.

Pass the actual symbolic state and conditioned persistent prefix to
the existing native surrogate producers. Include the polynomial-to-error
segments in the surrogate proposal rectangle, without replacing the
materialized observation used on the original covering leaves. Extend
the common prepared symbolic branch composition to retain the independent
input suffix after the conditioned prefix, placing time last in the
symbolic result. The ordinary additive proof still sees the entire
native input domain. The native surrogate must support the prepared
symbolic parameter chart; this increment tests classical Taylor SERIES,
not all surrogate configurations. No change to native proof formulas.

Select the already assembled symbolic reach and endpoint from the
shared or distinct surrogate candidates. Attach the independent
intrinsic input approximation error only to the selected branches,
after the native numerical correction and carried remainder have
already been accounted for. Validate the intrinsic radii separately;
do not charge them to the surrogate tolerance or pretend that a
symbolic result supplies a scalar carried-error certificate. Keep
the different fresh suffixes and original chart. Do not expose the
surrogate's fresh ODE evidence as fresh evidence of the physical
inclusion. The inner symbolic assembly materializes its intermediate
maps, which are not used as composition inputs; eliminating that
redundant materialization remains a later optimization.

Add a two-step regression with Zero reach and Zero, Constant or
Affine endpoint, a correlated clock/parameter cancellation, an
inherited joint generator and stationary neighbour. Check analytic
fibres, directional support, suffix dimensions, policy, elapsed time
and inherited STATIC geometry. No changes to existing test scenarios,
dependencies, tolerances, defaults or benchmarks. Non-affine correlated
symbolic inclusion only; affine, coordinated accuracy and further
surrogate configurations remain open. No local build.

## 2026-12-21 — Retire the standalone Taylor multifunction producer

The standalone TaylorMultifunctionIntegrator is removed from the
integration method set at the user's direction. SelectedParametricMultifunctionIntegrator
remains the inclusion producer. This intentionally removes the standalone
box-only integration capability; multifunction adapters, structured field
providers, affine transformations and the shared tube evidence used by
selected inclusion remain supported. No silent substitution for fields
that lack structured data.

Remove the public C++ class, Python binding, native producer and
first-order-only prepared symbolic assembly, and the concrete dispatch
references. Keep shared legacy composition primitives where they still
serve the generic integration interface; their retirement is part of
the existing common-policy consolidation, not a second solver.
Remove tests specific to the retired numerical algorithm, preserve
selected configurations of mixed regressions, and retain adapter
contracts and the heterogeneous-slab directional test via its analytic
fixture. The remaining inclusion solver is not expected to reproduce
the retired method's mean-velocity suffix. No new defaults, tolerance
or dependency changes. This removal is based on qualified 744a959
rather than publishing pending first-order affine drafts. The pending
2c8d677, 83525fc and 88f6f31 work is preserved as Git objects but its
common affine/evidence changes must be ported to the new baseline
without resurrecting the retired producer. The qualification matrix
now contains the six equation families and Selected Multifunction
only; the shared-capability roadmap and orthogonality invariant
remain unchanged. No local build; qualify through CI.


## 2026-12-21 — Restore historical inclusion producers; narrow the qualification scope

Supersedes the preceding retirement entry, not its historical record.
After reviewing the user's Native Multifunction Integration Plan,
revision 5 (decisions D03, D06–D09 and D12–D13, sections 4 and 6.1),
the user approved keeping both historical inclusion producers until
comparative baselines and a qualified native replacement are available.

Revert the code, bindings, documentation of the public interface and all
test changes of 8e13e21 by restoring the exact tree of qualified 744a959,
except for this append-only journal. Preserve the history of main, no
force push. The removal attempt was premature: at inspection Ubuntu,
macOS, Coverage and Sanitizers had failed and Windows was still running.
No local compilation. Compare every restored tree entry with 744a959
before publication; the only permitted difference is this journal.
Restore box-only capability as well as structured inclusion capability.

Current splitting/refactoring campaign:

- The seven permanent validated algorithms are TaylorPicardIntegrator,
  GradedTaylorPicardIntegrator, TaylorSeriesIntegrator,
  TaylorSeriesBounderIntegrator, GradedTaylorSeriesIntegrator,
  PosteriorTaylorIntegrator and ExponentialSeriesIntegrator.
- TaylorMultifunctionIntegrator and SelectedParametricMultifunctionIntegrator
  remain temporarily supported historical producers. Freeze numerical
  development: preserve existing capabilities and regressions, adapt
  only where a common infrastructure change requires compatibility.
  Do not qualify new Cartesian products of options solely for them.
- One shared implementation per orthogonal concern: geometry, splitting,
  recombination, conditioning, interval and symbolic remainder policies,
  affine preparation/completion, coordinated accuracy, retries and
  transactional acceptance. Generation, method-specific certification
  and numerical evidence belong to the producer. Do not retain duplicate
  common policies permanently or merge distinct numerical algorithms.
- Keep coefficient representation independent of remainder policy.
  The future interval-coefficient model is not the existing interval
  remainder policy. Do not force a point-plus-remainder conversion into
  the long-term native continuation contract.
- Resume the existing shared-completion consolidation after restoration
  qualifies. Review unpublished 2c8d677, 83525fc and 88f6f31 and retain
  useful representation-neutral changes only; do not automatically
  publish their historical-producer-specific extensions. Audit all seven
  permanent algorithms, including self-bounding Taylor SERIES, rather
  than inferring its qualification from another SERIES variant.

| Common work item | Status / next action |
| --- | --- |
| Native generation and certification contract | Established in qualified paths; audit all seven permanent methods and complete evidence/retuning contract |
| Geometry, splitting and recombination | Established; preserve regressions |
| Transactional acceptance and retry | Integrate common controller |
| Conditioning and carried charts | Consolidate remaining paths |
| Interval remainder policy | Consolidate composition |
| Symbolic remainder policy | Consolidate joint propagation and error attachment |
| Affine preconditioning/completion | Consolidate common implementation; qualify permanent algorithms |
| Stationary restoration | Consolidate common representation-specific operations |
| Coordinated accuracy | Migrate into common transaction |
| Qualification | Seven permanent methods; historical methods preserve existing support |
| Ordinary activation and legacy cleanup | After qualification; do not retire historical numerical capabilities now |
| Benchmarks | Compare permanent methods; retain historical inclusion baseline separately |

Subsequent native multifunction campaign, not part of this revert:
capture Higgins–Selkov and PI-controller historical baselines directly
in integration/benchmarks; generalize TaylorPicardIntegrator first
with a shared typed recurrence and native interval-coefficient carried
models, with inclusion-valid certification; qualify downstream
continuation and relevant field capabilities; migrate soundness tests
and remove the two historical producers only when replacement coverage
is demonstrated (explicitly decide the fate of box-only fallback).
Then generalize the remaining permanent algorithms within each method,
without duplicating representation selection or common policies.
No new numerical implementation, benchmark, dependency, tolerance or
default changes in this restoration.

## 2026-12-21 — Consolidate affine primitives; qualify the seventh permanent producer

Prepare on restored 6e57c93. At initial inspection Ubuntu, macOS,
Coverage and Sanitizers passed; Windows was running. Retain the
sequential publication gate.

Recover the representation-neutral part of the unpublished affine work,
without enabling any new configurations of the two historical inclusion
producers. Use one carried stationary-row restoration operation for
interval patches, embedding the original row on the branch suffix.
Preserve existing equation endpoint-domain checks, stationary proofs and
stationary masks. Share the physical reach-slab reconstruction and tube
range accumulation among qualified and legacy affine consumers.
Centralize the four copies of the carried interval endpoint
normalization policy (the carried map's sweeper, not the numerical
producer's factory). These are actual shared operations, not a second
solver or a new numerical policy. Preserve the legacy transition
composition for paths that do not already normalize the whole accepted
endpoint; retiring those paths requires further qualification.
No new physical tolerance, native producer, symbolic composition or
retry policy. Historical solver sources, bindings and tests are unchanged.

Audit the seventh permanent method: TaylorSeriesBounderIntegrator has
its own self-bounding NumericalProducer and strict native error budget;
test_self_bounding_series_producer already checks leaf refinement,
adaptive retry and failure atomicity without using an external bounder.
Its producer intentionally rejects extended timed/parameter charts and
direct supplied bounds. The qualified affine equation preparation uses
an adaptive local request, so test the autonomous affine combination
using the existing common fixtures. Register independent interval and
symbolic self-bounding cases, with both TRANSLATE and QR and a restrictive
external Euler bounder to detect accidental delegation. Clone per strategy.
Preserve both Posterior Taylor scenarios, including analytic fibre
checks, stationary equality, correlation support, geometry and rejection
of an insufficient supplied physical bound; verified by exact fixture
comparison. These are new qualifications, not new self-bounding
implementations. Timed/correlated self-bounding remains unqualified;
do not infer it from classical SERIES. No local build or benchmark run.
Continue consolidating interval/symbolic composition and the transaction
controller after qualification; do not extend historical input
parametrization solely to fill the matrix.

## 2026-12-21 — Fix shadowed affine endpoint variable

Parent 66614af fails compilation under GCC 13 with -Werror=shadow:
the new reach-slab reconstruction variable in finish_preconditioned_flow
is shadowed by the endpoint lambda's existing reconstructed variable.
Rename only the endpoint lambda's local variable to physical_endpoint.
Verified the exact source substitution and that the conflicting
declaration is absent. No changes to algorithms, certificates, tests,
tolerances, compiler flags or dependencies. No local build; CI must
qualify the corrected consolidation and the new self-bounding tests.

## 2026-12-22 — Consolidate carried branch composition and symbolic error attachment

Parent 7f0c8cf passed all five workflows. The autonomous affine
interval and symbolic self-bounding SERIES fixtures are now qualified
with TRANSLATE and QR. This does not qualify extended timed charts.

Unify the ordinary and conditioned interval flow traversal in
compose_interval_flow_step, preserving their coordinate checks,
elapsed versus absolute metadata, reach and endpoint treatment, and
existing profiling scope. The conditioned wrapper now delegates to the
same traversal. A single interval_branch_chart chooses ordinary or
controlled chart lifting, and all interval equation and inclusion
branches use the same compose_interval_branch operation. The controller
still selects its existing allocator only when the corresponding
target is present. Distinct inclusion suffixes remain independent.

Use one independent symbolic error attachment operation for the
prepared native correction, selected intrinsic error and historical
high-order intrinsic error, including optional physical linear image
and reporting. Preserve the categories of evidence and the order of
attachment, generator reduction and physical reconstruction. No change
to the mathematical error formulas, or to the native producer proof.
Use one prepared_symbolic_views operation for the three prepared
symbolic result families. This removes duplicate materialization code,
not the intermediate materialization cost itself. The ordinary and
controlled symbolic branch composition already share compose_local_chart;
do not change their allocation ordering in this increment.

No new historical solver configurations, tests, dependencies,
tolerances, defaults or benchmarks. Existing regressions are the
qualification gate for this behavior-preserving refactoring. No local
build. The remaining substantive consolidation is the prepared
composition/evidence contract for the controller, including native
retuning, physical error accounting and rejection in the common Accept
transaction; the legacy transaction paths still exist. Do not mark the
orthogonal policies fully consolidated until those paths are retired.

## 2026-12-22 — Connect coordinated local accuracy to the common numerical transaction

Parent eb128c1 passed all five workflows. Begin controller migration at
the representation-independent local numerical evidence boundary.
The legacy patch extraction and the prepared covering now use the same
scalar allowance check. Reduce complete final-leaf local error envelopes
with covering_parameter_errors; do not inspect the assembled carried
map's total remainder as if it were fresh numerical error. Reuse
CoordinatedNativeTrials for initial retuning and its private clone;
only that clone supplies the numerical producer. Prepared maps, affine
frames and common completion retain the original configuration.
The controller's dispatched cap is applied once to the prepared request
and its result metadata. All prepared equation policies use the same
_accept_numerical_producer entry with optional controller context.
Directional evidence and accepted controller history are published once
by the existing controller. No additional numerical integration or
separate acceptance loop.

This increment deliberately qualifies local-only accuracy with zero
coordinated retries and without affine prediction transfer or physical
composition targets. Native proposal and temporal retries remain in the
existing Accept driver and are not counted as coordinated retry records.
A subsequent increment must unify those decisions and preserve the
typed rejection and diagnostics, then integrate controlled composition
from covering-scoped evidence (not a fictitious global flow certificate).
Keep the qualification gate for unsupported controller combinations.
No default activation or removal of legacy controller paths yet.

Register a two-step classical SERIES test with the four interval/symbolic
and ordinary/affine combinations, a duration cap, STATIC geometry and
inherited error larger than the fresh local target. Inspect the final
covering-derived local evidence and check the analytic fibres, carried
error, chart and immutable solver settings. Historical inclusion
algorithms and their qualification scope are unchanged. No local build,
dependency, tolerance default or benchmark changes.

## 2026-12-22 — Common restart boundary for exhausted completion trials

Prepare on 346a7d9. At initial inspection macOS passed, and the other
four workflows were running. Preserve the sequential publication gate.

Extend the existing native covering driver, not the controller's outer
loop. A bounded optional NativeParameterRestartPolicy may request a new
duration and native numerical settings only after an entire certified
covering failed completion and the current proposal sequence is exhausted.
It runs after destruction of the rejected candidates, so a private
producer can be replaced safely. Same-duration retuning restarts at
proposal slot zero and is permitted even for a prescribed step.
Shorter restarts use the common temporal counter, minimum and retry
limit; prescribed durations cannot be shortened. Geometry and proof
data always restart from the last accepted input, including STATIC
policy. The ordinary no-policy path is unchanged, and the existing
completion boolean still means rejection, not an inconclusive leaf.

This is the generic restart boundary needed to migrate
CoordinatedNativeTrials without a second acceptance loop. It is not
yet wired to coordinated accuracy rejection: the current production
qualification guard remains local-only/no coordinated retries.
In particular, an inconclusive numerical proof, exhausted native
accuracy allowance and typed composition failure are not equivalent;
do not infer a retuning benefit from the absence of a certificate.
The controller must request a restart only from its existing typed
retry decision and preserve terminal failure diagnostics. Native
producer construction and reconfiguration will remain private.

Add test_common_completion_restart using the existing certified
analytic posterior correction (not a new numerical algorithm).
Exercise same-duration restart, reconfiguration of proposal count and
strict allowance, a subsequent shorter restart, fresh root
observations, independent endpoint soundness, prescribed-duration
retuning, refusal to shorten a prescribed step and restart exhaustion.
Existing tests are unchanged. No historical solver, public API,
dependency, tolerance default or benchmark change. No local build;
new restart mechanism requires CI qualification before wiring it to
the controller and controlled composition.

## 2026-12-22 — Preserve certified children when recombination spends the completion allowance

Prepared after 9698f1e, which is not yet published at initial
inspection (346a7d9 is green on four workflows, Windows running).
The user's discussion of splitting and the budget controller exposed
a coupled acceptance issue: a parent may pass the native numerical
limit while increasing a uniform fresh radius enough to fail later
physical composition. Do not spend a retuning or temporal retry
solely because an optional recombination was too expensive in error.

Keep the same three geometry policies and one numerical transaction.
A complete covering with fewer leaves than its inherited input under
REACTIVE_ONE_LEVEL_RECOMBINATION can only arise by successful parent
certification after ALL inherited leaves certified. If explicit
completion rejects that covering, move its certificates back into
the transaction-local proof cache, recover the inherited geometry
using the current cached leaf proofs and the same refinement-only
certification primitive, and try completion ONCE on those leaves.
The native candidate and duration are unchanged; no new generation,
leaf numerical proof, split, or second acceptance loop. Only the
assembly/completion is repeated. No proof survives a different
candidate or duration. Move evidence rather than requiring it to be
copyable. Retain the certified-candidate marker even if the input
geometry was replayed on a new chart. Refined coverings, STATIC and
refinement-only cannot enter this fallback. No exception is
interpreted as a budget rejection.

This is a conservative all-or-nothing coarsening fallback, not an
optimization of individual sibling merges or refinement of already
certified leaves for a tighter downstream target. Both rejected
coverings lead to the normal alternative/restart/duration decision.
In the future controller migration, clear attempt-local composition
records and profile samples before each completion, preserve typed
terminal failure and publish history only after full acceptance.
Do not charge the budget per leaf or sum alternative parameter errors.
Each branch/component takes the maximum over its final covering;
physical affine transport and carried composition remain separate.

Extend test_common_posterior_assembly without changing existing
assertions: use actual domain-sensitive posterior correction proofs
and an illustrative reserved downstream scalar allowance for which
the parent fails and the children pass. Check one generation,
three proofs (two leaves and parent), two assemblies, no restart,
no temporal retry, prescribed duration, exact inherited geometry,
analytic endpoint inclusion, double rejection and exception
propagation. This isolates the generic transaction and does not
claim a qualified physical Horner budget. The controller's typed
rejection connection and actual composition certificates remain
to be implemented. No local build, dependency or default changes.

## 2026-12-22 — Connect coordinated retries to the common completion boundary

The preceding recombination rollback commit c1de7a8 passed Coverage,
Ubuntu, macOS, Windows and Sanitizers. Connect CoordinatedNativeTrials
once, in IntegratorBase::_accept_numerical_producer. Only an explicit
CompositionAccuracyExceeded at completion becomes a tentative rejection;
unexpected exceptions remain errors. The common driver still owns the
proposal slots, covering rollback, and native temporal counter. The
controller decides retuning or shortening only after those slots and
any rollback have been exhausted. It receives the actual failed duration,
the effective minimum and the remaining native temporal allowance. A
prescribed duration may retune; a shorter restart spends the native
counter as well as the coordinated counter. Preserve typed terminal
failure when the controller cannot retry. A restart recreates the private
producer and clone, preserving the native temporal contract and refreshing
its numerical limits. No proof crosses a restart. No outer loop is added.

Reset current covering evidence and symbolic composition samples before
each assembly, including rollback; retain accepted history and rejected
attempt diagnostics separately. The public controller still publishes
history only after full dispatch and assembly. Keep the local-only
qualification gate, now allowing its retry settings. Actual controlled
composition targets and affine prediction remain gated until their
certificate migration. Uncontrolled splitting is unchanged.

Add a focused prepared-acceptance adapter regression with conservative
identity-flow certificates and explicit typed downstream rejection. It
isolates same-duration retuning at depth zero, temporal retry, prescribed
and exhausted terminal failure, and rollback before any retry. Verify
that current evidence is rebuilt and the original solver and inherited
geometry remain unchanged. This is not qualification of physical Horner
budgets or of a new integrator. Existing test assertions are retained.
No local build, dependency or default change.

## 2026-12-22 — Allocate a covering-scoped correction before Horner composition

The coordinated restart adapter 4b963a2 is green on Ubuntu, macOS,
Windows, Sanitizers and Coverage. Begin the composition-budget migration
at the common allocator, not in any of the numerical methods.

The existing rectangular composition path reserves the error of its
outer Taylor patch. A leaf-certified additive producer instead exposes a
globally defined numerical point (with its validated arithmetic error)
and an independent correction valid only on the accepted carried fibres.
Reserve the upward-rounded sum of the point error and the maximum
correction of those fibres, per output and branch. Use the existing
downward-rounded residual allowance and Function's existing Horner
budget mechanism. Compose only the global point, then attach the scoped
correction using the caller's validated representation operation. Do not
inflate the rectangular point with a fibre-only correction, pass such a
patch off as a globally valid local flow, or include inherited inner
uncertainty in the fresh budget. The ordinary and scoped forms use one
allocation/certification implementation. Affine allocation also reads
point radii via the same extraction primitive; its physical certificate
is unchanged. An accepted ordinary certificate is published only after
the representation attachment succeeds. Its fresh scalar error is the
upward-rounded sum of reserved radii and certified Horner charge; the
existing distinction from enclosure assembly inflation is retained.

Add tests using actual interval and symbolic Horner composition of
identity maps, nonzero point arithmetic and scoped correction, and larger
inherited uncertainty. Check zero residual allowance, inclusion,
unchanged rectangular point and carried state, typed local and mandatory
Horner rejection, malformed correction and propagation of attachment
failure without accepted evidence. Existing test assertions remain.

This is the allocator boundary, not the completed prepared-producer
migration. The public prepared composition-target gate stays closed.
Next expose the exact native branch points, time slabs and carried
arguments to a common post-covering composition operation. In particular
the classical additive adapter currently composes a symmetric reach
point with forward-time arguments while its local evidence retains a
forward-restricted point: do not infer identical arithmetic provenance
from their matching mathematical flow. Share the prepared symbolic and
interval attachment mechanisms, retain independently certified reach
and endpoint budgets, and avoid recomposing an already materialized
carried patch as if it were the native point. The affine path must also
certify mapped fresh correction and physical output arithmetic, not
just append a native radius to an existing physical certificate.
Do not enable prediction or remove legacy paths before these operations
are qualified. No local build, dependency or default changes.

## 2026-12-22 — Retain exact composition operands and connect mapped interval completion

The scoped allocator commit 8a2b4b1 passed all five CI workflows. Retain the actual interval point and argument maps in a common immutable NativeParameterAdditiveComposition, separately from local budget points. The ordinary additive, posterior and exponential producers expose these operands without owning any accuracy policy. The classical symmetric point and its forward-restricted local certificate remain distinct. Compressed outputs do not advertise uncompressed operands as their provenance.

For ordinary mapped interval equations, the common completion adapter now uses the scoped allocator on the retained operands, with independent reach and endpoint targets. The correction is attached after Horner composition, and uncontrolled branches retain their original maps. The common materialization routine rebuilds bounds and metadata; the native transaction retains geometry and owns rejection, rollback and retry. A replaced map does not retain stale method-specific representation. The initial gate requires a local accuracy configuration, no external conditioning or affine/symbolic reconstruction, and no prediction/recovery. Unsupported evidence is rejected rather than inferred from the carried result.

The regression exercises real TaylorSeries mapped continuation with inherited uncertainty, independent reach/endpoint targets and all three nonempty target combinations. Existing assertions remain unchanged. This is a staged migration, not full cross-producer qualification. Controlled symbolic composition, structural normalization of retained interval operands, first-step unmapped targets, external conditioning, compression, affine physical certificates, prediction and recovery remain to be qualified. No dependency or numerical-default change; no local build.

## 2026-12-22 — Correct the carried Horner policy in the interval regression

The new mapped interval regression in a323391 used TrivialSweeper for both the carried map and the native solver. Function's pinned compose_polynomial_with_budget requires the INNER (carried) properties to support graded threshold trials, with a hard degree cap and an absolute threshold. The reported invalid_argument therefore identifies a test configuration outside the existing contract, not evidence of a wrong numerical enclosure. Keep the native solver's trivial sweeper and configure only the positive test's carried map with GradedPolicySweeper (degree 4, threshold 2^-20). Preserve all three target combinations, analytical inclusion checks, inherited uncertainty and unchanged solver settings. Check the returned carried policy as well. Retain the original trivial carried map in an explicit negative case, checking the precise invalid_argument and absence of accepted or retried evidence even with retry allowances. Do not silently substitute a sweeper, weaken the Horner contract, change defaults or modify production code. General support for other carried sweep policies is a separate capability decision. CI qualification of this correction remains outstanding; no local build.

## 2026-12-22 — Connect scoped composition budgets to prepared symbolic completion

The carried-policy correction 43ae122 passed Ubuntu, macOS, Windows, Sanitizers and Coverage. Extend the prepared non-affine equation path to symbolic remainder using the same scoped allocator and completion transaction. Extract selection of the target, attempt record, threshold suggestions and scoped budget call into CoordinatedAccuracyCandidate::compose_scoped_branch, used by both interval and symbolic completion. The symbolic path takes the original retained state from PreparedNumericalStep and the exact native points, native time index and covering correction from NativeParameterFreshEvidence. It reuses compose_local_chart and attach_independent_symbolic_error; never composes a materialized interval observation as the carried state. Recompose only targeted branches and retain the other symbolic branches unchanged. Rebuild public views and validate their metadata via the shared materialization boundary; typed accuracy rejection still goes through the existing rollback/restart driver. No producer-specific policy or extra retry loop.

Add a real TaylorSeries regression for shared two-dimensional inherited uncertainty, independent reach/endpoint target combinations and two successive steps. Check fresh scalar certificates, actual analytic endpoint and reach inclusion, original chart, carried graded policy, generator budget and cancellation of the shared direction in the symbolic remainder. The native solver still has a separate trivial sweeper. Existing interval and other regressions remain intact. No local build or dependency changes. Qualification remains limited to ordinary non-affine equations with local accuracy, without external conditioning or prediction/recovery; interval unmapped targets, unsupported carried sweep policies and compression remain outside the current gate/evidence contract. Physical affine composition, structural normalization of retained interval operands, real Horner rollback/retry regression and cross-producer qualification remain outstanding. No new multifunction implementation in this increment.

## 2026-12-22 — Scoped physical affine budget primitive

The symbolic completion commit f16a9c9 passed all five workflows. Extend the existing affine allocator to reserve the covering correction mapped through Geometry's validated linear_image, separately from the point arithmetic. Reuse Function's physical composition certificate for the unmodified point, including its actual output arithmetic; augment the fresh physical charges with the same mapped correction, check the physical targets, then attach it on the carried result. Interval attachment uses its bounding radii, symbolic attachment retains the mapped joint remainder. Both rectangular and scoped variants share allocation and certification. The regression checks exact dyadic signed mixing, zero residual allowances, inherited uncertainty, directional cancellation, physical local rejection and translation roundoff rejection. The prepared affine dispatch gate remains unchanged: integrating stationary restoration, physical bounds and frame continuation with the new primitive is subsequent work. No dependency or default changes; no local build.

## 2026-12-22 — Connect scoped physical budgets to prepared affine interval completion

The physical affine allocator 0340aeb passed all five CI workflows. Extend the existing mapped interval completion operation to physical affine output, using the retained original native points and carried arguments. The controller's compose_scoped_affine_branch owns target selection, physical records and suggestions; the common physical allocator remains the only affine budget implementation. The existing affine completion callback runs inside Accept and invokes the allocator after the preliminary certified physical tube has established stationarity and the independent local physical error limit has been checked. For a proved stationary row with an original physical map, zero the corresponding output row and offset in the fresh composition and restore the original carried component before rebuilding public bounds. Its certificate thus describes zero new error in that row, not zero inherited uncertainty. Untargeted branches keep their existing reconstructed and restored maps. The final physical bound check and frame normalization use the completed physical maps. A typed budget failure is handled by the same rollback/restart driver; no new loop, default or numerical producer policy.

Add a real TaylorSeries mapped interval regression for TRANSLATE and QR, all three nonempty target combinations, two consecutive steps, a stationary row with zero fresh budget and a moving row with inherited uncertainty. Check physical records, analytic reach/endpoint inclusion, exact stationary values, frame continuation and physical-bound rejection. Existing regression assertions are unchanged. Stage this interval increment separately: symbolic affine stationary restoration exposes shared generators as temporary coordinates and must certify the actual restored composition before abstraction, not reuse an unrelated certificate. Its controlled dispatch gate remains closed, as do external conditioning, interval unmapped targets, prediction/recovery and unsupported compression. No local build or dependency changes; broader producer combinations and genuine Horner rollback/retry remain outstanding.

## 2026-12-22 — Connect scoped physical budgets to prepared affine symbolic completion

The prepared affine interval commit 7302ef8 passed all five CI workflows. Share the physical output-row mask between interval and symbolic completion through PreparedAffineOutput. Extend the existing symbolic branch composition with the common scoped physical allocator and controller records; no separate numerical solve, budget policy or retry loop. Without stationary rows, compose targeted branches on the original symbolic frame and keep the existing reconstruction for untargeted branches. With proved stationary rows, perform the targeted physical composition on the existing exposed shared-generator chart, masking only rows restored from the original symbolic state. Keep unlimited intermediate generator policy, restore the original stationary rows, abstract temporary axes jointly, then apply the original physical generator budget. Untargeted stationary branches retain the existing restoration operation. The certificate accounts for fresh numerical composition before representation assembly and abstraction, not for inherited uncertainty or subsequent enclosure inflation. Preserve the independent physical local-error limit, final physical bound check and frame continuation. The existing native completion boundary owns typed rejection, rollback and retry.

Add test_prepared_affine_symbolic_composition_budget with TaylorSeries, a non-axis-aligned initial polynomial and one shared inherited generator, both moving and stationary variants, TRANSLATE and QR, all three nonempty target combinations, and two consecutive fixed-duration steps. Check physical records, zero fresh stationary budget, inclusion at reach and endpoint, shared directional remainder, carried chart and generator policy, frame continuation and unchanged solver tolerance. Keep existing regressions intact. This is a staged ordinary-equation dispatch migration: external conditioning, interval unmapped targets, unsupported compression, prediction/recovery, actual Horner rejection followed by rollback/retry and broader cross-producer qualification remain outstanding. No local build, dependency or default changes; no new native multifunction implementation.

## 2026-12-22 — Exercise mandatory Horner rejection, covering rollback and coordinated restart

Add a regression of the common completion transaction using the exact flow of x'=y^2, y'=0 on [-1/8,1/8]^2 and a carried hard degree cap of one. The independent endpoint's quadratic term has radius h/64: at h=1/4 it exceeds the budget 3/1024, whereas at h=1/8 it fits. The threshold cannot remove this mandatory degree tail. An instrumented exact-flow producer first establishes a two-leaf inherited partition using a sound but conservative identity root proof. The actual Horner experiment uses zero local correction and real composition, not an injected exception. Observe the coarsened covering, restored children and successful shortened-duration covering in that order. Verify exactly one rejected-step record of native Horner failure, no ineffective local retuning, actual failed Horner trial evidence, a complete accepted endpoint certificate, analytic inclusion, and immutable inherited geometry. Exercise the same quadratic equation and carried continuation through the real TaylorSeries producer as well. This is a regression-only change; no changes to production code, policies, dependencies or numerical defaults, and no existing assertions are removed. Qualification of the new regression requires actual CI; no local build.

## 2026-12-22 — Prepared controlled composition with external conditioning

Extend the existing prepared equation completion to correlated external clock and constant parameter maps, for interval and symbolic remainder with or without affine preconditioning. Preserve the adaptive/no-supplied-bound contract. The interval path consumes the original operands already retained by the producer. Symbolic completion passes the numerical parameter domain and the original conditioning map to the existing branch-composition operation, separately from the published independent parameter domain. Affine completion uses its existing physical reconstruction, stationarity and bound checks, with the same scoped allocator and common retry driver. No extra independent clock/parameter axes are published and no new solver loop is introduced. Prediction/recovery and interval first steps without a map remain outside this qualification increment.

Add test_prepared_correlated_composition_budget: TaylorSeries, x'=t+a, correlated x0=p-q, clock=1+p and a=p+q, all four ordinary/affine and interval/symbolic combinations (TRANSLATE for affine), two consecutive adaptive steps. Check analytic inclusions, reach and endpoint budget certificates, elapsed-time metadata, original chart/partition, clock advancement and immutable original clock. This is a staged equation regression, not a multifunction or all-producer qualification. No local build, dependency or default changes.

## 2026-12-22 — Prepare an implicit carried projection for controlled first steps

A box-only controlled request has no carried Horner policy; the native producer's trivial observation is not a suitable substitute. At the common dispatch boundary, before numerical retuning, prepare an exact state projection on the product of the original state and fixed-parameter domains using the original configured function factory. Require native Taylor graded-threshold properties and zero projection error. Do not invent a degree cap or threshold, replace explicit maps, change the public configuration or change uncontrolled/local-only dispatch. Retain the immutable prepared request throughout the existing ordinary, symbolic or affine transaction. Incompatible implicit factories fail explicitly before numerical retries; a caller can instead supply a compatible explicit map. No producer-specific changes or new retry loop.

Add test_prepared_implicit_composition_chart for interval remainder with TaylorSeries, ordinary and TRANSLATE, autonomous and explicit-time fixed-parameter equations, prescribed and adaptive first steps, and a second adaptive continuation. Check all branch certificates and analytical inclusions, duration, clock/parameter metadata, chart/partition, original graded degree and threshold despite native retuning, immutable original request and solver tolerance. Negative test keeps a trivial baseline factory and checks the explicit contract error without retry. This increment does not qualify implicit symbolic combinations separately; structural normalization, compression, prediction/recovery and broad producer qualification remain outstanding. No local build or dependency changes.

## 2026-12-22 — Fix GCC 13 shadow warning in implicit chart regression

The ed5d1e9 macOS, Windows and Sanitizers workflows passed. Ubuntu GCC 13 Debug (arm and x86) and Linux Coverage failed at build time. The supplied Coverage compiler diagnostic identifies the exact lambda parameter `time` shadowing the outer effective time coordinate, with -Werror=shadow. Rename only that lambda parameter and its use to `instant`; keep the analytical reference, all assertions, all configurations and production code unchanged. No warning suppression or CI changes. The compiler diagnostic is explained by this correction; complete qualification of the new commit remains pending. The prepared structural normalization commit 4c2d5eb remains unpublished and must be reapplied to the corrected qualified main rather than force-pushed.

## 2026-12-22 — Retain structurally normalized interval composition operands

Reuse the existing structural_flow_coordinate and carried_flow_arguments normalization for the common native additive branch, not a second normalization policy in each producer or in budgeted completion. Start the optional normalized chart from the full native point domain; construct the carried arguments on the actual forward slab. Matching independent axes whose physical DP projection has rounding error or overshoots its interval may be represented by an exact unit coordinate, with the point's stored normalized models and scalar errors unchanged. A proper subslab of the native time interval must not reinterpret its coefficients, nor may an explicitly conditioned parameter map be replaced by an independent coordinate. The proof and correction still refer to the original physical fibres. Preserve the native local proof point and the public carried chart, and retain the same paired composition operands for preliminary assembly and controlled completion. This also applies to ordinary additive composition when structural normalization is needed; no change to numerical recurrence, solver policy, or safe dyadic axes is intended.

Add test_native_additive_structural_coordinates using the previously documented rounded clock and parameter endpoints. Exercise real ordinary composition and scoped Horner certification with a nonzero correction, matching full axes, independent endpoint, proper forward subslab of a wider time chart, and explicitly conditioned parameter map. Verify chart retention, unchanged point arithmetic error and analytical inclusions. The existing legacy structural and additive tests remain unchanged. No local build or dependency changes. Compression is not addressed by this increment; its fresh-evidence contract and certificate provenance must be established separately.

## 2026-12-22 — Common scoped output compression primitive

Extract the existing validated scalar threshold sweep into output_compression.hpp, replacing the exponential-specific helper rather than duplicating it. Add a separate covering correction allowance: sweep only the global point, check the outward sum of the swept point error and the covering correction against the local limit, and keep the correction separate. Common compress_native_additive_points applies this primitive to independent reach and endpoint copies after covering certification. No change to numerical generation, splitting, retries or existing exponential output assembly in this increment. A failed optional compression is a no-op, not an accuracy rejection. Add a dyadic regression checking omitted coefficient mass, exact budget equality, fallback, unchanged original points, and real scoped Horner composition with inherited uncertainty. Subsequent work must integrate optional compressed points with exact operand provenance, final physical bounds and controlled-budget fallback; symbolic compression remains unqualified. No local build or dependency changes.

## 2026-12-22 — Expose exponential local tolerance through the common retuning contract

Expose the configured exponential tolerance via LocalAccuracySettings and apply an immutable trial tolerance through the existing IntegratorBase clone/retuning operation. Report fixed spatial-degree sweeping rather than claiming an adjustable arithmetic threshold or budget; reject explicit sweeping retuning and do not alter the factory, degrees, residual construction, compression policy or other solver parameters. The numerical producer reads the retuned tolerance for its actual candidate and certificate limits. Add test_local_accuracy_retuning checking the clone, producer limit, original tolerance, degree and rejection of unsupported sweeping parameters. This is a prerequisite for controlled compression, not the completion/fallback integration itself. Parent 28418c0 passed all five CI workflows. No local build or dependency changes.

## 2026-12-22 — Fix coordinated regression for exponential local retuning

The user supplied the Debug failure summary: test_symbolic_flow_step has 40 passed and two errors, coordinated_timed_solver and coordinated_affine_timed_solvers, both bad optional access on the unconditional absolute_sweep_threshold().value() comparison. Exponential SERIES exposes a fixed-degree sweeper without an absolute threshold. Separate elapsed time-chart semantics from local retuning capability; retain the unsupported-controller negative test for Posterior and exercise Exponential SERIES with the local controller in the same timed/parametric/affine and continuation scenarios. Compare optional sweep-property presence and values only where both exist, and preserve the degree cap. No changes to numerical code, analytic references, budgets, CI or dependencies. The source defect matches the supplied error. No local build; qualification pending.

## 2026-12-22 — Common interval output compression completion

The exponential producer now offers its existing optional tolerance/1024 compression as data attached to the original fresh evidence instead of assembling a separate compressed flow with lost provenance. Common completion constructs a swept copy of the exact native points, retains the separate covering correction, and rebinds the normalized coefficients to the retained operand domains without changing carried arguments. Local and carried finite/bound checks are conservative checks, not rectangular certificates. The same ordinary or affine completion is invoked with these operands and updated local error evidence. If it refuses the optional representation, discard the tentative maps and completion records, restore the original proof and run original completion inside the SAME certified covering. No new solver candidate, leaf certification, geometry or numerical retry. The controller's attempt report counts optional representation trials and fallbacks separately from numerical retries. Existing symbolic compression rejection remains; legacy direct rectangular output compression still uses the shared scalar primitive. Add test_prepared_compression_fallback with an exact dyadic flow x'=y^2,y'=0 and a zero endpoint composition allowance: a genuine coefficient sweep incurs positive local error and is rejected, the unswept exact output succeeds with one generation, proof and assembly and no retry. Parent c1e5426 passed all five CI workflows. No local build; qualification pending.
The complementary positive case keeps the compressed representation under a sufficient endpoint budget, checks the increased local evidence against the accepted composition allocation, and verifies the same one-generation/one-proof/one-assembly contract and analytic inclusions. Remove the obsolete producer-local composition adapter and unused candidate flag; keep the existing opt-in compression profiling stage for shared compression arithmetic.

## 2026-12-22 — Reuse accepted prediction history in common composition completion

Allow the existing ordinary threshold and local proposal policies through the prepared-composition capability gate. The existing common controller publishes history only from the accepted completion and passes its suggestions to the same scoped allocator; no new predictor or producer-specific path. Keep explicit affine prediction transfer and local recovery gated for separate qualification. The existing symbolic prepared-composition regression now exercises both nonpredictive and predictive continuation with the same analytic inclusions and branch budgets. Extend the exact interval compression fixture: reject the optional compressed point, then force a genuine ordinary Horner threshold fallback on the accepted unswept point; require its positive predicted threshold to be used on the next independently certified request, with no numerical retries and unchanged fork history. No numerical recurrence, dependency, default or retry changes. Parent 9b09e95 passed Ubuntu and macOS at inspection; Windows, Sanitizers and Coverage remained pending. No local build; the new increment must be qualified separately.

## 2026-12-22 — Recover local tolerance from accepted common composition certificates

Remove the local recovery gate from prepared composition. Reuse the existing controller's accepted-history margin check and bounded 25% relaxation; the same scoped allocator and common native restart retain authority over certification. Explicit affine history transfer remains gated. Extend the symbolic prepared continuation matrix to enable recovery, preserving nonpredictive and predictive cases. Add test_prepared_composition_recovery with an exact dyadic flow x'=y^2,y'=0, degree-one carried policy and tolerance-dependent conservative native correction. The actual mandatory Horner tail plus the initial local radius exceeds the endpoint budget, then a same-duration retune succeeds. Require the rejected attempt to suppress immediate relaxation, a clean accepted step to enable 25% growth, a tighter physical margin to stop further growth, and fork/reset history isolation. Count actual cloned tolerances, generations, proofs and assemblies; verify analytic inclusions and unchanged solver settings. This fixture isolates orchestration, not a new numerical algorithm. No new recovery policy, dependencies, defaults or solver loop. Parent bc8be41 macOS passed, four workflows were pending at inspection; no local build or execution of the new regression.

## 2026-12-22 — Transfer accepted affine composition predictions through the prepared transaction

Move the existing actual-input-frame capture before the common/legacy affine dispatch split. Admit both existing affine prediction modes in prepared composition with a local controller. The controller still owns exact frame compatibility, context checks, history publication and scalar-only transfer; no duplicate predictor, tolerance policy or retry loop. Correlated clocks still suppress native history transfer, and affine local-only prediction remains gated pending its own qualification. Add test_prepared_affine_prediction for TaylorSeries in interval and symbolic remainder configurations: TRANSLATE with a constant field exercises exact frame-compatible transfer; QR with x'=-x, y'=x exercises a genuine orientation change and scalar-only transfer. Check actual frame keys, accepted native and physical certificates, analytic reach/endpoint inclusions, immutable solver settings, same-clock fresh-request reset and explicit history reset. Existing regressions are retained. Both parent recovery 36b5f70 and preceding prediction bc8be41 passed all five exact-SHA CI workflows. No local build, dependency or default changes; qualification of this increment remains pending.

## 2026-12-22 — Qualify affine history transfer without composition targets

Remove the remaining explicit affine prediction gate from the common local-only capability. The previously shared input-frame capture and accepted-history controller already implement the needed transfer; no new numerical path, policy or certificate type. Reuse the affine prediction regression with and without composition targets, retaining the existing four composition cases and adding four local-only cases (interval/symbolic crossed with TRANSLATE compatible and QR scalar-only). Check local radii, absence of unrequested composition records and Horner predictions, native/physical chart continuity, actual frame compatibility, scalar-only isolation, fresh-request and explicit resets, and analytic reach/endpoint enclosures. Parent c898612 passed Ubuntu and macOS; Windows, Sanitizers and Coverage were pending at inspection. No local build, dependency or default changes. New tests require CI qualification before wider propagation.

## 2026-12-22 — Complete the common immutable local tolerance capability across equation producers

PosteriorTaylorIntegrator was the last of the seven permanent equation integrators without the common local tolerance retuning capability. Expose its configured tolerance and allow the existing validated clone operation to change it; report the actual nonadjustable point sweeper and leave the residual evaluation degree, spatial/temporal orders, factory and numerical certificates unchanged. Reject explicit sweep retuning. Extend the existing timed/parametric/affine controller regression to exercise Posterior with local control rather than expecting rejection. Add a single seven-producer contract regression checking the configured tolerance, actual producer limit, original solver immutability, unchanged duration/retry/strictness and sweep capabilities. Keep negative sweep tests for fixed arithmetic. This is a prerequisite for the cross-producer prepared composition matrix, not its completion. Parent ac47c34 passed all five exact-SHA workflows. No local build, dependency or default changes; qualification pending.

## 2026-12-22 — Ordinary controlled composition matrix across all seven producers

Parameterize the existing interval and symbolic prepared-composition fixtures by an immutable solver prototype, preserving all original assertions and the separate unsupported carried-policy rejection. Add one finite matrix of seven permanent equation methods crossed with two remainder representations and three independent target selections (reach-only, endpoint-only, both): 42 configurations. Each uses the existing common covering/completion path, verifies the original chart, independent branch certificates, analytic inclusions, inherited uncertainty and unchanged solver tolerance. The symbolic fixture additionally checks two-step continuation and preservation of the shared generator; the existing prediction/recovery cases remain. No numerical or orchestration code changes. This increment qualifies ordinary autonomous composition only, not the affine/conditioned matrix, symbolic compression or legacy retirement. Parent 6a69da4 passed macOS; four workflows pending at inspection. No local build or execution of the new matrix.

## 2026-12-22 — Affine controlled composition matrix across all seven producers

Both 6a69da4 (common tolerance contract) and 12e9919 (42 ordinary controlled composition configurations) passed all five exact-SHA CI workflows. Reuse the same seven solver prototypes and the existing physical interval and symbolic composition fixtures. The affine matrix contains 7 * 2 orientations * 3 target selections * (1 interval fixture + 2 symbolic fixtures with moving/stationary rows) = 126 configurations, including exact stationary-row restoration, physical reach/endpoint certificates, shared symbolic generator preservation, prescribed continuation and rejection of an impossible physical bound. Preserve all original assertions and the separate classical regression cases. No production code, numerical policy, dependency or default changes. The correlated-clock matrix is a separate increment: the self-bounding native producer currently explicitly rejects extended timed/parameter charts; do not silently substitute another method or claim that capability. No local build or execution of the new matrix; CI qualification pending.

## 2026-12-22 — Correlated-clock controlled composition matrix

Reuse the common seven solver prototypes and the existing exact correlated clock/parameter analytic fixture. Exercise 24 positive configurations (six currently extended-chart-capable producers, interval/symbolic remainder, ordinary/TRANSLATE frame) with both composition targets, two steps, elapsed result time, retained original chart, independent physical/native certificates, native local budgets and immutable solver settings. The seventh producer participates in four explicit contract-rejection cases using exactly the same requests. TaylorSeriesBounderIntegrator's existing native self-inclusion proof currently accepts autonomous charts only: assert its specific extended-chart rejection and absence of retry or published predictions. This is test-only capability knowledge; no runtime substitution or special-case orchestration. The legacy timed behavior must not be silently lost at retirement; investigate native self-inclusion on the extended chart before declaring full migration parity. Preserve all prior assertions. Parent c210d9a passed macOS at inspection, four workflows pending. No production code, numerical policy, dependency or default changes; no local build or execution of the new matrix.

## 2026-12-23 — Native self-bounding SERIES on extended charts

Both c210d9a (126 affine configurations) and f5cacdb (24 positive correlated configurations and four explicit rejections) passed all five exact-SHA workflows. Extend TaylorSeriesBounderIntegrator's existing native proof to the ordinary timed/parameter chart contract, using the same classical centre and range recurrences and shared additive adapter. Keep the entire native parameter box, its midpoint interpolation segments and the full forward time interval in the conditional range and self-inclusion proof. Narrow only the final coefficient-error observation using the correlated parameters supplied by the common adapter. A prescribed physical tube must also contain the certified interpolation enclosure; the supplied tube alone is not existence evidence. Preserve the strict local tolerance relation, existing global candidate and leaf proof, and all autonomous regressions. Add direct prescribed parameter-dependent and timed analytic cases with rejection of an insufficient bound; replace the four former unsupported-chart expectations with the identical positive conditioned composition fixture for all seven producers (28 positive cases). No method-specific dispatch, external bounder substitution, public API, defaults or dependencies changed. This is a conservative extension; tight supplied bounds may still cause legitimate native proof failure. Legacy parity and broader symbolic variants remain open. No local build or execution of the new regression.

## 2026-12-23 — Symbolic optional output compression through common completion

Extend the existing common compression transaction to symbolic carried states. The producer offers the same optional threshold and numerical allowance for both remainder representations; common completion sweeps the same native points with the same scoped correction, and rebuilds symbolic branches through the existing symbolic assembler on the original symbolic state and conditioning map. The original covering, numerical recurrence and leaf proofs are untouched. Compression errors remain native arithmetic errors; inherited generator uncertainty is not compressed as if it were fresh numerical error. The same completion, physical/local budgets and fallback transaction decide acceptance. No extra retry or producer-specific symbolic compression path. Exercise the exact accepted/refused sweep fixture in both remainder policies and reuse the two-step production exponential symbolic regression with compression enabled, including directional shared-generator cancellation. Parent 3f78585 passed macOS, Coverage and Sanitizers at inspection; Windows and Ubuntu running. No local build, dependency or default changes. New tests are pending qualification; the exact sweep fixture exercises ordinary symbolic completion, not a separate affine/conditioned compression matrix.

## 2026-12-23 — Close the remaining implicit symbolic and compression-option regression gaps

Both 3f78585 (extended self-bounding chart) and 8dd464c (common symbolic compression) passed all five exact-SHA workflows. The three cross-method composition matrices now have 196 positive configurations on a fully qualified HEAD (42 ordinary, 126 affine, 28 conditioned). Reuse the existing box-only controlled implicit projection regression for symbolic remainder, preserving the original interval regression and testing all eight combinations of ordinary/explicit-time, ordinary/TRANSLATE frame and prescribed/adaptive duration. Verify native symbolic continuation, original chart, carried factory policy, physical/native certificates, analytic reach/endpoint inclusions and two-step continuity; retain the unsupported-factory rejection for both remainder policies. Reuse the existing production Exponential SERIES affine interval, affine symbolic and correlated fixtures with compression enabled, covering 22 additional configurations without a separate test framework or production path. Those option-compatibility cases do not assert that every candidate contains a sweepable coefficient; the existing exact transaction fixture forces actual compression acceptance and rejection for both remainder policies. No production code, defaults, dependencies or interface changes. No local build; new regressions pending CI. Next, inspect the remaining qualification flag and legacy dispatch dependencies, explicitly preserving behavior before default-path migration; the historical multifunction solvers remain governed by the separate native Picard migration plan.

## 2026-12-23 — Remove auxiliary bounder subdivision barrier in the common producer path

Begin legacy-path retirement by eliminating a real capability restriction rather than changing the default flag before feature parity. The four bounded producer factories used to reject nonzero bounding_partition_depth even though the configured PartitionedFlowBounder already implements try_compute_fixed through the shared ParameterPartition covering. Remove the common transitional guard: the three bounder-consuming methods (classical SERIES, graded SERIES including native Gronwall modes, Taylor Picard) already use bounder() in their fixed-duration proof; self-bounding SERIES still uses its own self-inclusion theorem and never substitutes an external bounder. Extend the existing triangular polynomial regression: fixed duration 3/8 is inconclusive without subdivision, succeeds with one level of auxiliary rectangular covering and zero carried-chart splitting, and must perform no adaptive bound call or ascent. Exercise the three ordinary bounder-consuming methods and separately verify identical self-bounding native radii with auxiliary subdivision configured. The auxiliary rectangular proof and carried-fibre covering are distinct mathematical domains, not duplicate orchestrations of a numerical step. No new subdivision algorithm, dispatch or policy. Standalone flow_bounds and legacy adaptive ascent/history remain unchanged; their behavioral/performance parity, alternative affine evaluation/bounding modes, diagnostics and external factory support must be audited before the common path becomes default. Historical inclusion solvers remain under the separate native multifunction migration plan. Parent 3a5db21 passed Ubuntu and macOS at inspection; Windows, Sanitizers and Coverage pending. No local build or execution of the new assertions; qualification pending.

## 2026-12-23 — Reconcile classical SERIES regression with auxiliary bounder support

The user reported macOS test_native_parameter_step: 77 passed, one failed, classical_series_producer at line 665 (expected invalid_argument, no exception). Exact-SHA macOS and Ubuntu workflows failed on 3445ba9; remaining workflows were running at inspection. The stale assertion explicitly tested the temporary guard removed by that commit. This is a test-contract mismatch, not evidence of an invalid numerical certificate. Replace only that obsolete rejection expectation with positive coverage for enabling and disabling auxiliary bounding on the same unlimited classical SERIES root-certifiable problem. Check exact requested duration, root carried partition, original chart and time metadata, and analytic reach/endpoint inclusions for both configurations. Preserve the tolerance-driven carried splitting checks and the separate triangular-field regression requiring actual auxiliary bounder subdivision to succeed. No production code, numerical limits or defaults changed. No local execution; qualification of the correction pending.

## 2026-12-23 — Preserve graded Picard diagnostics during common-path migration

Remove the transitional rejection of GradedTaylorPicardIntegrator with diagnostics enabled. Extract the existing GradedStepBreakdown reporting (phase, iteration, nonzero count and model errors) into a single observer shared by legacy flow_step and the native proposal recurrence. Report initial field, Picard updates, validation, refinement and final phases from the actual configured arithmetic; the diagnostic initial field evaluation is performed only when requested in the producer. Do not treat diagnostic radii as a covering certificate or alter acceptance, refinement or retry. Extend the existing nonlinear carried-map graded Picard regression to compare diagnostics-off/on exact-duration steps for finite and unlimited refinement, requiring unchanged chart, covering depth, sampled reach/endpoint enclosures and analytic inclusions. The fixture does not capture textual log output; exact log formatting/scope remains unqualified. Parent f22c874 passed Ubuntu, macOS, Sanitizers and Coverage at inspection, Windows running. No local build or execution, public API, defaults or dependencies changed. Remaining legacy parity work includes adaptive bounder search/history, alternative affine modes and external factory capability. Keep direct numerical flow_step and historical inclusion migration distinct from common orchestration retirement.

## 2026-12-23 — Carry fixed-bounder geometry through common numerical acceptance

Parent 2f0fbac passed all five exact-SHA workflows. The remaining adaptive bounder history was previously emitted only by the legacy adaptive baseline/ascent path. The common path already owns requested-cap-first duration selection and calls the configured bounder at fixed duration. Reuse the same rectangular geometry replay helper for both paths; fixed-duration global proposal bounding may replay the accepted prior geometry only after root proof fails. Every leaf is independently re-certified. A proposal-scoped observer resets the pending hint at every new generation (including alternatives at the same duration), excludes subsequent carried-leaf and completion observations, and records the successful global rectangular proof with baseline=bounded duration and ascent level zero. Only the enclosing successful dispatch publishes that hint. No new adaptive search, numerical recurrence or certificate reuse. Preserve legacy standalone flow_bounds ascent and its existing regression unchanged. Extend its triangular polynomial continuation fixture with the actual common path (accepted half step, rejected three-quarter cap then accepted three-eighths, replayed geometry, no adaptive Euler calls or ascent, analytic endpoint inclusion and fresh-request isolation), and exercise same-duration tentative-hint reset. This is geometry-history parity, not equality of the old adaptive duration ladder: the latter can select a different duration from the common requested-cap/halving rule and remains an explicit migration decision. No local build, public interface, defaults or dependencies changed. CI qualification pending.

## 2026-12-23 — Prepare explicit affine bounds at the common trial duration

Remove the blanket common-path rejection of physical affine bounding and explicit native affine bounder overrides, retaining the existing public autonomous-only physical-mode restriction and the existing coordinated native-coordinate restriction. The common acceptance driver prepares an optional prescribed numerical tube once per proposal sequence at the exact trial duration. For physical bounding, enclose the entire numerical initial box in physical coordinates, use the configured affine bounder, then transform its certified tube back; for explicit native overrides, bound the transformed equation with its complete time and parameter chart. A failed bound rejects the proposal sequence without generating candidates; prescribed durations cannot be silently reduced. The producer still certifies its own theorem under the supplied numerical tube. No alternative duration loop, new bounder, producer-specific dispatch, certificate substitution or default change. The prior fixed-proposal history observer excludes the affine preparation bound (potentially another coordinate frame). Reuse the affine autonomous analytic fixture for physical bounding under TRANSLATE and QR, and exercise an actual Euler fixed Lipschitz rejection for autonomous native/physical and timed native modes, including exact-duration failure, common halving, no adaptive bound calls, original chart and analytic reach/endpoint inclusions. This is a fixed-duration capability extension, not adaptive duration-ladder equivalence, or a full cross-producer qualification of physical bounding. Custom bounders without the fixed proof operation remain unsupported here. Parent 14c24a1 passed Ubuntu, macOS and Coverage at inspection; Windows and Sanitizers pending. No local execution; CI pending. Remaining: qualify this increment, audit legacy duration proposal parity, physical flow-section endpoint, original Procedure/materialization modes and external factories before default migration.

## 2026-12-23 — Preserve the interval physical flow-section endpoint in common completion

Parent bbf0e36 passed Ubuntu, macOS, Sanitizers and Coverage at inspection; Windows pending. Enable PHYSICAL_FLOW_SECTION for prepared interval autonomous single-flow equations, preserving the existing capability validation and coordinated-mode restriction; symbolic section remains explicitly unsupported pending its joint remainder composition. Extract the existing section operation and share the physical point/correction transport used for fresh error accounting. For the selected endpoint, reconstruct the native reach point physically, evaluate the final-time section before carried composition, transport the reach correction (not the independent endpoint correction), and attach it only on the carried chart. Use this same physical section point for frame selection and check its actual fresh physical errors in the common completion. No rectangular flow is asserted from a fibre-scoped proof, no additional producer invocation, no retry loop, no change to default native endpoint behavior. Preserve stationary restoration and physical bound checks. Reuse the two-step autonomous analytic fixture under TRANSLATE/QR and native/physical bounding, add a two-step exponential-solution fixture with nonzero truncation error and verify unsupported timed and independent-endpoint backends still reject the mode. These tests are authored, not locally executed; they do not prove bitwise legacy arithmetic parity. Symbolic endpoint section, adaptive duration parity, original Procedure/materialization modes, external factory/bounder parity, default migration and deletion remain. No public API, dependency or default changes.

## 2026-12-23 — Specify the common adaptive duration ladder

Parent 2505053 passed all five exact-SHA workflows. Adopt the existing common requested-cap-first ladder as the migration target rather than nesting the legacy adaptive bounder search inside it. All candidate slots and covering/completion work precede a regular halving; the retry floor constrains subsequent reductions, not the first explicitly requested cap, and no last retry is clamped to an off-ladder floor. Prescribed durations are tried exactly once per proposal sequence without temporal reduction. Add a direct transaction regression with a non-dyadic-to-floor cap ratio, exhausted retry limit, prescribed rejection and accepted sub-floor requests in both modes. Keep the existing production triangular-field history regression and standalone adaptive bounder unchanged. This establishes intended policy and regression coverage, not equality of duration distributions or measured performance with the legacy path. No numerical recurrence, runtime behavior, dependency or default changes. Local execution unavailable; CI qualification pending. Original Procedure/materialization modes, external factory/bounder compatibility, performance comparison and default migration remain open.

## 2026-12-23 — Separate original affine Procedure jets from flow assembly

Parent c36d31b passed macOS at inspection; the other four workflows were running. Extract centre and range derivative operations from the legacy original-Procedure affine SERIES kernel. Share the graded branch initialization, temporal coefficient loop and projection with the ordinary SERIES recurrence; each branch creates its iteration callable once, with affine physical Procedure scratch storage retained across all iterations. Preserve centre and range arithmetic, direct physical value hull, local gradient, and forward assembly. The exposed internal derivative operations can now feed the existing symmetric point and scoped coefficient evidence machinery without constructing a leaf-local flow. Add a regression for the analytic translated and negatively scaled exponential field, using both trivial and threshold sweepers, leaf and global observations, and exact solution inclusion throughout the leaf slab. The fixture supplies analytically justified tubes; it does not certify new affine bounding or common dispatch. Existing original-Procedure integration tests remain unchanged. No new public API, acceptance behavior, dependencies or defaults; common original-Procedure candidate selection and physical affine Gronwall proposal remain to migrate. No local execution; CI pending.

## 2026-12-23 — Connect fixed-order original affine SERIES to common acceptance

Parent 028231a passed macOS at inspection; four workflows were running. Carry immutable physical-field and affine-frame provenance through the prepared fixed request to the retained SERIES chart. Select the original Procedure for centre and range jet evaluation, retain the transformed equation for the existing rectangular interpolation bound, and reconstruct a sound physical value hull from each independently certified local interpolation rectangle using the existing affine box operation. Both generation and leaf evidence consume the same Procedure and frame. No second recurrence, leaf flow construction, additional duration loop or acceptance path. Enable fixed-order direct original-Procedure SERIES for interval affine autonomous and independent timed requests; retain explicit restrictions on coordinated/symbolic original-Procedure combinations and original-Procedure Gronwall/fallback. The physical range hull is deliberately conservative: the directly certified physical tube is not yet retained separately, so legacy tightness and performance parity are open. Reuse the production affine autonomous fixture across TRANSLATE/QR, native/physical bounds and native/section endpoints, and exercise two prescribed steps of an exponential solution for autonomous and timed requests with analytic reach and endpoint inclusions. No local execution, defaults or dependencies changed. CI pending.

## 2026-12-23 — Connect original affine Gronwall hybrid and physical patch proposal

Parent f3ad5ff passed macOS and Ubuntu at inspection; three workflows were running. Reuse the legacy physical-first materialization helper with explicit centre, matrix and validated inverse, rather than a separate construction in the prepared producer. Enable the existing two-slot Gronwall/SERIES producer for the original-Procedure autonomous interval hybrid: DIRECT and TAYLOR_PATCH propose in the transformed equation as before, PHYSICAL_AFFINE_PATCH materializes the physical field before the output transform, all three use the independent true local residual/Jacobian proof, and the fallback evaluates the original Procedure through the retained SERIES chart. No nested flow_step, retry, covering or completion; missing affine provenance and unsupported pure original Gronwall remain rejected. Preserve symbolic and coordinated restrictions and the standalone legacy path. Add a direct prepared transaction regression for all three construction modes, comparing the finite first-order Gronwall and SERIES certificates, selecting a tolerance between them and requiring accepted fallback at the exact same duration. Add public two-step nonlinear analytic continuation with TRANSLATE and QR. No local execution, new dependencies or default changes; CI pending. Physical hull tightness, combined physical-bound/endpoint-section qualification, profiling and remaining legacy gates are open.

## 2026-12-23 — Preserve directly certified physical trial tubes in original SERIES evidence

Parent 0a8e0a2 fixes the MSVC shadowing warning in the hybrid test; macOS and Ubuntu passed at inspection. The original SERIES and extracted recurrence increments have passed all five workflows. Replace the single optional prepared numerical box with a common paired trial enclosure (local box and optional directly certified physical box). Carry the physical proof by value in each fixed proposal, including same-duration alternatives; replace the pair at slot zero so no rejected duration can lend its physical tube to a later trial. Pass the direct physical tube to the original-Procedure SERIES reference chart only if the entire reference initial rectangle is covered by the prepared proof. A leaf still obtains its ordinary independent local interpolation proof. Intersect the outward affine image of that local tube with the directly certified physical tube. No additional bounder calls, alternative acceptance loop or proof substitution. The original transformed-field existence and Gronwall residual/Jacobian proofs are unchanged. Add an analytic translated/scaled exponential regression checking proof-domain exclusion, absent-tube isolation, strict physical reboxing loss, retained intersection and actual candidate coefficient certification/inclusion. Existing public physical bounding and section regressions remain. No local execution, new dependencies or default changes; CI pending. Remaining: qualify tighter physical bounds and combined hybrid options, symbolic/coordinated capabilities, external factory/bounder parity, symbolic endpoint section and performance/default gates.

## 2026-12-23 — Compose original affine numerical evidence with symbolic continuation

Parent bc8edfe passed macOS at inspection; the other workflows were running. Corrective hybrid SHA 0a8e0a2 passed all five workflows. Remove the transitional original-Procedure prohibition for symbolic continuation while retaining the coordinated restriction, independent timed versus externally conditioned capability boundary, and symbolic physical-section restriction. Both fixed-order SERIES and autonomous Gronwall/SERIES hybrids already expose the common additive point and scoped correction; use the existing joint symbolic composition and physical reconstruction without another recurrence, controller, completion or retry path. Extend the public nonlinear interval hybrid regression to all three proposal constructions crossed with TRANSLATE/QR, native/physical bounding and native/physical section endpoints. Reuse the two-dimensional symbolic shared-generator continuation fixture for original SERIES and all three autonomous hybrid constructions, with native and physical bounding and both frame strategies; retain its support-function and analytic fibre checks across two steps. Reuse the symbolic timed fixture for independent fixed parameters in original SERIES, keeping all existing conditioned checks for supported methods and explicitly checking rejection of external conditioning for original Procedure. No local execution or benchmark; CI pending. No defaults, public API or dependencies changed. Coordinated original Procedure, symbolic physical endpoint sections, external factory/bounder parity and performance/default migration remain open.

## 2026-12-23 — Enable coordinated original affine Procedure composition

Parent fdd783c passed macOS and Ubuntu at inspection; three workflows were running. Remove the transitional common-dispatch rejection of coordinated original-Procedure numerical evidence. For original SERIES and all three autonomous hybrid proposal constructions, use the existing producer-local tolerance retuning, additive fresh evidence, physical composition completion, and coordinated acceptance. Keep the legacy hybrid restriction outside common dispatch, and the controller-wide native bounding/native endpoint restrictions. The original Procedure field/frame provenance remains fixed across retuned producer clones; no additional recurrence, allocation, controller or retry path. Reuse the production interval and symbolic physical composition-budget fixtures for four original-Procedure modes, both frame strategies, all three nonempty reach/endpoint target selections, and moving/stationary symbolic rows (24 interval and 48 symbolic configurations). Existing assertions check complete certificates, physical component budgets, stationary restoration, shared symbolic support, analytic inclusion, baseline solver tolerance isolation and interval rejection of an impossible physical bound. These are authored regressions, not measured success or forced fallback under coordinated retuning; the existing hybrid fallback regression remains unchanged. No local execution, new dependencies or default changes. CI pending. Remaining: qualify this increment, investigate symbolic physical endpoint sections, external factory/bounder parity, performance and default migration.

## 2026-12-23 — Compose a physical reach section with the joint symbolic remainder

Parent b12d887 passed Ubuntu and macOS at inspection; three workflows were running. Enable the previously excluded autonomous single-flow symbolic physical section in common completion, leaving coordinated non-native endpoint restrictions intact. Reuse the same reconstructed native reach section used by the interval path, before carried composition; its physical point is composed with the local symbolic state, and the scoped reach correction is transported jointly through the original affine matrix using the existing symbolic Minkowski-sum operation. Do not box the mapped correction or substitute the independent endpoint radius. Extend the existing joint stationary reconstruction to select this point for its endpoint branch while retaining the same shared temporary remainder axes, restoration and abstraction. Reach branches, physical fresh error budget, next-frame selection, covering and retry remain common. Existing non-section stationary fixture remains intact through a shared helper. Add public two-step shared-generator regressions for classical SERIES, original SERIES and original physical-patch hybrid, with native/physical bounds and TRANSLATE/QR, a nonzero exponential truncation/remainder fixture, and a stationary shared-generator section fixture. Tests authored, not locally executed; no benchmark or bitwise legacy parity claim. Remaining: qualify this increment and external factory/bounder compatibility, performance comparison and default migration/deletion. No public defaults or dependencies changed.

## 2026-12-23 — Adapt external compute-only bounders to exact-duration proposals

Parent 33127a7 passed macOS and Ubuntu at inspection; b12d887 and fdd783c passed all five workflows. Preserve source compatibility for external BounderInterface implementations through a single default exact-duration compatibility adapter. Dispatch to the appropriate existing compute overload once at the requested cap; accept only the exact requested duration, reject shorter proofs as inconclusive, translate BoundingNotFoundException to an inconclusive proof, and reject malformed successful durations or boxes explicitly. The native Euler and partitioned fixed-proof overrides remain unchanged. The common transaction still owns every duration decision; it never adopts a returned smaller duration or repeats the external call inside this adapter. An old external compute implementation may nevertheless perform its own opaque adaptive search; true fixed-proof implementations should override try_compute_fixed to avoid that cost. This is a deliberate compatibility boundary, not a claim that arbitrary external legacy algorithms have fixed-duration internals or equal duration ladders. Add a compute-only fixture delegating to the real Euler fixed proof across all four argument conventions and testing exact, shorter, inconclusive and malformed durations, plus actual common classical SERIES dispatch and prescribed rejection. No local execution; CI pending. External patch factory representation compatibility, legacy performance and default migration remain open. No default dispatch or dependency changes.

## 2026-12-23 — Preserve compatible external native patch factory projections

Parent 40b929d passed macOS and Ubuntu at inspection; three workflows were running. Symbolic endpoint section 33127a7 passed all five workflows. Check an explicitly configured patch factory by its actual native DP Taylor projection on the numerical state/parameter chart rather than by factory provenance or a nominal class. Keep the compatible exact projection for box-only ordinary proposals across the whole common transaction, distinct from an inherited uncertain map so its geometry and local rectangle semantics do not change; explicit carried maps and affine prepared maps retain precedence. Share the existing controlled implicit projection checks, preserve its stronger graded-sweeper requirement and leave external-factory retuning restrictions unchanged. Native default factories keep their existing unswept numerical observation path. Reject non-DP representations explicitly rather than silently substituting a native default or treating their error model as the DP evidence type. Regression: externally configured graded native factory, direct fixed-request projection policy and all seven ordinary producers in ordinary and affine two-step constant-field continuation; negative genuine MP factory case. This is native-representation compatibility, not general MP or arbitrary external representation migration. Such representations require an explicit typed numerical evidence adapter, and legacy dispatch must not be retired for supported non-native configurations until that boundary is resolved. No local execution or benchmark; CI pending. No default dispatch or dependency changes.

## 2026-12-23 — Establish the actual non-DP legacy representation baseline

Parent 7c00c65 passed macOS and Ubuntu at inspection; three workflows were running. External compute-only bounder adapter 40b929d passed all five workflows. Source audit: both ordinary Picard recurrences construct projection, seed and suffix with the configured type-erased patch factory and retain the resulting representation through restriction and ordinary step assembly. Graded Picard diagnostics additionally assume DP, so this audit concerns diagnostics disabled. Direct classical SERIES instead constructs DP coefficients from its own sweeper; merely assigning an MP factory does not make that algorithm MP. Legacy carried argument construction preserves the previous map's factory; the common additive evidence contract currently explicitly requires DP. Add a public two-step prescribed exponential-solution baseline for both Picard variants with a genuine 128-bit MP factory and classical SERIES with the same factory; check the concrete reach/endpoint representations, chart, intermediate and endpoint analytic inclusion, and current common-path rejection. The positive assertions are hypotheses from the audited source until CI executes them. Do not equate assigning a factory with support for its arithmetic, or silently downconvert MP evidence. This increment is a compatibility regression gate, not a numerical migration. Do not freeze the common-path rejection as the permanent interface: preserve actual supported factory semantics through a shared typed evidence contract, or retain an explicit compatibility boundary pending migration. Other non-DP representations, diagnostics, affine and coordinated capabilities require separate evidence; no blanket claims of legacy support. No runtime, default, dependency or numerical recurrence changes. No local execution; CI pending. Performance comparison and final default/legacy gates remain open.

## 2026-12-23 — Generalize common additive evidence storage and attachment

Parent 184eb4e passed all five exact-SHA workflows. Reconcile baseline 33f85e5 and fixes 80b0dc6 (test evaluated MP with DP arguments) and 184eb4e (graded Picard legacy radius validation and improvement selection at native MP precision). The corrected baseline establishes two-step native MP support in both Picard variants, including refinement selection, while classical direct SERIES retains DP. External DP factory 7c00c65 and compute-only bounder 40b929d also passed all five workflows. Generalize the existing additive maps and correction storage by model and radius type, preserving the DP names as aliases. Share the existing component/branch traversal, error addition and attachment with MP, checking matching runtime precision and never converting a model or its retained native correction to DP. The present common budget/feedback interface still accepts outward DP upper bounds: convert only the augmented report with upward rounding and reject nonfinite reporting. This can conservatively reject an MP certificate near a strict DP threshold; it is not exact general MP budget equivalence. Retain all DP callers, symbolic/coordinated completion, compression and acceptance logic; those advanced consumers still require DP. Add a real MP two-branch evidence fixture with corrections below a DP ulp, proving conservative reporting, rejection at a too-small common budget, exact native attachment and original-map isolation, analytic fibre inclusion and invalid evidence rejection. No new producer dispatch, default, dependency or numerical recurrence; MP common Picard still requires typed recurrence/evidence, covering reduction, coordinate composition and compatible completion. No local execution; CI pending.

## 2026-12-23 — Generalize retained Picard proposal generation

Parent a1c55d4 passed Ubuntu and macOS at inspection; three workflows were running. Extract typed Picard update and candidate storage into picard_flow_evidence.hpp. Instantiate the same ordinary and graded proposal-generation routines for native DP and MP Taylor models. The type-erased configured factory still constructs the global iterates; the retained zero-error points, integral defects, ordinary uniform caps, graded trial radii and unswept auxiliary integration use the actual native arithmetic. Use the already shared native MP refinement selection for the graded proposal; its internal MP entry deliberately does not enable the DP-only diagnostics. Existing DP producer call sites, leaf certification and runtime dispatch are unchanged. Add an actual MP factory regression generating both proposals at 128 bits, checking retained chart, point/radius/defect precision, mandatory updates, finite defect remainders and inclusion of the integral defect at the initial time. These are proposal tests, not certified MP flow steps. The typed forward induction, covering radius reduction, carried composition and completion still need migration before enabling public common MP dispatch. No local execution, benchmark, dependency or default changes; CI pending.

## 2026-12-23 — Native-precision finite Picard induction on observed rectangles

Parent cb7d65a passed Ubuntu, macOS, Coverage and Sanitizers at inspection; Windows was running. Parent a1c55d4 is fully qualified. The master integration plan now requires full DP/MP functional parity across all seven permanent validated integrators before native multifunction migration and final legacy deletion. The same algorithm and common policy implementations must be parametric; no implicit narrowing of evidence, models or decision budgets at completion. Public precision API remains open. Generalize the existing Picard integral error propagation over the native model/radius type: form the Jacobian hull, evaluate the differential, bound the defect and accumulate the induction radii in that precision. Share the complete finite Taylor Picard observed-rectangle proof, including its initial error and optional uniform cap, through one template. The ordinary DP carried-observation wrapper is unchanged in scope; an internal MP observation entry explicitly requires the caller's exact state rectangle. The existing external existence bounder still operates in DP and its enclosure is embedded in the native range type. Graded DP continues to use the same propagation kernel; its full MP invariant-tube proof, MP carried geometry and bounder, covering reduction, composition and completion are not yet migrated. Register real finite MP Picard proposal certificates at 128 and 256 bits on the root and its two subrectangles, test native nonzero finite radii, analytic exponential inclusion at initial/middle/final time and invalid observation rejection. No public MP common dispatch or API/default/dependency change; no local execution or benchmark. CI pending.


### 2026-12-23 — Native MP enclosure dependency

Update Function to `63a6be323f4861a7843668a927a49ca6a8f52b5f`, including Geometry `73fdf7a1b6d0b01d42e25aee468614ab5fcc8b33` with explicit MP upper-box emptiness and boundedness predicates. Function domains remain DP; numerical enclosures retain native precision. The user explicitly approved updating to current Function main despite the intervening polynomial-model changes. Integration CI qualification remains pending.

## 2026-12-23 — Correct native Picard outer-rectangle validation

Resume on d451c70 (Function 35c7252), incorporating the intervening dependency and graded SERIES fixes. The supplied macOS regression has 81 passing cases, three failed proof requirements and twelve transaction errors in test_native_parameter_step; the failing exact SHA was not supplied, and macOS on d451c70 also reports failure. Source inspection at the pinned Interval and Numeric revisions identifies a regression introduced in cfee7f4: upper-interval emptiness has one-sided lower-Kleenean semantics, so definitely(!jacobian_box.is_empty()) cannot certify a normal nonempty upper enclosure. Check the finite, ordered stored endpoints of each Jacobian hull coordinate directly, including singleton coordinates, in the selected native precision. This restores the former exact DP rectangle check without converting MP bounds to DP or changing the proof recurrence, acceptance tolerance, bounder, partition/retry policy, or any regression expectation. Both Picard variants share the corrected propagation. Existing DP producer and composition tests and the 128/256-bit MP induction test provide regression coverage. No local build or execution (network checkout unavailable); exact-SHA CI required before claiming resolution of the fifteen cases. No dependency or default changes. P2 remains open; DP domains and uniform native arithmetic requirements remain in force.

## 2026-12-23 — Preserve native precision in Picard Jacobian argument storage

Parent 7d78cae macOS fails in mp_picard_induction (case 90/96, before the first reported check) with UniformArray::_uninitialized_generate characteristics assertion; four other workflows running at inspection. The earlier rejection has progressed to an execution path that constructs the native Jacobian arguments. Source audit of pinned Geometry 256502a, Algebra 9ba635a and Numeric 1b383b6 identifies a concrete metadata hazard: generic box hull allocates a default-precision box, then assigns scalar intervals, whereas cast_singleton(Box) generates a vector using the box's stored element characteristics. FloatMP assignment preserves the incoming precision, so the elements can disagree with the original storage characteristics. Avoid that intermediate box in common picard_propagate: allocate the final validated state argument vector at the selected precision, reuse the existing scalar interval hull, check finite ordered endpoints and native precision, and assign each validated interval via set. Retain the DP-domain suffix embedding and all previous proof semantics. This is a scoped Integration fix, not a change to the generic Geometry hull; audit/fix other variable-precision box operations at the appropriate lower layer before P3 qualification. No test changes: existing 128/256-bit MP induction cases exercise the affected path. No dependency, tolerance, retry or default changes. Root-cause correspondence to the actual crash remains subject to exact-SHA CI; no local execution or stack trace. P2 remains open.

## 2026-12-23 — Native graded Picard invariant-tube and refinement proof

Parent 9052008 exact-SHA Ubuntu, macOS, Coverage and Sanitizers all successful; Windows running at inspection. This confirms recovery on the four completed workflows after the shared Picard regression and MP container fixes. Extend the existing graded invariant-tube proof and subsequent refinement to the same native model template as the finite induction. Construct and inflate the trial tube in native arithmetic, retain raw endpoint comparisons (including containment of the initial chart and any prescribed admissible state envelope), and reuse picard_propagate for the original invariant test, mandatory validation and refinements. The transitional supplied DP envelope is compared by exact stored endpoints, not widened or used to narrow MP; native supplied bounds remain a P3 obligation. The DP leaf wrapper and internal MP observed-rectangle entry invoke one proof. Add actual 128/256-bit MP regressions on the root and two subrectangles, checking exponential inclusion in both the certified point and the existence tube, native radii and tube endpoint precision, out-of-chart rejection, insufficient trial radius and inadmissible supplied envelope. No external bounder for graded Picard, no new local recurrence, no public MP dispatch, dependency or default changes. CI pending; no local execution or benchmark. Remaining P2: native carried observations, covering reduction, typed composition, common step and continuation. Generic Geometry hull audit remains open.

## 2026-12-24 — Native precision covering reduction and early performance comparison

Parents 9052008 and e7b56b3 now pass all five exact-SHA workflows. Generalize the existing componentwise covering maxima and error-envelope validation directly over the projected radius type. Preserve independent reach slabs and endpoint, validate shapes, signs, finiteness and identical actual precision within and across certificates, and compare optional native thresholds with the existing strict/non-strict semantics. The DP transaction wrapper delegates to the same typed validation. Add 128/256-bit MP regressions with separate branches/components, maxima differing below a DP ulp, strict equality and near-threshold rejection, malformed shape, negative radius and incompatible MP bit counts (within/across leaves and threshold). The full transaction still reports outward DP budgets; the native reduction and threshold primitive are groundwork, not public MP acceptance. No changes to partition geometry, candidate selection, defaults or dependencies. No local execution or benchmark; CI pending. P2 remains open: typed coordinate composition, carried observations and common MP step/continuation. User additionally requests a first comparative DP/MP performance benchmark as soon as the first integrator has a qualified functional DP/MP path, without waiting for all seven or P8. Compare like-for-like workloads and configurations, including fixed-duration runs and accepted-duration/accuracy observations for adaptive runs; record precision, time, enclosure quality and revisions. This early measurement supplements, not replaces, full P8 qualification. No performance claim yet.

## 2026-12-24 — Native typed carried-coordinate composition

Exact-SHA e7b56b3 and 9052008 all five workflows passed. Parent 6dda8c3 native covering reducer and typed tolerance checks published; all five workflows running at inspection. Continue P2 independently. Generalize the existing structural coordinate construction, retained additive branch/operand storage, branch composition and traversal to the native model type, retaining DP aliases for current downstream completion. Validate actual model precision before mixing carried or conditioned maps, preserve the original auxiliary scaling for a proper forward slab, and preserve the carried state/parameter chart. Add MP tests at 53, 128 and 256 bits for independent reach and endpoint, nonzero time origin, fixed parameters, analytic fibres and rejection of mismatched carried/conditioning precision. No public MP common step, native observation/bounding or completion migration claimed. No dependency or default changes; no local compilation or benchmark, exact-SHA CI pending. User requests an early benchmark when the first complete functional DP/MP integrator is qualified, rather than waiting for P8: primary FloatDP 53-bit vs FloatMP 53-bit, secondary MP64/128/256, same numerical configuration and hardware; distinguish fixed-duration arithmetic cost from adaptive horizon and enclosure quality. FloatMP 53-bit precision supported by pinned Numeric source, integration-level execution still to be qualified. P8 remains mandatory.

## 2026-12-24 — Avoid inactive optional storage in common error validation

User supplied GCC 13 ARM Release -Werror=maybe-uninitialized in symbolic_flow_step.cpp:1154, inlined through typed_native_parameter_errors_fit at native_parameter_step.hpp:152, copying FloatDP from a disengaged optional temporary. This is a likely compiler false positive: all previous dereferences were guarded. The literal std::nullopt path now selects an overload that passes a null pointer to the one shared validation/comparison kernel; the dynamic optional adapter takes the address only for engaged limits. No warning suppression, precision conversion, duplicated checks or accuracy semantics change. Add DP and MP tests for explicit nullopt and empty optional, preserving rejection of malformed evidence even without an accuracy limit. Parent 87f84e7 and 6dda8c3 Ubuntu failed (GCC ARM Release compilation and GCC ARM/x86 Debug C++ tests), macOS/Coverage/Sanitizers passed, Windows pending at earlier inspection. Debug runtime failures are separate unresolved observations; their cause is not established by this compiler log. No local full build or benchmark; exact-SHA CI required. P2 and early DP53/MP53 benchmark gate unchanged.

## 2026-12-24 — Separate native tolerance presence from overloaded logical predicates

Parent c7e8b4f: user supplied ASan/UBSan log showing six observed suites binding a reference to a null FloatDP pointer in check_native_parameter_errors, native_parameter_step.hpp:152. Both literal nullopt and empty optional paths reach the same invalid guard. Pinned Numeric 1b383b6 floatdp.hpp:330 returns Ariadne::Boolean from operator<; pinned Foundation 6f8c411 logical.hpp:407–423 defines Boolean &&/|| and mixed Bool/Boolean overloads. Consequently neither the original optional engagement conjunction from 6dda8c3 nor the replacement pointer conjunction from c7e8b4f guarantees short-circuit evaluation: the earlier GCC false-positive hypothesis is superseded by a concrete undefined-behavior diagnosis. Separate pointer presence from every numerical dereference using nested statements; test finiteness before comparing the limit and separately guard precision checking. Preserve the shared native DP/MP validation kernel and existing adapters, strictness, error and shape semantics; no warning suppression or precision conversion. Retain the nullopt/empty-optional regressions and extend invalid-budget and MP malformed-evidence checks. Exact-SHA parent Ubuntu GCC ARM Release now passed, but all four Ubuntu Debug jobs, macOS, Coverage and Sanitizers failed; Windows running at inspection. New CI must verify the UB fix and recovery, including earlier GCC Debug failures; no full local build. P2 and early DP53/MP53 checkpoint unchanged.

## 2026-12-24 — Preserve native carried-map range evidence

Exact-SHA parent da21fad Ubuntu, macOS, Coverage and Sanitizers all successful; Windows running at inspection. The earlier GCC Debug/ARM Release and UBSan failures have recovered on the completed workflows. Continue P2: extract the existing carried-leaf validation, restriction of the original DP chart prefix and range evaluation into one shared carried_argument_range template. A concrete Taylor model returns its own native RangeType without the type-erased DP conversion. The existing carried_argument_observation adapter retains its exact DP rectangular-chart result and calls the same implementation; no change to DP proof behaviour. Test root and both children at MP53/128/256, with a state coordinate shifted by an exact dyadic (below DP ulp at MP128/256), fixed parameter, independent time and fresh input coordinates; check exact affine range endpoints, actual precision, unchanged source chart and invalid observation rejection. The native range primitive is now available; typed conditioning, construction of the necessary DP function-domain chart distinct from native numerical enclosures, connection to Picard acceptance and continuation are not yet completed. No native range is silently converted to DP by this new primitive. No dependency, defaults or tolerance changes. No local full build; exact-SHA CI pending. Preserve early DP53/MP53 checkpoint; use polynomial cases and compare exact arithmetic/algorithmic values where the same correctly rounded operation sequence applies, without imposing universal identity as a parity gate.

## 2026-12-24 — Native conditioned observations and independent suffix

Exact-SHA da21fad now passed all five workflows; parent da1c00c passed Ubuntu and macOS, with Coverage, Sanitizers and Windows running at inspection. Continue P2 with a single shared conditioning observation implementation: validate the full enclosure against exact DP parameter endpoints, observe on the original leaf using carried_argument_range, and preserve the existing componentwise fallback to the already-certified full interval. Compare raw endpoints in native arithmetic against exact DP chart coordinates, with native precision checks, without a nearest-rounded DP projection. Construct the independent suffix enclosure at the selected precision rather than use generic default-precision box product. Existing erased DP adapters call the same implementation. New MP53/128/256 test checks affine conditioning on root and both parameter children, sub-DP shifts, independent suffix, actual native precision, rejection of out-of-envelope maps and incompatible charts. No tests weakened or tolerances changed. Native state/parameter observation assembly and separation of the DP model-domain chart from native proof enclosures remain open before public common step and continuation. No local full build or benchmark; exact-SHA CI pending. Preserve early DP53/MP53 checkpoint and all P3–P9 and multifunction obligations.

## 2026-12-24 — Shared native state and parameter observation assembly

Exact-SHA da1c00c passed Ubuntu, macOS, Coverage and Sanitizers, Windows running; parent b3262be passed Ubuntu and macOS, remaining three workflows running at inspection. Continue P2: share state/parameter observation assembly between concrete native models and existing erased DP callers. Observe state and conditioning on the same carried leaf, retain original fixed coordinates rather than create independent parameters, embed the exact DP coordinate endpoints outward into native precision, and allocate the result at the selected precision (including zero-parameter cases). Reject incompatible conditioning precision before range evaluation and retain all existing chart/domain obligations. The returned box is a rectangular enclosure; it does not replace the correlated carried model. Add MP53/128/256 tests with affine state depending on the carried parameter, sub-DP shifts, root and both state/parameter subdivisions, explicit conditioning, no parameters, mismatched precision and invalid charts/envelopes. No new algorithm or weakened tests; existing DP callers share the implementation. Remaining P2: distinguish the explicit enclosing DP function chart from native proof evidence at the Picard boundary, connect typed candidate/proof/assembly to common step and continuation. No full local build, benchmark or dependency/default changes; exact-SHA CI pending. Early DP53/MP53 checkpoint and P3–P9/multifunction obligations preserved.

## 2026-12-24 — Explicit DP chart boundary in native Picard observation

Exact-SHA da1c00c and b3262be passed all five workflows; parent ffdcb64 passed Ubuntu/macOS, Windows/Coverage/Sanitizers running at inspection. Continue P2: construct an outward DP function subdomain from a native observed enclosure, checking dimension, selected precision, finite ordered endpoints and the original exact reference chart. This is solely a geometry conversion; retain the native enclosure. Both Picard proofs accept native parameter evidence for the Jacobian suffix while using the enclosing DP chart for polynomial range evaluation; the graded invariant tube additionally checks the native initial enclosure. Ordinary Picard still requires the transitional DP existence bounder, P3 will migrate it. No duplicate Picard recurrence or proof; existing DP and exact-observation adapters share the same kernels. Explicit MP observation adapters are internal, not public step dispatch. Added MP128/256 test with carried state shifted by 2^-70, x'=p*x, root and both state leaves, outward chart and analytic endpoint inclusion in both certified global points. No existing test weakened. No full local build, benchmark or dependency/default changes; exact-SHA CI pending. Remaining P2: common producer/step acceptance and continuation; P3–P9 and multifunction plan unchanged. Early DP53/MP53 checkpoint unchanged.

## 2026-12-24 — Native complete additive error envelopes and proof status

Exact-SHA ffdcb64 passed all five workflows; parent a187769 passed macOS, with Ubuntu, Windows, Coverage and Sanitizers running at inspection. Start lifting the common producer acceptance boundary: typed_native_additive_error_envelope now returns the actual augmented radii at the selected precision (including arithmetic error), rather than projecting them to DP. NativeParameterErrorProof<Evidence, Raw> retains complete local and carried errors, defaulting to DP for existing erased callers. The existing proof-status and proposal-error extraction templates retain the selected native type; the legacy no-envelope fallback is excluded for typed proofs. Guard the existing optional trial budget with separate control flow to avoid overloaded Boolean conjunction. Extend the MP128 additive regression to check exact native radii, strict and non-strict thresholds that DP outward projection would not distinguish, missing proof, no limit, typed feedback and mixed precision rejection. The existing DP alias and DP transaction remain unchanged in representation; NativeProposalFeedback storage, trial/restart settings and erased NumericalProducer still require migration before MP public dispatch. No duplicate driver, no dependency/default changes, no weakened attachment/enclosure tests. No local full build or benchmark; exact-SHA CI pending. P2 and early DP53/MP53 checkpoint unchanged; P3–P9 and multifunction plan preserved.

## 2026-12-24 — Native trial, restart and proposal feedback in the common covering driver

Exact-SHA a187769 passed all five workflows; parent 576d05c passed Ubuntu, macOS, Coverage and Sanitizers, Windows running at inspection. Parameterize trial settings, restart plans/policies and feedback by Raw, retaining existing DP aliases and a single covering/acceptance/completion implementation. The actual tolerance, root errors and strictness survive each native proposal and completion restart; the driver rejects mismatched proof/trial scalar types at compilation and requires complete typed evidence for non-DP trials. The common certify-and-assemble adapter accepts typed trial settings; its downstream materialization and erased public producer still require migration. Add MP128/256 transaction regression using deterministic synthetic proof radii separated by 2^-70: rejected first proposal, native root feedback, accepted second proposal at equality, completion rejection and same-duration restart with a new strict native limit. Check exact final covering radii, counters and fresh feedback across restarts. This qualifies the orchestration contract, not an actual MP ODE solver. No duplicate driver, no dependency/default changes or weakened tests; no full local build or benchmark, exact-SHA CI pending. P2 and early DP53/MP53 checkpoint unchanged; P3–P9 and multifunction plan preserved.

## 2026-12-24 — Fix restart policy forward declaration after native parameterization

User supplied macOS ARM Release compiler errors at integrator_base.hpp:54 and native_parameter_step.hpp:80/1295. Parent be0e7f2 replaced the concrete NativeParameterRestartPolicy struct with a DP alias but missed its installed-header forward declaration. Declare the template and its DP alias at the existing forward-declaration boundary, remove the redundant alias from the private definition header, and keep all existing pointer signatures and the single typed policy implementation. This resolves the conflicting declarations and consequent incomplete-type and pointer-type diagnostics at source level. Audit of the relevant public headers and existing driver call sites found no other conflicting restart declarations in the inspected files. Parent 576d05c passed all five workflows; be0e7f2 failed Ubuntu, macOS, Coverage and Sanitizers, Windows running at inspection. No numerical changes, test modifications or dependency changes. No full local build; exact-SHA CI must confirm compilation and the new MP orchestration regression. P2 and early DP53/MP53 checkpoint unchanged.

## 2026-12-24 — Precision-preserving numerical producer erasure

Exact-SHA 576d05c passed all five workflows. be0e7f2 failed all five; corrective parent 1b47c7e passed Ubuntu and macOS, with Coverage, Sanitizers and Windows running at inspection. Continue P2 by parameterizing NumericalProducerInterface, erased certificates and coverings, typed producer adapter and paired proposal cursor by Raw. Erase only method-specific evidence into std::any; local and carried error envelopes, tolerance and proposal feedback retain the selected native type. Preserve DP aliases and existing factory call syntax; explicit MP selection uses the same factory and adapter. Align the public forward declaration in integrator_base.hpp with the template and alias in the same commit, rather than repeat the earlier declaration conflict. Add MP53/128/256 synthetic zero-field transaction exercising native rejection, feedback, accepted equality, checked evidence recovery and native additive attachment across the erased boundary. Existing DP dispatch remains in place; public MP selection, typed ordinary producer instantiation for Picard, fresh-evidence retention and downstream materialization/continuation are still open. Paired cursor is parameterized but MP paired use is not qualified by this test. No numerical algorithm duplicated, no existing tests weakened, no dependency/default changes. No full local build or benchmark; exact-SHA CI pending. Early DP53/MP53 checkpoint and P3–P9/multifunction plan unchanged.

## 2026-12-24 — Actual Picard producers through the shared native additive adapter

Exact-SHA 1b47c7e passed all five workflows; parent ddbaa4f passed Ubuntu and macOS, with Coverage, Sanitizers and Windows running at inspection. Instantiate the ordinary additive producer template for both native MP Picard methods: one generation/composition, local and carried error augmentation, covering reduction and map attachment implementation. Use the existing native observation primitives for MP state and persistent parameters, retain the independent suffix in native precision, and explicitly construct outward DP function-domain geometry from native ranges. DP callers retain existing proof and symbolic/fresh-evidence adapters. Internal MP factories borrow the configured solver and patch factory; MP affine and symbolic continuation are rejected pending their native policies. MP assembly at this internal boundary does not yet retain native fresh evidence or dispatch through the public step. New MP53/128/256 test uses actual x'=p*x with timed coordinate and shifted carried state, an inherited two-leaf partition, common acceptance and native reach/endpoint assembly; checks native errors and analytic inclusion. Ordinary existence bounding remains transitional DP (P3). No local full build or benchmark, exact-SHA CI pending. No dependency/default changes or weakened tests; early DP53/MP53 checkpoint and P3–P9/multifunction plan unchanged.

## 2026-12-24 — Fix unused native factory capture in DP producer instantiations

User supplied Clang 16 Sanitizers build failure in integrator.cpp:3046: six DP instantiations of make_ordinary_additive_producer discard the only use of the native_factory capture through if constexpr, triggering -Werror,-Wunused-lambda-capture. Make the optional supplied projection factory a genuine common mapping-selection input before the precision-specific missing-factory rejection. Existing DP callers pass the default null factory and retain the original mapping construction; MP fresh requests still require their native factory unless an existing projection is supplied. No warning suppression, no duplicate generation algorithm, no numerical changes to existing calls, no tests or dependencies modified. Exact-SHA ddbaa4f passed all five workflows; parent 00a8076 failed macOS, Coverage and Sanitizers, Ubuntu/Windows running at inspection. No local full build; the corrective CI must establish compilation and execute the existing MP53/128/256 actual Picard producer regression. P2 and early DP53/MP53 checkpoint unchanged. Master functional revision 74 remains the baseline for the next functional increment.

## 2026-12-24 — Fix native partition scoring for MP carried Taylor maps

User supplied test_native_parameter_step regression (105 passed, one exception in mp_picard_common_producer): seed refinement invokes the old DP differential on an MP carried patch, which rejects incompatible function-call types. The issue is in production ParameterPartition axis selection, before Picard generation, not in the test fixture. Keep the existing test and shared tree/refinement/recombination algorithm. Extract the radius-weighted Jacobian column-norm reduction into a common scalar-generic helper; for concrete MP Taylor maps obtain the stored polynomial gradient with native normalized AD and use the exact leaf/original radius ratio embedded in native bounds. Skip degenerate leaf axes before computing weights, retain first-axis tie breaking and no geometric fallback for all-zero scores. These gradients are heuristic, not derivative certificates for uniform remainders. Existing general DP map differentiation remains unchanged in arithmetic, with explicit skipping of singleton axes. Add MP53/128/256 test with near-tied scores (sub-DP at MP128/256), singleton coordinate and zero-score rejection; do not substitute a DP seed or bypass actual refinement in the Picard regression. No dependency changes, no weakened tests; full local build unavailable and new CI must confirm. Functional plan rev74 remains baseline; P2 and early DP53/MP53 checkpoint unchanged.

## 2026-12-24 — Borrow native Picard models directly from their owning patches

User supplied GCC 13 Release -Werror=dangling-reference diagnostics for both MP ordinary additive producer instantiations at integrator.cpp:3078 and 3144. The native_picard_model helper accepted FlowStepModelType, a derived wrapper implicitly constructed from the existing ValidatedVectorMultivariateFunctionPatch carried maps. It returned a reference through that temporary wrapper. Accept the common patch base directly and dynamic_cast its raw_pointer, retaining the original lvalue owner; delete the const-rvalue overload to prevent future borrowing from temporary wrappers. Audit all existing helper call sites: recurrence wrappers, carried mapping, splitting_map and optional conditioning are lvalues; no numerical conversions, copies or warning suppressions added. The same change covers the conditioning pointer at 3146. Parent 186d0a8 Ubuntu and macOS failed, other three workflows running at inspection; 3e3fa60 failed all five. No full local build, so this corrects the reported lifetime boundary only; other failures must be diagnosed separately. No test, dependency, numerical or policy changes. Functional master rev74 remains baseline; fixes will be consolidated in next functional revision.

## 2026-12-24 — Retain native fresh proof and composition operands across assembly

Exact-SHA parent 2a1c779 passed Ubuntu, macOS and Sanitizers; Coverage and Windows running at inspection. The completed workflows recover the actual Picard MP producer and native partition scoring regressions, as well as GCC compilation. Continue P2: parameterize step maps, fresh proof, output compression settings and tentative completed step by Raw; retain the DP aliases and align the installed forward declarations and friendship. The native producer assembly interface now retains its scalar type through the result, including MP local points, fibre-scoped correction and original interval composition operands. Both Picard precisions call one retention function; remove the MP branch discarding fresh evidence. Extend the actual MP53/128/256 producer test to inspect native fresh evidence and reconstruct the interval assembly from its original operands with the same correction, checking native endpoint error. No new completion policy or public MP dispatch. The existing public ValidatedIntegrationStep still materializes DP box views, which must be addressed before native acceptance and continuation can be exposed; symbolic/affine/compression policy consumers remain DP. No full local build or benchmark; exact-SHA CI pending, no dependency/default changes or weakened tests. P2 and early DP53/MP53 checkpoint unchanged; P3–P9 and multifunction plan preserved.

## 2026-12-24 — Retain native numerical enclosures in common result materialization

Exact-SHA 2a1c779 passed all five workflows; parent 4de5f0f passed Ubuntu and macOS with Windows, Coverage and Sanitizers running at inspection. Continue P2: collect the independently certified endpoint and chronological reach hull using native map ranges, with one shared aggregation loop and scalar hulls in preallocated storage. Concrete MP Taylor maps are evaluated directly, without the DP erased range adapter; reject inconsistent MP precision or map representation. Preserve the resulting MP enclosure pair in ValidatedIntegrationStep; DP steps reuse existing stored boxes. The provisional C++ native_reach<Raw>() / native_evolve<Raw>() accessors reject mismatched scalar type and never convert. Existing reach()/evolve() remain outward DP compatibility views; the legacy constructor still checks those views against erased map ranges, not as the numerical acceptance budget. Final public API syntax and bindings remain P7. Extend actual Picard MP53/128/256 test through common certified result assembly and native bounds, exact endpoint comparisons and outward view checks. Add independent multi-slab MP regression including mixed bit-count rejection and separate endpoint bounds, plus legacy DP access. No public MP producer dispatch or continuation yet, and no new native symbolic/affine/compression policy. No local full build or benchmark; exact-SHA CI pending. No dependency/default changes or weakened tests; early DP53/MP53 checkpoint and P3–P9/multifunction plan preserved.

## 2026-12-24 — Carry native precision through the common IntegratorBase transaction

Exact-SHA 4de5f0f and 2a1c779 passed all five workflows. Parent 8f71b48 passed Ubuntu, macOS, Coverage and Sanitizers; Windows Release ARM/x86 passed, but both MSVC Debug jobs failed at Build Debug tests and bindings (run 51559231145, jobs 159350037084 and 159350037492). Log and annotation endpoints are inaccessible through the GitHub connector, so the cause is unresolved; do not assume resource exhaustion or numerical regression. Continue the independent P2 transaction parameterization: IntegratorBase::_certify_native_function now accepts Raw with DP default, typed tolerance, feedback, fresh completion and restart policy, preserving a single fixed-request/covering/materialization/commit path. MP cannot use the legacy DP tolerance fallback; completion must retain native endpoint/tube dimensions and MP bit count. Extend the actual Picard MP53/128/256 test through the member transaction, checking inherited partition publication, native fresh completion, duration and native enclosures. Public dispatch and native downstream policies remain open. No dependency/default changes or existing test weakening; no full local build or benchmark. Exact-SHA new CI pending; Windows Debug diagnosis remains a qualification blocker. Early DP53/MP53 checkpoint and P3–P9/multifunction plan preserved.

## 2026-12-24 — Fix dependent native result accessor syntax

Parent 2c96918: Clang 16 reports four missing template disambiguators on native_evolve<Raw>() and native_reach<Raw>() through dependent TypedCompletedNativeParameterStep<Raw>. Add the required template keyword at all four sites; no changes to numerical semantics, policies, dependencies or tests. Ubuntu, macOS, Coverage and Sanitizers failed on parent, Windows running at inspection. Windows Debug failure from 8f71b48 remains independently unresolved. No local full build; CI must establish recovery. Functional master revision 77 remains baseline.

## 2026-12-24 — Fix MSVC Debug native range alias shadowing

User supplied MSVC 14.52 x86 Debug C4459/C2220 at native_parameter_step.hpp:1197: the local alias Model in native_step_map_range<FloatMP> shadows the anonymous-namespace DP Model alias at test_native_parameter_step.cpp:55. Rename the local alias to NativeStepRangeModel and update its dynamic_cast, preserving the exact type and numerical behavior. This identifies the reported Windows Debug compilation failure introduced by 8f71b48. No warning suppression, test changes, dependency changes or numerical policy changes. No local full build; exact-SHA CI must confirm recovery. Functional master revision 77 remains baseline; include this fix in the next functional revision.

## 2026-12-24 — Share prepared numerical generation and exercise native MP continuation

Exact-SHA e658e7a passed Ubuntu, macOS, Windows, Coverage and Sanitizers, including recovery from the dependent-template and MSVC Debug shadowing fixes. Extract the existing prepared candidate generation, optional physical proof and factory projection forwarding, and conditioned splitting-map attachment into one Raw-parametric adapter used by the DP acceptance path and the actual MP Picard transaction regression. Extend the MP53/128/256 test for both Picard methods through the public continuation-request constructor and a second adaptive common member transaction: retain endpoint model precision, fixed parameters, original chart, inherited partition and clock; compare the continued analytic fibres at the actual accepted final time. No box restart, new recurrence, public solver dispatch, policy, dependency or default changes. Existing DP and MP checks retained. No full local build or benchmark; new exact-SHA CI must qualify this change. Public MP dispatch and the native existence-bound/acceptance policy migration remain open; early DP53/MP53 checkpoint unchanged.

## 2026-12-24 — Carry native Picard tolerance into proposal selection and reject precision mismatches

Parent c5e38f6 passed Ubuntu and macOS; Windows, Coverage and Sanitizers running at inspection. Before enabling public MP dispatch, close the mismatch between the typed producer's acceptance limit and finite Picard's legacy DP early-stop setting. Pass the configured FloatMP limit through the actual shared candidate preparation and compare each native model radius directly, preserving the strict previous-iterate test and mandatory next update. Direct internal MP candidate calls without a limit still embed the legacy exact setting; DP selection remains unchanged. Both Picard methods validate the actual factory projection and carried map precision and the supplied native tolerance before recurrence, rejecting mismatched MP bit counts and nonpositive/nonfinite limits. Extend real producer tests to exercise mismatched carried precision and limits for both methods; add a zero-field finite Picard order-selection regression at MP53/128/256. No legacy default, dependency or existing test weakening; public dispatch, native existence bounder, graded selection and further common policy qualification remain open. No full local build or benchmark; new exact-SHA CI pending.

## 2026-12-24 — Fix MP Picard regression fixtures without weakening coverage

User reported test_native_parameter_step: 107 passed, one failed (mp_picard_native_order_tolerance, strict count 4 instead of 2), one error (mp_picard_common_producer, constant-parameter domain exception). Exact-SHA b7c4bd9 failed Ubuntu and macOS; other workflows running at initial inspection. The order test assumed x-x eliminates the uniform Taylor remainder immediately. That is not guaranteed by enclosure subtraction. Keep the original field, chart, tolerances and precision matrix; independently replay the fixed four-update proposal recurrence, record previous native radii, and check the exact stopping count implied by the strict comparison, including equality at the seed radius and the distinction between broad and strict limits. The mismatched-precision fixture mistakenly used a two-component identity on a state-plus-parameter chart, making the request itself malformed before the producer could reject precision. Project the first coordinate only; retain both independent arguments, verify one physical state and the original parameter domain, and keep both producers' rejection and valid continuation tests intact. No production code, policy, dependency or defaults changed. No local full build; exact-SHA CI must confirm both corrections. Functional master rev. 79 remains unchanged under the non-fix update rule.

## 2026-12-24 — Structural cleanup R1: separate ordinary integrator declarations

User approved a structural cleanup of public headers, implementation ownership and internal helper grouping during P2. Start from qualified e265f9c (all five workflows green); the previously discussed native MP dispatch is not present on main and is not mixed into this structural change. Extract existing declarations into integrator_types.hpp, single_flow_integrator.hpp and five method-specific headers. Preserve integrator.hpp as a compatibility umbrella, existing declaration dependencies and all public signatures, attributes, class layouts and global identifiers. Verify normalized declaration reconstruction against the original; no source, test, dependency or default changes. Subsequent structural increments will relocate definitions and consolidate internal helpers. No full local build; exact-SHA CI pending. P2 and early DP53/MP53 checkpoint unchanged.

## 2026-12-24 — Structural cleanup R2a: extract both Picard implementations

R1 exact SHA 0b4f642 passed macOS, Windows, Coverage and Sanitizers; Ubuntu still running at initial inspection. Move both Taylor Picard implementations (legacy flow entry, native DP/MP generation and certification, producer factory, constructors and accessors) into their corresponding .cpp files. Retain one shared typed Picard propagation and precision-check implementation in picard_flow_evidence.hpp. Extract the existing shared reference chart, concrete model access and point selection into native_flow_chart.hpp, and the ordinary additive producer template into ordinary_additive_producer.hpp. Remove the dependency from Picard evidence to Series evidence; preserve the SeriesFlowChart name and existing field semantics. Adapt the Series variant point/radii access at the common template boundary, without changing its numerical operations. Register new translation units in CMake. No changes to tests, numerical recurrences, precision defaults, dependency pins, public signatures or policy. The Series source separation and remaining base/accessor relocation are still open. Source-level inspection only; exact-SHA CI must qualify this change, no local full build or performance measurement. Public MP dispatch remains deferred until structural cleanup is reconciled.

## 2026-12-24 — Fix shared native solution bound visibility after R2a

The supplied macOS Clang Release diagnostics identify two unresolved calls to try_native_solution_bound in GradedTaylorSeriesIntegrator's Gronwall producer. R2a moved its definition into the Taylor Picard translation unit's anonymous namespace, although both families use it. Move the unchanged definition to IntegrationDetail alongside try_fixed_flow_tube, and declare it in native_flow_chart.hpp. Retain one implementation and all four call sites; no changes to numerical operations, tests, policies, defaults or dependencies. Both extracted Picard translation units compiled in the supplied build. New exact-SHA CI required; no local build. The non-fix master revision policy applies.

## 2026-12-24 — Structural cleanup R2b: extract classical and self-bounding Taylor Series

Parent ca5cb7e passed Ubuntu, macOS, Coverage and Sanitizers; Windows running at inspection. Move TaylorSeriesIntegrator and TaylorSeriesBounderIntegrator definitions, constructors, accessors and native producers into their matching translation units. Retain shared coefficient assembly and recurrences in the existing source until the graded Series extraction. Expose the unchanged self-bounding proposal helpers in series_flow_evidence.hpp; share the existing sweep threshold ratio. Register both translation units in CMake. Preserve legacy entry points, common producer path, numerical operations, tests, policies and dependencies. No local full build; exact-SHA CI pending. Remaining R2: graded Series and shared Series kernels. P2 and early benchmark checkpoint unchanged.

## 2026-12-24 — R2c: graded Series implementation extraction

Prepare the graded Series translation unit and relocate method accessors. Maintainer requires chained structural commits published in batches by a single fast-forward update, rather than one CI cycle per integrator. Qualification applies to the batch tip. No local build performed.

## 2026-12-24 — R2d: isolate shared Series kernels and native chart bounds

Move the existing shared Series recurrence and evidence implementations to series_flow_evidence.cpp and the fixed-duration tube helpers to native_flow_chart.cpp. Retain the existing box arithmetic overloads in one shared internal header. All seven validated method implementations now have dedicated source files. No numerical changes intended; no local build. R2c and R2d form one publication batch and require CI at its final tip before publishing R3. Do not combine separate R phases. P2 and early benchmark checkpoint unchanged.

## 2026-12-24 — Structural cleanup R3a: isolate affine preconditioning implementation

Move the existing PreconditionedState constructors and accessors and affine state/field/box transformations to preconditioning.cpp, registered in CMake. Preserve all arithmetic, public signatures, and existing symbolic-specific implementation elsewhere. No local build. Prepare as part of R3, without moving main until R2 is qualified and R3 batch complete.

## 2026-12-24 — Structural cleanup R3b: separate common integrator types and base implementations

Move the remaining integration attribute generators, constructors, flow result operators and IncompleteFlowException definitions into integrator_types.cpp; move IntegratorBase factory and accuracy configuration into integrator_base.cpp; move SingleFlowIntegratorBase, BoundedIntegratorBase and their private partitioned bounder adapter into single_flow_integrator.cpp. Remove the emptied integrator.cpp and integrator_accessors.cpp, updating the CMake source list. Preserve public signatures, numerical operations and the existing orchestration in validated_step_integrator.cpp pending R5. No local build; qualify the complete R3 batch only after R2 passes all workflows.

## 2026-12-24 — Structural cleanup R4a: consolidate exponential polynomial kernels

Combine the existing validated coefficient matrix action and normalized temporal polynomial assembly into exponential_polynomial.hpp, preserving both implementation bodies and their order. Update production and test includes, remove the two superseded private headers. No numerical or test logic changes. Prepare within the R4 batch; no individual main update or local build.

## 2026-12-24 — R4b: consolidate directional and coordinated composition headers

Merge directional chart and certificate implementations into directional_flow.hpp, and symbolic composition declarations and threshold prediction into coordinated_composition.hpp. Preserve bodies and dependency order; update production, test and benchmark include paths. R3 passed all five workflows. No individual main update or local build.

## 2026-12-24 — R4c: consolidate chart, argument and graded evidence headers

Move symbolic argument padding into flow_argument_coordinates.hpp, first-order inclusion evidence into native_flow_chart.hpp and the shared graded residual declaration into series_flow_evidence.hpp. Preserve namespaces and implementation bodies, update consumers and remove superseded headers. No test logic changes. Part of the unpublished R4 batch.

## 2026-12-24 — R4d: consolidate local metadata and output compression

Move the unchanged local step metadata contract and scalar output compression helper into native_parameter_step.hpp. Update production and test includes and remove superseded headers. Their final placement in the composition infrastructure will be considered in R6. No numerical or test logic changes. R4a–R4d constitute one batch; qualification at the batch tip, without a local build.

## 2026-12-24 — R5a: isolate validated request construction

Move request constructors, accessors and validation to validated_integration_request.cpp. Preserve the shared timed equation projection as one inline helper in flow_argument_coordinates.hpp, explicitly qualified at all existing call sites. Register the source in CMake. No numerical or test logic changes; prepare within the R5 batch.

## 2026-12-24 — R5b: relocate dispatch, configuration and legacy adapters

Place common dispatch and affine configuration in integrator_base.cpp; method-specific legacy adapters and writers in their owning translation units. Preserve the existing timed retry templates in one internal timed_step.hpp shared by ordinary and affine paths. No change to numerical semantics or tests; unpublished R5 increment.

## 2026-12-24 — R5c: isolate the common numerical transaction

Move IntegratorBase::_numerical_producer and _accept_numerical_producer to validated_numerical_step.cpp. Retain the single shared prepared interval composition implementation in the existing orchestration unit, with an internal declaration in numerical_producer.hpp. Preserve generation, certification, compression, retry, completion and all defaults. R4 phase tip passed all five workflows. No local build; publish only with the full R5 batch.

## 2026-12-24 — R5d: isolate affine orchestration and physical completion

Move the existing affine flow entry points, affine solver dispatch, native and explicit bounding/endpoint orchestration, physical reconstruction and stationary restoration, frame transition, and fresh affine evidence into affine_step_integrator.cpp. Retain the non-affine conditioned and interval request paths and shared prepared interval composition in validated_step_integrator.cpp. Introduce a private step_orchestration.hpp boundary for the shared composition, conditioning, clocked inclusion adapter and physical reconstruction helpers; retain one body of each operation, moving only namespace linkage and declaration defaults. Register the new source in CMake. No intended numerical, public API, dependency, policy or test changes. Source-level extraction checked against the parent; no local build. R5a–R5d form one batch, with qualification at the published tip. R4 exact-SHA e11ee8a passed Ubuntu, macOS, Windows, Coverage and Sanitizers before R5 publication.

## 2026-12-24 — R6a: Separate native numerical proof and covering transaction

Extract the existing typed trial, proof/feedback contracts, covering certification, retry/restart orchestration and covering reduction into native_parameter_certification.hpp. Preserve bodies and all default arguments. Keep native_parameter_step.hpp as the existing consumer entry point. No numerical, test or public API changes. R5 CI pending at preparation; no local build.

## 2026-12-24 — R6b: Separate native composition and output compression from completion

Move the existing native step maps, symbolic composition declarations, additive branches and scoped corrections, fresh evidence, additive map assembly and output compression into native_parameter_composition.hpp. Keep metadata validation, bounds materialization, final assembly, and IntegratorBase::_certify_native_function in native_parameter_step.hpp. The latter includes the composition header, which includes the certification header; all implementation bodies remain identical. No new arithmetic, duplicated helpers, test changes or public API changes. No local build.

## 2026-12-24 — R6c: Separate prepared numerical requests from producer type erasure

Move the existing affine numerical context, checked factory projection, fixed and prepared numerical requests and native initial map/domain helpers into numerical_request.hpp. Numerical producer retains candidate, certificate, type erasure, paired proposals and the test-access boundary; include the request header for compatibility. No request-validation, method, test or public API changes. R6a–R6c are a single unpublished batch until R5 qualifies, then qualify the final R6 tip. P2 and early DP53/MP53 checkpoint unchanged. No local build.

## 2026-12-24 — R7a: audit orchestration translation-unit includes

Remove copied unused profiling, timed-step and standard-library includes from the three R5 orchestration units; explicitly include the standard-library facilities used by each. Preserve all non-include source text, public interfaces, numerical and test logic. No local build. Prepare on the R6 tip without moving main; publish only in the R7 batch after R6 qualification.

## 2026-12-24 — R7b: make new private header dependencies explicit

Declare standard dependencies in the new native transaction, request and producer headers; remove unused map/any imports where appropriate and redundant direct bounder/partition imports in composition. Give the clocked inclusion/orchestration boundary direct multifunction, preconditioning and validated-step imports rather than the ordinary integrator umbrella. Keep compatibility entry points and numerical bodies unchanged. Source comparison excludes only include directives and blank lines; no local compilation. Prepare in the R7 batch.

## 2026-12-24 — R7c: final source inventory and standalone header build gate

Audit the repository tree against the existing CMake manifests: all 31 production translation units, 23 C++ test executables and 10 benchmarks are registered exactly once, with no missing or stale entries. Preserve those lists. Introduce the opt-in compile-only integration_header_checks object target under tests, generating a distinct translation unit for each public and private header (34 public, 24 private at preparation), including each header twice and disabling unity builds and precompiled headers for the audit. Do not link the objects into the library, change existing tests, or duplicate numerical code. Run the new target once in the existing Ubuntu x86 Clang Debug matrix job, with bounded parallelism, not in every CI configuration or an additional workflow. No local Ariadne compilation: actual standalone-header checks and the five existing workflow conclusions are mandatory before qualification. R7a–R7c form the final structural batch. No functional precision migration or benchmark execution; P2 and the early DP53/MP53 checkpoint remain open.

## 2026-12-24 — P2: share prepared producer acceptance across native precisions

Resume functional precision work on the R7 tip. Factor the actual DP erased candidate certification, assembly and common transaction invocation into a Raw-parametric IntegratorBase::_accept_prepared_producer boundary, preserving the existing pre/post assembly controller observations, compression source, retry/restart hooks and initial producer settings. Borrow the producer holder rather than the current pointee so that replacement during a controller restart remains visible. Reuse this production boundary in both native MP Picard regression paths (prescribed first step on inherited geometry and adaptive continuation) at MP53/128/256; preserve existing native proof and analytic enclosure assertions. Existing generation adapter and common materialization remain unchanged. No public API syntax decision yet; public MP dispatch and policy migration remain open. No local full build or benchmark; publish only after R7 qualification. Ordinary DP existence bounding remains transitional pending P3.

## 2026-12-24 — P2: explicit native MP step dispatch (API prototype)

Introduce a provisional C++ step_native(request, FloatMP tolerance) entry on IntegratorBase, selecting the existing typed producer via a virtual capability, initially implemented by both Picard solvers. It enters the common dispatch/bounding scope and uses the same prepared generation and acceptance transaction as DP. No duplicated covering, retry, certification or materialization driver. Require the existing matching MP factory; reject unsupported policies and producers, and nonpositive/nonfinite tolerance. Keep existing step and Python interface unchanged; final public syntax and full policy parity remain open. Extend existing MP53/128/256 test with public fresh timed parameterized steps, adaptive continuation, analytic fibres and invalid native tolerance/bit count. No local build; prepared only pending qualification of the preceding increment. P3 native ordinary existence bounding and early benchmark remain open.

## 2026-12-24 — P2 early DP53/MP53 benchmark harness

Prepare a paired prescribed-duration polynomial Taylor Picard checkpoint on x'=p*x. Compare the same common acceptance path, fixed orders, exact tolerance 1/8, trivial sweepers and 53-bit significands. Alternate timing order, warm up, collect nine samples of sixteen calls, report median time and endpoint remainder; verify analytic corner fibres and precision outside timing. The DP qualification switch is intentionally internal/transitional. No measurements or claims of performance yet; ordinary existence bounding remains transitional DP. Do not execute before public native path qualification; full P8 and additional precision/solver cases remain mandatory. No production or functional test change.

## 2026-12-24 — User-local baseline and longer native precision checkpoint

All performance benchmarks are executed by the user locally; CI may compile but must never execute or upload measurements. Abandon unpublished CI proposal 14e0a23; do not merge or cherry-pick it. Original local Taylor Picard baseline: DP 343.252625 us, MP 540.2708125 us, ratio 1.5739743068243106, nine samples of sixteen calls. DP error 0.000000019651372031692662 and MP exact fraction 5939262759991513/302231454903657293676544 round to the same 17-digit decimal. Local CPU/compiler/SHA not supplied. Preserve the baseline scenario and add a separate 32-step coupled polynomial trajectory (x'=p*x, y'=2*p*y+x^2, z'=3*p*z+x*y; constant p), h=1/32, horizon 1, three state coordinates and one persistent parameter, fixed temporal order four, matched graded threshold sweepers (cap 8, threshold 2^-40), exact tolerance 1/8, nine alternating samples of four complete trajectories. Retain the actual endpoint model and inherited geometry at every continuation; refuse shorter steps so paired timings have identical grids. Verify the closed-form endpoint on all 16 corners at native precision outside timing. Report per-step and whole-trajectory medians, ratio and final endpoint error in scientific decimal notation for both precisions using existing native numeric formatters (17 digits at 53 bits, precision-derived for MP); no value narrowing to double. Baseline remains nine samples of sixteen single steps with trivial sweepers. No algorithm, production tests, CMake or workflow changes. No local build or execution by assistant; ordinary existence bounding remains transitional DP. Repeat both scenarios locally after P3.

## 2026-12-24 — P3a: shared Euler contraction kernel and native MP fixed proof capability

Start P3 from the published extended benchmark. User-local measured single step DP 321.71875 us, MP 525.690125 us (1.6340052452646916x); coupled 32-step trajectory DP 96825.98975 us, MP 196040.198 us (2.0246650564189044x). Preserve both workloads and their raw CSV in the master; repeat only on the user's machine after P3. Replace the former DP-only Euler tube formula/expansion/refinement with a Raw-parametric native rectangle kernel, called by the existing DP adaptive and fixed proof paths and the new MP fixed proof capability. Explicitly allocate vector arguments and images at the selected precision, embed exact chart and time endpoints outward, and retain the last certified tube if a refinement fails nesting. MP input state/parameter rectangles, field values, Jacobian norm, Lipschitz decision and output stay native; unsupported legacy bounders reject the new capability. Existing DP duration selection/Lipschitz cap remains unchanged in this increment; reconcile the cap and finish native policy configuration subsequently. Tests add fixed-duration timed constant-velocity proofs at MP53/128/256 with sub-DP offsets at higher precision, exact enclosure comparisons, precision mismatch and rejected duration; retain all DP tests. Picard still calls the transitional DP bounder until P3b connects native candidate seeds and leaf observations; no assertion of full P3 parity or benchmark comparability yet. No public step API change, new dependency or workflow change. No local full C++ build or performance measurement by assistant.

## 2026-12-24 — P3b: retain native Picard existence evidence

Prepare on published P3a without advancing main. Store global existence rectangles in the actual model RangeType. Ordinary MP Taylor Picard obtains its global seed and leaf proof through the new native fixed-duration bounder capability; local proof receives the original native carried state/parameter rectangles, not their outward DP Taylor evaluation subdomain. Seed constants, retained enclosure and induction stay native. Keep the existing DP bounder adapter for compatibility and share strict first-order supplied-tube inclusion arithmetic across precisions. During migration, supplied DP hard boundaries are compared by exact stored endpoints, never widened to authorize a proof. Unsupported MP bounders reject rather than fall back to DP. Extend the existing sub-DP carried-observation regression to compare retained ordinary Picard existence proof with the direct native bounder result, preserving analytic and graded checks. P3a Ubuntu and macOS Debug C++ tests failed after successful compilation; logs/annotations unavailable through the connector. Do not claim a diagnosis or qualification: address the failing tests before phase publication. Existing public MP dispatch and other policies still have transitional DP configuration and reporting boundaries; P3 is not complete. No local full build, benchmark or workflow changes. User-local benchmark cases unchanged. Batch publication only at P3 completion; update the master on this prepared commit.

## 2026-12-24 — P3 fix: require exact projections only for implicit initial geometry

User supplied the two failing C++ cases from P3a: coordinated_affine_timed_solvers (Exponential flow exceeds the supplied state bound) and common_external_patch_factory (Common numerical producer requires an exact initial projection). The latter exception is thrown by checked_native_factory_projection. Inspection establishes that the transaction checks a freshly constructed local projection even when PreparedNumericalStep::fixed discards it in favor of a carried or independent prepared map. Arbitrary local box scaling can have a nonzero rounding remainder. Keep the existing representation/domain/size checks for external factories, including rejection of incompatible MP factories in DP dispatch, but apply the zero-error requirement only when the implicit projection is actually used. Do not substitute any map or relax the proof of implicit geometry. The existing external-factory matrix and its incompatible-factory checks are unchanged. This corrects an unconditional unused-projection check; whether it resolves the observed failure remains to be verified. Exponential failure is separate and still under investigation. Prepared after P3b; main remains at P3a, no local build or workflow changes.

## 2026-12-24 — P3: retain the approved tighter Euler refinement policy

User approved formally valid tighter enclosures, including renaming misleading variables. Abandon the previous proposal to restore historical radius padding in refinement. Keep P3a's effective operations and shared native kernel. Express zero radius padding literally instead of using one as a sentinel; distinguish radius padding from velocity scaling. A self-enclosing trial must be established before refinement, and the nested-refinement guard retains the last certified enclosure. New exact non-point constant-velocity regression requires [1,17/8] rather than the historical [1/2,21/8] in DP and MP53/128/256. No claim that all problems give a tighter result or accept the same duration. No change to numerical policy relative to P3a, existing tests, or workflows. The Exponential affine regression remains open: distinguish an internal existence tube from an external state constraint, preserve the independent residual theorem and the outer hard constraint, and audit Posterior and common dispatch consistently. Prepared on 62fd5cc; main unchanged; not locally built or qualified.

## 2026-12-24 — P3: distinguish certified existence tubes from hard state constraints

The narrower Euler enclosure approved in 25b8316 remains unchanged. Introduce a shared internal certified-equation-tube attachment and state-constraint query on the request and its fixed view. Legacy timed and conditioned affine preparation and common prepared affine bounding retain the computed existence rectangle without representing it as an external hard output constraint. Exponential and Posterior have independent solution/error certificates: their output range need not fit an unrelated Euler tube, but must fit a caller-imposed state bound. Initial geometry checks, residual certification, exact duration and outer physical-bound checks remain. Other methods may use the computed tube for their own existence or derivative theorems; no blanket relaxation of their contracts or inclusion requests. Common optional compression honors hard constraints. New provenance test exercises both independently certified methods and both dispatch paths, analytic endpoint inclusion, rejection of a too-small external constraint, and rejection of relabelling a user bound. Original failing suites unchanged. Remaining audit of bound origins, other producers and native arithmetic pending. No claim of regression resolution before compilation/testing. No workflow or benchmark changes. Prepared on 25b8316; main not advanced.

## 2026-12-24 — P3: one native Euler Lipschitz duration cap

Prepare a shared Raw-parametric cap for DP fixed/adaptive and MP fixed-duration proofs. Use the complete argument Jacobian norm, accumulate row magnitudes upward, divide the tolerance by the norm downward, compare the exact dyadic duration with the resulting native cap, and handle zero norm without division. State/time/parameter axes are assembled according to the actual field arity. Nonfinite Jacobian/arguments or an unrepresentably small cap reject the proof; DP adaptive rejects a nonpositive cap before contraction. The existing LipschitzTolerance attribute remains ExactDouble and is embedded outward at the selected precision; arbitrary native tolerance configuration and other P3 boundaries remain open. No duplication of the contraction kernel or change to approved tight refinement. Add fixed/adaptive boundary checks, zero Jacobian, and MP53/128/256 near-threshold checks with sub-DP parameter offsets at higher precision. Tests not yet run.

Add a P3 qualification checkpoint comparing the actual historical EulerBounder at 21856dc against the qualified P3 tip at DP53 on identical inputs and duration proposals; report both successes and failures, matched-duration component widths/volume, accepted duration, field evaluations/expansions/refinement/retries and elapsed time. Include analytic constant velocity and linear cases, coupled linear/polynomial cases, Van der Pol, Lotka-Volterra, Lorenz and timed uncertain-parameter cases over multiple box sizes and caps. Add native MP53/128/256 measurements as separate precision comparisons. Macrobenchmark seven validated integrators on equal workloads and budgets, measuring completion, certified error, step counts, retries, reach/endpoint widths and total time; distinguish other P3 code changes from the isolated bounder comparison. Use actual historical checkout and identical harness source/settings, not a historical policy added to production. If instrumentation is unavailable on the historical version, use equivalent benchmark-only instrumentation or mark the metric unavailable. All measurements user-local Release, no CI execution/uploads; retain existing Picard benchmark scenarios. Benchmark harness and measurements still pending; qualify functional P3 and compare before P4 publication. Prepared on 21f08c0, no main advance, no build or benchmark execution by assistant.

## 2026-12-24 — P3: exact Euler Lipschitz configuration

Continue the agreed P3 scope without imposing a universal Euler cap. Retain the legacy LipschitzTolerance constructor and add the provisional named EulerBounder::with_exact_lipschitz_tolerance factory accepting an exact Dyadic configuration. The common cap uses this configuration exclusively, embedded downward at each selected precision; no implicit MP-to-DP conversion of the configured budget. The inherited ExactDouble attribute remains for compatibility with BounderBase and other derived bounders; their native migration remains open. Handle positive exact budgets that underflow at working precision as an unproved positive cap for nonzero Jacobian norm, preserve the zero-norm case, and avoid constructing a dyadic from an infinite division result. Add MP128/256 configuration perturbation tests around 1/2, clone preservation, native acceptance at the shifted threshold and conservative DP rejection. No changes to proof kernels, user constraints, existing tests, benchmark cases or workflows. This is one Euler configuration increment, not full native maximum-error, minimum-step, supplied-enclosure or all-method tolerance parity. Prepared on 3ad024d; no main advance; no compilation or test execution. Both previous P3a regressions remain pending qualification.

## 2026-12-24 — P3: native Picard selection and exact constraint comparisons

Prepare the next P3 increment while the five workflows at the intermediate published tip 0b5014e are running. Share direct concrete-model radius extraction and strict previous-enclosure order selection between the DP and MP ordinary Taylor Picard producers. Share graded refinement selection on the represented native radii, using the exact dyadic relative-improvement inequality instead of the transitional type-erased/approximate DP quotient; preserve mandatory updates, minimum order, maximum refinement iterations and inclusive improvement threshold. The legacy flow_step entry points are not changed in this increment; full parity and legacy removal remain open. Compare supplied DP boundary endpoints with native observations via exact dyadic representations in the native fixed-bound and graded invariant-tube checks, without changing proof geometry or widening a caller constraint. Add common decision-boundary tests at DP53/MP53/128/256 with strict order equality, inclusive refinement equality, sub-DP offsets and mixed-bit-count rejection. Keep existing end-to-end recurrence, acceptance, feedback and covering tests intact. The common trial driver already owns typed acceptance, feedback, retry and reduction; do not duplicate it. Remaining work includes native supplied-bound representation, minimum duration/configuration and all-method precision migration, common controller/completion and the D24 benchmark harness. No workflow or benchmark execution changes; no local build or qualification claimed. Prepared on 0b5014e; do not advance main pending qualification and the next batch gate.

## 2026-12-24 — P3 fix: isolate zero-Jacobian cap from interval dependency

User supplied the two failed native_lipschitz_cap cases (verbosity variants), both at test_bounder.cpp:322, on the published tip 0b5014e. The failing assertion used x-x+1 on [1,2], h=1/2. A mathematically constant function has zero Jacobian but its unsimplified interval evaluation may still depend on the input enclosure; a nonrestrictive Lipschitz cap does not guarantee that the finite Euler expansion schedule succeeds. Keep the half-unit duration and exact zero-Jacobian case using a literal constant function, requiring the exact reach rectangle [1,2.5] in DP and MP53/128/256. Retain the unsimplified dependency case at h=1/8 and require containment of the analytic reach [1,2.125] in all four arithmetic configurations. Preserve the threshold tests and all other original cases. No production policy or proof changes. This is a test-design diagnosis from the supplied failing assertion and source audit, not an experimentally confirmed fix. Prepared on 4430b67; no build/test execution or main update.

## 2026-12-24 — D24: matched historical and current Euler and trajectory benchmarks

Two opt-in benchmark executables implement the user-local comparison. `benchmark_euler_bounding` exercises eight vector fields, three initial radii and four caps, with matched DP53 fixed/adaptive trials (192 rows per checkout) and MP53/128/256 fixed trials when the native MP bounder is available (288 additional rows). It records status, actual duration, component widths, volume, median time and existing Euler outcome counters. `benchmark_p3_integrators` compares all seven actual common numerical producers in DP53, with identical configured local tolerance 1e-8, static unsplit geometry, ten workloads, two horizons and cap 1/32 (140 rows per checkout). It retains carried maps across steps, reports partial trajectories explicitly and checks analytic constant/linear cases independently. The whole-version trajectory comparison does not isolate the Euler policy from other intervening changes. Reported carried errors are not local acceptance budgets. Existing profile counters are collected separately from timing; field evaluation/expansion/refinement counts and all-producer retries are marked NA where unavailable, not inferred. No modifications to CI workflows or execution of benchmarks in CI.

### User-local matched comparison

Use the same compiler, build type, machine, thread configuration and benchmark sources on the qualified current checkout and historical commit `21856dc3b1bbf28e476d1e81f532ab45ce4071d6`. The latter uses its original dependency gitlinks and production implementation; do not transplant current numerical code or change its padding policy. In a separate worktree, copy only the two benchmark sources and register only the two targets. From the current repository root:

```sh
current=$(pwd)
old="$current/../integration-d24-historical"
git worktree add --detach "$old" 21856dc3b1bbf28e476d1e81f532ab45ce4071d6
git -C "$old" submodule update --init --recursive
cp benchmarks/benchmark_euler_bounding.cpp benchmarks/benchmark_p3_integrators.cpp "$old/benchmarks/"
python3 - "$old/benchmarks/CMakeLists.txt" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
anchor = "    benchmark_picard_native_precision\n"
assert s.count(anchor) == 1
p.write_text(s.replace(anchor, anchor + "    benchmark_euler_bounding\n    benchmark_p3_integrators\n"))
PY
cmake -S "$current" -B "$current/build-d24" -DCMAKE_BUILD_TYPE=Release
cmake -S "$old" -B "$old/build-d24" -DCMAKE_BUILD_TYPE=Release
cmake --build "$current/build-d24" --target benchmark_euler_bounding benchmark_p3_integrators --parallel
cmake --build "$old/build-d24" --target benchmark_euler_bounding benchmark_p3_integrators --parallel
"$old/build-d24/benchmarks/benchmark_euler_bounding" > d24_euler_old.csv
"$current/build-d24/benchmarks/benchmark_euler_bounding" > d24_euler_new.csv
"$old/build-d24/benchmarks/benchmark_p3_integrators" > d24_integrators_old.csv
"$current/build-d24/benchmarks/benchmark_p3_integrators" > d24_integrators_new.csv
```

Match fixed rows by case/requested duration and compare widths and volume only for accepted proofs at the same duration. Adaptive rows additionally compare actual accepted duration and failure rate; unequal-duration widths are not a direct tightness comparison. Compare trajectory time/width/error only over matched completed horizons, and report failures, step counts, shortened steps and partial coverage separately. MP rows are a current-implementation precision comparison, not historical MP data. Do not claim that the source-level audit substitutes for a build: the harness has not been compiled or run in this preparation. The missing fine-grained counters remain a D24 qualification gap. Record the four CSVs and environment before P4; preserve the earlier Picard precision checkpoint unchanged.


### P3 — Preserve native error precision throughout the common transaction (2026-12-24)

The shared covering driver now binds the actual arithmetic precision from the initial local budget, or from the first typed proof when no budget is supplied. Subsequent local evidence, including evidence from rejected proposals, must retain that precision; removing a budget does not reset it. Completion restart plans cannot supply a different precision. Carried error envelopes are checked for valid radii and matching precision without treating their radii as local acceptance budgets. These checks are independent of method and partition policy. New MP128/MP256 negative tests exercise incompatible restart budgets, initially untoleranced trials, removal of a budget, alternative proposals and mismatched carried evidence. Existing same-precision restart regression remains unchanged. This increment does not yet anchor the precision of untoleranced candidate generation before the first proof or validate the precision of all assembled map operands; these remain P3 work. Prepared on the existing unpublished P3 chain; build and tests pending phase qualification. No CI or benchmark changes.


### P3 — Exact dyadic Euler retry durations (2026-12-24)

Adaptive Euler retains the historical alternating three-quarter/half retry ladder but no longer round-trips the proposed duration through double. The retry floor is compared as an exact dyadic embedding of the existing configuration, and the diagnostic prints the new duration. The existence proof and Lipschitz cap are unchanged. The regression uses x-x+1 on [1,2], with initial caps 1/2 +/- 2^-80, checks that the initial fixed proof fails, independently finds the first certified duration by fixed proofs on the exact ladder, and requires identical exact adaptive duration and enclosure plus analytic tube containment. Both logging variants exercise the regression. This is precision-neutral duration bookkeeping, not a new MP adaptive bounder API. No CI or benchmark changes. Prepared on the existing P3 chain; compile and test pending.


### P3 — Bind assembled MP maps and fresh replay evidence to certified precision (2026-12-24)

Common certified assembly validates every typed MP leaf envelope and checks the concrete assembled endpoint and reach maps against that precision before range materialization. Optional fresh point maps, correction, interval composition operands and compression policy must use the same actual MP bit count. The legacy DP patch representation contract is unchanged. Extend the existing real Picard producer/assembly regression in MP53/128/256 with uniformly wrong output maps, wrong fresh correction, wrong fresh point and wrong replay operand; keep the positive assembly and continuation checks. This is a shared boundary check, not a new method or proof. Prepared on the existing unpublished P3 chain; compile/test pending. Candidate generation prior to the first proof and full completion precision remain outstanding. No CI or benchmark changes.


### P3 — D24 benchmark Clang range-loop build fix (2026-12-24)

User supplied Clang 16 Release diagnostics for both D24 benchmark executables: `-Werror,-Wrange-loop-construct` rejects copying the nontrivial Dyadic `StepSizeType` loop variables `horizon` and `cap`. Bind both by const reference to their initializer-list elements. No change to workloads, lifetimes, numerical settings or benchmark execution. No workflow edits; build qualification pending.


### P3 — Select MP transaction precision before generation (2026-12-24)

The common trial now accepts an explicit selected precision independently of the optional local error budget. An MP trial must resolve its bit count before candidate generation, either from the selection or the initial budget; incompatible selection/budget is rejected before the first generator call. Every MP candidate's concrete splitting map must match the selected precision before geometry or proof work, even after an inconclusive proof. The member transaction resolves the current native tolerance and carried request map consistently. Untoleranced low-level trials explicitly select precision; the existing public MP API still requires a positive native tolerance, and prepared affine/symbolic MP policies remain outside this increment. Update synthetic MP restart fixtures to use actual MP splitting maps, keeping their prior feedback and restart assertions, and add negative/positive pre-generation regression tests. DP legacy representations unchanged. No benchmark or workflow changes. Prepared on the current published P3 fix; compile and test pending.


### P3 — Check completed native MP maps and enclosures against the proof (2026-12-24)

Move the post-completion precision invariant to the shared certified assembly transaction, after a successful completion callback and before committing the tentative result. Validate every concrete reach/endpoint map and both native enclosure boxes against the original leaf evidence precision and preserve the original state dimension. The precision no longer depends on a nonempty endpoint box; no range is recomputed for the map checks. Reuse the same concrete-map check at assembly and completion; remove the previous member-only box-precision check, keeping its duration, chart and suffix validation. DP legacy representation unchanged. Extend real Picard MP53/128/256 transaction tests with a malformed completion replacing all maps while retaining original-precision boxes and another replacing only the boxes. Preserve the successful fresh completion and continuation checks. Narrow the earlier wrong-map fixture to the actual physical state dimension. Prepared on the existing unpublished P3 chain; compile/test pending. No CI changes or benchmark execution.


### P3 — Validate native Picard induction operands before arithmetic (2026-12-24)

The P3 decision audit found that the common finite/graded Picard propagation checked the precision of the resulting state hull but did not check all operands before arithmetic: a mismatched solution rectangle, elapsed bound, input radius, defect model or native parameter could enter mixed-precision evaluation. Validate these before hull/Jacobian/propagation arithmetic and check the returned Jacobian and defect radii. Keep nonfinite numerical evidence inconclusive; precision and dimension mismatches are explicit programming/configuration errors. The shared recurrence and directed rounding are unchanged. Add MP128/256 regressions for a valid polynomial propagation and five mixed-precision operand cases. The native supplied external tube remains a separate unresolved P3 contract; this audit does not claim that migration is finished. Prepared on the existing unpublished P3 chain; compile/test pending. No benchmark or workflow changes.


### P3 — Native supplied flow tube at the internal proof boundary (2026-12-24)

SeriesFlowChart now retains an optional native MP admissible state tube independently of the unchanged DP function chart. The MP tube and legacy DP tube are mutually exclusive. Validate actual bit count, dimension and finite ordered bounds. Both Picard variants share the supplied seed adapter; MP Euler fallback and graded invariant-tube checks use the same hard-constraint containment helper, retaining the exact legacy DP limit when using its compatibility embedding. DP proof paths explicitly reject an MP-only tube. MP128/256 tests distinguish supplied endpoints around the strict inclusion threshold 1/16 +/- 2^-80 with a steep clock field (Euler cap rejected) and graded invariant-tube equality versus a sub-binary64 tightening; test wrong precision, ambiguous tube and wrong arithmetic path. This increment adds the internal representation only; public ValidatedIntegrationRequest and FixedNumericalRequest plumbing is still required. No claim of full supplied-bound parity yet. Prepared on the existing unpublished P3 chain; compile/test pending. No benchmark or workflow changes.


### P3 — Transport native supplied tubes through ordinary equation requests (2026-12-24)

Add a provisional copy-builder with_native_mp_bounding_box on ValidatedIntegrationRequest, preserving the chart, metadata and inherited geometry and making the duration prescribed just as legacy bounded constructors do. The native box remains distinct from the DP compatibility accessor, is a caller constraint, and is validated for dimension, finite ordered endpoints and uniform actual precision. Reject mixed DP/MP bounds and unsupported nonordinary preparation; reject MP-only constraints in DP dispatch and check bit count against the native tolerance before dispatch. FixedNumericalRequest borrows the native constraint and the shared ordinary additive producer forwards it into SeriesFlowChart, without conversion. Internal DP certified-tube access cannot overwrite it. Extend real MP53/128/256 public Picard and graded Picard tests with fresh and carried prescribed steps, fixed request transport, DP rejection and inconsistent tolerance precision. This is a provisional request syntax, not the final public precision API; other methods/policies and Python bindings are not qualified here. Prepared, unpublished, build/test pending. No benchmark or workflow changes.


### P3 — Share standalone adaptive Euler bounding between DP and MP (2026-12-24)

Extract the existing exact adaptive Euler duration ladder into one Raw-parametric operation, using the common native Lipschitz cap and contraction/refinement kernel. The DP adapter embeds the DP domain and converts only the final DP vector to its existing box result. Native MP compute_mp on the bounder interface and handle retains MP state/parameter intervals and returns the exact selected dyadic duration and native enclosure; unsupported custom bounders explicitly reject the operation. The retry floor retains its existing exact dyadic embedding of MinimumStepSize. No adaptive bounder is inserted into the integration producer: the producer still requests fixed proofs and the common integration transaction alone selects its retries. Add MP53/128/256 regressions for a parameter-dependent Lipschitz cap, independent fixed proof equivalence, analytic containment, handle forwarding and incompatible bit count rejection in both logging variants. No new benchmark runs or workflow changes; prepared, build/test pending.


### P3 — Exact native Euler retry-floor configuration (2026-12-24)

Retain the minimum retry duration as an exact Dyadic, independently of native floating precision. The legacy constructor embeds its MinimumStepSize unchanged; provisional with_exact_configuration accepts both exact Lipschitz budget and positive finite exact retry floor. DP and MP standalone adapters pass the same stored floor to the existing common adaptive kernel; cloning and handle forwarding retain it. Fixed proof and successful initial proposals remain exempt from the retry floor, preserving historical behavior. Add regression using the dependent field x-x+1 and the first accepted retry, comparing exact equality and +/- 2^-80 boundaries in DP and MP53/128/256; check clone/handle behavior and fixed-duration exemption. No producer-level retry loop or changes to its existing duration configuration. Prepared on the current unpublished P3 chain; compile/test pending. No benchmark or workflow changes.


### P3 — Correct autonomous Euler regression overloads (2026-12-24)

User supplied macOS Debug test_bounder diagnostics at published batch tip 31ddd2f: four errors in exact_adaptive_euler_duration and exact_euler_retry_floor across both logging variants. The autonomous one-argument field x-x+1 was passed to the explicit-time compute overload, whose precondition requires a clock argument. Replace all six affected DP adaptive calls with the autonomous parameter-domain overload, consistent with the fixed proof's explicit-time=false and the MP calls. Retain all fields, bounds, exact thresholds, expected retries, clone checks and assertions; no numerical implementation, workflow or benchmark change. Build/test qualification pending.


### P3 — Fix GCC shadow warning in native completion regression (2026-12-24)

User supplied GCC 13 ARM Debug diagnostic at test_native_parameter_step.cpp: the mutable malformed fresh-evidence fixture shadows the later completion lambda parameter under -Werror=shadow. Rename the fixture to mutated_evidence and update its references, preserving the fresh member accesses and successful completion callback. No changes to test scenarios, assertions, production code, compiler flags or workflows. Build/test qualification pending.


### P3 — Fix MSVC precision metadata narrowing in Euler benchmark (2026-12-24)

User supplied Windows Release C4267/C2220 at benchmark_euler_bounding.cpp:225: MultiplePrecision::bits() returns size_t but the shared measurement function accepts unsigned. Use std::size_t for the reporting parameter, preserving its full width and the existing CSV output, precision configuration and workloads. No explicit narrowing cast, numerical changes, warning suppression, workflow edits or benchmark execution. Build/test qualification pending.


### P3 — Remove global test alias collisions with MSVC template instantiation (2026-12-24)

User supplied Windows Debug C4459/C2220 diagnostics: anonymous-namespace aliases X and Model in test_native_parameter_step.cpp hide/collide with declarations in geometry/box.hpp and native_parameter_step.hpp at template instantiation. Rename the two test aliases and all their token references to NativeParameterTestDPBounds and NativeParameterTestDPModel, respectively. Verified exact inverse substitution against the prior source, with no change to aliased types, assertions, test cases or numerical code. Fix the source of the collision rather than changing downstream geometry or disabling warnings. No workflow or benchmark changes. Build/test qualification pending.


### P3 — Exact additional retry floor in the common integration transaction (2026-12-24)

Resume functional preparation after all five workflows passed on 837b57b. Retain an optional exact StepSizeType additional retry floor in IntegratorBase, independent of method and arithmetic, combining it with (never lowering) the existing producer/affine minimum. The common typed transaction resolves the floor for DP and MP; the coordinated DP restart boundary uses the same effective floor before requesting a restart. Validate finite positive durations in the common driver, preserve initial and prescribed step semantics, and retain the configuration across cloning. Keep configuration internal (test access) until P7 chooses the public API; no legacy dispatch or per-method retry configuration change. New common member-transaction tests isolate exact threshold equality and +/- 2^-80 in DP and MP53/128/256 with native identity maps, clone retention, initial/prescribed exemption, reset and invalid floor rejection. These are orchestration regressions, not additional integrator qualification. Prepared on the qualified tip; build/test pending. No workflow or benchmark changes.


### P3/D24 — Complete Euler work counters and native adaptive benchmark coverage (2026-12-24)

Count direct field evaluations (excluding Jacobians), expansion attempts and refinement attempts at the shared Raw-parametric kernel; append events to preserve existing indices. Record counts only through the existing optional thread-local profile and keep the profiled reference invocation outside the timing loop. Report real counts for current builds and NA if the historical checkout lacks the new enum members; preserve CSV column order and workloads. Include standalone MP adaptive rows at 53/128/256 bits when the API is present, with the same verification and timing protocol as DP. Add DP and MP constant-field work-count/equivalence regressions and a known DP contraction-rejection count test in both logging variants. No change to numerical decisions, retry policy, workflow or benchmark execution. Historical/current compilation and local measurements remain pending. Prepared on the current unpublished P3 chain.


### P3 — Validate Picard initial and global error operands (2026-12-24)

The native decision audit found additional arithmetic boundaries outside the shared Picard induction: Taylor Picard's initial radius subtraction and final minimum with a global error certificate, and graded Picard's invariant-tube inflation. Share represented-interval validation with the existing propagation kernel; verify actual precision and dimensions before arithmetic. Reject malformed global error vectors (wrong length, precision, negative or nonfinite radius) before tightening the leaf error. Reject mixed-precision graded trial radii before tube inflation. Extend MP128/256 native observation tests with malformed global error and graded trial fixtures while preserving the original positive analytic containment and native bound equivalence assertions. No recurrence, tolerance policy, DP chart representation, benchmark or workflow changes. Prepared on the existing unpublished P3 chain; compile/test pending.


### P3 — Exact temporal availability at completion restart boundary (2026-12-24)

Unify shorter-duration validation and temporal budget checks in the common typed driver. Completion policy availability now also requires current duration strictly above the exact retry floor, rather than reporting availability at or below it. A policy may choose any valid shorter dyadic duration, not only half; same-duration retuning remains independent of the temporal retry budget. Reject nonfinite restart durations explicitly. Add DP and MP53/128/256 regressions for sub-binary64 floor offsets, equality, below-floor initial proposals, non-halving restart, illegal shorter plans and exhausted-budget same-duration retuning. No numerical recurrence, controller allocation, workflow or benchmark execution changes. Prepared, compile/test pending.


### P3 — Final decision audit: validate operands before native assembly (2026-12-24)

Review of the prepared P3 chain identified that direct MP assembly validated certificate precision only after calling the producer. Move envelope and candidate-map precision validation before that call and include carried error envelopes. Preserve post-assembly map/fresh evidence checks. Add a direct-call regression with malformed carried precision requiring zero assembly invocations. Review native error acceptance/feedback/reduction, Picard order and refinement, Euler bounding and supplied tubes, native geometry scores, selected precision, materialization/completion and exact retry contracts. DP function charts and explicitly outward compatibility/reporting views are retained; unsupported MP affine/symbolic/controller and other numerical methods remain P4–P6, public API P7. Static P3 decision audit complete for the currently supported ordinary MP path; phase qualification and local D24/D22 measurements remain open. No benchmark execution or workflow edits.


### P3 qualification — Explicit Boolean conversion in restart regression (2026-12-24)

User supplied macOS Clang Debug build failure at test_native_parameter_step.cpp:2992: Testing's equality template receives bool and Ariadne::Boolean and cannot resolve operator==. Convert the exact dyadic comparison `floor < h` explicitly to bool before passing it to EXPECT_EQUAL; preserve both operands, threshold scenarios, and all other assertions. The prior conditional expressions already use contextual Boolean conversion. Exact inverse substitution verifies that the test source differs by this single expression. No production, dependency, warning flag, workflow or benchmark change. Publish repair-only fix directly on main; qualification pending.


### P3 qualification — Synchronize profiling label regression (2026-12-24)

User supplied Clang 16 build failure at test_preconditioned_integrator.cpp:428: the exhaustive expected label array had 38 entries while D24 appended three Euler events. Append the three expected labels in enum order; preserve the compile-time size assertion and every existing label assertion. Compared all 41 expected strings against the production enum and switch in order, and verified inverse substitution restores the previous test source. No production, workflow or benchmark change. Repair-only publication; CI qualification pending.


### P3 qualification — Representable relative-time proposals (2026-12-24)

The local D24 campaign aborts in the ordinary additive producer's generation path with FloatDP(Dyadic) exact-representability precondition failure (Taylor Picard, 4D nonlinear ring, horizon 1/2). The same incomplete historical CSV suggests a pre-existing limitation; the supplied backtrace identifies current generation, not a source-line or exact offending value. The shared relative-time domain is DP even for MP arithmetic. Explicitly choose the greatest representable elapsed proposal at or below an exact adaptive cap before generation, and apply the same admissibility constraint to shorter retry/restart proposals; retain exact dyadic physical clocks and retry floors. A prescribed unrepresentable relative duration raises FlowTimeStepException instead of shortening. Leave explicit-time chart policy, abstract exact-duration trials, numerical recurrences, and MP evidence precision unchanged. Regressions exercise cap 2^-5+2^-80, exact physical origin and continuation, prescribed rejection and analytic containment for DP53 and MP53/128/256 with native factories. The correction targets the observed failure mechanism; the full D24 reproduction and CI remain pending. Historical production sources remain unchanged, and no benchmark is run in CI.


### P3/D24 — Observable, resumable trajectory campaign (2026-12-25)

Keep all 140 configurations (seven methods, ten workloads, two horizons), the existing cap, tolerance, 256-step budget, five timed repetitions, untimed profiled reference, carried maps and numerical verification. The worker now accepts exact --method, --case and --horizon filters and --list (configuration inventory, no integration); it prints configuration/repetition to stderr before timing and step number, reached time and requested duration only in the untimed profiled trajectory. The timed template instantiation contains no progress output; existing timing boundaries and CSV columns are unchanged. Flush each worker CSV row.

For a full campaign use the Python 3.8+ standard-library runner benchmarks/run_p3_integrators.py. Each configuration runs in a separate worker process, sequentially; process startup is outside the worker's measured trajectory times. The runner persists rows by flush/fsync and atomic replacement, preserves stderr, and records timeout, process_error or invalid_output separately from numerical statuses, without inventing timings or certified reach data. Two extra runner-only columns record timeout seconds and process exit code. The optional timeout covers the whole worker (profile and all repetitions), not a single integration step; it is disabled by default. --resume skips all recorded terminal rows, including failures; an interrupted, unrecorded configuration is rerun. Use a separate output for targeted retries. Keep the CSV and its .meta.json sidecar together; resume checks executable SHA256 and configuration inventory. Do not use concurrent writers or change build/dependency/runtime conditions during a campaign. The earlier partial CSVs are retained as historical observations, not appended to a new executable's campaign.

Local Release build and execution from the repository root:

```sh
cmake -S . -B build-d24 -DCMAKE_BUILD_TYPE=Release
cmake --build build-d24 --target benchmark_p3_integrators --parallel
./build-d24/benchmarks/benchmark_p3_integrators --list
python3 benchmarks/run_p3_integrators.py build-d24/benchmarks/benchmark_p3_integrators --output d24_integrators_new_observable.csv --timeout 600
# Resume with the identical binary; omit --timeout for no limit.
python3 benchmarks/run_p3_integrators.py build-d24/benchmarks/benchmark_p3_integrators --output d24_integrators_new_observable.csv --timeout 600 --resume
```

The 600-second limit is an example, not a numerical policy. Apply the identical worker source and runner to the historical worktree at 21856dc3b1bbf28e476d1e81f532ab45ce4071d6, registering only the benchmark target if absent; leave historical production and dependency gitlinks unchanged. Compare the two fresh campaigns, not timings from different process-isolation protocols. The previous representable-relative-time fix at 796d2b5 is already on main; all five exact-tip workflows completed successfully. Full D24 performance qualification is still open. Python syntax and synthetic worker success, filtering, timeout, nonzero exit, malformed output, persisted rows and resume were tested locally without executing any numerical benchmark. C++ build and actual historical/current local measurements remain pending. No changes to production code, numerical algorithms, CI workflows or benchmark execution in CI.


### P4a — Native interval output compression primitive (2026-12-25)

Close the intermediate P3 gate on the corrected user-local short-horizon comparison (55 matched completions, median NEW/OLD 0.9893868, no loss of a completed configuration); retain long-horizon and full policy qualification for P8. Generalize the existing optional point sweep and scoped correction budget check to Model/Raw, using the actual selected precision for thresholds, error arithmetic and sweeper. Reject incompatible precision before using the threshold or budget; preserve separate covering correction, original points, and no-op/fallback semantics. Retain the existing DP call sites and tests. Add MP53/128/256 primitive regressions for exact budget equality, just-below-budget rejection (indistinguishable by outward DP at MP128/256), separate correction attachment, analytic endpoint inclusion and precision mismatch. This is the first P4 increment, not public MP compression or affine dispatch qualification. Next generalize the interval completion and reconstruction/frame contracts; retain statically DP function domains and keep symbolic/controller work in P5. No workflow changes or benchmark execution. Source review only; compile and regression execution pending. Prepare without advancing main; publish at P4 phase completion.


### P4.2 — Native optional interval compression completion (2026-12-25)

P4.1 is published and qualified on all five workflows. Point 2 parameterizes compression replay over the retained interval operands, checks finite bounds and native MP constraints without a DP projection, and shares the optional compression/completion/fallback operation between DP and MP dispatch. Legacy DP constraints use their exact endpoints when compared with MP ranges. The DP controller keeps its attempt-local bookkeeping callbacks; native MP symbolic/controller policies remain deferred to P5. The proof, covering, candidate and duration are not regenerated for an optional representation refusal. Native output compression remains opt-in via fresh producer evidence; no new compression policy is imposed on the Picard producers. Add MP interval replay, sub-DP-resolution bound comparison, actual downstream refusal and original-evidence fallback, and a synthetic certified stationary-flow producer exercising public step_native with accepted and insufficient-budget compression at MP53/128/256. Domains remain DP. No workflow changes or performance runs. Source review performed; compilation and regression qualification pending for this increment. Publish separately for point 2; qualify before publishing point 3, and publish any CI repair individually until green. No repair commit is added to the master plan.


### P4.3 — Native interval affine frame (2026-12-25)

P4.2 qualified on all five workflows. Generalize the existing interval TRANSLATE/QR factorisation to NativeIntervalAffineFrame<Raw> and explicitly instantiate DP and MP; the legacy DP PreconditionedState interface delegates to the same implementation. Preserve the selected native precision for centres, coefficient ordering, orthogonal decomposition, validated LU inverse and both carried maps. Do not rely on exact orthogonality of rounded QR coefficients. Only the local function chart is an outward DP enclosure of the native normalised range; retain original physical parameterisation and exact constant handling. Reject incompatible factory characteristics before arithmetic. Reuse the pinned Algebra orthogonal_decomposition and lu_inverse instantiations; no dependency changes. Regressions at MP53/128/256 cover nontrivial QR, translation, centre shifts below binary64 resolution, analytic reconstruction, chart inclusion, rectangular identity fallback, exact constants versus nonzero remainder, and mismatched factory precision. Existing DP regressions retained. This is the internal frame factorisation; MP affine public dispatch, field transformation and reconstruction remain subsequent points. Source inspection only, compilation/CI pending. No benchmarks or workflow modifications. Publish this point separately after the qualified P4.2 tip.


### P4.4 — Native affine inverse and transformed equation (2026-12-25)

P4.3 is qualified on all five workflows. Extract the existing native interval LU inverse into one checked helper used by frame factorisation, inverse box transformation and transformed vector fields. Generalize the latter two operations to Raw, explicitly instantiate DP/MP, and retain the original DP API as thin adapters. The transformed equation is the actual validated composition A^{-1} f(c+Ay,t,p), not a polynomial surrogate. Preserve native bounded constants via ValidatedNumber and structural zero/unit simplifications, including the optional unused clock insertion; no midpoint of the inverse and no intermediate DP projection. Inverse state boxes remain native numerical enclosures, not DP function domains. Regressions at MP53/128/256 test exact sub-DP-resolution coefficients and cancellation, trailing clock/parameter ordering, native inverse box endpoints, validated non-dyadic inverse, and precision mismatch; retain existing DP tests. This is the transformation primitive, not public MP affine dispatch. Source review only; compile and regression qualification pending. Publish point 4 separately; no workflow changes, benchmark runs or dependency updates.


### P4.5 — Native physical reconstruction and covering error transport (2026-12-25)

P4.4 qualified on all five workflows. Generalize physical patch reconstruction c+A*y and full local chart physical enclosure to native DP/MP; the existing DP adapters delegate to this implementation. Retain the argument chart and actual precision, including the native physical range, with outward DP widening only at the legacy function-domain boundary. Share fresh point reconstruction and absolute-matrix outward correction transport across precisions. Preserve distinct reach and endpoint radii and keep the arithmetic remainder separate from the covering correction; reject incompatible precision, shape or altered charts. Retain the existing stationary restoration hook and DP section semantics pending P4.6/P4.7. Regressions at MP53/128/256 cover a signed non-diagonal matrix, a native-only coefficient increment, independent radii, arithmetic remainder preservation, full-chart physical bounds and precision mismatch. No new numerical producer, benchmark, dependency or workflow changes. Source review performed; compilation and tests pending. Publish point 5 separately at the qualified point 4 tip. Full native affine dispatch remains open.


### P4.6 — Native conditioning and physical temporal sections (2026-12-25)

Generalize the shared carried-clock/parameter preparation to matching DP/MP Taylor maps. Preserve the joint map and its actual precision, including correlations and native-only increments; its outward enclosure supplies the statically DP numerical parameter chart, not a surrogate for the original maps. Retain the non-Taylor DP compatibility path and the existing DP symbolic conditioning semantics; MP symbolic work remains P5. Move physical time section extraction into the shared native composition boundary and use one typed point/correction selection operation. Check the exact slab time and endpoint chart, retain model precision, and replace the independent endpoint correction with the selected reach slab's correction only after validating the section. Avoid copying unchanged slabs. Existing DP physical-section completion delegates to this operation. MP53/128/256 regressions cover correlated clock/parameter cancellation, chart inclusion, mixed-precision rejection, noninitial slab selection, a native-only exact section time, separate radii and invalid-time rejection. The primitive does not yet enable public MP affine or external-conditioning dispatch; stationary restoration and integrated qualification remain open. No benchmark, dependency or workflow changes. Source review only; compile/test qualification pending. Publish point 6 separately after the qualified point 5 tip.


### P4.7 — Native stationary physical restoration (2026-12-25)

Share the exact-zero physical derivative proof across DP/MP by evaluating the complete native tube, with the time and parameter chart embedded in the selected precision. Do not infer a stationary row from the midpoint, local coordinate derivative, or a zero-containing interval. Generalize restoration of the initial affine expression on the local rectangle, original carried scalar maps including their remainder and appended reach axes, and specialization of exact constant carried transition rows. Use the same exact-constant test as frame factorisation. Existing DP adapters delegate to these helpers; symbolic restoration and multifunction proof semantics remain separate under their existing contracts. Add MP53/128/256 regressions for a native-only shift, an interval that contains but is not equal to zero, timed/parameter arguments, local affine row restoration, preservation of a nonstationary row, correlated carried map restoration with a nonzero native remainder, exact constant specialization versus an uncertain constant polynomial, and mismatched precision. Source inspection only; compilation and regression qualification pending. This increment supplies the stationarity primitives; integrated public MP affine dispatch remains the final P4 point. Publish point 7 separately after the qualified point 6 tip. No workflow, benchmark or dependency changes.


### P4.8a — Shared physical map completion (2026-12-25)

P4.7 qualified on all five workflows. Extract the common typed physical-map reconstruction, native result materialization, carried stationary restoration and fresh point/correction preparation into native_affine_completion.hpp. The prepared DP interval affine path delegates to these primitives; MP uses the same helpers in focused regression fixtures, retaining the native tube and endpoint bounds rather than rebuilding from the DP compatibility view. Extend MP53/128/256 reconstruction tests to exercise the materialization and stationary restoration boundary. The original source metadata and exact carried chart remain unchanged; the enclosing common certification transaction owns partition publication. This is an internal P4.8 increment, not public MP affine dispatch or functional parity. Source review only; compilation pending. Keep the commit prepared on the qualified point 7 tip and batch only with the remaining point 8 work. No benchmark, dependency or workflow changes.


### P4.8b — Shared native interval continuation frame (2026-12-25)

Generalize full certified endpoint normalization, fixed-parameter orientation selection and carried sweeper preservation to Raw. The DP continuation adapters delegate to the same functions. Preserve all independent parameter axes, original physical map and arithmetic remainder; use the validated native inverse and widen only the DP local chart. Add MP53/128/256 regressions with a rectangular carried chart, native-only remainder and nontrivial parameter dependence. Source review only; compile and regression qualification pending. This internal point 8 increment remains unpublished until the integrated dispatch and qualification matrix are ready. No dependency, workflow or benchmark changes.


### P4.8c — Scoped MP producer completion (2026-12-25)

Extend native MP producer acceptance to supply the actual fresh evidence to a completion operation before accepting the covering. Preserve the existing common compression trial and fallback; pass the matching compressed or original operands, preserve the partition, and retain the common temporal retry boundary. Share the effective method/affine/caller retry-floor calculation between DP and MP. Extend the synthetic certified stationary-flow fixture at MP53/128/256 through the actual MP dispatcher, covering successful compressed completion, refusal and original-representation fallback without regenerating the numerical proof, and complete rejection of a prescribed-duration trial. The affine public dispatch itself is not yet enabled. Source review only; compile and regression qualification pending. Retain the commit in the unpublished point 8 chain. No dependency, workflow or benchmark changes.


### P4.8d — Shared native affine continuation storage (2026-12-25)

Retain DP or MP affine geometry in the same PreconditionedState and AffineContinuation, using typed variant storage rather than a second continuation class. Keep legacy DP accessors, rejecting MP instead of narrowing, and add checked typed access to centres and matrices. MP construction validates actual precision, dimensions, common carried chart and local chart containment. DP symbolic construction retains DP geometry. Use one frame retention helper for either arithmetic. Regressions at MP53/128/256 cover both orientations, exact native geometry and physical/normalized maps, wrong arithmetic access, mismatched matrix precision and invalid local chart; check the existing DP access contract. Source review only; unpublished and uncompiled. Public MP affine dispatch and physical tolerance/bounding remain to be integrated. No dependency, workflow or benchmark changes.


### P4.8e — Prepared public native affine interval dispatch (2026-12-25)

Parameterize the existing prepared affine transaction over the native arithmetic rather than add an MP-specific orchestration. Select the corresponding producer at the shared acceptance boundary; keep legacy DP, symbolic and coordinated paths under their current contracts. Use native frame storage, typed equation transformation, physical reconstruction, stationary proof, fresh physical error envelope, section composition and continuation. Check native physical bounds without DP projection; compare exact local-chart endpoints and embed the legacy exact physical tolerance conservatively in the selected precision. Enable the ordinary interval MP affine path with native bounding and reject unsupported policies explicitly. Add public step_native regressions for both Picard methods, TRANSLATE and QR, at MP53/128/256 with two-step analytic continuation, preservation of a stationary row, native-only carried shifts, partition and precision checks. Explicit physical-coordinate bounding, configured affine bounder overrides, additional conditioning/section/hard-bound coverage and integrated qualification remain open. No benchmark, dependency or workflow changes. Source review only; unpublished and uncompiled until point 8 is complete.


### P4.8f — Explicit affine bounding in native arithmetic (2026-12-25)

Generalize the duration-scoped prepared existence tube and its reuse across alternatives to both precisions. DP and MP use one generation wrapper, retaining the current fixed-duration proposal and letting the common transaction reject or shorten it. Call the configured bounder in the requested native or physical coordinates; MP calls try_compute_fixed_mp, never a DP adapter. In physical coordinates reconstruct an enclosure of the full numerical local chart and apply the certified native inverse to the physical proof. Validate finite endpoints, dimensions, actual precision and inclusion of the entire local chart. Preserve the existing DP widened physical chart boundary and original-procedure producer's separately retained physical proof; MP Picard consumes the native inverse-transformed local tube. Distinguish internal existence evidence from the caller's hard physical bound, allow matching native MP continuation bounds and check physical output through the common completion. Regressions at MP53/128/256 for both Picard methods record the actual configured bounder observations and durations in both coordinate systems, reject any DP fallback, test adaptive retry versus prescribed refusal and check analytic continuation with a wide or too-tight physical MP constraint. Source review only: prepared, not compiled or qualified. Additional correlated-conditioning and physical-section public coverage and the integrated qualification matrix remain open. No benchmark, dependency or workflow changes. Keep this commit in the unpublished point 8 chain.


### P4.8g — Public native correlated conditioning and physical sections (2026-12-25)

Reinspect the exact prepared P4.8f tree before proceeding: native joint clock/parameter conditioning and the native physical-section helper are already present, including focused primitive tests. Do not duplicate their implementation. Extend coverage through the actual public MP affine transaction for Taylor Picard and Graded Taylor Picard, both TRANSLATE and QR, at MP53/128/256. Correlated clock/parameter maps cancel a shared uncertain coordinate; test analytic fibre containment, small fibre width, stationary rows, original chart/partition and native endpoint clock propagation across two accepted steps. Reject mismatched precision and the existing unsupported combinations of external conditioning with physical-coordinate bounding or physical endpoint selection. Exercise autonomous physical-flow-section endpoints with both bounding coordinate choices, nonzero absolute start, two-step continuation, native precision and exact stationary rows; independently inspect the midpoint and final reach sections. Existing native-endpoint, explicit-bounder, hard-bound and retry fixtures are retained. Source-level preparation only; no compilation or CI qualification yet. No benchmark, workflow or dependency changes. Keep this commit in the unpublished point 8 chain pending final integrated review.


### P5a — Native scalar composition accuracy allocation (2026-12-25)

Begin precision-parametric common accuracy policy work with the independent scalar allowance primitive. Use one allocation, local-error observation and downward residual-budget implementation for DP/MP, retaining the DP record alias and existing controller API. Reject mixed actual MP precisions before arithmetic, including covering-scoped correction and target mismatches; no MP-to-DP conversion or change to the inherited uncertainty accounting. Add MP53/128/256 regressions for a radius below the binary64 exponent range, exact-zero budget, outward addition, downward subtraction, rejected local error and mixed precision. Existing DP composition regressions remain intact. This is a prepared P5 increment, not a public MP controller or symbolic-state implementation. Source review only; compilation pending. Keep main unchanged pending P4 qualification and completion of the P5 batch. No benchmark, workflow or dependency changes.


### P5b — Native affine accuracy allocation and physical certification (2026-12-25)

P4.8 has now passed all five workflows at the exact current main tip. Extend the shared affine allocation, mapped covering correction and independent physical certificate transaction to Raw, retaining the DP record and remainder aliases. Use Geometry's existing AffineRemainder at the selected precision, with the same conservative row-wise allowance, downward residual and outward combined scalar charge. Reject inconsistent actual precision before mapping or certificate arithmetic. Keep the existing DP public composition adapters; MP symbolic state and public coordinated dispatch are not enabled by these primitives. Add MP53/128/256 regressions with a non-diagonal signed map, radii below the DP exponent range, exact exhausted row budget, scoped attachment, physical certificate, insufficient target and mixed actual precision. Existing DP test scenarios retained. Source review only; unpublished and uncompiled. No dependencies, benchmarks or workflows changed.


### P5c — Native composition transactions and certificate views (2026-12-25)

Parameterize the existing ordinary composition record, actual Horner/attachment transaction, affine interval/symbolic adapters and read-only certificate views over Raw, retaining the DP aliases and one implementation of each policy. Check complete scalar trial evidence and its actual precision before adding the independent fresh radii outward. Reuse Function's precision-parametric budgeted composition and symbolic remainder primitives, rather than implement new Horner or remainder algorithms. Add actual MP53/128/256 interval and symbolic composition fixtures with scoped correction, inherited correlated uncertainty, physical affine cancellation and an insufficient target. These exercise the numerical composition layer; the public Integration symbolic continuation and controller are not yet generalized. Source inspection only, prepared and unpublished; no changes to workflow, dependency or benchmark execution.


### P5d — Native symbolic segment geometry and reach sections (2026-12-25)

Extract the shared symbolic state segment enclosure and reach-section traversal, replacing the DP-only implementation in the existing symbolic flow result. Preserve the native polynomial and correlated remainder and compute the enclosing perturbation segment in the actual precision; project outward only when constructing the external DP function chart. Evaluate exact section times directly at the state precision and preserve chronological overlap and first-section semantics. Add MP53/128/256 regressions with a nonzero remainder centre, a chart increment below DP resolution at higher MP precision, a two-slab overlapping tube, exact native section time, retained generator cancellation and rejected out-of-range/uncovered time. This is the first symbolic-flow representation increment; native public symbolic continuation storage and producer/controller dispatch remain to be migrated. Source review only, unpublished and uncompiled. No changes to dependencies, benchmarks or workflows.


### P5e — Typed symbolic flow result and native materialization (2026-12-25)

Generalize symbolic reach/endpoint result storage and its section accessors over Raw, retaining the existing SymbolicTaylorFlowStep DP alias and existing friend entry points. Use the same native step-map materialization transaction as the interval path for both arithmetic instantiations; preserve independent native reach and endpoint bounds, and project outward only for the existing compatibility view. Provide construction from already certified branches with structural and actual-precision checks; this does not certify the underlying ODE. Add MP53/128/256 result tests for overlapping slabs, original chart, independent endpoint, exact retained native range and rejection of empty/mixed-precision branches. The symbolic result is now typed; retaining an MP symbolic continuation in ValidatedIntegrationStep and request/affine/producer/controller dispatch remain subsequent work. Source reviewed, not compiled or published. No benchmark, dependency or workflow changes.


### P5f — Native symbolic continuation ownership (2026-12-25)

Retain DP or MP symbolic branches in one typed variant of the common validated step. The historical DP accessor rejects MP instead of silently reporting an ordinary interval result; typed accessors recover the exact owned source. Parameterize the common native map attachment and reuse native materialization for explicit retention. Validate accepted time/chart metadata and concrete endpoint precision. Centralize the five request inheritance paths and temporarily reject MP symbolic continuation requests until their native dispatch is migrated; never continue the boxed view implicitly. Add MP53/128/256 checks for ownership after caller release, copy, native precision, correlation, mismatched accessor and rejection of premature dispatch. No numerical solver is enabled by this increment. Source review only, unpublished and uncompiled; no benchmark, workflow or dependency changes.


### P5g — Native symbolic request state and inheritance (2026-12-25)

Extend the existing symbolic request slot to one typed DP/MP variant. Share state ownership and the five continuation-inheritance paths through a typed attachment helper; preserve the exact symbolic endpoint and expose typed access without converting arithmetic. Add an adaptive MP symbolic initial-state constructor, retain the native state, and construct only the fixed DP function chart outward from its whole perturbation segment. Keep all unsupported MP numerical dispatch paths explicitly closed (ordinary, coordinated and reconditioned); no silent boxed-state fallback. Extend MP53/128/256 result tests to check request construction, alias ownership, copy, chart, clock, correlations and rejection at the solver rather than the request boundary. Prepared source only: actual MP symbolic numerical assembly, affine continuation, compression and controller still open. No benchmark, dependency or workflow changes.


### P5h — Shared native symbolic additive assembly (2026-12-25)

Generalize symbolic argument lifting, generator padding, chart-normalized composition, independent scoped error attachment and additive branch assembly across DP/MP. The existing DP entry delegates to the same typed assembly; no duplicate symbolic numerical proof or chart path. Reuse typed native map materialization and fresh-evidence retention, keeping fixed parameters and reach time distinct and corrections on the carried covering only. Legacy DP affine/control adapters remain available; MP affine and controlled dispatch are still gated. Add MP53/128/256 synthetic certified additive map regressions with fixed parameters, native time before parameters, nonzero absolute start, inherited shared generator and independent small correction, native metadata/materialization, and incompatible precision rejection. The fixture exercises assembly after certification, not a public numerical producer solve. Prepared and source reviewed, not compiled or published. No dependency, workflow or benchmark changes.


### P5i — Native prepared symbolic Picard producer transaction (2026-12-25)

Carry a precision-tagged symbolic source through the existing prepared/fixed request contract, independently from its materialized range observation. Validate concrete chart and precision and include the full perturbation segment in the native proposal rectangle. Generalize the ordinary additive producer candidate, proof-budget selection and post-covering assembly to retain native symbolic evidence for DP/MP; reuse both Picard generators and leaf proofs without duplication. Historical DP accessors reject MP and legacy DP affine provenance remains gated. Add actual internal producer acceptance regressions for Taylor Picard and Graded Taylor Picard at MP53/128/256, with retained covering, native evidence, nonzero start, physical section, independent endpoint and correlated remainder. This is the prepared internal transaction; public MP symbolic dispatch remains disabled pending its request preparation, affine and controller integration. Source reviewed, not compiled or published. No dependency, workflow or benchmark changes.


### P5j — Public non-affine native symbolic Picard dispatch (2026-12-25)

Enable public step_native for ordinary symbolic equation requests at MP precision through the existing prepared producer transaction. Share symbolic state initialization and generator-budget adjustment with DP, reject arithmetic/bit-count mismatch, and retain the original chart and inherited partition while deriving only the numerical DP chart from the full native segment. Do not box away symbolic uncertainty on interval dispatch. Keep MP symbolic affine, native prescribed MP tubes and coordinated/directional dispatch gated until their own native paths are generalized. Add MP53/128/256 public regressions for both Picard solvers: explicit correlated initial state, two successive steps, interior sections and independent endpoints, native range and original partition, fresh box initialization and rejection of incompatible arithmetic or policy. Prepared source only, not compiled or published. No dependency, workflow or benchmark changes.


### P5k — Native symbolic optional output compression (2026-12-25)

Generalize the existing optional compression replay to the symbolic source at the selected Raw precision. Sweep the original certified numerical points, retain the separate covering correction and recompose on the original correlated state, using the same acceptance and rollback transaction as the interval policy. Pass the retained MP symbolic source through the common acceptance driver; no new generation, covering, or retry. Reuse the DP assembly wrapper and native MP instantiation. Add MP53/128/256 regressions with a sound stationary-flow additive certificate, a removable quadratic term, inherited shared generator, section/endpoint checks, native fresh evidence and refusal restoring the exact original symbolic object. Prepared source only, not compiled or published. Affine symbolic dispatch, MP prescribed symbolic tubes, and controller remain open. No benchmark, dependency or workflow changes.


### P5l — Native symbolic affine frame and physical reconstruction (2026-12-25)

Generalize symbolic frame storage, checked access, translation, validated inverse transformation and physical reconstruction over Raw. Reuse the native affine inverse and the existing shared typed geometry; retain the DP alias and delegate its reconstruction to the same implementation. Keep the local remainder unreduced until reconstruction in physical coordinates. The only DP boundary is the outward widened external function chart. Add MP53/128/256 regressions with a non-diagonal invertible frame, MP-only centre increment at higher precision, correlated generator, exact stationary local reach and endpoint, original chart and policy, typed materialization and rejection of mismatched geometry precision. This is frame-level reconstruction, not the public affine symbolic dispatch: stationary row restoration, conditioned paths, physical-section endpoint selection and completion still need integration. Source reviewed, not compiled or published. No dependency, workflow or benchmark changes.


### P5m — Native joint symbolic abstraction and stationary preparation (2026-12-25)

Generalize the existing ReconditioningPlan model projection, joint monomial abstraction, symbolic error-axis counting and exposure over native model/state types while retaining the DP vector compatibility entry point. Reuse Function's discard_variables, discard_terms and expose_remainder primitives; do not introduce a separate MP reduction algorithm. Parameterize stationary preparation for the affine symbolic frame, retaining the shared temporary axes and outward DP proposal chart covering both the original and expanded representations. Add MP53/128/256 regressions with a shared generator and independent positive radius below the binary64 exponent range, exposure, common chart containment and joint abstraction back to the original chart. This enables the next restoration increment; actual stationary row reconstruction and public affine symbolic dispatch are not enabled here. Source reviewed, not compiled or published. No dependency, benchmark or workflow changes.


### P5n — Native joint stationary physical restoration (2026-12-26)

Parameterize the existing stationary physical reconstruction over Raw, sharing the DP/MP re-composition of the certified point on exposed shared axes, replacement of proved stationary rows, joint abstraction and final physical generator reduction. Map independent corrections through the actual native affine matrix, including physical-section endpoint composition, without independent physical boxing. Keep the DP coordinated adapter available and explicitly reject its use for MP until the native controller is generalized. Validate actual precision of geometry, prepared states, points and conditioning. Add MP53/128/256 regressions with an analytic (1,0) physical vector field in a triangular affine frame, shared initial generator and conservative positive local corrections, testing the stationary row, moving row, correlations, reach sections and both endpoint reconstruction choices. Source only, unpublished and uncompiled; public affine symbolic dispatch, prescribed native tubes and controller remain open. No dependency, workflow or benchmark changes.


### P5o — Public native affine symbolic dispatch and conditioning (2026-12-26)

Connect the common affine equation transaction to typed symbolic initial states, frames, preparation, physical reconstruction, stationary restoration and next-frame retention for MP as well as DP. Keep the legacy DP-only path compile-time isolated, retain the native physical budget and existing covering/retry/optional compression driver. Generalize the external clock/parameter symbolic segment chart with Function's native remainder construction, preserving the actual carried maps. Accept native MP physical tube constraints in the affine symbolic path; check initial segments natively before generation. Add MP53/128/256 public tests for both Picard solvers, both orientations, both bounding coordinates and endpoint choices, two-step correlated stationary/moving state, and reuse the existing affine conditioned test with symbolic policy in addition to its unchanged interval case. Source prepared, not compiled or published. Non-affine MP prescribed symbolic tubes, native coordinated accuracy and further qualification remain open. No dependency, workflow or benchmark changes.


### P5p — Native prescribed symbolic state tubes and common completion gate (2026-12-26)

Allow the prescribed native MP hard tube on a matching native symbolic request, including inherited endpoints. Reject DP symbolic sources and incompatible actual MP precision. Share the native perturbation-segment box between affine and non-affine preparation and compare hard state bounds directly in native arithmetic, rather than testing the outward DP function chart. Keep the existing prescribed-duration proof transaction and optional compression; apply the same hard reach/endpoint constraint to the original representation after completion, including when compression was unavailable or declined. Add MP53/128/256 public regressions for both Picard solvers, affine and non-affine, covering initial exclusion, future exclusion, incompatible precision, fixed duration and two-step symbolic continuation. Numerical proposal domains are still outward DP charts and can conservatively reject extremely tight constraints. Source only, unpublished and uncompiled. Coordinated accuracy, prediction/recovery/retuning and integrated qualification remain open. No dependency, workflow or benchmark changes.


### P5q — Native coordinated configuration and threshold prediction (2026-12-26)

Parameterize coordinated target/local configuration, ordinary and affine branch evidence records, and threshold suggestions over Raw, retaining the DP compatibility names. Share the existing structural configuration validator, and provide selected-precision validation before numerical work. Generalize the existing Horner threshold predictor, physical-certificate check and conservative multi-slab aggregation without MP-to-DP conversion, including mixed precision rejection. Keep the existing DP controller constructor semantics; native MP controller execution and accepted history, local proposal/recovery and bounded retuning remain open. Add MP53/128/256 regressions with positive thresholds and allowances below the binary64 exponent range, independent reach/endpoint prediction, incomplete or incompatible evidence and configuration rejection. Source only, unpublished and uncompiled. No dependencies, benchmarks or workflows changed.


### P5r — Native local accuracy proposals, retuning arithmetic and recovery margin (2026-12-26)

Extract the shared precision-parametric local proposal, strict downward tightening, local error check and recovery-margin arithmetic. Preserve the existing DP LocalAccuracyProposal API with explicit DP-only boundary adapters; native MP proposals store the actual native tolerance and sweep parameters. Reuse the common covering-error validation and the typed ordinary/affine certificate views. Preserve independent zero composition targets, positive solver tolerances, half-budget reservation, bounded 5/4 recovery and three-quarter certificate headroom. Add MP53/128/256 regressions with sub-binary64 positive tolerances, both sweep families, tightening, recovery, rejected/partial evidence and precision mismatch. The MP proposal kernels are not yet connected to the public controller or producer retuning. Source only, unpublished and uncompiled. No dependency, workflow or benchmark changes.

### P5s — Native coordinated retry and history storage (2026-12-26)

Parameterize accepted history, affine prediction identity, rejected evidence and attempt reports over Raw and the proposal type, retaining DP compatibility aliases. Extract shared local-error release and local-first bounded retry decisions; DP continues to use its explicit proposal adapter and profiling cleanup. Retain the actual native radii, independent physical/native coordinate meanings and duration semantics. Add MP53/128/256 synthetic retry regressions with sub-binary64 positive error, prescribed-duration rejection, temporal retry exhaustion, archived evidence and immutable accepted history. Source only, unpublished and uncompiled. Native producer retuning and controller dispatch remain open. No dependencies, benchmarks or workflows changed.

### P5t — Effective native MP producer retuning (2026-12-26)

Read the actual native MP Taylor factory settings and explicit native limit, rather than the solver's legacy DP configuration. Share the sweeper-family retuning operation with DP, validate precision and reject unrecognized factories. Keep a producer-only private clone for sweep changes, while passing the selected native tolerance directly to the producer; retain the original prepared chart, carried maps and affine/symbolic completion. Expose the optional proposal at the existing MP acceptance boundary, with correct ownership lifetime. Add actual Picard and graded Picard producer regressions at MP53/128/256 for both sweeper families, including sub-binary64 parameters, native tolerance, mismatched precision and immutable baseline. Source only, unpublished and uncompiled. Controller-driven replacement/retry and accepted-history publication remain open. No dependency, benchmark or workflow changes.

### P5u — Shared coordinated prepared completion and native MP retry (2026-12-26)

Extract the common typed trial counters, attempt evidence, covering inspection, optional output compression rollback and exhausted-completion producer replacement, retaining DP compatibility and profiling adapters. Connect native MP local-only control to the same Accept transaction with immutable history, bounded local-first retry and exact duration semantics; retune only the numerical producer, destroy it before releasing its clone, preserve the carried operands and reject unsupported targets explicitly. MP53/128/256 regressions exercise both real Picard producers, a deliberately injected typed completion rejection, same-duration retuning, preserved analytic enclosure, exhausted prescribed retry and unchanged baseline/history. The callback is a transaction test seam, not a physical composition certificate. Source only, unpublished and uncompiled. Native controlled ordinary/affine branch completion, public controller dispatch and transactional accepted-history publication remain open. No dependencies, benchmarks or workflows changed.

Preserve the producer's optional temporal retry limit in the shared replacement contract (an absent limit is not a finite count).

### P5v — Native scoped ordinary composition and affine branch kernels (2026-12-26)

Share prepared branch selection, ordinary and affine records, and the scoped composition kernels over the actual arithmetic. Parameterize interval replay, symbolic replay, affine output masks and joint stationary symbolic restoration, retaining DP compatibility entry points. Connect controlled ordinary MP interval/symbolic completion to the existing Accept transaction, preserving independent reach/endpoint budgets and untargeted branches. Add actual Picard and graded Picard source regressions at MP53/128/256 with inherited error larger than the requested fresh numerical budgets, targeted/untargeted branches and native certificate inspection. Reject targets without actual carried operands. The affine kernels are prepared but not yet connected to the native affine controller dispatch. Source only, unpublished and uncompiled. Public dispatch, affine integration and accepted-history publication remain open. No dependencies, benchmarks or workflows changed.

### P5w — Native affine coordinated completion and internal dispatch (2026-12-26)

Connect the existing typed affine composition and stationary-restoration kernels directly to the shared DP/MP prepared transaction. Select native precision and exact original chart before retuning; use typed affine frame identity and independent physical-row certificates, preserve stationary rows and joint symbolic correlation. Keep the existing native-bounding/native-endpoint restriction for coordinated affine execution. Untargeted branches retain the intermediate affine physical-local guard; targeted branches use their own physical certificate as specified by the configuration. Internal native dispatch is connected for ordinary and affine interval/symbolic equations, including implicit initial projections; no public controller ownership or history publication added yet. Actual Picard and graded Picard regression source exercises MP53/128/256, TRANSLATE/QR, interval/symbolic stationary rows, independent reach/endpoint targets, exact zero stationary budgets and implicit first charts. Source only, unpublished and uncompiled. Do not subdivide remaining ownership, public entry point and integrated regressions into further preparatory commits; plan them as a coherent deliverable. No dependencies, benchmarks or workflows changed.

### P5x — Public native MP controller and common transactional history (2026-12-26)

Complete the public native equation controller increment with a provisional additive MP facade at explicit bit precision and native tolerance. Share storage/reset/fork semantics, frame-history filtering, threshold prediction, scalar recovery, duration acceptance, immutable snapshot publication and public physical-certificate summary kernels with DP. Retain the established DP facade and legacy reconditioning adapter. MP composition-only and duration-only control do not require local retuning; preserve explicit native baseline and reject incompatible precision. Add public MP53/128/256 regressions using both Picard variants, ordinary/affine and interval/symbolic policies, repeated continuation, fork/reset, factory precision mismatch rollback and independent control choices. The MP API remains provisional pending P7; native reconditioning, directional and remaining cross-method parity are later campaign obligations, not silently DP-converted. Source only, unpublished and uncompiled. P5 qualification requires the full phase-tip CI. No dependencies, benchmarks or workflows changed.

### P6.1 — Classical SERIES native arithmetic (2026-12-26)

P5 passed all five exact-tip workflows and its user-local matched screening. Generalize the existing classical centre/range recurrence, interval coefficient stream and retained point error theorem to native DP/MP. Keep the DP chart and legacy entry points; use full native state/time/parameter evidence and native interpolation bounding for MP. Fix the previously DP-specific expansion alias in the templated classical assembly. Use the existing ordinary additive producer and common Accept transaction with matching native factory and tolerance. Add public timed parameterized continuation tests at MP53/128/256 with analytic fibres, prescribed tube, rejection and precision checks. No change to dependencies, CI or benchmark execution. Prepared source, not published or compiled; remaining P6 methods and integrated qualification are open.

### P6.2 — Self-bounding SERIES native arithmetic (2026-12-26)

Reuse P6.1's classical jets, normalized coefficient stream, immutable reference and native coefficient-error theorem. Move self-bounding candidate and inclusion proof to the shared series evidence implementation and parameterize both by native scalar. Preserve separate widened centre-series proposal, full interpolation region, strict common producer acceptance and the distinction between internal existence evidence and caller-imposed hard bounds. Native MP only rounds outward when constructing a restriction subdomain of the fixed DP chart, retaining MP observation, coefficient, range, inclusion and error arithmetic. Override the inherited MP producer to avoid accidentally dispatching to ordinary classical SERIES; no external bounder fallback. Add MP53/128/256 timed parameterized continuation, hard-bound rejection and loose-tolerance existence rejection/adaptive retry regressions. Source prepared, no compilation or CI yet; full P6 still open.


### 2026-12-26 — P6.3a direct native graded SERIES

Split P6.3 at the original physical Procedure provenance boundary: the common additive MP transaction currently rejects legacy DP affine provenance. The first increment generalizes the direct graded recurrence, normalized coefficient assembly, fixed reference and leaf proof, and the shared adaptive order cursor to MP. The pinned Function exposes the Procedure template implementation but explicitly instantiates only DP graded evaluation; use that same exported template in the evidence translation unit for MP (no duplicate interpreter and no gitlink change). Retain the DP original-Procedure branch and explicitly reject its MP use, and MP Gronwall, until their own native proofs are connected. MP53/128/256 timed parameterized continuation, fixed-duration order rejection/recovery and bit-count mismatch regressions are added; source-only preparation, compilation and execution outstanding. P6.3b retains native original physical Procedure provenance and residual coefficients for Posterior/Exponential; P6.4 retains Gronwall/fallback. No benchmark or CI changes.


### 2026-12-26 — P6.3b original affine Procedure and native residual coefficients

Retain typed immutable physical field/frame provenance and the duration-scoped physical tube through the common prepared numerical request and additive transaction. The MP original Procedure path transforms the same graded arguments and outputs as DP, using native interval arithmetic for the physical range and intersecting a separately certified physical tube only on its valid reference scope. No DP numerical conversion or separate MP recurrence. Generalize the existing divided-power residual jet and assembly for future Posterior Taylor/Exponential SERIES clients; the jet is a proposal, not a full-slab certificate. Public MP53/128/256 original-Procedure TRANSLATE/QR and native/physical bounding continuation tests and analytic residual coefficients/mismatched bit-count tests added. Gronwall and ordered fallback remain P6.4; source preparation only, no compilation/execution. No dependency, benchmark or workflow changes.


### 2026-12-26 — P6.4 native Gronwall and ordered SERIES fallback

Parameterize the retained Gronwall point, initial and temporal defects, solution tube, Jacobian enclosure, componentwise upward-rounded Gronwall correction and selected proof variant by native precision. Preserve the legacy DP entry points, autonomous/fixed-order capability checks and the ordered one- or two-slot producer. The MP path uses concrete native initial-defect/range evaluation; only the polynomial subdomain and patch materialization domain are outward DP function charts. The certificate evaluates the original transformed field independently of the DIRECT, TAYLOR_PATCH or PHYSICAL_AFFINE_PATCH proposal. The existing original-Procedure SERIES proof is the second slot, not a local replacement for a successful Gronwall proof. Added MP53/128/256 actual certificate separation, pure Gronwall rejection and same-duration fallback, direct/materialized continuation, hard-tube rejection and original-affine continuation under native and physical bounding. Source preparation only; full build and numerical qualification pending. No dependency, benchmark or CI changes.


### 2026-12-26 — P6.5 native Posterior Taylor

Parameterize the shared scalar posterior contraction and sequential transfer theorems, state Jacobian discrepancy, graded-jet Horner proposal and independent initial/temporal defect certificate. Use the common additive producer with an explicit elapsed-last layout, preserving the method retry floor, complete corrected-range checks and legacy DP interfaces. MP numerical bounds and budgets remain native; only restriction domains are DP. Add timed parameterized continuation, native correction, hard-tube and noncontractive rejection, and mixed-bit-count tests. Source preparation only; build and qualification pending. Exponential SERIES remains P6.6.


### 2026-12-26 — P6.6a native exponential reference and comparison primitives

Split P6.6 at the certified forced-linear reference boundary: P6.6a generalizes the existing merged coefficient matrix action, normalized temporal binomial transform, matrix-phi endpoint and slab recurrence, native frozen Jacobian selection, and componentwise Metzler comparison. P6.6b will connect the nonlinear forcing proposals, defect and correction evidence and the common multi-slab additive transaction (including independent endpoint and compression). Maintain the DP interfaces; the MP kernel uses an actual native tolerance, retains native range bounds, and keeps DP solely for representable function domains. No second reference or comparison algorithm. Added MP53/128/256 singular polynomial forcing, timed sections, native Jacobian, comparison and mismatched precision tests, with tighter-than-binary64 tolerances at 128 and 256 bits. Source-only preparation; no build or runtime qualification, dependency, benchmark or workflow changes.


### 2026-12-26 — P6.6b native nonlinear Exponential SERIES

Parameterize the nonlinear forcing, residual and independent scalar/componentwise certificates by native arithmetic. Use one ordered baseline/interpolation/graded proposal sequence and the ordinary additive producer extended to accept prebuilt reference slabs, independent endpoint, per-slab correction envelope and optional compression. Retain the DP compatibility entry points and add the public native producer override. All native numerical budgets and correction bounds remain native; DP restriction charts are only function domains. Add MP53/128/256 timed parametric fixed-duration baseline rejection, interpolation/graded recovery, continuation, time sections, hard-tube and mismatched precision rejection, and a decaying linear reference forcing multiple temporal slabs. Existing DP regressions retained. The complete P6 chain now requires source audit, compilation, and qualification; no dependency, benchmark or workflow changes in this increment.


### 2026-12-26 — P6 integrated audit: separate exact clock origin from function-domain geometry

The elapsed-last additive adapter must not recover absolute time from a DP reference interval. Retain the exact dyadic origin in the common chart, represent only elapsed time in the DP domain, reject nonrepresentable domain endpoints before generating a proposal, and keep the original absolute clock in the Posterior and Exponential native field evaluations. Verify posterior scaled time radius representability at the domain precision as well as native arithmetic. Add MP128/256 timed exact-clock regression at t0=1+2^-70 with tolerance 2^-85: the analytic enclosure must contain the true value and exclude the result obtained by narrowing t0 to binary64, for endpoint and interior time sections. No test weakening, dependency or workflow changes. This is a prepublication audit development increment, not a CI fix; build and qualification remain pending.


### 2026-12-26 — P7.1a non-affine native interval conditioning

After the P6 CI gate, open non-affine MP interval conditioned equations through the existing prepared numerical transaction. Reuse the conditioned equation and joint native clock/parameter map; form outward DP charts only for the function domains. Validate actual state and conditioning precision before numerical generation; preserve original chart, result metadata and inherited partition. The first public regression uses Taylor Picard at MP53/128/256 with two correlated steps, interior sections and mixed-precision rejection. Symbolic and coordinated non-affine conditioning remain explicitly unsupported pending separately qualified increments. No dependency or workflow changes.


### 2026-12-26 — P7.1b non-affine native symbolic conditioning

Extend the existing non-affine MP conditioned equation transaction to symbolic remainder using the common native symbolic initial-state preparation, full perturbation-segment domain, symbolic joint clock/parameter chart and prepared symbolic composition. The materialized state is only the observation map; retain the symbolic state across the step and continuation. Preserve interval conditioning and keep coordinated non-affine conditioning explicitly rejected until P7.1c. Share the public MP53/128/256 conditioning regression between interval and symbolic cases, with nonzero inherited initial error in the symbolic case, native symbolic endpoint and section metadata, and inclusion of both error extremes across two steps. No dependency or workflow changes; CI qualification pending. Publish individual increments without waiting for a pending earlier CI when the user requests continuation; prioritize known failures.


### 2026-12-26 — P7.1c non-affine native coordinated conditioning

Connect non-affine conditioned MP equations to the existing native coordinated transaction, for interval and symbolic remainder. Forward the caller's candidate into common prepared acceptance, retaining the already capped request, the explicit conditioning map, fresh local evidence and the existing composition and history ownership. No new retuning, retry or completion policy. Extend the shared public two-step regression at MP53/128/256 with native graded-threshold carried maps, local control and reach/endpoint composition targets; verify complete native certificates and inherited-fibre inclusion. Preserve uncontrolled regressions. No dependencies, benchmarks or workflows changed; CI qualification pending.


### 2026-12-26 — P7.2a native reconditioning decision and plan application

Make the existing adaptive reconditioning policy precision-parametric, retaining DP aliases. The spatial trigger, symbolic centered radius, ranking scores, auxiliary triggers and abstraction errors use the selected native arithmetic and actual bit count. The common precision-independent plan already operates on DP function domains and generic vector/symbolic models; generalize scalar application for auxiliary maps. Preserve the deterministic ranking, protection, dimension cap, independent slots and shared generator semantics. Add MP53/128/256 regressions with a threshold separation below binary64 resolution at higher precisions, interval and shared symbolic exposure, independent auxiliary slot, blocked cap and mismatched precision rejection. Physical preparation/refactorization and controller transaction remain separate follow-up increments. No dependency or CI changes.


### 2026-12-26 — P7.2b native physical reconditioning preparation

Parameterize both ordinary and symbolic physical preparation by native precision, keeping the historical DP overloads as forwarding adapters. Use the existing native interval affine factorization and symbolic PreconditionedState constructor; no second QR or remainder transformation. An inactive or blocked decision returns before creating any frame. Add MP53/128/256 preparation regressions for unframed, TRANSLATE and QR replacements, retaining a native-only centre and reconstructed analytic fibres, symbolic frame, wrong factory precision rejection and protected blocked cap. Preserve inputs and the existing DP regressions. The controller transaction and transformation of caller auxiliary/conditioning maps remain P7.2c. No dependencies or workflows changed; CI qualification pending.


### 2026-12-26 — P7.2c native reconditioning request and controller transaction

Parameterize the shared physical request preparation and result auxiliary maps by native precision. Preserve the existing DP alias and controller/standalone entry points; add provisional explicit MP counterparts. Apply the same plan to caller auxiliary maps and correlated clock/parameter maps, protect their dependencies, and retain native start-state, affine frame and symbolic remainder. DP directional endpoint transfer remains unchanged; MP directional reconditioning is rejected pending P7.3. Reuse a single controller completion/rollback operation for both precisions, restarting proposal history only for an accepted Ready plan. Add MP53/128/256 transaction regressions for protected blocked plans, native precision mismatch, standalone and coordinated success, interval/symbolic and unframed/TRANSLATE combinations, analytic endpoint and auxiliary observations. Full conditioned transaction and QR matrix qualification remain follow-up tests. No dependency, workflow or benchmark changes; CI qualification pending.


### 2026-12-26 — P7.2d native correlated reconditioning transaction regression

Exercise the public MP reconditioned controller at 53, 128 and 256 bits with the correlated timed equation x'=t+p, an inherited physical radius, and independent clock and parameter errors. Cover interval and symbolic remainder without a frame and with TRANSLATE/QR, automatically protected source dependencies, blocked/disabled decisions, wrong conditioning precision rejection, distinct native auxiliary slots, and a second certified step using the returned start maps. Check analytic fibres at both source endpoints with equal/opposite clock and parameter error signs. This is targeted coverage of the shared transaction, not exhaustive P8 qualification. No production code, dependencies, workflows or benchmark changes; CI pending.


### 2026-12-26 — P7.3a native directional slab integration

Parameterize signed derivative slab evidence and the existing consecutive/overlapping slab integration by native precision. Retain the DP compatibility aliases and forwarding overload. Validate interval endpoints at the selected bit count, including point sections, and retain exact time geometry. Add MP53/128/256 regressions for signed cancellation with a native-only offset, overlapping certificates and point sections, incompatible derivative bounds, coverage gaps and mismatched precision. Native field observation, projection, direction selection and public attachment remain outstanding. No dependency, benchmark or workflow changes; CI pending.


### 2026-12-26 — P7.3 native directional field and polynomial certification

Generalize the directional field observation, conditioned argument construction, polynomial drift and error-box certificate to native arithmetic. Use the existing native signed slab integration and preserve DP entry points, including the inclusion adapter. MP observes the native physical slab box and exact temporal interval within the outward DP function chart; no DP numerical budget conversion. Add a correlated timed MP53/128/256 field projection regression, including mixed precision rejection. Public attachment, native direction selection and reconditioning remain outstanding. No dependencies or workflows changed; CI qualification pending.


### 2026-12-26 — P7.3 native directional selection, attachment and restart

Complete the remaining common native equation directional path in one coherent increment. Parameterize near-null row elimination, selection and the scalar projection/lift/propagation transaction; retain the DP row grid and inclusion adapter. Native MP keeps its selected arithmetic including the frozen Jacobian, directions and continuation certificates. Add provisional native explicit-row configuration and typed result access without changing historical DP entry points. Reject incompatible directional precision or dimensions, attach only to the assembled physical result, and transform inherited endpoints through the shared reconditioning plan. Add MP53/128/256 autonomous conservative-observable continuation tests across interval/symbolic remainder and no frame/TRANSLATE/QR, standalone and coordinated steps, chart replacement and mixed-precision rejection. MP multifunctions and Python binding parity remain separate plan obligations. CI qualification pending; no dependencies, workflow or benchmark changes.


### 2026-12-26 — P7.4 explicit arithmetic facade and native retuning

Choose a stable non-template polymorphic facade for explicit transaction selection, with the existing precision-parameterized internal producers. Add IntegrationStepSelection (DP or positive native MP tolerance), step_at_precision, native result precision inspection, MP sweeper configuration and a public native retuning clone operation sharing the controller's existing retuning implementation. Preserve historical DP and explicit MP entry points. Check recognized factory, carried maps, clock, symbolic and affine operands before numerical generation; reject incompatible bit counts without conversion. Add MP53/128/256 polymorphic selection, clone isolation, continuation and mismatch regressions. API naming is a design choice subject to review; Python and comprehensive qualification remain outstanding. No dependency or workflow changes.


### 2026-12-26 — P7.5 Python native precision and controller bindings

Expose explicit precision selection, native MP bounds and concrete maps, directional and symbolic continuation, native conditioning and bounding, MP sweeper construction and retuning, and shared DP/MP controller and reconditioning bindings. The pinned Algebra Python module lacks MP sweeper classes, so the binding constructs the existing C++ native policies directly from explicit precision and native parameters. Reuse Function's concrete MP model classes without narrowing or assuming Python inheritance from type-erased patches. Add Python regression for DP and MP53/128/256 native continuation, retuning isolation, symbolic/interval directional certificates, auxiliary-error reconditioning and controller history. The final decision-path audit and end-to-end qualification remain open. No dependencies or workflows changed.


### 2026-12-26 — P7.5 decision-path audit: native physical affine allowance

The public affine physical-local allowance was limited to ExactDouble even in native MP steps. Store either the historical exact dyadic allowance or an explicitly native MP allowance in one configuration, preserving the existing DP API and checking the MP bit count before dispatch. The prepared affine completion guard consumes the native value directly, with legacy allowances embedded conservatively into the selected precision. No new algorithm or change to the DP function chart. Expose the native setter/getter in Python; keep Python tests as binding smoke tests (one representative MP precision), leaving numerical qualification in C++. Add a C++ regression for a sub-binary64 budget increment, explicit MP continuation and incompatible arithmetic rejection. CI pending.


### 2026-12-26 — P7.5 API audit: native affine and carried-map inspection

Expose read-only affine continuation, checked native MP centre/matrix and ordinary/symbolic local and physical maps in Python, using copies for numerical data. Add missing checked DP result-box accessors, native MP auxiliary reach lifting, timed ordinary map construction and concrete MP request map access. These bindings delegate to existing C++ contracts and never narrow native geometry. Extend the single representative MP smoke scenario with affine result type checks; no new numerical combinations, C++ algorithms, dependency or workflow changes. CI qualification pending.


### 2026-12-26 — P7.5 decision-path audit: prescribed native tube preflight

Review native request, fixed-chart bounding, additive certification and compression, retuning, and reconditioning entry paths. Exact DP chart/time coordinates and the outward public DP result view are structural compatibility boundaries, not native error budgets. Move the native prescribed state tube bit-count check into the common precision preflight, so an invalid bound cannot appear to be a valid blocked reconditioning decision before dispatch. Legacy direct dispatch cannot bypass this check for explicit MP tubes. Add a C++ regression distinguishing incompatible precision from genuine parameter-limit blocking in standalone and coordinated reconditioning; no Python numerical tests or new algorithms. P8 remains responsible for complete cross-producer qualification and performance measurements.


### 2026-12-26 — P8 cross-producer qualification: correlated non-affine continuation

P7 completed its final decision-path and instantiation audit; all five workflows passed on 6e8fce1. Begin P8 by extending the existing MP non-affine correlated-clock/parameter regressions from Picard to the same seven production equation prototypes already used by the DP matrix. Each method and MP53/128/256 bit count uses a private solver clone, with interval and symbolic remainder, both ordinary and coordinated steps, and two-step continuation. Retain the analytic fibre and middle-section checks, inherited uncertainty, width and native composition budget checks, precision mismatch rejection and chart assertions. No new numerical algorithms, Python tests, dependencies or CI workflow changes. This increment exercises 84 method/precision/remainder/controller configurations (two steps each); coverage of affine combinations and other P8 policies and local-only performance qualification remain outstanding. New CI pending.


### 2026-12-26 — P8 cross-producer qualification: correlated affine continuation

Extend the existing affine correlated-clock and parameter fixture from the two Picard methods to all seven production equation methods, preserving the original Picard orders and refinement configuration and reusing the common prototypes for the other five. Each method, MP53/128/256 precision, interval/symbolic remainder and TRANSLATE/QR strategy gets an isolated solver clone. Preserve analytic endpoint and middle-section fibre checks, exact stationary row, carried physical mapping, clock correlation, chart and partition checks, and rejection of unsupported physical coordinate/endpoint combinations and mixed precision. The matrix contains 84 configurations with two successive accepted steps per configuration. No production algorithms, Python tests, dependencies or CI workflows changed. At publication of this increment, the preceding non-affine matrix had 17/18 jobs successful and no observed failure; remaining cross-policy qualification and local-only performance campaign stay open.


### 2026-12-27 — P8 cross-producer qualification: coordinated affine accuracy

The correlated affine matrix passed all five workflows at 98a72cf. Extend the existing MP coordinated affine dispatch fixture to the seven production equation methods, preserving both original Picard configurations. Reuse the common equation prototypes for the other five and isolate solver configuration by method and precision. Exercise MP53/128/256, interval/symbolic remainder, TRANSLATE/QR, endpoint-only and joint reach/endpoint targets (168 configurations), plus 42 implicit initial-chart preparation transactions. Preserve the existing zero-target stationary-row checks, physical composition certificates, shared symbolic remainder cancellation, exact duration, native precision and baseline sweeper isolation. This is the prepared candidate transaction test, not a claim of full accepted controller-history or retry qualification. No production algorithms, Python tests, dependencies or CI workflows changed. New CI pending.


### 2026-12-27 — P8 cross-producer qualification: partition continuation and recombination

The coordinated affine accuracy matrix passed all five workflows at 8b7c771. Exercise inherited parameter geometry with the same seven production equation methods in DP and MP53/128/256 and both interval and symbolic remainder. Produce an actual first step, then seed a two-leaf partition with a supplemental geometric certificate that demands half-chart leaves; no numerical model is modified. Continue from the same immutable accepted endpoint through each of STATIC, REACTIVE_REFINEMENT_ONLY and REACTIVE_ONE_LEVEL_RECOMBINATION. Check retained leaves versus a newly certified parent, original geometry immutability, full chart, exact duration, endpoint and intermediate-section analytic inclusion with inherited nonzero uncertainty, and native bound/model precision. 56 first steps and 168 continuations. The seed tests inherited geometry and recombination through actual numerical certification, not a claim that the same equation forces a fresh numerical split in every method. Existing discriminating fresh-split cases remain intact. No production algorithms, Python tests, dependencies or CI workflows changed. D25 free-input semantics remain a separate mandatory multifunction obligation. New CI pending.


### 2026-12-27 — P8 cross-producer qualification: correlated reconditioning

Extend the public MP correlated state/clock/fixed-parameter reconditioning regression from Taylor Picard to all seven production equation methods. Extract the existing common equation prototype fixture into a shared test header without changing its configurations; retain the original Taylor Picard configuration in the reconditioning matrix. Use an isolated solver clone per method and MP53/128/256 precision. Exercise interval/symbolic remainder and unframed/TRANSLATE/QR continuation (126 configurations), blocked and disabled reconditioning, incompatible auxiliary precision, independent clock/parameter error slots, retained source coordinate and subsequent continuation on the replacement chart. Preserve the existing analytic fibre and physical certificate assertions, native precision and input immutability. No production algorithms, Python tests, dependencies, benchmark or workflow changes. At inspection before publication of this increment, the preceding partition matrix repair had 13/18 jobs successful and five running, with no observed failures. New CI qualification pending.


### 2026-12-27 — P8 cross-producer qualification: directional continuation

Extend the existing public MP directional continuation regression to all seven production equation methods using the shared test prototypes and preserving the original Taylor Picard configuration. Isolate solver configuration by method and MP53/128/256 precision. Exercise interval/symbolic remainder and unframed/TRANSLATE/QR (126 configurations, each with a standalone step, a coordinated reconditioned step and a further coordinated continuation). Retain the dynamic row and explicit conserved direction, reach/endpoint chart and precision checks, analytic inclusion of both signs of inherited uncertainty before and after chart replacement, accepted controller report, original chart immutability, and mismatched-precision rejection. This is coverage of a conservative autonomous observable, not exhaustive directional-selection or nonlinear accuracy qualification. No production algorithms, Python tests, dependencies, benchmark or workflow changes. At inspection the preceding reconditioning increment had 11/18 jobs successful and seven pending, with no observed failures. New CI qualification pending.


### 2026-12-27 — P8 cross-producer qualification: accepted controller history

Extend the public MP controller history regression from both Picard methods to all seven production equation methods, preserving the original Picard configurations and reusing the common solver prototypes for the remaining five. Isolate the solver clone for every method and MP53/128/256 precision. Exercise interval/symbolic remainder and no frame/TRANSLATE (84 configurations). Each configuration checks the initial accepted report, mismatched precision rejection without changing the duration proposal, fork isolation, restored-factory recovery and independent accepted continuation, reset of duration history, composition-only and duration-only policies. Retain all original analytic endpoint, native physical error, chart and branch certificate assertions (five intended accepted steps per configuration). This is transaction-history and preflight rollback coverage, not a claim of forced numerical retry or all affine strategies. Previous partition and reconditioning exact-tip workflows completed successfully (18/18 each); directional continuation had 13/18 jobs successful and five pending, with no observed failures at inspection. No production algorithms, Python tests, dependencies, benchmark or workflow changes. New CI qualification pending.


### 2026-12-27 — P8 cross-producer qualification: actual Horner rejection and temporal recovery

Exercise every production equation method in DP and MP53/128/256 through the common numerical and controller paths (28 configurations, interval remainder, unframed). Use the actual polynomial field x'=y^2, y'=0 on [-1/8,1/8]^2 and a degree-one carried chart: the endpoint quadratic coefficient has magnitude h/64, so the 3/1024 composition budget separates h=1/4 from h/2. Keep the existing deterministic fixture and production Taylor SERIES partition rollback regression unchanged. The new matrix requires an archived genuine Horner failure with a native tail exceeding its allowance, one shorter-duration retry, independently certified physical endpoint errors and analytic inclusion, terminal prescribed-duration rejection without changing accepted history, and recovery by continuing the accepted state. No synthetic failure callbacks or replacement producers; no requirement that all nonlinear problems reduce by exactly one half. No production algorithms, Python tests, dependencies, benchmark or workflow changes. Previous directional continuation qualified (18/18); controller history had 15/18 jobs successful and no observed failures at inspection. New CI pending.


### 2026-12-27 — P8 cross-producer qualification: hard symbolic state tubes

Extend the existing native MP prescribed symbolic state tube test from both Picard methods to all seven production equation methods, preserving the original Picard configurations. Exercise MP53/128/256 and no frame/TRANSLATE (42 configurations) with a nonzero shared symbolic generator and an exact constant drift with a stationary row. Preserve initial-state exclusion, future-state exclusion, incompatible precision and accepted prescribed continuation checks. Add rejection on the carried second step with a hard physical upper bound 7/32 minus a native dyadic increment (2^-48 at MP53, 2^-80 at MP128/256), which admits the first endpoint but excludes a mathematically reachable second endpoint. Verify the accepted first map remains unchanged, recover with the admissible tube, and check analytic endpoint fibres for both generator signs. This separates hard caller constraints from internal existence evidence; it does not assert tight bounds must be accepted or that all methods use the same existence proof. No production algorithms, Python tests, dependencies, benchmark or workflow changes. Controller history qualified 18/18; actual Horner temporal retry matrix had 13/18 jobs successful and no observed failure at inspection. New CI pending.


### 2026-12-27 — P8 discriminating fresh splitting: native MP posterior contraction

Extend the existing DP posterior contraction discriminator to actual production MP53/128/256 transactions without modifying its analytic scenario: x'=x, carried x(0)=p(1-p), p in [0,1], order one, native tolerance 1/4, requested duration 1/2. With depth zero require rejection of the fixed duration and acceptance at the shorter adaptive duration 1/4; with depth one require the full fixed duration with two certified half-chart leaves. Continue at 1/16 and require independent parent recertification and recombination without modifying the original accepted partition. Check endpoint and intermediate-section analytic inclusion for five fibres, original chart, MP model and bound bit counts, and immutability of the exact carried input. No seeded partition, synthetic proof or completion callback. Retain the existing DP discriminator unchanged. Identical numerical outcomes here are test expectations for this selected exact dyadic example, not a requirement of general DP/MP parity or other methods. At inspection the actual Horner rejection matrix qualified 18/18 and the preceding hard symbolic tube matrix had 12/18 jobs successful, no observed failures. No production algorithms, Python tests, dependencies, benchmark or workflow changes; new CI qualification pending.


### 2026-12-27 — P8 discriminating fresh splitting: native MP classical and graded SERIES

Extend the existing DP odd-cubic discriminator x'=x, x(0)=p(1-p)(2p-1) on p in [0,1] to classical and direct graded SERIES at MP53/128/256 (six configurations), with fixed order one, start 1/2 and duration 1/8. Probe the actual production candidate and root/half-chart numerical certificates; select a strictly separating tolerance by native MP arithmetic, regenerate at that tolerance and require the root above tolerance and both halves certified. Require fixed rejection and a shorter positive adaptive step with depth zero, and full prescribed duration with two half-chart leaves at depth one. Check analytic endpoint and intermediate-section inclusion, original chart, native model and bound bit counts, and input immutability. No seeded partition, synthetic proof or altered production algorithm. Existing DP tests unchanged. The native separation and public-dispatch outcomes are test expectations pending CI, not an imposed general identity of DP and MP. At inspection previous posterior splitting had 10/18 successful jobs, hard symbolic tubes 15/18, no observed failures. No Python, dependencies, benchmark or workflow changes.


### 2026-12-27 — P8 discriminating fresh splitting: native MP ordinary and graded Picard

Extend the existing native MP odd-cubic production-certificate discriminator to ordinary Taylor Picard and Graded Taylor Picard (six additional configurations, MP53/128/256). Share the previously added classical/direct graded SERIES test transaction without changing its assertions or solver configurations; keep its separate test registration. For Picard use the existing DP discriminator's fixed ordinary iteration order two and graded order two with one refinement, rather than SERIES order one. Probe real root and half-chart certificates and select a strictly separating native MP tolerance; regenerate and require the same certificate separation at that tolerance, fixed-duration rejection and adaptive shortening without splitting, and the full fixed duration with two certified leaves when subdivision is enabled. Preserve analytic endpoint and intermediate-section inclusion, model/bound precision and chart/initial-model immutability. No inherited partition seeding or synthetic failure; no production algorithms, binding, dependency or workflow changes. At inspection the hard symbolic tubes and posterior splitting qualified 18/18 each; the preceding SERIES fresh-splitting point after compilation repair had 12/18 successes and no current failure. The new Picard expectations remain subject to CI. Separate continuation/recombination coverage already exists; this increment targets fresh numerical refinement.


### 2026-12-27 — P8 discriminating fresh splitting: native MP self-bounding SERIES

Extend the existing native MP odd-cubic production-certificate discriminator to Taylor SERIES Bounder at MP53/128/256 (three additional configurations), keeping all earlier SERIES and Picard assertions and configurations. Use the existing DP self-bounding discriminator's order one and deliberately restrictive external Euler Lipschitz tolerance 1/1024, which must not replace the method's own self-inclusion proof. In addition to root/half-chart certificate separation, fixed rejection, adaptive shortening, full fixed-duration split acceptance, analytic endpoint/intermediate-section inclusion and native precision checks, require unchanged root error under auxiliary bounding subdivision, the strict native error relation, and rejection of a real certificate exactly equal to the tolerance. Select the separating tolerance in native MP. No seeded partition, synthetic failure, production algorithm, binding, dependency or workflow changes. At inspection Picard fresh splitting had 13/18 successful jobs and classical/direct graded SERIES after compilation repair 17/18, no current failure. The new self-bounding expectations remain subject to CI. Separate continuation/recombination and invalid self-inclusion coverage already exists; this increment targets fresh numerical refinement and strictness.


### 2026-12-27 — P8 discriminating fresh splitting: native MP exponential SERIES

Extend the existing DP nonlinear exponential discriminator x'=x^2, x(0)=p(1-p)(2p-1), p in [0,1], to MP53/128/256 with the same baseline reference, spatial/slab degrees eight, duration 1/8, and start 1/2. Unlike the additive SERIES/Picard discriminator, the exponential correction trial ball and reference accuracy depend on the target, so search the same finite dyadic tolerance range [2^-22,2^-8] in native arithmetic and use a real root-rejected/two-leaf-certified candidate at the selected tolerance; do not derive a target from certificates obtained using a different trial ball. Expose the existing protected virtual MP producer through the internal friend test-access helper (also works with the final concrete ExponentialSeriesIntegrator); no new public API or numerical path. Require prescribed-duration rejection and adaptive shortening at depth zero, full prescribed duration at depth one, exact half-chart leaves and recombination at 1/1024, immutable prior geometry and input, native model and range precision, and analytic endpoint and initial/middle/final section inclusion. DP discriminator unchanged. No seeded partition, synthetic failure, production algorithm, binding, dependency or workflow changes. At inspection Picard fresh splitting qualified 18/18 and self-bounding SERIES after compilation correction had 13/18 successful jobs, no current failure. The MP expectations remain subject to CI. This completes publication of discriminating fresh-splitting coverage for all seven equation methods once published, not final P8 qualification.


### 2026-12-27 — P8 residual policy coverage: native MP Gronwall fresh splitting

Extend the existing shared MP odd-cubic discriminator to the direct Gronwall correction of Graded Taylor SERIES, separately registered from the direct SERIES case. Use the genuine DP Gronwall discriminator settings: fixed spatial/temporal orders one and residual evaluation degree three, x'=x, x(0)=p(1-p)(2p-1), duration 1/8, start 1/2. For MP53/128/256 certify root and both half charts with the actual Gronwall defect/Jacobian proof, choose a strictly separating native MP tolerance, regenerate at that tolerance, require fixed rejection and adaptive shortening at depth zero and full prescribed duration with two certified leaves at depth one. Reuse all existing analytic endpoint/intermediate-section, native precision, chart and immutability assertions; no changes to the earlier solver configurations or assertions. This qualifies a separate numerical certificate alternative within one of the seven integrators, not an eighth method. Existing independent Gronwall fallback and affine materialization regressions remain intact. No production algorithm, dependency, Python, workflow or benchmark changes. Previous self-bounding point qualified 18/18 after compilation repair; exponential fresh splitting had 8/18 successes and no observed failure at initial inspection. New test outcomes require CI. Remaining policy audit and user-local performance gate stay open.


### 2026-12-27 — P8 residual policy coverage: continuation from genuine MP numerical refinement

The existing cross-producer partition-continuation matrix uses supplemental geometry certificates on accepted maps; it does not require the initial numerical proof to fail on the root. Extend the shared fresh odd-cubic discriminator (classical SERIES, direct graded SERIES, ordinary Picard, graded Picard, self-bounding SERIES, direct Gronwall) at MP53/128/256 to continue the actual two-leaf result at duration 1/1024 with its original native tolerance. Run STATIC, REACTIVE_REFINEMENT_ONLY and REACTIVE_ONE_LEVEL_RECOMBINATION in independent solver clones (18 configurations, 54 continuation transactions). Require both retaining policies to preserve the two original leaves, and recombination to recertify the complete parent. Preserve the prior accepted geometry and endpoint handle after every branch; verify original chart, native model and range bit counts, and analytic endpoint/mid-section inclusion on every continuation using the existing shared result checks. Preserve all first-step assertions and method settings. Posterior and exponential SERIES already have genuine recombination regressions; this increment targets the shared additive/correction discriminator rather than claiming complete cross-product qualification. No production algorithm, binding, dependency, benchmark or workflow changes. At initial inspection Gronwall had 11/18 successes and exponential fresh splitting 16/18, no observed failures. New expectations pending CI.


### 2026-12-27 — P8 residual policy coverage: genuine posterior and exponential partition retention

Complete the retaining-policy complement of the existing MP posterior and exponential fresh-splitting regressions. For each of MP53/128/256, keep their qualified method-specific numerical discriminators and existing default recombination continuation unchanged. In independent solver clones, continue the same actual two-leaf result under STATIC and REACTIVE_REFINEMENT_ONLY at the original continuation duration (posterior 1/16, exponential 1/1024) and original native tolerance. Require both retaining policies to preserve the two original leaves, exact continuation time, immutable prior geometry and endpoint handle, and reuse the full existing analytic inclusion and model/range precision assertions. Twelve additional continuation transactions across six method/precision configurations. Together with the preceding shared odd-cubic continuation matrix, all seven equation methods and the direct Gronwall alternative now have explicit genuine-split retention and recombination coverage, subject to CI. No synthetic seeds, production algorithms, binding, dependency, benchmark or workflow changes. At initial inspection the preceding continuation matrix had 13/18 successful jobs, Ubuntu and macOS fully green and no observed failure. Remaining P8 work: review exact-tip functional results and complete the user-local performance gate; avoid expanding arbitrary Cartesian products without a concrete uncovered numerical contract.


### 2026-12-27 — P8 local performance screening: matched DP legacy/common and MP

Add benchmark_p8_integrators, a local-only paired screening executable for the seven equation methods. Match each method's order, exact tolerance 1/128, fixed requested grid and initial chart across DP legacy-entry (interval/unframed only), DP common and MP53. Extended mode additionally measures MP64/128/256; symbolic, TRANSLATE and combined policies use common paths only. Two analytic workloads: x'=x^2 on a positive scalar chart (eight steps of 1/32), and x'=p*x, y'=2*p*y+x^2 with a carried constant parameter (four steps of 1/32). Retain the carried result instead of restarting from its range. Validate the horizon, exact durations, dispatch geometry, native representation/precision and analytic corner inclusions at endpoint and final intermediate section. Warm up each path; five samples of two trajectories with alternating path order; validate outside timing and report median/min/max trajectory times and native decimal endpoint model error. Report failures as CSV rows, never compare shortened or unverified trajectories as equivalent workloads. Preserve the existing Picard benchmark output by extracting its native decimal formatting helpers unchanged into a shared header. No production algorithms or CI workflow changes. This is a finite screening matrix, not a claim of exhaustive performance or accuracy equivalence. Historical OLD/NEW long-horizon censored cases remain separate. Compile via the regular benchmark target, execute only on the maintainer's machine after exact-tip functional qualification. Start with interval primary, then extend precision and policy coverage in response to the measured results. Record checkout SHA, compiler, hardware and executable hash; no recursive clone/submodule commands. Prior retention complement was at 10/18 successful jobs, no failures, at initial inspection.


### 2026-12-27 — P8 performance follow-up: matched factory sweeping and isolated complexity telemetry

The maintainer's partial interval CSV has 36 successful rows and no exponential rows. A 4,156-sample macOS main-thread profile locates the expensive continuation in the legacy DP Exponential SERIES interval composition, with Horner multiplication, fused accumulation and expansion sorting; it does not measure degree growth or establish ultimate non-completion. The original benchmark also mismatched Graded Picard's DP degree-four zero-threshold factory with a uniform MP degree-eight threshold-2^-40 factory. Rebind the actual DP factory's recognized concrete absolute/graded sweeping policy at the selected MP precision, embedding its exact dyadic threshold, rather than imposing a uniform MP policy or using method-local retuning hints. Retain all DP prototypes and internal producer settings, workloads, grids, tolerance, validation and CSV columns. Report factory settings, path, precision, phase and sample index on stderr; during the existing untimed warm-up, report each step before invocation and actual elapsed time, endpoint and reach-patch maximum component degree and stored-term counts after completion. Add optional positional path filter (legacy_dp, common_dp, common_mp, all) for isolated local profiling; legacy is available only in interval mode. No artificial cap or exponential-specific compression is introduced; original uncapped composition remains observable. No measurement or workflow changes in CI, no production algorithm changes. MSVC narrowing correction already published; no failures at initial inspection of repaired tip. The corrected benchmark requires compilation qualification and local reruns; do not combine the old unmatched MP results with the corrected comparison or claim equivalent internal numerical work without further evidence.


### 2026-12-27 — P8 exponential reference versus carried sweeping discriminator

The completed uncapped scalar legacy run reached endpoint degree 6561 after eight steps; median trajectory time 43.96733775 s. The local exponential reference deliberately switches exact spatial forcing coefficients to TrivialSweeper before temporal assembly (affine_exponential_step.cpp); the spatial cutoff must not be reinterpreted as a total-degree space-time cutoff. The nonlinear residual evaluation already uses a distinct graded sweeper. This local reference restriction is not a requirement on the certified carried map. In particular Function's pinned composition evaluates the outer expansion on the inner Taylor arguments by Horner, and carried_flow_arguments embeds the preceding map and obtains its factory. The legacy box-only first step returns the local reference policy, hence subsequent substitutions inherit the uncapped policy; the configured solver factory alone does not establish a cap. Existing common native branch composition and coordinated budgeted Horner facilities should be reused, not replaced by an exponential-only kernel. Optional local output compression is not an intermediate composition cap.

Add a production-path discriminator with the scalar P8 field x'=x^2, initial [1/16,1/8], step 1/32, same local orders and tolerance. The original uncapped legacy path is exercised for two steps only and must exceed degree eight; a separate explicit identity carries a graded threshold policy (degree eight, threshold 2^-40). Check eight full steps, degree/policy on actual reach and endpoint models, endpoint and intermediate analytic inclusion, native precision and accumulated error, unchanged prior maps and geometry, for legacy DP, common DP, and common MP53/128/256. No production change, default change, benchmark timing, new dependency or workflow change. This is a discriminator, not a proof of all bounded-composition policy combinations or of an accuracy-budget rejection; qualify it before extending the shared controlled policy. Keep the original measured uncapped baseline. 


### 2026-12-27 — P8 explicitly matched carried-map benchmark

The test-only independent-carried-sweeping discriminator is published; its first exact-tip jobs are green with others pending. Add a separate interval-capped policy label to benchmark_p8_integrators. Start every measured trajectory from an explicit native identity or state projection on the same original chart (including fixed parameter coordinates in the timed workload), using GradedPolicySweeper with degree 8 and threshold 2^-40 in the chosen DP or MP precision. Keep each method's existing local numerical configuration and factory, including matched MP factory rebind, unchanged. The carried policy is independent of those settings. Construct the request outside timing and reuse the immutable request; verify actual native scalar sweep policy, degree and threshold on every warm-up reach and endpoint, and the final reach and endpoint of each timed sample outside timing. A lost policy or degree bound is a failed row rather than an apparently fast capped result. Preserve the old interval mode, all analytic checks, precision and time grid, repetitions, CSV columns and path filters. The policy label prevents mixing these results with the original uncapped baseline. This is a shared benchmark facility, not a production default or hard-coded exponential fix. Initially run only the scalar ExponentialSeries case in interval-capped mode, on the maintainer's machine. No CI timing or workflow change. Budgeted composition, rejection and symbolic/affine qualification remain separate production follow-ups.


### 2026-12-27 — P8 differential phase instrumentation

The matched carried-policy primary screen completed 42/42 rows; GradedTaylorPicard costs 3.096x/3.621x common DP versus legacy (scalar/coupled), ExponentialSeries 2.030x/2.073x. Extend existing inclusive AffineStepProfile with step, generation, certification, assembly, completion, local generation/certification, composition kernel, Picard auxiliary integral, point range, Jacobian and defect range. Preserve historical stage IDs and numerical operations. P8 optional final argument 'profile' executes a separate validated trajectory after uninstrumented samples, prints inclusive stage totals and counts, and requires the same final model error; preserve CSV schema. Stages are nested and not additive. The existing legacy local attempt and assembly timers provide comparators; Exponential now also records its legacy local attempt. No benchmark execution in CI. Parent CI fully successful. Further functional profile assertions and finer attribution remain follow-ups; no measured attribution yet.


### 2026-12-27 — P8 G1: first actual graded-Picard stabilisation discriminator

The approved optimisation programme prioritises the integrator's own inexpensive validated Picard inclusion before defect bounding. Historical ROBE25-1 and CVDP demonstrate competitive graded Picard local performance; the current matched P8 profiles identify explicit defect bounding as a major regression source. First expose the existing DP proposal boundary analogously to MP and route the actual DP producer through it; both still call the same native recurrence. Add one functional discriminator at order two, zero threshold, centre-matched dyadic scalar linear field, DP53 and MP53/128/256. Compare the represented sparse expansions on the same chart and precision at the retained validation and refinement points, not just degree or term count; change one constant coefficient for a negative control. No proof changes, no early return, no performance execution in CI. The initial hypothesis of stabilisation for this exactly representable case is subject to the actual regression; the wider nonlinear, coupled, offset seed, threshold and inclusion tests remain G1 follow-ups. Parent CI had ten successful checks and eight pending with no observed failures before development. No local execution.


### 2026-12-27 — P8 G1: broaden the represented-centre discriminator

The first G1 discriminator has passed eleven exact-tip CI jobs, including DP/MP functional tests in completed Debug/Release jobs, with seven pending and no observed failure. Extend the actual producer test (not a second Picard implementation) across DP53 and MP53/128/256: a deliberately offset supplied seed must change the order-two polynomial at the mandatory validation update, then stabilise on the following update for this linear field; a positive absolute threshold must actually remove a term, with independent centre equality checks; a coupled dyadic quadratic/linear field exercises all output components, with a second-component negative control. The original centred zero-threshold case remains. The assertions are hypotheses for these selected cases, not a universal polynomial-stationarity theorem. No acceptance or certification changes. Analytic fields, non-identical-centre inclusion and direct-certificate rejection/recovery remain to qualify. No local execution or CI benchmark execution. G1 remains open; G2 must preserve valid direct inclusion and sound domain-scoped fallback. The all-seven-integrator overhead remediation remains a mandatory subsequent P8 gate.


### 2026-12-27 — P8 G1: lean functional precision coverage

The maintainer requests avoiding repetitive functional tests at multiple MP bit counts. Retain the full G1 scenario set in DP and one representative MP precision (128 bits); remove the redundant 53- and 256-bit repetitions. Apply this coverage rule to subsequent ordinary functional regressions, adding distinct MP precisions only when the property itself depends on the bit count, precision propagation, conversion or a specific regression. Equal-significand DP53/MP53 performance comparisons and higher-precision performance experiments remain local benchmark tasks. No numerical changes, no removed scenario, no benchmark or workflow changes.


### 2026-12-27 — P8 G1: validate the direct native tube inclusion primitive

Retain the actual validated radii from each existing graded Picard update, aligned with the retained points. Introduce a DP/MP-parametric sufficient inclusion check on identical charts and precision: require finite point coefficients and finite nonnegative radii, reject radii larger than the outer radius, compare equal stored expansions directly, otherwise reuse the existing validated Function TaylorModel refines operation (coefficient difference plus error norm). False is inconclusive; the operation alone is not a Picard existence certificate. Reject incompatible charts, dimensions and precision rather than mixing native representations. Add positive and negative controls for equal and different polynomial centres, invalid point/radius evidence, and one analytic sin(x) candidate in DP53 and MP128. Analytic stationarity is observed, not imposed. The existing integrator certificate still runs unchanged; the direct criterion is not yet used to accept a step. Function remains pinned at 35c7252319a247775dcfb72d3b2765016e27bb29. No local execution or benchmark. Next qualify the direct full-tube existence proof, ensure hard bounds and domain restrictions remain valid, and preserve the existing leaf-specific fallback before changing acceptance or removing auxiliary work. G1/G2 qualification and all subsequent performance gates remain open.


### 2026-12-27 — P8 G2: independent direct full-chart existence certificate

Extract the native trial rectangle and admissible-bound checks, and the field differential on the state hull and slab suffix, for reuse by the existing defect proof and the direct proof. Retain the actual input radii of the first native image separately from the independently adjustable defect trial. The direct full-reference-chart certificate requires inclusion of that actual first validated image in the original tube, finite field value and state Jacobian on the enclosing rectangle, and valid final native radii. Subsequent validated integral images enclose the fixed point once existence is established. Expose internal DP/MP qualification entry points, not a new public policy. Test an exactly integrable constant field, analytic samples and rejection of an inadmissible hard tube, altered trial or insufficient image, using DP and MP128. Existing producer acceptance remains defect-based; no fallback or auxiliary computations removed. Function remains pinned at 35c7252319a247775dcfb72d3b2765016e27bb29. Parent functional CI 18/18 successful. Direct proof qualification pending; no local execution or benchmark. Next validate actual direct-proof applicability and preserve restricted-observation fallback before selecting the new certificate in production.


### 2026-12-27 — P8 G2: budget-aware common certificate selection

Forward the actual transaction's current native local error budget and strictness to certificate selection, including after a completion restart. Keep the two-argument certificate contract for existing producers and callbacks. Provide one shared preferred/fallback selection operation: avoid evaluating the fallback when the preferred complete local envelope fits, attempt the stronger certificate on the same candidate and observation otherwise, retain valid above-budget evidence when the fallback is inconclusive. The common transaction remains responsible for final tolerance checking, geometry and duration. Add lightweight regressions for preferred success, strict boundary, reach above tolerance, recovery, absent fallback and actual transaction dispatch. No numerical producer has switched certificates yet; the next increment connects graded Picard through this mechanism. Function remains pinned, no benchmarks or local execution. Parent CI had no observed failures at development start.


### 2026-12-27 — P8 G2: select direct graded Picard certificate in the common additive producer

Connect the full-chart direct certificate to both DP and MP graded Picard producers through the same generic additive adapter. It is attempted on the root observation only, after validating native observation coverage. Reuse the common complete additive error-envelope construction and the active transaction tolerance, including strictness; if the preferred proof is unavailable or above budget, run the established integral-defect certificate on the same candidate and observation before allowing common geometry or time adaptation. Restricted leaves retain the existing defect proof; do not retry an identical global proof for every split leaf. Keep existing admissible-bound checks and the producer-independent acceptance transaction. DP and MP use one shared implementation of the numerical proof. Add actual-producer regressions in DP and MP128 for the exact constant field: zero defect range calls on an affordable direct root proof, fallback on strict zero budget, and defect certification on a restricted leaf. The unswept integral auxiliaries are still generated eagerly; G3 will address this separately, preserving genuine fallback. The full-chart direct route may return different radii from the defect route, and the performance impact is not yet measured. Function remains pinned at 35c7252319a247775dcfb72d3b2765016e27bb29. No local execution or benchmark. Qualification pending.


### 2026-12-27 — P8 G3: construct graded Picard integral defects only on demand

Store the immutable original native recurrence, projection and suffix at the selected precision, with one shared transaction-local lazy defect cache. Generation and successful direct certification no longer evaluate any unswept auxiliary integral. The first genuine fallback constructs the original inclusion and update defects using precisely the previous unswept arithmetic and ordering; subsequent restricted leaves reuse these global defects, not their local bounds or certificates. A thread-safe once flag publishes only complete evidence; candidate copies share the recurrence, while trial radii remain independently adjustable. Ordinary Taylor Picard remains unchanged. Preserve existing point and defect tests, including the zero-time analytic defect check. Extend the actual DP/MP128 producer regression to require zero auxiliary calls during generation and direct root certification, exactly one per retained update when fallback first runs, and zero additional auxiliary calls on a subsequent restricted leaf. No new acceptance, geometry or precision policy. Function remains pinned at 35c7252319a247775dcfb72d3b2765016e27bb29. No local execution or benchmark. Qualification pending.


### 2026-12-27 — P8 G4: reuse fixed Picard integral and remainder kernels

Separate the common Picard remainder propagation into preparation of the validated defect and state-Jacobian magnitudes on one observed rectangle and application to native radii, preserving the existing upward arithmetic order. Ordinary Picard uses the same kernel for its individual updates. Graded Picard reuses the auxiliary integral for successive exactly identical stored point models, and reuses the observed remainder kernel for successive identical point AND defect models (including their represented errors). No reuse across different observations, fields, charts, durations or precisions. Equality requires finite exact stored coefficients and identical errors, not equal degree or number of terms. Retain every radius update and acceptance check. Add DP/MP128 controls for changed coefficients and errors; on the actual constant-field fallback require one auxiliary integral and one defect-range evaluation for the entire observed recurrence. This is the first G4 increment; the primary swept native recurrence still recomputes its polynomial coefficients. No change to Function pin, no local execution or benchmark. Qualification pending.


### 2026-12-27 — P8 G4: reuse an exactly stationary native Picard image

After the mandatory actual validation update, skip a repeated swept composition and antiderivative only when the previous validated image is exactly the same represented tube as its input: identical finite polynomial models, chart, precision and finite component radii. The existing validated image is then valid for the identical input. Preserve the logical recurrence evidence, configured iteration cap and relative-improvement decision. Diagnostics retain actual field and model evaluations. Count actual primary compositions/integrals through the existing SeriesRecurrence profiling stage. DP and MP128 tests distinguish an exactly stationary constant field (three actual updates rather than four, with two logical retained updates) from a stationary polynomial whose radii change (all four actual updates remain necessary). This does not yet avoid coefficient work when only the radius changes; doing so requires a certified error-only composition rule and must not weaken native accuracy or invalidate the fallback. Function remains pinned at 35c7252319a247775dcfb72d3b2765016e27bb29. No local execution or benchmark. Qualification pending.


### 2026-12-28 — P8 G4: reuse complete stationary Picard defects

Reuse the complete validated unswept integral subtraction in the lazy recurrence only when its input and target point models both exactly match those of the preceding defect. The initial self-inclusion supplies the first cached defect. Carry the adjacent-model comparison forward so the next integral decision does not repeat that comparison. Retain every logical evidence entry and its existing order; changed target or changed input still constructs a new defect. Add an opt-in PicardDefectConstruction profiling stage and DP53/MP128 checks on the actual constant-field fallback (one construction instead of three, no construction on direct proof or subsequent leaf) and offset seed (two integrals and three constructions because each pair changes). The primary swept recurrence is unchanged. For changing radii, coefficient replay still needs an operation-level independence contract: a range-dependent analytic approximation or sweep may change the selected coefficients and its validated rounding/truncation charges. Do not equate exact observed centre stationarity with such a contract. Function pin unchanged; no local execution or benchmark. Qualification pending.


### 2026-12-28 — P8 G4: refresh only changed Picard defect bounds

Separate the common integral-defect magnitude calculation from point-range and state-Jacobian preparation. Within one fixed observed chart, preserve a successfully prepared kernel's Jacobian when the previous and current point models match exactly, even if the target/defect changes; refresh only the defect bounds. An exact unchanged defect retains the entire kernel. Changed points use the original full preparation, and each observation starts with fresh evidence. Keep the native upward radius recurrence and its acceptance checks unchanged. DP53/MP128 regressions use the actual offset-seed recurrence and compare each refreshed kernel and its radius application with fresh preparation; expect two point ranges and Jacobians instead of three, and all three defect ranges. No changes to the primary swept recurrence or dependency closure. No local execution or benchmark. Qualification pending.


### 2026-12-28 — P8 G4: stop configured graded recurrence at an exact fixed tube

Extend exact-image reuse to the configured-order part of the primary recurrence. Compare the complete finite native input and output tube before replacing the input, with no point-model copy or separate radii allocation; stop the remaining configured iterations only on exact equality, including every represented radius. The mandatory actual validation update remains unchanged, and diagnostics still execute every configured and refinement update. DP53/MP128 regressions compare order five against order two for an exactly stationary constant field, requiring three actual evaluations instead of seven (unoptimized diagnostic path), identical retained point and radius evidence, and unchanged changing-radius negative control. DP diagnostics also directly compare the unoptimized order-five path. No assumption of independence of coefficients from changing radii; that general replay remains open and requires an explicit certified Function operation contract. No local execution or benchmark; Function pin unchanged. Qualification pending.


### 2026-12-28 — P8 G4: bounded fixed-centre integral-image replay discriminator

Introduce an experimental capped radius-only image kernel using the actual unswept integral defect and the existing common Jacobian/defect propagation arithmetic. Unlike propagation of error about an already enclosed solution, the image of every admissible input function requires a rectangle enclosing the fixed point plus the full componentwise input cap; construct it outward at the native precision on the complete wide chart, and reject radius vectors outside that cap or insufficient duration. The integral defect must correspond to the chosen target and the midpoint integration anchor. Assemble the shared kernel from the one already computed point range; do not duplicate the upward recurrence. DP53/MP128 regressions use the actual stationary linear Picard recurrence with changing radii, compare each image radius against the native update (report, not impose equality), check analytic perturbed images on both sides of the time anchor, reject an excessive radius and too-short duration, and check one point range, one Jacobian and one defect range for the prepared replay. This is a certified alternative image bound under the stated differentiability and defect contracts, not an exact replay of range-dependent Function coefficient decisions, nor an existence certificate. Do not select it in production or conclude G4 until numerical quality and net preparation/replay cost are compared. Function pin and primary recurrence unchanged; no local build or benchmark. Qualification pending.


### 2026-12-28 — P8 G4: local matched-input replay cost/quality discriminator

Add a standalone local Release benchmark of the actual retained graded Picard stationary suffix, with constant, linear, coupled polynomial and analytic fields, orders 2/4/8 and zero/positive absolute thresholds. DP53, MP53 and MP128 are measured independently. Reconstruct the existing swept image on each recorded changing-radius input and require exact equality of the retained native polynomial and radius before comparing. Exclude exact fixed images (already optimized) and report nonstationary/unavailable cases explicitly. Compare radius-only replay on identical inputs without feeding back changed radii; print native precision radii, per-component caps and separate timings for native batch, replay including fresh unswept defect construction and kernel preparation, preparation plus first application and reuse only. Alternate paired timing order; output directly to stdout. This is a local microbenchmark, not a full adaptive trajectory or an activation decision. No production, dependency or workflow changes; CI may compile but must not execute it. Measurements by the maintainer only. Qualification pending.


### 2026-12-28 — P8 G4: isolate defect bounding method and preparation cost

Maintainer partial local results on the original Bernstein benchmark show the preparation-inclusive replay losing every completed timing comparison; analytic DP53 order eight with zero threshold takes 660272 us versus 897 us native (about 736x). The macOS sample identifies the MP defect Bernstein conversion and unswept integral construction as hotspots. Do not select this replay in production. Expose the defect bounding method through the existing common magnitude/assembly kernel and experimental capped replay, preserving the Bernstein default for existing callers and unchanged point-range/Jacobian/recurrence/acceptance policy. Compare Native and Bernstein in the same benchmark with identical retained inputs, precision and cap. Default Native-only for a quick screen, explicit --bernstein or --both for a potentially expensive control. Reduce to five samples and two repetitions without dropping any of the 72 configurations per method; flush BEGIN/STATUS and quality before timing and emit separate untimed preparation stage profiles. DP53/MP128 regressions exercise both bounding selections with the same analytic image inclusion, cap and duration checks. No change to production selection, dependencies or CI workflows. No local execution by assistant; cost and quality pending maintainer results. Sweeping the integral defect is a separate subsequent experiment, not conflated with changing its bounding method.


### 2026-12-28 — P8 G4: isolate certified auxiliary sweeping

Maintainer complete Native/unswept campaign: 72 configurations, 54 measured and 18 exact fixed tubes. Preparation-inclusive replay faster for 12/18 linear, 8/18 coupled polynomial, 0/18 analytic cases. All 204 sampled component radii are smaller than their matched native values (some differences are extremely small); these are matched inputs, not feedback or trajectory quality. Analytic median slowdown 27.61x, maximum 118.84x. MP128 order eight zero-threshold preparation profile: auxiliary integral 1162647 us, defect range 929 us, total replay batch 1150129 us against native batch 23625 us. Thus Native bounding removes the first bottleneck but exposes unswept composition as dominant. Make the auxiliary recurrence's sweeper an immutable optional policy at construction, sharing the existing integral, subtraction, lazy cache and radius arithmetic. Default unswept remains unchanged for production; experimental graded policy charges discarded terms using Function's validated arithmetic, never overwriting the retained centre. Benchmark defaults to --native --swept, with explicit --unswept control, all 72 configurations and existing 5x2 timing; identify defect policy in every row. DP53/MP128 regressions exercise real cubic tail charging and analytic sine image inclusion with fixed point and capped perturbations in both time directions. No production activation, dependency changes or benchmark execution in CI. Compare cost/quality with the supplied Native/unswept CSV before any activation; qualification pending.


### 2026-12-28 — P8 G4: causal replay feedback and post-detection timing gate

The complete local swept/native matched-input campaign is faster in 35/54 cases, including all 18 analytic cases, but all analytic comparisons replace two retrospectively selected stationary updates; the first normally establishes stationarity and is not avoidable. The median estimated preparation-plus-first/mean-native-update ratio is 1.213, not a direct measurement. Do not select production replay on this evidence. Factor the exact existing cap/improvement stop into a shared helper; add experimental radius-tail feedback (each input is its previous replay output, cap failure is inconclusive), with DP53/MP128 dyadic contraction, cap, and stopping boundary regressions. Add a distinct --causal benchmark mode: inspect chronological actual native transitions, select the first stationary changing-radius observation that permits another refinement, cap at the observed current radii (no future radii), reconstruct and verify the actual native remaining tail, then time both tails including fresh replay preparation. Record distinct update counts and final native/replay radii and flag differing centres; failed replay is inconclusive, not a successful alternative. Keep matched mode and production recurrence/acceptance unchanged apart from factoring the stopping rule. This is a causal microbenchmark, not a whole integrator speedup or solution certificate. The structural direction remains capturing reusable operation-level evidence in Function during the obligatory composition; inspect and coordinate the active Function model-contract campaign before touching its main. In particular _ifma has a reusable coefficient-magnitude/cross/linear charge recurrence, but aggregate diagnostics cannot reconstruct independent fixed charges, and budgeted sweeping or range-selected analytic series may alter coefficient decisions. No dependency/workflow changes, no local execution by assistant; G4 stays open.


### 2026-12-28 — Orthogonal muted Logging cleanup: frozen comparison harness

Remove direct production Logging use without replacing it by another logger. Preserve structured profiling, evidence, exceptions and numerical algorithms. Tree/Threading still bring Logging transitively, and Benchmarking may use it independently; do not change dependency pins or remove Tree. Freeze a temporary local benchmark before removing logging: GradedTaylorPicard, constant and linear fields, DP53, orders 4 and 8, explicit fixed step and bound, legacy direct flow and common numerical producer, same default disabled solver diagnostics, explicit logger muting before warm-up, nine samples of 128 steps, raw CSV and native coefficient/domain/remainder snapshots outside timing. Compare OLD/NEW with identical benchmark source and dependency closure; compare paths separately, check the exact snapshots and all individual sample times, do not claim a speedup before local measurements. CI may compile but must not run this benchmark. Remove the temporary harness once the maintainer has collected the comparison. G4 remains suspended until F6a is qualified and Integration's Function pin is separately updated and qualified; no Function changes here.


### 2026-12-28 — Remove direct production logging

Remove all identified production Logging macros and includes, including the diagnostic-only GradedTaylorPicard switch, DP downcast, coefficient counting and extra common-path composition. Preserve the ordinary recurrence, exact fixed-image shortcuts, stopping counters, structured profiles, proof evidence and exception messages. Update diagnostic-specific tests to retain analytic inclusion, clone equivalence, and exact stationary recurrence checks with bounded/unlimited refinement and multiple configured orders; retain DP/MP coverage. The temporary muted benchmark and all dependency pins remain unchanged. Logging remains a transitive dependency through Tree/Threading and a benchmark dependency. No Function changes, no G4 activation. Qualification pending CI; performance measured locally by maintainer only.


### 2026-12-28 — Muted Logging measurement and temporary harness retirement

The maintainer supplied old.csv and new.csv from the frozen DP53 graded Picard harness (OLD e15e4638807a3e42d956b0033fe216dc4671d8a1, NEW corrected L2 tip 671d8ff5d64e0f331d944a57c6ce6d07c694552e). Integration gitlinks, benchmark source and helper blobs match. Effective local checkout/compiler/binary hashes were not supplied with the CSVs, so this is not independent verification of the full runtime provenance. Both files contain eight complete configurations, nine samples of 128 steps each per configuration, and all reported medians recompute exactly. All 208 snapshot records (40 domain, 24 error, 144 coefficient) are identical, including the two snapshots per case before and after timing. This is equality of serialized model evidence, not a proof of bitwise identity for all internal data or soundness over arbitrary workloads.

| Field | Path | Order | OLD median us | NEW median us | Time reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| Constant | legacy DP | 4 | 98.736648 | 87.877930 | 11.00% |
| Constant | common DP | 4 | 77.790039 | 77.391922 | 0.51% |
| Constant | legacy DP | 8 | 131.178383 | 121.950523 | 7.03% |
| Constant | common DP | 8 | 80.197914 | 78.614258 | 1.97% |
| Linear | legacy DP | 4 | 133.639000 | 124.704422 | 6.69% |
| Linear | common DP | 4 | 146.051437 | 144.228187 | 1.25% |
| Linear | legacy DP | 8 | 210.010094 | 192.332359 | 8.42% |
| Linear | common DP | 8 | 256.581375 | 248.511719 | 3.15% |

Median of the four case-level time reductions: legacy 7.73%, common 1.61% (unweighted, not an aggregate workload speedup). NEW medians are lower in all eight cases. All nine NEW samples are below all nine OLD samples for three legacy cases (constant order 8, linear orders 4 and 8) and common linear order 8. Constant legacy order 4 shows marked warm-up drift; using only the final six samples as a sensitivity check still gives 10.32% reduction. The analogous last-six common reductions are -0.09%, 0.72%, 1.14%, 2.06% (constant 4, constant 8, linear 4, linear 8). Do not interpret the smallest common-path differences as established speedups; the single sequential OLD/NEW comparison is not randomized and cannot exclude system drift. Results support keeping the production cleanup; no universal or MP speedup claimed. CSV SHA-256: OLD 350a27ad140b27ce80a9da960394fc65633af3d58a7ef9a7ab705097e903fc48; NEW ad97226c11c356e586ac7b41a4029c78c61a6dc70c43190b34b9edbdc63b0244.

Retire only the temporary benchmark source and its CMake registration, preserving the original frozen harness in Git history, all regular benchmarks, structured profiles, numerical tests, dependency pins and workflows. L4 measurement complete; L5 publication and CI qualification separate. No Function change or G4 resumption; Logging remains transitive through Tree/Threading. 


### 2026-12-28 — F6a Function adoption: compatibility baseline before G4

Maintainer explicitly authorized updating Integration's Function dependency and resuming the integrator improvement campaign. F6a implementation is complete per Function's design journal; final upstream functional qualification remains distinct (at adoption check: 16 successful, 2 pending, no known failures). Pin Function d83172d46aa6a2a036b0ac0569b8582b7af8b063 in place of 35c7252319a247775dcfb72d3b2765016e27bb29. Its dependency closure retains Integration's shared Build and Foundation pins. Migrate the experimental graded Picard replay, its exact DP/MP regression and the splitting comparison to the new bounding API: these existing paths used Taylor patches, for which the old explicit Native subbox query selected ordinary Taylor range after restriction. Select the mathematical Taylor method explicitly, not a basis-dependent Native alias; old Combined was the intersection of that range with Bernstein, now express it as BoundingPolicy of Taylor and Bernstein. Benchmark CLI/CSV labels now use --taylor (replay), taylor and taylor-bernstein (splitting); historical CSVs and journal labels retained. Bernstein and apply paths unchanged. Do not equate old and new results or timings across the Function revision: its bounding kernels and dependencies have evolved. No algorithm or certificate policy changes in production Integration and no G4 implementation in this commit. First qualify this compatibility baseline, fix incompatibilities or numerical regressions, and require upstream F6a functional qualification before G4a–G4d evidence work in Function. Subsequently re-pin, qualify G4e–G4f and G5–G7 on graded Picard before M1a; preserve orthogonal basis/approximation/bounding/precision contract and DP domains. No Bernstein storage prerequisite, no separate-preparation replay activation.

### 2026-12-29 — Matched DP P8 attribution before G5–G6

The local primary recurrence and certificate profiles did not establish a causal replay speedup. Inspect the ordinary additive producer: it constructs local forward reach/endpoint maps, then carried interval composition; symbolic assembly instead consumes the local maps. The no-composition `carried` copy, duplicate local/carried envelope computation, map materialization and physical completion are candidates for audit, not established removable work. The direct graded Picard certificate uses retained validated images and a tube differential; its defect-based fallback builds lazy auxiliary evidence. Preserve both proofs. Do not equate different certificates or representation complexities with infrastructure overhead.

Extend the existing P8 harness with `paired_dp` selection for interval and interval-capped only, running legacy DP and common DP in the same process with alternating sample order, without MP timing. Emit individual timing and endpoint-error observations after the timed region, and retain zero stage counts in paired profiling. Existing scalar and coupled analytic workloads, solver settings, step checks, carried-policy checks and output summary schema are unchanged. The capped chart is separately reported; do not combine it with uncapped results. Compare measured work, degrees/terms, analytic inclusion and output errors before attributing a speed difference. The workloads are not guaranteed to exercise the defect fallback: inspect actual profile counts and obtain a genuine fallback case if needed, rather than forcing it and calling it production performance. No numerical path, Function dependency or CI workflow changes. Timing exclusively local to maintainer; no claim of speedup or G5/G6 closure.

### 2026-12-29 — Shared additive candidate storage and identical-map certification

The matched DP53 scalar/coupled trajectories at 95168b8 show common median excesses of 21.33%, 25.49%, 22.76% and 19.07% (interval scalar/coupled, capped scalar/coupled). All twenty paired comparisons are slower for common, with comparable endpoint errors, final degrees and term counts; no independent executable/dependency hashes supplied. The generation residual includes necessary composition and other work, not just overhead. Zero auxiliary defect evaluations; no fallback coverage in these cases. Full data and limitations retained in integration_plan.md.

First remove demonstrably redundant work in the common additive adapter, shared across all seven methods and DP/MP. Store a distinct carried map set only when actual interval composition was performed; fresh interval candidates use their own immutable local maps, and symbolic candidates do not allocate an unused duplicate. When local and carried are identical, copy the already validated error envelope instead of repeating its arithmetic; preserve the two logical budget reports and skip only the duplicate corrected-range check on the very same map and error. Distinct composed maps still receive independent envelope and corrected-range validation. In the single-point construction calculate the independent endpoint before moving the forward reach into its vector, avoiding initializer-list copying. No change of restriction, endpoint definition, candidate selection, proof radius, composition operands, retention, fallback, or numerical policy. Existing DP/MP regression suites are the functional gate; no new numerical algorithm or claimed speedup. The no-composition improvement applies mainly to fresh and symbolic candidates, not most measured carried interval steps. Next audit repeated branch argument construction and other generation costs before deciding further changes. No Function, dependency or workflow changes; performance measured locally by maintainer only.

### 2026-12-29 — Assemble native unconditioned flow arguments in one vector

The existing normalized branch preparation in `flow_argument_coordinates.hpp` appends every independent time, persistent parameter and fresh input coordinate with a separate erased scalar join. Each join constructs a new vector and copies all previous Taylor components. For the unconditioned native branch, allocate the final vector once, copy the embedded state components once, and assign each exact structural coordinate to its final position. Share the coordinate-index calculation with the generic/conditioned path; retain its existing joins and all chart checks. Keep the existing rounded-coordinate normalization, sweeper, native precision, state remainder, and reach/endpoint separation. No cache, no changed certificate or composition kernel, no claim of speedup. Add a DP and MP128 exact stored-model comparison against the former sequential joins, including both time positions, a fresh input suffix, rounded chart endpoints and the independent endpoint. No Function or dependency change; functional qualification by CI, timing by maintainer only. G5–G7 and all-seven P8 remain open.

### 2026-12-29 — Retain concrete native composition arguments directly

The batched argument builder still wrapped a freshly constructed Taylor vector in an erased patch; `native_additive_branch` immediately recovered the concrete type and copied it into the retained operands. Allow the same internal builder to return the owning concrete type for that consumer, bypassing the intermediate erased wrapper and explicit deep copy in the unconditioned batched path. The default erased API, initial embedding, conditioned construction and geometry checks remain unchanged; where the old erased construction is needed, recover an owning concrete value as before. Preserve the native precision checks before and after preparation, original or normalized outer chart, independent reach/endpoint operands and immutable evidence lifetime. Extend the existing DP/MP128 exact argument regression to compare both return forms against the previous sequential joins, including stored coefficients, errors, sweeper and chart. No change to numerical recurrence, certificate, fallback or composition arithmetic, no cache or new dependency. No claim of measured speedup. Once qualified, compare the cumulative optimizations locally on the frozen paired DP workloads before additional speculative generation changes. G5–G7 and all-seven P8 remain open.

### 2026-12-29 — Retain the full-chart carried state observation

The cumulative local DP53 OLD/NEW measurements after three structural optimizations leave a ratio-of-medians common/legacy excess of 14.08–16.39%; all twenty NEW paired rounds favor legacy. All fourteen active dependency HEADs and observed endpoint errors match between revisions; timings vary even for legacy, so no precise causal speedup is established. The generation residual excluding local generation and composition kernels is still about 25–29% of step time, not all avoidable. Full data and limitations in integration_plan.md.

The shared ordinary additive producer computes both the default range and an explicit Bernstein depth-zero full-chart state observation when building the proposal rectangle. Retain the latter independently of the hull and reuse it only on the identical full carried chart of the immutable candidate. Source audit: all seven ordinary producers retain the supplied mapping as their splitting map by unchanged value-copy; FunctionPatch copy clones the represented model rather than retaining pointer identity. Document this contract. A proper subleaf and fresh request still obtain their own observations. MP state/parameter assembly consumes the retained native range at its actual precision; fixed/conditioned parameter evidence is still generated on each leaf. DP GradedTaylorPicard opts into the shared observed-state argument; the preferred and fallback certificates receive the same leaf observation without recalculating it. Other DP evaluator signatures are unchanged. Keep both initial bounding methods, the proposal hull, proof selection, chart containment, precision, certificate and error budgets unchanged. No general cache or Function change. Add DP/MP128 regression for exact full-chart reuse, subleaf/fresh recomputation and native parameter assembly against direct observations, including DP exact-chart adapter. Existing cross-method tests remain the gate; no local performance claim or fallback coverage claim. G5–G7 and all-seven P8 remain open.

### 2026-12-29 — Adopt the common carried-state observation in three further DP integrators

The full-chart carried-state evidence change is functionally qualified at the corrected tip (18/18). Extend the existing explicit observed-state opt-in to TaylorPicard, TaylorSeries and TaylorSeriesBounder. The common producer now supplies their already validated Bernstein state box, reusing it for an identical full chart and recomputing for proper subleaves or absent evidence. The classical and self-bounding series leaf-domain entry points remain available and forward their own observations into the same certification implementations; no duplicate proof algorithm. TaylorPicard's private evaluator accepts the common state observation directly. Existing parameter observations, independent numerical proofs, acceptance budgets, native MP paths and chart geometry are unchanged. DP GradedTaylorSeries (including its alternative Gronwall candidate), PosteriorTaylor and ExponentialSeries remain to migrate because their parameter/variant observation contracts require a separate audit. Use the existing exact DP/MP128 observation regression and producer leaf, conditioned and cross-method functional suites as the gate; no new numerical test matrix. No Function, dependency or workflow changes and no performance claim before local measurement.

### 2026-12-29 — Complete the common DP carried-state observation contract

Extend full-chart Bernstein evidence reuse to GradedTaylorSeries (SERIES and Gronwall variant), PosteriorTaylor and ExponentialSeries. Retain the original carried leaf alongside the state observation so posterior and exponential certification can assemble fixed-axis or independently certified conditioned parameter evidence without repeating the state range evaluation. Preserve Gronwall's rejection of conditioned observations. The graded SERIES leaf-domain compatibility entry point forwards into the same certification implementation. Remove the temporary opt-in and signature probing: all seven DP producers consume the common observed-state contract, while MP retains its native range contract. Extend the existing observation regression for DP fixed and conditioned parameter assembly, including a split parameter axis and a conditioned chart lacking a parameter axis. Parent CI 18/18; new qualification and measured performance pending. No Function, dependency or workflow changes. G5–G7 and all-seven P8 remain open.

### 2026-12-29 — Embed carried state components directly in native composition arguments

The full-chart observation reuse is qualified at 5fc5b0c (18/18). The matched local DP53 two-block campaign reported residual paired-median common/legacy excesses of 13.65%, 14.98%, 15.42%, and 12.75%, with all forty NEW pairs still favoring legacy. Source attribution: SingleFlowIntegratorBase::_unconditioned_step composes the already certified local flow once, and validated_integration_step derives its endpoint by partial evaluation of the composed reach. The common additive path separately composes the original point on its forward time slab and the independently prepared local endpoint before attaching covering-scoped corrections. The 7/3/8/4 versus 14/6/16/8 kernel counts therefore do not establish duplicated arithmetic with identical operands or errors. Do not replace the independent endpoint by the restricted carried reach or infer a theorem from those timings.

Eliminate a remaining structural cost shared by all ordinary native unconditioned compositions: before this change the batched builder embedded the state vector through the erased interface (or copied it when no axes were appended), then copied the intermediate vector components into the final native argument vector. The pinned Function vector_embed delegates to the scalar TaylorModel embed, which inserts zero exponents, preserves ordered coefficients and error, and does not sweep again. Use the same scalar kernel directly in each final state slot on the same product domain; with no appended axes copy the original state components directly, and with no extra outputs return the original owning map without an intermediate clone. Independent coordinate normalization, precision and sweeper characteristics remain unchanged. Keep erased/conditioned construction otherwise unchanged. The existing DP/MP128 exact sequential-join regression covers appended and persistent axes; extend it to the independent endpoint with no extra outputs and retained uncertainty axes. No changes to either composition kernel, certificates, output quality policy, Function, dependency pins or workflows. No local compilation or timings. G5–G7, M1a and all-seven P8 remain open.

### 2026-12-29 — Attach additive corrections directly to owning output patches

Remove the intermediate native map aggregate copy in assemble_typed_native_additive_maps. The FunctionPatch value constructor clones the concrete model, so construct the output wrappers directly from the immutable arithmetic maps and set their already certified augmented errors through the mutable concrete reference. Keep the same shared error visitor, dimensional checks, outward addition, finite checks, chronological slabs and independent endpoint. No mutation of the original evidence; no new proof or change of representation, budgets or correction semantics. This removes one explicit aggregate copy, not every copy in List or type-erased output ownership. Extend the existing DP distinct-slab and MP128 additive budget regressions to verify unchanged source errors and exact expansions/domains, including the malformed and mixed-precision assembly failures. Existing functional tests remain the gate. No Function, dependency or workflow changes; no local compilation or timings. G5–G7, M1a and all-seven P8 remain open. Next audit retention of fresh immutable evidence separately, without changing its lifetime or completion contract.

### 2026-12-30 — Split residual common producer-generation profiling

The completed local two-block DP53 OLD/NEW campaign compares OLD 5b2b658 with NEW f1a1390 for GradedTaylorPicard, scalar/coupled, interval/interval-capped. Across 40 paired common-path trajectory samples, NEW is faster in all 40; median paired common time improves 2.73–4.82%. Median paired common/legacy excess drops from OLD 16.59–19.90% to NEW 11.22–15.69%, an improvement of 4.16–6.36 percentage points. The remaining common excess is still material and P8 is not qualified. The same AppleClang 21 ARM64 compiler, all 244 normalized compile commands, and all 14 materialized dependency revisions match; executable hashes differ. Exact old/new checkout HEAD logs and CMakeCache files were not included in the supplied archive, so those two provenance checks remain unverified. All benchmark runs report status=ok; 160 timing observations and 32 summary records are present. For every matched old/new path and workload, endpoint_model_error is unchanged; 96 matched warmup step records have identical endpoint/reach degrees and term counts. These checks do not prove full coefficient identity.

The certification profile falls 17.13–26.61% across the four workload/policy pairs; assembly falls 2.16–12.92%. The generation residual, computed as producer-generation minus producer-local-generation minus composition-kernel (non-overlapping nested stages), remains 25.03–29.62% of NEW profiled step time. Producer-generation itself does not consistently fall. Composition kernel counts remain doubled on the common path (reach plus independent endpoint); do not infer redundant identical work or derive the endpoint from reach. Full paired samples, medians, profile data and input SHA-256 records are in integration_plan.md.

Source audit of ordinary_additive_producer.hpp and native_parameter_composition.hpp identifies three currently unmeasured sub-stages inside ProducerGeneration: local reach/endpoint map extraction or restriction/partial evaluation; construction of carried branch argument maps by native_additive_branch / carried_flow_arguments; and prepare_native_additive_maps vector assembly outside the already timed composition kernels. Add temporary profile-only stages producer-local-map-preparation, producer-argument-preparation, and producer-carried-map-assembly to split these costs without changing any numerical operations, operand charts, certificate, or completion behavior. The carried-map stage is inclusive of composition kernels, so subtract the existing composition-kernel stage when estimating its non-kernel work. No clock reads are introduced when profiling is disabled. This instrumentation is temporary and must be removed at the end of the P8 attribution campaign. No Function or dependency change; no CI benchmark or result-upload step. Parent exact-tip CI 18/18. Next qualify this instrumentation, then have the maintainer rerun the same local paired DP53 campaign to attribute the remaining generation residual. Preserve the all-seven P8 gate, DP53/MP53 priority, genuine fallback and symbolic/affine qualification; no P9.

### 2026-12-31 — Compare paired carried reach ranges on matching slab charts

Extend the carried application benchmark diagnostics to compare physical reach boxes, reusing the range already computed for each accepted reach patch outside the step timer. Require both trajectories to complete and their observed step schedules to match, then require identical ordered slab charts and output dimensions. Report counts for equal boxes, either strict containment direction and incomparable boxes; distinguish incomplete, differing observed schedules and differing slab layouts rather than matching unrelated time intervals. Also check reach-box determinism across uncensored rounds. These are physical range observations, not fibrewise enclosure refinement, proof equivalence or internal-work equivalence. The focused regression covers all four box relations and rejects different charts, dimensions and counts. No production algorithm, dependency or workflow changes; all performance measurements remain maintainer-local. P8, G5–G7 and M1a remain open.

### 2026-12-31 — Adopt the qualified Function main after F6b

At the maintainer's explicit request, update the Function gitlink from b89ee3fc5fa1ae6cd1fdb60cf2be1960e5a16bc8 to ec4495a905dc4d372c6797c2ba700d0e9953fab8 (18 functional/coverage/sanitizer checks and Format passed). The required Build and Foundation pins match the Integration chains; Logging remains matched between Tree/Threading and Integration's Benchmarking. The existing difference in Function's auxiliary Benchmarking pin is unchanged. Geometry and Algebra advance through the Function closure; Interval, Numeric and Foundation retain their previous pins. No other direct Integration dependency is changed. Qualify this dependency baseline independently before resuming the P8 endpoint-section optimization, whose prepared Function candidate is not included. Do not attribute a whole-stack timing change to Integration alone. No downstream propagation, production algorithm changes or CI benchmark execution. P8, G5–G7, M1a/M1b and multifunction gates remain open.

### 2026-12-31 — Attribute forward restriction and endpoint section independently

The previous M3 paired DP53 campaign attributed 18.33–23.12% of profiled common step time to inclusive local map preparation, without separating its two generic transformations. Retain the parent timer and add two disjoint child stages in the existing ordinary additive producer: actual forward restriction and local endpoint section. Do not count the copy for an already-forward chart as a restriction, or attribute method-supplied native maps to either child. Report using the existing opt-in profile, with stage IDs appended and no change to numerical operations, proof, or policy. The residual of the parent still includes chart/copy/allocation and method-supplied-map work. Add a representative GradedTaylorPicard common DP functional test for nonzero child counts, parent coverage, and unchanged observed physical endpoint/reach ranges and time under profiling. No claim of fibrewise equivalence follows from these range observations. No benchmark execution in CI. The qualified Function dependency baseline is being established separately; do not modify Function main or publish its earlier prepared endpoint candidate while the concurrent coverage campaign is active. P8, G5–G7, M1a/M1b and multifunction gates remain open.

### 2026-12-31 — Adopt the qualified exact-unit Taylor endpoint specialization

Advance only the Function gitlink to c59fb58a71cac7de40a9faf986e151d9710fb1a1 from ec4495a905dc4d372c6797c2ba700d0e9953fab8. The Function specialization projects monomials at exact normalized endpoints, merges coincident coefficients with certified roundoff and retains the original remainder and sweeper; validated mixed-precision substitutions are explicitly rejected. The Function PR and main checks are all successful (40/40 combined, including Format and Codecov). All four direct Function dependency pins are unchanged. The intervening Function changes outside this increment are tests only. Establish this isolated Integration baseline before the maintainer-local OLD/NEW comparison at DP53 on matched scalar and coupled GradedTaylorPicard interval and interval-capped trajectories. Compare both legacy and common timings, endpoint/reach quality, numerical work, and the two local-map child stages; do not assume unchanged legacy cost or an observed speedup. No forward restriction optimization, Integration numerical source change, CI benchmark execution or downstream propagation. P8, G5–G7, M1a/M1b and multifunction gates remain open; no P9.

### 2027-01-01 — Attribute initial-map bounding in the shared producer

The all-seven screening and targeted five-case diagnostic show an unresolved degree-dependent generation cost of 4248 us for uncapped scalar PosteriorTaylor versus 80 us with the explicit carried cap; the same number of composition kernels is used by both paths. Isolate the existing default range and explicit full-chart Bernstein depth-zero observation in DP and native MP, with separate opt-in inclusive stages inside ProducerGeneration. Retain the existing chart hull, native precision, cached full-chart observation, subleaf behavior and certificate arithmetic. The timers cover only the carried-input branch, not fresh projections or subsequent leaf observations. Existing stage IDs are unchanged; extend the exhaustive stage-name regression and compare observed endpoint/reach ranges with profiling enabled and disabled at DP and MP128. This is diagnostic only; no numerical algorithm, bounding policy, dependency, proof selection or CI benchmark changes. Measure the existing five cases locally (particularly capped/uncapped posterior) before attributing the residual to Bernstein conversion. The remaining major certification costs need a separate proof-identity/reuse audit. GradedTaylorPicard is a nonregression control rather than an optimization target. No P9 or downstream propagation.

### 2027-01-01 — Separate Picard evidence regression ownership

The 18/18 qualified timeout-repair baseline registers 158 native-parameter cases separately. Begin physical test-suite decomposition with the finite and graded Picard proposal, induction, refinement, observation and precision regressions. Move 13 existing cases and their stabilisation helper to `test_picard_evidence.cpp`, sharing only the existing concrete-model inspection and bounding candidate support with the residual native-parameter suite. Preserve each test body, assertion, precision, manifest registration and per-case timeout; 145 cases remain in the original suite and the total CTest registration count remains 208. Extend the single CMake manifest-registration implementation using suite metadata, not another parallel runner. No production source, numerical algorithm, dependencies, benchmark or CI workflow changes. This is the first structural increment; do not claim a runtime speedup or a reduction in test coverage from the move. Subsequent targeted audit shall distinguish common transaction/geometry/composition policy tests from method-specific evidence and avoid redundant full functional precision matrices while preserving precision-dependent and failure regressions.

### 2027-01-01 — Separate SERIES evidence regression ownership

The corrected structural baseline has 18/18 successful checks. Move 20 existing classical, self-bounding and graded SERIES/Gronwall evidence and continuation regressions (including their existing MP cases) to `test_series_evidence.cpp`. Move the classical candidate fixture with its sole consumer and share the existing NativeProofFixture template through `native_proof_test_fixture.hpp`. Preserve the original test bodies, precision matrices, and manifest coverage: 125 native-parameter cases remain, 20 are relocated, and 251 total CTest registrations are expected. Reuse the common registration metadata and keep the 120-second per-process timeout. No production source, numerical algorithm, dependencies, benchmark or CI workflow changes. This increment separates responsibility only; subsequent targeted removal of redundant combinations requires an explicit coverage audit.

### 2027-01-01 — Separate common step orchestration regression ownership

Move 21 existing cases for exact adaptive duration, retry floors, alternatives, correction and completion transactions, retuning, controller restart, MP transaction and type-erasure contracts, and rejection to `test_step_orchestration.cpp`. Share the existing alternative producer and correction fixtures through `step_orchestration_test_support.hpp`; free functions become inline only to support separate translation units. Preserve test bodies, precision matrices, and manifest coverage: 104 native-parameter cases remain, 21 relocate, and the expected 251 CTest registrations and 120-second per-process timeout are unchanged. Reuse shared suite metadata. No changes to production code, numerical algorithms, dependencies, benchmark or CI workflows. The SERIES qualification was still pending at preparation; this structural increment proceeds under the maintainer's individual publication discipline, with no known failing check at the start. Audit redundant matrices separately after responsibility separation.

### 2027-01-01 — Separate composition accuracy regression ownership

Move 18 existing cases and their seven shared check helpers (including affine, symbolic, correlated, exponential compression, Horner retry and DP/MP additive error budget regressions) to `test_composition_accuracy.cpp`. Retain the existing fixtures and exact test bodies; avoid duplicating the shared assertions. Preserve all policy/precision matrices, numerical bounds, failure and recovery cases: 86 native-parameter cases remain, 18 relocate, and the expected 251 CTest registrations and 120-second per-process timeout are unchanged. Reuse shared suite metadata. No changes to production code, numerical algorithms, dependencies, benchmark or CI workflows. The preceding orchestration qualification was pending with no failures observed at the beginning of this iteration. No runtime improvement is claimed; matrix reduction remains a separate coverage-audited increment.

### 2027-01-01 — Separate partition continuation regression ownership

The SERIES, orchestration and composition structural commits are individually qualified (18/18 checks each). Move 10 existing native-parameter cases and two check helpers, together with the local odd-cubic solver-family enum, into `test_partition_continuation.cpp`. Cover bounded-base partitioning, inherited/static/reactive geometry, current-proof recertification and recombination, native MP split scores, genuine fresh leaf certification for the respective producer families, and precision-preserving covering error reduction. Keep the existing primitive partition suite distinct from these producer/continuation interactions. Preserve all original method bodies and precision matrices. Manifest partition 86 = 76 + 10; expected total 251 CTest registrations, 120-second per-process timeout unchanged. Reuse shared suite metadata and test fixtures. No production, algorithm, dependency, benchmark or CI workflow changes. This increment makes no runtime-reduction claim; redundant matrix reduction still requires a contract-level coverage audit.

### 2027-01-01 — Separate conditioned continuation regression ownership

Move 35 existing cases and nine check helpers to `test_conditioned_continuation.cpp`. Its responsibility is the numerical continuation through affine frames (including original Procedure, symbolic/interval remainders, stationary and timed physical sections, prediction and reconstruction), and the corresponding public DP/MP conditioning/dispatch contracts, including the nonaffine comparison paths. Keep unconditioned symbolic and compression regressions separate for subsequent ownership review. Preserve every test and helper body, precision and policy matrix, and the original numerical assertions. Manifest partition 76 = 41 + 35; expected total 251 CTest registrations, timeout 120 seconds per process unchanged. Use shared CMake metadata and existing fixtures; no production, dependency, benchmark or CI workflow changes. At iteration start the partition parent had 16 successful checks and two Windows Debug checks pending, no failures. This is a structural move, not a measured runtime improvement. Audit redundant matrices separately against distinct proof obligations.

### 2027-01-01 — Separate symbolic continuation and output compression regression ownership

Move 12 existing unconditioned symbolic continuation cases and three helpers to `test_symbolic_continuation.cpp`, including the exponential compression configuration that uses the shared symbolic continuation fixture. Move seven output compression cases and one helper to `test_output_compression.cpp`, covering interval/symbolic maps, scoped compression and transactional fallback. Keep all original bodies and matrices; the two suites have no cross-method dependencies. Manifest partition 41 = 22 + 12 + 7, expected total 251 CTest registrations and unchanged 120-second timeout. The partition parent was independently qualified 18/18; conditioned continuation had 15 successful checks, three pending and no failures at readback. Reuse shared suite metadata and existing fixtures. No production, dependency, benchmark or CI workflow changes. This is a structural move, not a measured runtime improvement. Audit redundant matrices separately against distinct proof obligations.

### 2027-01-01 — Complete native parameter regression ownership separation

Classify the last 22 cases: five fixed-duration bounding, bound search and tube provenance regressions in `test_numerical_bounding.cpp`; four posterior/exponential evidence and elapsed-last clock regressions in `test_posterior_exponential_evidence.cpp`; two method-specific retuning and retry cases in the existing Picard evidence suite; eleven request/chart/factory/observation/materialization cases in `test_numerical_request.cpp`. Retire the catch-all native parameter step executable and manifest. Preserve original test bodies, fixtures, assertions and precision matrices. Expected 251 CTest registrations and 120-second per-process timeout remain transitional. Complete the physical application ownership extraction, audit redundant work, then restore default suite-level CTest registrations while retaining exact case selection and qualifying the full CI matrix. No production, dependency, benchmark or CI workflow changes. No runtime improvement claimed.

### 2027-01-02 — Separate application continuation and carried-path diagnostic contracts

The three latest structural commits are individually qualified 18/18. Relocate 45 application cases (44 CVDP/ROBE25 scenario/policy/path combinations and LALO20) and one helper to `test_application_continuation.cpp`; relocate ten carried-path dispatch, comparison and instrumentation cases to `test_carried_path_diagnostics.cpp`. Retain 17 public controller cases. Preserve numerical work, method bodies, named registrations and assertions, with 72 = 17 + 45 + 10 and 251 total expected CTest registrations. The per-case granularity and 120-second timeout remain transitional. These are functional regressions, not performance benchmark executions. No production, dependency, benchmark or CI workflow changes. Next audit redundant scenario/precision matrices before returning to suite-level registration. No runtime improvement claimed.

### 2027-01-02 — Reduce redundant ordinary MP functional matrices (first audit increment)

The preceding application/diagnostic structural extraction has no known CI failure (15 successful checks, three pending at initial inspection). Apply the maintainer's ordinary C++ DP + MP128 rule to exactly two common functional matrices. Each retains all seven producer prototypes in DP and MP128 and unchanged check helpers, assertions, inputs and tolerances. Each drops only the repetitions of the same complete scenario at MP53 and MP256 (28 to 14 helper invocations). The two matrices together run 28 rather than 56 helper invocations; this is a count of workload, not a measured runtime improvement.

Coverage audit:

| Matrix | Retained functional obligations | Separate precision-specific witnesses retained without changes |
| --- | --- | --- |
| Partition continuation | Both interval/symbolic remainder policies, all three partition policies, genuine numerical recertification and recombination, accepted seed immutability, endpoint/reach sections and their enclosures, native result/model precision, all seven methods in both arithmetic families | `test_mp_partition_native_scores` (MP53/128/256, precision-dependent perturbation); `test_typed_mp_covering_errors` (MP128/256, sub-DP radius and mixed-bit rejection); existing fresh MP partition and continuation cases |
| Horner temporal retry | All seven methods in both arithmetic families, mandatory tail rejection, shorter cap and exact retry history, fixed-duration failure/rollback, accepted continuation, certified error budgets and sampled enclosures | `test_typed_mp_additive_budget` (sub-DP radius and outward projection, mixed-bit rejection); `test_mp_native_trial_feedback_restart`, `test_mp_native_transaction_precision`, `test_mp_precision_before_generation`, `test_mp_numerical_producer_erasure` (typed retry, precision propagation and mismatch, MP53/128/256 where applicable) |

This reduces cross-product sampling, not the set of tested functional obligations. The removed method/bit-count combinations are no longer individually executed by these matrices; do not claim identical measured coverage or exhaustive precision interactions. Retain all other cases, precision-specific branches, test manifests and benchmark configurations. No change to production code, dependencies, CMake registration or CI workflow; expected 251 CTest registrations and 120-second per-process timeout remain transitional. Continue audit selectively, including the heavy physical application cases, then consolidate default CTest by coherent suite and qualify the consolidated layout. No benchmark execution or timing collection in CI.

### 2027-01-02 — Eliminate exact duplicate composition scenarios

The structural application/diagnostic extraction is qualified 18/18. The first MP matrix reduction has no known failing check (13 successful, five pending at initial inspection). Audit the composition suite against the shared seven-producer factory: its classical TaylorSeries prototype uses the exact same trivial DP sweeper, 0.01 tolerance, default Lipschitz tolerance and order 4 as the standalone wrappers. The matrix already exercises the complete nonpredictive interval (three target selections), symbolic (three target selections, two steps), affine interval (two frames, three target selections, two accepted steps and one rejected bound per selection), affine symbolic (two stationary states, two frames, three target selections, two steps), and correlated (two remainder policies, two frame modes, two steps) helpers on that exact prototype. Remove these five duplicate positive helper invocations; 59 redundant controller.step calls including six deliberate rejected-bound calls are avoided (3 + 6 + 18 + 24 + 8). Retain the distinct unsupported-sweeper negative regression as its own named case, with the original exception message and history assertions; keep both predictive symbolic configurations including recovery, all seven-method matrix calls, original affine Procedure, Gronwall and exponential variants. All five positive scenarios still execute with the same inputs, assertions and solver settings. Remove three duplicate-only manifest registrations, rename the unsupported-only case for clarity; expected CTest total 248 rather than 251, still transitional. This is exact scenario deduplication, not measured wall-clock speedup or coverage-tool equivalence.

Application audit: ROBE25 instances vary actual reaction constants, CVDP has a genuinely different nonlinear field and nonconstant initial chart, LALO20 exercises seven-dimensional physical composition targets, and the paired legacy/common cases on the seven solver families and two exponential constructions guard method/path/remainder interactions during P8. Do not remove any of these physical combinations solely because another low-dimensional unit test exercises a remainder policy. Preserve the 45 application cases for now; revisit application workload separately based on distinct coverage or a smaller equivalent fixture, not indiscriminate removal of application evidence. No production, dependency, benchmark or CI workflow changes. Continue targeted workload audit and consolidate default CTest by coherent suite, retaining exact internal case selection and qualifying timeout behavior. P8 remains open; no downstream propagation.

### 2027-01-02 — Reduce the public MP controller and directional continuation cross-products

Reconcile the independently published Tree/Benchmarking alignment `c9407f7` before editing, with no additional dependency changes. The preceding composition reduction and the current dependency tip have no known failed check at preparation. For both `check_public_mp_controller` and `check_native_mp_directional_continuation`, keep all seven method prototypes at MP128; ordinary TaylorPicard also retains the original complete MP53/128/256 matrices. The other six producers no longer repeat the full matrix at MP53 and MP256. The public controller retains all four remainder/frame combinations per retained method/precision, including actual certified continuation, fork/reset, composition-only/duration-only control and wrong-precision rejection before and after acceptance. The directional matrix retains all six remainder/frame combinations, dynamically selected and conserved directions, reconditioning, reach sections, continued propagation and wrong-precision rejection. The representative still exercises the same 53-to-128 and 128/256-to-53 mismatch directions. Separate native reconditioning transactions, correlated reconditioning and bit-sensitive numeric evidence tests remain unchanged. Preserve all assertions and numeric fixtures; reduce method/precision pairs per matrix from 21 to 9, public scenarios from 84 to 36 and directional scenarios from 126 to 54 (210 to 90 combined). This is a count of retained scenarios, not a measured runtime improvement or a claim of exhaustive method-by-bit coverage. No manifests, production, benchmark or CI workflow changes; 248 expected transitional CTest registrations. Continue targeted audit and suite consolidation with full CI qualification. P8 remains open; benchmarks remain local.

### 2027-01-02 — Reduce repeated MP conditioned continuation matrices

The preceding composition deduplication and maintainer dependency alignment are individually qualified 18/18. The controller matrix reduction had 17 successful checks and one pending at initial inspection, with no known failures. Keep all seven methods at MP128 for the coordinated affine dispatch, public affine conditioning and public nonaffine conditioning matrices. Retain the full original MP53/128/256 scenarios on ordinary TaylorPicard in each matrix. For the affine and nonaffine correlated chart tests, every method still exercises the original sub-DP 2^-80 perturbation at MP128; the representative additionally retains the MP53 2^-48 and MP256 2^-80 perturbations, native precision propagation and wrong-bit rejection. Do not remove any original check helper assertions, policies, frames, budgets, numerical inputs, negative cases or method-specific tests. Coordinated affine dispatch retains interval/symbolic, TRANSLATE/QR, endpoint-only/both-target transactions, implicit first chart and stationary zero budget; 210 to 90 dispatches (including implicit first charts). Public affine conditioning retains both remainder modes and both frames, native endpoint and physical reach checks, correlated clock/parameter cancellation, mixed-bit and unsupported frame rejection; 84 to 36 scenario combinations. Nonaffine conditioning retains interval/symbolic and controlled/uncontrolled combinations, inherited error, two-step correlated charts, certificates and mismatch rejection; 84 to 36 scenario combinations. These counts describe the outer scenario selection, not elapsed time. The removed method/bit combinations are not individually executed by these matrices; retain dedicated precision-sensitive evidence, standalone affine and reconditioning tests unchanged. No claim of identical measured coverage or exhaustive precision interactions. No changes to manifests, production, dependencies, benchmark or CI workflow; 248 expected transitional CTest registrations. Next consolidate default suite registration after a final audit of heavy suites, with diagnostic single-case selection and full CI qualification. P8 remains open; benchmarks remain local.

### 2027-01-02 — Restore suite-level CTest registration

The structural and workload reductions through the public controller are individually qualified 18/18. The latest conditioned-continuation reduction has no known failing check at preparation. Final heavy-suite audit: the 45 physical application cases are not duplicates of one another or of the low-dimensional unit scenarios; their cumulative timeout was observed before extraction. Preserve all 45 and the original numerical test bodies, with one application executable and seven coherent groups: LALO20 (1), CVDP (4), ROBE25 graded-series physical-instance screening (12), ROBE25 Picard (8), ROBE25 classical/self-bounding series (8), ROBE25 posterior (4), ROBE25 exponential constructions (8). Each group is derived from the same manifest as the C++ runner, and every case belongs to exactly one group. All other C++ executables are registered once, with all retained internal cases run by default. Keep exact --case diagnosis and add --group selection only for the application executable; reject unknown or missing selectors. CMake continues validating manifest syntax, uniqueness and nonemptiness and retains existing labels and the 120-second per-process timeout. 35 executables, 34 single-suite registrations plus seven application groups = 41 Integration C++ CTest registrations, down from 248. Python registration is unchanged. No numerical work is removed in this increment, no production, dependencies, benchmark or CI workflow changes. Full Debug, coverage and sanitizer qualification is required; if a coherent suite still times out, audit that suite specifically before any further grouping or timeout change. No performance claim based on registration counts. P8 remains open; benchmarks local only.

### 2027-01-02 — Resume P8 with exact native Picard observation reuse

The consolidated test layout has 43 C++ registrations; maintainer ASan log shows 43/43 passed, and both formerly failing Coverage and ASan/UBSan checks are green. Audit the TaylorPicard pilot: the current finite induction returns the componentwise minimum of propagated defects and the independent global cap, and can reject before reaching that cap. Therefore a budget-fitting global cap alone does not establish equivalent selection or enclosure quality. Do not activate the preferred-proof shortcut or make defects lazy on that premise. Instead remove demonstrably repeated work within the existing proof: reuse the initial point Bernstein range for its first propagation and retain the last state-Jacobian magnitudes only when the complete represented native argument vector (state hull, time, parameters and precision) and immutable field identity match exactly. Different retained point polynomials can produce the same hull. A changed argument rebuilds the differential; defects and upward radius propagation remain independent on every update. Cache is local to one leaf evaluation, never carried across candidates or leaves. Factor the existing argument construction and differential evaluation in the shared Picard kernel, with no change to default graded or other callers. Extend the existing DP/MP stabilisation regression to compare fresh and reused propagation and verify one differential for identical hulls, a new one for a changed hull, and all defect range calls. No change to proof selection, recurrence, global cap, fallback, bounding method, dependencies or CI workflows. No speedup claimed before local matched measurement. P8 remains open.

### 2027-01-02 — Retain conditional self-bounding SERIES range jets

The preceding exact Picard reuse has no known failing check at preparation. Resume the cross-method P8 remediation with the self-bounding SERIES producer: its full proposal range and native range-derivative jet were already computed during generation to select the immutable point, then computed again during certification when the interpolation initial box equals the reference initial box. Retain the finite full proposal range and its exact native jet in the candidate; use them only on that full interpolation box, with the same field, chart, degree and precision. This is conditional coefficient data, not a solution certificate. The original interpolation coverage, coefficient construction, polynomial error evaluations, self-inclusion, supplied hard-bound checks, observed-state/parameter radii and common acceptance remain mandatory. Restricted interpolation boxes still recompute the original Bernstein range and jet. A nonfinite generation range retains no evidence. One shared DP/MP implementation, no new legacy path, no change to the chosen point or proof selection. Add a DP/MP128 regression comparing retained and freshly recomputed proof radii and interpolation bounds on full and restricted observations, with an analytic enclosure check; existing rejection and genuine partition tests remain. No performance claim until matched local measurement. Retaining the jet increases candidate storage until destruction; evaluate this tradeoff in P8. No dependency, benchmark or CI workflow changes; 43 CTest registrations unchanged.
