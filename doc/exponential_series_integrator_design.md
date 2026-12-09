# Exponential series integration design

## 2026-12-03 — First a posteriori solver and polynomial convolution

The previous ExponentialBounder correction bbfd0fd passed all 18
functional CI checks. This milestone implements an independent
a posteriori solver for fresh autonomous single-valued equations.
No changes to Evolution or dependencies.

### Reference construction

Generalize the affine temporal representation to the forced linear
reference y'=L*y+r(x0,t), y(0)=x0, where L is a finite point
matrix and the residual forcing is a polynomial in normalized time
u=t/h with point-coefficient spatial polynomials r_j(x0):

    r(x0,t) = sum_j r_j(x0) * (t/h)^j / j!

For each exact time t, variation of constants yields

    y(t) = exp(t L)*x0 + sum_j t*(t/h)^j*phi_(j+1)(t L)*r_j(x0).

No inverse or global Taylor expansion of the stiff transient is needed.
All coefficient patches must have the original state domain and zero
uniform error: they define a deterministic reference, not a bound on
an unknown time-dependent forcing. Matrix-phi and representation errors
are enclosed by native validated arithmetic.

For a slab [a,a+d], v=(t-a)/d, let Q_k be the coefficient of v^k
in the forcing polynomial and C_k=y^(k)(a)*d^k/k!.
Then (k+1) C_(k+1)=d L C_k+d Q_k. If the temporal slab degree
m is at least the forcing degree, y^(m+1) evolves homogeneously.
The same integral Taylor tail proof as in the affine kernel bounds
the tail by sup_[0,d] ||exp(s L)|| * sup_x0 ||C_(m+1)(x0)||.
Compute the slab origin and endpoint independently using phi
functions. Reuse the affine kernel's finite/accuracy checks,
subdivision and common-step assembly, retaining its original optimized
constant-vector recurrence. Spatial coefficient cutoff is removed
before introducing time; do not conflate temporal representation
degree with spatial approximation degree.

### First nonlinear candidate and independent proof

Choose the existing point midpoint Jacobian L. For g=f-L*x,
construct a validated spatial Taylor model of g(x0) using a graded
sweeper and select its exact point polynomial p(x0); retain the
discarded uniform error eps. This is the degree-zero temporal
forcing of the first series candidate. The polynomial convolution
kernel already supports higher-order residual forcing; the solver
does not yet construct or refine higher temporal orders.

Let y be the exact reference with forcing p. Its native patches
enclose it; d bounds ||y-x0|| over the entire step. The trial
domain is the convex hull of the initial box and the reference
tube expanded by a correction radius r. Let eta bound ||Dg||
there using the same state-Jacobian discrepancy helper as
ExponentialBounder. The mean-value theorem gives

    ||g(y+e)-p(x0)|| <= eps+eta*(d+r)   for ||e||<=r.

Let K be the validated integral semigroup bound computed from
the infinity logarithmic norm of L. For every fixed x0, the
continuous-path correction operator

    e(t)=int_0^t exp((t-s)L)*(g(y(s)+e(s))-p(x0)) ds

is a contraction if q=K*eta<1 and a self-map if
B=K*(eps+eta*d)+q*r<r. This certifies existence and uniqueness
under the existing C1 field contract, without an a priori bounder.
Once the fixed point is known to exist, ||e|| <=
min(B,K*(eps+eta*d)/(1-q)) with validated arithmetic. Add this
uniform correction once to each reference patch and independently
computed endpoint. Recompute the reach/evolve boxes. No differentiation
of the unknown uniform model error, and no use of exp(t L) as
the full nonlinear derivative.

Use one eighth of the requested error for the representation and
three quarters for the trial correction; the actual final Taylor
error is checked against the full tolerance. These are initial
conservative resource-allocation choices, not optimized constants.
The initial forcing estimate may be conservative because the
reference displacement and residual Jacobian are bounded uniformly;
a high-order residual approximation and per-slab defect evaluation
are the next milestones. A stiff affine or sufficiently weakly
nonlinear problem may certify a large step, but there is no
general guarantee. Adaptive requests halve the duration on an
inconclusive certificate; fixed requests throw rather than silently
shortening the step. The common request interface rejects prior
mappings, explicit time, parameters and multifunctions for now.
An explicitly supplied bound is checked against the certified tube.
The solver is distinct from ExponentialBounder and the prospective
ExponentialPicardIntegrator.

Tests cover exact singular polynomial forcing (phi_1 through phi_3),
a stiff phi_2 reference with multiple slabs, a genuinely nonlinear
stiff scalar equation over a unit step, and rejection before blowup
plus adaptive retry. Exact dyadic references use inclusion; rounded
transcendental reference checks use overlap for the standalone
reference and inclusion where the nonlinear enclosure has a
positive certified correction. No local compilation, timing or
CI results yet for this commit. Next: verify all functional jobs;
then construct and refine higher temporal residual coefficients
without globally expanding the stiff semigroup, improve the
defect certificate, add timed/parametric and continuation support,
and benchmark against GradedTaylorSeriesIntegrator.


## 2026-12-03 — Temporal residual refinement and slab-wise a posteriori certification

The first exponential series milestone 0bfe90e passed all 18 functional
CI jobs, including both sanitizers and coverage. Keep the existing
reference convolution kernel and all previous tests.

Expose independently configurable residual temporal order (0 through 8,
not greater than the slab degree) and number of refinement iterations
(1 through 8 for positive order). Order zero is the default constant-
forcing baseline, with the new defect certificate also applied to it.
Start from the constant residual candidate. For each requested refinement,
sample g(y(t_j)) at dyadic normalized nodes including 0 and 1, using the
previous reference's original-domain state sections. Interpolate the
spatial Taylor patches using Lagrange polynomials, convert to divided-
power forcing coefficients, choose their point polynomials and build a
new exponential reference by the existing phi convolution. These are
candidate-generation steps, not certified residual approximations.
Roundoff, spatial truncation, interpolation error and any difference
between successive references are accounted for by recertifying the
actual residual; do not assume convergence of interpolation or Picard
iteration. Keep the successful candidate with least maximum native
Taylor error over reach patches and endpoint. This is not a runtime-
optimal selection and the refinement cap is deliberately small.

For slab I_i=[a_i,b_i], let Y_i be the point polynomial of the native
reference patch and E_i its certified representation error. Let
eta_i bound ||Dg|| on the outward-expanded reference patch range with
trial correction radius r. Since the uniform reference error is
symmetric, this box also contains Y_i. Thus the exact reference y obeys

    ||g(y(t))-p(x0,t)|| <= D_i := ||g(Y_i)-p(x0,t)||_inf + eta_i E_i

on I_i. Compute the first term by validated Taylor composition on the
joint state-time domain, preserving polynomial dependencies, with total
degree cutoff spatial+slab (all swept terms enter the model error).
This avoids differentiating any unknown reference error or multiplying
its width by the full stiff matrix L. The actual field is reevaluated
for each certificate; no information from interpolation nodes is used
as a proof of uniform defect.

For either scalar integrand bound w_i=D_i or w_i=eta_i, propagate the
convolution estimate W using validated logarithmic-norm semigroup
bounds M_i (uniform), S_i (at slab endpoint) and K_i (integral):

    W_tube_i = M_i W_end_(i-1) + K_i w_i
    W_end_i  = S_i W_end_(i-1) + K_i w_i,    W_end_0=0.

These recurrences bound the convolution from the original start, not
a sequence of independently restarted trajectories. Denote the two
accumulated bounds by B_i and Q_i. Require max_i Q_tube_i<1 and
max_i(B_tube_i+Q_tube_i*r)<r for the continuous-path correction
operator on the entire step. By Banach's theorem the exact solution
exists and is unique in this ball (under the existing C1 field
contract). Refine the global correction radius with
min(max_i(B_i+Q_i*r), max_i B_i/(1-max_i Q_i)).
Use the smaller of this global radius and B_i+Q_i*global_radius
for each reach slab; use the independently propagated endpoint bounds
for the endpoint. All bounds and additions are outward rounded.
This allows decay of earlier defects in dissipative problems instead
of assigning the maximum tube correction to the endpoint.

New tests: compare constant forcing versus order-two/two-refinement
forcing for x'=x^2 on [-1/8,1/8], h=1/4 at the same tolerance,
original domain, and absolute-time metadata; verify analytic sections,
endpoint and tolerance. Additional dissipative regression requires
the endpoint model error to be strictly smaller than the maximum
tube model error for the existing nonlinear stiff workload. No changes
to existing expected values, compiler flags, dependencies or Evolution.

Limitations: global interpolation at a few dyadic nodes may poorly
approximate a narrow stiff boundary layer. Temporal forcing order,
spatial order and representation order are separate, but the
interpolation is not yet a graded derivative construction or an
adaptive piecewise forcing scheme. The latter is a natural next step
if measurements show that global forcing is insufficient. No
nonautonomous, parametric or prior-map request support yet. New tests
and CI not run locally; verify functional CI before further changes.
Benchmark against GradedTaylorSeriesIntegrator at controlled orders,
steps and tolerances after timed/parametric and continuation support.


## 2026-12-03 — Guard optional candidates before logical comparisons

The supplied GCC 13 Debug failure in nonlinear_stiff is an assertion
in std::optional<CertifiedCandidate>::_M_get(), before the first test
check. The preceding selection expression combined optional engagement
with a FloatDP comparison using logical operators. In the pinned Numeric
revision 1eae77a, FloatDP::operator< returns Ariadne::Boolean; in Foundation
6fab105, Boolean provides overloaded operator|| and operator&&, including
mixed Bool/Boolean overloads. These operators do not short-circuit.
In particular, !best || candidate->maximum_error < best->maximum_error
can access best when it is disengaged, even for the first successful
candidate. The failure is undefined behavior in candidate selection,
not evidence of an inconclusive residual certificate.

Replace the compound expression by nested native engagement checks and
compare the two errors only when both candidates exist. Use has_value()
and checked value() for the final candidate and the comparison. Preserve
the strict improvement criterion, tie behavior, refinement loop and
failure handling. Split the analogous pointer guard in the dissipative
localization test before the FloatDP comparison, without changing its
assertions or test data. No changes to the numerical certificate,
forcing construction, tolerances, solver configuration, dependencies or
Evolution.

The existing nonlinear_stiff case exercises the first engaged candidate
with an initially empty best; residual_refinement and
adaptive_and_rejection exercise inconclusive candidates and retry.
No test expectation is relaxed. At inspection of 6980c36, 12 functional
jobs had passed, the two GCC 13 Debug jobs had failed and four were still
running. The user-supplied diagnostic confirms the optional failure;
the other job logs have not been independently diagnosed. New CI must
be checked before extending the solver. No local build or apply-format.


## 2026-12-03 — Timed fields and trajectory-constant parameters

The optional-candidate correction 33a14ed has passed both formerly
failing GCC Debug jobs. At the start of this work 17/18 functional
checks were successful, with MSVC ARM Debug still running. The CI
status at publication is recorded in the accompanying plan.

Extend the polynomial convolution kernel to coefficients on [x0,a].
The physical matrix L remains n by n, and the initial map is the
projection to the n state coordinates; a is not an extra differential
state or an independent input at every time. The parameter box is
validated against the coefficient-domain suffix. Keep the existing
reference subdivision and phi formulas, with local time appended
to [x0,a]. The result exposes the corresponding reach time index
n+np and parameter metadata through the common step contract.

For f(x,t,a), choose L from the state columns of the Jacobian at
the initial absolute time and the state/parameter midpoint, using
the shared exponential_linear_part helper. Initial forcing and
refinement samples evaluate g=f-L*x at the absolute time t0+s
and the original parameter-coordinate patches. In the per-slab
defect calculation, the physical argument order is [Y,t0+s,a].
The interval Jacobian is evaluated over the expanded physical
state range, the absolute slab time interval and the unchanged
parameter domain. Only the state columns enter eta: in the
correction equation, the clock and a are fixed at each time
for the trajectory under consideration. The same contraction and
outward semigroup convolution proof applies without augmenting L
or requiring an a priori bounder. Rounding in construction of
the clock patch is included in validated residual composition.
Time metadata uses local time plus the initial-time offset.

Add a direct fixed timed overload and support fresh timed equation
requests through ValidatedStepIntegratorInterface. Check a supplied
bounding box against the certified physical tube. Keep adaptive
autonomous behavior unchanged; the common request API currently
does not allow adaptive timed requests. Previous structured maps
and multifunction fields still fail explicitly.

Tests preserve all previous cases and add a stiff time/parameter
dependent affine equation with nonzero start time, varied initial
states and both parameter corners, unit step, time sections, tight
pointwise widths, fixed-parameter dependence and dimension rejection.
A separate timed-only singular-L case checks exact dyadic inclusion.
No new warning options, dependencies or Evolution changes. No local
build or apply-format. The new CI and benchmarks remain to be verified.

The common step contract supports the time-last order used here;
the existing symbolic composition helper currently requires local
time immediately after state coordinates. Generalize its lifting
using the reported time index before composing timed parametric
exponential steps. Ordinary structured continuation, graded
candidate generation, native benchmarks and combined Chen tests
remain next milestones.


## 2026-12-03 — Separate the posterior correction proof from the integrator

The timed/parametric milestone a0a87ee passed all 18 functional
checks. Extract the method-independent scalar correction proof into
integration/posterior_correction.hpp. The solver still builds its
exponential reference, evaluates the validated residual and integrates
the defect and Lipschitz bounds on every slab; it supplies these
bounds to the shared proof. The helper does not know the ODE,
matrix, time representation, candidate construction or remainder
propagation policy. The strict inclusion predicate is available
independently; existence and uniqueness require a justified fixed-
point theorem. The contractive specialization checks the global ball
and returns the previous refined radius formula, with separate
localization of tube and endpoint. Invalid/nonfinite bounds fail
explicitly. It relies on caller-validated operator bounds on a
complete path space and whole-step coverage. It is not a general
interval Taylor-model inclusion engine or a replacement for the
existing integrators' proofs.

Source inspection: TaylorSeriesIntegrator and GradedTaylorSeriesIntegrator
use centre and bounding-box differentials; GradedTaylorPicardIntegrator
uses iterated Taylor model images and error refinement. Replacing these
algorithms with a scalar contraction test would change their numerical
behavior and certification requirements. Leave those implementations
unchanged. A distinct a posteriori Taylor/Picard candidate backend can
reuse this helper with a classical integral-operator defect and
Lipschitz bound, or use a genuine functional inclusion strategy
without the contraction requirement. The new standalone test exercises
the classical Picard correction map for x'=x with p=1+t, h=1/4,
including the exact analytic error, as well as invalid input,
inconclusive self-inclusion and local endpoint bounds. This test is
not an implementation of a full Taylor integration backend.

Add Doxygen provenance at the appropriate abstraction boundaries:
Chen and Sankaranarayanan, RTSS 2016, pp. 13-24, Section II-A, and
Chen's 2015 thesis Sections 3.3.1/3.3.3, for the candidate/remainder
validation strategy; Hochbruck and Ostermann, Acta Numerica 2010,
for variation of constants and phi functions; RTSS Section III,
equations (1)-(2), Algorithm 1 and Theorem III.1 for independent
symbolic remainder composition. The contractive scalar proof,
residual interpolation and slab localization are adaptations and
are not attributed as the original Chen algorithm. Bibliographic
metadata checked against the authors' publication listings.
No change to the default local Taylor solvers, parameter semantics,
dependencies or Evolution. No local build or apply-format.
Next: functional CI, then ordinary and symbolic structured
continuation, followed by candidate/backend comparisons.


## 2026-12-03 — Structured ordinary and symbolic continuation

The common posterior correction extraction 54d8868 passed 18/18
functional CI checks. The single-valued common request now accepts
ordinary continuation: build a new local reference and certificate on
the exact hull of the preceding validated endpoint range, then compose
each local reach slab and the independent local endpoint with the same
carried map. The original domain, earlier uncertainty coordinates and
fixed parameter coordinates are not replaced with the physical hull.
The local tolerance is still a local solver tolerance, not a bound on
the accumulated error of composed maps. No symbolic remainder is
implicitly selected by an ordinary continuation request.

The reusable compose_validated_flow_step function accepts local reach
time at any index after the state prefix through the parameter suffix;
its output appends time to the carried domain. It retains the solver's
absolute start and reach time offset. Unsupported extra local inputs
are rejected rather than silently reinterpreted. The existing legacy
FlowStepIntegratorAdapter keeps its original path and provenance.

The independent symbolic continuation uses the same coordinate
convention and supports the common ValidatedStepIntegratorInterface,
including adaptive autonomous and prescribed timed steps. Symbolic
error propagation remains in Function and symbolic_flow_step; neither
posterior_correction nor the exponential solver depends on that policy.

Tests add two stiff timed steps with fixed parameter dependence and
analytic sections of the second tube, adaptive autonomous ordinary
continuation, and a timed symbolic exponential example with a carried
nonzero remainder, original parameter domain, exact analytic centres
and bounds on the retained error. Existing time-before-parameters
Taylor and multi-slab affine symbolic cases remain unchanged.
No local compilation, apply-format, gitlink or Evolution changes.
Next: functional CI, then graded candidate construction and controlled
native benchmarks; a separate Taylor posterior backend remains planned.

## 2026-12-03 — Correct factory creator const qualification

The supplied AppleClang Release diagnostic for 755b7cc identifies a
compile-time error in ordinary_flow_arguments: FunctionPatchCreator::create
is non-const in the pinned Function revision bd58c32, whereas the new
local creator was declared const. Remove only the local const qualifier,
retaining the creator's original domain, factory and coordinate order.
No change to the Function API, numerical algorithms, tests, tolerances,
dependencies or Evolution. At inspection 17 functional jobs had failed
and one was running; only the supplied AppleClang diagnostic was checked
individually. Verify the new functional CI before further milestones.
No local build or apply-format.


## 2026-12-03 — Graded construction of the exponential residual candidate

The structured continuation correction 5d3185d passed all 18 functional
CI checks. Introduce a selectable residual construction strategy, retaining
INTERPOLATION as the default. GRADED reuses graded_flow_init,
graded_flow_iterate, incremental Procedure execution and
make_taylor_function_model in integrator.cpp. A small internal header
exposes only the residual coefficient patches; ordinary Taylor algorithms
are unchanged.

For the local formal classical flow Y(s), compute the temporal jet of
g(Y(s),t0+s,a)=f(Y(s),t0+s,a)-L Y(s) through degree p, retaining a
separate spatial differential degree in the initial state and parameters.
The coefficient patch r_k is the point polynomial selected from

    h^k k! [s^k] (f(Y(s),t0+s,a)-L Y(s)).

The factor converts ordinary power-series coefficients to the existing
normalized divided-power forcing convention. Compute at the initial
state/parameter midpoint and absolute initial time. Reuse the ordinary
graded recurrence for derivatives at s=0 only, not for enclosing the
stiff transient on [0,h]. The matrix exponential/phi kernel remains
responsible for that trajectory. The graded strategy tries a single
higher-order candidate after the constant-forcing baseline, and retains
the best independently certified result; refinement_iterations applies
to INTERPOLATION only. Both strategies use the exact same posterior
certificate, and no coefficient-approximation error is treated as a
proof. The actual residual is reevaluated over every certified slab.

The formal local jet can grow rapidly for stiff systems or have a small
useful convergence radius; this option is not claimed to outperform
interpolation. Local/piecewise residual approximation and adaptive
selection of orders remain research work. Tests add nonlinear x'=x^2
at the same order-zero rejection workload and a timed
x'=t+a case with original parameter dependence and absolute-time metadata.
Existing interpolation tests are unchanged. No local compilation,
measurements, gitlink or Evolution changes, or apply-format.
Verify CI before comparative benchmark work.

## 2026-12-03 — Avoid shadowing the namespace zero constant

The supplied Clang 16 Release diagnostic for 742b785 reports -Wshadow
at the declaration of the local ValidatedDifferential zero in
graded_exponential_residual (integrator.cpp:947), which hides the
namespace-scope FloatDP zero at line 89. Rename that local differential
to dzero and update its two uses, following the existing graded-flow
naming convention. No numerical, test, tolerance, compiler-flag,
dependency or Evolution changes. At inspection all 18 functional jobs
had failed; only the supplied Clang diagnostic has been independently
identified. New functional CI remains to be verified. No local build
or apply-format.


## 2026-12-04 — Functional validation and shared classical Taylor backend

The warning correction 99e8c40 passed all 18 functional CI checks,
including sanitizers and coverage. Generalize the internal helper
names to graded_flow_candidate.hpp and state_jacobian_bound.hpp;
the residual jet and state-Jacobian discrepancy algorithms are
unchanged. PosteriorTaylorIntegrator now reuses the same graded
coefficient machinery with L=0 and the same posterior correction
proof, but constructs a classical Taylor polynomial and evaluates
the classical differential defect without the exponential kernel.
See doc/posterior_taylor_integrator_design.md for the certificate,
limits and tests. The earlier warning-only change is recorded above.
Functional CI of the new milestone is pending.

## 2026-12-04 — Initial comparative benchmark

The independent classical posterior backend 99615b6 passed 18/18
functional checks. Add benchmark_posterior_integrators comparing fixed
local validation strategies and shared-map propagation of actual
certified nonlinear flows. Include GradedTaylorPicardIntegrator as
an independent baseline, not a synonym for the scalar contraction
certificate. See doc/posterior_integrator_benchmarks.md for the full
protocol, distinctions, limits and planned functional-inclusion variant.
No solver changes; benchmark compilation and execution are pending.

## 2026-12-04 — Opt-in exponential profiling

Introduce exponential_integration_profile.hpp with caller-owned counters
and a scoped thread-local collector. A disabled timer does not read the
clock; no solver stores a collector and concurrent threads may use
independent collections. Timings are inclusive wall-clock seconds from
steady_clock, classified by RAII. Count successful and rejected local
_step calls (before outer continuation or supplied bound checks),
baseline/refined reference construction, baseline/refined correction
certification by outcome, linearization, constant/graded/interpolated
forcing construction, matrix phi calls, accepted/rejected polynomial
slabs, residual Jacobian, polynomial defect, semigroup convolution and
final correction/patch assembly. A reference failure before certification
is counted in reference/attempt time, not as a certification invocation.
Matrix phi calls and slab timers nest inside reference timings;
defect/Jacobian/semigroup/correction nest inside certification. Do not
sum inclusive rows. Counts include failed retries. Original candidate
selection, error budgets, semigroup and retry algorithm are unchanged.
Add a test comparing the same nonlinear adaptive result with profiling
off/on, checking rejection counts and restoration of inactive collection.
No numerical optimization yet.

## 2026-12-04 — Representable slab subdivision

The ROBE25 diagnostic proposal 6771955267166135/2^63 is exactly
representable in DP but its exact three-quarter point has a 55-bit
odd numerator. Shared affine/polynomial slab subdivision previously
used the exact midpoint before constructing a DP interval. Choose a
downward-rounded DP interior boundary instead, shared by both children;
reject with FlowTimeStepException if no interior boundary exists.
Coverage and exact overall duration are preserved; the tail certificate
uses the actual slab widths. Add regression with h=1-2^-53, a non-DP
absolute start, contiguous coverage, and analytic point checks.
The specific failing stack remains unconfirmed. Retest ROBE25 profiling
and separately the earlier Taylor failure. No numerical optimization,
dependency changes, local build or apply-format.

## 2026-12-04 — Independent graded candidate selection

Add ExponentialGradedCandidatePolicy, default BASELINE_AND_GRADED.
For positive graded order, construct the graded forcing directly from
field, frozen linear part and initial domain, independent of the
constant reference. A FlowTimeStepException in the baseline attempt
no longer precludes the graded attempt. GRADED_ONLY omits constant
forcing and its reference/certificate entirely; order zero still
selects the constant candidate. Reject GRADED_ONLY with interpolation.
Interpolation retains its dependency on the preceding reference.
Each candidate still receives its original independent certificate;
when both are tried, retain the least maximum-error successful one.
No change to the defect, norm, error budgets or acceptance criteria.
Regression compares direct and both on x'=x^2 where the baseline
certificate fails, checks profile counts and analytic enclosures,
order zero and invalid policy, and exercises timed fixed parameters.
The baseline reference construction failure branch is not separately
exercised by a targeted reproducer yet.

## 2026-12-04 — Defect substage instrumentation

The direct graded policy reduced redundant work, but the residual
defect still accounts for roughly 77% of measured local time on
ROBE25-3 at T=1/8 and T=1. Instrument five disjoint suboperations
inside the existing inclusive defect timer: point polynomial
preparation, composition of the physical field, linear matrix
product, forcing construction, and subtraction/range including the
eta*E term. Timed composition shares the existing state/time/parameter
argument construction. Preserve (f(P)-L*P)-p, sweeper properties,
validated coefficients, norm, error budgets and acceptance rules.
Use measurements before changing the evaluation algorithm.

## 2026-12-04 — Independent defect evaluation degree

Add optional unsigned defect_order constructor argument (0 = spatial
plus slab degree; explicit 1..128). Reject values above 128. Preserve
the existing GradedSweeper and all validated remainder arithmetic;
change only the evaluation cutoff, not candidate generation, reference
accuracy, norms or certification. No immediate sweep of the original
point polynomial is added, so this is not an operand truncation test.
Regression exercises explicit automatic-equivalent degree, reduced
degree on x'=x^2, adaptive x'=exp(-x) with analytic endpoint, and
invalid configuration. The solver remains general, not polynomial-only.

Read-only analysis of Function pinned at bd58c32: native compose in
scaled_function_patch.hpp calls g.evaluate(f.models()); formula
vector evaluation can cache shared formula nodes. TaylorModel _ifma
in taylor_model.tpl.hpp aggregates full product before sweep, using a
bounded dense rank workspace or sparse fallback. set_properties in
TaylorModel changes sweeper without immediate sweep. These observations
motivate independent degree testing before considering general-purpose
multiplication profiling and early validated truncation in Function.
No claim that _ifma dominates without direct measurement; early
truncation may lose cancellation and enlarge remainders.

## 2026-12-04 — MSVC shadowing fix

Parent 24a9038: 16/18 functional jobs passed; Windows x86 and arm
Debug failed. User-supplied log identifies C4459 at line 581 of
`test_exponential_series_integrator.cpp` (C2220 with /WX). Rename
lambda parameter `order` to `selected_defect_order` and its only use.
No change to tested cases, numerical logic or dependencies.


## 2026-12-05 — Specialized normalized temporal Horner assembly

Resume the reference-construction milestone after the common interface and
adaptive-proposal propagation to Evolution/ARCH. In polynomial_slab,
the generic Taylor-model product by (t-left)/(right-left) is unnecessary.
The native Function scaling.hpp defines the exact midpoint and radius in
Dyadic arithmetic: if v is the final normalized coordinate, the local
unit time is exactly (1+v)/2 even when the physical midpoint is not DP
representable. Retain the same spatial coefficient recurrence, phi
convolution, tail and tolerances. Replace each Horner multiplication
with a validated half scaling, monomial index shift in the final
coordinate, and validated addition. The shift preserves index ordering
and coefficient values; since |v|<=1, it also preserves the uniform
remainder of the half model. Both half-errors and addition rounding are
charged through the existing validated arithmetic. Use only native
TrivialSweeper reference models. No coefficient truncation, no change to
the deterministic forced reference, no change to the independent endpoint,
defect, correction, or output compression. Ordinary affine_slab remains
unchanged. Numerical representation bounds and slab counts may differ;
do not claim bitwise equality or performance gain without measurements.

Add a direct exact polynomial regression with nonzero uniform error,
preservation of the sweeper and original model, and retain the existing
singular, stiff and nonrepresentable-split analytic reference tests.
Add inclusive ReferenceTemporalAssembly timing to ROBE25/CVDP profiles.
Compare to parent b4789f8, with compression enabled, graded-only residual
order 3, defect order 5, history growth 4, using the existing CVDP and
ROBE25-3 protocols. Inspect full reference timing, new temporal assembly
timing, accepted/rejected slabs, local errors and final widths; repeat
profile-off timings before interpreting the result. No local build,
apply-format or dependency changes. Global error propagation stays
separate.


## 2026-12-05 — Fuse normalized temporal Horner addition

User-run Release measurements of a15b335 do not establish an improvement
over the previous reference implementation. See the ROBE25 and CVDP
benchmark journals for uninstrumented repetitions and instrumented
reference/assembly costs. Temporal assembly accounts for 21.2% / 23.8%
of local time, matrix phi calls for 1.94% / 0.97%. Previous comparisons
span sessions, and the historical CVDP baseline had profiling enabled.
Do not infer a causal slowdown without paired measurements.

The first specialization still allocated a shifted half-model, a sum of
the two halves and a second sum with the seed. Fuse the addition of the
seed and both half streams. Retain the existing validated scaling by
1/2, but merge sorted coefficient indices directly; compute nearest
centres and directed upper/negative-lower sums in two batched rounding
passes using Numeric's RoundingSession. Bound the distance from the
actual centre to both directed endpoints, sum absolute coefficient
errors and add the seed and both half-model remainders outward.
Zero centres can be omitted only after accounting for their roundoff.
The new code does not truncate any nonzero centre. Do not retain a
shifted copy or invoke the general convolution. This is a private
TrivialSweeper-only reference operation, not a general Taylor API.
The exact mathematical reference and certificate remain unchanged.
Extend the exact coefficient/error test with a seed and cancellation,
and independently compare a rounding case against exact dyadic
coefficients. Retain all analytic reference tests. No changes to
the defect, tolerances, continuation, compression or dependencies.

Compare this revision against a15b335 and the original b4789f8 in
Release on the same machine, with the same options and numerical
dependencies. Repeat timings without profiling; use a single profiled
run per configuration for reference/assembly attribution. No local
build, apply-format or performance conclusion yet.


## 2026-12-05 — Direct normalized temporal basis transform

The fused Horner experiment fa08be2 reduces profiled assembly cost
by 19.84% on ROBE25-3 and 17.18% on CVDP versus a15b335, but the
historical original remains faster overall. See the benchmark journals.
The previous approach still scales/merges a growing expansion at every
temporal degree. Replace that operation with a single basis transform:
for each spatial monomial, the coefficient of v^j is
sum_(k=j)^m C_k * binom(k,j)/2^k, because u=(1+v)/2 exactly.
Gather the union of sorted spatial expansions once per component,
compute the transformed coefficients with batched nearest-rounded
and directed dot products, and emit the sorted output once. Use an
immutable table of outward-enclosed nonnegative Pascal weights through
degree 64; do not assume high-order binomial coefficients fit binary64.
For a negative input coefficient use the opposite weight endpoint
when evaluating the upper and negative-lower dot products. Charge
the actual centre discrepancy for each output coefficient and the
sum of all original spatial model errors, using 0<=u<=1. No coefficient
truncation, unchanged exact forced reference, derivative recurrence,
tail certificate, endpoint, defect and output compression. The fused
Horner implementation is removed rather than retained as another
configuration. Extend the exact tests to the complete transform,
rounding/cancellation and degree-64 independently computed dyadic
coefficients. Retain the earlier analytic tests and profiling stage.
Compare the same four benchmark runs, and rerun the original parent
b4789f8 under matched conditions before adopting the optimization.
No local compilation, performance proof, dependency or Evolution
changes. Do not execute apply-format.


## 2026-12-05 — Direct basis transform measurements and reference profiling

The user-run e2f236d Release measurements support keeping the direct
basis transformation: compared with fa08be2, temporal assembly falls
from .272991580 to .035672542 s on ROBE25-3 and from .075374961 to
.009293998 s on CVDP. Relative to the first specialization the speedups
are 9.55x/9.79x. Three-sample unprofiled local costs fall 17.69%/19.89%
versus fa08be2. Compared with the historical original measurements,
local costs fall 13.18%/14.53%, subject to cross-session variability
and CVDP's earlier profiled baseline. Printed step, patch and retry
counts stay unchanged; the ROBE25 mass width increases .00079% from
the original, CVDP final uniform remainder rises 1e-15 absolute.
See the two benchmark journals for exact numbers. Functional CI
and matched original baseline remain to be checked.

The next target is no longer temporal assembly. Add opt-in inclusive
timers for polynomial_at (direct section, includes MatrixPhi), and the
coefficient recurrence; within the latter distinguish linear matrix
product, forcing derivative plus scaling/addition and weight update,
and final division plus coefficient storage. These substage timers
count all completed or interrupted operations, including rejected
slabs; they are nested in the reference timers. The remaining
reference overhead includes input setup, range and tail bounds,
and patch assembly outside these scopes. Do not sum inclusive rows.
Keep all arithmetic, ordering, tolerance, slab and continuation
policies unchanged. Add a singular one-slab analytic test that
checks the new invocation counts, independently of wall-clock values.
The next experiment is profile-on ROBE25-3/CVDP with exactly the same
parameters, to choose a targeted recurrence optimization (or direct
section optimization if that dominates). No local build, dependency,
Evolution or apply-format changes.


## 2026-12-05 — Direct validated reference matrix product

The 41c62d6 profile attributes .228745667/.056148013 s to the
recurrence's matrix product on ROBE25-3/CVDP, respectively 57.8%/
71.6% of the coefficient recurrence and 17.7%/18.2% of local time.
The separate defect matrix product costs .159005576/.062248960 s.
See benchmark journals. Replace only the untruncated polynomial
reference recurrence's matrix action, leaving the defect evaluation
sweeper and truncation unchanged. For each normalized spatial
monomial gather the vector of point coefficients across components;
multiply it by the same validated matrix. Merge input expansions once,
emit each output expansion once. Use nearest dot products with the
lower endpoints of the matrix entries as point weights, and upward
dot products for the upper/negative-lower bounds, choosing interval
endpoints by sign of the input coefficient. Charge the absolute
distance to the computed centre and add the directed sum of matrix
entry magnitudes times input remainder radii for each output row.
This is valid for interval-valued scaled matrices, not just point
matrices. Preserve the trivial sweeper, exact reference recurrence,
forcing, tail, endpoint, direct temporal assembly and defect proof.
Zero coefficients are omitted only after their error is accounted
for. Do not change the generic Function matrix product or enable
this operation for graded sweeper evaluation. Regression checks
exact cancellation, rectangular matrix dimensions, mixed signs,
nonzero input errors, all four interval matrix corners, a zero row,
and nonrepresentable exact dot product against a dyadic oracle.
Retain existing analytic and profile count tests. Repeat the four
ROBE25-3/CVDP runs, comparing with 41c62d6 and e2f236d.
Only consider the defect product after the untruncated kernel is
validated and measured; graded truncation must be preserved.
No local compilation, dependency changes or apply-format.


## 2026-12-05 — Extend coefficient matrix action to graded defect evaluation

The user-run bd3d0c6 measurements show the untruncated coefficient
matrix kernel is effective. Reference recurrence linear product time
falls from .228745667 to .037644966 s on ROBE25-3 (6.08x), and from
.056148013 to .006370924 s on CVDP (8.81x), with unchanged invocation
counts. Profile-off local reductions relative to e2f236d are
15.14%/16.68%, and combined reductions 14.91%/5.72%. The reference
quality and retry counts are effectively unchanged; see the benchmark
journals. Retain the kernel and use it in the defect's linear product
as well. Rename the private operation to coefficient_matrix_product
and retain the trivial-sweeper reference path. For a nontrivial
policy, after accumulating all contributions to a row's coefficient
centres and charging interval/rounding and propagated input errors,
apply the original validated sweeper once to the complete row.
The point-polynomial preparation uses set_properties, which selects
the graded sweeper without discarding input terms; the matrix kernel
must perform the final sweep explicitly. The configured defect
total-degree cutoff is unchanged. The charge for omitted terms can
change relative to multiple intermediate sweeps (cancellation before
truncation); all coefficients, including high-degree ones, are
validated before the sweep. Do not truncate merely by dropping terms
or relaxing the defect tolerance. Leave field composition, forcing
construction, subtraction order, residual Lipschitz bound, correction,
and output compression unchanged. Add an exact graded test with
nonzero input errors, a cancelled high-degree coefficient and a
noncancelled high-degree tail; check the retained polynomial, exact
remainder charge and original sweeper. Retain the interval and
roundoff tests. Repeat the four matched benchmark runs, focusing on
DefectLinearProduct and quality; new arithmetic bounds can alter
the accepted step sequence. No local compilation, dependency changes
or apply-format.


## 2026-12-05 — Enforce the graded cutoff during coefficient matrix assembly

The e2b6839 benchmark results show a 6.45x/8.91x reduction of
the defect linear matrix product on ROBE25-3/CVDP, respectively,
with unchanged step and patch counts. Three-sample local reductions
versus bd3d0c6 are 12.56%/21.16%. See benchmark journals.
However, the user reports test_exponential_series_integrator failing
coefficient_matrix_graded_sweep: sum.degree() is 2 instead of 1.
The successful benchmarks do not establish structural compliance
with the intended cutoff. Do not weaken the regression or infer
the exact internal cause of the unexpected sweep output from that
one assertion.

Replace post-assembly compaction for the two policies actually used
by this private kernel with explicit construction: for GradedSweeper,
classify the union of input monomial indices by their total degree
against the existing policy's cutoff. Skip the nearest centre for
excluded indices, but evaluate the full signed interval dot product
using upward upper and negative-lower endpoints, just as for
retained indices. Charge max(upper, negative_lower) directly to the
row's uniform error for each excluded coefficient, since normalized
monomials have absolute value at most one. This includes coefficient
interval uncertainty, roundoff and cancellation across all columns
before truncation. For retained terms charge the discrepancy from
the computed centre as before. Preserve the magnitude-weighted
input error and original policy; never insert excluded indices.
TrivialSweeper keeps every nonzero centre. Reject other policies
rather than invent a truncation contract for them. The generic
Algebra sweeper is not modified; this is a direct implementation of
the exact graded policy within the coefficient matrix kernel.
Keep the original failing degree assertion and all original error
assertions, add explicit retained-term counts, and add an independent
mixed monomial interval test (degree two, cutoff one) checking the
omitted interval radius and propagated error. The graded truncation
formula is valid without relying on the behaviour of in-place
sweep compaction. No other numeric optimization in this correction.
Functional regression must pass before moving to direct sections.
No local compilation, dependencies, or apply-format changes.


## 2026-12-05 — Read the actual scalar sweep policy

The user reports that both graded regressions still fail at the
degree assertion after 3c3a2c0, returning degree 2 instead of 1.
Inspection of the pinned Function b408c62 implementation in
include/function/scaled_function_patch.tpl.hpp identifies the cause:
VectorScaledFunctionPatch::set_properties changes each scalar model,
but VectorScaledFunctionPatch::properties returns the properties of
_models.zero_element(), not those of the scalar models. In both tests
the vector was constructed with the trivial policy, then its components
were changed to GradedSweeper(1). The coefficient matrix kernel was
therefore reading the stale trivial policy; this explains why neither
the final sweep nor the explicit degree classification had the
intended effect.

Read the sweeper from the first actual scalar component after checking
the nonempty dimensions. Verify that every component uses the same
supported policy (trivial, or graded with the same cutoff), and
construct the result using that policy. Retain the explicit directed
coefficient-tail accounting from 3c3a2c0. No other arithmetic change.
Preserve every original degree, coefficient, remainder and retained
term assertion; additionally check the input scalar policies before
the kernel call and the result vector policy. Do not make the test
pass by constructing the input with a different policy: it must
continue to exercise the real defect preparation's set_properties
path. The broader Function zero-element property synchronization
issue is separate; do not modify Function or its gitlink in this
Integration correction. The measurements of e2b6839 were obtained
before the graded cutoff was correctly selected and must be repeated
once the regressions pass. No local build or apply-format.


## 2026-12-05 — Reuse the coefficient matrix kernel in direct reference sections

The user reports all tests green at d57a592, including the two graded
matrix regressions. Repeated benchmarks with the correct scalar sweep
policy confirm the performance improvement; see ROBE25 and CVDP journals.
The previous local times before the cutoff correction were .942259441/
.193172318 s; the corrected ones are .923089992/.186755347 s. Endpoint
quality and accepted/rejected counts are unchanged at printed precision.
Compared with bd3d0c6, the corrected defect linear product is 7.99x/
11.24x faster (single profiled runs). Retain the explicit cutoff kernel.

The direct-section profile still includes .093913710/.016567377 s,
of which .029874576/.003713417 s is matrix phi evaluation. Reuse the
same validated coefficient matrix kernel in polynomial_at for the
initial state and each phi-forcing contribution. This is safe with
the actual trivial scalar sweepers installed by exponential_polynomial_step,
even when the vector zero element still has its original properties.
Retain the factor recurrence, separate scaling and addition, exact time
sections, independently computed endpoint, and the same matrix phi
functions. No additional arithmetic kernel, change to forcing recurrence,
affine-only path, truncation policy or global continuation. Existing
singular, stiff, parametric and nonrepresentable-time analytic reference
tests exercise this operation; retain them unchanged. Repeat the four
standard measurements with the same options. Direct section includes
MatrixPhi; the inclusive times must not be added together. The Function
zero-element property synchronization issue remains a separate task.
No local compilation, CI, dependency changes or apply-format.


## 2026-12-05 — Fuse the reference coefficient recurrence

The 8f4cd29 direct-section experiment reduces inclusive section time
34.77%/37.14% on ROBE25-3/CVDP, local profile-off time 3.65%/4.86%.
Counts are unchanged; small enclosure differences are documented in
the benchmark journals. The recurrence still costs .197721291/
.025069585 s, largely forcing evaluation and scalar division.
The next experiment eliminates repeated polynomial Horner operations
in forcing_derivative and the separate scaling of each Taylor model.

Let a=left/h, b=dt/h, w_k=b^k/k!, and r_j be the original
divided-power coefficients. In the native spatial chart,

C_(k+1) = ((dt*L)/(k+1))*C_k
          + sum_(j>=k) (dt*w_k*a^(j-k)/((k+1)*(j-k)!))*r_j.

Build one interval block matrix with the linear block and diagonal
forcing blocks; scalar weights are computed using validated interval
arithmetic. Use the already validated coefficient matrix kernel
over a scalar-component accessor, without concatenating/copying input
Taylor models. The single-patch overload delegates to the same core.
Both inputs and forcing share the same exact domain, established by
exponential_polynomial_step. The core retains checks of the actual
scalar sweep policies and checks each input argument dimension.
For k beyond the forcing degree, only the linear block remains.
The derivative weight update is the same as before. Preserve the
independent reference sections, tail certificate, time basis,
defect and correction. The exact recurrence is unchanged; different
rounding bounds may change step acceptance. Replace the three
obsolete recurrence substages by weights and fused product; update
the profile-count regression to match the actual operations, keeping
the one-slab analytic endpoint assertion intact. Add a block-action
test with distinct input patches and independent dyadic remainder
expectation. Retain the graded and interval matrix tests and all
analytic reference tests. No changes to dependencies or Function.
Compare reference coefficient recurrence inclusive time against
8f4cd29, not the old individual product or forcing stages.
No local compilation, CI or apply-format.


## 2026-12-05 — Fuse direct reference section assembly

The 7bec667 fused recurrence benchmark reduces the inclusive recurrence
from .197721291/.025069585 s to .057695418/.010435085 s on
ROBE25-3/CVDP (3.43x/2.40x). Local profile-off times are
.749737485/.165070681 s; enclosure quality and acceptance counts are
essentially unchanged. The reference is no longer the dominant local
stage. Complete the reference optimization by applying the same
block-action kernel to polynomial_at. With s=t/h, use the interval
blocks [phi_0(tL), t*phi_1(tL), t*s*phi_2(tL), ...] acting on the
identity and original forcing coefficient patches. Compute the scalar
factors by the existing validated recurrence; fold scaling into the
matrix entries before the coefficient action. The component accessor
avoids materializing a concatenated patch. Preserve the exact zero-time
return, independent sections, phi construction, normalized spatial
domain, tail certificate and recurrence. This removes intermediate
Taylor products, scalings and additions in polynomial_at. All existing
analytic section, stiff forcing, nonrepresentable-time and block
action tests remain unchanged. The reference section profile remains
inclusive of MatrixPhi; compare it with .060006714/.009890751 s
from 7bec667. No dependency changes, local compilation, CI or
apply-format. After verifying this final reference experiment, turn
to global error propagation rather than further local micro-optimization.


## 2026-12-05 — Sequential slab correction certificate

CVDP at T=2 showed exponential-graded is fastest overall but has a
larger endpoint remainder than graded Picard and preconditioned series.
ROBE25-3 at T=1/8 showed only .16% mass-width improvement from symbolic
continuation even at an unsaturated budget; concentrate on local
certification before additional generator reduction work.

The original certificate accumulates defect and contraction bounds
from time zero and requires a single global contractive correction
ball. A sufficiently long multi-slab step may fail this sufficient
condition even when each local Volterra operator is contractive.
On each contiguous reference slab [a,b], let e_a bound the previously
certified endpoint correction (zero initially), M and E bound the
uniform and endpoint semigroup factors, and B=K*defect, Q=K*eta
bound the local integral contributions on the original trial ball.
The tube and endpoint zero-image bounds are M*e_a+B and E*e_a+B.
Use the existing strict self-inclusion and contraction test on this
local operator, then localize its endpoint; carry only that bound
into the next slab. Banach applies to each fixed incoming error,
and the resulting solution segments join by construction. The
reference, field, trial radius, local defect and Jacobian bounds,
time partition and tolerance are unchanged. No restart or change to
candidate arithmetic. All bound operations are outward rounded.
Retain the global certificate, and use the smaller valid local
radius for each output observation if both complete proofs succeed.
Skip sequential certification on a single slab. If neither proof
succeeds, retain the previous rejection behavior. The final output
accuracy and explicit physical bounds are still checked.

Add exact dyadic correction tests: three unit slabs of the analytic
scalar correction e'=1/64+e/2 have Q=1/2 each, global Q=3/2,
certified radii 1/32, 3/32, 7/32; a fourth slab must fail within
the same ball. Check endpoint transfer separately with a tighter
endpoint factor, and invalid/empty input rejection. Existing
integrator analytic and rejection tests are retained. The change
can tighten multi-slab bounds or permit longer steps but does not
by itself improve the single-slab CVDP case. Benchmark ROBE25-3
first with unchanged settings, then investigate candidate and defect
orders for CVDP. No dependency changes, local build or apply-format.


## Componentwise differential comparison (2026-12-06)

The scalar proof uses a single infinity-norm correction radius, so the
least dissipative direction may dominate all coordinates. As an
independent alternative on multidimensional ODEs, use a positive
comparison system for the absolute error relative to the same exact
forced reference. Let z solve z'=L*z+p, and let Y be its validated
point-polynomial representation with component errors E_j. On each
reference slab use the existing expanded trial domain (covering both z
and Y, and z+e for all corrections e in the trial box). Hold time and
parameters fixed in the state mean-value argument. From the same
validated state Jacobian J, form the point Metzler matrix C with
C_ii = upper(J_ii), C_ij = upper(abs(J_ij)) for i != j, and
R_ij = upper(abs(J_ij-L_ij)). The defect bound in coordinate i is

    d_i = upper(abs(range(f(Y)-L*Y-p)_i)) + sum_j R_ij E_j.

All sums and products are outward. Thus, for e=x-z,

    D^+ |e| <= C |e| + d

componentwise, including at a zero component via the upper Dini
derivative. This uses the full Jacobian's signed diagonal, not an
absolute-value bound on that diagonal or a scalar maximum. C is
Metzler, so its exponential and its integral are nonnegative.
If b is a previously certified incoming error bound, comparison gives
|e(t)| <= w(t) with w'=Cw+d, w(0)=b. Writing

    w(t) = b + integral_0^t exp(s*C) (C*b+d) ds,

a uniform bound for 0<=t<=h is b+K*(C*b+d)^+, where
K=H*phi_1(H*C), H an upward bound on h. For an exactly representable h,
the separate endpoint bound exp(h*C)*b+K*d is also valid; take the
componentwise minimum with the uniform bound. If h is not representable,
use the uniform bound at the endpoint. Evaluate phi functions with the
existing validated algebra kernel; use nonnegative entrywise upper
bounds on the resulting positive matrices. Require the entire uniform
box to be strictly inside the original trial box. The first-exit
argument and local existence/continuation on the expanded compact
domain then prove existence throughout the slab and the correction
bound, without imposing a contraction of the Volterra operator.
Carry the endpoint to the next slab of the same reference. Start at
zero; no reset of the exact reference or tolerance relaxation.

Compute the established scalar global/sequential bounds as an
independent fallback. A failed componentwise proof does not invalidate
a scalar proof. If both certify the complete partition, take the
smaller radius separately for each component and observation. Add each
radius to its native model error exactly once, retaining the existing
overall model error cap and bounding-box checks. One-dimensional
problems continue to use the scalar certificate. The reference
construction, candidate order, adaptive step policy, and public
constructor are unchanged.

This is not a conservation-law projection or a proof that a mass
enclosure will shrink: axis-aligned componentwise corrections still
lose cross-component correlations. In particular Robertson's invariant
x+y+z is neutral, not a dissipative direction; mass width growth
requires separate investigation of the global remainder geometry.

Tests cover a stiff and a coupled comparison equation, an incoming
error with a nonmonotone second coordinate, strict rejection, invalid
Metzler data, non-point duration, and a nonlinear stiff component
augmented by a stationary coordinate. Benchmark profiling distinguishes
successful and unsuccessful comparison slabs (not complete candidate
successes). The extra matrix phi evaluation has a real cost; the
algorithm must demonstrate a net improvement, not just stronger bounds.
Use unchanged ROBE25 3/5 settings and cap 0.5 in the full evolver
research baseline, and unchanged short CVDP/ROBE25 settings first.
No local compilation or test execution by the assistant.


## Independent directional certificate prototype (2026-12-06)

ROBE25 mass diagnostics show that the sum of newly injected
independent local error-box widths is close to the observed
global mass width. The point polynomial's local mass drift
is much smaller in the initial transient. Symbolic continuation
alone does not remove most of that local injection. See the
benchmark journal for the measurements. Before changing the
state representation or the acceptance controller, construct
an independent directional certificate for a native validated
autonomous flow map, with no invariant supplied by the user.

Choose a fixed row l by approximate left-null elimination on the
point Jacobian at the midpoint of the first accepted step's
physical reach box. Column scaling, partial pivoting, a relative
rank threshold and rounding the normalized row to 24 dyadic
fractional bits are candidate-selection heuristics only. A
candidate may not exist, or may not be an invariant anywhere.
No claim relies on the approximate rank or nullspace computation.

For each original contiguous reach slab, evaluate f on an affine
Taylor coordinate map of the already certified physical reach
box. Use validated graded Taylor arithmetic and project the
vector field in coefficient space BEFORE taking its range.
This is important: an interval linear combination of independently
ranged components would lose cancellation. Independently swept
tails, field-evaluation error, and projection roundoff are retained.
The resulting interval F bounds l*f along every true trajectory.
Accumulate the outward interval integral of F times slab duration;
use [0,H]*F for a partial slab, H an upward duration bound.
For the original native point polynomial P, compute the range
of l*(P(x0,t)-x0), removing its old error box only in this
diagnostic copy. Projection and polynomial subtraction errors
remain included. Then

    l*(x(t)-P(x0,t)) =
        integral_0^t l*f(x(s)) ds - l*(P(x0,t)-x0).

The absolute upper bound of the interval right hand side is
a validated directional error radius. Take its minimum with the
original independent error-box support sum_j |l_j| E_j. The
endpoint polynomial is distinct from the last reach polynomial
and gets its own certificate using the full accumulated integral.
If l*f is nonzero, its integral is included, never assumed zero.
The existing local step is the existence and reach certificate.
No ODE or polynomial projection is performed, and no new step
is accepted as a result of this additional bound.

This is a first, deliberately limited directional certificate,
not yet a complete rotated-coordinate correction scheme. It is
particularly relevant to nearly conserved functionals; it need
not improve directions whose projected derivative has a wide
range. It does not construct an invertible full basis, modify
the local patch representation, or propagate constraints between
steps. Currently require autonomous native DP maps, no fixed
parameters, time last, a shared original state domain and an
ordered contiguous reach partition. A zero direction or invalid
structure is rejected. Future work must preserve a certified
directional bound jointly with the ordinary state errors, and
validate the effect on downstream composition/reduction.

Analytic tests include a singular and a nonsingular Jacobian and
two deliberately coarse certified identity maps, one for constant
conservative transfer and one for nonconservative translation.
Both have zero Jacobian; the second must retain the nonzero
directional error. This prevents a nullspace heuristic from
silently becoming a conservation assumption. No local execution
of tests by the assistant.


## Experimental within-step directional correction (directional-slabs)

Keep the exact forced reference z and its physical domain unchanged.
Let e=x-z and v=T*e, with T a fixed exact point matrix for the
whole candidate. Select a near-left-null row of the frozen L using
the existing heuristic, and replace one identity row having unit
pivot. Its inverse U is exact, with negated off-pivot weights.
No conservation assumption is made. Initially v=0.

For autonomous multi-slab candidates with a selected direction,
compute a second Metzler comparison on the same expanded physical
domain used by the original correction. Its majorant is formed
from interval T*Df*U, taking upper diagonal and absolute
off-diagonal entries only after the signed products. The transformed
defect is bounded by the coefficient-space projection T of the
already constructed defect polynomial, plus |T*(Df-L)|*E, where E
bounds the native representation error of the exact reference.
The mean-value segment is still inside the original expanded
physical domain. Interval Jacobian multiplication may lose
cancellations; it is not an exact invariant proof.

Use the existing positive comparison transfer on each slab,
carrying the chart endpoint radius into the next slab WITHOUT
reboxing to physical coordinates. The chart trial cap is the
maximum support of the physical trial box along the chart rows.
Require in addition that |U| times the chart tube radius fits
strictly in the original physical trial box. Indeed, the
comparison inequality holds before a first physical exit and
the strict physical tube bound precludes that exit. The chart
trial cap alone is not sufficient. For a failed slab disable
this alternative for the rest of the candidate. A complete
alternative gives physical tube and endpoint correction radii,
which can be minimized componentwise against the existing
independently proven scalar and vector results. Native reference
representation error is added once as before.

Only autonomous multi-slab candidates are tried. Single slabs,
timed/parameterized problems and nonsingular candidate Jacobians
retain the original proof. No public constructor or output
representation changes. No change to Evolution or guard/reset
logic. The added matrix products, projected defect, and
comparison exponential have a real cost; the physical inverse
image may not improve the old vector bounds. Measure that rather
than inferring it from the directional diagnostic. Profile counts
directional slab certified/uncertified, complete directional
candidate certificates and improved physical output maps
(including the independent endpoint); these counts include
rejected candidates, and the slab timer excludes defect
projection, which is within the existing Defect timer.

Analytic tests use two stiff conservative error transfers, a
nonconservative directional defect, and rejection when the
inverse image leaves the physical trial box. This is separate
from the unmerged chart-continuation prototype, which would
retain correlations across steps. Evaluate both ROBE25 and
CVDP at unchanged controlled standalone settings, with profile
off for timings and on for mechanism counts, then only after
successful tests propagate the experimental branch through
Evolution, Reasoning, Ariadne and ARCH. No main-branch change.


### Redundant comparison coordinates: final intra-step experiment

The fixed square chart experiment gave 86 steps/190 patches at T=1/8
and 204/997 at T=1 on ROBE25 instance 3, identical mass and physical
widths to the vector proof. At T=1/8 the profiler recorded 156/159
successful directional slab comparisons, 24 complete candidate proofs,
and zero improved physical maps. The comparison itself cost 9.477 ms
excluding projected defect evaluation. CVDP at T=1/2,1,2 had respectively
95,135,195 accepted single-slab steps; no directional activation. These
are reported runs, not a paired timing comparison with main.

Replace the square chart by redundant coordinates (e,q), q=l*e, while
preserving all physical rows. For each physical equation keep the
ordinary signed mean-value Jacobian row or eliminate one off-diagonal
term J_ij*e_j using q. For l_j nonzero the exact identity is
e_i' = sum_{k!=j}(J_ik-J_ij*l_k/l_j)*e_k + (J_ij/l_j)*q + r_i.
Interval arithmetic bounds every remaining coefficient. The eliminated
coefficient is exactly zero by the algebraic identity. Use the signed
diagonal upper bound and absolute off-diagonal bounds. The row with the
lowest weighted rate is selected using the ordinary slab tube when
available, otherwise the physical trial radius; a q scale is predicted
from incoming q and the projected derivative. These weights are purely
heuristic, not used as certified bounds. The q row uses l*J and the
coefficient-projected l*r defect. Solve one (n+1)-dimensional positive
comparison, retaining all endpoint radii and strictly checking the
first n tube components against the original physical trial radius.
This needs no inverse transformation. Keep the old scalar and physical
vector proofs unchanged and minimize independently certified physical
radii. Failure disables the redundant alternative for the candidate.
The existing activation and profile stages are unchanged. The test
covers conservative two-slab stiff transfer, nonzero q drift carried
across a boundary, and physical trial rejection. A benefit on ROBE25
is not guaranteed; interval Jacobian correlations and reference errors
remain limiting factors. No propagation downstream until the measured
benefit warrants it.


### Conclusion of the intra-step investigation (2026-12-06)

User-reported benchmarks of 962e6e8 and 5a26afb at identical
controlled settings, profile off, three samples. ROBE25 instance 3:
tolerance 1e-10, cap 1/32, graded-only 3/5, output compression,
history growth 4, ordinary interval continuation.

| T | Method | Steps | Patches | Combined s | Max physical width | Mass width |
|---:|---|---:|---:|---:|---:|---:|
| 1/8 | Square chart | 86 | 190 | .521010498 | 3.3153421397e-9 | 3.5554011957e-9 |
| 1/8 | Redundant coordinates | 86 | 193 | .510905207 | 3.4922105624e-9 | 4.1826498931e-9 |
| 1 | Square chart | 204 | 997 | 2.456675137 | 1.1855148419e-8 | 1.5456162905e-8 |
| 1 | Redundant coordinates | 200 | 1024 | 2.542620466 | 1.2068126831e-8 | 2.0167441495e-8 |

Both verified in all runs; zero extra retries. The redundant proof
doubles the maximum accepted step from 1/128 to 1/64, but the
mass width grows 17.64% and 30.48%. At T=1/8 its separate
profile-on run reports 149 successful / 2 unsuccessful directional
slab comparisons, 24 complete candidate proofs and 155 improved
physical output maps (including candidates). The comparison itself
costs 19.694 ms, excluding projected defect preparation, versus
9.477 ms for the square chart. This demonstrates local physical
improvement, not global improvement. Changes to accepted step
sequence confound a direct attribution of global error growth.
The original vector baseline is retained on main.

CVDP at T=1/2,1,2: both experiments give respectively 95,135,195
single-slab steps with endpoint remainder 1.8047855856e-6,
1.8900129176e-6,2.0212453263e-5. Combined times for the square
chart experiment: 2.771411333,3.899252416,5.747776351 s; redundant:
2.774744317,3.927352208,5.751524917 s. No directional activation;
this is a fallback regression control, not a directional efficacy
test. The earlier vector result at a different revision must not
be used to isolate the timing cost. Full unit test results unknown.

Decision: stop the intra-step experiment. Restore the vector
certificate, profiler and ordinary benchmarks from the main
baseline and preserve both experimental algorithms in Git history
(962e6e8,5a26afb). Continue inter-step investigation on the same
experimental branch, without modifying main or downstream gitlinks.

## Fixed directional chart continuation prototype (2026-12-06)

The local directional diagnostic reduced cumulative injection
indicators by 312.77x and 322.73x at T=1/8 and 1, respectively.
All local steps were certified. Preserve the benefit by changing
the carried coordinates, not by adding an error box in physical
coordinates. For a selected finite point row l with l_p=1,
replace row p of the identity by l. Its exact inverse replaces
row p by unit diagonal and -l_j for j != p. Both are dyadic
point matrices; no uncertain numerical inversion or orthogonal
eigenbasis is required.

The experimental chart state is a native DP vector Taylor map
of these coordinates, on the original arguments. Encode the
initial state by a validated linear coefficient action. Derive
each local physical domain from a conservative inverse image;
the existing solver and step accuracy check are unchanged.
Compose all ordinary physical tube and endpoint maps from the
same inverse image of the carried chart. Retain the nonpivot
physical coordinates. Replace the pivot coordinate with the
previous chart's pivot model plus the certified signed integral
of l*f (partial integral for each tube, full integral for
the independent endpoint). The ordinary maps and the integral
are certificates of the same actual solution and original
parameter; their componentwise conjunction in the chart is
sound. This eliminates the drift of the rounded local point
polynomial from the new directional coordinate. Include
interval/roundoff errors of the update and any original
directional uncertainty; never assume l*f is identically zero.
Do not box the chart back into physical coordinates when
carrying the endpoint or observing a linear functional.

This prototype uses ordinary physical composition, so other
coordinates can still incur wrapping. All reach patches are
formed, not just the endpoint. The chart is fixed after the
first successfully certified step. A missing candidate or
certificate is an explicit unsuccessful benchmark status,
not silently replaced by zero error or a restart. No
public solver API, symbolic policy, default, Evolution, or
ARCH changes. The implementation is standalone autonomous
native DP only. The diagnostic certificate still computes
the drift and alternative radii as well as the signed integral;
the redundant work is included in timing. Future work can
avoid it after the end-to-end benefit is established.

Two-step analytic regression for a conservative constant
translation and a nonconservative translation uses deliberately
coarse valid ordinary maps. Verify the directional endpoint,
mid-tube bound, physical component enclosures and original
argument domain. The nonconservative endpoint must advance
by the actual signed integral. This is not a projection
onto a presumed invariant. No local execution claimed.


### Evolution interoperability: representation contract and next gate

The fixed-chart benchmark is a proof of concept, NOT a new
physical FunctionPatch implementation. It cannot be passed as a
physical patch to an evolver: its result coordinates differ.
The relevant mathematical enclosure is x=U c(a), U=T^-1,
with native chart polynomial plus independent error in c. Thus
the physical remainder is U[-E,E], a shared-generator set. A
linear observable h*x is evaluated as (h*U)c(a); the analytic
translation test additionally demonstrates an affine guard whose
classification is lost by independent physical boxing. A
nonconservative translation crosses the threshold correctly.

Inspect the existing FunctionPatch interface and Evolution's
Enclosure and HybridEnclosure (evolution 71e75d6). Composition
is dispatched on the inner function patch: compose(g, state)
for guards, resets, auxiliary mappings and local flow. In
particular, new_state_constraint composes the physical constraint
with the state map, apply_map composes reset and updates dwell time,
and apply_parameter_reach_step joins the state/clock/parameter
maps and a new elapsed-time argument before composition and
adds an elapsed-time constraint. Kuhn reconditioning explicitly
downcasts to a native DP Taylor patch, with a uniform-error
fallback for other representations. Merely providing a physical
range() or materializing an independent error box at any of
these points would defeat the directional purpose.

Investigate a generic correlated remainder representation in
Function, building on SymbolicTaylorFunction's existing generator
policy rather than adding an exponential-specific branch to
Evolution. The local physical flow result needs a correlated
output certificate in the same argument coordinates and physical
result labels, not a chart-valued patch masquerading as physical.
Expose physical polynomial/linear image and shared remainder
generators without dropping their identities. Both inner and
outer correlated composition are necessary: the outer flow's
directional certificate must survive composition with the
incoming state. In particular evaluate linear functionals on the
generators BEFORE taking absolute support; nonlinear compositions
must use a validated residual bound. If a direction is absent,
or the certificate fails, the ordinary validated result remains
a sound fallback; do not silently claim correlation preservation.

The required interoperability tests are: affine and nonlinear
physical guards, domain restriction and projection/joins (time,
dwell, fixed parameters), independent endpoint vs every reach
slab, partial evaluation and parameter-dependent event time,
reset including dimension change, correlation-preserving error reconditioning and recombination,
and preservation of the existing hybrid event semantics.
UPPER and LOWER both carry outer numerical enclosures: UPPER
contains all relevant trajectories, LOWER contains a nonempty
reached subset. For an unsplit enclosure, conservative
reconditioning preserves both containment properties. It need
not distinguish semantics. An error parameter may enlarge
the enclosure without being a reachable state or a control.
This is already the design in Evolution: the continuous and
hybrid reconditioning triggers do not branch on semantics;
uniform_error_recondition exposes scalar errors as shared
parameter-domain extensions tagged ERROR (one per scalar
component). A correlated implementation should instead expose
each shared generator once, adding its full vector column
to the state polynomial, embedding clocks, fixed parameter
maps and constraints in the enlarged common domain. Do not
discard generator identities by materializing componentwise
radii before reconditioning. Kuhn reduction must retain the
same conservative containment contract and account for
discarded dependencies; it does not require separate UPPER
and LOWER algorithms. The existing distinctions for subdivision,
guard filtering, event ordering and horizon publication remain
unchanged: a restriction of an outer LOWER enclosure does not
by itself certify a nonempty reached subset of the restriction.
The simple
uniform partial integral in the chart prototype is a value
bound, not a differentiable time model suitable for event root
finding by itself. Retain the original certified event analysis
or prove the additional differential/event properties before
using a correlated tube there.

First measure the chart experiment against the restored ordinary
baseline; monitor all physical widths and runtime, not only
mass. Chart inversion can widen the local physical domain, so a
small directional width does not by itself establish utility.
CVDP remains a controlled baseline until a generic correlated
representation supports its nonconservative dynamics; do not
force a conservation row into the solver. No Evolution or ARCH
dependency update before standalone numerical evidence and a
representation design that meets the above contract.


### Fixed-chart results and general-field experiment (2026-12-06)

User-reported 456ff09 controlled three-sample comparison:
ROBE25 instance 3, 1e-10, cap 1/32, graded 3/5, compression,
history growth 4, diagnostics 1. Both policies verified with
zero extra retries. Timings are local+compose, not process wall time.

| T | Policy | Steps | Patches | Local s | Compose s | Combined s | Max physical width | Mass width |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1/8 | interval | 86 | 190 | .506863459 | .012165361 | .519028821 | 3.3153421397e-9 | 3.5554011957e-9 |
| 1/8 | directional | 87 | 201 | .498621703 | .025127274 | .523748977 | 3.5821068334e-9 | 2.5535129566e-15 |
| 1 | interval | 204 | 997 | 2.366657312 | .061320289 | 2.427977602 | 1.1855148419e-8 | 1.5456162905e-8 |
| 1 | directional | 216 | 1050 | 2.487229586 | .126016442 | 2.613246028 | 1.5816597365e-8 | 3.1086244690e-15 |

Actual carried mass improves by about 1.39 million and 4.97
million, with time costs +0.91% and +7.63%. Max physical width
increases by 8.05% and 33.42%; no all-direction accuracy
improvement established. The three rounds agree numerically.
No new invariant was supplied to the solver.

CVDP has a substantial uncertain initial box and need not
have a near-null direction. The uniform signed integral can
destroy parameter dependence even though it remains sound.
Add a standalone experiment: keep the original near-null
heuristic if it succeeds, otherwise select among every pairwise
sum and difference of state coordinates by minimum globally
scaled L1 norm of l*J. This is deliberately a limited heuristic,
not an optimal direction or a conservation assumption.
The guarded chart chooses independently for every reach slab
and endpoint between the uniform-integral model and the direct
projection of the composed ordinary model, by smaller native
Taylor error. Report the chosen row and number of endpoint
integral updates. This is not a guarantee of narrower physical
ranges. An explicit directional-integral policy forces the
original ROBE25 procedure for a short stress test. The
interval-directional comparison includes ordinary interval,
symbolic (same configured budget) and guarded fixed chart.
Existing all still means interval+symbolic. The local solver
and ROBE25 benchmark remain unchanged. The chart may retain
no new certified directional information on CVDP if the
projected map always wins; such a result motivates a more
general correlated representation, not a special CVDP row.

The QR preconditioning already in the graded Taylor-series
integrator chooses directions from the linear coefficients of
the current parameterized state/local transition and carries
a two-layer map. The directional certificate uses dynamics
rather than the shape alone. Investigate shared correlated
function algebra with optional QR on the complement of
certified directions; distinguish geometric preconditioning,
local directional proof, and remainder representation. All
validated solvers with suitable structured flow maps can
support the continuation in principle; current prototype is
autonomous native DP, not a general implementation yet.


### CVDP comparison and extraction of common preconditioning (2026-12-06)

User-reported c385010, CVDP full initial box, DP, tolerance
1e-7, ARCH cap .02, graded 3/5, compression, history growth
4, three samples, profiling off, symbolic budget 128:

| T | Policy | Steps/patches | Local s | Compose s | Combined s | Max width | Endpoint remainder |
|---:|---|---:|---:|---:|---:|---:|---:|
| .5 | interval | 95 | .593069037 | 2.649080443 | 3.242149480 | .26508017805 | 1.8047855856e-6 |
| .5 | symbolic/128 | 95 | .600721526 | 2.764987017 | 3.365708543 | .26507897996 | 1.2057434687e-6 |
| .5 | directional | 95 | .606452028 | 2.725325417 | 3.331777444 | .26515168256 | 8.0432135528e-5 |
| 1 | interval | 135 | .828057207 | 3.736310737 | 4.564367943 | .12430972903 | 1.8900129176e-6 |
| 1 | symbolic/128 | 135 | .832598275 | 3.889766889 | 4.722365163 | .12430893060 | 1.5600070981e-6 |
| 1 | directional | 135 | .849656388 | 3.847250731 | 4.696907119 | .12555082741 | 6.2215194244e-4 |
| 2 | interval | 195 | 1.157234485 | 5.560363809 | 6.717598294 | .19963611277 | 2.0212453263e-5 |
| 2 | symbolic/128 | 195 | 1.156995878 | 5.734214906 | 6.891210785 | .19963380590 | 1.8129904445e-5 |
| 2 | directional | 202 | 1.241161221 | 5.895181558 | 7.136342779 | .30619499537 | 5.3287731528e-2 |

All runs reached target, zero extra retries. Directional
row (1,0,-1,0) in all nine rounds. Integral update counts
0/95, 0/135, 18/202, identical across repetitions.
The chart worsens remainder by 44.6, 329, 2636 times,
even before an integral update is selected. Repeated
physical materialization and reprojection are a likely
cause; isolate before attributing the deterioration to a
single operation. At T=2 max physical width +53.38%.
Symbolic lowers endpoint remainder by 33.19%, 17.46%,
10.30%, with measured combined overhead 3.81%, 3.46%,
2.58%. These are representation errors, not total
reachable-set widths. Do not select fixed charts as a
universal production algorithm. Conclude that experiment.

Five independent choices are now an explicit design goal:
numerical solver; optional geometric preconditioning (none,
QR, future); optional additional directional certificate;
interval or symbolic remainder propagation; reconditioning
strategy. In particular continuous Evolution currently
disables reconditioning when it detects the specialized
PreconditionedGradedTaylorSeriesIntegrator. Eliminate
that coupling in the eventual common continuation, keeping
state/time/dwell/parameter/constraint maps synchronized
and conservative reconditioning common to UPPER/LOWER.

First extract the existing state factorization into
preconditioning.hpp and solver-independent
precondition_state(state,factory,strategy).
Preserve the exact existing QR orientation selection,
rank-deficient/rectangular identity fallback and carried
map contract. Extract precondition_state_box and
precondition_vector_field for the true transformed field
A^{-1} f(c+A*y,t,p), preserving trailing arguments and
validated derivatives. The existing timed graded path
delegates to these helpers, with identical legacy time
insertion; the specialized autonomous QR/Gronwall path
and all solver acceptance logic remain intact. IDENTITY
means centring without rotating, not no preconditioning.

Next build a generic validated step/continuation strategy
over IntegratorInterface, with independent endpoint and
reach slabs, physical error acceptance, validated affine
inverse and native time/parameter metadata. Retain the
two-layer QR carried-map regression: re-factor the fresh
local transition before composition, rather than repeatedly
boxing the accumulated physical map. Do not assume all
backends have the same capabilities: set-valued inclusion
fields require a validated affine image of the entire
multifunction, not just of one selection. Never silently
drop preconditioning. Preserve specialized graded
certification as an internal optional numerical optimization
until a generic path is equivalent or better. The final
public API should not require a separate preconditioned
subclass for each solver.

Test standalone affine factorization, exact shear inverse
box and time/parameter field transforms; retain legacy
tests. No changes to public step interface, default solver,
or dependency pins in this extraction. Function branch
c267b77 has new correlated primitives, pending validation
before pinning it or propagating all consumers. No builds
or test runs performed by the assistant.

#### Factory ownership in the standalone regression

Ubuntu compilation of 7855b3c reports three errors in the new
solver-independent test: make_taylor_function_patch_factory returns
an owning raw interface pointer, not a FunctionPatchFactory wrapper.
Construct the ValidatedFunctionPatchFactory explicitly using its
existing pointer-taking constructor, as in IntegratorBase. The
wrapper owns the factory and provides create_identity/create_zeros
and the argument type required by precondition_state.
No numerical or coverage changes. Compilation not yet reverified.

#### Compare the actual outer box in the shear regression

macOS ab2f246: 13/14 cases in test_preconditioned_integrator
pass; only the new standalone case fails at subset of the exact
interval [-2,2] in local[0]. The analytic image remains
[-2,2] x [-1,1]. Interval subset compares one-sided bounds
as uncertain numbers, not the stored outward endpoints of the
outer enclosure; definite containment in this direction is not
established by that comparison. Use refines of the analytic
FloatDPBounds against cast_singleton of the computed interval.
Verified the pinned Interval and Numeric implementations:
cast_singleton retains the outward endpoints and Bounds::refines
compares both stored raw endpoints in the containment direction.
No weaker analytic expectations, tolerance, or production change.
The correction remains to be tested.


#### Common equation continuation over IntegratorInterface

148df47 passed Ubuntu, macOS and Coverage; Windows and
Sanitizers still running at the time of this change.
Add PreconditionedFlowStep and independent preconditioned_flow_step
overloads in validated_step_integrator. No downcast to a
numerical integrator. Autonomous adaptive requests use the
backend's ordinary bound/step selection; physical local reach
and independent endpoint are checked against an explicit
physical error tolerance, and a failed certificate retries
with half the attempted duration down to the configured minimum.
Prescribed timed steps instead require a supplied BounderInterface
to certify the entire widened local initial box. A rotated
physical bound alone need not prove existence for that box.
Do not shorten a prescribed step. Preserve absolute time,
time offset, all reach slabs and fixed parameter metadata.
Carry the re-factorized fresh physical local endpoint composed
with the previous normalized map; never re-factor the already
composed physical enclosure. Result exposes physical common
step and next carried state separately; neither is mutable
solver state. The original integrator API remains unchanged.

New analytic tests use ordinary GradedTaylorSeriesIntegrator
and TaylorPicardIntegrator on two rotation steps under both
identity orientation and QR, with a nontrivial initial map and
nonzero absolute start, plus a prescribed timed Picard equation
with a constant parameter. This first generic path supports
structured single-valued equations with native DP Taylor state
maps and the existing common parameter-prefix convention.
No support yet for arbitrary external clock/parameter maps,
set-valued numerical fields, symbolic carried state, or
stationary-component exact map preservation of the old
specialized implementation. These must be resolved before
removing that legacy class. Evolution reconditioning and
strategy configuration are not modified; no Function pin
change. No compilation or tests performed by the assistant.

#### Exact-double test tolerance portability

Ubuntu 3e1c270: 14 existing cases pass; both new common
preconditioning tests throw in ExactDouble::_checked_long_double.
Both use the non-dyadic decimal literal 1e-6_x. Numeric's _x
requires the long double literal to be exactly representable as a
double; this fails on platforms with extended long double precision.
Use ExactDouble(1e-6), explicitly taking the already rounded double
as the exact tolerance, consistent with ordinary double-valued
solver configuration. All dyadic time/state literals, numerical
scenarios, assertions and solver code remain unchanged. The new
common path still needs runtime validation after this fix.

#### Stationary physical components in the common pipeline

ab41acf passed Ubuntu, macOS, Windows, Coverage and Sanitizers.
Preserve the original physical map when the actual physical field
component is certified zero over the complete composed reach box
(and absolute time interval and fixed parameter domain for timed
steps). Never use a local transformed coordinate's derivative or
sample to infer stationarity. Restore the original component for
the independent endpoint and embed it over every reach slab's own
time interval; rebuild the outer boxes. The two-layer carried
local map stays independently conservative; the restored physical
map is carried as metadata for the next step. This change does not
alter the local tolerance or add a new local solver optimization.
The generic test covers three steps with two backends, both
orientations, a nontrivial shared initial parameterization, exact
stationary coefficients/remainder and the analytic moving component.
The generic path still needs the old specialized constant local
coordinate optimization, external correlated clocks/parameters,
and inclusion capability. No Function pin change or assistant build.

#### Stationary local flows and carried singletons

7121b55 passed all five numerical CI workflows. Check zero physical
derivatives over the full reconstructed LOCAL tube before checking
physical local tolerance. A stationary local output equals the
initial affine expression c_i+A_i*y, even for an enlarged local
box. Do not erroneously replace it by a constant merely because
the actual carried initial enclosure is a singleton. Restore the
certified affine expression over every local reach and endpoint;
check tolerance on these full-domain maps. After composing the
physical common step, specialize the private carried transition
only for stationary components with structurally constant original
Taylor models (zero remainder, no nonconstant coefficients).
This specialization is only used on the carried state, not published
as a flow for all points of the local box. Keep the two-layer
factorization. Skip exact zero multipliers in the output transform.
Add three-step singleton regression with both ordinary solvers and
orientations, checking exact physical maps, next frame centre and
analytic moving component. The earlier correlated stationary
regression guards against collapsing nonconstant components.
The shared infrastructure should eventually transport c+A*(P+R)
without imposing any common strategy selection; directional
certification must remain independent of orientation. External
clock/parameter and inclusion support are still pending. No local
build or test by assistant; no changes to Function or main.

#### Common external correlated clocks and parameters

7af7906 published; user reports green, connector confirms Ubuntu,
macOS, Coverage and Sanitizers success, Windows still in progress
at inspection. Add adaptive external-map overload to the common
preconditioning pipeline. Clock and parameters share the carried
original domain. Condition locally on their ranges and solve the
actual equation with t=t0+elapsed, or f(x,p) if autonomous in time.
Use the supplied bounder in local coordinates and preserve all
slabs. Compose every reach and the independent endpoint with the
original clock and parameter maps. The common output time is
elapsed starting from zero; it does not claim a scalar physical
absolute clock or retain independently sampled conditioning axes.
The caller advances its correlated clock map between steps.
Stationarity uses the full local physical certificate for this
path, not an evaluation with mismatched external time metadata.
Select the QR frame using a midpoint slice of the fresh endpoint
only as an orientation heuristic; apply the validated inverse
frame to the full parameter-dependent endpoint before composition.
This also enables QR selection for the existing fixed-parameter
common overload. Add the previous correlated-clock analytic
regression to the generic pipeline for both Picard and Graded
Taylor and both orientations; retain original tests. No changes to
Function, Evolution or dependency pins. No assistant build/test.

#### Correlated conditioning factory correction

The 8808ecb macOS compilation failed because FunctionPatchCreator::create
is non-const. Use a mutable local creator in conditioned_flow_arguments,
matching ordinary_flow_arguments. No change to numerical semantics or tests.

#### Affine numerical adapters for inclusions

0fcb650 passed Ubuntu, macOS, Coverage and Sanitizers; Windows
was still running at inspection. Begin inclusion generalization
with autonomous and timed affine field adapters, independent of
integration algorithm. Transform only states and velocities, not
time, fixed parameters or freely varying input coordinates. The
box extension uses validated forward and inverse affine images.
A supplied local box must map entirely inside the physical field
domain, not merely be the bounding box of its inverse image.
For structured input providers, compute the exact rational inverse
of the finite binary coefficients by pivoted Gauss-Jordan elimination;
never treat rounded QR as exactly orthogonal or freeze interval
inverse entries into an effective field. Construct an exact
formula field, keeping input domains unchanged. Unsupported
provider access explicitly rejects. Tests use a nonorthogonal map
with inverse entries involving thirds, timed and autonomous
fields, domain rejection and singular map rejection. This is
only the field-transformation layer; no generic inclusion flow
continuation or box-to-structured conversion is claimed yet.
Structured inclusion steps can introduce different numbers of new
input coordinates in reach and endpoint, so the equation-only
composition helper cannot be reused without adapting its domain
contract. No Function or dependency change; no assistant build.

#### Structured inclusion continuation in local coordinates

e460522 passed Ubuntu and macOS at inspection; other workflows
were running. Add common prescribed-step overloads for autonomous
and explicitly timed structured inclusions, with a caller-provided
local state bound. The affine adapter verifies the physical image
of that bound. The numerical backend still certifies the step;
no solver-specific dispatch or implicit box restart is introduced.
Lift each local patch separately: preserve the entire original
carried domain, append time for reach, then append exactly the
fresh input axes of that patch. Reuse fixed parameters from the
original prefix. Compose the independent endpoint and select its
fresh QR frame before carrying the old mapping. Preserve numerical
time metadata (autonomous local time is shifted to caller time).
Do not treat input approximation error as equation truncation
error. Regression checks two autonomous steps, both orientations,
analytical extreme selections, old domain retention, differing
reach/endpoint input counts, time sections and rejection of a
box-only certificate. Timed overload still needs dedicated tests;
stationary-map preservation, correlated external maps for timed
inclusions, and explicit box-only affine continuation remain
separate follow-ups. No assistant build or dependency changes.

#### Timed structured inclusion regression

bdc6cc3 passed Ubuntu, macOS, Windows, Coverage and Sanitizers.
Exercise the existing prescribed timed preconditioned overload with
x'=t+p+u, a nonzero initial clock and non-centred initial state,
two unequal durations, fixed parameter axes, and distinct old/new
input coordinates. Use both IDENTITY and QR strategies. Verify the
absolute time metadata, original domain prefix, time sections at
the middle and end of each step, and independent endpoint. Check
the analytical extreme constant input selections conditional on each
original state and fixed parameter endpoint. Reject a changed fixed
parameter domain and an out-of-domain clock. This is a scalar
regression, not a test of nontrivial multidimensional QR rotation.
No numerical implementation, dependency, or other tests changed.
No assistant build or test run; CI must validate the new regression.
Stationary inclusion maps, external correlated clocks and box-only
continuation remain separate follow-ups.

#### Stationary physical inclusion components

At inspection e59d16e passed Ubuntu, macOS, Coverage and Sanitizers;
Windows was still running. Generalize the existing stationary equation
mechanism to structured autonomous and timed inclusions. Evaluate the
original physical multifunction on the entire reconstructed local tube
(and absolute time and fixed parameter domains for timed fields).
Only a certified zero interval across ALL input selections permits
restoring the initial affine row. If an outer box exceeds the field
domain, skip that optional proof. Also check the composed physical tube
for additional stationary rows. Lift the original physical scalar map
onto each reach or endpoint's own appended time/input axes, rebuild
outer boxes, and specialize private carried singletons only under the
full local proof before selecting the next frame. Do not equate zero
midpoint velocity with stationarity or discard any input coordinates.
Tests cover two steps, both orientations, autonomous and timed fields,
correlated and constant stationary maps, exact Taylor coefficients and
remainders, and analytical extremes of the moving row. No dependency
changes, no assistant build or test run. External correlated clocks
and box-only continuation remain separate follow-ups.

#### External correlated clocks and parameters for structured inclusions

3ea2a6f and e59d16e passed all five numerical CI workflows. Add a
prescribed timed overload accepting clock and parameter maps on the
carried domain. Re-express the physical field as F(x,elapsed+clock,p)
using the original validated box extension and exact symbolic field
substitution; keep the original free input block. Check the entire
independently conditioned clock interval plus elapsed time against the
physical time domain, and the parameter ranges against their domains.
The affine adapter and selected numerical backend then certify the
local step. Compose each reach and independent endpoint with the
original conditioning maps, retaining previous input axes and appending
only elapsed time (reach) and that patch's fresh input axes. Publish
elapsed-time metadata and no independently sampled fixed parameters.
The caller advances and embeds its clock and embeds fixed maps between
steps. The stationary proof uses the clocked physical field with the
full local conditioning domain, and preserves each patch's own suffix.
Tests use an uncertain clock and anticorrelated parameter with exact
cancellation, two steps, both orientations, intermediate time sections,
analytical input extremes, a bound excluding independent conditioning
resampling, and rejection of mismatched domains and an invalid clock.
This is a scalar regression with a supplied local bound; no new
adaptive inclusion acceptance policy, box-only continuation, dependency
change, or assistant build/test. CI validation is pending.

#### Guard optional conditioning before logical predicates

2ac3946 failed all five CI workflows. User-supplied UBSan trace
identifies a null member call in inclusion_flow_arguments at line 623,
while running the previously passing autonomous structured inclusion.
The mixed logical expression combines a pointer guard with Ariadne
logical predicates, whose overloaded operators cannot guarantee
short-circuit evaluation. Separate the null test from the conditioning
map checks in control flow. Likewise guard indexing the old fixed
parameter prefix separately: external maps need not have that prefix.
Keep the common implementation and every regression unchanged; no
numerical algorithm or dependency changes. No assistant build/test;
CI must confirm the fix and the new correlated inclusion test.

#### Native Taylor multifunction integration

The user clarified that native inclusion integrators must provide Taylor
maps like equation integrators and requested TaylorMultifunctionIntegrator
as the name of the former FirstOrderMultifunctionIntegrator. Do not add a
box-only affine continuation to accommodate an inconsistent native result.
Share the existing first-order strict tube proof X+[0,h]V inside B with
V the validated velocity enclosure on B and the entire time/parameter
domains. Construct x(s)+elapsed*v and x(s)+h*v from this numerical proof,
not from the projected endpoint box. Every actual trajectory's mean
velocity at each positive time lies in V by convexity. Fresh coordinates
are enclosure variables, not frozen inputs or differentiable trajectory
certificates. Append only non-singleton velocity coordinates, and reach
time, retaining old axes and exact stationary rows. A box extension may
lose velocity dependence on state, clock and p, but not dependence of
the carried initial map. Reach uses elapsed time with the appropriate
absolute-time offset. Retain the explicit legacy flow_step and box adapter
as compatibility projections only. Rename all integration C++ and Python
callers; downstream users will need migration when the branch is merged.
Tests cover native and preconditioned continuation, timed/autonomous
fields, both orientations, old axes, conditional extremes, stationarity
and switching selections. No assistant build or dependency changes.
This replaces the pending box-only preconditioning task; validate before
migrating Graded optimizations.

#### Remove the obsolete box-only integration contract

The user explicitly rejected compatibility APIs. Remove the box-only
adapter, both legacy solver interfaces, the box-only integration result
and its conversion, their flow_step methods and Python bindings. Both
native inclusion solvers now expose only the common structured step
contract; a selected inclusion's bounding_step is solely a projection
of its own structured certificate. Retain the box-extension FIELD
interfaces: numerical field evaluation and solver output are distinct.
Migrate tests to common requests, preserving analytic containment,
invalid bounds, unsupported fields, switching input and continuation
coverage. Test a method change from selected inclusion to Taylor without
losing old axes rather than expecting rejection by a deleted adapter.
Fix the reported macOS compile failure: check boundedness and emptiness
on the exact box of certified velocity endpoints, not by mixing upper
and lower validated logical predicates in a Boolean expression.
No alias, compatibility layer, dependency pin change or assistant build.
The preceding d9225bf was not validated; this commit requires fresh CI.

#### Public configuration and reconditioning ownership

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

#### Compile-only test correction

acf919e reached test compilation on macOS, where -Werror rejects the
unused FloatDPBounds alias in test_taylor_multifunction_stationary_and_switching.
Remove only that alias; keep every assertion and scenario. No numerical
changes, dependency changes or assistant build/test. CI validation pending.

#### Exact dyadic tolerance in Taylor inclusion regression

The user reports d780ccb completed 25/26 cases in the validated-step
suite; the remaining case throws from ExactDouble::_checked_long_double
before the state-dependence assertion can be evaluated. Replace the
non-binary-exact decimal _x literals 0.124999 and 0.125001 with the
exact hexadecimal dyadic endpoints 1/8 +/- 2^-20. The tolerance is
slightly narrower than the intended 1e-6 and preserves the semantic
check of dependence on the original initial-state coordinate. No
algorithm, scenario, assertion predicate or dependency changes. No
assistant build/test; CI must evaluate the corrected assertion.

#### Migrate fixed-order graded Gronwall certification

9047edf passed Ubuntu and macOS; other workflows were still running
at inspection. Start the Graded optimization migration without removing
the specialized class or changing the default ordinary series solver.
Expose GradedTaylorSeriesCorrection::{SERIES,GRONWALL} on the ordinary
GradedTaylorSeriesIntegrator (C++ and Python, clone by value, stream
configuration). SERIES remains the default. GRONWALL is an explicit
choice for fixed spatial/temporal orders and autonomous equations;
unsupported requests are rejected, and an uncertified candidate or
excessive error throws FlowTimeStepException rather than silently
choosing another numerical certificate. The common affine continuation
can use the ordinary configured backend. Physical tolerance integration
with public preconditioning configuration remains a subsequent step.

Source audit: the specialized path used exp(L*h)*(a_i+h*d_i) per row
with L an infinity-norm Lipschitz bound. That is not valid for coupled
components: a row with zero direct defect can receive error from another
row. Also, the recurrence-field defect has a truncation question already
noted by its exact-polynomial diagnostic. Do not migrate either as a
production proof. Treat only the retained polynomial P as exact (clear
its unknown Taylor remainder), evaluate f(P) with validated Taylor-model
arithmetic, and compute the derivative of that exact polynomial. Check
that P and the certified exact flow stay in the same convex bounding
box. For each row form q_i=a_i+h*d_i with upward rounding, R_i an upper
Jacobian absolute row sum, L=max R_i, U=exp(L*h)*max q_i. Gronwall bounds
the entire infinity-norm error by U; integration of the componentwise
inequality gives min(U,q_i+h*R_i*U) for each row, including off-diagonal
error transmission. Attach those validated radii to P. The former
specialized path uses this same proof, retaining its historical lazy
ordinary fallback and diagnostic comparison. No performance equivalence
claimed: direct Taylor evaluation and the conservative coupled bound
must be benchmarked before retiring the specialized path. The earlier
recurrence optimization remains useful for proposing P; its defect is
not accepted as a certificate without an independent truncation proof.

Regression uses x'=y, y'=z, z'=1 from zero with first temporal order:
exact x=t^3/6 is nonzero despite zero direct first-row defect. Check
reach sections, independent endpoint, explicit configuration and clone,
and reject adaptive orders in GRONWALL mode. Python exercises the public
configuration and constant flow. No dependency changes, no assistant
build/test. Do not remove the specialized class until corrected
certificates, generic path, configuration and benchmarks are validated.

#### Resolve the Gronwall initial-defect patch overload

fcefd5b failed macOS compilation because partial_evaluate on the native
scaled Taylor patch was subtracted directly from a type-erased factory
identity, leaving several operator- overloads viable. Store the initial
polynomial in the common ValidatedVectorMultivariateFunctionPatch type
before subtraction, as already done in the specialized path. The
validated arithmetic and numerical certificate are unchanged. No test,
configuration or dependency changes; no assistant build/test.

#### Avoid shadowing the translation-unit zero constant

80c2789 failed the Windows build with MSVC C4459 under /WX: the local
FloatDP zero in certify_graded_gronwall_candidate shadows Ariadne::zero
at translation-unit scope. Rename only that local constant and its
uses to zero_bound. No change to numerical arithmetic, tests or
dependencies; no assistant build/test. CI validation pending.

#### Exercise the configured Gronwall backend in generic affine continuation

c1cae9a passed Ubuntu, macOS, Coverage and Sanitizers; Windows was still
running at inspection. Extend the existing two-step sheared rotation
regression to the configured ordinary Graded GRONWALL backend (fixed
orders 5/5), retaining all SERIES and Picard checks, IDENTITY and QR,
absolute time, analytic reach/endpoint containment and original domain.
Do not yet claim the configuration of affine continuation itself is
complete: it still uses the explicit generic helper.

Eliminate diagnostic-only recurrence-defect construction from clean
Gronwall runs. The centre recurrence and retained polynomial remain
unchanged; the optional recurrence defect and comparison diagnostics
are generated only when explicitly requested. Move the old diagnostic
initial defect and Jacobian calculations inside that same guard, so
the production proof computes them only once, on the exact retained
polynomial. Retain the diagnostic comparisons for investigation.

Add opt-in CVDP --integrator graded-gronwall (fixed orders 5/5, existing
1e-7 tolerance) using the common ordinary continuation benchmark. This
isolates the configured numerical backend without attributing differences
to QR geometry. The historical all workload is unchanged. No performance
results yet; a like-for-like carried QR benchmark and public affine
configuration remain necessary before retiring the specialized class.
No dependencies or default correction changes; no assistant build/test.

#### Configured affine continuation for autonomous equations

b6c2086 passed Ubuntu, macOS, Coverage and Sanitizers; Windows was
still running at inspection. Begin the public configuration migration.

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

#### Complete the public affine dispatch across existing field capabilities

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

#### Carried QR performance comparison before retiring the specialized solver

73dc197 is the current branch head; all five workflows were still running
at inspection. Add one opt-in comparison mode to the existing CVDP and
ROBE25 benchmark executables, sharing the same harness. The historical
preconditioned-series comparison called the old single-flow interface:
it was not a comparison of carried affine states. Here the legacy
preconditioned_step carries final_state and the generic configured
IntegratorBase::step carries its result into the next common request.
Never compose a second time or restart from a physical box. Add the
public adaptive autonomous initial-map request (C++ and Python) so the
identical original benchmark map, including the ROBE25 singleton state
on a non-singleton parameter domain, is used by both paths. Extend the
configured rotation and Python continuation regressions to this request.

Compare legacy QR (historical Gronwall with its ordinary SERIES fallback),
configured QR with strict GRONWALL, and configured QR with SERIES as a
control. All use fixed spatial/temporal orders 5/5, identical constructor
tolerance and default sweep threshold and Lipschitz setting; each uses
the existing problem-specific tolerance (CVDP 1e-7, ROBE25 1e-10).
The generic path also checks the local-coordinate error against its
numerical tolerance, and uses independent local bounding, unlike the
legacy physical-box bound transformation; the old fallback policy is
not the same as the explicit strict new certificate. These are deliberate
production-path comparisons, not an isolated timing of identical proof
operations. The geometric strategy is QR in all cases (same initial map;
subsequent charts may differ because certified endpoints differ).
Report combined measured time including initial factorization, solver
dispatch, retries and composition; do not mislabel it as local integration
time. Report reached horizon, steps/patches, step sizes, endpoint box,
maximum width and accumulated endpoint remainder. ROBE25 additionally
checks mass containment and width at the historical probe. Check every
reach/endpoint's parameter domain and finite range, and reproducibility
across rounds. A failure to reach the horizon is not a speed improvement.
No comparison of cumulative remainder against a local tolerance.

Run in Release, diagnostics disabled, e.g.
```sh
benchmarks/benchmark_CVDP --integrator affine-comparison --policy interval --horizon 2 --trajectory-samples 3
benchmarks/benchmark_robe25 --integrator affine-comparison --policy interval --instance 3 --horizon 1/8 --trajectory-samples 3
benchmarks/benchmark_robe25 --integrator affine-comparison --policy interval --instance 3 --horizon 1 --trajectory-samples 3
```
For a full sweep omit --instance or select all. Run shorter horizons
first; the old specialized internal retry loop has not been changed.
Do not infer performance equivalence or remove the specialized class
until measured results and functional validation are available.
Existing benchmark modes remain unchanged. No dependency changes;
no assistant build or benchmark execution.

#### Make carried QR benchmark failures observable and bound numerical retries

User reports neither short ROBE25 nor CVDP finishes or prints output.
Source inspection identifies two unbounded reduction loops: the legacy
autonomous carried step and the bounded native adaptive step called by
the configured path. Neither guarantees an attainable tolerance as h
shrinks (spatial and floating-point errors may have a floor). Limit
both to 64 attempts and require positive strictly decreasing retry
steps, preserving the existing reduction sequence and accepted proof.
Do not impose a new absolute minimum on native integration, since very
small steps may be legitimate. Match the existing timed legacy retry
limit. Add a deterministic rejecting bounded-solver regression; no
assertion or certificate weakened. This is a confirmed code defect,
not yet a confirmed diagnosis of the reported runtime stall.

The comparison now announces every method and round before calculation,
prints the first attempted step even with progress disabled and prints
termination status immediately. --progress 2 additionally prints every
attempt and accepted step. Allow --integrator affine-legacy,
affine-gronwall or affine-series to isolate each path without waiting
for the other methods. Retain affine-comparison for the full comparison.
No change to tolerances, fixed orders, mathematical certificates, or
dependencies. No assistant build or benchmark execution.

#### Diagnose the stiff ROBE25 regression on shared affine frames

The CVDP short-horizon comparison at T=1/8 reached the horizon:
legacy 7.301079 s (12 steps), configured QR Gronwall 1.860786,
1.847401 and 1.857959 s (13 steps), essentially the same physical
endpoint width and slightly lower accumulated remainder. The ROBE25-3
first accepted duration instead fell from 2.34375e-5 to 7.32422e-7
(32x smaller), and the configured full comparison was interrupted.
Do not retire the specialized class on the CVDP result alone.

Add opt-in ROBE25 --integrator affine-probe --policy interval --instance 3.
It does not run the full trajectory or repeat samples. Compare the
physical-bound/inverse-image strategy and the local bounder, and the
symbolic transformed field and legacy materialized Taylor patch, as a
2x2 experiment on the same initial frame and a shared frame after 32
legacy accepted steps. Reuse the same duration grid for each comparison,
skipping trials larger than the corresponding certified cap. Report the
bounder cap, box, field-construction time, polynomial recurrence time,
certificate time and explicit certificate rejection reason. Inspect the
existing raw Gronwall candidate before numerical acceptance, and report
local versus reconstructed physical reach/endpoint error acceptance.
This diagnostic does not change any production tolerance or choose
fallbacks. The patch-based experiment reproduces the legacy representation;
it does not establish a general proof for differentiating arbitrary
validated patches. The old SERIES fallback remains a separate possible
cause of the observed difference. The physical-error check is before
stationary-row restoration (ROBE25 has no individually stationary rows).
The diagnostic is internal, not a new configuration option for integration.
No dependency changes; no local build or benchmark execution by assistant.
All five workflows of 595ea2f passed before this change.

#### Separate the solution enclosure from the Jacobian enclosure in Gronwall

ROBE25-3 probe: both bounders propose h=3.7499997416e-4; all
four bound/representation combinations first certify h=7.3242182452e-7.
The intervening candidates are rejected as polynomial-outside-bound,
not because of the tolerance. The first accepted symbolic candidate
error is 7.87531914e-13 against 1e-10. The patch recurrence and
certificate cost about 2.974 ms together, symbolic 6.075 ms, on that
same physical-bound trial. The legacy accepts h=2.3437498385e-5,
consistent with its SERIES fallback rather than a larger strict
Gronwall candidate. The later-frame probe aborted because 3h/4 was
not exactly DP-representable; round every trial downward, preserving
its certified cap. At the one observed later-frame trial, both
physical and local tolerances failed.

The Gronwall proof does not require the exact candidate polynomial
P to lie in the true solution enclosure B. Only the segment between
P(s,t) and the true solution x(s,t) must lie in the Jacobian enclosure.
Use C=hull(B,range(P)) for the validated Jacobian of the actual
unrestricted vector field. Retain the certified B for existence,
the initial defect and the actual f(P) residual, and the same
upward-rounded coupled Gronwall formula and numerical tolerance.
Reject a nonfinite C. No claim that P or the resulting Taylor
enclosure is itself contained in B. This is valid for fields admitting
validated evaluation on C, not for extrapolating a bounded patch.
The old specialized materialized-patch path retains its strict
domain check; the symbolic diagnostic branch uses the new proof,
the patch branch remains the historical comparison. No change to
SERIES or the fallback policy.

Add a regression x'=-x, x0 in [1,9/8], h=1/4, true bound
[99/128,9/8]. The first-order candidate x(1-t) lies outside B.
The strict probe must reject, the expanded Jacobian probe must
certify, and the ordinary fixed-step solver must enclose analytic
values. This tests the missing mathematical case, not just
performance. No changes to the earlier coupled-error test.
No dependency changes; no local build or benchmark execution.

#### Materialized candidate construction, independent of the Gronwall proof

After the expanded Jacobian correction, ROBE25-3 completes T=1/8
in 68.890149 s (3593 steps), vs legacy 2.234184 s (1013 steps).
Maximum endpoint width is 4.9932481774e-7 vs 7.9517998575e-9,
remainder 2.4966240887e-7 vs 3.9758999238e-9, mass width
5.1930256006e-7 vs 8.5068667666e-9. Both contain the known mass.
This is a 30.83x time regression and roughly 63x width regression.
Do not retire the specialized class.

The corrected probe first accepts h=4.6874996769e-5, 64x the
previous strict symbolic step, twice the actual legacy initial step.
At the shared frame after 32 legacy steps, h=9.4574339530e-5,
symbolic recurrence+certificate takes 7.642 ms and gives 1.745e-10
error; the historical patch takes 1.570 ms and gives 3.489e-11.
Only the latter meets 1e-10 at that h. Physical and local bound
strategies have essentially identical caps and errors there.
The patch proof is not an independent certificate for the original
field, so those errors cannot be compared as interchangeable proofs.

Introduce GradedTaylorSeriesCandidate::{DIRECT,TAYLOR_PATCH}
as a public C++/Python configuration of the ordinary graded solver.
DIRECT remains default. The patch option materializes the actual
(possibly affine-transformed) field on the certified flow box with
the solver's factory, using it only in the centre recurrence.
Clobber the resulting candidate error as before; evaluate the true
residual and Jacobian against the original functional field, with
the expanded hull proof. No derivative of the proposal patch's
unknown remainder is used for certification. No extrapolation of
that patch is required to validate a polynomial outside its domain.
The configuration is orthogonal to QR/IDENTITY/none but currently
requires fixed-order autonomous GRONWALL; SERIES plus TAYLOR_PATCH
is explicitly rejected. Preserve the existing numerical tolerances,
fallback semantics, and defaults. Clone retains the configuration.

Extend the analytic expanded-domain regression to both candidate
constructions and public two-step affine continuation, and exercise
both in Python. Add affine-gronwall-patch to CVDP/ROBE25 and the full
comparison. Extend the ROBE25 probe with field=hybrid, using the
actual production materialization and original functional proof,
reporting materialization separately. It is not necessarily the
same representation as the legacy patch, which separately composed
the physical field with a Taylor identity and transformed the outputs.
No claim of a speedup or improved error before measurement.
The new patch is materialized per candidate attempt; caching or
compiling the transformed field is a separate optimization, only
if supported by the measurements.

Run:
```sh
benchmarks/benchmark_robe25 --integrator affine-gronwall-patch --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1
benchmarks/benchmark_CVDP --integrator affine-gronwall-patch --policy interval --horizon 1/8 --trajectory-samples 1 --progress 1
```
No dependency changes; no local build or benchmark execution by assistant.

#### Re-establish numerical equivalence as the migration criterion

ROBE25-3 at T=1/8: legacy 2.234184 s, 1013 steps, accumulated
remainder 3.9758999238e-9; generic DIRECT Gronwall 68.890149 s,
3593 steps, 2.4966240887e-7; patch proposal Gronwall 30.957177 s,
3509 steps, 2.5050458170e-7; ordinary SERIES 13.309206 s,
1012 steps, 7.2455838158e-9. All enclose mass. The SERIES path
recovers the step count and most precision, but is 5.96x slower.
CVDP patch proposal 2.517827 s, 13 steps, essentially the same
remainder as the 1.855 s DIRECT baseline, so neither candidate
construction dominates. Do not equate architectural generalization
with introducing new numerical choices or assume a legacy patch
derivative is a validated derivative of the original field.

Inventory: legacy first bounds the physical image of the full
widened affine initial box, inverse-transforms the certified bound,
materializes the physical field on the local flow box and transforms
its outputs, compiles one Procedure before retries, evaluates the
two graded recurrences using the materialized patch, selects QR
fixed-order Gronwall with SERIES fallback only when the certificate
is unavailable, tests error after reconstructing the physical
flow, evaluates time after reconstruction, then factors the fresh
physical endpoint before composing the old carried map. The
generic pipeline bounds the transformed function, compiles its
Procedure on each trial, uses a selected certificate (no fallback),
checks local and physical reach/endpoint tolerances, reconstructs the
independently evaluated local endpoint, and uses the same factor-
before-compose geometry, with a more general stationary-row proof.
These differences must be separated. Exact legacy arithmetic is
not an acceptance criterion if its derivative proof is not sound.

First extraction: common autonomous explicit-bound capability.
AffineBoundingCoordinates::{NATIVE,PHYSICAL} (default NATIVE) allows
the legacy physical bounding strategy through the public integrator
configuration, using the configured bounder and shared physical-box
and inverse-box helpers. A physical bound is independently certified
for the physical image of the entire widened local initial box.
No merely supplied old enclosure is used as a flow proof. The
native default is unchanged. PHYSICAL currently rejects timed and
multifunction requests, rather than silently ignoring the choice.

For fixed-order autonomous SERIES, extract the existing original-
Procedure affine recurrence (formerly diagnostic only) as the
explicit GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE
configuration (default TRANSFORMED_FUNCTION). The original field
is evaluated on the graded differentials of x=c+A*y and the new
coefficient is transformed by the validated inverse. The bounding
branch uses the independently validated physical flow box for the
zero-order value and A for its local gradients. For NATIVE use the
local bounder and an outward physical image of that bound; for
PHYSICAL use the direct physical bound. The common explicit path
reuses the bound across smaller trials and uses the common physical
composition. Unsupported orders/certificates fail explicitly.
Diagnostics are not computed in the original-Procedure production
recurrence. This uses the actual field, not differentiation of a
Taylor approximation's unknown remainder.

The local and physical error tests, endpoint reconstruction order,
and legacy fallback are deliberately NOT changed in this extraction.
The new options are C++/Python configuration, retained by clones;
the numerical kernel is a protected capability, not a downcast or
separate specialized integrator. Regression: all combinations of
orientation, bounding and evaluation on two carried rotation steps,
including independent endpoint and reach values. Also Python
constant-flow coverage and incompatible Gronwall rejection.

Run the paired SERIES experiments, with the same tolerance and h:
```sh
benchmarks/benchmark_robe25 --integrator affine-series-physical --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1
benchmarks/benchmark_robe25 --integrator affine-series-original --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1
benchmarks/benchmark_robe25 --integrator affine-series-original-physical --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1
```
The fixed-order recurrence itself was reused; no new numerical
certificate or tolerance. Do not retire the specialized class until
correctness and performance are established. No dependency changes;
no local build or benchmark execution by assistant.

#### Measured original-Procedure SERIES with physical bounding

ROBE25-3 at T=1/8: 5.949888736 s, 1012 steps,
max width 1.4491167585e-8, remainder 7.2455837872e-9,
mass width 1.4947075022e-8 (verified). The prior configured SERIES
took 13.309206034 s with the same step count, reported checkpoint
durations, and practically identical numerical quality. The combined
physical-bound/original-Procedure optimization yields 2.24x speedup;
the legacy remains 2.66x faster, with lower remainder. This is a
combined experiment, not yet an attribution of speedup to either
individual choice. Keep the two separate controls for attribution.
All benchmark invocations in this journal assume build-release as
working directory and use the benchmarks/ prefix. The user local
build reports missing override specifiers on the four Graded
overrides; add the specifiers without changing dispatch or behavior.
The CI macOS and Sanitizers builds of 19769eb failed; detailed
error logs were not accessible, so do not equate these warnings
with the CI failure. No local compilation by assistant.

#### MSVC build hygiene

The Windows build of 6f5a0f1 fails with C4459 promoted by /WX:
the namespace-scope Integration constant Ariadne::zero conflicts
with a local zero in algebra/evaluate.tpl.hpp during template
instantiation through GradedGronwallProbe's optional Taylor model.
Remove the namespace-scope constant and construct the identical
FloatDP(0, dp) at its sole use. No warning suppression, dependency
update, numerical change or test expectation change. The user
provided the compiler diagnostic; Windows CI must verify the fix.

#### Isolate endpoint reconstruction order

ROBE25-3 factorial SERIES controls at T=1/8 (all 1012 steps,
remainder approximately 7.24558e-9, verified mass):
transformed/local 13.309206034 s, transformed/physical 13.115794961 s,
original/local 6.222012819 s, original/physical 5.949888736 s.
The original Procedure gives 53-55% time reduction; physical
bounding gives 1.5-4.4% on these single samples. The latter is not
a strong timing conclusion without repeated measurements.

The remaining difference under study is endpoint construction.
The legacy evaluates the endpoint on the physical local flow
before composing with the carried map; the common path normally
uses the backend endpoint in local coordinates and reconstructs it
separately. Introduce explicit AffineEndpointEvaluation::
NATIVE_ENDPOINT (default) and PHYSICAL_FLOW_SECTION in C++/Python.
Only autonomous single-flow backends explicitly advertise the
capability: their endpoint is the terminal section of their sole
certified flow patch. Do not infer this property from a generic
result's slab count or provenance. For the new option, after
physical reconstruction and proven stationary-row restoration,
evaluate the final time on that physical local patch, check the
domain, then factor and compose as before. Both local numerical
and physical reach/endpoint tolerances remain unchanged. Reject
incompatible timed, correlated or independently certified endpoints.
No change to the default or to inclusion/Evolution semantics.

Extend the analytic rotation continuation regression across the
two endpoint orders, with clone, reach sections at both ends, and
timed rejection. Extend the Python configured constant-flow test.
Add benchmark affine-series-physical-endpoint: same ORIGINAL_PROCEDURE
and PHYSICAL bounding as affine-series-original-physical, changing
only endpoint evaluation. The explicit local path still builds
the backend's original endpoint; removing unused intermediate
work is a separate optimization, not claimed in this experiment.

Run from build-release:
```sh
benchmarks/benchmark_robe25 --integrator affine-series-physical-endpoint --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1
benchmarks/benchmark_CVDP --integrator affine-series-physical-endpoint --policy interval --horizon 1/8 --trajectory-samples 1 --progress 1
```
No dependency updates, no local compilation by assistant.

#### Physical endpoint experiment and inclusive carried-step profiling

ROBE25-3 physical endpoint section (147a7c0), T=1/8:
5.877537777 s, 1012 steps, endpoint remainder 7.2455930195e-9,
mass width 1.4947322935e-8, verified. The native endpoint control
(5.949888736 s, 7.2455837872e-9 remainder) is practically equivalent
on this example; no significant precision or timing advantage.
The residual time ratio versus legacy is 2.63x, remainder 1.82x.
Do not infer a cause from this small single-sample difference.

Before changing acceptance budgets or implementing speculative
caching, collect an opt-in inclusive profile of both actual
production paths. No numerical configuration or default changes.
The benchmark's existing --profile 1 enables a caller-owned,
thread-local affine collector for carried comparisons. Stages
include bounding, field preparation, local attempts, Procedure
preparation (original-Procedure path), SERIES recurrence, centre
proposal, Gronwall certificate, flow assembly, physical
reconstruction, composition and transition. Counters include
failed trials. The legacy local-attempt stage includes physical
reconstruction and acceptance; the explicit generic local-attempt
stage ends before physical reconstruction. The native adaptive
generic local-attempt includes its internal bounder and retries.
Compare the combined groups, not individual attempt counts across
different paths. Flow assembly and certificate/recurrence stages
are nested: do not sum inclusive seconds. Uninstrumented request
construction, copying, initial factorization, etc. remain part
of the combined benchmark time. No clock reads when disabled.

Run the paired profiles from build-release:
```sh
benchmarks/benchmark_robe25 --integrator affine-legacy --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
benchmarks/benchmark_robe25 --integrator affine-series-physical-endpoint --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
```
Profile results must precede further numerical changes. No local
build, benchmark or profiling execution by assistant.

#### Paired ROBE25-3 profiling results and migration priorities

User-reported paired profiles from 4bdff7d, ROBE25-3, T=1/8
(seconds rounded to milliseconds):

| Stage | Legacy | Generic SERIES, physical endpoint |
| --- | ---: | ---: |
| Combined | 2.264 | 5.938 |
| Bounding | 0.137 | 0.129 |
| Field preparation | 0.181 | 0.065 |
| Local numerical attempts | 1.775 | 5.468 |
| Composition | 0.069 | 0.072 |
| Transition | 0.101 | 0.098 |

Generic: 1012 accepted steps and 15 rejected attempts (1027 total).
The numerical attempts account for 92.08% of combined time.
Exclusive attribution within the numerical work: SERIES recurrence
excluding Taylor model construction 4.162 s (70.1% of combined),
Taylor model construction 1.233 s (20.8%), other numerical work
0.072 s (1.2%). Bounding and field preparation together 0.194 s;
physical reconstruction, composition and transition together 0.266 s
(4.49%). Procedure preparation is only 0.35% of combined time, about
20 ms; this is an upper bound on the savings from eliminating that
measured stage, not a measured caching speedup.

Legacy reports 48 SERIES fallback calls in 1029 attempts (4.66%).
The generic numerical-attempt group costs 3.693 s more, whereas
combined time differs by 3.674 s. The inclusive local-attempt scopes
are not identical (legacy includes physical reconstruction and
acceptance); do not add nested stages or equate their counts with
identical operations. These single paired profiles support focusing
on the numerical strategy rather than rewriting the common affine
continuation or prioritizing Procedure caching. They do not prove
that the generic and legacy certificate acceptance rates will match.

Next recover the useful legacy combination of materialized vector
field, centre recurrence with Gronwall certification and validated
SERIES fallback in the configured generic path. Retain the original
Procedure SERIES path as a candidate fallback. Separate proposal
construction from certification: a Taylor patch with a bounded
value remainder does not in general certify derivatives of the
original field. Residual and derivative/Jacobian bounds must refer
to the original transformed dynamics (or have an independently
justified enclosure), with the relevant domain and coordinate
changes accounted for. Inspect existing Gronwall mechanisms and
previous stiff regression before selecting an implementation.
Keep the common continuation and existing default numerical
configuration unchanged until explicitly justified by regression
and paired benchmark results. Compare runtime, fallback/acceptance
counts, endpoint remainder and verified mass; repeat for CVDP as
appropriate. No local build or benchmark by assistant.

Build-only follow-up 5285a14 adds the missing default label in
`affine_profile_stage_name` without changing numerical behavior.
Ubuntu, macOS, Coverage and Sanitizers passed; Windows was still
running at the time of this record.

#### Explicit Gronwall with validated SERIES fallback

Introduce opt-in GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK
in C++ and Python. Fixed-order autonomous only. The existing SERIES
default and strict GRONWALL behavior are unchanged. Share the
proposal/certificate helper: materialize a patch only for the
centre recurrence and certify its exact retained polynomial against
the original unrestricted transformed field, using the expanded
Jacobian hull. If the certificate is unavailable or exceeds the
local error budget, try SERIES at the same duration. Do not catch
configuration errors or bypass the subsequent physical checks.

For explicit affine ORIGINAL_PROCEDURE use the original physical
Procedure SERIES recurrence as fallback; TRANSFORMED_FUNCTION
uses ordinary SERIES. Keep both local and physical acceptance
budgets unchanged. Unlike the legacy, a candidate rejected by the
local tolerance can trigger SERIES, and a failure of the later
physical acceptance still causes the common retry rather than
another same-duration fallback. This is intentionally not claimed
to reproduce legacy acceptance or runtime. Candidate materialization
is per attempt; no caching. The proposal-preparation profile stage
separately measures materialization and Procedure compilation, and
SERIES recurrence calls identify fallback attempts in this mode.

Regression: strict rejection and same-duration fallback for a
scalar decay with a specified solution box and analytic enclosure
checks, plus carried rotation and Python constant-flow checks with
the configured original-Procedure hybrid. Add affine-gronwall-series
to ROBE25 and CVDP, matching the physical-bound, original-Procedure,
physical-endpoint SERIES control except for the new certificate
policy and patch proposal. Compare accepted steps, fallback calls,
time, endpoint remainder and verified mass. No change to legacy,
dependency updates, acceptance tolerances or common continuation.

Run from build-release:
```sh
benchmarks/benchmark_robe25 --integrator affine-gronwall-series --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
benchmarks/benchmark_CVDP --integrator affine-gronwall-series --policy interval --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
```
No local build or benchmark execution by assistant; the analytic
fallback regression and CI must verify the selected budget.

#### Measured hybrid regression and rejection attribution

User-provided 710f9e9, T=1/8, single profiled trajectory per problem:
ROBE25-3 13.111927779 s, 1007 accepted steps, 1021 numerical
attempts, 681 SERIES fallback calls (66.70%), endpoint remainder
5.8112453601e-8, max width 1.1622490721e-7, mass width
1.2132459593e-7 (verified). CVDP 3.755372707 s, 14 steps,
19 attempts, 4 fallback calls (21.05%), endpoint remainder
2.9850140250e-6, max width 5.2544537150e-1. The hybrid completes
both horizons but is not a successful migration on performance
or ROBE25 precision. ROBE25 is 2.21x slower than the profiled
SERIES control and 5.79x slower than legacy.

ROBE25 inclusive centre-proposal 5.441685791 s (1021 calls),
certificate 0.610825656 s, proposal preparation 0.312316429 s,
SERIES recurrence 6.154741839 s (681 calls), original Procedure
preparation 0.010749170 s, local attempts 12.592047126 s.
Flow assembly 3.071926942 s is nested in the two recurrences.
The centre proposal averages 5.33 ms and the certificate 0.60 ms
per attempt. Even eliminating the certificate cost alone would
not close the performance gap. Unlike legacy's 48/1029 fallback
calls, the hybrid also falls back on a valid certificate whose
local radius exceeds tolerance. The counts are not equivalent
certificate success rates.

Before altering any numerical tolerance, report disjoint counts
of unavailable Gronwall certificates, valid locally rejected
certificates and locally accepted certificates. For explicit
original-Procedure affine trials with a locally rejected certificate,
profile the raw physical reach reconstructed with the same affine
arithmetic as the common continuation. Count whether it meets
the configured physical error budget. This is diagnostic only:
no stationary-row restoration or endpoint check, and no implication
that the full physical acceptance would succeed. Separately count
actual common physical reach/endpoint rejection events. Events
have no duration, omitted zero-count events mean zero. The
rejected-candidate-physical-probe timing is included in local
attempts and combined time; do not compare this instrumented
runtime directly with the earlier hybrid without accounting for it.
No changes to certificate, recurrence, fallback or acceptance
policy. The fixed-duration scalar regression also checks the
rejection and SERIES counters.

Rerun the same affine-gronwall-series ROBE25 and CVDP commands
with --profile 1. Use the outcome counts to decide whether to
investigate the local acceptance policy or tighten the certificate;
also isolate the centre proposal representation/cost before
claiming a speedup. No local compilation or benchmark by assistant.

#### Fix physical-budget propagation in the rejection probe

User-reported 7104f0b with profiling: ROBE25 stops at its first
step with "Affine preconditioning is disabled". The common
dispatcher intentionally clones the local solver and clears its
affine configuration to prevent recursive conditioning. The
diagnostic incorrectly read the physical tolerance from that
clone. Pass the caller's existing physical_error through the
protected explicit-bound local kernel and into the probe instead.
Do not enable affine configuration on the local clone or
substitute the local tolerance. Both production tolerances and
the diagnostic-only physical reconstruction remain unchanged.
Add a regression on the analytic scalar decay with an explicit
identity frame, disabled affine configuration, and distinct
physical probe budgets; the same local fallback must result
while the probe outcome changes. No local build or benchmark
execution by assistant; repeat the previous benchmark after CI.

#### Rejection attribution and legacy-order proposal materialization

User-reported 5952b0b ROBE25-3, T=1/8: 13.021795659 s,
1007 accepted steps, 1021 Gronwall attempts, all certified;
340 local accepts and 681 local rejections. All 681 rejected
candidates also fail the raw physical reach budget; no actual
common physical reach or endpoint rejection was reported.
The probe took 0.044891340 s. Endpoint remainder, mass width
and accepted step count equal the previous hybrid result.
Do not remove the local acceptance constraint on this evidence:
raw physical failure does not rule out stationary-row restoration,
but no physical acceptance opportunity was demonstrated.
The current discrepancy is in candidate/certificate quality
and the cost of the centre recurrence, not merely a local gate.

First isolate proposal construction order. Add opt-in
GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH for the
explicit original-Procedure affine hybrid. Reproduce the legacy
sequence: construct Taylor identity on the local flow box,
compose the original physical field with c+A*y, transform the
patch outputs using the validated inverse of A, then compile
the resulting local patch for the centre recurrence. Preserve
even zero terms in this construction to match the historical
arithmetic. The certificate is still evaluated on the genuine
unrestricted transformed dynamics, not on this proposal patch.
This is a proposal-only change; the original-Procedure fallback,
bounds, step selection and tolerances remain unchanged. Reject
incompatible ordinary and affine configurations. No change to
existing proposal modes, defaults or legacy. C++ and Python
exercise the new mode on analytic carried rotation/constant flow.

Benchmark affine-gronwall-series-physical differs from the
existing affine-gronwall-series solely by proposal construction.
Compare centre-proposal and proposal-preparation times, certificate
time, rejection counts, final remainder, steps and mass. Results
on separate trajectories do not prove equality on shared frames.
If this does not explain the gap, investigate true residual
enclosure and Jacobian/error propagation separately rather than
using derivatives of an unknown patch remainder.

```sh
benchmarks/benchmark_robe25 --integrator affine-gronwall-series-physical --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
```
No local build or benchmark execution by assistant.

#### Materialization result and same-polynomial certificate attribution

User-provided e0c375d ROBE25-3 T=1/8: 12.966586952 s, 1007
steps, 1021 attempts, 681 local/physical-raw rejections and 340
local accepts; remainder 5.8101322834e-8, mass width
1.2130895743e-7 verified. The previous materialization gave
13.021795659 s and 5.8112453601e-8. Preparation falls from
0.307805765 to 0.222023518 s, while centre recurrence
(5.398894141 s), certificate (0.605945256 s) and fallback
(6.110186019 s) do not materially improve. Same rejection counts
are not proof of identical polynomials, but materialization order
is not sufficient to recover the observed legacy performance.

Add a bounded diagnostic affine-certificate-probe for ROBE25.
Use the same production legacy-order proposal helper and one
retained polynomial for two independent evaluations: the actual
transformed field with expanded Jacobian hull, and the historical
patch representation with its strict domain check. Report initial
defect, residual, h times absolute row norm and signed upper
diagonal, final radius in each coordinate, and reconstructed
raw physical reach/endpoint errors. Historical results are NOT
a proof of the original dynamics and cannot be accepted by this
diagnostic. Compare also the existing validated componentwise
Metzler comparison (vector_posterior_correction.hpp) applied
to the genuine Jacobian and componentwise residual/initial
defect. The hull already contains the actual solution and P,
so the differential inequality holds throughout the slab. Use
a trial radius twice the scalar maximum, keep the smaller
validated uniform tube radius coordinatewise, and keep the
scalar certificate if the comparison is inconclusive. The
comparison is diagnostic only; no change to production proof,
tolerance, fallback, materialization, or accepted trajectory.

Probe the legacy reference frames at 0, 32, 128 and 256
accepted steps and the same descending duration grid in each
frame. This separates candidate construction from residual
enclosure and error amplification and samples beyond the early
transient. No diagnostic candidate advances a reference frame.
Test on the existing analytic scalar decay whose polynomial
leaves the solution box; strict patch check must still reject,
and rigorous comparison must enclose the analytic solution.
No local compilation or benchmark execution by assistant.

```sh
benchmarks/benchmark_robe25 --integrator affine-certificate-probe --policy interval --instance 3
```

#### Same-polynomial probe result and sampled residual evaluation

User-provided 5367531 ROBE25-3 certificate probe: 48 trials on
legacy frames 0, 32, 128, 256. At tolerance 1e-10, the counts
meeting local, raw physical reach and endpoint budgets are
respectively (scalar, Metzler, historical diagnostic):
(6,7,0), (10,10,12), (12,12,12), (12,12,12).
All initial historical checks reject the polynomial outside
the solution box; all rigorous certificates exist. Metzler
recovers just one additional sampled trial, on the initial
frame at h=7.0312495154e-5. At frame 32, h=9.4574339530e-5,
component 1 residual is 1.3218822593e-6 (genuine field) versus
2.5297936256e-7 (historical patch), while h-row-norm is
0.37759335815 versus 0.37739845534. Identical initial defect.
At the maximum tested h of frames 128 and 256, scalar radius
is about 6.1e-12, Metzler about 4.0e-12 and historical about
1.2e-12. Median scalar/historical ratios over the 12 trials
at frames 32,128,256 are 10.12,10.04,9.87. Prioritize residual
evaluation rather than adopting the matrix comparison now.
Historical patch residuals are diagnostic, not independent
proofs; a larger validated bound does not imply larger true
residual. Frame selection also matters: later legacy frames
pass all tested durations and do not explain the 681 rejections
on the generic trajectory.

Add a bounded opt-in affine-residual-probe selector running
the existing physical-proposal hybrid unchanged. Sample the
first and every 64th subsequent local Gronwall rejection
(maximum 16 samples). On the exact retained polynomial and
actual frame/bound/duration compare four residual evaluations:
transformed field and direct physical field evaluation followed
by validated inverse A, each using existing sweeper or a
degree-15 sweeper for residual calculus only. Changing the
model properties does not sweep the retained coefficients
(verified function dependency implementation). Initial defect,
Jacobian evaluation, scalar propagation and returned polynomial
are unchanged. No surrogate patch is differentiated. Record
local and raw physical reach errors and tolerance outcomes,
not full acceptance; do not advance a diagnostic candidate.
Diagnostic time is separately measured, and the collector is
suspended during alternative certificate evaluation so production
certificate counts remain comparable. The degree-15 policy is
an experiment, not a claim that the residual polynomial is
represented exactly. Test the diagnostic on the existing
explicit-kernel scalar decay with disabled affine configuration.
No local build or benchmark execution by assistant.

```sh
benchmarks/benchmark_robe25 --integrator affine-residual-probe --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
```

#### Recovered residual precision with independent evaluation sweeper

User-reported fac7d76 ROBE25-3 T=1/8: 12.924023837 s,
1007 steps, 1021 attempts, 681 local/physical-raw rejections,
340 local accepts; endpoint remainder 5.8101322834e-8 and
verified mass width 1.2130895743e-7 unchanged from e0c375d.
Eleven actual rejected candidates sampled (rejections 1,65,...,641).
The diagnostic stage costs 0.0176015 s. On the ten samples
after the initial rejection, independent degree-15 residual
evaluation recovers both local and raw physical reach budgets
in every case, for either direct physical or transformed
field evaluation. Local radii improve by factors about 63–188,
from 1.05e-10–2.24e-10 to 9.47e-13–1.67e-12. First trial
h=3.7499997416e-4 remains at radius 2.7585527445e-5.
Physical evaluation alone (ordinary sweeper) recovers none.
This isolates the choice of residual sweeper, not necessarily
degree alone: the ordinary sweeper is threshold-based, while
the separate GradedSweeper uses a degree cutoff. Physical
degree-15 evaluation is faster on these samples, but leave
that additional optimization separate. The sample does not
establish an eventual fallback rate or final endpoint accuracy
on a changed trajectory, or distinguish threshold from degree.

Add a configurable gronwall_residual_evaluation_degree to
GradedTaylorSeriesIntegrator (C++ and Python). Zero preserves
the existing sweeper; positive values use a GradedSweeper for
the validated residual only, on an independent copy of the
already retained point polynomial. Both ordinary and explicit
affine Gronwall paths use the same setting. The existing
single-certificate probe honors it; the same-polynomial pair
remains the explicit baseline comparison. Do not sweep or
replace the retained output polynomial; keep its original
sweeper and the original validated Jacobian, initial defect,
scalar propagation, SERIES fallback, acceptance budgets and
common continuation. No default change. Exercise clone/reset,
analytic scalar and carried rotation/constant-flow enclosures
in C++ and Python. These tests cover the configuration and
proof path, not a guaranteed quantitative speedup.

Add affine-gronwall-series-degree15, a copy of the
affine-gronwall-series-physical configuration differing only
by the new degree setting, to both carried benchmarks.
Measure full accepted trajectories and fallback counts,
endpoint remainder, mass and inclusive numerical time.
Only then consider physical residual evaluation, recurrence
optimization and whether to change defaults. No local
compilation or benchmark execution by assistant.

```sh
benchmarks/benchmark_robe25 --integrator affine-gronwall-series-degree15 --policy interval --instance 3 --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
benchmarks/benchmark_CVDP --integrator affine-gronwall-series-degree15 --policy interval --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
```

#### Migration priorities and stopping criterion

User decision (2026-12-06): legacy performance is a reference,
not a mandatory target. Prioritize mathematical rigour, generic
configurable integration, shared affine continuation and
maintainability over exact performance parity with the legacy
implementation. Recover substantial structural or algorithmic
inefficiencies where the evidence supports an intervention,
but do not pursue increasingly specialized micro-optimizations
merely to match the legacy timing. Accept a justified performance
loss in exchange for generality.

First assess the full degree-15 residual evaluation benchmarks
on ROBE25-3 and CVDP, including verified enclosures, endpoint
remainders, fallback counts and numerical costs. Investigate the
centre recurrence further only if profiling identifies a
substantial avoidable cost that can be addressed without
undermining the generic architecture or mathematical validation.
Do not weaken the certificate or tolerance to reach a timing
target. At consolidation, review the experimental variants and
retain those with demonstrated numerical, architectural or
diagnostic value; remove redundant alternatives only after
regression coverage and reference comparisons are secured.
Stop performance work when remaining losses are justified by
generality or validation and no significant structural
inefficiency remains demonstrated. No numerical defaults or
code changed by this journal entry.

#### Problem-dependent numerical optimality and migration outcome

User-reported 0627418, T=1/8, single profiled trajectory per
configuration. Both problems use DP, carried QR, fixed 5/5
spatial/temporal orders, history-based step proposals with growth
interval 4 and interval policy. The two problems have different
tolerances, maximum step caps, dimensions and dynamics; absolute
times across problems are not direct complexity comparisons.

| Reference configuration | ROBE25-3 | CVDP |
| --- | --- | --- |
| Benchmark selector | affine-gronwall-series-degree15 | affine-gronwall |
| Correction | GRONWALL_WITH_SERIES_FALLBACK | GRONWALL |
| Candidate construction | PHYSICAL_AFFINE_PATCH | DIRECT |
| Residual evaluation degree | 15 (GradedSweeper) | 0 (ordinary ThresholdSweeper) |
| Affine SERIES evaluation | ORIGINAL_PROCEDURE | TRANSFORMED_FUNCTION (unused by strict Gronwall) |
| Bounding coordinates | PHYSICAL | NATIVE |
| Endpoint evaluation | PHYSICAL_FLOW_SECTION | NATIVE_ENDPOINT |
| Local and physical tolerance | 1e-10 | 1e-7 |
| Maximum step cap | about 0.004 | about 0.02 |

Measured short-horizon results (seconds):

| Problem and configuration | Combined | Accepted steps | Numerical Gronwall calls | SERIES calls | Endpoint remainder |
| --- | ---: | ---: | ---: | ---: | ---: |
| ROBE25-3 legacy, profiled historical | 2.264 | 1013* | - | 48/1029 attempts | 3.9758999238e-9* |
| ROBE25-3 generic SERIES, profiled historical | 5.938 | 1012 | - | 1027 attempts | about 7.246e-9* |
| ROBE25-3 physical-proposal hybrid, e0c375d | 12.966586952 | 1007 | 1021 | 681 | 5.8101322834e-8 |
| ROBE25-3 degree-15 hybrid, 0627418 | 2.660087964 | 1006 | 1019 | 14 | 4.0705915499e-9 |
| CVDP legacy, historical | 7.301079 | 12 | - | - | - |
| CVDP DIRECT, historical | about 1.855 | 13 | - | 0 | - |
| CVDP TAYLOR_PATCH, historical | 2.517827 | 13 | - | 0 | - |
| CVDP TAYLOR_PATCH hybrid, 710f9e9 | 3.755372707 | 14 | 19 | 4 | 2.9850140250e-6 |
| CVDP degree-15 hybrid, 0627418 | 5.488131043 | 13 | 18 | 3 | 2.7419074077e-6 |
| CVDP DIRECT, 0627418 | 1.871971877 | 13 | 14 | 0 | 2.5478510121e-6 |

* The historical legacy quality/step figures and generic SERIES
quality figure come from earlier runs (see preceding entries);
do not assume they were measured in the exact profiled timing run.
Timing scopes of local attempts are not identical between backends.
No mass verification applies to CVDP.

ROBE25-3: stiff quadratic kinetics in three state variables,
with beta=1000 and gamma=10000000 in the benchmark field.
The earlier strict DIRECT and TAYLOR_PATCH Gronwall runs took
68.890149 s (3593 steps) and 30.957177 s (3509 steps).
The ordinary-sweeper physical-proposal hybrid reduced step
count but incurred 681/1021 (66.70%) SERIES fallbacks.
Same-polynomial probes established that neither materialization
order nor the scalar-vs-Metzler comparison alone resolved this
failure. Changing residual evaluation to GradedSweeper degree
15 recovered 10/11 sampled rejected candidates while preserving
the proposal polynomial and genuine-field Jacobian. The full
trajectory confirms the effect: only 14/1019 (1.37%) local
rejections, all also failing the raw physical reach budget;
1005 local accepts, no uncertified or actual common physical
rejections reported. Accepted mass width 8.7129072845e-9
(verified), maximum endpoint width 8.1411831027e-9.
Centre proposal 1.397876941 s, certificate 0.500513403 s,
SERIES recurrence 0.080277043 s, local attempts 2.212211817 s.
Relative to the matched e0c375d hybrid, 4.87x faster and
14.27x smaller accumulated endpoint remainder. Relative
to historical SERIES timing, 2.23x faster; relative to
the profiled legacy timing, about 17.5% slower but with
comparable remainder. The evidence supports paying for
richer residual arithmetic to avoid expensive fallbacks,
not increasing the order of the retained flow polynomial.
It establishes the sweeper policy effect, not a proof that
degree 15 is minimal or that threshold alone is responsible.

CVDP: four-dimensional coupled Van der Pol field, cubic
terms -2*x_i^2*y_i and linear coupling. The ordinary DIRECT
certificate already works well with tolerance 1e-7:
13 of 14 candidates pass the local budget, one rejected
attempt, no SERIES calls. Centre proposal 0.953683501 s,
certificate 0.633626334 s; local-attempt scope includes
native adaptive work. Endpoint maximum width 5.2544450092e-1.
The degree-15 hybrid also takes 13 accepted steps but calls
Gronwall 18 times (15 local accepts, 3 local rejections,
2 actual physical reach rejections). Centre proposal
2.131944251 s, certificate 2.957378168 s, SERIES recurrence
0.102711541 s. Endpoint maximum width 5.2544488456e-1.
The richer configuration is 2.93x slower than DIRECT and
has a 7.6% larger accumulated endpoint remainder; DIRECT
is 3.90x faster than the historical legacy reference and
confirms the historical DIRECT timing to within about 1%.
The difference in cost of the certificate is substantial,
but the DIRECT-vs-degree15 comparison also changes candidate
materialization, bounding, endpoint and fallback policy.
It is not a controlled estimate of the isolated sweeper cost.
A richer polynomial residual may cost more in the higher
dimension and for cubic nonlinearities: a degree-15 total
degree basis in four state plus one time variable has 15504
possible monomials, versus 3876 in three state plus one time
variable. This is only a combinatorial illustration, not
a measured term count or a causal attribution; the actual
calculus uses sparse models and sweeping. There is no
demonstrated need for extra residual precision on CVDP.

Interpretation: optimality here means the best demonstrated
cost/accuracy trade-off among the tested configurations on
these problems and horizons, not a global optimum. No single
numerical policy dominates both. The more elaborate ROBE25
configuration is useful when ordinary certification causes
costly fallback; CVDP benefits from the simpler DIRECT path
when ordinary certification already satisfies its tolerance.
Both certify against genuine dynamics, preserve their error
budgets and use the same generic affine continuation.
This is a reason to retain independent numerical configuration
knobs, not to dispatch on benchmark names, introduce a stiffness
classifier, tune each degree, or set a universal degree-15 default.

Performance stopping decision: retain these two measured
reference configurations and accept ROBE25's residual overhead
under the generality-first criterion. No further tuning on
these short horizons is justified by current evidence.
Proceed to CI/regression and architecture/API consolidation;
preserve reproducible comparison references before deleting
diagnostic alternatives or retiring the legacy solver.
Longer horizons and other systems remain outside this
performance claim. No new defaults, tolerance changes or
numerical algorithms are introduced by this entry.

Build fix: rename both local variables called degree in
integrator.cpp to residual_degree, avoiding Ariadne::degree
shadowing. The user-reported Clang -Werror,-Wshadow failure
at line 1650 is thus addressed at both call sites. At
inspection all five CI workflows for 0627418 failed; the
preceding fac7d76 workflows passed. No local build or
benchmark execution by assistant; CI must verify the fix.

#### Third migration reference: ARCH LALO20

Before retiring the legacy solver, include Laub-Loomis LALO20
from ariadne-cps/arch suite/nln/LALO20.hpp at
3efe6bbf976cfa7e9e6c466cb511223781a64ec9. Seven autonomous
state variables, quadratic dynamics, exact decimal coefficients
represented by rational expressions, independent initial boxes
centred at (1.2, 1.05, 1.5, 2.4, 1, 0.1, 0.45).
Use outward-rounded DP endpoints and all ARCH half-widths:
W001 = 0.01, W005 = 0.05, W01 = 0.1. ARCH tolerance 1e-7,
horizon 20 and maximum step cap 1/5 rounded downward.
Keep the fixed 5/5 orders, QR, carried interval continuation
and history proposal strategy of the existing comparison.
The new benchmark_LALO20 reuses the common harness; no
numerical integrator changes. The default reference comparison
runs legacy, strict DIRECT Gronwall, original-Procedure SERIES
with physical bound/endpoint, and physical-proposal hybrid with
degree-15 residual. Individual selectors and the full comparison
remain available. Start with a short horizon and W001; degree-15
evaluation can be costly in eight state/time arguments. Progress
and max-steps allow bounded exploratory runs.

Also observe the upper bound of physical x4 over every carried
reach patch and the initial set, outside the combined-step
timer. Report strict safety x4 < 4.5 for W001/W005 or x4 < 5
for W01, together with the final x4 width (ARCH quality metric).
A full requested horizon and strict bound are required for
"yes"; "not-proved" is inconclusive, not a concrete counterexample.
For T<20 this verifies only the tested prefix, not the ARCH
property over [0,20]. Existing mass diagnostics remain unchanged;
the LALO20 reach-safety report is separate. This is a carried
integrator benchmark, not a full reproduction of the ARCH
evolver's splitting, enclosure radius, or spatial error policy;
do not compare its timing directly with competition timings.

Start from build-release:
```sh
benchmarks/benchmark_LALO20 --integrator affine-reference-comparison --policy interval --instance 1 --horizon 1/8 --trajectory-samples 1 --progress 1 --profile 1
```
Then extend horizons and widths as justified; the full ARCH
horizon is the default, with instance 1 default and instance
0 or all selecting all three widths. Do not select or tune a
universal policy on this one benchmark. Preserve the legacy
comparison until coverage and representative results are available.
No local compilation or benchmark execution by assistant.

#### LALO20-W001 short-horizon results: a third preferred configuration

User-reported 410679e, DP, fixed 5/5 orders, QR, interval
policy, tolerance 1e-7, maximum cap approximately 0.2,
history growth interval 4, one measured trajectory, T=1/8.
All four methods reach the horizon with six steps and six
patches; reported min/mean/max durations coincide
(0.0023547880691, 0.020833333333, 0.024529042386).
All verify x4 < 4.5 on the tested reach prefix.

| Configuration | Combined seconds | Endpoint remainder | Final x4 width | Reach x4 upper |
| --- | ---: | ---: | ---: | ---: |
| legacy | 4.880998250 | 2.6701089143e-7 | 2.2771251583e-2 | 2.4107671487 |
| DIRECT Gronwall | 7.088605792 | 2.5727007735e-7 | 2.2771231658e-2 | 2.4107671487 |
| original-Procedure SERIES, physical bound/endpoint | 2.392872083 | 4.2430675249e-7 | 2.2771566318e-2 | 2.4107671611 |
| physical-proposal hybrid, residual degree 15 | 6.967747958 | 2.6299652968e-7 | 2.2771243555e-2 | 2.4107671487 |

SERIES is 2.04x faster than legacy, 2.96x faster than
DIRECT and 2.91x faster than the degree-15 hybrid. Its
endpoint remainder is 1.59x the legacy remainder, but
final x4 width is larger by just 3.14735e-7 (0.00138%).
Do not conflate accumulated model error with set width
or infer that this difference stays negligible over long
horizons. Gronwall DIRECT has ten certificate calls,
six local accepts and four local rejects. The hybrid
also has ten calls, six local accepts, four local rejects
and four SERIES fallbacks; all four rejected candidates
fail the raw physical reach budget. Equal counts are not
a paired same-polynomial certificate comparison.

Inclusive centre proposal/certificate seconds are
4.491584751/0.322238833 (legacy), 5.475821042/1.506165667
(DIRECT), 4.479458293/2.335985709 (hybrid). The hybrid
also spends 0.077820832 s on four SERIES calls; pure
SERIES spends 2.330156625 s on ten calls. Nested flow
assembly must not be added again. DIRECT local-attempt
count is six because its native adaptive scope includes
retries; all four methods have ten numerical calls to
their principal recurrence. Gronwall proposal alone
costs more than the complete SERIES trajectory here.
This establishes a configuration-level result, not an
isolated comparison of recurrence algorithms on the
same representation. No extra optimization of the
Gronwall variants is justified on this evidence.

The three benchmarks now have three different measured
preferred configurations: ROBE25-3 degree-15 hybrid
(2.660 s versus 2.264 s legacy), CVDP DIRECT Gronwall
(1.872 s versus 7.301 s legacy), LALO20-W001 physical
original-Procedure SERIES (2.393 s versus 4.881 s legacy).
These are short-horizon empirical choices, not a universal
dispatch rule or a proof of global optimality. Generality
allows each strategy in the shared architecture. Preserve
all three reference configurations and keep existing defaults.
No production or benchmark code change in this entry.

Before retiring the legacy, extend the LALO20 comparison
to a representative longer horizon (start T=1), comparing
only legacy and the promising SERIES configuration and
including W005 and W01. Record status, reached time,
remainder, final x4 width and reach safety. If appropriate
extend to T=20, the original ARCH horizon. A failed
verification is inconclusive, and carried integration alone
does not reproduce the ARCH evolver's splitting policies.
Do not start a fine-grained numerical tuning search.
At inspection b338f59 passed Ubuntu, macOS, Coverage and
Sanitizers; Windows still running. All five workflows for
410679e were running. No local build or benchmark execution
by assistant.

#### LALO20 extended comparison at T=1 and migration gate

User-reported 69c67b2, same fixed orders 5/5, DP, carried
QR, tolerance 1e-7, interval policy, step cap 1/5 rounded
downward, history growth interval 4, one measured trajectory
per configuration. Profiling disabled. All six trajectories
reach T=1 with status ok and one patch per accepted step.

| Instance | Method | Combined seconds | Steps | Endpoint remainder | Final x4 width | Reach x4 upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W001 | legacy | 44.240265085 | 31 | 6.9840814517e-6 | 3.8825232591e-2 | 2.4107671487 |
| W001 | generic SERIES | 42.012490379 | 65 | 1.5019176787e-5 | 3.8841215295e-2 | 2.4107671611 |
| W005 | legacy | 126.528341916 | 53 | 2.3054657679e-5 | 1.9719560247e-1 | 2.4538249213 |
| W005 | generic SERIES | 101.302845953 | 109 | 3.5327069322e-5 | 1.9721947554e-1 | 2.4538249540 |
| W01 | legacy | 331.689633171 | 78 | 5.1321226966e-5 | 4.0283483848e-1 | 2.5076240944 |
| W01 | generic SERIES | 250.060819385 | 140 | 7.7225504201e-5 | 4.0288560985e-1 | 2.5057179009 |

Generic SERIES is affine-series-physical-endpoint: original
Procedure recurrence, physical bounding and physical flow
section endpoint. Relative speedups are about 1.05x, 1.25x
and 1.33x. Across the three independent measured cases the
total combined time falls from 502.458 s to 393.376 s
(1.28x speedup), despite 314 rather than 162 accepted steps.
The generic mean accepted duration is shorter, unlike the
T=1/8 W001 comparison. Lower average cost per accepted step
(including retries) compensates for that difference. These
unprofiled trajectories do not identify the precise cause
of the shorter steps or quantify isolated kernel costs.
The generic endpoint remainders are 2.15x, 1.53x and 1.50x
the corresponding legacy values, but final x4 widths grow
by only 0.0412%, 0.0121% and 0.0126%. All six runs prove
the strict reach safety bound (4.5, 4.5, 5 respectively)
throughout [0,1]. This does not establish safety over [0,20]
or equivalence of complete ARCH evolvers.

Reproduce from build-release:
```sh
benchmarks/benchmark_LALO20 --integrator affine-legacy --policy interval --instance all --horizon 1 --trajectory-samples 1 --progress 1
benchmarks/benchmark_LALO20 --integrator affine-series-physical-endpoint --policy interval --instance all --horizon 1 --trajectory-samples 1 --progress 1
```

All five CI workflows (Ubuntu, macOS, Windows, Coverage,
Sanitizers) passed on b338f59, 410679e and 69c67b2 at
inspection. The performance evidence supports ending
comparative tuning: the generic architecture accommodates
three different useful numerical configurations, and the
LALO20 SERIES benefit persists across all three widths at
the extended horizon. A further T=20 run is not required
to begin consolidation; retain the explicit limitation of
the measured horizons and do not claim full ARCH validation.
Before removing the specialized public solver, inventory its
C++/Python APIs, supported requests and result semantics,
callers, defaults, regressions and migration path; secure
the historical reference commit and reproducible commands.
Preserve the three measured generic configurations and
their tests. Do not equate passing CI and benchmark results
with full API/semantic parity. No numerical or benchmark
code change in this entry; no assistant build or benchmark.

#### Representation-neutral preconditioning vocabulary

Rename the common public enum, state and factoring operation to
AffinePreconditioning, PreconditionedState and precondition_state.
Apply the same names to C++ callers, Python enum, tests and active
API documentation; no compatibility aliases during this branch
refactoring. AffineContinuation and the bounding/endpoint policies
already use neutral names. The state stores validated patch interfaces;
the current factorization implementation still requires native DP
Taylor patches and obtains orientation from their linear coefficients.
The rename does not claim support for other polynomial bases yet.
Future representation abstraction belongs at the patch/factorization
boundary, not in each numerical integrator. Keep the specialized
legacy class and its result type until the separate migration is
complete. No algorithm, tolerance or default changes.

#### Legacy retirement: first functional migration regressions

With representation-neutral naming in 2283d9e, first add common
API counterparts to the legacy geometry, malformed-frame, stationary
zero-order and adaptive-order/rejection tests. Keep all existing
legacy tests for comparison until CI confirms the new coverage.
Exercise IDENTITY and QR reconstruction and orthogonality,
rectangular identity fallback, rank deficiency and the large
finite coefficient whose squared norm may overflow. Exercise
malformed state frames and field arity via preconditioned_flow_step
(the common contract throws invalid_argument) including a map outside
its local box. Exercise stationary exact constant flow at spatial
and temporal order zero through configured step(), checking
duration, enclosure and exact stationary reach/endpoint models.
Keep all three original adaptive order ranges, the original
linear scalar field, the rejected initial cap, tolerance and
analytic endpoint check, through the common native SERIES path.
The legacy logging/diagnostics-specific tests remain unchanged.
These are additional semantic regressions, not altered legacy
expectations or a proof of parity before execution.
The remaining legacy tests and implicit physical flow_step
callers still require review; no production code is removed.
At inspection 2283d9e had passed Ubuntu and macOS; Windows,
Coverage and Sanitizers were still running. No local build or
test execution by assistant; failures must be classified before
changing either implementation or assertions.

#### Prescribed parameter-only equations on the common chart

A remaining legacy capability is f(x,p) with independent
trajectory-constant parameters and a prescribed absolute-time
interval. Normalize such single-valued fields at the common
request boundary by projection from [x,t,p] to [x,p] when
the fixed parameter domain is nonempty and arities match.
Keep the existing absolute-time numerical chart metadata
(has_explicit_time describes the chart, not dependence on time),
physical bound and original parameter domain. Apply the same
normalization to continuation requests and the public prescribed
affine free function. Already timed fields remain unchanged;
malformed arities still fail the existing checks. No change
to adaptive autonomous or external correlated conditioning,
multifunction contracts, numerical kernels, tolerances or defaults.

Add common C++ prescribed time-only, parameter-only and timed
parameter tests with both geometries and singleton/non-singleton
states, ordinary and affine paths, two prescribed steps,
absolute-time reach sections, analytic endpoint and reach
enclosures. Preserve the legacy correlated time-only sin(t)
and parameter-only cases over two adaptive steps, plus a Python
parameter-only prescribed continuation regression. Keep existing
legacy tests until new regressions pass. The complex correlated
clock-and-two-parameter case was already covered by the common
GradedTaylorSeries and TaylorPicard regressions.

CI for d03e659: macOS passed, other workflows in progress
at inspection. No local build or execution by assistant.

#### Prescribed migration regression: distinguish bounder cap from field normalization

User-reported 8d36278: test_preconditioned_integrator, 29
passed, one error in common_prescribed_time_and_parameter_fields,
after check 29.363 (normalized arity); FlowTimeStepException
"Could not certify local bound for the prescribed preconditioned step".
All five CI workflows failed at inspection. The positive regression
used the default EulerBounder with prescribed h=1/8 for f(x,t,p)=t*p,
p in [-2,3], t in [2,2.125] (then [2.125,2.25]).
EulerBounder::_compute takes the norm of the full Jacobian,
not merely its state block; the pinned algebra a786b51 matrix
norm is maximum absolute row sum. For the scalar field this
is bounded above by 5.125 and 5.25 on those intervals, with
zero state derivative. The first Lipschitz cap is about
0.09756, less than the prescribed 0.125, at default tolerance
0.5. The common prescribed helper correctly rejects a shorter
bound rather than silently truncating the duration. This explains
the reported failure; it is not evidence that the field projection
or validated recurrence is incorrect.

Configure LipschitzTolerance(1) only in the positive prescribed
regression, sufficient for the two full-Jacobian caps, without
changing the equations, domains, durations, numerical error
tolerance, analytic residual/enclosure assertions or production
default. Add a separate regression that verifies the default
bounder returns a positive shorter duration and the common
prescribed affine request rejects it. Log the positive test
case configuration to identify future failures. Do not remove
the legacy coverage. A state-Jacobian-only Lipschitz policy
could be considered separately, but changing bounder policy
globally would affect adaptive step selection and is outside this
migration fix. No local execution by assistant; CI must verify
both the positive test and the rejection contract.

#### Physical flow contract migration; limit representation scope

All five CI workflows passed on 151a177, including the prescribed
parameter-only and bounder-cap regressions. Function main remains
70c4038 and Evolution main remains 71e75d6. User directs that
Function and Integration requirements be finalized before migrating
Evolution or propagating Function along every dependency path.
Do not introduce a new virtual affine-geometry capability for
hypothetical polynomial bases in this campaign. Keep representation-
neutral preconditioning vocabulary but retain concrete Taylor DP
operations where currently required. A Function change must address
an actual Integration requirement, not speculative representation
generality. No Function or dependency changes in this entry.

Add three common counterparts to the legacy physical flow and timed
adapter tests. Preserve equations, initial boxes including singleton
states, durations, physical bounds, fixed orders, analytic enclosure
checks, and the original whole-tube timed residual threshold 2^-24
and flow error check. Configure the positive timed Euler bounder as
in the already passing prescribed test (LipschitzTolerance(1)).
Read the result's time index and offset instead of assuming legacy
[state,time,parameter] ordering; the carried chart appends time
after the original state/parameter domain. Use the common prescribed
request contract, including explicit rejection of a reduced duration,
malformed fields/bounds/conditioning and impossible local tolerance.
Do not reproduce the legacy diagonal unit-box rescaling or overloads
solely for source compatibility. Keep all original tests until the
new regressions pass. No production changes or local execution.
The remaining procedure diagnostic tests and benchmark legacy paths
still need separate migration/retirement decisions; historical
benchmark reproduction remains available at 151a177.

#### Migrate procedure diagnostic coverage to production certificates

The legacy polynomial procedure tests check temporary text output from
the centre-defect and affine iteration diagnostics. The syntactic
polynomial-degree analyser describes the materialized proposal, not
necessarily the original field. Its flags and truncated recurrence
defect are not the independent proof of a retained candidate. Preserve
the mathematical scenarios rather than migrating legacy log strings
or making those experiments new public APIs.

Add a production common-API test using the original QR, fixed 2/2
orders, 1e-6 tolerance, 1/256 cap, and all four original field/domain
cases (quadratic logistic decay, reciprocal, sine on a positive
interval and sine around its equilibrium). Test DIRECT and
TAYLOR_PATCH candidate construction with strict GRONWALL; the
independent certificate receives the genuine transformed field.
Profile events verify that a Gronwall candidate was accepted and
no SERIES recurrence ran. Compare profiled and unprofiled durations
and exact reach/endpoint boxes to verify that observation does not
change acceptance. Check analytic solutions at both endpoints and
the middle of the accepted slab, including reciprocal and nonzero
sine solutions that the historical diagnostic tests did not check.
The numerical cap is unchanged; adaptive reduction remains permitted.
Keep the historical diagnostic tests until the new test passes CI.

The common profile timing and acceptance counts are useful for
reproducible benchmarks and semantic regressions. Temporary
same-polynomial and rejected-residual probes, legacy-specific log
strings and coefficient diagnostics can be retired after their
remaining consumers are identified. Do not remove shared
certification code. No production, dependency or Function changes.
Evolution remains deferred. At inspection macOS, Ubuntu and Coverage
passed on d1b6c47; Windows and Sanitizers were running.
No local execution by assistant.

#### Retire the specialized graded solver and comparative probes

All five workflows passed at 8411ef8. Remove the specialized public
solver and its result, legacy-specific diagnostics, same-polynomial
certificate probes, rejected-candidate raw physical and residual probes,
and their benchmark selectors. Historical comparisons remain reproducible
at 8411ef8952cdec8bee64df12c9a6a8a57b955034 (including affine-legacy);
no compatibility aliases. Retain the three measured generic selectors
affine-gronwall, affine-series-physical-endpoint and
affine-gronwall-series-degree15, and the other configured numerical
variants. The LALO20 reference comparison now runs the three generic
methods. The separate CVDP preconditioned-series selector exercised the
legacy diagonal flow API, not carried QR; retire it rather than silently
change its meaning. Use the carried affine selectors instead.

The common geometry, invalid-frame, zero-order, adaptive rejection,
prescribed physical, timed/parameter-only and correlated-clock regression
counterparts replace the corresponding legacy tests. Retain the original
two-step rotation and three-step stationary constant/parameter-dependent
scenarios through configured requests, including exact stationary
coefficients and the original durations and domains. The production
procedure recurrence test replaces the legacy log-string tests. The
outside-solution-box Gronwall regression retains its actual field,
prescribed duration, bound, analytic checks and same-duration fallback
checks; remove the comparison-only certificate assertions and probe-budget
regression. Preserve ordinary profile stages and actual acceptance/rejection
counts. Remove the diagnostic-only branches of the centre recurrence and
original-Procedure iteration, not the shared production recurrence.
The production Gronwall certificate always uses the genuine field and
the hull of the true solution bound and retained polynomial range.

No change to the three measured numerical configurations, production
defaults or dependencies. The source removal is based on static inspection;
no local compilation or new benchmark execution by assistant. CI and
representative benchmark reruns are required before merge. Evolution and
Function remain unchanged.

#### Complete the benchmark consumer removal

The Ubuntu build at 0a73c4d identified the shared integrator factory in
benchmarks/integrator_benchmark.hpp as an overlooked consumer. Both
single-step and maximum-step benchmarks use the native flow_step API.
Remove the specialized factory entry and its selector rather than
substituting a configured solver whose affine orchestration requires
the common step API. All other benchmark integrators remain unchanged.
The carried affine benchmark selectors remain the supported route for
affine comparisons. A repository-wide static scan of source, tests,
bindings, tutorials and build files found no further references to
the retired solver, result, probe entry points or CLI selectors.
Historical documentation is retained. CI verification is still required.

#### Post-retirement production coverage

All five workflows passed at a18809a. Codecov reports 84.56% project
coverage and 78.65854% patch coverage (315 uncovered changed lines),
versus 85.72% and 80.42745% before the removal. The absolute changed-line
misses decreased from 348 to 315, while removal also reduced the covered
denominator. Line-level coverage data are not available through the
connector; these tests target semantic gaps identified from the current
source and existing regressions, not a guessed line list.

Check both IDENTITY-to-QR and QR-to-IDENTITY continuation on a correlated
rotation map against a fresh factorization of the same physical endpoint,
including the original parameter domain and exact reach/endpoint solutions.
Check the cloned affine error/minimum-step configuration and that disabled
configuration does not expose a stale budget. Extend the existing timed
bounder-cap regression: the cloned solver retains a permissive bounder
override after the source solver resets to its native bounder; the same
field and requested duration distinguish the accepting and rejecting
cases. Test a caller's physical bound excluding the initial map separately
from a bound containing the initial map but excluding the true trajectory,
under native and physical bounding. Retain the actual original-Procedure
same-duration fallback scenario from the retired probe-budget test,
checking only production outcome/stage counts and analytic reach/endpoint
enclosures. No probe, alternate certificate or diagnostic log string is
reintroduced. No production numerical parameter or implementation changes.

Rename the shared single-step/maximum-step benchmark header to
benchmarks/common.hpp; both include directives and the file documentation
follow the rename. Its content and selectors are otherwise unchanged.

#### Consolidate the public interface documentation

All five workflows passed at 3114ffd. Codecov reported 84.79% overall and
79.53930% patch coverage (302 changed lines not covered). Stop expanding
coverage for its own sake: additional regressions require an actual new
contract, bug or material semantic gap. Preserve the existing numerical
comparisons; do not repeat benchmark experiments for documentation or
refactoring consolidation. Document the three reference configurations and
the common API, and show carried and timed requests in both tutorials.
Both tutorials also illustrate explicitly correlated clock/parameter maps.
The Function dependency exposes its validated patch factory in Python, and
Integration exposes the solver's factory by value. No numerical changes,
default changes or new numerical regression tests.

## Numerical configuration reference

The following settings are independent of IDENTITY/QR, subject to the stated
capabilities. They are not new integrator types.

| Setting | Default | Other supported choices |
|---|---|---|
| Affine bounding coordinates | `NATIVE` | `PHYSICAL`: bound the full physical image of the local initial box; autonomous equations only |
| Affine endpoint evaluation | `NATIVE_ENDPOINT` | `PHYSICAL_FLOW_SECTION`: reconstruct the physical single-flow patch before taking its endpoint; autonomous single-flow backends only |
| Graded Taylor correction | `SERIES` | `GRONWALL` or `GRONWALL_WITH_SERIES_FALLBACK`: autonomous equations with fixed spatial and temporal orders |
| Graded candidate construction | `DIRECT` | `TAYLOR_PATCH` in Gronwall modes; `PHYSICAL_AFFINE_PATCH` only with the original-Procedure affine hybrid |
| Graded affine evaluation | `TRANSFORMED_FUNCTION` | `ORIGINAL_PROCEDURE`: fixed-order autonomous SERIES or hybrid with SERIES fallback |
| Gronwall residual evaluation degree | 0 (ordinary sweeper) | Positive degree selects a separate graded sweeper for the residual only |

SERIES uses DIRECT. A hybrid fallback attempts SERIES at the same duration
when the Gronwall certificate is unavailable or fails its local tolerance.
Candidate materialisation does not replace the true vector field used for
certification. Unsupported combinations fail explicitly. The physical endpoint
option must not discard an independently certified backend endpoint.

The existing reference benchmark selectors correspond to configurations of
this same solver (carried QR, fixed spatial/temporal orders 5/5):

| Selector | Correction | Candidate | Affine evaluation | Bounding / endpoint | Residual degree |
|---|---|---|---|---|---:|
| `affine-gronwall` | GRONWALL | DIRECT | TRANSFORMED_FUNCTION | NATIVE / NATIVE_ENDPOINT | 0 |
| `affine-series-physical-endpoint` | SERIES | DIRECT | ORIGINAL_PROCEDURE | PHYSICAL / PHYSICAL_FLOW_SECTION | 0 |
| `affine-gronwall-series-degree15` | GRONWALL_WITH_SERIES_FALLBACK | PHYSICAL_AFFINE_PATCH | ORIGINAL_PROCEDURE | PHYSICAL / PHYSICAL_FLOW_SECTION | 15 |

The measured problem-specific settings and comparisons are recorded in the
preceding journal entries; they are not universal defaults.

### Activity 11b: original Procedure with timed and fixed-parameter jets

The existing original-Procedure affine SERIES kernel now retains the
complete argument signature: state jets are transformed by c+A*y,
absolute time and fixed-parameter jets are copied unchanged, and the
new output coefficient is mapped by the validated inverse. The clock
receives one then zero temporal coefficients; parameter jets receive
zero temporal coefficients while retaining spatial derivatives. Physical
range differentiation keeps the gradient A on state columns and zero
on parameter columns of the physical state map. Project the state
outputs before assembly on the original state/time/parameter domain.
For native bounding use the outward physical image of the certified
local box. Keep the original fixed-order and direct SERIES restrictions
for timed and coordinated use. The prior autonomous hybrid fallback is
unchanged. TRANSLATE replaces the former IDENTITY strategy name without
an alias; historical experiment records keep the old name. See the
interface journal for the supplied sparse-field benchmark comparison.
The new kernel is opt-in; compilation and paired validation pending.

The functional workflows at 4868d9f all pass. Timed-parametric LALO20
paired measurements confirm an observed QR original-Procedure speedup
of 3.35x in the inclusive SERIES recurrence and 2.98x combined, at the
same accepted durations and printed endpoint width/remainder. TRANSLATE
does not benefit in the single profiled sample. QR flow assembly remains
approximately 142 s inclusive; the stage overlaps recurrence and also
includes later assembly calls. Retain the transformed-function default
and the opt-in original evaluation. The interface journal records exact
rational certificate checks, benchmark settings and limitations. The
next comparison is the same native geometry matrix with Picard before
prediction and reconditioning experiments, not further QR-specific
optimization.
