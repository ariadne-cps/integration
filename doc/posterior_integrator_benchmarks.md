# Controlled posterior integration benchmarks

## 2026-12-04 — Local solver comparison and symbolic ablation

All 18 functional checks of 99615b6 passed. The new native executable
benchmark_posterior_integrators uses Benchmarking::Runner, Report and
Table. No solver or dependency is modified. It is built by the existing
benchmarks target.

### Local comparison

Use the physical two-dimensional equations obtained from modal variables
u=(x+y)/2, v=(x-y)/2, with u'=-rate*u+c*v^2, v'=-v, c=0 or 1/16.
The solver only receives x'=u'-v, y'=u'+v; there is no special analytic
branch or invariant constraint in a solver. Independent interval
evaluation of the analytic solution at an off-axis initial point checks
the endpoint and tube sections at 0,h/2,h outside the timing region.
Overlap with the analytic enclosure is a sanity check, not a replacement
for the validated local proof or a whole-domain correctness test.

Sweep rate 1,16,128, initial physical domain [-1/4,1/4]^2 and prescribed
h=1/1024,1/128,1/16,1/4. Use DP, tolerance 1e-7, seven measured samples.
Compare fixed GradedTaylorSeries orders 6/6 (trivial sweeper),
GradedTaylorPicard total order 6 (zero sweep threshold, default
refinement), PosteriorTaylor 6/6, ExponentialSeries spatial/slab 6/8
with residual order 0 or 2 (interpolation two refinements, graded one).
These are controlled configurations, NOT equal polynomial complexity:
total degree, separate orders and slab order are different. Do not
infer a pure mathematical ablation of certificate cost from this table
alone. Legacy solvers use their native fixed-step path including their
preliminary bounds; no external analytic bound is supplied. Shortened
returns are rejected. Require full tube and independent endpoint with
native errors <= the same tolerance for all solvers. Timing includes
candidate construction, local bounding, validation and native map
creation. Report failures (incomplete, bounds, uncertified) separately;
unexpected errors abort instead of being silently treated as rejection.
Only successful full steps have timing statistics. Quality reports
patch count, maximum tube and endpoint native error, and maximum point
width at h/2 and h, scaled by 1e9. The grid provides largest observed
accepted steps, not a proof of a globally maximal step or monotonicity.

### Shared-map propagation

On the nonlinear rotated system with rates 16 and 128, use the same
certified physical local domain [-1/4,1/4]^2 for every policy and an
original identity domain [-1/8,1/8]^2. Horizon 1/8 is reached in
32 steps of 1/256 or 8 steps of 1/64. Each method computes its local map
once, outside policy timings, and reuses it with absolute metadata
updated for each autonomous step. Both interval and symbolic/32
start from the same identity, with no manufactured remainder. Carry
every reach slab and the independent endpoint through the common
compositors; validate each carried physical domain before composing,
reporting domain escape without box restart or policy substitution.
The local map is identical between policies, not across solvers.
The common ordinary operation includes range hull construction, while
the symbolic operation retains symbolic maps without materialization;
the measured costs therefore describe the native operations and not
an isolated remainder-kernel microbenchmark. Report total horizon time
(not normalized by steps), completed steps, final generator count,
support in directions (1,0),(0,1),(1,1),(1,-1), and maximum final width
at the original off-axis point. Verify the analytic final point and
original domain for every measured propagation. Uncertified local
maps have no policy timings. No claim that a narrow remainder implies
a narrow full reachable set.

### Scope

This initial controlled workload is not an ARCH benchmark or a
complete solver performance study. A fixed domain deliberately removes
changes in linearization and accepted step from the policy comparison.
The next experiments must include adaptive end-to-end integration,
order/tolerance sweeps, a truly bidirectionally coupled stiff nonlinear
field and ROBE25, with no benchmark-specific numerical shortcuts.
The scalar contractive posterior method remains an independent
baseline. Fixed-polynomial functional remainder inclusion is a planned
alternative: use an actual enclosure of P(p+R)-p, not just comparison
of errors of two different polynomial centers; establish an applicable
fixed-point existence theorem independently of metric contraction.
This should remain solver-neutral, including an eventual exponential
integral operator. No local compilation, run or performance result
is available yet. Functional CI and native benchmark output are required
before drawing conclusions. No apply-format or Evolution changes.

## 2026-12-04 — MSVC Release shadowing correction

The supplied MSVC 14.52 Release diagnostic for fe40d91 reports C4459
at benchmark_posterior_integrators.cpp:154, promoted to C2220 by /WX.
The local FloatDPBounds two in the independent analytic reference
function hides Ariadne::two from numeric/twoexp.hpp. Rename it to
two_bounds and update its four uses; the interval type, value and
reference expressions remain identical. No solver, benchmark settings,
checks, tolerances, compiler flags, dependencies or Evolution changes.
The parent CI finished with 16/18 successful checks and two failed
MSVC Release jobs; only the supplied diagnostic was inspected.
New CI remains pending. No local build or apply-format.


## 2026-12-04 — Prefix trajectories and full local recomputation

All 18 functional checks of 6ab9b0c passed. Preserve the previous default
benchmark and add --long-horizon to the same executable. This mode
implements two distinct experiments on the existing nonlinear physical
field, lambda=16 and 128, all six solvers and both remainder policies:

* Fixed h=1/1024 or 1/64: propagate to 256 steps, report successful
  prefixes 1,2,4,8,16,32,64,128,256 and the last successful prefix on
  rejection. The small common step was certified by all six methods
  on the shared local domain in the preceding user-provided benchmark;
  the larger step tests stiffness-related certification failures.
* Fixed T=1/8: independently integrate 1,2,4,8,16,32,64,128,256 steps
  of h=T/N; report each requested horizon (or last successful prefix).

The original initial box, solver settings, tolerance and symbolic budget
are unchanged. By default in long-horizon mode the one certified local
map on [-1/4,1/4]^2 is shared by the two policies and all steps of that
configuration. --fresh-maps instead recomputes a local certificate on the
current carried convex domain at every step, with its correct absolute
time metadata; ordinary and symbolic policies can now have different
domains and maps. This is a fixed-step end-to-end experiment, not yet
adaptive step-size selection. No solver changes or special modal
knowledge. Failures are recorded separately with local/compose stage
and completed prefix count; no silent reductions or box restart.

Use native Benchmarking::Runner and measure_ns, retaining cumulative
local, composition and combined stage Samples across seven rounds
(--trajectory-samples permits an explicit alternative). Shared-map
mode measures composition only, excluding one-time local preparation
and shared metadata relabeling. Fresh mode includes carried-domain
construction, local solve, metadata and local contract checks in the
local stage, and full native composition and containment in the compose
stage. Combined is the sum of those measured stages, not outer wall
clock. The outer Runner timer is deliberately not used in reports.
Independent replay checks every completed endpoint against the analytic
reference and original domain; also checks generator budget. Replay and
report formatting are excluded from timing; reproducibility of the
termination prefix/status across rounds and replay is checked.

Quality at reported prefixes: count of local reach patches of the most
recent step, native polynomial nonzeros, generator count, four remainder
direction supports, maximum point width and maximum coordinate width
of the full endpoint range box (not a tight reachable-set support).
Use --all-steps for every successful prefix; default output selects
logarithmic checkpoints for fixed h and final horizons for fixed T.
No result, performance conclusion or compile claim is made before
execution. The prior 8/32-step default benchmark remains unchanged.
No numerical algorithm, dependencies, Evolution, compiler flags or
apply-format changes. Next: verify CI, run both modes, then assess
long-horizon behavior and profile local solver costs.

## 2026-12-04 — MSVC Release trajectory shadowing correction

The supplied x64 MSVC 14.52 Release diagnostic for 02d23ef reports
C4459 at benchmark_posterior_integrators.cpp:612, promoted to C2220
by /WX. The local SizeType size in measure_trajectory's verification
callback hides Ariadne::size from utility/attribute.hpp. Rename it to
prefix_count and update its four uses; the vector size() call and all
measurement, iteration and verification semantics are unchanged.
The parent CI finished with 16/18 successful checks; both MSVC Release
jobs failed specifically in Build Release benchmarks. Only the x64
compiler diagnostic was supplied. No compiler flag, solver, dependency
or Evolution changes. No local build or apply-format. The prepared
trajectory-selection diagnostic tree remains separate and unpublished
until functional CI is green again.

## 2026-12-04 — Diagnostic trajectory selection

User reports slow long-horizon execution even with shared maps and three
samples. This does not isolate a particular solver or stage. Add
combinable --integrator (the six exact row names or all), --rate (16,
128, all), --policy (interval, symbolic or all), --sweep (fixed-h,
fixed-T or all), --max-steps (1..256), and --step-denominator N (h=1/N
from the selected dyadic grid). Defaults preserve the complete matrix;
fixed-T retains its constant horizon while the cap restricts the powers
of two. An empty selection is an error. Shared map preparation and
quality replay are explicitly logged at verbosity 3 with cumulative
checkpoint stage costs. Verbosity 5 also logs each step's preparation,
composition and replay verification. Use immediate logging for diagnosis;
logging is outside the stage timers, but can perturb runtime and should
be disabled for final measurements. No solver changes or skipped
verification. Rebase the prepared change on 1ed9024, retaining its prefix_count
shadowing correction. At user request, publish before the parent's
full CI completes to enable diagnosis on macOS. At inspection the
parent had 12 successful checks and 6 in progress, no failures.
The new change has not been compiled or run locally.

## 2026-12-04 — Separate benchmark progress from solver logging

The user's diagnostic run with global verbosity printed large native
Taylor polynomials, procedures and bounder refinement messages before
its result tables. These are unrelated to the requested progress and
can perturb measurements. Add --progress 0/1/2 for long-horizon runs:
0 (default) is silent, 1 shows configuration, shared preparation,
round, checkpoint, failure and replay progress, 2 also shows each
step and its phase. Write benchmark-only progress to standard error
with explicit flushing; leave native Benchmarking reports unchanged.
Do not raise global Logging verbosity for benchmark progress. Users
can still explicitly request library diagnostics via -v, independently
of this new selector. All progress calls are outside the measured
local and composition stage timers. Disable progress for definitive
measurements to avoid indirect effects. No changes to the numerical
algorithms, criteria, sample count or matrix. User previously permitted
publishing diagnostic usability fixes before full CI completes;
fa7be8c was at 4/18 successful and 14 in progress, no failures at
inspection. No local compilation or execution.

## 2026-12-04 — Parameterize long-horizon symbolic generator budget

Parent fa8a0bb passed all 18 functional CI checks. The user ran the
selective trajectory benchmark on macOS, with lambda=128, one measured
round, shared maps and h=1/1024 or h=1/64, up to 256 steps. All twelve
small-step configurations completed; at the larger step only the two
second-order exponential residual methods certified the local map,
and both policies completed T=4. Composition costs are approximately
linear after the initial prefixes. At h=1/64, graded forcing with
shared maps shows a reduction of the (1,1) remainder support of 84.74%
after eight steps, but only 10.14% after 256. The generator count
reaches 32 at step eight. Fresh-map graded forcing completed T=4
with measured local+composition costs of 3.2870 s (interval) and
3.3924 s (symbolic); final (1,1) remainder supports 7.9099183e-11
and 7.8500111e-11 respectively. Fresh-map interval support is about
193 times smaller than shared-map graded interval support. These
are single-round diagnostics, not statistically established speedups.
In particular the budget-saturation explanation is a hypothesis.

Add --generator-budget N, N>=2, for long-horizon symbolic trajectories.
The default remains 32, the actual budget is visible in the report
header and symbolic/N policy label (including failure rows and progress),
and native SymbolicRemainderPolicy(N) receives the chosen budget.
The legacy explicit symbolic/32 selector is accepted only at budget 32;
--policy symbolic is independent of budget. Reject an explicitly given
budget in interval-only mode. The original short benchmark is unchanged.
Each invocation chooses one budget; run 8,16,32,64,128,256 with the same
method, domain, tolerance, step, horizon and map construction mode.
Start with shared maps to isolate propagation, then fresh maps for
end-to-end stage costs. Compare all checkpoint supports, actual generator
counts, point and range widths, time and status. Reuse an interval
baseline per method/mode rather than repeating it for each budget. Also
measure exponential-interp-2 with fresh maps before ranking the two
methods end to end. No change to the reducer, integration methods,
verification criteria or dependency versions. No local build/apply-format.

## 2026-12-04 — Parameterize temporal residual degree

Parent 2678ad1 passed all 18 functional CI checks. The user supplied
fresh-map interpolation degree-two results at lambda=128, h=1/64,
T=4, 256 steps and budget 32. Both policies completed. The measured
local+composition costs are 9.958191411 s (interval) and 10.462597293 s
(symbolic), with final (1,1) remainder supports 1.9412035e-11 and
1.8983913e-11. The corresponding graded values were 3.287000791 s
and 3.392383172 s, and 7.9099183e-11 and 7.8500111e-11. The graded
configuration is about three times faster but has about four times
the directional remainder support. These are one-round diagnostics;
local stage costs include certification and map construction, not
just the candidate construction. No universal accuracy ranking follows.

Add --residual-order N (0..8) in long-horizon mode. Both residual
construction families use the same selected degree, with spatial
order 6, slab order 8, tolerance 1e-7 and two interpolation refinements
unchanged. Graded construction uses its existing one-candidate path.
Use --integrator exponential-graded or exponential-interp to select
families independently of degree. Existing explicit -2 selectors and
default labels remain valid at degree 2; reject conflicting explicit
selectors, and reject residual-order with an unrelated solver. At
order zero both families use the constant baseline algorithm; the
separate exponential-0 baseline remains unchanged. Actual degree
appears in all long-horizon method names and report metadata. The
original default short benchmark retains all six original configurations.
Start with degrees 2,3,4,5 (fresh maps, interval, lambda=128, h=1/64,
256 steps); then compare interpolated degrees as needed, and vary
symbolic budget separately. No solver or dependency changes, no local
compilation, no apply-format.

## 2026-12-04 — MSVC Release residual degree conversion

Parent b60f31b finished 16/18 functional CI checks successfully; both
MSVC Release jobs failed at Build Release benchmarks. The supplied
Windows x86 diagnostic reports C4244 (unsigned int to DegreeType)
at benchmark_posterior_integrators.cpp lines 114 and 117, escalated
to C2220 by /WX. Convert explicitly to DegreeType at the two
TemporalOrder construction sites. The command-line parser already
rejects degrees above 8 before construction; the default is 2.
The conversion therefore preserves the full accepted range. No
changes to numerical algorithms, flags, tests, or dependencies.
No local compilation or apply-format. The ARM diagnostic was not
supplied; its failed build stage was independently checked.

The preceding experiments with fresh local maps, lambda=128, h=1/64,
256 steps and one measured round showed that graded residual degree 3
(interval policy) took 4.227468294 s with final (1,1) remainder support
6.506164e-12, compared with degree 2 at 3.296097416 s and
7.9099183e-11, degree 4 at 5.661554297 s and 5.998275e-12,
and degree 5 at 7.908368550 s and 5.995389e-12. Degree 3 is a useful
reference, not a universal optimum. For graded degree 3, symbolic
budgets 32,64,128,256,512,1024,2048 yielded final supports (in 1e-12)
6.124463,5.623111,4.411391,2.786619,0.712283,0.060833,0.060833
and measured local+compose times (seconds) 4.684278,4.720669,4.699704,
4.869387,5.127921,5.368326,5.449556. The last budget retained 1530
generators, below its cap. The identical printed final support for
1024 and 2048 is at reporting precision, not proof of exact equality.
The fast-direction improvement relative to interval is about 107x;
coordinate supports and full endpoint box widths do not show the same
improvement. Timing statistics and generalization require further runs.
Prioritize completing local integrator certification and solver variants
before further generator-reduction optimization. The empty numerical
termination report can later be replaced with a concise success message.

## 2026-12-04 — ROBE25 standalone adaptive benchmark

Add benchmark_robe25 with all three original ARCH Robertson instances,
point initial state, original horizon and local tolerance, and a common
exact dyadic cap just below 0.004. Compare the original adaptive
GradedTaylorSeriesIntegrator with exponential graded degree 3 and
interpolated degree 2, using ordinary and symbolic continuation.
Report native stage costs and final mass width without imposing the
invariant on the solver. See robe25_benchmark.md for the experimental
contract, source provenance, limitations and diagnostic commands.
No production solver/dependency changes, no local build or apply-format.

## 2026-12-04 — Profile the local exponential bottleneck

Parent b1bc270 passed all 18 functional CI checks. The user ran the nine
ROBE25 ordinary configurations at T=1/8; all verified. Graded exponential
instance 3 required 120 versus Taylor's 989 steps but took 32.313194 s
versus 1.851156 s. A longer cap-1/32 experiment was interrupted after
128 exponential steps, T=0.145264, local 146.14 s versus compose 0.369576 s.
Taylor later failed with an exact Dyadic-to-FloatDP precondition.
Instrument local exponential attempts and nested stages, keeping
numerical solver logic unchanged, and expose --profile 1 in ROBE25.
Round the benchmark's proposed maximum duration downward to DP before
solving while retaining exact accumulated time and exact horizon checks;
add contextual unexpected-local-exception diagnostics. This addresses
a verified representability risk, not a proven diagnosis of the specific
Taylor failure. See robe25_benchmark.md and exponential_series_integrator_design.md.
No dependencies, downstream solver changes, local build or apply-format.

## 2026-12-04 — Adaptive proposal experiment

ROBE25-3 at T=1/1024 completed after the slab fix. 151 of 188 local
exponential attempts failed, accounting for 3.196351 of 3.734831
attempt seconds. Polynomial defect evaluation dominated (2.822249 s);
phi functions cost 0.025741 s. Prioritize a history-based proposal
controller before early rejection, independent graded candidate
selection, defect optimization and alternative norms. See
robe25_benchmark.md. No changes to the numerical certificate, solver
internals, dependencies or Evolution; no local build or apply-format.

## 2026-12-04 — Direct graded selection experiment

ROBE25-3 history T=1/8 completed: graded-series 1.261972 s, 992 steps;
exponential graded-3 5.435682 s, 139 steps; exponential maximum
coordinate width 8.051446e-9 versus Taylor 9.916736e-8. Defect
evaluation dominates the exponential profile (3.841169 s). Add
independent graded candidate policy and ROBE25 CLI selector as a
separate experiment before restructuring defect evaluation and
norm certificates. See robe25_benchmark.md for complete settings.

## 2026-12-04 — Detailed exponential defect profiling

Direct graded ROBE25-3 T=1/8 history took 5.053341 s combined,
versus 5.435682 s for both; T=1 direct took 31.298136 s combined.
The defect remained dominant (3.649325/22.739390 s respectively).
Add five nested defect timers to identify the costly operation.
See robe25_benchmark.md. No certificate or controller modification.

## 2026-12-04 — General defect-order study

ROBE25-3 detailed direct graded profile at T=1/8: 5.011146044 s
combined, 3.619839963 s defect, 3.259986747 s field composition.
Introduce independent defect evaluation cutoff for exponential
solvers (default unchanged) and benchmark order sweep. Do not
specialize on polynomial dynamics. See robe25_benchmark.md.
