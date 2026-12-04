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
