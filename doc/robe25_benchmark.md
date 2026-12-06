# ROBE25 numerical integration benchmark

## Provenance and scope

Port the three physical Robertson equations and instance parameters from
[ARCH ROBE25.hpp at 34297f3](https://github.com/ariadne-cps/arch/blob/34297f3ef876a5f0434364df90180cbc0b47b475/suite/nln/ROBE25.hpp).
The autonomous state is (x,y,z), with alpha=2/5 exactly, initial point
(1,0,0), and no algebraic state or conservation-law projection.

| Instance | beta | gamma |
|---|---:|---:|
| 1 | 100 | 1000 |
| 2 | 1000 | 100000 |
| 3 | 1000 | 10000000 |

All three use x'=-alpha*x+beta*y*z, y'=alpha*x-beta*y*z-gamma*y^2,
z'=gamma*y^2. The ARCH horizon is 40, local tolerance 1e-10 and maximum
step 0.004. For exact dyadic time arithmetic, use the cap
4294967/2^30 = 0.003999999724328517913818359375 (slightly below 0.004).
The final successful ARCH width threshold is 1e-5 for x+y+z.
This standalone Integration benchmark does not reproduce Evolution's
enclosure reconditioning, splitting, spatial error/radius management,
orbit storage, plotting, or other overhead. Do not equate its elapsed
times or patch count to the full ARCH orbit run.

## Methods and continuation

- The baseline uses the original GradedTaylorSeriesIntegrator(1e-10),
  with its native bounder, default sweeper and adaptive orders, wrapped
  by FlowStepIntegratorAdapter. It is not replaced by a fixed-order
  Taylor solver.
- ExponentialSeriesIntegrator uses spatial degree 6, slab degree 8,
  slab budget 4096, graded residual degree 3 (one refined candidate) or
  interpolated residual degree 2 (two refinements). These are selected
  experimental settings, not recommended universal solver defaults.
- All methods use the common adaptive maximum-step interface and the
  actual duration returned by the solver, clipped to the remaining
  horizon. Each physical local domain is derived from the carried
  state. The same full local tube and endpoint native error limit
  1e-10 is checked; if a solver returns a valid map above this limit,
  retry at half its actual duration, with the usual minimum step.
  Native retries internal to a solver are included in time but not
  counted separately. Native numerical exceptions end the trajectory.
- Use the exact point encoded as a constant map on three independent
  dummy arguments in [-1,1]^3; all arguments map to (1,0,0), with no
  uncertainty. Only a singleton physical coordinate of a fresh local
  certificate is padded by 2^-40 outward to avoid singular local
  scaling. This does not widen or restart the carried initial point.
- Compose every tube patch and the independent endpoint with the same
  previous map. Both policies use the same local-step interface;
  interval and symbolic policies can consequently have different
  adaptive sequences. The symbolic policy retains its generators.
  There is no state projection, no enforcing x+y+z=1, no positivity
  clipping, and no benchmark-specific numerical solver shortcut.

## Quality and costs

Every accepted endpoint is checked for finite coordinates, retention of
the original argument domain, and inclusion of the exact mass 1. For
interval propagation the mass enclosure is the sum of the three
coordinate enclosures at the original point. For symbolic propagation
it is the sum of the point-polynomial evaluations plus the symmetric
support of the symbolic remainder in direction (1,1,1). This check is
not an independent reference trajectory or a proof of all coordinate
accuracy; the native integrator certificate remains necessary.
Verified means the requested horizon was completed and the mass width
is strictly below 1e-5. A partial run never receives verified status.
The output includes final coordinate bounds, maximum coordinate width,
mass interval/width, actual elapsed simulation time, number of accepted
steps and total local reach patches, min/mean/max step, extra common-cap
retries, generator count, and termination status. Report the last
certified prefix even in case of numerical failure or step-limit.

The native Benchmarking runner reports cumulative local and composition
stage costs and their sum in microseconds, including failed attempts.
The local timer includes native adaptive retries, local domain
construction and the shared error-cap check. Composition includes the
full tube and independent endpoint. Progress, invariant checks, runner
reset, report formatting and solver construction are excluded from
these stage timers; combined is not total wall-clock time. No separate
empty failure table. The status column in each row preserves failures.
Default one measured sample for initial diagnosis; use repeated samples
and disable progress for performance conclusions. Run all configurations
only when individual trajectories are understood.

## Invocation

From a built Integration tree:

    ./benchmarks/benchmark_robe25 --horizon 1/8 --policy interval --progress 1

This is a short prefix of all three original instances, not the full
ARCH benchmark. To compare all six configurations for one full instance:

    ./benchmarks/benchmark_robe25 --instance 1 --progress 1

Then run instances 2 and 3. Filter with --integrator graded-series,
exponential-graded or exponential-interp; --policy interval or symbolic;
--generator-budget N (>=3, default 32); --graded-order N and
--interp-order N (0..8); --trajectory-samples N; --max-steps N
(default 1000000). --horizon and --max-step accept positive integers or
dyadic fractions (e.g. 1/64), with exact arithmetic. A larger --max-step
is a separate campaign, not an ARCH-equivalent result. --progress 1
prints benchmark-only checkpoint/round messages to stderr;
--progress 2 prints every accepted step; default off. No changes
to production integration algorithms, Geometry, Function or Evolution.

## 2026-12-04 — First measurements and profiling

All nine ordinary-policy configurations at T=1/8 reached the horizon
and passed the mass width criterion. In instance 1, Taylor/graded
exponential/interpolated exponential used 32/102/183 steps, combined
seconds 0.112606/4.227974/28.803589, mass widths
5.842831e-9/1.227631e-8/2.718614e-8. Instance 2: 102/112/174 steps,
1.792882/9.534207/47.727434 s, widths
3.252577e-8/1.083613e-8/2.183205e-8. Instance 3: 989/120/129 steps,
1.851156/32.313194/117.307317 s, widths
1.016932e-7/1.536656e-8/1.264135e-8. Graded exponential instance 3
spent 32.003645 s locally versus 0.309549 s composing. Single sample;
not a full ARCH trajectory. With proposed cap 1/32 and T=1 the user
interrupted graded exponential instance 3 after reporting 128 steps,
T=0.145264, local 146.14 s and compose 0.369576 s. Taylor reached
4096 steps, T=0.538584 at the last progress checkpoint, then raised
the exact Dyadic-to-FloatDP constructor precondition in floatdp.cpp:381.
The failing call stack and exact time are unknown. One concrete risk is
the residual horizon after summing arbitrary DP-representable steps in
exact Dyadic arithmetic. Round the proposed cap downward to an exactly
representable DP duration before dispatch; keep exact elapsed time and
require exact horizon equality. This does not round the physical clock,
change a representable cap, or silently truncate the final trajectory.
Report any unexpected local solver exception with exact clock, proposal
and remaining time; do not classify it as a numerical rejection. A repeat
run is needed to verify the reported failure is resolved; its cause has
not been proven from the truncated progress log alone.

New --profile 1 option activates per-measured-round inclusive internal
exponential operation counts/times, reported in a separate native table
(no warmup rows, default disabled). Stage timing includes rejected
attempts; nested rows are not additive. Begin with instance 3, graded
exponential, ordinary propagation, horizon 1/1024, cap 1/32,
trajectory-samples 1, progress 1. Then compare a smaller proposed cap
or a subsequent steady phase after inspecting the counts. Profiled
measurements are diagnostic, not final performance numbers.

## 2026-12-04 — Release profiling switch diagnostic

Parent d796d03 finished 15/18 functional checks successfully; the
AppleClang arm and GCC 13 arm/x86 Release benchmark builds failed.
The supplied AppleClang diagnostic identifies -Wswitch-default in
profile_stage_name. Add an explicit default: break, preserving every
stage label and the existing logic_error for unknown stages and Count.
No flag changes or numerical algorithm modifications. GCC diagnostics
were not supplied separately. The internal slab representability issue
remains a separate numerical correction.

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

## 2026-12-04 — History-based maximum step proposals

Parent f1632b2 passed all 18 functional CI checks. The user repeated
ROBE25-3 graded exponential, interval policy, T=1/1024, cap=1/32,
with profiling enabled. All 37 steps completed, including an exact
tiny final remainder (3.38813e-21); mass width 4.437477e-9, maximum
coordinate width 2.504225e-9. Local time 3.736003 s, composition
0.047343 s. 37 successful attempts took 0.538480 s; 151 rejected
attempts took 3.196351 s (85.6% of attempt time). Polynomial defect
evaluation took 2.822249 s (508 calls), reference construction
0.651771 s, graded forcing 0.223572 s, matrix phi 0.025741 s (nested
in reference time). Baseline certification succeeded once in 188
calls, refined certification succeeded 37 times. No extra accepted
steps came from the baseline. This is one sample in the initial
transient, not a long-horizon conclusion.

Introduce reusable caller-owned AdaptiveStepProposal and select it in
ROBE25 by default (--step-strategy history). Initially propose the
hard cap; retain the actual accepted duration after shortening;
double after four consecutive full dispatched proposals, capped by
the original maximum and exact remaining time. --growth-interval N
changes this heuristic (positive integer, default 4). The caller
still rounds the cap down to DP before dispatch and updates history
only after successful composition. Exact clock, horizon, local error
limit, original state parameterization, and solver certification are
unchanged. Reset controller per trajectory/round; apply to either
solver and remainder policy. --step-strategy maximum reproduces the
previous proposal strategy; report strategy and growth interval in
the header and dispatched proposal in progress. Test shortened steps,
growth/reset, exact residual cap, invalid observations, and fresh
controller isolation. Compare history against maximum using identical
short-horizon settings and profiling before the next optimization.

## 2026-12-04 — History results and direct graded candidate experiment

At T=1/1024, cap=1/32, interval policy, history versus maximum reduced
local time 3.736003 to 0.722749 s, combined 3.783347 to 0.770300 s,
rejected attempts 151 to 12, with 37 accepted steps in both.
Maximum width 2.504225e-9 to 2.100634e-9; mass width 4.437477e-9
to 3.522282e-9. All 49 baseline certificates failed in history.
At T=1/8, same cap, graded-series maximum/history: 990/992 steps,
local 1.837208/1.175232 s, compose 0.086370/0.086740 s,
combined 1.923578/1.261972 s, mass width 1.010329e-7/1.015320e-7.
Exponential graded-3 history: 139 steps, 270 patches, local 5.111371 s,
compose 0.324311 s, combined 5.435682 s, maximum width 8.051446e-9,
mass width 1.210415e-8. Both history solvers verified. Exponential
maximum interrupted at step 32, T=0.00088501, local 42.6566 s.
Long history profile: 139 accepted, 32 rejected, 3.899581/1.210478 s;
171 baseline attempts, 14 successful certificates, 139 refined
successful certificates. Defect 3.841169 s (718 calls), reference
1.003944 s, phi 0.053388 s nested. Single samples, not equal-accuracy
comparisons. Coordinate maximum widths differ by factor 12.32;
this is not a componentwise enclosure dominance claim.

Add --graded-candidates both|graded-only (default both), passed only
to exponential-graded solver; record policy in parameter header.
Compare graded-only on the same long history workload with the
previous results. Check accepted/rejected counts, defect/reference
time, final widths and verified status; no assumption that direct
mode preserves the best candidate when both certify. Parent
8c95e66 passed 18/18 functional CI. No local build or apply-format.

## 2026-12-04 — Direct graded results and detailed defect profile

ROBE25-3, T=1/8, interval, cap=1/32, history growth interval 4,
graded-only: 139 steps, 270 patches, 32 rejected attempts, local
4.725285 s, compose 0.328056 s, combined 5.053341 s, maximum width
8.065376e-9, mass width 1.212509e-8, verified. Compared with both,
local time fell 7.55%, combined 7.03%; widths grew about 0.17%.
Defect evaluation fell from 718 calls/3.841169 s to 355 calls/
3.649325 s. At T=1, same settings: 587 accepted steps, 1625 patches,
121 rejected attempts, local 29.302758 s, compose 1.995378 s,
combined 31.298136 s, maximum width 2.747997e-8, mass width
4.054493e-8, verified. Defect 2157 calls/22.739390 s (77.6% local),
reference 5.418045 s, graded forcing 0.855262 s, matrix phi
0.228070 s nested. Single samples; no equal-accuracy claim.

Split inclusive polynomial defect timing into point-polynomial
preparation, field composition (including timed argument assembly),
linear matrix product, forcing patch, and subtraction/range (including
representation-error contribution). Preserve left-associated validated
arithmetic, original sweepers, and independent certificate. All five
are nested in Defect; do not sum them with their parent. Add report
labels and count regression alongside existing profiling equivalence
checks. Repeat T=1/8 graded-only with --profile 1; no new CLI option.
Parent 8e94843 functional CI 18/18. No local build or apply-format.

## 2026-12-04 — Defect-order experiment

Detailed profile (8d7ed07, ROBE25-3, T=1/8, interval, history,
growth interval 4, cap=1/32, graded-only degree 3, one sample):
139 steps, 270 patches, 32 rejected attempts, zero extra retries,
local 4.683422252 s, compose 0.327723792 s, combined 5.011146044 s,
maximum width 8.0653764362e-9, mass width 1.2125086157e-8, verified.
Defect 355 calls, 3.619839963 s; each substage 355 calls:
preparation 0.009783211, field composition 3.259986747,
linear product 0.159840032, forcing 0.049871169,
subtraction/range 0.140038497 seconds. Composition dominates.
No observed numerical change from previous direct graded run.

Add --defect-order 0..128; zero means automatic (14 in this benchmark),
explicit values apply to both exponential solvers, not legacy Taylor.
Record effective order in report. Compare 14,12,10,8,6 at otherwise
identical settings; inspect steps, native rejections, widths, total
runtime and field composition cost, not just cost per slab.
No immediate operand sweep in this experiment. No dependency changes.
Parent 8d7ed07 passed functional CI 18/18. No local build/apply-format.

## 2026-12-04 — Native Taylor multiplication profiling

Function eafb2abb: functional CI 18/18, Format failed (nonblocking).
Integration parent a506399: functional CI 18/18. Update only ss/fun.
ROBE25 --profile 1 now also reports native Taylor multiply-accumulate
stages, calls, and operand pairs for dense/sparse totals. Separate
local and compose scopes; exclude validation/progress outside these
measured regions. Reset both collectors for every round, discard
warmups from reporting. Inclusive totals must not be summed with
nested stages. Applies also to legacy Taylor. No numerical changes.
Compare ROBE25-3 orders 5 and 14, T=1/8, interval, cap=1/32,
history growth=4, graded-only residual degree 3; profile on/off.
Profiling is temporary research instrumentation, not a production feature.
No local build or apply-format performed.

## 2026-12-04 — Contiguous coefficient cache experiment

Update only the Function dependency from eafb2abb to 0ca71c9.
The new raw dense Taylor multiplication caches operand coefficients and
their exact negatives in contiguous vectors, shared by the nearest and
upward passes. Pair order, collision handling, directed operations,
roundoff accumulation and final sweep are unchanged. Cache preparation
is charged to DenseSetup; compare total product cost as well as roundoff.
No changes to Integration's numerical algorithms or benchmark options.

Repeat the ROBE25-3 baseline at T=1/8, interval, cap=1/32, history
growth=4, graded-only residual degree 3, defect orders 5 and 14,
three samples each with profiling on and off. Prior total off means:
3.906069849 s and 5.095770608 s; prior local on roundoff means:
1.490646785 s and 2.246521187 s. Compare accepted steps, patches,
native rejections, enclosure widths, term pairs, setup, nearest,
roundoff, inclusive product and total runtime.

Optimize products with very few monomials separately; only then
consider mathematical revision of the roundoff bound and validated
early truncation with explicit attention to cancellation.
Remove Function profiling entirely at the end of the campaign and
Integration profiling when no longer needed, preserving semantic
tests, benchmark results and numerical optimizations. Coordinate
removal of callers and the Function dependency. No permanent profiling
configuration is planned.

## 2026-12-04 — Direct accumulation for small Taylor products

Update ss/fun from 0ca71c9 to 6c961f5, including the direct
small-product implementation a6d321f and its permanent English design
document, [Taylor multiplication design](https://github.com/ariadne-cps/function/blob/6c961f50b97fb63b3ebab0c308519bc47a50d4bf/doc/taylor_multiplication_design.md).

The contiguous-cache experiment reduced mean total time without
profiling from 3.906069849 to 3.639730270 s (defect order 5) and
5.095770608 to 4.698493540 s (order 14). Mean local inclusive dense
product time with profiling fell from 2.248514988 to 1.957439231 s
and from 3.300802448 to 2.975173461 s, respectively. Composition
without profiling grew from 0.362379723 to 0.372825657 s and from
0.333981430 to 0.344349082 s. Work counts and printed widths were
unchanged. This revision retains the cache for larger dense products
and directly accumulates products with at most four operand pairs,
including empty products, in the existing dense workspace. Pair order,
roundoff operations, final sweep and propagated errors are preserved.

Repeat the four groups of three samples at the same ROBE25-3 settings
and compare against Integration 3bc7125, not only the original baseline.
In particular, compare composition and inclusive DenseProduct, as
small direct products now contribute to DenseCombined instead of
DenseNearest and DenseRoundoff. No change to benchmark options or
Integration numerical algorithms. Keep the two remaining optimization
ideas separate and remove profiling when no longer needed.

## 2026-12-04 — Corrected coefficient arithmetic baseline

Update ss/fun from 6c961f5 to 313e1d5. This includes Function
c87a552 (genuine fused collision arithmetic, interval error radii
relative to the actual centre, exact dyadic regressions), b865287
(exact affine scaling and inverse scaling for finite raw validated
models), and 313e1d5 (domain type correction in the regression).
See [Taylor multiplication design](https://github.com/ariadne-cps/function/blob/313e1d5fe94a9dca4620c50ae5ca87a9ffa6bff3/doc/taylor_multiplication_design.md).

The preceding direct small-product experiment at Integration 31a658d
reduced mean total time without profiling to 3.563804776 s (order 5)
and 4.646935616 s (order 14), with compose means 0.330892788 s and
0.306391945 s respectively. The old numerical results are historical
comparisons, not an independent proof of enclosure validity.

Repeat the same four groups of three ROBE25-3 samples at T=1/8,
interval policy, cap=1/32, history growth interval 4, graded-only
residual degree 3, defect orders 5 and 14, profiling on and off.
Establish a new corrected numerical baseline. Compare inclusive
product and compose costs, accepted/rejected steps, patches and
enclosure widths; do not require bitwise agreement with the old
arithmetic. No changes to Integration algorithms or benchmark options.

Subsequently assess global error propagation over longer horizons,
including conservative and dissipative directions and the interval
versus symbolic remainder policies. ARCH-COMP26 Table 2 and Figure 2
provide historical comparison at T=40, not a directly matched
short-horizon performance baseline. Avoid Robertson-specific invariant
enforcement; retain the general numerical method.

## 2026-12-04 — Early degree cutoff diagnostic experiment

Update ss/fun from 313e1d5 to 4249dc7, including the diagnostic
experiment fb10663 and subsequent compilation fixes. Function's
design journal records the measured corrected arithmetic baseline:
ROBE25-3 T=1/8, interval, cap=1/32, history growth interval 4,
graded-only residual degree 3; defect orders 5/14, three samples.
Mean total profiling-off times were 3.135815318/4.103665233 s,
compared with 3.563804776/4.646935616 s before the arithmetic
corrections. Steps 175/139, patches 285/270, maximum coordinate
widths 4.1631630227e-9/8.0657707180e-9, mass widths
6.2415216329e-9/1.2125694449e-8.

Report the Function graded-tail diagnostic in a separate table per
measured round and local/compose phase, using the existing --profile 1.
Dense pairs are all dense pairs in the phase; graded pairs are those
under a hard degree cutoff in the measured raw DP paths. Omitted
pairs are a subset of graded pairs. Compare omitted/dense as a
measure of potential pair-work reduction and omitted/graded for
eligible products. Candidate tail includes seed terms and ignores
same-index cancellation. Aggregate tail is the computed pre-sweep
coefficient norm; full roundoff sum is separate. All three are
upward-rounded diagnostic sums over products, not propagated flow
errors. Zero aggregate calls count nonzero candidate with a zero
computed tail, not necessarily exact cancellation. No numerical
change. Profile-on timings include extra diagnostic work, so use
profile-off for performance comparisons. Start with one measured
sample each at orders 5/14 and the graded-series reference on the
same ROBE25-3 workload.

Complete the common multiplication campaign only if early cutoff
has an acceptable cancellation/accuracy tradeoff. Then remove
temporary Function profiling and its Integration callers in a
coordinated dependency change. Keep the independent exact arithmetic
regressions. Next prioritize exponential-specific costs, particularly
defect field composition, reuse across slabs/refinements/attempts,
and rejected-attempt costs. Compare against GradedTaylorSeriesIntegrator
on the same revisions and settings, retaining the exponential method's
advantage in step count and precision. Track total and local time per
accepted step, rejected attempt counts and costs, and final widths.
First target total runtime parity, then per-step cost convergence.
Global remainder propagation is a later precision milestone.

## 2026-12-04 — Controlled early cutoff comparison

Function 432684e introduces an opt-in experimental certified early
cutoff for validated dense cached DP Taylor products with hard degree
sweepers. Add --early-truncation 0/1 (default 0), independently of
--profile, to ROBE25. Scope it across the timed trajectory so both
local and compose phases use the selected arithmetic, with the
original rounding order for retained pairs. Report actual early calls
and skipped pairs separately from hypothetical full-product tail
statistics. The latter exclude products where early cutoff was used.

Measured diagnostic baseline on Integration 56e9840 / Function 4249dc7,
ROBE25-3 T=1/8, interval, cap 1/32, history growth 4, profile on,
one sample: local dense pairs 161095/85528084/129542430 and potential
omitted pairs 0/80709012/59682856 for graded-series / exponential
defect order 5 / exponential defect order 14. The exponential
candidate/aggregate tail sums were 8417.824346/7952.412811 and
5.3307343039e-23/5.3307341996e-23. These are aggregate diagnostics,
not trajectory error estimates. Taylor's standard ThresholdSweeper
has no hard degree cutoff in the local phase; its main recurrence
uses GradedValidatedDifferential, not this Taylor product kernel.
Thus an identical sweeper would not imply identical speedup.

Run both exponential defect orders at --early-truncation 0 and 1
with --profile 0 and three measured trajectories each. Repeat with
--profile 1 and one sample to attribute costs and check actual skipped
pairs. Keep --graded-order 3 --graded-candidates graded-only and
the above common settings. Check the existing numerical quality
criterion, widths, accepted steps, patches, extra retries and native
rejected attempts. Repeat the graded-series reference on the same
revision; do not change its sweeper to force a benefit. The on/off
selector is temporary, not a permanent public algorithm option.
Remove it and the temporary Function profiling after deciding whether
to adopt the optimization. Next investigate a graded representation
of the exponential defect evaluation to reduce pair work at its
source, rather than merely accelerating generic Taylor convolution.
No change to the integration algorithm or acceptance criteria.

## 2026-12-04 — Extended early-cutoff comparison

Controlled ROBE25-3 results on dca1287 / Function 432684e,
T=1/8, interval, cap 1/32, history growth 4, tolerance 1e-10,
residual order 3, graded-only, three profile-off samples:
defect order 5 total mean 3.474111726 s off, 1.756017777 s on;
order 14 4.568745186 s off, 3.347333331 s on.
Steps 175/139, patches 285/270, extra retries zero, unchanged.
At order 5 mass width changes from 6.2415216329e-9 to
6.2426896985e-9 (+0.0187 percent); order 14 printed widths
unchanged. All reached T and passed the mass width criterion.
Profile-on comparison confirms 80709012/59682856 actual local
skipped pairs and unchanged native rejected counts 39/32.
Field composition falls from 1.920713910 to 0.134966205 s
at order 5 and from 2.917355500 to 1.658813167 s at order 14.
Reference construction (0.758877292 s) now dominates the order-5
local cost. The earlier baseline's off-path timing difference
is not attributed to the traversal without a matched experiment.

Extend the same benchmark with graded-picard and posterior-taylor.
Picard uses the existing degree-only GradedThresholdSweeper constructor
and total order 8 (configurable with --picard-order); posterior uses
its existing default spatial/temporal orders 6/6 and common tolerance.
Neither integrator's acceptance or arithmetic policy is changed.
The conventional graded-series is a negative control with its
usual ThresholdSweeper. All use the existing continuation,
quality and timing machinery, including the same early-truncation
selector and separate actual-skipped-pair counters.
The all selector includes both additional methods.
Start on ROBE25-1 at T=1/8, interval, cap 1/32 and history growth 4,
then ROBE25-3 if feasible. Run on/off three profile-off samples
and one profile-on sample each; keep any incomplete or rejected
trajectory visible rather than tuning the method to pass.
These cases test the general arithmetic tradeoff, not a ranking
of differently configured integrators. No general speedup claim
until measured. After the experiment and exact multivariate/sweeper
regressions, choose whether to enable early cutoff permanently,
remove temporary Function instrumentation and prioritize the
remaining exponential-specific reference/forcing costs.


## 2026-12-04 — Extended early cutoff results on ROBE25-1

Integration b6c13e3 / Function 432684e; DP, tolerance 1e-10,
T=1/8, interval, cap 1/32, history growth interval 4. Graded Picard
order 8, posterior spatial/temporal orders 6/6. Three profile-off
samples per setting; times are means in seconds.

| Method | Early cutoff | Local | Compose | Total | Total min | Total max | Total MAD | Steps | Patches | Max width | Mass width |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| graded-series | off | .417441918 | .001463028 | .418904946 | .412167169 | .432323292 | .000057208 | 12 | 12 | 1.7588711737e-9 | 2.3800383886e-9 |
| graded-series | on | .412776375 | .001491611 | .414267986 | .412377834 | .417805209 | .000243082 | 12 | 12 | 1.7588711737e-9 | 2.3800383886e-9 |
| graded-picard-8 | off | 1.772248182 | .100574250 | 1.872822431 | 1.864922873 | 1.883188959 | .005432589 | 132 | 132 | 1.6458584495e-11 | 2.0473844842e-11 |
| graded-picard-8 | on | .210683347 | .026134250 | .236817597 | .235149957 | .239824127 | .000328750 | 34 | 34 | 2.3255199155e-10 | 2.9012581226e-10 |
| posterior-taylor-6-6 | off | 1.162782373 | .063717461 | 1.226499834 | 1.224508917 | 1.227604499 | .000218414 | 37 | 37 | 1.8857589518e-9 | 3.1851959958e-9 |
| posterior-taylor-6-6 | on | .692401905 | .065290960 | .757692864 | .755865504 | .760920456 | .000427129 | 37 | 37 | 1.8857589518e-9 | 3.1851959958e-9 |

All runs reach T and pass the benchmark mass-width criterion; no extra
retries. One profile-on sample per setting reproduced the numerical
results:

| Method | Early cutoff | Total local dense pairs | Actual local skipped pairs | Local dense product (s) | Local nearest (s) | Local roundoff (s) | Total (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| graded-series | off | 28013 | 0 | .005825406 | .000219820 | .000464778 | .430910623 |
| graded-series | on | 28013 | 0 | .006027733 | .000220641 | .000461220 | .420009083 |
| graded-picard-8 | off | 49649163 | 0 | 1.440725527 | .300243142 | .728062754 | 1.995229586 |
| graded-picard-8 | on | 12642017 | 10761866 | .111251098 | .012195947 | .026889377 | .258834791 |
| posterior-taylor-6-6 | off | 35794300 | 0 | .887419257 | .207927093 | .500615186 | 1.280402959 |
| posterior-taylor-6-6 | on | 35794300 | 23468540 | .402960494 | .072343317 | .171011500 | .793102541 |

Profile-on local potential omitted pairs (off) are 0/41934748/23468540
for graded series/Picard/posterior. Actual omitted fractions (on) are
0/85.13/65.57 percent; Picard changes the workload as well as the
arithmetic. Global composition actually skips 64/204/0 pairs on,
versus hypothetical 64/792/0 off. The Picard off cumulative candidate
and aggregate tail norms are 2.7855549088e-4 and 2.7815660745e-4;
posterior 6.3478000859e-21 and 6.3478000853e-21. These diagnostic
norms do not propagate to endpoint errors.

Graded series is a negative control: no local eligible hard cutoff and
unchanged printed quality. Posterior achieves 1.62x speedup at unchanged
steps and printed widths. Picard achieves 7.91x end-to-end speedup
with 3.88x fewer accepted steps and 2.04x lower average total time
per accepted step, including failed-attempt work. Its final mass width
increases by 14.17x and maximum coordinate width by 14.13x, although
both remain smaller than the conventional graded-series widths.
This is not a same-work or equal-final-accuracy speedup. The existing
Picard validator compares component errors after another Picard
iteration (refines(new_errors[i], errors[i])), before further
refinement and the absolute tolerance check. A larger remainder may
make this error-refinement criterion easier to satisfy; this is a
hypothesis, not a proof of the cause or independent evidence of
enclosure correctness. Compare fixed duration/domain and trace
validation/refinement errors and rejection reasons if investigating
the changed step schedule. Do not equate the mass check with a
rigorous independent trajectory oracle.

Next repeat the extended comparison on ROBE25-3 (same settings) with
a bounded step budget if needed, retaining incomplete results. Include
independent exact multivariate and graded-threshold/affine sweeper
regressions before enabling the optimization permanently; keep
temporary selector/profiling until the broader review is complete.
Exponential-specific reference construction/forcing remains the next
performance milestone. No new numerical change in this entry.


## 2026-12-05 — ROBE25-3 extended comparison (partial)

Same numerical sources as b6c13e3 / Function 432684e. DP, tolerance
1e-10, T=1/8, interval, cap 1/32, history growth 4, Picard order 8.
Profiling off. Three samples except Picard on (one sample, progress
enabled and accepted-step limit 10000).

| Method | Early cutoff | Samples | Local mean (s) | Compose mean (s) | Total mean (s) | Steps | Max width | Mass width |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| graded-series | off | 3 | 1.196592365 | .090141917 | 1.286734282 | 992 | 9.9167361295e-8 | 1.0153198382e-7 |
| graded-series | on | 3 | 1.161302417 | .086964040 | 1.248266456 | 992 | 9.9167361295e-8 | 1.0153198382e-7 |
| graded-picard-8 | off | 3 | 93.754285080 | 4.455323821 | 98.209608901 | 5740 | 3.6537439740e-12 | 3.8479219810e-12 |
| graded-picard-8 | on | 1 | 40.101036739 | 4.053084845 | 44.154121584 | 4889 | 3.1132874057e-12 | 3.2956970486e-12 |

All completed with one patch per step, zero extra retries and verified
mass-width criterion. The controlled comparison is limited by the
unequal sample counts; no profile-on ROBE25-3 Picard comparison yet.
Picard total speedup 2.22x, steps down 14.8%, total time per accepted
step down 47.2% (17.11 to 9.03 ms), mass width down 14.4%.
Unlike ROBE25-1, the final width improves with early cutoff.
Series unchanged printed quality; timing difference is small.

Picard ON progress: step 1 T=3.8147e-6 (proposal .03125);
step 512 T=.000434007, h=1.43512e-7; step 2048 T=.000660485;
step 4096 T=.00261716, local 27.0237 s, compose 3.40394 s;
step 4889 reaches .125. 83.8% of steps cover the first 2.09% of
the time horizon. The reported minimum duration 1.2083454388e-20
is the final step (progress explicitly shows h=proposed=1.20835e-20),
consistent with rounding the cap down to DP while maintaining an
exact dyadic clock. Do not interpret that minimum as a pathological
reduction or as evidence of unsoundness. OFF minimum 4.6057416507e-21
has no progress trace to establish its location. The meaningful
issue is the expensive initial transient, not the closing step.
No conclusion about which native rejection condition caused
the initial reductions; zero extra retries excludes only the
benchmark's outer common-tolerance retry loop.

The author's stated Picard design is candidate construction without
an initial validated enclosure, followed by posterior Picard
validation and refinement. Absence of an initial certified bounding
box is therefore not in itself a soundness defect. The current
implementation uses the errors from the candidate-building iterations
as the validation radii and checks componentwise error refinement.
Review whether the polynomial part is identical across the validation
iteration even under rounding and threshold sweeping; otherwise use
a validated bound on the polynomial difference plus the new radius
for a sufficient self-inclusion test. Distinguish such a test from a
mere reduction of radii. An explicitly inflated validation radius
could be explored separately before reducing h, without weakening
the inclusion test. Neither changed step counts nor mass widths
establish unsoundness or prove it absent. Fixed-domain fixed-step
diagnostics and independent analytic trajectory tests are appropriate
for a separate Picard investigation.

Finish the extended experiment with a single sample ON/OFF for
Posterior Taylor on ROBE25-3 with progress, then decide whether more
profiling is useful. Do not require repeating the expensive Picard
trajectory merely for precision of timing estimates. Preserve the
general exact arithmetic tests and correctness review before permanent
adoption. Exponential-specific reference construction/forcing remains
the next performance milestone. No numerical changes in this entry.

## 2026-12-05 — Complete extended comparison and adopt permanent cutoff

ROBE25-3 posterior Taylor, same numerical revisions, T=1/8,
interval, cap 1/32, tolerance 1e-10, history growth 4, spatial and
temporal orders 6/6, one profile-off sample per setting:

| Early cutoff | Local (s) | Compose (s) | Total (s) | Steps | Patches | Extra retries | Max width | Mass width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| off | 16.826334295 | .933675271 | 17.760009566 | 537 | 537 | 0 | 1.0314555321e-9 | 1.5318510904e-9 |
| on | 9.672124338 | .928626368 | 10.600750706 | 537 | 537 | 0 | 1.0314555321e-9 | 1.5318510904e-9 |

Both runs reached the horizon, passed the benchmark width criterion,
and printed identical checkpoint times, durations and endpoint bounds.
Total speedup 1.675x; local reduction 42.5%, total reduction 40.3%.
Single samples do not establish variability. Printed equality is not
a bitwise comparison or an independent enclosure proof.

The extended campaign supports adopting certified early truncation:
ROBE25-1/3 speedups 1.01/1.03 for graded series, 7.91/2.22 for
graded Picard (different step schedules), and 1.62/1.68 for posterior
Taylor; ROBE25-3 exponential speedups 1.98/1.36 for defect orders 5/14.
Function 616fb0f makes the eligible dense validated DP cached-product
cutoff permanent, retains independent exact arithmetic tests, extends
them to multivariate, graded-threshold and affine sweeper cases,
and removes the experimental profiling infrastructure. Pin its
formatted successor bb86c0f.

Remove the ROBE25 temporary early-truncation CLI, multiplication
profile scopes, counters, reports and related parameters. Retain all
integrator selections, trajectory/quality reporting, and the
exponential-specific --profile 0/1 option. Historical benchmark
commands with --early-truncation apply only to experimental revisions.
No changes to local integration, continuation, tolerance or step
acceptance. Picard validation and transient behavior remain a separate
investigation. Next milestone: exponential reference construction
and graded forcing, followed by reassessment of the remaining defect
cost. Evolution remains unchanged.

## 2026-12-05 — ROBE25 regression check after retained-degree workspace extension

Integration 2cdc8fe, Function b408c62. Same ROBE25-3 interval
configuration as the early-cutoff-on baseline: T=1/8, cap 1/32,
tolerance 1e-10, history growth 4, graded-only residual degree 3,
three measured samples, profile off.

| Defect degree | Local mean (s) | Compose mean (s) | Combined mean (s) | Combined min (s) | Combined max (s) | Combined MAD (s) |
|---|---:|---:|---:|---:|---:|---:|
| 5 | 1.452008391 | .326520842 | 1.778529232 | 1.771662994 | 1.787978289 | .004283420 |
| 14 | 3.080854582 | .307177789 | 3.388032371 | 3.384279999 | 3.391819833 | .003717282 |

Compared with the experimental cutoff-on baseline
(1.756017777/3.347333331 s), combined time increases
1.28%/1.22%; local increases 1.43%/1.25%, composition
.65%/.87%. This is a small observed cross-session timing
difference, not an isolated causal measurement of the rank change.
The historical timing baseline predates the permanent cleanup.
Degree 5: 175 steps, 285 patches, max width 4.1639339476e-9,
mass width 6.2426896985e-9. Degree 14: 139 steps, 270 patches,
max width 8.0657707180e-9, mass width 1.2125694449e-8.
Both reach T, zero outer extra retries, verification yes.
Printed endpoint widths and work counts unchanged.

The CVDP repeat demonstrates a substantial benefit of the extension;
retain it despite the small ROBE25 cross-session timing difference.
No numerical changes in this entry.

## 2026-12-05 — Certified output compression ON/OFF on ROBE25-3

Integration a4e7996, Function b408c62. Same DP interval
T=1/8, cap 1/32, tolerance 1e-10, history growth 4,
graded-only residual order 3. Three measured samples per
configuration, profiling off.

| Defect order | Compression | Local mean (s) | Compose mean (s) | Combined mean (s) | Combined min (s) | Combined max (s) | Combined MAD (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 | OFF | 1.451856351 | .327104236 | 1.778960588 | 1.766230752 | 1.790637087 | .010623163 |
| 5 | ON | 1.462767736 | .020011474 | 1.482779209 | 1.477934957 | 1.489326666 | .003141048 |
| 14 | OFF | 3.114126816 | .311048796 | 3.425175612 | 3.388026337 | 3.449952914 | .012405329 |
| 14 | ON | 3.075047025 | .020062525 | 3.095109550 | 3.077613414 | 3.126555696 | .003546127 |

| Defect order | Compression | Steps / patches | Max width | Mass width |
|---|---|---|---:|---:|
| 5 | OFF | 175/285 | 4.1639339476e-9 | 6.2426896985e-9 |
| 5 | ON | 175/285 | 4.1639358073e-9 | 6.2426922520e-9 |
| 14 | OFF | 139/270 | 8.0657707180e-9 | 1.2125694449e-8 |
| 14 | ON | 139/270 | 8.0657751728e-9 | 1.2125700999e-8 |

All reach T, zero outer extra retries, verification yes.
Minimum h 1.5258789062e-5 and maximum h 1.953125e-3
in all four cases; mean h 7.1428571429e-4/8.9928057554e-4
for order 5/14. Printed coordinate bounds unchanged within
each order; not exact equality of the underlying enclosures.
Mass width rises .0000409%/.0000540%.
Compose speedup 16.35x/15.50x, combined speedup
1.200x/1.107x, total reduction 16.65%/9.64%.
Local mean changes +.75%/-1.25%; no local acceleration
established. Combined ON/OFF min-max intervals do not overlap
in these three samples, but no general statistical claim.
Compose is now only 1.35%/.65% of combined time.

Together with the CVDP results, this supports permanent adoption
of certified output compression after functional validation.
Keep the threshold tolerance/1024, component-wise budget
fallback, original sweeper and independent endpoint. Do not
change spatial/temporal orders or candidate ranking. The
next local target is reference construction, especially at
defect order 5; order 14 still has substantial defect cost.
Retain numerical tests, remove temporary continuation
instrumentation and experiment selector only once validated.
Uninstrumented CVDP repetitions and broader horizons remain
useful follow-up checks. No change to numerical code in this entry.


## 2026-12-05 — Specialized temporal Horner assembly measurements

Integration a15b335, Function b408c62. ROBE25-3, T=1/8, interval,
cap 1/32, tolerance 1e-10, history growth 4, graded-only residual
order 3, defect order 5, compression on. Three profile-off samples:
local 1.571459223 s, compose .020206751 s, combined 1.591665974 s,
combined min/max 1.584482748/1.603079836, MAD .002952589.
175 steps, 285 patches, no outer retries, mass width 6.2426922520e-9,
maximum width 4.1639358073e-9, verified. Printed endpoint/step
statistics unchanged from a4e7996. Historical mean local/combined
1.462767736/1.482779209 s; observed increases 7.43%/7.34% across
sessions, not an isolated causal measurement.

One profiled run local/compose/combined 1.606654507/.020550041/
1.627204548 s. 175 successful and 39 rejected local attempts,
353 accepted and 139 rejected slabs (including rejected attempts).
Reference .881313122 s, temporal assembly .340545045 s (353 calls),
phi .031141794 s, graded forcing .256270712 s, defect .400794005 s,
defect linear product .160571423 s, field composition .136197790 s.
Temporal assembly is 21.2% of local time, nested within reference;
phi is 1.94%. No change in printed quality with profiling enabled.
Next compare fused ordered-stream Horner assembly with a15b335
and original b4789f8 under matched conditions. No performance gain
established yet.


## 2026-12-05 — Fused temporal Horner measurements

Integration fa08be2, same ROBE25-3 settings as the previous entry.
Three profile-off samples: local 1.542787595 s, compose .021003987 s,
combined 1.563791582 s, combined min/max 1.552784075/1.576354124,
MAD .009452472. 175 steps, 285 patches, no outer retries, verified,
mass width 6.2426971370e-9, maximum width 4.1639394294e-9.
Relative to a15b335, local/combined reductions 1.82%/1.75%;
mass width increases about .000078%. Historical original a4e7996
combined 1.482779209 s remains lower (cross-session comparison).

One profile-on sample: local/compose/combined 1.556383588/
.020983259/1.577366847 s. 175 accepted and 39 rejected attempts,
353 accepted and 139 rejected slabs, unchanged counts. Reference
.819910001 s, temporal assembly .272991580 s, phi .031327878 s,
graded forcing .260842667 s, defect .405664078 s. Relative to the
first specialization, assembly falls 19.84%, reference 6.97%.
Next try direct normalized basis transformation, not more repeated
Horner model arithmetic; compare against the original under matched
build and session conditions before retaining the optimization.


## 2026-12-05 — Direct normalized temporal basis transform measurements

Integration e2f236d, Function b408c62, Release, same ROBE25-3
settings as the previous entry. Three profile-off samples:
local 1.269927244 s, compose .020199432 s, combined 1.290126676 s,
combined min/max 1.282406292/1.304235362, MAD .001332082.
175 steps, 285 patches, zero extra retries; verified.
Mass width 6.2427416569e-9, maximum width 4.1639686976e-9;
mass width increases .00079% versus original a4e7996.
Compared with fa08be2, local and combined decrease 17.69%/17.50%.
Compared with historical original, 13.18%/12.99%; not a matched
same-session original measurement.

One profiled run local/compose/combined 1.280123419/.020223868/
1.300347287 s. 175 accepted and 39 rejected attempts, 353 accepted
and 139 rejected slabs, unchanged counts. Reference .567672052 s,
temporal assembly .035672542 s (353 calls), matrix phi .030282190 s,
graded forcing .253725704 s, defect .392392845 s; defect linear
product .157158195 s, field composition .133465833 s.
Temporal assembly is 2.79% of local time, 9.55x faster than
a15b335 and 7.65x faster than fa08be2. Reference minus temporal
assembly .531999510 s. Keep the direct transform, subject to
functional validation. Profile direct sections and spatial recurrence
next; avoid further temporal assembly optimization.


## 2026-12-05 — Reference recurrence profile

Integration 41c62d6, Function b408c62, Release, same ROBE25-3
settings, one profiled sample. Local/compose/combined
1.292701578/.020517714/1.313219292 s, 175 steps, 285 patches,
zero outer retries, mass width 6.2427416569e-9, verified. Printed
quality and counts match e2f236d. Reference .573068626 s,
temporal assembly .036179473 s, direct sections .095618030 s
(706 calls including endpoints and left=0), matrix phi .030475830 s
nested in direct sections. Recurrence .395886835 s (492 calls):
linear product .228745667 s (4428 calls), forcing .112041951 s
(1968), scaling/storage .054426556 s (4428). These are nested
measurements, not additive to reference time. Defect .397018015 s,
of which linear matrix product .159005576 s. Graded forcing
.255141293 s. Next isolate a coefficient-wise validated matrix
product for the untruncated reference recurrence.


## 2026-12-05 — Direct reference coefficient matrix product measurements

Integration bd3d0c6, Function b408c62, Release, same ROBE25-3
settings. Three profile-off samples: local 1.077601281 s,
compose .020114782 s, combined 1.097716063 s,
combined min/max 1.088257305/1.112541423, MAD .004092156.
175 steps, 285 patches, zero extra retries, verified,
mass width 6.2427411018e-9, maximum width 4.1639683368e-9.
Relative to e2f236d local/combined decrease 15.14%/14.91%.
Mass width differs only in the last reported digits.

One profiled sample: local/compose/combined 1.090906292/
.020299662/1.111205954 s; 175 accepted and 39 rejected attempts,
353 accepted and 139 rejected slabs, unchanged counts. Reference
.374325032 s, direct section .095329885 s, temporal assembly
.035744924 s, recurrence .198245414 s. Recurrence matrix product
.037644966 s (4428 calls), forcing .106899082 s, scaling
.053032903 s. Matrix product speedup 6.08x versus 41c62d6,
with identical call count; reference falls 34.68%.
Defect .394371959 s, its matrix product .158063121 s and field
composition .133929459 s, graded forcing .255294576 s.
Next extend the validated coefficient action to the defect's
graded policy with one certified sweep per output row.


## 2026-12-05 — Direct coefficient action in graded defect evaluation

Integration e2b6839, Function b408c62, Release, same ROBE25-3
settings. Three profile-off samples: local .942259441 s,
compose .019949696 s, combined .962209137 s,
combined min/max .954927042/.975984954, MAD .000788373.
175 steps, 285 patches, zero extra retries, verified,
mass width 6.2427385483e-9, maximum width 4.1639668935e-9.
Versus bd3d0c6 local/combined decrease 12.56%/12.34%.
One profiled sample: local/compose/combined .956823158/
.020308787/.977131945 s; 175 accepted and 39 rejected attempts,
353 accepted and 139 rejected slabs, unchanged counts. Reference
.373923702 s, direct section .095374050 s, temporal assembly
.035728835 s, recurrence .197806754 s (linear product .037150025,
forcing .106942878, scaling .053054335). Defect .261230037 s,
linear product .024506917 s (353 calls), field composition
.134333425 s; graded forcing .255104458 s. Defect linear product
6.45x faster than bd3d0c6; defect falls 33.76%.
These numbers precede the correction of the failing graded
matrix sweep regression, reported degree 2 instead of 1.
Do not treat performance as functional validation. Repeat after
the direct graded cutoff fix, keeping the same parameters.


## 2026-12-05 — Correct scalar sweep policy, validated benchmark

Integration d57a592, Function b408c62, Release, same ROBE25-3
settings; user reports tests green. Three profile-off samples:
local .923089992 s, compose .019839696 s, combined .942929688 s,
combined min/max .933768467/.954472593, MAD .006779537.
175 steps, 285 patches, zero extra retries, verified,
mass width 6.2427385483e-9, maximum width 4.1639668935e-9.
Quality matches e2b6839 at printed precision. Local/combined
decrease 2.03%/2.00% versus e2b6839, whose cutoff regression
had failed. Compared with bd3d0c6 local falls 14.34%.
One profiled sample: local/compose/combined .931656083/
.019923079/.951579162 s. 175 accepted and 39 rejected attempts,
353 accepted and 139 rejected slabs. Reference .369771745 s,
direct sections .093913710 s (706 calls), phi .029874576 s,
temporal assembly .035235886 s, recurrence .196173126 s
(linear product .037523919, forcing .105623035, scaling .052340669).
Defect .244652582 s (linear product .019791460, field composition
.132627416, forcing .050116912, subtraction/range .032342505).
Graded forcing .251629794 s. Defect matrix product speedup
7.99x versus bd3d0c6. Historical original local reduction 36.89%,
subject to cross-session variability. Next reuse the coefficient
matrix kernel in direct polynomial reference sections.


## 2026-12-05 — Direct reference section matrix action measurements

Integration 8f4cd29, Function b408c62, Release, same ROBE25-3
settings. Three profile-off samples: local .889382055 s,
compose .019821233 s, combined .909203288 s,
combined min/max .904173081/.919115200, MAD .000148501.
175 steps, 285 patches, no outer retries, verified,
mass width 6.2456324557e-9, maximum width 4.1645024651e-9.
Compared with d57a592, local/combined decrease 3.65%/3.58%;
mass width increases about .0464%. One profiled sample:
local/compose/combined .904113248/.020321370/.924434618 s.
175 accepted and 39 rejected attempts, 353 accepted and 139
rejected slabs. Reference .339162075 s, direct sections
.061263712 s (706 calls), phi .030439963 s, temporal assembly
.035359547 s, recurrence .197721291 s (linear product
.037454677, forcing .106800318, scaling .052787591).
Defect .246091058 s, linear product .019873749 s; graded
forcing .252275175 s. Section time falls 34.77% versus d57a592.
Next fuse the entire spatial coefficient recurrence, including
forcing derivative weights and final division. The benchmark
runs succeeded; test status for 8f4cd29 not independently checked.


## 2026-12-05 — Fused reference recurrence measurements

Integration 7bec667, Function b408c62, Release, same ROBE25-3
settings. Three profile-off samples: local .749737485 s,
compose .019725634 s, combined .769463119 s,
combined min/max .761613952/.784895200, MAD .000266254.
175 steps, 285 patches, zero extra retries, verified,
mass width 6.2456324557e-9, maximum width 4.1645025067e-9.
Local/combined reductions versus 8f4cd29: 15.70%/15.37%.
One profiled sample: local/compose/combined .753245331/
.020034216/.773279547 s. 175 accepted and 39 rejected attempts,
353 accepted and 139 rejected slabs. Reference .196799409 s,
direct sections .060006714 s, phi .029861915 s, temporal
assembly .035190342 s, recurrence .057695418 s
(weights .002198650, fused product .054572119; 4428 calls each).
Defect .242532700 s, graded forcing .248922952 s.
Recurrence speedup 3.43x versus 8f4cd29. Historical original
local speedup 1.95x; cross-session variability applies.
Next fuse the direct section block action. Benchmark execution
succeeded; CI status not independently checked.


## 2026-12-05 — Geometric affine generator budget sweep, ROBE25-3

User-supplied Release results, same numerical settings as the previous
ROBE25-3 optimization campaign: DP, T=1/8, cap 1/32, tolerance
1e-10, exponential-graded-3, graded-only, defect order 5, compression
on, history growth 4, profile off, three samples per case. Current
dependency chain Geometry 5887ace, Function 9d3bc75; numerical
Integration revision inferred from the preceding propagation, not
printed by the executable. All seven cases reached the horizon,
175 steps, 285 patches, zero extra retries, verified yes.

| Policy | Retained | Mean local (s) | Mean compose (s) | Mean combined (s) | Max width | Mass width |
|---|---:|---:|---:|---:|---:|---:|
| interval | — | .767232376 | .020772524 | .788004900 | 4.1645478593e-9 | 6.2458385131e-9 |
| symbolic/32 | 32 | .751702014 | .074549888 | .826251902 | 4.1573790938e-9 | 6.2366013465e-9 |
| symbolic/64 | 64 | .771074334 | .117413360 | .888487693 | 4.1568436054e-9 | 6.2359836184e-9 |
| symbolic/128 | 128 | .784683862 | .200237778 | .984921640 | 4.1567840281e-9 | 6.2358912478e-9 |
| symbolic/256 | 256 | .758909157 | .342697194 | 1.101606350 | 4.1567488340e-9 | 6.2358423980e-9 |
| symbolic/512 | 512 | .760387197 | .604976286 | 1.365363483 | 4.1567175674e-9 | 6.2358068709e-9 |
| symbolic/4096 | 1420 | .768725942 | .919940333 | 1.688666275 | 4.1567175674e-9 | 6.2358068709e-9 |

| Policy | Combined min (s) | Combined max (s) | Combined MAD (s) |
|---|---:|---:|---:|
| interval | .779524247 | .795295909 | .006101364 |
| symbolic/32 | .809391503 | .841334083 | .013303962 |
| symbolic/64 | .881977166 | .895673706 | .005835042 |
| symbolic/128 | .967271544 | 1.011514872 | .008706961 |
| symbolic/256 | 1.098287618 | 1.107413972 | .000829843 |
| symbolic/512 | 1.361825586 | 1.370508744 | .001930534 |
| symbolic/4096 | 1.685867159 | 1.693194167 | .001070340 |

Combined overheads relative to interval: 4.85%, 12.75%, 24.99%,
39.80%, 73.27%, 114.30%. Full-budget mass width improvement
only .1606%, maximum coordinate width improvement .1880%.
Budget 32 recovers 92.08% of the observed full-budget mass width
improvement; 512 and 4096 agree at printed precision. The large
cap is not saturated at the endpoint. Thus increasing the budget
is not a promising remedy at this horizon. Composition costs
44.29x the interval cost at budget 4096; local stage times
remain similar. All configurations already satisfy the mass
width criterion by a wide margin. These are endpoint enclosure
widths, not actual errors or independent trajectory validation.
Contrast with CVDP where the symbolic improvement is materially
larger, but the problems, metrics and horizons differ.

Possible explanation: local componentwise certificates and
nonlinear/interval remainder contributions may dominate here.
This has not been measured. Test longer ROBE25-3 horizons with
interval and a small symbolic budget (32, optionally 128)
before deciding whether symbolic continuation is worthwhile
for the full problem. Inspect mass-direction support versus
coordinatewise support and local versus propagated errors
if the weak benefit persists. No algorithm or default change.


## 2026-12-05 — Sequential slab correction experiment

Integration d8bfaa3, same ROBE25-3 numerical configuration as
the preceding interval baseline (T=1/8, cap 1/32, tolerance
1e-10, graded residual order 3, defect order 5, compression on,
history growth 4). User-supplied Release measurements.
Three profile-off samples: local .759729264 s, compose
.019671908 s, combined .779401172 s, combined min/max
.770417883/.797310503, MAD .000057247. All runs completed,
178 steps, 284 patches, zero extra retries, verified yes,
min/mean/max h 1.5258789062e-5/7.0224719101e-4/1.953125e-3.
Mass width 5.9952369735e-9, maximum coordinate width
4.0035846860e-9. Relative to the immediately preceding
interval run: steps +1.71%, patches -.35%, local -.98%,
compose -5.30%, combined -1.09%, mass width -4.01%,
maximum width -3.87%. Combined timing ranges overlap,
so no robust speedup is established. The adaptive trajectory
changed; fewer steps were not achieved. The tighter endpoint
width is an enclosure improvement, not an actual-error estimate
or a fixed-initial-domain ablation of the certificate.

One profiled sample: local .779090791 s, compose .020158249 s,
combined .799249040 s, same counts and endpoint widths.
178 accepted and 40 rejected attempts (218 total), 364
accepted and 146 rejected reference slabs. Graded forcing
.261476996 s, refined reference .188280707 s, successful
certification .244215001 s, unsuccessful .062365751 s.
Defect .262033715 s (field composition .138631717,
preparation .013785674, linear product .020647368,
forcing .054870947, subtraction/range .033800033).
Residual Jacobian .015125295 s, semigroup .000513087 s,
correction/assembly .028551296 s, output compression
.015587954 s. Reference direct sections .042054424 s,
temporal assembly .036986379 s, coefficient recurrence
.061392001 s. Nested profile stages are not additive.
No per-rejection reason counters or sequential-only success
counts yet; do not infer which certificate was limiting
from aggregate attempts. Keep sequential certificate pending
functional validation. Next sweep the existing graded residual
and defect orders (3/4/5 and 5/8) at unchanged tolerance and
step cap before modifying candidate arithmetic; higher order
may permit longer steps but increase local cost.


## 2026-12-05 — Graded forcing and defect order sweep

Same d8bfaa3 ROBE25-3 interval settings as the sequential-correction
experiment except the graded/defect orders. Two complete sweeps,
three profile-off samples each, six samples per configuration.
All twelve groups completed T=1/8, zero extra retries, verified yes.
Counts and numerical widths agree at printed precision between
the two sweeps. Group mean times in seconds:

| Graded / defect | Steps | Patches | Local A | Compose A | Combined A | Local B | Compose B | Combined B | Combined mean (6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 / 5 | 178 | 284 | .788937494 | .020757536 | .809695031 | .761625707 | .019695629 | .781321336 | .795508184 |
| 3 / 8 | 124 | 286 | 1.021641387 | .021548126 | 1.043189514 | 1.017841333 | .021359777 | 1.039201110 | 1.041195312 |
| 4 / 5 | 157 | 259 | 1.075551421 | .019059402 | 1.094610823 | 1.093214818 | .019445512 | 1.112660330 | 1.103635577 |
| 4 / 8 | 116 | 261 | 1.322257858 | .019520568 | 1.341778427 | 1.348549140 | .019875205 | 1.368424345 | 1.355101386 |
| 5 / 5 | 146 | 249 | 1.461812201 | .017680250 | 1.479492451 | 1.514408409 | .018899835 | 1.533308245 | 1.506400348 |
| 5 / 8 | 118 | 229 | 1.714269150 | .016929779 | 1.731198929 | 1.754460848 | .017516567 | 1.771977415 | 1.751588172 |

| Graded / defect | Min h | Mean h | Max h | Maximum coordinate width | Mass width |
|---|---:|---:|---:|---:|---:|
| 3 / 5 | 1.5258789062e-5 | 7.0224719101e-4 | 1.953125e-3 | 4.0035846860e-9 | 5.9952369735e-9 |
| 3 / 8 | 1.5258789062e-5 | 1.0080645161e-3 | 1.953125e-3 | 8.9310945861e-9 | 1.3447390312e-8 |
| 4 / 5 | 3.0517578125e-5 | 7.9617834395e-4 | 1.953125e-3 | 3.7133055242e-9 | 5.5794989740e-9 |
| 4 / 8 | 3.0517578125e-5 | 1.0775862069e-3 | 1.953125e-3 | 9.0783925377e-9 | 1.3584046110e-8 |
| 5 / 5 | 6.1035156250e-5 | 8.5616438356e-4 | 1.953125e-3 | 3.1677149653e-9 | 4.7613263332e-9 |
| 5 / 8 | 6.1035156250e-5 | 1.0593220339e-3 | 1.953125e-3 | 6.4315486825e-9 | 9.7142706101e-9 |

All higher-order configurations are slower than 3/5. For 3/8,
steps decrease 30.34% but reference patches increase from 284 to
286, combined time increases 30.88% and mass width increases
124.30%. For 5/5, steps decrease 17.98%, patches decrease
12.32%, mass width decreases 20.58%, time increases 89.36%.
The 4/8 case has the fewest steps (116), the 5/8 case the fewest
patches (229). A higher defect order improves step acceptance
but does not ensure better final enclosure on a different
adaptive trajectory. Do not equate fewer external steps with
less local reference work. Keep 3/5 as the fastest measured
ROBE25-3 working setting, not a universal optimum. Consider
intermediate defect degrees 6/7 and the analogous CVDP test
where continuation dominates. For algorithmic improvement,
separate local reference/defect/correction failure reasons
and investigate cancellation before independent truncation
of the defect contributions. No algorithm or default change.


## 2026-12-05 — Intermediate defect orders

Same d8bfaa3 ROBE25-3 interval settings, graded residual order 3,
three profile-off samples per case. Both completed T=1/8,
zero extra retries, verified yes.

| Defect order | Steps | Patches | Mean local (s) | Mean compose (s) | Mean combined (s) | Max width | Mass width |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | 152 | 268 | .757679471 | .019421281 | .777100752 | 6.3123955368e-9 | 9.4719680988e-9 |
| 7 | 124 | 292 | .880493682 | .021211167 | .901704849 | 9.9101401529e-9 | 1.4923414171e-8 |

Combined min/max/MAD: order 6 .768531874/.793791469/.000447038 s;
order 7 .898022918/.906803503/.002265207 s. Both minimum steps
1.5258789062e-5, maximum 1.953125e-3; mean steps
8.2236842105e-4 and 1.0080645161e-3 respectively.

Order 6 has the lowest observed mean combined time in the order
sweep, but only 2.31% below the six-sample 3/5 mean, and .30%
below the earlier three-sample 3/5 mean; timing ranges overlap.
Relative to 3/5, steps decrease 14.61%, patches decrease 5.63%,
and mass width increases 57.99%. Order 7 has the same number
of steps as order 8 but more reference patches. Keep 3/5 as
the working accuracy/cost reference; order 6 is an alternative
if the wider enclosure is acceptable. No robust speedup from
raising defect degree has been established. The next structural
experiment should examine cancellation before independent
truncation in f(Y)-L*Y-p. No algorithm or default change.


## 2026-12-06 — Full-horizon ARCH evolver research baseline

User-reported run of ARCH's suite/nln/ROBE25.hpp with the
exponential graded integrator, T=40 and maximum step size 0.5
(explicitly confirmed by user). The preceding discussion specifies
the graded-only 3/5 compressed configuration: local tolerance
1e-10, spatial order 6, temporal slab order 8, maximum 4096
patches, default minimum step, graded residual order 3,
zero refinement iterations, defect order 5, compression on.
Exact run revision, build flags and remaining evolver settings
were not independently confirmed. This is the full Evolution
orbit run, not the standalone Integration benchmark; its reported
elapsed time includes the orbit computation, not just measured
local and composition stages. The cap is deliberately high so adaptive step certification,
rather than an artificially restrictive maximum, determines the
step sizes. This is a research baseline, not a run under the
original ARCH cap of 0.004. Keep 0.5 unchanged in comparisons.

| Instance | Integration steps | Reach size | Final mass width | Elapsed (s) |
|---|---:|---:|---:|---:|
| 1 | 1551 | 2454 | 1.42552e-6 | 7.477 |
| 2 | 7954 | 16102 | 2.92161e-6 | 50.047 |
| 3 | 18982 | 26628 | 1.87252e-6 | 86.032 |

All three reported final mass widths meet the 1e-5 criterion.
Total elapsed 143.556 s. One reported timing per instance;
no repeat-run timing distribution. Count accepted integration
steps using orbit.intermediate().size(), rather than reach size:
the validated continuous evolver adds one intermediate enclosure
per accepted step and one reach enclosure per internal slab.
With subdivisions, the step count is the aggregate across branches.
Do not interpret the aggregate as a single-path step count
without checking for branching. At cap 0.5 a single path needs
at least 80 steps; the observed counts suggest substantial scope
to improve step acceptance, but do not identify the limiting
certificate or establish that the cap is inactive everywhere.
Use this baseline to evaluate substantial algorithmic changes,
particularly vector-valued posterior correction, while retaining
short controlled benchmarks for development. A 30% reduction in
total runtime corresponds to 100.4892 s; this is a research
target, not a prediction. No algorithm or default change.


## 2026-12-06 — Componentwise differential comparison, short ROBE25-3

User-reported Release standalone run following b91149a (exact
run revision not independently established), unchanged short
ROBE25-3 interval settings: T=1/8, max step 1/32, tolerance
1e-10, graded-only order 3, defect order 5, compression on,
history growth 4, three samples, profile off.

| Certificate | Steps | Patches | Mean local (s) | Mean compose (s) | Mean combined (s) | Max width | Mass width |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scalar global/sequential | 178 | 284 | .759729264 | .019671908 | .779401172 | 4.0035846860e-9 | 5.9952369735e-9 |
| Scalar plus vector comparison | 86 | 190 | .501855432 | .012012109 | .513867542 | 3.3153421397e-9 | 3.5554011957e-9 |

All three new runs reached the horizon, zero extra retries,
verified yes. Min/mean/max h 1.5258789062e-5/1.4534883721e-3/
7.8125e-3. Combined min/max/MAD .506044375/.527323497/
.002190378 s. Local min/max/MAD .494241167/.514979040/
.002104923 s; compose .011803208/.012344457/.000085455 s.
Relative reductions: 51.69, 33.10, 33.94, 38.94, 34.07, 17.19, 40.70 percent in table metric order.
Maximum observed step is four times the scalar maximum.
All printed time checkpoints through accepted step 64 coincide
with the scalar baseline (T=.00891113 at step 64); the remaining
horizon requires 22 versus 114 accepted steps. This suggests
that the largest benefit occurs after the initial transient,
not that the new certificate improves every initial domain.
The 34% combined time reduction exceeds the 30% research target on
this short benchmark, with improved endpoint enclosure widths.
The timing ranges do not overlap. This is not a fixed-domain
ablation or evidence of preserved mass correlations.
Next obtain the profile-enabled sample, confirm regression
tests, then compare full ARCH evolver runs with cap 0.5 and
unchanged settings. Do not propagate dependencies before the
user confirms upstream validation. No algorithm or default change.


### Profile-enabled comparison

One additional sample, same numerical configuration, identical step
and patch counts and endpoint widths. Local .519502831 s,
compose .012300541 s, combined .531803372 s (33.46% below
the scalar/sequential profiled .799249040 s). Accepted/rejected
attempts 86/21 versus 178/40; accepted/rejected reference
slabs 249/142 versus 364/146. Graded forcing .130762504 s,
refined reference .144096753 s, successful/unsuccessful
certification .178794371/.051987209 s. Polynomial defect
.189356758 s; field composition .104028245 s, preparation
.009475707 s, linear product .014069751 s, forcing patch
.038257448 s, subtraction/range .023326700 s. Residual Jacobian
.010422829 s, scalar semigroup .000345087 s, correction/assembly
.018381549 s, compression .010026793 s. Vector comparison slab
certified 218 calls/.010720617 s, uncertified 21 calls/.001302251 s:
239 calls, 91.21% certified, total .012022868 s (2.31% of local
time), approximately 50.3 microseconds per evaluation. Reference
matrix phi .030365866 s (316 calls), direct sections .039328771 s,
temporal assembly .025554492 s, recurrence .048131296 s.
Inclusive profile rows must not be added indiscriminately.
The comparison counters are slab-level outcomes, not counts of
steps accepted exclusively by the vector proof. Once a comparison
slab fails, subsequent slabs of that candidate need not evaluate it.
The new certificate's computational overhead is small relative to
the saved forcing and reference work on this case. All GitHub
workflows (Ubuntu, macOS, Windows, Coverage, Sanitizers) on b91149a
were observed completed successfully. Full-horizon ARCH performance
and the user validation/propagation gate remain outstanding.


## 2026-12-06 — Full-horizon ARCH comparison after vector correction

After the authorized propagation through Evolution 71e75d6,
Reasoning 3e3f854, Ariadne 680f936 and ARCH 7b8fed3,
the user reported the following full-horizon ROBE25 measurements.
The comparison assumes the previously agreed unchanged local
configuration: graded-only residual order 3, defect order 5,
compression on, tolerance 1e-10, T=40, maximum step 0.5.
The exact local build revision and remaining settings were not
independently inspected. Each timing is one reported observation.

| Instance | Certificate | Steps | Reach | Elapsed (s) | Final mass width |
|---|---|---:|---:|---:|---:|
| 1 | Scalar/sequential | 1551 | 2454 | 7.477 | 1.42552e-6 |
| 1 | Scalar plus vector | 955 | 1896 | 5.322 | 6.61096e-7 |
| 2 | Scalar/sequential | 7954 | 16102 | 50.047 | 2.92161e-6 |
| 2 | Scalar plus vector | 1573 | 8456 | 19.563 | 2.84912e-7 |
| 3 | Scalar/sequential | 18982 | 26628 | 86.032 | 1.87252e-6 |
| 3 | Scalar plus vector | 2226 | 15397 | 35.471 | 2.03637e-7 |

| Instance | Step reduction | Reach reduction | Time reduction | Mass width reduction | Speedup |
|---|---:|---:|---:|---:|---:|
| 1 | 38.43% | 22.74% | 28.82% | 53.62% | 1.405x |
| 2 | 80.22% | 47.48% | 60.91% | 90.25% | 2.558x |
| 3 | 88.27% | 42.18% | 58.77% | 89.12% | 2.425x |
| Total | 83.31% | 43.01% | 57.96% | n/a | 2.379x |

Totals: steps 28487 -> 4754, reach 45184 -> 25749, elapsed
143.556 -> 60.356 s. All three final mass widths meet 1e-5.
The time reduction exceeds the 30% aggregate research target.
Reach per accepted step increases from 1.58/2.02/1.40 to
1.99/5.38/6.92, respectively. Elapsed time per accepted step
increases from 4.82/6.29/4.53 ms to 5.57/12.44/15.93 ms.
Thus longer adaptive steps entail more internal reference slabs;
reach count falls less dramatically than accepted-step count.
These are aggregate observations, not a local cost ablation.
For the next diagnostic, examine the reference slab construction,
defect and evolution composition costs under longer accepted steps
without re-tuning the maximum step. No full-horizon profile was
provided. The smaller terminal mass widths do not establish that
mass enclosure width decreases monotonically over time or that
correlations are preserved. Compare time-resolved mass widths
and investigate conservation-aware or correlated error geometry
separately. No algorithm or default change; do not propagate
this journal-only commit solely to repeat the measurement.


## 2026-12-06 — Directional error diagnostics before correlated correction

The ARCH-COMP26 nonlinear category report, Table 2
(doi:10.29007/f5l7, July 3 2026), records JuliaReach ROBE25 mass
widths 1.5e-8, 1.1e-9, 6.5e-10 and steps 33430, 170575, 320181.
The current Ariadne research widths are still about 44, 259 and
313 times larger, respectively. JuliaReach uses TMJets21b with
instance-specific temporal orders and adaptive absolute tolerances
(also changed during some trajectories), so this is not a
controlled comparison of remainder geometry. Reported run times
on different machines do not establish a hardware-normalized speedup.

The mass plot on the narrowed vertical interval
[0.999996, 1.000004] still shows widening in the new full-horizon
ROBE25 run. Conservation makes mass a neutral direction, not a
contractive one. Previously, symbolic continuation of the scalar
certificate gave only a small mass-width improvement in the short
ROBE25 case. That observation does not establish that the same is
true with the new componentwise local certificate.

Add an opt-in standalone benchmark observation, --mass-diagnostics
0/1/2 (off / power-of-two and final accepted steps / every accepted
step). Preserve all solver inputs, actual tube and endpoint maps,
controller settings and continuation operations. For the accepted
local endpoint polynomial P and its native component radii E_i,
report:

- previous_width: incoming carried mass enclosure width at the probe;
- local_box_width: 2*sum_i E_i, the independent local endpoint
  error-box width in direction (1,1,1);
- local_polynomial_drift: outward absolute upper bound on
  sum_i(P_i(x)-x_i), over the complete local physical domain,
  with the original error radii removed from a diagnostic copy;
- propagated_polynomial_width: mass width obtained by composing
  that point polynomial with the unchanged previous state using the
  same interval or symbolic policy; this polynomial-only composition
  is not a certified ODE step and is never carried;
- actual_width: mass width of the normal certified composed endpoint;
- cumulative_local_box_width: upward arithmetic sum of
  local_box_width over accepted steps (not a rigorous global error
  bound; subsequent propagation may amplify, damp or correlate it).

All diagnostics are outside the measured local/compose stage timers;
disable diagnostics for clean performance measurements. Recomposition
can add substantial overhead to wall time. Neither differences of
these upper bounds nor their arithmetic sums constitute an exact
decomposition of the true numerical error. No invariant is fed to
the solver, no projection or correction is applied. Distinguish the
local polynomial drift from the width of the actual state remainder.

First run the short ROBE25-3 interval and symbolic/128 cases at
unchanged tolerance, orders, horizon 1/8 and cap 1/32, then extend
to horizon 1 (same settings). Use --policy all --generator-budget
128 --mass-diagnostics 1 --trajectory-samples 1 --profile 0.
The intent is to decide whether to prioritize a correlation-aware
local defect enclosure (fresh error injection) or cross-step
remainder propagation. A generic method should not hard-code
Robertson's invariant. No solver, Function, Geometry, Evolution or
ARCH changes, no compilation or test execution by the assistant.


### First directional-diagnostic results, vector certificate, ROBE25-3

User-reported diagnostic run, T=1/8, cap 1/32, tolerance 1e-10,
graded-only 3/5 with compression, history growth 4, one measured
sample per policy, profile off, mass diagnostics 1. Both reached
the horizon with 86 accepted steps, 190 patches, zero extra
retries, verified yes.

| Policy | Local (s) | Compose (s) | Combined (s) | Max width | Mass width | Cumulative local box width |
|---|---:|---:|---:|---:|---:|---:|
| Interval | .516123828 | .012295797 | .528419625 | 3.3153421397e-9 | 3.5554011957e-9 | 3.4480563601e-9 |
| Symbolic/128 | .497747707 | .120407120 | .618154827 | 3.3067663191e-9 | 3.4460185816e-9 | 3.4480435693e-9 |

Symbolic final generator count 128; mass width improves 3.08%,
combined measured time increases 16.98%, composition cost is
9.79x. Single timings are indicative, not a timing distribution.
Checkpoint diagnostics for the interval trajectory:

| Step | T | Local box width | Polynomial drift bound | Previous width | Propagated polynomial width | Actual width | Cumulative local box width |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.5258789062e-5 | 1.4124789382e-11 | 1.1871967383e-15 | 0 | 2.2204460493e-16 | 1.4125034475e-11 | 1.4124789382e-11 |
| 2 | 3.0517578125e-5 | 1.4023930488e-11 | 1.1038243040e-14 | 1.4125034475e-11 | 1.4103940238e-11 | 2.8127944418e-11 | 2.8148719871e-11 |
| 4 | 6.1035156250e-5 | 1.3405997195e-11 | 7.2481904777e-14 | 4.1840642062e-11 | 4.1696868180e-11 | 5.5102922225e-11 | 5.5337657072e-11 |
| 8 | 1.2207031250e-4 | 1.0141572331e-11 | 1.2076437814e-14 | 9.0760510219e-11 | 9.0737306557e-11 | 1.0087897184e-10 | 1.0118588283e-10 |
| 16 | 3.3569335938e-4 | 8.3557082459e-11 | 3.6503826223e-14 | 5.9470517400e-10 | 5.9463400870e-10 | 6.7819128091e-10 | 6.7887014270e-10 |
| 32 | 8.2397460938e-4 | 2.9026346248e-11 | 1.6336191185e-15 | 2.1405975881e-9 | 2.1405953676e-9 | 2.1696219266e-9 | 2.1716807313e-9 |
| 64 | 8.9111328125e-3 | 1.2948423013e-12 | 8.2580924395e-14 | 2.8535129815e-9 | 2.8536439878e-9 | 2.8549390629e-9 | 2.8569092155e-9 |
| 86 | .125 | 7.9108459819e-13 | 1.3189654140e-13 | 3.5544908128e-9 | 3.5546101618e-9 | 3.5554011957e-9 | 3.4480563601e-9 |

The symbolic checkpoint widths are almost identical through step
64; at step 86 previous width 3.4451147490e-9, polynomial-only
propagated width 3.4452288800e-9, local box width 7.8952068264e-13,
polynomial drift bound 1.3164271760e-13. Cumulative local injection
is nearly identical for both policies and has magnitude comparable
to the final certified widths. This is diagnostic evidence, not an
exact additive error decomposition or an upper bound on global
error. The local point polynomial drift bound is much smaller than
the fresh error-box width in the initial transient (first step
width/drift ratio approximately 11900). The dominant opportunity
appears to be certifying the newly injected error in correlated
directions, rather than only propagating existing generators more
accurately. Do not equate polynomial conservation with certified
conservation of the complete map.

Investigate directional local defect certificates with a fixed,
rigorously invertible change of state/error coordinates, retaining
a sound bound for the full state and a common representation that
preserves the resulting correlations through composition. A
candidate direction inferred numerically from the dynamics is
not an exact invariant unless independently proved; otherwise
its defect and coupling must be bounded by validated arithmetic.
No hard-coded Robertson invariant, artificial mass projection,
or relaxed tolerance. Compare on a shared local domain before
making any global solver or representation changes. Horizon 1
remains a possible confirmation experiment, not yet measured.
No algorithm/default/dependency changes.


### Independent directional-certificate experiment

Add --directional-diagnostics 0/1/2 (off / checkpoint reporting /
every-step reporting). For an autonomous run, choose a fixed row
from the first accepted step's midpoint reach-box Jacobian; print
the weights. On every subsequent accepted step independently
certify its directional polynomial errors using the validated
tube and projected field integration (see the exponential design
journal). Report the maximum bound on |l*f| over its slabs,
endpoint independent-box support width, improved directional
width, upward sums of these two widths and number of successful
diagnostic certificates. Sums are local injection indicators,
not certified global widths. An unsupported certificate is
reported unavailable; do not treat an omitted step as zero.
No directional result is fed back to the solver, carried state
or acceptance decision; all work is outside the measured stages.
Use --instance 3 --integrator exponential-graded --policy interval
--horizon 1/8 --max-step 1/32 --graded-candidates graded-only
--graded-order 3 --defect-order 5 --compress-output 1
--trajectory-samples 1 --mass-diagnostics 1 --directional-diagnostics 1
--profile 0. Check the discovered direction, derivative bound,
certificate coverage, and the ratio of summed local widths.
Do not infer a better global mass enclosure until a representation
preserving the new constraint is implemented. No algorithm,
controller, default or downstream dependency change.


## 2026-12-06 — ARCH tolerance sensitivity with vector correction

User-reported full-horizon ARCH ROBE25 runs at step maximum errors
1e-11, 1e-12 and 1e-13, compared with the earlier 1e-10 baseline.
Assume unchanged agreed settings (T=40, maximum step 0.5,
graded-only 3/5 with compression); the exact local source and
build flags were not independently inspected. Each elapsed time is
one observation. Orbit computations finished; plotting was
interrupted afterwards, so plotting times are not included.

| Tolerance | Instance | Steps | Reach | Elapsed (s) | Final mass width |
|---:|---:|---:|---:|---:|---:|
| 1e-10 | 1 | 955 | 1896 | 5.322 | 6.61096e-7 |
| 1e-10 | 2 | 1573 | 8456 | 19.563 | 2.84912e-7 |
| 1e-10 | 3 | 2226 | 15397 | 35.471 | 2.03637e-7 |
| 1e-11 | 1 | 1594 | 2692 | 7.702 | 3.8123e-7 |
| 1e-11 | 2 | 1976 | 9080 | 21.001 | 2.88623e-8 |
| 1e-11 | 3 | 2257 | 15772 | 36.262 | 2.04642e-8 |
| 1e-12 | 1 | 2268 | 3185 | 9.527 | 1.26835e-7 |
| 1e-12 | 2 | 2837 | 11643 | 26.513 | 4.18335e-9 |
| 1e-12 | 3 | 3139 | 17885 | 33.409 | 1.76804e-9 |
| 1e-13 | 1 | 3738 | 4208 | 13.265 | 3.3555e-8 |
| 1e-13 | 2 | 10460 | 18606 | 45.022 | 4.86098e-9 |
| 1e-13 | 3 | 42159 | 42716 | 129.835 | 1.54816e-9 |

| Tolerance | Total steps | Total reach | Total time (s) | Time relative to 1e-10 |
|---:|---:|---:|---:|---:|
| 1e-10 | 4754 | 25749 | 60.356 | 1.0000 |
| 1e-11 | 5827 | 27544 | 64.965 | 1.0764 |
| 1e-12 | 8244 | 32713 | 69.449 | 1.1507 |
| 1e-13 | 56357 | 65530 | 188.122 | 3.1169 |

All reported final widths are below 1e-5. At 1e-12 the
mass widths improve by factors 5.21, 68.11 and 115.18 with
only 15.07% aggregate measured time overhead. The 1e-12
instance-3 timing is lower than the 1e-10 timing in this
single observation; do not infer a robust speedup without repeats.
At 1e-13 relative to 1e-12, instance 2 costs 1.70x time and
3.69x steps but has 16.20% wider mass. Instance 3 costs 3.89x
time and 13.43x steps for only 12.44% narrower mass. Reach per
step for instance 3 falls from 5.70 to 1.013, indicating a
different accepted-step regime. Instance 1 still improves
width by 3.78x at 39.24% additional measured time.

The 1e-12 setting is attractive as an accuracy-oriented common
configuration; 1e-10 remains the controlled research baseline.
Do not infer a unique cause of the tight-tolerance regime from
these aggregate results (roundoff, reference construction,
defect validation, output error budget and evolution
reconditioning may all matter). Continue the independent
directional certificate experiment at the original 1e-10
settings to isolate the algorithmic contribution. No solver
defaults or downstream dependency changes.


### Directional certificate results at T=1/8 and T=1

User-reported runs of 37262b6, DP, tolerance 1e-10, cap 1/32,
graded-only 3/5, output compression, interval continuation,
history growth 4, diagnostics both enabled, one measured sample.
The candidate selector returned exactly (1,1,1) as printed.
Every accepted step had a successful independent directional
certificate; no invariant was supplied to the algorithm.

| T | Steps | Patches | Local (s) | Compose (s) | Combined (s) | Actual mass width | Sum local box widths | Sum local directional widths | Reduction |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| .125 | 86 | 190 | .517779083 | .012236705 | .530015788 | 3.5554011957e-9 | 3.4480563601e-9 | 1.1024366957e-11 | 312.77x |
| 1 | 204 | 997 | 2.354900746 | .060795330 | 2.415696076 | 1.5456162905e-8 | 1.3772912682e-8 | 4.2675868336e-11 | 322.73x |

Both verified yes, zero extra retries. Max state widths
3.3153421397e-9 and 1.1855148419e-8 respectively. Diagnostic
cost is excluded from the measured stages, so these timings
do not establish the cost of a production directional solver.

| T run | Step | Time | Projected derivative bound | Local box width | Local directional width | Sum box width | Sum directional width |
|---:|---:|---:|---:|---:|---:|---:|---:|
| both | 1 | 1.5258789062e-5 | 3.0528119217e-16 | 1.4124789382e-11 | 2.3744021279e-15 | 1.4124789382e-11 | 2.3744021279e-15 |
| both | 2 | 3.0517578125e-5 | 3.2062741905e-16 | 1.4023930488e-11 | 2.2076495864e-14 | 2.8148719871e-11 | 2.4450897992e-14 |
| both | 4 | 6.1035156250e-5 | 3.0426891817e-16 | 1.3405997195e-11 | 1.4496381884e-13 | 5.5337657072e-11 | 2.4091301694e-13 |
| both | 8 | 1.2207031250e-4 | 3.1757712018e-16 | 1.0141572331e-11 | 2.4152884472e-14 | 1.0118588283e-10 | 3.1715268596e-13 |
| both | 16 | 3.3569335938e-4 | 3.0558900728e-16 | 8.3557082459e-11 | 7.3007671098e-14 | 6.7887014270e-10 | 6.9916135848e-13 |
| both | 32 | 8.2397460938e-4 | 4.9063878532e-16 | 2.9026346248e-11 | 3.2672681832e-15 | 2.1716807313e-9 | 2.1024474276e-12 |
| both | 64 | 8.9111328125e-3 | 3.4365866568e-16 | 1.2948423013e-12 | 1.6516257421e-13 | 2.8569092155e-9 | 4.2611828159e-12 |
| .125 | 86 | .125 | 4.9321311566e-16 | 7.9108459819e-13 | 2.6379543073e-13 | 3.4480563601e-9 | 1.1024366957e-11 |
| 1 | 128 | .41125488281 | 4.4062037632e-16 | 2.5857527690e-11 | 3.2417940686e-13 | 5.6969243583e-9 | 2.3274048842e-11 |
| 1 | 204 | 1 | 3.7188960540e-16 | 2.5500101259e-12 | 1.1619303720e-13 | 1.3772912682e-8 | 4.2675868336e-11 |

The roughly 313x and 323x reductions concern the summed
local injection indicators, not global mass width. The actual
carried state still uses ordinary interval composition.
At the first step, the ratio of box to directional width
is 5948.78x. The projected derivative bound at reported
checkpoints is near machine precision, whereas the polynomial
drift is typically much larger. This suggests an additional
opportunity to avoid drift of the numerical polynomial in the
selected coordinate. Do not equate an approximate left-null
row with an exact conserved quantity.

Next investigate a fixed invertible chart with one row l,
using a unit pivot of the normalized dyadic candidate and
retaining the other coordinate rows. The inverse then uses
only exact dyadic coefficients. Retain the directional
coordinate in the carried representation, not a physical
componentwise box of the inverse image. Besides projecting
the certified polynomial with its directional radius, a
separate sound coordinate update is the previous directional
coordinate plus the independently validated integral of l*f
on the accepted tube. This can avoid charging the polynomial
drift to that coordinate. It is not a projection onto a
presumed invariant. Compare alternative coordinate updates
and account for their validated arithmetic errors, full-state
enclosure, reach and endpoint, original-domain dependence,
and composition/reduction overhead. No assumption of exact
zero derivative and no global width prediction based on
the sum of local radii. Prototype remains autonomous DP.
CI for 37262b6 was still running when inspected; user runs
confirm successful local benchmark execution, not the
complete test suite. No further algorithm changes here.


### Fixed-chart end-to-end continuation experiment

Add --policy directional and --policy interval-directional
(the latter compares the ordinary baseline and chart).
Existing --policy all retains its interval and symbolic meaning.
The selected chart is fixed across all steps; the native
chart endpoint, not its inverse physical box, is carried.
Compute mass as a linear functional of the chart through its
inverse matrix, while reporting state component widths in
physical coordinates. Use the same solver, adaptive controller,
tolerance and original-domain map. The production chart's
candidate selection, integral certificate, physical composition,
chart conversion and every reach/endpoint update are included
in the compose timing; inverse materialization for the local
domain is included in local timing. Diagnostic prints and
optional additional mass inspection remain outside timing.
Use --directional-diagnostics 1 to report the integral and
actual carried mass width; do not enable --mass-diagnostics
for the performance comparison (its polynomial-only
comparison deliberately materializes the chart). The certificate
is evaluated even with diagnostics off when using the chart.

Run instance 3, exponential-graded, policy interval-directional,
horizon 1/8 and then 1, cap 1/32, graded-only 3/5, compression
on, three trajectory samples, profile off, directional diagnostics
1. Compare actual certified widths and time, not just local
injection indicators. Inspect all statuses and step counts.
No full-horizon ARCH integration or test execution by assistant.


### Intra-step investigation closed

The two experimental commits 962e6e8 and 5a26afb have been
evaluated on ROBE25 and CVDP. The redundant-coordinate
certificate improves 155 physical output maps during the
short profiled trajectory but increases the final mass width
from 3.5554011957e-9 to 4.1826498931e-9 (T=1/8) and from
1.5456162905e-8 to 2.0167441495e-8 (T=1). See the design
journal for complete timing, slab and CVDP data. Both
experiments are retained in the branch history only. Restore
the ordinary vector correction before evaluating fixed-chart
continuation. The experimental chart is not an Evolution-ready
FunctionPatch and its explicit observable is used only in the
standalone benchmark. The first verification must include
physical state widths, steps, timing and actual mass width,
not only the sum of local directional injection indicators.
