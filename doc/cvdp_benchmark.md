# Coupled van der Pol benchmark (CVDP)

Source: [ARCH suite/nln/CVDP23.hpp](https://github.com/ariadne-cps/arch/blob/24e923754fe29f6675b22027a10d356dbc89d0ae/suite/nln/CVDP23.hpp).
This is a fixed-parameter variant, not the original ARCH competition
configuration (which uses mu=1 and a constant state b in [1,3]).

## Problem

Physical coordinate order (x1,y1,x2,y2), b=1 and mu=2:

- x1' = y1
- y1' = 2(1-x1^2)y1 + (x2-x1) - x1
- x2' = y2
- y2' = 2(1-x2^2)y2 - (x2-x1) - x2

The independent initial box is [1.25,1.55] x [2.35,2.45] for
each oscillator, with decimal endpoints rounded outward to DP
dyadics. A four-dimensional identity Taylor patch represents the
entire box. No additional state or uncertain parameter for b.
The default horizon is 7, maximum step the DP dyadic rounded down
from 0.02, and local tolerance 1e-7, matching the ARCH settings.
The common endpoint and tube model error cap applies to all methods.
No subdivisions, restart, or evolver-specific spatial-error or
enclosure-radius policies. No safety specification is checked.
Thus this is a numerical integration comparison, not a reproduction
of the ARCH evolver run.

## Methods and metrics

The benchmark follows the adaptive ROBE25 harness, with conventional
graded series, preconditioned graded series (physical local flow via
the standard adapter, not the separate carried QR-state interface),
graded Picard (degree 8), posterior Taylor (6/6), and graded and
interpolated exponential methods (6/8). Interval and symbolic
remainder continuation use the original initial box throughout.
The existing exponential internal profiling is available. The
permanent Function cutoff is used automatically where eligible.

Report accepted steps, patches, common extra retries, min/mean/max
duration, cumulative local and composition time, four endpoint
intervals, maximum endpoint width, maximum accepted local endpoint
or reach-model remainder, and final endpoint uniform remainder
(materialized symbolic generators for the symbolic policy).
The endpoint width describes the entire uncertain set, not just
numerical error. The remainder is an enclosure radius, not an
independent measurement of the actual solution error. No conservation
invariant, point probe or safety verification. Error reporting and
progress output are outside the timed local and composition stages.

## Initial run

```sh
./benchmarks/benchmark_CVDP --integrator graded-series --policy interval --horizon 1/8 --trajectory-samples 1 --progress 1
./benchmarks/benchmark_CVDP --integrator exponential-graded --policy interval --horizon 1/8 --graded-candidates graded-only --defect-order 5 --trajectory-samples 1 --profile 1 --progress 1
```

Extend to horizon 7 and both policies after checking short runs.
Use --max-step for a dyadic fraction if overriding the default cap,
--max-steps to bound accepted steps, and --progress 1 for checkpoints.
The step limit does not bound work within a single native attempt.
Record measurements here; no measurements yet.


## 2026-12-05 — First interval-policy comparison

Integration 8ab79c8, Function bb86c0f, user-run log at 08:18 UTC.
DP, b=1, mu=2, full initial box, T=1/8, cap 0.02 rounded down,
tolerance 1e-7, history growth 4, one measured sample per method,
profiling off, exponential graded residual order 3, graded-only,
defect order 5.

| Method | Local (s) | Compose (s) | Total (s) | Steps | Max local error | Endpoint remainder | Max width |
|---|---:|---:|---:|---:|---:|---:|---:|
| graded-series | 2.377805206 | .489818708 | 2.867623914 | 21 | 9.9842447429e-8 | 1.7536257018e-6 | .52544282831 |
| preconditioned-series | .317031165 | .666998500 | .984029665 | 29 | 2.3422988344e-8 | 2.6357399848e-7 | .52543985792 |
| exponential-graded-3 | 15.043223747 | 5.760786669 | 20.804010416 | 26 | 4.5213983263e-8 | 1.6393788921e-6 | .52544263558 |

All reach T, one patch per step, zero outer common-tolerance retries.
Min/mean/max h: series .003125/.0059523809524/.0075;
preconditioned .00375/.0043103448276/.005625;
exponential 1.9081958236e-17/.0048076923077/.005.
The exponential minimum is the last exact-clock closing step,
not evidence of an unstable adaptive reduction. Its first 25
steps have duration approximately .005.

Preconditioned series is 2.91x faster overall and 7.50x faster
locally than conventional series, with a 6.65x smaller final uniform
remainder. Exponential is 21.14x slower than preconditioned and
7.25x slower than conventional series; its final remainder is
6.22x larger than preconditioned. Average total cost per accepted
step (including failed attempts and closing step) is 136.55,
33.93, 800.15 ms respectively. The exponential composition cost
alone exceeds both other methods' total costs. The endpoint widths
are dominated by initial uncertainty and do not measure numerical
error. Single-sample timings are provisional, and smaller remainder
does not by itself prove a smaller actual error.

Use preconditioned and conventional series as references. Before
changing the exponential algorithm, run the same short CVDP case
with exponential profiling on to attribute local cost. Investigate
composition cost and polynomial term counts separately from the
local reference/forcing bottleneck already identified on ROBE25.
Do not infer the cause of the CVDP cost from dimensionality alone.
A short run with an exact dyadic cap (e.g. 1/64) can avoid the
non-dyadic ARCH cap's tiny closing step but is a different setting;
keep this baseline intact. No need yet to extend to T=7 or introduce
safety checks. No algorithm changes in this entry.


## 2026-12-05 — Exponential internal profile

Same numerical revisions and CVDP configuration as the first baseline,
one sample, profile on. Local 14.302706831 s, compose 5.500881999 s,
combined 19.803588830 s. 26 steps/patches, zero extra retries,
identical printed endpoint bounds, width .52544263558, max local
error 4.5213983263e-8, final remainder 1.6393788921e-6.

| Inclusive stage | Calls | Seconds |
|---|---:|---:|
| attempt accepted | 26 | 11.597685709 |
| attempt rejected | 6 | 2.703814082 |
| linearization | 32 | .001278670 |
| graded forcing | 32 | .055032377 |
| refined reference | 32 | .170095083 |
| refined certification successful | 26 | 11.418672667 |
| refined certification unsuccessful | 6 | 2.656001124 |
| matrix phi functions | 32 | .003709252 |
| polynomial slab accepted | 32 | .144448584 |
| residual Jacobian and domain | 32 | .003053462 |
| polynomial defect | 32 | 14.062635203 |
| semigroup convolution | 32 | .000102084 |
| correction and patch assembly | 32 | .008767209 |
| defect point polynomial preparation | 32 | .002801417 |
| defect field composition | 32 | 13.978034750 |
| defect linear matrix product | 32 | .060101670 |
| defect forcing patch | 32 | .009561584 |
| defect subtraction and range | 32 | .012095038 |

Field composition is 97.73% of local time and 70.58% of total.
Global composition accounts for 27.78% of total. Reference
construction is only 1.19% local and .86% total. The lower
profile-on timing is not evidence that profiling accelerates
the computation; both are single samples. Six native rejected
attempts are distinct from zero outer retries.

Source review (Function bb86c0f, Integration f856b14):
the dense mixed-radix accumulator currently chooses eligibility
using (max(seed_degree,x_degree+y_degree)+1)^argument_size
against a 2^20 slot cap BEFORE building the early-tail plan.
CVDP has five space-time variables, ROBE25 four. CVDP exceeds
the cap at max degree 16 (17^5=1,419,857). The sparse fallback
generates all pairs, sorts, aggregates and sweeps, without early
cutoff. In certify_reference, point_polynomial clears native
remainder and set_properties installs the degree-5 sweeper;
TaylorModel::set_properties only assigns the sweeper, so the
input expansion is not necessarily degree five. This is a
specific hypothesis for the cost, not a measured dispatch count.

Next inspect actual term/degree and dispatch behavior, preferably
a bounded targeted experiment rather than reintroducing permanent
Function profiling. Investigate applying the certified cutoff
before workspace selection, using a rank over retained indices
only (or a compact total-degree rank). Preserve full input norms,
retained accumulation order, seed and omitted-tail accounting,
late sweep, nonfinite and lookup fallback, and unaffected paths.
A premature operand sweep is not an equivalent numerical
transformation and should not be silently substituted. Add exact
multivariate tests including previously sparse high-degree
five-variable inputs. Reassess both CVDP and ROBE25 after any
general kernel change. Keep reference construction optimization
as a separate ROBE25-specific opportunity; do not assume one
bottleneck applies universally. No code change in this entry.

## 2026-12-05 — Retained-degree workspace extension

Function 668068c and b408c62 extend the certified early cutoff
to products whose full rank space exceeds the dense slot limit
but whose retained rank space fits. The existing limit is unchanged.
Eligibility and tail planning precede final workspace selection.
The retained radix is D+1; operand indices above D are not ranked,
and cannot participate in any retained pair. Seed omission and
full input-remainder charges remain certified. The original sparse
fallback is preserved when the retained space is too large or the
tail plan is unavailable. No instrumentation is reintroduced.

Independent Dyadic residual tests use exponent tuples and exercise
five-variable products, full degree 16 with a degree-two cutoff,
threshold sweeping, seeded collisions, nonzero input errors, both
operand orders, degree zero and unchanged sparse fallback. The
zero-degree test's expected remainder was corrected to 18.439453125:
15 omitted unit products, 49/16 seed coefficient norm, and
4/32+4/16+1/512 input-error charge, with zero initial seed remainder.
No kernel modification in the test correction.

Pin Function b408c62. Repeat the existing profile-off CVDP baseline
and, if useful, its profile-on counterpart. Also repeat ROBE25-3
exponential graded defect orders 5 and 14 with the original 1/32
cap and tolerance 1e-10. Do not change horizons, candidate policy,
step strategy or remainder policy during the comparison.
The change addresses a plausible dispatch limitation, not yet
a measured CVDP speedup. Compare local and compose times,
accepted steps, widths and remainders before adopting further
changes. No Integration algorithm or benchmark changes here.

## 2026-12-05 — Retained-degree workspace benchmark result

Integration 2cdc8fe, Function b408c62. Same CVDP baseline
configuration, one measured sample, profile off.

| Metric | Original cutoff (bb86c0f) | Retained-degree workspace (b408c62) |
|---|---:|---:|
| Local (s) | 15.043223747 | .359560131 |
| Compose (s) | 5.760786669 | 5.613564083 |
| Total (s) | 20.804010416 | 5.973124214 |
| Steps / patches | 26 / 26 | 26 / 26 |
| Extra retries | 0 | 0 |
| Max local error | 4.5213983263e-8 | 4.9036387317e-8 |
| Endpoint remainder | 1.6393788921e-6 | 1.7594819280e-6 |
| Max width | .52544263558 | .52544287578 |

Same horizon and printed step checkpoints, including final exact
clock closing step 1.9081958236e-17. Both meet local tolerance.
Local speedup 41.84x, total speedup 3.48x. Local reduction
97.61%, total reduction 71.29%. The larger tail charge is
consistent with conservative early truncation; remainder rises
7.33%, max local error 8.45%. No independent actual-error oracle.
Single samples, no estimate of timing variability.

The workspace extension is retained. The result strongly supports
the prior dispatch hypothesis, without measuring actual dispatch
counts. Global composition is now 93.98% of total. Local cost
.35956 s is close to preconditioned series .31703 s, but global
compose cost is 8.42x its .66700 s. Overall exponential remains
6.07x slower than the preconditioned reference. Even eliminating
local cost entirely would leave a large gap.

Next investigate global continuation: actual operand degrees,
term counts, sweeper policies, and costs of reach versus endpoint
composition. The latter must preserve the independent endpoint.
Do not reduce polynomial orders or change the error policy
silently. A profile-on repeat can confirm the new local distribution,
but global composition is the priority. Keep ROBE25 regression
checks and the separate ROBE25 reference construction opportunity.

## 2026-12-05 — Diagnose global composition without changing arithmetic

Source review: ordinary continuation constructs the lifted inner
arguments (including local time for each reach patch), calls
compose(outer, arguments), obtains a range, and separately
composes the independent endpoint. Function's native scaled
patch composition unscales the inner models to the outer domain;
vector Taylor composition calls scalar Horner evaluation for
each output, then adds the corresponding outer error. The
polynomial size and sweeper of the actual operands matter, not
just the requested integrator orders. The exponential's corrected
reference preserves the native polynomial and sweeper.

Add temporary opt-in ordinary-continuation diagnostics in
Integration, exposed only by benchmark_CVDP --composition-profile 1
with --policy interval. Measure argument preparation, composition
and range separately for reach and endpoint, using the actual
production calls, and aggregate observed scalar argument counts,
total degrees, term counts and actual sweeper representations
for the outer, lifted inner, and composed result models. Report
min/max degree and min/max/mean terms grouped by role and sweeper.
Count nonnative patches rather than guessing their shapes.
The scope is thread-local and reset per round; no clock reads or
shape inspections with the option off. Shape scans and formatting
are excluded from the three subphase timings but included in the
benchmark's enclosing compose time. Failed operations are not
included in the successful subphase timings. No symbolic profiling
or numerical changes, no Function instrumentation.

Compare graded-series, preconditioned-series, exponential-graded
under the same T=1/8, interval, defect order 5, graded-only settings
using --profile 0 --composition-profile 1. Determine whether the
outer polynomials, inner model complexity, sweeper choice or
reach/endpoint asymmetry explain the remaining cost before selecting
an optimization. Keep the prior uninstrumented timing baseline.

## 2026-12-05 — Global continuation profile results

Integration 3b9d761, Function b408c62. CVDP DP b=1, mu=2,
T=1/8, interval, tolerance 1e-7, cap .02, history growth 4,
graded-only, defect order 5, one sample, exponential profile off,
composition profile on. All reach T, zero outer extra retries,
same printed endpoint quality and work counts as their most
recent respective baseline. All observed patches are native.

| Method | Local (s) | Compose (s) | Total (s) | Steps/patches |
|---|---:|---:|---:|---:|
| graded-series | 2.238877210 | .460227043 | 2.699104253 | 21/21 |
| preconditioned-series | .297101003 | .628500331 | .925601334 | 29/29 |
| exponential-graded-3 | .354486708 | 5.658571871 | 6.013058579 | 26/26 |

| Method | Reach arguments (s) | Reach compose (s) | Reach range (s) | Endpoint arguments (s) | Endpoint compose (s) | Endpoint range (s) |
|---|---:|---:|---:|---:|---:|---:|
| graded-series | .002442459 | .367702585 | .002026168 | .000119002 | .083474540 | .001008622 |
| preconditioned-series | .003235497 | .495047163 | .002814788 | .000162086 | .121194416 | .001414667 |
| exponential-graded-3 | .003202915 | 5.107116709 | .002795876 | .000222458 | .538995705 | .001341083 |

| Method | Outer reach degree/terms (min-max, mean terms) | Outer endpoint degree/terms (min-max, mean terms) |
|---|---|---|
| graded-series | 6-7 / 40-101, 72.476190476 | 3-4 / 11-23, 17.238095238 |
| preconditioned-series | 6-8 / 37-108, 67.689655172 | 3-5 / 10-27, 17.224137931 |
| exponential-graded-3 | 14-14 / 666-666, 666 | 6-6 / 74-74, 74 |

The two series outer sweepers are ThresholdSweeper with threshold
9.765625e-11 (tolerance/1024); exponential outer uses TrivialSweeper.
All inner and result models use GradedSweeper degree 6. Mean inner
terms for reach 152.45714286/156.13793103/157.81538462 and endpoint
190.07142857/194.67241379/196.76923077. Mean result terms for reach
436.38095238/435.72413793/453.61538462 and endpoint
199.97619048/201.84482759/204.76923077. The much larger exponential
outer expansion is the principal observed distinguishing factor;
the profile does not count arithmetic operations or coefficient
magnitudes. The 666 stored terms equal 74*9, consistent with the
degree-eight temporal slab construction. Stored terms need not all
be nonzero. Reach composition alone costs 84.93% of total exponential
time, 196.43 ms per step vs 17.07 ms for preconditioned; endpoint
20.73 vs 4.18 ms. Shape inspection and other overhead are not
included in individual exclusive timings. No claim of timing
variability from one sample.

Next experiment: post-certificate output sparsification. Preserve
the exact deterministic reference, residual construction, defect
evaluation, posterior correction and independent endpoint. Only
after successful certification, try a separate copy of the
corrected patch with an absolute coefficient threshold, explicitly
charging every removed coefficient to its outward-rounded model
error on the normalized unit box. A natural initial comparison is
the series threshold tolerance/1024, but it is a proposal, not
an established optimal choice. Accept a compressed patch only if
its actual resulting error is finite and <= local tolerance,
otherwise retain the original or choose a smaller threshold.
Keep reach and endpoint separate, record retained terms and
added remainder, recompute ranges, preserve all original metadata.
Do not reduce nominal spatial/temporal order or sweep the
reference before defect certification. Test the enclosure of
the original corrected model, exact omitted coefficient charges,
fallback on exhausted budget, and independent endpoint semantics.
Measure the additional compression cost and total speed/quality.
No numerical change in this entry; threshold/budget policy
requires evaluation before permanent adoption.

## 2026-12-05 — Experimental certified output compression

Add an opt-in final constructor argument compress_output (default false)
and --compress-output 0/1 to both CVDP and ROBE25. The selected certified
step is first constructed with the original unswept reference and
candidate ranking. Only the output copies are swept. Use the existing
validated ThresholdSweeper with threshold rounded downward from
tolerance/1024, which charges each removed coefficient to the original
error. The strict comparison retains coefficients equal to the threshold.
Do not install this sweeper as a persistent arithmetic policy; preserve
the original output model properties. Retain each original scalar
component if the swept error is nonfinite, exceeds the tolerance, or
no term is removed. Retain an original patch if the compressed range
is nonfinite. Recompute the reach hull and independent endpoint range
with the compressed maps, preserving domains, time/parameter metadata.
For a request with an explicit bounding box, check the original result
first as before; if compression would violate the supplied bound,
keep the original certified result rather than reducing the step.
Apply compression before ordinary continuation, not to the propagated
map. No change to the reference, residual, defect, contraction or
candidate selection. Later trajectory step schedules may differ because
carried maps differ. Add an inclusive OutputCompression timing outside
the successful local certification attempt, included in total local time.

Tests cover exact omitted mass and threshold equality, budget rejection,
disabled compression, preservation of the sweeper, exact coefficient
difference and original-error enclosure for an analytic flow with
actual term removal, same time metadata and independent endpoint.
Compare the same CVDP configurations with compression off/on and
composition profiling enabled for term counts and stage split; repeat
profile-off timings, then ROBE25-3 defect orders 5/14. Also compare
quality and local errors; no assumption of improvement until measured.

## 2026-12-05 — Output compression ON/OFF on CVDP

Integration a4e7996, Function b408c62. Same T=1/8, interval,
tolerance 1e-7, cap .02, history growth 4, graded-only residual
order 3, defect order 5. One measured sample per setting;
both exponential and composition profiling enabled.

| Metric | OFF | ON |
|---|---:|---:|
| Local (s) | .354949666 | .344041331 |
| Compose (s) | 5.513916753 | .576870669 |
| Combined (s) | 5.868866419 | .920912000 |
| Reach compose (s) | 4.978328788 | .443144543 |
| Endpoint compose (s) | .525508875 | .124576122 |
| Compression (s) | — | .004257417 |
| Steps / patches | 26/26 | 26/26 |
| Native rejected attempts / extra retries | 6/0 | 6/0 |
| Maximum local error | 4.9036387317e-8 | 5.0389209379e-8 |
| Endpoint remainder | 1.7594819280e-6 | 1.7663148292e-6 |
| Max width | .52544287578 | .52544288591 |

Both reach T; h min 1.9081958236e-17, mean 4.8076923077e-3,
max .005. Compressed endpoint intervals, repeated for each
oscillator: x=[1.5064798221,1.7894660012],
y=[1.2901221516,1.8155650375].
Total speedup 6.37x, compose speedup 9.56x,
reach composition 11.23x, endpoint composition 4.22x.
Compression takes .004257417 s over 26 calls, about 164 us/step.
The observed local timing decrease despite extra work is not
evidence of a local optimization. Endpoint remainder rises
.3883%, max local error 2.76%, width 1.013e-8 absolute.

| Role | OFF degree min-max / terms min-max / mean | ON degree min-max / terms min-max / mean |
|---|---|---|
| Reach outer | 14-14 / 666-666 / 666 | 1-7 / 2-98 / 68.076923077 |
| Endpoint outer | 6-6 / 74-74 / 74 | 1-5 / 2-28 / 19.480769231 |

Outer properties remain TrivialSweeper; inner and result
properties remain GradedSweeper degree 6. No nonnative patches.
Mean reach inner terms 157.81538462/155.73846154, endpoint inner
196.76923077/194.17307692; mean reach result terms
453.61538462/429.30769231, endpoint result 204.76923077/202.17307692.
Stored outer reach terms fall 89.78%; endpoint 73.67%.
Comparable to profiled preconditioned-series (.925601334 s total,
.628500331 s compose, 67.689655172/17.224137931 mean outer terms,
29 steps), but not a demonstrated superiority: one sample and
different session. Preconditioned endpoint remainder
2.6357399848e-7 remains about 6.70x smaller.

Local OFF/ON inclusive timings (32 attempts in each setting):
graded forcing .054761920/.051995458 s, refined reference
.171150291/.163265624 s, polynomial defect .115029703/.111397498 s,
defect field composition .030376169/.029148665 s, defect linear
matrix product .061414123/.059781126 s. Reference construction
is again the largest local stage. Do not sum overlapping stages.
The compression is an output operation, not a local defect
optimization. No actual-error oracle for CVDP.

Keep the experiment selector until regression and uninstrumented
timing checks. Repeat CVDP OFF/ON with both profiles disabled,
three samples each. Compare ROBE25-3 defect orders 5 and 14,
OFF/ON, tolerance 1e-10, T=1/8, max step 1/32, history growth 4,
graded-only, interval, three samples each. Do not equate identical
printed step counts with identical arithmetic. Preserve the
uncompressed fallback and numerical tests. No algorithm change
in this entry.


## 2026-12-05 — Specialized temporal Horner assembly measurements

Integration a15b335, Function b408c62. CVDP, T=1/8, interval,
cap .02, tolerance 1e-7, history growth 4, graded-only residual
order 3, defect order 5, compression on. Three profile-off samples:
local .375716903 s, compose .578325194 s, combined .954042097 s,
combined min/max .945641247/.964845791, MAD .005998007.
26 steps/patches, zero extra retries, max local error
5.0389209357e-8, endpoint remainder 1.7663148292e-6,
max width .52544288591. Historical one profiled sample
local/combined .344041331/.920912000 s; observed increases
9.21%/3.60%, not a controlled comparison.

Single profiled run (composition profiling off): local/compose/
combined .383173583/.575832166/.959005749 s, 26 successful and
6 rejected local attempts, 32 accepted slabs. Reference .196507754 s,
temporal assembly .091008960 s (32 calls), phi .003719915 s,
graded forcing .054163793 s, defect .114869415 s. Temporal assembly
is 23.8% of local time, nested within reference, phi .97%.
Printed endpoints, patch counts and final remainder match the prior
compression-on result; max local error changes only in the last
reported digits. No evidence of a speedup yet; compare the fused
ordered-stream Horner operation and original implementation with
matched profile-off runs.


## 2026-12-05 — Fused temporal Horner measurements

Integration fa08be2, same CVDP settings as the previous entry.
Three profile-off samples: local .367082820 s, compose .591294221 s,
combined .958377040 s, combined min/max .945454831/.968080417,
MAD .006484544. 26 steps/patches, zero extra retries, maximum local
error 5.0389209506e-8, final remainder 1.7663148292e-6,
max width .52544288591. Compared with a15b335, local decreases
2.30%, combined increases .45%; the combined ranges overlap.
Historical original .920912000 s was a profiled single sample.
One profile-on sample: local/compose/combined .375747955/
.594597377/.970345332 s; 26 accepted and 6 rejected attempts,
32 accepted slabs. Reference .182996582 s, temporal assembly
.075374961 s, phi .003787708 s, graded forcing .056419001 s,
defect .117998000 s. Assembly and reference fall 17.18%/6.88%
versus a15b335. No demonstrated overall speedup versus original.
Proceed with direct basis transform and matched baseline checks.


## 2026-12-05 — Direct normalized temporal basis transform measurements

Integration e2f236d, Function b408c62, Release, same CVDP settings
as the preceding entry. Three profile-off samples: local .294065320 s,
compose .577620375 s, combined .871685695 s, combined min/max
.864802331/.885151672, MAD .000300750. 26 steps/patches, zero extra
retries, maximum local error 5.0389211098e-8, final remainder
1.7663148302e-6, maximum width .52544288591. Compared with fa08be2
local/combined fall 19.89%/9.05%; compared with historical original
profiled single sample, 14.53%/5.34%. Final remainder rises 1e-15
absolute versus the original compression-on result. These are
enclosure measures, not independent actual error measurements.

One profiled run local/compose/combined .302462955/.579900578/
.882363533 s. 26 accepted and 6 rejected attempts, 32 accepted slabs,
no rejected slabs. Reference .115000668 s, temporal assembly
.009293998 s (32 calls), phi .003687046 s, graded forcing
.054458916 s, defect .115430833 s, defect linear product .061616419 s,
field composition .030321833 s. Temporal assembly 3.07% of local
time, 9.79x faster than a15b335 and 8.11x faster than fa08be2.
Reference minus assembly .105706670 s; defect is now comparable
to full reference cost. Keep the direct transform pending CI;
profile the remaining reference recurrence and direct sections.


## 2026-12-05 — Reference recurrence profile

Integration 41c62d6, Function b408c62, Release, same CVDP settings,
one profiled sample, composition profiling off. Local/compose/
combined .307851165/.582646207/.890497372 s, 26 steps/patches,
zero outer retries. Max local error 5.0389211098e-8, final remainder
1.7663148302e-6, width .52544288591, unchanged printed quality
from e2f236d. Reference .117444876 s, temporal assembly .009612211 s,
direct sections .016875461 s (64 calls), matrix phi .003784253 s
nested within sections. Recurrence .078407252 s (32 calls):
linear product .056148013 s (288 calls), forcing .012634586 s
(128), scaling/storage .009559959 s (288). Defect .116524750 s,
of which linear matrix product .062248960 s. Graded forcing
.055393458 s. Next isolate a validated coefficient matrix product
in the reference recurrence, without changing graded defect
evaluation or continuation.


## 2026-12-05 — Direct reference coefficient matrix product measurements

Integration bd3d0c6, Function b408c62, Release, same CVDP settings.
Three profile-off samples: local .245008028 s, compose .576843748 s,
combined .821851776 s, combined min/max .814593748/.836313790,
MAD .000054041. 26 steps/patches, zero extra retries, maximum local
error 5.0389211082e-8, endpoint remainder 1.7663148302e-6,
max width .52544288591. Relative to e2f236d local/combined
decrease 16.68%/5.72%; final remainder and width unchanged
at printed precision.

One profiled sample: local/compose/combined .251878915/
.572029001/.823907916 s; 26 accepted and 6 rejected attempts,
32 accepted slabs. Reference .063648127 s, direct section
.016539081 s, temporal assembly .009333252 s, recurrence
.025552414 s. Recurrence matrix product .006370924 s (288 calls),
forcing .011312667 s, scaling .007811797 s. Matrix product
speedup 8.81x versus 41c62d6, reference falls 45.81%.
Defect .116053544 s, its matrix product .062158460 s and field
composition .030324753 s; graded forcing .054226462 s.
Next use the same coefficient action with a validated final
graded sweep for the defect linear product. Continuation remains
the dominant combined CVDP cost.


## 2026-12-05 — Direct coefficient action in graded defect evaluation

Integration e2b6839, Function b408c62, Release, same CVDP settings.
Three profile-off samples: local .193172318 s, compose .580214280 s,
combined .773386598 s, combined min/max .767891420/.784281376,
MAD .000095577. 26 steps/patches, zero extra retries, maximum
local error 5.0389211235e-8, final remainder 1.7663148294e-6,
max width .52544288591. Versus bd3d0c6 local/combined decrease
21.16%/5.90%, final remainder differs only in the last digits.
One profiled sample: local/compose/combined .200757543/
.585743999/.786501542 s; 26 accepted and 6 rejected attempts,
32 accepted slabs. Reference .065170829 s, direct section
.017063624 s, temporal assembly .009477624 s, recurrence
.026139709 s (linear product .006474209, forcing .011625924,
scaling .007983093). Defect .061669912 s, linear product
.006978042 s (32 calls), field composition .030659081 s,
graded forcing .055496667 s. Defect linear product 8.91x faster
than bd3d0c6; defect falls 46.86%. Continuation dominates total.
These are measurements before correcting the reported structural
graded matrix sweep failure. Repeat after explicit cutoff construction;
performance and endpoint statistics are not a proof of cutoff compliance.


## 2026-12-05 — Correct scalar sweep policy, validated benchmark

Integration d57a592, Function b408c62, Release, same CVDP
settings; user reports tests green. Three profile-off samples:
local .186755347 s, compose .576793306 s, combined .763548653 s,
combined min/max .756966416/.774083207, MAD .002629919.
26 steps/patches, zero extra retries, maximum local error
5.0389211235e-8, final remainder 1.7663148294e-6,
max width .52544288591. Quality matches e2b6839 at printed
precision. Local/combined decrease 3.32%/1.27% versus e2b6839,
whose cutoff regression had failed. Compared with bd3d0c6
local falls 23.78%. One profiled sample: local/compose/combined
.191752959/.573811295/.765564254 s. 26 accepted and 6 rejected
attempts, 32 accepted slabs. Reference .063876500 s, direct
sections .016567377 s (64 calls), phi .003713417 s, temporal
assembly .009376165 s, recurrence .025655627 s (linear product
.006443454, forcing .011344294, scaling .007813207).
Defect .055090959 s (linear product .005530709, field composition
.030209248, forcing .008474582, subtraction/range .007988921).
Graded forcing .054746793 s. Defect matrix product speedup
11.24x versus bd3d0c6. Historical original local reduction 45.72%,
with the earlier profiled baseline caveat. Next reuse the
coefficient matrix kernel in direct reference sections. Composition
still dominates combined CVDP time.


## 2026-12-05 — Direct reference section matrix action measurements

Integration 8f4cd29, Function b408c62, Release, same CVDP
settings. Three profile-off samples: local .177684250 s,
compose .575241474 s, combined .752925724 s,
combined min/max .751515293/.754856464, MAD .000890123.
26 steps/patches, zero extra retries; maximum local error
5.0389210821e-8, final remainder 1.7663148809e-6,
max width .52544288591. Compared with d57a592 local/combined
decrease 4.86%/1.39%; final remainder increases 5.15e-14.
One profiled sample: local/compose/combined .183099286/
.592437500/.775536786 s. 26 accepted and 6 rejected attempts,
32 accepted slabs. Reference .056997667 s, direct sections
.010414840 s (64 calls), phi .003617250 s, temporal assembly
.009260584 s, recurrence .025069585 s (linear product
.006218126, forcing .011152787, scaling .007645959).
Defect .055007916 s, linear product .005465169 s,
graded forcing .053337418 s. Section cost falls 37.14%.
Composition dominates the combined time; the single profiled
combined sample is slower than d57a592 despite faster local
integration. Next fuse the reference recurrence. Test status
for 8f4cd29 not independently checked.


## 2026-12-05 — Fused reference recurrence measurements

Integration 7bec667, Function b408c62, Release, same CVDP
settings. Three profile-off samples: local .165070681 s,
compose .575439957 s, combined .740510638 s,
combined min/max .737915498/.745683623, MAD .000017294.
26 steps/patches, zero extra retries, maximum local error
5.0389210807e-8, final remainder 1.7663148809e-6,
max width .52544288591. Local/combined reductions versus
8f4cd29: 7.10%/1.65%. One profiled sample:
local/compose/combined .162439667/.573701501/.736141168 s.
26 accepted and 6 rejected attempts, 32 accepted slabs.
Reference .041192418 s, direct sections .009890751 s,
phi .003471625 s, temporal assembly .009020500 s,
recurrence .010435085 s (weights .000329871, fused product
.010037675; 288 calls each). Defect .052673040 s, graded
forcing .051663837 s. Recurrence speedup 2.40x versus 8f4cd29.
Historical original local speedup 2.08x with profiling caveat.
Composition accounts for 77.7% of the profile-off combined
time. Next fuse direct section block action. Benchmark
execution succeeded; CI status not independently checked.


## 2026-12-05 — Geometric affine generator budget sweep

User-supplied Release measurements after Integration 668839f,
Function 9d3bc75 and Geometry 5887ace dependency propagation
(the executable does not print its commit identifier).
DP, CVDP, exponential-graded-3, T=1/2, cap .02, local tolerance
1e-7, graded-only, defect order 5, compression on, history growth
4, both profiles off, one measured trajectory per case.
All nine cases reached T with status ok, 95 steps/patches and
zero extra retries; min/mean/max h=.005/.0052631578947/.01.

| Policy / budget | Retained | Local (s) | Compose (s) | Combined (s) | Endpoint remainder | Max local error | Max width |
|---|---:|---:|---:|---:|---:|---:|---:|
| interval | — | .582539168 | 2.221479751 | 2.804018919 | 6.1616684372e-6 | 7.0495203888e-8 | .26508889181 |
| symbolic/32 | 32 | .584171667 | 2.255918129 | 2.840089796 | 4.9440717523e-6 | 7.0492887100e-8 | .26508645662 |
| symbolic/64 | 64 | .571911172 | 2.263823333 | 2.835734505 | 4.5972309451e-6 | 7.0492569585e-8 | .26508576294 |
| symbolic/128 | 128 | .572190751 | 2.294726877 | 2.866917628 | 4.2965995025e-6 | 7.0492288024e-8 | .26508516167 |
| symbolic/256 | 256 | .573189701 | 2.357298582 | 2.930488283 | 4.1298336913e-6 | 7.0492181304e-8 | .26508482814 |
| symbolic/512 | 512 | .572746126 | 2.436029212 | 3.008775338 | 4.1006171678e-6 | 7.0492167824e-8 | .26508476971 |
| symbolic/1024 | 1024 | .575832249 | 2.510461206 | 3.086293455 | 4.1006159606e-6 | 7.0492167837e-8 | .26508476971 |
| symbolic/2048 | 1134 | .580428958 | 2.520883463 | 3.101312421 | 4.1006159606e-6 | 7.0492167837e-8 | .26508476971 |
| symbolic/4096 | 1134 | .576638956 | 2.507291416 | 3.083930372 | 4.1006159606e-6 | 7.0492167837e-8 | .26508476971 |

Historical FIFO values in Geometry's affine remainder design journal
were 5.8927312736e-6 (32), 5.0531101001e-6 (256),
4.2736876934e-6 (512), and 4.1006159606e-6 (1024+).
Geometric selection reduces these by 16.10%, 18.27%, and 4.05%
respectively at the three smaller comparable budgets.
Interval and the large-budget plateau match the historical values
at printed precision. Function's vector patch properties fix also
changed between runs; this is not a controlled FIFO/Girard ablation.

Relative to interval, 128 and 256 reduce the final remainder by
30.27% and 32.98%, for observed combined overheads of 2.24%
and 4.51%. They recover 90.49% and 98.58% of the observed
interval-to-unreduced remainder improvement respectively.
256 is only .713% above the unreduced endpoint remainder.
512 is within 1.21e-12 absolute of that remainder, for 7.30%
observed combined overhead relative to interval.
The maximum width changes very little because it also includes
initial uncertainty. These are enclosure/remainder measures,
not actual errors. Single-sample times do not establish variability.

Retain geometric selection for now. Investigate 64, 128 and 256
at longer horizons alongside interval and a large-budget reference,
with matched settings and repeated profile-off measurements.
Do not set a permanent universal budget from this one problem.
Check the reached horizon, adaptive step counts, endpoint
remainder and coordinate widths before comparing total times.
No algorithm or default change in this entry.


## 2026-12-05 — Geometric generator budget at T=1

Same build and parameters as the T=1/2 sweep, except horizon 1
and three measured trajectories per case. All cases completed
135 steps/patches, zero extra retries, min/mean/max h
.005/.0074074074074/.02. User-supplied measurements.

| Policy / budget | Retained | Mean local (s) | Mean compose (s) | Mean combined (s) | Endpoint remainder | Max local error | Max width |
|---|---:|---:|---:|---:|---:|---:|---:|
| interval | — | .799848162 | 3.127011511 | 3.926859673 | 8.5116039969e-6 | 7.3970039845e-8 | .12432354670 |
| symbolic/64 | 64 | .804972759 | 3.213065198 | 4.018037957 | 5.4259712050e-6 | 7.3962075660e-8 | .12431737544 |
| symbolic/128 | 128 | .813854485 | 3.308529039 | 4.122383524 | 5.1322460297e-6 | 7.3961266075e-8 | .12431678799 |
| symbolic/256 | 256 | .806268567 | 3.360978110 | 4.167246677 | 5.0795291855e-6 | 7.3961051289e-8 | .12431668255 |
| symbolic/4096 | 1614 | .829325336 | 3.790645712 | 4.619971048 | 5.0675616972e-6 | 7.3960994878e-8 | .12431665862 |

| Policy / budget | Combined min (s) | Combined max (s) | Combined MAD (s) |
|---|---:|---:|---:|
| interval | 3.916860243 | 3.944143202 | .002715330 |
| symbolic/64 | 4.011027792 | 4.026253664 | .005804624 |
| symbolic/128 | 4.088200288 | 4.173291286 | .017458710 |
| symbolic/256 | 4.162395042 | 4.170645622 | .001946256 |
| symbolic/4096 | 4.551488835 | 4.669314971 | .030205633 |

The 64/128/256/4096 cases reduce the final remainder relative
to interval by 36.25/39.70/40.32/40.46%, with combined overhead
2.32/4.98/6.12/17.65%. The 128 and 256 caps recover 98.12%
and 99.65% of the observed full-budget improvement. Their
remainders are 1.276% and .236% above the full-budget result.
The full-budget case retained 1614 columns (12 new columns per
step except the first); the cap is not saturated at the endpoint.
Compared with T=1/2 the relative improvement is larger at all
four measured budgets. This is not a general time-growth law.
Width is dominated by initial uncertainty, and remainder is not
actual error. The timing ranges for 128 and 256 overlap.

Retain 128 as a promising experimental working budget, not a
universal default. Next compare interval, 64/128/256 and a
large-budget reference at T=2, checking successful completion
and generator count. Extend to the ARCH horizon 7 if useful,
where a fixed 4096 cap need not be nonbinding. No numerical
algorithm or default change.


## 2026-12-05 — Geometric generator budget at T=2

Same numerical settings as the previous sweep, horizon 2, three
measured trajectories per case. All cases completed 197 steps/patches
with zero extra retries, min/mean/max h
3.0531133177e-16/.010152284264/.02. The tiny final step closes
the exact dyadic clock after rounded-down step caps.
User-supplied Release measurements.

| Policy / budget | Retained | Mean local (s) | Mean compose (s) | Mean combined (s) | Endpoint remainder | Max local error | Max width |
|---|---:|---:|---:|---:|---:|---:|---:|
| interval | — | 1.139883516 | 4.681010414 | 5.820893930 | 3.7246746515e-5 | 7.4016741950e-8 | .19966806451 |
| symbolic/64 | 64 | 1.156972847 | 4.854425110 | 6.011397958 | 2.7801044267e-5 | 7.3998776566e-8 | .19965392693 |
| symbolic/128 | 128 | 1.143892066 | 4.889414807 | 6.033306873 | 2.7201852019e-5 | 7.3997304135e-8 | .19965275322 |
| symbolic/256 | 256 | 1.148106916 | 5.029539945 | 6.177646861 | 2.7092905791e-5 | 7.3997036689e-8 | .19965254005 |
| symbolic/4096 | 2358 | 1.160396832 | 5.900097076 | 7.060493908 | 2.7062297073e-5 | 7.3996962286e-8 | .19965248146 |

| Policy / budget | Combined min (s) | Combined max (s) | Combined MAD (s) |
|---|---:|---:|---:|
| interval | 5.815700241 | 5.830154672 | .001126635 |
| symbolic/64 | 5.970255664 | 6.035819964 | .007701719 |
| symbolic/128 | 6.030374125 | 6.035731671 | .001916848 |
| symbolic/256 | 6.160616467 | 6.211500871 | .000206778 |
| symbolic/4096 | 7.055249588 | 7.070027725 | .000954823 |

Remainder reductions relative to interval are 25.36/26.97/27.26/27.34%
for the four budgets, combined overheads 3.27/3.65/6.13/21.30%.
128 recovers 98.63% of the observed full-budget improvement,
with remainder .516% above the full-budget result.
256 recovers 99.70%, with remainder .113% above full budget.
Relative benefit is not monotone in horizon: the full-budget
reduction was 33.45% at T=1/2, 40.46% at T=1, 27.34% at T=2.
Absolute remainder advantage increases. From T=1 to T=2, interval
remainder increases about 4.38x and symbolic/128 about 5.30x.
No independent actual-error oracle or causal attribution of
the residual growth. 64 and 128 combined timing ranges overlap.
Keep 128 as experimental working cap; test the full ARCH horizon
T=7, including interval and symbolic/128 and /256. A large-budget
reference is optional, with a cap chosen high enough to avoid
reduction if feasible; report any saturation. No algorithm or
default change.


## 2026-12-05 — All CVDP integrators with interval and symbolic continuation

User-supplied Release results, same numerical configuration as
the T=2 sweep, integrator all, policy all, generator budget 128,
three samples per case. All twelve cases reach T=2 with status ok,
zero extra retries, one patch per step. Symbolic cases retain
128 generators. The numerical source revision is inferred from
the preceding dependency propagation, not printed by the executable.

| Method | Policy | Steps | Mean local (s) | Mean compose (s) | Mean combined (s) | Endpoint remainder | Max width |
|---|---|---:|---:|---:|---:|---:|---:|
| graded-series | interval | 145 | 8.429090680 | 3.766977169 | 12.196067849 | 2.2557818034e-5 | .19964036826 |
| graded-series | symbolic/128 | 145 | 8.394174488 | 3.894597346 | 12.288771833 | 1.9529154704e-5 | .19963650234 |
| preconditioned-series | interval | 274 | 2.612121849 | 5.547611656 | 8.159733505 | 1.7234898704e-5 | .19963187053 |
| preconditioned-series | symbolic/128 | 274 | 2.621232145 | 5.805315486 | 8.426547631 | 1.5843973109e-5 | .19963052916 |
| graded-picard-8 | interval | 101 | .904038594 | 8.023546652 | 8.927585246 | 1.6048981028e-5 | .19963007904 |
| graded-picard-8 | symbolic/128 | 101 | .901938831 | 8.186460111 | 9.088398942 | 1.4973090789e-5 | .19962916518 |
| posterior-taylor-6-6 | interval | 101 | 4.568880391 | 26.832943513 | 31.401823904 | 1.7671134431e-5 | .19963303674 |
| posterior-taylor-6-6 | symbolic/128 | 101 | 4.570775083 | 27.238385683 | 31.809160766 | 1.5491079660e-5 | .19963019846 |
| exponential-graded-3 | interval | 197 | 1.132783963 | 4.683731374 | 5.816515336 | 3.7246746515e-5 | .19966806451 |
| exponential-graded-3 | symbolic/128 | 197 | 1.135982647 | 4.871302764 | 6.007285411 | 2.7201852019e-5 | .19965275322 |
| exponential-interp-2 | interval | 308 | 9.407431442 | 6.052802618 | 15.460234060 | 3.1671948951e-5 | .19965797718 |
| exponential-interp-2 | symbolic/128 | 308 | 9.444104351 | 6.365363590 | 15.809467941 | 2.5180100446e-5 | .19964882968 |

Remainder reductions by method in table order: 13.43%, 8.07%,
6.70%, 12.34%, 26.97%, 20.50%. Observed combined overheads:
.76%, 3.27%, 1.80%, 1.30%, 3.28%, 2.26%. All six paired
comparisons improve endpoint remainder; this is not a universal
guarantee. The graded-series interval and symbolic combined
timing ranges overlap. The preconditioned and graded-Picard
symbolic cases trade speed for tighter remainder relative to
exponential-graded; these three form the symbolic Pareto
frontier for mean combined time and endpoint remainder.
Posterior Taylor's continuation is particularly expensive in
this benchmark; Picard has the lowest local time. No independent
actual-error oracle, no attribution of remainder differences
to individual local algorithms without additional diagnostics.
Proceed with ROBE25-3 symbolic/interval comparison, as requested,
before further CVDP experiments. No algorithm or default change.
