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
