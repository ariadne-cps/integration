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
