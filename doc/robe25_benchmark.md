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
