# Affine exponential integration kernel

## 2026-12-03 — First certified affine prototype

The integration symbolic-continuation milestone at bb292ca passed all
18 functional CI checks; Format is separate. Its benchmark has been
compiled in Release CI but no measured results have been supplied.

Introduce affine_exponential_step(A,b,D,h,tolerance,degree,budget,t0).
This is a numerical kernel for constant autonomous affine systems,
not the final ExponentialSeriesIntegrator and not a special-case
algorithm for any benchmark. It consumes validated matrix and vector
coefficients directly. It does not infer that a general function is
affine, approximate a nonlinear field by an affine field without a
residual, or require an inverse or eigendecomposition.

For x'=Ax+b, use y(t)=exp(tA)x0+t*phi1(tA)b. Compute the endpoint
independently with the validated MatrixPhiFunctions backend. To represent
the entire tube in existing DP Taylor patches, construct time slabs
[a,a+d], all parameterized by the ORIGINAL initial state and physical
step-local time. No restarts from interval hulls. For u=(t-a)/d,
C1=d*exp(aA)*(Ax0+b), C_(j+1)=d*A*C_j/(j+1).
Then y(a+d*u)=y(a)+sum_{j=1}^m C_j*u^j + R. Taylor's integral
remainder for the exact affine solution has infinity norm at most
sup_{s in [0,d]} ||exp(sA)||_inf * sup_{x0 in D} ||C_(m+1)(x0)||_inf.
Use the validated logarithmic norm and semigroup_bound for the first
factor, native validated Taylor range for the second. Each component
receives the analytic tail once; native Taylor arithmetic accounts for
matrix-function widths and coefficient/representation rounding.

Bisect temporal slabs when the uniform Taylor error exceeds the
tolerance, retaining the requested total step. Enforce a finite slab
budget and exact DP time endpoints. No Euler bounder or ||A||*h
stability criterion. No claim that the number of slabs is independent
of stiffness: representing a fast transient by low-order polynomials
can still require many slabs. The separate endpoint is not polluted
by the time-uniform tube remainder. Return ValidatedIntegrationStep
with a hull of all certified reach patches, time metadata, and the
direct endpoint. The common constructor checks coverage of the entire
step. Current symbolic continuation accepts a single reach patch;
generalize that layer to piecewise tubes before combining the methods.
The present DP kernel does not expose a full IntegratorInterface,
nonautonomous terms, Python bindings, or nonlinear certification.

Tests cover nilpotent/non-normal affine forcing with exact dyadic
solutions, stiff diagonal modes over a full h=1 step, sampled sections
and slab budget failure, and rotated dense stiff modes. Rounded
transcendental references are checked for overlap, not unjustified
containment of independent interval enclosures. CI and timing are
pending. Next: verify prototype, benchmark tube and endpoint cost/width,
design native/piecewise representation tradeoffs, generalize symbolic
continuation, then implement the residual candidate and a posteriori
certificate of ExponentialSeriesIntegrator. Preserve the option of
ExponentialPicardIntegrator with shared mathematical primitives.
Use GradedTaylorSeriesIntegrator as a primary Taylor baseline.
Preconditioning remains a separate experiment.

## References

- N. J. Higham, Functions of Matrices: Theory and Computation, SIAM, 2008.
- M. Hochbruck and A. Ostermann, Exponential integrators, Acta Numerica
  19 (2010), 209-286, doi:10.1017/S0962492910000048.
- G. Dahlquist, Stability and Error Bounds in the Numerical Integration
  of Ordinary Differential Equations, 1959 (logarithmic norm).
- X. Chen, E. Abraham and S. Sankaranarayanan, Taylor Model Flowpipe
  Construction for Non-linear Hybrid Systems, RTSS 2012 (candidate
  approximation and remainder validation, relevant to the next phase).


## 2026-12-03 — Resolve compiler shadowing

AppleClang Release on a075800 reports -Wshadow for the local `degree`,
which conflicts with the namespace-level attribute generator in Utility.
Rename both the public kernel's local variable and the slab helper's
parameter to `slab_degree`, including all uses. No changes to the
mathematics, test cases, tolerance, or warning configuration. Other
failing CI jobs have not yet been diagnosed separately. Recheck all
functional jobs on the corrected commit.


## 2026-12-03 — Portable exact test thresholds

The 509bb1c CI compiled successfully on the reported Linux platform but
stiff_diagonal threw in ExactDouble::_checked_long_double. Numeric's _x
literal requires exact conversion from long double to double; 10^-6
and 10^-12 are not dyadic. Platforms with a wider long double can
reject them when preconditions are enabled. Construct the two width
limits as lower endpoints of validated rational quotients of exact
integers instead. This preserves (or marginally strengthens) both
strict width checks. No change to the integration kernel, test inputs,
reference values, or budget failure check. The preceding CI had 11/18
successful functional jobs; the supplied error is confirmed for the
reported test, not independently established for every failed job.


## 2026-12-03 — Isolate direct endpoint and benchmark full temporal certificates

cf21429: 17/18 functional CI checks successful at inspection, MSVC ARM
Debug still running, no functional failures; Format excluded.

Expose affine_exponential_endpoint as the same certified direct endpoint
operation used by affine_exponential_step, sharing validation and accuracy
checking. Add a regression to the existing stiff diagonal test: the
endpoint-only path must produce the same bounds as the full step, and
reject zero duration. No change to slab certification or its tolerance.

Add native C++ benchmark_affine_exponential_step under benchmarks with
Benchmarking::Runner, Report and Table (existing dependency). DP, h=1,
initial [-1,1]^2, b=0, tolerance 1e-7, 4096 time-slab budget, seven samples
per case. Compare diagonal and rotated symmetric matrices with eigenvalues
-1 and -rate, rate=1,16,128,1024. The endpoint-only call is independent of
degree; full steps use temporal degree 4,8,12. Both paths include all
solver setup and native patch construction in the timed region. No
artificial local errors, no reuse of previously computed solutions.
Verify the analytic endpoint at (1,0) outside timing. Report elapsed time,
number of tube patches, maximum component endpoint/tube error, maximum
coordinate width at (1,0) at the endpoint and near the fast transient
t=1/rate. Error/width display scaled by 1e9; these are distinct from
physical reach-set widths. Uncertified configurations are explicitly
reported in quality table without fabricated timings. No claim of
speedup; neither benchmark has been measured yet. Taylor/graded Taylor
comparisons belong to the subsequent end-to-end integrator comparison.


## 2026-12-03 — First measured affine exponential benchmark

User-supplied run of benchmark_affine_exponential_step on the implementation
at 3f1c38c, with the configuration described above. All 32 configurations
(8 endpoint-only and 24 full-step) reported ok. Machine/compiler information
was not supplied with the measurements. Times below are in microseconds;
error and point-width columns in the original output are scaled by 1e9.
No independent rerun or Taylor-integrator comparison has been performed.

### Endpoint-only

| Modes | Rate | Min (us) | Max (us) | Mean (us) | MAD (us) | Error x1e9 | Width x1e9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| diagonal | 1 | 58.209 | 613.542 | 140.435 | 3.209 | 0.000000111 | 0.000000222 |
| diagonal | 16 | 62.583 | 63.834 | 62.899 | 0.126 | 0.000000111 | 0.000000222 |
| diagonal | 128 | 64.833 | 65.500 | 65.143 | 0.041 | 0.000000111 | 0.000000222 |
| diagonal | 1024 | 75.375 | 83.000 | 79.458 | 1.333 | 0.000000111 | 0.000000222 |
| rotated | 1 | 42.500 | 43.417 | 42.738 | 0.042 | 0.000000111 | 0.000000222 |
| rotated | 16 | 25.417 | 31.792 | 27.566 | 1.167 | 0.000014280 | 0.000028588 |
| rotated | 128 | 28.042 | 32.292 | 29.661 | 1.125 | 0.000107095 | 0.000214218 |
| rotated | 1024 | 31.084 | 34.542 | 32.167 | 0.375 | 0.000857397 | 0.001714795 |

### Full step

| Modes | Rate | Degree | Min (us) | Max (us) | Mean (us) | MAD (us) | Patches | Tube error x1e9 | Transient width x1e9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| diagonal | 1 | 4 | 2718.750 | 3543.292 | 3021.209 | 170.666 | 16 | 7.947286031 | 6.224404103 |
| diagonal | 1 | 8 | 432.750 | 450.125 | 438.077 | 2.042 | 2 | 5.382289026 | 6.529046859 |
| diagonal | 1 | 12 | 272.667 | 287.875 | 276.661 | 1.583 | 1 | 0.160590598 | 0.321181304 |
| diagonal | 16 | 4 | 12005.875 | 13315.084 | 12336.726 | 105.708 | 70 | 93.556580047 | 187.113160188 |
| diagonal | 16 | 8 | 4005.625 | 4066.959 | 4024.065 | 9.416 | 17 | 64.056338545 | 6.529046859 |
| diagonal | 16 | 12 | 2737.458 | 2749.542 | 2741.589 | 2.126 | 9 | 66.216434056 | 0.321181304 |
| diagonal | 128 | 4 | 15050.333 | 15148.500 | 15100.738 | 19.458 | 86 | 93.556580047 | 187.113160188 |
| diagonal | 128 | 8 | 5445.375 | 5518.250 | 5467.482 | 5.709 | 23 | 81.295251553 | 6.529046859 |
| diagonal | 128 | 12 | 4649.916 | 4668.083 | 4658.184 | 6.000 | 15 | 66.216434017 | 0.321181304 |
| diagonal | 1024 | 4 | 15963.625 | 16049.292 | 16010.470 | 26.001 | 90 | 93.556580047 | 187.113160188 |
| diagonal | 1024 | 8 | 6133.333 | 6206.083 | 6152.946 | 4.792 | 26 | 81.295251549 | 6.529046859 |
| diagonal | 1024 | 12 | 5586.417 | 5649.875 | 5606.625 | 6.708 | 18 | 66.216434013 | 0.321181304 |
| rotated | 1 | 4 | 2340.167 | 2392.041 | 2355.131 | 6.208 | 16 | 7.947286031 | 6.224404103 |
| rotated | 1 | 8 | 370.375 | 374.041 | 371.798 | 0.917 | 2 | 5.382289026 | 6.529046859 |
| rotated | 1 | 12 | 234.333 | 241.542 | 235.678 | 0.209 | 1 | 0.160590598 | 0.321181304 |
| rotated | 16 | 4 | 8665.750 | 8752.166 | 8686.095 | 5.375 | 70 | 93.556582441 | 187.113165184 |
| rotated | 16 | 8 | 3174.625 | 3193.500 | 3184.280 | 5.125 | 17 | 64.056461754 | 6.529050633 |
| rotated | 16 | 12 | 2309.334 | 2318.334 | 2313.173 | 1.207 | 9 | 66.217248782 | 0.321181304 |
| rotated | 128 | 4 | 10703.583 | 10787.583 | 10741.583 | 10.958 | 86 | 93.556582410 | 187.113165184 |
| rotated | 128 | 8 | 4918.333 | 4962.708 | 4935.363 | 16.792 | 26 | 81.296988931 | 6.529050411 |
| rotated | 128 | 12 | 7086.666 | 7166.625 | 7114.196 | 14.708 | 24 | 66.218008288 | 0.321181526 |
| rotated | 1024 | 4 | 17325.417 | 17416.791 | 17359.452 | 30.542 | 132 | 93.556582472 | 187.113165184 |
| rotated | 1024 | 8 | 28879.125 | 28933.541 | 28909.916 | 9.834 | 137 | 98.909437196 | 6.529050633 |
| rotated | 1024 | 12 | 39069.916 | 39128.291 | 39097.976 | 22.208 | 136 | 66.218206791 | 0.321181526 |

Full-step endpoint errors and widths match the corresponding endpoint-only
rows at the printed precision. Every uniform tube error is below 100 in
scaled units, i.e. below 1e-7. The transient widths at t=1/rate are pointwise
enclosure widths, not physical reach-set diameters or uniform tube errors.

### Interpretation and next steps

- All requested unit steps are certified. The direct endpoint cost is tens
  of microseconds except the first diagonal rate=1 mean, which is visibly
  affected by an outlier (max 613.542 us, MAD 3.209 us). At rate=1 both
  matrices are exactly -I, so the timing difference is not a spectral or
  coordinate-system effect; repeat/interleave runs before assigning meaning.
- At rate=1024, diagonal degree 12 takes 5.607 ms with 18 slabs; rotated
  degree 12 takes 39.098 ms with 136 slabs (7.56 times as many). In rotated
  coordinates the fastest tested degree changes from 12 to 8 to 4 as
  stiffness grows; degree 12 is 2.25 times slower than degree 4 at 1024.
  Higher degree still reduces the width at the sampled transient time.
- The direct rotated endpoint remains accurate (error about 8.574e-13
  at rate=1024); full-step cost is dominated by constructing/certifying
  the temporal representation, including repeated matrix-function calls.
  No profiling attribution to a particular subroutine has been measured.
- Hypothesis to verify: the slab recurrence C_(j+1)=(d*A)*C_j/(j+1)
  propagates independently boxed Taylor coefficient errors; cancellation
  between rotated components is lost and errors can grow with d*||A||.
  In exact arithmetic a slow-mode coefficient is not amplified by the
  fast eigenvalue. This hypothesis is consistent with the patch counts,
  not a proven diagnosis. Instrument rejected slab counts by analytic-tail
  versus polynomial-error criterion, and examine coefficient errors at
  fixed time slabs. A possible general remedy is to compute coefficient
  maps before materialization with a correlation-preserving or higher
  precision matrix representation. Do not introduce spectrum-specific
  special cases or assume a high temporal degree is always optimal.
  Reuse the affine kernel in the nonlinear design; consider a native
  exponential/phi representation independently of preconditioning rather
  than making a high-degree polynomial approximation mandatory.
- The present benchmark isolates endpoint and full-tube cost; it does not
  establish a speedup over Taylor integrators, nor test nonlinear stiffness.
  Continue the planned integration-level work (piecewise symbolic
  continuation, ExponentialBounder, ExponentialSeriesIntegrator with
  a posteriori certification, and later the alternative exponential Picard
  approach). Do not defer the nonlinear method indefinitely for affine
  micro-optimizations or move to Evolution prematurely.

CI inspection of 3f1c38c after the user-supplied run: 16/18 functional
checks passed, including all Debug jobs, both sanitizers and coverage.
MSVC Release x86 and ARM failed; exact diagnostics have not been obtained.
Format is separate. These results are not a claim that the benchmark
runs on MSVC Release. Fix confirmed diagnostics without relaxing warnings.


## 2026-12-03 — MSVC Release benchmark narrowing

The supplied x86 Release diagnostic confirms C4244 at TemporalOrder(slab_degree):
conversion from unsigned int to DegreeType. Use DegreeType directly for the
three fixed degrees (4, 8, 12), eliminating the implicit narrowing. This
preserves the measured workloads, solver settings, accuracy checks and
reporting; no warning suppression or production algorithm changes.
Recheck both MSVC Release builds and the remaining functional CI.


## 2026-12-03 — Portable degree label formatting

The supplied GCC 13 Release diagnostic on a423a84 confirms -Wsign-promo
in std::to_string(slab_degree), because DegreeType is unsigned short.
Retain DegreeType at the solver boundary and explicitly widen to unsigned
only when formatting the label. This avoids both the prior MSVC C4244
narrowing and GCC's signed integral promotion. No changes to benchmark
workloads, numerical results, solver, tests, or warning configuration.
New CI execution is pending.
