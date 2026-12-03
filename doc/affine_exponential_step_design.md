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
