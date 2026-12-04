# Posterior Taylor integration design

## 2026-12-04 — Classical Picard correction backend

The graded exponential residual correction 99e8c40 passed all 18
functional CI checks. The new PosteriorTaylorIntegrator is an independent
classical solver implementing ValidatedStepIntegratorInterface. It
shares the scalar posterior correction theorem and graded candidate
construction with ExponentialSeriesIntegrator, not the exponential
convolution or semigroup bounds. Existing Taylor integrators, including
the preconditioned and bounded algorithms, retain their original code
paths and remain independent baselines.

### Candidate and certificate

Use the existing incremental Procedure/Graded<Differential> recurrence
at the initial state/parameter midpoint and absolute initial time,
through temporal degree m-1. Set L=0 in the generic residual-jet
constructor, giving r_j=h^j*j!*[s^j]f(Y(s),t0+s,a).
The classical flow polynomial is selected from

    p(x0,a,s)=x0+s*sum_{j=0}^{m-1} r_j(x0,a)*(s/h)^j/(j+1)!.

Horner construction uses validated Taylor arithmetic; the exact point
polynomial is then selected. Its coefficients are not assumed to be
exact flow coefficients. Compute E0=||x0-p(0)|| and
D=||f(p,t0+s,a)-p'(s)|| by independent validated Taylor operations.
Only the selected zero-error polynomial is differentiated. All later
evaluation, derivative and truncation roundoff enters the defect.
Keep the spatial and temporal orders independent; defect evaluation
uses total degree spatial+temporal. Require exact DP representation
of h and h/2 for the scaled time derivative.

For each fixed (x0,a) the continuous correction satisfies

    e(s)=x0-p(0)+int_0^s (f(p(v)+e(v),t0+v,a)-p'(v)) dv.

On the convex candidate range expanded by trial radius r, use the
state-Jacobian infinity norm eta (no clock or parameter derivatives).
For the full step, B=E0+h*D and Q=h*eta. The shared scalar theorem
checks Q<1 and B+Q*r<r and returns a certified refined radius.
This proves existence and uniqueness on the ball under the C1 field
contract without an a priori flow bound. Attach the correction once
to the single reach patch and separately to the endpoint evaluated
from the chosen polynomial; check final native errors against the
requested tolerance. The trial radius is three quarters of tolerance.
An explicitly supplied bound is checked against the certified tube.
Adaptive autonomous requests halve the duration when inconclusive;
fixed steps never silently shrink. Ordinary and symbolic continuation
use the existing common compositors, not solver-specific policies.

This is a contraction-based adaptation of candidate/remainder
validation motivated by Chen and Sankaranarayanan, RTSS 2016,
Section II-A and Chen's 2015 thesis Sections 3.3.1/3.3.3, not the full
functional Taylor-model inclusion method. Doxygen includes this
distinction. The cross-step symbolic propagation of Section III
remains independent. The helper headers are renamed to
graded_flow_candidate.hpp and state_jacobian_bound.hpp to make their
method-neutral use explicit; the exponential numerical path and
bounder are unchanged.

### Tests and limitations

Add native analytic tests for x'=x^2 on a nontrivial initial interval,
timed parametric two-step ordinary continuation for x'=t+a,
symbolic continuation with a nonzero carried radius, and fixed
rejection past blowup plus adaptive retry. These tests are separate
from existing Taylor and exponential tests. No local build or
measurements have been performed; functional CI is required.
The method uses one time patch and a full-step scalar norm; it can
reject valid steps when contraction is inconclusive, particularly
for stiff fields. No adaptive order selection, functional interval
inclusion, or backend performance claims. Initial temporal order
range 1..9, spatial order 1..64, defaults six each. These choices
are for controlled initial comparisons, not optimized parameters.
No gitlink, Evolution, compiler flag or apply-format changes.
Next: native controlled comparisons of Taylor posterior, existing
graded Taylor, and exponential strategies; assess piecewise forcing
and Chen propagation on stiff nonlinear multi-step workloads.
