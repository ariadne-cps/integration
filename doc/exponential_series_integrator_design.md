# Exponential series integration design

## 2026-12-03 — First a posteriori solver and polynomial convolution

The previous ExponentialBounder correction bbfd0fd passed all 18
functional CI checks. This milestone implements an independent
a posteriori solver for fresh autonomous single-valued equations.
No changes to Evolution or dependencies.

### Reference construction

Generalize the affine temporal representation to the forced linear
reference y'=L*y+r(x0,t), y(0)=x0, where L is a finite point
matrix and the residual forcing is a polynomial in normalized time
u=t/h with point-coefficient spatial polynomials r_j(x0):

    r(x0,t) = sum_j r_j(x0) * (t/h)^j / j!

For each exact time t, variation of constants yields

    y(t) = exp(t L)*x0 + sum_j t*(t/h)^j*phi_(j+1)(t L)*r_j(x0).

No inverse or global Taylor expansion of the stiff transient is needed.
All coefficient patches must have the original state domain and zero
uniform error: they define a deterministic reference, not a bound on
an unknown time-dependent forcing. Matrix-phi and representation errors
are enclosed by native validated arithmetic.

For a slab [a,a+d], v=(t-a)/d, let Q_k be the coefficient of v^k
in the forcing polynomial and C_k=y^(k)(a)*d^k/k!.
Then (k+1) C_(k+1)=d L C_k+d Q_k. If the temporal slab degree
m is at least the forcing degree, y^(m+1) evolves homogeneously.
The same integral Taylor tail proof as in the affine kernel bounds
the tail by sup_[0,d] ||exp(s L)|| * sup_x0 ||C_(m+1)(x0)||.
Compute the slab origin and endpoint independently using phi
functions. Reuse the affine kernel's finite/accuracy checks,
subdivision and common-step assembly, retaining its original optimized
constant-vector recurrence. Spatial coefficient cutoff is removed
before introducing time; do not conflate temporal representation
degree with spatial approximation degree.

### First nonlinear candidate and independent proof

Choose the existing point midpoint Jacobian L. For g=f-L*x,
construct a validated spatial Taylor model of g(x0) using a graded
sweeper and select its exact point polynomial p(x0); retain the
discarded uniform error eps. This is the degree-zero temporal
forcing of the first series candidate. The polynomial convolution
kernel already supports higher-order residual forcing; the solver
does not yet construct or refine higher temporal orders.

Let y be the exact reference with forcing p. Its native patches
enclose it; d bounds ||y-x0|| over the entire step. The trial
domain is the convex hull of the initial box and the reference
tube expanded by a correction radius r. Let eta bound ||Dg||
there using the same state-Jacobian discrepancy helper as
ExponentialBounder. The mean-value theorem gives

    ||g(y+e)-p(x0)|| <= eps+eta*(d+r)   for ||e||<=r.

Let K be the validated integral semigroup bound computed from
the infinity logarithmic norm of L. For every fixed x0, the
continuous-path correction operator

    e(t)=int_0^t exp((t-s)L)*(g(y(s)+e(s))-p(x0)) ds

is a contraction if q=K*eta<1 and a self-map if
B=K*(eps+eta*d)+q*r<r. This certifies existence and uniqueness
under the existing C1 field contract, without an a priori bounder.
Once the fixed point is known to exist, ||e|| <=
min(B,K*(eps+eta*d)/(1-q)) with validated arithmetic. Add this
uniform correction once to each reference patch and independently
computed endpoint. Recompute the reach/evolve boxes. No differentiation
of the unknown uniform model error, and no use of exp(t L) as
the full nonlinear derivative.

Use one eighth of the requested error for the representation and
three quarters for the trial correction; the actual final Taylor
error is checked against the full tolerance. These are initial
conservative resource-allocation choices, not optimized constants.
The initial forcing estimate may be conservative because the
reference displacement and residual Jacobian are bounded uniformly;
a high-order residual approximation and per-slab defect evaluation
are the next milestones. A stiff affine or sufficiently weakly
nonlinear problem may certify a large step, but there is no
general guarantee. Adaptive requests halve the duration on an
inconclusive certificate; fixed requests throw rather than silently
shortening the step. The common request interface rejects prior
mappings, explicit time, parameters and multifunctions for now.
An explicitly supplied bound is checked against the certified tube.
The solver is distinct from ExponentialBounder and the prospective
ExponentialPicardIntegrator.

Tests cover exact singular polynomial forcing (phi_1 through phi_3),
a stiff phi_2 reference with multiple slabs, a genuinely nonlinear
stiff scalar equation over a unit step, and rejection before blowup
plus adaptive retry. Exact dyadic references use inclusion; rounded
transcendental reference checks use overlap for the standalone
reference and inclusion where the nonlinear enclosure has a
positive certified correction. No local compilation, timing or
CI results yet for this commit. Next: verify all functional jobs;
then construct and refine higher temporal residual coefficients
without globally expanding the stiff semigroup, improve the
defect certificate, add timed/parametric and continuation support,
and benchmark against GradedTaylorSeriesIntegrator.
