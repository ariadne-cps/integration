# Exponential flow bounder design

## 2026-12-03 — Residual-based a priori certification

Integration 5c71630 passed all 18 functional CI checks; the piecewise
symbolic continuation is verified. Start the nonlinear exponential
integration phase with an independent bounder. No changes to Evolution.

For f(x,t,a), choose a point DP matrix L from the state columns of the
midpoint Jacobian at the initial time and parameter midpoint. This is
a numerical split, not a claim that the Jacobian is constant. The
public exponential_linear_part helper is reusable by future nonlinear
integrators. All subsequent discrepancies are retained in the residual.
Use the centre c of the initial state box D, z=x-c, and write
z'=Lz+g(z,t,a), g=f(c+z,t,a)-Lz.

For an infinity-norm candidate ball B about c, let r0 bound D's radius,
F bound ||f(c,t,a)|| uniformly in time and fixed parameters, and eta
bound the induced infinity norm of the state Jacobian discrepancy
D_x f(B,T,A)-L. The mean-value theorem bounds the residual on B by
F+eta*rB, where rB bounds the actual outward-rounded box radius.

Let M bound sup_{0<=s<=h} ||exp(s L)|| and K bound
integral_0^h ||exp(s L)|| ds. Obtain both from the existing validated
logarithmic norm and semigroup kernels. Variation of constants bounds
the image radius by M*r0+K*(F+eta*rB). For every fixed initial state
and fixed parameter, the map on continuous paths in B has contraction
factor at most K*eta. Require K*eta <= the configured tolerance < 1
and image radius strictly less than the proposed radius. This proves
the existence and uniqueness of the solution in B (under the existing
C1 field contract) and encloses it uniformly. Return the image ball.
The proof is independent of the full-Jacobian norm and no cancellation
of interval evaluations of f-Lx is assumed.

Use exact dyadic retry steps; choose the point linear part only once per
bounder call. The candidate radius is 2*(M*r0+K*F) plus a small positive
margin, and rejected candidates cause halving. The current strategy is
intentionally simple: uniform infinity-norm boxes lose anisotropy,
and large centre forcing or nonnormal transient bounds can force
smaller steps even for affine flows. This is not a claim that the
bounder always succeeds on stiff systems. Future variants may use an
affine reference tube and componentwise residual bounds. Do not
introduce special-case invariants or enforce an artificial Euler
stability criterion. No requirement for the posterior series solver to
use an a priori bound when its independent inclusion proof suffices.

ExponentialBounder implements all BounderInterface overloads via
BounderBase, including explicit time and fixed parameters. Tests cover
a rotated stiff linear system, nonlinear scalar stiff decay, analytic
timed/parametric forcing, adaptive reduction and failure before blowup,
and invalid inputs. Compare accepted steps with EulerBounder in the
two stiff examples, without changing its implementation. Test and
benchmark execution pending. The next implementation should use
shared linearization, matrix phi functions and a residual certificate
for ExponentialSeriesIntegrator; preserve the alternative exponential
Picard approach for later comparison.

## 2026-12-03 — Complete Taylor model types at Jacobian instantiation

The functional CI for 41cf76a passed 9 of 18 checks: all Clang,
AppleClang and sanitizer jobs passed, while five GCC 13 and four MSVC
jobs failed. The supplied GCC 13 Coverage diagnostic identifies
std::is_convertible instantiations with incomplete TaylorModel types
when resolving f.jacobian in exponential_bounder.cpp. The function
interface declares overloads involving TaylorModel specializations;
the translation unit must see their definitions before instantiating
the Jacobian and differential templates. Include function/taylor_model.hpp
explicitly, as the existing bounder.cpp already does. No changes to
numerical algorithms, tests, tolerance, compiler flags or dependencies.
The correction does not require an inclusion order at the public API.
MSVC diagnostics have not been independently obtained. Compilation and
functional CI of this correction remain to be verified; do not start
the posterior series integrator until the functional regression is cleared.

## References

- M. Hochbruck and A. Ostermann, Exponential integrators, Acta Numerica
  19 (2010), 209-286, doi:10.1017/S0962492910000048.
- G. Dahlquist, Stability and Error Bounds in the Numerical Integration
  of Ordinary Differential Equations, 1959.

## 2026-12-03 — Functional validation and shared residual derivative

The correction bbfd0fd passed all 18 functional checks, including GCC,
MSVC, Clang, AppleClang, sanitizers and coverage. Move the unchanged
state-Jacobian discrepancy implementation to an internal inline helper
in src/exponential_residual.hpp for reuse by the independent a posteriori
ExponentialSeriesIntegrator. No numerical changes to ExponentialBounder.
See doc/exponential_series_integrator_design.md for the new proof and
its current limitations. Functional CI of the new milestone is pending.
