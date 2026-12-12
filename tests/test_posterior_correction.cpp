/***************************************************************************
 *            tests/test_posterior_correction.cpp
 *
 *  Copyright  2026  Luca Geretti
 *
 ****************************************************************************/

/*
 *  This file is part of Ariadne Integration.
 *
 *  Ariadne Integration is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  Ariadne Integration is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file tests/test_posterior_correction.cpp
 *  @brief Tests of method-independent correction certificates.
 */

#include "../src/state_jacobian_bound.hpp"
#include "../src/vector_posterior_correction.hpp"
#include "integration/posterior_correction.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

using X = FloatDPBounds;

//! \brief Exercise the correction proof without an exponential integrator.
class TestPosteriorCorrection : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Ordinary Picard operator for x'=x, x(0)=1, h=1/4.
    //! \details For the polynomial p(t)=1+t, the correction map is
    //! T(e)(t)=t^2/2+integral_0^t e(s) ds. Its full-step defect is 1/32
    //! and Lipschitz constant 1/4. The certified radius encloses the
    //! exact analytic error without any matrix exponential calculation.
    void test_classical_picard() {
        const FloatDP trial(0.0625_x, dp);
        const PosteriorCorrectionBounds full{FloatDP(0.03125_x, dp), FloatDP(0.25_x, dp)};
        const auto radius = certify_contractive_correction({
                                                               {full, full}
        },
                                                           trial);
        ARIADNE_TESTING_PROVE(radius.has_value());
        const auto theoretical = X(1u, dp) / X(24u, dp);
        ARIADNE_TESTING_PROVE(radius.value() >= theoretical.lower_raw());
        ARIADNE_TESTING_PROVE(radius.value() <= theoretical.upper_raw());
        const X exact_error = exp(X(0.25_x, dp)) - X(1.25_x, dp);
        ARIADNE_TESTING_PROVE(radius.value() >= exact_error.upper_raw());
        const PosteriorCorrectionBounds first{FloatDP(0.0078125_x, dp), FloatDP(0.125_x, dp)};
        const auto local = localize_posterior_correction(first, radius.value());
        ARIADNE_TESTING_PROVE(local.has_value());
        ARIADNE_TESTING_PROVE(local.value() < radius.value());
        const X first_error = exp(X(0.125_x, dp)) - X(1.125_x, dp);
        ARIADNE_TESTING_PROVE(local.value() >= first_error.upper_raw());
    }

    //! \brief Self-inclusion is separate from the optional contraction proof.
    void test_inclusion_and_rejection() {
        const FloatDP zero(0u, dp);
        const FloatDP one(1u, dp);
        const FloatDP half(0.5_x, dp);
        const PosteriorCorrectionBounds noncontractive{zero, one};
        ARIADNE_TESTING_PROVE(posterior_strict_self_inclusion(half, one));
        ARIADNE_TESTING_PROVE(!posterior_strict_self_inclusion(one, one));
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({
                                                                  {noncontractive, noncontractive}
        },
                                                              one)
                                   .has_value());
        const PosteriorCorrectionBounds boundary{half, half};
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({
                                                                  {boundary, boundary}
        },
                                                              one)
                                   .has_value());
        const PosteriorCorrectionBounds invalid{FloatDP(-1, dp), zero};
        ARIADNE_TESTING_PROVE(!posterior_correction_image(invalid, one).has_value());
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({
                                                                  {boundary, invalid}
        },
                                                              one)
                                   .has_value());
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({}, one).has_value());
    }

    //! \brief Invalid radii and overflowing images are rejected, not certified.
    void test_invalid_radius_and_overflow_rejection() {
        const FloatDP zero(0u, dp);
        const FloatDP one(1u, dp);
        const FloatDP negative(-1, dp);
        const FloatDP huge = FloatDP::max(dp);
        const PosteriorCorrectionBounds valid{one, zero};
        // A negative trial radius is invalid even with valid bounds.
        ARIADNE_TESTING_PROVE(!posterior_correction_image(valid, negative).has_value());
        // Self-inclusion rejects an invalid image or an invalid trial radius.
        ARIADNE_TESTING_PROVE(!posterior_strict_self_inclusion(negative, one));
        ARIADNE_TESTING_PROVE(!posterior_strict_self_inclusion(one, negative));
        ARIADNE_TESTING_PROVE(!posterior_strict_self_inclusion(FloatDP::inf(dp), one));
        // max + max*max overflows to infinity under outward rounding.
        const PosteriorCorrectionBounds overflowing{huge, huge};
        ARIADNE_TESTING_PROVE(!posterior_correction_image(overflowing, huge).has_value());
        ARIADNE_TESTING_PROVE(!posterior_correction_image(valid, FloatDP::inf(dp)).has_value());
        // An invalid trial radius rejects the global certificate.
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({
                                                                  {valid, valid}
        },
                                                              negative)
                                   .has_value());
        // A valid endpoint with an overflowing tube still rejects the certificate.
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({
                                                                  {overflowing, valid}
        },
                                                              one)
                                   .has_value());
        // Localization propagates an overflowing image as nullopt.
        ARIADNE_TESTING_PROVE(!localize_posterior_correction(overflowing, one).has_value());
        // A localized image not smaller than the global radius returns the radius.
        const FloatDP half(0.5_x, dp);
        const PosteriorCorrectionBounds tight{zero, one};
        const auto localized = localize_posterior_correction(tight, half);
        ARIADNE_TESTING_PROVE(localized.has_value());
        ARIADNE_TESTING_PROVE(localized.value() == half);
        // An invalid trial radius rejects the sequential certificate.
        const PosteriorSlabTransferBounds transfer{one, one, valid};
        ARIADNE_TESTING_PROVE(!certify_sequential_correction({transfer}, negative).has_value());
        // An invalid local bound rejects before any image is computed.
        const PosteriorSlabTransferBounds bad_local{
            one, one, {negative, zero}
        };
        ARIADNE_TESTING_PROVE(!certify_sequential_correction({bad_local}, one).has_value());
        // A negative semigroup factor makes the propagated defect invalid.
        const PosteriorSlabTransferBounds bad_factor{negative, one, valid};
        ARIADNE_TESTING_PROVE(!certify_sequential_correction({bad_factor}, one).has_value());
        const PosteriorSlabTransferBounds bad_endpoint_factor{one, negative, valid};
        ARIADNE_TESTING_PROVE(!certify_sequential_correction({bad_endpoint_factor}, one).has_value());
    }

    //! \brief Distinct tube and endpoint observations use one global certificate.
    void test_localization() {
        const FloatDP trial(0.25_x, dp);
        const PosteriorCorrectionBounds first{FloatDP(0.0625_x, dp), FloatDP(0.25_x, dp)};
        const PosteriorCorrectionBounds last{FloatDP(0.03125_x, dp), FloatDP(0.125_x, dp)};
        const PosteriorCorrectionBounds endpoint{FloatDP(0.015625_x, dp), FloatDP(0.0625_x, dp)};
        const auto radius = certify_contractive_correction({
                                                               {first,     last},
                                                               { last, endpoint}
        },
                                                           trial);
        ARIADNE_TESTING_PROVE(radius.has_value());
        const auto end = localize_posterior_correction(endpoint, radius.value());
        ARIADNE_TESTING_PROVE(end.has_value());
        ARIADNE_TESTING_PROVE(end.value() < radius.value());
    }

    //! \brief Local contractions certify a path rejected by the global test.
    //! \details For e'=1/64+e/2, e(0)=0, use three unit slabs.
    //! The global integral Lipschitz bound is 3/2, but each local
    //! bound is 1/2. Exact dyadic local radii are 1/32, 3/32, 7/32.
    void test_sequential_contraction() {
        const FloatDP unit(1u, dp);
        const FloatDP half(0.5_x, dp);
        const FloatDP trial(0.25_x, dp);
        const PosteriorCorrectionBounds local{FloatDP(0.015625_x, dp), half};
        const PosteriorSlabTransferBounds transfer{unit, unit, local};
        const PosteriorCorrectionBounds global_second{FloatDP(0.03125_x, dp), unit};
        const PosteriorCorrectionBounds global_third{FloatDP(0.046875_x, dp), FloatDP(1.5_x, dp)};
        ARIADNE_TESTING_PROVE(!certify_contractive_correction(
                                   {
                                       {        local,         local},
                                       {global_second, global_second},
                                       { global_third,  global_third}
        },
                                   trial)
                                   .has_value());
        const auto radii = certify_sequential_correction({transfer, transfer, transfer}, trial);
        ARIADNE_TESTING_PROVE(radii.has_value());
        if (radii.has_value()) {
            ARIADNE_TESTING_EXPECT_EQUAL(radii.value().size(), std::size_t(3u));
            const FloatDP expected[] = {FloatDP(0.03125_x, dp), FloatDP(0.09375_x, dp),
                                        FloatDP(0.21875_x, dp)};
            for (SizeType i = 0u; i != 3u; ++i) {
                const auto& slab = radii.value()[i];
                ARIADNE_TESTING_PROVE(slab.tube == expected[i]);
                ARIADNE_TESTING_PROVE(slab.endpoint == expected[i]);
                const X exact_error = X(0.03125_x, dp) *
                                      (exp(X(static_cast<unsigned>(i + 1u), dp) * X(half)) - X(unit));
                ARIADNE_TESTING_PROVE(slab.endpoint >= exact_error.upper_raw());
            }
        }
        // A fourth slab cannot be certified in the same trial ball.
        ARIADNE_TESTING_PROVE(!certify_sequential_correction(
                                   {transfer, transfer, transfer, transfer}, trial)
                                   .has_value());
        ARIADNE_TESTING_PROVE(!certify_sequential_correction({}, trial).has_value());
        const PosteriorSlabTransferBounds invalid{FloatDP(-1, dp), unit, local};
        ARIADNE_TESTING_PROVE(!certify_sequential_correction({invalid}, trial).has_value());
    }

    //! \brief Carry the localized endpoint, not the uniform slab radius.
    void test_sequential_endpoint_transfer() {
        const FloatDP unit(1u, dp);
        const FloatDP half(0.5_x, dp);
        const FloatDP trial(0.25_x, dp);
        const PosteriorSlabTransferBounds transfer{
            unit, half, {FloatDP(0.015625_x, dp), half}
        };
        const auto radii = certify_sequential_correction({transfer, transfer, transfer}, trial);
        ARIADNE_TESTING_PROVE(radii.has_value());
        if (radii.has_value()) {
            const auto& second = radii.value()[1u];
            const auto& third = radii.value()[2u];
            ARIADNE_TESTING_PROVE(second.tube == FloatDP(0.09375_x, dp));
            ARIADNE_TESTING_PROVE(second.endpoint == FloatDP(0.078125_x, dp));
            ARIADNE_TESTING_PROVE(third.tube == FloatDP(0.1875_x, dp));
            ARIADNE_TESTING_PROVE(third.endpoint == FloatDP(0.1484375_x, dp));
        }
    }

    //! \brief A stiff coordinate is damped rather than charged to every component.
    //! \details Compare e_1'= -128 e_1 + 1/64 and e_2'= e_1 - e_2.
    //! The infinity-log-norm of C is zero, so a scalar 1/64 defect
    //! bound cannot fit in a 1/128 trial ball over a unit interval.
    void test_comparison_damping() {
        const FloatDP zero(0u, dp);
        const FloatDP trial(0.0078125_x, dp);
        const FloatDP forcing(0.015625_x, dp);
        Matrix<X> comparison(2u, 2u, X(zero));
        comparison[0u][0u] = X(-128, dp);
        comparison[1u][0u] = X(1u, dp);
        comparison[1u][1u] = X(-1, dp);
        const PosteriorCorrectionBounds scalar{forcing, zero};
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({
                                                                  {scalar, scalar}
        },
                                                              trial)
                                   .has_value());
        const auto radii = IntegrationDetail::certify_comparison_slab(
            comparison, {zero, zero}, {forcing, zero}, X(1u, dp), trial);
        ARIADNE_TESTING_PROVE(radii.has_value());
        if (radii.has_value()) {
            const X one(1u, dp);
            const X fast = exp(X(-128, dp));
            const X slow = exp(X(-1, dp));
            const X exact_first = X(forcing) * (one - fast) / X(128u, dp);
            const X exact_second = X(forcing) / X(128u, dp) *
                                   ((one - slow) - (slow - fast) / X(127u, dp));
            ARIADNE_TESTING_PROVE(radii->endpoint[0u] >= exact_first.upper_raw());
            ARIADNE_TESTING_PROVE(radii->endpoint[1u] >= exact_second.upper_raw());
            for (SizeType i = 0u; i != 2u; ++i) {
                ARIADNE_TESTING_PROVE(radii->endpoint[i] <= radii->tube[i]);
                ARIADNE_TESTING_PROVE(radii->tube[i] < FloatDP(0.00048828125_x, dp));
            }
        }
    }

    //! \brief Non-finite Jacobian discrepancies and overflowing row sums are rejected.
    void test_residual_lipschitz_rejection() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
        const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
        const EffectiveVectorMultivariateFunction field({x + y});
        const BoxDomainType arguments{
            {-1, 1},
            {-1, 1}
        };
        const Matrix<X> zero_linear(1u, 2u, X(0u, dp));
        ARIADNE_TESTING_PROVE(IntegrationDetail::residual_lipschitz(field, arguments, zero_linear).has_value());
        // A non-finite linear entry makes the discrepancy non-finite.
        Matrix<X> bad_linear(1u, 2u, X(0u, dp));
        bad_linear[0u][0u] = X(FloatDP::inf(dp));
        ARIADNE_TESTING_PROVE(!IntegrationDetail::residual_lipschitz(field, arguments, bad_linear).has_value());
        // Finite discrepancies whose row sum overflows are also rejected.
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        const EffectiveVectorMultivariateFunction huge({x * dbl_max + y * dbl_max});
        ARIADNE_TESTING_PROVE(!IntegrationDetail::residual_lipschitz(huge, arguments, zero_linear).has_value());
        // A Jacobian entry that is itself non-finite over the box is rejected.
        const auto one = EffectiveScalarMultivariateFunction::constant(2u, 1u);
        const auto half = EffectiveScalarMultivariateFunction::constant(2u, 0.5_x);
        const EffectiveVectorMultivariateFunction singular({one / (x - half)});
        ARIADNE_TESTING_PROVE(!IntegrationDetail::residual_lipschitz(singular, arguments, zero_linear).has_value());
    }

    //! \brief Malformed comparison-slab inputs are rejected with nullopt.
    void test_comparison_slab_rejection() {
        using IntegrationDetail::certify_comparison_slab;
        const FloatDP zero(0u, dp);
        const FloatDP one(1u, dp);
        Matrix<X> comparison(2u, 2u, X(zero));
        comparison[0u][0u] = X(-1, dp);
        comparison[1u][0u] = X(1u, dp);
        comparison[1u][1u] = X(-1, dp);
        // Non-square comparison matrix.
        const Matrix<X> rectangular(2u, 3u, X(zero));
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(rectangular, {zero, zero}, {zero, zero}, X(one), one).has_value());
        const Matrix<X> empty(0u, 0u, X(zero));
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(empty, {}, {}, X(one), one).has_value());
        // Wrong-size incoming vector and invalid trial radius.
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(comparison, {zero}, {zero, zero}, X(one), one).has_value());
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(comparison, {zero, zero}, {zero, zero}, X(one), FloatDP(-1, dp)).has_value());
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(comparison, {zero, zero}, {zero}, X(one), one).has_value());
        // The slab length must be finite and positive.
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(comparison, {zero, zero}, {zero, zero}, X(zero), one).has_value());
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(comparison, {zero, zero}, {zero, zero}, X(one, FloatDP::inf(dp)), one).has_value());
        // Incoming error and forcing are independently required to be nonnegative.
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(comparison, {FloatDP(-1, dp), zero}, {zero, zero}, X(one), one).has_value());
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(comparison, {zero, zero}, {zero, FloatDP(-1, dp)}, X(one), one).has_value());
        // Non-singleton comparison entry.
        Matrix<X> wide = comparison;
        wide[0u][0u] = X(FloatDP(-1, dp), FloatDP(-0.5_x, dp));
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(wide, {zero, zero}, {zero, zero}, X(one), one).has_value());
        // A failed matrix exponential of the comparison slab is inconclusive.
        const ExactDouble dbl_max(std::numeric_limits<double>::max());
        Matrix<X> huge(2u, 2u, X(zero));
        huge[0u][0u] = X(FloatDP(dbl_max, dp));
        huge[1u][1u] = X(-1, dp);
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(huge, {one, zero}, {zero, zero}, X(one), FloatDP(2u, dp)).has_value());
        // A rate that overflows to infinity is inconclusive.
        Matrix<X> overflow(2u, 2u, X(zero));
        overflow[0u][1u] = X(one);
        overflow[1u][1u] = X(-1, dp);
        const FloatDP big(ExactDouble(0.75 * std::numeric_limits<double>::max()), dp);
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(overflow, {zero, big}, {FloatDP(dbl_max, dp), zero}, X(one), FloatDP(dbl_max, dp)).has_value());
        // A successful phi whose integral factor overflows the horizon is inconclusive.
        const FloatDP tiny = FloatDP(ExactDouble(1.0 / std::numeric_limits<double>::max()), dp);
        Matrix<X> small(1u, 1u, X(tiny));
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(small, {FloatDP(0.125_x, dp)}, {zero}, X(FloatDP(dbl_max, dp)), one).has_value());
        // The integral and forcing are finite separately, but their product
        // over a length-two slab cannot fit in a strict finite trial box.
        const Matrix<X> stationary(1u, 1u, X(zero));
        const FloatDP large_forcing(0x1p1023_x, dp);
        ARIADNE_TESTING_PROVE(!certify_comparison_slab(stationary, {zero}, {large_forcing},
                                                       X(2u, dp), FloatDP::max(dp))
                                   .has_value());
    }

    //! \brief Uniform bounds must cover interior times, not just endpoints.
    //! \details From (1/8,0), w=(exp(-t)/8,t*exp(-t)/8).
    void test_comparison_incoming() {
        const FloatDP zero(0u, dp);
        const FloatDP initial(0.125_x, dp);
        const FloatDP trial(0.25_x, dp);
        Matrix<X> comparison(2u, 2u, X(zero));
        comparison[0u][0u] = X(-1, dp);
        comparison[1u][0u] = X(1u, dp);
        comparison[1u][1u] = X(-1, dp);
        const auto radii = IntegrationDetail::certify_comparison_slab(
            comparison, {initial, zero}, {zero, zero}, X(1u, dp), trial);
        ARIADNE_TESTING_PROVE(radii.has_value());
        if (radii.has_value()) {
            const X exact_end = X(initial) * exp(X(-1, dp));
            const X half(0.5_x, dp);
            const X exact_middle = X(initial) * half * exp(-half);
            ARIADNE_TESTING_PROVE(radii->tube[0u] >= initial);
            ARIADNE_TESTING_PROVE(radii->tube[1u] >= exact_middle.upper_raw());
            ARIADNE_TESTING_PROVE(radii->endpoint[0u] >= exact_end.upper_raw());
            ARIADNE_TESTING_PROVE(radii->endpoint[1u] >= exact_end.upper_raw());
            ARIADNE_TESTING_PROVE(radii->endpoint[0u] < initial);
        }
        const auto uncertain = IntegrationDetail::certify_comparison_slab(
            comparison, {initial, zero}, {zero, zero},
            X(FloatDP(0.5_x, dp), FloatDP(1u, dp)), trial);
        ARIADNE_TESTING_PROVE(uncertain.has_value());
        if (uncertain.has_value()) {
            ARIADNE_TESTING_PROVE(uncertain->endpoint[0u] == uncertain->tube[0u]);
            ARIADNE_TESTING_PROVE(uncertain->endpoint[1u] == uncertain->tube[1u]);
        }
        // At equilibrium near the largest finite number, the tube formula
        // is exact even if the two outward-rounded endpoint terms overflow.
        const FloatDP equilibrium(0x1.ffffffffffffep1023_x, dp);
        const Matrix<X> damping(1u, 1u, X(-1, dp));
        const auto equilibrated = IntegrationDetail::certify_comparison_slab(
            damping, {equilibrium}, {equilibrium}, X(1u, dp), FloatDP::max(dp));
        ARIADNE_TESTING_REQUIRE(equilibrated.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(equilibrated->tube[0u], equilibrium);
        ARIADNE_TESTING_EXPECT_EQUAL(equilibrated->endpoint[0u], equilibrium);

        ARIADNE_TESTING_PROVE(!IntegrationDetail::certify_comparison_slab(
                                   comparison, {initial, zero}, {zero, zero}, X(1u, dp), initial)
                                   .has_value());
        comparison[0u][1u] = X(-1, dp);
        ARIADNE_TESTING_PROVE(!IntegrationDetail::certify_comparison_slab(
                                   comparison, {initial, zero}, {zero, zero}, X(1u, dp), trial)
                                   .has_value());
        Matrix<X> stationary(2u, 2u, X(zero));
        ARIADNE_TESTING_PROVE(!IntegrationDetail::certify_comparison_slab(
                                   stationary, {zero, zero}, {trial, zero}, X(1u, dp), trial)
                                   .has_value());
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_posterior_correction");
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_classical_picard);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_inclusion_and_rejection);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_invalid_radius_and_overflow_rejection);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_localization);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_sequential_contraction);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_sequential_endpoint_transfer);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_comparison_damping);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_comparison_incoming);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_residual_lipschitz_rejection);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_comparison_slab_rejection);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
