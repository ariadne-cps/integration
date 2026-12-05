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
        const auto radius = certify_contractive_correction({{full, full}}, trial);
        ARIADNE_TESTING_PROVE(radius.has_value());
        const auto theoretical = X(1u, dp)/X(24u, dp);
        ARIADNE_TESTING_PROVE(radius.value() >= theoretical.lower_raw());
        ARIADNE_TESTING_PROVE(radius.value() <= theoretical.upper_raw());
        const X exact_error = exp(X(0.25_x, dp))-X(1.25_x, dp);
        ARIADNE_TESTING_PROVE(radius.value() >= exact_error.upper_raw());
        const PosteriorCorrectionBounds first{FloatDP(0.0078125_x, dp), FloatDP(0.125_x, dp)};
        const auto local = localize_posterior_correction(first, radius.value());
        ARIADNE_TESTING_PROVE(local.has_value());
        ARIADNE_TESTING_PROVE(local.value() < radius.value());
        const X first_error = exp(X(0.125_x, dp))-X(1.125_x, dp);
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
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({{noncontractive, noncontractive}}, one).has_value());
        const PosteriorCorrectionBounds boundary{half, half};
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({{boundary, boundary}}, one).has_value());
        const PosteriorCorrectionBounds invalid{FloatDP(-1, dp), zero};
        ARIADNE_TESTING_PROVE(!posterior_correction_image(invalid, one).has_value());
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({{boundary, invalid}}, one).has_value());
        ARIADNE_TESTING_PROVE(!certify_contractive_correction({}, one).has_value());
    }

    //! \brief Distinct tube and endpoint observations use one global certificate.
    void test_localization() {
        const FloatDP trial(0.25_x, dp);
        const PosteriorCorrectionBounds first{FloatDP(0.0625_x, dp), FloatDP(0.25_x, dp)};
        const PosteriorCorrectionBounds last{FloatDP(0.03125_x, dp), FloatDP(0.125_x, dp)};
        const PosteriorCorrectionBounds endpoint{FloatDP(0.015625_x, dp), FloatDP(0.0625_x, dp)};
        const auto radius = certify_contractive_correction({{first, last}, {last, endpoint}}, trial);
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
            {{local, local}, {global_second, global_second}, {global_third, global_third}}, trial).has_value());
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
                    (exp(X(static_cast<unsigned>(i+1u), dp)*X(half))-X(unit));
                ARIADNE_TESTING_PROVE(slab.endpoint >= exact_error.upper_raw());
            }
        }
        // A fourth slab cannot be certified in the same trial ball.
        ARIADNE_TESTING_PROVE(!certify_sequential_correction(
            {transfer, transfer, transfer, transfer}, trial).has_value());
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
            unit, half, {FloatDP(0.015625_x, dp), half}};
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
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_posterior_correction");
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_classical_picard);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_inclusion_and_rejection);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_localization);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_sequential_contraction);
    ARIADNE_TESTING_ADD_TEST(TestPosteriorCorrection, test_sequential_endpoint_transfer);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
