/***************************************************************************
 *            test_polynomial_procedure.cpp
 *
 *  Copyright  2008-20  Pieter Collins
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file tests/test_polynomial_procedure.cpp
 *  @brief Test the private polynomial recurrence via its public integrator.
 */

#include "../src/affine_step_profile.hpp"
#include "function/function.hpp"
#include "function/taylor_model.hpp"
#include "integration/integrator.hpp"
#include "integration/validated_integration_request.hpp"
#include "logging/logging.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

class TestPolynomialProcedure : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Exercise the common recurrence and independent certificate.
    Void test_common_certified_procedure_recurrence() {
        using X = FloatDPBounds;
        using IntegrationDetail::AffineProfileEvent;
        using IntegrationDetail::AffineProfileStage;
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const StepSizeType cap(0.00390625_x);
        for (auto construction: {GradedTaylorSeriesCandidate::DIRECT,
                                 GradedTaylorSeriesCandidate::TAYLOR_PATCH}) {
            GradedTaylorSeriesIntegrator solver(step_maximum_error = 1e-6);
            solver.set_minimum_spacial_order(2u);
            solver.set_maximum_spacial_order(2u);
            solver.set_minimum_temporal_order(2u);
            solver.set_maximum_temporal_order(2u);
            solver.set_affine_preconditioning(AffinePreconditioningStrategy::QR, ExactDouble(1e-6));
            solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
            solver.set_candidate_construction(construction);
            for (Nat kind: {0u, 1u, 2u, 3u}) {
                const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction(
                    {kind == 0u ? sqr(x) - x : kind == 1u ? 1 / x
                                                          : sin(x)});
                const ExactBoxType domain = kind == 0u ? ExactBoxType{
                                                             {0.375_x, 0.625_x}
                }
                                          : kind == 3u ? ExactBoxType{{-0.125_x, 0.125_x}}
                                                       : ExactBoxType{{0.875_x, 1.125_x}};
                const X x0(kind == 0u ? 0.5_x : kind == 3u ? 0.0_x
                                                           : 1.0_x,
                           dp);
                ARIADNE_TESTING_NOTE("Common recurrence field kind=" << kind
                                                                     << ", construction=" << (construction == GradedTaylorSeriesCandidate::DIRECT ? "DIRECT" : "TAYLOR_PATCH"));
                const auto initial = solver.function_factory().create_identity(domain);
                const ValidatedIntegrationRequest request(field, initial, suggest(cap));
                const auto quiet = solver.step(request);
                IntegrationDetail::AffineStepProfile profile;
                const auto step = [&] {
                    const IntegrationDetail::ScopedAffineStepProfile scope(&profile);
                    return solver.step(request);
                }();
                ARIADNE_TESTING_EXPECT_GREATER(
                    profile.measurements[static_cast<std::size_t>(AffineProfileStage::CentreProposal)].calls, 0u);
                ARIADNE_TESTING_EXPECT_GREATER(
                    profile.events[static_cast<std::size_t>(AffineProfileEvent::GronwallLocalAccepted)], 0u);
                ARIADNE_TESTING_EXPECT_EQUAL(
                    profile.measurements[static_cast<std::size_t>(AffineProfileStage::SeriesRecurrence)].calls, 0u);
                ARIADNE_TESTING_PROVE(step.has_affine_continuation());
                ARIADNE_TESTING_EXPECT_GREATER(step.time_step(), StepSizeType(0u));
                ARIADNE_TESTING_EXPECT_LESS_EQUAL(step.time_step(), cap);
                ARIADNE_TESTING_EXPECT_EQUAL(step.time_step(), quiet.time_step());
                ARIADNE_TESTING_PROVE(cast_exact_box(step.reach()) == cast_exact_box(quiet.reach()));
                ARIADNE_TESTING_PROVE(cast_exact_box(step.evolve()) == cast_exact_box(quiet.evolve()));
                ARIADNE_TESTING_PROVE(definitely(is_bounded(step.reach())));
                ARIADNE_TESTING_PROVE(definitely(is_bounded(step.evolve())));
                ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), domain);
                const Vector<X> point({x0});
                const auto exact = [&](const StepSizeType& time) -> X {
                    const X t(time, dp);
                    if (kind == 0u) {
                        return X(1, dp) / (X(1, dp) + exp(t));
                    }
                    if (kind == 1u) {
                        return sqrt(X(1, dp) + 2 * t);
                    }
                    if (kind == 3u) {
                        return X(0, dp);
                    }
                    return 2 * atan(exp(t) * tan(hlf(x0)));
                };
                for (const auto& time: {StepSizeType(0u), hlf(step.time_step()), step.time_step()}) {
                    const auto sections = step.reach_sections(time);
                    ARIADNE_TESTING_PROVE(!sections.empty());
                    for (const auto& section: sections) {
                        ARIADNE_TESTING_EXPECT_EQUAL(section.domain(), domain);
                        ARIADNE_TESTING_PROVE(refines(exact(time), section(point)[0u]));
                    }
                }
                ARIADNE_TESTING_PROVE(refines(exact(step.time_step()), step.evolve_model()(point)[0u]));
            }
        }
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_polynomial_procedure");
    ARIADNE_TESTING_ADD_TEST(TestPolynomialProcedure, test_common_certified_procedure_recurrence);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
