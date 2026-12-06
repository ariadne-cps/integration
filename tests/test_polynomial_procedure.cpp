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

#include <iostream>
#include <sstream>
#include <string>
#include <utility>

#include "function/function.hpp"
#include "function/taylor_model.hpp"
#include "integration/integrator.hpp"
#include "integration/validated_step_integrator.hpp"
#include "../src/affine_step_profile.hpp"
#include "logging/logging.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

// Capture synchronous logger diagnostics while preserving the runner's output
// destination and configuration, including --logtonull.
template<class F>
auto capture_diagnostics(F&& operation, unsigned verbosity = 100u) {
    std::ostringstream log;
    struct RestoreLogging {
        unsigned verbosity;
        bool multiline;
        TerminalTextTheme theme;
        std::streambuf* output;
        ~RestoreLogging() {
            std::clog.rdbuf(output);
            Logger::instance().configuration().set_verbosity(verbosity);
            Logger::instance().configuration().set_handles_multiline_output(multiline);
            Logger::instance().configuration().set_theme(theme);
        }
    } restore{Logger::instance().configuration().verbosity(),
              Logger::instance().configuration().handles_multiline_output(),
              Logger::instance().configuration().theme(), std::clog.rdbuf(log.rdbuf())};
    Logger::instance().configuration().set_verbosity(verbosity);
    Logger::instance().configuration().set_handles_multiline_output(false);
    Logger::instance().configuration().set_theme(TT_THEME_NONE);
    auto result = operation();
    return std::make_pair(std::move(result), log.str());
}

auto integrate_with_diagnostics(
    const ValidatedVectorMultivariateFunction& field,
    const ExactBoxType& domain, unsigned verbosity = 100u) {
    PreconditionedGradedTaylorSeriesIntegrator integrator(step_maximum_error = 1e-6);
    integrator.set_preconditioning(AffinePreconditioning::QR);
    integrator.set_minimum_spacial_order(2u);
    integrator.set_maximum_spacial_order(2u);
    integrator.set_minimum_temporal_order(2u);
    integrator.set_maximum_temporal_order(2u);
    integrator.set_diagnostics(true);
    return capture_diagnostics([&] {
        const auto initial = integrator.function_factory().create_identity(domain);
        return integrator.preconditioned_step(field, integrator.precondition(initial),
                               suggest(StepSizeType(0.00390625_x)));
    },
                               verbosity);
}

Bool diagnostic_reports(const std::string& log, const std::string& value) {
    const auto start = log.find("[CentrePolynomialDefectDiagnostic]");
    if (start == std::string::npos) {
        return false;
    }
    const auto end = log.find('\n', start);
    return log.substr(start, end - start).find(value) != std::string::npos;
}

class TestPolynomialProcedure : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    Void test_polynomial_operators() {
        // A quadratic polynomial exercises the fixed-order QR recurrence
        // and its exact-polynomial diagnostics through the public solver.
        // Avoid hlf(Graded<...>): its unrelated algebra implementation
        // asserts on the incremental series degree for this expression.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({sqr(x) - x});
        const ExactBoxType domain({
            {0.375_x, 0.625_x}
        });
        const auto [step, log] = integrate_with_diagnostics(field, domain);
        const auto [quiet_step, quiet_log] = integrate_with_diagnostics(field, domain, 0u);
        ARIADNE_TESTING_PROVE(quiet_log.find("[CentrePolynomialDefectDiagnostic]") == std::string::npos);
        ARIADNE_TESTING_PROVE(quiet_log.find("[AffineProcedureIterationDiagnostic]") == std::string::npos);
        ARIADNE_TESTING_EXPECT_EQUAL(quiet_step.time_step(), step.time_step());
        // Boolean diagnostics follow the stream's boolalpha setting.
        ARIADNE_TESTING_PROVE(
            diagnostic_reports(log, "exact_polynomial_available=true") ||
            diagnostic_reports(log, "exact_polynomial_available=1"));
        ARIADNE_TESTING_PROVE(
            diagnostic_reports(log, "exact_polynomial_degree="));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.flowpipe_mapping().range())));
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.evolved_mapping().range())));

        // x' = x^2-x and x(0)=1/2 have the exact solution
        // x(t)=1/(1+exp(t)). Check the actual validated endpoint.
        const FloatDPBounds h(step.time_step(), dp);
        const FloatDPBounds expected =
            FloatDPBounds(1, dp) /
            (FloatDPBounds(1, dp) + exp(h));
        const Vector<FloatDPBounds> point({FloatDPBounds(0.5_x, dp)});
        ARIADNE_TESTING_PROVE(
            refines(expected, step.evolved_mapping()(point)[0u]));
    }

    Void test_unsupported_polynomial_diagnostics() {
        // A nonpolynomial field can be converted to a Taylor-model
        // representation before the private Procedure analyser is invoked.
        // The resulting syntactic degree flag does NOT classify the original
        // differential equation. Check soundness of the public flow instead.
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction reciprocal =
            EffectiveVectorMultivariateFunction({1 / x});
        const ValidatedVectorMultivariateFunction sine =
            EffectiveVectorMultivariateFunction({sin(x)});
        const ExactBoxType domain({
            {0.875_x, 1.125_x}
        });
        // pow(x,3) is deliberately excluded: the earlier isolated
        // Procedure test only established that the degree analyser rejects
        // POW, not that the full graded integrator can evaluate it.
        // Requiring success here would silently broaden the solver contract.
        for (const auto& field: {reciprocal, sine}) {
            const auto [step, log] = integrate_with_diagnostics(field, domain);
            ARIADNE_TESTING_PROVE(
                diagnostic_reports(log, "recurrence_defect_range="));
            ARIADNE_TESTING_PROVE(definitely(is_bounded(step.flowpipe_mapping().range())));
            ARIADNE_TESTING_PROVE(definitely(is_bounded(step.evolved_mapping().range())));
        }
    }

    Void test_non_polynomial_recurrence_diagnostics() {
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field =
            EffectiveVectorMultivariateFunction({sin(x)});
        const ExactBoxType domain({
            {-0.125_x, 0.125_x}
        });
        const auto [step, log] = integrate_with_diagnostics(field, domain);
        // The recurrence's validated defect is an observable diagnostic,
        // regardless of whether the transformed Procedure is syntactically
        // polynomial after Taylor-model conversion.
        ARIADNE_TESTING_PROVE(
            diagnostic_reports(log, "recurrence_defect_range="));
        ARIADNE_TESTING_EXPECT_EQUAL(step.evolved_mapping().argument_size(), 1u);
        ARIADNE_TESTING_PROVE(definitely(is_bounded(step.flowpipe_mapping().range())));
        // x=0 is an equilibrium of the nonpolynomial ODE.
        const Vector<FloatDPBounds> point({FloatDPBounds(0, dp)});
        ARIADNE_TESTING_PROVE(
            refines(FloatDPBounds(0, dp), step.evolved_mapping()(point)[0u]));
    }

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
            solver.set_affine_preconditioning(AffinePreconditioning::QR, ExactDouble(1e-6));
            solver.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
            solver.set_candidate_construction(construction);
            for (Nat kind: {0u, 1u, 2u, 3u}) {
                const ValidatedVectorMultivariateFunction field = EffectiveVectorMultivariateFunction(
                    {kind == 0u ? sqr(x)-x : kind == 1u ? 1/x : sin(x)});
                const ExactBoxType domain = kind == 0u ? ExactBoxType{{0.375_x, 0.625_x}}
                    : kind == 3u ? ExactBoxType{{-0.125_x, 0.125_x}}
                                 : ExactBoxType{{0.875_x, 1.125_x}};
                const X x0(kind == 0u ? 0.5_x : kind == 3u ? 0.0_x : 1.0_x, dp);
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
                    if (kind == 0u) { return X(1, dp)/(X(1, dp)+exp(t)); }
                    if (kind == 1u) { return sqrt(X(1, dp)+2*t); }
                    if (kind == 3u) { return X(0, dp); }
                    return 2*atan(exp(t)*tan(hlf(x0)));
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
    ARIADNE_TESTING_ADD_TEST(TestPolynomialProcedure, test_polynomial_operators);
    ARIADNE_TESTING_ADD_TEST(TestPolynomialProcedure, test_common_certified_procedure_recurrence);
    ARIADNE_TESTING_ADD_TEST(TestPolynomialProcedure, test_unsupported_polynomial_diagnostics);
    ARIADNE_TESTING_ADD_TEST(TestPolynomialProcedure, test_non_polynomial_recurrence_diagnostics);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
