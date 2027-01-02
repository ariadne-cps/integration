/***************************************************************************
 *            tests/test_application_continuation.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file tests/test_application_continuation.cpp
 *  @brief Physical application continuation and paired implementation-path regressions.
 */

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "function/taylor_multifunction.hpp"
#include "integration/multifunction_integrator.hpp"
#include "integration/selected_inclusion_integrator.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-integration.hpp"
#include "../benchmarks/application_accuracy.hpp"
#include "../benchmarks/application_fixtures.hpp"
#include "../benchmarks/common.hpp"
#include "../benchmarks/implementation_path.hpp"
#include "ariadne-testing.hpp"
#include "common_equation_producers.hpp"

using namespace Ariadne;

namespace {

using X = FloatDPBounds;

class TestApplicationContinuation : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Exercise legacy/common benchmark paths with LALO20 coordinated symbolic accuracy.
    void test_lalo20_paired_legacy_common_paths() {
        const SizeType arity = 7u;
        const auto x1 = EffectiveScalarMultivariateFunction::coordinate(arity, 0u);
        const auto x2 = EffectiveScalarMultivariateFunction::coordinate(arity, 1u);
        const auto x3 = EffectiveScalarMultivariateFunction::coordinate(arity, 2u);
        const auto x4 = EffectiveScalarMultivariateFunction::coordinate(arity, 3u);
        const auto x5 = EffectiveScalarMultivariateFunction::coordinate(arity, 4u);
        const auto x6 = EffectiveScalarMultivariateFunction::coordinate(arity, 5u);
        const auto x7 = EffectiveScalarMultivariateFunction::coordinate(arity, 6u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{
            (14*x3-9*x1)/10, (25*x5-15*x2)/10, (6*x7-8*x2*x3)/10,
            2-13*x3*x4/10, 7*x1/10-x4*x5, (3*x1-31*x6)/10,
            (18*x6-15*x2*x7)/10});
        // ExactBoxType endpoints must be exactly representable dyadics;
        // these outward bounds closely enclose the decimal LALO20 chart.
        const ExactBoxType chart{{1.189453125_x,1.2109375_x},
                                 {1.0390625_x,1.060546875_x},
                                 {1.4892578125_x,1.5107421875_x},
                                 {2.3896484375_x,2.41015625_x},
                                 {0.9892578125_x,1.0107421875_x},
                                 {0.08984375_x,0.1103515625_x},
                                 {0.439453125_x,0.4609375_x}};
        // Coordinated reach/endpoint composition budgets require a carried
        // graded-threshold policy, as in LALO20's accepted benchmark modes.
        const Sweeper<FloatDP> carried_sweeper =
            GradedThresholdSweeper<FloatDP>(dp, 6u, FloatDP(ExactDouble(1e-9), dp));
        const auto initial = ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, carried_sweeper);
        const SymbolicRemainderPolicy symbolic_policy(32u);
        const auto symbolic = make_taylor_function_with_remainder(initial, symbolic_policy);
        const StepSizeType cap(0.00390625_x);
        const FloatDP target(ExactDouble(0.05), dp);
        const CoordinatedAccuracyConfiguration settings{
            CoordinatedAccuracyTargets{std::vector<FloatDP>(7u, target),
                                       std::vector<FloatDP>(7u, target)},
            2u, true, CoordinatedDurationConfiguration{cap, 2u},
            CoordinatedLocalAccuracyConfiguration{target, 2u, true}};
        GradedTaylorSeriesIntegrator prototype(StepMaximumError(1e-7));
        prototype.set_minimum_spacial_order(5u);
        prototype.set_maximum_spacial_order(5u);
        prototype.set_minimum_temporal_order(5u);
        prototype.set_maximum_temporal_order(5u);
        prototype.set_candidate_construction(GradedTaylorSeriesCandidate::DIRECT);
        // Continuation steps without an explicit initial map use the solver's
        // factory to prepare a carried projection; keep that factory policy
        // compatible with the coordinated composition budget as well.
        prototype.set_sweeper(carried_sweeper);
        prototype.set_remainder_policy(symbolic_policy);

        auto paths = Ariadne::Benchmarking::make_implementation_path_trials(prototype, "paired");
        ARIADNE_TESTING_EXPECT_EQUAL(paths.size(), 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(paths[0u].name, std::string("legacy"));
        ARIADNE_TESTING_EXPECT_EQUAL(paths[1u].name, std::string("common"));
        // Composition targets must be independent of native local retuning.
        for (bool control_local : {true, false}) {
            auto selected = settings;
            if (!control_local) selected.local.reset();
            for (const auto& path : paths) {
                CoordinatedIntegrationController controller(selected);
                const auto first = controller.step(*path.solver,
                    ValidatedIntegrationRequest(field, symbolic, suggest(cap)));
                const auto check = [&](const ValidatedIntegrationStep& result) {
                    const auto report = controller.last_attempt_summary();
                    ARIADNE_TESTING_PROVE(report.accepted);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), true);
                    ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition().has_value(), path.name == "common");
                    ARIADNE_TESTING_REQUIRE(report.endpoint && report.endpoint->complete);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->physical_targets.size(), 7u);
                    ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->certified_physical_errors.size(), 7u);
                    for (SizeType i = 0u; i != 7u; ++i) {
                        ARIADNE_TESTING_EXPECT_EQUAL(report.endpoint->physical_targets[i], target);
                        ARIADNE_TESTING_PROVE(report.endpoint->certified_physical_errors[i] <= target);
                    }
                    ARIADNE_TESTING_REQUIRE(!report.reaches.empty());
                    for (const auto& reach : report.reaches) {
                        ARIADNE_TESTING_PROVE(reach.complete);
                        ARIADNE_TESTING_EXPECT_EQUAL(reach.physical_targets.size(), 7u);
                        ARIADNE_TESTING_EXPECT_EQUAL(reach.certified_physical_errors.size(), 7u);
                        for (SizeType i = 0u; i != 7u; ++i)
                            ARIADNE_TESTING_PROVE(reach.certified_physical_errors[i] <= target);
                    }
                };
                check(first);
                Ariadne::Benchmarking::require_implementation_path(first, path.name == "common");
                ARIADNE_TESTING_EXPECT_THROWS(std::logic_error,
                    Ariadne::Benchmarking::require_implementation_path(first, path.name != "common"));
                const auto second = controller.step(*path.solver,
                    ValidatedIntegrationRequest(field, first, suggest(cap)));
                check(second);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
            }
        }
    }

    //! \brief Exercise actual CVDP/ROBE25 physical fixtures without running a performance benchmark.
    void check_application_carried_path(const std::string& selected_problem, bool symbolic,
                                        const std::string& selected_path) {
        SizeType matched_problems = 0u;
        const auto check_problem = [&](const std::string& problem, const IntegratorBase& prototype,
                                       const ValidatedVectorMultivariateFunction& field,
                                       const ValidatedVectorMultivariateFunctionPatch& mapping,
                                       double tolerance, const StepSizeType& cap, bool conserve_mass) {
            if (problem != selected_problem) return;
            ++matched_problems;
            const auto chart = mapping.domain();
            const auto accuracy = ApplicationBenchmark::carried_local_accuracy(tolerance);
            auto trials = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "paired", symbolic, 32u);
            ARIADNE_TESTING_REQUIRE(trials.size() == 2u);
            SizeType matched_paths = 0u;
            for (const auto& trial : trials) {
                if (trial.name != selected_path) continue;
                ++matched_paths;
                IntegrationDetail::CoordinatedAccuracyController controller(accuracy);
                const auto check = [&](const ValidatedIntegrationStep& step) {
                    const auto radius = ApplicationBenchmark::certified_carried_local_error(controller, mapping.result_size());
                    ARIADNE_TESTING_PROVE(radius <= accuracy.local->maximum_error);
                    Ariadne::Benchmarking::require_implementation_path(step, trial.name == "common");
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().result_size(), mapping.result_size());
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_symbolic_continuation(), symbolic);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), false);
                    ARIADNE_TESTING_REQUIRE(!step.reach_models().empty());
                    ARIADNE_TESTING_REQUIRE(step.reach_time_index().has_value());
                    ARIADNE_TESTING_EXPECT_EQUAL(*step.reach_time_index(), chart.dimension());
                    ARIADNE_TESTING_PROVE(step.time_step().get_d() > 0.0);
                    ARIADNE_TESTING_PROVE(step.time_step().get_d() <= cap.get_d());
                    const auto range = cast_exact_box(UpperBoxType(step.evolve_model().range()));
                    ARIADNE_TESTING_PROVE(!range.is_empty());
                    ARIADNE_TESTING_PROVE(range.is_bounded());
                    for (const auto& reach : step.reach_models()) {
                        const auto domain = reach.domain();
                        ARIADNE_TESTING_EXPECT_EQUAL(domain, product(chart, domain[chart.dimension()]));
                        const auto reach_range = cast_exact_box(UpperBoxType(reach.range()));
                        ARIADNE_TESTING_PROVE(!reach_range.is_empty());
                        ARIADNE_TESTING_PROVE(reach_range.is_bounded());
                    }
                    if (conserve_mass) {
                        const auto values = step.evolve_model()(Vector<X>(mapping.argument_size(), X(0u, dp)));
                        const auto mass = values[0u] + values[1u] + values[2u];
                        ARIADNE_TESTING_PROVE(refines(X(1u, dp), mass));
                    }
                };
                const auto advance = [&](const ValidatedIntegrationRequest& request, unsigned step_index) {
                    try {
                        return controller.step(*trial.solver, request);
                    } catch (const std::exception& failure) {
                        throw std::runtime_error(problem + "/" + trial.name +
                            (symbolic ? "/symbolic" : "/interval") + "/step-" +
                            std::to_string(step_index) + ": " + failure.what());
                    }
                };
                const auto first = advance(ValidatedIntegrationRequest(field, mapping, suggest(cap)), 1u);
                check(first);
                const auto second = advance(ValidatedIntegrationRequest(field, first, suggest(cap)), 2u);
                check(second);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
            }
            ARIADNE_TESTING_EXPECT_EQUAL(matched_paths, 1u);
        };
        const GradedTaylorSeriesIntegrator cvdp_solver{StepMaximumError(1e-7)};
        check_problem("CVDP/graded-series", cvdp_solver, ApplicationBenchmark::coupled_van_der_pol(),
                      ValidatedVectorMultivariateFunctionPatch(ApplicationBenchmark::cvdp_initial_state()),
                      1e-7, StepSizeType(0.0078125_x), false);
        const GradedTaylorSeriesIntegrator robe_solver{StepMaximumError(1e-10)};
        const ValidatedVectorMultivariateFunctionPatch robe_mapping(ApplicationBenchmark::robe25_initial_state());
        const StepSizeType robe_cap(0.0000152587890625_x);
        for (unsigned instance : {1u, 2u, 3u}) {
            check_problem("ROBE25-" + std::to_string(instance) + "/graded-series",
                          robe_solver, ApplicationBenchmark::robertson(instance), robe_mapping,
                          1e-10, robe_cap, true);
        }
        // Exercise the same three additional solver prototypes exposed in
        // both carried application executables on a representative ROBE25 instance.
        const auto additional = IntegratorBenchmark::make_supplemental_application_integrators(1e-10);
        ARIADNE_TESTING_REQUIRE(additional.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(additional[0u].key, std::string("taylor-picard"));
        ARIADNE_TESTING_EXPECT_EQUAL(additional[1u].key, std::string("taylor-series"));
        ARIADNE_TESTING_EXPECT_EQUAL(additional[2u].key, std::string("taylor-series-bounder"));
        for (const auto& entry : additional)
            check_problem("ROBE25-1/" + entry.key, *entry.integrator,
                          ApplicationBenchmark::robertson(1u), robe_mapping,
                          1e-10, robe_cap, true);

        // Complete the seven-method screening on one representative physical
        // instance, including both application exponential constructions.
        const GradedTaylorPicardIntegrator graded_picard{StepMaximumError(1e-10), Order(8u)};
        const PosteriorTaylorIntegrator posterior{StepMaximumError(1e-10)};
        const ExponentialSeriesIntegrator exponential_graded{
            StepMaximumError(1e-10), SpacialOrder(6u), TemporalOrder(8u),
            4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(3u), 0u,
            ExponentialResidualConstruction::GRADED,
            ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, 0u, false};
        const ExponentialSeriesIntegrator exponential_interpolated{
            StepMaximumError(1e-10), SpacialOrder(6u), TemporalOrder(8u),
            4096u, DEFAULT_MINIMUM_STEP_SIZE, TemporalOrder(2u), 2u,
            ExponentialResidualConstruction::INTERPOLATION,
            ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, 0u, false};
        const auto robe_field = ApplicationBenchmark::robertson(1u);
        check_problem("ROBE25-1/graded-picard", graded_picard, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        check_problem("ROBE25-1/posterior-taylor", posterior, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        check_problem("ROBE25-1/exponential-graded", exponential_graded, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        check_problem("ROBE25-1/exponential-interp", exponential_interpolated, robe_field, robe_mapping,
                      1e-10, robe_cap, true);
        ARIADNE_TESTING_EXPECT_EQUAL(matched_problems, 1u);
    }

    void test_application_cvdp_graded_series_interval_legacy() {
        check_application_carried_path("CVDP/graded-series", false, "legacy");
    }

    void test_application_cvdp_graded_series_interval_common() {
        check_application_carried_path("CVDP/graded-series", false, "common");
    }

    void test_application_cvdp_graded_series_symbolic_legacy() {
        check_application_carried_path("CVDP/graded-series", true, "legacy");
    }

    void test_application_cvdp_graded_series_symbolic_common() {
        check_application_carried_path("CVDP/graded-series", true, "common");
    }

    void test_application_robe25_1_graded_series_interval_legacy() {
        check_application_carried_path("ROBE25-1/graded-series", false, "legacy");
    }

    void test_application_robe25_1_graded_series_interval_common() {
        check_application_carried_path("ROBE25-1/graded-series", false, "common");
    }

    void test_application_robe25_1_graded_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/graded-series", true, "legacy");
    }

    void test_application_robe25_1_graded_series_symbolic_common() {
        check_application_carried_path("ROBE25-1/graded-series", true, "common");
    }

    void test_application_robe25_2_graded_series_interval_legacy() {
        check_application_carried_path("ROBE25-2/graded-series", false, "legacy");
    }

    void test_application_robe25_2_graded_series_interval_common() {
        check_application_carried_path("ROBE25-2/graded-series", false, "common");
    }

    void test_application_robe25_2_graded_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-2/graded-series", true, "legacy");
    }

    void test_application_robe25_2_graded_series_symbolic_common() {
        check_application_carried_path("ROBE25-2/graded-series", true, "common");
    }

    void test_application_robe25_3_graded_series_interval_legacy() {
        check_application_carried_path("ROBE25-3/graded-series", false, "legacy");
    }

    void test_application_robe25_3_graded_series_interval_common() {
        check_application_carried_path("ROBE25-3/graded-series", false, "common");
    }

    void test_application_robe25_3_graded_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-3/graded-series", true, "legacy");
    }

    void test_application_robe25_3_graded_series_symbolic_common() {
        check_application_carried_path("ROBE25-3/graded-series", true, "common");
    }

    void test_application_robe25_1_taylor_picard_interval_legacy() {
        check_application_carried_path("ROBE25-1/taylor-picard", false, "legacy");
    }

    void test_application_robe25_1_taylor_picard_interval_common() {
        check_application_carried_path("ROBE25-1/taylor-picard", false, "common");
    }

    void test_application_robe25_1_taylor_picard_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/taylor-picard", true, "legacy");
    }

    void test_application_robe25_1_taylor_picard_symbolic_common() {
        check_application_carried_path("ROBE25-1/taylor-picard", true, "common");
    }

    void test_application_robe25_1_taylor_series_interval_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series", false, "legacy");
    }

    void test_application_robe25_1_taylor_series_interval_common() {
        check_application_carried_path("ROBE25-1/taylor-series", false, "common");
    }

    void test_application_robe25_1_taylor_series_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series", true, "legacy");
    }

    void test_application_robe25_1_taylor_series_symbolic_common() {
        check_application_carried_path("ROBE25-1/taylor-series", true, "common");
    }

    void test_application_robe25_1_taylor_series_bounder_interval_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", false, "legacy");
    }

    void test_application_robe25_1_taylor_series_bounder_interval_common() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", false, "common");
    }

    void test_application_robe25_1_taylor_series_bounder_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", true, "legacy");
    }

    void test_application_robe25_1_taylor_series_bounder_symbolic_common() {
        check_application_carried_path("ROBE25-1/taylor-series-bounder", true, "common");
    }

    void test_application_robe25_1_graded_picard_interval_legacy() {
        check_application_carried_path("ROBE25-1/graded-picard", false, "legacy");
    }

    void test_application_robe25_1_graded_picard_interval_common() {
        check_application_carried_path("ROBE25-1/graded-picard", false, "common");
    }

    void test_application_robe25_1_graded_picard_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/graded-picard", true, "legacy");
    }

    void test_application_robe25_1_graded_picard_symbolic_common() {
        check_application_carried_path("ROBE25-1/graded-picard", true, "common");
    }

    void test_application_robe25_1_posterior_taylor_interval_legacy() {
        check_application_carried_path("ROBE25-1/posterior-taylor", false, "legacy");
    }

    void test_application_robe25_1_posterior_taylor_interval_common() {
        check_application_carried_path("ROBE25-1/posterior-taylor", false, "common");
    }

    void test_application_robe25_1_posterior_taylor_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/posterior-taylor", true, "legacy");
    }

    void test_application_robe25_1_posterior_taylor_symbolic_common() {
        check_application_carried_path("ROBE25-1/posterior-taylor", true, "common");
    }

    void test_application_robe25_1_exponential_graded_interval_legacy() {
        check_application_carried_path("ROBE25-1/exponential-graded", false, "legacy");
    }

    void test_application_robe25_1_exponential_graded_interval_common() {
        check_application_carried_path("ROBE25-1/exponential-graded", false, "common");
    }

    void test_application_robe25_1_exponential_graded_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/exponential-graded", true, "legacy");
    }

    void test_application_robe25_1_exponential_graded_symbolic_common() {
        check_application_carried_path("ROBE25-1/exponential-graded", true, "common");
    }

    void test_application_robe25_1_exponential_interp_interval_legacy() {
        check_application_carried_path("ROBE25-1/exponential-interp", false, "legacy");
    }

    void test_application_robe25_1_exponential_interp_interval_common() {
        check_application_carried_path("ROBE25-1/exponential-interp", false, "common");
    }

    void test_application_robe25_1_exponential_interp_symbolic_legacy() {
        check_application_carried_path("ROBE25-1/exponential-interp", true, "legacy");
    }

    void test_application_robe25_1_exponential_interp_symbolic_common() {
        check_application_carried_path("ROBE25-1/exponential-interp", true, "common");
    }
};

} // namespace

int main(int argc, char** argv) {
    // Default execution registers every case; CTest uses coherent physical
    // application groups to avoid the known cumulative application timeout.
    std::string selected_case, selected_group;
    std::vector<const char*> arguments{argv[0]};
    int first = 1;
    if (argc > 1 && (std::string_view(argv[1]) == "--case" || std::string_view(argv[1]) == "--group")) {
        const bool by_case = std::string_view(argv[1]) == "--case";
        if (argc < 3 || std::string_view(argv[2]).empty()) {
            std::cerr << argv[1] << " requires an exact application-continuation name\n";
            return 2;
        }
        if (by_case) selected_case = argv[2];
        else selected_group = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    std::string name = "test_application_continuation";
    if (!selected_case.empty()) name += "." + selected_case;
    if (!selected_group.empty()) name += "." + selected_group;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define APPLICATION_CONTINUATION_CASE(group, method)                            \
    if ((selected_case.empty() || selected_case == #method) &&                   \
        (selected_group.empty() || selected_group == #group)) {                  \
        ARIADNE_TESTING_ADD_TEST(TestApplicationContinuation, method);           \
        ++registered;                                                           \
    }
#include "application_continuation_cases.inc"
#undef APPLICATION_CONTINUATION_CASE
    if (registered == 0u) {
        std::cerr << "Unknown application-continuation selection: "
                  << selected_case << selected_group << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
