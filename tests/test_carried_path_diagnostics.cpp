/***************************************************************************
 *            tests/test_carried_path_diagnostics.cpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

/** @file tests/test_carried_path_diagnostics.cpp
 *  @brief Carried-path qualification, comparison and instrumentation contracts, without timing benchmarks.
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

class TestCarriedPathDiagnostics : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief Qualify composition-only DP dispatch in both mapped representations and frames.
    void test_dp_composition_only_paths() {
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const FloatDP target(0.015625_x, dp);
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0x1p-15_x, dp));
        const ValidatedVectorMultivariateFunctionPatch mapping(
            ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const CoordinatedAccuracyConfiguration settings{
            {std::vector<FloatDP>{target}, std::vector<FloatDP>{target}},
            1u, true, CoordinatedDurationConfiguration{cap, 2u}, std::nullopt};
        for (bool symbolic : {false, true}) {
            for (bool affine : {false, true}) {
                TaylorSeriesIntegrator prototype(StepMaximumError(1e-7), sweeper,
                    DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
                if (symbolic) prototype.set_remainder_policy(SymbolicRemainderPolicy(16u));
                if (affine)
                    prototype.set_affine_preconditioning(AffinePreconditioningStrategy::TRANSLATE, ExactDouble(0.03125));
                auto paths = Ariadne::Benchmarking::make_implementation_path_trials(prototype, "paired");
                for (const auto& path : paths) {
                    CoordinatedIntegrationController controller(settings);
                    const auto check = [&](const ValidatedIntegrationStep& result) {
                        const auto report = controller.last_attempt_summary();
                        ARIADNE_TESTING_PROVE(report.accepted);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.evolve_model().domain(), chart);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition().has_value(), path.name == "common");
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_symbolic_continuation(), symbolic);
                        ARIADNE_TESTING_EXPECT_EQUAL(result.has_affine_continuation(), affine);
                        ARIADNE_TESTING_EXPECT_EQUAL(report.reaches.size(), result.reach_models().size());
                        ARIADNE_TESTING_REQUIRE(report.endpoint && report.endpoint->complete);
                        ARIADNE_TESTING_REQUIRE(report.endpoint->certified_physical_errors.size() == 1u);
                        ARIADNE_TESTING_PROVE(report.endpoint->certified_physical_errors[0u] <= target);
                        for (const auto& reach : report.reaches) {
                            ARIADNE_TESTING_PROVE(reach.complete);
                            ARIADNE_TESTING_REQUIRE(reach.certified_physical_errors.size() == 1u);
                            ARIADNE_TESTING_PROVE(reach.certified_physical_errors[0u] <= target);
                        }
                        const auto value = result.evolve_model()(Vector<X>{X(0u, dp)});
                        ARIADNE_TESTING_PROVE(refines(X(Dyadic(result.final_time()), dp), value[0u]));
                    };
                    const auto first = controller.step(*path.solver, ValidatedIntegrationRequest(field, mapping, suggest(cap)));
                    check(first);
                    const auto second = controller.step(*path.solver, ValidatedIntegrationRequest(field, first, suggest(cap)));
                    check(second);
                    ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                    ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
                }
            }
        }
    }

    //! \brief Equal totals do not establish an equal carried step schedule.
    void test_paired_carried_work_schedule() {
        using Ariadne::Benchmarking::CarriedStepWork;
        using Ariadne::Benchmarking::first_carried_work_difference;
        const StepSizeType cap(0.125_x), half(0.0625_x);
        const std::vector<CarriedStepWork> legacy{{cap, cap, half, 1u, 1u}, {cap, cap, cap, 2u, 0u}};
        auto common = legacy;
        ARIADNE_TESTING_PROVE(!first_carried_work_difference(legacy, common).has_value());
        common[0u].accepted = cap;
        common[1u].accepted = half;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 0u);
        common = legacy;
        common[0u].controller_retries = 0u;
        common[1u].controller_retries = 1u;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 0u);
        common = legacy;
        common[1u].reach_patches = 1u;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 1u);
        common = legacy;
        common[1u].dispatched = half;
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 1u);
        common = legacy;
        common.pop_back();
        ARIADNE_TESTING_EXPECT_EQUAL(first_carried_work_difference(legacy, common).value(), 1u);
    }

    //! \brief Compare complete physical endpoint boxes without conflating width or time.
    void test_paired_carried_endpoint_quality() {
        using Ariadne::Benchmarking::compare_carried_endpoint_boxes;
        const StepSizeType time(0.125_x), earlier(0.0625_x);
        const ExactBoxType wide{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}};
        const ExactBoxType narrow{{-0.5_x, 0.5_x}, {-1.0_x, 1.0_x}};
        const ExactBoxType shifted{{0.0_x, 2.0_x}, {-1.0_x, 1.0_x}};
        const ExactBoxType one_dimensional{{-1.0_x, 1.0_x}};
        const auto compare = [&](const ExactBoxType& legacy, const ExactBoxType& common) {
            return std::string(compare_carried_endpoint_boxes(time, legacy, time, common));
        };
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, wide), std::string("equal"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, narrow), std::string("common-inside-legacy"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(narrow, wide), std::string("legacy-inside-common"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, shifted), std::string("incomparable"));
        ARIADNE_TESTING_EXPECT_EQUAL(compare(wide, one_dimensional), std::string("incompatible-dimension"));
        ARIADNE_TESTING_EXPECT_EQUAL(
            std::string(compare_carried_endpoint_boxes(time, wide, earlier, wide)),
            std::string("different-time"));
    }

    //! \brief Compare reach slab ranges only on the same exact charts.
    void test_paired_carried_reach_quality() {
        using Ariadne::Benchmarking::CarriedReachBox;
        using Ariadne::Benchmarking::compare_carried_reach_boxes;
        using Ariadne::Benchmarking::same_carried_reach_boxes;
        const ExactBoxType first{{-1.0_x, 1.0_x}, {0.0_x, 0.125_x}};
        const ExactBoxType second{{-1.0_x, 1.0_x}, {0.125_x, 0.25_x}};
        const ExactBoxType wide{{-1.0_x, 1.0_x}};
        const ExactBoxType narrow{{-0.5_x, 0.5_x}};
        const ExactBoxType shifted{{0.0_x, 2.0_x}};
        const std::vector<CarriedReachBox> legacy{
            {first, wide}, {second, wide}, {first, narrow}, {second, wide}};
        auto common = legacy;
        ARIADNE_TESTING_PROVE(same_carried_reach_boxes(legacy, common));
        common[1u].bounds = narrow;
        common[2u].bounds = wide;
        common[3u].bounds = shifted;
        const auto comparison = compare_carried_reach_boxes(legacy, common);
        ARIADNE_TESTING_REQUIRE(comparison.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->equal, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->common_inside, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->legacy_inside, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison->incomparable, 1u);
        ARIADNE_TESTING_PROVE(!same_carried_reach_boxes(legacy, common));
        common = legacy;
        common[1u].domain = first;
        ARIADNE_TESTING_PROVE(!compare_carried_reach_boxes(legacy, common).has_value());
        common = legacy;
        common[1u].bounds = second;
        ARIADNE_TESTING_PROVE(!compare_carried_reach_boxes(legacy, common).has_value());
        common = legacy;
        common.pop_back();
        ARIADNE_TESTING_PROVE(!compare_carried_reach_boxes(legacy, common).has_value());
    }

    //! \brief Compare explicit profile invocation counters without claiming full operation equivalence.
    void test_paired_profile_count_signature() {
        using Ariadne::Benchmarking::compare_carried_profile_counts;
        IntegrationDetail::AffineStepProfile legacy, common;
        auto comparison = compare_carried_profile_counts(legacy, common);
        ARIADNE_TESTING_PROVE(comparison.equal());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.legacy_stage_calls, 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.common_event_calls, 0u);

        const auto generation = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::ProducerGeneration);
        const auto composition = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::CompositionKernel);
        const auto covering = static_cast<std::size_t>(IntegrationDetail::AffineProfileEvent::CoveringAccepted);
        legacy.measurements[generation].calls = 3u;
        common.measurements[generation].calls = 3u;
        legacy.events[covering] = 2u;
        common.events[covering] = 2u;
        comparison = compare_carried_profile_counts(legacy, common);
        ARIADNE_TESTING_PROVE(comparison.equal());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.legacy_stage_calls, 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.legacy_event_calls, 2u);

        common.measurements[composition].calls = 4u;
        common.events[covering] = 1u;
        comparison = compare_carried_profile_counts(legacy, common);
        ARIADNE_TESTING_PROVE(!comparison.equal());
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.stage_differences, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.event_differences, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.common_stage_calls, 7u);
        ARIADNE_TESTING_EXPECT_EQUAL(comparison.common_event_calls, 1u);
    }

    //! \brief Detect profile invocation-count variation across measured rounds, ignoring time values.
    void test_stable_carried_profile_count_signature() {
        using Ariadne::Benchmarking::same_carried_profile_counts;
        IntegrationDetail::AffineStepProfile first, same, different;
        const auto generation = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::ProducerGeneration);
        const auto accepted = static_cast<std::size_t>(IntegrationDetail::AffineProfileEvent::CoveringAccepted);
        first.measurements[generation].calls = 4u;
        first.events[accepted] = 2u;
        same = first;
        same.measurements[generation].seconds = 0.125;
        ARIADNE_TESTING_PROVE(same_carried_profile_counts(first, same));
        different = first;
        different.measurements[generation].calls = 5u;
        ARIADNE_TESTING_PROVE(!same_carried_profile_counts(first, different));
        different = first;
        different.events[accepted] = 3u;
        ARIADNE_TESTING_PROVE(!same_carried_profile_counts(first, different));
    }

    //! \brief Aggregate only measured profile counts, excluding warmups and inclusive durations.
    void test_accumulate_carried_profile_counts() {
        using Ariadne::Benchmarking::accumulate_carried_profile_counts;
        IntegrationDetail::AffineStepProfile total, first, second;
        const auto generation = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::ProducerGeneration);
        const auto composition = static_cast<std::size_t>(IntegrationDetail::AffineProfileStage::CompositionKernel);
        const auto accepted = static_cast<std::size_t>(IntegrationDetail::AffineProfileEvent::CoveringAccepted);
        first.measurements[generation].calls = 2u;
        first.measurements[generation].seconds = 0.25;
        first.events[accepted] = 3u;
        second.measurements[generation].calls = 4u;
        second.measurements[composition].calls = 5u;
        second.measurements[composition].seconds = 0.5;
        second.events[accepted] = 7u;
        accumulate_carried_profile_counts(total, first);
        accumulate_carried_profile_counts(total, second);
        ARIADNE_TESTING_EXPECT_EQUAL(total.measurements[generation].calls, 6u);
        ARIADNE_TESTING_EXPECT_EQUAL(total.measurements[composition].calls, 5u);
        ARIADNE_TESTING_EXPECT_EQUAL(total.events[accepted], 10u);
        ARIADNE_TESTING_PROVE(total.measurements[generation].seconds == 0.0);
        ARIADNE_TESTING_PROVE(total.measurements[composition].seconds == 0.0);
    }

    //! \brief The ordinary carried benchmark selector preserves the chart and remainder on both paths.
    void test_ordinary_carried_benchmark_paths() {
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const Sweeper<FloatDP> sweeper = GradedPolicySweeper<FloatDP>(
            dp, 4u, GradedSweepMode::Threshold, FloatDP(0x1p-15_x, dp));
        const ValidatedVectorMultivariateFunctionPatch mapping(
            ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const TaylorSeriesIntegrator prototype(StepMaximumError(1e-7), sweeper,
            DEFAULT_LIPSCHITZ_TOLERANCE, Order(4u));
        for (bool symbolic : {false, true}) {
            auto trials = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "paired", symbolic, 16u);
            ARIADNE_TESTING_REQUIRE(trials.size() == 2u);
            ARIADNE_TESTING_EXPECT_EQUAL(trials[0u].name, std::string("legacy"));
            ARIADNE_TESTING_EXPECT_EQUAL(trials[1u].name, std::string("common"));
            for (const auto& trial : trials) {
                const auto check = [&](const ValidatedIntegrationStep& step) {
                    Ariadne::Benchmarking::require_implementation_path(step, trial.name == "common");
                    ARIADNE_TESTING_EXPECT_EQUAL(step.evolve_model().domain(), chart);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_symbolic_continuation(), symbolic);
                    ARIADNE_TESTING_EXPECT_EQUAL(step.has_affine_continuation(), false);
                    ARIADNE_TESTING_REQUIRE(!step.reach_models().empty());
                    const auto value = step.evolve_model()(Vector<X>{X(0u, dp)});
                    ARIADNE_TESTING_PROVE(refines(X(Dyadic(step.final_time()), dp), value[0u]));
                };
                const auto first = trial.solver->step(ValidatedIntegrationRequest(field, mapping, suggest(cap)));
                check(first);
                const auto second = trial.solver->step(ValidatedIntegrationRequest(field, first, suggest(cap)));
                check(second);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time().get_d(), first.final_time().get_d());
                ARIADNE_TESTING_PROVE(second.final_time().get_d() > first.final_time().get_d());
            }
        }
    }

    //! \brief Attribute the two local-map transformations without changing the certified result.
    void test_local_map_profile_stages() {
        using namespace IntegrationDetail;
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const Sweeper<FloatDP> sweeper = TrivialSweeper<FloatDP>(dp);
        const ValidatedVectorMultivariateFunctionPatch mapping(
            ValidatedVectorMultivariateTaylorFunctionModelDP::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        const GradedTaylorPicardIntegrator prototype{StepMaximumError(1e-7), Order(8u)};
        auto baseline = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "common", false, 16u);
        auto measured = Ariadne::Benchmarking::make_ordinary_carried_path_trials(prototype, "common", false, 16u);
        const ValidatedIntegrationRequest request(field, mapping, suggest(cap));
        const auto ordinary = baseline.front().solver->step(request);
        AffineStepProfile profile;
        const auto observed = [&]() {
            const ScopedAffineStepProfile scope(&profile);
            return measured.front().solver->step(request);
        }();
        Ariadne::Benchmarking::require_implementation_path(ordinary, true);
        Ariadne::Benchmarking::require_implementation_path(observed, true);
        const auto calls = [&](AffineProfileStage stage) {
            return profile.measurements[static_cast<std::size_t>(stage)].calls;
        };
        const auto restriction_calls = calls(AffineProfileStage::ProducerLocalForwardRestriction);
        const auto section_calls = calls(AffineProfileStage::ProducerLocalEndpointSection);
        const auto preparation_calls = calls(AffineProfileStage::ProducerLocalMapPreparation);
        ARIADNE_TESTING_PROVE(restriction_calls > 0u);
        ARIADNE_TESTING_PROVE(section_calls > 0u);
        ARIADNE_TESTING_PROVE(restriction_calls <= preparation_calls);
        ARIADNE_TESTING_PROVE(section_calls <= preparation_calls);
        const auto default_range_calls = calls(AffineProfileStage::ProducerInitialDefaultRange);
        const auto observation_calls = calls(AffineProfileStage::ProducerInitialBernsteinObservation);
        ARIADNE_TESTING_PROVE(default_range_calls > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(default_range_calls, observation_calls);
        ARIADNE_TESTING_PROVE(default_range_calls <= calls(AffineProfileStage::ProducerGeneration));
        ARIADNE_TESTING_EXPECT_EQUAL(observed.final_time().get_d(), ordinary.final_time().get_d());
        ARIADNE_TESTING_EXPECT_EQUAL(observed.evolve_model().domain(), ordinary.evolve_model().domain());
        ARIADNE_TESTING_PROVE(cast_exact_box(UpperBoxType(observed.evolve_model().range())) ==
                              cast_exact_box(UpperBoxType(ordinary.evolve_model().range())));
        ARIADNE_TESTING_EXPECT_EQUAL(observed.reach_models().size(), ordinary.reach_models().size());
        for (SizeType i = 0u; i != ordinary.reach_models().size(); ++i) {
            ARIADNE_TESTING_EXPECT_EQUAL(observed.reach_models()[i].domain(), ordinary.reach_models()[i].domain());
            ARIADNE_TESTING_PROVE(cast_exact_box(UpperBoxType(observed.reach_models()[i].range())) ==
                                  cast_exact_box(UpperBoxType(ordinary.reach_models()[i].range())));
        }
    }

    //! \brief Observe the same initial-range operations at native MP precision.
    void test_native_mp_initial_observation_profile() {
        using namespace IntegrationDetail;
        using Patch = ValidatedVectorMultivariateTaylorFunctionModelMP;
        const MultiplePrecision precision(128_bits);
        const FloatMP limit(0.0078125_x, precision);
        const ExactBoxType chart{{-0.125_x, 0.125_x}};
        const StepSizeType cap(0.03125_x);
        const Sweeper<FloatMP> sweeper = GradedPolicySweeper<FloatMP>(
            precision, 4u, GradedSweepMode::Threshold, FloatMP(0x1p-15_x, precision));
        const ValidatedVectorMultivariateFunctionPatch mapping(Patch::identity(chart, sweeper));
        const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
        const ValidatedVectorMultivariateFunction field(EffectiveVectorMultivariateFunction{x-x+1});
        GradedTaylorPicardIntegrator baseline{StepMaximumError(0.0078125), Order(4u)};
        GradedTaylorPicardIntegrator measured{StepMaximumError(0.0078125), Order(4u)};
        // This profile regression needs only a bounded graded step, not
        // the historical unlimited refinement of contracting MP radii.
        baseline.set_maximum_error_refinement_iterations(2u);
        measured.set_maximum_error_refinement_iterations(2u);
        baseline.set_native_mp_sweeper(sweeper);
        measured.set_native_mp_sweeper(sweeper);
        const ValidatedIntegrationRequest request(field, mapping, suggest(cap));
        const auto ordinary = baseline.step_native(request, limit);
        AffineStepProfile profile;
        const auto observed = [&]() {
            const ScopedAffineStepProfile scope(&profile);
            return measured.step_native(request, limit);
        }();
        const auto calls = [&](AffineProfileStage stage) {
            return profile.measurements[static_cast<std::size_t>(stage)].calls;
        };
        const auto default_range_calls = calls(AffineProfileStage::ProducerInitialDefaultRange);
        ARIADNE_TESTING_PROVE(default_range_calls > 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(default_range_calls, calls(AffineProfileStage::ProducerInitialBernsteinObservation));
        ARIADNE_TESTING_PROVE(default_range_calls <= calls(AffineProfileStage::ProducerGeneration));
        ARIADNE_TESTING_EXPECT_EQUAL(observed.final_time(), ordinary.final_time());
        const auto compare = [&](const ValidatedVectorMultivariateFunctionPatch& a,
                                 const ValidatedVectorMultivariateFunctionPatch& b) {
            const auto* native_a = dynamic_cast<const Patch*>(a.raw_pointer());
            const auto* native_b = dynamic_cast<const Patch*>(b.raw_pointer());
            ARIADNE_TESTING_REQUIRE(native_a != nullptr && native_b != nullptr);
            ARIADNE_TESTING_EXPECT_EQUAL(native_a->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(native_b->precision(), precision);
            ARIADNE_TESTING_EXPECT_EQUAL(native_a->domain(), native_b->domain());
            const auto ra = native_a->range(), rb = native_b->range();
            ARIADNE_TESTING_REQUIRE(ra.dimension() == rb.dimension());
            for (SizeType i = 0u; i != ra.dimension(); ++i) {
                ARIADNE_TESTING_PROVE(ra[i].lower_bound().raw() == rb[i].lower_bound().raw());
                ARIADNE_TESTING_PROVE(ra[i].upper_bound().raw() == rb[i].upper_bound().raw());
            }
            ARIADNE_TESTING_PROVE(native_a->error().raw() == native_b->error().raw());
        };
        compare(observed.evolve_model(), ordinary.evolve_model());
        ARIADNE_TESTING_REQUIRE(observed.reach_models().size() == ordinary.reach_models().size());
        for (SizeType i = 0u; i != ordinary.reach_models().size(); ++i)
            compare(observed.reach_models()[i], ordinary.reach_models()[i]);
    }
};

} // namespace

int main(int argc, char** argv) {
    // Each CTest invocation registers a complete one-case suite, rather
    // than treating a filtered (partial) Testing run as a full success.
    std::string selected;
    std::vector<const char*> arguments{argv[0]};
    int first = 1;
    if (argc > 1 && std::string_view(argv[1]) == "--case") {
        if (argc < 3 || std::string_view(argv[2]).empty()) {
            std::cerr << "--case requires an exact carried-path-diagnostics test name\n";
            return 2;
        }
        selected = argv[2];
        first = 3;
    }
    for (int i = first; i < argc; ++i) arguments.push_back(argv[i]);

    const std::string name = selected.empty() ? "test_carried_path_diagnostics"
        : "test_carried_path_diagnostics." + selected;
    ARIADNE_TESTING_SUITE(name);
    std::size_t registered = 0u;
#define CARRIED_PATH_DIAGNOSTICS_CASE(method)                                      \
    if (selected.empty() || selected == #method) {                                \
        ARIADNE_TESTING_ADD_TEST(TestCarriedPathDiagnostics, method);    \
        ++registered;                                                            \
    }
#include "carried_path_diagnostics_cases.inc"
#undef CARRIED_PATH_DIAGNOSTICS_CASE
    if (registered == 0u) {
        std::cerr << "Unknown carried-path-diagnostics test case: " << selected << '\n';
        return 2;
    }
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite,
        static_cast<int>(arguments.size()), arguments.data());
}
