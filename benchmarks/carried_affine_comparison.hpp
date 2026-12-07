/***************************************************************************
 *            benchmarks/carried_affine_comparison.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

//! @file carried_affine_comparison.hpp
//! @brief End-to-end carried QR comparison on the same initial map.

#ifndef ARIADNE_BENCHMARK_CARRIED_AFFINE_COMPARISON_HPP
#define ARIADNE_BENCHMARK_CARRIED_AFFINE_COMPARISON_HPP

#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../src/affine_step_profile.hpp"
#include "function/taylor_function.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/validated_integration_request.hpp"

#include "ariadne-benchmarking.hpp"

namespace Ariadne::AffineBenchmark {

namespace Bench = Ariadne::Benchmarking;
using Patch = ValidatedVectorMultivariateFunctionPatch;
using NativePatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

inline std::string number(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(10) << value;
    return stream.str();
}

inline const NativePatch& native(const Patch& patch) {
    const auto* model = dynamic_cast<const NativePatch*>(patch.raw_pointer());
    if (model == nullptr) {
        throw std::runtime_error("Carried affine benchmark requires native DP Taylor patches");
    }
    return *model;
}

//! \brief Optional strict upper bound on one physical reach coordinate.
struct CoordinateUpperLimit {
    SizeType coordinate;
    FloatDP limit;
};

struct Result {
    explicit Result(const Patch& initial) : endpoint(initial) {}
    Patch endpoint;
    StepSizeType elapsed{0u};
    StepSizeType minimum_step{0u};
    StepSizeType maximum_step{0u};
    SizeType steps = 0u;
    SizeType patches = 0u;
    double nanoseconds = 0.0;
    std::string status = "ok";
    std::optional<FloatDP> reach_coordinate_upper;
};

//! \brief Validate the full carried result, never reinterpret accumulated error
//! as a local truncation error or compose a second time.
inline ExactBoxType check_map(const Patch& map, const ExactBoxType& domain, SizeType n) {
    if (map.result_size() != n || !(map.domain() == domain)) {
        throw std::runtime_error("Carried affine benchmark lost original parameterization");
    }
    if (!is_finite(native(map).error().raw())) {
        throw FlowTimeStepException("Nonfinite carried map remainder");
    }
    const auto bounds = cast_exact_box(UpperBoxType(map.range()));
    if (bounds.is_empty() || !bounds.is_bounded()) {
        throw FlowTimeStepException("Nonfinite carried map range");
    }
    return bounds;
}

//! \brief Accumulate a rigorous upper bound over the physical reach maps.
//! \details Does not decide safety from the endpoint alone or from samples.
inline void observe_coordinate(Result& result, const ExactBoxType& bounds,
                               const CoordinateUpperLimit* safety) {
    if (safety == nullptr) {
        return;
    }
    const auto upper = cast_singleton(bounds[safety->coordinate]).upper_raw();
    if (!result.reach_coordinate_upper || upper > *result.reach_coordinate_upper) {
        result.reach_coordinate_upper = upper;
    }
}

//! \brief Harness for the configured public carried step.
//! \details Construct every reach map and the independent endpoint.
//! Timer includes first factorization, requests, internal retries and carried
//! composition; checks and progress reporting are outside it.
template<class Options>
Result trajectory(const ValidatedVectorMultivariateFunction& field,
                  const Patch& initial, const Options& options,
                  const IntegratorInterface& configured, const std::string& label,
                  const CoordinateUpperLimit* safety = nullptr) {
    Result result(initial);
    const auto original = initial.domain();
    const SizeType n = initial.result_size();
    if (safety != nullptr) {
        if (safety->coordinate >= n) {
            throw std::invalid_argument("Invalid reach safety coordinate");
        }
        observe_coordinate(result, check_map(initial, original, n), safety);
    }
    AdaptiveStepProposal history(options.maximum_step, options.growth_interval);
    std::optional<ValidatedIntegrationStep> previous;
    while (result.elapsed < options.horizon && result.steps < options.maximum_steps) {
        const StepSizeType remaining = options.horizon - result.elapsed;
        auto proposal = options.step_strategy == "history" ? history.propose(remaining)
                                                           : min(remaining, options.maximum_step);
        proposal = StepSizeType(FloatDP(proposal, FloatDP::ROUND_DOWNWARD, dp));
        if (!(proposal > StepSizeType(0u))) {
            result.status = "unrepresentable-step";
            break;
        }
        StepSizeType accepted(0u);
        SizeType patches = 0u;
        std::optional<ValidatedIntegrationStep> new_step;
        if (options.progress >= 2u || result.steps == 0u) {
            std::cerr << label << " attempting step=" << result.steps + 1u
                      << " T=" << result.elapsed << " cap=" << proposal << std::endl;
        }
        // Catch expected numerical failures INSIDE the timer.
        result.nanoseconds += Bench::measure_ns([&] {
            try {
                const auto request = previous
                                       ? ValidatedIntegrationRequest(field, *previous, suggest(proposal))
                                       : ValidatedIntegrationRequest(field, initial, suggest(proposal), result.elapsed);
                new_step.emplace(configured.step(request));
                accepted = new_step->time_step();
                patches = new_step->reach_models().size();
                Bench::keep_alive(new_step->reach_models());
                Bench::keep_alive(new_step->evolve_model());
                previous = *new_step;
            } catch (const IncompleteFlowException&) {
                result.status = "incomplete";
            } catch (const FlowBoundsException&) {
                result.status = "bounds";
            } catch (const BoundingNotFoundException&) {
                result.status = "bounds";
            } catch (const FlowTimeStepException& error) {
                result.status = "uncertified";
                std::cerr << label << ": " << error.what() << std::endl;
            }
        });
        if (result.status != "ok") {
            std::cerr << label << " failed at T=" << result.elapsed << " cap=" << proposal
                      << " status=" << result.status << std::endl;
            break;
        }
        if (!(accepted > StepSizeType(0u)) || accepted > proposal || patches == 0u) {
            throw std::runtime_error("Invalid accepted carried affine step");
        }
        if (!new_step->has_affine_continuation() || new_step->initial_time() != result.elapsed ||
            !new_step->reach_time_index() || *new_step->reach_time_index() != original.dimension()) {
            throw std::runtime_error("Configured affine result did not carry its frame/time");
        }
        const auto& frame = *new_step->affine_continuation();
        if (frame.strategy != AffinePreconditioningStrategy::QR ||
            !(frame.state.parameter_domain() == original)) {
            throw std::runtime_error("Configured affine frame changed the carried domain");
        }
        for (const auto& map: new_step->reach_models()) {
            const auto domain = map.domain();
            observe_coordinate(result, check_map(map, product(original, domain[original.dimension()]), n), safety);
        }
        check_map(new_step->evolve_model(), original, n);
        result.endpoint = new_step->evolve_model();
        if (options.step_strategy == "history") {
            history.accept(proposal, accepted);
        }
        result.elapsed += accepted;
        ++result.steps;
        result.patches += patches;
        if (result.steps == 1u || accepted < result.minimum_step) {
            result.minimum_step = accepted;
        }
        if (accepted > result.maximum_step) {
            result.maximum_step = accepted;
        }
        if (options.progress >= 2u || (options.progress == 1u &&
                                       ((result.steps & (result.steps - 1u)) == 0u || result.elapsed == options.horizon))) {
            std::cerr << label << " steps=" << result.steps << " T=" << result.elapsed.get_d()
                      << " h=" << accepted.get_d() << " combined_s=" << result.nanoseconds / 1e9 << std::endl;
        }
    }
    if (result.status == "ok" && result.elapsed != options.horizon) {
        result.status = "step-limit";
    }
    return result;
}

template<class Options>
void compare(const std::string& problem, const ValidatedVectorMultivariateFunction& field,
             const Patch& initial, const Options& options, const Bench::Runner& runner,
             double tolerance, bool check_mass, Bench::Report& timings, Bench::Table& quality,
             const CoordinateUpperLimit* safety = nullptr) {
    const StepMaximumError error(tolerance);
    const ExactDouble physical_error(tolerance);
    GradedTaylorSeriesIntegrator gronwall(error), gronwall_patch(error), series(error),
        series_physical(error), series_original(error), series_original_physical(error),
        series_physical_endpoint(error), gronwall_series(error), gronwall_series_physical(error);
    for (auto* solver: {&gronwall, &gronwall_patch, &series, &series_physical, &series_original, &series_original_physical, &series_physical_endpoint, &gronwall_series, &gronwall_series_physical}) {
        solver->set_minimum_spacial_order(5u);
        solver->set_maximum_spacial_order(5u);
        solver->set_minimum_temporal_order(5u);
        solver->set_maximum_temporal_order(5u);
        solver->set_affine_preconditioning(AffinePreconditioningStrategy::QR, physical_error);
    }
    gronwall.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
    gronwall_patch.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
    gronwall_patch.set_candidate_construction(GradedTaylorSeriesCandidate::TAYLOR_PATCH);
    series_physical.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    series_original.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    series_original_physical.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    series_original_physical.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    series_physical_endpoint.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    series_physical_endpoint.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    series_physical_endpoint.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
    gronwall_series.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
    gronwall_series.set_candidate_construction(GradedTaylorSeriesCandidate::TAYLOR_PATCH);
    gronwall_series.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    gronwall_series.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    gronwall_series.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
    gronwall_series_physical.set_correction(GradedTaylorSeriesCorrection::GRONWALL_WITH_SERIES_FALLBACK);
    gronwall_series_physical.set_candidate_construction(GradedTaylorSeriesCandidate::PHYSICAL_AFFINE_PATCH);
    gronwall_series_physical.set_affine_evaluation(GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE);
    gronwall_series_physical.set_affine_bounding_coordinates(AffineBoundingCoordinates::PHYSICAL);
    gronwall_series_physical.set_affine_endpoint_evaluation(AffineEndpointEvaluation::PHYSICAL_FLOW_SECTION);
    auto gronwall_series_degree15 = gronwall_series_physical;
    gronwall_series_degree15.set_gronwall_residual_evaluation_degree(15u);
    const IntegratorInterface* solvers[] = {&gronwall, &gronwall_patch, &series,
                                            &series_physical, &series_original, &series_original_physical, &series_physical_endpoint, &gronwall_series,
                                            &gronwall_series_physical, &gronwall_series_degree15};
    const char* names[] = {"configured-qr-gronwall", "configured-qr-gronwall-patch", "configured-qr-series",
                           "configured-qr-series-physical", "configured-qr-series-original", "configured-qr-series-original-physical",
                           "configured-qr-series-physical-endpoint", "configured-qr-gronwall-series", "configured-qr-gronwall-series-physical", "configured-qr-gronwall-series-degree15"};
    const char* selectors[] = {"affine-gronwall", "affine-gronwall-patch", "affine-series",
                               "affine-series-physical", "affine-series-original", "affine-series-original-physical", "affine-series-physical-endpoint", "affine-gronwall-series", "affine-gronwall-series-physical", "affine-gronwall-series-degree15"};
    for (unsigned method = 0u; method != 10u; ++method) {
        const std::string selector(selectors[method]);
        const bool reference_method = selector == "affine-gronwall" ||
                                      selector == "affine-series-physical-endpoint" || selector == "affine-gronwall-series-degree15";
        if (options.integrator != "affine-comparison" && options.integrator != selector &&
            !(options.integrator == "affine-reference-comparison" && reference_method)) {
            continue;
        }
        const std::string label = problem + "/" + names[method];
        Result result(initial);
        std::optional<Result> expected;
        Bench::Samples samples;
        unsigned round = 0u;
        IntegrationDetail::AffineStepProfile affine_profile;
        (void)runner.run(label, options.samples, [&] {
                result = Result(initial);
                affine_profile = IntegrationDetail::AffineStepProfile{};
                std::cerr << label << " round=" << round+1u
                          << " horizon=" << options.horizon << " starting" << std::endl; }, [&] {
                const IntegrationDetail::ScopedAffineStepProfile scope(options.profile_enabled ? &affine_profile : nullptr);
                result = trajectory(field, initial, options, *solvers[method], label, safety); }, [&] {
                if (expected) {
                    if (expected->status != result.status || expected->elapsed != result.elapsed ||
                        expected->steps != result.steps || expected->patches != result.patches ||
                        expected->reach_coordinate_upper.has_value() != result.reach_coordinate_upper.has_value() ||
                        (result.reach_coordinate_upper.has_value() &&
                         expected->reach_coordinate_upper->get_d() != result.reach_coordinate_upper->get_d()) ||
                        !(cast_exact_box(UpperBoxType(expected->endpoint.range())) ==
                          cast_exact_box(UpperBoxType(result.endpoint.range())))) {
                        throw std::runtime_error("Carried affine results changed across measured rounds");
                    }
                } else { expected = result; }
                std::cerr << label << " round=" << round+1u << " status=" << result.status
                          << " T=" << result.elapsed << " steps=" << result.steps
                          << " combined_s=" << result.nanoseconds/1e9 << std::endl;
                if (round >= runner.warmups()) {
                    samples.add(result.nanoseconds);
                    if (options.profile_enabled) {
                        for (std::size_t i = 0u; i != affine_profile.stage_count; ++i) {
                            const auto& measurement = affine_profile.measurements[i];
                            if (measurement.calls == 0u) { continue; }
                            std::cerr << label << " profile round=" << round-runner.warmups()+1u
                                << " stage=" << IntegrationDetail::affine_profile_stage_name(
                                    static_cast<IntegrationDetail::AffineProfileStage>(i))
                                << " calls=" << measurement.calls
                                << " seconds=" << number(measurement.seconds) << std::endl;
                        }
                        for (std::size_t i = 0u; i != affine_profile.event_count; ++i) {
                            if (affine_profile.events[i] == 0u) { continue; }
                            std::cerr << label << " profile round=" << round-runner.warmups()+1u
                                << " event=" << IntegrationDetail::affine_profile_event_name(
                                    static_cast<IntegrationDetail::AffineProfileEvent>(i))
                                << " calls=" << affine_profile.events[i] << std::endl;
                        }
                    }
                }
                ++round; });
        timings.add_row({problem, names[method], result.status, number(result.elapsed.get_d())},
                        Bench::summarize(samples));
        const auto bounds = UpperBoxType(result.endpoint.range());
        FloatDP width(0u, dp);
        for (SizeType i = 0u; i != bounds.dimension(); ++i) {
            const auto interval = cast_singleton(bounds[i]);
            width = max(width, sub(up, interval.upper_raw(), interval.lower_raw()));
        }
        std::ostringstream endpoint_text;
        endpoint_text << bounds;
        std::string mass_lower = "-", mass_upper = "-", mass_width = "-", verified = "-";
        if (check_mass) {
            const auto values = native(result.endpoint)(Vector<FloatDPBounds>(initial.argument_size(), FloatDPBounds(0u, dp)));
            const auto mass = values[0u] + values[1u] + values[2u];
            const auto mw = sub(up, mass.upper_raw(), mass.lower_raw());
            mass_lower = number(mass.lower_raw().get_d());
            mass_upper = number(mass.upper_raw().get_d());
            mass_width = number(mw.get_d());
            const FloatDP limit = (FloatDPBounds(1u, dp) / FloatDPBounds(100000u, dp)).lower_raw();
            verified = result.status == "ok" && definitely(refines(FloatDPBounds(1u, dp), mass)) &&
                               mw < limit
                         ? "yes"
                         : "no";
        }
        if (safety != nullptr) {
            const auto coordinate_bounds = cast_singleton(bounds[safety->coordinate]);
            const auto coordinate_width = sub(up, coordinate_bounds.upper_raw(), coordinate_bounds.lower_raw());
            const bool safe = result.status == "ok" && result.elapsed == options.horizon &&
                              result.reach_coordinate_upper.has_value() && *result.reach_coordinate_upper < safety->limit;
            std::cerr << label << " reach-safety coordinate=" << safety->coordinate + 1u
                      << " upper=" << number(result.reach_coordinate_upper->get_d())
                      << " strict-limit=" << number(safety->limit.get_d())
                      << " endpoint-coordinate-width=" << number(coordinate_width.get_d())
                      << " verified=" << (safe ? "yes" : "not-proved") << std::endl;
        }
        const double mean = result.steps == 0u ? 0.0 : result.elapsed.get_d() / static_cast<double>(result.steps);
        quality.add_row({problem, names[method], result.status, number(result.elapsed.get_d()),
                         std::to_string(result.steps), std::to_string(result.patches), number(result.minimum_step.get_d()),
                         number(mean), number(result.maximum_step.get_d()), number(width.get_d()),
                         number(native(result.endpoint).error().raw().get_d()), mass_lower, mass_upper, mass_width,
                         verified, endpoint_text.str()});
    }
}

inline Bench::Table quality_table() {
    return Bench::Table({{"Problem"}, {"Method"}, {"Status"}, {"Reached T"}, {"Steps"}, {"Patches"}, {"Min h"}, {"Mean h"}, {"Max h"}, {"Max width"}, {"Endpoint remainder"}, {"Mass lower"}, {"Mass upper"}, {"Mass width"}, {"Verified"}, {"Physical endpoint box"}}, Bench::TableOptions::ruled());
}

} // namespace Ariadne::AffineBenchmark

#endif
