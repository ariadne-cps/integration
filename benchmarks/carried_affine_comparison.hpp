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

#include "ariadne-benchmarking.hpp"
#include "function/taylor_function.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/validated_step_integrator.hpp"
#include "../src/graded_flow_candidate.hpp"
#include "../src/affine_step_profile.hpp"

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
    if (safety == nullptr) { return; }
    const auto upper = cast_singleton(bounds[safety->coordinate]).upper_raw();
    if (!result.reach_coordinate_upper || upper > *result.reach_coordinate_upper) {
        result.reach_coordinate_upper = upper;
    }
}

//! \brief Common harness for the old carried step and the configured public step.
//! \details Both construct every reach map and the independent endpoint.
//! Timer includes first factorization, requests, internal retries and carried
//! composition; checks and progress reporting are outside it.
template<class Options>
Result trajectory(const ValidatedVectorMultivariateFunction& field,
    const Patch& initial, const Options& options,
    const PreconditionedGradedTaylorSeriesIntegrator* legacy,
    const IntegratorInterface& configured, const std::string& label,
    const CoordinateUpperLimit* safety = nullptr) {
    Result result(initial);
    const auto original = initial.domain();
    const SizeType n = initial.result_size();
    if (safety != nullptr) {
        if (safety->coordinate >= n) { throw std::invalid_argument("Invalid reach safety coordinate"); }
        observe_coordinate(result, check_map(initial, original, n), safety);
    }
    AdaptiveStepProposal history(options.maximum_step, options.growth_interval);
    std::optional<PreconditionedTaylorSeriesState> legacy_state;
    std::optional<ValidatedIntegrationStep> previous;
    while (result.elapsed < options.horizon && result.steps < options.maximum_steps) {
        const StepSizeType remaining = options.horizon-result.elapsed;
        auto proposal = options.step_strategy == "history" ? history.propose(remaining)
            : min(remaining, options.maximum_step);
        proposal = StepSizeType(FloatDP(proposal, FloatDP::ROUND_DOWNWARD, dp));
        if (!(proposal > StepSizeType(0u))) {
            result.status = "unrepresentable-step";
            break;
        }
        StepSizeType accepted(0u);
        SizeType patches = 0u;
        std::optional<PreconditionedTaylorSeriesStep> old_step;
        std::optional<ValidatedIntegrationStep> new_step;
        if (options.progress >= 2u || result.steps == 0u) {
            std::cerr << label << " attempting step=" << result.steps+1u
                      << " T=" << result.elapsed << " cap=" << proposal << std::endl;
        }
        // Catch expected numerical failures INSIDE the timer.
        result.nanoseconds += Bench::measure_ns([&] {
            try {
                if (legacy != nullptr) {
                    if (!legacy_state) {
                        legacy_state.emplace(legacy->precondition(initial));
                    }
                    old_step.emplace(legacy->preconditioned_step(field, *legacy_state, suggest(proposal)));
                    accepted = old_step->time_step();
                    legacy_state = old_step->final_state();
                    patches = 1u;
                    Bench::keep_alive(old_step->flowpipe_mapping());
                    Bench::keep_alive(old_step->evolved_mapping());
                } else {
                    const auto request = previous
                        ? ValidatedIntegrationRequest(field, *previous, suggest(proposal))
                        : ValidatedIntegrationRequest(field, initial, suggest(proposal), result.elapsed);
                    new_step.emplace(configured.step(request));
                    accepted = new_step->time_step();
                    patches = new_step->reach_models().size();
                    Bench::keep_alive(new_step->reach_models());
                    Bench::keep_alive(new_step->evolve_model());
                    previous = *new_step;
                }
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
        if (legacy != nullptr) {
            observe_coordinate(result, check_map(old_step->flowpipe_mapping(),
                product(original, ExactIntervalType(0u, accepted)), n), safety);
            check_map(old_step->evolved_mapping(), original, n);
            if (!(legacy_state->parameter_domain() == original)) {
                throw std::runtime_error("Legacy affine frame changed the carried domain");
            }
            result.endpoint = old_step->evolved_mapping();
        } else {
            if (!new_step->has_affine_continuation() || new_step->initial_time() != result.elapsed ||
                !new_step->reach_time_index() || *new_step->reach_time_index() != original.dimension()) {
                throw std::runtime_error("Configured affine result did not carry its frame/time");
            }
            const auto& frame = *new_step->affine_continuation();
            if (frame.strategy != TaylorSeriesPreconditioning::QR ||
                !(frame.state.parameter_domain() == original)) {
                throw std::runtime_error("Configured affine frame changed the carried domain");
            }
            for (const auto& map: new_step->reach_models()) {
                const auto domain = map.domain();
                observe_coordinate(result, check_map(map, product(original, domain[original.dimension()]), n), safety);
            }
            check_map(new_step->evolve_model(), original, n);
            result.endpoint = new_step->evolve_model();
        }
        if (options.step_strategy == "history") { history.accept(proposal, accepted); }
        result.elapsed += accepted;
        ++result.steps;
        result.patches += patches;
        if (result.steps == 1u || accepted < result.minimum_step) { result.minimum_step = accepted; }
        if (accepted > result.maximum_step) { result.maximum_step = accepted; }
        if (options.progress >= 2u || (options.progress == 1u &&
            ((result.steps & (result.steps-1u)) == 0u || result.elapsed == options.horizon))) {
            std::cerr << label << " steps=" << result.steps << " T=" << result.elapsed.get_d()
                      << " h=" << accepted.get_d() << " combined_s=" << result.nanoseconds/1e9 << std::endl;
        }
    }
    if (result.status == "ok" && result.elapsed != options.horizon) { result.status = "step-limit"; }
    return result;
}

template<class Options>
void compare(const std::string& problem, const ValidatedVectorMultivariateFunction& field,
    const Patch& initial, const Options& options, const Bench::Runner& runner,
    double tolerance, bool check_mass, Bench::Report& timings, Bench::Table& quality,
    const CoordinateUpperLimit* safety = nullptr) {
    const StepMaximumError error(tolerance);
    const ExactDouble physical_error(tolerance);
    const PreconditionedGradedTaylorSeriesIntegrator legacy(error);
    GradedTaylorSeriesIntegrator gronwall(error), gronwall_patch(error), series(error),
        series_physical(error), series_original(error), series_original_physical(error),
        series_physical_endpoint(error), gronwall_series(error), gronwall_series_physical(error);
    for (auto* solver: {&gronwall, &gronwall_patch, &series, &series_physical, &series_original, &series_original_physical, &series_physical_endpoint, &gronwall_series, &gronwall_series_physical}) {
        solver->set_minimum_spacial_order(5u);
        solver->set_maximum_spacial_order(5u);
        solver->set_minimum_temporal_order(5u);
        solver->set_maximum_temporal_order(5u);
        solver->set_affine_preconditioning(TaylorSeriesPreconditioning::QR, physical_error);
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
    const IntegratorInterface* solvers[] = {&legacy, &gronwall, &gronwall_patch, &series,
        &series_physical, &series_original, &series_original_physical, &series_physical_endpoint, &gronwall_series,
        &gronwall_series_physical, &gronwall_series_degree15};
    const char* names[] = {"legacy-qr-auto", "configured-qr-gronwall", "configured-qr-gronwall-patch", "configured-qr-series",
        "configured-qr-series-physical", "configured-qr-series-original", "configured-qr-series-original-physical",
        "configured-qr-series-physical-endpoint", "configured-qr-gronwall-series", "configured-qr-gronwall-series-physical", "configured-qr-gronwall-series-degree15"};
    const char* selectors[] = {"affine-legacy", "affine-gronwall", "affine-gronwall-patch", "affine-series",
        "affine-series-physical", "affine-series-original", "affine-series-original-physical", "affine-series-physical-endpoint", "affine-gronwall-series", "affine-gronwall-series-physical", "affine-gronwall-series-degree15"};
    const bool residual_probe = options.integrator == "affine-residual-probe";
    if (residual_probe && !options.profile_enabled) {
        throw std::invalid_argument("Affine residual probe requires --profile 1");
    }
    for (unsigned method = 0u; method != 11u; ++method) {
        const std::string selector(selectors[method]);
        const bool reference_method = selector == "affine-legacy" || selector == "affine-gronwall" ||
            selector == "affine-series-physical-endpoint" || selector == "affine-gronwall-series-degree15";
        if (options.integrator != "affine-comparison" && options.integrator != selector &&
            !(options.integrator == "affine-reference-comparison" && reference_method) &&
            !(residual_probe && method == 9u)) { continue; }
        const std::string label = problem + "/" + names[method] + (residual_probe ? "-residual-probe" : "");
        Result result(initial);
        std::optional<Result> expected;
        Bench::Samples samples;
        unsigned round = 0u;
        IntegrationDetail::AffineStepProfile affine_profile;
        (void)runner.run(label, options.samples,
            [&] {
                result = Result(initial);
                affine_profile = IntegrationDetail::AffineStepProfile{};
                affine_profile.compare_rejected_residuals = residual_probe;
                std::cerr << label << " round=" << round+1u
                          << " horizon=" << options.horizon << " starting" << std::endl;
            },
            [&] {
                const IntegrationDetail::ScopedAffineStepProfile scope(options.profile_enabled ? &affine_profile : nullptr);
                result = trajectory(field, initial, options, method == 0u ? &legacy : nullptr,
                    *solvers[method], label, safety);
            },
            [&] {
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
                        for (const auto& sample: affine_profile.residual_samples) {
                            for (const auto& observation: sample.observations) {
                                std::cerr << label << " residual-probe rejection=" << sample.rejection
                                          << " T=" << number(sample.initial_time)
                                          << " h=" << number(sample.duration)
                                          << " evaluation=" << observation.evaluation
                                          << " status=" << observation.status
                                          << " local=" << number(observation.local_error)
                                          << " raw-physical=" << number(observation.physical_error)
                                          << " local-ok=" << observation.local_ok
                                          << " raw-physical-ok=" << observation.physical_ok
                                          << " seconds=" << number(observation.seconds) << std::endl;
                            }
                        }
                    }
                }
                ++round;
            });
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
            const auto mass = values[0u]+values[1u]+values[2u];
            const auto mw = sub(up, mass.upper_raw(), mass.lower_raw());
            mass_lower = number(mass.lower_raw().get_d());
            mass_upper = number(mass.upper_raw().get_d());
            mass_width = number(mw.get_d());
            const FloatDP limit = (FloatDPBounds(1u, dp)/FloatDPBounds(100000u, dp)).lower_raw();
            verified = result.status == "ok" && definitely(refines(FloatDPBounds(1u, dp), mass)) &&
                mw < limit ? "yes" : "no";
        }
        if (safety != nullptr) {
            const auto coordinate_bounds = cast_singleton(bounds[safety->coordinate]);
            const auto coordinate_width = sub(up, coordinate_bounds.upper_raw(), coordinate_bounds.lower_raw());
            const bool safe = result.status == "ok" && result.elapsed == options.horizon &&
                result.reach_coordinate_upper.has_value() && *result.reach_coordinate_upper < safety->limit;
            std::cerr << label << " reach-safety coordinate=" << safety->coordinate+1u
                      << " upper=" << number(result.reach_coordinate_upper->get_d())
                      << " strict-limit=" << number(safety->limit.get_d())
                      << " endpoint-coordinate-width=" << number(coordinate_width.get_d())
                      << " verified=" << (safe ? "yes" : "not-proved") << std::endl;
        }
        const double mean = result.steps == 0u ? 0.0 : result.elapsed.get_d()/static_cast<double>(result.steps);
        quality.add_row({problem, names[method], result.status, number(result.elapsed.get_d()),
            std::to_string(result.steps), std::to_string(result.patches), number(result.minimum_step.get_d()),
            number(mean), number(result.maximum_step.get_d()), number(width.get_d()),
            number(native(result.endpoint).error().raw().get_d()), mass_lower, mass_upper, mass_width,
            verified, endpoint_text.str()});
    }
}

//! \brief Reproduce the two production field representations on a shared box.
//! \details The patch branch is a diagnostic reproduction of the legacy
//! representation, not a new proof of differentiability of an arbitrary patch.
inline Patch physical_image(const Patch& local, const PreconditionedTaylorSeriesState& frame,
    const ValidatedFunctionPatchFactory& factory) {
    const SizeType n = frame.centre().size();
    auto physical = factory.create_zeros(n, local.domain());
    for (SizeType i = 0u; i != n; ++i) {
        physical[i] = factory.create_constant(local.domain(), frame.centre()[i]);
        for (SizeType j = 0u; j != n; ++j) {
            if (frame.linear_map()[i][j].get_d() != 0.0) {
                physical[i] = physical[i] + local[j]*FloatDPBounds(frame.linear_map()[i][j]);
            }
        }
    }
    return physical;
}

inline void probe_frame(const std::string& label, const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field, const PreconditionedTaylorSeriesState& frame,
    const StepSizeType& cap) {
    const auto& factory = solver.function_factory();
    const auto& initial = frame.local_domain();
    const SizeType n = initial.dimension();
    const auto inv = inverse(frame.linear_map());
    std::cerr << label << " cap=" << number(cap.get_d())
              << " initial=" << initial << " centre=" << frame.centre()
              << " A=" << frame.linear_map() << std::endl;
    std::optional<ValidatedVectorMultivariateFunction> symbolic;
    const double transform_ns = Bench::measure_ns([&] {
        symbolic.emplace(precondition_vector_field(field, frame.centre(), frame.linear_map()));
    });
    const auto physical_initial = cast_exact_box(widen(
        physical_image(factory.create_identity(initial), frame, factory).range()));
    std::cerr << label << " symbolic-transform-s=" << number(transform_ns/1e9) << std::endl;

    using Bound = Pair<StepSizeType, UpperBoxType>;
    std::optional<Bound> physical, local;
    const double physical_ns = Bench::measure_ns([&] {
        try {
            physical.emplace(solver.flow_bounds(field, physical_initial, suggest(cap)));
        } catch (const BoundingNotFoundException&) {}
    });
    const double local_ns = Bench::measure_ns([&] {
        try {
            local.emplace(solver.flow_bounds(*symbolic, initial, suggest(cap)));
        } catch (const BoundingNotFoundException&) {}
    });
    if (physical) {
        physical->second = precondition_state_box(physical->second, frame.centre(), frame.linear_map());
        std::cerr << label << " bound=physical cap=" << number(physical->first.get_d())
                  << " bound-s=" << number(physical_ns/1e9) << " local-box=" << physical->second << std::endl;
    } else {
        std::cerr << label << " bound=physical unavailable" << std::endl;
    }
    if (local) {
        std::cerr << label << " bound=local cap=" << number(local->first.get_d())
                  << " bound-s=" << number(local_ns/1e9) << " local-box=" << local->second << std::endl;
    } else {
        std::cerr << label << " bound=local unavailable" << std::endl;
    }
    if (!physical && !local) { return; }
    const auto base = physical && local ? max(physical->first, local->first)
        : (physical ? physical->first : local->first);
    for (bool physical_bound: {true, false}) {
        const auto& bounded = physical_bound ? physical : local;
        if (!bounded) { continue; }
        const auto& bound = bounded->second;
        const auto domain = cast_exact_box(bound);
        std::optional<ValidatedVectorMultivariateFunction> patch_field;
        const double patch_ns = Bench::measure_ns([&] {
            const auto x = physical_image(factory.create_identity(domain), frame, factory);
            const auto f = compose(field, x);
            auto g = factory.create_zeros(n, domain);
            for (SizeType i = 0u; i != n; ++i) {
                for (SizeType j = 0u; j != n; ++j) {
                    g[i] = g[i] + f[j]*inv[i][j];
                }
            }
            patch_field.emplace(cast_unrestricted(g));
        });
        const std::string prefix = label + " bound=" + (physical_bound ? "physical" : "local");
        std::cerr << prefix << " patch-transform-s=" << number(patch_ns/1e9) << std::endl;
        // The hybrid experiment uses the production materialization from the
        // actual transformed field, then proves against that original field.
        for (unsigned mode: {0u, 1u, 2u}) {
            const bool patch = mode == 1u;
            const auto& g = patch ? *patch_field : *symbolic;
            auto configured = solver;
            configured.set_candidate_construction(mode == 2u ?
                GradedTaylorSeriesCandidate::TAYLOR_PATCH : GradedTaylorSeriesCandidate::DIRECT);
            const auto name = prefix + " field=" + (patch ? "patch" : (mode == 2u ? "hybrid" : "symbolic"));
            // Match the historical alternating h, 3h/4, h/2 reduction
            // sequence, using the SAME durations for all four combinations.
            auto h = base;
            for (unsigned k = 0u; k != 15u; ++k, h = hlf(h)) {
                for (const auto& unrounded: {h, StepSizeType(h*0.75_dy)}) {
                    // Products with 3/4 need not be exactly DP-representable.
                    // Round downward as in the trajectory harness.
                    const StepSizeType trial(FloatDP(unrounded, FloatDP::ROUND_DOWNWARD, dp));
                    if (trial > bounded->first || !(trial > StepSizeType(0u))) { continue; }
                    const auto observation = IntegrationDetail::probe_graded_gronwall(
                        configured, g, initial, trial, bound, !patch);
                    std::cerr << name << " h=" << number(trial.get_d())
                              << " proof=" << observation.status
                              << " materialization-s=" << number(observation.materialization_seconds)
                              << " recurrence-s=" << number(observation.recurrence_seconds)
                              << " certificate-s=" << number(observation.certificate_seconds);
                    if (observation.candidate) {
                        const Patch candidate(*observation.candidate);
                        const auto physical_flow = physical_image(candidate, frame, factory);
                        const auto endpoint = partial_evaluate(physical_flow, n, trial);
                        const bool local_ok = definitely(candidate.error() <= solver.step_maximum_error());
                        const bool physical_ok = definitely(physical_flow.error() <= solver.step_maximum_error())
                            && definitely(endpoint.error() <= solver.step_maximum_error());
                        std::cerr << " local-error=" << candidate.error()
                                  << " physical-reach-error=" << physical_flow.error()
                                  << " physical-end-error=" << endpoint.error()
                                  << " local-ok=" << local_ok << " physical-ok=" << physical_ok;
                    }
                    std::cerr << std::endl;
                }
            }
        }
    }
}

//! \brief Probe the initial frame and a later frame shared by both variants.
//! \details The later frame is obtained from the legacy trajectory only to
//! hold the input geometry fixed. The probes do not advance that trajectory.
template<class Options>
void probe(const std::string& label, const ValidatedVectorMultivariateFunction& field,
    const Patch& initial, const Options& options, double tolerance) {
    const PreconditionedGradedTaylorSeriesIntegrator legacy{StepMaximumError(tolerance)};
    GradedTaylorSeriesIntegrator solver{StepMaximumError(tolerance)};
    solver.set_minimum_spacial_order(5u);
    solver.set_maximum_spacial_order(5u);
    solver.set_minimum_temporal_order(5u);
    solver.set_maximum_temporal_order(5u);
    auto frame = legacy.precondition(initial);
    probe_frame(label + "/initial", solver, field, frame, options.maximum_step);
    AdaptiveStepProposal history(options.maximum_step, options.growth_interval);
    StepSizeType elapsed(0u);
    for (SizeType i = 0u; i != 32u; ++i) {
        const auto cap = history.propose(options.maximum_step);
        const auto step = legacy.preconditioned_step(field, frame, suggest(cap));
        history.accept(cap, step.time_step());
        elapsed += step.time_step();
        frame = step.final_state();
        if (i == 0u) {
            std::cerr << label << " legacy-first-accepted-h=" << number(step.time_step().get_d()) << std::endl;
        }
    }
    std::cerr << label << " shared-later-frame T=" << number(elapsed.get_d()) << std::endl;
    probe_frame(label + "/after-32", solver, field, frame, history.propose(options.maximum_step));
}

// Print terms on shared frames, not on independently evolving trajectories.
inline void print_certificate_terms(const std::string& name,
    const IntegrationDetail::GradedGronwallCertificateTerms& terms, const StepSizeType& h) {
    for (std::size_t i = 0u; i != terms.radius.size(); ++i) {
        std::cerr << name << " component=" << i
                  << " initial=" << number(terms.initial_defect[i].get_d())
                  << " residual=" << number(terms.residual[i].get_d())
                  << " h-row-norm=" << number(h.get_d()*terms.row_norm[i].get_d())
                  << " h-upper-diagonal=" << number(h.get_d()*terms.upper_diagonal[i].get_d())
                  << " radius=" << number(terms.radius[i].get_d());
        if (!terms.comparison_radius.empty()) {
            std::cerr << " comparison-radius=" << number(terms.comparison_radius[i].get_d());
        }
        std::cerr << std::endl;
    }
}

inline void probe_certificate_frame(const std::string& label, const GradedTaylorSeriesIntegrator& solver,
    const ValidatedVectorMultivariateFunction& field, const PreconditionedTaylorSeriesState& frame,
    const StepSizeType& cap) {
    const auto& factory = solver.function_factory();
    const auto& initial = frame.local_domain();
    const auto n = initial.dimension();
    const auto transformed = precondition_vector_field(field, frame.centre(), frame.linear_map());
    const auto physical_initial = cast_exact_box(widen(
        physical_image(factory.create_identity(initial), frame, factory).range()));
    const auto bounded = solver.flow_bounds(field, physical_initial, suggest(cap));
    const auto bound = precondition_state_box(bounded.second, frame.centre(), frame.linear_map());
    std::cerr << label << " cap=" << number(bounded.first.get_d())
              << " initial=" << initial << " A=" << frame.linear_map()
              << " local-bound=" << bound << std::endl;
    const auto print_model = [&](const char* proof, const std::optional<NativePatch>& model,
                                 const StepSizeType& h) {
        if (!model.has_value()) { return; }
        const Patch patch(*model);
        const auto physical = physical_image(patch, frame, factory);
        const auto endpoint = partial_evaluate(physical, n, h);
        std::cerr << " " << proof << "-local=" << patch.error()
                  << " " << proof << "-physical-reach=" << physical.error()
                  << " " << proof << "-physical-end=" << endpoint.error();
    };
    auto h = bounded.first;
    for (unsigned k = 0u; k != 6u; ++k, h = hlf(h)) {
        for (const auto& unrounded: {h, StepSizeType(h*0.75_dy)}) {
            const StepSizeType trial(FloatDP(unrounded, FloatDP::ROUND_DOWNWARD, dp));
            if (!(trial > StepSizeType(0u)) || trial > bounded.first) { continue; }
            const auto pair = IntegrationDetail::probe_graded_gronwall_certificate_pair(
                solver, field, transformed, frame, trial, bound);
            const auto name = label + " h=" + number(trial.get_d());
            std::cerr << name << " rigorous=" << pair.rigorous.status
                      << " historical-diagnostic=" << pair.historical.status
                      << " centre-s=" << number(pair.rigorous.recurrence_seconds)
                      << " rigorous-s=" << number(pair.rigorous.certificate_seconds)
                      << " historical-s=" << number(pair.historical.certificate_seconds)
                      << " comparison-s=" << number(pair.comparison_seconds);
            print_model("rigorous", pair.rigorous.candidate, trial);
            print_model("historical-diagnostic", pair.historical.candidate, trial);
            print_model("comparison", pair.componentwise_candidate, trial);
            std::cerr << std::endl;
            print_certificate_terms(name + " rigorous", pair.rigorous_terms, trial);
            print_certificate_terms(name + " historical-diagnostic", pair.historical_terms, trial);
        }
    }
}

//! \brief Same-candidate certificate comparison on fixed legacy frames.
//! \details No diagnostic candidate is accepted into the reference trajectory.
template<class Options>
void probe_certificates(const std::string& label, const ValidatedVectorMultivariateFunction& field,
    const Patch& initial, const Options& options, double tolerance) {
    const PreconditionedGradedTaylorSeriesIntegrator legacy{StepMaximumError(tolerance)};
    GradedTaylorSeriesIntegrator solver{StepMaximumError(tolerance)};
    solver.set_minimum_spacial_order(5u);
    solver.set_maximum_spacial_order(5u);
    solver.set_minimum_temporal_order(5u);
    solver.set_maximum_temporal_order(5u);
    auto frame = legacy.precondition(initial);
    AdaptiveStepProposal history(options.maximum_step, options.growth_interval);
    StepSizeType elapsed(0u);
    for (SizeType i = 0u; i <= 256u; ++i) {
        const auto cap = history.propose(options.maximum_step);
        if (i == 0u || i == 32u || i == 128u || i == 256u) {
            std::cerr << label << " shared-frame=" << i << " T=" << number(elapsed.get_d()) << std::endl;
            probe_certificate_frame(label + "/certificate-" + std::to_string(i), solver, field, frame, cap);
        }
        if (i == 256u) { break; }
        const auto step = legacy.preconditioned_step(field, frame, suggest(cap));
        history.accept(cap, step.time_step());
        elapsed += step.time_step();
        frame = step.final_state();
    }
}

inline Bench::Table quality_table() {
    return Bench::Table({{"Problem"},{"Method"},{"Status"},{"Reached T"},{"Steps"},{"Patches"},
        {"Min h"},{"Mean h"},{"Max h"},{"Max width"},{"Endpoint remainder"},{"Mass lower"},
        {"Mass upper"},{"Mass width"},{"Verified"},{"Physical endpoint box"}}, Bench::TableOptions::ruled());
}

} // namespace Ariadne::AffineBenchmark

#endif
