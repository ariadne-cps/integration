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
};

//! \brief Validate the full carried result, never reinterpret accumulated error
//! as a local truncation error or compose a second time.
inline void check_map(const Patch& map, const ExactBoxType& domain, SizeType n) {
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
}

//! \brief Common harness for the old carried step and the configured public step.
//! \details Both construct every reach map and the independent endpoint.
//! Timer includes first factorization, requests, internal retries and carried
//! composition; checks and progress reporting are outside it.
template<class Options>
Result trajectory(const ValidatedVectorMultivariateFunction& field,
    const Patch& initial, const Options& options,
    const PreconditionedGradedTaylorSeriesIntegrator* legacy,
    const IntegratorInterface& configured, const std::string& label) {
    Result result(initial);
    const auto original = initial.domain();
    const SizeType n = initial.result_size();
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
            check_map(old_step->flowpipe_mapping(), product(original, ExactIntervalType(0u, accepted)), n);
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
                check_map(map, product(original, domain[original.dimension()]), n);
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
    double tolerance, bool check_mass, Bench::Report& timings, Bench::Table& quality) {
    const StepMaximumError error(tolerance);
    const ExactDouble physical_error(tolerance);
    const PreconditionedGradedTaylorSeriesIntegrator legacy(error);
    GradedTaylorSeriesIntegrator gronwall(error), series(error);
    for (auto* solver: {&gronwall, &series}) {
        solver->set_minimum_spacial_order(5u);
        solver->set_maximum_spacial_order(5u);
        solver->set_minimum_temporal_order(5u);
        solver->set_maximum_temporal_order(5u);
        solver->set_affine_preconditioning(TaylorSeriesPreconditioning::QR, physical_error);
    }
    gronwall.set_correction(GradedTaylorSeriesCorrection::GRONWALL);
    const IntegratorInterface* solvers[] = {&legacy, &gronwall, &series};
    const char* names[] = {"legacy-qr-auto", "configured-qr-gronwall", "configured-qr-series"};
    const char* selectors[] = {"affine-legacy", "affine-gronwall", "affine-series"};
    for (unsigned method = 0u; method != 3u; ++method) {
        if (options.integrator != "affine-comparison" && options.integrator != selectors[method]) { continue; }
        const std::string label = problem + "/" + names[method];
        Result result(initial);
        std::optional<Result> expected;
        Bench::Samples samples;
        unsigned round = 0u;
        (void)runner.run(label, options.samples,
            [&] {
                result = Result(initial);
                std::cerr << label << " round=" << round+1u
                          << " horizon=" << options.horizon << " starting" << std::endl;
            },
            [&] { result = trajectory(field, initial, options, method == 0u ? &legacy : nullptr, *solvers[method], label); },
            [&] {
                if (expected) {
                    if (expected->status != result.status || expected->elapsed != result.elapsed ||
                        expected->steps != result.steps || expected->patches != result.patches ||
                        !(cast_exact_box(UpperBoxType(expected->endpoint.range())) ==
                          cast_exact_box(UpperBoxType(result.endpoint.range())))) {
                        throw std::runtime_error("Carried affine results changed across measured rounds");
                    }
                } else { expected = result; }
                std::cerr << label << " round=" << round+1u << " status=" << result.status
                          << " T=" << result.elapsed << " steps=" << result.steps
                          << " combined_s=" << result.nanoseconds/1e9 << std::endl;
                if (round >= runner.warmups()) { samples.add(result.nanoseconds); }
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
        const double mean = result.steps == 0u ? 0.0 : result.elapsed.get_d()/static_cast<double>(result.steps);
        quality.add_row({problem, names[method], result.status, number(result.elapsed.get_d()),
            std::to_string(result.steps), std::to_string(result.patches), number(result.minimum_step.get_d()),
            number(mean), number(result.maximum_step.get_d()), number(width.get_d()),
            number(native(result.endpoint).error().raw().get_d()), mass_lower, mass_upper, mass_width,
            verified, endpoint_text.str()});
    }
}

inline Bench::Table quality_table() {
    return Bench::Table({{"Problem"},{"Method"},{"Status"},{"Reached T"},{"Steps"},{"Patches"},
        {"Min h"},{"Mean h"},{"Max h"},{"Max width"},{"Endpoint remainder"},{"Mass lower"},
        {"Mass upper"},{"Mass width"},{"Verified"},{"Physical endpoint box"}}, Bench::TableOptions::ruled());
}

} // namespace Ariadne::AffineBenchmark

#endif
