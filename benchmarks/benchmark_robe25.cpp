/***************************************************************************
 *            benchmarks/benchmark_robe25.cpp
 *
 *  Copyright  2026  Luca Geretti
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

/** @file benchmarks/benchmark_robe25.cpp
 *  @brief Adaptive validated Robertson chemical reaction benchmarks.
 */

#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../src/directional_flow.hpp"
#include "application_fixtures.hpp"
#include "carried_affine_comparison.hpp"
#include "common.hpp"
#include "implementation_path.hpp"
#include "integration/adaptive_step_proposal.hpp"
#include "integration/exponential_integration_profile.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"

#include "ariadne-benchmarking.hpp"
#include "logging/logging.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;

constexpr double tolerance_value = 1e-10;

//! \brief Exact dyadic cap rounded down from the ARCH limit 0.004.
StepSizeType arch_step_cap() {
    return StepSizeType(0.003999999724328517913818359375_x);
}

//! \brief Positive integer or dyadic fraction, without a floating parse.
StepSizeType parse_duration(const String& value) {
    const std::string input(value);
    const auto slash = input.find('/');
    const unsigned numerator = Bench::parse_unsigned<unsigned>(String(input.substr(0, slash)));
    const unsigned denominator = slash == std::string::npos ? 1u : Bench::parse_unsigned<unsigned>(String(input.substr(slash + 1u)));
    if (numerator == 0u || denominator == 0u ||
        (denominator & (denominator - 1u)) != 0u) {
        throw std::invalid_argument("Duration must be a positive integer or a fraction with power-of-two denominator");
    }
    StepSizeType result(numerator);
    for (unsigned divisor = denominator; divisor > 1u; divisor /= 2u) {
        result = hlf(result);
    }
    return result;
}

struct Options {
    unsigned instance = 0u;
    std::string integrator = "all";
    std::string policy = "all";
    std::string path = "legacy";
    std::string scope = "local";
    StepSizeType horizon{40u};
    StepSizeType maximum_step = arch_step_cap();
    unsigned maximum_steps = 1000000u;
    unsigned samples = 1u;
    unsigned time_budget_seconds = 0u;
    unsigned generator_budget = 32u;
    unsigned graded_order = 3u;
    unsigned picard_order = 8u;
    unsigned defect_order = 0u;
    bool compress_output = false;
    std::string graded_candidates = "both";
    unsigned interpolation_order = 2u;
    unsigned progress = 0u;
    bool profile_enabled = false;
    unsigned mass_diagnostics = 0u;
    unsigned directional_diagnostics = 0u;
    std::string step_strategy = "history";
    unsigned growth_interval = 4u;
};

using ApplicationBenchmark::robertson;

//! \brief Printable names of the internal profiling categories.
const char* profile_stage_name(ExponentialProfileStage stage) {
    switch (stage) {
        case ExponentialProfileStage::AttemptAccepted:
            return "attempt accepted";
        case ExponentialProfileStage::AttemptRejected:
            return "attempt rejected";
        case ExponentialProfileStage::Linearization:
            return "linearization";
        case ExponentialProfileStage::ConstantForcing:
            return "constant forcing";
        case ExponentialProfileStage::GradedForcing:
            return "graded forcing";
        case ExponentialProfileStage::InterpolatedForcing:
            return "interpolated forcing";
        case ExponentialProfileStage::BaselineReference:
            return "baseline reference";
        case ExponentialProfileStage::RefinedReference:
            return "refined reference";
        case ExponentialProfileStage::BaselineCertified:
            return "baseline certification successful";
        case ExponentialProfileStage::BaselineUncertified:
            return "baseline certification unsuccessful";
        case ExponentialProfileStage::RefinedCertified:
            return "refined certification successful";
        case ExponentialProfileStage::RefinedUncertified:
            return "refined certification unsuccessful";
        case ExponentialProfileStage::MatrixPhi:
            return "matrix phi functions";
        case ExponentialProfileStage::SlabAccepted:
            return "polynomial slab accepted";
        case ExponentialProfileStage::SlabRejected:
            return "polynomial slab rejected";
        case ExponentialProfileStage::ResidualJacobian:
            return "residual Jacobian and domain";
        case ExponentialProfileStage::Defect:
            return "polynomial defect";
        case ExponentialProfileStage::Semigroup:
            return "semigroup convolution";
        case ExponentialProfileStage::Correction:
            return "correction and patch assembly";
        case ExponentialProfileStage::OutputCompression:
            return "certified output compression";
        case ExponentialProfileStage::ReferenceTemporalAssembly:
            return "reference temporal assembly";
        case ExponentialProfileStage::ReferenceSection:
            return "reference direct section";
        case ExponentialProfileStage::ReferenceRecurrence:
            return "reference coefficient recurrence";
        case ExponentialProfileStage::ReferenceRecurrenceWeights:
            return "reference recurrence weights";
        case ExponentialProfileStage::ReferenceRecurrenceProduct:
            return "reference recurrence fused product";
        case ExponentialProfileStage::ComparisonSlabCertified:
            return "comparison slab certified";
        case ExponentialProfileStage::ComparisonSlabUncertified:
            return "comparison slab uncertified";
        case ExponentialProfileStage::DefectPreparation:
            return "defect point polynomial preparation";
        case ExponentialProfileStage::DefectFieldComposition:
            return "defect field composition";
        case ExponentialProfileStage::DefectLinearProduct:
            return "defect linear matrix product";
        case ExponentialProfileStage::DefectForcing:
            return "defect forcing patch";
        case ExponentialProfileStage::DefectRange:
            return "defect subtraction and range";
        case ExponentialProfileStage::Count:
            break;
        default:
            break;
    }
    throw std::logic_error("Unknown exponential profiling stage");
}

std::string scientific(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(10) << value;
    return stream.str();
}

const ApplicationBenchmark::ApplicationPatch& native_patch(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const ApplicationBenchmark::ApplicationPatch*>(patch.raw_pointer());
    if (native == nullptr) {
        throw std::runtime_error("Benchmark requires a native DP Taylor patch");
    }
    return *native;
}

FloatDP max_width(const Vector<FloatDPBounds>& values) {
    FloatDP result(0u, dp);
    for (SizeType i = 0u; i != values.size(); ++i) {
        const FloatDP width = sub(up, values[i].upper_raw(), values[i].lower_raw());
        if (width > result) {
            result = width;
        }
    }
    return result;
}

//! \brief Maximum native uniform error over all local reach patches.
FloatDP tube_error(const ValidatedIntegrationStep& local) {
    FloatDP result(0u, dp);
    for (const auto& model: local.reach_models()) {
        const auto error = native_patch(model).error().raw();
        if (!is_finite(error)) {
            throw FlowTimeStepException("Nonfinite local tube error");
        }
        if (error > result) {
            result = error;
        }
    }
    return result;
}

template<class Operation>
std::string numerical_status(Operation operation) {
    try {
        operation();
        return "ok";
    } catch (const IncompleteFlowException&) {
        return "incomplete";
    } catch (const FlowBoundsException&) {
        return "bounds";
    } catch (const FlowTimeStepException&) {
        return "uncertified";
    }
}

//! \brief Experimental carried map in a fixed chart, selected on the first step.
//! \details Before the first successful certificate the map is physical.
//! Once encoded, never replace the carried map by its physical box.
struct DirectionalState {
    ApplicationBenchmark::ApplicationPatch coordinates;
    std::optional<IntegrationDetail::DirectionalFlowChart> chart;

    explicit DirectionalState(ApplicationBenchmark::ApplicationPatch initial) : coordinates(std::move(initial)), chart() {}
    auto domain() const { return coordinates.domain(); }
    SizeType result_size() const { return coordinates.result_size(); }
    ApplicationBenchmark::ApplicationPatch physical() const { return chart.has_value() ? chart->physical(coordinates) : coordinates; }
    auto operator()(const Vector<FloatDPBounds>& arguments) const { return physical()(arguments); }

    //! \brief Observe a physical linear functional before materialization.
    FloatDPBounds observable(const Matrix<FloatDPBounds>& row, const Vector<FloatDPBounds>& arguments) const {
        const auto projected = chart.has_value() ? chart->observable(row, coordinates)
                                                 : IntegrationDetail::coefficient_matrix_product(row, coordinates);
        return projected(arguments)[0u];
    }
};

template<class State>
ExactBoxType carried_domain(const State& state) {
    if constexpr (std::is_same_v<State, ApplicationBenchmark::ApplicationPatch>) {
        return cast_exact_box(UpperBoxType(state.range()));
    } else if constexpr (std::is_same_v<State, DirectionalState>) {
        return cast_exact_box(UpperBoxType(state.physical().range()));
    } else {
        return symbolic_flow_domain(state);
    }
}

//! \brief Propagate full tube and independent endpoint with the chosen policy.
template<class State>
void trajectory_compose(State& state, const ValidatedIntegrationStep& local) {
    if constexpr (std::is_same_v<State, ApplicationBenchmark::ApplicationPatch>) {
        const auto result = compose_validated_flow_step(local,
                                                        ValidatedVectorMultivariateFunctionPatch(state));
        Bench::keep_alive(result.reach_models());
        state = native_patch(result.evolve_model());
    } else {
        const auto result = compose_symbolic_flow_step(local, state);
        Bench::keep_alive(result.reach_models());
        state = result.evolve_model();
    }
}

ApplicationBenchmark::ApplicationPatch initial_state() {
    return ApplicationBenchmark::robe25_initial_state();
}

Vector<FloatDPBounds> probe() {
    return Vector<FloatDPBounds>(3u, FloatDPBounds(0u, dp));
}

//! \brief Give singleton physical axes a small enclosing interval for local scaling.
//! \details This affects only the domain of the fresh local flow certificate.
//! The exact carried map is unchanged, and the same rule applies to all solvers.
template<class State>
ExactBoxType local_domain(const State& state) {
    auto domain = carried_domain(state);
    const FloatDP padding(0.0000000000009094947017729282379150390625_x, dp);
    for (SizeType i = 0u; i != domain.dimension(); ++i) {
        const FloatDPBounds bounds = cast_singleton(domain[i]);
        if (bounds.lower_raw() == bounds.upper_raw()) {
            const FloatDPBounds expanded = bounds + FloatDPBounds(-padding, padding);
            domain[i] = IntervalDomainType(expanded.lower_raw(), expanded.upper_raw());
        }
    }
    return domain;
}

//! \brief Bound the physical sum at the original point, preserving symbolic correlations.
//! \details The invariant is used only for checking/reporting; no solver receives it.
template<class State>
FloatDPBounds mass_enclosure(const State& state) {
    if constexpr (std::is_same_v<State, ApplicationBenchmark::ApplicationPatch>) {
        const auto values = state(probe());
        return values[0u] + values[1u] + values[2u];
    } else if constexpr (std::is_same_v<State, DirectionalState>) {
        return state.observable(Matrix<FloatDPBounds>(1u, 3u, FloatDPBounds(1u, dp)), probe());
    } else {
        const auto values = state.polynomial_part()(probe());
        const auto radius = state.symbolic_remainder().support(
                                                          Vector<FloatDP>(3u, FloatDP(1u, dp)))
                                .raw();
        return values[0u] + values[1u] + values[2u] + FloatDPBounds(-radius, radius);
    }
}

//! \brief Width of a reported directional enclosure, rounded upwards.
FloatDP mass_width(const FloatDPBounds& mass) {
    return sub(up, mass.upper_raw(), mass.lower_raw());
}

//! \brief Width of the independent local endpoint remainder in direction (1,1,1).
//! \details This is the support width of the native error box, not the
//! width of the actual local flow or a bound on total propagated error.
FloatDP local_mass_injection_width(const ApplicationBenchmark::ApplicationPatch& endpoint) {
    FloatDPBounds radius(0u, dp);
    for (SizeType i = 0u; i != endpoint.result_size(); ++i) {
        radius += FloatDPBounds(endpoint.model(i).error().raw());
    }
    return (FloatDPBounds(2u, dp) * radius).upper_raw();
}

//! \brief Directional observations for a single diagnostic step.
struct MassDiagnostics {
    FloatDP previous_width;
    FloatDP polynomial_drift;
    FloatDP propagated_width;
};

//! \brief Inspect the point-polynomial endpoint without its fresh error box.
//! \details The ordinary and symbolic compositions here are diagnostics
//! of the polynomial map only, NOT alternative certified ODE flow maps.
//! They are never carried to the next step. The drift is evaluated over
//! the entire local physical domain, not only its centre. No mass
//! conservation information is passed to the actual integration.
template<class State>
MassDiagnostics inspect_mass_propagation(const ApplicationBenchmark::ApplicationPatch& endpoint, const State& previous) {
    ApplicationBenchmark::ApplicationPatch polynomial(endpoint);
    polynomial.clobber();
    const auto identity = ApplicationBenchmark::ApplicationPatch::identity(polynomial.domain(), polynomial.properties());
    const auto change = polynomial - identity;
    const auto drift_model = change.model(0u) + change.model(1u) + change.model(2u);
    const FloatDPBounds drift = cast_singleton(drift_model.range());
    // For the chart, this diagnostic intentionally materializes a physical
    // copy: the result is not the chart update and is never carried.
    const auto propagated = [&]() {
        if constexpr (std::is_same_v<State, DirectionalState>) {
            return compose(polynomial, previous.physical());
        } else {
            return compose(polynomial, previous);
        }
    }();
    return {mass_width(mass_enclosure(previous)), abs(drift).upper_raw(),
            mass_width(mass_enclosure(propagated))};
}

template<class State>
void verify_state(const State& state, const ExactBoxType& original) {
    if (not(state.domain() == original) || state.result_size() != 3u) {
        throw std::runtime_error("ROBE25 changed the original point parameterization");
    }
    const auto values = state(probe());
    for (SizeType i = 0u; i != values.size(); ++i) {
        if (!is_finite(values[i].lower_raw()) || !is_finite(values[i].upper_raw())) {
            throw std::runtime_error("ROBE25 returned nonfinite endpoint values");
        }
    }
    const auto mass = mass_enclosure(state);
    const FloatDP unit_mass(1u, dp);
    if (!is_finite(mass.lower_raw()) || !is_finite(mass.upper_raw()) ||
        mass.lower_raw() > unit_mass || mass.upper_raw() < unit_mass) {
        throw std::runtime_error("ROBE25 certified endpoint misses the exact mass invariant");
    }
    if constexpr (std::is_same_v<State, SymbolicTaylorState>) {
        if (state.symbolic_remainder().number_of_generators() >
            state.remainder_policy().max_generators) {
            throw std::runtime_error("ROBE25 symbolic generator budget exceeded");
        }
    }
}

//! \brief Check the common adaptive local contract before continuation.
bool local_accurate(const ValidatedIntegrationStep& local, const ExactBoxType& domain,
                    const StepSizeType& start, const StepSizeType& cap) {
    if (!local.has_reach_models() || !local.has_evolve_model() ||
        !(local.time_step() > StepSizeType(0u)) || local.time_step() > cap ||
        local.initial_time() != start ||
        not(local.evolve_model().domain() == domain)) {
        throw std::runtime_error("ROBE25 solver violated the adaptive local-step contract");
    }
    const FloatDP limit(cast_exact(StepMaximumError(tolerance_value).value()), dp);
    const auto error = native_patch(local.evolve_model()).error().raw();
    if (!is_finite(error)) {
        throw FlowTimeStepException("Nonfinite local endpoint error");
    }
    return definitely(error <= limit) && definitely(tube_error(local) <= limit);
}

struct Result {
    StepSizeType elapsed{0u};
    StepSizeType minimum_step{0u};
    StepSizeType maximum_step{0u};
    SizeType steps = 0u;
    SizeType patches = 0u;
    SizeType extra_retries = 0u;
    double local_ns = 0.0;
    double compose_ns = 0.0;
    FloatDP cumulative_local_mass_width{0u, dp};
    FloatDP cumulative_directional_box_width{0u, dp};
    FloatDP cumulative_directional_certified_width{0u, dp};
    SizeType directional_certified_steps = 0u;
    std::string status = "ok";
};

//! \brief Run one trajectory with native adaptive integration and no box restart.
//! \details Each local domain is derived from the carried endpoint, every
//! tube patch is composed, and the independent endpoint is carried.
//! All local and composition costs, including failed attempts, are timed.
//! Mass checks and progress output are outside these stage timers.
template<class State>
Result run_trajectory(const IntegratorInterface& solver,
                      const ValidatedVectorMultivariateFunction& field, const Options& options,
                      State& current, const std::string& diagnostic, bool expected_common) {
    Result result;
    AdaptiveStepProposal step_history(options.maximum_step, options.growth_interval);
    const auto original = current.domain();
    const StepSizeType retry_limit(DEFAULT_MINIMUM_STEP_SIZE.value());
    std::optional<Matrix<FloatDPBounds>> direction;
    while (result.elapsed < options.horizon && result.steps < options.maximum_steps) {
        const StepSizeType remaining = options.horizon - result.elapsed;
        StepSizeType proposal = options.step_strategy == "history" ? step_history.propose(remaining) : (remaining < options.maximum_step ? remaining : options.maximum_step);
        StepSizeType dispatched = proposal;
        std::optional<ValidatedIntegrationStep> local;
        std::string local_status;
        result.local_ns += Bench::measure_ns([&] {
            local_status = numerical_status([&] {
                const auto domain = local_domain(current);
                // The exact accumulated Dyadic time can require more than
                // 53 significand bits. Round only the proposed upper cap
                // down to a DP-representable duration, never the clock.
                proposal = StepSizeType(FloatDP(proposal, FloatDP::ROUND_DOWNWARD, dp));
                if (!(proposal > StepSizeType(0u))) {
                    throw FlowTimeStepException("Remaining ROBE25 duration cannot be represented as a positive DP step");
                }
                dispatched = proposal;
                for (unsigned retry = 0u;; ++retry) {
                    auto candidate = [&]() {
                        try {
                            return solver.step(ValidatedIntegrationRequest(
                                field, domain, suggest(proposal), result.elapsed));
                        } catch (const IncompleteFlowException&) {
                            throw;
                        } catch (const FlowBoundsException&) {
                            throw;
                        } catch (const FlowTimeStepException&) {
                            throw;
                        } catch (const std::exception& error) {
                            std::cerr << diagnostic << " unexpected local error at exact T="
                                      << result.elapsed << " proposal=" << proposal
                                      << " remaining=" << remaining << ": " << error.what() << std::endl;
                            throw;
                        }
                    }();
                    if (local_accurate(candidate, domain, result.elapsed, proposal)) {
                        local.emplace(std::move(candidate));
                        Bench::keep_alive(local.value());
                        break;
                    }
                    // Native adaptive strategies differ; enforce the same
                    // explicit full-map error cap if a legacy step exceeds it.
                    proposal = hlf(candidate.time_step());
                    if (retry >= 64u || proposal < retry_limit) {
                        throw FlowTimeStepException("Common local tolerance could not be met");
                    }
                    ++result.extra_retries;
                }
            });
        });
        if (local_status != "ok") {
            result.status = "local-" + local_status;
            break;
        }
        Bench::require_implementation_path(local.value(), expected_common);
        const auto duration = local.value().time_step();
        const SizeType next_step = result.steps + 1u;
        const bool diagnostic_checkpoint = options.mass_diagnostics >= 2u ||
                                           (options.mass_diagnostics == 1u &&
                                            ((next_step & (next_step - 1u)) == 0u ||
                                             result.elapsed + duration == options.horizon));
        FloatDP local_injection(0u, dp);
        std::optional<MassDiagnostics> mass_diagnostic;
        if (options.mass_diagnostics != 0u) {
            const auto& endpoint = native_patch(local.value().evolve_model());
            local_injection = local_mass_injection_width(endpoint);
            if (diagnostic_checkpoint) {
                mass_diagnostic = inspect_mass_propagation(endpoint, current);
            }
        }
        const bool direction_checkpoint = options.directional_diagnostics >= 2u ||
                                          (options.directional_diagnostics == 1u &&
                                           ((next_step & (next_step - 1u)) == 0u ||
                                            result.elapsed + duration == options.horizon));
        std::optional<IntegrationDetail::DirectionalFlowCertificate> directional_certificate;
        if (options.directional_diagnostics != 0u && !std::is_same_v<State, DirectionalState>) {
            if (result.steps == 0u) {
                const auto linear = exponential_linear_part(field,
                                                            cast_exact_box(local.value().reach()));
                direction = IntegrationDetail::choose_near_null_direction(linear);
                std::cerr << diagnostic << " directional-candidate=";
                if (direction.has_value()) {
                    for (SizeType j = 0u; j != direction->column_size(); ++j) {
                        if (j != 0u) {
                            std::cerr << ',';
                        }
                        std::cerr << scientific((*direction)[0u][j].lower_raw().get_d());
                    }
                } else {
                    std::cerr << "none";
                }
                std::cerr << std::endl;
            }
            if (direction.has_value()) {
                directional_certificate = IntegrationDetail::certify_directional_flow_error(
                    field, local.value(), direction.value());
            }
        }
        std::string compose_status;
        result.compose_ns += Bench::measure_ns([&] {
            compose_status = numerical_status([&] {
                if constexpr (std::is_same_v<State, DirectionalState>) {
                    // Selection, projection, integral certification, chart
                    // initialization and every reach/endpoint update are
                    // part of the measured composition cost.
                    if (!current.chart.has_value()) {
                        const auto linear = exponential_linear_part(field,
                                                                    cast_exact_box(local.value().reach()));
                        direction = IntegrationDetail::choose_near_null_direction(linear);
                        if (!direction.has_value()) {
                            throw FlowTimeStepException("No directional chart candidate");
                        }
                    }
                    const auto& row = current.chart.has_value()
                                        ? current.chart->direction()
                                        : direction.value();
                    directional_certificate = IntegrationDetail::certify_directional_flow_error(
                        field, local.value(), row);
                    if (!directional_certificate.has_value()) {
                        throw FlowTimeStepException("Directional chart certificate unavailable");
                    }
                    // Construct the next map off to the side. Commit the
                    // chart and endpoint only once the whole step succeeds.
                    const auto chart = current.chart.has_value()
                                         ? current.chart.value()
                                         : IntegrationDetail::DirectionalFlowChart(row);
                    const auto previous = current.chart.has_value()
                                            ? current.coordinates
                                            : chart.encode(current.coordinates);
                    const auto composed = IntegrationDetail::compose_directional_chart_step(
                        chart, previous, local.value(), directional_certificate.value());
                    Bench::keep_alive(composed.reaches);
                    current.coordinates = composed.endpoint;
                    current.chart = chart;
                } else {
                    trajectory_compose(current, local.value());
                }
                Bench::keep_alive(current);
            });
        });
        if (compose_status != "ok") {
            result.status = "compose-" + compose_status;
            break;
        }
        if (options.step_strategy == "history") {
            step_history.accept(dispatched, duration);
        }
        result.elapsed += duration;
        ++result.steps;
        result.patches += local.value().reach_models().size();
        if (options.mass_diagnostics != 0u) {
            result.cumulative_local_mass_width =
                (FloatDPBounds(result.cumulative_local_mass_width) + FloatDPBounds(local_injection)).upper_raw();
        }
        if (result.steps == 1u || duration < result.minimum_step) {
            result.minimum_step = duration;
        }
        if (duration > result.maximum_step) {
            result.maximum_step = duration;
        }
        verify_state(current, original);
        if constexpr (std::is_same_v<State, DirectionalState>) {
            if (result.steps == 1u && options.directional_diagnostics != 0u) {
                std::cerr << diagnostic << " directional-candidate=";
                const auto& row = current.chart->direction();
                for (SizeType j = 0u; j != row.column_size(); ++j) {
                    if (j != 0u) {
                        std::cerr << ',';
                    }
                    std::cerr << scientific(row[0u][j].lower_raw().get_d());
                }
                std::cerr << std::endl;
            }
        }
        if (directional_certificate.has_value()) {
            const auto& certificate = directional_certificate.value();
            const auto box_width = (FloatDPBounds(2u, dp) * FloatDPBounds(certificate.endpoint_box_radius)).upper_raw();
            const auto certified_width = (FloatDPBounds(2u, dp) * FloatDPBounds(certificate.endpoint_radius)).upper_raw();
            result.cumulative_directional_box_width =
                (FloatDPBounds(result.cumulative_directional_box_width) + FloatDPBounds(box_width)).upper_raw();
            result.cumulative_directional_certified_width =
                (FloatDPBounds(result.cumulative_directional_certified_width) + FloatDPBounds(certified_width)).upper_raw();
            ++result.directional_certified_steps;
            if (direction_checkpoint) {
                std::cerr << diagnostic << " directional-diagnostic"
                          << " steps=" << result.steps
                          << " T=" << scientific(result.elapsed.get_d())
                          << " projected_derivative_bound="
                          << scientific(certificate.maximum_derivative.get_d())
                          << " local_box_width=" << scientific(box_width.get_d())
                          << " local_directional_width=" << scientific(certified_width.get_d())
                          << " cumulative_box_width="
                          << scientific(result.cumulative_directional_box_width.get_d())
                          << " cumulative_directional_width="
                          << scientific(result.cumulative_directional_certified_width.get_d())
                          << " certified_steps=" << result.directional_certified_steps
                          << " endpoint_increment_bound="
                          << scientific(abs(certificate.endpoint_increment).upper_raw().get_d())
                          << " actual_width=" << scientific(mass_width(mass_enclosure(current)).get_d())
                          << std::endl;
            }
        } else if (direction_checkpoint) {
            std::cerr << diagnostic << " directional-diagnostic"
                      << " steps=" << result.steps
                      << " T=" << scientific(result.elapsed.get_d())
                      << " status=unavailable"
                      << " certified_steps=" << result.directional_certified_steps
                      << std::endl;
        }
        if (mass_diagnostic.has_value()) {
            const auto& observation = mass_diagnostic.value();
            const auto mass = mass_enclosure(current);
            std::cerr << diagnostic << " mass-diagnostic"
                      << " steps=" << result.steps
                      << " T=" << scientific(result.elapsed.get_d())
                      << " h=" << scientific(duration.get_d())
                      << " previous_width=" << scientific(observation.previous_width.get_d())
                      << " local_box_width=" << scientific(local_injection.get_d())
                      << " local_polynomial_drift=" << scientific(observation.polynomial_drift.get_d())
                      << " propagated_polynomial_width=" << scientific(observation.propagated_width.get_d())
                      << " actual_width=" << scientific(mass_width(mass).get_d())
                      << " cumulative_local_box_width="
                      << scientific(result.cumulative_local_mass_width.get_d())
                      << std::endl;
        }
        if (options.progress >= 2u ||
            (options.progress == 1u && ((result.steps & (result.steps - 1u)) == 0u ||
                                        result.elapsed == options.horizon))) {
            std::cerr << diagnostic << " steps=" << result.steps
                      << " T=" << result.elapsed.get_d()
                      << " h=" << duration.get_d()
                      << " proposed=" << dispatched.get_d()
                      << " local_s=" << result.local_ns / 1e9
                      << " compose_s=" << result.compose_ns / 1e9 << std::endl;
        }
    }
    if (result.status == "ok" && result.elapsed != options.horizon) {
        result.status = "step-limit";
    }
    return result;
}

template<class State>
void measure(const Bench::ImplementationPathTrial& path,
             const ValidatedVectorMultivariateFunction& field, unsigned instance,
             const std::string& method, const std::string& policy, const State& initial,
             const Options& options, const Bench::Runner& runner,
             Bench::Report& timings, Bench::Table& quality, Bench::Table& profile_report) {
    const std::string label = "ROBE25-" + std::to_string(instance) + "/" + method + "/" + policy;
    State current(initial);
    Result measured;
    std::optional<Result> expected;
    Bench::Samples local_samples, compose_samples, combined_samples;
    ExponentialIntegrationProfile profile_collection;
    unsigned round_index = 0u;
    (void)runner.run(label, options.samples, [&] {
            current = initial;
            profile_collection = ExponentialIntegrationProfile{};
            if (options.progress != 0u) {
                std::cerr << label << " round " << round_index+1u << " started" << std::endl;
            } }, [&] {
            const ScopedExponentialIntegrationProfile profile_scope(options.profile_enabled ? &profile_collection : nullptr);
            measured = run_trajectory(*path.solver,field,options,current,label,path.name == "common"); }, [&] {
            if (expected.has_value()) {
                const auto& prior = expected.value();
                if (prior.status != measured.status || prior.steps != measured.steps ||
                    prior.elapsed != measured.elapsed || prior.patches != measured.patches ||
                    prior.extra_retries != measured.extra_retries) {
                    throw std::runtime_error("ROBE25 termination changed across measured rounds");
                }
            } else {
                expected = measured;
            }
            verify_state(current,initial.domain());
            if (round_index >= runner.warmups()) {
                local_samples.add(measured.local_ns);
                compose_samples.add(measured.compose_ns);
                combined_samples.add(measured.local_ns+measured.compose_ns);
                if (options.profile_enabled) {
                    for (std::size_t i = 0u; i != ExponentialIntegrationProfile::stage_count; ++i) {
                        const auto stage = static_cast<ExponentialProfileStage>(i);
                        const auto& record = profile_collection.measurement(stage);
                        if (record.calls == 0u) { continue; }
                        profile_report.add_row({std::to_string(instance),method,policy,
                            std::to_string(round_index-runner.warmups()+1u),profile_stage_name(stage),
                            std::to_string(record.calls),scientific(record.seconds)});
                    }
                }
            }
            if (options.progress != 0u) {
                std::cerr << label << " completed steps=" << measured.steps
                          << " T=" << measured.elapsed.get_d()
                          << " status=" << measured.status << std::endl;
            }
            ++round_index; });
    const auto elapsed_label = scientific(measured.elapsed.get_d());
    for (const auto& entry: {std::make_pair(std::string("local"), &local_samples),
                             std::make_pair(std::string("compose"), &compose_samples),
                             std::make_pair(std::string("combined"), &combined_samples)}) {
        timings.add_row({std::to_string(instance), method, policy, measured.status,
                         elapsed_label, entry.first},
                        Bench::summarize(*entry.second));
    }
    const auto mass = mass_enclosure(current);
    const FloatDP mass_width = sub(up, mass.upper_raw(), mass.lower_raw());
    const FloatDP mass_limit = (FloatDPBounds(1u, dp) / FloatDPBounds(100000u, dp)).lower_raw();
    const bool verified = measured.status == "ok" && definitely(mass_width < mass_limit);
    const auto values = current(probe());
    std::string generators = "-";
    if constexpr (std::is_same_v<State, SymbolicTaylorState>) {
        generators = std::to_string(current.symbolic_remainder().number_of_generators());
    }
    const auto mean_step = measured.steps == 0u ? 0.0 : measured.elapsed.get_d() / static_cast<double>(measured.steps);
    quality.add_row({std::to_string(instance), method, policy, measured.status,
                     elapsed_label, std::to_string(measured.steps), std::to_string(measured.patches),
                     std::to_string(measured.extra_retries), scientific(measured.minimum_step.get_d()),
                     scientific(mean_step), scientific(measured.maximum_step.get_d()), generators,
                     scientific(values[0u].lower_raw().get_d()), scientific(values[0u].upper_raw().get_d()),
                     scientific(values[1u].lower_raw().get_d()), scientific(values[1u].upper_raw().get_d()),
                     scientific(values[2u].lower_raw().get_d()), scientific(values[2u].upper_raw().get_d()),
                     scientific(max_width(values).get_d()), scientific(mass.lower_raw().get_d()),
                     scientific(mass.upper_raw().get_d()), scientific(mass_width.get_d()), verified ? "yes" : "no"});
}

void compare(const IntegratorInterface& solver,
             const ValidatedVectorMultivariateFunction& field, unsigned instance,
             const std::string& method, const Options& options, const Bench::Runner& runner,
             Bench::Report& timings, Bench::Table& quality, Bench::Table& profile_report) {
    const auto initial = initial_state();
    if (options.scope == "carried") {
        AffineBenchmark::compare_ordinary("ROBE25-" + std::to_string(instance), field, initial, options, runner,
                                          solver, method, tolerance_value, true, timings, quality);
        return;
    }
    const auto paths = Bench::make_implementation_path_trials(solver, options.path);
    for (const auto& path : paths) {
        const std::string selected_method = method + "/" + path.name;
        if (options.policy == "interval" || options.policy == "all" ||
            options.policy == "interval-directional") {
            measure(path, field, instance, selected_method, "interval", initial, options,
                    runner, timings, quality, profile_report);
        }
        if (options.policy == "symbolic" || options.policy == "all") {
            const auto symbolic = make_taylor_function_with_remainder(initial,
                                                                      SymbolicRemainderPolicy(options.generator_budget));
            measure(path, field, instance, selected_method,
                    "symbolic/" + std::to_string(options.generator_budget), symbolic, options, runner,
                    timings, quality, profile_report);
        }
        if (options.policy == "directional" || options.policy == "interval-directional") {
            measure(path, field, instance, selected_method, "directional", DirectionalState(initial),
                    options, runner, timings, quality, profile_report);
        }
    }
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Ariadne::Logger::instance().configuration().set_handles_multiline_output(false);
        Bench::CommandLine command_line;
        Options options;
        command_line.add(CommandLineContribution("robe25", {make_valued_argument_parser("", "instance", "ROBE25 instance 1,2,3 or all",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = value == "all" ? 0u : Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 3u || (selected == 0u && value != "all")) {
                                                                                                throw std::invalid_argument("ROBE25 instance must be 1,2,3 or all");
                                                                                            }
                                                                                            return [&options, selected] { options.instance = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "integrator", "continuation-comparison, continuation-reference-comparison, graded-series, graded-picard, posterior-taylor, exponential-graded, exponential-interp, affine-comparison, affine-gronwall, affine-gronwall-patch, affine-series, affine-series-physical, affine-series-original, affine-series-original-physical, affine-series-physical-endpoint, affine-gronwall-series, affine-gronwall-series-physical, affine-gronwall-series-degree15 or all; carried scope also supports taylor-picard, taylor-series, taylor-series-bounder (included in carried all)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "continuation-comparison" && selected != "continuation-reference-comparison" &&
                                                                                                selected != "all" && selected != "affine-comparison" &&
                                                                                                selected != "affine-gronwall" && selected != "affine-gronwall-patch" && selected != "affine-series" && selected != "affine-series-physical" &&
                                                                                                selected != "affine-series-original" && selected != "affine-series-original-physical" && selected != "affine-series-physical-endpoint" && selected != "affine-gronwall-series" && selected != "affine-gronwall-series-physical" && selected != "affine-gronwall-series-degree15" && selected != "graded-series" &&
                                                                                                selected != "graded-picard" && selected != "posterior-taylor" &&
                                                                                                selected != "exponential-graded" && selected != "exponential-interp" &&
                                                                                                !IntegratorBenchmark::is_supplemental_application_integrator(selected)) {
                                                                                                throw std::invalid_argument("Unknown ROBE25 integrator");
                                                                                            }
                                                                                            return [&options, selected] { options.integrator = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "path", "legacy (default), common or paired implementation",
    [&options](const String& value) -> VoidFunction {
        const std::string selected(value);
        if (selected != "legacy" && selected != "common" && selected != "paired")
            throw std::invalid_argument("Unknown ROBE25 implementation path");
        return [&options, selected] { options.path = selected; };
    }),
make_valued_argument_parser("", "scope", "local (default, external composition) or carried (complete continuation)",
    [&options](const String& value) -> VoidFunction {
        const std::string selected(value);
        if (selected != "local" && selected != "carried")
            throw std::invalid_argument("Unknown application comparison scope");
        return [&options, selected] { options.scope = selected; };
    }),
make_valued_argument_parser("", "policy", "interval, symbolic, all, directional or interval-directional",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "all" && selected != "interval" && selected != "symbolic" &&
                                                                                                selected != "directional" && selected != "interval-directional") {
                                                                                                throw std::invalid_argument("Unknown ROBE25 remainder policy");
                                                                                            }
                                                                                            return [&options, selected] { options.policy = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "horizon", "Positive integer or dyadic fraction (default 40)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = parse_duration(value);
                                                                                            return [&options, selected] { options.horizon = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "max-step", "Positive integer or dyadic fraction (default ARCH cap ~0.004)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = parse_duration(value);
                                                                                            return [&options, selected] { options.maximum_step = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "max-steps", "Safety limit on successful steps (default 1000000)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected == 0u) {
                                                                                                throw std::invalid_argument("Positive step limit required");
                                                                                            }
                                                                                            return [&options, selected] { options.maximum_steps = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "time-budget", "Combined numerical seconds per trajectory; 0=unlimited (checked between steps)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            return [&options, selected] { options.time_budget_seconds = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "trajectory-samples", "Measured trajectories per case (default 1)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected == 0u) {
                                                                                                throw std::invalid_argument("Positive sample count required");
                                                                                            }
                                                                                            return [&options, selected] { options.samples = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "generator-budget", "Symbolic generator cap >=3 (default 32)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected < 3u) {
                                                                                                throw std::invalid_argument("Generator budget must be at least 3");
                                                                                            }
                                                                                            return [&options, selected] { options.generator_budget = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "picard-order", "Graded Taylor Picard total degree (default 8)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected == 0u || selected > 128u) {
                                                                                                throw std::invalid_argument("Picard order must be 1..128");
                                                                                            }
                                                                                            return [&options, selected] { options.picard_order = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "graded-order", "Graded residual degree 0..8 (default 3)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 8u) {
                                                                                                throw std::invalid_argument("Graded residual degree must be in 0..8");
                                                                                            }
                                                                                            return [&options, selected] { options.graded_order = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "graded-candidates", "both (default) or graded-only",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "both" && selected != "graded-only") {
                                                                                                throw std::invalid_argument("Graded candidates must be both or graded-only");
                                                                                            }
                                                                                            return [&options, selected] { options.graded_candidates = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "compress-output", "Exponential certified output compression 0=off, 1=on",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 1u) {
                                                                                                throw std::invalid_argument("Output compression must be 0 or 1");
                                                                                            }
                                                                                            return [&options, selected] { options.compress_output = selected == 1u; };
                                                                                        }),
                                                            make_valued_argument_parser("", "defect-order", "Defect total degree 0..128 (0: automatic, default 14 for this benchmark)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 128u) {
                                                                                                throw std::invalid_argument("Defect degree must be in 0..128");
                                                                                            }
                                                                                            return [&options, selected] { options.defect_order = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "interp-order", "Interpolated residual degree 0..8 (default 2)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 8u) {
                                                                                                throw std::invalid_argument("Interpolated residual degree must be in 0..8");
                                                                                            }
                                                                                            return [&options, selected] { options.interpolation_order = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "step-strategy", "history (default) or maximum",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "history" && selected != "maximum") {
                                                                                                throw std::invalid_argument("Step strategy must be history or maximum");
                                                                                            }
                                                                                            return [&options, selected] { options.step_strategy = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "growth-interval", "Consecutive full proposals before doubling (default 4)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected == 0u) {
                                                                                                throw std::invalid_argument("Positive growth interval required");
                                                                                            }
                                                                                            return [&options, selected] { options.growth_interval = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "profile", "Exponential or carried affine internal profiling 0=off, 1=on",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 1u) {
                                                                                                throw std::invalid_argument("Profile must be 0 or 1");
                                                                                            }
                                                                                            return [&options, selected] { options.profile_enabled = selected == 1u; };
                                                                                        }),
                                                            make_valued_argument_parser("", "directional-diagnostics", "Directional certificate diagnostics 0=off, 1=checkpoints, 2=every step",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 2u) {
                                                                                                throw std::invalid_argument("Directional diagnostics must be 0,1,2");
                                                                                            }
                                                                                            return [&options, selected] { options.directional_diagnostics = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "mass-diagnostics", "Mass error diagnostics 0=off, 1=checkpoints, 2=every step",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 2u) {
                                                                                                throw std::invalid_argument("Mass diagnostics must be 0,1,2");
                                                                                            }
                                                                                            return [&options, selected] { options.mass_diagnostics = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "progress", "Benchmark progress 0=off, 1=checkpoints, 2=every step",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 2u) {
                                                                                                throw std::invalid_argument("Progress must be 0,1,2");
                                                                                            }
                                                                                            return [&options, selected] { options.progress = selected; };
                                                                                        })}));
        if (!command_line.acquire(argc, argv)) {
            return 0;
        }
        if (options.path != "legacy" &&
            (options.policy == "directional" || options.policy == "interval-directional"))
            throw std::invalid_argument("Common/paired comparison excludes directional configurations");
        if (options.scope != "carried" &&
            IntegratorBenchmark::is_supplemental_application_integrator(options.integrator)) {
            throw std::invalid_argument("Selected additional method requires --scope carried");
        }
        if (options.scope == "carried" &&
            ((options.policy != "all" && options.policy != "interval" && options.policy != "symbolic") ||
             options.mass_diagnostics != 0u || options.directional_diagnostics != 0u)) {
            throw std::invalid_argument("Carried scope requires ordinary interval/symbolic policy and no external composition diagnostics");
        }
        const bool matrix = options.integrator == "continuation-comparison" || options.integrator == "continuation-reference-comparison";
        if (matrix || options.integrator == "affine-comparison" ||
            options.integrator == "affine-gronwall" || options.integrator == "affine-gronwall-patch" ||
            options.integrator == "affine-series" || options.integrator == "affine-series-physical" ||
            options.integrator == "affine-series-original" || options.integrator == "affine-series-original-physical" ||
            options.integrator == "affine-series-physical-endpoint" || options.integrator == "affine-gronwall-series" || options.integrator == "affine-gronwall-series-physical" || options.integrator == "affine-gronwall-series-degree15") {
            if (options.path != "legacy" || options.scope != "local")
                throw std::invalid_argument("Explicit carried scope and common/paired selection exclude the separate affine continuation matrices");
            if (options.policy != (matrix ? "all" : "interval") || options.mass_diagnostics != 0u || options.directional_diagnostics != 0u) {
                throw std::invalid_argument("Continuation matrix requires --policy all; affine comparison requires --policy interval; disable separate diagnostics");
            }
            const Bench::Runner affine_runner(command_line, 2u);
            Bench::Report affine_timings("Common continuation comparison: combined step cost", command_line.summary_fields());
            affine_timings.set_dimension_columns({{"Problem"}, {"Method"}, {"Status"}, {"Reached T"}});
            affine_timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
            affine_timings.set_parameter_header("DP | Graded orders 5/5; Exponential 6/8 residual 3 | tolerance=" +
                                                AffineBenchmark::number(tolerance_value) + " | horizon=" + AffineBenchmark::number(options.horizon.get_d()) +
                                                " | max step=" + AffineBenchmark::number(options.maximum_step.get_d()) +
                                                " | step strategy=" + options.step_strategy + " | growth interval=" + std::to_string(options.growth_interval));
            auto affine_quality = AffineBenchmark::quality_table();
            for (unsigned instance: {1u, 2u, 3u}) {
                if (options.instance != 0u && options.instance != instance) {
                    continue;
                }
                AffineBenchmark::compare("ROBE25-" + std::to_string(instance), robertson(instance),
                                         initial_state(), options, affine_runner, tolerance_value, true, affine_timings, affine_quality);
            }
            affine_timings.print();
            LOGGING_PRINTLN(affine_quality.str())
            return 0;
        }
        const GradedTaylorSeriesIntegrator series{StepMaximumError(tolerance_value)};
        const IntegratorInterface& adapter = series;
        const GradedTaylorPicardIntegrator picard{StepMaximumError(tolerance_value),
                                                  Order(static_cast<DegreeType>(options.picard_order))};
        const IntegratorInterface& picard_adapter = picard;
        const PosteriorTaylorIntegrator posterior{StepMaximumError(tolerance_value)};
        const ExponentialSeriesIntegrator graded{StepMaximumError(tolerance_value),
                                                 SpacialOrder(6u), TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE,
                                                 TemporalOrder(static_cast<DegreeType>(options.graded_order)), 0u,
                                                 ExponentialResidualConstruction::GRADED,
                                                 options.graded_candidates == "graded-only" ? ExponentialGradedCandidatePolicy::GRADED_ONLY : ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, options.defect_order, options.compress_output};
        const ExponentialSeriesIntegrator interpolated{StepMaximumError(tolerance_value),
                                                       SpacialOrder(6u), TemporalOrder(8u), 4096u, DEFAULT_MINIMUM_STEP_SIZE,
                                                       TemporalOrder(static_cast<DegreeType>(options.interpolation_order)), 2u,
                                                       ExponentialResidualConstruction::INTERPOLATION,
                                                       ExponentialGradedCandidatePolicy::BASELINE_AND_GRADED, options.defect_order, options.compress_output};
        const Bench::Runner runner(command_line, 2u);
        auto style = Bench::TableOptions::ruled();
        style.group_columns = {0u, 1u};
        Bench::Report timings(options.scope == "carried" ? "ROBE25 complete carried continuation: combined step cost" :
                              "ROBE25 adaptive integration: cumulative measured stages", command_line.summary_fields());
        if (options.scope == "carried")
            timings.set_dimension_columns({{"Problem"}, {"Method"}, {"Status"}, {"Reached T"}});
        else
            timings.set_dimension_columns({{"Instance"}, {"Method"}, {"Policy"}, {"Status"}, {"Reached T"}, {"Stage"}});
        timings.set_table_options(style);
        timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        timings.set_parameter_header("DP | tolerance=1e-10 | horizon=" + scientific(options.horizon.get_d()) +
                                     " | max step=" + scientific(options.maximum_step.get_d()) +
                                     " | symbolic budget=" + std::to_string(options.generator_budget) +
                                     " | samples=" + std::to_string(options.samples) +
                                     " | profile=" + std::string(options.profile_enabled ? "on" : "off") +
                                     " | mass diagnostics=" + std::to_string(options.mass_diagnostics) +
                                     " | directional diagnostics=" + std::to_string(options.directional_diagnostics) +
                                     " | path=" + options.path +
                                     " | path scope=" + std::string(options.scope == "carried" ? "complete carried transaction" : "local numerical step (external carried composition)") +
                                     " | accuracy contract=" + std::string(options.scope == "carried" ? "native local radii; 16 temporal retries; no local retuning" : "historical full-map local limit; 64 temporal retries") +
                                     " | step strategy=" + options.step_strategy +
                                     " | growth interval=" + std::to_string(options.growth_interval) +
                                     " | picard order=" + std::to_string(options.picard_order) +
                                     " | posterior orders=6/6" +
                                     (options.scope == "carried" ? " | additional series order=8; TaylorPicard default orders" : "") +
                                     " | graded candidates=" + options.graded_candidates +
                                     " | compress output=" + std::string(options.compress_output ? "on" : "off") +
                                     " | defect order=" + (options.defect_order == 0u ? std::string("14 (auto)") : std::to_string(options.defect_order)));
        auto quality = options.scope == "carried" ? AffineBenchmark::quality_table() :
            Bench::Table({{"Instance"}, {"Method"}, {"Policy"}, {"Status"}, {"Reached T"}, {"Steps"}, {"Patches"}, {"Extra retries"}, {"Min h"}, {"Mean h"}, {"Max h"}, {"Generators"}, {"x lower"}, {"x upper"}, {"y lower"}, {"y upper"}, {"z lower"}, {"z upper"}, {"Max width"}, {"Mass lower"}, {"Mass upper"}, {"Mass width"}, {"Verified"}}, style);
        Bench::Table profile_report({{"Instance"}, {"Method"}, {"Policy"}, {"Round"}, {"Inclusive stage"}, {"Calls"}, {"Seconds"}}, style);
        for (unsigned instance: {1u, 2u, 3u}) {
            if (options.instance != 0u && options.instance != instance) {
                continue;
            }
            const auto field = robertson(instance);
            if (options.scope == "carried" &&
                (options.integrator == "all" || IntegratorBenchmark::is_supplemental_application_integrator(options.integrator))) {
                for (const auto& entry : IntegratorBenchmark::make_supplemental_application_integrators(tolerance_value)) {
                    if (options.integrator == "all" || options.integrator == entry.key) {
                        compare(*entry.integrator, field, instance, entry.key, options, runner, timings, quality,
                                profile_report);
                    }
                }
            }
            if (options.integrator == "all" || options.integrator == "graded-series") {
                compare(adapter, field, instance, "graded-series", options, runner, timings, quality, profile_report);
            }
            if (options.integrator == "all" || options.integrator == "graded-picard") {
                compare(picard_adapter, field, instance, "graded-picard-" + std::to_string(options.picard_order),
                        options, runner, timings, quality, profile_report);
            }
            if (options.integrator == "all" || options.integrator == "posterior-taylor") {
                compare(posterior, field, instance, "posterior-taylor-6-6", options, runner, timings, quality,
                        profile_report);
            }
            if (options.integrator == "all" || options.integrator == "exponential-graded") {
                compare(graded, field, instance, "exponential-graded-" + std::to_string(options.graded_order),
                        options, runner, timings, quality, profile_report);
            }
            if (options.integrator == "all" || options.integrator == "exponential-interp") {
                compare(interpolated, field, instance, "exponential-interp-" + std::to_string(options.interpolation_order),
                        options, runner, timings, quality, profile_report);
            }
        }
        timings.print();
        LOGGING_PRINTLN("ROBE25 endpoint quality: Verified requires reaching requested T and mass width < 1e-5")
        LOGGING_PRINTLN(quality.str())
        if (options.scope == "local" && options.profile_enabled && (options.integrator == "all" ||
                                        options.integrator == "exponential-graded" || options.integrator == "exponential-interp")) {
            LOGGING_PRINTLN("Exponential internal profiling: inclusive nested stages; do not sum rows")
            LOGGING_PRINTLN(profile_report.str())
        }
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_robe25: " << error.what())
        return 1;
    }
}
