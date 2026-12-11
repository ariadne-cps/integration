/***************************************************************************
 *            benchmarks/benchmark_posterior_integrators.cpp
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

/** @file benchmarks/benchmark_posterior_integrators.cpp
 *  @brief Compare local validation strategies and independent remainder propagation.
 */

#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "integration/exponential_series_integrator.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/symbolic_flow_step.hpp"

#include "ariadne-benchmarking.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;

constexpr double tolerance_value = 1e-7;
constexpr unsigned samples_per_case = 7u;
constexpr SizeType slab_budget = 4096u;

//! \brief Compare fixed configurations without changing solver defaults.
enum class Method { Series,
                    Picard,
                    Posterior,
                    Constant,
                    Interpolated,
                    Graded };

//! \brief Stable row labels for the six configured solvers.
std::string method_name(Method method, unsigned forcing_degree = 2u) {
    switch (method) {
        case Method::Series:
            return "graded-series";
        case Method::Picard:
            return "graded-picard";
        case Method::Posterior:
            return "posterior-taylor";
        case Method::Constant:
            return "exponential-0";
        case Method::Interpolated:
            return "exponential-interp-" + std::to_string(forcing_degree);
        case Method::Graded:
            return "exponential-graded-" + std::to_string(forcing_degree);
        default:
            throw std::logic_error("Unknown benchmark method");
    }
}

constexpr Method methods[] = {Method::Series, Method::Picard, Method::Posterior,
                              Method::Constant, Method::Interpolated, Method::Graded};

//! \brief A rotated two-mode system, optionally with quadratic coupling.
//! \details In modal coordinates u=(x+y)/2, v=(x-y)/2, the equations are
//! u'=-rate*u+c*v^2, v'=-v, c=0 or 1/16. The solver receives only the
//! original physical equations. The analytic solution is for checks only.
struct Workload {
    bool nonlinear;
    unsigned rate;
    ValidatedVectorMultivariateFunction field;
    ExactBoxType domain;
};

Workload workload(bool nonlinear, unsigned rate) {
    const auto x = EffectiveScalarMultivariateFunction::coordinate(2u, 0u);
    const auto y = EffectiveScalarMultivariateFunction::coordinate(2u, 1u);
    const auto u = (x + y) / 2;
    const auto v = (x - y) / 2;
    const auto du = nonlinear ? -static_cast<int>(rate) * u + sqr(v) / 16
                              : -static_cast<int>(rate) * u;
    const EffectiveVectorMultivariateFunction field = {du - v, du + v};
    return {
        nonlinear, rate, field, ExactBoxType{{-0.25_x, 0.25_x}, {-0.25_x, 0.25_x}}
    };
}

std::string workload_name(const Workload& problem) {
    return problem.nonlinear ? "quadratic-rotated" : "affine-rotated";
}

//! \brief Construct solvers once, using independent spatial and temporal orders.
struct Solvers {
    const unsigned forcing_degree;
    GradedTaylorSeriesIntegrator series{StepMaximumError(tolerance_value),
                                        TrivialSweeper<FloatDP>(dp), DEFAULT_LIPSCHITZ_TOLERANCE,
                                        MinimumSpacialOrder(6u), MinimumTemporalOrder(6u),
                                        MaximumSpacialOrder(6u), MaximumTemporalOrder(6u)};
    GradedTaylorPicardIntegrator picard{StepMaximumError(tolerance_value), Order(6u)};
    PosteriorTaylorIntegrator posterior{StepMaximumError(tolerance_value),
                                        SpacialOrder(6u), TemporalOrder(6u)};
    ExponentialSeriesIntegrator constant{StepMaximumError(tolerance_value),
                                         SpacialOrder(6u), TemporalOrder(8u), slab_budget};
    ExponentialSeriesIntegrator interpolated;
    ExponentialSeriesIntegrator graded;

    explicit Solvers(unsigned selected_forcing_degree = 2u)
        : forcing_degree(selected_forcing_degree),
          interpolated(StepMaximumError(tolerance_value),
                       SpacialOrder(6u), TemporalOrder(8u), slab_budget, DEFAULT_MINIMUM_STEP_SIZE,
                       TemporalOrder(static_cast<DegreeType>(selected_forcing_degree)), 2u, ExponentialResidualConstruction::INTERPOLATION),
          graded(StepMaximumError(tolerance_value),
                 SpacialOrder(6u), TemporalOrder(8u), slab_budget, DEFAULT_MINIMUM_STEP_SIZE,
                 TemporalOrder(static_cast<DegreeType>(selected_forcing_degree)), 0u, ExponentialResidualConstruction::GRADED) {}
};

//! \brief Use the native prescribed-step API, including each legacy bounder.
//! \details Do not supply an analytic a priori box or use the adaptive
//! maximum-step interface. A shorter returned domain is a rejection of
//! this workload, not a successful faster full step.
ValidatedIntegrationStep legacy_step(const SingleFlowIntegratorBase& solver,
                                     const Workload& problem, const StepSizeType& h) {
    const auto flow = solver.flow_step(problem.field, problem.domain, h);
    const auto domain = flow.domain();
    if (domain.dimension() != problem.domain.dimension() + 1u ||
        not(domain[problem.domain.dimension()] == IntervalDomainType(StepSizeType(0u), h))) {
        throw FlowTimeStepException("Legacy solver did not return the full prescribed time domain");
    }
    return validated_integration_step(flow, Interval<StepSizeType>(StepSizeType(0u), h));
}

//! \brief Obtain the full certified local map for the selected method.
ValidatedIntegrationStep local_step(const Solvers& solvers, Method method,
                                    const Workload& problem, const StepSizeType& h) {
    switch (method) {
        case Method::Series:
            return legacy_step(solvers.series, problem, h);
        case Method::Picard:
            return legacy_step(solvers.picard, problem, h);
        case Method::Posterior:
            return solvers.posterior.step(problem.field, problem.domain, h);
        case Method::Constant:
            return solvers.constant.step(problem.field, problem.domain, h);
        case Method::Interpolated:
            return solvers.interpolated.step(problem.field, problem.domain, h);
        case Method::Graded:
            return solvers.graded.step(problem.field, problem.domain, h);
        default:
            throw std::logic_error("Unknown benchmark method");
    }
}

//! \brief Inspect native errors without changing patch representation.
const P& native_patch(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const P*>(patch.raw_pointer());
    if (native == nullptr) {
        throw std::runtime_error("Benchmark requires a native DP Taylor patch");
    }
    return *native;
}

//! \brief Independent analytic reference at a point in physical coordinates.
//! \details Rates are 1,16,128; the resonant rate 2 is not in this sweep.
Vector<X> reference(const Workload& problem, const Vector<X>& point, const StepSizeType& t) {
    const X two_bounds(2u, dp);
    const X rate(problem.rate, dp);
    const X dt(t, dp);
    const X u0 = (point[0u] + point[1u]) / two_bounds;
    const X v0 = (point[0u] - point[1u]) / two_bounds;
    const X fast = exp(-rate * dt);
    const X slow = exp(-dt);
    X u = u0 * fast;
    if (problem.nonlinear) {
        u += (sqr(v0) / X(16u, dp)) * (exp(-two_bounds * dt) - fast) / (rate - two_bounds);
    }
    const X v = v0 * slow;
    return Vector<X>({u + v, u - v});
}

//! \brief An off-axis original point, exciting both modal directions.
Vector<X> sample_point() {
    return Vector<X>({X(0.0625_x, dp), X(-0.03125_x, dp)});
}

//! \brief Two independently validated enclosures must intersect.
//! \details This is an analytic sanity check, not an alternative solver
//! certificate or a test of the entire initial set.
void check_reference(const Vector<X>& actual, const Vector<X>& expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error("Benchmark changed the state dimension");
    }
    for (SizeType i = 0u; i != actual.size(); ++i) {
        if (!is_finite(actual[i].lower_raw()) || !is_finite(actual[i].upper_raw()) ||
            actual[i].lower_raw() > expected[i].upper_raw() ||
            actual[i].upper_raw() < expected[i].lower_raw()) {
            throw std::runtime_error("Benchmark enclosure misses the analytic reference");
        }
    }
}

//! \brief Maximum coordinate width, rounded upwards.
FloatDP max_width(const Vector<X>& values) {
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

//! \brief Apply the same full-map quality contract to all six methods.
void verify_local_contract(const Workload& problem, const StepSizeType& h,
                           const ValidatedIntegrationStep& local) {
    if (local.time_step() != h || !local.has_reach_models() || !local.has_evolve_model() ||
        not(local.evolve_model().domain() == problem.domain)) {
        throw std::runtime_error("Benchmark local solver violated the full-step contract");
    }
    const auto limit = FloatDP(cast_exact(StepMaximumError(tolerance_value).value()), dp);
    const auto error = native_patch(local.evolve_model()).error().raw();
    if (!is_finite(error) || error > limit || tube_error(local) > limit) {
        throw FlowTimeStepException("Full local map exceeds the common tolerance");
    }
}

//! \brief Check the common contract and independent analytic point on a fresh box.
void verify_local(const Workload& problem, const StepSizeType& h,
                  const ValidatedIntegrationStep& local) {
    verify_local_contract(problem, h, local);
    const auto point = sample_point();
    check_reference(native_patch(local.evolve_model())(point), reference(problem, point, h));
    for (const StepSizeType& time: {StepSizeType(0u), hlf(h), h}) {
        for (const auto& section: local.reach_sections(time)) {
            check_reference(native_patch(section)(point), reference(problem, point, time));
        }
    }
}

//! \brief Fixed-decimal display of positive bounds scaled by 10^9.
std::string scaled(const FloatDP& value) {
    return Bench::Table::number(value.get_d() * 1e9, 9u);
}

std::string duration_label(const StepSizeType& duration) {
    return Bench::Table::number(duration.get_d(), 12u);
}

//! \brief Keep distinct numerical failure causes; unexpected errors fail the run.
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

//! \brief Measure full fixed steps, including candidate creation and validation.
//! \details Analytic checks and quality measurements are outside the timed region.
void measure_local(const Solvers& solvers, const Workload& problem, Method method,
                   const StepSizeType& h, const Bench::Runner& runner, Bench::Report& timings,
                   Bench::Table& quality) {
    const std::string kind = workload_name(problem);
    const std::string rate = std::to_string(problem.rate);
    const std::string label = method_name(method);
    const std::string step_label = duration_label(h);
    const std::string name = kind + "/" + rate + "/" + step_label + "/" + label;
    std::optional<ValidatedIntegrationStep> local;
    const auto status = numerical_status([&] {
        const auto samples = runner.run(name, samples_per_case, [&] { local.reset(); }, [&] {
                local.emplace(local_step(solvers, method, problem, h));
                Bench::keep_alive(local.value()); }, [&] { verify_local(problem, h, local.value()); });
        const auto& endpoint = native_patch(local.value().evolve_model());
        FloatDP width(0u, dp);
        for (const auto& section: local.value().reach_sections(hlf(h))) {
            const auto candidate = max_width(native_patch(section)(sample_point()));
            if (candidate > width) {
                width = candidate;
            }
        }
        timings.add_row({kind, rate, step_label, label}, Bench::summarize(samples));
        quality.add_row({kind, rate, step_label, label, "ok",
                         std::to_string(local.value().reach_models().size()),
                         scaled(tube_error(local.value())), scaled(endpoint.error().raw()),
                         scaled(width), scaled(max_width(endpoint(sample_point())))});
    });
    if (status != "ok") {
        quality.add_row({kind, rate, step_label, label, status, "-", "-", "-", "-", "-"});
    }
}

//! \brief Compute support of the conventional independent uniform remainder.
FloatDP remainder_support(const P& state, const Vector<FloatDP>& direction) {
    X support(0u, dp);
    for (SizeType i = 0u; i != state.result_size(); ++i) {
        support += abs(X(direction[i])) * X(state.model(i).error().raw());
    }
    return support.upper_raw();
}

//! \brief Inspect the correlated remainder without materializing it.
FloatDP remainder_support(const SymbolicTaylorState& state, const Vector<FloatDP>& direction) {
    return state.symbolic_remainder().support(direction).raw();
}

//! \brief Compose every reach patch and endpoint on identical precomputed maps.
//! \details Every policy starts with the same identity and original domain.
//! No artificial errors are injected. The local physical domain is held
//! fixed; failure to fit it is reported, not repaired by box restarting.
//! The native common ordinary compositor includes hull construction; the
//! symbolic compositor retains native symbolic tube maps without materializing.
template<class State>
void measure_propagation(const Workload& problem, Method method,
                         const std::vector<ValidatedIntegrationStep>& local_steps,
                         const State& initial, const std::string& policy, const Bench::Runner& runner,
                         Bench::Report& timings, Bench::Table& quality) {
    const std::string rate = std::to_string(problem.rate);
    const std::string step_label = duration_label(local_steps.front().time_step());
    const std::string label = method_name(method);
    const std::string name = "propagation/" + rate + "/" + step_label + "/" + label + "/" + policy;
    State current(initial);
    const auto status = numerical_status([&] {
        const auto samples = runner.run(name, samples_per_case, [&] { current = initial; }, [&] {
                for (const auto& local: local_steps) {
                    if constexpr (std::is_same_v<State,P>) {
                        if (not definitely(subset(current.range(), problem.domain))) {
                            throw FlowBoundsException("Ordinary carried state exceeds the shared local domain");
                        }
                        const auto propagated = compose_validated_flow_step(local,
                            ValidatedVectorMultivariateFunctionPatch(current));
                        Bench::keep_alive(propagated.reach_models());
                        current = native_patch(propagated.evolve_model());
                    } else {
                        if (not definitely(subset(symbolic_flow_domain(current), problem.domain))) {
                            throw FlowBoundsException("Symbolic carried state exceeds the shared local domain");
                        }
                        const auto propagated = compose_symbolic_flow_step(local, current);
                        Bench::keep_alive(propagated.reach_models());
                        current = propagated.evolve_model();
                    }
                }
                Bench::keep_alive(current); }, [&] {
                if (not(current.domain() == initial.domain())) {
                    throw std::runtime_error("Propagation changed the original initial domain");
                }
                check_reference(current(sample_point()),
                    reference(problem, sample_point(), local_steps.back().final_time()));
                if constexpr (!std::is_same_v<State,P>) {
                    if (current.symbolic_remainder().number_of_generators() >
                        current.remainder_policy().max_generators) {
                        throw std::runtime_error("Symbolic generator budget exceeded");
                    }
                } });
        const Vector<FloatDP> axis_x({FloatDP(1u, dp), FloatDP(0u, dp)});
        const Vector<FloatDP> axis_y({FloatDP(0u, dp), FloatDP(1u, dp)});
        const Vector<FloatDP> diagonal(2u, FloatDP(1u, dp));
        const Vector<FloatDP> antidiagonal({FloatDP(1u, dp), FloatDP(-1, dp)});
        std::string generators = "-";
        if constexpr (!std::is_same_v<State, P>) {
            generators = std::to_string(current.symbolic_remainder().number_of_generators());
        }
        timings.add_row({rate, step_label, label, policy}, Bench::summarize(samples));
        quality.add_row({rate, step_label, label, policy, "ok",
                         std::to_string(local_steps.size()), generators,
                         scaled(remainder_support(current, axis_x)), scaled(remainder_support(current, axis_y)),
                         scaled(remainder_support(current, diagonal)), scaled(remainder_support(current, antidiagonal)),
                         scaled(max_width(current(sample_point())))});
    });
    if (status != "ok") {
        quality.add_row({rate, step_label, label, policy, status, "-", "-", "-", "-", "-", "-", "-"});
    }
}

//! \brief Prepare one stationary certified local map outside all policy timings.
//! \details Autonomous dynamics allow reusing it for every time interval.
//! Only the absolute start and the offset are relabeled; no numerical
//! certificate or representation changes between policies.
void propagation_workload(const Solvers& solvers, const Workload& problem, Method method,
                          const StepSizeType& h, unsigned steps, const Bench::Runner& runner,
                          Bench::Report& timings, Bench::Table& quality) {
    std::optional<ValidatedIntegrationStep> local;
    const auto status = numerical_status([&] {
        local.emplace(local_step(solvers, method, problem, h));
        verify_local(problem, h, local.value());
    });
    if (status != "ok") {
        for (const std::string policy: {"interval", "symbolic/32"}) {
            quality.add_row({std::to_string(problem.rate), duration_label(h), method_name(method),
                             policy, "local-" + status, "-", "-", "-", "-", "-", "-", "-"});
        }
        return;
    }
    const auto& certificate = local.value();
    std::vector<ValidatedIntegrationStep> local_steps;
    local_steps.reserve(steps);
    StepSizeType start(0u);
    for (unsigned k = 0u; k != steps; ++k) {
        local_steps.emplace_back(h, certificate.reach(), certificate.evolve(), std::any{},
                                 certificate.reach_models(), certificate.evolve_model(), start,
                                 certificate.reach_time_index(), false, ExactBoxType(0u), start);
        start += h;
    }
    const ExactBoxType original{
        {-0.125_x, 0.125_x},
        {-0.125_x, 0.125_x}
    };
    const P initial = P::identity(original, GradedSweeper<FloatDP>(dp, 6u));
    measure_propagation(problem, method, local_steps, initial, "interval", runner, timings, quality);
    const auto symbolic = make_taylor_function_with_remainder(initial, SymbolicRemainderPolicy(32u));
    measure_propagation(problem, method, local_steps, symbolic, "symbolic/32", runner, timings, quality);
}

//! \brief Relabel an autonomous local certificate with its absolute start time.
ValidatedIntegrationStep at_time(const ValidatedIntegrationStep& certificate,
                                 const StepSizeType& start) {
    return ValidatedIntegrationStep(certificate.time_step(), certificate.reach(), certificate.evolve(),
                                    std::any{}, certificate.reach_models(), certificate.evolve_model(), start,
                                    certificate.reach_time_index(), false, ExactBoxType(0u), start);
}

//! \brief The convex physical domain needed for native continuation.
template<class State>
ExactBoxType carried_domain(const State& state) {
    if constexpr (std::is_same_v<State, P>) {
        return cast_exact_box(UpperBoxType(state.range()));
    } else {
        return symbolic_flow_domain(state);
    }
}

//! \brief Propagate full tube and independent endpoint with the chosen policy.
template<class State>
void trajectory_compose(State& state, const ValidatedIntegrationStep& local) {
    if constexpr (std::is_same_v<State, P>) {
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

//! \brief Inspect polynomial complexity without converting the symbolic remainder.
template<class State>
SizeType polynomial_terms(const State& state) {
    const P& polynomial = [&]() -> const P& {
        if constexpr (std::is_same_v<State, P>) {
            return state;
        } else {
            return state.polynomial_part();
        }
    }();
    SizeType terms = 0u;
    for (SizeType i = 0u; i != polynomial.result_size(); ++i) {
        terms += polynomial.model(i).number_of_nonzeros();
    }
    return terms;
}

//! \brief Cumulative native stage costs in nanoseconds.
struct TrajectoryCosts {
    double local_ns = 0.0;
    double composition_ns = 0.0;
};

//! \brief Successful prefixes and the first numerical rejection.
struct TrajectoryResult {
    std::vector<TrajectoryCosts> prefixes;
    std::string status;
};

//! \brief Selection of the long-horizon matrix; defaults preserve the full sweep.
struct TrajectorySelection {
    std::string integrator = "all";
    unsigned selected_rate = 0u;
    std::string policy = "all";
    std::string sweep = "all";
    unsigned max_steps = 256u;
    unsigned step_denominator = 0u;
    unsigned progress_level = 0u;
    unsigned generator_budget = 32u;
    unsigned forcing_degree = 2u;
    bool forcing_degree_specified = false;
    bool generator_budget_specified = false;
    bool specified = false;

    bool accepts(Method method) const {
        return integrator == "all" || integrator == method_name(method, forcing_degree) ||
               (method == Method::Interpolated && integrator == "exponential-interp") ||
               (method == Method::Graded && integrator == "exponential-graded");
    }
    bool accepts_rate(unsigned candidate_rate) const {
        return selected_rate == 0u || selected_rate == candidate_rate;
    }
    bool accepts_policy(const std::string& candidate_policy) const {
        return policy == "all" || policy == candidate_policy ||
               (policy == "symbolic/32" && candidate_policy == "symbolic");
    }
    std::string symbolic_policy_label() const {
        return "symbolic/" + std::to_string(generator_budget);
    }
    bool accepts_sweep(bool fixed_horizon) const {
        return sweep == "all" || sweep == (fixed_horizon ? "fixed-T" : "fixed-h");
    }
    bool accepts_step(unsigned denominator) const {
        return step_denominator == 0u || step_denominator == denominator;
    }
};

//! \brief Validate diagnostic selector values during command-line acquisition.
List<ArgumentParser> trajectory_selection_parsers(TrajectorySelection& selection) {
    return {
        make_valued_argument_parser("", "integrator",
                                    "Choose a solver name, exponential-interp, exponential-graded, or all",
                                    [&selection](const String& value) -> VoidFunction {
                                        const std::string selected(value);
                                        bool valid = selected == "all" || selected == "exponential-interp" ||
                                                     selected == "exponential-graded";
                                        for (Method method: methods) {
                                            if (selected == method_name(method)) {
                                                valid = true;
                                            }
                                        }
                                        if (!valid) {
                                            throw std::invalid_argument("Unknown trajectory integrator: " + selected);
                                        }
                                        return [&selection, selected] {
                                            selection.integrator = selected;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "rate",
                                    "Choose lambda=16,128 or all",
                                    [&selection](const String& value) -> VoidFunction {
                                        const unsigned selected = value == "all" ? 0u : Bench::parse_unsigned<unsigned>(value);
                                        if (selected != 16u && selected != 128u && value != "all") {
                                            throw std::invalid_argument("Trajectory rate must be 16, 128 or all");
                                        }
                                        return [&selection, selected] {
                                            selection.selected_rate = selected;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "policy",
                                    "Choose interval, symbolic, all (symbolic/32 is a legacy alias)",
                                    [&selection](const String& value) -> VoidFunction {
                                        const std::string selected(value);
                                        if (selected != "all" && selected != "interval" && selected != "symbolic" &&
                                            selected != "symbolic/32") {
                                            throw std::invalid_argument("Unknown trajectory policy: " + selected);
                                        }
                                        return [&selection, selected] {
                                            selection.policy = selected;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "sweep",
                                    "Choose fixed-h, fixed-T or all",
                                    [&selection](const String& value) -> VoidFunction {
                                        const std::string selected(value);
                                        if (selected != "all" && selected != "fixed-h" && selected != "fixed-T") {
                                            throw std::invalid_argument("Unknown trajectory sweep: " + selected);
                                        }
                                        return [&selection, selected] {
                                            selection.sweep = selected;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "max-steps",
                                    "Maximum requested trajectory length, 1..256 (default 256)",
                                    [&selection](const String& value) -> VoidFunction {
                                        const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                        if (selected == 0u || selected > 256u) {
                                            throw std::invalid_argument("Trajectory max-steps must be in 1..256");
                                        }
                                        return [&selection, selected] {
                                            selection.max_steps = selected;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "residual-order",
                                    "Temporal residual degree 0..8 for exponential-interp and exponential-graded (default 2)",
                                    [&selection](const String& value) -> VoidFunction {
                                        const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                        if (selected > 8u) {
                                            throw std::invalid_argument("Residual order must be in 0..8");
                                        }
                                        return [&selection, selected] {
                                            selection.forcing_degree = selected;
                                            selection.forcing_degree_specified = true;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "generator-budget",
                                    "Maximum symbolic generators, at least 2 for this 2D workload (default 32)",
                                    [&selection](const String& value) -> VoidFunction {
                                        const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                        if (selected < 2u) {
                                            throw std::invalid_argument("Trajectory generator budget must be at least 2");
                                        }
                                        return [&selection, selected] {
                                            selection.generator_budget = selected;
                                            selection.generator_budget_specified = true;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "progress",
                                    "Benchmark-only stderr progress: 0=off, 1=checkpoints, 2=every step (default 0)",
                                    [&selection](const String& value) -> VoidFunction {
                                        const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                        if (selected > 2u) {
                                            throw std::invalid_argument("Trajectory progress must be 0, 1 or 2");
                                        }
                                        return [&selection, selected] {
                                            selection.progress_level = selected;
                                            selection.specified = true;
                                        };
                                    }),
        make_valued_argument_parser("", "step-denominator",
                                    "Select a dyadic h=1/N from the chosen sweep",
                                    [&selection](const String& value) -> VoidFunction {
                                        const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                        if (selected == 0u) {
                                            throw std::invalid_argument("Trajectory step denominator must be positive");
                                        }
                                        return [&selection, selected] {
                                            selection.step_denominator = selected;
                                            selection.specified = true;
                                        };
                                    })};
}

//! \brief Write only benchmark progress, independently of library logging.
//! \details The callback is evaluated only when enabled. Standard error
//! is flushed so a diagnostic run can identify the currently active stage
//! without mixing progress with the result tables. No library verbosity
//! is raised and no numerical object is formatted by this channel.
template<class Emit>
void trajectory_progress(unsigned progress_level, unsigned required_level, Emit emit) {
    if (progress_level >= required_level) {
        emit(std::cerr);
        std::cerr << std::endl;
    }
}

//! \brief Log powers of two plus the final requested step.
bool trajectory_checkpoint(unsigned completed_steps, unsigned requested_steps) {
    return completed_steps == requested_steps ||
           (completed_steps != 0u && (completed_steps & (completed_steps - 1u)) == 0u);
}

//! \brief Construct and propagate a prescribed sequence without restart.
//! \details In shared mode the one physical certificate is identical for
//! both policies. In fresh mode the solver sees the actual carried convex
//! domain on every step, and local integration is timed. The first local
//! or composition failure ends the trajectory; no hidden adaptive step,
//! box restart, artificial errors or modal-coordinate solve is allowed.
//! Observer is invoked after each completed step, outside the two stage
//! timers. It is empty during measured rounds and checks every prefix
//! during a separate replay.
template<class State, class Observer>
TrajectoryResult run_trajectory(const Solvers& solvers, const Workload& problem,
                                Method method, const StepSizeType& h, unsigned steps,
                                const std::optional<ValidatedIntegrationStep>& shared, State& current,
                                const std::string& diagnostic_label, unsigned progress_level, Observer observe) {
    TrajectoryResult result{{}, "ok"};
    result.prefixes.reserve(steps);
    TrajectoryCosts cumulative;
    StepSizeType start(0u);
    for (unsigned k = 0u; k != steps; ++k) {
        trajectory_progress(progress_level, 2u, [&](std::ostream& progress_stream) {
            progress_stream << diagnostic_label << " step " << k + 1u << '/' << steps << " local preparation started";
        });
        std::optional<ValidatedIntegrationStep> local;
        if (shared.has_value()) {
            local.emplace(at_time(shared.value(), start));
        } else {
            const auto local_status = numerical_status([&] {
                cumulative.local_ns += Bench::measure_ns([&] {
                    const Workload actual{problem.nonlinear, problem.rate, problem.field,
                                          carried_domain(current)};
                    local.emplace(at_time(local_step(solvers, method, actual, h), start));
                    verify_local_contract(actual, h, local.value());
                    Bench::keep_alive(local.value());
                });
            });
            if (local_status != "ok") {
                result.status = "local-" + local_status;
                trajectory_progress(progress_level, 1u, [&](std::ostream& progress_stream) {
                    progress_stream << diagnostic_label << " step " << k + 1u << '/' << steps << " rejected: " << result.status;
                });
                break;
            }
        }
        trajectory_progress(progress_level, 2u, [&](std::ostream& progress_stream) {
            progress_stream << diagnostic_label << " step " << k + 1u << '/' << steps
                            << " composition started, local patches=" << local.value().reach_models().size();
        });
        const auto composition_status = numerical_status([&] {
            cumulative.composition_ns += Bench::measure_ns([&] {
                if (not definitely(subset(carried_domain(current), local.value().evolve_model().domain()))) {
                    throw FlowBoundsException("Carried state exceeds the certified local domain");
                }
                trajectory_compose(current, local.value());
                Bench::keep_alive(current);
            });
        });
        if (composition_status != "ok") {
            result.status = "compose-" + composition_status;
            trajectory_progress(progress_level, 1u, [&](std::ostream& progress_stream) {
                progress_stream << diagnostic_label << " step " << k + 1u << '/' << steps << " rejected: " << result.status;
            });
            break;
        }
        start += h;
        result.prefixes.push_back(cumulative);
        if (trajectory_checkpoint(k + 1u, steps)) {
            trajectory_progress(progress_level, 1u, [&](std::ostream& progress_stream) {
                progress_stream << diagnostic_label << " checkpoint " << k + 1u << '/' << steps
                                << " local_ms=" << cumulative.local_ns / 1e6 << " compose_ms=" << cumulative.composition_ns / 1e6
                                << " local_patches=" << local.value().reach_models().size();
            });
        }
        observe(k + 1u, start, current, local.value().reach_models().size());
        trajectory_progress(progress_level, 2u, [&](std::ostream& progress_stream) {
            progress_stream << diagnostic_label << " step " << k + 1u << '/' << steps << " completed";
        });
    }
    return result;
}

//! \brief Verify a propagated endpoint against an independent analytic point.
template<class State>
void verify_prefix(const Workload& problem, const State& initial,
                   const State& current, const StepSizeType& elapsed) {
    if (not(current.domain() == initial.domain())) {
        throw std::runtime_error("Trajectory changed the original initial domain");
    }
    check_reference(current(sample_point()), reference(problem, sample_point(), elapsed));
    if constexpr (!std::is_same_v<State, P>) {
        if (current.symbolic_remainder().number_of_generators() >
            current.remainder_policy().max_generators) {
            throw std::runtime_error("Trajectory exceeded the symbolic generator budget");
        }
    }
}

//! \brief Each completed prefix carries its own samples and status.
struct PrefixSamples {
    Bench::Samples local;
    Bench::Samples composition;
    Bench::Samples combined;
};

//! \brief Powers of two are displayed by default; optional full trajectory.
bool report_prefix(unsigned completed, unsigned requested, bool all_steps, bool fixed_horizon) {
    if (all_steps || completed == requested) {
        return true;
    }
    return !fixed_horizon && (completed & (completed - 1u)) == 0u;
}

//! \brief Compare long-horizon native continuations with independent quality replay.
//! \details The timing report uses cumulative sums of the two instrumented
//! stage timers, not the Runner's outer wall-clock statistic. Preparation,
//! shared-map construction, absolute-time relabeling in shared mode,
//! independent analytic quality replay and report formatting are excluded.
//! Every measured round must have the same number of successful prefixes
//! and termination status. Report successful prefixes even when a later
//! step fails, but never report the requested failed horizon as successful.
template<class State>
void measure_trajectory(const Solvers& solvers, const Workload& problem, Method method,
                        const StepSizeType& h, unsigned requested, bool fixed_horizon, bool all_steps,
                        const std::optional<ValidatedIntegrationStep>& shared, const State& initial,
                        const std::string& policy, unsigned sample_count, unsigned progress_level,
                        const Bench::Runner& runner, Bench::Report& timings, Bench::Table& quality, Bench::Table& failures) {
    const std::string sweep = fixed_horizon ? "fixed-T" : "fixed-h";
    const std::string rate = std::to_string(problem.rate);
    const std::string step_label = duration_label(h);
    const std::string method_label = method_name(method, solvers.forcing_degree);
    const std::string requested_label = std::to_string(requested);
    const std::string label = sweep + "/" + rate + "/" + step_label + "/" + requested_label + "/" + method_label + "/" + policy;
    State current(initial);
    TrajectoryResult measured;
    std::optional<SizeType> completed;
    std::string termination;
    std::vector<PrefixSamples> prefix_samples(requested);
    unsigned round_index = 0u;
    (void)runner.run(label, sample_count, [&] {
            current = initial;
            trajectory_progress(progress_level, 1u, [&](std::ostream& progress_stream) {
                progress_stream << label << " round " << round_index+1u
                    << (round_index < runner.warmups() ? " warmup" : " measured") << " started";
            }); }, [&] { measured = run_trajectory(solvers, problem, method, h, requested, shared, current,
                                                                                   label + " measured/warmup round " + std::to_string(round_index + 1u), progress_level,
                                                                                   [](unsigned, const StepSizeType&, const State&, SizeType) {}); }, [&] {
            const SizeType prefix_count = measured.prefixes.size();
            if (completed.has_value()) {
                if (completed.value() != prefix_count || termination != measured.status) {
                    throw std::runtime_error("Trajectory termination changed across benchmark rounds");
                }
            } else {
                completed = prefix_count;
                termination = measured.status;
            }
            StepSizeType elapsed(0u);
            for (SizeType i = 0u; i != prefix_count; ++i) {
                elapsed += h;
                if (round_index >= runner.warmups()) {
                    auto& samples = prefix_samples[i];
                    const auto& costs = measured.prefixes[i];
                    samples.local.add(costs.local_ns);
                    samples.composition.add(costs.composition_ns);
                    samples.combined.add(costs.local_ns+costs.composition_ns);
                }
            }
            if (prefix_count != 0u) {
                verify_prefix(problem,initial,current,elapsed);
            }
            trajectory_progress(progress_level, 1u, [&](std::ostream& progress_stream) {
                progress_stream << label << " round " << round_index+1u
                    << " completed, prefixes=" << prefix_count << " status=" << measured.status;
            });
            ++round_index; });
    const auto number_completed = completed.value();
    if (termination != "ok") {
        failures.add_row({sweep, rate, step_label, requested_label, method_label, policy,
                          std::to_string(number_completed), termination});
    }
    current = initial;
    trajectory_progress(progress_level, 1u, [&](std::ostream& progress_stream) {
        progress_stream << label << " quality replay started";
    });
    const auto replay = run_trajectory(solvers, problem, method, h, requested, shared, current,
                                       label + " replay", progress_level,
                                       [&](unsigned k, const StepSizeType& elapsed, const State& state, SizeType patches) {
                                           trajectory_progress(progress_level, 2u, [&](std::ostream& progress_stream) {
                                               progress_stream << label << " replay verification step " << k << " started";
                                           });
                                           verify_prefix(problem, initial, state, elapsed);
                                           if (!report_prefix(k, requested, all_steps, fixed_horizon) &&
                                               static_cast<SizeType>(k) != number_completed) {
                                               return;
                                           }
                                           const auto& samples = prefix_samples[k - 1u];
                                           const std::string progress = std::to_string(k);
                                           const std::string elapsed_label = duration_label(elapsed);
                                           if (!shared.has_value()) {
                                               timings.add_row({sweep, rate, step_label, requested_label, progress, elapsed_label, method_label, policy, "local"},
                                                               Bench::summarize(samples.local));
                                           }
                                           timings.add_row({sweep, rate, step_label, requested_label, progress, elapsed_label, method_label, policy, "compose"},
                                                           Bench::summarize(samples.composition));
                                           if (!shared.has_value()) {
                                               timings.add_row({sweep, rate, step_label, requested_label, progress, elapsed_label, method_label, policy, "combined"},
                                                               Bench::summarize(samples.combined));
                                           }
                                           const Vector<FloatDP> axis_x({FloatDP(1u, dp), FloatDP(0u, dp)});
                                           const Vector<FloatDP> axis_y({FloatDP(0u, dp), FloatDP(1u, dp)});
                                           const Vector<FloatDP> diagonal(2u, FloatDP(1u, dp));
                                           const Vector<FloatDP> antidiagonal({FloatDP(1u, dp), FloatDP(-1, dp)});
                                           std::string generators = "-";
                                           if constexpr (!std::is_same_v<State, P>) {
                                               generators = std::to_string(state.symbolic_remainder().number_of_generators());
                                           }
                                           const Vector<X> range_values = cast_singleton(UpperBoxType(state.range()));
                                           quality.add_row({sweep, rate, step_label, requested_label, progress, elapsed_label, method_label, policy,
                                                            std::to_string(patches), std::to_string(polynomial_terms(state)), generators,
                                                            scaled(remainder_support(state, axis_x)), scaled(remainder_support(state, axis_y)),
                                                            scaled(remainder_support(state, diagonal)), scaled(remainder_support(state, antidiagonal)),
                                                            scaled(max_width(state(sample_point()))), scaled(max_width(range_values))});
                                       });
    trajectory_progress(progress_level, 1u, [&](std::ostream& progress_stream) {
        progress_stream << label << " quality replay completed, prefixes=" << replay.prefixes.size()
                        << " status=" << replay.status;
    });
    if (replay.prefixes.size() != number_completed || replay.status != termination) {
        throw std::runtime_error("Untimed trajectory replay changed termination");
    }
}

//! \brief Run the same requested sequence with both remainder policies.
void trajectory_workload(const Solvers& solvers, const Workload& problem, Method method,
                         const StepSizeType& h, unsigned requested, bool fixed_horizon, bool fresh_maps,
                         bool all_steps, unsigned sample_count, const TrajectorySelection& selection,
                         const Bench::Runner& runner, Bench::Report& timings,
                         Bench::Table& quality, Bench::Table& failures) {
    const std::string configuration_label = std::string(fixed_horizon ? "fixed-T" : "fixed-h") + "/" + std::to_string(problem.rate) + "/" + duration_label(h) + "/" + std::to_string(requested) + "/" + method_name(method, solvers.forcing_degree);
    const std::string symbolic_label = selection.symbolic_policy_label();
    trajectory_progress(selection.progress_level, 1u, [&](std::ostream& progress_stream) {
        progress_stream << configuration_label << " configuration started";
    });
    std::optional<ValidatedIntegrationStep> shared;
    if (!fresh_maps) {
        trajectory_progress(selection.progress_level, 1u, [&](std::ostream& progress_stream) {
            progress_stream << configuration_label << " shared local certification started";
        });
        const auto status = numerical_status([&] {
            const double preparation_ns = Bench::measure_ns([&] {
                shared.emplace(local_step(solvers, method, problem, h));
                verify_local(problem, h, shared.value());
            });
            trajectory_progress(selection.progress_level, 1u, [&](std::ostream& progress_stream) {
                progress_stream << configuration_label << " shared local certification completed, ms="
                                << preparation_ns / 1e6 << " patches=" << shared.value().reach_models().size();
            });
            (void)preparation_ns;
        });
        if (status != "ok") {
            trajectory_progress(selection.progress_level, 1u, [&](std::ostream& progress_stream) {
                progress_stream << configuration_label << " shared local certification rejected: " << status;
            });
            for (const std::string policy: {"interval", "symbolic"}) {
                if (!selection.accepts_policy(policy)) {
                    continue;
                }
                failures.add_row({fixed_horizon ? "fixed-T" : "fixed-h", std::to_string(problem.rate),
                                  duration_label(h), std::to_string(requested), method_name(method, solvers.forcing_degree),
                                  policy == "symbolic" ? symbolic_label : policy, "0", "local-" + status});
            }
            return;
        }
    }
    const ExactBoxType original{
        {-0.125_x, 0.125_x},
        {-0.125_x, 0.125_x}
    };
    const P initial = P::identity(original, GradedSweeper<FloatDP>(dp, 6u));
    if (selection.accepts_policy("interval")) {
        measure_trajectory(solvers, problem, method, h, requested, fixed_horizon, all_steps, shared,
                           initial, "interval", sample_count, selection.progress_level, runner, timings, quality, failures);
    }
    if (selection.accepts_policy("symbolic")) {
        const auto symbolic = make_taylor_function_with_remainder(initial,
                                                                  SymbolicRemainderPolicy(selection.generator_budget));
        measure_trajectory(solvers, problem, method, h, requested, fixed_horizon, all_steps, shared,
                           symbolic, symbolic_label, sample_count, selection.progress_level, runner, timings, quality, failures);
    }
    trajectory_progress(selection.progress_level, 1u, [&](std::ostream& progress_stream) {
        progress_stream << configuration_label << " configuration completed";
    });
}

//! \brief Independent fixed-step and fixed-horizon sweeps, up to 256 steps.
void long_horizon_benchmark(const Solvers& solvers, const Bench::CommandLine& command_line,
                            bool fresh_maps, bool all_steps, unsigned sample_count,
                            const TrajectorySelection& selection) {
    if (selection.forcing_degree_specified && selection.integrator != "all" &&
        selection.integrator != "exponential-interp" && selection.integrator != "exponential-graded" &&
        !((selection.integrator == "exponential-interp-2" || selection.integrator == "exponential-graded-2") &&
          selection.forcing_degree == 2u)) {
        throw std::invalid_argument("Residual order requires an exponential family selector or all");
    }
    if (selection.policy == "symbolic/32" && selection.generator_budget != 32u) {
        throw std::invalid_argument("Policy symbolic/32 requires budget 32; use symbolic for other budgets");
    }
    if (selection.policy == "interval" && selection.generator_budget_specified) {
        throw std::invalid_argument("Generator budget requires a symbolic trajectory");
    }
    const Bench::Runner runner(command_line, 2u);
    auto style = Bench::TableOptions::ruled();
    style.group_columns = {0u, 1u};
    const std::string mode = fresh_maps ? "fresh local maps" : "shared local maps";
    Bench::Report timings("Trajectory cumulative stage costs: " + mode, command_line.summary_fields());
    timings.set_dimension_columns({{"Sweep"}, {"Rate"}, {"h"}, {"Requested"}, {"Completed"}, {"T"}, {"Method"}, {"Policy"}, {"Stage"}});
    timings.set_table_options(style);
    timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
    timings.set_parameter_header("DP | quadratic rotated | tolerance=1e-7 | symbolic budget=" +
                                 std::to_string(selection.generator_budget) + " | residual degree=" +
                                 std::to_string(solvers.forcing_degree) + " | interpolation refinements=2 | " +
                                 std::to_string(sample_count) + " samples | cumulative measured stages");
    Bench::Table quality({{"Sweep"}, {"Rate"}, {"h"}, {"Requested"}, {"Completed"}, {"T"}, {"Method"}, {"Policy"}, {"Local patches"}, {"Terms"}, {"Generators"}, {"h(1,0) x1e9"}, {"h(0,1) x1e9"}, {"h(1,1) x1e9"}, {"h(1,-1) x1e9"}, {"Point width x1e9"}, {"Range width x1e9"}}, style);
    Bench::Table failures({{"Sweep"}, {"Rate"}, {"h"}, {"Requested"}, {"Method"}, {"Policy"}, {"Completed"}, {"Status"}}, style);
    unsigned selected_configurations = 0u;
    for (unsigned rate: {16u, 128u}) {
        if (!selection.accepts_rate(rate)) {
            continue;
        }
        const auto problem = workload(true, rate);
        for (Method method: methods) {
            if (!selection.accepts(method)) {
                continue;
            }
            if (selection.accepts_sweep(false)) {
                if (selection.accepts_step(1024u)) {
                    ++selected_configurations;
                    trajectory_workload(solvers, problem, method, StepSizeType(0.0009765625_x),
                                        selection.max_steps, false, fresh_maps, all_steps,
                                        sample_count, selection, runner, timings, quality, failures);
                }
                if (selection.accepts_step(64u)) {
                    ++selected_configurations;
                    trajectory_workload(solvers, problem, method, StepSizeType(0.015625_x),
                                        selection.max_steps, false, fresh_maps, all_steps,
                                        sample_count, selection, runner, timings, quality, failures);
                }
            }
            if (selection.accepts_sweep(true)) {
                StepSizeType h(0.125_x);
                for (unsigned steps = 1u; steps <= selection.max_steps; steps *= 2u) {
                    if (selection.accepts_step(8u * steps)) {
                        ++selected_configurations;
                        trajectory_workload(solvers, problem, method, h, steps, true, fresh_maps, all_steps,
                                            sample_count, selection, runner, timings, quality, failures);
                    }
                    h = hlf(h);
                }
            }
        }
    }
    if (selected_configurations == 0u) {
        throw std::invalid_argument("No trajectory configurations match the selected filters");
    }
    timings.print();
    LOGGING_PRINTLN("Trajectory endpoint quality; range width is the maximum coordinate width of the full endpoint box")
    LOGGING_PRINTLN(quality.str())
    LOGGING_PRINTLN("Numerical termination; completed is the last certified prefix (no restart)")
    LOGGING_PRINTLN(failures.str())
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Bench::CommandLine command_line;
        bool long_horizon = false;
        bool fresh_maps = false;
        bool all_steps = false;
        unsigned sample_count = samples_per_case;
        TrajectorySelection selection;
        command_line.add(CommandLineContribution("posterior-trajectory-selection",
                                                 trajectory_selection_parsers(selection)));
        command_line.add(CommandLineContribution("posterior-trajectory", {make_unvalued_argument_parser("", "long-horizon", "Run fixed-h and fixed-T trajectories up to 256 steps",
                                                                                                        [&long_horizon] { long_horizon = true; }),
                                                                          make_unvalued_argument_parser("", "fresh-maps", "Recompute each local map on the carried domain in long-horizon mode",
                                                                                                        [&fresh_maps] { fresh_maps = true; }),
                                                                          make_unvalued_argument_parser("", "all-steps", "Report every successful trajectory prefix, not only checkpoints",
                                                                                                        [&all_steps] { all_steps = true; }),
                                                                          make_valued_argument_parser("", "trajectory-samples", "Measured rounds per trajectory (default 7)",
                                                                                                      [&sample_count](const String& value) -> VoidFunction {
                                                                                                          const unsigned parsed = Bench::parse_unsigned<unsigned>(value);
                                                                                                          if (parsed == 0u) {
                                                                                                              throw std::invalid_argument("Trajectory samples must be positive");
                                                                                                          }
                                                                                                          return [&sample_count, parsed] { sample_count = parsed; };
                                                                                                      })}));
        if (!command_line.acquire(argc, argv)) {
            return 0;
        }
        const Solvers solvers(selection.forcing_degree);
        if (long_horizon) {
            long_horizon_benchmark(solvers, command_line, fresh_maps, all_steps, sample_count, selection);
            return 0;
        }
        if (fresh_maps || all_steps || selection.specified || sample_count != samples_per_case) {
            throw std::invalid_argument("Trajectory options require --long-horizon");
        }
        const Bench::Runner runner(command_line, 2u);
        auto style = Bench::TableOptions::ruled();
        style.group_columns = {0u, 1u};
        Bench::Report local_times("Full local step: validation strategies", command_line.summary_fields());
        local_times.set_dimension_columns({{"Workload"}, {"Rate"}, {"h"}, {"Method"}});
        local_times.set_table_options(style);
        local_times.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        local_times.set_parameter_header("DP | tolerance=1e-7 | 7 samples | Taylor 6/6, Picard total 6, exponential space 6/slab 8/residual 0 or 2");
        Bench::Table local_quality({{"Workload"}, {"Rate"}, {"h"}, {"Method"}, {"Status"}, {"Patches"}, {"Tube err x1e9"}, {"End err x1e9"}, {"Mid width x1e9"}, {"End width x1e9"}}, style);
        for (bool nonlinear: {false, true}) {
            for (unsigned rate: {1u, 16u, 128u}) {
                const auto problem = workload(nonlinear, rate);
                for (const StepSizeType& h: {StepSizeType(0.0009765625_x), StepSizeType(0.0078125_x),
                                             StepSizeType(0.0625_x), StepSizeType(0.25_x)}) {
                    for (Method method: methods) {
                        measure_local(solvers, problem, method, h, runner, local_times, local_quality);
                    }
                }
            }
        }
        local_times.print();
        LOGGING_PRINTLN("Local full-step statuses and certified bounds (widths at one fixed off-axis initial point)")
        LOGGING_PRINTLN(local_quality.str())

        Bench::Report propagation_times("Fixed-horizon propagation: local solve excluded", command_line.summary_fields());
        propagation_times.set_dimension_columns({{"Rate"}, {"h"}, {"Method"}, {"Policy"}});
        propagation_times.set_table_options(style);
        propagation_times.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        propagation_times.set_parameter_header("DP | quadratic rotated | horizon=1/8 | shared local maps | 7 samples | symbolic budget 32");
        Bench::Table propagation_quality({{"Rate"}, {"h"}, {"Method"}, {"Policy"}, {"Status"}, {"Steps"}, {"Generators"}, {"h(1,0) x1e9"}, {"h(0,1) x1e9"}, {"h(1,1) x1e9"}, {"h(1,-1) x1e9"}, {"End width x1e9"}}, style);
        for (unsigned rate: {16u, 128u}) {
            const auto problem = workload(true, rate);
            for (Method method: methods) {
                propagation_workload(solvers, problem, method, StepSizeType(0.00390625_x), 32u,
                                     runner, propagation_times, propagation_quality);
                propagation_workload(solvers, problem, method, StepSizeType(0.015625_x), 8u,
                                     runner, propagation_times, propagation_quality);
            }
        }
        propagation_times.print();
        LOGGING_PRINTLN("Final remainder directional supports and point widths (not full reachable-set widths)")
        LOGGING_PRINTLN(propagation_quality.str())
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_posterior_integrators: " << error.what())
        return 1;
    }
}
