/***************************************************************************
 *            benchmark_p3_integrators.cpp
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

/** @file benchmarks/benchmark_p3_integrators.cpp
 *  @brief Whole-version matched-horizon DP53 comparison of seven integrators.
 */

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "../src/affine_step_profile.hpp"
#include "implementation_path.hpp"

using namespace Ariadne;
using namespace Ariadne::IntegrationDetail;

namespace {
using Clock = std::chrono::steady_clock;
using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;
constexpr double tolerance = 1e-8;
constexpr unsigned samples = 5u;
constexpr unsigned step_budget = 256u;

struct Solver {
    std::string name;
    std::string path;
    std::unique_ptr<IntegratorBase> integrator;
};

std::vector<Solver> solvers(const std::string& selected_path) {
    std::vector<Solver> result;
    const auto append = [&](const std::string& name, const IntegratorBase& prototype) {
        auto paths = Ariadne::Benchmarking::make_implementation_path_trials(prototype, selected_path);
        for (auto& path : paths)
            result.push_back({name, path.name, std::move(path.solver)});
    };
    for (auto& entry : IntegratorBenchmark::make_all_integrators(tolerance))
        append(entry.key, *entry.integrator);
    const ExponentialSeriesIntegrator exponential(StepMaximumError(tolerance), SpacialOrder(6u), TemporalOrder(8u));
    append("exponential-series", exponential);
    const PosteriorTaylorIntegrator posterior(StepMaximumError(tolerance), SpacialOrder(6u), TemporalOrder(6u));
    append("posterior-taylor", posterior);
    return result;
}

struct Workload {
    std::string name;
    ValidatedVectorMultivariateFunction field;
    ExactBoxType initial;
    bool constant_velocity = false;
    bool scalar_linear = false;
};

std::vector<Workload> workloads() {
    using F = EffectiveScalarMultivariateFunction;
    using V = EffectiveVectorMultivariateFunction;
    const auto x = F::coordinate(1u, 0u);
    std::vector<Workload> result;
    result.push_back({"constant", V{F::constant(1u, 1)}, ExactBoxType{{0.125_x, 0.25_x}}, true});
    result.push_back({"scalar_linear", V{x}, ExactBoxType{{0.125_x, 0.25_x}}, false, true});
    for (const auto& entry : IntegratorBenchmark::make_cases())
        result.push_back({entry.name, entry.vector_field, entry.domain});
    return result;
}

struct Outcome {
    std::string status = "complete";
    unsigned steps = 0u;
    unsigned shortened = 0u;
    StepSizeType reached{0u};
    std::optional<ValidatedIntegrationStep> last;
    std::vector<double> tube_lower;
    std::vector<double> tube_upper;
    double max_reach_error = 0.0;
    double endpoint_error = 0.0;
};

double model_error(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* model = dynamic_cast<const Model*>(patch.raw_pointer());
    if (!model || model->precision() != dp || !is_finite(model->error().raw()))
        throw std::logic_error("P3 benchmark requires finite DP Taylor models");
    return model->error().raw().get_d();
}

void observe(Outcome& outcome, const ValidatedIntegrationStep& step) {
    const auto& tube = step.reach();
    const auto& endpoint = step.evolve();
    if (tube.dimension() != outcome.tube_lower.size() || endpoint.dimension() != tube.dimension())
        throw std::logic_error("P3 benchmark returned incompatible state dimension");
    for (SizeType i = 0u; i != tube.dimension(); ++i) {
        const auto lo = tube[i].lower_bound().raw(), hi = tube[i].upper_bound().raw();
        if (!is_finite(lo) || !is_finite(hi) || !(lo <= hi) ||
            !is_finite(endpoint[i].lower_bound().raw()) || !is_finite(endpoint[i].upper_bound().raw()) ||
            !(endpoint[i].lower_bound().raw() <= endpoint[i].upper_bound().raw()))
            throw std::logic_error("P3 benchmark returned invalid state bounds");
        outcome.tube_lower[i] = std::min(outcome.tube_lower[i], lo.get_d());
        outcome.tube_upper[i] = std::max(outcome.tube_upper[i], hi.get_d());
    }
    for (const auto& patch : step.reach_models())
        outcome.max_reach_error = std::max(outcome.max_reach_error, model_error(patch));
    outcome.endpoint_error = model_error(step.evolve_model());
}

// Measure the complete actual carried-map trajectory, never restart from
// a rectangular range. The cap, horizon and configured local tolerance
// are identical across solvers and checkouts; internal orders are recorded
// by the fixed solver factory above, not tuned to a result.
template<bool ReportProgress>
Outcome trajectory(const Solver& solver, const Workload& problem,
                   const StepSizeType& horizon, const StepSizeType& cap) {
    Outcome outcome;
    outcome.tube_lower.assign(problem.initial.dimension(), std::numeric_limits<double>::infinity());
    outcome.tube_upper.assign(problem.initial.dimension(), -std::numeric_limits<double>::infinity());
    try {
        while (outcome.reached < horizon && outcome.steps < step_budget) {
            const StepSizeType requested = min(cap, horizon-outcome.reached);
            if constexpr (ReportProgress) {
                std::cerr << "  profile: step " << outcome.steps+1u << "/" << step_budget
                          << ", reached=" << outcome.reached.get_d() << "/" << horizon.get_d()
                          << ", requested=" << requested.get_d() << '\n';
            }
            const auto request = outcome.last
                ? ValidatedIntegrationRequest(problem.field, *outcome.last, suggest(requested))
                : ValidatedIntegrationRequest(problem.field, problem.initial, suggest(requested));
            auto step = solver.integrator->step(request);
            if (step.parameter_partition().has_value() != (solver.path == "common"))
                throw std::logic_error("P3 benchmark dispatched through the wrong implementation path");
            if (step.initial_time() != outcome.reached || !(step.time_step() > StepSizeType(0u)) ||
                step.time_step() > requested || step.final_time() > horizon)
                throw std::logic_error("P3 benchmark violated its time contract");
            if (step.time_step() < requested) ++outcome.shortened;
            observe(outcome, step);
            outcome.reached = step.final_time();
            ++outcome.steps;
            outcome.last = std::move(step);
        }
        if (outcome.reached != horizon) outcome.status = "step_budget";
    } catch (const FlowTimeStepException&) {
        outcome.status = "uncertified";
    } catch (const FlowBoundsException&) {
        outcome.status = "bounds";
    } catch (const IncompleteFlowException&) {
        outcome.status = "incomplete";
    } catch (const BoundingNotFoundException&) {
        outcome.status = "bounding_not_found";
    }
    return outcome;
}

void verify(const Workload& problem, const Outcome& outcome) {
    if (!outcome.last || (!problem.constant_velocity && !problem.scalar_linear)) return;
    const auto* model = dynamic_cast<const Model*>(outcome.last->evolve_model().raw_pointer());
    if (!model || !definitely(model->domain() == problem.initial))
        throw std::logic_error("P3 analytic trajectory changed original chart");
    const FloatDPBounds t(Dyadic(outcome.reached), dp);
    for (const auto& endpoint : {problem.initial[0u].lower_bound(), problem.initial[0u].upper_bound()}) {
        const FloatDPBounds x(Dyadic(endpoint), dp);
        const auto expected = problem.constant_velocity ? x+t : x*exp(t);
        const auto actual = (*model)(Vector<FloatDPBounds>{x});
        if (!definitely(refines(expected, actual[0u])))
            throw std::logic_error("P3 analytic endpoint inclusion failed");
    }
}

std::size_t count(const AffineStepProfile& profile, AffineProfileEvent event) {
    return profile.events[static_cast<std::size_t>(event)];
}

void widths(const Outcome& outcome) {
    for (SizeType i = 0u; i != outcome.tube_lower.size(); ++i) {
        if (i != 0u) std::cout << ';';
        std::cout << outcome.tube_upper[i] - outcome.tube_lower[i];
    }
    std::cout << ',';
    const auto& endpoint = outcome.last->evolve();
    for (SizeType i = 0u; i != endpoint.dimension(); ++i) {
        if (i != 0u) std::cout << ';';
        std::cout << (Dyadic(endpoint[i].upper_bound().raw()) -
                      Dyadic(endpoint[i].lower_bound().raw())).get_d();
    }
}

void measure(const Solver& solver, const Workload& problem,
             const StepSizeType& horizon, const StepSizeType& cap) {
    std::cerr << "[P3] " << solver.name << " / " << solver.path << " / " << problem.name
              << " / horizon=" << horizon.get_d() << " / profile\n";
    AffineStepProfile profile;
    const auto baseline = [&] {
        ScopedAffineStepProfile scope(&profile);
        return trajectory<true>(solver, problem, horizon, cap);
    }();
    verify(problem, baseline);
    std::cerr << "  profile: " << baseline.status << ", steps=" << baseline.steps
              << ", reached=" << baseline.reached.get_d() << '/' << horizon.get_d() << '\n';
    std::vector<double> timings;
    for (unsigned i = 0u; i != samples; ++i) {
        std::cerr << "[P3] " << solver.name << " / " << solver.path << " / " << problem.name
                  << " / horizon=" << horizon.get_d() << " / repetition "
                  << i+1u << '/' << samples << '\n';
        const auto start = Clock::now();
        const auto result = trajectory<false>(solver, problem, horizon, cap);
        timings.push_back(std::chrono::duration<double, std::micro>(Clock::now()-start).count());
        if (result.status != baseline.status || result.reached != baseline.reached ||
            result.steps != baseline.steps || result.shortened != baseline.shortened)
            throw std::logic_error("P3 benchmark changed trajectory workload between repetitions");
        verify(problem, result);
    }
    std::sort(timings.begin(), timings.end());
    std::cout << solver.name << ',' << solver.path << ',' << problem.name << ',' << horizon.get_d() << ',' << cap.get_d()
              << ',' << tolerance << ',' << baseline.status << ',' << baseline.reached.get_d()
              << ',' << baseline.steps << ',' << baseline.shortened << ',';
    if (baseline.last) {
        std::cout << baseline.max_reach_error << ',' << baseline.endpoint_error << ',';
        widths(baseline);
    } else std::cout << ",,,";
    std::cout << ',' << timings[samples/2u] << ','
              << count(profile, AffineProfileEvent::EulerAdaptiveLipschitzReduced) << ','
              << count(profile, AffineProfileEvent::EulerAdaptiveContractionRejected) << ','
              << count(profile, AffineProfileEvent::EulerFixedLipschitzRejected) << ','
              << count(profile, AffineProfileEvent::EulerFixedContractionRejected)
              << ",NA\n" << std::flush;
    std::cerr << "  recorded: " << baseline.status << ", median_us=" << timings[samples/2u] << '\n';
}
struct Selection {
    std::optional<std::string> method;
    std::optional<std::string> problem;
    std::optional<std::string> horizon;
    std::string path = "common";
    bool list = false;
};

void usage() {
    std::cerr << "Usage: benchmark_p3_integrators [--list] [--method NAME]"
                 " [--case NAME] [--horizon 0.125|0.5] [--path legacy|common|paired]\n";
}
} // namespace

int main(int argc, char** argv) {
    Selection selection;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--help") {
            usage();
            return 0;
        }
        if (option == "--list") {
            selection.list = true;
            continue;
        }
        if (option != "--method" && option != "--case" && option != "--horizon" && option != "--path") {
            usage();
            return 2;
        }
        if (i+1 == argc) {
            usage();
            return 2;
        }
        const std::string value(argv[++i]);
        if (option == "--method") selection.method = value;
        else if (option == "--case") selection.problem = value;
        else if (option == "--horizon") selection.horizon = value;
        else selection.path = value;
    }
    if (selection.path != "legacy" && selection.path != "common" && selection.path != "paired") {
        usage();
        return 2;
    }
    if (selection.horizon && *selection.horizon != "0.125" && *selection.horizon != "0.5") {
        usage();
        return 2;
    }

    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::cerr << std::setprecision(std::numeric_limits<double>::max_digits10);
    if (selection.list)
        std::cout << "method,path,case,horizon,cap,configured_local_tolerance\n";
    else
        std::cout << "method,path,case,horizon,cap,configured_local_tolerance,status,reached,steps,shortened_steps,"
                     "max_carried_reach_error,carried_endpoint_error,tube_widths,endpoint_widths,median_us,"
                     "euler_adaptive_lipschitz_reduced,euler_adaptive_contraction_rejected,euler_fixed_lipschitz_rejected,"
                     "euler_fixed_contraction_rejected,all_producer_retries\n";
    std::cout << std::flush;
    std::size_t selected = 0u;
    for (const auto& solver : solvers(selection.path)) {
        if (selection.method && *selection.method != solver.name) continue;
        for (const auto& problem : workloads()) {
            if (selection.problem && *selection.problem != problem.name) continue;
            for (const StepSizeType& horizon : {StepSizeType(0.125_x), StepSizeType(0.5_x)}) {
                const std::string horizon_name = horizon == StepSizeType(0.125_x) ? "0.125" : "0.5";
                if (selection.horizon && *selection.horizon != horizon_name) continue;
                ++selected;
                const StepSizeType cap(0.03125_x);
                if (selection.list)
                    std::cout << solver.name << ',' << solver.path << ',' << problem.name << ',' << horizon_name
                              << ',' << cap.get_d() << ',' << tolerance << '\n';
                else
                    measure(solver, problem, horizon, cap);
            }
        }
    }
    if (selected == 0u) {
        std::cerr << "No matching P3 benchmark configurations\n";
        return 2;
    }
    return 0;
}
