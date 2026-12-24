/***************************************************************************
 *            benchmark_euler_bounding.cpp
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

/** @file benchmarks/benchmark_euler_bounding.cpp
 *  @brief Matched historical/current Euler proof workloads (user-local D24).
 */

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../src/affine_step_profile.hpp"
#include "ariadne-integration.hpp"

using namespace Ariadne;
using namespace Ariadne::IntegrationDetail;

namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned samples = 9u;
constexpr unsigned repetitions = 32u;

struct Case {
    std::string name;
    ValidatedVectorMultivariateFunction field;
    ExactBoxType states;
    ExactBoxType parameters;
    // All historical comparisons use the explicit-time convention,
    // including autonomous equations with an unused clock coordinate.
    bool constant_velocity = false;
};

std::vector<Case> cases() {
    std::vector<Case> result;
    using F = EffectiveScalarMultivariateFunction;
    using V = EffectiveVectorMultivariateFunction;
    const auto x = F::coordinates(2u);
    const auto y = F::coordinates(3u);
    const auto z = F::coordinates(4u);
    for (const ExactDouble radius : {0.015625_x, 0.125_x, 0.5_x}) {
        // All endpoints are exactly representable dyadics in DP.
        const auto lower = Dyadic(1u) - Dyadic(radius);
        const auto upper = Dyadic(1u) + Dyadic(radius);
        const ExactIntervalType component(lower, upper);
        const ExactBoxType d1{component};
        const ExactBoxType d2{component, component};
        const ExactBoxType d3{component, component, component};
        const std::string suffix = radius == 0.015625_x ? "_small" :
            radius == 0.125_x ? "_medium" : "_large";
        result.push_back({"constant"+suffix, V{F::constant(2u, 1)}, d1, ExactBoxType(0u), true});
        result.push_back({"scalar_linear"+suffix, V{x[0]}, d1, ExactBoxType(0u)});
        result.push_back({"coupled_linear"+suffix, V{y[0]-2*y[1], 2*y[0]-y[1]}, d2, ExactBoxType(0u)});
        result.push_back({"coupled_polynomial"+suffix, V{y[0]+y[0]*y[1], sqr(y[0])-y[1]}, d2, ExactBoxType(0u)});
        result.push_back({"van_der_pol"+suffix, V{y[1], (1-sqr(y[0]))*y[1]-y[0]}, d2, ExactBoxType(0u)});
        result.push_back({"lotka_volterra"+suffix, V{y[0]*(1-y[1]), y[1]*(y[0]-1)}, d2, ExactBoxType(0u)});
        result.push_back({"lorenz"+suffix, V{10*(z[1]-z[0]), z[0]*(28-z[2])-z[1], z[0]*z[1]-8*z[2]/3}, d3, ExactBoxType(0u)});
        result.push_back({"timed_parameter"+suffix, V{y[2]*y[0]+y[1]}, d1, ExactBoxType{{0.5_x, 0.75_x}}});
    }
    return result;
}

template<class Raw>
Vector<Bounds<Raw>> embed(const ExactBoxType& box, typename Raw::PrecisionType pr) {
    Vector<Bounds<Raw>> result(box.dimension(), pr);
    for (SizeType i = 0u; i != box.dimension(); ++i)
        result.set(i, Bounds<Raw>(Dyadic(box[i].lower_bound()), Dyadic(box[i].upper_bound()), pr));
    return result;
}

// Reporting only: widths and volumes are approximations, never proof budgets.
template<class Raw>
void report_widths(const Vector<Bounds<Raw>>& box) {
    double volume = 1.0;
    for (SizeType i = 0u; i != box.size(); ++i) {
        const double width = (Dyadic(box[i].upper_raw()) - Dyadic(box[i].lower_raw())).get_d();
        if (i != 0u) std::cout << ';';
        std::cout << width;
        volume *= width;
    }
    std::cout << ',' << volume;
}

template<class Raw>
struct Result {
    StepSizeType duration;
    Vector<Bounds<Raw>> enclosure;
};

template<class Raw>
void verify(const Case& problem, const Result<Raw>& result, const StepSizeType& cap,
            bool fixed, typename Raw::PrecisionType pr) {
    if (!(result.duration > StepSizeType(0u)) || result.duration > cap ||
        (fixed && result.duration != cap) || result.enclosure.size() != problem.states.dimension())
        throw std::logic_error("Euler benchmark returned inconsistent duration or dimension");
    const auto initial = embed<Raw>(problem.states, pr);
    for (SizeType i = 0u; i != initial.size(); ++i) {
        const auto& value = result.enclosure[i];
        if (!is_finite(value.lower_raw()) || !is_finite(value.upper_raw()) ||
            value.lower_raw().precision() != pr || value.upper_raw().precision() != pr ||
            !definitely(refines(initial[i], value)))
            throw std::logic_error("Euler benchmark invalid enclosure or precision");
    }
    if (problem.constant_velocity) {
        const Bounds<Raw> elapsed(Dyadic(0u), Dyadic(result.duration), pr);
        if (!definitely(refines(initial[0u]+elapsed, result.enclosure[0u])))
            throw std::logic_error("Euler benchmark failed analytic constant-flow inclusion");
    }
    if (problem.name.rfind("scalar_linear", 0u) == 0u) {
        const Bounds<Raw> elapsed(Dyadic(0u), Dyadic(result.duration), pr);
        if (!definitely(refines(initial[0u]*exp(elapsed), result.enclosure[0u])))
            throw std::logic_error("Euler benchmark failed analytic linear-flow inclusion");
    }
}

std::size_t event(const AffineStepProfile& profile, AffineProfileEvent key) {
    return profile.events[static_cast<std::size_t>(key)];
}

// Historical builds may lack the kernel counters; distinguish missing data from zero.
template<class Event>
void report_euler_kernel_counts(const AffineStepProfile& profile) {
    if constexpr (requires { Event::EulerFieldEvaluations; Event::EulerExpansionAttempts;
                             Event::EulerRefinementAttempts; }) {
        std::cout << ',' << event(profile, Event::EulerFieldEvaluations)
                  << ',' << event(profile, Event::EulerExpansionAttempts)
                  << ',' << event(profile, Event::EulerRefinementAttempts);
    } else {
        std::cout << ",NA,NA,NA";
    }
}

template<class Raw, class Run>
void measure(const Case& problem, const StepSizeType& cap, bool fixed,
             std::size_t bits, typename Raw::PrecisionType pr, const Run& run) {
    // Collect diagnostics on a separate untimed invocation. The timing
    // loop and workloads are identical in historical and current builds.
    AffineStepProfile profile;
    std::optional<Result<Raw>> reference;
    {
        ScopedAffineStepProfile scope(&profile);
        reference = run();
    }
    if (reference) verify(problem, *reference, cap, fixed, pr);
    std::vector<double> timings;
    for (unsigned sample = 0u; sample != samples; ++sample) {
        const auto start = Clock::now();
        for (unsigned repetition = 0u; repetition != repetitions; ++repetition) {
            const auto outcome = run();
            if (outcome.has_value() != reference.has_value() ||
                (outcome && outcome->duration != reference->duration))
                throw std::logic_error("Euler benchmark changed accepted workload between repetitions");
        }
        timings.push_back(std::chrono::duration<double, std::micro>(Clock::now()-start).count()/repetitions);
    }
    std::sort(timings.begin(), timings.end());
    std::cout << (fixed ? "fixed" : "adaptive") << ',' << bits << ','
              << (std::is_same_v<Raw, FloatDP> ? "DP" : "MP") << ','
              << problem.name << ',' << cap.get_d() << ',' << (reference ? "accepted" : "rejected") << ',';
    if (reference) {
        std::cout << reference->duration.get_d() << ',';
        report_widths(reference->enclosure);
    } else {
        std::cout << ",,";
    }
    std::cout << ',' << timings[samples/2u] << ','
              << event(profile, AffineProfileEvent::EulerAdaptiveLipschitzReduced) << ','
              << event(profile, AffineProfileEvent::EulerAdaptiveContractionRejected) << ','
              << event(profile, AffineProfileEvent::EulerFixedLipschitzRejected) << ','
              << event(profile, AffineProfileEvent::EulerFixedContractionRejected);
    report_euler_kernel_counts<AffineProfileEvent>(profile);
    std::cout << '\n';
}

void measure_dp(const Case& problem, const StepSizeType& cap, bool fixed, const EulerBounder& bounder) {
    const StepSizeType start(0.25_x);
    const auto run = [&]() -> std::optional<Result<FloatDP>> {
        try {
            if (fixed) {
                auto proof = bounder.try_compute_fixed(problem.field, problem.states, start,
                    problem.parameters, true, cap);
                if (!proof) return std::nullopt;
                return Result<FloatDP>{cap, cast_singleton(*proof)};
            }
            auto proof = bounder.compute(problem.field, problem.states, start, problem.parameters, suggest(cap));
            return Result<FloatDP>{proof.first, cast_singleton(proof.second)};
        } catch (const BoundingNotFoundException&) {
            return std::nullopt;
        }
    };
    measure<FloatDP>(problem, cap, fixed, 53u, dp, run);
}

// The old checkout has no native MP bounder. The same source compiles
// there and emits only the DP rows; do not emulate MP via a DP conversion.
template<class Bounder>
void measure_mp(const Case& problem, const StepSizeType& cap, const Bounder& bounder) {
    if constexpr (requires(const Bounder& b, const Vector<FloatMPBounds>& values, MultiplePrecision pr) {
        b.try_compute_fixed_mp(problem.field, values, cap, values, true, cap, pr);
    }) {
        for (const MultiplePrecision pr : {MultiplePrecision(53_bits), MultiplePrecision(128_bits), MultiplePrecision(256_bits)}) {
            const auto states = embed<FloatMP>(problem.states, pr);
            const auto parameters = embed<FloatMP>(problem.parameters, pr);
            const auto run = [&]() -> std::optional<Result<FloatMP>> {
                auto proof = bounder.try_compute_fixed_mp(problem.field, states, StepSizeType(0.25_x),
                    parameters, true, cap, pr);
                if (!proof) return std::nullopt;
                return Result<FloatMP>{cap, std::move(*proof)};
            };
            measure<FloatMP>(problem, cap, true, pr.bits(), pr, run);
            if constexpr (requires { bounder.compute_mp(problem.field, states, cap,
                                                       parameters, true, suggest(cap), pr); }) {
                const auto adaptive_run = [&]() -> std::optional<Result<FloatMP>> {
                    try {
                        auto proof = bounder.compute_mp(problem.field, states, StepSizeType(0.25_x),
                            parameters, true, suggest(cap), pr);
                        return Result<FloatMP>{proof.first, std::move(proof.second)};
                    } catch (const BoundingNotFoundException&) {
                        return std::nullopt;
                    }
                };
                measure<FloatMP>(problem, cap, false, pr.bits(), pr, adaptive_run);
            }
        }
    }
}

} // namespace

int main() {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::cout << "mode,bits,arithmetic,case,requested_h,status,accepted_h,widths,volume,median_us,"
                 "adaptive_lipschitz_reduced,adaptive_contraction_rejected,fixed_lipschitz_rejected,"
                 "fixed_contraction_rejected,field_evaluations,expansions,refinements\n";
    const EulerBounder bounder;
    for (const auto& problem : cases())
        for (const StepSizeType& cap : {StepSizeType(0.015625_x), StepSizeType(0.0625_x),
                 StepSizeType(0.25_x), StepSizeType(0.5_x)}) {
            measure_dp(problem, cap, true, bounder);
            measure_dp(problem, cap, false, bounder);
            measure_mp(problem, cap, bounder);
        }
}
