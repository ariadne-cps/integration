/***************************************************************************
 *            benchmarks/benchmark_LALO20.cpp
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

/** @file benchmarks/benchmark_LALO20.cpp
 *  @brief Carried validated affine integration of the ARCH Laub-Loomis model.
 */

#include <array>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include "carried_affine_comparison.hpp"
#include "implementation_path.hpp"
#include "integration/integrator.hpp"

#include "ariadne-benchmarking.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
using P = ValidatedVectorMultivariateTaylorFunctionModelDP;
using X = FloatDPBounds;

constexpr double tolerance_value = 1e-7;

//! \brief DP dyadic cap rounded downward from the ARCH limit 1/5.
StepSizeType arch_step_cap() {
    return StepSizeType((X(1u, dp) / X(5u, dp)).lower_raw());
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

//! \brief Parse a finite nonnegative scalar budget (positive for native control).
FloatDP parse_accuracy_limit(const String& value, bool positive) {
    const std::string input(value);
    std::size_t consumed = 0u;
    const double selected = std::stod(input, &consumed);
    if (consumed != input.size() || !std::isfinite(selected) || selected < 0.0 ||
        (positive && selected == 0.0)) {
        throw std::invalid_argument("Invalid coordinated accuracy limit");
    }
    return FloatDP(ExactDouble(selected), dp);
}

struct Options {
    std::string integrator = "affine-reference-comparison";
    std::string equation_chart = "autonomous";
    StepSizeType horizon{20u};
    StepSizeType maximum_step = arch_step_cap();
    unsigned instance = 1u;
    unsigned maximum_steps = 1000000u;
    unsigned samples = 1u;
    unsigned time_budget_seconds = 0u;
    unsigned generator_budget = 32u;
    std::string policy = "interval";
    std::string path = "legacy";
    std::string carried_sweeper = "graded6";
    bool unified_implementation = false;
    std::optional<double> sweep_budget;
    std::string local_sweeper;
    std::optional<double> local_sweep_budget;
    std::optional<FloatDP> coordinated_local_limit;
    std::optional<FloatDP> coordinated_reach_total;
    std::optional<FloatDP> coordinated_endpoint_total;
    unsigned coordinated_local_retries = 2u;
    std::optional<unsigned> coordinated_sweep_divisor = 1024u;
    unsigned coordinated_step_retries = 2u;
    bool coordinated_prediction = true;
    bool coordinated_local_recovery = false;
    std::string affine_geometry = "none";
    GradedTaylorSeriesAffineEvaluation affine_evaluation = GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION;
    bool affine_prediction = false;
    bool affine_scalar_prediction = false;
    std::optional<FloatDP> spatial_limit;
    std::optional<SizeType> parameter_cap;
    unsigned progress = 0u;
    bool profile_enabled = false;
    std::string step_strategy = "history";
    unsigned growth_interval = 4u;
};

//! \brief Exact decimal coefficients represented as rational arithmetic.
//! \details ARCH suite/nln/LALO20.hpp at 3efe6bbf976cfa7e9e6c466cb511223781a64ec9.
//! Nonautonomous screening variants multiply the same vector field by
//! 1+t/64, p, or p*(1+t/64). They are not original ARCH instances.
ValidatedVectorMultivariateFunction laub_loomis(const std::string& chart) {
    const bool timed = chart == "timed" || chart == "timed-parametric";
    const bool parametric = chart == "parametric" || chart == "timed-parametric";
    const SizeType arity = 7u + (timed ? 1u : 0u) + (parametric ? 1u : 0u);
    const auto x1 = EffectiveScalarMultivariateFunction::coordinate(arity, 0u);
    const auto x2 = EffectiveScalarMultivariateFunction::coordinate(arity, 1u);
    const auto x3 = EffectiveScalarMultivariateFunction::coordinate(arity, 2u);
    const auto x4 = EffectiveScalarMultivariateFunction::coordinate(arity, 3u);
    const auto x5 = EffectiveScalarMultivariateFunction::coordinate(arity, 4u);
    const auto x6 = EffectiveScalarMultivariateFunction::coordinate(arity, 5u);
    const auto x7 = EffectiveScalarMultivariateFunction::coordinate(arity, 6u);
    auto factor = EffectiveScalarMultivariateFunction::constant(arity, 1);
    if (timed) {
        factor = factor + EffectiveScalarMultivariateFunction::coordinate(arity, 7u) / 64;
    }
    if (parametric) {
        factor = factor * EffectiveScalarMultivariateFunction::coordinate(arity, timed ? 8u : 7u);
    }
    const auto rate = [&](const EffectiveScalarMultivariateFunction& expression) -> EffectiveScalarMultivariateFunction {
        return timed || parametric ? factor * expression : expression;
    };
    const EffectiveVectorMultivariateFunction field = {
        rate((14 * x3 - 9 * x1) / 10),
        rate((25 * x5 - 15 * x2) / 10),
        rate((6 * x7 - 8 * x2 * x3) / 10),
        rate(2 - 13 * x3 * x4 / 10),
        rate(7 * x1 / 10 - x4 * x5),
        rate((3 * x1 - 31 * x6) / 10),
        rate((18 * x6 - 15 * x2 * x7) / 10)};
    return field;
}

//! \brief Construct the same explicit graded policy using either implementation.
Sweeper<FloatDP> graded_policy(bool unified, DegreeType maximum_degree, GradedSweepMode mode,
                               const FloatDP& parameter) {
    if (unified) {
        return GradedPolicySweeper<FloatDP>(dp, maximum_degree, mode, parameter);
    }
    switch (mode) {
        case GradedSweepMode::DegreeOnly:
            return GradedSweeper<FloatDP>(dp, maximum_degree);
        case GradedSweepMode::Threshold:
            return GradedThresholdSweeper<FloatDP>(dp, maximum_degree, parameter);
        case GradedSweepMode::ErrorBudget:
            return ErrorBudgetSweeper<FloatDP>(dp, maximum_degree, parameter);
        default:
            throw std::invalid_argument("Unknown graded sweep mode");
    }
}

//! \brief Full independent ARCH box, not a diagonal or singleton subset.
//! \details Centres and half-widths are exact hundredths, enclosed by DP bounds.
P initial_state(unsigned instance, const std::string& carried_sweeper,
                const std::optional<double>& sweep_budget, bool unified_implementation) {
    const unsigned half_width = instance == 1u ? 1u : (instance == 2u ? 5u : 10u);
    const auto interval = [&](unsigned centre) {
        const X lower = X(centre - half_width, dp) / X(100u, dp);
        const X upper = X(centre + half_width, dp) / X(100u, dp);
        return IntervalDomainType(lower.lower_raw(), upper.upper_raw());
    };
    const ExactBoxType domain{interval(120u), interval(105u), interval(150u), interval(240u),
                              interval(100u), interval(10u), interval(45u)};
    if (carried_sweeper == "unified-error-budget" || carried_sweeper == "error-budget") {
        return P::identity(domain, graded_policy(unified_implementation, 6u, GradedSweepMode::ErrorBudget,
                                                 FloatDP(ExactDouble(sweep_budget.value()), dp)));
    }
    if (carried_sweeper == "graded6") {
        return P::identity(domain, graded_policy(unified_implementation, 6u, GradedSweepMode::DegreeOnly,
                                                 FloatDP(0u, dp)));
    }
    if (carried_sweeper == "threshold-picard" || carried_sweeper == "unified-threshold") {
        const TaylorPicardIntegrator reference{StepMaximumError(tolerance_value)};
        return P::identity(domain, reference.sweeper());
    }
    // Same total-degree cap as the baseline, with validated coefficient sweeping.
    const double threshold = carried_sweeper == "unified-graded-threshold-series"                                                 ? tolerance_value / 1024.0
                           : (carried_sweeper == "graded-threshold-1e-10" || carried_sweeper == "unified-graded-threshold-1e-10") ? 1e-10
                           : (carried_sweeper == "graded-threshold-1e-9" || carried_sweeper == "unified-graded-threshold-1e-9")   ? 1e-9
                                                                                                                                  : tolerance_value / 8.0;
    return P::identity(domain, graded_policy(unified_implementation, 6u, GradedSweepMode::Threshold,
                                             FloatDP(ExactDouble(threshold), dp)));
}

const char* instance_name(unsigned instance) {
    return instance == 1u ? "W001" : (instance == 2u ? "W005" : "W01");
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Bench::CommandLine command_line;
        Options options;
        command_line.add(CommandLineContribution("lalo20", {make_valued_argument_parser("", "integrator", "ordinary-comparison, taylor-picard, graded-taylor-picard, graded-taylor-series, graded-taylor-series-qr, exponential-series, continuation-comparison, continuation-reference-comparison, affine-reference-comparison (default), affine-comparison, affine-gronwall, affine-gronwall-patch, affine-series, affine-series-physical, affine-series-original, affine-series-original-physical, affine-series-physical-endpoint, affine-gronwall-series, affine-gronwall-series-physical, affine-gronwall-series-degree15",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "ordinary-comparison" && selected != "taylor-picard" &&
                                                                                                selected != "graded-taylor-picard" && selected != "graded-taylor-series" &&
                                                                                                selected != "graded-taylor-series-qr" &&
                                                                                                selected != "exponential-series" &&
                                                                                                selected != "continuation-comparison" && selected != "continuation-reference-comparison" &&
                                                                                                selected != "affine-reference-comparison" && selected != "affine-comparison" &&
                                                                                                selected != "affine-gronwall" &&
                                                                                                selected != "affine-gronwall-patch" && selected != "affine-series" &&
                                                                                                selected != "affine-series-physical" && selected != "affine-series-original" &&
                                                                                                selected != "affine-series-original-physical" && selected != "affine-series-physical-endpoint" &&
                                                                                                selected != "affine-gronwall-series" && selected != "affine-gronwall-series-physical" &&
                                                                                                selected != "affine-gronwall-series-degree15") {
                                                                                                throw std::invalid_argument("Unknown LALO20 integrator");
                                                                                            }
                                                                                            return [&options, selected] { options.integrator = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "equation-chart", "autonomous (default), timed, parametric, timed-parametric; non-ARCH rate-scaled screening variants",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "autonomous" && selected != "timed" &&
                                                                                                selected != "parametric" && selected != "timed-parametric") {
                                                                                                throw std::invalid_argument("Unknown equation chart");
                                                                                            }
                                                                                            return [&options, selected] { options.equation_chart = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "path", "legacy (default), common or paired",
    [&options](const String& value) -> VoidFunction {
        const std::string selected(value);
        if (selected != "legacy" && selected != "common" && selected != "paired")
            throw std::invalid_argument("Unknown LALO20 implementation path");
        return [&options, selected] { options.path = selected; };
    }),
make_valued_argument_parser("", "policy", "interval (default), symbolic (ordinary or graded-taylor-series-qr selectors), or all (continuation matrix)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "interval" && selected != "symbolic" && selected != "all") {
                                                                                                throw std::invalid_argument("Unknown LALO20 remainder policy");
                                                                                            }
                                                                                            return [&options, selected] { options.policy = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "carried-sweeper", "graded6 (default), threshold-picard, graded-threshold-1e-10, graded-threshold-1e-9, graded-threshold-picard, unified-threshold, unified-graded-threshold, unified-graded-threshold-series (tolerance/1024), unified-graded-threshold-1e-10, unified-graded-threshold-1e-9, unified-error-budget, error-budget (carried only)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "graded6" && selected != "threshold-picard" &&
                                                                                                selected != "graded-threshold-1e-10" && selected != "graded-threshold-1e-9" &&
                                                                                                selected != "graded-threshold-picard" && selected != "unified-threshold" &&
                                                                                                selected != "unified-graded-threshold" && selected != "unified-graded-threshold-series" &&
                                                                                                selected != "unified-graded-threshold-1e-10" && selected != "unified-graded-threshold-1e-9" &&
                                                                                                selected != "unified-error-budget" && selected != "error-budget") {
                                                                                                throw std::invalid_argument("Unknown LALO20 carried sweeper");
                                                                                            }
                                                                                            return [&options, selected] { options.carried_sweeper = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "sweeper-implementation", "Explicit graded sweeper implementation: legacy (default) or unified; does not couple local and carried policies",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "legacy" && selected != "unified") {
                                                                                                throw std::invalid_argument("Unknown graded sweeper implementation");
                                                                                            }
                                                                                            return [&options, selected] { options.unified_implementation = selected == "unified"; };
                                                                                        }),
                                                            make_valued_argument_parser("", "sweep-budget", "Finite nonnegative absolute per-sweep charge budget (error-budget or unified-error-budget only)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string input(value);
                                                                                            std::size_t consumed = 0u;
                                                                                            const double selected = std::stod(input, &consumed);
                                                                                            if (consumed != input.size() || !std::isfinite(selected) || selected < 0.0) {
                                                                                                throw std::invalid_argument("Sweep budget must be finite and nonnegative");
                                                                                            }
                                                                                            return [&options, selected] { options.sweep_budget = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "local-sweeper", "Experimental independent degree-six local sweeper: graded-threshold-picard, graded-threshold-1e-9, error-budget",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "graded-threshold-picard" &&
                                                                                                selected != "graded-threshold-1e-9" && selected != "error-budget") {
                                                                                                throw std::invalid_argument("Unknown LALO20 local sweeper");
                                                                                            }
                                                                                            return [&options, selected] { options.local_sweeper = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "local-sweep-budget", "Finite nonnegative absolute per-sweep charge budget (local error-budget only)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string input(value);
                                                                                            std::size_t consumed = 0u;
                                                                                            const double selected = std::stod(input, &consumed);
                                                                                            if (consumed != input.size() || !std::isfinite(selected) || selected < 0.0) {
                                                                                                throw std::invalid_argument("Local sweep budget must be finite and nonnegative");
                                                                                            }
                                                                                            return [&options, selected] { options.local_sweep_budget = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-local-limit", "Uniform positive native reach/endpoint error limit",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = parse_accuracy_limit(value, true);
                                                                                            return [&options, selected] { options.coordinated_local_limit = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-reach-total", "Total fresh scalar budget per reach output and slab",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = parse_accuracy_limit(value, false);
                                                                                            return [&options, selected] { options.coordinated_reach_total = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-endpoint-total", "Total fresh scalar budget per endpoint output",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = parse_accuracy_limit(value, false);
                                                                                            return [&options, selected] { options.coordinated_endpoint_total = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-sweep-divisor", "Initial native sweep cap: tolerance divided by a positive integer (default 1024), or native",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            std::optional<unsigned> divisor;
                                                                                            if (std::string(value) != "native") {
                                                                                                divisor = Bench::parse_unsigned<unsigned>(value);
                                                                                                if (*divisor == 0u) {
                                                                                                    throw std::invalid_argument("Coordinated sweep divisor must be positive");
                                                                                                }
                                                                                            }
                                                                                            return [&options, divisor] { options.coordinated_sweep_divisor = divisor; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-local-retries", "Maximum same-cap retunings per requested step (0..16, default 2)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 16u) {
                                                                                                throw std::invalid_argument("Invalid coordinated local retry limit");
                                                                                            }
                                                                                            return [&options, selected] { options.coordinated_local_retries = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-step-retries", "Maximum shorter-cap retries per requested step (0..16, default 2)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 16u) {
                                                                                                throw std::invalid_argument("Invalid coordinated step retry limit");
                                                                                            }
                                                                                            return [&options, selected] { options.coordinated_step_retries = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-local-recovery", "Recover native proposal gradually after certified headroom: on or off (default)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "on" && selected != "off") {
                                                                                                throw std::invalid_argument("Invalid coordinated local recovery mode");
                                                                                            }
                                                                                            return [&options, selected] { options.coordinated_local_recovery = selected == "on"; };
                                                                                        }),
                                                            make_valued_argument_parser("", "coordinated-prediction", "Accepted local/carried proposal reuse on (default) or off",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "on" && selected != "off") {
                                                                                                throw std::invalid_argument("Invalid coordinated prediction mode");
                                                                                            }
                                                                                            return [&options, selected] { options.coordinated_prediction = selected == "on"; };
                                                                                        }),
                                                            make_valued_argument_parser("", "affine-geometry", "Native coordinated geometry: none, translate, qr",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "none" && selected != "translate" && selected != "qr") {
                                                                                                throw std::invalid_argument("Invalid affine geometry");
                                                                                            }
                                                                                            return [&options, selected] { options.affine_geometry = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "affine-evaluation", "SERIES affine recurrence: transformed-function (default) or original-procedure",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "transformed-function" && selected != "original-procedure") {
                                                                                                throw std::invalid_argument("Invalid affine SERIES evaluation");
                                                                                            }
                                                                                            return [&options, selected] {
                                                                                                options.affine_evaluation = selected == "original-procedure"
                                                                                                                              ? GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE
                                                                                                                              : GradedTaylorSeriesAffineEvaluation::TRANSFORMED_FUNCTION;
                                                                                            };
                                                                                        }),
                                                            make_valued_argument_parser("", "affine-prediction", "Reuse exactly compatible native affine predictions: on or off",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "on" && selected != "off") {
                                                                                                throw std::invalid_argument("Invalid affine prediction mode");
                                                                                            }
                                                                                            return [&options, selected] { options.affine_prediction = selected == "on"; };
                                                                                        }),
                                                            make_valued_argument_parser("", "affine-scalar-prediction", "Reuse a scalar native tolerance across affine orientations: on or off",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const std::string selected(value);
                                                                                            if (selected != "on" && selected != "off") {
                                                                                                throw std::invalid_argument("Invalid affine scalar prediction mode");
                                                                                            }
                                                                                            return [&options, selected] { options.affine_scalar_prediction = selected == "on"; };
                                                                                        }),
                                                            make_valued_argument_parser("", "maximum-spacial-error", "Enable adaptive reconditioning with this physical spatial trigger",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = parse_accuracy_limit(value, false);
                                                                                            return [&options, selected] { options.spatial_limit = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "reconditioning-parameter-cap", "Optional cap on all retained and exposed parameters",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected == 0u) {
                                                                                                throw std::invalid_argument("Positive reconditioning parameter cap required");
                                                                                            }
                                                                                            return [&options, selected] { options.parameter_cap = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "generator-budget", "Symbolic generator cap (default 32)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            return [&options, selected] { options.generator_budget = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "instance", "0 or all: all widths; 1: W=0.01 (default); 2: W=0.05; 3: W=0.1",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = std::string(value) == "all" ? 0u : Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 3u) {
                                                                                                throw std::invalid_argument("LALO20 instance must be 0..3 or all");
                                                                                            }
                                                                                            return [&options, selected] { options.instance = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "horizon", "Positive integer or dyadic fraction (default ARCH horizon 20)",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const auto selected = parse_duration(value);
                                                                                            return [&options, selected] { options.horizon = selected; };
                                                                                        }),
                                                            make_valued_argument_parser("", "max-step", "Positive integer or dyadic fraction (default ARCH cap ~0.2)",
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
                                                            make_valued_argument_parser("", "profile", "Internal step profiling 0=off, 1=on",
                                                                                        [&options](const String& value) -> VoidFunction {
                                                                                            const unsigned selected = Bench::parse_unsigned<unsigned>(value);
                                                                                            if (selected > 1u) {
                                                                                                throw std::invalid_argument("Profile must be 0 or 1");
                                                                                            }
                                                                                            return [&options, selected] { options.profile_enabled = selected == 1u; };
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
        const bool matrix = options.integrator == "continuation-comparison" || options.integrator == "continuation-reference-comparison";
        const bool ordinary = options.integrator == "ordinary-comparison" ||
                              options.integrator == "taylor-picard" ||
                              options.integrator == "graded-taylor-picard" ||
                              options.integrator == "graded-taylor-series" ||
                              options.integrator == "exponential-series";
        const bool controlled = ordinary || options.integrator == "graded-taylor-series-qr";
        if (options.path != "legacy" &&
            (!ordinary || options.affine_geometry != "none" || options.affine_prediction ||
             options.affine_scalar_prediction || options.spatial_limit.has_value() ||
             options.parameter_cap.has_value() || options.equation_chart != "autonomous")) {
            throw std::invalid_argument("Common/paired comparison requires an ordinary autonomous non-affine configuration; coordinated accuracy settings are retained");
        }
        std::optional<AffineBenchmark::TimedChart> timed_chart;
        if (options.equation_chart != "autonomous") {
            if (options.policy != "symbolic" ||
                (options.integrator != "taylor-picard" && options.integrator != "graded-taylor-series")) {
                throw std::invalid_argument("Rate-scaled chart screening requires explicit ordinary symbolic Picard or Series");
            }
            const bool parametric = options.equation_chart == "parametric" ||
                                    options.equation_chart == "timed-parametric";
            timed_chart.emplace(AffineBenchmark::TimedChart{
                StepSizeType(0.5_x),
                parametric ? ExactBoxType{{0.9375_x, 1.0625_x}} : ExactBoxType(0u)});
        }
        if ((matrix && options.policy != "all") ||
            (controlled && options.policy != "interval" && options.policy != "symbolic") ||
            (!matrix && !controlled && options.policy != "interval")) {
            throw std::invalid_argument("Continuation matrix requires --policy all; ordinary and graded-taylor-series-qr selectors accept interval or symbolic; other comparisons require interval");
        }
        if (!controlled && options.carried_sweeper != "graded6") {
            throw std::invalid_argument("Alternative carried sweepers require an ordinary or graded-taylor-series-qr selector");
        }
        const bool budget_sweeper = options.carried_sweeper == "unified-error-budget" ||
                                    options.carried_sweeper == "error-budget";
        if (budget_sweeper != options.sweep_budget.has_value()) {
            throw std::invalid_argument("Only error-budget and unified-error-budget require and accept --sweep-budget");
        }
        const bool independent_local = !options.local_sweeper.empty();
        if ((options.local_sweeper == "error-budget") != options.local_sweep_budget.has_value()) {
            throw std::invalid_argument("Only local error-budget requires and accepts --local-sweep-budget");
        }
        if ((budget_sweeper || independent_local) && (options.policy != "symbolic" ||
                                                      (options.integrator != "taylor-picard" && options.integrator != "graded-taylor-series"))) {
            throw std::invalid_argument("Independent/error-budget sweeper experiments require explicit ordinary TaylorPicard or GradedTaylorSeries with symbolic policy");
        }
        const bool unified_sweeper = options.carried_sweeper == "unified-error-budget" || options.carried_sweeper == "unified-threshold" ||
                                     options.carried_sweeper == "unified-graded-threshold" ||
                                     options.carried_sweeper == "unified-graded-threshold-series" ||
                                     options.carried_sweeper == "unified-graded-threshold-1e-10" ||
                                     options.carried_sweeper == "unified-graded-threshold-1e-9";
        if (unified_sweeper && independent_local) {
            throw std::invalid_argument("Unified sweepers cannot be combined with an explicit local sweeper");
        }
        std::optional<Sweeper<FloatDP>> local_properties;
        if (options.local_sweeper == "error-budget") {
            local_properties = graded_policy(options.unified_implementation, 6u, GradedSweepMode::ErrorBudget,
                                             FloatDP(ExactDouble(options.local_sweep_budget.value()), dp));
        } else if (independent_local) {
            const double threshold = options.local_sweeper == "graded-threshold-1e-9" ? 1e-9 : tolerance_value / 8.0;
            local_properties = graded_policy(options.unified_implementation, 6u, GradedSweepMode::Threshold,
                                             FloatDP(ExactDouble(threshold), dp));
        }
        if (unified_sweeper && options.integrator != "taylor-picard" &&
            options.integrator != "graded-taylor-series" && options.integrator != "graded-taylor-series-qr") {
            throw std::invalid_argument("Unified sweepers require an explicit TaylorPicard or GradedTaylorSeries selector");
        }
        if (options.coordinated_local_recovery && (!options.coordinated_local_limit || !options.coordinated_prediction)) {
            throw std::invalid_argument("Coordinated local recovery requires local control and prediction");
        }
        std::optional<IntegrationDetail::CoordinatedAccuracyConfiguration> accuracy;
        if (options.coordinated_local_limit || options.coordinated_reach_total || options.coordinated_endpoint_total) {
            if (options.policy != "symbolic" ||
                (options.integrator != "taylor-picard" && options.integrator != "graded-taylor-series")) {
                throw std::invalid_argument("Coordinated accuracy requires ordinary symbolic Picard/Series");
            }
            const auto make_targets = [](const std::optional<FloatDP>& target) -> std::optional<std::vector<FloatDP>> {
                if (target) {
                    return std::vector<FloatDP>(7u, *target);
                }
                return std::nullopt;
            };
            const IntegrationDetail::CoordinatedAccuracyTargets targets{
                make_targets(options.coordinated_reach_total), make_targets(options.coordinated_endpoint_total)};
            const bool composition_control = targets.reach.has_value() || targets.endpoint.has_value();
            if (composition_control && options.carried_sweeper != "graded-threshold-1e-9" &&
                options.carried_sweeper != "graded-threshold-1e-10" &&
                options.carried_sweeper != "graded-threshold-picard" &&
                options.carried_sweeper != "unified-graded-threshold" &&
                options.carried_sweeper != "unified-graded-threshold-series" &&
                options.carried_sweeper != "unified-graded-threshold-1e-9" &&
                options.carried_sweeper != "unified-graded-threshold-1e-10") {
                throw std::invalid_argument("Coordinated composition requires a carried graded-threshold policy");
            }
            accuracy.emplace(IntegrationDetail::CoordinatedAccuracyConfiguration{
                targets, options.coordinated_step_retries, composition_control && options.coordinated_prediction,
                std::nullopt, std::nullopt});
            if (options.step_strategy == "history") {
                accuracy->duration = IntegrationDetail::CoordinatedDurationConfiguration{
                    options.maximum_step, options.growth_interval};
            }
            if (options.coordinated_local_limit) {
                accuracy->local = IntegrationDetail::CoordinatedLocalAccuracyConfiguration{
                    *options.coordinated_local_limit, options.coordinated_local_retries, options.coordinated_prediction,
                    options.coordinated_sweep_divisor, options.coordinated_local_recovery};
            }
        }
        if (options.path != "legacy" && accuracy &&
            (accuracy->targets.reach || accuracy->targets.endpoint) && !accuracy->local) {
            throw std::invalid_argument(
                "Common/paired LALO20 composition comparison requires --coordinated-local-limit");
        }
        const bool extended = options.affine_geometry != "none" || options.affine_prediction || options.affine_scalar_prediction ||
                              options.spatial_limit.has_value() || options.parameter_cap.has_value();
        if (extended && !accuracy) {
            throw std::invalid_argument("11b benchmark options require explicit coordinated symbolic control");
        }
        if (options.affine_evaluation == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE &&
            (options.affine_geometry == "none" || options.integrator != "graded-taylor-series" || !accuracy)) {
            throw std::invalid_argument("Original Procedure screening requires coordinated affine graded-taylor-series");
        }
        if (options.affine_prediction && (options.affine_geometry == "none" || !options.coordinated_prediction)) {
            throw std::invalid_argument("Affine prediction requires affine geometry and coordinated prediction");
        }
        if (options.affine_scalar_prediction &&
            (options.affine_geometry == "none" || !options.coordinated_prediction || !options.coordinated_local_limit)) {
            throw std::invalid_argument("Affine scalar prediction requires affine geometry and coordinated local prediction");
        }
        if (options.parameter_cap && !options.spatial_limit) {
            throw std::invalid_argument("Parameter cap requires an enabled reconditioning policy");
        }
        std::optional<AffinePreconditioningStrategy> orientation;
        if (options.affine_geometry != "none") {
            orientation = options.affine_geometry == "qr" ? AffinePreconditioningStrategy::QR
                                                          : AffinePreconditioningStrategy::TRANSLATE;
        }
        if (accuracy) {
            accuracy->predict_compatible_affine = options.affine_prediction;
            accuracy->predict_affine_scalar = options.affine_scalar_prediction;
        }
        std::optional<AdaptiveReconditioningPolicy> reconditioning;
        if (options.spatial_limit) {
            reconditioning.emplace(AdaptiveReconditioningConfiguration{*options.spatial_limit, options.parameter_cap, true});
        }
        const Bench::Runner runner(command_line, 2u);
        Bench::Report timings("Common continuation comparison: combined step cost", command_line.summary_fields());
        timings.set_dimension_columns({{"Problem"}, {"Method"}, {"Status"}, {"Reached T"}});
        timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        timings.set_parameter_header("DP | TaylorPicard default orders; GradedPicard order 8; GradedSeries 5/5; Exponential 6/8 residual 3 | tolerance=" +
                                     AffineBenchmark::number(tolerance_value) + " | horizon=" + AffineBenchmark::number(options.horizon.get_d()) +
                                     " | max step=" + AffineBenchmark::number(options.maximum_step.get_d()) +
                                     " | carried sweeper=" + options.carried_sweeper +
                                     " | sweeper implementation=" + (options.unified_implementation ? "unified" : "legacy") +
                                     " | step strategy=" + options.step_strategy + " | growth interval=" + std::to_string(options.growth_interval) +
                                     " | path=" + options.path + " | early cutoff=on" +
                                     (extended ? " | affine geometry=" + options.affine_geometry +
                                                     " | affine evaluation=" + (options.affine_evaluation == GradedTaylorSeriesAffineEvaluation::ORIGINAL_PROCEDURE ? "original-procedure" : "transformed-function") +
                                                     " | affine prediction=" + (options.affine_prediction ? "on" : "off") +
                                                     " | affine scalar prediction=" + (options.affine_scalar_prediction ? "on" : "off") +
                                                     " | spatial limit=" + (options.spatial_limit ? AffineBenchmark::number(options.spatial_limit->get_d()) : "off") +
                                                     " | parameter cap=" + (options.parameter_cap ? std::to_string(*options.parameter_cap) : "none")
                                               : "") +
                                     (timed_chart ? " | non-ARCH chart=" + options.equation_chart + " | initial clock=1/2" : "") +
                                     (options.sweep_budget ? " | sweep budget=" + AffineBenchmark::number(*options.sweep_budget) : "") +
                                     (independent_local ? " | local sweeper=" + options.local_sweeper : "") +
                                     (options.local_sweep_budget ? " | local sweep budget=" + AffineBenchmark::number(*options.local_sweep_budget) : "") +
                                     (accuracy ? " | coordinated local limit=" + (options.coordinated_local_limit ? AffineBenchmark::number(options.coordinated_local_limit->get_d()) : "none") +
                                                     " | reach total=" + (options.coordinated_reach_total ? AffineBenchmark::number(options.coordinated_reach_total->get_d()) : "none") +
                                                     " | endpoint total=" + (options.coordinated_endpoint_total ? AffineBenchmark::number(options.coordinated_endpoint_total->get_d()) : "none") +
                                                     " | coordinated prediction=" + (options.coordinated_prediction ? "on" : "off") +
                                                     " | local recovery=" + (options.coordinated_local_recovery ? "on" : "off") +
                                                     " | initial sweep divisor=" + (options.coordinated_sweep_divisor ? std::to_string(*options.coordinated_sweep_divisor) : "native") +
                                                     " | local retries=" + std::to_string(options.coordinated_local_retries) +
                                                     " | step retries=" + std::to_string(options.coordinated_step_retries)
                                               : ""));
        auto quality = AffineBenchmark::quality_table();
        const auto field = laub_loomis(options.equation_chart);
        for (unsigned instance = 1u; instance <= 3u; ++instance) {
            if (options.instance != 0u && options.instance != instance) {
                continue;
            }
            const AffineBenchmark::CoordinateUpperLimit safety{3u, FloatDP(instance == 3u ? 5.0_x : 4.5_x, dp)};
            auto initial = initial_state(instance, options.carried_sweeper, options.sweep_budget, options.unified_implementation);
            if (timed_chart && timed_chart->parameters.dimension() != 0u) {
                initial = embed(initial, timed_chart->parameters[0u]);
            }
            const std::string problem = timed_chart ? "LALO20-rate-" + options.equation_chart + "-" + instance_name(instance)
                                                    : std::string("LALO20-") + instance_name(instance);
            // The original ARCH reach-safety criterion is not an assertion
            // about the modified rate-scaled systems at the same horizon.
            AffineBenchmark::compare(problem, field, initial, options, runner, tolerance_value, false, timings, quality,
                                     timed_chart ? nullptr : &safety, unified_sweeper,
                                     local_properties ? &*local_properties : nullptr, accuracy, timed_chart, orientation, reconditioning, options.affine_evaluation);
        }
        timings.print();
        LOGGING_PRINTLN(quality.str())
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_LALO20: " << error.what())
        return 1;
    }
}
