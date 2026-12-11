/***************************************************************************
 *            benchmarks/benchmark_affine_exponential_step.cpp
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

/** @file benchmarks/benchmark_affine_exponential_step.cpp
 *  @brief Separate affine exponential endpoint cost from full-tube cost.
 */

#include <optional>
#include <stdexcept>
#include <string>

#include "function/taylor_function.hpp"
#include "integration/affine_exponential_step.hpp"

#include "ariadne-benchmarking.hpp"

namespace {
using namespace Ariadne;
namespace Bench = Ariadne::Benchmarking;
using NativePatch = ValidatedVectorMultivariateTaylorFunctionModelDP;

constexpr unsigned samples_per_case = 7u;
constexpr SizeType patch_budget = 4096u;

//! \brief Access the concrete native patch to inspect its uniform remainder.
const NativePatch& native_patch(const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* native = dynamic_cast<const NativePatch*>(patch.raw_pointer());
    if (native == nullptr) {
        throw std::runtime_error("Expected native affine exponential Taylor patch");
    }
    return *native;
}

//! \brief Largest coordinate width at a specified point, rounded upwards.
FloatDP max_width(const Vector<FloatDPBounds>& values) {
    FloatDP width(0u, dp);
    for (SizeType i = 0u; i != values.size(); ++i) {
        const FloatDP candidate = sub(up, values[i].upper_raw(), values[i].lower_raw());
        if (candidate > width) {
            width = candidate;
        }
    }
    return width;
}

//! \brief Display a validated nonnegative upper bound, not a new certificate.
//! \details Scale the displayed error/width by 10^9 to avoid hiding small
//! rounding errors with the fixed-decimal native table formatter.
std::string scaled_error(const FloatDP& value) {
    return Bench::Table::number(value.get_d() * 1e9, 9u);
}

//! \brief Check both affine modes at the same nonzero initial point.
//! \details Independently evaluate analytic scalar exponentials. Since both
//! reference and computed bounds enclose the exact value, require overlap.
void verify_endpoint(const ValidatedVectorMultivariateFunctionPatch& patch,
                     const ExactBoxType& domain, unsigned rate, bool rotated,
                     const Vector<FloatDPBounds>& sample) {
    if (patch.domain() != domain || patch.result_size() != 2u) {
        throw std::runtime_error("Affine benchmark endpoint changed its domain");
    }
    const FloatDPBounds slow = exp(FloatDPBounds(-1, dp));
    const FloatDPBounds fast = exp(-FloatDPBounds(rate, dp));
    // b=0, sample=(1,0). The rotated eigenvectors are (1,1),(1,-1).
    const Vector<FloatDPBounds> expected = rotated
                                             ? Vector<FloatDPBounds>({(slow + fast) / FloatDPBounds(2u, dp),
                                                                      (slow - fast) / FloatDPBounds(2u, dp)})
                                             : Vector<FloatDPBounds>({fast, FloatDPBounds(0u, dp)});
    const auto value = native_patch(patch)(sample);
    for (SizeType i = 0u; i != 2u; ++i) {
        if (value[i].lower_raw() > expected[i].upper_raw() ||
            value[i].upper_raw() < expected[i].lower_raw()) {
            throw std::runtime_error("Affine benchmark endpoint misses analytic reference");
        }
    }
}

//! \brief Measure an endpoint-only call and complete steps at three degrees.
//! \details A has eigenvalues -rate and -1, with identical domains and
//! tolerance for both coordinate systems. No previous-step wrapping or
//! Euler bounder is involved. Each sample computes fresh certified maps.
//! An exhausted certificate budget is reported as unavailable, never as
//! a measured successful step. Other exceptions fail the benchmark.
void measure_workload(bool rotated, unsigned rate, const Bench::Runner& runner,
                      Bench::Report& timings, Bench::Table& quality) {
    const std::string workload = rotated ? "rotated" : "diagonal";
    const std::string rate_label = std::to_string(rate);
    const FloatDPBounds zero(0u, dp);
    const FloatDPBounds one(1u, dp);
    const FloatDPBounds stiff_rate(rate, dp);
    Matrix<FloatDPBounds> linear(2u, 2u, zero);
    if (rotated) {
        const FloatDPBounds diagonal = -(stiff_rate + one) / FloatDPBounds(2u, dp);
        const FloatDPBounds coupling = (stiff_rate - one) / FloatDPBounds(2u, dp);
        linear[0u][0u] = linear[1u][1u] = diagonal;
        linear[0u][1u] = linear[1u][0u] = coupling;
    } else {
        linear[0u][0u] = -stiff_rate;
        linear[1u][1u] = -one;
    }
    const Vector<FloatDPBounds> offset(2u, zero);
    const ExactBoxType domain{
        {-1, 1},
        {-1, 1}
    };
    const Vector<FloatDPBounds> sample({one, zero});
    const StepSizeType duration(1u);
    const StepMaximumError tolerance(1e-7);
    const std::string prefix = workload + "/" + rate_label + "/";
    std::optional<ValidatedVectorMultivariateFunctionPatch> endpoint;
    try {
        const auto samples = runner.run(prefix + "endpoint", samples_per_case, [&] { endpoint.reset(); }, [&] {
                endpoint.emplace(affine_exponential_endpoint(linear, offset, domain, duration, tolerance));
                Bench::keep_alive(*endpoint); }, [&] { verify_endpoint(*endpoint, domain, rate, rotated, sample); });
        timings.add_row({workload, rate_label, "endpoint", "-"}, Bench::summarize(samples));
        const auto& patch = native_patch(*endpoint);
        quality.add_row({workload, rate_label, "endpoint", "-", "ok", "-",
                         scaled_error(patch.error().raw()), "-",
                         scaled_error(max_width(patch(sample))), "-"});
    } catch (const FlowTimeStepException&) {
        quality.add_row({workload, rate_label, "endpoint", "-", "uncertified", "-", "-", "-", "-", "-"});
    }

    for (DegreeType slab_degree: {DegreeType(4u), DegreeType(8u), DegreeType(12u)}) {
        const std::string degree_label = std::to_string(static_cast<unsigned>(slab_degree));
        std::optional<ValidatedIntegrationStep> step;
        try {
            const auto samples = runner.run(prefix + "full/" + degree_label, samples_per_case, [&] { step.reset(); }, [&] {
                    step.emplace(affine_exponential_step(linear, offset, domain, duration,
                                                         tolerance, TemporalOrder(slab_degree), patch_budget));
                    Bench::keep_alive(*step); }, [&] {
                    if (step->time_step() != duration || !step->has_reach_models() ||
                        step->reach_models().size() > patch_budget) {
                        throw std::runtime_error("Affine benchmark step has incompatible duration or tube");
                    }
                    verify_endpoint(step->evolve_model(), domain, rate, rotated, sample); });
            timings.add_row({workload, rate_label, "full", degree_label}, Bench::summarize(samples));
            FloatDP maximum_error(0u, dp);
            for (const auto& model: step->reach_models()) {
                const FloatDP candidate = native_patch(model).error().raw();
                if (candidate > maximum_error) {
                    maximum_error = candidate;
                }
            }
            // Sample near the fast transient: t=1/rate, exactly dyadic
            // because the rate set consists of powers of two.
            StepSizeType section_time(duration);
            for (unsigned divisor = rate; divisor > 1u; divisor /= 2u) {
                section_time = hlf(section_time);
            }
            FloatDP section_width(0u, dp);
            for (const auto& model: step->reach_sections(section_time)) {
                const FloatDP candidate = max_width(native_patch(model)(sample));
                if (candidate > section_width) {
                    section_width = candidate;
                }
            }
            const auto& end_patch = native_patch(step->evolve_model());
            quality.add_row({workload, rate_label, "full", degree_label, "ok",
                             std::to_string(step->reach_models().size()),
                             scaled_error(end_patch.error().raw()), scaled_error(maximum_error),
                             scaled_error(max_width(end_patch(sample))), scaled_error(section_width)});
        } catch (const FlowTimeStepException&) {
            quality.add_row({workload, rate_label, "full", degree_label, "uncertified", "-", "-", "-", "-", "-"});
        }
    }
}

} // namespace

int main(int argc, const char* argv[]) {
    try {
        Bench::CommandLine command_line;
        if (!command_line.acquire(argc, argv)) {
            return 0;
        }
        const Bench::Runner runner(command_line, 2u);
        auto style = Bench::TableOptions::ruled();
        style.group_columns = {0u, 1u};
        Bench::Report timings("Affine exponential integration: endpoint vs full step", command_line.summary_fields());
        timings.set_dimension_columns({{"Modes"}, {"Rate"}, {"Work"}, {"Degree"}});
        timings.set_table_options(style);
        timings.set_time_unit(Bench::ReportTimeUnit::Microseconds);
        timings.set_parameter_header("DP | h=1 | D=[-1,1]^2 | b=0 | tolerance=1e-7 | budget=4096 | 7 samples");
        Bench::Table quality({
                                 {"Modes"},
                                 {"Rate"},
                                 {"Work"},
                                 {"Degree"},
                                 {"Status"},
                                 {"Patches", 0u, Bench::TableAlignment::Right},
                                 {"End err x1e9", 0u, Bench::TableAlignment::Right},
                                 {"Tube err x1e9", 0u, Bench::TableAlignment::Right},
                                 {"End width x1e9", 0u, Bench::TableAlignment::Right},
                                 {"Transient width x1e9", 0u, Bench::TableAlignment::Right}
        },
                             style);
        for (bool rotated: {false, true}) {
            for (unsigned rate: {1u, 16u, 128u, 1024u}) {
                measure_workload(rotated, rate, runner, timings, quality);
            }
        }
        timings.print();
        LOGGING_PRINTLN("Uniform component errors and max coordinate widths at x0=(1,0); transient t=1/rate; scaled by 1e9")
        LOGGING_PRINTLN(quality.str())
        return 0;
    } catch (const std::exception& error) {
        LOGGING_PRINTLN("benchmark_affine_exponential_step: " << error.what())
        return 1;
    }
}
