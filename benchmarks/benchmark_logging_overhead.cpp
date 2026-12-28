/***************************************************************************
 *            benchmark_logging_overhead.cpp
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

/** @file benchmarks/benchmark_logging_overhead.cpp
 *  @brief Temporary local OLD/NEW screen of muted production logging in graded Picard.
 */

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "ariadne-integration.hpp"
#include "function/taylor_function.hpp"
#include "logging/logging.hpp"
#include "native_precision_csv.hpp"
#include "../src/numerical_producer.hpp"

using namespace Ariadne;

namespace {

using Clock = std::chrono::steady_clock;
using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;
using IntegrationBenchmark::csv_error;
constexpr unsigned samples = 9u;
constexpr unsigned repetitions = 128u;

//! \brief Emit native polynomial coefficients, domains and remainders outside timing.
void report_patch(const char* label, const char* path, DegreeType graded_order,
    const char* role, SizeType slab, const ValidatedVectorMultivariateFunctionPatch& patch) {
    const auto* model = dynamic_cast<const Model*>(patch.raw_pointer());
    if (!model || model->precision() != dp)
        throw std::logic_error("Unexpected logging benchmark representation");
    const auto prefix = [&]() -> std::ostream& {
        return std::cout << label << ',' << path << ',' << graded_order << ',' << role << ',' << slab;
    };
    for (SizeType j = 0u; j != model->argument_size(); ++j) {
        std::cout << "DOMAIN,";
        prefix() << ',' << j << ',' << Dyadic(model->domain()[j].lower_bound())
                 << ',' << Dyadic(model->domain()[j].upper_bound()) << '\n';
    }
    for (SizeType i = 0u; i != model->result_size(); ++i) {
        const auto& component = model->model(i);
        if (!is_finite(component.error().raw()))
            throw std::logic_error("Nonfinite logging benchmark remainder");
        std::cout << "ERROR,";
        prefix() << ',' << i << ',' << csv_error(component.error().raw()) << '\n';
        for (const auto& term : component.expansion()) {
            const FloatDP coefficient = term.coefficient();
            if (!is_finite(coefficient))
                throw std::logic_error("Nonfinite logging benchmark coefficient");
            std::cout << "TERM,";
            prefix() << ',' << i << ',';
            for (SizeType j = 0u; j != model->argument_size(); ++j) {
                if (j != 0u) std::cout << ':';
                std::cout << static_cast<unsigned>(term.index()[j]);
            }
            std::cout << ',' << csv_error(coefficient) << '\n';
        }
    }
}

//! \brief Record every sample, with no serialization or profiling inside timing.
template<class Run, class Report>
void measure(const char* label, const char* path, DegreeType graded_order,
    const Run& run, const Report& report) {
    auto result = run();
    for (unsigned i = 0u; i != 3u; ++i) result = run();
    report(result);
    std::vector<double> timings;
    timings.reserve(samples);
    for (unsigned sample = 0u; sample != samples; ++sample) {
        const auto start = Clock::now();
        for (unsigned i = 0u; i != repetitions; ++i) result = run();
        const auto stop = Clock::now();
        timings.push_back(std::chrono::duration<double, std::micro>(stop-start).count() / repetitions);
    }
    report(result);
    for (unsigned i = 0u; i != samples; ++i)
        std::cout << "SAMPLE," << label << ',' << path << ',' << graded_order << ','
                  << i << ',' << repetitions << ',' << timings[i] << '\n';
    std::sort(timings.begin(), timings.end());
    std::cout << "MEDIAN," << label << ',' << path << ',' << graded_order << ','
              << samples << ',' << repetitions << ',' << timings[samples/2u] << std::endl;
}

void campaign(const char* label, const ValidatedVectorMultivariateFunction& field) {
    const ExactBoxType initial{{0.125_x, 0.1875_x}};
    const UpperBoxType bound{{0.0_x, 0.25_x}};
    const StepSizeType duration(0.03125_x);
    const ValidatedIntegrationRequest request(field, initial, duration, bound);
    for (const DegreeType graded_order : {DegreeType{4u}, DegreeType{8u}}) {
        GradedTaylorPicardIntegrator legacy(StepMaximumError(0.125), Order(graded_order));
        legacy.set_maximum_error_refinement_iterations(2u);
        GradedTaylorPicardIntegrator common(legacy);
        IntegrationDetail::NumericalProducerTestAccess::enable(common, 0u, ParameterPartitionPolicy::STATIC);
        measure(label, "legacy_dp", graded_order,
            [&] { return legacy.flow_step(field, initial, duration, bound); },
            [&](const FlowStepModelType& flow) { report_patch(label, "legacy_dp", graded_order, "reach", 0u, flow); });
        measure(label, "common_dp", graded_order,
            [&] { return common.step(request); },
            [&](const ValidatedIntegrationStep& step) {
                if (step.time_step() != duration || step.initial_time() != StepSizeType(0u))
                    throw std::logic_error("Logging benchmark changed the prescribed step");
                report_patch(label, "common_dp", graded_order, "endpoint", 0u, step.evolve_model());
                const auto& reaches = step.reach_models();
                for (SizeType i = 0u; i != reaches.size(); ++i)
                    report_patch(label, "common_dp", graded_order, "reach", i, reaches[i]);
            });
    }
}

} // namespace

int main() {
    // Mute explicitly before warm-up and all timing; solver diagnostics
    // are left at their default false on the OLD checkout.
    auto& logger = Logger::instance();
    logger.configuration().set_verbosity(0u);
    logger.configuration().set_prints_scope_entrance(false);
    logger.configuration().set_prints_scope_exit(false);
    logger.configuration().set_handles_multiline_output(false);
    logger.mute_increase_level();
    if (!logger.is_muted_at(0u))
        throw std::logic_error("Logging benchmark requires muted output");
    std::cout << std::setprecision(17)
              << "# SAMPLE,case,path,order,sample,repetitions,us_per_step\n"
              << "# MEDIAN,case,path,order,samples,repetitions,us_per_step\n"
              << "# DOMAIN,case,path,order,role,slab,axis,lower,upper\n"
              << "# ERROR,case,path,order,role,slab,component,radius\n"
              << "# TERM,case,path,order,role,slab,component,multi_index,coefficient\n";
    const auto x = EffectiveScalarMultivariateFunction::coordinate(1u, 0u);
    campaign("constant", ValidatedVectorMultivariateFunction(EffectiveVectorMultivariateFunction{x*0u+0.125_x}));
    campaign("linear", ValidatedVectorMultivariateFunction(EffectiveVectorMultivariateFunction{x}));
    logger.mute_decrease_level();
}
