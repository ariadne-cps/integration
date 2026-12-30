/***************************************************************************
 *            implementation_path.hpp
 *
 *  Copyright  2026  Luca Geretti
 ****************************************************************************/

//! @file implementation_path.hpp
//! @brief Select the legacy or common numerical-producer transaction in benchmarks.

#ifndef ARIADNE_BENCHMARK_IMPLEMENTATION_PATH_HPP
#define ARIADNE_BENCHMARK_IMPLEMENTATION_PATH_HPP

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/numerical_producer.hpp"

namespace Ariadne::Benchmarking {

struct ImplementationPathTrial {
    std::string name;
    std::unique_ptr<IntegratorBase> solver;
};

//! \brief Clone a solver for the selected numerical-producer path.
//! \details Both paths retain the same method, numerical settings, carried
//! state and request sequence. The common path selects the qualified static
//! partition policy; it does not change approximation or remainder policy.
inline std::vector<ImplementationPathTrial> make_implementation_path_trials(
    const IntegratorInterface& prototype, const std::string& selection) {
    if (selection != "legacy" && selection != "common" && selection != "paired") {
        throw std::invalid_argument("Benchmark path must be legacy, common or paired");
    }
    std::vector<ImplementationPathTrial> result;
    const auto append = [&](const char* name) {
        std::unique_ptr<IntegratorInterface> erased(prototype.clone());
        auto* base = dynamic_cast<IntegratorBase*>(erased.get());
        if (base == nullptr) {
            throw std::invalid_argument("Benchmark path selection requires an IntegratorBase solver");
        }
        erased.release();
        std::unique_ptr<IntegratorBase> solver(base);
        if (std::string(name) == "common") {
            IntegrationDetail::NumericalProducerTestAccess::enable(
                *solver, 0u, ParameterPartitionPolicy::STATIC);
        }
        result.push_back(ImplementationPathTrial{name, std::move(solver)});
    };
    if (selection == "legacy" || selection == "paired") append("legacy");
    if (selection == "common" || selection == "paired") append("common");
    return result;
}

//! \brief Select ordinary carried trials from the exact supplied solver prototype.
//! \details Configure the requested remainder representation on independent clones,
//! without altering the method, order, local factory or error tolerance.
inline std::vector<ImplementationPathTrial> make_ordinary_carried_path_trials(
    const IntegratorInterface& prototype, const std::string& selection,
    bool symbolic, unsigned generator_budget) {
    auto trials = make_implementation_path_trials(prototype, selection);
    for (auto& trial : trials) {
        trial.solver->clear_affine_preconditioning();
        trial.solver->set_dynamic_directional_continuation(false);
        trial.solver->clear_directional_directions();
        if (symbolic)
            trial.solver->set_remainder_policy(SymbolicRemainderPolicy(generator_budget));
        else
            trial.solver->set_remainder_policy(IntervalRemainderPolicy{});
    }
    return trials;
}

//! \brief Refuse a mislabeled successful numerical or carried step.
//! \details Static common-path qualification publishes partition evidence;
//! legacy dispatch does not. Call outside the application stage timers.
inline void require_implementation_path(const ValidatedIntegrationStep& step, bool expected_common) {
    if (step.parameter_partition().has_value() != expected_common)
        throw std::logic_error("Benchmark dispatched through the wrong implementation path");
}

} // namespace Ariadne::Benchmarking

#endif
