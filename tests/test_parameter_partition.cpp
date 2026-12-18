/***************************************************************************
 *            tests/test_parameter_partition.cpp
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

/** @file tests/test_parameter_partition.cpp
 *  @brief Verify partition coverage, axis selection and transactional policy.
 */

#include <stdexcept>
#include <vector>

#include "ariadne-integration.hpp"
#include "ariadne-testing.hpp"
#include "logging/test_runner.hpp"

using namespace Ariadne;

namespace {

using Model = ValidatedVectorMultivariateTaylorFunctionModelDP;

ValidatedVectorMultivariateFunctionPatch weighted_map(const ExactBoxType& parameter_box, bool weight_second) {
    const auto coordinates = Model::identity(parameter_box, TrivialSweeper<FloatDP>(dp));
    if (weight_second) {
        return ValidatedVectorMultivariateFunctionPatch(Model({coordinates[0u], coordinates[1u] + coordinates[1u]}));
    }
    return ValidatedVectorMultivariateFunctionPatch(Model({coordinates[0u] + coordinates[0u], coordinates[1u]}));
}

class TestParameterPartition : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    void test_root_and_reactive_refinement() {
        const ExactBoxType parameter_box{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}};
        const auto mapping = weighted_map(parameter_box, true);
        const ParameterPartition initial(parameter_box);
        ARIADNE_TESTING_EXPECT_EQUAL(initial.maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(initial.subdomains().size() == 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(initial.subdomains()[0u], parameter_box);

        SizeType calls = 0u;
        const auto unchanged = initial.certify(mapping, 6u, [&](const ExactBoxType&) {
            ++calls;
            return true;
        });
        ARIADNE_TESTING_REQUIRE(unchanged.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(calls, 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(unchanged->maximum_depth(), 0u);

        const auto halves = parameter_box.split(1u);
        const auto left_halves = halves.first.split(0u);
        std::vector<ExactBoxType> visited;
        const auto selective = initial.certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            visited.push_back(local_box);
            return !definitely(local_box == parameter_box) && !definitely(local_box == halves.first);
        });
        ARIADNE_TESTING_REQUIRE(selective.has_value());
        const auto leaves = selective->subdomains();
        ARIADNE_TESTING_REQUIRE(leaves.size() == 3u);
        // After the second-coordinate split, the weighted norms tie on
        // its left child. The original strict-greater comparison picks axis 0.
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], left_halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], left_halves.second);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[2u], halves.second);
        ARIADNE_TESTING_EXPECT_EQUAL(selective->maximum_depth(), 2u);
        ARIADNE_TESTING_REQUIRE(visited.size() == 5u);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[0u], parameter_box);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[1u], halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[2u], halves.second);
        ARIADNE_TESTING_EXPECT_EQUAL(initial.maximum_depth(), 0u);
    }

    void test_recombination_one_level_and_regrowth() {
        const ExactBoxType parameter_box{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}};
        const auto mapping = weighted_map(parameter_box, true);
        const ParameterPartition initial(parameter_box);
        const auto halves = parameter_box.split(1u);
        const auto refined = initial.certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == parameter_box)
                && !definitely(local_box == halves.first)
                && !definitely(local_box == halves.second);
        });
        ARIADNE_TESTING_REQUIRE(refined.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(refined->subdomains().size(), 4u);

        const auto partial = refined->certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == halves.second);
        });
        ARIADNE_TESTING_REQUIRE(partial.has_value());
        const auto leaves = partial->subdomains();
        ARIADNE_TESTING_REQUIRE(leaves.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(refined->subdomains().size(), 4u);

        const auto coarse = refined->certify(mapping, 2u, [](const ExactBoxType&) { return true; });
        ARIADNE_TESTING_REQUIRE(coarse.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(coarse->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_EQUAL(coarse->subdomains().size(), 2u);
        const auto root_again = coarse->certify(mapping, 2u, [](const ExactBoxType&) { return true; });
        ARIADNE_TESTING_REQUIRE(root_again.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(root_again->maximum_depth(), 0u);

        const auto changed_mapping = weighted_map(parameter_box, false);
        const auto regrown = root_again->certify(changed_mapping, 2u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == parameter_box);
        });
        ARIADNE_TESTING_REQUIRE(regrown.has_value());
        const auto changed_halves = parameter_box.split(0u);
        const auto changed_leaves = regrown->subdomains();
        ARIADNE_TESTING_REQUIRE(changed_leaves.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(changed_leaves[0u], changed_halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(changed_leaves[1u], changed_halves.second);
    }

    //! \brief The same numerical evidence supports distinct adaptation policies.
    void test_policy_selection() {
        const ExactBoxType parameter_box{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}};
        const auto mapping = weighted_map(parameter_box, true);
        const ParameterPartition initial(parameter_box);
        const auto halves = parameter_box.split(1u);
        const auto refined = initial.certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == parameter_box);
        }, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        ARIADNE_TESTING_REQUIRE(refined.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(refined->maximum_depth(), 1u);

        std::vector<ExactBoxType> visited;
        const auto keep = refined->certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            visited.push_back(local_box);
            return true;
        }, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        ARIADNE_TESTING_REQUIRE(keep.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(keep->maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(visited.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[0u], halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[1u], halves.second);

        visited.clear();
        const auto coarsen = keep->certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            visited.push_back(local_box);
            return true;
        }, ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION);
        ARIADNE_TESTING_REQUIRE(coarsen.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(coarsen->maximum_depth(), 0u);
        ARIADNE_TESTING_REQUIRE(visited.size() == 3u);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[2u], parameter_box);

        // Refinement-only does not mean accepting an unsuccessful leaf.
        const auto selective = keep->certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == halves.first);
        }, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        ARIADNE_TESTING_REQUIRE(selective.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(selective->subdomains().size(), 3u);
        const auto rejected = keep->certify(mapping, 1u, [](const ExactBoxType&) {
            return false;
        }, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY);
        ARIADNE_TESTING_PROVE(!rejected.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(keep->maximum_depth(), 1u);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            initial.certify(mapping, 2u, [](const ExactBoxType&) { return true; },
                            static_cast<ParameterPartitionPolicy>(-1)));
    }

    //! \brief Static adaptation stops after the first successful candidate.
    void test_static_policy() {
        const ExactBoxType parameter_box{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}};
        const auto mapping = weighted_map(parameter_box, true);
        const ParameterPartition initial(parameter_box);
        const auto halves = parameter_box.split(1u);
        const auto policy = ParameterPartitionPolicy::STATIC;
        // An unsuccessful first attempt must not freeze the fresh root.
        const auto rejected_initial = initial.certify(mapping, 1u, [](const ExactBoxType&) {
            return false;
        }, policy);
        ARIADNE_TESTING_PROVE(!rejected_initial.has_value());
        const auto refined = initial.certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == parameter_box);
        }, policy);
        ARIADNE_TESTING_REQUIRE(refined.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(refined->maximum_depth(), 1u);

        // A subsequent failure is not repaired by refinement, even with
        // unused depth and a predicate which would certify the grandchildren.
        std::vector<ExactBoxType> visited;
        const auto rejected_later = refined->certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            visited.push_back(local_box);
            return !definitely(local_box == halves.second);
        }, policy);
        ARIADNE_TESTING_PROVE(!rejected_later.has_value());
        ARIADNE_TESTING_REQUIRE(visited.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[0u], halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(visited[1u], halves.second);
        ARIADNE_TESTING_EXPECT_EQUAL(refined->maximum_depth(), 1u);

        // A new candidate with successful certificates retains both leaves;
        // the parent would also certify, but is deliberately not examined.
        visited.clear();
        const auto retry = refined->certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            visited.push_back(local_box);
            return true;
        }, policy);
        ARIADNE_TESTING_REQUIRE(retry.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(retry->maximum_depth(), 1u);
        ARIADNE_TESTING_REQUIRE(visited.size() == 2u);
        const auto leaves = retry->subdomains();
        ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);

        // A certified root is already frozen, unlike an untried root.
        // Also verify switching from each reactive policy to STATIC.
        for (const auto first_policy : {policy,
                 ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                 ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
            const auto root_only = initial.certify(mapping, 2u, [](const ExactBoxType&) {
                return true;
            }, first_policy);
            ARIADNE_TESTING_REQUIRE(root_only.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(root_only->maximum_depth(), 0u);
            SizeType calls = 0u;
            const auto rejected_root = root_only->certify(mapping, 2u, [&](const ExactBoxType& local_box) {
                ++calls;
                return !definitely(local_box == parameter_box);
            }, policy);
            ARIADNE_TESTING_PROVE(!rejected_root.has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(calls, 1u);
            ARIADNE_TESTING_EXPECT_EQUAL(root_only->maximum_depth(), 0u);
        }
    }

    void test_failed_candidate_preserves_partition() {
        const ExactBoxType parameter_box{{-1.0_x, 1.0_x}, {-1.0_x, 1.0_x}};
        const auto mapping = weighted_map(parameter_box, true);
        const ParameterPartition initial(parameter_box);
        const auto halves = parameter_box.split(1u);
        SizeType calls = 0u;
        const auto disabled = initial.certify(mapping, 0u, [&](const ExactBoxType&) {
            ++calls;
            return false;
        });
        ARIADNE_TESTING_PROVE(!disabled.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(calls, 1u);

        const auto accepted = initial.certify(mapping, 2u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == parameter_box);
        });
        ARIADNE_TESTING_REQUIRE(accepted.has_value());
        const ParameterPartition saved = *accepted;
        const auto failed = accepted->certify(mapping, 2u, [](const ExactBoxType&) { return false; });
        ARIADNE_TESTING_PROVE(!failed.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(accepted->maximum_depth(), 1u);
        const auto saved_leaves = saved.subdomains();
        ARIADNE_TESTING_REQUIRE(saved_leaves.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(saved_leaves[0u], halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(saved_leaves[1u], halves.second);

        const auto smaller_candidate = accepted->certify(mapping, 2u, [](const ExactBoxType&) { return true; });
        ARIADNE_TESTING_REQUIRE(smaller_candidate.has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(smaller_candidate->maximum_depth(), 0u);

        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            accepted->certify(mapping, 0u, [](const ExactBoxType&) { return true; }));
        ARIADNE_TESTING_EXPECT_THROWS(std::runtime_error,
            accepted->certify(mapping, 2u, [](const ExactBoxType&) -> bool { throw std::runtime_error("certificate error"); }));
        ARIADNE_TESTING_EXPECT_EQUAL(accepted->subdomains().size(), 2u);

        const auto other_mapping = weighted_map(ExactBoxType{{0.0_x, 1.0_x}, {-1.0_x, 1.0_x}}, true);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            initial.certify(other_mapping, 2u, [](const ExactBoxType&) { return true; }));
    }

    //! \brief A real Bernstein range certificate, with time in the first
    //! coordinate, rather than a scripted boolean refinement oracle.
    void test_shared_step_range_certificate() {
        const ExactBoxType parameter_box{{0.0_x, 1.0_x}};
        const StepSizeType duration(0.125_x);
        const ExactBoxType native_box{{0.0_x, 0.125_x}, {0.0_x, 1.0_x}};
        const auto sweeper = TrivialSweeper<FloatDP>(dp);
        const auto reach_coordinates = Model::identity(native_box, sweeper);
        const auto endpoint_coordinates = Model::identity(parameter_box, sweeper);
        const auto time_map = reach_coordinates.get(0u);
        const auto parameter_map = reach_coordinates.get(1u);
        const auto endpoint_parameter = endpoint_coordinates.get(0u);
        const ValidatedVectorMultivariateFunctionPatch reach_mapping(
            Model({parameter_map - sqr(parameter_map) + time_map}));
        const ValidatedVectorMultivariateFunctionPatch endpoint_mapping(
            Model({endpoint_parameter - sqr(endpoint_parameter) + duration}));
        const auto upper_reach = UpperBoxType(reach_mapping.range());
        const auto upper_endpoint = UpperBoxType(endpoint_mapping.range());
        ValidatedIntegrationStep result(duration, upper_reach, upper_endpoint, {},
                                        {reach_mapping}, endpoint_mapping, StepSizeType(0u), 0u);
        const ExactBoxType target{{-0.125_x, 0.4375_x}};
        const auto halves = parameter_box.split(0u);
        const auto certificate = [&](const ExactBoxType& local_box) {
            return definitely(subset(result.reach_range(0u, local_box), target))
                && definitely(subset(result.endpoint_range(local_box), target));
        };
        // The global quadratic Bernstein control hull is too wide.
        ARIADNE_TESTING_PROVE(!certificate(parameter_box));
        ARIADNE_TESTING_PROVE(certificate(halves.first));
        ARIADNE_TESTING_PROVE(certificate(halves.second));
        ARIADNE_TESTING_EXPECT_EQUAL(result.reach_subdomain(0u, halves.first),
            (ExactBoxType{{0.0_x, 0.125_x}, {0.0_x, 0.5_x}}));
        ARIADNE_TESTING_PROVE(!result.certify_parameter_partition(std::nullopt, 0u, certificate));
        ARIADNE_TESTING_PROVE(!result.parameter_partition().has_value());
        const auto* original_reach = result.reach_models()[0u].raw_pointer();
        const auto* original_endpoint = result.evolve_model().raw_pointer();
        ARIADNE_TESTING_PROVE(result.certify_parameter_partition(std::nullopt, 1u, certificate));
        ARIADNE_TESTING_REQUIRE(result.parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_PROVE(result.reach_models()[0u].raw_pointer() == original_reach);
        ARIADNE_TESTING_PROVE(result.evolve_model().raw_pointer() == original_endpoint);
        ARIADNE_TESTING_EXPECT_EQUAL(result.time_step(), duration);

        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const ValidatedIntegrationRequest fresh(field, parameter_box, suggest(duration));
        ARIADNE_TESTING_PROVE(!fresh.inherited_parameter_partition().has_value());
        const ValidatedIntegrationRequest continuation(field, result, suggest(duration));
        ARIADNE_TESTING_REQUIRE(continuation.inherited_parameter_partition().has_value());
        ARIADNE_TESTING_EXPECT_EQUAL(continuation.inherited_parameter_partition()->maximum_depth(), 1u);
        const auto inherited = continuation.inherited_parameter_partition();
        ARIADNE_TESTING_PROVE(!result.certify_parameter_partition(inherited, 1u, [](const ExactBoxType&) { return false; }));
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);
        // A wider actual bound permits coarsening without changing either map.
        const ExactBoxType wider_target{{-1.0_x, 1.0_x}};
        ARIADNE_TESTING_PROVE(result.certify_parameter_partition(inherited, 1u, [&](const ExactBoxType& local_box) {
            return definitely(subset(result.reach_range(0u, local_box), wider_target))
                && definitely(subset(result.endpoint_range(local_box), wider_target));
        }, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY));
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);
        ARIADNE_TESTING_PROVE(result.certify_parameter_partition(inherited, 1u, [&](const ExactBoxType& local_box) {
            return definitely(subset(result.reach_range(0u, local_box), wider_target))
                && definitely(subset(result.endpoint_range(local_box), wider_target));
        }));
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_EXPECT_EQUAL(continuation.inherited_parameter_partition()->maximum_depth(), 1u);

        // The root has been certified. Freezing it must reject the narrower
        // real range certificate, despite the available bisection depth.
        const auto certified_root = result.parameter_partition();
        ARIADNE_TESTING_PROVE(!result.certify_parameter_partition(
            certified_root, 1u, certificate, ParameterPartitionPolicy::STATIC));
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 0u);
        ARIADNE_TESTING_PROVE(result.certify_parameter_partition(
            certified_root, 1u, certificate, ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY));
        ARIADNE_TESTING_EXPECT_EQUAL(result.parameter_partition()->maximum_depth(), 1u);

        const ExactBoxType outside{{-0.125_x, 0.5_x}};
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, result.reach_range(0u, outside));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument, result.endpoint_range(outside));
        ARIADNE_TESTING_EXPECT_THROWS(std::out_of_range, result.reach_range(1u, parameter_box));
        ValidatedIntegrationStep box_only(duration, upper_reach, upper_endpoint);
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            box_only.certify_parameter_partition(std::nullopt, 1u, certificate));
    }

    //! \brief Use the common dispatch on different numerical backends.
    //! \details The exact solution for the shared initial polynomial is
    //! p-p^2+t. The root Bernstein upper bound is 1/2+t, while both
    //! half boxes give 1/4+t. The additional physical bound is explicit;
    //! it is not a replacement for the solver's native error certificate.
    void test_common_step_certification() {
        const ExactBoxType parameter_box{{0.0_x, 1.0_x}};
        const StepSizeType duration(0.125_x);
        const auto coordinate = Model::identity(parameter_box, TrivialSweeper<FloatDP>(dp)).get(0u);
        const ValidatedVectorMultivariateFunctionPatch mapping(Model({coordinate - sqr(coordinate)}));
        const EffectiveVectorMultivariateFunction field{
            EffectiveScalarMultivariateFunction::constant(1u, 1)};
        const auto condition = [](const ExactBoxType& target) -> ParameterStepCertificate {
            return [target](const ValidatedIntegrationStep& candidate, const ExactBoxType& local_box) {
                for (SizeType slab_index = 0u; slab_index != candidate.reach_models().size(); ++slab_index) {
                    if (!definitely(subset(candidate.reach_range(slab_index, local_box), target))) {
                        return false;
                    }
                }
                return definitely(subset(candidate.endpoint_range(local_box), target));
            };
        };
        const auto first_condition = condition(ExactBoxType{{-0.125_x, 0.59375_x}});
        const auto second_condition = condition(ExactBoxType{{-0.125_x, 0.46875_x}});
        const auto wider_condition = condition(ExactBoxType{{-0.125_x, 1.0_x}});
        const auto exercise = [&](const IntegratorBase& solver) {
            ValidatedIntegrationRequest root_request(field, mapping, suggest(duration));
            root_request.set_parameter_step_certification(0u, first_condition);
            const auto root_only = solver.step(root_request);
            ARIADNE_TESTING_EXPECT_EQUAL(root_only.time_step(), hlf(duration));
            ARIADNE_TESTING_EXPECT_EQUAL(root_only.parameter_partition_retries(), 1u);
            ARIADNE_TESTING_REQUIRE(root_only.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(root_only.parameter_partition()->maximum_depth(), 0u);

            const auto halves = parameter_box.split(0u);
            for (const auto partition_policy : {ParameterPartitionPolicy::STATIC,
                     ParameterPartitionPolicy::REACTIVE_REFINEMENT_ONLY,
                     ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION}) {
                ValidatedIntegrationRequest request(field, mapping, suggest(duration));
                request.set_parameter_step_certification(2u, first_condition, partition_policy);
                const auto first = solver.step(request);
                ARIADNE_TESTING_EXPECT_EQUAL(first.time_step(), duration);
                ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition_retries(), 0u);
                ARIADNE_TESTING_REQUIRE(first.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(first.evolve_model().domain(), parameter_box);
                const auto leaves = first.parameter_partition()->subdomains();
                ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
                ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
                ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);

                // This new physical bound forces a shorter second step for
                // all policies, because the exact midpoint trajectory exits
                // it at the full duration. No refinement can prove otherwise.
                ValidatedIntegrationRequest continuation(field, first, suggest(duration));
                ARIADNE_TESTING_PROVE(!continuation.has_parameter_step_certification());
                continuation.set_parameter_step_certification(2u, second_condition, partition_policy);
                const auto second = solver.step(continuation);
                ARIADNE_TESTING_EXPECT_EQUAL(second.time_step(), hlf(duration));
                ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition_retries(), 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(second.initial_time(), first.final_time());
                ARIADNE_TESTING_EXPECT_EQUAL(second.evolve_model().domain(), parameter_box);
                ARIADNE_TESTING_REQUIRE(second.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(second.parameter_partition()->maximum_depth(), 1u);

                ValidatedIntegrationRequest wider(field, second, suggest(duration));
                wider.set_parameter_step_certification(2u, wider_condition, partition_policy);
                const auto third = solver.step(wider);
                ARIADNE_TESTING_EXPECT_EQUAL(third.time_step(), duration);
                ARIADNE_TESTING_REQUIRE(third.parameter_partition().has_value());
                ARIADNE_TESTING_EXPECT_EQUAL(third.parameter_partition()->maximum_depth(),
                    partition_policy == ParameterPartitionPolicy::REACTIVE_ONE_LEVEL_RECOMBINATION ? 0u : 1u);
                ARIADNE_TESTING_EXPECT_EQUAL(first.parameter_partition()->maximum_depth(), 1u);
            }

            // Clearing the requirement preserves the original numerical path.
            root_request.clear_parameter_step_certification();
            const auto ordinary = solver.step(root_request);
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.time_step(), duration);
            ARIADNE_TESTING_PROVE(!ordinary.parameter_partition().has_value());
            ARIADNE_TESTING_EXPECT_EQUAL(ordinary.parameter_partition_retries(), 0u);
        };

        const TaylorSeriesIntegrator taylor(StepMaximumError(1e-6), Order(6u));
        const GradedTaylorSeriesIntegrator graded(StepMaximumError(1e-6));
        exercise(taylor);
        exercise(graded);

        // A prescribed duration may not be silently shortened.
        const UpperBoxType physical_bound{{-1.0_x, 2.0_x}};
        const auto seed = taylor.step(ValidatedIntegrationRequest(field, mapping, suggest(duration)));
        ValidatedIntegrationRequest prescribed(field, seed, duration, physical_bound);
        prescribed.set_parameter_step_certification(0u, first_condition);
        ARIADNE_TESTING_EXPECT_THROWS(FlowTimeStepException, taylor.step(prescribed));
        ARIADNE_TESTING_EXPECT_THROWS(std::invalid_argument,
            prescribed.set_parameter_step_certification(1u, ParameterStepCertificate{}));
    }

    void test_degenerate_parameter() {
        const ExactBoxType parameter_box{{0.0_x, 0.0_x}, {-1.0_x, 1.0_x}};
        const auto mapping = weighted_map(parameter_box, false);
        const ParameterPartition initial(parameter_box);
        const auto halves = parameter_box.split(1u);
        const auto result = initial.certify(mapping, 1u, [&](const ExactBoxType& local_box) {
            return !definitely(local_box == parameter_box);
        });
        ARIADNE_TESTING_REQUIRE(result.has_value());
        const auto leaves = result->subdomains();
        ARIADNE_TESTING_REQUIRE(leaves.size() == 2u);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[0u], halves.first);
        ARIADNE_TESTING_EXPECT_EQUAL(leaves[1u], halves.second);
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_parameter_partition");
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_root_and_reactive_refinement);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_recombination_one_level_and_regrowth);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_policy_selection);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_static_policy);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_failed_candidate_preserves_partition);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_shared_step_range_certificate);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_common_step_certification);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_degenerate_parameter);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
