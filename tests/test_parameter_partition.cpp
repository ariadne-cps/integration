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
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_failed_candidate_preserves_partition);
    ARIADNE_TESTING_ADD_TEST(TestParameterPartition, test_degenerate_parameter);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
