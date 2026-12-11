/***************************************************************************
 *            tests/test_flow_composition_profile.cpp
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
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 *  General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with Ariadne Integration. If not, see <https://www.gnu.org/licenses/>.
 */

/** @file tests/test_flow_composition_profile.cpp
 *  @brief Tests of the opt-in scoped flow composition diagnostics.
 */

#include "integration/flow_composition_profile.hpp"
#include "logging/test_runner.hpp"

#include "ariadne-testing.hpp"

using namespace Ariadne;

namespace {

class TestFlowCompositionProfile : public Ariadne::Testing::ContextFixture {
  public:
    using ContextFixture::ContextFixture;

    //! \brief A scope installs its collection on the thread and restores the enclosing one.
    void test_scope_install_and_restore() {
        ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == nullptr);
        FlowCompositionProfile outer;
        {
            ScopedFlowCompositionProfile scope(&outer);
            ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == &outer);
            {
                FlowCompositionProfile inner;
                ScopedFlowCompositionProfile nested(&inner);
                ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == &inner);
            }
            ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == &outer);
        }
        ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == nullptr);
    }

    //! \brief A null scope disables diagnostics and still restores the enclosing collection.
    void test_null_scope_disables() {
        FlowCompositionProfile profile;
        {
            ScopedFlowCompositionProfile outer(&profile);
            {
                ScopedFlowCompositionProfile disabled(nullptr);
                ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == nullptr);
            }
            ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == &profile);
        }
        ARIADNE_TESTING_PROVE(ScopedFlowCompositionProfile::current() == nullptr);
    }
};

} // namespace

int main(int argc, char** argv) {
    ARIADNE_TESTING_SUITE("test_flow_composition_profile");
    ARIADNE_TESTING_ADD_TEST(TestFlowCompositionProfile, test_scope_install_and_restore);
    ARIADNE_TESTING_ADD_TEST(TestFlowCompositionProfile, test_null_scope_disables);
    return Ariadne::Testing::run_logging_suite(ariadne_test_suite, argc, argv);
}
