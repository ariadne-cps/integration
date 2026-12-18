/***************************************************************************
 *            ariadne-integration.hpp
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

/** @file ariadne-integration.hpp
 *  @brief Public umbrella header for the Ariadne Integration module.
 */

#ifndef ARIADNE_ARIADNE_INTEGRATION_HPP
#define ARIADNE_ARIADNE_INTEGRATION_HPP

#include "integration/affine_exponential_step.hpp"
#include "integration/bounder.hpp"
#include "integration/coordinated_integration_controller.hpp"
#include "integration/exponential_bounder.hpp"
#include "integration/exponential_series_integrator.hpp"
#include "integration/inclusion_integrator.hpp"
#include "integration/integrator.hpp"
#include "integration/integrator_base.hpp"
#include "integration/integrator_interface.hpp"
#include "integration/parameter_partition.hpp"
#include "integration/posterior_taylor_integrator.hpp"
#include "integration/runge_kutta_integrator.hpp"
// Public numerical step API shared by equation and inclusion solvers.
// Concrete numerical solvers and their common validated step interface.
#include "integration/symbolic_flow_step.hpp"
#include "integration/validated_integration_request.hpp"

#include "ariadne-function.hpp"

#endif
