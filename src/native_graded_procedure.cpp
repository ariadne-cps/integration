/***************************************************************************
 *            native_graded_procedure.cpp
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

/** @file src/native_graded_procedure.cpp
 *  @brief Explicit native MP instantiation of the shared graded Procedure.
 */

// Keep this numerical instantiation independent of Integration's configuration
// generators. In particular MSVC diagnoses Algebra's internal local "order"
// against Integration's public Ariadne::order when both are in the same TU.
// The pinned Function library already supplies the corresponding DP instance.
#include "function/procedure.hpp"

#include "algebra/differential.hpp"
#include "algebra/fixed_univariate_differential.hpp"
#include "algebra/graded.hpp"
#include "function/function.hpp"
#include "function/procedure.tpl.hpp"

namespace Ariadne {

template Void _execute(List<Graded<Differential<FloatMPBounds>>>&,
    const List<ProcedureInstruction>&, const List<ValidatedNumber>&,
    const Vector<Graded<Differential<FloatMPBounds>>>&);

} // namespace Ariadne
