/***************************************************************************
 *            flow_box_arithmetic.hpp
 *
 *  Copyright  2006-20  Pieter Collins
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

/** @file src/flow_box_arithmetic.hpp
 *  @brief Shared exact and upper flow box arithmetic.
 */

#ifndef ARIADNE_FLOW_BOX_ARITHMETIC_HPP
#define ARIADNE_FLOW_BOX_ARITHMETIC_HPP

#include "integration/integrator_types.hpp"

namespace Ariadne {

inline UpperBoxType operator+(Vector<ExactIntervalType> bx, const Vector<UpperIntervalType>& ex) {
    return Vector<UpperIntervalType>(bx) + ex;
}

inline UpperBoxType operator+(Vector<UpperIntervalType> bx, const Vector<FloatDPBounds>& v) {
    return bx + Vector<UpperIntervalType>(v);
}

inline UpperBoxType operator+(Vector<ExactIntervalType> bx, const Vector<FloatDPBounds>& v) {
    return Vector<UpperIntervalType>(bx) + Vector<UpperIntervalType>(v);
}

} // namespace Ariadne

#endif
