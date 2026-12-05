/***************************************************************************
 *            integration/integrator_base.hpp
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

/** @file integration/integrator_base.hpp
 *  @brief Common implementation base for validated numerical solvers.
 */
#ifndef ARIADNE_INTEGRATOR_BASE_HPP
#define ARIADNE_INTEGRATOR_BASE_HPP

#include "algebra/sweeper.hpp"
#include "function/function_patch.hpp"
#include "integration/integrator_interface.hpp"

namespace Ariadne {

//! \brief Shared configuration for every native validated integrator.
//! \details The factory represents validated function patches; it does not
//! impose a particular numerical method or a single-patch result.
class IntegratorBase : public IntegratorInterface {
  protected:
    IntegratorBase();
    explicit IntegratorBase(Sweeper<FloatDP> sweeper);
    explicit IntegratorBase(const ValidatedFunctionPatchFactory& factory);

  public:
    IntegratorBase* clone() const override = 0;
    const ValidatedFunctionPatchFactory& function_factory() const override;
    Void set_function_factory(const ValidatedFunctionPatchFactory& factory);

  private:
    ValidatedFunctionPatchFactory _function_factory;
};

} // namespace Ariadne

#endif // ARIADNE_INTEGRATOR_BASE_HPP
