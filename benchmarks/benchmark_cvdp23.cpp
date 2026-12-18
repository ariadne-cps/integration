/***************************************************************************
 *            benchmarks/benchmark_cvdp23.cpp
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

/** @file benchmarks/benchmark_cvdp23.cpp
 *  @brief Uncertain-coupling CVDP23 shared versus autonomous continuation.
 */
#include "cvdp23_problem.hpp"

int main(int argc, const char* argv[]) {
    return Ariadne::SplittingBenchmark::run(Ariadne::SplittingBenchmark::cvdp23(), argc, argv);
}
