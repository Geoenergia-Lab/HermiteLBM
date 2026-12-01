/*---------------------------------------------------------------------------*\
|                                                                             |
| HermiteLBM: CUDA-based moment representation Lattice Boltzmann Method       |
| Developed at UDESC - State University of Santa Catarina                     |
| Website: https://www.udesc.br                                               |
| Github: https://github.com/Geoenergia-Lab/HermiteLBM                        |
|                                                                             |
\*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*\

Copyright (C) 2023 UDESC Geoenergia Lab
Authors: Nathan Duggins (Geoenergia Lab, UDESC)

This implementation is derived from concepts and algorithms developed in:
  MR-LBM: Moment Representation Lattice Boltzmann Method
  Copyright (C) 2021 CERNN
  Developed at Universidade Federal do Paraná (UFPR)
  Original authors: V. M. de Oliveira, M. A. de Souza, R. F. de Souza
  GitHub: https://github.com/CERNN/MR-LBM
  Licensed under GNU General Public License version 2

License
    This file is part of HermiteLBM.

    HermiteLBM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

Description
    A class applying boundary conditions to the lid driven cavity case

Namespace
    LBM

SourceFiles
    cases.cuh

\*---------------------------------------------------------------------------*/

#ifndef __MBLBM_CASES_CUH
#define __MBLBM_CASES_CUH

#include "velocityProfiles.cuh"

#include "channel/channelFlow.cuh"
#include "jetFlow/jetFlow.cuh"
#include "lidDrivenCavity/lidDrivenCavity.cuh"
#include "benchmark/benchmark.cuh"
#include "JICF/JICF.cuh"

namespace LBM
{
    /**
     * @brief Assert that the boundary condition is valid
     **/
    template <class BoundaryCondition>
    __device__ __host__ inline constexpr void validateBoundaryConditions() noexcept
    {
        static_assert(
            std::is_same_v<BoundaryCondition, channelFlow> ||
                std::is_same_v<BoundaryCondition, jetFlow> ||
                std::is_same_v<BoundaryCondition, lidDrivenCavity> ||
                std::is_same_v<BoundaryCondition, benchmark> ||
                std::is_same_v<BoundaryCondition, JICF>,
            "BoundaryConditionCase must be one of the available boundary condition types.");
    }
}

#endif