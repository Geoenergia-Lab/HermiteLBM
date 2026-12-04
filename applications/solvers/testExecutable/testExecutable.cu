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
    Implementation of the moment representation with the D3Q27 velocity set

Namespace
    LBM

SourceFiles
    momentBasedD3Q27.cu

\*---------------------------------------------------------------------------*/

#include "testExecutable.cuh"

#include "../../../src/momentBasedLBM/momentBasedLBM.cuh"

using namespace LBM;

template <const bool PX, const bool PY, const bool PZ>
__host__ [[nodiscard]] inline consteval host::label_t num_boundaries() noexcept
{
    return (!PX ? 2u : 0u) + (!PY ? 2u : 0u) + (!PZ ? 2u : 0u);
}

template <const bool PX, const bool PY, const bool PZ>
constexpr thread::array<host::label_t, num_boundaries<PX, PY, PZ>()> makeBoundaryIndexPairs() noexcept
{
    constexpr std::size_t N = num_boundaries<PX, PY, PZ>();

    constexpr const integralConstant<host::label_t, 0> v;

    thread::array<host::label_t, N> arr(v);
    std::size_t i = 0;
    if constexpr (!PX)
    {
        arr[i++] = 0;
        arr[i++] = 1;
    }
    if constexpr (!PY)
    {
        arr[i++] = 2;
        arr[i++] = 3;
    }
    if constexpr (!PZ)
    {
        arr[i++] = 4;
        arr[i++] = 5;
    }
    return arr;
}

int main()
{
    constexpr bool periodic_x = true;
    constexpr bool periodic_y = true;
    constexpr bool periodic_z = true;

    constexpr thread::array<host::label_t, num_boundaries<periodic_x, periodic_y, periodic_z>()> boundaryIndexPairs = makeBoundaryIndexPairs<periodic_x, periodic_y, periodic_z>();

    if constexpr (boundaryIndexPairs.size() > 0)
    {
        for (host::label_t i = 0; i < boundaryIndexPairs.size(); i++)
        {
            std::cout << boundaryIndexPairs[i] << std::endl;
        }
    }

    return 0;
}