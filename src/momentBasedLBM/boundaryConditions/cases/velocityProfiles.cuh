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
Authors: Nathan Duggins, Vinicius Czarnobay, Breno Gemelgo (Geoenergia Lab, UDESC)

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
    Definition of velocity profiles for boundary conditions

Namespace
    LBM

SourceFiles
    velocityProfiles.cuh

\*---------------------------------------------------------------------------*/

#ifndef __MBLBM_VELOCITYPROFILES_CUH
#define __MBLBM_VELOCITYPROFILES_CUH

namespace LBM
{
    struct velocityBoundaryCondition
    {
        template <const axis::type alpha, const int Direction>
        deviceFunctionReturnType static inline constexpr scalar_t selectU() noexcept
        {
            if constexpr (Direction == 0)
            {
                return device::U_West[alpha];
            }
            else if constexpr (Direction == 1)
            {
                return device::U_East[alpha];
            }
            else if constexpr (Direction == 2)
            {
                return device::U_North[alpha];
            }
            else if constexpr (Direction == 3)
            {
                return device::U_South[alpha];
            }
            else if constexpr (Direction == 4)
            {
                return device::U_Back[alpha];
            }
            else if constexpr (Direction == 5)
            {
                return device::U_Front[alpha];
            }
            else
            {
                static_assert(Direction >= 0 && Direction < 6, "invalid boundary direction");
            }
        }

        /**
         * @brief Branchless computation of the velocity component based on the boundary
         * @tparam alpha The axis direction (X, Y or Z)
         * @param[in] boundarySwitches Switches indicating active boundary conditions
         * @param[in] n_boundaries Number of active boundaries
         * @return Velocity component value
         **/
        template <const axis::type alpha, const int... Directions>
        deviceFunctionReturnType static inline constexpr scalar_t apply(const symmetricTensor &boundarySwitches, const scalar_t n_boundaries) noexcept
        {
            axis::assertions::validate<alpha, axis::NOT_NULL>();

            return ((boundarySwitches[Directions] * selectU<alpha, Directions>()) + ... + scalar_t{0}) / n_boundaries;
        }

        template <const int... Directions>
        __device__ static inline constexpr void apply(momentsArray &moments, const symmetricTensor &boundarySwitches, const scalar_t n_boundaries) noexcept
        {
            moments[axis::index<axis::X>()] = apply<axis::X, Directions...>(boundarySwitches, n_boundaries);
            moments[axis::index<axis::Y>()] = apply<axis::Y, Directions...>(boundarySwitches, n_boundaries);
            moments[axis::index<axis::Z>()] = apply<axis::Z, Directions...>(boundarySwitches, n_boundaries);
        }
    };

    struct topHat
    {
        deviceHostFunctionReturnType static inline constexpr scalar_t profile(const scalar_t r, const scalar_t L, const scalar_t sigma) noexcept
        {
            return (math::erf((L - static_cast<scalar_t>(2) * r) / (static_cast<scalar_t>(2) * math::sqrt(sigma))) + math::erf((L + static_cast<scalar_t>(2) * r) / (static_cast<scalar_t>(2) * math::sqrt(sigma)))) / (static_cast<scalar_t>(2) * math::erf(L / (static_cast<scalar_t>(2) * math::sqrt(sigma))));
        }

        deviceFunctionReturnType static inline constexpr scalar_t profile(const scalar_t r) noexcept
        {
            return profile(r, device::L_char, device::sigma);
        }
    };

    struct Blasius
    {
    private:
        template <typename T>
        deviceHostFunctionReturnType static inline consteval T tauBlasius() noexcept
        {
            return static_cast<T>(0.332057);
        }

        template <typename T>
        deviceHostFunctionReturnType static inline consteval T alphaBlasius() noexcept
        {
            return static_cast<T>(0.432089);
        }

        template <typename T>
        deviceHostFunctionReturnType static inline consteval T alphaSqBlasius() noexcept
        {
            return math::constexpr_pow<2, T, alphaBlasius<double>()>();
        }

        template <typename T>
        deviceHostFunctionReturnType static inline consteval T coeffBlasius() noexcept
        {
            return static_cast<T>(tauBlasius<double>() - ((static_cast<double>(2) * alphaBlasius<double>()) / math::constants::sqrtpi<double>()));
        }

    public:
        deviceFunctionReturnType static inline constexpr scalar_t profile(const scalar_t y) noexcept
        {
            return math::erf(alphaBlasius<scalar_t>() * y) + (y * math::exp(-alphaSqBlasius<scalar_t>() * math::pow<2>(y)) * coeffBlasius<scalar_t>());
        }
    };
}

#endif