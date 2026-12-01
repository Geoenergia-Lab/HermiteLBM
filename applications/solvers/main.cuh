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
    Common main function definition for all LBM solvers

Namespace
    LBM

SourceFiles
    main.cuh

\*---------------------------------------------------------------------------*/

#ifndef __MBLBM_MAIN_CUH
#define __MBLBM_MAIN_CUH

#include "../../../src/momentBasedLBM/momentBasedLBM.cuh"

using namespace LBM;

namespace LBM
{

    using highPrecision_t = double;

    __device__ highPrecision_t dotProductResult = static_cast<highPrecision_t>(0);
    __device__ highPrecision_t phiNormSqResult = static_cast<highPrecision_t>(0);

    __launch_bounds__(block::maxThreads(), 1) static __global__ void UPrimeInitialisationKernel(
        const device::ptrColl_t devPtrs,
        const device::ptrCollection<3, scalar_t> UMean,
        const device::ptrCollection<3, scalar_t> phi)
    {
        // ---- global cell index ------------------------------------------------
        const thread::coordinate Tx;
        const block::coordinate Bx;
        const device::label_t idx = device::idx(Tx, Bx);

        // Calculate the instantaneous
        const thread::array<scalar_t, 3> resultInstantaneous = functionObjects::U::calculate(devPtrs, idx);

        // Read the mean values from global memory
        const thread::array<scalar_t, 3> resultMean = functionObjects::read(UMean, idx);

        // Update the prime value
        const thread::array<scalar_t, 3> resultPrimeNew = resultInstantaneous - resultMean;

        const thread::array<scalar_t, 3> scaledResultNew(
            resultPrimeNew[0] / velocitySetBase::scale_i<scalar_t>(),
            resultPrimeNew[1] / velocitySetBase::scale_i<scalar_t>(),
            resultPrimeNew[2] / velocitySetBase::scale_i<scalar_t>());

        // Write the prime value back to global
        functionObjects::save(scaledResultNew, phi, idx);
    }

    __launch_bounds__(block::maxThreads(), 1) static __global__ void updatePODMode(
        const device::ptrCollection<3, scalar_t> U,
        const device::ptrCollection<3, scalar_t> UMean,
        const device::ptrCollection<3, scalar_t> phi,
        const highPrecision_t eta_i)
    {
        const thread::coordinate Tx;
        const block::coordinate Bx;
        const device::label_t idx = device::idx(Tx, Bx);

        const scalar_t *const __restrict__ Ux = U.ptr<0>();
        const scalar_t *const __restrict__ Uy = U.ptr<1>();
        const scalar_t *const __restrict__ Uz = U.ptr<2>();
        const scalar_t *const __restrict__ Mx = UMean.ptr<0>();
        const scalar_t *const __restrict__ My = UMean.ptr<1>();
        const scalar_t *const __restrict__ Mz = UMean.ptr<2>();
        scalar_t *const __restrict__ phi_x = phi.ptr<0>();
        scalar_t *const __restrict__ phi_y = phi.ptr<1>();
        scalar_t *const __restrict__ phi_z = phi.ptr<2>();

        const highPrecision_t invNorm = static_cast<highPrecision_t>(1) / math::sqrt(phiNormSqResult);
        const highPrecision_t yHat = dotProductResult * invNorm;
        const highPrecision_t yHatSq = yHat * yHat;
        const highPrecision_t e = eta_i;

        const highPrecision_t vHatX = static_cast<highPrecision_t>(phi_x[idx]) * invNorm;
        const highPrecision_t vHatY = static_cast<highPrecision_t>(phi_y[idx]) * invNorm;
        const highPrecision_t vHatZ = static_cast<highPrecision_t>(phi_z[idx]) * invNorm;

        const highPrecision_t ux = (static_cast<highPrecision_t>(Ux[idx]) - static_cast<highPrecision_t>(Mx[idx])) / velocitySetBase::scale_i<highPrecision_t>();
        const highPrecision_t uy = (static_cast<highPrecision_t>(Uy[idx]) - static_cast<highPrecision_t>(My[idx])) / velocitySetBase::scale_i<highPrecision_t>();
        const highPrecision_t uz = (static_cast<highPrecision_t>(Uz[idx]) - static_cast<highPrecision_t>(Mz[idx])) / velocitySetBase::scale_i<highPrecision_t>();

        phi_x[idx] = static_cast<scalar_t>(vHatX + e * (ux * yHat - vHatX * yHatSq));
        phi_y[idx] = static_cast<scalar_t>(vHatY + e * (uy * yHat - vHatY * yHatSq));
        phi_z[idx] = static_cast<scalar_t>(vHatZ + e * (uz * yHat - vHatZ * yHatSq));
    }

    template <const device::label_t i>
    __device__ __host__ [[nodiscard]] inline consteval device::label_t warpSumDelta() noexcept
    {
        return static_cast<device::label_t>(32) >> (i + static_cast<device::label_t>(1));
    }

    template <const device::label_t WarpSize>
    __device__ __host__ __attribute__((pure)) [[nodiscard]] inline consteval device::label_t n_warp_reductions() noexcept
    {
        device::label_t i = 0;
        for (device::label_t o = WarpSize / static_cast<device::label_t>(2); o > static_cast<device::label_t>(0); o >>= static_cast<device::label_t>(1))
        {
            i++;
        }
        return i;
    }

    template <typename... Ts>
    __device__ inline constexpr void warp_sum(Ts &...vals) noexcept
    {
        static_assert(sizeof...(Ts) > 0, "warp_sum requires at least one argument");

        device::constexpr_for<0, n_warp_reductions<block::n_warps()>()>(
            [&](const auto i)
            {
                ((vals += __shfl_down_sync(0xffffffffu, vals, warpSumDelta<i>())), ...);
            });
    }

    __launch_bounds__(block::maxThreads(), 1) static __global__ void dotProduct_stage1(
        const device::ptrCollection<3, scalar_t> U,
        const device::ptrCollection<3, scalar_t> UMean,
        const device::ptrCollection<3, scalar_t> phi,
        highPrecision_t *const ptrRestrict blockDotSums,
        highPrecision_t *const ptrRestrict blockNormSqSums)
    {
        const thread::coordinate Tx;
        const block::coordinate Bx;
        const device::label_t idx = device::idx(Tx, Bx);
        const device::label_t flatTid = block::idx(Tx);
        const device::label_t lane = flatTid & 31;
        const device::label_t warpId = flatTid >> 5;

        __shared__ highPrecision_t warpDotSums[block::n_warps()];
        __shared__ highPrecision_t warpNormSqSums[block::n_warps()];

        const scalar_t *const __restrict__ Ux = U.ptr<0>();
        const scalar_t *const __restrict__ Uy = U.ptr<1>();
        const scalar_t *const __restrict__ Uz = U.ptr<2>();
        const scalar_t *const __restrict__ Mx = UMean.ptr<0>();
        const scalar_t *const __restrict__ My = UMean.ptr<1>();
        const scalar_t *const __restrict__ Mz = UMean.ptr<2>();
        const scalar_t *const __restrict__ phi_x = phi.ptr<0>();
        const scalar_t *const __restrict__ phi_y = phi.ptr<1>();
        const scalar_t *const __restrict__ phi_z = phi.ptr<2>();

        const highPrecision_t ux = (static_cast<highPrecision_t>(Ux[idx]) - static_cast<highPrecision_t>(Mx[idx])) / velocitySetBase::scale_i<highPrecision_t>();
        const highPrecision_t uy = (static_cast<highPrecision_t>(Uy[idx]) - static_cast<highPrecision_t>(My[idx])) / velocitySetBase::scale_i<highPrecision_t>();
        const highPrecision_t uz = (static_cast<highPrecision_t>(Uz[idx]) - static_cast<highPrecision_t>(Mz[idx])) / velocitySetBase::scale_i<highPrecision_t>();
        const highPrecision_t vx = static_cast<highPrecision_t>(phi_x[idx]);
        const highPrecision_t vy = static_cast<highPrecision_t>(phi_y[idx]);
        const highPrecision_t vz = static_cast<highPrecision_t>(phi_z[idx]);

        highPrecision_t localDot = ux * vx + uy * vy + uz * vz;
        highPrecision_t localNormSq = vx * vx + vy * vy + vz * vz;

        warp_sum(localDot, localNormSq);

        if (lane == 0)
        {
            warpDotSums[warpId] = localDot;
            warpNormSqSums[warpId] = localNormSq;
        }
        __syncthreads();

        if (warpId == 0)
        {
            localDot = (lane < block::n_warps()) ? warpDotSums[lane] : static_cast<highPrecision_t>(0);
            localNormSq = (lane < block::n_warps()) ? warpNormSqSums[lane] : static_cast<highPrecision_t>(0);

            warp_sum(localDot, localNormSq);

            if (lane == 0)
            {
                const device::label_t flatBlockId = blockIdx.x + device::latticeMesh::nBlocks[axis::X] * (blockIdx.y + device::latticeMesh::nBlocks[axis::Y] * blockIdx.z);
                blockDotSums[flatBlockId] = localDot;
                blockNormSqSums[flatBlockId] = localNormSq;
            }
        }
    }

    constexpr const device::label_t ReductionBlockSize = 1024;

    __launch_bounds__(ReductionBlockSize, 1) static __global__ void dotProduct_stage2(
        const highPrecision_t *const ptrRestrict blockDotSums,
        const highPrecision_t *const ptrRestrict blockNormSqSums,
        const device::label_t nBlockSums)
    {
        const device::label_t tid = threadIdx.x;
        const device::label_t lane = tid & 31;
        const device::label_t warpId = tid >> 5;

        __shared__ highPrecision_t warpDotSums[ReductionBlockSize / block::warp_size()];
        __shared__ highPrecision_t warpNormSqSums[ReductionBlockSize / block::warp_size()];

        highPrecision_t sumDot = static_cast<highPrecision_t>(0);
        highPrecision_t sumNormSq = static_cast<highPrecision_t>(0);
        for (device::label_t i = tid; i < nBlockSums; i += ReductionBlockSize)
        {
            sumDot += blockDotSums[i];
            sumNormSq += blockNormSqSums[i];
        }

        warp_sum(sumDot, sumNormSq);

        if (lane == 0)
        {
            warpDotSums[warpId] = sumDot;
            warpNormSqSums[warpId] = sumNormSq;
        }
        __syncthreads();

        if (warpId == 0)
        {
            sumDot = (lane < block::n_warps()) ? warpDotSums[lane] : static_cast<highPrecision_t>(0);
            sumNormSq = (lane < block::n_warps()) ? warpNormSqSums[lane] : static_cast<highPrecision_t>(0);

            warp_sum(sumDot, sumNormSq);

            if (lane == 0)
            {
                dotProductResult = sumDot;
                phiNormSqResult = sumNormSq;
            }
        }
    }
}

int main(const int argc, const char *const argv[])
{
    validateBoundaryConditions<BoundaryConditionCase>();

    const signalHandler sigint_manager;

    programControl programCtrl(argc, argv);

    const host::latticeMesh mesh(programCtrl);

    if (!((mesh.nDevices<axis::X>() * mesh.nDevices<axis::Y>() * mesh.nDevices<axis::Z>()) == programCtrl.deviceList().size()))
    {
        errorHandler::handle(runTime::error::INCORRECT_NUMBER_OF_GPUS);
        return 0;
    }

    if ((mesh.nDevices<axis::X>() > 1) || (mesh.nDevices<axis::Y>() > 1))
    {
        errorHandler::handle(runTime::error::INVALID_DEVICE_DECOMPOSITION);
        return 0;
    }

    VelocitySet::print();
    Collision::print();

    // Allocate the arrays on the device
    const ScalarField rho("rho", mesh, programCtrl);
    const VectorField U("U", mesh, programCtrl);
    const SymmericTensorField Pi("Pi", mesh, programCtrl);

    programCtrl.configure<VelocitySet::smem_alloc_size(), PREFER_L1>(kernel::momentBasedLBM);

    const KernelLauncher momentBasedLBM(mesh, programCtrl, rho, U, Pi);

    ObjectRegistry runTimeObjects(mesh, programCtrl, momentBasedLBM.devPtrs());
    TurbulenceStatistics turbulenceStats(mesh, programCtrl, momentBasedLBM.devPtrs());

    programCtrl.allsync();

    if (runTime::program_status.load() == runTime::GOOD)
    {
        RunTimeIO IO(mesh, programCtrl, rho, U, Pi, runTimeObjects, turbulenceStats);

        // void *d_dotResult = nullptr;
        // void *d_phiNormSq = nullptr;
        // cudaGetSymbolAddress(&d_dotResult, dotProductResult);
        // cudaGetSymbolAddress(&d_phiNormSq, phiNormSqResult);

        // std::vector<highPrecision_t> dotProducts(programCtrl.nt() - programCtrl.latestTime());
        // std::vector<highPrecision_t> norms(programCtrl.nt() - programCtrl.latestTime());

        // const device::ptrCollection<3, scalar_t> ptrs = runTimeObjects.UMean(0);

        // const VectorField phi("phi", mesh, zeros<scalar_t, 3>(), programCtrl, true);

        // kernel::launch<UPrimeInitialisationKernel>(
        //     mesh,
        //     programCtrl.streams()[device::internalStreamID(0)],
        //     momentBasedLBM.devPtrs()[0], ptrs, phi.ptr(0));

        // const host::label_t nBlockSums = mesh.nBlocks<axis::X>() * mesh.nBlocks<axis::Y>() * mesh.nBlocks<axis::Z>();

        // const device::arrayBase<highPrecision_t> dotBlockSums(nBlockSums, mesh, programCtrl);
        // const device::arrayBase<highPrecision_t> normSqBlockSums(nBlockSums, mesh, programCtrl);

        // kernel::launch<dotProduct_stage1>(
        //     mesh,
        //     programCtrl.streams()[device::internalStreamID(0)],
        //     U.ptr(0),
        //     ptrs,
        //     phi.ptr(0),
        //     dotBlockSums.ptr(0),
        //     normSqBlockSums.ptr(0));
        // programCtrl.streams().synchronize(device::internalStreamID(0));
        // kernel::launch<dotProduct_stage2, 0, dim3{ReductionBlockSize, 1, 1}>(
        //     dim3{1, 1, 1},
        //     programCtrl.streams()[device::internalStreamID(0)],
        //     dotBlockSums.ptr(0),
        //     normSqBlockSums.ptr(0),
        //     static_cast<device::label_t>(nBlockSums));
        // programCtrl.streams().synchronize(device::internalStreamID(0));

        // kernel::launch<updatePODMode>(
        //     mesh,
        //     programCtrl.streams()[device::internalStreamID(0)],
        //     U.ptr(0),
        //     ptrs,
        //     phi.ptr(0),
        //     static_cast<highPrecision_t>(0));
        // programCtrl.streams().synchronize(device::internalStreamID(0));

        for (programCtrl.timeStep() = programCtrl.latestTime(); programCtrl.end(); programCtrl.timeStep()++)
        {
            // Do the run-time IO
            if (programCtrl.print(programCtrl.timeStep()))
            {
                std::cout << "Time: " << programCtrl.timeStep() << std::endl;
            }

            // Checkpoint
            if constexpr (BoundaryConditionCase::save())
            {
                if (programCtrl.save(programCtrl.timeStep()))
                {
                    IO.save<postProcess::LBMBin>();

                    // phi.template save<postProcess::LBMBin>(IO.buffer(), programCtrl.timeStep());
                }
            }

            // Main kernel launch
            momentBasedLBM.launch();

            // Evaluate the run-time function objects
            if constexpr (BoundaryConditionCase::save())
            {
                runTimeObjects.calculate();
                turbulenceStats.calculate();
            }

            // programCtrl.streams().synchronize(device::internalStreamID(0));

            // kernel::launch<dotProduct_stage1>(
            //     mesh, programCtrl.streams()[device::internalStreamID(0)], U.ptr(0), ptrs, phi.ptr(0),
            //     dotBlockSums.ptr(0), normSqBlockSums.ptr(0));

            // programCtrl.streams().synchronize(device::internalStreamID(0));

            // kernel::launch<dotProduct_stage2, 0, dim3{ReductionBlockSize, 1, 1}>(
            //     dim3{1, 1, 1}, programCtrl.streams()[device::internalStreamID(0)],
            //     dotBlockSums.ptr(0), normSqBlockSums.ptr(0),
            //     static_cast<device::label_t>(nBlockSums));

            // programCtrl.streams().synchronize(device::internalStreamID(0));

            // // cudaMemcpy(&dotProducts[programCtrl.timeStep() - programCtrl.latestTime()], d_dotResult, sizeof(highPrecision_t), cudaMemcpyDeviceToHost);
            // // cudaMemcpy(&norms[programCtrl.timeStep() - programCtrl.latestTime()], d_phiNormSq, sizeof(highPrecision_t), cudaMemcpyDeviceToHost);

            // // programCtrl.streams().synchronize(device::internalStreamID(0));

            // const highPrecision_t eta_i = static_cast<highPrecision_t>(static_cast<highPrecision_t>(1) / static_cast<highPrecision_t>(programCtrl.timeStep() - programCtrl.latestTime() + 1));

            // kernel::launch<updatePODMode>(
            //     mesh,
            //     programCtrl.streams()[device::internalStreamID(0)],
            //     U.ptr(0), ptrs, phi.ptr(0), eta_i);

            // programCtrl.streams().synchronize(device::internalStreamID(0));
        }

        programCtrl.allsync();

        // std::cout << "dotProduct history:" << std::endl;
        // for (std::size_t i = 0; i < dotProducts.size(); i++)
        // {
        //     std::cout << dotProducts[i] << std::endl;
        // }
        // std::cout << std::endl;

        // std::cout << "normSq history:" << std::endl;
        // for (std::size_t i = 0; i < norms.size(); i++)
        // {
        //     std::cout << norms[i] << std::endl;
        // }
    }

    return 0;
}

#endif