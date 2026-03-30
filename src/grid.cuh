#pragma once
#include <definitions.cuh>

enum norm_type {L1NORM, L2NORM};

__host__ __device__ __inline__ bool inbounds(const int ix, const int iy, const int iz,
                                             const int nx, const int ny, const int nz,
                                             const int ix0, const int iy0, const int iz0,
                                             const int ixn, const int iyn, const int izn) {
        if (ix < ix0 || iy < iy0 || iz < iz0) return false;
        if (ix > nx - 1 - ixn || iy > ny - 1 - iyn || iz > nz - 1 - izn) return false;
        return true;
}

template <typename T>
__global__ void cuda_grid_x_kernel(T *x, const int nx, const int ny, const int nz, const T h) {
        int ix = threadIdx.x + blockDim.x * blockIdx.x;
        int iy = threadIdx.y + blockDim.y * blockIdx.y;
        int iz = threadIdx.z + blockDim.z * blockIdx.z;

        if (ix >= nx || iy >= ny || iz >= nz) return;

        x[ix + nx * (iy + ny * iz)] = ix * h;
}

template <typename T>
void cuda_grid_x(T *x, const int nx, const int ny, const int nz, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((nx - 1) / threads.x + 1, (ny - 1) / threads.y + 1, (nz - 1) / threads.z + 1);
        cuda_grid_x_kernel<T><<<blocks, threads>>>(x, nx, ny, nz, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_grid_y_kernel(T *x, const int nx, const int ny, const int nz, const T h) {
        int ix = threadIdx.x + blockDim.x * blockIdx.x;
        int iy = threadIdx.y + blockDim.y * blockIdx.y;
        int iz = threadIdx.z + blockDim.z * blockIdx.z;

        if (ix >= nx || iy >= ny || iz >= nz) return;

        x[ix + nx * (iy + ny * iz)] = iy * h;
}

template <typename T>
void cuda_grid_y(T *x, const int nx, const int ny, const int nz, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((nx - 1) / threads.x + 1, (ny - 1) / threads.y + 1, (nz - 1) / threads.z + 1);
        cuda_grid_y_kernel<T><<<blocks, threads>>>(x, nx, ny, nz, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_grid_z_kernel(T *x, const int nx, const int ny, const int nz, const T h) {
        int ix = threadIdx.x + blockDim.x * blockIdx.x;
        int iy = threadIdx.y + blockDim.y * blockIdx.y;
        int iz = threadIdx.z + blockDim.z * blockIdx.z;

        if (ix >= nx || iy >= ny || iz >= nz) return;

        x[ix + nx * (iy + ny * iz)] = iz * h;
}

template <typename T>
void cuda_grid_z(T *x, const int nx, const int ny, const int nz, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((nx - 1) / threads.x + 1, (ny - 1) / threads.y + 1, (nz - 1) / threads.z + 1);
        cuda_grid_z_kernel<T><<<blocks, threads>>>(x, nx, ny, nz, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_grid_restrict_kernel(T *yc, const int nxc, const int nyc, const int nzc,
                                          const T *xf, const int nxf, const int nyf, const int nzf,
                                          const T a = 0.0, const T b = 1.0,
                                          const int ix0 = 1, const int iy0 = 1, const int iz0 = 1,
                                          const int ixn = 1, const int iyn = 1, const int izn = 1) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        const T c0 = 0.25;
        const T c1 = 0.5;

        if (!inbounds(j, i, k, nxc, nyc, nzc, ix0, iy0, iz0, ixn, iyn, izn)) return;

        T sum = 0;
        for (int dk = -1; dk <= 1; ++dk) {
                T wk = (dk == 0) ? c1 : c0;
                for (int di = -1; di <= 1; ++di) {
                        T wi = (di == 0) ? c1 : c0;
                        for (int dj = -1; dj <= 1; ++dj) {
                                T wj = (dj == 0) ? c1 : c0;
                                sum += wk * wi * wj * xf[(2 * j + dj) + nxf * ((2 * i + di) + nyf * (2 * k + dk))];
                        }
                }
        }

        yc[j + nxc * (i + nyc * k)] = a * yc[j + nxc * (i + nyc * k)] + b * sum;
}

template <typename T>
void cuda_grid_restrict(T *yc, const int nxc, const int nyc, const int nzc,
                        const T *xf, const int nxf, const int nyf, const int nzf,
                        const T a = 0.0, const T b = 1.0,
                        const int ix0 = 1, const int iy0 = 1, const int iz0 = 1,
                        const int ixn = 1, const int iyn = 1, const int izn = 1) {
        assert(nxf == 2 * (nxc - 1) + 1);
        dim3 threads(8, 8, 4);
        dim3 blocks((nxc - 1) / threads.x + 1, (nyc - 1) / threads.y + 1, (nzc - 1) / threads.z + 1);
        cuda_grid_restrict_kernel<T><<<blocks, threads>>>(yc, nxc, nyc, nzc, xf, nxf, nyf, nzf, a, b, ix0, iy0, iz0, ixn, iyn, izn);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_grid_prolongate_kernel(T *yf, const int nxf, const int nyf, const int nzf,
                                            const T *xc, const int nxc, const int nyc, const int nzc,
                                            const T a = 0.0, const T b = 1.0,
                                            const int bx = 0, const int by = 0, const int bz = 0,
                                            const int ex = 0, const int ey = 0, const int ez = 0) {
        int jf = threadIdx.x + blockDim.x * blockIdx.x;
        int if_ = threadIdx.y + blockDim.y * blockIdx.y;
        int kf = threadIdx.z + blockDim.z * blockIdx.z;

        if (jf >= nxf || if_ >= nyf || kf >= nzf) return;
        // Optional: Check boundary constraints if passed via bx, by, bz etc.

        int jc = jf / 2;
        int ic = if_ / 2;
        int kc = kf / 2;

        T sum = 0;
        for (int dk = 0; dk <= (kf % 2); ++dk) {
                T wk = (kf % 2 == 0) ? 1.0 : 0.5;
                for (int di = 0; di <= (if_ % 2); ++di) {
                        T wi = (if_ % 2 == 0) ? 1.0 : 0.5;
                        for (int dj = 0; dj <= (jf % 2); ++dj) {
                                T wj = (jf % 2 == 0) ? 1.0 : 0.5;
                                sum += wk * wi * wj * xc[(jc + dj) + nxc * ((ic + di) + nyc * (kc + dk))];
                        }
                }
        }
        yf[jf + nxf * (if_ + nyf * kf)] = a * yf[jf + nxf * (if_ + nyf * kf)] + b * sum;
}

template <typename T>
void cuda_grid_prolongate(T *yf, const int nxf, const int nyf, const int nzf,
                          const T *xc, const int nxc, const int nyc, const int nzc,
                          const T a = 0.0, const T b = 1.0,
                          const int bx = 0, const int by = 0, const int bz = 0,
                          const int ex = 0, const int ey = 0, const int ez = 0) {
        assert(nxf == 2 * (nxc - 1) + 1);
        dim3 threads(8, 8, 4);
        dim3 blocks((nxf - 1) / threads.x + 1, (nyf - 1) / threads.y + 1, (nzf - 1) / threads.z + 1);
        cuda_grid_prolongate_kernel<T><<<blocks, threads>>>(yf, nxf, nyf, nzf, xc, nxc, nyc, nzc, a, b, bx, by, bz, ex, ey, ez);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_grid_subtract_kernel(T *z, const T *x, const T *y, const int nx, const int ny, const int nz,
                                          const int ix0 = 0, const int iy0 = 0, const int iz0 = 0,
                                          const int ixn = 0, const int iyn = 0, const int izn = 0) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (!inbounds(j, i, k, nx, ny, nz, ix0, iy0, iz0, ixn, iyn, izn)) return;
        z[j + nx * (i + ny * k)] = x[j + nx * (i + ny * k)] - y[j + nx * (i + ny * k)];
}

template <typename T>
void cuda_grid_subtract(T *z, const T *x, const T *y, const int nx, const int ny, const int nz,
                        const int i0 = 0, const int j0 = 0, const int k0 = 0,
                        const int in = 0, const int jn = 0, const int kn = 0) {
        dim3 threads(8, 8, 4);
        dim3 blocks((nx - 1) / threads.x + 1, (ny - 1) / threads.y + 1, (nz - 1) / threads.z + 1);
        cuda_grid_subtract_kernel<T><<<blocks, threads>>>(z, x, y, nx, ny, nz, i0, j0, k0, in, jn, kn);
        CUDACHECK(cudaGetLastError());
}

template <enum norm_type norm, typename T = double>
__global__ void norm_kernel(T *temp, const T *u, const int N) {
        const int warpSize = 32;
        int numThreads = blockDim.x;
        int numValuesPerBlockPerThread = (N - 1) / gridDim.x / numThreads + 1;
        int numValuesPerBlock = numValuesPerBlockPerThread * numThreads;
        int idx = threadIdx.x + blockIdx.x * numValuesPerBlock;
        int warpID = threadIdx.x / warpSize;
        int lane = threadIdx.x % warpSize;
        int numWarps = numThreads / warpSize;

        double partialSum = 0.0;
        __shared__ T sPartialSum[1024];
        int end = idx + numValuesPerBlock;
        int iEnd = end > N ? N : end;

        for (int i = idx; i < iEnd; i += numThreads) {
                switch (norm) {
                        case L1NORM:
                                partialSum += fabs(u[i]);
                                break;
                        case L2NORM:
                                partialSum += u[i] * u[i];
                                break;
                }
        }

        T val = partialSum;
        for (int i = 16; i > 0; i /= 2)
                val += __shfl_down_sync(0xffffffff, val, i);

        if (lane == 0) sPartialSum[warpID] = val;

        __syncthreads();

        if (lane == 0 && warpID == 0) {
                double blockSum = 0.0;
                for (int i = 0; i < numWarps; ++i) {
                        blockSum += sPartialSum[i];
                }
                atomicAdd(temp, (T)blockSum);
        }
}

template <enum norm_type norm, typename T = double>
T norm_H(T *tmp, const T *u, const int n, const int device = 0) {
        T out[1] = {0.0};
        cudaMemset(tmp, 0, sizeof(T));

        int numSM = 0;
        const int threads = 128;
        cudaDeviceGetAttribute(&numSM, cudaDevAttrMultiProcessorCount, device);
        norm_kernel<norm><<<numSM, threads>>>(tmp, u, n);
        CUDACHECK(cudaGetLastError());
        cudaMemcpy(out, tmp, sizeof(T), cudaMemcpyDeviceToHost);
        CUDACHECK(cudaGetLastError());

        return out[0];
}

template <enum norm_type norm, typename T = double>
class CUDANorm {
       private:
        T *sum;

       public:
        CUDANorm() { CUDACHECK(cudaMalloc((void **)&sum, sizeof(T))); }

        T operator()(const T *u, const int nx, const int ny, const int nz,
                     const T hx, const T hy, const T hz, const int device = 0) {
                CUDACHECK(cudaMemset(sum, 0, sizeof(T)));
                return norm_H<norm>(sum, u, nx * ny * nz) * hx * hy * hz;
        }

        ~CUDANorm() { CUDACHECK(cudaFree(sum)); }
};

