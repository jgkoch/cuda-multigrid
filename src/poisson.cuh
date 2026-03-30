#pragma once

#include <grid.cuh>
#include <definitions.cuh>

template <typename T>
__global__ void cuda_gauss_seidel_red_black_kernel(
    T *u, const T *f, const int n, const T h, const int color, const int ix0 = 1,
    const int iy0 = 1, const int iz0 = 1, const int ixn = 1, const int iyn = 1, const int izn = 1) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (!inbounds(j, i, k, n, n, n, ix0, iy0, iz0, ixn, iyn, izn)) return;

        if ((i + j + k) % 2 != color) return;

        T h2 = h * h;
        u[j + n * (i + n * k)] =
            1.0 / 6.0 * (
                    - h2 * f[j + n * (i + n * k)]
                    + u[j + 1 + n * (i + n * k)] + u[j - 1 + n * (i + n * k)]
                    + u[j + n * (i + 1 + n * k)] + u[j + n * (i - 1 + n * k)]
                    + u[j + n * (i + n * (k + 1))] + u[j + n * (i + n * (k - 1))]);
}

template <typename T>
void cuda_gauss_seidel_red_black(T *u, const T *f, const int n, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_gauss_seidel_red_black_kernel<T><<<blocks, threads>>>(u, f, n, h, 0);
        cuda_gauss_seidel_red_black_kernel<T><<<blocks, threads>>>(u, f, n, h, 1);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_poisson_residual_kernel(T *r, const T *u, const T *f,
                                             const int n, const T h,
                                             const int ix0 = 1, const int iy0 = 1, const int iz0 = 1,
                                             const int ixn = 1, const int iyn = 1, const int izn = 1) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (!inbounds(j, i, k, n, n, n, ix0, iy0, iz0, ixn, iyn, izn)) return;

        T hi2 = 1.0 / (h * h);
        r[j + n * (i + n * k)] =
            f[j + n * (i + n * k)] -
            (u[j + 1 + n * (i + n * k)] + u[j - 1 + n * (i + n * k)] +
             u[j + n * (i + 1 + n * k)] + u[j + n * (i - 1 + n * k)] +
             u[j + n * (i + n * (k + 1))] + u[j + n * (i + n * (k - 1))] -
             6.0 * u[j + n * (i + n * k)]) *
                hi2;
}

template <typename T>
__global__ void cuda_exact_solution_kernel(T *u, const int n, const T h, const T modes = 1.0,
                                           const int bx = 0, const int by = 0, const int bz = 0,
                                           const int ex = 0, const int ey = 0, const int ez = 0) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;
        if (!inbounds(j, i, k, n, n, n, bx, by, bz, ex, ey, ez)) return;

        T s = 2.0 * M_PI * modes / (h * (n - 1));
        u[j + n * (i + n * k)] = sin(s * h * j) * sin(s * h * i) * sin(s * h * k);
}

template <typename T>
void cuda_exact_solution(T *u, const int n, const T h, const T modes = 1.0) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_exact_solution_kernel<T><<<blocks, threads>>>(u, n, h, modes);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
void cuda_poisson_residual(T *r, const T *u, const T *f, const int n, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_poisson_residual_kernel<T><<<blocks, threads>>>(r, u, f, n, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_base_case_kernel(T *u, const T *f, const T h) {
        u[1 + 3 * (1 + 3 * 1)] = -1.0 / 6.0 * f[1 + 3 * (1 + 3 * 1)] * h * h;
}

template <typename T>
void cuda_base_case(T *u, const T *f, const T h) {
        cuda_base_case_kernel<T><<<1, 1>>>(u, f, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T, typename S>
void cuda_multigrid_v_cycle(const int l, S &smoother, T *u, T *f, T *r, T *v, T *w, const T h) {
        if (l == 1) {
                cuda_base_case(u, f, h);
                return;
        }

        int nu = (1 << l) + 1;
        int nv = (1 << (l - 1)) + 1;

        T *el = &v[multigrid_size(l-1)];
        T *rl = &w[multigrid_size(l-1)];

        smoother(u, f, nu, h);

        cuda_poisson_residual(r, u, f, nu, h);

        cuda_grid_restrict(rl, nv, nv, nv, r, nu, nu, nu, 0.0, 1.0);

        cuda_multigrid_v_cycle(l - 1, smoother, el, rl, r, v, w, 2 * h);

        cuda_grid_prolongate(u, nu, nu, nu, el, nv, nv, nv, 1.0, 1.0);

        smoother(u, f, nu, h);
}

template <typename F, typename P, typename T>
class CUDAMultigrid {
       private:
        T *v = 0, *w = 0, *r = 0;
        int l;
        size_t num_bytes = 0;
        F smoother;

       public:
        CUDAMultigrid() {}
        CUDAMultigrid(P &p) : l(p.l) {
                num_bytes = multigrid_size(l) * sizeof(T);
                CUDACHECK(cudaMalloc((void **)&v, num_bytes));
                CUDACHECK(cudaMalloc((void **)&w, num_bytes));
                int n = (1 << p.l) + 1;
                CUDACHECK(cudaMalloc((void **)&r, sizeof(T) * n * n * n));
        }

        void operator()(P &p) {
                CUDACHECK(cudaMemset(v, 0, num_bytes));
                CUDACHECK(cudaMemset(w, 0, num_bytes));
                cuda_multigrid_v_cycle<T, F>(l, smoother, p.u, p.f, r, v, w, p.h);
        }

        ~CUDAMultigrid(void) {
                if (v != nullptr) CUDACHECK(cudaFree(v));
                if (w != nullptr) CUDACHECK(cudaFree(w));
                if (r != nullptr) CUDACHECK(cudaFree(r));
        }

        const char *name() {
                static char name[2048];
                sprintf(name, "CUDA Multi-Grid<%s>", smoother.name());
                return name;
        }
};

class CUDAGaussSeidelRedBlack {
       public:
        CUDAGaussSeidelRedBlack() {}
        template <typename P>
        CUDAGaussSeidelRedBlack(P &p) {}

        template <typename T>
        void operator()(T *u, const T *f, const int n, const T h) {
                cuda_gauss_seidel_red_black(u, f, n, h);
        }

        template <typename P>
        void operator()(P &p) {
                cuda_gauss_seidel_red_black(p.u, p.f, p.n, p.h);
        }
        const char *name() { return "CUDA Gauss-Seidel (red-black)"; }
};

template <enum norm_type normt = L1NORM, typename T = double>
class CUDAPoisson {
       public:
        int n;
        int l;
        T h;
        T modes;
        T *u, *f, *r;
        size_t num_bytes;
        CUDANorm<normt, T> normfcn;

        CUDAPoisson(int l, T h, T modes) : l(l), h(h), modes(modes) {
                n = (1 << l) + 1;
                num_bytes = sizeof(T) * n * n * n;
                CUDACHECK(cudaMalloc((void **)&u, num_bytes));
                CUDACHECK(cudaMalloc((void **)&f, num_bytes));
                CUDACHECK(cudaMalloc((void **)&r, num_bytes));
                CUDACHECK(cudaMemset(u, 0, num_bytes));
                CUDACHECK(cudaMemset(f, 0, num_bytes));
                CUDACHECK(cudaMemset(r, 0, num_bytes));

                T *hf = (T *)malloc(num_bytes);
                forcing_function(hf, n, h, modes);
                CUDACHECK(cudaMemcpy(f, hf, num_bytes, cudaMemcpyHostToDevice));

                free(hf);
        }

        void residual(void) { cuda_poisson_residual(r, u, f, n, h); }

        T error(void) {
                T *v;
                CUDACHECK(cudaMalloc((void **)&v, num_bytes));
                CUDACHECK(cudaMemset(v, 0, num_bytes));
                cuda_exact_solution(v, n, h, modes);
                cuda_grid_subtract(r, u, v, n, n, n);
                T err = normfcn(r, n, n, n, h, h, h);
                CUDACHECK(cudaFree(v));
                return err;
        }

        T norm(void) {
                T r_norm = normfcn(r, n, n, n, h, h, h);
                return r_norm;
        }

        ~CUDAPoisson() {
                CUDACHECK(cudaFree(u));
                CUDACHECK(cudaFree(f));
                CUDACHECK(cudaFree(r));
        }
};

