#pragma once

#include <grid.cuh>
#include <definitions.cuh>

// Solves Variable Coefficient Poisson's equation: div(a * grad(u)) = f

template <typename T>
__global__ void cuda_gauss_seidel_red_black_kernel(
    T *u, const T *f, const T *a, const int n, const T h, const int color, const int ix0 = 1,
    const int iy0 = 1, const int iz0 = 1, const int ixn = 1, const int iyn = 1, const int izn = 1) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (!inbounds(j, i, k, n, n, n, ix0, iy0, iz0, ixn, iyn, izn)) return;

        if ((i + j + k) % 2 != color) return;

        T hi2 = 1.0 / (h * h);
        T aw = 0.5 * (a[j + n * (i + n * k)] + a[j - 1 + n * (i + n * k)]);
        T ae = 0.5 * (a[j + n * (i + n * k)] + a[j + 1 + n * (i + n * k)]);
        T as = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i - 1 + n * k)]);
        T an = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i + 1 + n * k)]);
        T ab = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i + n * (k - 1))]);
        T af = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i + n * (k + 1))]);

        u[j + n * (i + n * k)] =
            (-f[j + n * (i + n * k)] +
             (ae * u[j + 1 + n * (i + n * k)] + aw * u[j - 1 + n * (i + n * k)] +
              an * u[j + n * (i + 1 + n * k)] + as * u[j + n * (i - 1 + n * k)] +
              af * u[j + n * (i + n * (k + 1))] + ab * u[j + n * (i + n * (k - 1))]) * hi2) /
            ((aw + ae + as + an + ab + af) * hi2);
}

template <typename T>
void cuda_gauss_seidel_red_black(T *u, const T *f, const T *a, const int n, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_gauss_seidel_red_black_kernel<T><<<blocks, threads>>>(u, f, a, n, h, 0);
        cuda_gauss_seidel_red_black_kernel<T><<<blocks, threads>>>(u, f, a, n, h, 1);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_poisson_residual_kernel(T *r, const T *u, const T *f, const T *a,
                                             const int n, const T h,
                                             const int ix0 = 1, const int iy0 = 1, const int iz0 = 1,
                                             const int ixn = 1, const int iyn = 1, const int izn = 1) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (!inbounds(j, i, k, n, n, n, ix0, iy0, iz0, ixn, iyn, izn)) return;

        T hi2 = 1.0 / (h * h);
        T aw = 0.5 * (a[j + n * (i + n * k)] + a[j - 1 + n * (i + n * k)]);
        T ae = 0.5 * (a[j + n * (i + n * k)] + a[j + 1 + n * (i + n * k)]);
        T as = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i - 1 + n * k)]);
        T an = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i + 1 + n * k)]);
        T ab = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i + n * (k - 1))]);
        T af = 0.5 * (a[j + n * (i + n * k)] + a[j + n * (i + n * (k + 1))]);

        r[j + n * (i + n * k)] =
            f[j + n * (i + n * k)] -
            (ae * (u[j + 1 + n * (i + n * k)] - u[j + n * (i + n * k)]) -
             aw * (u[j + n * (i + n * k)] - u[j - 1 + n * (i + n * k)]) +
             an * (u[j + n * (i + 1 + n * k)] - u[j + n * (i + n * k)]) -
             as * (u[j + n * (i + n * k)] - u[j + n * (i - 1 + n * k)]) +
             af * (u[j + n * (i + n * (k + 1))] - u[j + n * (i + n * k)]) -
             ab * (u[j + n * (i + n * k)] - u[j + n * (i + n * (k - 1))])) * hi2;
}

template <typename T>
__global__ void cuda_coefficients_kernel(T *a, const int n, const T h) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (j >= n || i >= n || k >= n) return;

        T x = j * h;
        T y = i * h;
        T z = k * h;
        a[j + n * (i + n * k)] = 1.0 + 0.1 * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y) * sin(2.0 * M_PI * z);
}

template <typename T>
void cuda_coefficients(T *a, const int n, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_coefficients_kernel<T><<<blocks, threads>>>(a, n, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_forcing_function_kernel(T *f, const T *a, const int n, const T h, const T modes = 1.0) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (j >= n || i >= n || k >= n) return;

	T s = 2.0 * M_PI * modes / (h * (n - 1));
        T x = j * h;
        T y = i * h;
        T z = k * h;
        
        T u = sin(s * x) * sin(s * y) * sin(s * z);
        T grad_u_x = s * cos(s * x) * sin(s * y) * sin(s * z);
        T grad_u_y = s * sin(s * x) * cos(s * y) * sin(s * z);
        T grad_u_z = s * sin(s * x) * sin(s * y) * cos(s * z);
        
        T grad_a_x = 0.1 * 2.0 * M_PI * cos(2.0 * M_PI * x) * cos(2.0 * M_PI * y) * sin(2.0 * M_PI * z);
        T grad_a_y = -0.1 * 2.0 * M_PI * sin(2.0 * M_PI * x) * sin(2.0 * M_PI * y) * sin(2.0 * M_PI * z);
        T grad_a_z = 0.1 * 2.0 * M_PI * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y) * cos(2.0 * M_PI * z);
        
        T laplace_u = -3.0 * s * s * u;
        T a_val = a[j + n * (i + n * k)];
        
        f[j + n * (i + n * k)] = (grad_a_x * grad_u_x + grad_a_y * grad_u_y + grad_a_z * grad_u_z) + a_val * laplace_u;
}

template <typename T>
void cuda_forcing_function(T *f, const T *a, const int n, const T h, const T modes = 1.0) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_forcing_function_kernel<T><<<blocks, threads>>>(f, a, n, h, modes);
        CUDACHECK(cudaGetLastError());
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
        u[j + n * (i + n * k)] = sin(s * j * h) * sin(s * i * h) * sin(s * k * h);
}

template <typename T>
void cuda_exact_solution(T *u, const int n, const T h, const T modes = 1.0) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_exact_solution_kernel<T><<<blocks, threads>>>(u, n, h, modes);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
void cuda_poisson_residual(T *r, const T *u, const T *f, const T *a, const int n, const T h) {
        dim3 threads(8, 8, 4);
        dim3 blocks((n - 1) / threads.x + 1, (n - 1) / threads.y + 1, (n - 1) / threads.z + 1);
        cuda_poisson_residual_kernel<T><<<blocks, threads>>>(r, u, f, a, n, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T>
__global__ void cuda_base_case_kernel(T *u, const T *f, const T *a, const T h) {
        T hi2 = 1.0 / (h * h);
        T aw = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[0 + 3 * (1 + 3 * 1)]);
        T ae = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[2 + 3 * (1 + 3 * 1)]);
        T as = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (0 + 3 * 1)]);
        T an = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (2 + 3 * 1)]);
        T ab = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (1 + 3 * 0)]);
        T af = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (1 + 3 * 2)]);
        u[1 + 3 * (1 + 3 * 1)] = -f[1 + 3 * (1 + 3 * 1)] / ((aw + ae + as + an + ab + af) * hi2);
}

template <typename T>
void cuda_base_case(T *u, const T *f, const T *a, const T h) {
        cuda_base_case_kernel<T><<<1, 1>>>(u, f, a, h);
        CUDACHECK(cudaGetLastError());
}

template <typename T, typename S>
void cuda_multigrid_v_cycle(const int l, S &smoother, T *u, T *f, T *a, T *r, T *v, T *w, T *al, const T h) {
        if (l == 1) {
                cuda_base_case(u, f, a, h);
                return;
        }

        int nu = (1 << l) + 1;
        int nv = (1 << (l - 1)) + 1;

        T *el = &v[multigrid_size(l-1)];
        T *rl = &w[multigrid_size(l-1)];
        T *ac = &al[multigrid_size(l-1)];

        smoother(u, f, a, nu, h);

        cuda_poisson_residual(r, u, f, a, nu, h);

        cuda_grid_restrict(rl, nv, nv, nv, r, nu, nu, nu, 0.0, 1.0);

        cuda_multigrid_v_cycle(l - 1, smoother, el, rl, ac, r, v, w, al, 2 * h);

        cuda_grid_prolongate(u, nu, nu, nu, el, nv, nv, nv, 1.0, 1.0);

        smoother(u, f, a, nu, h);
}

template <typename T>
__global__ void cuda_grid_restrict_coefficients_kernel(T *ac, const int nxc, const int nyc, const int nzc,
                                                       const T *af, const int nxf, const int nyf, const int nzf) {
        int j = threadIdx.x + blockDim.x * blockIdx.x;
        int i = threadIdx.y + blockDim.y * blockIdx.y;
        int k = threadIdx.z + blockDim.z * blockIdx.z;

        if (j >= nxc || i >= nyc || k >= nzc) return;

        ac[j + nxc * (i + nyc * k)] = af[2 * j + nxf * (2 * i + nyf * 2 * k)];
}

template <typename T>
void cuda_grid_restrict_coefficients(T *ac, const int nxc, const int nyc, const int nzc,
                                     const T *af, const int nxf, const int nyf, const int nzf) {
        dim3 threads(8, 8, 4);
        dim3 blocks((nxc - 1) / threads.x + 1, (nyc - 1) / threads.y + 1, (nzc - 1) / threads.z + 1);
        cuda_grid_restrict_coefficients_kernel<T><<<blocks, threads>>>(ac, nxc, nyc, nzc, af, nxf, nyf, nzf);
        CUDACHECK(cudaGetLastError());
}

template <typename F, typename P, typename T>
class CUDAMultigrid {
       private:
        T *v = 0, *w = 0, *r = 0, *al = 0;
        int l;
        size_t num_bytes = 0;
        F smoother;

       public:
        CUDAMultigrid() {}
        CUDAMultigrid(P &p) : l(p.l) {
                num_bytes = multigrid_size(l) * sizeof(T);
                CUDACHECK(cudaMalloc((void **)&v, num_bytes));
                CUDACHECK(cudaMalloc((void **)&w, num_bytes));
                CUDACHECK(cudaMalloc((void **)&al, num_bytes));
                int n = (1 << p.l) + 1;
                CUDACHECK(cudaMalloc((void **)&r, sizeof(T) * n * n * n));

                // Initialize coefficient hierarchy on device
                CUDACHECK(cudaMemcpy(al + multigrid_size(l) - (size_t)n*n*n, p.a, (size_t)n*n*n*sizeof(T), cudaMemcpyDeviceToDevice));
                for (int i = l; i > 0; --i) {
                        int ni = (1 << i) + 1;
                        int nic = (1 << (i - 1)) + 1;
                        T *af = al + multigrid_size(i) - (size_t)ni*ni*ni;
                        T *ac = al + multigrid_size(i-1) - (size_t)nic*nic*nic;
                        cuda_grid_restrict_coefficients(ac, nic, nic, nic, af, ni, ni, ni);
                }
        }

        void operator()(P &p) {
                CUDACHECK(cudaMemset(v, 0, num_bytes));
                CUDACHECK(cudaMemset(w, 0, num_bytes));
                cuda_multigrid_v_cycle<T, F>(l, smoother, p.u, p.f, p.a, r, v, w, al, p.h);
        }

        ~CUDAMultigrid(void) {
                if (v != nullptr) CUDACHECK(cudaFree(v));
                if (w != nullptr) CUDACHECK(cudaFree(w));
                if (r != nullptr) CUDACHECK(cudaFree(r));
                if (al != nullptr) CUDACHECK(cudaFree(al));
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
        void operator()(T *u, const T *f, const T *a, const int n, const T h) {
                cuda_gauss_seidel_red_black(u, f, a, n, h);
        }

        template <typename P>
        void operator()(P &p) {
                cuda_gauss_seidel_red_black(p.u, p.f, p.a, p.n, p.h);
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
        T *u, *f, *r, *a;
        size_t num_bytes;
        CUDANorm<normt, T> normfcn;

        CUDAPoisson(int l, T h, T modes) : l(l), h(h), modes(modes) {
                n = (1 << l) + 1;
                num_bytes = sizeof(T) * n * n * n;
                CUDACHECK(cudaMalloc((void **)&u, num_bytes));
                CUDACHECK(cudaMalloc((void **)&f, num_bytes));
                CUDACHECK(cudaMalloc((void **)&r, num_bytes));
                CUDACHECK(cudaMalloc((void **)&a, num_bytes));
                CUDACHECK(cudaMemset(u, 0, num_bytes));
                CUDACHECK(cudaMemset(f, 0, num_bytes));
                CUDACHECK(cudaMemset(r, 0, num_bytes));

                cuda_coefficients(a, n, h);
                cuda_forcing_function(f, a, n, h, modes);
        }

        void residual(void) { cuda_poisson_residual(r, u, f, a, n, h); }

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
                CUDACHECK(cudaFree(a));
        }
};
