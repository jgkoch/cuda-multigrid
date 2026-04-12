#include <stdio.h>
#include <grid.hpp>
#include <grid.cuh>
#include <assertions.hpp>
#include <definitions.cuh>


template <typename T>
int test_gridpoints(const int nx, const int ny, const int nz, const T h) {

        printf("Testing grid points generation with nx = %d ny = %d nz = %d and h = %f \n", nx, ny, nz, h);
        size_t num_bytes = (size_t)nx * ny * nz * sizeof(T);
        T *x = (T*)malloc(num_bytes);

        grid_x(x, nx, ny, nz, h);
        approx(x[0], 0.0);
        approx(x[1], h);
        approx(x[nx-1], h * (nx - 1));
        approx(x[nx * ny * nz - 1], h * (nx - 1));

        grid_y(x, nx, ny, nz, h);
        approx(x[0], 0.0);
        approx(x[nx], h);
        approx(x[nx * ny * nz - 1], h * (ny - 1));

        grid_z(x, nx, ny, nz, h);
        approx(x[0], 0.0);
        approx(x[nx * ny], h);
        approx(x[nx * ny * nz - 1], h * (nz - 1));

        free(x);
        return test_report();
}

template <typename T>
int test_gridnorm(const int nx, const int ny, const int nz) {
        T hx = 1.0 / (nx - 1);
        T hy = 1.0 / (ny - 1);
        T hz = 1.0 / (nz - 1);
        printf(
            "Testing L1 and L2 norm on grid with nx = %d ny = %d nz = %d and hx = %f hy = %f hz = %f "
            "\n",
            nx, ny, nz, hx, hy, hz);
        size_t num_bytes = (size_t)nx * ny * nz * sizeof(T);
        T *x = (T*)malloc(num_bytes);

        for (size_t i = 0; i < (size_t)nx * ny * nz; ++i)
                x[i] = 1.0;

        T norm = grid_l1norm(x, nx, ny, nz, hx, hy, hz, 0, 0, 0, 0, 0, 0);
        approx(norm, (double)nx * ny * nz * hx * hy * hz);
        
        norm = grid_l1norm(x, nx, ny, nz, hx, hy, hz, 1, 0, 0, 0, 0, 0);
        approx(norm, (double)(nx - 1) * ny * nz * hx * hy * hz);

        norm = grid_l2norm(x, nx, ny, nz, hx, hy, hz, 0, 0, 0, 0, 0, 0);
        approx(norm, (double)nx * ny * nz * hx * hy * hz);
        
        free(x);
        return test_report();
}

template <typename T>
int cuda_test_gridnorm(const int nx, const int ny, const int nz) {
        T hx = 1.0 / (nx - 1);
        T hy = 1.0 / (ny - 1);
        T hz = 1.0 / (nz - 1);
        printf(
            "CUDA Testing L1 and L2 norm on grid with nx = %d ny = %d nz = %d and hx = %f hy = %f hz = %f "
            "\n",
            nx, ny, nz, hx, hy, hz);
        size_t num_bytes = (size_t)nx * ny * nz * sizeof(T);
        T *x = (T*)malloc(num_bytes);

        for (size_t i = 0; i < (size_t)nx * ny * nz; ++i)
                x[i] = 1.0;

        T *d_x;
        CUDACHECK(cudaMalloc((void**)&d_x, num_bytes));
        CUDACHECK(cudaMemcpy(d_x, x, num_bytes, cudaMemcpyHostToDevice));

        CUDANorm<L1NORM, T> l1norm;
        T norm = l1norm(d_x, nx, ny, nz, hx, hy, hz);
        approx(norm, (double)nx * ny * nz * hx * hy * hz);

        CUDANorm<L2NORM, T> l2norm;
        norm = l2norm(d_x, nx, ny, nz, hx, hy, hz);
        approx(norm, (double)nx * ny * nz * hx * hy * hz);
        
        CUDACHECK(cudaFree(d_x));
        free(x);
        return test_report();
}

template <typename T>
int cuda_test_gridpoints(const int nx, const int ny, const int nz, const T h) {

        printf("CUDA Testing grid points generation with nx = %d ny = %d nz = %d and h = %f \n", nx, ny, nz, h);
        size_t num_bytes = (size_t)nx * ny * nz * sizeof(T);
        T *d_x, *x;
        CUDACHECK(cudaMalloc((void**)&d_x, num_bytes));
        x = (T*)malloc(num_bytes);

        cuda_grid_x(d_x, nx, ny, nz, h);
        CUDACHECK(cudaMemcpy(x, d_x, num_bytes, cudaMemcpyDeviceToHost));
        approx(x[0], 0.0);
        approx(x[1], h);
        approx(x[nx-1], h * (nx - 1));

        cuda_grid_y(d_x, nx, ny, nz, h);
        CUDACHECK(cudaMemcpy(x, d_x, num_bytes, cudaMemcpyDeviceToHost));
        approx(x[0], 0.0);
        approx(x[nx], h);

        cuda_grid_z(d_x, nx, ny, nz, h);
        CUDACHECK(cudaMemcpy(x, d_x, num_bytes, cudaMemcpyDeviceToHost));
        approx(x[0], 0.0);
        approx(x[nx * ny], h);

        free(x);
        CUDACHECK(cudaFree(d_x));
        return test_report();
}

template <typename T>
void restriction(const char *axis, const T *xc, T *yc, T *zc, const int nxc,
                 const int nyc, const int nzc, const T hc, const T *xf, const int nxf, const int nyf, const int nzf, const T hf) {
        grid_restrict(yc, nxc, nyc, nzc, xf, nxf, nyf, nzf);
        grid_subtract(zc, xc, yc, nxc, nyc, nzc);

        T l1_err = grid_l1norm(zc, nxc, nyc, nzc, hc, hc, hc, 1, 1, 1, 1, 1, 1);
        T l2_err = grid_l2norm(zc, nxc, nyc, nzc, hc, hc, hc, 1, 1, 1, 1, 1, 1);

        approx(l1_err, 0.0);
        approx(l2_err, 0.0);

        printf("Restriction in %s l1-error: %g, l2-error: %g \n", axis, l1_err, l2_err);
}


template <typename T>
void prolongation(const char *axis, const T *xf, T *yf, T *zf, const int nxf,
                 const int nyf, const int nzf, const T hf, const T *xc, const int nxc, const int nyc, const int nzc, const T hc) {
        grid_prolongate(yf, nxf, nyf, nzf, xc, nxc, nyc, nzc);
        grid_subtract(zf, xf, yf, nxf, nyf, nzf);

        T l1_err = grid_l1norm(zf, nxf, nyf, nzf, hf, hf, hf);
        T l2_err = grid_l2norm(zf, nxf, nyf, nzf, hf, hf, hf);

        approx(l1_err, 0.0);
        approx(l2_err, 0.0);

        printf("Prolongation in %s l1-error: %g, l2-error: %g \n", axis, l1_err, l2_err);
}

template <typename T>
int test_restriction_prolongation(const int nxc, const int nyc, const int nzc, const T hc) {

        T hf = 0.5 * hc;
        int nxf = 2 * (nxc - 1) + 1;
        int nyf = 2 * (nyc - 1) + 1;
        int nzf = 2 * (nzc - 1) + 1;

        size_t num_bytesf = (size_t)sizeof(T) * nxf * nyf * nzf;
        size_t num_bytesc = (size_t)sizeof(T) * nxc * nyc * nzc;

        T *xf = (T*)malloc(num_bytesf);
        T *yf = (T*)malloc(num_bytesf);
        T *zf = (T*)malloc(num_bytesf);
        T *xc = (T*)malloc(num_bytesc);
        T *yc = (T*)malloc(num_bytesc);
        T *zc = (T*)malloc(num_bytesc);

        grid_x(xf, nxf, nyf, nzf, hf);
        grid_x(xc, nxc, nyc, nzc, hc);
        restriction("x", xc, yc, zc, nxc, nyc, nzc, hc, xf, nxf, nyf, nzf, hf);
        prolongation("x", xf, yf, zf, nxf, nyf, nzf, hf, xc, nxc, nyc, nzc, hc);

        grid_y(xf, nxf, nyf, nzf, hf);
        grid_y(xc, nxc, nyc, nzc, hc);
        restriction("y", xc, yc, zc, nxc, nyc, nzc, hc, xf, nxf, nyf, nzf, hf);
        prolongation("y", xf, yf, zf, nxf, nyf, nzf, hf, xc, nxc, nyc, nzc, hc);

        grid_z(xf, nxf, nyf, nzf, hf);
        grid_z(xc, nxc, nyc, nzc, hc);
        restriction("z", xc, yc, zc, nxc, nyc, nzc, hc, xf, nxf, nyf, nzf, hf);
        prolongation("z", xf, yf, zf, nxf, nyf, nzf, hf, xc, nxc, nyc, nzc, hc);

        free(xf); free(yf); free(zf);
        free(xc); free(yc); free(zc);

        return test_report();
}

template <typename T>
void cuda_restriction(const char *axis, const T *xc, T *yc, T *zc, const int nxc,
                 const int nyc, const int nzc, const T hc, const T *xf, const int nxf, const int nyf, const int nzf, const T hf) {

        size_t num_bytes = (size_t)sizeof(T) * nxc * nyc * nzc;
        cuda_grid_restrict(yc, nxc, nyc, nzc, xf, nxf, nyf, nzf);
        cuda_grid_subtract(zc, xc, yc, nxc, nyc, nzc);

        T *hzc = (T*)malloc(num_bytes);
        CUDACHECK(cudaMemcpy(hzc, zc, num_bytes, cudaMemcpyDeviceToHost));

        T l1_err = grid_l1norm(hzc, nxc, nyc, nzc, hc, hc, hc, 1, 1, 1, 1, 1, 1);
        T l2_err = grid_l2norm(hzc, nxc, nyc, nzc, hc, hc, hc, 1, 1, 1, 1, 1, 1);

        approx(l1_err, 0.0);
        approx(l2_err, 0.0);

        printf("CUDA Restriction in %s l1-error: %g, l2-error: %g \n", axis, l1_err, l2_err);
        free(hzc);
}

template <typename T>
void cuda_prolongation(const char *axis, const T *xf, T *yf, T *zf, const int nxf,
                 const int nyf, const int nzf, const T hf, const T *xc, const int nxc, const int nyc, const int nzc, const T hc) {

        size_t num_bytes = (size_t)sizeof(T) * nxf * nyf * nzf;
        cuda_grid_prolongate(yf, nxf, nyf, nzf, xc, nxc, nyc, nzc);
        cuda_grid_subtract(zf, xf, yf, nxf, nyf, nzf);

        T *hzf = (T*)malloc(num_bytes);
        CUDACHECK(cudaMemcpy(hzf, zf, num_bytes, cudaMemcpyDeviceToHost));

        T l1_err = grid_l1norm(hzf, nxf, nyf, nzf, hf, hf, hf, 1, 1, 1, 1, 1, 1);
        T l2_err = grid_l2norm(hzf, nxf, nyf, nzf, hf, hf, hf, 1, 1, 1, 1, 1, 1);

        approx(l1_err, 0.0);
        approx(l2_err, 0.0);

        printf("CUDA Prolongation in %s l1-error: %g, l2-error: %g \n", axis, l1_err, l2_err);
        free(hzf);
}

template <typename T>
int cuda_test_restriction_prolongation(const int nxc, const int nyc, const int nzc, const T hc) {
        T hf = 0.5 * hc;
        int nxf = 2 * (nxc - 1) + 1;
        int nyf = 2 * (nyc - 1) + 1;
        int nzf = 2 * (nzc - 1) + 1;

        size_t num_bytesf = (size_t)sizeof(T) * nxf * nyf * nzf;
        size_t num_bytesc = (size_t)sizeof(T) * nxc * nyc * nzc;

        T *xf, *yf, *zf, *xc, *yc, *zc;
        CUDACHECK(cudaMalloc((void**)&xf, num_bytesf));
        CUDACHECK(cudaMalloc((void**)&yf, num_bytesf));
        CUDACHECK(cudaMalloc((void**)&zf, num_bytesf));
        CUDACHECK(cudaMalloc((void**)&xc, num_bytesc));
        CUDACHECK(cudaMalloc((void**)&yc, num_bytesc));
        CUDACHECK(cudaMalloc((void**)&zc, num_bytesc));

        cuda_grid_x(xf, nxf, nyf, nzf, hf);
        cuda_grid_x(xc, nxc, nyc, nzc, hc);
        cuda_restriction("x", xc, yc, zc, nxc, nyc, nzc, hc, xf, nxf, nyf, nzf, hf);
        cuda_prolongation("x", xf, yf, zf, nxf, nyf, nzf, hf, xc, nxc, nyc, nzc, hc);

        cuda_grid_y(xf, nxf, nyf, nzf, hf);
        cuda_grid_y(xc, nxc, nyc, nzc, hc);
        cuda_restriction("y", xc, yc, zc, nxc, nyc, nzc, hc, xf, nxf, nyf, nzf, hf);
        cuda_prolongation("y", xf, yf, zf, nxf, nyf, nzf, hf, xc, nxc, nyc, nzc, hc);

        cuda_grid_z(xf, nxf, nyf, nzf, hf);
        cuda_grid_z(xc, nxc, nyc, nzc, hc);
        cuda_restriction("z", xc, yc, zc, nxc, nyc, nzc, hc, xf, nxf, nyf, nzf, hf);
        cuda_prolongation("z", xf, yf, zf, nxf, nyf, nzf, hf, xc, nxc, nyc, nzc, hc);

        CUDACHECK(cudaFree(xf)); CUDACHECK(cudaFree(yf)); CUDACHECK(cudaFree(zf));
        CUDACHECK(cudaFree(xc)); CUDACHECK(cudaFree(yc)); CUDACHECK(cudaFree(zc));

        return test_report();
}

int main(int argc, char **argv) {

        int err = 0;
        {
                int nx = 10, ny = 10, nz = 10;
                double h = 1.0;
                err |= test_gridpoints(nx, ny, nz, h);
                err |= cuda_test_gridpoints(nx, ny, nz, h);
        }

        {
                int nx = 11, ny = 11, nz = 11;
                err |= test_gridnorm<double>(nx, ny, nz);
                err |= cuda_test_gridnorm<double>(nx, ny, nz);
        }

        {
                int nxc = 4, nyc = 4, nzc = 4;
                double hf = 0.3;
                err |= test_restriction_prolongation(nxc, nyc, nzc, hf);
                err |= cuda_test_restriction_prolongation(nxc, nyc, nzc, hf);
        }

        return err;

}

