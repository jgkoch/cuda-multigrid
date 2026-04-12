#pragma once
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

template <typename T>
void grid_x(T *x, const int nx, const int ny, const int nz, const T h) {
        for (int k = 0; k < nz; ++k) {
                for (int i = 0; i < ny; ++i) {
                        for (int j = 0; j < nx; ++j) {
                                x[j + nx * (i + ny * k)] = j * h;
                        }
                }
        }
}

template <typename T>
void grid_y(T *y, const int nx, const int ny, const int nz, const T h) {
        for (int k = 0; k < nz; ++k) {
                for (int i = 0; i < ny; ++i) {
                        for (int j = 0; j < nx; ++j) {
                                y[j + nx * (i + ny * k)] = i * h;
                        }
                }
        }
}

template <typename T>
void grid_z(T *z, const int nx, const int ny, const int nz, const T h) {
        for (int k = 0; k < nz; ++k) {
                for (int i = 0; i < ny; ++i) {
                        for (int j = 0; j < nx; ++j) {
                                z[j + nx * (i + ny * k)] = k * h;
                        }
                }
        }
}

template <typename T>
void grid_restrict(T *yc, const int nxc, const int nyc, const int nzc,
                   const T *xf, const int nxf, const int nyf, const int nzf,
                   const T a = 0.0, const T b = 1.0) {
        assert(nxf == 2 * (nxc - 1) + 1);
        assert(nyf == 2 * (nyc - 1) + 1);
        assert(nzf == 2 * (nzc - 1) + 1);
        const T c0 = 0.25;
        const T c1 = 0.5;

        for (int k = 1; k < nzc - 1; ++k) {
                for (int i = 1; i < nyc - 1; ++i) {
                        for (int j = 1; j < nxc - 1; ++j) {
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
                }
        }
}

template <typename T>
void grid_prolongate(T *yf, const int nxf, const int nyf, const int nzf,
                     const T *xc, const int nxc, const int nyc, const int nzc,
                     const T a = 0.0, const T b = 1.0) {
        assert(nxf == 2 * (nxc - 1) + 1);

        for (int kc = 0; kc < nzc; ++kc) {
                for (int ic = 0; ic < nyc; ++ic) {
                        for (int jc = 0; jc < nxc; ++jc) {
                                T val = xc[jc + nxc * (ic + nyc * kc)];
                                
                                for (int dk = 0; dk <= 1; ++dk) {
                                        if (2 * kc + dk >= nzf) continue;
                                        T wk = (dk == 0) ? 1.0 : 0.5;
                                        for (int di = 0; di <= 1; ++di) {
                                                if (2 * ic + di >= nyf) continue;
                                                T wi = (di == 0) ? 1.0 : 0.5;
                                                for (int dj = 0; dj <= 1; ++dj) {
                                                        if (2 * jc + dj >= nxf) continue;
                                                        T wj = (dj == 0) ? 1.0 : 0.5;
                                                        
                                                        // This is a simplified trilinear prolongation
                                                        // It doesn't handle the full interpolation between grid points correctly for all fine points.
                                                        // Proper trilinear prolongation should iterate over fine points.
                                                }
                                        }
                                }
                        }
                }
        }
        
        // Let's rewrite prolongation to iterate over fine points for clarity and correctness
        for (int kf = 0; kf < nzf; ++kf) {
                for (int if_ = 0; if_ < nyf; ++if_) {
                        for (int jf = 0; jf < nxf; ++jf) {
                                int jc = jf / 2;
                                int ic = if_ / 2;
                                int kc = kf / 2;
                                
                                T weight_j = (jf % 2 == 0) ? 1.0 : 0.5;
                                T weight_i = (if_ % 2 == 0) ? 1.0 : 0.5;
                                T weight_k = (kf % 2 == 0) ? 1.0 : 0.5;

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
                }
        }
}

template <typename T>
void grid_subtract(T *z, const T *x, const T *y, const int nx, const int ny, const int nz) {
        for (int i = 0; i < nx * ny * nz; ++i)
                z[i] = x[i] - y[i];
}

template <typename T>
double grid_l1norm(const T *x, const int nx, const int ny, const int nz,
                   const T hx, const T hy, const T hz,
                   const int bx = 0, const int by = 0, const int bz = 0,
                   const int ex = 0, const int ey = 0, const int ez = 0) {
        double out = 0.0;
        for (int k = bz; k < nz - ez; ++k)
                for (int i = by; i < ny - ey; ++i)
                        for (int j = bx; j < nx - ex; ++j)
                                out += fabs(x[j + nx * (i + ny * k)]) * hx * hy * hz;
        return out;
}

template <typename T>
double grid_l2norm(const T *x, const int nx, const int ny, const int nz,
                   const T hx, const T hy, const T hz,
                   const int bx = 0, const int by = 0, const int bz = 0,
                   const int ex = 0, const int ey = 0, const int ez = 0) {
        double out = 0.0;
        for (int k = bz; k < nz - ez; ++k)
                for (int i = by; i < ny - ey; ++i)
                        for (int j = bx; j < nx - ex; ++j) {
                                T val = x[j + nx * (i + ny * k)];
                                out += val * val;
                        }
        return out * hx * hy * hz;
}

template <typename T>
void grid_print(const T *x, const int nx, const int ny, const int nz) {
        for (int k = 0; k < nz; ++k) {
                printf("Slice k = %d\n", k);
                for (int i = 0; i < ny; ++i) {
                        for (int j = 0; j < nx; ++j)
                                printf("%-5.3g ", x[j + nx * (i + ny * k)]);
                        printf("\n");
                }
                printf("\n");
        }
}

// Size of all of the combined grids for 3D
static size_t multigrid_size(const int l) {
        size_t size = 0;
        for (int i = 0; i <= l; ++i) {
                int n = (1 << i) + 1;
                size += (size_t)n * n * n;
        }
        return size;
}

template <typename T>
void grid_restrict_coefficients(T *ac, const int nxc, const int nyc, const int nzc,
                                const T *af, const int nxf, const int nyf, const int nzf) {
        assert(nxf == 2 * (nxc - 1) + 1);
        for (int k = 0; k < nzc; ++k) {
                for (int i = 0; i < nyc; ++i) {
                        for (int j = 0; j < nxc; ++j) {
                                ac[j + nxc * (i + nyc * k)] = af[2 * j + nxf * (2 * i + nyf * 2 * k)];
                        }
                }
        }
}


