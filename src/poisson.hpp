#pragma once
#include <grid.hpp>
#include <algorithm>
#include <math.h>

// Solves Variable Coefficient Poisson's equation: div(a * grad(u)) = f

template <typename T>
void gauss_seidel(T *u, const T *f, const T *a, const int n, const T h) {
        T hi2 = 1.0 / (h * h);
        for (int k = 1; k < n - 1; ++k) {
                for (int i = 1; i < n - 1; ++i) {
                        for (int j = 1; j < n - 1; ++j) {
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
                }
        }
}

template <typename T>
void gauss_seidel_red_black(T *u, const T *f, const T *a, const int n, const T h) {
        T hi2 = 1.0 / (h * h);
        for (int color = 0; color < 2; ++color) {
                for (int k = 1; k < n - 1; ++k) {
                        for (int i = 1; i < n - 1; ++i) {
                                for (int j = 1; j < n - 1; ++j) {
                                        if ((i + j + k) % 2 == color) {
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
                                }
                        }
                }
        }
}

template <typename T>
void poisson_residual(T *r, const T *u, const T *f, const T *a, const int n, const T h) {
        T hi2 = 1.0 / (h * h);
        for (int k = 1; k < n - 1; ++k) {
                for (int i = 1; i < n - 1; ++i) {
                        for (int j = 1; j < n - 1; ++j) {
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
                }
        }
}


template <typename T>
void coefficients(T *a, const int n, const T h) {
        for (int k = 0; k < n; ++k) {
                for (int i = 0; i < n; ++i) {
                        for (int j = 0; j < n; ++j) {
                                T x = j * h;
                                T y = i * h;
                                T z = k * h;
                                a[j + n * (i + n * k)] = 1.0 + 0.1 * sin(2.0 * M_PI * x) * cos(2.0 * M_PI * y) * sin(2.0 * M_PI * z);
                        }
                }
        }
}

template <typename T>
void forcing_function(T *f, const int n, const T h, const T modes = 1.0) {
	T s = 2.0 * M_PI * modes / (h * (n - 1));
        T *a = (T*)malloc((size_t)n * n * n * sizeof(T));
        coefficients(a, n, h);
        
        for (int k = 0; k < n; ++k) {
                for (int i = 0; i < n; ++i) {
                        for (int j = 0; j < n; ++j) {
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
                }
        }
        free(a);
}

template <typename T>
void exact_solution(T *u, const int n, const T h, const T modes = 1.0) {
	T s = 2.0 * M_PI * modes / (h * (n - 1));
        for (int k = 0; k < n; ++k) {
                for (int i = 0; i < n; ++i) {
                        for (int j = 0; j < n; ++j) {
                                u[j + n * (i + n * k)] = sin(s * j * h) * sin(s * i * h) * sin(s * k * h);
                        }
                }
        }
}

template <typename T>
__inline__ void base_case(T *u, const T *f, const T *a, const T h) {
        T hi2 = 1.0 / (h * h);
        T aw = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[0 + 3 * (1 + 3 * 1)]);
        T ae = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[2 + 3 * (1 + 3 * 1)]);
        T as = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (0 + 3 * 1)]);
        T an = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (2 + 3 * 1)]);
        T ab = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (1 + 3 * 0)]);
        T af = 0.5 * (a[1 + 3 * (1 + 3 * 1)] + a[1 + 3 * (1 + 3 * 2)]);
        u[1 + 3 * (1 + 3 * 1)] = -f[1 + 3 * (1 + 3 * 1)] / ((aw + ae + as + an + ab + af) * hi2);
}

template <typename T, typename S>
void multigrid_v_cycle(const int l, S &smoother, T *u, T *f, T *a, T *r, T *v, T *w, T *al, const T h) {
        if (l == 1) {
                base_case(u, f, a, h);
                return;
        }

        int nu = (1 << l) + 1;
        int nv = (1 << (l - 1)) + 1;
        
        T *el = &v[multigrid_size(l-1)];
        T *rl = &w[multigrid_size(l-1)];
        T *ac = &al[multigrid_size(l-1)];

        smoother(u, f, a, nu, h);

        poisson_residual(r, u, f, a, nu, h);

        grid_restrict(rl, nv, nv, nv, r, nu, nu, nu, 0.0, 1.0);

        multigrid_v_cycle(l - 1, smoother, el, rl, ac, r, v, w, al, 2 * h);

        grid_prolongate(u, nu, nu, nu, el, nv, nv, nv, 1.0, 1.0);

        smoother(u, f, a, nu, h);
}

template <typename F, typename P, typename T>
class Multigrid {
       private:
        T *v = 0, *w = 0, *r = 0, *al = 0;
        int l;
        size_t num_bytes = 0;
        F smoother;

       public:
        Multigrid() {}
        Multigrid(P &p) : l(p.l) {
                num_bytes = multigrid_size(l) * sizeof(T);
                v = (T *)malloc(num_bytes);
                w = (T *)malloc(num_bytes);
                al = (T *)malloc(num_bytes);
                int n = (1 << p.l) + 1;
                r = (T *)malloc(sizeof(T) * n * n * n);

                // Initialize coefficient hierarchy
                T *cur_a = p.a;
                memcpy(al + multigrid_size(l) - (size_t)n*n*n, cur_a, (size_t)n*n*n*sizeof(T));
                for (int i = l; i > 0; --i) {
                        int ni = (1 << i) + 1;
                        int nic = (1 << (i - 1)) + 1;
                        T *af = al + multigrid_size(i) - (size_t)ni*ni*ni;
                        T *ac = al + multigrid_size(i-1) - (size_t)nic*nic*nic;
                        grid_restrict_coefficients(ac, nic, nic, nic, af, ni, ni, ni);
                }
        }

        void operator()(P &p) {
                memset(v, 0, num_bytes);
                memset(w, 0, num_bytes);
                multigrid_v_cycle<T, F>(l, smoother, p.u, p.f, p.a, r, v, w, al, p.h);
        }

        ~Multigrid(void) {
                if (v != nullptr) free(v);
                if (w != nullptr) free(w);
                if (r != nullptr) free(r);
                if (al != nullptr) free(al);
        }

        const char *name() {
                static char name[2048];
                sprintf(name, "Multi-Grid<%s>", smoother.name());
                return name;
        }
};

class GaussSeidel {
       public:
        GaussSeidel() {}
        template <typename P>
        GaussSeidel(P &p) {}
        template <typename P>
        void operator()(P &p) {
                gauss_seidel(p.u, p.f, p.a, p.n, p.h);
        }

        template <typename T>
        void operator()(T *u, const T *f, const T *a, const int n, const T h) {
                gauss_seidel(u, f, a, n, h);
        }

        const char *name() { return "Gauss-Seidel"; }
};

class GaussSeidelRedBlack {
       public:
        GaussSeidelRedBlack() {}
        template <typename P>
        GaussSeidelRedBlack(P &p) {}
        template <typename T>
        void operator()(T *u, const T *f, const T *a, const int n, const T h) {
                gauss_seidel_red_black(u, f, a, n, h);
        }

        template <typename P>
        void operator()(P &p) {
                gauss_seidel_red_black(p.u, p.f, p.a, p.n, p.h);
        }
        const char *name() { return "Gauss-Seidel (red-black)"; }
};

template <typename T>
class Poisson {
       public:
        int n;
        int l;
        T h;
        T modes;
        T *u, *f, *r, *a;
        size_t num_bytes;

        Poisson(int l, T h, T modes) : l(l), h(h), modes(modes) {
                n = (1 << l) + 1;
                num_bytes = sizeof(T) * n * n * n;
                u = (T *)malloc(num_bytes);
                f = (T *)malloc(num_bytes);
                r = (T *)malloc(num_bytes);
                a = (T *)malloc(num_bytes);
                memset(u, 0, num_bytes);
                memset(f, 0, num_bytes);
                memset(r, 0, num_bytes);
                coefficients(a, n, h);
                forcing_function(f, n, h, modes);
        }

        T error() {
                T *v = (T *)malloc(num_bytes);
                memset(v, 0, num_bytes);
                exact_solution(v, n, h, modes);
                grid_subtract(r, u, v, n, n, n);
                T err = grid_l1norm(r, n, n, n, h, h, h);
                free(v);
                return err;
        }

        void residual(void) { poisson_residual(r, u, f, a, n, h); }

        T norm(void) { return grid_l1norm(r, n, n, n, h, h, h); }

        ~Poisson() {
                free(u);
                free(f);
                free(r);
                free(a);
        }
};




