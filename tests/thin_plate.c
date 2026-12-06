/*
 * The thin plate (--thin-plate) solves its equation: the surface that
 * minimises the squared Laplacian plus tension times the squared gradient,
 * holding the constraints and solving every other cell, the first pass's
 * answers among them.
 *
 *   - a plane: ground falling evenly between rows of contours, the edges
 *     mirrored. A plane bends nowhere, so the plate is the plane.
 *   - random ground against a solve in double precision: plain conjugate
 *     gradients on the same equation, run to 1e-10, with the boundary the fill
 *     has - zero beyond the raster's edge. Once as it is, and once with a sea
 *     along one side: held at zero, and a wall to the plate, which asks no
 *     curvature across the edge of the drawn ground.
 *   - the constraints kept to the bit, and the same answer on one thread as on
 *     all of them, which the golden surface in danu relies on.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "isofill.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#define NO_ELEV ((float) ISOFILL_NO_ELEV)
#define T 0.1

static int failed = 0;
static void fail(const char *what, double got)
{
    fprintf(stderr, "thin_plate: %s (%.4f)\n", what, got);
    failed = 1;
}

static long long fill(const float *c, const unsigned char *water, int cols, int rows, int edge_void,
                      int threads, float *out)
{
    isofill_params p;
    isofill_params_default(&p);
    p.radius = 200;              /* every cell in reach: no void to hold at zero */
    p.edge_void = edge_void;
    p.thin_plate = 1;
    p.tension = T;
    p.threads = threads;
    return isofill_run(c, 0, 0, NULL, water, cols, rows, &p, out);
}

/* L z, zero beyond the edge; a wall (2 in fx) is no neighbour, and has no
 * curvature of its own */
static void lap(const double *z, double *w, const unsigned char *fx, int C, int R)
{
    int x, y;
    for (y = 0; y < R; y++)
        for (x = 0; x < C; x++) {
            size_t k = (size_t) y * C + x;
            double s = 0, d = 4;
            if (fx[k] == 2) { w[k] = 0; continue; }
            if (y > 0)     { if (fx[k - C] == 2) d--; else s += z[k - C]; }
            if (y < R - 1) { if (fx[k + C] == 2) d--; else s += z[k + C]; }
            if (x > 0)     { if (fx[k - 1] == 2) d--; else s += z[k - 1]; }
            if (x < C - 1) { if (fx[k + 1] == 2) d--; else s += z[k + 1]; }
            w[k] = s - d * z[k];
        }
}

/* q = (L L - t L) z at the free cells (0 in fx), zero at the rest */
static void op(const double *z, double *q, double *w, const unsigned char *fx, int C, int R)
{
    size_t k, n = (size_t) C * R;
    lap(z, w, fx, C, R);
    lap(w, q, fx, C, R);
    for (k = 0; k < n; k++) q[k] = fx[k] ? 0 : q[k] - T * w[k];
}

/* the plate in double by conjugate gradients, ref holding the fixed values */
static void exact(double *ref, const unsigned char *fx, int C, int R)
{
    size_t k, n = (size_t) C * R;
    double *r = calloc(n, sizeof *r), *p = calloc(n, sizeof *p), *q = calloc(n, sizeof *q), *w = calloc(n, sizeof *w);
    double rr = 0;
    int it;
    op(ref, r, w, fx, C, R);
    for (k = 0; k < n; k++) { p[k] = r[k] = -r[k]; rr += r[k] * r[k]; }
    for (it = 0; it < 100000 && rr > 1e-20; it++) {
        double pq = 0, a, rn = 0;
        op(p, q, w, fx, C, R);
        for (k = 0; k < n; k++) pq += p[k] * q[k];
        a = rr / pq;
        for (k = 0; k < n; k++) { ref[k] += a * p[k]; r[k] -= a * q[k]; rn += r[k] * r[k]; }
        for (k = 0; k < n; k++) p[k] = r[k] + (rn / rr) * p[k];
        rr = rn;
    }
    free(r); free(p); free(q); free(w);
}

int main(void)
{
    /* the plane: rows of contours every 12 rows, two thick at the top and the
     * bottom so no curvature is asked of the edge rows; mirrored left and right */
    {
        enum { C = 90, R = 74 };
        static float c[C * R], z[C * R];
        int x, y;
        double worst = 0;
        for (y = 0; y < R; y++)
            for (x = 0; x < C; x++)
                c[(size_t) y * C + x] = (y <= 1 || y >= R - 2 || y % 12 == 0) ? (float) (1000 - 5 * y) : NO_ELEV;
        if (fill(c, NULL, C, R, 0, 0, z) < 0) { fail("the plane would not fill", 0); return 1; }
        for (y = 0; y < R; y++)
            for (x = 0; x < C; x++)
                {
                    double e = fabs(z[(size_t) y * C + x] - (1000 - 5 * y));
                    if (!(e <= worst)) worst = e;
                }
        if (!(worst <= 0.01)) fail("a plane is not kept a plane", worst);
        printf("thin plate: a plane within %.4f m of itself; ", worst);
    }

    /* random ground against conjugate gradients in double; then with a sea
     * along the left, held at zero and a wall to the plate */
    {
        enum { C = 96, R = 80, SEA = 18 };
        static float c[C * R], z[C * R], z1[C * R];
        static double ref[C * R];
        static unsigned char fx[C * R], water[C * R];
        size_t k, n = (size_t) C * R;
        int pass;
        for (pass = 0; pass < 2; pass++) {
            unsigned s = 12345;
            double worst = 0;
            for (k = 0; k < n; k++) {
                int sea = pass && (int) (k % C) < SEA;
                s = s * 1103515245u + 12345u;
                fx[k] = ((s >> 16) % 23) == 0;
                s = s * 1103515245u + 12345u;
                ref[k] = fx[k] ? (double) ((s >> 16) % 1000) : 0.0;
                c[k] = fx[k] ? (float) ref[k] : NO_ELEV;
                water[k] = (unsigned char) sea;
                if (sea) { fx[k] = 2; ref[k] = 0; }
            }
            exact(ref, fx, C, R);
            if (fill(c, pass ? water : NULL, C, R, 1, 0, z) < 0) { fail("the random ground would not fill", 0); return 1; }
            for (k = 0; k < n; k++) {
                double e = fabs(z[k] - ref[k]);
                if (!(e <= worst)) worst = e;        /* a NaN is the worst there is */
                if (fx[k] == 1 && z[k] != c[k]) { fail("a constraint moved", z[k] - c[k]); break; }
                if (fx[k] == 2 && z[k] != 0) { fail("the sea is not at zero", z[k]); break; }
            }
            if (!(worst <= 0.02)) fail(pass ? "random ground beside a sea is not the thin plate"
                                        : "random ground is not the thin plate", worst);
            printf(pass ? ", beside a sea within %.4f m" : "random ground within %.4f m of the exact answer, its constraints kept", worst);
#ifdef _OPENMP
            {
                int all = omp_get_max_threads();
                if (fill(c, pass ? water : NULL, C, R, 1, 1, z1) < 0) { fail("one thread would not fill", 0); return 1; }
                if (memcmp(z, z1, sizeof z) != 0) fail("one thread and all of them disagree", all);
                else if (pass) printf(", the same on one thread as on %d", all);
            }
#endif
        }
        printf("\n");
    }
    return failed;
}
