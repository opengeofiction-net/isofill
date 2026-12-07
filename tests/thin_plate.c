/*
 * The thin plate (--thin-plate) solves its equation: the surface that
 * minimises the squared Laplacian plus tension times the squared gradient,
 * holding the constraints and solving every other cell, the first pass's
 * answers among them.
 *
 *   - a plane: ground falling evenly between rows of contours, the edges
 *     mirrored. A plane bends nowhere, so the plate is the plane.
 *   - random ground against a solve in double precision: plain conjugate
 *     gradients on the same equation, run to 1e-10, the raster's edge
 *     mirrored, though the second pass holds zero beyond it. The band and the
 *     kink hold off, the steps unlimited. Once as it is, and once with a sea
 *     along one side, held at zero.
 *   - the constraints kept to the bit, and the same answer on one thread as on
 *     all of them, which the golden surface in danu relies on.
 *   - a wall: either side of a cliff against the same solve in double, the
 *     wall no neighbour of either side.
 *   - the band: beyond it the second pass's answer stands, to the bit.
 *   - the lines: an oblique plane burned as contours is a staircase; with its
 *     lines the plate comes much nearer the plane, and is the same on one
 *     thread as on all. Lines matching no constraint change nothing; beside
 *     water a contour cell moves by the ground's slope, and the sea under
 *     the lines stays at zero.
 *   - a box (isofill_diffuse_plate): cut out of the first pass, its rim held
 *     two deep at the whole plate's answer, it solves back to that answer.
 *   - what it costs (isofill_plate_mb): six floats a cell only within two
 *     tiles of a value, and every tile when not told which.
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

static long long fill_with(const float *c, const unsigned char *water, const isofill_lines *ln,
                           int cols, int rows, int edge_void, int threads, int plate,
                           int band, double kink, int steps, int radius, float *out)
{
    isofill_params p;
    isofill_layers L;
    isofill_params_default(&p);
    p.radius = radius;
    p.edge_void = edge_void;
    p.thin_plate = plate;
    p.tension = T;
    p.threads = threads;
    p.plate_band = band;
    p.plate_kink = kink;
    p.plate_steps = steps;
    memset(&L, 0, sizeof L);
    L.water = water;
    L.lines = ln;
    return isofill_run_layers(c, 0, 0, &L, cols, rows, &p, out, NULL);
}

/* the plate unbounded: no band, no kink hold, steps until it converges */
static long long fill(const float *c, const unsigned char *water, int cols, int rows, int edge_void,
                      int threads, float *out)
{
    /* radius 200: every cell in reach, no void to hold at zero */
    return fill_with(c, water, NULL, cols, rows, edge_void, threads, 1, 0, 0, 100000, 200, out);
}

/* L z, the raster's edge mirrored - a cell beyond it is no neighbour, as the
 * plate has it whatever the second pass does; a wall (2 in fx) is no
 * neighbour either, and has no curvature of its own */
static void lap(const double *z, double *w, const unsigned char *fx, int C, int R)
{
    int x, y;
    for (y = 0; y < R; y++)
        for (x = 0; x < C; x++) {
            size_t k = (size_t) y * C + x;
            double s = 0, d = 0;
            if (fx[k] == 2) { w[k] = 0; continue; }
            if (y > 0     && fx[k - C] != 2) { s += z[k - C]; d++; }
            if (y < R - 1 && fx[k + C] != 2) { s += z[k + C]; d++; }
            if (x > 0     && fx[k - 1] != 2) { s += z[k - 1]; d++; }
            if (x < C - 1 && fx[k + 1] != 2) { s += z[k + 1]; d++; }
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
     * along the left, held at zero */
    {
        enum { C = 96, R = 80, SEA = 18 };
        static float c[C * R], z[C * R], z1[C * R];
        static double ref[C * R];
        static unsigned char fx[C * R], water[C * R];
        size_t k, n = (size_t) C * R;
        int pass, held = 0;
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
                if (sea) { fx[k] = 1; ref[k] = 0; c[k] = NO_ELEV; }
            }
            if (pass) {
                /* the edge rule: what the second pass solved that joins the
                 * sea is held at the second pass's answer */
                static float p1[C * R], z2[C * R];
                static int stack[C * R];
                isofill_params pr;
                isofill_layers L;
                int top = 0;
                isofill_params_default(&pr);
                pr.radius = 200;
                memset(&L, 0, sizeof L);
                L.water = water;
                if (isofill_run_layers(c, 0, 0, &L, C, R, &pr, z2, p1) < 0) { fail("the second pass would not fill", 0); return 1; }
                for (k = 0; k < n; k++)
                    if (water[k]) stack[top++] = (int) k;
                while (top) {
                    int j = stack[--top], d;
                    int nb[4] = { j - C, j + C, (j % C) ? j - 1 : -1, (j % C) < C - 1 ? j + 1 : -1 };
                    for (d = 0; d < 4; d++) {
                        int q = nb[d];
                        if (q < 0 || q >= (int) n || fx[q]) continue;
                        if (p1[q] != -32768.0f && p1[q] != -32767.0f && p1[q] != -32766.0f) continue;
                        fx[q] = 3; ref[q] = z2[q]; stack[top++] = q;
                    }
                }
                held = 0;
                for (k = 0; k < n; k++) held += fx[k] == 3;
            }
            exact(ref, fx, C, R);
            if (fill(c, pass ? water : NULL, C, R, 1, 0, z) < 0) { fail("the random ground would not fill", 0); return 1; }
            for (k = 0; k < n; k++) {
                double e = fabs(z[k] - ref[k]);
                if (!(e <= worst)) worst = e;        /* a NaN is the worst there is */
                if (water[k]) { if (z[k] != 0) { fail("the sea is not at zero", z[k]); break; } }
                else if (fx[k] == 1 && z[k] != c[k]) { fail("a constraint moved", z[k] - c[k]); break; }
            }
            if (!(worst <= 0.02)) fail(pass ? "random ground beside a sea is not the thin plate"
                                        : "random ground is not the thin plate", worst);
            if (pass) printf(", beside a sea (%d held by the edge rule)", held);
            printf(pass ? " within %.4f m" : "random ground within %.4f m of the exact answer, its constraints kept", worst);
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

    /* a wall: a cliff down the middle, short of the bottom edge, so the two
     * sides join round its foot. The plate does not bend across it; against
     * the same solve in double, the wall no neighbour of either side */
    {
        enum { C = 96, R = 80 };
        static float c[C * R], z[C * R], z1[C * R];
        static double ref[C * R];
        static unsigned char fx[C * R], wall[C * R];
        size_t k, n = (size_t) C * R;
        unsigned s = 4321;
        double worst = 0;
        isofill_params p;
        isofill_layers L;
        for (k = 0; k < n; k++) {
            int x = (int) (k % C), y = (int) (k / C);
            wall[k] = x == C / 2 && y < R - 20;
            s = s * 1103515245u + 12345u;
            fx[k] = wall[k] ? 2 : ((s >> 16) % 23) == 0;
            s = s * 1103515245u + 12345u;
            /* a step of 600 m across the wall */
            ref[k] = fx[k] == 1 ? (double) ((s >> 16) % 300) + (x > C / 2 ? 600 : 0) : 0.0;
            c[k] = fx[k] == 1 ? (float) ref[k] : NO_ELEV;
        }
        exact(ref, fx, C, R);
        isofill_params_default(&p);
        p.radius = 200; p.thin_plate = 1; p.tension = T;
        p.plate_band = 0; p.plate_kink = 0; p.plate_steps = 100000;
        memset(&L, 0, sizeof L);
        L.wall = wall;
        if (isofill_run_layers(c, 0, 0, &L, C, R, &p, z, NULL) < 0) { fail("the wall would not fill", 0); return 1; }
        for (k = 0; k < n; k++) {
            double e;
            if (wall[k]) continue;
            e = fabs(z[k] - ref[k]);
            if (!(e <= worst)) worst = e;
            if (fx[k] == 1 && z[k] != c[k]) { fail("a constraint beside a wall moved", z[k] - c[k]); break; }
        }
        if (!(worst <= 0.02)) fail("ground either side of a wall is not the thin plate", worst);
        printf("thin plate: either side of a wall within %.4f m of the exact answer", worst);
#ifdef _OPENMP
        p.threads = 1;
        if (isofill_run_layers(c, 0, 0, &L, C, R, &p, z1, NULL) < 0) { fail("one thread would not fill", 0); return 1; }
        if (memcmp(z, z1, sizeof z) != 0) fail("one thread and all of them disagree, with a wall", 0);
        else printf(", the same on one thread");
#endif
        printf("\n");
    }

    /* the band: cells further than it from a constraint keep the second
     * pass's answer. A short radius, so the second pass answers some */
    {
        enum { C = 120, R = 100, B = 3 };
        static float c[C * R], z0[C * R], z[C * R];
        static unsigned char near[C * R];
        size_t k, n = (size_t) C * R;
        unsigned s = 777;
        long long kept = 0, moved = 0;
        int x, y, dx, dy;
        for (k = 0; k < n; k++) {
            s = s * 1103515245u + 12345u;
            c[k] = ((s >> 16) % 97) == 0 ? (float) ((s >> 8) % 800) : NO_ELEV;
        }
        memset(near, 0, sizeof near);
        for (y = 0; y < R; y++)
            for (x = 0; x < C; x++)
                if (c[(size_t) y * C + x] != NO_ELEV)
                    for (dy = -B; dy <= B; dy++)
                        for (dx = -B; dx <= B; dx++)
                            if (y + dy >= 0 && y + dy < R && x + dx >= 0 && x + dx < C)
                                near[(size_t) (y + dy) * C + x + dx] = 1;
        if (fill_with(c, NULL, NULL, C, R, 0, 0, 0, 0, 0, 0, 6, z0) < 0
            || fill_with(c, NULL, NULL, C, R, 0, 0, 1, B, 0, 100, 6, z) < 0) {
            fail("the band would not fill", 0); return 1;
        }
        for (k = 0; k < n; k++) {
            if (near[k]) { moved += z[k] != z0[k]; continue; }
            if (z[k] != z0[k]) { fail("a cell beyond the band moved", z[k] - z0[k]); break; }
            kept++;
        }
        if (!kept || !moved) fail("the band test proves nothing", (double) kept);
        printf("thin plate: band %d keeps %lld cells beyond it to the bit, solves %lld within\n",
               B, kept, moved);
    }

    /* the lines: z = 100 + 2.5 x + 1.5 y at cell centres, contours every 20 m
     * burned into the cells their lines cross */
    {
        enum { C = 160, R = 120, NL = 40 };
        static float c[C * R], z0[C * R], z[C * R], z1[C * R], lev[NL];
        static double xy[NL * 2 * 2];
        static int pts[NL];
        isofill_lines ln;
        size_t k;
        int i, x, y, nl = 0;
        double e0 = 0, e1 = 0, w0 = 0, w1 = 0;
        long long m = 0;
        for (k = 0; k < (size_t) C * R; k++) c[k] = NO_ELEV;
        for (i = 1; nl < NL; i++) {
            double L = 100 + 20.0 * i, t;
            /* 2.5 x + 1.5 y = L - 100, from the top edge (y 0) or the left */
            double xa = (L - 100) / 2.5, ya = 0, xb = 0, yb = (L - 100) / 1.5;
            if (xa > C) { ya = (L - 100 - 2.5 * C) / 1.5; xa = C; }
            if (yb > R) { xb = (L - 100 - 1.5 * R) / 2.5; yb = R; }
            if (ya >= R || xb >= C) break;
            xy[4 * nl] = xa; xy[4 * nl + 1] = ya; xy[4 * nl + 2] = xb; xy[4 * nl + 3] = yb;
            pts[nl] = 2; lev[nl] = (float) L;
            for (t = 0; t <= 1; t += 1e-4) {
                int cx = (int) floor(xa + t * (xb - xa)), cy = (int) floor(ya + t * (yb - ya));
                if (cx >= 0 && cx < C && cy >= 0 && cy < R) c[(size_t) cy * C + cx] = (float) L;
            }
            nl++;
        }
        ln.count = nl; ln.points = pts; ln.xy = xy; ln.level = lev;
        if (fill_with(c, NULL, NULL, C, R, 0, 0, 1, 8, 40, 10, 40, z0) < 0
            || fill_with(c, NULL, &ln, C, R, 0, 0, 1, 8, 40, 10, 40, z) < 0) {
            fail("the lines would not fill", 0); return 1;
        }
        /* lines whose levels match no constraint - unrounded, or not burned
         * at all - move nothing: a cell is matched by its level exactly */
        {
            static float off[NL];
            isofill_lines lo2 = ln;
            for (i = 0; i < nl; i++) off[i] = lev[i] + 0.25f;
            lo2.level = off;
            if (fill_with(c, NULL, &lo2, C, R, 0, 0, 1, 8, 40, 10, 40, z1) < 0) {
                fail("the unmatched lines would not fill", 0); return 1;
            }
            if (memcmp(z0, z1, sizeof z0) != 0) fail("lines that match no constraint moved the plate", 0);
        }
        /* away from the edges, where the mirror bends the plane */
        for (y = 10; y < R - 10; y++)
            for (x = 10; x < C - 10; x++) {
                double p = 100 + 2.5 * (x + 0.5) + 1.5 * (y + 0.5);
                double a = fabs(z0[(size_t) y * C + x] - p), b = fabs(z[(size_t) y * C + x] - p);
                e0 += a * a; e1 += b * b; m++;
                if (a > w0) w0 = a;
                if (b > w1) w1 = b;
            }
        e0 = sqrt(e0 / m); e1 = sqrt(e1 / m);
        if (!(e1 < 0.25 * e0)) fail("the lines do not take the staircase out", e1 / e0);
        printf("thin plate: an oblique plane %.3f m rms from itself (worst %.2f), %.3f (worst %.2f) with its lines",
               e0, w0, e1, w1);
#ifdef _OPENMP
        if (fill_with(c, NULL, &ln, C, R, 0, 1, 1, 8, 40, 10, 40, z1) < 0) { fail("one thread would not fill", 0); return 1; }
        if (memcmp(z, z1, sizeof z) != 0) fail("one thread and all of them disagree, with lines", 0);
        else printf(", the same on one thread");
#endif
        printf("\n");
        /* the plane drawn up to water: a contour cell beside it is moved by
         * the ground's slope, not by the drop to the zero held over the water
         * (which took the whole of the shift, 12.5 m, before 0.17.0 shipped) */
        {
            static unsigned char wet[C * R];
            double worst = 0;
            int n = 0;
            for (y = 0; y < R; y++)
                for (x = 0; x < C; x++) wet[(size_t) y * C + x] = x >= 100;
            if (fill_with(c, wet, &ln, C, R, 0, 0, 1, 8, 40, 10, 40, z1) < 0) {
                fail("the lines beside water would not fill", 0); return 1;
            }
            for (y = 10; y < R - 10; y++)
                for (x = 96; x < 100; x++) {
                    k = (size_t) y * C + x;
                    if (c[k] == NO_ELEV) continue;
                    double d = fabs(z1[k] - (100 + 2.5 * (x + 0.5) + 1.5 * (y + 0.5)));
                    if (d > worst) worst = d;
                    n++;
                }
            if (!n) fail("no contour cell beside the water", 0);
            if (worst > 2) fail("a contour cell beside water moved by the drop to it", worst);
            printf("thin plate: %d contour cells beside water within %.2f m of the plane\n", n, worst);
            /* and the contours burned on across the water move none of it:
             * the sea is zero, to the bit */
            n = 0;
            for (k = 0; k < (size_t) C * R; k++)
                if (wet[k] && z1[k] != 0.0f) n++;
            if (n) fail("cells of the sea under the lines are not zero", n);
            else printf("thin plate: the sea under the lines is zero\n");
        }
    }

    /* a box out of the whole: the first pass's window, the rim two deep from
     * the whole plate, solved again */
    {
        enum { C = 110, R = 90, X0 = 20, Y0 = 15, BC = 60, BR = 50 };
        static float c[C * R], whole[C * R], p1[C * R], box[BC * BR], bc[BC * BR];
        static unsigned char keep[BC * BR];
        isofill_params p;
        isofill_layers L;
        size_t k;
        unsigned s = 4242;
        int x, y;
        double worst = 0;
        for (k = 0; k < (size_t) C * R; k++) {
            s = s * 1103515245u + 12345u;
            c[k] = ((s >> 16) % 19) == 0 ? (float) ((s >> 8) % 900) : NO_ELEV;
        }
        isofill_params_default(&p);
        p.radius = 200; p.thin_plate = 1; p.tension = T;
        p.plate_band = 0; p.plate_kink = 0; p.plate_steps = 100000;
        memset(&L, 0, sizeof L);
        if (isofill_run_layers(c, 0, 0, &L, C, R, &p, whole, p1) < 0) { fail("the box's whole would not fill", 0); return 1; }
        for (y = 0; y < BR; y++)
            for (x = 0; x < BC; x++) {
                size_t b = (size_t) y * BC + x, w = (size_t) (y + Y0) * C + x + X0;
                int rim = x < 2 || y < 2 || x >= BC - 2 || y >= BR - 2;
                box[b] = rim ? whole[w] : p1[w];
                bc[b] = c[w];
                keep[b] = (unsigned char) rim;
            }
        if (isofill_diffuse_plate(box, bc, 0, 0, &L, keep, BC, BR, &p) != 0) { fail("the box would not solve", 0); return 1; }
        for (y = 0; y < BR; y++)
            for (x = 0; x < BC; x++) {
                double e = fabs(box[(size_t) y * BC + x] - whole[(size_t) (y + Y0) * C + x + X0]);
                if (!(e <= worst)) worst = e;
            }
        if (!(worst <= 0.02)) fail("a box held at its rim is not the whole plate", worst);
        printf("thin plate: a box held two deep at its rim within %.4f m of the whole\n", worst);
    }
    /* what it costs: six floats a cell only within two tiles of a value */
    {
        enum { TW = 20, TH = 10, C = TW * ISOFILL_PLATE_TILE, R = TH * ISOFILL_PLATE_TILE };
        static float empty[C * ISOFILL_PLATE_TILE], one_value[C * ISOFILL_PLATE_TILE];
        static unsigned char tiles[TW * TH];
        double cells = (double) C * R, all, one, want;
        int y;
        size_t k;
        for (k = 0; k < (size_t) C * ISOFILL_PLATE_TILE; k++) empty[k] = one_value[k] = NO_ELEV;
        empty[5] = NAN;                     /* not a value either */
        /* one value, in the tile at row 4, column 7: 5 by 5 tiles around it */
        one_value[(size_t) 10 * C + 7 * ISOFILL_PLATE_TILE + 3] = 120.0f;
        for (y = 0; y < R; y += ISOFILL_PLATE_TILE)
            isofill_plate_tiles(y == 4 * ISOFILL_PLATE_TILE ? one_value : empty, 0, 0, C, y,
                                ISOFILL_PLATE_TILE, tiles);
        all = isofill_plate_mb(C, R, NULL);
        one = isofill_plate_mb(C, R, tiles);
        if (fabs(all - cells * (1 + 8.0 / 3 + 24) / (1024 * 1024)) > 1e-9)
            fail("isofill_plate_mb without tiles is not six floats, a pin byte and the pyramid a cell", all);
        want = (cells * (1 + 8.0 / 3) + 25.0 * ISOFILL_PLATE_TILE * ISOFILL_PLATE_TILE * 24) / (1024 * 1024);
        if (fabs(one - want) > 1e-9) fail("isofill_plate_mb for one value is not its 25 tiles of vectors", one);
        printf("thin plate: reckoned %.1f MB for one value's 25 tiles, %.1f for every tile\n", one, all);
    }
    return failed;
}
