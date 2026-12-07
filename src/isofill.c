/*
 * isofill - fill a raster from rasterised contours
 *
 * Two passes. The first is convert_tile_radius from
 * original/tile_util.c:
 *
 *   1. for every unset cell, gather the constraints within radius which are in
 *      line of sight - the straight line to them crossing no other constraint -
 *      take the pair with the steepest gradient across the cell, and interpolate
 *      between it. If no two differing elevations are in sight, leave the cell
 *      unset. That refusal is the point: it is why water enclosed by a coastline
 *      is never invented, and why a headland casts no plume.
 *
 *   2. interpolate every row and every column between its known values, anchored
 *      at zero one step beyond each end, and blend the two by whichever gradient
 *      is steeper. Cells pass 1 declined then take the interpolation between the
 *      constraints around them - between two coastlines, exactly zero.
 *
 * What is ours rather than the original's:
 *
 *   - only the nearest constraint at each distinct elevation is kept. For a
 *     fixed pair of elevations the steepest gradient uses the nearest of each,
 *     since a closer sample only ever increases (v2-v1)/(d2+d1), so this is
 *     exact and turns an O(k^2) search over every sample into one over the
 *     handful of distinct levels in view.
 *
 *   - and so a constraint at a level already seen nearer is not looked at: no
 *     line of sight is walked to it, since whether it is in sight cannot change
 *     the answer. Only the cells which carry a value are visited, a row of the
 *     search circle at a time, by a table of how far each cell is from the next
 *     constraint along its row. The same answer to the bit, at about a quarter
 *     of the line-of-sight steps.
 *
 *   - a summed area table over the constraint mask, so a cell with nothing
 *     within radius is skipped in constant time. On a sparse zone - 22 drawn
 *     squares in 153 degrees, for one of ours - that is most of the raster.
 *
 *   - the second pass solved, not merely relaxed: multigrid cycles after the
 *     pyramid, until no cell moves by 3 mm.

 *   - threads across the rows of a pass, and, above --max-mem, horizontal bands
 *     with a radius of margin so that memory follows the band rather than the
 *     raster. A cell only ever looks radius away, so the banded result is
 *     identical to the whole raster one, not an approximation of it. The
 *     summed area table is what forces this: eight bytes a cell, twenty
 *     gigabytes on a zone of 2.5 gigapixels. Pass 2 cannot band the same way -
 *     diffusion is global - so it is the same solve over arrays kept in files
 *     beside the output where they will not fit, and as exact (big_alloc).
 *
 * SPDX-License-Identifier: Artistic-1.0 OR GPL-1.0-or-later
 * Copyright (c) 2017-2020 Thilo Stapff
 * Copyright (c) 2026 Lee Kindness and OpenGeofiction administrators
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gdal.h>
#include <cpl_conv.h>
#include <cpl_string.h>
#include <ogr_api.h>

#ifndef ISOFILL_NO_MAIN
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#endif

#if !defined(_WIN32)
#include <sys/mman.h>              /* madvise, for the library too */
#endif

#ifdef _OPENMP
#include <omp.h>
#endif
#include "isofill.h"

/*
 * An elevation, and the working type of both passes. Float since September
 * 2026: the DEM was whole metres, and the first pass rounded every value it
 * interpolated between two contours while the second rounded everything it
 * filled. A hillshade is a derivative, so that quantisation drew a hard ring
 * around every contour - the terracing - and no amount of smoothing downstream
 * put back what had already been thrown away.
 *
 * The sentinels keep their values rather than becoming NaN. They are exactly
 * representable, they compare exactly, and every test that read them still
 * reads them; NaN would have meant rewriting each one as an ordering question.
 */
typedef float elev;

#define NO_ELEV ISOFILL_NO_ELEV

/*
 * A cell with no constraint at all within the radius. Distinct from NO_ELEV,
 * which is a cell the first pass looked at and declined: this one it never had
 * anything to look at.
 *
 * The second pass fills both alike, which is what the original does - TileUtil's
 * radius_value has a single failure return, and finding nothing falls through to
 * it exactly as finding too little does. Until August 2026 this one was reset to
 * zero afterwards, copying gdal_fillnodata -md rather than the implementation
 * this reproduces, and that put 114,309 cells of zone-tapira at 1 m.
 *
 * The distinction is still recorded, because it is worth being able to see:
 * --no-pass2 writes these sentinels through, and telling "saw nothing" from
 * "saw too little" is how that fault was found.
 */
#define OUT_OF_REACH (-32767)

/*
 * A cell that saw exactly one elevation - a contour, but nothing to interpolate
 * against. Distinct from NO_ELEV, which saw a pair and judged it too flat to
 * trust. The second pass treats all three as unset, so this changes no output;
 * it separates two populations that want different answers. Of the cells the
 * first pass declines inside a described area, which of these they are decides
 * whether a relaxed rule has anything to work with.
 */
#define ONE_LEVEL (-32766)

typedef struct {
    short dx, dy;
    float dist;
    int   first;   /* index into the shared point pool */
    int   n;       /* how many intermediate points */
} Offset;

typedef struct {
    short *px, *py;      /* the point pool, all offsets' lines end to end */
    Offset *off;
    int noff;
    int *rank;           /* (dy + radius) * (2 radius + 1) + (dx + radius) -> index in off, or -1 */
    int *half;           /* half[|dy|]: the widest |dx| in the circle on that row */
} Rays;

/* GDALRasterIO is warn_unused_result; where a failure is not actionable - a
 * write to a temporary we are about to close - say so rather than test it. */
#define IO_(call) do { if ((call) != CE_None) \
        fprintf(stderr, "isofill: raster io failed\n"); } while (0)

/* ------------------------------------------------------------------ rays */

/*
 * make_line_points from the original: the intermediate points between the
 * origin and (x0,y0), both ends excluded. Two cells per step, not one, so the
 * ray is a supercover path - a thin ray slips diagonally between two contour
 * cells and sight leaks through it.
 */
static int line_points(int x0, int y0, short *px, short *py, int cap)
{
    int n = 0, y, x, i;
    double dd;

    if (x0 == 0 && y0 == 0)
        return 0;

    if (abs(x0) > abs(y0)) {                 /* swap the axes */
        n = line_points(y0, x0, px, py, cap);
        for (i = 0; i < n; i++) {
            short t = px[i]; px[i] = py[i]; py[i] = t;
        }
        return n;
    }
    if (y0 < 0) {                            /* mirror north-south */
        n = line_points(x0, -y0, px, py, cap);
        for (i = 0; i < n; i++)
            py[i] = (short) -py[i];
        return n;
    }

    dd = (double) x0 / (double) y0;
    for (y = 0; y < y0; y++) {
        x = (int) floor(dd * (y + 0.5) + 0.5);
        if (!(n > 0 && px[n - 1] == x && py[n - 1] == y) && !(y == 0 && x == 0)) {
            if (n >= cap) return n;
            px[n] = (short) x; py[n] = (short) y; n++;
        }
        if (!(y + 1 == y0 && x == x0)) {
            if (n >= cap) return n;
            px[n] = (short) x; py[n] = (short) (y + 1); n++;
        }
    }
    return n;
}

static int cmp_off(const void *a, const void *b)
{
    const Offset *p = a, *q = b;
    return (p->dist > q->dist) - (p->dist < q->dist);
}

static Rays *rays_build(int radius)
{
    Rays *r = calloc(1, sizeof *r);
    int cap_pts = 4 * radius + 8, dx, dy, i, used = 0;
    short *tmpx = malloc(cap_pts * sizeof *tmpx);
    short *tmpy = malloc(cap_pts * sizeof *tmpy);
    size_t pool = 0;

    r->noff = 0;
    for (dy = -radius; dy <= radius; dy++)
        for (dx = -radius; dx <= radius; dx++)
            if (dx * dx + dy * dy > 0 && dx * dx + dy * dy <= radius * radius)
                r->noff++;
    r->off = malloc(r->noff * sizeof *r->off);

    i = 0;
    for (dy = -radius; dy <= radius; dy++)
        for (dx = -radius; dx <= radius; dx++) {
            if (dx * dx + dy * dy == 0 || dx * dx + dy * dy > radius * radius)
                continue;
            r->off[i].dx = (short) dx;
            r->off[i].dy = (short) dy;
            r->off[i].dist = (float) sqrt((double) (dx * dx + dy * dy));
            i++;
        }
    /* nearest first: the first sample seen at an elevation is then its nearest */
    qsort(r->off, r->noff, sizeof *r->off, cmp_off);

    for (i = 0; i < r->noff; i++)
        pool += 4 * radius + 8;
    r->px = malloc(pool * sizeof *r->px);
    r->py = malloc(pool * sizeof *r->py);

    for (i = 0; i < r->noff; i++) {
        int n = line_points(r->off[i].dx, r->off[i].dy, tmpx, tmpy, cap_pts);
        r->off[i].first = used;
        r->off[i].n = n;
        memcpy(r->px + used, tmpx, n * sizeof *tmpx);
        memcpy(r->py + used, tmpy, n * sizeof *tmpy);
        used += n;
    }
    free(tmpx); free(tmpy);

    /* where each offset sits in the nearest-first order, for a search that
     * meets them by row instead. half is the circle off was built from - the
     * same dx*dx + dy*dy <= radius*radius - so every cell a row walk meets has
     * a rank but the centre, which radius_value has returned on already */
    {
        int w = 2 * radius + 1;
        r->rank = malloc((size_t) w * w * sizeof *r->rank);
        r->half = malloc((size_t) (radius + 1) * sizeof *r->half);
        for (i = 0; i < w * w; i++) r->rank[i] = -1;
        for (i = 0; i < r->noff; i++)
            r->rank[(r->off[i].dy + radius) * w + (r->off[i].dx + radius)] = i;
        for (dy = 0; dy <= radius; dy++) {
            for (dx = radius; dx > 0 && dx * dx + dy * dy > radius * radius; dx--)
                ;
            r->half[dy] = dx;
        }
    }
    return r;
}

static void rays_free(Rays *r)
{
    free(r->px); free(r->py); free(r->off); free(r->rank); free(r->half); free(r);
}

/* ------------------------------------------------------------------ pass 1 */

#define MAX_LEVELS 64

typedef struct {
    int rows, cols;
    elev *v;
    /* 0 on a constraint - a cell that carries a value; anywhere else how far
     * it is to the next constraint along the row, or to the row's end, at most
     * 255. A byte, as the flag it replaces was: the jump costs no memory */
    unsigned char *run;
    unsigned char *blk;   /* blocks sight: the constraints, widened by --barrier */
    long long *sat;
} Band;

/*
 * Sight is blocked by the widened mask, not the constraint mask. At 3
 * arcseconds a one cell coastline is a 93 m wall; at 1 arcsecond the same one
 * cell is 31 m, so scaling the radius to hold the search distance left the
 * barrier three times thinner in ground terms and rays began threading gaps
 * which could not exist on the coarser grid. Widening the rasterised line
 * instead would write its elevation into the cells it gained, which is a
 * different and worse thing: what a cell is worth and what it hides are
 * separate questions.
 */
static inline int blocks(const Band *b, int x, int y)
{
    if (x < 0 || y < 0 || x >= b->cols || y >= b->rows)
        return 0;
    return b->blk[(size_t) y * b->cols + x];
}

static void dilate(Band *b, int n, const unsigned char *wall)
{
    unsigned char *tmp;
    int x, y, k;

    b->blk = malloc((size_t) b->cols * b->rows);
    if (!b->blk) { fprintf(stderr, "isofill: out of memory\n"); exit(1); }
    {
        /* a wall (--wall) hides what is behind it as a constraint does, and
         * is widened with them: a cliff drawn as a line has the diagonal gaps
         * a contour has */
        size_t i, m = (size_t) b->cols * b->rows;
        for (i = 0; i < m; i++) b->blk[i] = b->run[i] == 0 || (wall && wall[i]);
    }
    if (n <= 0) return;

    tmp = malloc((size_t) b->cols * b->rows);
    if (!tmp) { fprintf(stderr, "isofill: out of memory\n"); exit(1); }
    for (k = 0; k < n; k++) {           /* n square dilations, separable */
        memcpy(tmp, b->blk, (size_t) b->cols * b->rows);
        for (y = 0; y < b->rows; y++)
            for (x = 0; x < b->cols; x++) {
                size_t i = (size_t) y * b->cols + x;
                if (tmp[i]) continue;
                if ((x > 0 && tmp[i - 1]) || (x + 1 < b->cols && tmp[i + 1])
                    || (y > 0 && tmp[i - b->cols])
                    || (y + 1 < b->rows && tmp[i + b->cols]))
                    b->blk[i] = 1;
            }
    }
    free(tmp);
}

static inline int have(const Band *b, int x, int y)
{
    return x >= 0 && x < b->cols && y >= 0 && y < b->rows && b->run[(size_t) y * b->cols + x] == 0;
}

/* constraints within the radius box, in constant time */
static inline long long sat_count(const Band *b, int x0, int y0, int x1, int y1)
{
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= b->cols) x1 = b->cols - 1;
    if (y1 >= b->rows) y1 = b->rows - 1;
    if (x1 < x0 || y1 < y0) return 0;
    {
        size_t w = b->cols + 1;
        return b->sat[(size_t)(y1 + 1) * w + (x1 + 1)]
             - b->sat[(size_t) y0      * w + (x1 + 1)]
             - b->sat[(size_t)(y1 + 1) * w +  x0]
             + b->sat[(size_t) y0      * w +  x0];
    }
}

static void build_sat(Band *b)
{
    size_t w = b->cols + 1;
    int x, y;
    b->sat = calloc(w * (b->rows + 1), sizeof *b->sat);
    for (y = 0; y < b->rows; y++)
        for (x = 0; x < b->cols; x++)
            b->sat[(size_t)(y + 1) * w + (x + 1)] =
                (b->run[(size_t) y * b->cols + x] == 0)
                + b->sat[(size_t) y * w + (x + 1)]
                + b->sat[(size_t)(y + 1) * w + x]
                - b->sat[(size_t) y * w + x];
}

static int g_explain_x = -1, g_explain_y = -1;

static elev radius_value(const Band *b, const Rays *r, int radius,
                          double grad_min, int barrier, int x0, int y0)
{
    int explain = (x0 == g_explain_x && y0 == g_explain_y);
    elev lev[MAX_LEVELS];
    float dst[MAX_LEVELS];
    int first[MAX_LEVELS];       /* the nearest-first index of the nearest in sight */
    int nlev = 0, i, j, k, t, W = 2 * radius + 1;
    double best = -1e30, out = 0;

    if (have(b, x0, y0))
        return b->v[(size_t) y0 * b->cols + x0];
    if (sat_count(b, x0 - radius, y0 - radius, x0 + radius, y0 + radius) == 0)
        return OUT_OF_REACH;

    /*
     * What is wanted is, for each distinct elevation, the nearest of its cells
     * in sight - and of those, the MAX_LEVELS nearest. Nearness is the index in
     * the nearest-first order of the offsets, which is the order a walk of them
     * would meet the cells in, ties and all, so the answer is the one that walk
     * gives.
     *
     * The circle is met a row at a time instead, the rows outward from the
     * cell's own so that the near levels are found early, and along each row
     * only the constraints, by the run table. A constraint whose level is
     * already held at a nearer index cannot change anything, and neither can a
     * new level farther than all MAX_LEVELS held: no line of sight is walked to
     * either, and most of the walking was to those.
     */
    for (t = 0; t <= 2 * radius; t++) {
        int dy = (t & 1) ? (t + 1) / 2 : -(t / 2);
        int y = y0 + dy, xs, xe, x;
        const unsigned char *run;
        if (y < 0 || y >= b->rows) continue;
        xs = x0 - r->half[abs(dy)]; xe = x0 + r->half[abs(dy)];
        if (xs < 0) xs = 0;
        if (xe >= b->cols) xe = b->cols - 1;
        run = b->run + (size_t) y * b->cols;
        for (x = xs; x <= xe; ) {
            int d = run[x], oi, p, blk = 0, worst = -1;
            const Offset *o;
            elev val;
            if (d) { x += d; continue; }
            oi = r->rank[(dy + radius) * W + (x - x0 + radius)];
            val = b->v[(size_t) y * b->cols + x];
            x++;
            for (k = 0; k < nlev; k++)
                if (lev[k] == val) break;
            if (k < nlev) {
                if (oi > first[k]) continue;
            } else if (nlev == MAX_LEVELS) {
                for (worst = 0, i = 1; i < nlev; i++)
                    if (first[i] > first[worst]) worst = i;
                if (oi > first[worst]) continue;
            }
            o = &r->off[oi];
            for (p = 0; p < o->n; p++) {
                int px = r->px[o->first + p], py = r->py[o->first + p];
                int adx = abs(px - o->dx), ady = abs(py - o->dy);
                /*
                 * Near the target use the exact mask, so a constraint is never
                 * hidden behind its own widening; everywhere else use the widened
                 * one. Chebyshev, because the dilation is square.
                 */
                int hit = ((adx > barrier || ady > barrier)
                           ? blocks(b, x0 + px, y0 + py)
                           : have(b, x0 + px, y0 + py));
                if (hit) {
                    blk = 1;
                    break;
                }
            }
            if (blk)
                continue;
            if (k < nlev)
                first[k] = oi;
            else if (nlev < MAX_LEVELS) {
                lev[nlev] = val; first[nlev] = oi; nlev++;
            } else {
                lev[worst] = val; first[worst] = oi;
            }
        }
    }
    /* nearest first, as the pairs below are taken in that order */
    for (i = 1; i < nlev; i++) {
        elev lv = lev[i];
        int fi = first[i];
        for (j = i - 1; j >= 0 && first[j] > fi; j--) {
            lev[j + 1] = lev[j]; first[j + 1] = first[j];
        }
        lev[j + 1] = lv; first[j + 1] = fi;
    }
    for (i = 0; i < nlev; i++) {
        const Offset *o = &r->off[first[i]];
        dst[i] = o->dist;
        if (explain)
            fprintf(stderr, "    sees %8.2f m at %6.2f cells, offset %+d%+d\n",
                    lev[i], o->dist, o->dx, o->dy);
    }

    for (i = 0; i < nlev; i++)
        for (j = 0; j < nlev; j++) {
            double g;
            if (lev[j] <= lev[i]) continue;
            g = (double)(lev[j] - lev[i]) / (dst[j] + dst[i]);
            if (g > best) {
                best = g;
                out = ((double) lev[i] * dst[j] + (double) lev[j] * dst[i])
                    / (dst[i] + dst[j]);
            }
        }
    if (explain)
        fprintf(stderr, "    %d distinct elevations in sight, steepest %.4f "
                "(floor %.4f) -> %s %.1f\n", nlev, best, grad_min,
                best <= grad_min ? "declined" : "value", out);
    /*
     * Nothing in sight at all, rather than nothing worth interpolating between.
     * The box test above is a square, so it lets through cells whose only
     * constraint is out at radius * sqrt(2); this is the exact answer, and it
     * costs nothing because the rays have already been walked.
     */
    if (nlev == 0)
        return OUT_OF_REACH;
    if (nlev == 1)
        return ONE_LEVEL;
    /*
     * The floor is metres per cell, so what it demands of a pair grows with how
     * far apart they are: at radius 60 it asks for 6 m of fall, at 120 for 12,
     * and on gentle ground that rejects pairs which are perfectly good evidence.
     * It was 0.1 to August 2026, from the original. Measured on the box inside
     * N32E067_Ellarca, dropping it to 0.02 takes the first pass from 32.71% of
     * the described area to 36.42% at radius 60, and from 55.86% to 74.82% at
     * radius 120 - where it was declining 18.95% of the area on this test alone.
     * Below 0.02 nothing further changes, at either radius.
     *
     * The floor wants to be a total drop rather than a rate, or scaled by the
     * pair's separation. That is the better fix and is not this one.
     */
    if (best <= grad_min)
        return NO_ELEV;
    return (elev) out;
}

/* ------------------------------------------------------------------ pass 2 */

/*
 * The second pass's raster-sized arrays, and where they live.
 *
 * In memory, as malloc and calloc would give them - always, in the library.
 * The binary can be told to keep any that will not fit in what is left of
 * --max-mem in a file instead, mapped into memory, so the solve for a raster
 * too large to hold is the same solve: the same code over the same arrays,
 * the kernel paging them in and out as the sweeps go past. Every step of it
 * reads and writes whole rows in order or tiles of them, so what it pages is
 * a pass over the file rather than a scatter across it. A raster forced out
 * of core is then the raster solved whole, to the bit - which the banded
 * approximation it replaces never was: on zone-ellarca a tenth of a percent
 * of cells off by hundreds of metres, every one on a band join or in ground
 * the coarse grid it decided void on took for void.
 *
 * A file is created in the directory given, unlinked at once - it is never
 * seen, and goes when the process does however it goes - and sized with
 * ftruncate, so it reads as zeros: calloc's promise, kept. On Windows it is
 * opened delete-on-close and sized by the mapping, to the same effect.
 */
static struct {
    int on;                 /* files allowed at all: the binary, out of core */
    double left;            /* bytes of the budget not yet taken in memory */
    double filed;           /* bytes ever put in files, for the log */
    const char *dir;
    struct { void *p; size_t n; double charge; int file; } *a;
    int na, cap;
} big;

#ifndef ISOFILL_NO_MAIN
#ifdef _WIN32
static void *map_file(const char *dir, size_t n)
{
    static unsigned serial;
    char path[4096];
    HANDLE f = INVALID_HANDLE_VALUE, m;
    void *p;
    int tries;
    for (tries = 0; tries < 100 && f == INVALID_HANDLE_VALUE; tries++) {
        if (snprintf(path, sizeof path, "%s/isofill-pass2-%lu-%u", dir,
                     (unsigned long) GetCurrentProcessId(), serial++) >= (int) sizeof path)
            return NULL;    /* cut short, it names some other directory */
        f = CreateFileA(path, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_NEW,
                        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (f == INVALID_HANDLE_VALUE && GetLastError() != ERROR_FILE_EXISTS) return NULL;
    }
    if (f == INVALID_HANDLE_VALUE) return NULL;
    /* the mapping extends the file to n, in zeros; the view holds the file
     * open, so the handles can go and the file with the view */
    m = CreateFileMappingA(f, NULL, PAGE_READWRITE, (DWORD) ((unsigned long long) n >> 32),
                           (DWORD) n, NULL);
    p = m ? MapViewOfFile(m, FILE_MAP_ALL_ACCESS, 0, 0, n) : NULL;
    if (m) CloseHandle(m);
    CloseHandle(f);
    return p;
}

static void unmap_file(void *p, size_t n)
{
    (void) n;
    UnmapViewOfFile(p);
}
#else
static void *map_file(const char *dir, size_t n)
{
    char path[4096];
    void *p;
    int fd;
    if (snprintf(path, sizeof path, "%s/isofill-pass2-XXXXXX", dir) >= (int) sizeof path)
        return NULL;        /* cut short, it names some other directory */
    fd = mkstemp(path);
    if (fd < 0) return NULL;
    unlink(path);
    if (ftruncate(fd, (off_t) n) != 0) { close(fd); return NULL; }
    p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    return p == MAP_FAILED ? NULL : p;
}

static void unmap_file(void *p, size_t n)
{
    munmap(p, n);
}
#endif
#endif

/*
 * n bytes, taken from the budget as charge bytes: n, but less for an array
 * whose pages are written only in part and committed only where written
 * (tp_vector). Where the charge will not fit it goes in a file, and a file
 * read where it was never written is a hole, so that costs no more either.
 */
static void *big_alloc_c(size_t n, int zero, double charge)
{
    void *p = NULL;
    int file = 0;
    if (big.on && charge > big.left) {
#ifndef ISOFILL_NO_MAIN
        p = map_file(big.dir ? big.dir : ".", n);
        if (!p) return NULL;
        file = 1;
        big.filed += (double) n;
#endif
    } else {
        p = zero ? calloc(n ? n : 1, 1) : malloc(n ? n : 1);
        if (!p) return NULL;
        if (big.on) big.left -= charge;
    }
    if (big.on) {
        if (big.na == big.cap) {
            int cap = big.cap ? 2 * big.cap : 64;
            void *a = realloc(big.a, (size_t) cap * sizeof *big.a);
            if (!a) {
#ifndef ISOFILL_NO_MAIN
                if (file) unmap_file(p, n); else
#endif
                free(p);
                return NULL;
            }
            big.a = a; big.cap = cap;
        }
        big.a[big.na].p = p; big.a[big.na].n = n; big.a[big.na].charge = charge;
        big.a[big.na].file = file;
        big.na++;
    }
    return p;
}

static void *big_alloc(size_t n, int zero)
{
    return big_alloc_c(n, zero, (double) n);
}

static void big_free(void *p)
{
    int i;
    if (!p) return;
    for (i = 0; i < big.na; i++)
        if (big.a[i].p == p) {
#ifndef ISOFILL_NO_MAIN
            if (big.a[i].file) unmap_file(p, big.a[i].n);
            else
#endif
            { free(p); big.left += big.a[i].charge; }
            big.a[i] = big.a[--big.na];
            return;
        }
    free(p);                /* one made before the files were allowed */
}

struct LineOff_;
static int diffuse(elev *v, unsigned char **water, unsigned char **mask,
                   unsigned char **wall, int cols, int rows, int edge_void,
                   unsigned char *pin, const struct LineOff_ *lo, const isofill_params *pp);

/*
 * Pass 2 the way the original ran it. It never saw more than one tile: 512
 * square with a margin of 128, both passes over the 768 window, and only the
 * central 512 kept - surroundTile and extractSubtile in ElevationTile.pm. That
 * bound is not incidental. Every row and column is anchored at zero beyond its
 * ends, so the length of the line decides how far a value carries, and a whole
 * zone is a row of 86401 cells where the original's was 768. Run unbounded, a
 * single filled cell in the water spreads down its whole row and column: on
 * alved, pass 1 leaves 2.30% of the water carrying elevation and pass 2 takes
 * that to 9.67%.
 *
 * The window is expressed in radii rather than cells so it holds at any
 * resolution - the original's 512 and 128 are 25.6 and 6.4 times its radius of
 * 20.
 */

/*
 * Pass 2 over a raster too large to hold. The column interpolation needs whole
 * columns and the row interpolation needs whole rows, so the columns go to two
 * temporaries in vertical strips, and the rows are then streamed against them.
 * Only the column results are stored - a row is interpolated in memory as it is
 * combined.
 */


/* ------------------------------------------------- pass 2, by diffusion */

/*
 * The linear pass above is continuous in height and not in slope. It
 * interpolates along each row and each column and blends the two, so the
 * surface is piecewise linear and its derivative jumps at every anchor. A
 * hillshade is a derivative, so each of those joints draws an edge, and the
 * edges run along rows and columns because the segments do - which is why
 * sparse ground comes out looking like a circuit diagram rather than a
 * landscape. Measured on a box inside N32E067_Ellarca, where the first pass
 * answers a third of the ground, the artefact covers most of the rest.
 *
 * This solves Laplace's equation instead: every cell the first pass answered is
 * held fixed, and the rest relax to the mean of their four neighbours. The
 * result is smooth in the derivative and has no preferred direction. It is also
 * the same surface to within a metre - on that box the median difference is 0 m
 * and the 95th percentile 3 m - because it is not inventing different terrain,
 * only removing the creases.
 *
 * A cell beyond the edge of the raster counts as zero, which is what the linear
 * pass does by anchoring every row and column one step past its ends, and is
 * what lets open water come out at zero where the sea runs off the side of a
 * zone. Water enclosed by its own coastline needs no such help: bounded by
 * cells at zero on all sides, Laplace gives zero throughout without being told.
 *
 * Solved coarse to fine. Relaxation moves information one cell per sweep, so
 * over a gap five hundred cells wide a fine-grid solve would take thousands of
 * sweeps; each level here starts from the level above and only has to add the
 * detail that level could not carry.
 *
 * And then settled, because the pyramid alone is a start and not a solve. A
 * coarse cell is fixed if any cell under it is, at the mean of those, so a
 * coast drawn as a 0 contour two cells from high ground answered inland is a
 * coarse coast at half the land's height, and the 24 sweeps a level cannot
 * pull back what that put into the ground beyond it: on zone-ellarca, strips
 * between such a coast and the edge of the drawn area, whose whole boundary is
 * zero, came out at up to 329 m, and a closed ring at 2350 m held a 54 m dent.
 * Laplace's answer never leaves the range of its boundary, so both are plainly
 * wrong. More sweeps at the finest level do settle it, but slowly over wide
 * ground, and a sweep that moves little says nothing about how far is left:
 * over a region n cells across what remains can be n/6 times the last step.
 * So the pyramid is the start, and multigrid cycles finish it - the residual
 * restricted down the same pyramid, a correction solved for there and carried
 * back up bilinearly - repeated until a cycle moves no cell by 3 mm, or the
 * cycles stall. Within 4 mm of an exact solve on gobras and ellarca at 3
 * arcseconds, and 5.5 cm on ellarca's 2x2 at 1, in basins wide and nearly
 * flat. 3 mm because a cycle takes out about two thirds of what is left, not
 * all of it: at 1 cm, with a cruder carry, a ring 200 cells across was left
 * 8 cm below the contour around it.
 */


#define DIFFUSE_SWEEPS 24        /* red and black pairs, at each level */
#define DIFFUSE_COARSE 200       /* at the coarsest, which is small and cheap */
#define DIFFUSE_MIN    24        /* stop coarsening below this on either side */
/* cells below which a pass 2 loop runs on one thread. Starting a team for a
 * level a few dozen cells across costs more than the sweep: on a 200 cell box
 * at 3", most of what the second pass took */
#define PAR_MIN        65536
#define CYCLE_SMOOTH   2         /* red and black pairs each way, a level, a cycle */
#define CYCLE_TOL      0.003f    /* metres: done when a cycle can have moved no cell of the finest level
                                  * further - the largest moves of its stages there, summed, a bound */
#define CYCLE_CAP      60        /* cycles at most, if never settled */
#define CYCLE_COARSE   30        /* sweeps at the coarsest level, a cycle: a correction, not the answer */

static int is_unset(elev v)
{
    return v == NO_ELEV || v == OUT_OF_REACH || v == ONE_LEVEL;
}

/*
 * One half of a red-black Gauss-Seidel sweep. Red and black cells never
 * neighbour each other, so each half is safely parallel and each reads values
 * the other half has already updated - which converges about twice as fast as
 * Jacobi and needs no second array.
 */
/*
 * The weight a cell's own value carries against its neighbours' sum: four, the
 * neighbours beyond the raster counting as zero - or, with the edge mirrored
 * (mir), the number of neighbours it has, so a cell on the edge is the mean of
 * those and the ground runs on past the edge level rather than down to zero.
 * Mirrored is for a raster that is a piece of a larger drawn area; see
 * edge_void in isofill.h.
 */
static inline float edge_diag(int x, int y, int cols, int rows, int mir)
{
    int n;
    if (!mir) return 4.0f;
    n = (y > 0) + (y < rows - 1) + (x > 0) + (x < cols - 1);
    /* a raster of one cell: nothing to relax towards, and no zero to divide by */
    return (float) (n ? n : 1);
}

/*
 * A wall (--wall): a cell the solve leaves out, marked 2 in the finest level's
 * fixed flags. Its neighbours do not count it, in their sum or their weight -
 * Neumann across it, so the ground either side of a cliff is solved from its
 * own side and does not diffuse through. Only the finest level has walls; the
 * coarse levels only propose corrections, which the finest level's own
 * equation, wall and all, then takes or leaves (cycle_prolong's line search).
 *
 * wsum is the four neighbours' sum without the walls among them, and how many
 * there were; with none it is the sum the solve always took, in the same
 * order, so a raster with no wall comes out the same to the bit.
 */
#define WALL 2
#define FIX_ZERO 4               /* fx: held at zero - outside the mask, water, the void */

static inline float wsum(const float *z, const unsigned char *fx, int cols, int rows,
                         int x, int y, size_t k, int *walls)
{
    float s = 0.0f;
    int n = 0;
    if (y > 0)        { if (fx[k - (size_t) cols] == WALL) n++; else s += z[k - (size_t) cols]; }
    if (y < rows - 1) { if (fx[k + (size_t) cols] == WALL) n++; else s += z[k + (size_t) cols]; }
    if (x > 0)        { if (fx[k - 1] == WALL) n++; else s += z[k - 1]; }
    if (x < cols - 1) { if (fx[k + 1] == WALL) n++; else s += z[k + 1]; }
    *walls = n;
    return s;
}

static void gs_half(float *z, const unsigned char *fx, int cols, int rows,
                    int parity, float relax_w, int mir, int wl)
{
    int y;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if ((size_t) cols * rows >= PAR_MIN)
#endif
    for (y = 0; y < rows; y++) {
        size_t r = (size_t) y * cols;
        int x;
        for (x = (y + parity) & 1; x < cols; x += 2) {
            size_t k = r + (size_t) x;
            float s;
            if (fx[k]) continue;
            if (wl) {
                int nw;
                float d;
                s = wsum(z, fx, cols, rows, x, y, k, &nw);
                if (nw) {
                    d = edge_diag(x, y, cols, rows, mir) - (float) nw;
                    if (d > 0.0f) z[k] = s / d;
                    continue;
                }
            } else {
                s  = (y > 0)        ? z[k - (size_t) cols] : 0.0f;
                s += (y < rows - 1) ? z[k + (size_t) cols] : 0.0f;
                s += (x > 0)        ? z[k - 1]             : 0.0f;
                s += (x < cols - 1) ? z[k + 1]             : 0.0f;
            }
            z[k] = mir ? s * (relax_w * 4.0f / edge_diag(x, y, cols, rows, 1)) : s * relax_w;
        }
    }
}

static void gs_sweeps(float *z, const unsigned char *fx, int cols, int rows,
                      int n, int level, int mir, int wl)
{
    const float w = 0.25f;
    int i;
    (void) level;
    for (i = 0; i < n; i++) {
        gs_half(z, fx, cols, rows, 0, w, mir, wl);
        gs_half(z, fx, cols, rows, 1, w, mir, wl);
    }
}

/*
 * The tiles of a level with a free cell in them. A tile without one has
 * nothing to move and nothing left unsolved, so passing it over is exact, and
 * most of a raster is such tiles - the first pass answers the ground near
 * contours whole.
 */
#define CYCLE_TILE 64

typedef struct {
    int n, tc;
    int *t;
} Tiles;

static int tiles_of(const unsigned char *fx, int cols, int rows, Tiles *T)
{
    int tr = (rows + CYCLE_TILE - 1) / CYCLE_TILE, y;
    unsigned char *has;
    T->tc = (cols + CYCLE_TILE - 1) / CYCLE_TILE;
    T->n = 0;
    has = calloc((size_t) tr * T->tc, 1);
    T->t = malloc((size_t) tr * T->tc * sizeof *T->t);
    if (!has || !T->t) { free(has); free(T->t); T->t = NULL; return -2; }
    for (y = 0; y < rows; y++) {
        size_t r = (size_t) y * cols;
        int x;
        for (x = 0; x < cols; x++)
            if (!fx[r + x]) has[(size_t) (y / CYCLE_TILE) * T->tc + x / CYCLE_TILE] = 1;
    }
    for (y = 0; y < tr * T->tc; y++)
        if (has[y]) T->t[T->n++] = y;
    free(has);
    return 0;
}

#define TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1) do { \
        int t_ = (T)->t[i]; \
        y0 = (t_ / (T)->tc) * CYCLE_TILE; x0 = (t_ % (T)->tc) * CYCLE_TILE; \
        y1 = y0 + CYCLE_TILE; x1 = x0 + CYCLE_TILE; \
        if (y1 > (rows)) y1 = (rows); \
        if (x1 > (cols)) x1 = (cols); \
    } while (0)

/*
 * A half sweep of 4u - (the four neighbours) = b, for the correction a cycle
 * solves on a coarse level; b is NULL at the finest, where the equation is the
 * surface's own. Tiles of one colour's half sweep never touch each other's
 * cells, so they go in parallel. Returns how far a cell moved at most.
 */
static float cycle_half(float *u, const float *b, const unsigned char *fx,
                        int cols, int rows, const Tiles *T, int parity, int mir, int wl)
{
    int i;
    float most = 0.0f;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(max:most) if ((size_t) T->n * CYCLE_TILE * CYCLE_TILE >= PAR_MIN)
#endif
    for (i = 0; i < T->n; i++) {
        int y0, y1, x0, x1, y;
        TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
        for (y = y0; y < y1; y++) {
            size_t r = (size_t) y * cols;
            int x;
            for (x = x0 + ((x0 + y + parity) & 1); x < x1; x += 2) {
                size_t k = r + (size_t) x;
                float s, v, d;
                int nw = 0;
                if (fx[k]) continue;
                if (wl) {
                    s = wsum(u, fx, cols, rows, x, y, k, &nw);
                } else {
                    s  = (y > 0)        ? u[k - (size_t) cols] : 0.0f;
                    s += (y < rows - 1) ? u[k + (size_t) cols] : 0.0f;
                    s += (x > 0)        ? u[k - 1]             : 0.0f;
                    s += (x < cols - 1) ? u[k + 1]             : 0.0f;
                }
                if (nw) {
                    float dg = edge_diag(x, y, cols, rows, mir) - (float) nw;
                    if (dg <= 0.0f) continue;
                    v = (s + (b ? b[k] : 0.0f)) / dg;
                } else
                    v = mir ? (s + (b ? b[k] : 0.0f)) / edge_diag(x, y, cols, rows, 1)
                            : (s + (b ? b[k] : 0.0f)) * 0.25f;
                d = v - u[k];
                u[k] = v;
                if (d < 0) d = -d;
                if (d > most) most = d;
            }
        }
    }
    return most;
}

static float cycle_smooth(float *u, const float *b, const unsigned char *fx,
                          int cols, int rows, const Tiles *T, int n, int mir, int wl)
{
    float most = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        float m0 = cycle_half(u, b, fx, cols, rows, T, 0, mir, wl);
        float m1 = cycle_half(u, b, fx, cols, rows, T, 1, mir, wl);
        if (m0 > most) most = m0;
        if (m1 > most) most = m1;
    }
    return most;
}

/*
 * What a level leaves unsolved, gathered into each coarse cell from the sixteen
 * fine cells around it with the weights the correction is carried back with -
 * the transpose of the bilinear carry below, so the coarse equation is the fine
 * one seen through it. Only free cells leave anything; a coarse cell over a
 * fixed one is fixed, and its correction zero.
 */
static inline float cycle_res(const float *u, const float *b, const unsigned char *fx,
                              int cols, int rows, int x, int y, int mir, int wl)
{
    size_t k;
    float s;
    if (x < 0 || y < 0 || x >= cols || y >= rows) return 0.0f;
    k = (size_t) y * cols + (size_t) x;
    if (fx[k]) return 0.0f;
    if (wl) {
        int nw;
        s = wsum(u, fx, cols, rows, x, y, k, &nw);
        if (nw)
            return s + (b ? b[k] : 0.0f) - (edge_diag(x, y, cols, rows, mir) - (float) nw) * u[k];
    }
    s  = (y > 0)        ? u[k - (size_t) cols] : 0.0f;
    s += (y < rows - 1) ? u[k + (size_t) cols] : 0.0f;
    s += (x > 0)        ? u[k - 1]             : 0.0f;
    s += (x < cols - 1) ? u[k + 1]             : 0.0f;
    return s + (b ? b[k] : 0.0f) - edge_diag(x, y, cols, rows, mir) * u[k];
}

static void cycle_restrict(const float *u, const float *b, const unsigned char *fx,
                           int cols, int rows, const Tiles *T,
                           float *cb, const unsigned char *cfx, int ccols, int crows, int mir, int wl)
{
    static const float w[4] = { 0.25f, 0.75f, 0.75f, 0.25f };
    int i;
    memset(cb, 0, (size_t) ccols * crows * sizeof *cb);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if ((size_t) T->n * CYCLE_TILE * CYCLE_TILE >= PAR_MIN)
#endif
    for (i = 0; i < T->n; i++) {
        int y0, y1, x0, x1, cy;
        TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
        for (cy = y0 / 2; cy < (y1 + 1) / 2 && cy < crows; cy++) {
            int cx;
            for (cx = x0 / 2; cx < (x1 + 1) / 2 && cx < ccols; cx++) {
                double sum = 0;
                int dy, dx;
                if (cfx[(size_t) cy * ccols + (size_t) cx]) continue;
                for (dy = 0; dy < 4; dy++)
                    for (dx = 0; dx < 4; dx++)
                        sum += (double) (w[dy] * w[dx])
                             * cycle_res(u, b, fx, cols, rows, 2 * cx - 1 + dx, 2 * cy - 1 + dy, mir, wl);
                cb[(size_t) cy * ccols + (size_t) cx] = (float) sum;
            }
        }
    }
}

/*
 * The coarse correction carried to each free fine cell, bilinearly from the
 * four coarse cells nearest it, and scaled by the step that takes the most
 * error out along it - the one that minimises the energy, alpha = (r . e) /
 * (e . A e), both sums taken from the coarse values with no fine copy of the
 * correction made. The coarse equation is only the fine one seen through the
 * carry where the ground is open; along contours, where coarse cells are fixed
 * and fine ones beside them are not, it is not, and a fixed step there is too
 * long somewhere or too short everywhere. Copying the correction to the four
 * cells under each coarse one was tried first, and took twice as long. Returns
 * how far a cell moved at most.
 */
static inline float cycle_e(const float *ce, int ccols, int crows,
                            const unsigned char *fx, int cols, int rows, int x, int y, int mir)
{
    int ix = x / 2, iy = y / 2, jx, jy;
    float a, b, c, d;
    if (x < 0 || y < 0 || x >= cols || y >= rows || fx[(size_t) y * cols + x]) return 0.0f;
    if (ix >= ccols) ix = ccols - 1;
    if (iy >= crows) iy = crows - 1;
    /* the near coarse cell three quarters, the next one over a quarter, on each
     * axis; a coarse cell beyond the raster is zero, as the cells beyond it are */
    jx = (x & 1) ? ix + 1 : ix - 1;
    jy = (y & 1) ? iy + 1 : iy - 1;
    if (mir) {
        /* mirrored, the coarse cell beyond the edge is the edge cell itself */
        if (jx < 0) jx = 0;
        if (jx >= ccols) jx = ccols - 1;
        if (jy < 0) jy = 0;
        if (jy >= crows) jy = crows - 1;
    }
    a = ce[(size_t) iy * ccols + (size_t) ix];
    b = (jx >= 0 && jx < ccols) ? ce[(size_t) iy * ccols + (size_t) jx] : 0.0f;
    c = (jy >= 0 && jy < crows) ? ce[(size_t) jy * ccols + (size_t) ix] : 0.0f;
    d = (jx >= 0 && jx < ccols && jy >= 0 && jy < crows) ? ce[(size_t) jy * ccols + (size_t) jx] : 0.0f;
    return 0.5625f * a + 0.1875f * (b + c) + 0.0625f * d;
}

static float cycle_prolong(const float *ce, int ccols, int crows, float *u, const float *b,
                           const unsigned char *fx, int cols, int rows, const Tiles *T,
                           double *sums, int mir, int wl)
{
    int i;
    float most = 0.0f;
    double re_all = 0, eae_all = 0;
    float alpha = 1.0f;
    /* no sums: the plain carry, a step of one - a linear cycle, which is what
     * the thin plate's preconditioner has to be (mg_cycle) */
    if (!sums) goto step;
    /* the sums tile by tile, in parallel, and added in tile order so the step
     * is the same however many threads took them: one step for the whole
     * level, the exact line search. A step a tile was tried, and it is not
     * one: taken as each was found a tile read its neighbours half moved, and
     * taken together the steps worked against each other along tile edges */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if ((size_t) T->n * CYCLE_TILE * CYCLE_TILE >= PAR_MIN)
#endif
    for (i = 0; i < T->n; i++) {
        int y0, y1, x0, x1, y;
        double re = 0, eae = 0;
        TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
        for (y = y0; y < y1; y++) {
            int x;
            for (x = x0; x < x1; x++) {
                size_t k = (size_t) y * cols + (size_t) x;
                float e, s, ae, dg;
                int nw = 0;
                if (fx[k]) continue;
                e = cycle_e(ce, ccols, crows, fx, cols, rows, x, y, mir);
                if (e == 0.0f) continue;
                if (wl) {
                    s = wsum(u, fx, cols, rows, x, y, k, &nw);
                } else {
                    s  = (y > 0)        ? u[k - (size_t) cols] : 0.0f;
                    s += (y < rows - 1) ? u[k + (size_t) cols] : 0.0f;
                    s += (x > 0)        ? u[k - 1]             : 0.0f;
                    s += (x < cols - 1) ? u[k + 1]             : 0.0f;
                }
                /* the weight less the walls beside it; a wall's cycle_e is
                 * zero, as any fixed cell's, so it drops out of the sum below */
                dg = edge_diag(x, y, cols, rows, mir) - (float) nw;
                /* off the raster cycle_e is zero; mirrored, such a
                 * neighbour is no neighbour, and the weight is the count */
                ae = dg * e
                              - cycle_e(ce, ccols, crows, fx, cols, rows, x, y - 1, mir)
                              - cycle_e(ce, ccols, crows, fx, cols, rows, x, y + 1, mir)
                              - cycle_e(ce, ccols, crows, fx, cols, rows, x - 1, y, mir)
                              - cycle_e(ce, ccols, crows, fx, cols, rows, x + 1, y, mir);
                re  += (double) e * ((double) s + (b ? b[k] : 0.0f)
                                     - (double) dg * u[k]);
                eae += (double) e * ae;
            }
        }
        sums[2 * i] = re;
        sums[2 * i + 1] = eae;
    }
    for (i = 0; i < T->n; i++) { re_all += sums[2 * i]; eae_all += sums[2 * i + 1]; }
    if (eae_all <= 0) return 0.0f;
    alpha = (float) (re_all / eae_all);
step:
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(max:most) if ((size_t) T->n * CYCLE_TILE * CYCLE_TILE >= PAR_MIN)
#endif
    for (i = 0; i < T->n; i++) {
        int y0, y1, x0, x1, y;
        TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
        for (y = y0; y < y1; y++) {
            int x;
            for (x = x0; x < x1; x++) {
                size_t k = (size_t) y * cols + (size_t) x;
                float d;
                if (fx[k]) continue;
                d = alpha * cycle_e(ce, ccols, crows, fx, cols, rows, x, y, mir);
                u[k] += d;
                if (d < 0) d = -d;
                if (d > most) most = d;
            }
        }
    }
    return most;
}

/*
 * Coarsen by two. A coarse cell is fixed only if one of the four under it was,
 * and takes the mean of those rather than of all four - so a contour a single
 * cell wide survives being coarsened instead of being averaged away by the
 * unknown ground around it.
 */
static void diffuse_restrict(const float *z, const unsigned char *fx, int cols, int rows,
                             float *cz, unsigned char *cfx, int ccols, int crows)
{
    int cy;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if ((size_t) ccols * crows * 4 >= PAR_MIN)
#endif
    for (cy = 0; cy < crows; cy++) {
        int cx;
        for (cx = 0; cx < ccols; cx++) {
            int y0 = cy * 2, x0 = cx * 2, dy, dx, nf = 0, na = 0;
            double sf = 0, sa = 0;
            for (dy = 0; dy < 2; dy++)
                for (dx = 0; dx < 2; dx++) {
                    int y = y0 + dy, x = x0 + dx;
                    size_t k;
                    if (y >= rows || x >= cols) continue;
                    k = (size_t) y * cols + (size_t) x;
                    if (fx[k] == WALL) continue;      /* no ground of its own */
                    sa += z[k]; na++;
                    if (fx[k]) { sf += z[k]; nf++; }
                }
            {
                size_t ck = (size_t) cy * ccols + (size_t) cx;
                cfx[ck] = nf ? 1 : 0;
                cz[ck] = (float) (nf ? sf / nf : (na ? sa / na : 0.0));
            }
        }
    }
}

/* Nearest-neighbour, which the sweeps that follow smooth out. */
static void diffuse_prolong(const float *cz, int ccols, int crows,
                            float *z, int cols, int rows)
{
    int y;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if ((size_t) cols * rows >= PAR_MIN)
#endif
    for (y = 0; y < rows; y++) {
        int cy = y / 2, x;
        if (cy >= crows) cy = crows - 1;
        for (x = 0; x < cols; x++) {
            int cx = x / 2;
            if (cx >= ccols) cx = ccols - 1;
            z[(size_t) y * cols + (size_t) x] = cz[(size_t) cy * ccols + (size_t) cx];
        }
    }
}

#define DIFFUSE_LEVELS 24

/*
 * Which of the cells the first pass could not reach are void, and which are
 * pockets.
 *
 * Holding every OUT_OF_REACH cell at zero is too blunt. It suppresses the large
 * empty regions, which is wanted, and also punches a pit into every gap between
 * contours that happens to be wider than the radius, which is not: the fill
 * then ramps from the surrounding contour down to zero across sixty cells, a
 * gradient of a fifth, and hillshades as a dark blob with no relation to the
 * terrain. On zone-ellarca that was worse than the artefact it was fixing.
 *
 * What separates them is not the verdict but where the region reaches. The void
 * runs to the edge of the drawn area - ground the contours never described at
 * all; a pocket is enclosed by ground the first pass answered. That is the same
 * distinction demLandClamp.py draws between the sea and an inland lake, by
 * flooding from the edge and keeping what it reaches.
 *
 * Flooded by scanline sweeps rather than a queue: a queue over a region of a
 * hundred million cells wants more memory than the solve does, while forward
 * and backward sweeps carry a flag the length of a run at a time and converge
 * in a handful of passes on shapes this simple.
 */
static int mark_void(const unsigned char *oor, const unsigned char *mask,
                     int cols, int rows, int edge_void, unsigned char **out)
{
    unsigned char *vd = big_alloc((size_t) cols * rows, 1);
    int y, x, pass, changed;
    *out = NULL;
    if (!vd) return -2;

    /* seeds: outside the drawn area, and the raster edge, which the linear pass
     * anchors at zero one step beyond - unless the caller says the edge is not
     * the end of the drawn ground (edge_void 0), and marks with the mask the
     * stretches of it that are */
    for (y = 0; y < rows; y++)
        for (x = 0; x < cols; x++) {
            size_t k = (size_t) y * cols + (size_t) x;
            if (mask && !mask[k]) vd[k] = 1;
            else if (edge_void && oor[k] &&
                     (y == 0 || x == 0 || y == rows - 1 || x == cols - 1)) vd[k] = 1;
        }

    for (pass = 0; pass < 64; pass++) {
        changed = 0;
        for (y = 0; y < rows; y++)
            for (x = 0; x < cols; x++) {
                size_t k = (size_t) y * cols + (size_t) x;
                if (vd[k] || !oor[k]) continue;
                if ((x && vd[k - 1]) || (y && vd[k - (size_t) cols]))
                    { vd[k] = 1; changed = 1; }
            }
        for (y = rows - 1; y >= 0; y--)
            for (x = cols - 1; x >= 0; x--) {
                size_t k = (size_t) y * cols + (size_t) x;
                if (vd[k] || !oor[k]) continue;
                if ((x < cols - 1 && vd[k + 1]) ||
                    (y < rows - 1 && vd[k + (size_t) cols]))
                    { vd[k] = 1; changed = 1; }
            }
        if (!changed) break;
    }
    *out = vd;
    return 0;
}

/*
 * Solve, given the finest level already classified: z holds the fixed values
 * and zero elsewhere, fx says which is which. Coarse to fine over a pyramid,
 * because relaxation moves information one cell per sweep.
 */
static int solve_pyramid(float *z0, unsigned char *fx0, int cols, int rows, int mir, int wl)
{
    float *z[DIFFUSE_LEVELS];
    unsigned char *fx[DIFFUSE_LEVELS];
    int lc[DIFFUSE_LEVELS], lr[DIFFUSE_LEVELS];
    int n = 1, i;

    z[0] = z0; fx[0] = fx0; lc[0] = cols; lr[0] = rows;
    while (n < DIFFUSE_LEVELS &&
           lc[n - 1] > DIFFUSE_MIN && lr[n - 1] > DIFFUSE_MIN) {
        int cc = (lc[n - 1] + 1) / 2, cr = (lr[n - 1] + 1) / 2;
        z[n] = big_alloc((size_t) cc * cr * sizeof *z[n], 0);
        fx[n] = big_alloc((size_t) cc * cr, 0);
        if (!z[n] || !fx[n]) { big_free(z[n]); big_free(fx[n]); goto oom; }
        diffuse_restrict(z[n - 1], fx[n - 1], lc[n - 1], lr[n - 1],
                         z[n], fx[n], cc, cr);
        lc[n] = cc; lr[n] = cr;
        n++;
    }

    gs_sweeps(z[n - 1], fx[n - 1], lc[n - 1], lr[n - 1], DIFFUSE_COARSE, n - 1, mir, wl && n == 1);
    for (i = n - 2; i >= 0; i--) {
        size_t m = (size_t) lc[i] * lr[i], j;
        float *fine = (i == 0) ? NULL : big_alloc(m * sizeof *fine, 0);
        if (i && !fine) goto oom;
        if (!fine) {
            /* the finest level is the caller's array. Prolong into the unknowns
             * in place: a whole extra copy of it, at four bytes a cell, is the
             * difference between holding a zone and not */
            int cy, cx;
            for (cy = 0; cy < lr[i]; cy++) {
                int py = cy / 2; if (py >= lr[i + 1]) py = lr[i + 1] - 1;
                for (cx = 0; cx < lc[i]; cx++) {
                    size_t k = (size_t) cy * lc[i] + (size_t) cx;
                    int px = cx / 2; if (px >= lc[i + 1]) px = lc[i + 1] - 1;
                    if (!fx[i][k])
                        z[i][k] = z[i + 1][(size_t) py * lc[i + 1] + (size_t) px];
                }
            }
            (void) j;
        } else {
            diffuse_prolong(z[i + 1], lc[i + 1], lr[i + 1], fine, lc[i], lr[i]);
            for (j = 0; j < m; j++) if (fx[i][j]) fine[j] = z[i][j];
            big_free(z[i]);
            z[i] = fine;
        }
        gs_sweeps(z[i], fx[i], lc[i], lr[i], DIFFUSE_SWEEPS, i, mir, wl && i == 0);
    }

    /*
     * The cycles. The coarse levels' values are done with, so their arrays
     * hold each cycle's correction instead, and b the right side it solves for.
     */
    if (n > 1) {
        float *b[DIFFUSE_LEVELS] = { 0 }, was[3] = { 1e30f, 1e30f, 1e30f };
        double *sums = NULL;
        Tiles T[DIFFUSE_LEVELS];
        int cycle, bad = 0;
        memset(T, 0, sizeof T);
        for (i = 0; i < n && !bad; i++) {
            if (i && !(b[i] = big_alloc((size_t) lc[i] * lr[i] * sizeof *b[i], 0))) bad = 1;
            if (!bad && tiles_of(fx[i], lc[i], lr[i], &T[i]) != 0) bad = 1;
        }
        /* two sums a tile for the line search, at the level with the most tiles,
         * which is the finest: halving a level never adds a tile */
        if (!bad && !(sums = malloc((2 * (size_t) T[0].n + 2) * sizeof *sums))) bad = 1;
        for (cycle = 0; !bad && cycle < CYCLE_CAP; cycle++) {
            float moved = cycle_smooth(z[0], NULL, fx[0], lc[0], lr[0], &T[0], CYCLE_SMOOTH, mir, wl);
            for (i = 0; i < n - 1; i++) {
                if (i > 0) cycle_smooth(z[i], b[i], fx[i], lc[i], lr[i], &T[i], CYCLE_SMOOTH, mir, 0);
                cycle_restrict(z[i], i ? b[i] : NULL, fx[i], lc[i], lr[i], &T[i],
                               b[i + 1], fx[i + 1], lc[i + 1], lr[i + 1], mir, wl && i == 0);
                memset(z[i + 1], 0, (size_t) lc[i + 1] * lr[i + 1] * sizeof *z[i + 1]);
            }
            cycle_smooth(z[n - 1], b[n - 1], fx[n - 1], lc[n - 1], lr[n - 1], &T[n - 1], CYCLE_COARSE, mir, 0);
            for (i = n - 2; i >= 0; i--) {
                float m = cycle_prolong(z[i + 1], lc[i + 1], lr[i + 1], z[i], i ? b[i] : NULL,
                                        fx[i], lc[i], lr[i], &T[i], sums, mir, wl && i == 0);
                float p = cycle_smooth(z[i], i ? b[i] : NULL, fx[i], lc[i], lr[i], &T[i], CYCLE_SMOOTH, mir,
                                       wl && i == 0);
                if (i == 0) moved += m + p;
            }
            if (moved < CYCLE_TOL) break;
            /* or stalled: three cycles that between them took out less than a
             * tenth. Wide flat basins converge slowly, and on ellarca's 2x2 at
             * 1" the cycles sat at 7 mm a cycle from the 15th to the cap, the
             * ground within 3.5 cm of exact all along */
            if (moved > 0.9f * was[2]) break;
            was[2] = was[1]; was[1] = was[0]; was[0] = moved;
        }
        for (i = 0; i < n; i++) { big_free(b[i]); free(T[i].t); }
        free(sums);
        if (bad) goto oom;
    }
    for (i = 1; i < n; i++) { big_free(z[i]); big_free(fx[i]); }
    return 0;
oom:
    /* the coarse levels this had built; z[0] and fx[0] are the caller's */
    for (i = 1; i < n; i++) { big_free(z[i]); big_free(fx[i]); }
    return -2;
}

#ifndef ISOFILL_NO_MAIN   /* the binary's alone */
/*
 * What diffuse needs, in megabytes, to hold a raster of this size: the caller's
 * Int16 buffer, a float and a byte a cell for the solve, and a third again for
 * the pyramid above it. The out-of-reach and void flags are gone by the time
 * the pyramid is built, so they do not set the peak.
 */
static double diffuse_mb(int cols, int rows, int masks)
{
    double cells = (double) cols * rows;
    /*
     * The values and the fixed flag, a third again for the pyramid, and the two
     * mask rasters the caller reads whole and this holds until they have been
     * classified. Leaving those two out understated zone-axian by 4.2 GB.
     * The cycles' right sides, a third of a float a cell, come after the masks
     * are let go, so the peak is still this one. masks is how many of those
     * there are: water and mask, and a wall's (0.16.0) a third.
     */
    return (cells * ((4.0 + 1.0) * (1.0 + 1.0 / 3.0) + (double) masks)) / (1024 * 1024);
}
#endif

/*
 * A wall cell's own value, once the ground either side of it is solved: the
 * highest of its neighbours that are not walls - the top of the cliff, which
 * is where OSM draws one. A few passes, for a wall two cells thick where a
 * line turns; one walled in on every side is left at what it had.
 */
static void wall_values(float *z, unsigned char *fx, int cols, int rows)
{
    const unsigned char valued = 3;    /* this pass's; not taken from until the next */
    int pass, y, x, left = 1;
    for (pass = 0; pass < 4 && left; pass++) {
        left = 0;
        for (y = 0; y < rows; y++)
            for (x = 0; x < cols; x++) {
                size_t k = (size_t) y * cols + (size_t) x;
                size_t nb[4];
                float best = 0.0f;
                int n = 0, any = 0, j;
                if (fx[k] != WALL) continue;
                if (y > 0) nb[n++] = k - (size_t) cols;
                if (y < rows - 1) nb[n++] = k + (size_t) cols;
                if (x > 0) nb[n++] = k - 1;
                if (x < cols - 1) nb[n++] = k + 1;
                for (j = 0; j < n; j++) {
                    if (fx[nb[j]] == WALL || fx[nb[j]] == valued) continue;
                    if (!any || z[nb[j]] > best) best = z[nb[j]];
                    any = 1;
                }
                if (any) { z[k] = best; fx[k] = valued; }
                else left = 1;
            }
        for (y = 0; y < rows; y++)
            for (x = 0; x < cols; x++) {
                size_t k = (size_t) y * cols + (size_t) x;
                if (fx[k] == valued) fx[k] = 1;
            }
    }
}

/* ------------------------------------------------- pass 3, the thin plate */

/*
 * Where each contour cell's line runs. A contour is burned into the cells
 * its line passes through and held at its level at each cell's centre - and
 * the line passes anywhere in the cell, up to half a cell or more from the
 * centre. On 25 m contours a cell or two apart that is metres at every cell,
 * in the pattern of the line's raster steps: the plate, holding those
 * values, made a flat at every contour, and the slope map showed the
 * staircase all the same (danu #408). So each such cell is held instead at
 * its level carried to its centre along the ground's slope - the level plus
 * the gradient times the offset from the line's nearest point to the centre.
 *
 * The offsets come from the lines themselves: each segment walked through
 * the cells it crosses (Amanatides and Woo's traversal, which takes in every
 * cell the burn wrote, since the burn writes cells the line runs through),
 * and each cell holding the line's level given the offset to the nearest
 * point of the segment - of all the segments of its level that cross it, the
 * nearest. A cell no line of its level crosses keeps its level: a lake, a
 * spot height, the foot of a cliff. A level of 0 keeps it too: a shore is
 * where it is drawn, and the ground past it nobody described.
 *
 * Kept in a hash of the cells, not a raster: they are a few per cent of it.
 */
typedef struct {
    size_t key;             /* the cell, or SIZE_MAX for an empty slot */
    union {
        struct { float ox, oy; };   /* the offset, columns then rows */
        uint64_t best;      /* while the lines are walked: see line_offsets */
    };
    float d2;               /* the offset's square */
} LineCell;

typedef struct LineOff_ {
    size_t cap, n;
    LineCell *e;
} LineOff;

static void lineoff_free(LineOff *lo)
{
    if (!lo) return;
    free(lo->e);
    memset(lo, 0, sizeof *lo);
}

static int lineoff_put(LineOff *lo, size_t k, float ox, float oy);

/* twice the slots, every cell put again: kept under two thirds full */
static int lineoff_grow(LineOff *lo)
{
    LineOff n;
    size_t h;
    n.cap = 2 * lo->cap; n.n = 0;
    n.e = malloc(n.cap * sizeof *n.e);
    if (!n.e) return -2;
    memset(n.e, 0xff, n.cap * sizeof *n.e);
    for (h = 0; h < lo->cap; h++)
        if (lo->e[h].key != SIZE_MAX) lineoff_put(&n, lo->e[h].key, lo->e[h].ox, lo->e[h].oy);
    free(lo->e);
    *lo = n;
    return 0;
}

static int lineoff_put(LineOff *lo, size_t k, float ox, float oy)
{
    size_t h;
    float d2 = ox * ox + oy * oy;
    if (3 * (lo->n + 1) > 2 * lo->cap && lineoff_grow(lo) != 0) return -2;
    /* the cell itself, folded: a line's next cell is the next slot or one a
     * row along, so the walk stays in cache */
    h = (k ^ (k / lo->cap)) & (lo->cap - 1);
    for (;;) {
        LineCell *c = lo->e + h;
        if (c->key == SIZE_MAX) {
            c->key = k; c->ox = ox; c->oy = oy; c->d2 = d2; lo->n++;
            return 0;
        }
        if (c->key == k) {
            if (d2 < c->d2) { c->ox = ox; c->oy = oy; c->d2 = d2; }
            return 0;
        }
        h = (h + 1) & (lo->cap - 1);
    }
}

static long long lineoff_find(const LineOff *lo, size_t k)
{
    size_t h = (k ^ (k / lo->cap)) & (lo->cap - 1);
    for (;;) {
        size_t e = lo->e[h].key;
        if (e == k) return (long long) h;
        if (e == SIZE_MAX) return -1;
        h = (h + 1) & (lo->cap - 1);
    }
}

/*
 * The burn takes cells its line only clips at a corner, and some its own
 * walk steps through that the walk above does not: a burned cell of a level
 * the walk did not reach, beside one it did, takes that one's point on the
 * line, if within √2 cells of its centre (a diagonal neighbour's reach).
 * Held at the bare level they were dots in the hillshade.
 */
static int line_fill(LineOff *lo, const float *cons, int has_nd, double nd, int cols, int rows)
{
    LineCell *add = NULL;
    size_t nadd = 0, capadd = 0;
    int y, rc = 0;
    if (!lo->n) return 0;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        LineCell *mine = NULL;
        size_t nm = 0, cm = 0;
        int bad = 0;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
        for (y = 0; y < rows; y++) {
            int x;
            for (x = 0; x < cols; x++) {
                size_t k = (size_t) y * cols + (size_t) x;
                float lev = cons[k], bx = 0, by = 0, bd = 2.0f + 1e-6f;
                int ny, nx, got = 0;
                if (lev == 0.0f || lev == (float) NO_ELEV || (has_nd && lev == (float) nd)
                    || lev != lev || lineoff_find(lo, k) >= 0)
                    continue;
                for (ny = y - 1; ny <= y + 1; ny++) {
                    if (ny < 0 || ny >= rows) continue;
                    for (nx = x - 1; nx <= x + 1; nx++) {
                        size_t j;
                        long long h;
                        float ox, oy, d;
                        if (nx < 0 || nx >= cols || (nx == x && ny == y)) continue;
                        j = (size_t) ny * cols + (size_t) nx;
                        if (cons[j] != lev || (h = lineoff_find(lo, j)) < 0) continue;
                        /* the neighbour's point on the line, from this centre */
                        ox = lo->e[h].ox + (float) (x - nx);
                        oy = lo->e[h].oy + (float) (y - ny);
                        d = ox * ox + oy * oy;
                        if (d < bd) { bd = d; bx = ox; by = oy; got = 1; }
                    }
                }
                if (!got || bad) continue;
                if (nm == cm) {
                    size_t nc = cm ? 2 * cm : 1024;
                    LineCell *t = realloc(mine, nc * sizeof *t);
                    if (!t) { bad = 1; continue; }
                    mine = t; cm = nc;
                }
                mine[nm].key = k; mine[nm].ox = bx; mine[nm].oy = by; mine[nm].d2 = bd;
                nm++;
            }
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            if (bad) rc = -2;
            else if (nm) {
                if (nadd + nm > capadd) {
                    size_t nc = capadd ? capadd : 1024;
                    LineCell *t;
                    while (nc < nadd + nm) nc *= 2;
                    t = realloc(add, nc * sizeof *t);
                    if (!t) rc = -2;
                    else { add = t; capadd = nc; }
                }
                if (nadd + nm <= capadd) {
                    memcpy(add + nadd, mine, nm * sizeof *mine);
                    nadd += nm;
                }
            }
        }
        free(mine);
    }
    if (rc == 0) {
        size_t i;
        for (i = 0; i < nadd && rc == 0; i++)
            rc = lineoff_put(lo, add[i].key, add[i].ox, add[i].oy);
    }
    free(add);
    return rc;
}

/* from the centre of cell (cx, cy) to its nearest point on segment a */
static void line_point(const double *a, long cx, long cy, float *ox, float *oy)
{
    double x0 = a[0], y0 = a[1], dx = a[2] - a[0], dy = a[3] - a[1];
    double l2 = dx * dx + dy * dy, px = cx + 0.5, py = cy + 0.5, u;
    u = l2 > 0 ? ((px - x0) * dx + (py - y0) * dy) / l2 : 0;
    if (u < 0) u = 0;
    if (u > 1) u = 1;
    *ox = (float) (px - (x0 + u * dx));
    *oy = (float) (py - (y0 + u * dy));
}

/* nothing to walk: a segment not a number, or wholly off the raster to one
 * side (lines in another projection, say) */
static int line_off_raster(const double *a, int cols, int rows)
{
    return !isfinite(a[0]) || !isfinite(a[1]) || !isfinite(a[2]) || !isfinite(a[3])
        || (a[0] < 0 && a[2] < 0) || (a[1] < 0 && a[3] < 0)
        || (a[0] >= cols && a[2] >= cols) || (a[1] >= rows && a[3] >= rows);
}

static int line_offsets(const isofill_lines *L, const float *cons, int has_nd, double nd,
                        int cols, int rows, LineOff *lo)
{
    size_t est = 16, *start;
    long long s, kept = 0;
    int i, full = 0;
    memset(lo, 0, sizeof *lo);
    if (!L || L->count <= 0 || !L->points || !L->xy || !L->level) return 0;
    /* where each line's points start */
    start = malloc(((size_t) L->count + 1) * sizeof *start);
    if (!start) return -2;
    start[0] = 0;
    for (i = 0; i < L->count; i++) {
        int j;
        float lev = L->level[i];
        if (lev != 0.0f && !(has_nd && lev == (float) nd))
            for (j = 0; j + 1 < L->points[i]; j++) {
                const double *a = L->xy + 2 * (start[i] + j);
                double d;
                if (line_off_raster(a, cols, rows)) continue;
                /* the cells the walk steps through, no more than the raster
                 * has across it */
                d = fabs(floor(a[2]) - floor(a[0])) + fabs(floor(a[3]) - floor(a[1])) + 1;
                est += (size_t) (d < cols + rows ? d : cols + rows);
            }
        start[i + 1] = start[i] + (size_t) (L->points[i] > 0 ? L->points[i] : 0);
    }
    /* est is every cell the walk visits, more than it keeps: two thirds full at worst */
    for (lo->cap = 1024; lo->cap < est + est / 2; lo->cap *= 2) ;
    lo->e = malloc(lo->cap * sizeof *lo->e);
    if (!lo->e) { free(start); lineoff_free(lo); return -2; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (s = 0; s < (long long) lo->cap; s += 4096) {
        size_t m = lo->cap - (size_t) s < 4096 ? lo->cap - (size_t) s : 4096;
        memset(lo->e + s, 0xff, m * sizeof *lo->e);   /* keys SIZE_MAX, every one */
    }
    if (start[L->count] > UINT32_MAX) { free(start); lineoff_free(lo); return -2; }
    /*
     * The lines walked at once, on every thread. A cell takes the nearest
     * segment's point, the first segment of equals: kept while walking as
     * the square of the distance, its bits above the segment's index below
     * - a positive float orders as its bits do - and the least of them kept
     * by compare and swap. Its offset is worked out from that segment
     * afterwards, so the table is the one walking the lines in order makes.
     * It cannot fill: it was sized for every cell visited.
     */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(+:full) if (L->count > 64)
#endif
    for (i = 0; i < L->count; i++) {
        int n = L->points[i];
        long j;
        float lev = L->level[i];
        if (full || n < 2 || lev == 0.0f || (has_nd && lev == (float) nd)) continue;
        for (j = 0; j + 1 < n; j++) {
            size_t seg = start[i] + (size_t) j;
            const double *a = L->xy + 2 * seg;
            double x0 = a[0], y0 = a[1], dx = a[2] - a[0], dy = a[3] - a[1];
            double tmx, tmy, tdx, tdy;
            long cx, cy, ex, ey, guard;
            int sx, sy;
            if (line_off_raster(a, cols, rows)) continue;
            cx = (long) floor(x0); cy = (long) floor(y0);
            ex = (long) floor(a[2]); ey = (long) floor(a[3]);
            sx = dx > 0 ? 1 : -1; sy = dy > 0 ? 1 : -1;
            guard = labs(ex - cx) + labs(ey - cy) + 2;
            tdx = dx != 0 ? fabs(1.0 / dx) : HUGE_VAL;
            tdy = dy != 0 ? fabs(1.0 / dy) : HUGE_VAL;
            tmx = dx != 0 ? ((double) (cx + (sx > 0)) - x0) / dx : HUGE_VAL;
            tmy = dy != 0 ? ((double) (cy + (sy > 0)) - y0) / dy : HUGE_VAL;
            for (; guard >= 0; guard--) {
                if (cx >= 0 && cx < cols && cy >= 0 && cy < rows) {
                    size_t k = (size_t) cy * cols + (size_t) cx;
                    if (cons[k] == lev) {
                        float ox, oy, d2;
                        uint32_t bits;
                        uint64_t want, was;
                        size_t h, probes;
                        line_point(a, cx, cy, &ox, &oy);
                        d2 = ox * ox + oy * oy;
                        memcpy(&bits, &d2, sizeof bits);
                        want = (uint64_t) bits << 32 | (uint32_t) seg;
                        h = (k ^ (k / lo->cap)) & (lo->cap - 1);
                        for (probes = 0; probes < lo->cap; probes++) {
                            size_t key = SIZE_MAX;
                            LineCell *c = lo->e + h;
                            if (__atomic_compare_exchange_n(&c->key, &key, k, 0,
                                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED)
                                || key == k)
                                break;
                            h = (h + 1) & (lo->cap - 1);
                        }
                        if (probes == lo->cap) { full = 1; break; }
                        was = __atomic_load_n(&lo->e[h].best, __ATOMIC_RELAXED);
                        while (want < was
                               && !__atomic_compare_exchange_n(&lo->e[h].best, &was, want, 1,
                                                               __ATOMIC_RELAXED, __ATOMIC_RELAXED))
                            ;
                    }
                }
                if (cx == ex && cy == ey) break;
                if (tmx < tmy) { cx += sx; tmx += tdx; }
                else { cy += sy; tmy += tdy; }
            }
        }
    }
    free(start);
    if (full) { lineoff_free(lo); return -2; }
    /* each cell's offset, from the segment it kept */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:kept)
#endif
    for (s = 0; s < (long long) lo->cap; s++) {
        LineCell *c = lo->e + s;
        if (c->key != SIZE_MAX) {
            uint32_t bits = (uint32_t) (c->best >> 32);
            size_t seg = (size_t) (uint32_t) c->best;
            float ox, oy;
            line_point(L->xy + 2 * seg, (long) (c->key % (size_t) cols),
                       (long) (c->key / (size_t) cols), &ox, &oy);
            c->ox = ox; c->oy = oy;
            memcpy(&c->d2, &bits, sizeof bits);
            kept++;
        }
    }
    lo->n = (size_t) kept;
    if (line_fill(lo, cons, has_nd, nd, cols, rows) != 0) {
        lineoff_free(lo);
        return -2;
    }
    return 0;
}

/*
 * Each line cell held at its level plus the gradient there times its
 * offset, no further than `most` metres from its level (when most > 0). The
 * gradient is the second pass's surface's, smoothed over the cells round it
 * by binomial weights (1 4 6 4 1, each way) - the cell's own neighbours are
 * line cells too, and held at the bare level they are the staircase. v is
 * the surface; the cells are held (fixed) in the plate, so this is what it
 * holds them at.
 */
static void line_hold(float *v, const unsigned char *fx, const LineOff *lo, int cols, int rows,
                      float most)
{
    static const float bw[5] = { 1.0f / 16, 4.0f / 16, 6.0f / 16, 4.0f / 16, 1.0f / 16 };
    long long h, cap = (long long) lo->cap;
    if (!lo->n) return;
    /* the shifts first, into d2, from the surface as the second pass left it:
     * its slope over the ground alone. Held at zero, the void beyond a drawn
     * edge is a cliff of the whole height down, and a contour along that edge
     * took the whole of the shift - 12.5 m up off a pass's foot */
#define LH_OUT(c) (fx[c] == FIX_ZERO || fx[c] == WALL)
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (h = 0; h < cap; h++) {
        size_t k = lo->e[h].key;
        int x, y, a, b, part = 0;
        float gx = 0, gy = 0, wx = 0, wy = 0, sh;
        if (k == SIZE_MAX) continue;
        x = (int) (k % (size_t) cols); y = (int) (k / (size_t) cols);
        for (a = -2; a <= 2; a++)
            for (b = -2; b <= 2; b++) {
                int yy = y + a, xx = x + b, xl, xr, yu, yd;
                size_t c;
                float wgt = bw[a + 2] * bw[b + 2];
                if (yy < 0) yy = 0;
                if (yy >= rows) yy = rows - 1;
                if (xx < 0) xx = 0;
                if (xx >= cols) xx = cols - 1;
                c = (size_t) yy * cols + xx;
                if (LH_OUT(c)) { part = 1; continue; }
                xl = xx > 0 && !LH_OUT(c - 1) ? xx - 1 : xx;
                xr = xx < cols - 1 && !LH_OUT(c + 1) ? xx + 1 : xx;
                yu = yy > 0 && !LH_OUT(c - cols) ? yy - 1 : yy;
                yd = yy < rows - 1 && !LH_OUT(c + cols) ? yy + 1 : yy;
                if (xr > xl) {
                    gx += wgt * (v[(size_t) yy * cols + xr] - v[(size_t) yy * cols + xl]) / (float) (xr - xl);
                    wx += wgt;
                } else part = 1;
                if (yd > yu) {
                    gy += wgt * (v[(size_t) yd * cols + xx] - v[(size_t) yu * cols + xx]) / (float) (yd - yu);
                    wy += wgt;
                } else part = 1;
            }
        /* the weights the ground had, where some of it was not */
        if (part) {
            gx = wx > 0 ? gx / wx : 0;
            gy = wy > 0 ? gy / wy : 0;
        }
        sh = gx * lo->e[h].ox + gy * lo->e[h].oy;
        if (most > 0) {
            if (sh > most) sh = most;
            if (sh < -most) sh = -most;
        }
        lo->e[h].d2 = sh;
    }
    /* a line over the sea, the void or a wall moves none of it: those cells
     * are held at zero, and the plate would hold them at the shift */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (h = 0; h < cap; h++)
        if (lo->e[h].key != SIZE_MAX && !LH_OUT(lo->e[h].key)) v[lo->e[h].key] += lo->e[h].d2;
#undef LH_OUT
}

/*
 * Laplace's answer is smooth between the cells it holds and creased at each
 * of them: a contour cell held at its level is a ridge or a trough in the
 * slope, wherever the ground either side of it does not happen to fall at the
 * same rate. And the cells the first pass answered are held too, each at its
 * steepest pair, so the slope steps at every one of them - and a contour cell
 * holds its level at the cell's centre, where the line may run half a cell off
 * it. On 25 m contours a cell or two apart that is metres at every cell of the
 * line, in the pattern of its raster steps, and the slope map shows the
 * staircase (danu #408).
 *
 * The thin plate is the surface that bends least: it minimises the sum over
 * the ground of the squared Laplacian - the curvature - plus a tension times
 * the squared gradient, holding only the constraints (and held cells, water,
 * outside the mask, the void) and solving everything else, the first pass's
 * answers included. Curvature is counted at the held cells too, which is what
 * takes the crease out of them. The tension keeps it from overshooting: with
 * none a plate swings past its supports - a summit rises above its last
 * contour, a basin dips below - and the gradient term pulls it back towards
 * the membrane.
 *
 * It is a fourth-order problem, and relaxation is hopeless on one. Conjugate
 * gradients, preconditioned by the second pass's own multigrid run twice -
 * the thin plate's operator is nearly the Laplacian squared, so solving
 * Laplace twice is nearly its inverse. The cycles' line search makes that
 * preconditioner vary from step to step, so the conjugate gradients are the
 * flexible kind (Polak-Ribiere). Started from the second pass's surface,
 * which is close everywhere but at the creases.
 *
 * With walls the Laplacian is the second pass's, a wall left out of each
 * neighbour's sum and weight, and a wall has no curvature of its own; with
 * the edge mirrored the same. So every operator here is the second pass's.
 */

#define HOLD_K 5                 /* fx: held as the second pass left it, while the plate runs */

/* v zeroed over the tiles of T, in parallel, and nowhere else: what is
 * beyond them is zero from the start and stays so (tp_vector) */
static void tp_zero(float *v, int cols, int rows, const Tiles *T)
{
    {
        int i;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
        for (i = 0; i < T->n; i++) {
            int y0, y1, x0, x1, yy;
            TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
            for (yy = y0; yy < y1; yy++)
                memset(v + (size_t) yy * cols + x0, 0, (size_t) (x1 - x0) * sizeof *v);
        }
    }
}

/*
 * The free cells within a cell of one where the first fill kinks harder than
 * `kink` metres - |L v|, the four neighbours' sum less four times the cell -
 * held as it left them (fx HOLD_K). A cliff's top: the plate, asked to bend
 * least there, throws the plateau up over its edge, 680 m on ellarca's drawn
 * edge. flag is cols*rows bytes of scratch. Returns how many were held.
 */
static size_t hold_kinks(const float *v, unsigned char *fx, unsigned char *flag, int cols, int rows,
                         float kink)
{
    int yy;
    size_t held = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (yy = 0; yy < rows; yy++) {
        int xx;
        unsigned char *f = flag + (size_t) yy * cols;
        if (yy == 0 || yy == rows - 1) { memset(f, 0, (size_t) cols); continue; }
        f[0] = f[cols - 1] = 0;
        for (xx = 1; xx < cols - 1; xx++) {
            size_t j = (size_t) yy * cols + xx;
            float l = v[j - 1] + v[j + 1] + v[j - cols] + v[j + cols] - 4.0f * v[j];
            f[xx] = (unsigned char) (l > kink || l < -kink);
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:held)
#endif
    for (yy = 0; yy < rows; yy++) {
        int xx, y0 = yy > 0 ? yy - 1 : 0, y1 = yy < rows - 1 ? yy + 1 : yy;
        for (xx = 0; xx < cols; xx++) {
            size_t j = (size_t) yy * cols + xx;
            int x0 = xx > 0 ? xx - 1 : 0, x1 = xx < cols - 1 ? xx + 1 : xx, a, b, hit = 0;
            if (fx[j]) continue;
            for (a = y0; a <= y1 && !hit; a++)
                for (b = x0; b <= x1; b++)
                    if (flag[(size_t) a * cols + b]) { hit = 1; break; }
            if (hit) { fx[j] = HOLD_K; held++; }
        }
    }
    return held;
}

/*
 * The free cells further than `band` cells (chessboard) from every fixed cell
 * that is not held at zero - a contour, a held cell, a kink - held as the
 * first fill left them (fx HOLD_K). The plate is there to take the crease
 * out at the contours; the far ground, which the first fill already has
 * smooth, is where its steps go. a and b are cols*rows bytes of scratch: a
 * row's widening, then the column's. Returns how many were held.
 */
static size_t hold_far(unsigned char *fx, unsigned char *a, unsigned char *b, int cols, int rows, int band)
{
    int yy, cx;
    size_t held = 0;
    const int CH = 256;                    /* columns a thread takes down the raster */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (yy = 0; yy < rows; yy++) {
        const unsigned char *f = fx + (size_t) yy * cols;
        unsigned char *o = a + (size_t) yy * cols;
        int xx, n = 0;
#define SEED(c) (f[c] && f[c] != FIX_ZERO && f[c] != WALL)
        for (xx = 0; xx < band && xx < cols; xx++) n += SEED(xx);
        for (xx = 0; xx < cols; xx++) {
            if (xx + band < cols) n += SEED(xx + band);
            if (xx - band - 1 >= 0) n -= SEED(xx - band - 1);
            o[xx] = (unsigned char) (n > 0);
        }
#undef SEED
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (cx = 0; cx < cols; cx += CH) {
        /* yy its own: the function's is shared across this loop's threads,
         * and clang's arm64 code read another thread's row from it - a band
         * that moved with the number of threads, 679 m on the golden square */
        int x1 = cx + CH < cols ? cx + CH : cols, w = x1 - cx, xx, yy;
        int cnt[256];
        for (xx = 0; xx < w; xx++) {
            int r2;
            cnt[xx] = 0;
            for (r2 = 0; r2 < band && r2 < rows; r2++) cnt[xx] += a[(size_t) r2 * cols + cx + xx];
        }
        for (yy = 0; yy < rows; yy++) {
            const unsigned char *add = yy + band < rows ? a + (size_t) (yy + band) * cols + cx : NULL;
            const unsigned char *sub = yy - band - 1 >= 0 ? a + (size_t) (yy - band - 1) * cols + cx : NULL;
            unsigned char *o = b + (size_t) yy * cols + cx;
            for (xx = 0; xx < w; xx++) {
                if (add) cnt[xx] += add[xx];
                if (sub) cnt[xx] -= sub[xx];
                o[xx] = (unsigned char) (cnt[xx] > 0);
            }
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:held)
#endif
    for (yy = 0; yy < rows; yy++) {
        size_t j = (size_t) yy * cols, e = j + (size_t) cols;
        for (; j < e; j++)
            if (!fx[j] && !b[j]) { fx[j] = HOLD_K; held++; }
    }
    return held;
}

/*
 * pin bit 4 on every cell the second pass solved (fx 0, pin bits 1 and 4
 * clear: not a constraint, a held cell or the caller's keep) that joins the zero - outside the mask, the water, the void (fx
 * FIX_ZERO) - through others like it, four-connected. The plate keeps those
 * as the second pass left them: past a drawn 0 m line with ground nobody
 * described beyond it, the plate ran the cliff above on down, 479 m below
 * sea level on ellarca's edge. One flood, a stack of cells.
 */
static int flood_zero(unsigned char *pin, const unsigned char *fx, int cols, int rows)
{
    size_t cap = 1 << 16, n = 0, m = (size_t) cols * rows, k;
    size_t *st = malloc(cap * sizeof *st);
    if (!st) return -2;
#define OPEN(j) (!fx[j] && !(pin[j] & 5))
#define PUSH(j) do { if (n == cap) { size_t *t_ = realloc(st, 2 * cap * sizeof *st); \
                         if (!t_) { free(st); return -2; } st = t_; cap *= 2; } \
                     pin[j] |= 4; st[n++] = (j); } while (0)
    for (k = 0; k < m; k++) {
        int x, y;
        if (!OPEN(k)) continue;
        x = (int) (k % (size_t) cols); y = (int) (k / (size_t) cols);
        if (!((x > 0 && fx[k - 1] == FIX_ZERO) || (x < cols - 1 && fx[k + 1] == FIX_ZERO)
              || (y > 0 && fx[k - cols] == FIX_ZERO) || (y < rows - 1 && fx[k + cols] == FIX_ZERO)))
            continue;
        PUSH(k);
        while (n) {
            size_t j = st[--n];
            int jx = (int) (j % (size_t) cols), jy = (int) (j / (size_t) cols);
            if (jx > 0 && OPEN(j - 1)) PUSH(j - 1);
            if (jx < cols - 1 && OPEN(j + 1)) PUSH(j + 1);
            if (jy > 0 && OPEN(j - cols)) PUSH(j - cols);
            if (jy < rows - 1 && OPEN(j + cols)) PUSH(j + cols);
        }
    }
#undef OPEN
#undef PUSH
    free(st);
    return 0;
}
#define TP_TOL    0.003f         /* metres: done when a step moves no cell further */
#define TP_PRE    1     /* cycles a Laplace solve, in the preconditioner */
/* The preconditioner's cycle. Inside the band every free cell is a few cells
 * from a fixed one, so the coarse levels see little but fixed ground, and a
 * light cycle - one sweep each way, two levels, two sweeps each way at the
 * coarser - does as well a step as the second pass's own at a third of the
 * cost. More at the coarser is worse, not better: on ellarca at 3", six steps,
 * 0.24 m p99 from the settled plate with two sweeps, 0.35 with three, 0.51
 * with five, and each slower */
#define TP_SMOOTH 1
#define TP_LEVELS 2
#define TP_COARSE 4

typedef struct {
    int n;
    float *z[DIFFUSE_LEVELS];
    unsigned char *fx[DIFFUSE_LEVELS];
    int lc[DIFFUSE_LEVELS], lr[DIFFUSE_LEVELS];
    float *b[DIFFUSE_LEVELS];
    Tiles T[DIFFUSE_LEVELS];
    double *sums;
} Mg;

static void mg_free(Mg *g)
{
    int i;
    for (i = 1; i < g->n; i++) { big_free(g->z[i]); big_free(g->fx[i]); big_free(g->b[i]); }
    for (i = 0; i < g->n; i++) free(g->T[i].t);
    free(g->sums);
    memset(g, 0, sizeof *g);
}

/* The pyramid of fixed flags the cycles run on, built once and only as deep
 * as they go (TP_LEVELS): the finest is the caller's. scratch is a zeroed
 * float a cell, for diffuse_restrict to read. */
static int mg_build(Mg *g, unsigned char *fx0, int cols, int rows, const float *scratch)
{
    int i;
    const float *from = scratch;
    memset(g, 0, sizeof *g);
    g->fx[0] = fx0; g->lc[0] = cols; g->lr[0] = rows; g->n = 1;
    while (g->n < TP_LEVELS && g->lc[g->n - 1] > DIFFUSE_MIN && g->lr[g->n - 1] > DIFFUSE_MIN) {
        int n = g->n, cc = (g->lc[n - 1] + 1) / 2, cr = (g->lr[n - 1] + 1) / 2;
        g->z[n] = big_alloc((size_t) cc * cr * sizeof *g->z[n], 0);
        g->fx[n] = big_alloc((size_t) cc * cr, 0);
        g->b[n] = big_alloc((size_t) cc * cr * sizeof *g->b[n], 0);
        g->lc[n] = cc; g->lr[n] = cr; g->n++;
        if (!g->z[n] || !g->fx[n] || !g->b[n]) { mg_free(g); return -2; }
        diffuse_restrict(from, g->fx[n - 1], g->lc[n - 1], g->lr[n - 1], g->z[n], g->fx[n], cc, cr);
        from = g->z[n];
    }
    for (i = 0; i < g->n; i++)
        if (tiles_of(g->fx[i], g->lc[i], g->lr[i], &g->T[i]) != 0) { mg_free(g); return -2; }
    if (!(g->sums = malloc((2 * (size_t) g->T[0].n + 2) * sizeof *g->sums))) { mg_free(g); return -2; }
    return 0;
}

/* Red-black sweeps, red first or (back) black first: the pass up a cycle
 * undoes the order of the pass down, so the cycle is symmetric */
static void mg_smooth(float *u, const float *b, const unsigned char *fx, int cols, int rows,
                      const Tiles *T, int n, int back, int mir, int wl)
{
    int i;
    for (i = 0; i < n; i++) {
        cycle_half(u, b, fx, cols, rows, T, back, mir, wl);
        cycle_half(u, b, fx, cols, rows, T, !back, mir, wl);
    }
}

/*
 * One cycle of 4u - (the four neighbours) = b over the free cells, from u's
 * fixed cells at zero: the second pass's cycle with a right side at the
 * finest - and linear and symmetric, which the second pass's is not. Its
 * line search takes one step for the whole level from the residual it is
 * given, which makes the cycle a different operator for every right side;
 * as a preconditioner that broke the conjugate gradients on a whole zone,
 * where one step suits no region (roantra, steps of kilometres, never
 * settling). So here the carry is plain, the sweeps up mirror the sweeps
 * down, and the coarsest solve is swept both ways.
 */
static void mg_cycle(Mg *g, float *u, const float *b, int mir, int wl)
{
    int i, n = g->n;
    g->z[0] = u; g->b[0] = (float *) b;
    if (n == 1) {
        mg_smooth(u, b, g->fx[0], g->lc[0], g->lr[0], &g->T[0], CYCLE_COARSE / 2, 0, mir, wl);
        mg_smooth(u, b, g->fx[0], g->lc[0], g->lr[0], &g->T[0], CYCLE_COARSE / 2, 1, mir, wl);
        return;
    }
    for (i = 0; i < n - 1; i++) {
        mg_smooth(g->z[i], g->b[i], g->fx[i], g->lc[i], g->lr[i], &g->T[i], TP_SMOOTH, 0, mir, wl && i == 0);
        cycle_restrict(g->z[i], g->b[i], g->fx[i], g->lc[i], g->lr[i], &g->T[i],
                       g->b[i + 1], g->fx[i + 1], g->lc[i + 1], g->lr[i + 1], mir, wl && i == 0);
        memset(g->z[i + 1], 0, (size_t) g->lc[i + 1] * g->lr[i + 1] * sizeof *g->z[i + 1]);
    }
    mg_smooth(g->z[n - 1], g->b[n - 1], g->fx[n - 1], g->lc[n - 1], g->lr[n - 1], &g->T[n - 1],
              TP_COARSE / 2, 0, mir, 0);
    mg_smooth(g->z[n - 1], g->b[n - 1], g->fx[n - 1], g->lc[n - 1], g->lr[n - 1], &g->T[n - 1],
              TP_COARSE / 2, 1, mir, 0);
    for (i = n - 2; i >= 0; i--) {
        cycle_prolong(g->z[i + 1], g->lc[i + 1], g->lr[i + 1], g->z[i], g->b[i],
                      g->fx[i], g->lc[i], g->lr[i], &g->T[i], NULL, mir, wl && i == 0);
        mg_smooth(g->z[i], g->b[i], g->fx[i], g->lc[i], g->lr[i], &g->T[i], TP_SMOOTH, 1, mir, wl && i == 0);
    }
}

/* The tiles the plate works on: those with a free cell, and (halo) those
 * beside one too, where L z has to be known for the free cells' L L z. Most
 * of a zone is sea, held, and passed over. */
static int tp_halo(const Tiles *T, int cols, int rows, Tiles *H)
{
    int tr = (rows + CYCLE_TILE - 1) / CYCLE_TILE, i;
    unsigned char *has = calloc((size_t) tr * T->tc, 1);
    H->tc = T->tc; H->n = 0;
    H->t = malloc((size_t) tr * T->tc * sizeof *H->t);
    if (!has || !H->t) { free(has); free(H->t); H->t = NULL; return -2; }
    (void) cols;
    for (i = 0; i < T->n; i++) {
        int ty = T->t[i] / T->tc, tx = T->t[i] % T->tc, dy, dx;
        for (dy = -1; dy <= 1; dy++)
            for (dx = -1; dx <= 1; dx++)
                if (ty + dy >= 0 && ty + dy < tr && tx + dx >= 0 && tx + dx < T->tc)
                    has[(size_t) (ty + dy) * T->tc + tx + dx] = 1;
    }
    for (i = 0; i < tr * T->tc; i++) if (has[i]) H->t[H->n++] = i;
    free(has);
    return 0;
}

/* The bytes a vector commits writing the tiles of H: a row of a tile is in
 * a page with the fifteen tiles beside it, so each run of 16 tile columns a
 * tile row touches is 64 rows of a page each, and a page more for the rows
 * that straddle one. A float a cell is the most it can be. */
static double tp_pages(const Tiles *H, int cols, int rows)
{
    const int per = 4096 / (CYCLE_TILE * (int) sizeof(float));
    double bytes = 0, most = (double) cols * rows * sizeof(float);
    int i, last = -1;
    for (i = 0; i < H->n; i++) {
        int ty = H->t[i] / H->tc, g = (H->t[i] % H->tc) / per;
        int key = ty * ((H->tc + per - 1) / per) + g;
        if (key == last) continue;        /* tiles come in order: a run's first */
        last = key;
        bytes += (double) CYCLE_TILE * 2 * 4096;
    }
    (void) rows;
    return bytes < most ? bytes : most;
}

/* w = L z at every cell of the tiles but a wall: the four neighbours less
 * the weight times the cell, the second pass's operator with the sign of the
 * Laplacian */
static void tp_lap(const float *z, float *w, const unsigned char *fx, int cols, int rows,
                   const Tiles *T, int mir, int wl)
{
    int i;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if ((size_t) T->n * CYCLE_TILE * CYCLE_TILE >= PAR_MIN)
#endif
    for (i = 0; i < T->n; i++) {
        int y0, y1, x0, x1, y;
        TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
        for (y = y0; y < y1; y++) {
            size_t r = (size_t) y * cols;
            int x;
            for (x = x0; x < x1; x++) {
                size_t k = r + (size_t) x;
                float s;
                int nw = 0;
                if (wl) {
                    if (fx[k] == WALL) { w[k] = 0.0f; continue; }
                    s = wsum(z, fx, cols, rows, x, y, k, &nw);
                } else {
                    s  = (y > 0)        ? z[k - (size_t) cols] : 0.0f;
                    s += (y < rows - 1) ? z[k + (size_t) cols] : 0.0f;
                    s += (x > 0)        ? z[k - 1]             : 0.0f;
                    s += (x < cols - 1) ? z[k + 1]             : 0.0f;
                }
                w[k] = s - (edge_diag(x, y, cols, rows, mir) - (float) nw) * z[k];
            }
        }
    }
}

/* q = L w - t w at the free cells of the tiles, zero at the rest: the thin
 * plate's operator applied, w being L of what it is applied to */
static void tp_apply(const float *w, float *q, const unsigned char *fx, int cols, int rows,
                     const Tiles *T, float t, int mir, int wl)
{
    int i;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if ((size_t) T->n * CYCLE_TILE * CYCLE_TILE >= PAR_MIN)
#endif
    for (i = 0; i < T->n; i++) {
        int y0, y1, x0, x1, y;
        TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
        for (y = y0; y < y1; y++) {
            size_t r = (size_t) y * cols;
            int x;
            for (x = x0; x < x1; x++) {
                size_t k = r + (size_t) x;
                float s;
                int nw = 0;
                if (fx[k]) { q[k] = 0.0f; continue; }
                if (wl) s = wsum(w, fx, cols, rows, x, y, k, &nw);
                else {
                    s  = (y > 0)        ? w[k - (size_t) cols] : 0.0f;
                    s += (y < rows - 1) ? w[k + (size_t) cols] : 0.0f;
                    s += (x > 0)        ? w[k - 1]             : 0.0f;
                    s += (x < cols - 1) ? w[k + 1]             : 0.0f;
                }
                q[k] = s - (edge_diag(x, y, cols, rows, mir) - (float) nw) * w[k] - t * w[k];
            }
        }
    }
}

/* a . b over the free cells, tile by tile and the tiles added in order, so
 * the answer is the same however many threads took them */
static double tp_dot(const float *a, const float *b, const unsigned char *fx, int cols, int rows,
                     const Tiles *T, double *sums)
{
    double s = 0;
    int i;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if ((size_t) T->n * CYCLE_TILE * CYCLE_TILE >= PAR_MIN)
#endif
    for (i = 0; i < T->n; i++) {
        int y0, y1, x0, x1, y;
        double t = 0;
        TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
        for (y = y0; y < y1; y++) {
            size_t r = (size_t) y * cols;
            int x;
            for (x = x0; x < x1; x++)
                if (!fx[r + x]) t += (double) a[r + x] * b[r + x];
        }
        sums[i] = t;
    }
    for (i = 0; i < T->n; i++) s += sums[i];
    return s;
}

/* s = P r: Laplace solved twice, from zero, a few cycles each */
static void tp_precond(Mg *g, const float *r, float *y, float *s, int mir, int wl)
{
    int i;
    tp_zero(y, g->lc[0], g->lr[0], &g->T[0]);
    for (i = 0; i < TP_PRE; i++) mg_cycle(g, y, r, mir, wl);
    tp_zero(s, g->lc[0], g->lr[0], &g->T[0]);
    for (i = 0; i < TP_PRE; i++) mg_cycle(g, s, y, mir, wl);
}

/*
 * A vector of the plate, a float a cell and zero. Only the tiles beside a
 * free cell are ever written (tp_halo), and that is a third of ellarca, half
 * of roantra and a few hundred tiles of yuethon's hundred thousand, so the
 * pages are left to be committed as they are first written: calloc's large
 * blocks are fresh zero pages. Huge pages would undo it - 2 MB takes in
 * whole rows of a zone - so they are refused where the system offers them
 * unasked (util: always). Six of these were 24 bytes a cell committed
 * whatever the plate solved; ellarca's peak with the plate fell from 7.3 GB
 * to 5.5, against 5.4 without it.
 */
static float *tp_vector(size_t m, double charge)
{
    float *a = big_alloc_c(m * sizeof *a, 1, charge);
#ifdef MADV_NOHUGEPAGE
    if (a) {
        uintptr_t b = ((uintptr_t) a + 4095) & ~(uintptr_t) 4095;
        uintptr_t e = ((uintptr_t) (a + m)) & ~(uintptr_t) 4095;
        if (e > b) madvise((void *) b, e - b, MADV_NOHUGEPAGE);
    }
#endif
    return a;
}

/*
 * The thin plate over v, its free cells (fx 0) solved and the rest held; v
 * starts as the second pass left it. Before it starts, two more kinds of
 * cell are held as that left them (fx HOLD_K, free again after):
 *   - within a cell of a kink of more than `kink` metres - a cliff's top,
 *     where the plate, asked to bend least, threw the plateau up over the
 *     edge: 680 m on ellarca's eastern edge;
 *   - further than `band` cells from anything else held but the zero. The
 *     plate is for the crease at the contours, which is within a few cells
 *     of them; the far ground the second pass has smooth already, and it is
 *     where nearly all the steps went - a free region a cell or two across
 *     settles in a handful, one a kilometre across in hundreds.
 * Then at most `steps` steps of the conjugate gradients, stopping sooner if
 * none moves a cell TP_TOL. Returns the steps taken, or -2 for memory.
 */
static int thin_plate(float *v, unsigned char *fx, int cols, int rows, float tension,
                      int band, float kink, int cap, int mir, int wl)
{
    size_t m = (size_t) cols * rows;
    /* zeroed, every one: the vectors are written only at free cells, and the
     * Laplacian reads them at the fixed cells beside those - garbage there,
     * NaN as often as not, was a surface of NaN */
    float *r = NULL, *s = NULL, *p = NULL, *q = NULL, *w = NULL, *y = NULL;
    unsigned char *hs;
    double *sums = NULL, rs, pq, d1, rsn, beta, rp;
    int it = -2, steps, i, held = 0;
    Tiles H = { 0, 0, NULL };
    const Tiles *T;
    Mg g;
    memset(&g, 0, sizeof g);
    /* the holds' scratch its own, and gone before the vectors are made: it
     * was y's, and writing it committed half of y and zeroing it again all */
    if (!(hs = big_alloc(2 * m, 0))) goto out;
    if (kink > 0) held |= hold_kinks(v, fx, hs, cols, rows, kink) > 0;
    if (band > 0) held |= hold_far(fx, hs, hs + m, cols, rows, band) > 0;
    big_free(hs);
    /* the tiles it will write, known before the vectors are made, so that
     * out of core they are charged for those pages and no more */
    {
        Tiles F = { 0, 0, NULL };
        if (tiles_of(fx, cols, rows, &F) != 0 || tp_halo(&F, cols, rows, &H) != 0) {
            free(F.t); goto out;
        }
        free(F.t);
    }
    {
        double charge = tp_pages(&H, cols, rows);
        r = tp_vector(m, charge); s = tp_vector(m, charge); p = tp_vector(m, charge);
        q = tp_vector(m, charge); w = tp_vector(m, charge); y = tp_vector(m, charge);
    }
    if (!r || !s || !p || !q || !w || !y) goto out;
    if (mg_build(&g, fx, cols, rows, y) != 0) goto out;
    T = &g.T[0];
    if (!(sums = malloc(((size_t) H.n + 1) * sizeof *sums))) goto out;

/* each free cell of the tiles, in parallel */
#ifdef _OPENMP
#define TP_OMP _Pragma("omp parallel for schedule(dynamic, 4)")
#else
#define TP_OMP
#endif
#define TP_EACH(body) do { \
        int i_; \
        TP_OMP \
        for (i_ = 0; i_ < T->n; i_++) { \
            int y0_, y1_, x0_, x1_, yy_; \
            TILE_BOUNDS(T, i_, cols, rows, y0_, y1_, x0_, x1_); \
            for (yy_ = y0_; yy_ < y1_; yy_++) { \
                size_t j, e_ = (size_t) yy_ * cols + (size_t) x1_; \
                for (j = (size_t) yy_ * cols + (size_t) x0_; j < e_; j++) \
                    if (!fx[j]) { body } \
            } \
        } \
    } while (0)

    /* the residual: minus the plate's operator applied to v as it stands */
    tp_lap(v, w, fx, cols, rows, &H, mir, wl);
    tp_apply(w, r, fx, cols, rows, T, tension, mir, wl);
    TP_EACH(r[j] = -r[j];);
    tp_precond(&g, r, y, s, mir, wl);
    TP_EACH(p[j] = s[j];);
    rs = tp_dot(r, s, fx, cols, rows, T, sums);
    for (steps = 0; steps < cap && rs > 0; steps++) {
        float most = 0.0f, alpha, b32;
        tp_lap(p, w, fx, cols, rows, &H, mir, wl);
        tp_apply(w, q, fx, cols, rows, T, tension, mir, wl);
        pq = tp_dot(p, q, fx, cols, rows, T, sums);
        if (pq <= 0) break;
        rp = tp_dot(r, p, fx, cols, rows, T, sums);
        /* the exact step along p, r . p over p . A p: the energy falls
         * whatever the preconditioner did */
        alpha = (float) (rp / pq);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(max:most)
#endif
        for (i = 0; i < T->n; i++) {
            int y0, y1, x0, x1, yy;
            TILE_BOUNDS(T, i, cols, rows, y0, y1, x0, x1);
            for (yy = y0; yy < y1; yy++) {
                size_t j, e = (size_t) yy * cols + (size_t) x1;
                for (j = (size_t) yy * cols + (size_t) x0; j < e; j++) {
                    float d;
                    if (fx[j]) continue;
                    d = alpha * p[j];
                    v[j] += d;
                    r[j] -= alpha * q[j];
                    if (d < 0) d = -d;
                    if (d > most) most = d;
                }
            }
        }
        if (most < TP_TOL) { steps++; break; }
        d1 = tp_dot(r, s, fx, cols, rows, T, sums);
        tp_precond(&g, r, y, s, mir, wl);
        rsn = tp_dot(r, s, fx, cols, rows, T, sums);
        beta = (rsn - d1) / rs;
        if (beta < 0 || rsn <= 0) beta = 0;    /* no descent from the preconditioner: start again from it */
        b32 = (float) beta;
        TP_EACH(p[j] = s[j] + b32 * p[j];);
        rs = rsn;
    }
#undef TP_EACH
#undef TP_OMP
    it = steps;
out:
    mg_free(&g);
    free(H.t); free(sums);
    big_free(r); big_free(s); big_free(p); big_free(q); big_free(w); big_free(y);
    if (held) {
        long long j, n = (long long) m;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (j = 0; j < n; j++) if (fx[j] == HOLD_K) fx[j] = 0;
    }
    return it;
}

static int diffuse(elev *v, unsigned char **waterp, unsigned char **maskp,
                   unsigned char **wallp, int cols, int rows, int edge_void,
                   unsigned char *pin, const LineOff *lo, const isofill_params *pp)
{
    const unsigned char *water = waterp ? *waterp : NULL;
    const unsigned char *mask = maskp ? *maskp : NULL;
    const unsigned char *wall = wallp ? *wallp : NULL;
    int walls = 0;
    size_t k, cells = (size_t) cols * rows;
    unsigned char *oor = big_alloc(cells, 1), *vd;
    unsigned char *fx = big_alloc(cells, 0);

    /* the masks are this function's to free however it leaves, so a caller
     * that handed them over never has to wonder */
    if (!oor || !fx) {
        big_free(oor); big_free(fx);
        if (waterp) { big_free(*waterp); *waterp = NULL; }
        if (maskp)  { big_free(*maskp);  *maskp  = NULL; }
        if (wallp)  { big_free(*wallp);  *wallp  = NULL; }
        return -2;
    }
    /* a wall stops the void's flood (0.16.1): passable, it carried the void
     * along a cliff from the raster's edge into ground the contours describe.
     * A cliff in ground nobody described is a line the flood goes round */
    for (k = 0; k < cells; k++)
        oor[k] = (v[k] == OUT_OF_REACH) && !(wall && wall[k]);
    if (mark_void(oor, mask, cols, rows, edge_void, &vd) != 0) {
        big_free(oor); big_free(fx);
        if (waterp) { big_free(*waterp); *waterp = NULL; }
        if (maskp)  { big_free(*maskp);  *maskp  = NULL; }
        if (wallp)  { big_free(*wallp);  *wallp  = NULL; }
        return -2;
    }
    big_free(oor);

    /*
     * Solved in place. The caller's array is float and so is the solve, so the
     * copy this used to make was four bytes a cell of pure waste - on
     * zone-axian, eight gigabytes of it.
     */
    for (k = 0; k < cells; k++) {
        if ((mask && !mask[k]) || (water && water[k])) {
            fx[k] = FIX_ZERO;
            v[k] = 0.0f;
        } else if (wall && wall[k] && is_unset(v[k])) {
            /* a wall the first pass did not answer - one it did, a cliff's
             * top burned as a constraint, is ground like any other; before
             * the void, which it never is */
            fx[k] = WALL;
            v[k] = 0.0f;
            walls = 1;
        } else if (vd && vd[k]) {
            fx[k] = FIX_ZERO;
            v[k] = 0.0f;
        } else {
            int unset = is_unset(v[k]);
            fx[k] = (unsigned char) !unset;
            if (unset) v[k] = 0.0f;
        }
    }
    /* the masks and the void flags have all been read into fx by now, and the
     * solve is the largest thing here - let them go before it starts */
    big_free(vd);
    if (waterp) { big_free(*waterp); *waterp = NULL; }
    if (maskp)  { big_free(*maskp);  *maskp  = NULL; }
    if (wallp)  { big_free(*wallp);  *wallp  = NULL; }
    {
        /* the edge not the end of the drawn ground: mirrored, not zero */
        int rc = solve_pyramid(v, fx, cols, rows, !edge_void, walls);
        if (rc == 0 && pin && pp) {
            /* the thin plate holds the constraints and the held cells, and
             * solves again what the first pass answered. What is held at
             * zero - the sea, outside the mask, the void - stays held, and so
             * does what the second pass solved that joins it (pin 4): past a
             * drawn 0 m line, with ground nobody described beyond it, the
             * plate ran the cliff above on down, 479 m below the sea on
             * ellarca's edge, and as walls instead it bent the land down to
             * the zero beyond, 916 m along roantra's. The second pass never
             * overshoots; where the ground is nobody's, its answer stands */
            long long j, n = (long long) cells;
            if (flood_zero(pin, fx, cols, rows) != 0) rc = -2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (j = 0; j < n; j++) {
                if (pin[j] & 4) fx[j] = 1;
                else if (fx[j] == 1 && !(pin[j] & 1)) fx[j] = 0;
            }
            if (rc == 0 && lo) line_hold(v, fx, lo, cols, rows, (float) pp->plate_shift);
            /* the raster's edge mirrored, whatever the second pass did: the
             * void inside it is held already, and zero beyond the edge pulled
             * ground drawn up to it down - 920 m at roantra's eastern edge */
            if (rc == 0 && thin_plate(v, fx, cols, rows, pp->tension > 0 ? (float) pp->tension : 0.0f, pp->plate_band,
                                      (float) pp->plate_kink, pp->plate_steps, 1, walls) < 0)
                rc = -2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (j = 0; j < n; j++)
                if (pin[j] & 4) fx[j] = 0;
        }
        if (rc == 0 && walls)
            wall_values(v, fx, cols, rows);
        big_free(fx);
        return rc;
    }
}

/*
 * Held cells: the caller's values, written over what the first pass left and
 * so fixed for the second, which never moves a cell that is not a sentinel.
 * A held cell is neither NO_ELEV nor NaN. Written before diffuse classifies
 * anything, a held cell is ground the first pass answered as far as the void
 * flood is concerned - a river through unreached ground is not void, and
 * neither is the ground it encloses. Outside the mask and water are still
 * held at zero; diffuse decides those after this, and they win.
 *
 * The first pass does not see these. That is the point of them - a graded
 * river's heights, close in level to the contour beside them, make the
 * steepest pair in reach a flat one - and it is the caller's to leave them out
 * of the constraints, which this does not touch.
 */
static inline int is_held(float h)
{
    return h == h && h != (float) NO_ELEV;
}

static long long apply_held(elev *v, const float *held, size_t n)
{
    long long put = 0;
    size_t k;
    for (k = 0; k < n; k++)
        if (is_held(held[k])) { v[k] = held[k]; put++; }
    return put;
}

/*
 * And a held cell is in reach. The first pass calls a cell OUT_OF_REACH when
 * no constraint is within its radius, and the second floods those from the
 * edge of the drawn area and holds them at zero, as ground nobody described.
 * A graded river is a description: as spot heights its vertices were in reach
 * of the ground round them, and held instead, where the river was all that
 * said how low the ground went, that ground flooded as void and came out at
 * sea level with the river standing in it - 31,727 cells of castellan's land,
 * a valley at 290 m (0.14.0).
 *
 * So a cell out of reach of every constraint but within the radius of a held
 * cell is declined instead: solved, between the river and whatever else
 * bounds it, and not void. Within the square of side 2 radius + 1, not the
 * circle the first pass finally judges reach by: two sliding counts, one along
 * the rows and one down the columns, where the circle would cost a pass a
 * radius. So the held reach goes a little further, at the square's corners,
 * than a constraint's would - the square is only the box test the first pass
 * makes before its exact one. The first pass itself is as it was.
 *
 * held_rows marks, for each cell of nrows rows, whether a held cell lies
 * within radius along its own row; held_reach takes those marks down the
 * columns and declines what they reach. Split so the binary's out-of-core
 * path can mark a block of rows at a time as it reads them.
 */
static void held_rows(const float *h, int cols, int nrows, int r, unsigned char *out)
{
    int y;
    /* a radius past the raster reaches the whole row, and x + r + 1 below
     * must not overflow for one a caller passes near INT_MAX */
    if (r > cols) r = cols;
    for (y = 0; y < nrows; y++) {
        const float *row = h + (size_t) y * cols;
        unsigned char *o = out + (size_t) y * cols;
        int x, n = 0;
        for (x = 0; x <= r && x < cols; x++) n += is_held(row[x]);
        for (x = 0; x < cols; x++) {
            o[x] = (unsigned char) (n > 0);
            if (x + r + 1 < cols) n += is_held(row[x + r + 1]);
            if (x - r >= 0) n -= is_held(row[x - r]);
        }
    }
}

static long long held_reach(elev *v, const unsigned char *rowd, int cols, int rows, int r)
{
    long long declined = 0;
    int y, x;
    int *n = calloc((size_t) cols, sizeof *n);
    if (!n) return -1;
    if (r > rows) r = rows;                  /* as held_rows: no overflow at y + r + 1 */
    for (y = 0; y <= r && y < rows; y++)
        for (x = 0; x < cols; x++) n[x] += rowd[(size_t) y * cols + x];
    for (y = 0; y < rows; y++) {
        elev *row = v + (size_t) y * cols;
        for (x = 0; x < cols; x++)
            if (n[x] && row[x] == OUT_OF_REACH) { row[x] = NO_ELEV; declined++; }
        if (y + r + 1 < rows)
            for (x = 0; x < cols; x++) n[x] += rowd[(size_t) (y + r + 1) * cols + x];
        if (y - r >= 0)
            for (x = 0; x < cols; x++) n[x] -= rowd[(size_t) (y - r) * cols + x];
    }
    free(n);
    return declined;
}

/* ------------------------------------------------------------------ pass 1 core */
/*
 * The per-cell work of pass 1 over a band held in memory. The band is bh rows
 * of cols; rows [margin, margin + h) of it are computed into out, which is h
 * rows of cols. Called by pass1_band with a band read from a raster, and by
 * isofill_run with the whole raster - one loop, whichever way it arrived.
 *
 * v is the band's values and is overwritten: a cell that is not a constraint
 * becomes NO_ELEV. mask, if given, is the h output rows only.
 */
static long long pass1_core(elev *v, int cols, int bh, int margin, int h,
                            const unsigned char *mask, const unsigned char *wall,
                            const Rays *rays, int radius,
                            double grad_min, int barrier, int has_nd, double nd,
                            elev *out)
{
    long long filled = 0;
    int y;
    unsigned char *by_wall = NULL;
    Band b;
    b.cols = cols; b.rows = bh;
    b.v = v;
    b.run = malloc((size_t) cols * bh);
    if (!b.run) { fprintf(stderr, "isofill: out of memory\n"); exit(1); }
    {
        int yy;
        for (yy = 0; yy < bh; yy++) {
            int x, next = cols;            /* the next constraint at or right of x */
            for (x = cols - 1; x >= 0; x--) {
                size_t k = (size_t) yy * cols + x;
                int isc = has_nd ? (b.v[k] != (elev) nd) : (b.v[k] != NO_ELEV);
                if (isc) next = x;
                else b.v[k] = NO_ELEV;
                b.run[k] = (unsigned char) (next - x > 255 ? 255 : next - x);
            }
        }
    }
    build_sat(&b);
    dilate(&b, barrier, wall);
    /* the cells a wall's widening covers, and one more: where a cell's rays
     * can all be stopped by the wall beside it */
    if (wall) {
        size_t i, m = (size_t) cols * bh;
        int k2, xx2, yy2, reach = barrier + 1;
        unsigned char *t;
        by_wall = malloc(m);
        t = malloc(m);
        if (!by_wall || !t) { fprintf(stderr, "isofill: out of memory\n"); exit(1); }
        for (i = 0; i < m; i++) by_wall[i] = wall[i] != 0;
        for (k2 = 0; k2 < reach; k2++) {
            memcpy(t, by_wall, m);
            for (yy2 = 0; yy2 < bh; yy2++)
                for (xx2 = 0; xx2 < cols; xx2++) {
                    size_t j = (size_t) yy2 * cols + xx2;
                    if (t[j]) continue;
                    if ((xx2 > 0 && t[j - 1]) || (xx2 + 1 < cols && t[j + 1])
                        || (yy2 > 0 && t[j - cols]) || (yy2 + 1 < bh && t[j + cols]))
                        by_wall[j] = 1;
                }
        }
        free(t);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) reduction(+:filled)
#endif
    for (y = 0; y < h; y++) {
        int xx;
        for (xx = 0; xx < cols; xx++) {
            size_t k = (size_t) y * cols + xx;
            elev val;
            if (mask && !mask[k]) {
                /*
                 * Outside the mask, invent nothing - but a constraint drawn
                 * there is still a constraint, and pass 2 interpolates along
                 * whole rows and columns. Drop it and a coastline just beyond
                 * the edge stops anchoring the cells inside.
                 */
                out[k] = have(&b, xx, y + margin)
                    ? b.v[(size_t) (y + margin) * cols + xx] : OUT_OF_REACH;
                continue;
            }
            val = radius_value(&b, rays, radius, grad_min, barrier, xx, y + margin);
            if (wall) {
                size_t bk = (size_t) (y + margin) * cols + xx;
                /* a wall is never answered across: declined, so the second
                 * pass leaves it out - unless it is a constraint itself */
                if (wall[bk] && !have(&b, xx, y + margin))
                    val = NO_ELEV;
                /* and a cell beside one, inside the widening, sees nothing
                 * past the wall or along it - out of reach by its rays, with
                 * constraints in its radius. Declined, as it would be beside a
                 * contour: solved from its side. Out of reach, the void's
                 * flood took it and dug a trench at zero down the cliff
                 * (0.16.0) */
                else if (val == OUT_OF_REACH && by_wall[bk]
                         && sat_count(&b, xx - radius, y + margin - radius,
                                      xx + radius, y + margin + radius) > 0)
                    val = NO_ELEV;
            }
            out[k] = val;
            if (val != NO_ELEV && val != OUT_OF_REACH && val != ONE_LEVEL) filled++;
        }
    }
    free(b.run); free(b.blk); free(b.sat); free(by_wall);
    return filled;
}

/* ------------------------------------------------------------------ library */

const char *isofill_version(void)
{
    return ISOFILL_VERSION;
}

/*
 * All but two cores unless a caller names a number.
 *
 * This used to live in main() alone, so the binary left two cores free and
 * every library caller took the lot - which is what the editor does, on the
 * machine somebody is drawing on. The default is documented as the binary's
 * behaviour and now is it: one place for the -2, read by both.
 *
 * Measured on a 16 core laptop, a 77.8 M cell fill at 1 arcsecond: all cores
 * 92.9 s, all but two 98.9, half 120.3, four 158.9. Six and a half per cent
 * for two cores of headroom, where the comment below used to guess thirty -
 * that figure is about half the cores, not two of them.
 */
int isofill_resolve_threads(int threads)
{
#ifdef _OPENMP
    if (threads <= 0) {
        threads = omp_get_num_procs() - 2;
        if (threads < 1) threads = 1;
    }
    return threads;
#else
    (void) threads;
    return 1;
#endif
}

void isofill_params_default(isofill_params *p)
{
    p->radius = 20;
    p->barrier = 1;
    p->grad_min = 0.02;
    p->pass2 = 1;
    p->threads = 0;
    p->edge_void = 1;
    p->thin_plate = 0;
    p->tension = 0.1;
    p->plate_band = 8;
    p->plate_kink = 40.0;
    p->plate_steps = 10;
    p->plate_shift = 12.5;
}

double isofill_core_mb(int cols, int rows, unsigned layers, double plate_mb)
{
    double cells = (double) cols * rows, caller, pass1, plate = 0;
    caller = cells * (4 + 4 + !!(layers & ISOFILL_MB_MASK) + !!(layers & ISOFILL_MB_WATER)
                      + 4 * !!(layers & ISOFILL_MB_HELD) + !!(layers & ISOFILL_MB_WALL));
    /* the working copy, the run lengths, the blocked cells and the widening's
     * scratch, the wall's two, and the summed area table */
    pass1 = cells * (4 + 1 + 1 + 1 + 2 * !!(layers & ISOFILL_MB_WALL))
          + (double) (cols + 1) * (rows + 1) * 8.0;
    if (plate_mb > 0)
        plate = cells * 2 + plate_mb * 1024 * 1024;
    return (caller + (pass1 > plate ? pass1 : plate)) / (1024 * 1024);
}

double isofill_whole_mb(int cols, int rows)
{
    return isofill_core_mb(cols, rows, ISOFILL_MB_MASK | ISOFILL_MB_WATER, 0);
}

void isofill_plate_tiles(const float *block, int has_nodata, double nodata,
                         int cols, int y0, int h, unsigned char *tiles)
{
    int tc = (cols + ISOFILL_PLATE_TILE - 1) / ISOFILL_PLATE_TILE, y;
    for (y = 0; y < h; y++) {
        const float *r = block + (size_t) y * cols;
        unsigned char *t = tiles + (size_t) ((y0 + y) / ISOFILL_PLATE_TILE) * tc;
        int x;
        for (x = 0; x < cols; x++) {
            float f = r[x];
            if (f != f || (has_nodata ? f == (float) nodata : f == (float) NO_ELEV)) continue;
            t[x / ISOFILL_PLATE_TILE] = 1;
        }
    }
}

double isofill_plate_mb(int cols, int rows, const unsigned char *tiles)
{
    double cells = (double) cols * rows, written = cells;
    if (tiles) {
        int tc = (cols + ISOFILL_PLATE_TILE - 1) / ISOFILL_PLATE_TILE;
        int tr = (rows + ISOFILL_PLATE_TILE - 1) / ISOFILL_PLATE_TILE, ty, tx;
        long long n = 0;
        /* within two tiles: the band is a few cells, so a freed cell is in
         * a marked tile or the next, and the plate reads the tile past it */
        for (ty = 0; ty < tr; ty++)
            for (tx = 0; tx < tc; tx++) {
                int dy, dx, hit = 0;
                for (dy = -2; dy <= 2 && !hit; dy++)
                    for (dx = -2; dx <= 2 && !hit; dx++) {
                        int y = ty + dy, x = tx + dx;
                        hit = y >= 0 && y < tr && x >= 0 && x < tc && tiles[(size_t) y * tc + x];
                    }
                n += hit;
            }
        written = (double) n * ISOFILL_PLATE_TILE * ISOFILL_PLATE_TILE;
        if (written > cells) written = cells;
    }
    return (cells * (1 + 8.0 / 3) + written * 6 * sizeof(float)) / (1024 * 1024);
}

/*
 * The in-core fill, whole raster, both passes, exactly as the binary does it
 * for a raster within --max-mem: the binary's own in-core path is a call to
 * this. The caller's arrays are not written except out, and pass1_out where
 * isofill_run_ex is given one; diffuse wants to own and free the masks it is
 * given, so it is given copies.
 */
long long isofill_run(const float *constraints, int has_nodata, double nodata,
                      const unsigned char *mask, const unsigned char *water,
                      int cols, int rows, const isofill_params *p, float *out)
{
    return isofill_run_ex(constraints, has_nodata, nodata, mask, water,
                          cols, rows, p, out, NULL);
}

long long isofill_run_ex(const float *constraints, int has_nodata, double nodata,
                         const unsigned char *mask, const unsigned char *water,
                         int cols, int rows, const isofill_params *p,
                         float *out, float *pass1_out)
{
    return isofill_run_held(constraints, has_nodata, nodata, mask, water, NULL,
                            cols, rows, p, out, pass1_out);
}

long long isofill_run_held(const float *constraints, int has_nodata, double nodata,
                           const unsigned char *mask, const unsigned char *water,
                           const float *held, int cols, int rows,
                           const isofill_params *p, float *out, float *pass1_out)
{
    isofill_layers L;
    memset(&L, 0, sizeof L);
    L.mask = mask; L.water = water; L.held = held;
    return isofill_run_layers(constraints, has_nodata, nodata, &L, cols, rows, p, out, pass1_out);
}

long long isofill_run_layers(const float *constraints, int has_nodata, double nodata,
                             const isofill_layers *L, int cols, int rows,
                             const isofill_params *p, float *out, float *pass1_out)
{
    const unsigned char *mask = L ? L->mask : NULL, *water = L ? L->water : NULL;
    const unsigned char *wall = L ? L->wall : NULL;
    const float *held = L ? L->held : NULL;
    size_t n, k;
    Rays *rays;
    elev *v;
    long long filled;
    if (!constraints || !out || !p || cols <= 0 || rows <= 0 || p->radius <= 0 || p->barrier < 0)
        return -1;
    n = (size_t) cols * rows;
#ifdef _OPENMP
    omp_set_num_threads(isofill_resolve_threads(p->threads));
#endif
    rays = rays_build(p->radius);
    v = malloc(n * sizeof *v);
    if (!v) { rays_free(rays); return -2; }
    memcpy(v, constraints, n * sizeof *v);
    filled = pass1_core(v, cols, rows, 0, rows, mask, wall, rays, p->radius, p->grad_min,
                        p->barrier, has_nodata, nodata, out);
    free(v);
    rays_free(rays);
    /* before the second pass touches it: this is what --no-pass2 would write,
     * and taking it here is the whole point of isofill_run_ex */
    if (pass1_out)
        memcpy(pass1_out, out, n * sizeof *out);
    if (p->pass2) {
        unsigned char *wbuf = NULL, *mbuf = NULL, *lbuf = NULL, *pin = NULL;
        /* after pass1_out is taken: that is the first pass, which never saw these */
        if (held && isofill_hold(out, held, cols, rows, p->radius) != 0)
            return -2;
        if (water) {
            wbuf = malloc(n);
            if (!wbuf) return -2;
            memcpy(wbuf, water, n);
        }
        if (mask) {
            mbuf = malloc(n);
            if (!mbuf) { free(wbuf); return -2; }
            memcpy(mbuf, mask, n);
        }
        if (wall) {
            lbuf = malloc(n);
            if (!lbuf) { free(wbuf); free(mbuf); return -2; }
            memcpy(lbuf, wall, n);
        }
        LineOff lo;
        memset(&lo, 0, sizeof lo);
        if (p->thin_plate) {
            /* what the thin plate holds: the constraints and the held cells */
            long long j, nn = (long long) n;
            pin = malloc(n);
            if (!pin) { free(wbuf); free(mbuf); free(lbuf); return -2; }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (j = 0; j < nn; j++)
                pin[j] = (unsigned char) ((has_nodata ? constraints[j] != (float) nodata
                                                      : constraints[j] != (float) NO_ELEV)
                                          || (held && is_held(held[j])));
            if (line_offsets(L ? L->lines : NULL, constraints, has_nodata, nodata, cols, rows, &lo) != 0) {
                free(pin); free(wbuf); free(mbuf); free(lbuf);
                return -2;
            }
        }
        if (diffuse(out, &wbuf, &mbuf, wall ? &lbuf : NULL, cols, rows, p->edge_void,
                    pin, lo.n ? &lo : NULL, p->thin_plate ? p : NULL) != 0) {
            free(pin); lineoff_free(&lo);
            return -2;                      /* it frees the copies, however it leaves */
        }
        free(pin); lineoff_free(&lo);
        /* outside the mask nothing is filled, so nothing is left there */
        if (mask)
            for (k = 0; k < n; k++) if (!mask[k]) out[k] = 0;
    }
    return filled;
}

int isofill_hold(float *surface, const float *held, int cols, int rows, int radius)
{
    size_t n;
    unsigned char *rowd;
    if (!surface || !held || cols <= 0 || rows <= 0 || radius < 0)
        return -1;
    n = (size_t) cols * rows;
    /* in reach of a held cell is not out of reach; then the values */
    rowd = malloc(n);
    if (!rowd) return -2;
    held_rows(held, cols, rows, radius, rowd);
    if (held_reach(surface, rowd, cols, rows, radius) < 0) { free(rowd); return -2; }
    free(rowd);
    apply_held(surface, held, n);
    return 0;
}

int isofill_diffuse(float *surface, const unsigned char *mask,
                    const unsigned char *water, int cols, int rows)
{
    return isofill_diffuse_wall(surface, mask, water, NULL, cols, rows);
}

int isofill_diffuse_wall(float *surface, const unsigned char *mask,
                         const unsigned char *water, const unsigned char *wall,
                         int cols, int rows)
{
    size_t n;
    unsigned char *mbuf = NULL, *wbuf = NULL, *lbuf = NULL;
    if (!surface || cols <= 0 || rows <= 0)
        return -1;
    n = (size_t) cols * rows;
    /* diffuse owns and frees the masks it is given - it lets them go before
     * the solve, which at zone scale is gigabytes worth doing - so it gets
     * copies. A caller of this is solving a box, where two bytes a cell is
     * nothing, and its arrays are not ours to free. */
    if (mask) {
        mbuf = malloc(n);
        if (!mbuf) return -2;
        memcpy(mbuf, mask, n);
    }
    if (water) {
        wbuf = malloc(n);
        if (!wbuf) { free(mbuf); return -2; }
        memcpy(wbuf, water, n);
    }
    if (wall) {
        lbuf = malloc(n);
        if (!lbuf) { free(mbuf); free(wbuf); return -2; }
        memcpy(lbuf, wall, n);
    }
    /* a box held at its rim: the rim is the edge, and the void is the whole
     * raster's to decide, so the edge seeds as it always has */
    return diffuse(surface, water ? &wbuf : NULL, mask ? &mbuf : NULL, wall ? &lbuf : NULL,
                   cols, rows, 1, NULL, NULL, NULL);
}

int isofill_diffuse_plate(float *surface, const float *constraints, int has_nodata, double nodata,
                          const isofill_layers *layers, const unsigned char *keep,
                          int cols, int rows, const isofill_params *p)
{
    size_t n;
    long long j, nn;
    unsigned char *mbuf = NULL, *wbuf = NULL, *lbuf = NULL, *pin = NULL;
    const unsigned char *mask = layers ? layers->mask : NULL;
    const unsigned char *water = layers ? layers->water : NULL;
    const unsigned char *wall = layers ? layers->wall : NULL;
    const float *held = layers ? layers->held : NULL;
    LineOff lo;
    int rc;
    memset(&lo, 0, sizeof lo);
    if (!surface || !constraints || !p || cols <= 0 || rows <= 0)
        return -1;
    n = (size_t) cols * rows;
    nn = (long long) n;
    /* copies, as isofill_diffuse_wall makes: diffuse frees what it is given */
    if (mask && !(mbuf = malloc(n))) goto oom;
    if (mbuf) memcpy(mbuf, mask, n);
    if (water && !(wbuf = malloc(n))) goto oom;
    if (wbuf) memcpy(wbuf, water, n);
    if (wall && !(lbuf = malloc(n))) goto oom;
    if (lbuf) memcpy(lbuf, wall, n);
    if (p->thin_plate) {
        if (!(pin = malloc(n))) goto oom;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (j = 0; j < nn; j++)
            pin[j] = (unsigned char) ((has_nodata ? constraints[j] != (float) nodata
                                                  : constraints[j] != (float) NO_ELEV)
                                      || (held && is_held(held[j])) || (keep && keep[j]));
        if (line_offsets(layers ? layers->lines : NULL, constraints, has_nodata, nodata,
                         cols, rows, &lo) != 0)
            goto oom;
    }
    rc = diffuse(surface, water ? &wbuf : NULL, mask ? &mbuf : NULL, wall ? &lbuf : NULL,
                 cols, rows, p->edge_void, pin, lo.n ? &lo : NULL, p->thin_plate ? p : NULL);
    free(pin); lineoff_free(&lo);
    return rc != 0 ? -2 : 0;
oom:
    free(mbuf); free(wbuf); free(lbuf); free(pin); lineoff_free(&lo);
    return -2;
}

/* ------------------------------------------------------------------ the binary */
/* Everything from here is the command line: raster I/O, the out-of-core paths,
 * main. Compiled out of the library with -DISOFILL_NO_MAIN. */
#ifndef ISOFILL_NO_MAIN

/* ------------------------------------------------------------------ main */

/*
 * A held raster's own nodata means not held, as NO_ELEV and NaN do. Compared
 * as floats, deliberately: the band is read as Float32, so a nodata cell holds
 * (float) nd, and comparing it in double against an nd that float cannot
 * represent exactly would miss every one of them. GDAL matches nodata on a
 * Float32 band the same way. Returns how many cells are held.
 */
static long long held_unset(float *h, size_t n, int has_nd, double nd)
{
    long long held = 0;
    size_t k;
    for (k = 0; k < n; k++) {
        if (has_nd && h[k] == (float) nd) h[k] = (float) NO_ELEV;
        else if (is_held(h[k])) held++;
    }
    return held;
}

/*
 * --lines: the contour lines the constraints were burned from, for the thin
 * plate's correction. A vector file with a layer named "contour" (or its first
 * layer) and a field "ele"; levels rounded as a burn into whole metres rounds
 * them. Coordinates go into cells through the constraints' geotransform.
 */
typedef struct {
    int count, cap;
    int *points;
    double *xy;
    float *level;
    size_t nxy, capxy;
} LinesBuf;

static int lines_push(LinesBuf *b, OGRGeometryH g, float lev, const double *gt)
{
    int t = wkbFlatten(OGR_G_GetGeometryType(g)), i, np;
    if (t == wkbMultiLineString || t == wkbGeometryCollection
        || t == wkbPolygon || t == wkbMultiPolygon) {
        for (i = 0; i < OGR_G_GetGeometryCount(g); i++)
            if (lines_push(b, OGR_G_GetGeometryRef(g, i), lev, gt)) return -1;
        return 0;
    }
    if (t != wkbLineString && t != wkbLinearRing) return 0;
    np = OGR_G_GetPointCount(g);
    if (np < 2) return 0;
    if (b->count == b->cap) {
        int nc = b->cap ? 2 * b->cap : 1024, *p;
        float *l;
        if (!(p = realloc(b->points, nc * sizeof *p))) return -1;
        b->points = p;
        if (!(l = realloc(b->level, nc * sizeof *l))) return -1;
        b->level = l; b->cap = nc;
    }
    if (b->nxy + 2 * (size_t) np > b->capxy) {
        size_t nc = b->capxy ? 2 * b->capxy : 65536;
        double *x;
        while (nc < b->nxy + 2 * (size_t) np) nc *= 2;
        x = realloc(b->xy, nc * sizeof *x);
        if (!x) return -1;
        b->xy = x; b->capxy = nc;
    }
    for (i = 0; i < np; i++) {
        double x = OGR_G_GetX(g, i), y = OGR_G_GetY(g, i);
        b->xy[b->nxy++] = (x - gt[0]) / gt[1];
        b->xy[b->nxy++] = (y - gt[3]) / gt[5];
    }
    b->points[b->count] = np;
    b->level[b->count++] = lev;
    return 0;
}

static int read_lines(const char *path, const double *gt, LinesBuf *b)
{
    GDALDatasetH ds = GDALOpenEx(path, GDAL_OF_VECTOR | GDAL_OF_READONLY, NULL, NULL, NULL);
    OGRLayerH ly;
    OGRFeatureH f;
    int fi, rc = 0;
    memset(b, 0, sizeof *b);
    if (gt[2] != 0 || gt[4] != 0) {
        fprintf(stderr, "isofill: --lines needs a north-up raster, not a rotated one\n");
        if (ds) GDALClose(ds);
        return -1;
    }
    if (!ds) { fprintf(stderr, "isofill: cannot open %s\n", path); return -1; }
    ly = GDALDatasetGetLayerByName(ds, "contour");
    if (!ly) ly = GDALDatasetGetLayer(ds, 0);
    if (!ly) { fprintf(stderr, "isofill: %s has no layer\n", path); GDALClose(ds); return -1; }
    fi = OGR_FD_GetFieldIndex(OGR_L_GetLayerDefn(ly), "ele");
    if (fi < 0) { fprintf(stderr, "isofill: %s has no field ele\n", path); GDALClose(ds); return -1; }
    OGR_L_ResetReading(ly);
    while (!rc && (f = OGR_L_GetNextFeature(ly))) {
        OGRGeometryH g = OGR_F_GetGeometryRef(f);
        if (g && OGR_F_IsFieldSetAndNotNull(f, fi))
            rc = lines_push(b, g, (float) floor(OGR_F_GetFieldAsDouble(f, fi) + 0.5), gt);
        OGR_F_Destroy(f);
    }
    GDALClose(ds);
    if (rc) fprintf(stderr, "isofill: out of memory reading %s\n", path);
    return rc;
}

static void usage(void)
{
    fprintf(stderr,
        "usage: isofill [options] <constraints.tif> <out.tif>\n"
        "  --radius N     search radius in cells (default 20)\n"
        "  --barrier N    widen constraints by N cells for the sight test only,\n"
        "                 not for their values (default 1). At 1 arcsecond a one\n"
        "                 cell line is a third of the wall it was at 3\n"
        "  --grad-min F   least gradient, metres per cell, which counts as a\n"
        "                 slope worth interpolating across (default 0.02)\n"
        "  --no-pass2     leave cells the first pass declined unset\n"
        "  --thin-plate T after the second pass, the surface that bends least\n"
        "                 through the constraints and held cells, with tension T\n"
        "                 (0.1 is a good start): the first pass's answers solved\n"
        "                 again, so the slope does not crease at every contour.\n"
        "                 A contour cell is moved off its level by --lines at\n"
        "                 most 12.5 m. In core only\n"
        "  --lines FILE   the contour lines the constraints were burned from\n"
        "                 (layer contour, field ele): the plate holds each\n"
        "                 contour cell at its line's level carried to the\n"
        "                 cell's centre, not at the level itself\n"
        "  --plate-band N the plate solves cells within N of a constraint;\n"
        "                 beyond, the second pass stands. 0 all (default 8)\n"
        "  --plate-kink M hold the second pass where it kinks by over M\n"
        "                 metres, a cliff's top (default 40, 0 none)\n"
        "  --plate-steps N   the plate's steps at most (default 10)\n"
        "  --no-edge-void the raster's edge is not the end of the drawn ground:\n"
        "                 unreached ground there is solved, not held at zero.\n"
        "                 For a piece of a larger area; mark where nothing is\n"
        "                 drawn beyond by leaving those edge cells out of --mask\n"
        "  --water FILE   a raster the size of the constraints: where it is not\n"
        "                 zero the cell is water, held at zero by the second\n"
        "                 pass so the fill cannot cross it\n"
        "  --wall FILE    a raster the size of the constraints: where it is not\n"
        "                 zero the cell is a wall - a cliff. The first pass does\n"
        "                 not see past it, the second does not diffuse across it\n"
        "  --held FILE    a Float32 raster the size of the constraints: where it\n"
        "                 has a value (not its nodata, not NaN) the cell is held\n"
        "                 at that value by the second pass. The first pass does\n"
        "                 not see it; leave those cells out of the constraints.\n"
        "                 Outside --mask and in --water still win, at zero\n"
        "  --no-reach     accepted and ignored. It used to switch on what is now\n"
        "                 the only behaviour; see the note on reach in README.md\n"
        "  --mask FILE    a raster the size of the constraints: where it is zero\n"
        "                 no cell is filled, though contours there still count as\n"
        "                 evidence for cells outside it\n"
        "  --pass2-margin N   accepted and ignored. The second pass out of\n"
        "                 core was banded, and this was the bands' overlap\n"
        "  --max-mem MB   above this, the first pass works band by band and the\n"
        "                 second keeps what will not fit in files beside the\n"
        "                 output; the answer is the same (default 4096)\n"
        "  --threads N    (default: all but two, to leave the box usable)\n"
        "  --version      print the version and exit\n");
    exit(2);
}

/*
 * Pass 1 over a band of rows. The band carries a margin of radius above and
 * below, because a cell only ever looks that far, so rows [margin, margin+h)
 * of the band see exactly what they would in the whole raster. The summed area
 * table is the reason this matters: it is eight bytes a cell, and on a zone of
 * 2.5 gigapixels that alone is twenty gigabytes.
 */
static long long pass1_band(GDALRasterBandH sb, GDALRasterBandH mb, GDALRasterBandH lb,
                            const Rays *rays, int radius,
                            double grad_min, int barrier, int has_nd, double nd,
                            int cols, int rows, int y0, int h,
                            elev *out)
{
    unsigned char *mask = NULL, *wall = NULL;
    int top = y0 - radius, bot = y0 + h + radius;
    int bh, margin;
    long long filled;
    elev *v;
    if (top < 0) top = 0;
    if (bot > rows) bot = rows;
    bh = bot - top;
    margin = y0 - top;
    v = malloc((size_t) cols * bh * sizeof *v);
    if (!v) { fprintf(stderr, "isofill: out of memory\n"); exit(1); }
    if (GDALRasterIO(sb, GF_Read, 0, top, cols, bh, v, cols, bh,
                     GDT_Float32, 0, 0) != CE_None) {
        fprintf(stderr, "isofill: read failed\n"); exit(1);
    }
    /*
     * The mask says where a cell may be filled, not which constraints count -
     * a contour just outside it is still evidence for a cell just inside, so
     * the band is read whole and only the writing is restricted.
     */
    if (mb) {
        mask = malloc((size_t) cols * h);
        if (!mask) { fprintf(stderr, "isofill: out of memory\n"); exit(1); }
        IO_(GDALRasterIO(mb, GF_Read, 0, y0, cols, h, mask, cols, h,
                         GDT_Byte, 0, 0));
    }
    /* the wall as the constraints are read, margin and all: it hides what
     * is behind it from a cell a radius off, in the next band */
    if (lb) {
        wall = malloc((size_t) cols * bh);
        if (!wall) { fprintf(stderr, "isofill: out of memory\n"); exit(1); }
        IO_(GDALRasterIO(lb, GF_Read, 0, top, cols, bh, wall, cols, bh, GDT_Byte, 0, 0));
    }
    filled = pass1_core(v, cols, bh, margin, h, mask, wall, rays, radius, grad_min, 
                        barrier, has_nd, nd, out);
    free(wall);
    free(mask);
    free(v);
    return filled;
}

int main(int argc, char **argv)
{
    const char *in_path = NULL, *out_path = NULL, *mask_path = NULL;
    const char *water_path = NULL, *held_path = NULL, *wall_path = NULL;
    isofill_params d;
    int radius, do_pass2, threads, edge_void, thin_plate, i, plate_band, plate_steps;
    double grad_min, max_mem = 4096, tension, plate_kink, plate_mb = 0;
    const char *lines_path = NULL;
    int barrier, plate_opts = 0;

    /* the one place the defaults live; the library hands out the same */
    isofill_params_default(&d);
    radius = d.radius; barrier = d.barrier; grad_min = d.grad_min;
    do_pass2 = d.pass2; threads = d.threads; edge_void = d.edge_void;
    thin_plate = d.thin_plate; tension = d.tension;
    plate_band = d.plate_band; plate_kink = d.plate_kink; plate_steps = d.plate_steps;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--radius") && i + 1 < argc) radius = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--grad-min") && i + 1 < argc) grad_min = atof(argv[++i]);
        else if (!strcmp(argv[i], "--max-mem") && i + 1 < argc) max_mem = atof(argv[++i]);
        else if (!strcmp(argv[i], "--mask") && i + 1 < argc) mask_path = argv[++i];
        else if (!strcmp(argv[i], "--water") && i + 1 < argc) water_path = argv[++i];
        else if (!strcmp(argv[i], "--held") && i + 1 < argc) held_path = argv[++i];
        else if (!strcmp(argv[i], "--wall") && i + 1 < argc) wall_path = argv[++i];
        else if (!strcmp(argv[i], "--barrier") && i + 1 < argc) barrier = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-reach")) ;   /* was a switch, now the only behaviour */
        else if (!strcmp(argv[i], "--pass2-margin") && i + 1 < argc) ++i;   /* the bands' overlap, gone */
        else if (!strcmp(argv[i], "--no-pass2")) do_pass2 = 0;
        else if (!strcmp(argv[i], "--no-edge-void")) edge_void = 0;
        else if (!strcmp(argv[i], "--thin-plate") && i + 1 < argc) { thin_plate = 1; tension = atof(argv[++i]); }
        else if (!strcmp(argv[i], "--lines") && i + 1 < argc) lines_path = argv[++i];
        else if (!strcmp(argv[i], "--plate-band") && i + 1 < argc) { plate_band = atoi(argv[++i]); plate_opts = 1; }
        else if (!strcmp(argv[i], "--plate-kink") && i + 1 < argc) { plate_kink = atof(argv[++i]); plate_opts = 1; }
        else if (!strcmp(argv[i], "--plate-steps") && i + 1 < argc) { plate_steps = atoi(argv[++i]); plate_opts = 1; }
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--version")) { printf("isofill %s\n", ISOFILL_VERSION); return 0; }
        else if (!strcmp(argv[i], "--explain") && i + 2 < argc) {
            g_explain_x = atoi(argv[++i]); g_explain_y = atoi(argv[++i]);
            threads = 1;
        }
        else if (argv[i][0] == '-') usage();
        else if (!in_path) in_path = argv[i];
        else if (!out_path) out_path = argv[i];
        else usage();
    }
    if (!in_path || !out_path) usage();
    if (thin_plate && !(tension >= 0)) {
        fprintf(stderr, "isofill: --thin-plate takes a tension of 0 or more\n");
        return 1;
    }
    if (!thin_plate && (lines_path || plate_opts))
        fprintf(stderr, "isofill: warning: --lines and --plate-* do nothing without --thin-plate\n");
    if (thin_plate && !do_pass2)
        fprintf(stderr, "isofill: warning: --thin-plate does nothing with --no-pass2\n");
#ifdef _OPENMP
    /*
     * All but two cores by default - isofill_resolve_threads, which the
     * library uses for the same reason. util renders tiles and serves the
     * wiki while this runs, and a fill which takes every core starves them;
     * the headroom is worth six and a half per cent.
     */
    threads = isofill_resolve_threads(threads);
    omp_set_num_threads(threads);
    fprintf(stderr, "  %d of %d cores\n", threads, omp_get_num_procs());
#else
    (void) threads;
#endif

    GDALAllRegister();
    {
        GDALDatasetH src = GDALOpen(in_path, GA_ReadOnly);
        GDALDatasetH msk = NULL, wat = NULL, hld = NULL, wal = NULL;
        GDALRasterBandH sb, mb = NULL, wb = NULL, hb = NULL, lb = NULL;
        int cols, rows, has_nd = 0, held_has_nd = 0;
        double held_nd = 0;
        double nd, gt[6], whole_mb;
        Rays *rays;
        GDALDatasetH dst;
        char **opts = NULL;
        long long filled = 0;

        if (!src) { fprintf(stderr, "isofill: cannot open %s\n", in_path); return 1; }
        sb = GDALGetRasterBand(src, 1);
        cols = GDALGetRasterXSize(src);
        rows = GDALGetRasterYSize(src);
        nd = GDALGetRasterNoDataValue(sb, &has_nd);
        GDALGetGeoTransform(src, gt);
        if (mask_path) {
            msk = GDALOpen(mask_path, GA_ReadOnly);
            if (!msk) {
                fprintf(stderr, "isofill: cannot open %s\n", mask_path); return 1;
            }
            if (GDALGetRasterXSize(msk) != cols || GDALGetRasterYSize(msk) != rows) {
                fprintf(stderr, "isofill: mask is %dx%d, constraints are %dx%d\n",
                        GDALGetRasterXSize(msk), GDALGetRasterYSize(msk), cols, rows);
                return 1;
            }
            mb = GDALGetRasterBand(msk, 1);
        }
        if (water_path) {
            wat = GDALOpen(water_path, GA_ReadOnly);
            if (!wat) {
                fprintf(stderr, "isofill: cannot open %s\n", water_path); return 1;
            }
            if (GDALGetRasterXSize(wat) != cols || GDALGetRasterYSize(wat) != rows) {
                fprintf(stderr, "isofill: water is %dx%d, constraints are %dx%d\n",
                        GDALGetRasterXSize(wat), GDALGetRasterYSize(wat), cols, rows);
                return 1;
            }
            wb = GDALGetRasterBand(wat, 1);
        }
        if (held_path) {
            hld = GDALOpen(held_path, GA_ReadOnly);
            if (!hld) {
                fprintf(stderr, "isofill: cannot open %s\n", held_path); return 1;
            }
            if (GDALGetRasterXSize(hld) != cols || GDALGetRasterYSize(hld) != rows) {
                fprintf(stderr, "isofill: held is %dx%d, constraints are %dx%d\n",
                        GDALGetRasterXSize(hld), GDALGetRasterYSize(hld), cols, rows);
                return 1;
            }
            hb = GDALGetRasterBand(hld, 1);
            held_nd = GDALGetRasterNoDataValue(hb, &held_has_nd);
        }
        if (wall_path) {
            wal = GDALOpen(wall_path, GA_ReadOnly);
            if (!wal) {
                fprintf(stderr, "isofill: cannot open %s\n", wall_path); return 1;
            }
            if (GDALGetRasterXSize(wal) != cols || GDALGetRasterYSize(wal) != rows) {
                fprintf(stderr, "isofill: wall is %dx%d, constraints are %dx%d\n",
                        GDALGetRasterXSize(wal), GDALGetRasterYSize(wal), cols, rows);
                return 1;
            }
            lb = GDALGetRasterBand(wal, 1);
        }
        rays = rays_build(radius);

        /* the thin plate: its six floats a cell only over the tiles it can
         * write, found from the constraints and the held values a block of
         * rows at a time (isofill_plate_mb) */
        if (thin_plate) {
            int tc = (cols + ISOFILL_PLATE_TILE - 1) / ISOFILL_PLATE_TILE;
            int tr = (rows + ISOFILL_PLATE_TILE - 1) / ISOFILL_PLATE_TILE, y;
            unsigned char *tiles = calloc((size_t) tc * tr, 1);
            float *blk = malloc((size_t) cols * ISOFILL_PLATE_TILE * sizeof *blk);
            if (!tiles || !blk) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
            for (y = 0; y < rows; y += ISOFILL_PLATE_TILE) {
                int h = y + ISOFILL_PLATE_TILE <= rows ? ISOFILL_PLATE_TILE : rows - y;
                IO_(GDALRasterIO(sb, GF_Read, 0, y, cols, h, blk, cols, h, GDT_Float32, 0, 0));
                isofill_plate_tiles(blk, has_nd, nd, cols, y, h, tiles);
                if (hb) {
                    IO_(GDALRasterIO(hb, GF_Read, 0, y, cols, h, blk, cols, h, GDT_Float32, 0, 0));
                    isofill_plate_tiles(blk, held_has_nd, held_nd, cols, y, h, tiles);
                }
            }
            plate_mb = isofill_plate_mb(cols, rows, tiles);
            free(tiles); free(blk);
        }

        /* the peak in core, honestly (isofill_core_mb), with GDAL's block
         * cache, which reading the rasters fills, and the margin */
        whole_mb = isofill_core_mb(cols, rows,
                                   (mb ? ISOFILL_MB_MASK : 0) | (wb ? ISOFILL_MB_WATER : 0)
                                   | (hb ? ISOFILL_MB_HELD : 0) | (lb ? ISOFILL_MB_WALL : 0), plate_mb)
                 + (double) GDALGetCacheMax64() / (1024 * 1024);
        whole_mb *= ISOFILL_MB_MARGIN;

        opts = CSLSetNameValue(opts, "TILED", "YES");
        /*
         * ZSTD, not DEFLATE: the same size on this data to within a fifth of a
         * percent, and faster both ways. Lossless, deliberately - this output
         * is the input to demLandClamp, and a lossy intermediate would round
         * twice before anything is published. LERC belongs on the published
         * DEM, once.
         */
        opts = CSLSetNameValue(opts, "COMPRESS", "ZSTD");
        opts = CSLSetNameValue(opts, "ZSTD_LEVEL", "9");
        /*
         * 3, the floating point predictor, not 2. DEFLATE on raw float bytes
         * compresses badly - the exponent and mantissa interleave into
         * something close to noise - and zone-ellarca's DEM came out at 116 MB
         * against 11 for the Int16 it replaced, ten times rather than the two
         * the extra bytes account for. The float predictor separates the bytes
         * of each value before deflating, which is what the type needs.
         */
        opts = CSLSetNameValue(opts, "PREDICTOR", "3");
        opts = CSLSetNameValue(opts, "BIGTIFF", "IF_SAFER");

        fprintf(stderr, "  %dx%d, radius %d, %d rays, %.0f MB whole with its margin (limit %.0f)\n",
                cols, rows, radius, rays->noff, whole_mb, max_mem);

        if (whole_mb <= max_mem) {
            /*
             * Small enough to hold: read it all, call the library's fill -
             * the same function a program linking libisofill calls, so what
             * the binary writes and what the library returns cannot differ -
             * and write it once.
             */
            size_t n = (size_t) cols * rows;
            elev *out = malloc(n * sizeof *out);
            elev *cons = malloc(n * sizeof *cons);
            unsigned char *mbuf = NULL, *wbuf = NULL, *lbuf = NULL;
            float *hbuf = NULL;
            isofill_params p = d;   /* every field set, the ones no option names too */
            isofill_layers L;
            LinesBuf lnb;
            isofill_lines ll;
            memset(&lnb, 0, sizeof lnb);
            if (!out || !cons) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
            if (GDALRasterIO(sb, GF_Read, 0, 0, cols, rows, cons, cols, rows,
                             GDT_Float32, 0, 0) != CE_None) {
                fprintf(stderr, "isofill: read failed\n"); return 1;
            }
            if (mb) {
                mbuf = malloc(n);
                if (!mbuf) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                IO_(GDALRasterIO(mb, GF_Read, 0, 0, cols, rows, mbuf, cols, rows, GDT_Byte, 0, 0));
            }
            if (wb) {
                wbuf = malloc(n);
                if (!wbuf) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                IO_(GDALRasterIO(wb, GF_Read, 0, 0, cols, rows, wbuf, cols, rows, GDT_Byte, 0, 0));
            }
            if (lb) {
                lbuf = malloc(n);
                if (!lbuf) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                IO_(GDALRasterIO(lb, GF_Read, 0, 0, cols, rows, lbuf, cols, rows, GDT_Byte, 0, 0));
            }
            if (hb) {
                hbuf = malloc(n * sizeof *hbuf);
                if (!hbuf) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                IO_(GDALRasterIO(hb, GF_Read, 0, 0, cols, rows, hbuf, cols, rows, GDT_Float32, 0, 0));
                fprintf(stderr, "  %lld cells held for pass 2\n",
                        held_unset(hbuf, n, held_has_nd, held_nd));
            }
            p.radius = radius; p.barrier = barrier; p.grad_min = grad_min;
            p.pass2 = do_pass2;
            p.edge_void = edge_void;
            p.thin_plate = thin_plate; p.tension = tension;
            p.plate_band = plate_band; p.plate_kink = plate_kink; p.plate_steps = plate_steps;
            /* the number this run resolved to, not a zero: the library
             * resolves a zero itself now, so a zero here would answer
             * --threads 4 with all but two */
            p.threads = threads;
            memset(&L, 0, sizeof L);
            L.mask = mbuf; L.water = wbuf; L.held = hbuf; L.wall = lbuf;
            if (lines_path && thin_plate) {
                if (read_lines(lines_path, gt, &lnb)) return 1;
                ll.count = lnb.count; ll.points = lnb.points; ll.xy = lnb.xy; ll.level = lnb.level;
                L.lines = &ll;
                fprintf(stderr, "  %d contour lines, %zu points\n", lnb.count, lnb.nxy / 2);
            }
            filled = isofill_run_layers(cons, has_nd, nd, &L, cols, rows, &p, out, NULL);
            free(cons); free(mbuf); free(wbuf); free(hbuf); free(lbuf);
            free(lnb.points); free(lnb.xy); free(lnb.level);
            if (filled < 0) {
                fprintf(stderr, "isofill: %s\n", filled == -2 ? "out of memory" : "bad arguments");
                return 1;
            }
            fprintf(stderr, "  pass 1 set %lld of %lld cells\n", filled, (long long) n);
            if (do_pass2) fprintf(stderr, "  pass 2 complete\n");
            if (do_pass2 && thin_plate) fprintf(stderr, "  thin plate complete, tension %g\n", tension);
            dst = GDALCreate(GDALGetDriverByName("GTiff"), out_path, cols, rows, 1,
                             GDT_Float32, opts);
            GDALSetGeoTransform(dst, gt);
            GDALSetProjection(dst, GDALGetProjectionRef(src));
            if (!do_pass2)
                GDALSetRasterNoDataValue(GDALGetRasterBand(dst, 1), NO_ELEV);
            if (GDALRasterIO(GDALGetRasterBand(dst, 1), GF_Write, 0, 0, cols, rows,
                             out, cols, rows, GDT_Float32, 0, 0) != CE_None)
                fprintf(stderr, "isofill: write failed\n");
            GDALClose(dst);
            free(out);
        } else {
            /*
             * Too large. Pass 1 runs band by band into a temporary, and pass 2
             * reads that back and solves it whole, its arrays in files where
             * they will not fit. Both sit beside the output, so the output
             * directory needs the room.
             */
            char t1[4096];
            GDALDatasetH p1;
            int h, y0, band_rows;
            elev *out;
            double per_row;

            snprintf(t1, sizeof t1, "%s.pass1.tif", out_path);

            /* Rows that fit: the values and the output are an elev each and the
             * constraint flag a byte, so nine bytes a cell, and the summed area
             * table eight more. It said five while an elev was a short, and
             * kept saying it after they became floats - which on zone-axian
             * banded to 25371 rows where the budget allowed about 19000, and
             * took the peak to 32.8 GB against a 20 GB limit. */
            per_row = ((double) cols * (sizeof(elev) + 1.0)
                       + (double) (cols + 1) * 8.0) / (1024 * 1024);
            /*
             * The output array is held whole while the bands go past it, so the
             * budget for a band is what is left after it - four bytes a cell,
             * 8.4 GB on zone-axian. Sizing the band to the full budget instead
             * put the peak at output plus band: 23.5 GB against a stated 15000,
             * which is where the ratio between what this promises and what the
             * process actually takes was coming from.
             */
            {
                double out_mb = (double) cols * rows * sizeof(elev) / (1024 * 1024);
                double avail = max_mem - out_mb;
                if (avail < max_mem / 4.0) avail = max_mem / 4.0;
                band_rows = (int) (avail / per_row) - 2 * radius;
            }
            if (band_rows < 64) band_rows = 64;
            if (band_rows > rows) band_rows = rows;
            fprintf(stderr, "  banding: %d rows at a time, %d bands\n",
                    band_rows, (rows + band_rows - 1) / band_rows);

            p1 = GDALCreate(GDALGetDriverByName("GTiff"), t1, cols, rows, 1,
                            GDT_Float32, opts);
            if (!p1) { fprintf(stderr, "isofill: cannot create %s\n", t1); return 1; }
            out = malloc((size_t) cols * band_rows * sizeof *out);
            if (!out) { fprintf(stderr, "isofill: out of memory\n"); return 1; }

            for (y0 = 0; y0 < rows; y0 += band_rows) {
                h = (y0 + band_rows <= rows) ? band_rows : rows - y0;
                filled += pass1_band(sb, mb, lb, rays, radius, grad_min, barrier, has_nd, nd,
                                     cols, rows, y0, h, out);
                IO_(GDALRasterIO(GDALGetRasterBand(p1, 1), GF_Write, 0, y0, cols, h,
                                 out, cols, h, GDT_Float32, 0, 0));
                fprintf(stderr, "\r  pass 1 %d%%", (int) (100.0 * (y0 + h) / rows));
            }
            free(out);
            fprintf(stderr, "\r  pass 1 set %lld of %lld cells\n", filled,
                    (long long) cols * rows);

            dst = GDALCreate(GDALGetDriverByName("GTiff"), out_path, cols, rows, 1,
                             GDT_Float32, opts);
            GDALSetGeoTransform(dst, gt);
            GDALSetProjection(dst, GDALGetProjectionRef(src));
            if (do_pass2) {
                {
                    /*
                     * The whole raster's solve, in memory or not. The first
                     * pass banded and the second does not have to: where there
                     * is room for the solve but not for the first pass's
                     * summed-area table - most of the gap, at eight bytes a
                     * cell - it is held. Where there is not, the arrays that
                     * will not fit in --max-mem go to files beside the output
                     * and the same solve runs over them (see big_alloc), so the
                     * answer is the same to the bit either way.
                     */
                    int held = diffuse_mb(cols, rows, 2 + (lb != NULL)) + plate_mb <= max_mem;
                    elev *whole;
                    unsigned char *wm = NULL, *mm = NULL, *lm = NULL, *pin = NULL;
                    char *dir = CPLStrdup(CPLGetPath(out_path));
                    isofill_params pp = d;
                    LineOff lo;
                    memset(&lo, 0, sizeof lo);
                    if (!held) {
                        big.on = 1;
                        big.left = max_mem * 1024.0 * 1024.0;
                        big.dir = dir[0] ? dir : ".";
                    }
                    if (thin_plate) {
                        /*
                         * What the plate holds, the constraints and the held
                         * cells, and the lines' offsets, as the library makes
                         * them in core (isofill_run_layers). The constraints
                         * whole for those, and gone before the solve's arrays
                         * are made; in a file too, where they will not fit.
                         */
                        size_t n = (size_t) cols * rows, j;
                        float *cons = big_alloc(n * sizeof *cons, 0);
                        pin = big_alloc(n, 0);
                        if (!cons || !pin) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                        IO_(GDALRasterIO(sb, GF_Read, 0, 0, cols, rows, cons, cols, rows,
                                         GDT_Float32, 0, 0));
                        for (j = 0; j < n; j++)
                            pin[j] = (unsigned char) (has_nd ? cons[j] != (float) nd
                                                             : cons[j] != (float) NO_ELEV);
                        if (hb) {
                            int blk = 256, y;
                            float *hrow = malloc((size_t) cols * blk * sizeof *hrow);
                            if (!hrow) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                            for (y = 0; y < rows; y += blk) {
                                int hh = y + blk <= rows ? blk : rows - y;
                                size_t m = (size_t) cols * hh, i;
                                IO_(GDALRasterIO(hb, GF_Read, 0, y, cols, hh, hrow, cols, hh,
                                                 GDT_Float32, 0, 0));
                                held_unset(hrow, m, held_has_nd, held_nd);
                                for (i = 0; i < m; i++)
                                    if (is_held(hrow[i])) pin[(size_t) y * cols + i] = 1;
                            }
                            free(hrow);
                        }
                        if (lines_path) {
                            LinesBuf lnb;
                            isofill_lines ll;
                            memset(&lnb, 0, sizeof lnb);
                            if (read_lines(lines_path, gt, &lnb)) return 1;
                            ll.count = lnb.count; ll.points = lnb.points; ll.xy = lnb.xy; ll.level = lnb.level;
                            fprintf(stderr, "  %d contour lines, %zu points\n", lnb.count, lnb.nxy / 2);
                            if (line_offsets(&ll, cons, has_nd, nd, cols, rows, &lo) != 0) {
                                fprintf(stderr, "isofill: out of memory\n"); return 1;
                            }
                            free(lnb.points); free(lnb.xy); free(lnb.level);
                        }
                        big_free(cons);
                        pp.thin_plate = 1; pp.tension = tension;
                        pp.plate_band = plate_band; pp.plate_kink = plate_kink; pp.plate_steps = plate_steps;
                        pp.threads = threads;
                    }
                    whole = big_alloc((size_t) cols * rows * sizeof *whole, 0);
                    if (!whole) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                    fprintf(stderr, held ? "  pass 2: whole raster, %.0f MB of %.0f\n"
                                         : "  pass 2: whole raster, %.0f MB against %.0f - "
                                           "what will not fit in a file beside the output\n",
                            diffuse_mb(cols, rows, 2 + (lb != NULL)), max_mem);
                    IO_(GDALRasterIO(GDALGetRasterBand(p1, 1), GF_Read, 0, 0,
                                     cols, rows, whole, cols, rows, GDT_Float32, 0, 0));
                    if (hb) {
                        /* a block of rows at a time, into the surface the
                         * first pass left: what the library does in one go */
                        int blk = 256, y;
                        long long put = 0, reached;
                        float *hrow = malloc((size_t) cols * blk * sizeof *hrow);
                        /* each row's marks, a byte a cell, for the pass down
                         * the columns: in a file where it will not fit, and
                         * freed before the second pass makes its arrays, so
                         * the peak here - the surface and the marks, five
                         * bytes a cell - is under the solve's own */
                        unsigned char *rowd = big_alloc((size_t) cols * rows, 0);
                        if (!hrow || !rowd) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                        for (y = 0; y < rows; y += blk) {
                            int hh = y + blk <= rows ? blk : rows - y;
                            size_t m = (size_t) cols * hh;
                            IO_(GDALRasterIO(hb, GF_Read, 0, y, cols, hh, hrow, cols, hh,
                                             GDT_Float32, 0, 0));
                            held_unset(hrow, m, held_has_nd, held_nd);
                            held_rows(hrow, cols, hh, radius, rowd + (size_t) y * cols);
                            put += apply_held(whole + (size_t) y * cols, hrow, m);
                        }
                        free(hrow);
                        reached = held_reach(whole, rowd, cols, rows, radius);
                        big_free(rowd);
                        if (reached < 0) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                        fprintf(stderr, "  %lld cells held for pass 2, %lld more in reach of them\n",
                                put, reached);
                    }
                    if (wb) {
                        wm = big_alloc((size_t) cols * rows, 0);
                        if (!wm) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                        IO_(GDALRasterIO(wb, GF_Read, 0, 0, cols, rows, wm, cols, rows,
                                         GDT_Byte, 0, 0));
                    }
                    if (mb) {
                        mm = big_alloc((size_t) cols * rows, 0);
                        if (!mm) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                        IO_(GDALRasterIO(mb, GF_Read, 0, 0, cols, rows, mm, cols, rows,
                                         GDT_Byte, 0, 0));
                    }
                    if (lb) {
                        lm = big_alloc((size_t) cols * rows, 0);
                        if (!lm) { fprintf(stderr, "isofill: out of memory\n"); return 1; }
                        IO_(GDALRasterIO(lb, GF_Read, 0, 0, cols, rows, lm, cols, rows,
                                         GDT_Byte, 0, 0));
                    }
                    if (diffuse(whole, &wm, &mm, lb ? &lm : NULL, cols, rows, edge_void,
                                pin, lo.n ? &lo : NULL, thin_plate ? &pp : NULL) != 0) {
                        fprintf(stderr, "isofill: out of memory for pass 2\n");
                        exit(1);
                    }
                    big_free(pin);
                    lineoff_free(&lo);
                    /* no mask pass afterwards: diffuse fixes the cells outside
                     * it at zero and the solve never moves a fixed cell, so the
                     * zeroing the linear path needed is already done */
                    IO_(GDALRasterIO(GDALGetRasterBand(dst, 1), GF_Write, 0, 0,
                                     cols, rows, whole, cols, rows, GDT_Float32, 0, 0));
                    big_free(whole);
                    if (!held)
                        fprintf(stderr, "  pass 2: %.0f bytes of its arrays were in files\n", big.filed);
                    /* every array is freed by now; the record goes with them,
                     * so nothing after can be taken for one in a file */
                    big.on = 0;
                    big.dir = NULL;
                    free(big.a);
                    big.a = NULL;
                    big.na = big.cap = 0;
                    CPLFree(dir);
                    fprintf(stderr, "  pass 2 complete\n");
                    if (thin_plate) fprintf(stderr, "  thin plate complete, tension %g\n", tension);
                }
            } else {
                elev *row = malloc((size_t) cols * sizeof *row);
                int y;
                GDALSetRasterNoDataValue(GDALGetRasterBand(dst, 1), NO_ELEV);
                for (y = 0; y < rows; y++) {
                    IO_(GDALRasterIO(GDALGetRasterBand(p1, 1), GF_Read, 0, y, cols, 1,
                                     row, cols, 1, GDT_Float32, 0, 0));
                    IO_(GDALRasterIO(GDALGetRasterBand(dst, 1), GF_Write, 0, y, cols, 1,
                                     row, cols, 1, GDT_Float32, 0, 0));
                }
                free(row);
            }
            GDALClose(dst);
            GDALClose(p1);
            VSIUnlink(t1);
        }

        if (msk) GDALClose(msk);
        if (wat) GDALClose(wat);
        if (hld) GDALClose(hld);
        if (wal) GDALClose(wal);
        GDALClose(src);
        CSLDestroy(opts);
        rays_free(rays);
    }
    return 0;
}
#endif /* ISOFILL_NO_MAIN */
