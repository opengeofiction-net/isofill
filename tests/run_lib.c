/*
 * The library, exercised: fill a small raster between two contours and check
 * what a caller is entitled to. Modest, as the spec said isofill's C tests
 * would be; the golden reference in the danu repository is the one that
 * pins the surface itself.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "isofill.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#define COLS 32
#define ROWS 16
#define NO_ELEV ((float) ISOFILL_NO_ELEV)

static int fail(const char *what)
{
    fprintf(stderr, "run_lib: %s\n", what);
    return 1;
}

int main(void)
{
    static float cons[COLS * ROWS], out[COLS * ROWS];
    static unsigned char mask[COLS * ROWS];
    isofill_params p;
    long long filled;
    int x, y;

    if (strcmp(isofill_version(), ISOFILL_VERSION) != 0)
        return fail("isofill_version() is not the header's ISOFILL_VERSION");

    /* start from the binary's defaults and set only what this test means to */
    isofill_params_default(&p);
    if (p.radius != 20 || p.barrier != 1 || p.grad_min != 0.02 || p.pass2 != 1)
        return fail("isofill_params_default() is not the command line's defaults");
    p.threads = 1;
    /* a million cells: the caller's ten bytes a cell and the first pass's
     * seven and its eight-byte summed area table, 23.9 MB; the held values
     * four bytes more, and a plate larger than the first pass in its place */
    if (fabs(isofill_whole_mb(1000, 1000) - (17e6 + 1001.0 * 1001 * 8) / (1024 * 1024)) > 1e-9)
        return fail("isofill_whole_mb(1000, 1000) is not about 23.9 MB");
    if (fabs(isofill_core_mb(1000, 1000, ISOFILL_MB_MASK | ISOFILL_MB_WATER | ISOFILL_MB_HELD, 0)
             - isofill_whole_mb(1000, 1000) - 4e6 / (1024 * 1024)) > 1e-9)
        return fail("isofill_core_mb does not count the held values at four bytes a cell");
    if (fabs(isofill_core_mb(1000, 1000, ISOFILL_MB_MASK | ISOFILL_MB_WATER, 100)
             - (10e6 + 2e6) / (1024 * 1024) - 100) > 1e-9)
        return fail("isofill_core_mb does not take a plate larger than the first pass in its place");

    /* two contours: 100 m down column 4, 200 m down column 27; everything
     * else unset, and the whole raster inside the mask */
    for (y = 0; y < ROWS; y++)
        for (x = 0; x < COLS; x++) {
            cons[y * COLS + x] = x == 4 ? 100.0f : x == 27 ? 200.0f : NO_ELEV;
            mask[y * COLS + x] = 1;
        }

    filled = isofill_run(cons, 0, 0.0, mask, NULL, COLS, ROWS, &p, out);
    if (filled < 0) return fail("isofill_run returned an error");
    if (filled == 0) return fail("the first pass set nothing between two contours in plain sight");

    /*
     * The interior only. The two columns beside each contour are inside the
     * --barrier dilation, so the first pass sees one level there and the
     * second fills them; and in the raster's top and bottom rows the unset
     * cells anchor toward zero beyond the drawn area, as the second pass is
     * meant to - the constraints themselves are fixed cells and do not move,
     * which the loop above checks on every row. Both are isofill's behaviour,
     * not the library's, and neither is what this asks.
     */
    for (y = 0; y < ROWS; y++)
        if (out[y * COLS + 4] != 100.0f || out[y * COLS + 27] != 200.0f)
            return fail("a constraint did not come back as itself");
    for (y = 3; y < ROWS - 3; y++) {
        float prev = 100.0f;
        for (x = 7; x <= 24; x++) {
            float v = out[y * COLS + x];
            if (v < 100.0f || v > 200.0f) return fail("a cell between the contours is outside them");
            if (v < prev) return fail("the surface between the contours is not monotonic");
            prev = v;
        }
        /* and the barrier-adjacent cells the first pass declined were filled by the second */
        for (x = 5; x <= 6; x++)
            if (out[y * COLS + x] <= -32000.0f) return fail("a declined cell was left as a sentinel");
    }
    /* the caller's arrays were not written */
    if (cons[7 * COLS + 10] != NO_ELEV) return fail("isofill_run wrote to the constraints");

    /*
     * isofill_run_ex hands back the first pass from the same run. What it
     * gives has to be what a second run with pass2 off would write, cell for
     * cell, or a caller reading it is reading something else - and the finished
     * surface has to be the one isofill_run gives, so keeping the first pass
     * costs nothing but the copy.
     */
    {
        static float both[COLS * ROWS], p1[COLS * ROWS], only1[COLS * ROWS];
        long long f_ex, f_1;
        size_t i;
        isofill_params_default(&p);
        p.threads = 1;
        f_ex = isofill_run_ex(cons, 0, 0.0, mask, NULL, COLS, ROWS, &p, both, p1);
        if (f_ex != filled) return fail("isofill_run_ex filled a different number of cells");
        for (i = 0; i < (size_t) COLS * ROWS; i++)
            if (both[i] != out[i]) return fail("isofill_run_ex's surface is not isofill_run's");
        p.pass2 = 0;
        f_1 = isofill_run(cons, 0, 0.0, mask, NULL, COLS, ROWS, &p, only1);
        if (f_1 != filled) return fail("--no-pass2 filled a different number of cells");
        for (i = 0; i < (size_t) COLS * ROWS; i++)
            if (p1[i] != only1[i]) return fail("the kept first pass is not what --no-pass2 writes");
        /* and it really is the first pass, not the finished surface: the cells
         * beside the barrier that the second pass filled are still sentinels */
        if (p1[7 * COLS + 5] > -32000.0f) return fail("the kept first pass has no declined cells in it");
        /* NULL is allowed and is what isofill_run passes */
        isofill_params_default(&p);
        p.threads = 1;
        if (isofill_run_ex(cons, 0, 0.0, mask, NULL, COLS, ROWS, &p, both, NULL) != filled)
            return fail("isofill_run_ex with no pass1_out is not isofill_run");
    }

    /* and bad arguments are refused, not acted on */
    if (isofill_run(NULL, 0, 0.0, NULL, NULL, COLS, ROWS, &p, out) != -1) return fail("NULL constraints accepted");
    p.radius = 0;
    if (isofill_run(cons, 0, 0.0, NULL, NULL, COLS, ROWS, &p, out) != -1) return fail("radius 0 accepted");

    /*
     * isofill_diffuse: the second pass on its own. Given the surface pass 1
     * left, it has to produce what isofill_run produces, cell for cell, or a
     * caller composing the two passes by hand is not composing the same fill.
     */
    {
        static float whole[COLS * ROWS], p1[COLS * ROWS], piece[COLS * ROWS];
        size_t i;
        isofill_params_default(&p);
        p.threads = 1;
        if (isofill_run_ex(cons, 0, 0.0, mask, NULL, COLS, ROWS, &p, whole, p1) < 0)
            return fail("isofill_run_ex returned an error");
        memcpy(piece, p1, sizeof piece);
        if (isofill_diffuse(piece, mask, NULL, COLS, ROWS) != 0)
            return fail("isofill_diffuse returned an error");
        for (i = 0; i < (size_t) COLS * ROWS; i++)
            if (piece[i] != whole[i])
                return fail("isofill_diffuse is not the pass 2 isofill_run does");
        if (isofill_diffuse(NULL, NULL, NULL, COLS, ROWS) != -1)
            return fail("isofill_diffuse accepted a null surface");
    }

    /*
     * And what it is for: a box cut out of a larger surface, with its rim
     * written from the answer the whole raster gave. Both contours here are on
     * the left, so the right-hand two thirds is out of reach of either - the
     * first pass declines it, and a whole-raster second pass floods it from the
     * raster edge and holds it at zero. A rim that says the ground goes on is
     * a different boundary, and the solve has to run up to it.
     */
    {
#define WCOLS 64
        static float far_cons[WCOLS * ROWS], loose[WCOLS * ROWS];
        static float far_p1[WCOLS * ROWS], bounded[WCOLS * ROWS];
        static unsigned char wide_mask[WCOLS * ROWS];
        int yy, xx, differs = 0;
        size_t i, mid = (size_t) (ROWS / 2) * WCOLS;
        for (yy = 0; yy < ROWS; yy++)
            for (xx = 0; xx < WCOLS; xx++) {
                size_t k = (size_t) yy * WCOLS + xx;
                far_cons[k] = xx == 4 ? 100.0f : xx == 10 ? 200.0f : NO_ELEV;
                /* a strip nobody drew, so the mask has something to do. It sits
                 * between the two contours, where the ground either side is in
                 * reach of both: out in the far third it would instead seed the
                 * void flood and hold everything beyond it at zero, which is
                 * the algorithm working and not this scenario */
                wide_mask[k] = (xx == 6 || xx == 7) ? 0 : 1;
            }
        isofill_params_default(&p);
        p.threads = 1;
        if (isofill_run_ex(far_cons, 0, 0.0, wide_mask, NULL, WCOLS, ROWS, &p, loose, far_p1) < 0)
            return fail("the wide raster would not fill");
        if (loose[mid + WCOLS - 2] != 0.0f)
            return fail("the far ground is not zeroed without a rim, so this tests nothing");

        memcpy(bounded, far_p1, sizeof bounded);
        for (yy = 0; yy < ROWS; yy++)
            for (xx = 0; xx < WCOLS; xx++)
                if (xx == 0 || xx == WCOLS - 1 || yy == 0 || yy == ROWS - 1)
                    bounded[(size_t) yy * WCOLS + xx] = 300.0f;
        if (isofill_diffuse(bounded, wide_mask, NULL, WCOLS, ROWS) != 0)
            return fail("the bounded diffuse returned an error");

        for (yy = 0; yy < ROWS; yy++)
            if (bounded[(size_t) yy * WCOLS + WCOLS - 1] != 300.0f)
                return fail("a rim cell moved - the rim was flooded or solved over");
        if (bounded[mid + WCOLS - 2] <= 0.0f)
            return fail("the ground beside the rim was not solved towards it");
        for (i = 0; i < (size_t) WCOLS * ROWS; i++)
            if (bounded[i] != loose[i]) differs++;
        if (differs < ROWS)
            return fail("the rim changed nothing, so it is not bounding the solve");
        /* the undrawn strip is zero, which is what passing the mask through is for */
        for (yy = 1; yy < ROWS - 1; yy++)
            for (xx = 6; xx <= 7; xx++)
                if (bounded[(size_t) yy * WCOLS + xx] != 0.0f)
                    return fail("a cell outside the mask was filled");
    }

    /*
     * edge_void: the raster's edge as the end of the drawn ground, or not.
     * Two contours on the left of a square raster; the rest is out of reach of
     * both. By default it floods from the edge and is held at zero. A raster
     * that is a piece of a larger drawn area - an editor's working set inside
     * its zone - says its edge is not the end (0): that ground is solved, the
     * edge mirrored rather than zero, so it runs on level from the contours.
     * Where there is nothing drawn beyond, the caller leaves those edge cells
     * out of the mask, and the flood starts there instead. Square, and wide
     * enough for the cycles: a strip a few dozen cells high coarsens to a
     * level too thin to carry a mirrored solve across it.
     */
    {
#define EW 256
        static float ec[EW * EW], held[EW * EW], solved[EW * EW], marked[EW * EW];
        static unsigned char all[EW * EW], ends[EW * EW];
        int yy, xx;
        size_t mid = (size_t) (EW / 2) * EW;
        for (yy = 0; yy < EW; yy++)
            for (xx = 0; xx < EW; xx++) {
                size_t k = (size_t) yy * EW + xx;
                ec[k] = xx == 4 ? 100.0f : xx == 10 ? 200.0f : NO_ELEV;
                all[k] = 1;
                ends[k] = xx == EW - 1 ? 0 : 1;      /* nothing drawn east of the raster */
            }
        isofill_params_default(&p);
        if (p.edge_void != 1) return fail("isofill_params_default() does not seed the void at the edge");
        p.threads = 1;
        if (isofill_run(ec, 0, 0.0, all, NULL, EW, EW, &p, held) < 0)
            return fail("edge_void 1 would not fill");
        if (held[mid + EW - 4] != 0.0f)
            return fail("edge_void 1: the far ground is not held at zero");
        p.edge_void = 0;
        if (isofill_run(ec, 0, 0.0, all, NULL, EW, EW, &p, solved) < 0)
            return fail("edge_void 0 would not fill");
        if (solved[mid + EW - 1] < 199.0f || solved[mid + EW - 1] > 200.5f)
            return fail("edge_void 0: the far ground does not run on level from the contours");
        if (isofill_run(ec, 0, 0.0, ends, NULL, EW, EW, &p, marked) < 0)
            return fail("edge_void 0 with an edge masked would not fill");
        if (marked[mid + EW - 4] != 0.0f)
            return fail("edge_void 0: an edge left out of the mask does not seed the void");
        /* reached ground is the first pass's either way */
        if (held[mid + 7] != solved[mid + 7] || held[mid + 7] != marked[mid + 7])
            return fail("edge_void changed ground the contours reach");
    }

    /*
     * isofill_run_held: cells held at the caller's values by the second pass,
     * unseen by the first. The square again, with a river at 150 m the whole
     * height of column 120, out in the ground neither contour reaches, and
     * nothing drawn east of the raster (edge_void 0, the east edge out of the
     * mask). Without the river that ground floods from the east and is held at
     * zero. With it, the river is ground: the flood stops at it, the ground
     * west of it is solved between the contours and the river, and the ground
     * east of it is still void.
     */
    {
        static float hc[EW * EW], hv[EW * EW], none[EW * EW], none1[EW * EW];
        static float got[EW * EW], got1[EW * EW], nanv[EW * EW];
        static unsigned char hm[EW * EW], hm2[EW * EW], hw[EW * EW];
        int yy, xx;
        size_t i, mid = (size_t) (EW / 2) * EW;
        for (yy = 0; yy < EW; yy++)
            for (xx = 0; xx < EW; xx++) {
                size_t k = (size_t) yy * EW + xx;
                hc[k] = xx == 4 ? 100.0f : xx == 10 ? 200.0f : NO_ELEV;
                hv[k] = xx == 120 ? 150.0f : NO_ELEV;
                nanv[k] = NAN;
                hm[k] = xx == EW - 1 ? 0 : 1;
                hm2[k] = hm[k] && !(yy == 40 && xx == 120);     /* one river cell undrawn */
                hw[k] = yy == 50 && xx == 120;                  /* and one in the water */
            }
        isofill_params_default(&p);
        p.threads = 1;
        p.edge_void = 0;
        if (isofill_run_ex(hc, 0, 0.0, hm, NULL, EW, EW, &p, none, none1) < 0)
            return fail("isofill_run_ex would not fill the held fixture");
        if (none[mid + 60] != 0.0f || none[mid + 120] != 0.0f)
            return fail("without the river its ground is not void, so this tests nothing");
        if (isofill_run_held(hc, 0, 0.0, hm, NULL, hv, EW, EW, &p, got, got1) < 0)
            return fail("isofill_run_held returned an error");
        for (yy = 0; yy < EW; yy++)
            if (got[(size_t) yy * EW + 120] != 150.0f)
                return fail("a held cell did not come back as its value");
        if (got[mid + 60] <= 150.0f || got[mid + 60] >= 200.0f || got[mid + 119] <= 149.0f)
            return fail("the ground between the contours and the held river was not solved to them");
        if (got[mid + 200] != 0.0f)
            return fail("the void beyond the held river was not held at zero");
        /* the first pass never saw them */
        for (i = 0; i < (size_t) EW * EW; i++)
            if (memcmp(&got1[i], &none1[i], sizeof *got1))
                return fail("the held cells changed the first pass");
        /* reached ground is the first pass's, held or not */
        if (got[mid + 7] != none[mid + 7])
            return fail("held cells changed ground the contours reach");
        /* outside the mask and in the water win over held, at zero */
        if (isofill_run_held(hc, 0, 0.0, hm2, hw, hv, EW, EW, &p, got, NULL) < 0)
            return fail("isofill_run_held with mask and water returned an error");
        if (got[(size_t) 40 * EW + 120] != 0.0f || got[(size_t) 50 * EW + 120] != 0.0f)
            return fail("a held cell beat the mask or the water");
        if (got[(size_t) 45 * EW + 120] != 150.0f)
            return fail("a held cell beside the mask and the water did not hold");
        /* NaN and NO_ELEV are both not held: an all-NaN held is no held at all */
        if (isofill_run_held(hc, 0, 0.0, hm, NULL, nanv, EW, EW, &p, got, NULL) < 0)
            return fail("isofill_run_held with nothing held returned an error");
        for (i = 0; i < (size_t) EW * EW; i++)
            if (memcmp(&got[i], &none[i], sizeof *got)) return fail("a held raster of NaN changed the surface");
        /* and with the second pass off, held is not used */
        p.pass2 = 0;
        if (isofill_run_held(hc, 0, 0.0, hm, NULL, hv, EW, EW, &p, got, NULL) < 0)
            return fail("isofill_run_held with pass2 off returned an error");
        for (i = 0; i < (size_t) EW * EW; i++)
            if (memcmp(&got[i], &none1[i], sizeof *got))
                return fail("with pass2 off, held cells reached the output");
    }

    /*
     * And a held cell is in reach (0.15.0). The two contours on the left, the
     * edge seeding the void as it does by default, and a river at 150 m down
     * column 120 that stops short of the top and bottom: everything right of
     * the contours' reach floods from the edge and is held at zero, unless it
     * is within the radius of the river. That ground is solved - between the
     * river and the void beyond its reach - and what lies beyond the river's
     * reach is void as it was.
     */
    {
        static float rc[EW * EW], rv[EW * EW], got[EW * EW], none[EW * EW], none1[EW * EW], got1[EW * EW];
        static unsigned char all[EW * EW];
        int yy, xx;
        size_t i, mid = (size_t) (EW / 2) * EW;
        for (yy = 0; yy < EW; yy++)
            for (xx = 0; xx < EW; xx++) {
                size_t k = (size_t) yy * EW + xx;
                rc[k] = xx == 4 ? 100.0f : xx == 10 ? 200.0f : NO_ELEV;
                rv[k] = (xx == 120 && yy > 40 && yy < EW - 40) ? 150.0f : NO_ELEV;
                all[k] = 1;
            }
        isofill_params_default(&p);
        p.threads = 1;
        if (isofill_run_ex(rc, 0, 0.0, all, NULL, EW, EW, &p, none, none1) < 0)
            return fail("the reach fixture would not fill");
        if (isofill_run_held(rc, 0, 0.0, all, NULL, rv, EW, EW, &p, got, got1) < 0)
            return fail("the reach fixture would not fill with the river held");
        if (none[mid + 119] != 0.0f || none[mid + 121] != 0.0f)
            return fail("without the river its ground is not void, so this tests nothing");
        if (got[mid + 120] != 150.0f)
            return fail("the river in the void did not hold");
        if (got[mid + 119] < 100.0f || got[mid + 121] < 100.0f)
            return fail("the ground beside a held river in unreached ground was taken for void");
        if (got[mid + 120 + p.radius / 2] <= 0.0f)
            return fail("the ground within the river's radius was taken for void");
        if (got[mid + 200] != 0.0f || got[(size_t) 5 * EW + 120] != 0.0f)
            return fail("ground beyond the river's reach is no longer void");
        for (i = 0; i < (size_t) EW * EW; i++)
            if (memcmp(&got1[i], &none1[i], sizeof *got1))
                return fail("the river's reach changed the first pass");
        if (got[mid + 7] != none[mid + 7])
            return fail("the river's reach changed ground the contours reach");
        /* and the two passes apart - the first, isofill_hold, isofill_diffuse
         * - are isofill_run_held, cell for cell */
        memcpy(none, none1, sizeof none);
        if (isofill_hold(none, rv, EW, EW, p.radius) != 0)
            return fail("isofill_hold returned an error");
        if (isofill_diffuse(none, all, NULL, EW, EW) != 0)
            return fail("isofill_diffuse after isofill_hold returned an error");
        for (i = 0; i < (size_t) EW * EW; i++)
            if (memcmp(&none[i], &got[i], sizeof *got))
                return fail("isofill_hold then isofill_diffuse is not isofill_run_held");
        if (isofill_hold(NULL, rv, EW, EW, p.radius) != -1)
            return fail("isofill_hold accepted a null surface");
        /* a radius past the raster reaches all of it, and does not overflow */
        memcpy(none, none1, sizeof none);
        if (isofill_hold(none, rv, EW, EW, 2147483647) != 0)
            return fail("isofill_hold refused a radius past the raster");
        for (i = 0; i < (size_t) EW * EW; i++)
            if (none[i] == -32767.0f)
                return fail("a radius past the raster left a cell out of reach");
    }

    /*
     * A wall (0.16.0): a cliff. A 200 m contour down column 60 and a 100 m
     * one down column 140, in sight of each other at radius 60; without a
     * wall the ground between ramps from one to the other. A wall down column
     * 100 and each side sees only its own: the first pass declines both, and
     * the second, not diffusing across the wall, fills each side level from
     * its contour - 200 m to the west of it, 100 m to the east, and the wall
     * itself at the top, 200.
     */
    {
        static float wc[EW * EW], open[EW * EW], walled[EW * EW], first[EW * EW], split[EW * EW];
        static unsigned char all[EW * EW], wl[EW * EW];
        isofill_layers L;
        int yy, xx;
        size_t i, mid = (size_t) (EW / 2) * EW;
        for (yy = 0; yy < EW; yy++)
            for (xx = 0; xx < EW; xx++) {
                size_t k = (size_t) yy * EW + xx;
                wc[k] = xx == 60 ? 200.0f : xx == 140 ? 100.0f : NO_ELEV;
                all[k] = 1;
                wl[k] = xx == 100;
            }
        isofill_params_default(&p);
        p.threads = 1;
        p.radius = 60;
        p.edge_void = 0;
        memset(&L, 0, sizeof L);
        L.mask = all;
        if (isofill_run_layers(wc, 0, 0.0, &L, EW, EW, &p, open, NULL) < 0)
            return fail("the wall fixture would not fill without its wall");
        if (open[mid + 90] < 110.0f || open[mid + 90] > 190.0f)
            return fail("without the wall the ground does not ramp between the contours, so this tests nothing");
        L.wall = wl;
        if (isofill_run_layers(wc, 0, 0.0, &L, EW, EW, &p, walled, first) < 0)
            return fail("the wall fixture would not fill with its wall");
        if (walled[mid + 90] < 199.5f || walled[mid + 90] > 200.5f)
            return fail("the ground west of the wall is not level with its own contour");
        if (walled[mid + 110] < 99.5f || walled[mid + 110] > 100.5f)
            return fail("the ground east of the wall is not level with its own contour");
        if (walled[mid + 100] < 199.5f)
            return fail("the wall is not at the top of its drop");
        if (first[mid + 100] > -32000.0f)
            return fail("the first pass answered a wall");
        /* and the two passes apart - the first, then isofill_diffuse_wall -
         * are isofill_run_layers, cell for cell: with the edge seeding the
         * void and solved at zero beyond it, which is isofill_diffuse's, as a
         * box is solved */
        p.edge_void = 1;
        if (isofill_run_layers(wc, 0, 0.0, &L, EW, EW, &p, walled, first) < 0)
            return fail("the wall fixture would not fill with the edge as the end");
        /* the wall runs from the raster's top edge to its bottom, out of reach
         * itself: the void's flood crosses it but does not take it, or the
         * cliff would be dug into a trench at zero */
        if (walled[mid + 100] < 150.0f)
            return fail("a wall touching the raster's edge was flooded as void");
        /* nor the cells beside it, inside the widening, which see nothing
         * past it or along it: declined, not out of reach, or the flood
         * takes them and digs the trench a cell over (0.16.0) */
        for (xx = 97; xx <= 103; xx++)
            if (walled[mid + xx] < 90.0f)
                return fail("the ground beside a wall touching the raster's edge was flooded as void");
        memcpy(split, first, sizeof split);
        if (isofill_diffuse_wall(split, all, NULL, wl, EW, EW) != 0)
            return fail("isofill_diffuse_wall returned an error");
        for (i = 0; i < (size_t) EW * EW; i++)
            if (memcmp(&split[i], &walled[i], sizeof *split))
                return fail("the first pass then isofill_diffuse_wall is not isofill_run_layers");
    }

    /*
     * What a `threads` of zero means. It used to mean "leave the runtime
     * alone", which is every core - so the binary left two free and every
     * library caller took the lot, on a machine somebody might be drawing on.
     * The header says the defaults are the binary's behaviour; for this one
     * they were not.
     */
    if (isofill_resolve_threads(4) != 4)
        return fail("a named thread count was not taken as given");
    if (isofill_resolve_threads(1) != 1)
        return fail("one thread was not taken as given");
    {
        int all = isofill_resolve_threads(-1), zero = isofill_resolve_threads(0);
        if (all != zero)
            return fail("zero and a negative count disagree");
        if (all < 1)
            return fail("the default resolved to no threads at all");
#ifdef _OPENMP
        if (omp_get_num_procs() > 2 && all != omp_get_num_procs() - 2)
            return fail("the default is not all but two");
        if (omp_get_num_procs() <= 2 && all != 1)
            return fail("a small box did not fall back to one thread");
#else
        if (all != 1)
            return fail("without OpenMP the default is not one thread");
#endif
    }

    printf("libisofill %s: fills between contours, keeps the first pass, "
           "diffuses a box against a written rim, holds cells for the second pass and in reach, keeps either side of a wall, "
           "leaves inputs alone, "
           "defaults to all but two cores, refuses nonsense\n",
           isofill_version());
    return 0;
}
