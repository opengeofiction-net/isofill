/*
 * isofill as a library: the in-core fill, arrays in and an array out.
 *
 * The binary's own in-core path calls isofill_run, so a caller of this header
 * gets the surface the binary writes - the same code, not the same idea of it.
 * The out-of-core banding for rasters above --max-mem is the binary's alone;
 * a caller with a raster that size wants the binary.
 *
 * SPDX-License-Identifier: Artistic-1.0 OR GPL-1.0-or-later
 */
#ifndef ISOFILL_H
#define ISOFILL_H

#define ISOFILL_VERSION "0.17.0"

/* The value a constraints cell holds when it is not a constraint and no
 * nodata value is given; also what --no-pass2 leaves in cells it declined.
 * The implementation's NO_ELEV is this, so the two cannot drift. */
#define ISOFILL_NO_ELEV (-32768)

typedef struct {
    int radius;        /* search radius in cells; --radius */
    int barrier;       /* widen constraints for the sight test; --barrier */
    double grad_min;   /* least gradient worth interpolating across; --grad-min */
    int pass2;         /* 1: diffuse the declined cells; 0: --no-pass2 */
    int threads;       /* OpenMP threads; <= 0 is all but two, as --threads */
                       /* 0 used to mean "leave the runtime's setting alone",
                        * and no longer does: the fill sets the count on every
                        * call. A host that has chosen its own count and wants
                        * it kept should pass that number, not a zero. */
    int edge_void;     /* 1: the raster's edge seeds the void, as ground nobody
                        * drew; 0: --no-edge-void, only outside the mask does.
                        * A raster that is a piece of a larger drawn area - an
                        * editor's working set inside its zone - has ground
                        * beyond its edge, and says where it has none by
                        * leaving those edge cells out of the mask */
    int thin_plate;    /* 1: --thin-plate, after the second pass the surface
                        * that bends least through the constraints and the
                        * held cells, the first pass's answers solved again */
    double tension;    /* its tension: 0 the pure thin plate, larger towards
                        * the second pass's membrane; below 0 taken as 0.
                        * Default 0.1 */
    int plate_band;    /* the plate solves the cells within this many of a
                        * constraint or a held cell; further out the second
                        * pass's answer stands. 0: every cell. Default 8 -
                        * 240 m at 1 arcsecond; a caller at a coarser grid
                        * wants it in proportion */
    double plate_kink; /* metres: a cell where the second pass's surface
                        * kinks by more - |L z| - and the cells beside it,
                        * the plate holds as that left them: a cliff's top,
                        * which it would throw up over the edge. 0: none.
                        * Default 40 */
    int plate_steps;   /* the plate's steps at most. Default 10 */
    double plate_shift;/* metres: the furthest a contour cell is moved from
                        * its level by its line's offset (isofill_lines).
                        * 0: no limit. Default 12.5 */
} isofill_params;

/* A version string, so a caller can refuse a library that is not the one it
 * was built against; there is no stable ABI. */
const char *isofill_version(void);

/* How many threads a given `threads` means: the number itself when positive,
 * and otherwise all but two, which is the command line's default and now the
 * library's. Exposed so a caller can say what it is about to do - the binary
 * prints it - without a second copy of the arithmetic. */
int isofill_resolve_threads(int threads);

/* The defaults the command line uses when a flag is not given - radius 20,
 * barrier 1, grad_min 0.02, pass 2 on, threads all but two. A caller
 * that sets only what it means to set gets the binary's behaviour for the
 * rest, by construction rather than by copying numbers. The binary's own
 * main() starts from this. */
void isofill_params_default(isofill_params *p);

/*
 * What the in-core fill holds at its peak, in megabytes, for a raster of this
 * size with the layers given (ISOFILL_MB_*): the caller's arrays - the
 * constraints and the surface, a float a cell each, the mask, water and wall
 * a byte, the held values a float - and on top of them the larger of the
 * first pass's own (a working copy, the summed area table, three bytes a
 * cell, two more beside a wall) and the plate's, plate_mb (isofill_plate_mb,
 * 0 without it) with its fixed flags and the lines' table, a byte a cell
 * each. Against peaks measured on util at 1", less GDAL's block cache, which
 * is the caller's to add, it was 8% under (roantra with the plate - the lines'
 * table and the pages are reckoned short) to 22% over (ellarca).
 *
 * Not the whole of what a process takes, so a caller compares it, its cache
 * added, times ISOFILL_MB_MARGIN against what it can spare: the binary does,
 * with --max-mem, when deciding whether to band. The library does not band;
 * a caller with less to spare wants the binary.
 */
#define ISOFILL_MB_MASK   1u
#define ISOFILL_MB_WATER  2u
#define ISOFILL_MB_HELD   4u
#define ISOFILL_MB_WALL   8u
#define ISOFILL_MB_MARGIN 1.2
double isofill_core_mb(int cols, int rows, unsigned layers, double plate_mb);

/* isofill_core_mb with a mask and water and no plate: what this returned
 * before 0.17.0 was the first pass's arrays alone, about half the peak */
double isofill_whole_mb(int cols, int rows);

/*
 * What the thin plate adds to that, in megabytes. A pin byte a cell and its
 * pyramid's third of two floats, everywhere; and six floats a cell, but only
 * over the tiles of ISOFILL_PLATE_TILE cells it can write - those within two
 * tiles of a tile holding a constraint or a held cell, the only ones the
 * plate frees and reads beside. tiles is a byte a tile, ceil(rows / T) by
 * ceil(cols / T), cleared and then marked by isofill_plate_tiles a block of
 * rows at a time; NULL reckons every tile written, as the plate did before
 * its vectors were committed only where written (0.17.0).
 */
#define ISOFILL_PLATE_TILE 64
double isofill_plate_mb(int cols, int rows, const unsigned char *tiles);

/* Mark in tiles those holding a value in block, rows y0 to y0 + h - 1 of a
 * raster cols wide: a value being anything but nodata (has_nodata) or
 * ISOFILL_NO_ELEV, and not NaN. For the constraints, and the held values. */
void isofill_plate_tiles(const float *block, int has_nodata, double nodata,
                         int cols, int y0, int h, unsigned char *tiles);

/*
 * Fill. constraints is cols*rows floats; a cell is a constraint unless it
 * equals nodata (when has_nodata) or ISOFILL_NO_ELEV (otherwise). mask and water are
 * cols*rows bytes or NULL, with the meaning of --mask and --water. out is
 * cols*rows floats and receives the surface; with pass2 set, cells outside the
 * mask come back as 0, as the binary writes them. Returns the number of cells
 * the first pass set, or a negative value: -1 for bad arguments, -2 for memory.
 *
 * -2 is not the whole of what running out of memory does here. The second pass
 * reports it; the first prints and calls exit, which a library has no business
 * doing to the program that loaded it, and converting it is the next thing to
 * do. Until then a caller of this cannot treat a return as the only way out.
 * isofill_diffuse, which is the second pass alone, has no such hole.
 */
long long isofill_run(const float *constraints, int has_nodata, double nodata,
                      const unsigned char *mask, const unsigned char *water,
                      int cols, int rows, const isofill_params *params,
                      float *out);

/*
 * The same fill, with the first pass kept.
 *
 * pass1_out is cols*rows floats or NULL. When it is given it receives the
 * surface as the first pass left it - which is what --no-pass2 writes, sentinels
 * and all - before the second pass overwrites the cells the first declined.
 * isofill_run is this with NULL.
 *
 * It exists because the first pass is nearly all of the work: on a 3601x2401
 * raster it is 0.56 s of a 0.67 s run. A caller that wants both the finished
 * surface and a reading of what the first pass could not answer - which is how
 * the editor draws the ground its contours do not describe - would otherwise
 * run the whole thing twice and throw one surface away.
 */
long long isofill_run_ex(const float *constraints, int has_nodata, double nodata,
                         const unsigned char *mask, const unsigned char *water,
                         int cols, int rows, const isofill_params *params,
                         float *out, float *pass1_out);

/*
 * The same fill, with cells held at the caller's values by the second pass.
 *
 * held is cols*rows floats or NULL. A cell is held unless it is
 * ISOFILL_NO_ELEV or NaN; a held cell is written over whatever the first pass
 * left there and the second pass keeps it, and the ground round it settles to
 * it. It counts as ground the first pass answered, so the void flood neither
 * takes it nor crosses it - and so does the ground within the radius of it
 * (the square of side 2 radius + 1) that no constraint reaches: that is
 * declined, and solved, rather than void. Outside the mask and in the water
 * are still held at zero: those win. With pass2 off, held is not used.
 *
 * The first pass does not see held cells - not as constraints, not as
 * barriers - which is what they are for: a graded river's heights, a whisker
 * below the contour beside them, make the steepest pair in reach a nearly flat
 * one, and the ground beside the river fills flat to the edge of the reach.
 * Held instead, the river is a boundary the solve runs down to. It is the
 * caller's to leave those cells out of the constraints; this does not touch
 * them. pass1_out is the first pass as it was, without the held values.
 *
 * There is no nodata argument for held: a caller whose held raster has its
 * own nodata value writes ISOFILL_NO_ELEV or NaN in those cells first, as the
 * binary does for --held.
 *
 * isofill_run_ex is this with NULL. The binary's --held is this.
 */
long long isofill_run_held(const float *constraints, int has_nodata, double nodata,
                           const unsigned char *mask, const unsigned char *water,
                           const float *held, int cols, int rows,
                           const isofill_params *params, float *out, float *pass1_out);

/*
 * The fill's inputs beside the constraints, any of them NULL: what
 * isofill_run_layers takes, so that the next input is a field here rather
 * than another function.
 *
 *   mask, water   cols*rows bytes, as for isofill_run
 *   held          cols*rows floats, as for isofill_run_held
 *   wall          cols*rows bytes: where non-zero, a wall (--wall, 0.16.0) -
 *                 a cliff. The first pass does not see past it, as it does
 *                 not see past a constraint, and never answers it; the second
 *                 does not diffuse across it, a wall's neighbours leaving it
 *                 out of their mean. So the ground either side of a cliff is
 *                 filled from its own side. A wall cell takes the highest of
 *                 its neighbours once they are solved - the cliff's top, where
 *                 OSM draws one. A wall stops the void's flood, which goes
 *                 round a cliff in ground nobody described rather than along
 *                 it; a cell beside a wall that sees nothing past it, with
 *                 constraints in its radius, is declined rather than out of
 *                 reach (0.16.1). A wall cell that is a constraint is a
 *                 constraint.
 */
/*
 * The contour lines the constraints were burned from, for the thin plate.
 * A contour cell is held at its level at the cell's centre, and the line runs
 * anywhere in the cell; with its line, the plate holds it instead at its
 * level carried to the centre along the slope of the second pass's surface -
 * which is what takes the staircase out of a burned contour (danu #408).
 * Each cell is matched to the segments of its own level that cross it; a
 * cell none crosses, and every cell of level 0, keeps its level.
 *   count   lines
 *   points  count ints: each line's number of points
 *   xy      x, y pairs, every line's points one after another, in cells:
 *           x the column and y the row, the raster's top left corner 0, 0
 *           and cell (c, r) the square from c, r to c + 1, r + 1
 *   level   count floats: each line's level, as the constraints hold it -
 *           a level burned into whole metres is passed in whole metres
 * Used only with thin_plate set.
 */
typedef struct {
    int count;
    const int *points;
    const double *xy;
    const float *level;
} isofill_lines;

typedef struct {
    const unsigned char *mask;
    const unsigned char *water;
    const float *held;
    const unsigned char *wall;
    const isofill_lines *lines;   /* 0.17.0 */
} isofill_layers;

/*
 * The fill with all of its inputs. isofill_run_held is this with no wall.
 */
long long isofill_run_layers(const float *constraints, int has_nodata, double nodata,
                             const isofill_layers *layers, int cols, int rows,
                             const isofill_params *params, float *out, float *pass1_out);

/*
 * The held cells written into a surface the first pass left, as
 * isofill_run_held does between its passes: each cell within radius of a held
 * cell (the square of side 2 radius + 1) that the first pass called out of
 * reach becomes declined, and each held cell takes its value. held is
 * cols*rows floats, a cell held unless it is ISOFILL_NO_ELEV or NaN; surface
 * is written in place. isofill_diffuse after it is the rest of
 * isofill_run_held, cell for cell - for a caller that runs the two passes
 * apart, as an editor solving a box does.
 *
 * Returns 0, or -1 for bad arguments and -2 for out of memory.
 */
int isofill_hold(float *surface, const float *held, int cols, int rows, int radius);

/*
 * The second pass on its own, over a surface the first pass has already
 * written. surface is cols*rows floats holding what pass 1 left - sentinels
 * for the cells it declined - and is solved in place. mask and water are
 * cols*rows bytes or NULL and mean what they mean to isofill_run.
 *
 * There is no separate way to say "hold this cell": a cell carrying anything
 * that is not a sentinel is already fixed, and the solve never moves a fixed
 * cell. So a caller that cuts a box out of a larger surface writes the last
 * whole-raster answer into the box's rim, and the second pass runs up to it
 * instead of to the raster's edge.
 *
 * That is an approximation - diffusion is global, and a rim held at yesterday's
 * answer is a boundary the whole-raster solve does not have. How good one is
 * depends on how far a change travels, which is the caller's to measure.
 *
 * isofill_run's own pass 2 is this function's behaviour with the surface it
 * had just filled, which the library test pins.
 *
 * Returns 0, or -1 for bad arguments and -2 for out of memory - and means it:
 * the whole of the second pass reports a failed allocation rather than
 * printing and calling exit. The first pass is not converted yet, which is
 * said on isofill_run where a caller of that will see it; nothing here goes
 * near the first pass.
 */
int isofill_diffuse(float *surface, const unsigned char *mask,
                    const unsigned char *water, int cols, int rows);

/*
 * isofill_diffuse with walls (0.16.0): the second pass not diffusing across
 * them, as isofill_run_layers's does. isofill_diffuse is this with NULL.
 */
int isofill_diffuse_wall(float *surface, const unsigned char *mask,
                         const unsigned char *water, const unsigned char *wall,
                         int cols, int rows);

/*
 * The second pass and then the thin plate over a box (0.17.0), as
 * isofill_run_layers runs them after its first pass: for a caller that runs
 * the passes apart, solving a box cut out of a larger surface.
 *   surface      what the first pass left, the held cells written in
 *                (isofill_hold) and the rim from the last whole answer, as
 *                for isofill_diffuse; solved in place
 *   constraints  the box's constraints, has_nodata and nodata as for
 *                isofill_run: what the plate holds, and what the lines are
 *                matched to
 *   layers       mask, water, wall, held and lines, any NULL, as for
 *                isofill_run_layers
 *   keep         cols*rows bytes or NULL: where not zero the plate holds the
 *                cell at the value surface carries - the caller's rim. The
 *                plate is fourth order: hold two cells deep, or the first
 *                ring free bends to whatever is beyond the box
 *   params       thin_plate and its settings, and edge_void for both passes
 *                (1 is isofill_diffuse_wall's); radius and the rest unused
 * Without thin_plate it is isofill_diffuse_wall with edge_void as given.
 * Returns 0, -1 for bad arguments, -2 for out of memory.
 */
int isofill_diffuse_plate(float *surface, const float *constraints, int has_nodata, double nodata,
                          const isofill_layers *layers, const unsigned char *keep,
                          int cols, int rows, const isofill_params *params);

#endif
