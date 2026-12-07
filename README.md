# isofill

Fill a raster from rasterised contour lines: a continuous surface from lines that
only say what the elevation is where they are drawn.

For each unset cell isofill gathers the contours within a search radius which are
in **line of sight** - the straight line to them crossing no other contour - takes
the pair with the steepest gradient across the cell, and interpolates between them.
Where no two differing elevations are in sight it declines to fill the cell at all
rather than extrapolating from one. A second pass then interpolates every row and
column between its known values, anchored at zero beyond both ends, so the cells
the first pass declined settle at the level of whatever surrounds them.

    isofill contours.tif dem.tif
    isofill --radius 60 --barrier 2 contours.tif dem.tif

The input is a raster of burned contour lines - each cell either carries an
elevation or is nodata. `gdal_rasterize -a ele -at` from a vector layer produces
one. The output is `Int16`, on the same grid.

## Why not gdal_fillnodata

`gdal_fillnodata` takes the nearest valid cell in each of eight fixed compass
directions and weights by distance, and it will interpolate from a **single**
sample. That has two consequences on contour data.

It invents ground where there is no evidence for any. A headland casts a plume of
elevation downwind of itself, out into open water, because one coastline cell is
all the fill needs. Bounding it by distance limits how far the plume reaches
without stopping it being drawn.

And it terraces. Whole regions take their value from one nearest sample, so the
surface comes out as plateaus with straight boundaries where the chosen sample
switches from one contour to another. Compared against the process isofill
reimplements, on a common grid, the two agree on the terrain - median slope 1.08%
either way, p90 5.40%, p99 14.04% - and differ on its texture: 42.1% of
neighbouring cells share a value against 33.4%.

That difference barely moves a slope histogram and dominates a hillshade, which is
a derivative and renders every plateau edge as a line. Judge an interpolator for
this job by shading its output, not by its error statistics.

`gdal_grid` is the other obvious tool. It triangulates, taking no account of
contours as barriers, and on the smallest zone tested it took eight hours where
`gdal_fillnodata` took seconds.

## Building

Needs GDAL and a C compiler. OpenMP is used if available.

    make
    sudo make install          # PREFIX=/usr/local

Or build a Debian package:

    dpkg-buildpackage -us -uc -b
    sudo dpkg -i ../isofill_*.deb

Check the built package depends on `libgomp1`. If it does not, `-fopenmp` was
dropped somewhere and the binary is quietly single threaded.

`make` also builds `libisofill.so` (`.dll` under MSYS2) from the same source,
compiled without `main`, and `make install` puts it and `src/isofill.h` beside
the binary. `isofill_run()` is the in-core fill - arrays in, an array out - and
the binary's own in-core path is a call to it, so a program linking the library
gets exactly the surface the binary writes. `isofill_run_ex()` is the same fill
with the first pass kept: it takes a second output array and writes what
`--no-pass2` would write into it, before the second pass overwrites the cells
the first declined. The first pass is nearly all of the work - 0.56 s of a
0.67 s run on a 3601x2401 raster - so a caller that wants both the surface and
a reading of what the first pass could not answer gets both for one run instead
of two. `isofill_diffuse()` is the second pass on its own, over a surface the
first pass has already written: with no way to say "hold this cell" beyond
writing a value into it, since the solve never moves a cell that is not a
sentinel, a caller can cut a box out of a larger surface, write the rim from the
last whole-raster answer, and get the second pass for the box alone. That is an
approximation - diffusion is global - and how good one is depends on how far a
change travels in the data at hand. `isofill_run_held()` is `isofill_run_ex()`
with cells held at the caller's values by the second pass, which is `--held`;
see *Held cells* below. `isofill_hold()` is what it does between its passes,
for a caller that runs them apart: `isofill_run_ex()` with pass 2 off, then
`isofill_hold()`, then `isofill_diffuse()` is `isofill_run_held()` to the bit. `isofill_run_layers()`
takes every input beside the constraints in one struct, the wall among them,
and `isofill_diffuse_wall()` is the second pass with walls. `isofill_diffuse_plate()`
(0.17.0) is the second pass and then the thin plate, for a box cut out of a
larger surface: the caller's rim held by a `keep` mask, two cells deep.

`isofill_params_default()` hands out the command line's defaults, and that
includes the threads: a `threads` of zero or less means all but two, the same
as `--threads`, rather than whatever OpenMP would choose. It did not until
0.10.0 - the binary left two cores free and every library caller quietly took
the lot, which on a desktop is the machine the user is working on. On a
sixteen core laptop, a 77.8 M cell fill: all cores 92.9 s, all but two 98.9,
half 120.3, four 158.9. Two cores of headroom cost six and a half per cent.

There is no stable ABI:
`isofill_version()` is there so a caller can refuse a library that is not the
one it was built against, and `isofill --version` prints the same string.
`make check` runs the binary and a small program against the library.

## Options

| | |
| --- | --- |
| `--radius N` | how far a cell may look, in cells. Default 20 |
| `--barrier N` | widen contours for the sight test only, not for their values. Default 1 |
| `--grad-min F` | the least gradient, in metres per cell, worth interpolating across. Default 0.02 |
| `--mask FILE` | fill only where this raster is non-zero |
| `--no-reach` | let the second pass carry values past the radius |
| `--no-pass2` | leave the cells the first pass declined unset |
| `--pass2-margin N` | accepted and ignored: the overlap of the bands the second pass used to be solved in out of core |
| `--water FILE` | a raster the size of the constraints: where it is not zero the cell is water, held at zero by `--pass2 diffuse` |
| `--wall FILE` | a raster the size of the constraints: where it is not zero the cell is a wall - a cliff. The first pass does not see past it and the second does not diffuse across it; see *Walls* below |
| `--held FILE` | a Float32 raster the size of the constraints: where it has a value - not its nodata, not NaN - the cell is held at that value by the second pass. The first pass does not see it; see *Held cells* below |
| `--thin-plate T` | after the second pass, the surface that bends least through the constraints and held cells, with tension `T`: the first pass's answers solved again. Above `--max-mem` too; see *The thin plate* below |
| `--lines FILE` | with `--thin-plate`: the contour lines the constraints were burned from (layer `contour`, field `ele`), so each contour cell is held at its line's level carried to the cell's centre. See *The thin plate* |
| `--plate-band N` | the plate solves the cells within `N` of a constraint; beyond, the second pass's answer stands. 0 every cell. Default 8 |
| `--plate-kink M` | hold the second pass's answer within a cell of where it kinks by more than `M` metres - a cliff's top. 0 none. Default 40 |
| `--plate-steps N` | the plate's steps at most. Default 10 |
| `--no-edge-void` | the raster's edge is not the end of the drawn ground: unreached ground there is solved, the edge mirrored, not held at zero. For a raster that is a piece of a larger area; see *The edge* below |
| `--max-mem MB` | above this, the first pass works band by band and the second keeps what will not fit in files beside the output - the same answer either way. Default 4096; see below |
| `--threads N` | default: all but two |
| `--explain X Y` | say what one cell could see and what it did with it |

`--radius` and `--grad-min` carry more weight than their size suggests, and both
are about a **distance** rather than a cell count. The original's were set on a 3
arcsecond grid: radius 20 reaches 1,852 m, and 0.1 m per cell is 1.1 m per km. On
a finer grid they have to be scaled, or the fill silently searches a shorter
distance and refuses gentler slopes than it was tuned to.

`--radius` was scaled when this was written and `--grad-min` was not, which went
unnoticed until September 2026 because it costs coverage rather than correctness.
At 1 arcsecond a cell is 31 m, so 1.1 m per km is 0.034 m per cell, and the 0.1 it
kept was asking three times the slope the original did. Measured on a box inside
N32E067_Ellarca, dropping it to **0.02** takes the first pass from 32.71% of the
described area to 36.42% at radius 60, and from 55.86% to 74.82% at radius 120 -
where the floor alone was declining 18.95% of the ground. Below 0.02 nothing
changes at either radius, so that is the default rather than the 0.034 the
arithmetic gives.

The floor would be better expressed as a total drop, or scaled by the separation
of the pair it judges: as a rate it asks more of a distant pair than a near one,
which is backwards, since the distant pair is the one that had to survive more
ground to be seen at all.

## Elevations are floats

Both passes work in `float` and write `Float32`, since September 2026. They were
`short` and whole metres, and both rounded: the first pass rounded every value it
interpolated between two contours, the second rounded everything it filled. A
hillshade is a derivative, so that quantisation drew a faint ring around every
contour - terracing - and nothing downstream could put back what had already been
discarded. Smoothing the copy the hillshade is built from removes most of it and
not all: the arcs are low in amplitude and follow the contours, so a per-cell step
statistic barely moves (2.98% of neighbours differing by 3 grey levels against
2.93%) while the map plainly changes.

The sentinels keep their values rather than becoming NaN. `NO_ELEV`,
`OUT_OF_REACH` and `ONE_LEVEL` are exactly representable in float and compare
exactly, so every test that read them still reads them.

It costs disk, more than the extra two bytes suggest, because DEFLATE compresses
interleaved float exponents and mantissas badly - zone-ellarca's DEM is 102 MB
that way against 11 as Int16. This writes `ZSTD`, the same size to within a fifth
of a percent and faster both ways, and stays **lossless**: this output is the
input to `demLandClamp.py`, and a lossy intermediate would round twice before
anything is published. `LERC_ZSTD` belongs on the published DEM, once, where it
takes the same zone to 42.7 MB at a stated 0.05 m bound. It costs nothing in memory - the
second pass holds one float array where it used to hold an Int16 buffer *and* a
float copy of it, so the solve is smaller than before.

## The second pass

The original's second pass interpolated along every row, along every column, and
blended the two by gradient. It was continuous in height and **not in slope** -
the surface is piecewise linear, so its derivative jumps at every anchor. A
hillshade is a derivative, so each joint drew an edge, and the edges ran along
rows and columns because the segments did. On ground the first pass cannot
answer that read as rectangular blocks rather than as landform, and no amount of
the low-pass the pipeline applies to the hillshade removed it: the structures are
hundreds of cells across and the kernel is five. It was removed in September
2026, along with `--pass2` and `--pass2-tile`, once the replacement had been
built on five zones and looked at.

The second pass solves Laplace's equation. Every cell the first pass
answered is held fixed and the rest relax to the mean of their four neighbours,
which is smooth in the derivative and has no preferred direction. A cell beyond
the edge of the raster counts as zero, reproducing the way the linear pass
anchors each row and column one step past its ends - that is what lets open
water come out at zero where the sea runs off the side of a zone. Water enclosed
by its own coastline needs no such help: bounded by cells at zero, Laplace gives
zero throughout.

It is solved coarse to fine, because relaxation moves information one cell per
sweep and the gaps are hundreds of cells wide - and then solved properly, since
0.11.0. One pass down the pyramid is a start, not a solve: a coarse cell is fixed
at the mean of the fixed cells under it, so a coast drawn as a 0 contour beside
high ground is a coarse coast at half the land's height, and on zone-ellarca the
ground beyond such a coast stood up to 329 m in the sea. Multigrid cycles finish
it, until a cycle moves no cell by 3 mm or the cycles stall - within 4 mm of an
exact solve at 3 arcseconds, and a few centimetres at 1 in wide flat basins. The
cost is on whole rasters: against 0.10.1, 1.5 times at 3" and 4 at 1" on gobras,
and about 17 on ellarca's 2x2 at 1". On a small box, the editor's preview, it is
quicker than it was.

Three sets of cells are held at zero rather than solved for, and each was needed:

* **Outside `--mask`.** The linear pass applies the mask afterwards, by zeroing
  what falls outside it. Doing the same here lets the solve run on past the edge
  of the drawn area and then chops the result off at it - on zone-ellarca, a
  1255 m cliff along the envelope.
* **`--water`.** The sea is a boundary, not something to solve for.
* **Out of reach, and connected to ground the contours never described.**
  Laplace has no notion of running out of information: its interior is a
  weighted average of its whole boundary, so a large region with no constraints
  in it takes the mean of everything around. On zone-ellarca that filled 56 km
  of undescribed ground with a 300 m dome, climbing away from the low contour
  edge towards the mountains on the far side.

That last one is why it is a flood rather than a rule about the verdict.
Zeroing *every* `OUT_OF_REACH` cell also punches a pit into each gap between
contours wider than the radius, and the fill then ramps from the surrounding
contour to zero across sixty cells - a gradient of a fifth, which hillshades as
a dark blob unrelated to the terrain, and is worse than the artefact it fixes.
What separates the two is where the region reaches, not what the first pass
said about it. See `mark_void`.

### Held cells

`--held`, and `isofill_run_held()` in the library, give cells a value the second
pass keeps and the first never sees. Written over the first pass's answer before
the second classifies anything, a held cell is ground the first pass answered:
the void flood neither takes it nor crosses it. Outside `--mask` and `--water`
still win, at zero. With `--no-pass2` it is not used, and the kept first pass
does not have it.

It is for a line whose heights are known but would mislead the first pass - a
river graded down its valley (danu #372). As spot heights, a river a few metres
below the contour beside it is the steepest pair in reach: the ground between
fills nearly flat to the edge of the reach, and steps up there to meet the
contour beyond it. Held instead, the river is a boundary the solve runs down to,
and the valley comes out as a valley. Leaving those cells out of the constraints
is the caller's job; isofill does not touch the constraints.

**A held cell is in reach**, since 0.15.0. Ground no constraint reaches floods
as void from the edge of the drawn area and is held at zero; a river held where
it is all that says how low the ground goes left that ground at sea level with
the river standing in it - 31,727 cells of castellan's land, in a valley at
290 m, on 0.14.0. So a cell out of reach of every constraint but within the
radius of a held cell is declined instead, and solved. Within the square of
side 2 radius + 1 rather than the circle the first pass judges reach by: two
sliding counts, along the rows and down the columns. So a held cell reaches a
little further, at the corners, than a constraint does. The first pass is as
it was.

In core the held raster is read whole, four bytes a cell, and its reach marked,
one more, and both are counted towards `--max-mem`; out of core it goes into the second pass's surface a block of rows
at a time, and the reach marks, a byte a cell, are kept where the second pass
keeps its arrays. `tests/pass2_ooc` holds a river in its fixture, so the two agree to
the bit with it too.

### The thin plate

`--thin-plate T`, `thin_plate` and `tension` in `isofill_params`, is a third
pass. It runs after the second pass and keeps the constraints and the held
cells, with outside `--mask`, `--water` and the void still held at zero.
Every other cell near them is solved again, including the ones the first pass
answered. The surface it solves for is the one that bends least: it minimises
the squared Laplacian (the curvature) plus `T` times the squared gradient,
summed over the ground.

The first two passes hold each answered cell at its own steepest pair, and
Laplace creases at every cell it holds. A contour cell is also held at its
level at the cell's centre, where the line can run half a cell off it. On 25 m
contours a cell or two apart, that is metres of error at every cell of the
line, in the pattern of its raster steps. The slope map shows it as a
staircase down every steep face, and the hillshade as streaks (danu #408). The
thin plate counts curvature at the held cells too, which takes the crease out
of them.

**The lines** (0.17.0). `--lines`, or `lines` in `isofill_layers`, are the
contours the constraints were burned from, in cells. Each contour cell is then
held at its line's level carried to the cell's centre along the slope - the
second pass's gradient there, smoothed over 5x5 cells, times the offset from
the nearest point of its line - and no more than 12.5 m (`plate_shift`) from
its level. A burned cell is matched to the segments of its own level that
cross it, or, where the burn took a cell its line only clips, to a matched
neighbour's point on the line. Cells no line of their level reaches keep the
level: a spot height, a lake's shore. So do 0 m lines: a shore is where it is
drawn. On an oblique plane burned as 20 m contours (`tests/thin_plate`) the
plate alone is 1.2 m rms from the plane and with its lines 0.07 m. Measured on a
box of gobras at 1": the published surface was off the drawn lines by a median
of 1.83 m and 6.29 m at the 95th percentile, and 0.40 m and 3.16 m with the
lines.

**What it leaves alone.** Before it starts the plate also holds:

- cells the second pass solved that join the zero - the sea, outside the mask,
  the void - at the second pass's answer. Past a drawn 0 m line with ground
  nobody described beyond it, the plate ran the cliff above on down, 479 m
  below the sea on ellarca's edge;
- cells within one of a kink of more than `--plate-kink` metres in the second
  pass's surface, `|L z|`: a cliff's top, which the plate, asked to bend least,
  threw up over the edge - 680 m on ellarca. At 40 m a lip of up to 30 m or so
  is left above some coastal cliffs;
- cells further than `--plate-band` from a constraint or a held cell. The
  crease is within a few cells of the contours; far ground the second pass has
  smooth already, and it is where nearly all the steps went - a free region a
  kilometre across takes hundreds. 8 is 240 m at 1"; a caller at 3" wants 3 or 4.

The tension keeps the plate from overshooting. With none, a plate swings past
its supports: a summit rises above its last contour and a basin dips below it.
The gradient term pulls it back towards the second pass's membrane. 0.1 is
where the spike started; `T` is in the units of the grid, per cell squared.

It is a fourth-order problem, and relaxation is hopeless on one. It is solved
by conjugate gradients, preconditioned by a light multigrid cycle run twice,
because the plate's operator is nearly the Laplacian squared. The cycles'
line search makes the preconditioner vary from step to step, so the conjugate
gradients are the flexible kind. It starts from the second pass's surface and
stops after `--plate-steps` steps or when a step moves no cell by 3 mm. Walls,
the mirrored edge and the zero beyond the raster's edge are the second pass's.
With the band, ten steps on ellarca at 1" is within 0.13 m of the settled
plate at the 99th percentile; without it, early steps are worse than no plate.

What it costs, on util (24 cores): ellarca at 3", 6001x3601, radius 20, band 4,
six steps - the fill 2.0 s, with the plate and lines 2.5 s. At 1",
18001x10801, radius 60, band 8, ten steps - 69.4 s and 77.6 s, and 5.4 GB to
7.5 GB. `tests/thin_plate` holds a plane, random ground against conjugate
gradients in double precision (band, kink and step limit off), the band, the
lines, and the same answer on one thread as on all.

Its memory is six floats a cell, but only where it writes: the tiles beside
a free cell, a third of ellarca at 1", half of roantra, 305 tiles of
yuethon's 114,244. The vectors are zero pages until written and are kept off
huge pages, so the rest is never committed. On util at 1" the peak with the
plate against without it: ellarca 5.5 GB against 5.4, roantra 13.4 against
11.0, yuethon 12.8 against 12.8, where the first pass is the peak (it was
7.3, 15.6 and 12.8 with every cell's vectors committed). `isofill_plate_mb`
is what the binary reckons for it, scanning the constraints and the held
values first for the tiles within two of one holding a value.

Above `--max-mem` it runs on the second pass's out-of-core surface, its
vectors and pyramid in files beside the output where they will not fit,
charged against the budget for the pages they write; the same answer to the
bit (`tests/pass2_ooc`).

### The edge

The flood starts from two places: outside `--mask`, and the raster's edge. And
the solve counts a cell beyond the edge as zero. Both are right for a whole
zone, whose edge is the end of what anyone drew, and both are wrong for a piece
of one. Danu builds an editor's working set - three degree squares by three,
inside a zone that goes on past it - and a valley floor the contours do not
reach, running to the set's edge, was held at zero and turned to sea there,
though the square beyond it describes the ground (roantra's N45E027 from
N45E028's set, 2026-11-11).

`--no-edge-void`, `edge_void = 0` in the library, says the edge is not the end.
The edge seeds no void, and the solve mirrors it: a cell on the edge relaxes to
the mean of the neighbours it has, so ground runs on past the edge level rather
than down to zero. Where nothing is drawn beyond a stretch of the edge, the
caller leaves those edge cells out of `--mask`, and the flood starts there as
it would have. The default, and everything a whole zone does, is unchanged to
the bit.

A mirrored solve needs the cycles to carry it across the raster: on a strip a
few dozen cells high the coarsest level is too thin to, and the far end comes
out low. A working set is square, and thousands of cells across.

Decaying everything towards zero instead - solving (laplacian - lambda) z - was
tried and abandoned. It cannot tell no data from gentle ground between two
contours, and at any decay length short enough to suppress the first it flattens
the second. Measured on a box inside
N32E067_Ellarca, where the first pass answers a third of the ground: the same
13.5 s as the linear pass, the same surface to within a metre - median
difference 0 m, 95th percentile 3 m - and the longest run of axis-aligned steps
falls from 487 cells to 76.

**Whether a raster is held in core** is `isofill_core_mb`: the caller's
arrays, and the larger of the first pass's own and the plate's, with GDAL's
block cache added and a fifth more, against `--max-mem`. It was the first
pass's arrays alone, 13 bytes a cell, about half the peak, so a raster the
binary held in core under 18,500 could take 28 GB. Against peaks measured on
util at 1" it is now 8% under to 22% over before the fifth, and 10% to 46%
over with it.

**Above `--max-mem`, both passes give the answer they give in memory.** The
first pass reads each band with a `--radius` margin, so every interior cell still
sees its whole search circle and a banded run is exact - forcing it to band on
zone-ellarca gives output identical to the last bit.

The second pass is the same solve over the same arrays: those that will not fit
in what is left of `--max-mem` are kept in files beside the output, mapped into
memory, and the kernel pages them in and out as the solve goes past. Every step
of the solve reads rows in order, or tiles of them, so what it pages is a pass
over each file rather than a scatter across it. The files are unlinked as soon as
they are made, so nothing is left behind however the run ends; they want the
disk the solve would have wanted in memory, about nine bytes a cell.

It replaced a banded approximation (to 0.11.0), which solved a coarse grid
whole and then each band of rows against it, the band's margin rows pinned to
the coarse answer and its void decided on the coarse grid. Both were measured
wrong by hundreds of metres: every cell off by more than 100 m on the gobras
3x3 at 1 arcsecond sat within 30 rows of a band join, and on zone-ellarca 28% of
them were enclosed ground the coarse grid took for void. Against the same
raster solved whole, at the same `--max-mem`:

| raster | cells | banded (0.11.0): off by > 1 m | > 100 m | worst | files (0.12.0) | time, whole / banded / files |
|---|---|---|---|---|---|---|
| zone-ellarca, 3", `--max-mem 150` | 21.6 M | 888,964 | 310,572 | 1,933 m | identical | 3.1 / 3.9 / 3.7 s |
| gobras, 1", `--max-mem 500` | 259 M | 180,803 | 294 | 218 m | identical | 45 / 56 / 74 s |
| zone-yuethon, 3", `--max-mem 512` | 243 M | 18,402 | 1 | 145 m | identical | 9.9 / 13.4 / 13.8 s |

Gobras at 1 arcsecond was run in a cgroup capped at 1.2 GB with no swap,
against 2.1 GB of arrays, so the kernel paged them; the others had the memory
to keep the files in its cache, and measure the answer rather than the disk.
`tests/pass2_ooc` holds it: the binary run whole and with `--max-mem 1` on a
raster with void, sea and enclosed unreached ground, every cell compared.

`--barrier` exists for the same reason from the other direction. A one cell contour
is a 93 m wall at 3 arcseconds and a 31 m wall at 1, so holding the search distance
while the grid gets finer leaves rays threading gaps that could not exist on the
coarser grid. Widening the rasterised line instead would write its elevation into
every cell it gained and drag the surface towards each line: what a cell is worth
and what it hides are separate questions.

## Memory, and large rasters

Above `--max-mem` the first pass runs a band of rows at a time, each read with a
margin of `radius`, and the second pass keeps what will not fit in files (see
above). A cell only ever looks `radius` away, so a banded first pass is identical
to a whole-raster one rather than an approximation of it - checked at 0 differing
cells of 51,854,401 - and the second pass is the same solve either way.

The bound matters more than it sounds. A summed area table over the constraint
mask, which is what lets a cell with nothing within reach be skipped in constant
time, costs eight bytes a cell: 42 GB on a 86401 x 39601 raster. That same table
is why a sparse raster costs little - a zone 92% of which nobody has drawn fills in
much the time a small dense crop does.

Threading is close to linear: on a 7201 x 7201 raster, 24m37 on one core, 12m20 on
two, 6m08 on four, 4m09 on six.

## Provenance

isofill reimplements the interpolation in the terrain code which used to live in
[ogf-server-scripts](https://github.com/opengeofiction-net/ogf-server-scripts)
and is now in [danu](https://github.com/opengeofiction-net/danu), written by
Thilo Stapff. The first commit on this repository is that C, imported
unchanged, so what was inherited and what was written here can be told apart from
the history alone. It is kept in `original/` for reference and is not built.

What is ours rather than the original's is in the header of `src/isofill.c`: only
the nearest constraint at each distinct elevation is kept, which is exact and turns
an O(k²) search into one over the handful of levels in view - and so no line of
sight is walked to a constraint at a level already seen nearer, and only the cells
which carry a value are visited, which since 0.10.1 makes the first pass two to
three times faster with the same answer to the bit; the summed area table;
banding; threading; and the reach and barrier rules above.

Licensed Artistic 1.0 or GPL 1 or later, inherited from the code it derives from.
See [LICENSE](LICENSE).

## Known

Near a shore, isofill leaves more stray elevation in open water than the process it
reimplements, in streaks a few metres high. Some of it, at least, was the second
pass left unconverged - 0.11.0 solves it, and ground whose whole boundary is zero
now comes out at zero - and what remains of the streaks has not been measured
again since. Rasterising all touched and
`--barrier 2` together remove a little over a quarter of it. The cause of the rest
is **not known**: three explanations were tested and each refuted by measurement -
the fill walking around the end of an open coastline way, which closed coastlines
still show; an unbounded second pass window, which changes it by less than a fifth
of a percent; and ray density, where the original's own coarser geometry is worse
still. Finding it means differencing the first pass cell by cell against the
original on identical input, rather than more reasoning from its source.

### Walls

`--wall`, a wall in `isofill_layers`, is a cliff: ground that drops at a line,
so the ground either side of it belongs to its own side (danu #191). Without
one, a cell on the high side and a contour on the low side are a pair like any
other, and the fill smooths the drop away.

The first pass does not see past a wall, as it does not see past a
constraint - it joins the sight mask before `--barrier` widens it - and never
answers a wall cell itself. The second leaves a wall out: at the finest level
a wall cell is marked as one, and its neighbours drop it from their sum and
from their weight, so the solve does not diffuse across it - Neumann there,
where a fixed cell is Dirichlet. The coarse levels do not see walls; they only
propose corrections, and the line search judges each against the finest
level's equation, wall and all. A wall cell then takes the highest of its
neighbours, the cliff's top, which is where OSM draws one.

A wall stops the void's flood, which goes round a cliff in ground nobody
described rather than along it, and a cell beside a wall that sees nothing
past it or along it - inside the widening, its rays all stopped - with
constraints in its radius is declined, not out of reach (0.16.1). On 0.16.0 a
wall was passable, and the flood ran along a cliff from the raster's edge and
took those cells: a trench at sea level a cell beside every cliff that
touched the void. One that is a constraint, a cliff's top burned with a height, is
ground like any other. Without a wall nothing changes, to the bit.

