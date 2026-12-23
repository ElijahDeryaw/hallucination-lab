# The hands

The bench, and the tricks that took a while to find. All arrays are float32 RGB, 0 to 1. Coordinates are pixels at the width you load the painting at (usually 1920).

## The bench

| | |
|---|---|
| `lab/world.py` | `world(name, width)` a painting whole. `mask(shape, polygons...)` a traced shape as a soft-edged mask. `tone(...)` bring a stranger into the painting's light. `matrix`, `lay`, `over` put one scan inside another. `disc` a circle as scissors make it. |
| `lab/reel.py` | `Piece` a cut-out that can be placed, turned and bent. `at`, `ease`, `bump`, `span`, `jit` the timing. `bend`, `field` move a painting's own surface. `go(frame)` renders, measures the join, writes the loop, the face and the preview. |
| `lab/star.py` | The Star of Bethlehem quilt as a lattice, so its colours can run outward patch by patch. |
| `lab/kit.py` | Loading, saving, matting. |
| `lab/scrap.py` | Torn edges, tape, glue. From the first stills. Rarely wanted now. |

A piece is a function from a pose number to a picture. That is the whole contract:

```python
from lab import world as w, reel as r
from lab.reel import N, TAU

art = w.world("w_village", 1920)

def frame(i):
    return art

if __name__ == "__main__":
    r.go(frame, face=0)
```

Everything that does not change between poses belongs outside `frame`. Poses are rendered in parallel threads, so `frame` must not write to anything shared.

## Seeing where you are

`python -m lab grid w_village sheet 1920 400 200 1000 700 50 2` writes a ruled, enlarged view to `scratch/grids/`. Read contours off that. Trace what is in front as well as what you want: the hat brim, the hand, the fence. Those are what make it belong.

## Tricks

**Exchange the matter, keep the light.** Blur the lightness inside the shape only (divide the blurred shape by its blurred mask, or the background leaks in) and scale it so the brightest part is about 1. That is the light. The difference between the painting and a small blur of it is the brushwork. Multiply the new paper by the light and a little of the brushwork, and folds and roundness survive. Then push the paper's coordinates outward near the shape's edge, so the sheet goes round the animal and not across it. `pieces/5-everybody-borrows-a-coat`.

**Let the painting cut its own mask.** `red = im[..., 0] - im[..., 1]` finds a curtain, with every thread of its fringe. Combine with a loose hand trace that says roughly where. `pieces/6-be-not-afraid`.

**A star map turned to its negative is the best night there is.** In LAB, invert and compress L, and push a and b up about 1.8 times. The hand-colouring turns to embers.

**The engraved moon, toned, is gold leaf.** `tone(src("moonprint"), (1.10, .98, .68), black=.28, white=1.12)`. It has craters where glow would have nothing.

**Poses, not motion.** Quantise. Hold a thing still for two or three poses and then move it. A tiny per-pose jitter (`jit`) is what makes it look handled. Too much looks nervous.

**Make time out of the pattern.** Phase that travels through a pattern (rings outward, patch by patch, leaf by leaf) reads as intention. Everything changing at once reads as a filter.

**Hand things along.** For a loop with no seam at all, give every element a next place and let each one move up by exactly one place per loop. Nothing returns, and nothing jumps. The start times can be anything. `pieces/7-the-trees-pass-the-year-along`.

**Lay a painting bare by its own colours.** Red minus green takes the wood out of a tree. The sky behind it comes from the surrounding sky, blurred narrowly where there is plenty and very widely where there is none, with grain borrowed from a clean strip.

**When to trust colour and when to trust scissors.** Colour cuts a flat, saturated thing perfectly: a pink petal, a green wall, red wood. It shreds anything with shadows of its own. If the first cut has holes, stop tuning it and trace. A hand-traced petal is slightly faceted, and better for it.

**Fill a gap with what was beside it.** When a thing walks off, mirror the painting next to it into the space, with a soft edge. Blurred fill always shows. Painted leaves never do.

**Put something under the ice** (or under water, varnish, a tablecloth) by multiplying it into the paint, never laying it over. Keep a little of it pale, blur it by one pixel, and the painter's own strokes become the surface.

**Measure the background only where nobody is standing.** To lift a crowd off a pale ground, average the bare ground around each figure and leave the figures out of the average. If they are in it, every dark coat comes away with a white edge. Then look for white caps and collars, which will be missing, and trace those.

**Bend perspective before you bend the fish.** If the correct view makes a thing unreadable, the correct view is wrong.

**A ball has two sides.** To let one round thing become another, paint the first on the front and the second on the back and roll it an odd number of half turns. Turn the colour and keep the light and the outline still. When it is nearly home, stop patching the hole behind it and let the original show, or it gets a halo.

**Turn a head** with a smooth push that is strongest in the middle of the face and nothing at its edge. Lift any leaves in front off first, and put them back after, or they turn too.

**Loose irises.** Paint out the iris, slide it under traced lids, put the lids back on top. An eye that moves two pixels does more than an arm that moves two hundred.

**Bring a stranger in.** Match black level first, then warmth, then sharpness. A sharp cut-out in a soft painting is a sticker. `tone(mult, black, white, gamma, sat)` does the first two.

**Lift a figure off its own background** by tiling a clean patch of nearby wall over it first.

## Traps

- `cv2.remap` wants float32 maps. NumPy 2 will hand you float64.
- A straight edge where a mask met a rectangle you forgot about. Always look at the full-size picture, corner to corner.
- Papering an animal can take its face away. Protect eyes, nose and mouth with their own mask.
- A paper with the same lightness as what it replaces does nothing. Squint before choosing.
- Pattern scale is meaning. The same print at double size turns from cloth to wall.
- Pure seeded noise must be seeded per element and not per pose, or it boils.
- A few pieces at once will exhaust memory. Render one at a time.
- `lab make` sets the output folder, so scripts are run through it and not directly.
- `lab peek work 0,20 x0 y0 x1 y1 1.5` shows chosen poses at full size. A study is too small to show a missing head.

## Finding things

`python -m lab nga quilts any 48 "quilt|coverlet"` searches 64,000 images at the National Gallery of Art, offline after the first time. The *Index of American Design* is in there: thousands of loving watercolours of teapots, toys, quilts and weathervanes made in the 1930s. `python -m lab hunt cabinet/wants/01.json` asks Cleveland, Wellcome, Commons and others at once. Both write a numbered sheet to `scratch/hunt/`. Then `python -m lab fetch sheet:12=name`.

Good words are concrete nouns and old trades. "Dreamlike" finds nothing. "Ventriloquist", "tide table", "wax fruit", "endpaper" find everything.
