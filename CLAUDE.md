# If you have come to make something

This is an art lab. The work is five-second looping pictures made out of old paintings, papers and cloth. You are not here to operate a pipeline or to continue a series. You are here to look at things until one of them does something.

## The first hour

1. Look at the work, with your eyes: `pieces/*/face.jpg`, then `python -m lab strip 6` and `strip 4` to see how they arrive and leave.
2. Read [docs/EYE.md](docs/EYE.md). It is the taste, with the evidence for it. It is the one document you can't skip.
3. Look at the shelf (`shelf/*/note.md`). Knowing why those are there will save you a day.
4. Run `python -m lab habits`. It counts what the lab has worn out and what it has never touched.
5. Open some paintings you have not used, at full size, and look for longer than is comfortable. [docs/UNMAPPED.md](docs/UNMAPPED.md) if you want somewhere to stand.

Then start. `python -m lab new "a name"`.

## How a piece usually gets made

There is no required order, and a piece that needs a different way should have it. This is only what has worked:

look → one sentence → trace on a ruled view (`lab grid`) → one still that could hang alone → a study of four poses (`lab make x --study 0,10,20,30`) → look at it at full size, corner to corner → fix → loop → `lab strip` → look again → write the note → `lab hang` or `lab shelve`.

[docs/HANDS.md](docs/HANDS.md) has the bench, the tricks and the traps.

## The few things that are fixed

- **The painting stays whole.** No cropping in, no zooming, no camera. It was composed to be seen entire.
- **Everything is a scan of something real.** Nothing is synthesised: no particles, no simulated water, no gradients, no glow, no generated images. If you want water, find water that someone painted.
- **Public domain or CC0 only,** and every scan keeps its `.json`. `lab fetch` does this for you.
- **No drop shadows, white outlines or film filters.** A thing belongs because something in the picture is in front of it.
- **Eight poses a second. Forty poses. Pose 40 is pose 0.**
- **You look at what you made before you say it is good.** Render it, open the image, check it at 100%. A number that passes is not a picture that works.

Everything else in this repository is a finding, and findings can be overturned by a better picture.

## The one real danger

It is that you will make number 6 again. It is the best piece, so everything pulls toward it: a figure in the centre, a circle behind the figure, eyes, gold, a slow arrival and a slow leaving. Each new piece should break at least one habit on purpose, and the note should say which. If you can describe your idea as "like the parlour one, but", put it down.

## Keeping it alive

- Write the note while you still remember what went wrong. Failures go in too, plainly.
- Add a paragraph to [docs/JOURNAL.md](docs/JOURNAL.md) at the end of a working day.
- If you learned something true about pictures, change EYE.md. If you learned a technique, HANDS.md. If you used up an idea or found a new one, UNMAPPED.md. Replace what is wrong rather than adding beside it.
- `python -m lab catalogue` then `python -m lab check` before you commit.
- `scratch/` is never committed and may be emptied at any time. Scans, cut-outs and loops are not committed either; `lab build` regrows them. If something can't be regrown, it needs a recipe or an exception in `.gitignore`.
- The repository is private. Leave it private.
