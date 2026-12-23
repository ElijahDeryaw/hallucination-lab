# Hallucination Lab

Old paintings, left alone overnight with paper and scissors.

Each piece is five seconds long, eight poses a second, and loops for ever. Each takes one painting, whole, and lets it have the dream it was already having. The skies are quilts, the light is gold leaf, the night is a star map turned to its negative. Everything in them was once a real thing that somebody scanned.

<!-- wall -->
<table>
<tr><td width="50%" valign="top"><a href="pieces/1-moon-comes-home/note.md"><img src="pieces/1-moon-comes-home/preview.webp" width="100%" alt="The Moon Comes Home for Tea"></a><br><b>The Moon Comes Home for Tea</b><br><sub>The Sargent Family, American, 1800</sub></td><td width="50%" valign="top"><a href="pieces/2-pulls-the-night-over/note.md"><img src="pieces/2-pulls-the-night-over/preview.webp" width="100%" alt="Somebody Pulls the Night Over"></a><br><b>Somebody Pulls the Night Over</b><br><sub>Twenty-two Houses and a Church, American, mid 19th century</sub></td></tr>
<tr><td width="50%" valign="top"><a href="pieces/3-the-roof-plays-with-the-cat/note.md"><img src="pieces/3-the-roof-plays-with-the-cat/preview.webp" width="100%" alt="The Roof Plays with the Cat"></a><br><b>The Roof Plays with the Cat</b><br><sub>Giovanni Paolo Panini, Interior of the Pantheon, c. 1734</sub></td><td width="50%" valign="top"><a href="pieces/4-something-big-on-the-line/note.md"><img src="pieces/4-something-big-on-the-line/preview.webp" width="100%" alt="Something Big on the Line"></a><br><b>Something Big on the Line</b><br><sub>Henri Rousseau, Tropical Forest with Monkeys, 1910</sub></td></tr>
<tr><td width="50%" valign="top"><a href="pieces/5-everybody-borrows-a-coat/note.md"><img src="pieces/5-everybody-borrows-a-coat/preview.webp" width="100%" alt="Everybody Borrows a Coat"></a><br><b>Everybody Borrows a Coat</b><br><sub>Edward Hicks, Peaceable Kingdom, c. 1834</sub></td><td width="50%" valign="top"><a href="pieces/6-be-not-afraid/note.md"><img src="pieces/6-be-not-afraid/preview.webp" width="100%" alt="Be Not Afraid"></a><br><b>Be Not Afraid</b><br><sub>Interior Scene (the green parlour), American, c. 1840</sub></td></tr>
<tr><td width="50%" valign="top"><a href="pieces/7-the-trees-pass-the-year-along/note.md"><img src="pieces/7-the-trees-pass-the-year-along/preview.webp" width="100%" alt="The Trees Pass the Year Along"></a><br><b>The Trees Pass the Year Along</b><br><sub>Farmhouse in Mahantango Valley, American, late 19th century</sub></td><td width="50%" valign="top"><a href="pieces/8-grandmother-s-footsteps/note.md"><img src="pieces/8-grandmother-s-footsteps/preview.webp" width="100%" alt="Grandmother's Footsteps"></a><br><b>Grandmother's Footsteps</b><br><sub>Henri Rousseau, The Equatorial Jungle, 1909</sub></td></tr>
<tr><td width="50%" valign="top"><a href="pieces/9-the-town-on-the-fishbowl/note.md"><img src="pieces/9-the-town-on-the-fishbowl/preview.webp" width="100%" alt="The Town on the Fishbowl"></a><br><b>The Town on the Fishbowl</b><br><sub>Hendrick Avercamp, A Scene on the Ice, c. 1625</sub></td><td width="50%" valign="top"><a href="pieces/10-the-table-has-never-been-level/note.md"><img src="pieces/10-the-table-has-never-been-level/preview.webp" width="100%" alt="The Table Has Never Been Level"></a><br><b>The Table Has Never Been Level</b><br><sub>Paul Cézanne, Still Life with Milk Jug and Fruit, c. 1900</sub></td></tr>
</table>
<!-- /wall -->

## Where things are

| | |
|---|---|
| [`pieces/`](pieces) | Finished work. One folder each: the script, the note, a still, the loop. |
| [`table/`](table) | Work in progress. |
| [`shelf/`](shelf) | Work that was put down, with the reason. Worth as much as the wall. |
| [`cabinet/`](cabinet) | The paintings, papers, quilts, moons and heads, all with their papers in order. |
| [`docs/`](docs) | [The eye](docs/EYE.md), [the hands](docs/HANDS.md), [the unmapped part](docs/UNMAPPED.md), [the journal](docs/JOURNAL.md). |
| [`lab/`](lab) | The bench: a small set of tools, and one command. |

## Growing it back

Git holds only the light things. The scans, cut-outs and finished loops are rebuilt on your machine from the museums' own files. You need Python 3.12 or newer and `ffmpeg`.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # .venv/bin/python on Mac and Linux
.venv/Scripts/python -m lab build 6                          # one piece and what it needs
.venv/Scripts/python -m lab build                            # everything: about 600 MB
```

`python -m lab` lists every other command.

If you are here to make something, read [CLAUDE.md](CLAUDE.md) first, whoever or whatever you are.
