# The cabinet

What the world gave us. All of it is public domain or CC0, and each scan keeps a `.json` saying who made it, where it lives and exactly how to fetch it again.

- `scans/` whole pictures and papers, as large as the museum allows. Names starting `w_` are worlds: paintings with room to go into. Not in git; `python -m lab build scans` brings them.
- `cuts/` heads, hands, fish and pots lifted off their pages. Not in git; `recipes/` cuts them again.
- `surfaces/` plain papers and cloth, plus the cast of the first film. Two of these, `kids` and `clockgirl`, come from books published in 1930 or earlier: public domain in the United States, so check before showing them elsewhere. The four marbles were rendered in Blender and belong to the old film only.
- `recipes/` how each cut-out was made. The two comment lines at the top (`makes`, `from`) are read by the build.
- `wants/` old shopping lists for `lab hunt`.
- `star-lattice.json` where all 1,352 patches of the star quilt are.
- `film/` a home movie from Detroit, 1947 ([Prelinger](https://archive.org/details/HomeMoviesCan11274MonnierSchoolDetroitMichiganCa.1947)). Never used, not in git.

`good-for.json` holds the "good for" column. It's an opinion. Add yours, then run `python -m lab catalogue`.

<!-- scans -->
| name | what it is | licence | good for | used in |
|---|---|---|---|---|
| `antiquaries` | [Five antiquaries look through magnifying glasses at objects. Coloured lithograph after ...](https://wellcomecollection.org/works/ncqgzsmf) | PDM | five faces, lenses, scrutiny | **never** |
| `aurora` | [Astronomy: the Aurora Borealis, with pine trees in the foreground. Colour process print...](https://wellcomecollection.org/works/herbg4sf) | PDM | a sky with structure; curtains of light | **never** |
| `cabbage` | [Chou Milan Victoria Vilmorin-Andrieux 1904.png](https://commons.wikimedia.org/wiki/File:Chou_Milan_Victoria_Vilmorin-Andrieux_1904.png) | Public domain | a head, or a world with veins | three-cuttings |
| `catlin` | [Spearing by Moonlight - Chaco](https://api.nga.gov/iiif/d32f10af-c491-45c2-97cf-594a9ec3552c) · George Catlin, 1854/1869 | CC0 | moonlit water, fire at night | 1-moon-comes-home |
| `chalkhand` | [Study of Hands (recto)](https://clevelandart.org/art/1946.447.a) | CC0 | soft enormous hands | **never** |
| `closedeyes` | [Closed Eyes](https://clevelandart.org/art/1927.306) | CC0 | the calmest face in the cabinet | counting-cows |
| `combed` | [Book endpaper Caterpillars' Wonderful Transformation](https://www.rawpixel.com/image/16731413/image-background-texture-paper) | CC0 | feathered paper; water, plumage | three-cuttings |
| `crazy` | [Crazy Quilt](https://clevelandart.org/art/2000.63) | CC0 | fields from the air; stitched ground | 5-everybody-borrows-a-coat, 7-the-trees-pass-the-year-along, counting-cows, three-cuttings |
| `cupboard` | [Cupboard of a Double Cabinet](https://clevelandart.org/art/1997.124.1) | CC0 | doors to open, brass, carved wood | three-cuttings |
| `doctors` | [Five aged doctors crushed together in consultation. Coloured stipple engraving after L....](https://wellcomecollection.org/works/kggfe9ws) | PDM | alarmed old men | **never** |
| `drawnhand` | [The hand: three figures, (left to right) bones, muscles, and surface anatomy. Colour li...](https://wellcomecollection.org/works/z3p6av79) | PDM | bones, muscle, skin | three-cuttings |
| `emperor` | [Moths of the British Isles Plate066.jpg](https://commons.wikimedia.org/wiki/File:Moths_of_the_British_Isles_Plate066.jpg) | Public domain | moths, small | **never** |
| `eyeface` | [Anatomie élémentaire du corps humain / par Étienne Rabaud.](https://wellcomecollection.org/works/bfcw29ad) | PDM | a very good photographic eye | 1-moon-comes-home, 2-pulls-the-night-over, 3-the-roof-plays-with-the-cat, 4-something-big-on-the-line, 6-be-not-afraid, everything-inside, three-cuttings |
| `fam_chair` | [Unidentified family portrait of man, woman, and small girl, Goldendale, Washington, ca ...](https://commons.wikimedia.org/wiki/File:Unidentified_family_portrait_of_man,_woman,_and_small_girl,_Goldendale,_Washington,_ca_1900_(PORTRAITS_540).jpg) | Public domain | people waiting | 2-pulls-the-night-over |
| `fam_warm` | [Victorian family group photo cabinet card by Atelier Blahnik](https://www.flickr.com/photos/106274066@N07/54848272559) | CC0 | a stiff family to improve | three-cuttings |
| `fish_angel` | [Ichthyologie; ou, Histoire naturelle des poissons (Plate 211) (6918450622).jpg](https://commons.wikimedia.org/wiki/File:Ichthyologie;_ou,_Histoire_naturelle_des_poissons_(Plate_211)_(6918450622).jpg) | Public domain | fish | **never** |
| `fish_carp` | [Ichthyologie; ou, Histoire naturelle des poissons (Plate 17) (7064400241).jpg](https://commons.wikimedia.org/wiki/File:Ichthyologie;_ou,_Histoire_naturelle_des_poissons_(Plate_17)_(7064400241).jpg) | Public domain | a whale, if big enough | **never** |
| `fish_orf` | [Ichthyologie; ou, Histoire naturelle des poissons (Plate 96) (6918366990).jpg](https://commons.wikimedia.org/wiki/File:Ichthyologie;_ou,_Histoire_naturelle_des_poissons_(Plate_96)_(6918366990).jpg) | Public domain | goldfish | **never** |
| `fish_tang` | [Ichthyologie; ou, Histoire naturelle des poissons (Plate 208) (7064526417).jpg](https://commons.wikimedia.org/wiki/File:Ichthyologie;_ou,_Histoire_naturelle_des_poissons_(Plate_208)_(7064526417).jpg) | Public domain | fish | **never** |
| `frigate` | [Storm-Tossed Frigate](https://api.nga.gov/iiif/309ca665-ff41-4f7e-8433-c8dd6e0038a0) · Thomas Chambers, mid 19th century | CC0 | painted waves, the best water we have | 1-moon-comes-home, 4-something-big-on-the-line, 6-be-not-afraid |
| `grimaces` | [A group of grimacing men force one of their number to vomit in a bowl. Coloured lithogr...](https://wellcomecollection.org/works/zdqhrdqd) | PDM | heads mid-shout | **never** |
| `ironing` | [Woman Ironing](https://clevelandart.org/art/2020.119) | CC0 | a small person at work | three-cuttings |
| `lady` | [Portrait of a Woman](https://clevelandart.org/art/1942.48) | CC0 | composure | the-good-part, the-visitor |
| `marigold` | [Marigold](https://clevelandart.org/art/1937.699) | CC0 | dense dark leaves | 7-the-trees-pass-the-year-along, three-cuttings |
| `moonprint` | [Astronomy: the surface of the moon. Engraving.](https://wellcomecollection.org/works/eaf5rrag) | PDM | the moon; gold leaf when toned. Worn out | 1-moon-comes-home, 4-something-big-on-the-line, 6-be-not-afraid, everything-inside |
| `moonsea` | [Point Judith, Rhode Island](https://clevelandart.org/art/1970.161) | CC0 | flat calm sea at night | **never** |
| `orange` | [Decorative Paper page 5 History](https://www.rawpixel.com/image/2356347/free-illustration-image-vintage-marble-abstract-design) | CC0 | warm lamp paper | 2-pulls-the-night-over, 5-everybody-borrows-a-coat, 7-the-trees-pass-the-year-along, one-flower, three-cuttings |
| `pebble` | [Decorative Paper page 5 Works](https://www.rawpixel.com/image/2356388/free-illustration-image-marble-paper-cc0-gold-patterns-pattern) | CC0 | stones, skin, frost | three-cuttings |
| `peg1` | [Clothespin (51891894538).jpg](https://commons.wikimedia.org/wiki/File:Clothespin_(51891894538).jpg) | CC0 | wooden peg | **never** |
| `peg3` | [Clothing Pin Set.jpg](https://commons.wikimedia.org/wiki/File:Clothing_Pin_Set.jpg) | CC0 | coloured pegs | **never** |
| `peg4` | [Clothpin.jpg](https://commons.wikimedia.org/wiki/File:Clothpin.jpg) | Public domain | dolly peg | **never** |
| `peg_dolls` | [Jointed Wooden Dolls](https://api.nga.gov/iiif/070dbd52-728b-4aa9-ab94-2418c7b763bb) · Jane Iverson, c. 1936 | CC0 | jointed bodies | **never** |
| `pinkcloud` | [The Pink Cloud](https://clevelandart.org/art/2020.106) | CC0 | one enormous soft cloud | 5-everybody-borrows-a-coat, 7-the-trees-pass-the-year-along, one-flower, three-cuttings |
| `pinkroom` | [Interior with Pink Wallpaper II](https://clevelandart.org/art/1951.65.7) | CC0 | wallpaper with intentions | 7-the-trees-pass-the-year-along |
| `pointer` | [Portrait of a Man, Possibly Girolamo Rosati](https://clevelandart.org/art/1950.250) | CC0 | a pointing hand | **never** |
| `pot_blue` | [Teapot](https://api.nga.gov/iiif/0acae18c-e731-4ac2-9374-1197cbebf3e2) · Edward White, c. 1938 | CC0 | a mother | 1-moon-comes-home |
| `pot_cottage` | [Teapot](https://api.nga.gov/iiif/be57dcda-85a3-4e98-9c71-91fd317c4c72) · Erwin Schwabe, 1935/1942 | CC0 | a house you can pour | **never** |
| `profile` | [Anatomie élémentaire du corps humain / par Étienne Rabaud.](https://wellcomecollection.org/works/bfcw29ad) | PDM | anatomical profile | 2-pulls-the-night-over, three-cuttings |
| `punch` | [Hand Puppet "Punch"](https://api.nga.gov/iiif/d91844d8-10d3-4396-8f53-886779ae1e6f) · William Kerby, c. 1936 | CC0 | a puppet with opinions | **never** |
| `redblue` | [marbled endpaper](https://www.flickr.com/photos/97947597@N00/49944140257) | PDM | marbled paper, violent | 5-everybody-borrows-a-coat, 7-the-trees-pass-the-year-along, one-flower, three-cuttings |
| `room` | [The Dutton Family in the Drawing Room of Sherborne Park, Gloucestershire](https://clevelandart.org/art/2023.122) | CC0 | a card party that notices nothing | high-water |
| `ruff_lady` | [Portrait of a Woman, probably Aeltje Dircksdr. Pater](https://clevelandart.org/art/1948.137) | CC0 | lace, a sleeve, a hand | 2-pulls-the-night-over, three-cuttings |
| `saturnia` | [SaturniaWestwood.jpg](https://commons.wikimedia.org/wiki/File:SaturniaWestwood.jpg) | Public domain | moth with eyes | the-visitor |
| `snuffers` | [Five young women taking snuff. Stipple print after L. Boilly, ca. 1825.](https://wellcomecollection.org/works/pjf5ff5h) | PDM | faces about to sneeze | **never** |
| `spots` | [Decorative Paper page 25 Poor](https://www.rawpixel.com/image/2356373/free-illustration-image-pattern-abstract-marbled-paper) | CC0 | animal hide | 5-everybody-borrows-a-coat, 7-the-trees-pass-the-year-along, one-flower |
| `starmap` | [Astronomy: a star map of the night sky in the northern hemisphere, with the names of th...](https://wellcomecollection.org/works/phqktgbw) | PDM | night, in negative. Worn out | 4-something-big-on-the-line, 5-everybody-borrows-a-coat, 6-be-not-afraid, one-flower |
| `starmap2` | [Astronomy: a star map of the night sky in the southern hemisphere, with names of the co...](https://wellcomecollection.org/works/pdrty787) | PDM | the other half of the night | **never** |
| `starquilt` | [Star of Bethlehem Quilt](https://api.nga.gov/iiif/714501f8-78b1-4b43-8100-b1a90efbdad9) · Sylvia Dezon, and Mina Lowry, c. 1940 | CC0 | a pattern that can run | 2-pulls-the-night-over, 5-everybody-borrows-a-coat, three-cuttings |
| `strawberry` | [Strawberry Thief](https://clevelandart.org/art/1937.696) | CC0 | birds in a hedge | 5-everybody-borrows-a-coat, 7-the-trees-pass-the-year-along, one-flower, three-cuttings |
| `swirl` | [Marbling on endpaper](https://www.flickr.com/photos/19364205@N00/50041689952) | PDM | marbling; smoke, sleep | 5-everybody-borrows-a-coat, three-cuttings |
| `teacup` | [Teacup from Tea Set with Orchids](https://clevelandart.org/art/2022.170.2) | CC0 | small sea | three-cuttings |
| `teapot` | [Teapot with Birds and Flowers](https://clevelandart.org/art/1964.250) | CC0 | porcelain birds | 2-pulls-the-night-over, three-cuttings |
| `toile` | [The Four Continents](https://clevelandart.org/art/1929.6) | CC0 | whole continents in red line | 5-everybody-borrows-a-coat, 7-the-trees-pass-the-year-along |
| `ursa` | [Astrology: constellations, the Great Bear. Coloured engraving.](https://wellcomecollection.org/works/hat2u5qz) | PDM | a bear made of stars | **never** |
| `w_cezanne` | [Still Life with Milk Jug and Fruit](https://api.nga.gov/iiif/2142234c-6ff3-43c7-a026-91c90a0bb86c) · Paul Cezanne, c. 1900 | CC0 | a table that has never been level | 10-the-table-has-never-been-level |
| `w_cornell` | [The Cornell Farm](https://api.nga.gov/iiif/230d8d65-5bec-485e-8db6-95ce06ad2812) · Edward Hicks, 1848 | CC0 | prize animals, big sky, order | counting-cows |
| `w_equator` | [The Equatorial Jungle](https://api.nga.gov/iiif/c6518c61-98bb-4759-9042-b4bc2ec343ef) · Henri Rousseau, 1909 | CC0 | dense layered leaves, two hiding animals | 7-the-trees-pass-the-year-along, 8-grandmother-s-footsteps |
| `w_farmhouse` | [Farmhouse in Mahantango Valley](https://api.nga.gov/iiif/b1ce4b8d-bb10-4989-a8a5-cc5c27e359b3) · American 19th Century, late 19th century | CC0 | striped hills, a small house | 7-the-trees-pass-the-year-along |
| `w_greenroom2` | [Interior Scene](https://api.nga.gov/iiif/05a7ce07-b402-40cc-a0c3-a8c89606074a) · American 19th Century, c. 1840 | CC0 | a mother, a boy, a green wall | 6-be-not-afraid, one-flower |
| `w_hooch` | [The Bedroom](https://api.nga.gov/iiif/b75ae2ae-7836-4a96-8863-9f2e1e4eea21) · Pieter de Hooch, 1658/1660 | CC0 | a door open on a door; morning on the tiles | **never** |
| `w_ice` | [A Scene on the Ice](https://api.nga.gov/iiif/af3e7276-2f9f-47ab-92dd-4a79b4aa9178) · Hendrick Avercamp, c. 1625 | CC0 | a whole town on a sheet of nothing | 9-the-town-on-the-fishbowl |
| `w_monkeys` | [Tropical Forest with Monkeys](https://api.nga.gov/iiif/95f1ff73-c4e9-45d4-ae3a-79837c4926d8) · Henri Rousseau, 1910 | CC0 | leaves in planes, water, watchers | 4-something-big-on-the-line |
| `w_pantheon` | [Interior of the Pantheon, Rome](https://api.nga.gov/iiif/0584680b-b08b-4186-ab2f-56bd80e4524d) · Giovanni Paolo Panini, c. 1734 | CC0 | an immense round room | 3-the-roof-plays-with-the-cat |
| `w_parlor` | [The Sargent Family](https://api.nga.gov/iiif/301b42c0-6653-4668-80d4-37a20690a22b) · American 19th Century, 1800 | CC0 | wallpaper, patterned floor, a doorway | 1-moon-comes-home, 4-something-big-on-the-line, everything-inside |
| `w_peace` | [Peaceable Kingdom](https://api.nga.gov/iiif/d74e4c52-044a-48e7-a549-1f2d95d311b4) · Edward Hicks, c. 1834 | CC0 | animals at rest, all looking at you | 3-the-roof-plays-with-the-cat, 5-everybody-borrows-a-coat |
| `w_regatta` | [Imaginary Regatta of America's Cup Winners](https://api.nga.gov/iiif/4b024641-a5c8-40ca-89da-1c01ef5c3ea7) · American 19th Century, 1889 or after | CC0 | sails like folded paper, green sea | **never** |
| `w_theater` | [French Theater](https://api.nga.gov/iiif/38656470-8149-4393-9993-2bb2711e395c) · Honoré Daumier, c. 1856 | CC0 | dark heads, one bright stage | the-good-part |
| `w_toole` | [Skating Scene](https://api.nga.gov/iiif/acf6fb2a-7774-49a5-9b9b-05740a8191fe) · John Toole, c. 1835 | CC0 | a fight on skates; blue mountains | **never** |
| `w_village` | [Twenty-two Houses and a Church](https://api.nga.gov/iiif/f9d3790e-fa1e-4e99-9d65-613e887afd05) · American 19th Century, mid 19th century | CC0 | many windows, winding road | 1-moon-comes-home, 2-pulls-the-night-over |
<!-- /scans -->
