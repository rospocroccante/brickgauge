# brickgauge

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Measures the joints of a brick wall, in millimetres, from one photo taken with a phone.

You print a page, hold it flat on the wall and take a photo. The program finds the bricks, measures the joints between them and marks the ones that differ from the rest.

![Photo of a drawn wall, joints coloured by width, two bricks framed in yellow](docs/example.jpg)

The wall in the picture was drawn by the simulator in this repository. Blue joints are narrower than the usual joint of that wall and red ones are wider. A yellow frame marks a brick out of line with its course.

## Run it

Needs [uv](https://docs.astral.sh/uv/), which also fetches Python 3.12 if it is missing. Clone this repository and run, from its folder:

```bash
uv sync
uv run brickgauge sheet             # writes the page to print at 100 %
uv run brickgauge measure wall.jpg  # JPEG, PNG or HEIC
```

`measure` takes about 5 seconds on a laptop. Beside the photo it writes the marked photo and a table with the position, width and uncertainty of every joint. `--limit 2` marks whatever is more than 2 mm off, where the default is 3. If the printer changed the size of the page, measure it and pass the real value with `--across`.

The page says how to take the photo: in the shade, straight on, from 1 to 1.5 m.

## How exact it is

`sim/` draws walls whose every size is known and photographs them with a virtual phone, with perspective, lens distortion, blur, noise, shadows, sharpening and JPEG. The bricks are uneven, laid slightly off and chipped here and there. The measuring program shares only the printed page with the simulator.

Walls 0 to 47 served to build and tune the program. The table shows walls 1000 to 1099, measured after the last change to it.

| Photo | Walls | Joints | Half within, mm | 95 % within, mm | Over 1 mm off, % | Bricks measured, % |
|---|---|---|---|---|---|---|
| All | 100 | 39852 | 0.37 | 1.77 | 14.8 | 91.8 |
| In the shade, colours differ | 45 | 18895 | 0.32 | 1.28 | 8.5 | 95.0 |
| In the shade, colours alike | 7 | 2389 | 0.26 | 2.65 | 18.9 | 90.3 |
| In the sun, colours differ | 38 | 15388 | 0.43 | 1.94 | 18.4 | 92.1 |
| In the sun, colours alike | 10 | 3180 | 0.65 | 2.51 | 31.5 | 77.9 |

"Colours alike" means that brick and mortar are hard to tell apart, such as black on dark grey.

- The uncertainty stated for each joint held for 95.4 % of them.
- 230 bricks were more than 3 mm out of line with their course, and 190 of them were marked. Another 49 were marked wrongly, 27 of which were at least 2 mm out.
- 6 of the 16,765 bricks it measured do not exist.

`uv run python -m sim.campaign 1000 1100 --jobs 8` repeats the test in a few minutes. [results/heldout.csv](results/heldout.csv) has one line for each wall.

### Real walls

No real wall has been measured by hand and compared yet. As a first check, the page was pasted by computer into five photos from Wikimedia Commons, to see how many real bricks the program can read. On a clean modern wall it measured 12 and left out 6, four of them at the edge of the photo. On a weathered wall it measured 59 of 131. On three walls that are very rough or painted it measured about one brick in eight.

## How it works

1. Four crosses on the page give the scale and a first guess of where the camera stood.
2. With the view straightened, the courses show up as thin lines that repeat at a steady step.
3. The horizontal joints show what the mortar of this wall looks like, and the vertical joints are found by that colour.
4. Colour is read straight across each joint, every 8 mm along it, or every 4 mm for the short vertical ones. Each reading is fitted with brick, joint and brick seen through a blur. In the sun a band of shadow is added.
5. The camera is corrected until the courses run level and the brick ends upright. Each brick then gets the rectangle that best fits the edge points around it, and a joint is the gap between two rectangles.

A brick with an unclear side is left out.

## Limitations

- The wall must be flat, with courses that are parallel on average.
- With black bricks and pale mortar in direct sun, the shadow in the joint looks like brick. On four such walls the joints came out 1 mm too narrow on average, and 63 % were more than 1 mm off.
- Depth is not measured. A brick that sticks out of the wall moves in a slanted photo and can look out of line.
- Drawn walls are cleaner than real ones. They have no stains, moss or repointed joints.
- One photo covers about 2 m of wall, and photos are not joined together.

## Repository layout

| Folder | Content |
|---|---|
| `src/brickgauge/` | The measuring program |
| `sim/` | Draws walls, photographs them and compares the result with the drawing |
| `tests/` | Tests of each part, and of the whole on a drawn wall |
| `results/` | The 100 walls of the table, one line each |
| `docs/` | The picture above and the page to print |

## Licence

MIT, see [LICENSE](LICENSE).
