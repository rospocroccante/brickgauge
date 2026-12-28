# brickgauge

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

Measures the joints of a brick wall, in millimetres, from photos.

You print a page, hold it flat on the wall and take a photo. The program finds the bricks, measures the joints between them and marks the ones that differ from the rest. One photo covers about 2 m of wall. For more, take several that overlap, or let a DJI Mini 2 fly along the wall and take them. The program joins them into one picture.

![Photo of a drawn wall, joints coloured by width, two bricks framed in yellow](docs/example.jpg)

The wall in the picture was drawn by the simulator in this repository. Blue joints are narrower than the usual joint of that wall and red ones are wider. A yellow frame marks a brick out of line with its course.

No real wall has been measured by hand and compared yet, and no real drone has flown with this program. The numbers below come from simulation, except those under "Real walls".

## Run it

Needs [uv](https://docs.astral.sh/uv/), which also fetches Python 3.13 if it is missing. Clone this repository and run, from its folder:

```bash
uv sync
uv run brickgauge sheet             # writes the page to print at 100 %
uv run brickgauge measure wall.jpg  # JPEG, PNG or HEIC
uv run brickgauge measure photos    # a folder with photos of one wall
```

One photo takes about 5 seconds on a laptop, six photos about 25 seconds. The program writes the marked picture and a table with the position, width and uncertainty of every joint. They go beside the photo, or into a folder `wall` when there are several photos. `--limit 2` marks whatever is more than 2 mm off, where the default is 3. If the printer changed the size of the page, measure it and pass the real value with `--across`.

The page says how to take a photo: in the shade, straight on, from 1 to 1.5 m, with the page upright. Several photos must overlap by about half, and one of them must show the page.

### With a drone

The program runs on a Mac, and an iPhone sits on the drone's remote controller. The iPhone passes the live picture to the Mac and the Mac's orders to the drone. From the picture the Mac works out where the drone is, steers it from place to place along the wall and has it take the photos. You hold the remote controller. Moving a stick gives you the drone back.

![Six photos of a simulated flight, and below them the wall joined from them with its joints coloured](docs/flight.jpg)

It needs a DJI Mini 2, an iPhone, a cable and a free key from DJI. [phone/README.md](phone/README.md) says how to build the app, and what to try on the ground before the first flight.

```bash
uv run brickgauge pair            # once, so that the app obeys this Mac only
uv run brickgauge carry           # you carry the drone along the wall and see whether the program can place it
uv run brickgauge fly --rehearse  # on the ground, propellers off, in the drone's own simulator
uv run brickgauge nudge           # a few short moves in the open, to see that the drone obeys
uv run brickgauge fly --left 3 --right 3 --up 2 --down 1
```

The last line photographs 3 m of wall to the left and right of the page, 2 m above it and 1 m below, from 2 m away. That space must be free: the Mini 2 has no sensors that look forward or sideways.

After the landing, join the drone to the Mac with its cable. The program copies the photos of this flight from the card, joins them and measures the wall.

## How exact it is

`sim/` draws walls whose every size is known and photographs them with a virtual phone or drone, with perspective, lens distortion, blur, noise, shadows, sharpening and JPEG. The bricks are uneven, laid slightly off and chipped here and there. The measuring program shares only the printed page with that phone. The drone's video is drawn with the lens model that the program itself uses.

### One photo

The table shows walls 1200 to 1299. They were not used to build the program.

| Photo | Walls | Joints | Half within, mm | 95 % within, mm | Over 1 mm off, % | Bricks measured, % |
|---|---|---|---|---|---|---|
| All | 100 | 39141 | 0.20 | 1.07 | 5.7 | 93.8 |
| In the shade, colours differ | 52 | 20186 | 0.19 | 1.11 | 6.2 | 93.1 |
| In the shade, colours alike | 10 | 3619 | 0.25 | 1.15 | 6.9 | 93.8 |
| In the sun, colours differ | 30 | 11786 | 0.20 | 0.97 | 4.7 | 95.0 |
| In the sun, colours alike | 8 | 3550 | 0.17 | 0.98 | 4.8 | 93.3 |

The error is within the uncertainty that the program states for 97 % of the joints. One of the 16,365 measured bricks does not exist. Of 185 bricks that lie more than 3 mm out of line the program marked 163. It also marked 15 that do not, 9 of them at least 2 mm out.

### Whole walls

Here the whole program flies a virtual drone along 12 more walls that were kept aside, each 4.8 m long and 2.7 m high, in a light wind. It takes the photos, joins them and measures.

| Photo | Walls | Joints | Half within, mm | 95 % within, mm | Over 1 mm off, % | Bricks measured, % |
|---|---|---|---|---|---|---|
| All | 12 | 33461 | 0.26 | 1.24 | 7.5 | 92.4 |
| In the shade, colours differ | 6 | 15686 | 0.32 | 1.41 | 9.8 | 91.5 |
| In the sun, colours differ | 5 | 13929 | 0.22 | 1.09 | 5.8 | 92.6 |
| In the sun, colours alike | 1 | 3846 | 0.23 | 0.99 | 4.9 | 95.7 |

All 12 flights ended with every photo taken, six for each wall, after about a minute in the air. The drone was told to stay 2 m from the wall and never came nearer than 1.93 m.

The error is within the stated uncertainty for 97 % of the joints, and all 12,371 measured bricks exist. Of 69 bricks that lie more than 3 mm out of line the program marked 60. It also marked 12 that do not, 6 of them at least 2 mm out.

### Real walls

No joint of a real wall has been checked with a calliper. Two other things have been checked on real photos.

Finding the bricks: a part of the wall was marked by eye in 12 photos from Wikimedia Commons. In the five used during development the program found 246 of 380 bricks and got 3 wrong. Of the seven kept aside it refused one, taken from too far away. In the other six it found 168 of 199 bricks and got 3 wrong.

Joining: four sets of nine photos of real buildings, published with the [COLMAP](https://colmap.github.io/datasets.html) reconstruction software, with the printed page added by computer. All 36 photos were joined. For spots within 2 cm of the wall's plane, the two places in the joined picture lie less than 4 mm apart for half of the spots and within 17 mm for 95 %, if a course is 72 mm high. The photos were taken from 5 to 17 m, too far away to measure joints, and the program refuses to.

## How it works

### One photo

1. Four crosses on the page give the scale and a first guess of where the camera stood.
2. With the view straightened, the courses show up as thin lines that repeat at a steady step.
3. The horizontal joints show what the mortar of this wall looks like, and the vertical joints are found by that colour. Each course is read as a whole: the program looks for the row of bricks that explains its colours best, given how long the bricks of this wall usually are. A pale streak on a brick is then seldom taken for a joint.
4. Colour is read straight across each joint, every 8 mm along it, or every 4 mm for the short vertical ones. The camera's sharpening is undone first. The program then looks for the one description of the light that explains all joints of the photo best: how deep the mortar lies, how dark the joint gets, how strong the sun is and where it comes from. With that, each joint is fitted as brick, mortar and brick seen through a blur, so a shadow or the side of a brick does not count as its face.
5. The camera is corrected until the courses run level and the brick ends upright. Each brick then gets the rectangle that best fits the edge points around it, and a joint is the gap between two rectangles.

A brick with an unclear side is left out.

### Several photos

1. The photos that show the page come first. The others follow through the marks (SIFT) that they share with a photo already placed.
2. Bricks repeat, so two photos can fit each other one course off. Links that contradict the rest are dropped.
3. All cameras are then moved together until each point seen in two photos falls on one spot of the wall. No wall is quite flat, so how far it stands out is worked out along with them, every 300 mm.
4. Every joint is measured in each photo that shows it, and the results are put together.
5. For the picture, each photo is laid flat on the wall and its light is matched to that of its neighbours. Where two photos meet, broad shades pass into each other over a wide strip and fine detail over a narrow one, so that no line shows.

### The drone

DJI's library for the Mini 2 has no flights along set points. So the Mac steers all the way, with 20 velocities a second.

1. The page gives the first place. From there on the program keeps some of the frames and ties them together into a map of the wall, and places each new frame on it.
2. A frame fits almost as well one course too high. A place counts only if the whole view fits there clearly better than anywhere around. Without such a place the drone hovers, and after 8 seconds it lands.
3. The live picture arrives about 0.2 seconds late. A Kalman filter carries the last place on to the present, from the speeds that the drone reports and the velocities it was given.
4. A flight begins with a test of the controls: the drone has to fly back from the wall, stop and fly back again. Only a change of speed that comes with the order counts, because wind pushes the drone before it too. If the drone does not follow, it lands.
5. The photos are planned in rows, so that each shares about half of its view with the next. The drone stops at every place and takes the photo once it hangs still.
6. The speeds that the drone measures are a second witness. When they contradict the places in the picture, the drone backs away from the wall and lands. It does the same when it leaves the area, turns away from the wall or does not go where it is told.
7. The app has limits of its own, whatever the Mac says. It caps the speed at 0.6 m/s, or 1 m/s straight back, stops the drone when no velocity came for 0.3 seconds and gives it back to you after 3.

## Limitations

- The wall must be flat to a few centimetres, with courses that are parallel on average.
- With black bricks and pale mortar in direct sun, the shadow in a deep joint can look like brick. On one of 18 such walls, 35 % of the joints were more than 1 mm off. The program stated almost twice the usual uncertainty there.
- One pixel may cover 1.5 mm of the wall at most, and the camera may look at it from 25 degrees aside at most. Further off the program refuses the photo.
- Bricks and mortar of nearly the same colour are harder, and more bricks are left out.
- Depth is not measured in one photo. A brick that sticks out of the wall moves in a slanted photo and can look out of line.
- Only the wall itself is in place in the joined picture. Windows, gutters and trees stand in front of it or behind it, and can look cut, bent or doubled.
- Drawn walls are cleaner than real ones. They have no stains, moss or repointed joints.
- The drone keeps its place by the wall it sees. It needs daylight and little wind: a steady push of 0.4 m/s that the drone does not make up for ends the flight.

## Repository layout

| Folder | Content |
|---|---|
| `src/brickgauge/` | The measuring program, and the part that flies the drone |
| `phone/` | The iPhone app between the drone and the Mac |
| `sim/` | Draws walls, photographs and films them, stands in for the drone, compares the result with the drawing |
| `tests/` | Tests of each part, and of the whole on a drawn wall |
| `results/` | The walls of the tables, one line each |
| `docs/` | The picture above and the page to print |

## Licence

MIT, see [LICENSE](LICENSE).
