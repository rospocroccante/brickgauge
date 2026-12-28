# Brickgauge for the iPhone

This app links a DJI Mini 2 to the Brickgauge program on a Mac. It refuses any other drone. The iPhone
sits on the DJI remote controller. The app sends the video and the state of the drone to the Mac and
passes the Mac's velocities to the drone. It has its own limits and gives the drone back to you when
something is wrong. You hold the remote controller for the whole flight.

You need a Mac with Xcode 26 and its iOS platform (Xcode, Settings, Components), an iPhone with iOS 16
or later, and a cable between the remote controller and the iPhone.

## Get a DJI key

1. Make an account on https://developer.dji.com and create an app there: type Mobile SDK, platform iOS.
2. Give it a bundle identifier of your own, for example `org.yourname.brickgauge`.
3. Copy `Local.xcconfig.example` to `Local.xcconfig`. Fill in the same bundle identifier, the key and
   your Apple team. Git ignores that file.

The first start of the app needs the internet, because DJI checks the key.

## Build

Run the script once. It downloads DJI's library and video decoder into `phone/DJI`:

    phone/get-dji.sh

Then open `phone/Brickgauge.xcodeproj` and run it on your iPhone, or build it from the repository:

    xcodebuild -project phone/Brickgauge.xcodeproj -scheme Brickgauge \
        -destination generic/platform=iOS CODE_SIGNING_ALLOWED=NO build

If Xcode does not have its iOS platform, this builds the same app without it:

    xcodebuild -project phone/Brickgauge.xcodeproj -target Brickgauge -sdk iphoneos \
        SYMROOT=/tmp/brickgauge CODE_SIGNING_ALLOWED=NO build

## Try it without a drone

The iOS Simulator has a pretend aircraft and needs no key and no download. The app also runs as a
Mac app, which is the quickest way to run the tests:

    xcodebuild -project phone/Brickgauge.xcodeproj -scheme Brickgauge \
        -destination 'platform=macOS,variant=Mac Catalyst' CODE_SIGN_IDENTITY=- test

Launch arguments:

- `-pretend` uses the pretend aircraft on a real iPhone too.
- `-arm` starts without anybody holding the button, once for each connection. It works with the
  pretend aircraft only.
- `-key` with the 43 characters of a key pairs it with the Mac. This too works with the pretend aircraft
  only.
- `-mac 127.0.0.1` sets the address of the Mac, and `-mac 127.0.0.1:5601` another port.
- `-view FOLDER` gives the pretend aircraft a camera: `live.jpg` in the folder is its video and
  `photo.jpg` is what every photo shows.

## Pair

Run `brickgauge pair` on the Mac and point the iPhone's camera at the code. Open the link and tap Pair.
You do this once: the iPhone keeps the key in its Keychain, and backups do not contain it. The app
connects only to a Mac that has this key, and everything between the two is encrypted. A new code
replaces the old one. Pairing works on the ground, before you start.

Whoever sees the code can steer the drone, so do not share a picture of it.

## Where you may fly

Check the drone map of your country first. For the Netherlands that is [GoDrone](https://map.godrone.nl).
Near airports flying is often forbidden. In the EU the owner of a drone with a camera has to register,
also below 250 g. [EASA](https://www.easa.europa.eu/en/faq/116449) allows automatic flights in the open
category if a pilot can take over at any time, so keep the remote controller in your hands.

## Fly

1. Close DJI Fly, or delete it, before you plug the remote controller into the iPhone. DJI Fly opens
   by itself when it sees the remote controller, and then it has the drone and this app does not.
2. Use a card with few files on it, empty if you can. The drone reads it faster and with fewer errors.
3. Put the iPhone and the Mac on the same network. The iPhone's personal hotspot will do.
4. Hang the sheet upright on the wall, with its middle 1.2 to 1.5 m above the ground. Put the drone on
   flat ground 3 m in front of the sheet, never nearer than 2 m, with its camera towards it. If the drone
   does not see the sheet after the take-off, or the sheet hangs more than 12 degrees askew, the drone
   hovers for 8 seconds and lands by itself.
5. Start the program on the Mac. The app finds it by itself. If it does not, type the address.
6. The screen lists what is missing. Wait until the list is empty and the yellow line about a weak
   position is gone, then hold "Hold to start" for one second.
7. When the Mac orders the take-off, the screen counts three seconds and the phone gives a short
   sound for each. STOP, a stick or the Mac ends the countdown and the motors stay off.
8. STOP, a stick, or the flight mode switch gives the drone back to you, and it hovers. If the drone
   does not confirm this, the screen says so: turn the flight mode switch. A stick also cancels a landing.
9. Once the app has let go in the air, land by hand. The Mac's program has ended by then and does not
   take the drone back. The next flight starts on the ground, from step 4.

Clear a strip along the wall: 1 m longer than the area on each side, and 8 m deep. It must be flat, with
nothing in it. The drone can land anywhere in it, and when it asks whether the ground is good enough, the app
says yes by itself. Everybody stands to the side of the strip, never behind the drone.

Mark a line on the ground 1.5 m from the wall, and stand where you see the drone above it. The drone stays
behind that line, but a strong gust can push it 10 cm over it. If it comes nearer to the wall than that, move a
stick and fly it back by hand.

Each flight begins with a test. The drone flies back from the wall, stops and flies back again, about 0.4 m
in all. If it does not do that, it lands, and `brickgauge fly` refuses to fly at a wall until a new nudge has
gone well. A gust in these first seconds can spoil the test of a good drone too.

The Mac can end a flight early. It then prints one of these lines, and the drone lands by itself:

| Line | Before it lands |
|---|---|
| "The drone does not back away from the wall when told" | Nothing |
| "The drone does not get away from the wall" | Nothing |
| "The drone does not go where it is told: there may be too much wind" | It backs away from the wall |
| "The wall and the drone's own speeds do not agree" | It backs away from the wall |
| "The drone left the area" | It backs away from the wall |
| "The drone turned away from the wall" | It backs away from the wall |
| "The wall was out of sight for 8 seconds" | Nothing |
| "The flight takes too long" | It flies back to the sheet |
| "The battery is at ... per cent" | It flies back to the sheet |

It backs away to 3 m from the wall, and lands where it is if it is that far already. It gives up after
8 seconds or 3 m, and after 1.5 m if it no longer sees the wall. If it does anything else, move a stick and
land by hand.

The app also lets go by itself, and says why, when the drone no longer holds its position, when the
remote controller or the battery falls silent, and when control or a landing ends without the app
asking. If the Mac disappears during the take-off, the drone finishes its climb and the app lets go in the
hover. On the ground "Hold to start" counts for 60 seconds, and ends when the Mac disconnects or orders
a landing.

For the flight the app tells the drone to hover if it loses the remote controller. Without that there is no
take-off, because going home begins with a climb. The app waits up to 7 seconds for the drone to confirm it,
then refuses. In that case open DJI Fly, go to Safety, then the advanced safety settings, and set signal lost
to hover. Close DJI Fly, open this app again and start again from step 4. If the drone still does not say how
it is set, the screen shows the button "Signal lost is set to hover in DJI Fly". Hold it for one second, but
only when you have looked. It counts for the next take-off only.

The app also switches off smart return to home, with which the drone flies home at a low battery. DJI Fly has
no switch for it on a Mini 2. If the app cannot switch it off, the drone takes off all the same, and the screen
says "This drone may start to fly home at a low battery". While the app steers, it calls that off each time, and
lands the drone below 15 per cent. While you fly by hand it does neither, so land early.

After the flight the app puts both settings back. If it cannot, the screen says so, and the app goes on trying
while it is open and the drone is connected. The app remembers the old settings, the camera's too, for one
drone. If it was killed in a flight, connect the same drone next, because the old settings go to whichever
drone comes first.

The app takes its photos as JPEG in 4:3. Once the drone is down and the photos are on the Mac, it puts
the camera's own file format and aspect ratio back, and the screen says so if that fails. It also sets
the zoom to 1x and leaves it there.

The Mini 2 often fails to hand over its photos by radio. The app tries three times. If the Mac still
says that photos are missing, switch the drone off and take them from the card.

After a rehearsal the drone does not fly until you have switched it off and on. Do that with the app open
and the remote controller connected, and leave the drone off for ten seconds. The app remembers that it is
due, also after it was closed. If it still asks for it afterwards, it has not seen the drone go: do it again.
If it goes on asking, hold "I switched the drone off and on" for one second, but only when you have done it.

## Before the first flight

Nobody has tried yet what a Mini 2 does in the cases below. Go through the four parts in this order and
write down what the drone and the app did. If something differs from the text and the step does not say
what to do then, do not fly.

### 1. A whole rehearsal

In a rehearsal the motors turn, and the simulator inside the drone lets it believe that it flies.

1. Take all four propellers off. Stand the drone on a box, about 2 m from the wall, with its camera
   towards the printed sheet.
2. Run `uv run brickgauge fly --rehearse` on the Mac and do what it says. After the take-off touch nothing.
   The Mac must end with "The rehearsal went well". If it does not, it says why: put that right and rehearse
   again.
3. Look for an orange line on the iPhone that begins with "Could not read" or "Could not change". There
   should be none.
   - If it names what to do when the remote controller is lost, a real take-off will be refused. Set signal
     lost to hover in DJI Fly, as "Fly" says, close DJI Fly and rehearse again. If "Could not change" comes
     back, this app cannot fly this drone. If "Could not read" comes back, you can confirm the setting by hand
     before each take-off.
   - If it names smart return to home, write it down and go on. The drone may then start to fly home at a low
     battery, and the app calls that off while it steers. Start each flight with a full battery.
4. Measure from the lens to the sheet with a tape. The Mac prints its own distance as "From the lens to
   the sheet". If the two are more than 5 per cent apart (10 cm at 2 m), the sheet was not printed at 100 %.
   Print it again and start again from step 1.

### 2. Rehearsals that are cut short

The propellers stay off and the drone stays on its box. Each step is a rehearsal of its own: start it as
above, wait until the Mac shows "Photo 2 of", when the simulated drone is on its way, then do what the step
says.

Afterwards pull the left stick down until the motors stop, and switch the drone off and on. If the motors do
not stop, the power button of the drone ends everything.

"The sticks work" means that the height on the iPhone's screen follows the left stick. If they do not work,
turn the flight mode switch and try again. If they still do not work, do not fly.

The log is `flight.log` in the folder that the Mac made for the rehearsal. `place` in its lines is where the
simulated drone is, in metres: north, east, up.

1. Move a stick. The app must say "You moved a stick" at once, and the sticks work.
2. Press STOP on the iPhone. The app must say "You pressed STOP", and the sticks work.
3. Turn the flight mode switch. The app must say "You turned the flight mode switch", and the sticks work.
4. Press the pause button on the remote controller. The app should say "The aircraft ended virtual stick
   mode" within about a second. If it goes on steering, write that down: the pause button is then no way to stop
   the drone, and only a stick, STOP and the flight mode switch are.
5. Press the Home button, or swipe up on an iPhone without one, and open the app again. It must say "The app
   left the screen", and the sticks work.
6. Switch off the Mac's Wi-Fi. Within about three seconds the app must say that the connection to the Mac
   was lost or that no velocities came, and the sticks work.
7. Note the height on the screen and pull the cable out of the iPhone. Push the left stick up for three
   seconds, then plug the cable in again. The screen must show a greater height than before, and the app
   must not steer. If the height is the same, the sticks did nothing without the cable: do the step
   again and turn the flight mode switch before you push the stick.
8. Note the height and switch the remote controller off. Wait 20 seconds and switch it on again. The
   simulated drone must still fly at the same height, and the app must not steer. Then run
   `uv run brickgauge carry`. It ends with an error because the drone flies, but its own `flight.log` has the
   new `place`, which must be within 1 m of the last one in the log of the rehearsal. If the drone has
   climbed, landed or gone somewhere else, it does not hover when it loses the remote controller: do not fly.
9. Kill the app while the simulated drone moves: swipe it up and off the screen. Count to ten, push the left
   stick up for three seconds, and open the app again within a minute of killing it. Compare the last `place`
   in `flight.log` before the gap with the first one after it.
   - The first two numbers must be within 1 m of what they were. They may have changed places with each other,
     because the app has to learn again which one is north. If the drone went further, it does not stop when
     the app dies: do not fly.
   - The third number must be greater, because the stick worked without the app. If it is not, do the step
     again and turn the flight mode switch before you push the stick.
   - The screen must not go on saying "The aircraft has not confirmed that it gave control back".

At the end switch the drone off, open DJI Fly with the drone on again, and check that signal
lost is set to what it was before. If it is not, set it there. Close DJI Fly.

### 3. In the open

Put the propellers on. Go outside to a flat place with 10 m free on every side. You need no wall and no sheet.
Stand 5 m behind the drone: one move goes 1.6 m forward, the next comes back, and a faulty one can go
further. Wait until the yellow line about a weak position is gone before each take-off.

`uv run brickgauge nudge` takes off, flies 1.6 m to the right and back, 1.6 m forward and back, 0.6 m up
and down, turns 45 degrees both ways, and lands. The Mac compares each move with the speeds that the
drone reports, and ends the flight if the drone goes another way than asked, or not as far, or too far,
or gets 5 m away from where it started. Wind can do that too, so choose a calm day. Watch whether each
move is as long as this text says: the Mac has only the drone's word for it.

At the end the Mac says for how long the drone goes on after a stop. A flight along a wall expects half a
second. Above 0.9 s the Mac calls it too late and allows no flight at a wall.

1. Run it and touch nothing. The drone must do all the moves and land. If a move goes wrong, the Mac ends the
   flight and the drone lands by itself. A stick gives the drone to you at once, and then you land it. After a
   flight that went wrong `brickgauge fly` refuses to fly at a wall until a nudge goes well.
2. Run it again and move a stick during a move. The drone must stop, and the sticks fly it. If it does not
   follow them, turn the flight mode switch. Land by hand.
3. Run it again and kill the app during a move. Watch how far the drone goes on. Take over with a stick, or
   with the flight mode switch and then a stick, and land by hand. If neither helps, open the app again. If the
   drone went on for more than 1 m, or the sticks did not fly it before you opened the app, do not fly at a
   wall.

### 4. The first wall

`brickgauge fly` refuses to fly at a wall until a rehearsal and a nudge have both ended well on this Mac,
the nudge in the last 12 hours.

1. Hang the sheet upright on the wall, with its middle 1.2 to 1.5 m above the ground.
2. Run `uv run brickgauge carry` and hold the drone 3 m in front of the sheet, until the Mac shows where it
   is. If it finds the sheet only from nearer, that is where the drone has to take off in step 3, never
   nearer than 2 m. Then carry the drone by hand along the wall and put it down for a minute, on a chair or
   a ladder, with the wall in view. Do not fly at this wall if the numbers do not follow you, if the wall is
   lost for more than a moment, or if the numbers creep while the drone stands still. The Mac takes a slow
   creep for a drone that drifts, and would steer the drone after it, into the wall.
3. Put the drone on flat ground 3 m in front of the sheet, with its camera towards it. Clear the strip along
   the wall: 1.5 m to each side of the sheet for the flight below, and 8 m deep, flat and with nothing in it.
   Everybody stands to the side of the strip, never behind the drone: when it is too near to the wall it
   backs away without knowing what is there. Mark the line 1.5 m from the wall, as in "Fly".
4. Fly a small area from far away:

       uv run brickgauge fly --distance 3 --left 0.5 --right 0.5 --up 0.5 --down 0.5

   The drone must take its photos and land by itself. If it does not see the sheet, it hovers for 8
   seconds and lands: check where it stood and where its camera pointed. If the Mac ends the flight with
   one of the lines in "Fly", the drone lands by itself, as described there. If it does anything else,
   move a stick and land by hand.