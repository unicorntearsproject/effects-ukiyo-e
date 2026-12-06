# effects-ukiyo-e — Unicorn Viz effect pack

**Version 0.4.3**

Neon/steampunk ukiyo-e: a woodblock print that composes itself while you watch.

Each effect subclasses `unicornviz.effects.base.BaseEffect` and is auto-discovered.

## How the pack works

A woodblock print is built from **plates** — one carved block per colour, inked
and pressed onto the same sheet in order. This pack works the same way. Every
element is a plate with its own weight, and a director on the CPU brings plates
in and out over time, so the picture is never finished: it composes itself,
which is the part a static print cannot do.

It is the 1830s vocabulary run through neon and brass rather than reproduced.
Hokusai's claw-foam still hooks off the crest, but it is edge-lit; Fuji still
sits in its bokashi gradient, but there are circuit veins in the slope and
something burning in the crater; the cranes are clockwork; the seal glows.

**The plates interact.** One wind value drives the cloud drift, the rain's
slant, the blossom trajectories, the cranes' heading and the sway of every
drip, so they lean together. The wave's crest is a position, not a decoration:
blossoms are torn off *at* the crest when the swell is running, drips hang from
the wave's own edge (the shader evaluates it at each drip's x, so a run is
always attached to water), and the cranes lift as they pass over it. The beat
scatters the cranes, bursts blossoms off the crest, releases a drip and flashes
the seal.

**The director listens to the VJ system when there is one.** `VJApi.current()`
carries the song-structure hint auto-vj and the mixer publish — a phrase role of
HOLD/RISE/PEAK/FALL/CLOSE — and the printer works to it: a RISE inks plates one
after another, a PEAK has the whole picture on the sheet, a FALL wipes them
back, a CLOSE strips to the plates that carry the composition. Tempo comes from
the same place and turns the orrery. None of it is required — with no app
running the director falls back to its own timer.

Everything with a position — blossoms, cranes, drips, gears — is placed on the
CPU and handed to the shader ready to draw, so the fragment program stays a
rasterizer rather than a simulation.

## Effects

- **Floating World** — the sheet, the bokashi wash, drifting fans, kumogata
  cloud bands, Fuji, a torii, three wave plates with claw-foam, ink drips, the
  shower, blossom, clockwork cranes, and the printer's seal.
- **Onden Watermill** — *Watermill at Onden* is in Thirty-Six Views of Mount
  Fuji, the same series as the Great Wave, so the wheel belongs to this picture
  as much as the sea does. Where Floating World is a landscape built from
  plates, this is a **machine**: there is one shaft, and everything else hangs
  off it. The wheel's angle drives the paddles, the water each bucket carries,
  the pit gear meshing at the hub, and — the part that matters musically —
  *when the splashes happen*. A bucket tips at the bottom of its travel and
  throws its water into the stream; nothing schedules that on a timer, so the
  rhythm you see is the wheel's own, and the wheel is locked to the tempo.

  It is an **overshot** wheel, which is what makes the cycle legible: the chute
  pours onto the buckets near the top, they carry the water down the near side,
  they dump it at the bottom. The gearing is here on purpose — a mill drives
  its machinery through a pit wheel and a pinion, so a turning gear is
  millwright's vocabulary rather than borrowed steampunk. Hokusai's turtles are
  on the bank, because he put them there.
- **Raijin's Drums** — the thunder god's ring of taiko, played as an
  instrument: a beat chooses the next drum and throws the arm at it, and the
  strike, the bolt and the lit storm follow from the arm arriving.
- **Night Parade** — Hyakki Yagyo as a procession lit only by the lanterns it
  carries; everything hangs off how far the line has walked.

## Tweakables

All four take `speed`, `reactivity`, `glitter` and `neon_gain` (how hot the
neon runs). Floating World and Onden Watermill also take `zoom`. Floating World
adds `layer_churn` (how readily the director re-cuts the plates; 0 freezes the
current picture); Onden Watermill adds `flow_gain` (how hard the chute runs).
Raijin's Drums and Night Parade read `glitter` and `neon_gain` once, at
activation.

## Changelog

- **0.4.3** — Night Parade no longer raises when it is drawn before its first
  update (audit 2026-11-26 P3-4; core always updates first, so nothing changes
  in normal running).

- **0.4.2** — No more wrap pops: Floating World's wind, Onden Watermill's
  current and wind, Night Parade's march and every print's shader clock ran
  through wraps (at 100, 64 or 600 s) that jumped the picture 1.3-13x a frame
  step, and the wind and march also jumped crossing zero when running
  backwards; they now run unwrapped and fold only after hours on air (audit
  2026-11-26 P2-9).
- **0.4.1** — Speed changes no longer jump the prints.  All four integrate
  their motion on the CPU and now declare `SPEED_TIME_BIAS` /
  `SPEED_TIME_SCALE` 1 / 0 so core's `apply_speed` leaves their clock alone
  (audit 2026-11-26 P2-1).
- **0.4.0** — Two more kinds of picture: an instrument, and a procession.

  *Raijin's Drums.* The thunder god's ring of taiko, treated as the percussion
  instrument the iconography already is. Nothing fires on a timer: a beat
  chooses the next drum and throws the arm at it, and the strike happens when
  the arm arrives — so the swing is sized from the tempo and lands *on* the
  beat because it was thrown a beat early. Everything after is one chain:
  arrival → head ripple → a bolt leaving that drum → the cloud lit from
  inside by it → the rain and the god lit by that same flash. Sizing the
  swing from a guessed BPM instead of the observed one meant every beat
  re-threw the arm before it could land: measured at three tempos, 220 beats
  and *zero* strikes, with the entire chain dead behind it. It now takes the
  interval from the beats actually arriving, and a beat that finds a swing
  still in flight lands it rather than restarting it — one strike per beat at
  every tempo tested.

  *Night Parade.* Hyakki Yagyo as a procession, where everything hangs off how
  far the line has walked — the place in the line gives each yokai its step,
  the step shakes the pole, the pole swings the lantern on a real damped
  pendulum, and the lantern is a *light*. The lanterns are the only light
  source, so the street is dark where the line has not reached, and the
  shadows are cast rather than drawn: a wall pixel's occluder is found by
  running the ray back from the lamp and testing that point against the same
  silhouette the yokai is drawn from, so a shadow leans when its own lantern
  swings and can never disagree with the thing casting it.

- **0.3.0** — adds **Onden Watermill**. Built as a mechanism rather than a
  scene: one shaft drives the paddles, the water in each bucket, the meshing
  pit gear and the timing of every splash, and the shaft is locked to the
  tempo, so a bucket tips on the beat instead of near it. Overshot, so the
  fill/carry/throw cycle is visible twelve times a revolution.

- **0.2.0** — the brass orrery is gone; fans took its place. Gears were generic
  steampunk shorthand rather than anything from this picture's own vocabulary,
  and they read as borrowed. Fans belong here twice over: uchiwa-e were a whole
  print *format*, made to be mounted on rigid paddle fans, and a folding sensu
  can do something a gear cannot — it opens and closes, so the low end now
  works the fans open instead of merely spinning them. Both kinds are drawn:
  a sensu as the sector between pivot and leaf with ribs and guard sticks, an
  uchiwa as a round leaf on a handle. They ride the shared wind like everything
  else, so they cross the sheet with the clouds and the blossom rather than
  hanging in place the way the gears did.

  (Hokusai's *Watermill at Onden* sits in the same series as the Great Wave, so
  a water wheel is equally canon here and is still on the table.)

- **0.1.0** — initial release: Floating World.
