# Spider-hero: a web-swinging hero and city made only with code

From our Shorts "Spider-Man 2 vs Claude" and "How I Made My Own Spider-Man Swing". Claude (Opus, in Claude Code) wrote both scripts. No 3D models, textures or skies were downloaded; everything is built from code.

## What you need
- Blender, free from blender.org (we used Blender 5.3)
- Any laptop. Ours has no graphics card (Intel i7, built-in graphics); it renders with EEVEE.
- To make your own version: Claude Code (needs a paid Claude plan)

## Files
- `city.py`: the sunny coastal city, palms, cars (step 1)
- `swing.py`: adds the hero, the web line and the 12-second camera move (step 2; it uses city.py, keep both in one folder)
- `ask1-city.txt`, `ask2-hero.txt`: the full asks we gave Claude, word for word

## Run it
```
blender -b --python swing.py -- --stills      # 4 test stills -> ./swing_stills/
blender -b --python swing.py -- --anim        # 360 frames (12 s, 30 fps) -> ./swing_frames/
```
Faster options we used: `--res 67` (720x1280) and `--samples 8`. Join the frames into a video with any editor or ffmpeg.

## Real numbers from our build
- Claude's first pass on the city script took about 74 minutes (logged); the hero script was added in a later pass.
- The 12 s render took about 72 minutes on our laptop (no graphics card), over 3 resumed runs.
- The ask says no white teardrop eyes; we changed the eyes later in a code edit (our own choice). Everything else is as Claude wrote it.

Inspired by Spider-Man: our own fan-made hero, not from any game or film. Not affiliated with Marvel, Sony or Insomniac.
