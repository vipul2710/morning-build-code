# Cursed jungle board game (Blender, code only)

Claude (Opus, in Claude Code) wrote `board.py` (2,851 lines) from the two asks in this folder. No downloaded models, textures, HDRIs or images: the board, carvings, pawns, dice, vines and leaves are all built from code. Claude also wrote the dice physics and picked the best of 160 simulated throws.

You need: free Blender 5.3 (blender.org). Any laptop works; ours has no graphics card (built-in Intel graphics, EEVEE).

    blender -b --python board.py -- --stills          4 stills -> ./stills/
    blender -b --python board.py -- --anim            360 frames (12 s) -> ./frames/
    options: --res N (percent)  --samples N

The full 12 s animation took about 87 minutes to render on our laptop.
Our own design, inspired by cursed jungle board games in adventure films; not affiliated with Sony Pictures or any studio.
