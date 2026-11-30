"""
swing.py - web-swinging hero shot built on top of city.py (Blender 5.3, EEVEE). Everything is code:
no downloaded models, textures or HDRIs. city.py is loaded unchanged (its own build()/render() calls are
skipped) and its city, materials, sky, cars and police chase are reused.

  blender -b --python swing.py -- --stills        4 portrait stills (1080x1920) -> ./swing_stills/
  blender -b --python swing.py -- --anim          12 s @ 30 fps PNG frames      -> ./swing_frames/

Options (after --):
  --quick          30% resolution, 8 samples
  --samples N      EEVEE samples (default 32 stills / 16 anim)
  --res PCT        resolution percentage
  --frames A-B     frame range for --anim (default 1-360)
  --step N         render every Nth frame of the range (previews)
  --only 1,3       render only some of the 4 stills
  --out DIR        output folder override
  --posetest       render the hero alone in each pose (rig check), no city
  --build-only     build and save swing_built.blend, no render

The hero is our own design: red / dark-blue suit with angular panel lines, a stylised comet chest
emblem in a diamond, big white teardrop eye lenses and silver wrist launchers.
"""
import bpy, math, random, sys, os, time
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
CITY = os.path.join(HERE, 'city.py')
_src = open(CITY, encoding='utf-8').read()
_cut = _src.index("\nbuild()\nif '--build-only'")
C = {'__file__': CITY, '__name__': 'city_lib'}
exec(compile(_src[:_cut], CITY, 'exec'), C)          # city.py minus its build()/render() calls

T_START = C['T_START']
argv = C['argv']
arg_val = C['arg_val']
MB, NT, newmat, link, M = C['MB'], C['NT'], C['newmat'], C['link'], C['M']
ss, lerp, clamp, spline = C['ss'], C['lerp'], C['clamp'], C['spline']
scene = C['scene']
prefs = C['prefs']
pi = math.pi
rad = math.radians
FPS, FRAMES = 30, 360
MODE = 'posetest' if '--posetest' in argv else ('anim' if '--anim' in argv else 'stills')
QUICK = '--quick' in argv

# golden hour -> night happens during the release + flip (7-10 s)
C['T0'], C['T1'] = 214, 290
T0, T1 = C['T0'], C['T1']
FL = 224                       # release frame of the third swing (start of the flip flight)
STILLS = [(70, 'swing1_golden_midswing'), (146, 'swing2_orbit_glass'),
          (248, 'swing3_flip_dusk'), (345, 'swing4_rooftop_night')]
RNG = random.Random(4242)


def log(*a):
    print('[swing %6.1fs]' % (time.time() - T_START), *a, flush=True)


def V(*a):
    return Vector(a)


# ================================================================== HERO: skeleton
SIDES = (('L', 1.0), ('R', -1.0))


def bone_table():
    T = {}
    T['hips'] = ((0, 0, 0.95), (0, 0, 1.08), None)
    T['spine'] = ((0, 0, 1.08), (0, 0, 1.27), 'hips')
    T['chest'] = ((0, 0, 1.27), (0, 0, 1.50), 'spine')
    T['neck'] = ((0, 0, 1.50), (0, -0.005, 1.61), 'chest')
    T['head'] = ((0, -0.005, 1.61), (0, -0.005, 1.83), 'neck')
    for s, g in SIDES:
        T['clav.' + s] = ((g * 0.05, 0, 1.45), (g * 0.18, 0, 1.465), 'chest')
        T['upperarm.' + s] = ((g * 0.19, 0, 1.46), (g * 0.485, 0.0, 1.46), 'clav.' + s)
        T['forearm.' + s] = ((g * 0.485, 0, 1.46), (g * 0.745, 0, 1.46), 'upperarm.' + s)
        T['hand.' + s] = ((g * 0.745, 0, 1.46), (g * 0.93, 0, 1.46), 'forearm.' + s)
        T['thigh.' + s] = ((g * 0.098, 0, 0.95), (g * 0.105, 0, 0.52), 'hips')
        T['shin.' + s] = ((g * 0.105, 0, 0.52), (g * 0.108, 0.012, 0.095), 'thigh.' + s)
        T['foot.' + s] = ((g * 0.108, 0.012, 0.095), (g * 0.115, -0.15, 0.025), 'shin.' + s)
    return T


BT = bone_table()
ORDER = ['hips', 'spine', 'chest', 'neck', 'head']
for _s, _g in SIDES:
    ORDER += ['clav.' + _s, 'upperarm.' + _s, 'forearm.' + _s, 'hand.' + _s]
for _s, _g in SIDES:
    ORDER += ['thigh.' + _s, 'shin.' + _s, 'foot.' + _s]
PARENT = {b: BT[b][2] for b in BT}
CHILDREN = {b: [c for c in ORDER if PARENT[c] == b] for b in ORDER}
CHAIN_CHILD = {}
for _s, _g in SIDES:
    CHAIN_CHILD['upperarm.' + _s] = 'forearm.' + _s
    CHAIN_CHILD['thigh.' + _s] = 'shin.' + _s
HEAD = {b: V(*BT[b][0]) for b in BT}
TAIL = {b: V(*BT[b][1]) for b in BT}
BDIR = {b: (TAIL[b] - HEAD[b]).normalized() for b in BT}
BLEND_W = {'spine': 0.06, 'chest': 0.07, 'neck': 0.03, 'head': 0.025, 'clav': 0.05, 'upperarm': 0.06,
           'forearm': 0.045, 'hand': 0.02, 'thigh': 0.075, 'shin': 0.05, 'foot': 0.03}


def kind(b):
    return b.split('.')[0]


def side_of(b):
    return 1.0 if b.endswith('.L') else -1.0 if b.endswith('.R') else 0.0


def mirror_name(b):
    return b[:-2] + '.R' if b.endswith('.L') else b[:-2] + '.L' if b.endswith('.R') else b


# ================================================================== HERO: sculpted body from primitives
def frame_for(d, ref):
    d = d.normalized()
    u = ref - d * ref.dot(d)
    if u.length < 1e-6:
        u = d.orthogonal()
    u.normalize()
    return d, u, d.cross(u)


def se(c, p):
    e = 2.0 / p
    return math.copysign(abs(c) ** e, c)


def loft(mb, rings, segs, poles=None):
    """rings: (center, u, w, ru, rw, p); u, w, axis right-handed. poles: (start, end) points or None."""
    base = len(mb.v)
    for c, u, w, ru, rw, p in rings:
        for k in range(segs):
            a = 2 * pi * k / segs
            mb.v.append(tuple(c + u * (se(math.cos(a), p) * ru) + w * (se(math.sin(a), p) * rw)))
    n = len(rings)
    for i in range(n - 1):
        for k in range(segs):
            k2 = (k + 1) % segs
            mb.face([base + i * segs + k, base + i * segs + k2, base + (i + 1) * segs + k2, base + (i + 1) * segs + k])
    if poles:
        p0 = mb.addv(poles[0]); p1 = mb.addv(poles[1])
        last = base + (n - 1) * segs
        for k in range(segs):
            k2 = (k + 1) % segs
            mb.face([base + k2, base + k, p0])
            mb.face([last + k, last + k2, p1])


def limb(mb, a, b, prof, ref, segs=22, n=16, p=2.0):
    """Tapered tube a->b with domed ends. prof rows: (t, ru, rw[, du, dw])."""
    a = Vector(a); b = Vector(b)
    d, u, w = frame_for(b - a, Vector(ref))
    L = (b - a).length
    col = lambda j, t: spline([(r[0], r[j] if len(r) > j else 0.0) for r in prof], t)
    def ring(t, scale=1.0, off=0.0):
        ru, rw, du, dw = col(1, t), col(2, t), col(3, t), col(4, t)
        return (a + d * (t * L + off) + u * du + w * dw, u, w, ru * scale, rw * scale, p)
    rings = []
    r0 = min(col(1, 0), col(2, 0)); r1 = min(col(1, 1), col(2, 1))
    for th in (78, 60, 38, 15):
        rings.append(ring(0.0, math.cos(rad(th)), -r0 * math.sin(rad(th))))
    for i in range(n + 1):
        rings.append(ring(i / n))
    for th in (15, 38, 60, 78):
        rings.append(ring(1.0, math.cos(rad(th)), r1 * math.sin(rad(th))))
    loft(mb, rings, segs, (a - d * r0, b + d * r1))


def ellipsoid(mb, c, r, rot=None, segs=22, nr=14, p=2.0):
    c = Vector(c)
    R = rot if rot is not None else Matrix.Identity(3)
    u, w, d = R.col[0].copy(), R.col[1].copy(), R.col[2].copy()
    rings = []
    for i in range(1, nr):
        th = pi * i / nr
        z = -math.cos(th); s = math.sin(th)
        sz = se(z, p) if p != 2.0 else z
        ss_ = abs(math.sin(th)) ** (2.0 / p)
        rings.append((c + d * (sz * r[2]), u, w, r[0] * ss_, r[1] * ss_, p))
    loft(mb, rings, segs, (c - d * r[2], c + d * r[2]))


def mirror_mb(mb):
    out = MB()
    out.v = [(-x, y, z) for (x, y, z) in mb.v]
    out.f = [list(reversed(f)) for f in mb.f]
    out.mi = list(mb.mi); out.uv = [list(reversed(u)) for u in mb.uv]
    return out


def torso_bone(p):
    return 'hips' if p.z < 1.08 else 'spine' if p.z < 1.27 else 'chest'


def skin_parts():
    """Return [(MB, bone_fn)] in rest pose (T-pose, facing -Y, hero's left = +X)."""
    parts = []
    # --- torso: superelliptic lofted rings (z, y-centre, half-width, half-depth)
    TOR = [(0.875, 0.004, 0.095, 0.072), (0.91, 0.006, 0.150, 0.100), (0.95, 0.006, 0.167, 0.108),
           (1.00, 0.004, 0.166, 0.107), (1.05, 0.0, 0.153, 0.101), (1.10, -0.004, 0.140, 0.097),
           (1.16, -0.008, 0.146, 0.100), (1.23, -0.012, 0.162, 0.108), (1.30, -0.015, 0.180, 0.116),
           (1.37, -0.015, 0.192, 0.119), (1.43, -0.010, 0.196, 0.111), (1.48, 0.0, 0.172, 0.097),
           (1.52, 0.008, 0.118, 0.078), (1.555, 0.012, 0.068, 0.060)]
    mb = MB(); rings = []
    z = TOR[0][0]
    while z <= TOR[-1][0] + 1e-6:
        yc = spline([(r[0], r[1]) for r in TOR], z)
        hx = spline([(r[0], r[2]) for r in TOR], z)
        hy = spline([(r[0], r[3]) for r in TOR], z)
        rings.append((V(0, yc, z), V(1, 0, 0), V(0, 1, 0), hx, hy, 2.35))
        z += 0.0175
    loft(mb, rings, 32, (V(0, 0.004, 0.862), V(0, 0.012, 1.575)))
    parts.append((mb, torso_bone))
    # abdomen block (subtle six-pack mass, panel lines come from the shader)
    mb = MB(); ellipsoid(mb, (0, -0.072, 1.165), (0.082, 0.040, 0.105)); parts.append((mb, torso_bone))
    # neck
    mb = MB(); limb(mb, (0, 0.006, 1.47), (0, -0.002, 1.668), [(0, 0.061, 0.060), (0.5, 0.055, 0.056), (1, 0.054, 0.055)], (1, 0, 0))
    parts.append((mb, lambda p: 'neck'))
    L = []      # left-side parts, mirrored afterwards
    # pecs
    mb = MB(); ellipsoid(mb, (0.074, -0.082, 1.372), (0.083, 0.042, 0.063), Matrix.Rotation(rad(-14), 3, 'Y'))
    L.append((mb, lambda p: 'chest'))
    # lats
    mb = MB(); ellipsoid(mb, (0.125, 0.034, 1.315), (0.068, 0.064, 0.125), Matrix.Rotation(rad(12), 3, 'Y'))
    L.append((mb, lambda p: 'chest'))
    # trapezius
    mb = MB(); ellipsoid(mb, (0.078, 0.024, 1.492), (0.088, 0.055, 0.046), Matrix.Rotation(rad(-16), 3, 'Y'))
    L.append((mb, lambda p: 'chest'))
    # glutes
    mb = MB(); ellipsoid(mb, (0.068, 0.060, 0.925), (0.084, 0.064, 0.085)); L.append((mb, lambda p: 'thigh.L'))
    # deltoid
    mb = MB(); ellipsoid(mb, (0.196, 0.0, 1.468), (0.080, 0.074, 0.072)); L.append((mb, lambda p: 'upperarm.L'))
    # upper arm (u = up, w = d x u = forward(-Y) for the left arm)
    mb = MB(); limb(mb, (0.17, 0, 1.46), (0.49, 0, 1.46),
                    [(0, 0.058, 0.057), (0.35, 0.053, 0.052, 0.002, 0.004), (0.55, 0.049, 0.050, 0.0, 0.006),
                     (0.85, 0.042, 0.043, 0.0, 0.002), (1.0, 0.040, 0.041)], (0, 0, 1))
    L.append((mb, lambda p: 'upperarm.L'))
    mb = MB(); ellipsoid(mb, (0.485, 0.003, 1.46), (0.043, 0.043, 0.043))
    L.append((mb, lambda p: 'upperarm.L' if p.x < 0.485 else 'forearm.L'))
    mb = MB(); limb(mb, (0.47, 0, 1.46), (0.752, 0, 1.46),
                    [(0, 0.043, 0.045), (0.2, 0.048, 0.047, 0.003, 0.0), (0.6, 0.037, 0.036), (1.0, 0.025, 0.031)], (0, 0, 1))
    L.append((mb, lambda p: 'forearm.L'))
    # thigh (u = forward, w = inward)
    mb = MB(); limb(mb, (0.098, 0, 0.99), (0.106, 0, 0.50),
                    [(0, 0.092, 0.092), (0.2, 0.088, 0.088, 0.008, 0.002), (0.5, 0.074, 0.071, 0.006, 0.0),
                     (0.8, 0.058, 0.056), (1.0, 0.052, 0.050)], (0, -1, 0))
    L.append((mb, lambda p: 'thigh.L'))
    mb = MB(); ellipsoid(mb, (0.106, -0.010, 0.52), (0.050, 0.051, 0.056))
    L.append((mb, lambda p: 'thigh.L' if p.z > 0.52 else 'shin.L'))
    mb = MB(); limb(mb, (0.106, 0, 0.54), (0.108, 0.012, 0.085),
                    [(0, 0.050, 0.050), (0.25, 0.058, 0.050, -0.012, 0.0), (0.5, 0.050, 0.044, -0.008, 0.0),
                     (0.8, 0.037, 0.035), (1.0, 0.034, 0.032)], (0, -1, 0))
    L.append((mb, lambda p: 'shin.L'))
    # boot
    mb = MB(); ellipsoid(mb, (0.110, -0.048, 0.043), (0.041, 0.112, 0.043), p=3.0); L.append((mb, lambda p: 'foot.L'))
    mb = MB(); ellipsoid(mb, (0.108, 0.020, 0.056), (0.037, 0.042, 0.048)); L.append((mb, lambda p: 'foot.L'))
    for mb, fn in L:
        parts.append((mb, fn))
        parts.append((mirror_mb(mb), (lambda f: (lambda p: mirror_name(f(V(-p.x, p.y, p.z)))))(fn)))
    return parts


def head_mb():
    """Full-face mask head: deformed sphere with jaw, brow and a hint of a nose ridge."""
    mb = MB(); c = V(0, -0.012, 1.705)
    NR, NS = 30, 40
    rings = []
    for i in range(1, NR):
        th = pi * i / NR
        nz = -math.cos(th); s = math.sin(th)
        rings.append((nz, s))
    base = len(mb.v)
    for nz, s in rings:
        for k in range(NS):
            a = 2 * pi * k / NS
            nx = s * math.sin(a); ny = -s * math.cos(a)        # k=0 points to the face (-Y)
            x, y, z = nx * 0.080, ny * 0.100, nz * 0.118
            if nz < 0:
                x *= 1 - 0.30 * (-nz) ** 1.6
                if ny < 0:
                    y *= 1 - 0.12 * (-nz)
            if ny > 0 and nz > -0.2:
                y *= 1.05
            if ny < -0.55:
                y *= 0.965
            if ny < 0:
                y -= 0.007 * math.exp(-((nz - 0.24) / 0.09) ** 2) * (-ny)       # brow
                y -= 0.010 * math.exp(-(nx / 0.10) ** 2 - ((nz + 0.04) / 0.16) ** 2) * max(0, -ny) ** 4  # nose ridge
            mb.v.append(tuple(c + V(x, y, z)))
    n = len(rings)
    for i in range(n - 1):
        for k in range(NS):
            k2 = (k + 1) % NS
            mb.face([base + i * NS + k, base + i * NS + k2, base + (i + 1) * NS + k2, base + (i + 1) * NS + k])
    bot = mb.addv(c + V(0, 0, -0.118 * 0.98)); top = mb.addv(c + V(0, 0, 0.118 * 1.0))
    last = base + (n - 1) * NS
    for k in range(NS):
        k2 = (k + 1) % NS
        mb.face([base + k2, base + k, bot])
        mb.face([last + k, last + k2, top])
    return mb


def hand_parts_L():
    """Gloved hand in a loose grip (fingers curled toward the palm), left side, plus launcher."""
    hand = MB()
    ellipsoid(hand, (0.800, 0.0, 1.462), (0.058, 0.044, 0.021), p=2.6)
    ellipsoid(hand, (0.838, 0.0, 1.466), (0.016, 0.046, 0.019))          # knuckle ridge
    fingers = [(-0.027, [0.040, 0.025, 0.021], 0.0098), (-0.009, [0.044, 0.028, 0.022], 0.0102),
               (0.009, [0.041, 0.026, 0.021], 0.0098), (0.026, [0.033, 0.021, 0.018], 0.0088)]
    for y, lens, r in fingers:
        p = V(0.842, y, 1.464); ang = 0.0
        for k, (ln, da) in enumerate(zip(lens, (30, 55, 45))):
            ang += rad(da)
            d = V(math.cos(ang), 0, -math.sin(ang))
            q = p + d * ln
            limb(hand, p, q, [(0, r * (1 - 0.06 * k), r * (1 - 0.06 * k)), (1, r * (0.94 - 0.06 * k), r * (0.94 - 0.06 * k))],
                 (0, 0, 1), segs=10, n=3)
            p = q
    p = V(0.772, -0.035, 1.452)
    for d, ln, r in ((V(0.5, -0.55, -0.6), 0.038, 0.0115), (V(0.75, -0.1, -0.65), 0.032, 0.0105)):
        q = p + d.normalized() * ln
        limb(hand, p, q, [(0, r, r), (1, r * 0.92, r * 0.92)], (0, 0, 1), segs=10, n=3)
        p = q
    launcher = MB()
    limb(launcher, (0.686, 0, 1.46), (0.742, 0, 1.46), [(0, 0.031, 0.039), (1, 0.030, 0.038)], (0, 0, 1), segs=24, n=4, p=2.8)
    for xr in (0.697, 0.731):
        limb(launcher, (xr - 0.004, 0, 1.46), (xr + 0.004, 0, 1.46), [(0, 0.034, 0.042), (1, 0.034, 0.042)], (0, 0, 1), segs=24, n=1, p=2.8)
    launcher.obox((0.722, 0.0, 1.426), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.020, 0.012, 0.008, 0)      # nozzle block
    launcher.cyl((0.742, 0.0, 1.425), (1, 0, 0), 0.0045, 0.008, 10, 0)                                # nozzle
    lamp = MB()
    lamp.obox((0.714, 0.0, 1.4915), (1, 0, 0), (0, 1, 0), (0, 0, 1), 0.009, 0.004, 0.0025, 0)       # amber status light
    return hand, launcher, lamp


# ================================================================== HERO: materials
def mat_suit():
    m, t = newmat('HeroSuit')
    rp = t.n('ShaderNodeAttribute', attribute_name='rest').outputs['Vector']
    X, Y, Z = t.xyz(rp)
    ax = t.m('ABSOLUTE', X)
    ab = lambda v: t.m('ABSOLUTE', v)
    W = 0.0021
    near = lambda g, k=1.0: t.lt(ab(g), W * k)
    # regions
    torso = t.mul(t.lt(ax, 0.215), t.band(Z, 0.90, 1.585))
    arm = t.mul(t.gt(ax, 0.215), t.gt(Z, 1.2))
    leg = t.mul(t.lt(Z, 0.90), t.lt(ax, 0.25))
    head = t.mul(t.gt(Z, 1.585), t.lt(ax, 0.13))
    # torso: V chest plate with blue side wedges
    g_chest = t.sub(Z, t.add(1.10, t.mul(ax, 1.55)))
    g_side = t.sub(ax, t.add(0.150, t.mul(t.sub(Z, 1.30), 0.25)))
    side = t.mul(t.gt(g_side, 0.0), t.lt(Z, 1.47))
    red_t = t.mul(t.gt(g_chest, 0.0), t.sub(1.0, side))
    seam_t = t.mx(t.mx(near(g_chest, 1.84), t.mul(near(g_side, 1.03), t.lt(Z, 1.47))),
                  t.mx(near(t.sub(Z, 1.035)), near(t.sub(Z, 0.905))))
    abs_l = t.mul(t.mul(t.lt(ax, 0.07), t.lt(Y, -0.04)), t.mx(near(t.sub(Z, 1.17)), near(t.sub(Z, 1.235))))
    ctr = t.mul(t.mul(near(X, 0.6), t.band(Z, 1.04, 1.30)), t.lt(Y, -0.04))
    seam_t = t.mx(seam_t, t.mx(abs_l, ctr))
    # arms: red top/outer half (slanted split) + angular gauntlet
    g_arm = t.sub(t.add(Z, t.mul(t.sub(ax, 0.2), 0.10)), 1.463)
    g_cuff = t.sub(t.add(ax, t.mul(t.sub(Z, 1.46), 0.6)), 0.655)
    red_a = t.mx(t.gt(g_arm, 0.0), t.gt(g_cuff, 0.0))
    seam_a = t.mx(t.mul(near(g_arm), t.lt(g_cuff, 0.0)), near(g_cuff, 1.17))
    # legs: outer thigh panel, knee diamond, boots
    g_th = t.sub(ax, t.add(0.128, t.mul(t.sub(Z, 0.55), 0.10)))
    red_th = t.mul(t.gt(g_th, 0.0), t.gt(Z, 0.50))
    g_boot = t.sub(t.sub(0.37, t.mul(Y, 0.35)), Z)
    kd = t.add(ab(t.sub(Z, 0.525)), t.mul(ab(t.sub(ax, 0.105)), 1.2))
    red_k = t.mul(t.lt(kd, 0.034), t.lt(Y, -0.025))
    red_l = t.mx(t.mx(red_th, t.gt(g_boot, 0.0)), red_k)
    seam_l = t.mx(t.mx(t.mul(near(g_th), t.gt(Z, 0.50)), near(g_boot, 1.06)),
                  t.mul(near(t.sub(kd, 0.034), 1.3), t.lt(Y, -0.025)))
    # mask: red face and crown, blue lower back of the head, blue visor band around the eye slits
    g_mask = t.sub(t.sub(Y, -0.035), t.mul(t.sub(Z, 1.70), 0.9))
    red_h = t.lt(g_mask, 0.0)
    # big white teardrop eye lenses with a black outline (owner's choice): pointed low at the nose, round high at the temple
    front = t.lt(Y, -0.03)
    def tear(x0, span, k, pad):
        u = t.m('DIVIDE', t.sub(ax, x0), span)
        zc = t.add(1.716, t.mul(t.sub(ax, 0.010), 0.30))
        dz = ab(t.sub(Z, zc))
        w = t.m('SQRT', t.m('MAXIMUM', t.mul(u, t.sub(1.0, u)), 0.0))
        hh = t.add(t.mul(t.mul(w, k), t.add(0.05, t.mul(u, 0.95))), pad)
        return t.mul(t.mul(t.lt(dz, hh), t.band(u, 0.0, 1.0)), t.mul(front, head))
    lens = tear(0.010, 0.058, 0.060, 0.0)
    ring = t.m('MINIMUM', t.mul(tear(0.004, 0.070, 0.062, 0.0035), t.sub(1.0, lens)), 1.0)
    seam_h = near(g_mask, 1.35)
    red = t.add(t.add(t.mul(torso, red_t), t.mul(arm, red_a)), t.add(t.mul(leg, red_l), t.mul(head, red_h)))
    seam = t.add(t.add(t.mul(torso, seam_t), t.mul(arm, seam_a)), t.add(t.mul(leg, seam_l), t.mul(head, seam_h)))
    seam = t.m('MINIMUM', seam, 1.0)
    # comet emblem in a blue diamond
    ex = X; ez = t.sub(Z, 1.385)
    fr = t.mul(t.lt(Y, -0.05), torso)
    dd = t.add(t.m('DIVIDE', ab(ex), 0.052), t.m('DIVIDE', ab(ez), 0.040))
    diamond = t.mul(t.lt(dd, 1.0), fr)
    rim = t.mul(t.band(dd, 0.90, 1.0), fr)
    hx_ = t.sub(ex, 0.017); hz_ = t.sub(ez, 0.008)
    hd = t.m('SQRT', t.add(t.mul(hx_, hx_), t.mul(hz_, hz_)))
    chead = t.lt(hd, 0.0125)
    tt = t.add(t.mul(hx_, -0.954), t.mul(hz_, -0.301))             # along the tail
    tp = ab(t.sub(t.mul(hx_, -0.301), t.mul(hz_, -0.954)))          # across the tail
    tail = t.mul(t.band(tt, 0.0, 0.050), t.lt(tp, t.mul(0.0105, t.sub(1.0, t.m('DIVIDE', tt, 0.050)))))
    comet = t.mul(t.mx(chead, tail), diamond)
    core = t.mul(t.lt(hd, 0.0062), diamond)
    metal = t.m('MINIMUM', t.add(comet, rim), 1.0)
    # fabric: micro weave + slow mottling
    f = 2 * pi * 190.0
    w1 = t.m('SINE', t.mul(t.add(X, t.mul(Y, 0.7)), f))
    w2 = t.m('SINE', t.mul(t.sub(Z, t.mul(Y, 0.7)), f))
    weave = t.mul(w1, w2)
    mott = t.noise(rp, 9.0, 4, 0.55).outputs[0]
    tone = t.add(0.88, t.mul(mott, 0.22))
    RED = (0.30, 0.008, 0.006); BLUE = (0.008, 0.013, 0.046)
    col = t.mixc(t.m('MINIMUM', red, 1.0), BLUE, RED)
    col = t.mixc(1.0, col, t.comb(tone, tone, tone), 'MULTIPLY')
    col = t.mixc(diamond, col, (0.004, 0.006, 0.02))
    col = t.mixc(ring, col, (0.003, 0.003, 0.004))
    col = t.mixc(lens, col, (0.86, 0.88, 0.90))
    col = t.mixc(seam, col, (0.004, 0.004, 0.006))
    col = t.mixc(metal, col, (0.82, 0.82, 0.85))
    rough = t.mixf(t.m('MINIMUM', red, 1.0), 0.62, 0.42)
    rough = t.mixf(metal, rough, 0.22)
    rough = t.mixf(lens, rough, 0.12)
    h = t.add(t.mul(t.sub(0.0, seam), 1.0), t.add(t.mul(weave, 0.06), t.mul(mott, 0.15)))
    nrm = t.bump(h, 0.35, 0.0016)
    emis = t.add(t.mul(lens, 0.9), t.mul(core, 4.0))
    ecol = t.mixc(lens, (1.0, 0.30, 0.015), (0.92, 0.95, 1.0))
    b = t.bsdf(col, rough, metal, normal=nrm, emit=ecol, emit_str=emis, spec=0.38, sheen=0.3,
               coat=t.mul(t.m('MINIMUM', red, 1.0), 0.08), coat_rough=0.3)
    t.s(b.inputs['Sheen Roughness'], 0.4)
    t.s(b.inputs['Sheen Tint'], col)
    t.out(b)
    return m


def mat_web():
    m, t = newmat('WebLine')
    e = t.n('ShaderNodeEmission', i={'Color': (0.92, 0.96, 1.0), 'Strength': 9.0})
    t.out(e)
    return m


def mat_streak():
    m, t = newmat('WindStreak')
    uv = t.n('ShaderNodeTexCoord').outputs['UV']
    U, Vv, _ = t.xyz(uv)
    fade = t.mul(t.m('SINE', t.mul(U, pi)), 1.0)
    e = t.n('ShaderNodeEmission', i={'Color': (0.9, 0.93, 1.0), 'Strength': 1.6})
    tr = t.n('ShaderNodeBsdfTransparent')
    mx = t.n('ShaderNodeMixShader')
    t.s(mx.inputs[0], t.mul(fade, 0.30)); t.s(mx.inputs[1], tr); t.s(mx.inputs[2], e)
    t.out(mx)
    m.surface_render_method = 'BLENDED'
    return m


# ================================================================== HERO: assembly (mesh, weights, armature)
def remesh(V_, F_, voxel):
    me = bpy.data.meshes.new('skin_src'); me.from_pydata(V_, [], F_)
    ob = link(bpy.data.objects.new('skin_src', me))
    rm = ob.modifiers.new('rm', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = voxel; rm.adaptivity = 0.0
    sm = ob.modifiers.new('sm', 'SMOOTH'); sm.factor = 0.6; sm.iterations = 4
    dg = bpy.context.evaluated_depsgraph_get()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    return new


def smooth01(e0, e1, x):
    return ss(e0, e1, x)


def joint_weights(v, home):
    w = {home: 1.0}
    p = PARENT[home]
    if p is not None:
        W_ = BLEND_W[kind(home)]
        s = (v - HEAD[home]).dot(BDIR[home])
        t = smooth01(-W_, W_, s)
        if t < 1.0:
            w = {home: t, p: 1.0 - t}
    take = 0.0
    add = {}
    for c in CHILDREN[home]:
        g = 1.0
        sc = side_of(c)
        if sc != 0.0 and side_of(home) == 0.0:
            g = smooth01(0.0, 0.045, sc * v.x)
        if kind(c) == 'clav':
            g *= smooth01(1.30, 1.40, v.z)
        if kind(c) == 'neck':
            g *= 1.0 - smooth01(0.06, 0.10, abs(v.x))
        W_ = BLEND_W[kind(c)]
        s = (v - HEAD[c]).dot(BDIR[c])
        t = smooth01(-W_, W_, s) * g
        if t > 0.0:
            add[c] = t
    tot = sum(add.values())
    if tot > 0:
        scale = min(1.0, 1.0 / tot) if tot > 1.0 else 1.0
        hw = w[home]
        for c, t in add.items():
            w[c] = w.get(c, 0.0) + hw * t * scale
        w[home] = hw * max(0.0, 1.0 - tot * scale)
    s_ = sum(w.values())
    return {b: x / s_ for b, x in w.items() if x / s_ > 0.004}


def set_rest_attr(me):
    co = [0.0] * (len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    a = me.attributes.new('rest', 'FLOAT_VECTOR', 'POINT')
    a.data.foreach_set('vector', co)


def build_hero():
    t0 = time.time()
    M['suit'] = mat_suit()
    M['silver'] = C['mat_simple']('LauncherSilver', (0.80, 0.80, 0.83), 0.2, 1.0)
    M['amber'] = C['mat_emit']('LauncherAmber', (1.0, 0.45, 0.05), 8.0, 8.0)
    # armature
    ad = bpy.data.armatures.new('HeroRig')
    rig = link(bpy.data.objects.new('HeroRig', ad))
    rig.show_in_front = True
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for b in ORDER:
        eb = ad.edit_bones.new(b)
        eb.head = HEAD[b]; eb.tail = TAIL[b]; eb.roll = 0.0
    for b in ORDER:
        if PARENT[b]:
            ad.edit_bones[b].parent = ad.edit_bones[PARENT[b]]
    bpy.ops.object.mode_set(mode='OBJECT')
    rig.rotation_mode = 'QUATERNION'
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    # skin: union of primitives -> voxel remesh -> smoothed single watertight surface
    parts = skin_parts()
    Vs, Fs, fpart = [], [], []
    for i, (mb, fn) in enumerate(parts):
        off = len(Vs); Vs += mb.v
        for f in mb.f:
            Fs.append([k + off for k in f]); fpart.append(i)
    me = remesh(Vs, Fs, 0.0075 if not QUICK else 0.011)
    bvh = BVHTree.FromPolygons(Vs, Fs)
    body = link(bpy.data.objects.new('HeroBody', me))
    body.parent = rig
    me.materials.append(M['suit'])
    me.shade_smooth()
    set_rest_attr(me)
    groups = {b: body.vertex_groups.new(name=b) for b in ORDER}
    co = [v.co.copy() for v in me.vertices]
    for i, v in enumerate(co):
        loc, nrm, idx, dist = bvh.find_nearest(v)
        home = parts[fpart[idx]][1](v)
        for b, w in joint_weights(v, home).items():
            groups[b].add([i], w, 'REPLACE')
    md = body.modifiers.new('rig', 'ARMATURE'); md.object = rig; md.use_deform_preserve_volume = True
    # rigid parts: head/mask, gloved hands, launchers
    pm = MB(); groups_r = []
    def addp(mb, bone, mat):
        off = len(pm.v); pm.v += mb.v
        for f in mb.f:
            pm.face([k + off for k in f], mat)
        groups_r.append((bone, range(off, len(pm.v))))
    addp(head_mb(), 'head', 0)
    hand, launcher, lamp = hand_parts_L()
    for s, g in SIDES:
        mir = (lambda x: x) if g > 0 else mirror_mb
        addp(mir(hand), 'hand.' + s, 0)
        addp(mir(launcher), 'forearm.' + s, 1)
        addp(mir(lamp), 'forearm.' + s, 2)
    parts_ob = pm.obj('HeroParts', [M['suit'], M['silver'], M['amber']], smooth=True, sharp=50)
    parts_ob.parent = rig
    set_rest_attr(parts_ob.data)
    for b, rng in groups_r:
        vg = parts_ob.vertex_groups.get(b) or parts_ob.vertex_groups.new(name=b)
        vg.add(list(rng), 1.0, 'REPLACE')
    md = parts_ob.modifiers.new('rig', 'ARMATURE'); md.object = rig
    log('hero built: %d skin verts, %d part verts (%.1f s)' % (len(me.vertices), len(pm.v), time.time() - t0))
    return Rig(rig)


class Rig:
    def __init__(self, ob):
        self.ob = ob
        bones = ob.data.bones
        self.rest = {b: bones[b].matrix_local.copy() for b in ORDER}
        self.rest_inv = {b: m.inverted() for b, m in self.rest.items()}
        self.rel = {b: (self.rest_inv[PARENT[b]] @ self.rest[b]) if PARENT[b] else self.rest[b] for b in ORDER}
        self.length = {b: bones[b].length for b in ORDER}
        self.prevq = {}

    def solve(self, dirs, twist=None, ik=None):
        twist = twist or {}; ik = ik or {}
        dirs = dict(dirs)
        Mx = {}; basis = {}
        for b in ORDER:
            p = PARENT[b]
            Mi = (Mx[p] @ self.rel[b]) if p else self.rel[b].copy()
            if b in ik:
                tgt, pole, wgt = ik[b]
                ch = CHAIN_CHILD[b]
                S = Mi.translation.copy()
                a, c = self.length[b], self.length[ch]
                if isinstance(tgt, tuple) and tgt[0] == 'aim':
                    tgt = S + (tgt[1] - S).normalized() * (a + c) * 0.955
                dv = tgt - S; d = dv.length; dn = dv.normalized()
                d = max(abs(a - c) + 1e-3, min(d, (a + c) * 0.9995))
                cosA = clamp((a * a + d * d - c * c) / (2 * a * d), -1.0, 1.0)
                pp = pole - dn * pole.dot(dn)
                pp = pp.normalized() if pp.length > 1e-6 else dn.orthogonal().normalized()
                up = dn * cosA + pp * math.sqrt(max(0.0, 1 - cosA * cosA))
                elbow = S + up * a
                lo = (S + dn * d - elbow).normalized()
                for bb, nd in ((b, up), (ch, lo)):
                    od = dirs.get(bb)
                    dirs[bb] = nd if od is None or wgt >= 1.0 else (od.normalized().lerp(nd, wgt)).normalized()
                hand = 'hand.' + b[-1] if kind(b) == 'upperarm' else None
                if hand and hand in dirs and wgt > 0:
                    dirs[hand] = dirs[hand].normalized().lerp(dirs[ch], wgt).normalized()
            dv = dirs.get(b)
            R3i = Mi.to_3x3()
            if dv is None:
                Mb = Mi
            else:
                d0 = R3i.col[1].normalized()
                q = d0.rotation_difference(dv.normalized())
                R3 = q.to_matrix() @ R3i
                tw = twist.get(b, 0.0)
                if tw:
                    R3 = R3 @ Matrix.Rotation(tw, 3, 'Y')
                Mb = Matrix.Translation(Mi.translation) @ R3.to_4x4()
            Mx[b] = Mb
            basis[b] = (Mi.inverted() @ Mb).to_quaternion()
        return Mx, basis

    def point(self, Mx, b, p_rest):
        return Mx[b] @ (self.rest_inv[b] @ Vector(p_rest))

    def key(self, basis, f):
        for b in ORDER:
            q = basis[b]
            pq = self.prevq.get(b)
            if pq is not None and pq.dot(q) < 0:
                q = -q
            self.prevq[b] = q
            pb = self.ob.pose.bones[b]
            pb.rotation_quaternion = q
            pb.keyframe_insert('rotation_quaternion', frame=f)


# ================================================================== POSES (armature space: hero faces -Y, left = +X)
def n3(x, y, z):
    return Vector((x, y, z)).normalized()


def mk(center, left, right=None):
    """center: bones without side; left: '<kind>' -> dir for the left side; right defaults to mirrored left."""
    p = {}
    for k, v in center.items():
        p[k] = n3(*v)
    for k, v in left.items():
        p[k + '.L'] = n3(*v)
        if right is None or k not in right:
            p[k + '.R'] = n3(-v[0], v[1], v[2])
    if right:
        for k, v in right.items():
            p[k + '.R'] = n3(*v)
    for s in ('L', 'R'):
        if 'hand.' + s not in p and 'forearm.' + s in p:
            p['hand.' + s] = p['forearm.' + s].copy()
    return p


def mirror_pose(p):
    return {mirror_name(k): Vector((-v.x, v.y, v.z)) for k, v in p.items()}


POSES = {}
POSES['stand'] = mk({'hips': (0, 0, 1), 'spine': (0, 0, 1), 'chest': (0, -0.02, 1), 'neck': (0, -0.05, 1), 'head': (0, 0, 1)},
                    {'clav': (1, 0, 0.1), 'upperarm': (0.25, 0.05, -0.97), 'forearm': (0.15, -0.2, -0.97),
                     'thigh': (0.03, 0, -1), 'shin': (0, 0.02, -1), 'foot': (0.05, -0.94, -0.33)})
POSES['fall'] = mk({'hips': (0, 0.05, 1), 'spine': (0, -0.05, 1), 'chest': (0, -0.1, 1), 'neck': (0, -0.2, 0.98),
                    'head': (0, -0.45, 0.89)},
                   {'clav': (1, 0, 0.2), 'upperarm': (0.85, -0.15, 0.5), 'forearm': (0.8, -0.35, 0.45),
                    'hand': (0.75, -0.4, 0.3), 'thigh': (0.12, -0.3, -0.95), 'shin': (0.05, 0.5, -0.87),
                    'foot': (0.05, -0.2, -0.98)},
                   {'upperarm': (-0.85, -0.2, 0.45), 'forearm': (-0.75, -0.45, 0.45), 'hand': (-0.7, -0.5, 0.35),
                    'thigh': (-0.1, 0.15, -0.98), 'shin': (-0.03, 0.6, -0.8), 'foot': (0, 0.0, -1)})
# right arm on the line (overridden by the aim solve), left arm out for balance, legs tucked, curled in
POSES['swingR'] = mk({'hips': (0, -0.05, 1), 'spine': (0, -0.12, 0.99), 'chest': (0, -0.2, 0.98),
                      'neck': (0, -0.15, 0.99), 'head': (0, -0.35, 0.94)},
                     {'clav': (1, 0, 0.1), 'upperarm': (0.72, 0.38, -0.58), 'forearm': (0.45, -0.25, -0.86),
                      'hand': (0.35, -0.4, -0.85), 'thigh': (0.2, -0.82, -0.54), 'shin': (0.06, 0.42, -0.9),
                      'foot': (0.05, -0.35, -0.93)},
                     {'clav': (-1, 0, 0.35), 'upperarm': (-0.22, 0.02, 0.97), 'forearm': (-0.08, -0.04, 1),
                      'thigh': (-0.08, -0.45, -0.89), 'shin': (-0.02, 0.6, -0.8), 'foot': (0, -0.15, -0.99)})
POSES['swingL'] = mirror_pose(POSES['swingR'])
POSES['release'] = mk({'hips': (0, 0.05, 1), 'spine': (0, 0.08, 1), 'chest': (0, 0.15, 0.99), 'neck': (0, 0.05, 1),
                       'head': (0, -0.05, 1)},
                      {'clav': (1, 0, 0.3), 'upperarm': (0.62, -0.15, 0.77), 'forearm': (0.5, -0.3, 0.81),
                       'hand': (0.45, -0.3, 0.84), 'thigh': (0.12, 0.2, -0.97), 'shin': (0.05, 0.7, -0.71),
                       'foot': (0.03, 0.3, -0.95)},
                      {'thigh': (-0.1, -0.35, -0.93), 'shin': (-0.03, 0.25, -0.97), 'foot': (0, -0.1, -0.99)})
POSES['tuck'] = mk({'hips': (0, -0.1, 1), 'spine': (0, -0.35, 0.94), 'chest': (0, -0.45, 0.89), 'neck': (0, -0.5, 0.87),
                    'head': (0, -0.65, 0.76)},
                   {'clav': (1, -0.2, 0.05), 'upperarm': (0.30, -0.86, -0.42), 'forearm': (-0.12, -0.33, -0.94),
                    'hand': (-0.1, -0.1, -0.99), 'thigh': (0.17, -0.94, 0.22), 'shin': (0.05, 0.5, -0.86),
                    'foot': (0.03, 0.2, -0.98)})
POSES['open'] = mk({'hips': (0, 0.0, 1), 'spine': (0, -0.05, 1), 'chest': (0, -0.05, 1), 'neck': (0, -0.15, 1),
                    'head': (0, -0.4, 0.92)},
                   {'clav': (1, 0, 0.15), 'upperarm': (0.9, 0.1, 0.25), 'forearm': (0.85, -0.3, 0.3),
                    'hand': (0.8, -0.3, 0.2), 'thigh': (0.1, -0.25, -0.96), 'shin': (0.04, 0.35, -0.94),
                    'foot': (0.04, -0.4, -0.92)},
                   {'thigh': (-0.08, 0.05, -1), 'shin': (-0.03, 0.4, -0.92), 'foot': (0, -0.2, -0.98)})
POSES['preland'] = mk({'hips': (0, -0.05, 1), 'spine': (0, -0.1, 1), 'chest': (0, -0.12, 0.99), 'neck': (0, -0.2, 0.98),
                       'head': (0, -0.45, 0.89)},
                      {'clav': (1, 0, 0.15), 'upperarm': (0.85, 0.15, 0.3), 'forearm': (0.8, -0.35, 0.2),
                       'thigh': (0.12, -0.35, -0.93), 'shin': (0.03, 0.12, -0.99), 'foot': (0.05, -0.62, -0.78)})
POSES['crouch'] = mk({'hips': (0, -0.38, 0.92), 'spine': (0, -0.68, 0.73), 'chest': (0, -0.74, 0.67),
                      'neck': (0, -0.45, 0.89), 'head': (0, -0.08, 1)},
                     {'clav': (1, -0.1, 0.05), 'upperarm': (0.62, 0.62, -0.48), 'forearm': (0.55, 0.72, -0.42),
                      'hand': (0.5, 0.8, -0.3), 'thigh': (0.4, -0.85, -0.3), 'shin': (0.05, 0.25, -0.97),
                      'foot': (0.06, -0.93, -0.36)},
                     {'clav': (-1, -0.35, -0.25), 'upperarm': (-0.2, -0.5, -0.84), 'forearm': (-0.02, -0.25, -0.97),
                      'hand': (0.0, -0.2, -0.98), 'thigh': (-0.4, -0.85, -0.3), 'shin': (-0.05, 0.25, -0.97),
                      'foot': (-0.06, -0.93, -0.36)})
POSE_TWIST = {'crouch': {'head': -0.85, 'neck': -0.35}}
GRIP = {s: V(g * 0.86, -0.004, 1.443) for s, g in SIDES}            # palm centre inside the curled fingers
NOZZLE = {s: V(g * 0.745, 0.0, 1.425) for s, g in SIDES}


def blend_poses(ws):
    out = {}
    for name, w in ws:
        for b, d in POSES[name].items():
            out[b] = out.get(b, Vector()) + d * w
    return {b: d.normalized() for b, d in out.items() if d.length > 1e-6}


# ================================================================== SCENE PROBES
def probe_setup():
    hz = bpy.data.objects.get('HazeVolume')
    if hz:
        hz.hide_viewport = True
    return bpy.context.evaluated_depsgraph_get()


def ray(dg, o, d):
    r = scene.ray_cast(dg, Vector(o), Vector(d).normalized())
    return (r[1], r[2]) if r[0] else (None, None)


def facade(dg, o, d):
    p, n = ray(dg, o, d)
    if p is None:
        raise RuntimeError('no facade hit from %s dir %s' % (o, d))
    return p + n * 0.03


def roof_z(dg, x, y):
    p, n = ray(dg, (x, y, 600), (0, 0, -1))
    return p.z if p is not None else 0.0


# ================================================================== SWING PATH
def hermite(p0, v0, p1, v1, f0, f1, f):
    T = f1 - f0; t = (f - f0) / T
    t2 = t * t; t3 = t2 * t
    return p0 * (2 * t3 - 3 * t2 + 1) + v0 * (T * (t3 - 2 * t2 + t)) + p1 * (-2 * t3 + 3 * t2) + v1 * (T * (t3 - t2))


class Arc:
    """Pendulum-like arc around anchor A: S (start) -> B (bottom, fastest) -> E (release)."""
    def __init__(self, A, S, B, E, fS, fB, fE, slowmo=False):
        self.A, self.fS, self.fB, self.fE = A, fS, fB, fE
        self.slowmo = slowmo
        self.d = [(P - A).normalized() for P in (S, B, E)]
        self.L = [(P - A).length for P in (S, B, E)]
        self.q = [self.d[0].rotation_difference(self.d[1]), self.d[1].rotation_difference(self.d[2])]

    def pos(self, f):
        if f <= self.fB:
            s = clamp((f - self.fS) / (self.fB - self.fS))
            if self.slowmo:            # speed ramp: fast in, slow-motion through the bottom, fast out
                u = 0.30 * s + 0.70 * math.sin(s * pi / 2)
            else:
                u = 0.72 * s + 0.28 * (1 - math.cos(s * pi / 2))
            k = 0
        else:
            s = clamp((f - self.fB) / (self.fE - self.fB))
            if self.slowmo:
                u = 0.30 * s + 0.70 * (1 - math.cos(s * pi / 2))
            else:
                u = 0.72 * s + 0.28 * math.sin(s * pi / 2)
            k = 1
        d = Quaternion().slerp(self.q[k], u) @ self.d[k]
        return self.A + d * lerp(self.L[k], self.L[k + 1], u)

    def vel(self, f):
        return (self.pos(f + 0.05) - self.pos(f - 0.05)) / 0.1


class Path:
    def __init__(self, dg):
        z1 = roof_z(dg, 50, -36)
        # start tower T1: find its west edge and parapet top
        x_edge = 42.0
        for k in range(200):
            x = 46 - k * 0.05
            if roof_z(dg, x, -27) < z1 - 5:
                x_edge = x + 0.05; break
        ledge0 = max(roof_z(dg, x_edge + 0.1, -27), z1)
        self.start = V(x_edge - 0.7, -27.0, ledge0 + 0.55)
        self.A = [facade(dg, (10, 22, 56), (1, 0, 0)),          # residential tower west face (62 m)
                  facade(dg, (70, 42, 95), (0, -1, 0)),          # bronze glass tower, north face
                  facade(dg, (120, 42, 82), (0, -1, 0))]         # teal glass tower, north face
        self.arcs = [Arc(self.A[0], V(37, -29, 73), V(6.2, 15.0, 3.9), V(14, 40, 26), 14, 82, 104),
                     Arc(self.A[1], V(30, 43, 32), V(68, 32.6, 26), V(96, 38, 44), 116, 146, 172, slowmo=True),
                     Arc(self.A[2], V(98, 38.5, 45), V(120, 41, 27), V(136, 54, 50), 174, 198, FL)]
        # landing: east parapet of the 41 m tower on the waterfront corner
        yl = 112.0
        xe = None
        for k in range(600):
            x = 160 - k * 0.05
            if roof_z(dg, x, yl) > 30:
                xe = x; break
        self.ledge_x = xe - 0.17
        self.ledge_z = roof_z(dg, self.ledge_x, yl)
        self.land = V(self.ledge_x, yl, self.ledge_z)
        log('path: T1 edge x=%.2f ledge %.2f; anchors %s; landing ledge x=%.2f z=%.2f' %
            (x_edge, ledge0, [tuple(round(c, 1) for c in a) for a in self.A], self.ledge_x, self.ledge_z))
        self.F_LAND = 300
        self.build()

    def hips_land(self, f):
        """Hips height above the ledge during the landing (impact squash, overshoot, settle, breathing)."""
        h = 0.80
        keys = [(300, 0.80), (304, 0.43), (308, 0.36), (316, 0.40), (326, 0.41), (360, 0.415)]
        h = spline(keys, f) if f >= 300 else 0.80
        h += 0.006 * math.sin((f - 300) * 0.16) * ss(318, 330, f)
        return self.land + V(-0.25, 0, h)

    def raw(self, f):
        a = self.arcs
        if f < 14:
            v0 = V(-7.0, 4.0, 1.0) / FPS
            return hermite(self.start, v0, a[0].pos(14), a[0].vel(14), 0, 14, f)
        if f <= 104:
            return a[0].pos(f)
        if f < 116:
            return hermite(a[0].pos(104), a[0].vel(104), a[1].pos(116), a[1].vel(116), 104, 116, f)
        if f <= 172:
            return a[1].pos(f)
        if f < 174:
            return hermite(a[1].pos(172), a[1].vel(172), a[2].pos(174), a[2].vel(174), 172, 174, f)
        if f <= FL:
            return a[2].pos(f)
        if f < self.F_LAND:
            return self.flight(f)
        return self.hips_land(f)

    def flight(self, f):
        E = self.arcs[2].pos(FL); vE = self.arcs[2].vel(FL) * FPS
        Ld = self.hips_land(self.F_LAND)
        T = (self.F_LAND - FL) / FPS; t = (f - FL) / FPS
        vz0 = max(vE.z, 15.0)
        g = 2 * (E.z + vz0 * T - Ld.z) / (T * T)
        z = E.z + vz0 * t - 0.5 * g * t * t
        xy = hermite(E.to_2d(), vE.to_2d() / FPS, Ld.to_2d(), Vector((2.5, 0.5)) / FPS, FL, self.F_LAND, f)
        return V(xy.x, xy.y, z)

    def build(self):
        raw = {f: self.raw(f) for f in range(0, FRAMES + 2)}
        for f in range(-6, 0):
            raw[f] = raw[0] + (raw[0] - raw[1]) * (-f)
        sm = {}
        sig = 2.2
        ker = [math.exp(-0.5 * (k / sig) ** 2) for k in range(-6, 7)]
        for f in range(0, FRAMES + 2):
            if f >= self.F_LAND - 1:
                sm[f] = raw[f]; continue
            acc = Vector(); ws = 0.0
            for k, w in zip(range(-6, 7), ker):
                g = f + k
                if g in raw and g < self.F_LAND - 1:
                    acc += raw[g] * w; ws += w
            fade = ss(0, 6, f) * (1 - ss(self.F_LAND - 10, self.F_LAND - 2, f))
            sm[f] = raw[f].lerp(acc / ws, fade)
        self.P = sm
        vmax = max(((sm[f + 1] - sm[f]).length * FPS, f) for f in range(0, FRAMES))
        log('path speed max %.1f m/s at frame %d; release vz=%.1f m/s' %
            (vmax[0], vmax[1], self.arcs[2].vel(FL).z * FPS))
        log('speeds/10f:', ' '.join('%d' % ((sm[f + 1] - sm[f]).length * FPS) for f in range(0, 300, 10)))

    def pos(self, f):
        f = max(0, min(FRAMES + 1, f))
        return self.P[f]

    def vel(self, f):
        a = self.pos(max(0, f - 1)); b = self.pos(min(FRAMES + 1, f + 1))
        return (b - a) * (FPS / 2.0)


# ================================================================== CHOREOGRAPHY
LINES = [dict(side='R', shoot=(7, 14), release=104, arc=0),
         dict(side='L', shoot=(109, 116), release=172, arc=1),
         dict(side='R', shoot=(167, 174), release=FL - 1, arc=2)]
POSE_KEYS = [(0, 'fall'), (5, 'fall'), (18, 'swingR'), (102, 'swingR'), (109, 'release'), (116, 'swingL'),
             (169, 'swingL'), (175, 'swingR'), (221, 'swingR'), (230, 'release'), (239, 'tuck'), (264, 'tuck'),
             (278, 'open'), (291, 'preland'), (299, 'preland'), (304, 'crouch'), (360, 'crouch')]


def pose_weights(f):
    for (f0, a), (f1, b) in zip(POSE_KEYS, POSE_KEYS[1:]):
        if f0 <= f <= f1:
            t = ss(f0, f1, f) if f1 > f0 else 1.0
            return [(a, 1 - t), (b, t)] if a != b else [(a, 1.0)]
    return [(POSE_KEYS[-1][1], 1.0)]


def aim_w(line, f):
    s0, s1 = line['shoot']
    return ss(s0 - 4, s0, f) * (1 - ss(line['release'], line['release'] + 5, f))


def attach_w(line, f):
    s0, s1 = line['shoot']
    return ss(s1 - 1, s1 + 5, f) * (1 - ss(line['release'] - 1, line['release'] + 7, f))


def flip_angle(f):
    t = clamp((f - 232) / (272 - 232))
    e = t * t * t * (t * (6 * t - 15) + 10)            # smootherstep
    return 2 * pi * e


def horiz(v):
    h = Vector((v.x, v.y, 0.0))
    return h.normalized() if h.length > 1e-4 else None


def animate_hero(rig, path):
    """Body orientation, keyed poses, web lines; returns per-frame world data for camera and streaks."""
    up = V(0, 0, 1)
    data = {}
    prev_q = None
    prev_F = V(-0.8, 0.6, 0).normalized()
    # smoothed heading
    Fh = {}
    for f in range(0, FRAMES + 2):
        acc = Vector()
        for k in range(-6, 7):
            acc += path.vel(f + k) * math.exp(-0.5 * (k / 3.0) ** 2)
        h = horiz(acc)
        Fh[f] = h if h is not None else prev_F
        prev_F = Fh[f]
    for f in range(0, FRAMES + 2):
        P = path.pos(f); v = path.vel(f)
        F = Fh[f]
        land_w = ss(284, 300, f)
        F = F.lerp(V(1, 0, 0), land_w).normalized()
        # body up axis: toward the anchor while hanging, upright-leaning-into-motion while free
        Ufree = (up + F * 0.35).normalized()
        if f < 18:
            Ufree = (up + F * 0.55).normalized()
        U = Ufree * 1e-3
        wsum = 0.0
        for ln in LINES:
            w = attach_w(ln, f)
            if w > 0:
                A = path.A[ln['arc']]
                Ua = (A - P).normalized()
                U += Ua * w; wsum += w
        U += Ufree * max(0.0, 1.0 - wsum)
        U = U.lerp(up, land_w).normalized()
        Fp = F - U * F.dot(U)
        if Fp.length < 1e-3:
            Fp = prev_F
        Fp.normalize()
        Lw = U.cross(Fp).normalized()
        R = Matrix((Lw, -Fp, U)).transposed()
        q = R.to_quaternion()
        phi = flip_angle(f)
        if phi:
            q = Quaternion(Lw, phi) @ q
        if prev_q is not None and prev_q.dot(q) < 0:
            q = -q
        prev_q = q
        Rm = q.to_matrix()
        loc = P - Rm @ V(0, 0, 0.95)
        Wm = Matrix.Translation(loc) @ Rm.to_4x4()
        Wi = Wm.inverted()
        # pose
        dirs = blend_poses(pose_weights(f))
        twist = {}
        for name, w in pose_weights(f):
            for b, a in POSE_TWIST.get(name, {}).items():
                twist[b] = twist.get(b, 0.0) + a * w
        ik = {}
        for ln in LINES:
            w = aim_w(ln, f)
            if w > 0:
                s = ln['side']; g = 1.0 if s == 'L' else -1.0
                ik['upperarm.' + s] = (('aim', Wi @ path.A[ln['arc']]), V(g, 0.6, -0.2), w)
        cw = sum(w for n, w in pose_weights(f) if n == 'crouch')
        if cw > 0:
            Lz = path.land
            for s, g in SIDES:
                ank = Wi @ (Lz + V(-0.05, g * 0.15, 0.095))
                ik['thigh.' + s] = (ank, V(g * 0.55, -1.0, 0.1), cw)
            hand_t = Wi @ (Lz + V(-0.04, -0.03, 0.155))
            ik['upperarm.R'] = (hand_t, V(-0.7, 0.5, 0.0), cw)
        Mx, basis = rig.solve(dirs, twist, ik)
        rig.ob.location = loc
        rig.ob.rotation_quaternion = q
        rig.ob.keyframe_insert('location', frame=f)
        rig.ob.keyframe_insert('rotation_quaternion', frame=f)
        rig.key(basis, f)
        grip = {s: Wm @ rig.point(Mx, 'hand.' + s, GRIP[s]) for s, g in SIDES}
        noz = {s: Wm @ rig.point(Mx, 'forearm.' + s, NOZZLE[s]) for s, g in SIDES}
        chest = Wm @ rig.point(Mx, 'chest', V(0, 0, 1.36))
        feet = [Wm @ rig.point(Mx, 'foot.' + s, V(g * 0.11, -0.12, 0.0)) for s, g in SIDES]
        hand_low = Wm @ rig.point(Mx, 'hand.R', V(-0.86, 0, 1.425))
        data[f] = dict(P=P, v=v, F=Fp, U=U, q=q, grip=grip, noz=noz, chest=chest, feet=feet, hand_low=hand_low)
    d = data[345]
    log('crouch check: feet z %s vs ledge %.3f, fist z %.3f' %
        ([round(p.z, 3) for p in d['feet']], path.ledge_z, d['hand_low'].z))
    return data


def build_web_lines(path, data):
    mat = mat_web()
    prefs.keyframe_new_interpolation_type = 'LINEAR'
    for i, ln in enumerate(LINES):
        cu = bpy.data.curves.new('Web%d' % i, 'CURVE')
        cu.dimensions = '3D'; cu.bevel_depth = 0.011; cu.bevel_resolution = 2; cu.use_fill_caps = True
        sp = cu.splines.new('POLY'); sp.points.add(1)
        ob = link(bpy.data.objects.new('Web%d' % i, cu))
        cu.materials.append(mat)
        A = path.A[ln['arc']]; s0, s1 = ln['shoot']; rel = ln['release']
        s = ln['side']
        for f in range(0, FRAMES + 2):
            d = data[f]
            hand = d['grip'][s].lerp(d['noz'][s], 0.5)
            if f < s0:
                a, b = hand, hand + V(0, 0, 0.001)
            elif f < s1:
                e = (f - s0) / (s1 - s0)
                e = 1 - (1 - e) ** 2
                a, b = hand, hand.lerp(A, e)
            elif f <= rel:
                a, b = hand, A
            else:
                a, b = A + (hand - A) * 0.0, A
            sp.points[0].co = (a.x, a.y, a.z, 1.0); sp.points[1].co = (b.x, b.y, b.z, 1.0)
            sp.points[0].keyframe_insert('co', frame=f); sp.points[1].keyframe_insert('co', frame=f)
        prefs.keyframe_new_interpolation_type = 'CONSTANT'
        for f, hide in ((0, True), (s0, False), (rel + 1, True)):
            ob.hide_render = hide; ob.hide_viewport = hide
            ob.keyframe_insert('hide_render', frame=f); ob.keyframe_insert('hide_viewport', frame=f)
        prefs.keyframe_new_interpolation_type = 'LINEAR'
        # small glowing impact puff where the line sticks
        mb = MB(); mb.sphere(A, (0.09, 0.09, 0.09), 10, 6, 0)
        imp = mb.obj('WebImpact%d' % i, [mat])
        prefs.keyframe_new_interpolation_type = 'CONSTANT'
        for f, hide in ((0, True), (s1, False), (rel + 1, True)):
            imp.hide_render = hide; imp.keyframe_insert('hide_render', frame=f)
        prefs.keyframe_new_interpolation_type = 'LINEAR'


def build_streaks(path, data):
    """Thin speed streaks hanging in the air along the fast part of the route (3-7 s)."""
    mb = MB()
    rng = random.Random(77)
    for f in range(100, 228):
        for _ in range(3):
            d = data[f]
            vdir = d['v'].normalized() if d['v'].length > 1e-3 else V(1, 0, 0)
            side = vdir.orthogonal().normalized()
            side = Quaternion(vdir, rng.uniform(0, 2 * pi)) @ side
            c = d['P'] + side * rng.uniform(1.4, 6.0) + vdir * rng.uniform(-1, 1)
            L = rng.uniform(1.5, 4.5); r = rng.uniform(0.003, 0.007)
            a = c - vdir * (L / 2)
            u = side; w = vdir.cross(u)
            base = len(mb.v)
            for k in range(3):
                ang = 2 * pi * k / 3
                o = (u * math.cos(ang) + w * math.sin(ang)) * r
                mb.v.append(tuple(a + o)); mb.v.append(tuple(a + vdir * L + o))
            for k in range(3):
                k2 = (k + 1) % 3
                mb.face([base + 2 * k, base + 2 * k2, base + 2 * k2 + 1, base + 2 * k + 1], 0,
                        uv=[(0, 0), (0, 1), (1, 1), (1, 0)])
    ob = mb.obj('WindStreaks', [mat_streak()])
    prefs.keyframe_new_interpolation_type = 'CONSTANT'
    for f, hide in ((0, True), (102, False), (230, True)):
        ob.hide_render = hide; ob.keyframe_insert('hide_render', frame=f)
    prefs.keyframe_new_interpolation_type = 'LINEAR'


def build_night_fill(path):
    """Rooftop light for the landing: cool bay-side rim + warm city bounce, only at night."""
    L = path.land
    rim = C['add_light']('HeroRim', 'AREA', L + V(4.0, 3.5, 2.6), 0.0, (0.55, 0.7, 1.0), size=2.5)
    rim.rotation_euler = C['aim']((L + V(0, 0, 0.6)) - rim.location)
    fill = C['add_light']('HeroFill', 'AREA', L + V(-3.5, -3.0, 0.4), 0.0, (1.0, 0.62, 0.35), size=3.0)
    fill.rotation_euler = C['aim']((L + V(0, 0, 0.7)) - fill.location)
    C['LIGHT_KEYS'].append((rim.data, 'energy', 0.0, 900.0))
    C['LIGHT_KEYS'].append((fill.data, 'energy', 0.0, 260.0))


# ================================================================== CAMERA
# (frame, azimuth deg [0 = in front of the hero, +90 = hero's left], elevation deg, distance m, lens mm, roll deg)
CAM_KEYS = [(0, 172, 40, 3.4, 20, 0), (12, 160, 28, 3.6, 20, 4), (34, 110, 14, 3.4, 22, 6), (56, 60, 8, 3.2, 24, 4),
            (70, -32, 5, 3.1, 26, 2), (84, -40, 4, 4.2, 24, 0), (100, -35, 6, 5.0, 24, -4), (112, -70, 10, 5.0, 22, -6),
            (128, -5, 4, 3.8, 22, -3), (146, 55, 3, 3.4, 24, 0), (162, 130, 6, 4.0, 24, 4), (180, 200, 10, 4.6, 24, 6),
            (198, 228, 8, 4.0, 24, 3), (224, 255, 18, 4.2, 24, 0), (238, 272, 30, 3.7, 24, -3),
            (250, 290, 36, 3.8, 24, -4), (272, 312, 30, 6.0, 26, -2), (290, 330, 18, 6.5, 28, 0), (360, 330, 18, 6.5, 28, 0)]


def cr(keys, idx, f):
    xs = [k[0] for k in keys]
    i = max(j for j in range(len(keys) - 1) if xs[j] <= f) if f < xs[-1] else len(keys) - 2
    i = max(0, min(i, len(keys) - 2))
    p0 = keys[max(0, i - 1)][idx]; p1 = keys[i][idx]; p2 = keys[i + 1][idx]; p3 = keys[min(len(keys) - 1, i + 2)][idx]
    t = clamp((f - xs[i]) / (xs[i + 1] - xs[i]))
    t2 = t * t; t3 = t2 * t
    return 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def build_camera(path, data, dg):
    cd = bpy.data.cameras.new('SwingCam')
    cd.sensor_fit = 'AUTO'; cd.sensor_width = 36.0
    cd.clip_start = 0.05; cd.clip_end = 6000
    cd.dof.use_dof = True; cd.dof.aperture_fstop = 2.8; cd.dof.aperture_blades = 7
    cam = link(bpy.data.objects.new('SwingCam', cd))
    scene.camera = cam
    up = V(0, 0, 1)
    L = path.land
    blocked = []
    prev = None
    for f in range(0, FRAMES + 2):
        d = data[f]
        az = rad(cr(CAM_KEYS, 1, f)); el = rad(cr(CAM_KEYS, 2, f)); dist = cr(CAM_KEYS, 3, f)
        lens = cr(CAM_KEYS, 4, f); roll = rad(cr(CAM_KEYS, 5, f))
        F = d['F']; F = Vector((F.x, F.y, 0)).normalized() if Vector((F.x, F.y, 0)).length > 1e-3 else V(1, 0, 0)
        Lft = up.cross(F)
        tgt = d['chest'] + d['v'] * 0.012
        pos = tgt + (F * (math.cos(az) * math.cos(el)) + Lft * (math.sin(az) * math.cos(el)) + up * math.sin(el)) * dist
        # landing: world-locked move behind-right of the hero, skyline over the bay beyond him
        wl = ss(290, 318, f)
        if wl > 0:
            k = ss(300, 360, f)
            cpos = L + V(lerp(-3.2, -2.45, k), lerp(-3.4, -2.6, k), lerp(1.75, 1.35, k))
            ctgt = L + V(lerp(1.0, 1.2, k), lerp(0.9, 1.0, k), lerp(0.30, 0.38, k))
            pos = pos.lerp(cpos, wl); tgt = tgt.lerp(ctgt, wl)
            lens = lerp(lens, lerp(30, 34, k), wl); roll = lerp(roll, 0.0, wl)
        hp, hn = ray(dg, d['chest'], pos - d['chest'])
        if hp is not None and (hp - d['chest']).length < (pos - d['chest']).length:
            blocked.append(f)
        fwd = (tgt - pos).normalized()
        q = fwd.to_track_quat('-Z', 'Y')
        q = q @ Quaternion(V(0, 0, 1), roll)
        e = q.to_euler('XYZ')
        if prev is not None:
            e.make_compatible(prev)
        prev = e.copy()
        cam.location = pos; cam.rotation_euler = e
        cam.keyframe_insert('location', frame=f); cam.keyframe_insert('rotation_euler', frame=f)
        cd.lens = lens; cd.keyframe_insert('lens', frame=f)
        cd.dof.focus_distance = max(0.3, (d['chest'] - pos).length if wl < 0.5 else (L + V(0, 0, 0.6) - pos).length)
        cd.dof.keyframe_insert('focus_distance', frame=f)
        cd.dof.aperture_fstop = lerp(2.8, 4.0, wl); cd.dof.keyframe_insert('aperture_fstop', frame=f)
    if blocked:
        log('WARNING camera view blocked at frames', blocked[:40], '... total', len(blocked))
    return cam


def check_clearance(path, dg):
    bad = []
    for f in range(0, 300, 2):
        P = path.pos(f)
        for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            hp, hn = ray(dg, P, d)
            if hp is not None and (hp - P).length < 1.1:
                bad.append((f, d, round((hp - P).length, 2)))
        if f > 0:
            Q = path.pos(f - 2)
            hp, hn = ray(dg, Q, P - Q)
            if hp is not None and (hp - Q).length < (P - Q).length:
                bad.append((f, 'segment', 0))
    if bad:
        log('WARNING path clearance:', bad[:30], 'total', len(bad))
    else:
        log('path clearance ok')


# ================================================================== RENDER SETUP
def setup_render():
    C['setup_render']()
    r = scene.render
    scene.frame_start, scene.frame_end = 1, FRAMES
    e = scene.eevee
    for k, v in (('motion_blur_steps', 2), ('shadow_pool_size', '1024')):
        try:
            setattr(e, k, v)
        except Exception as ex:
            log('eevee setting skipped', k, ex)
    try:
        prefs.keyframe_new_interpolation_type = 'LINEAR'
        for f, sh in ((0, 0.5), (100, 0.5), (112, 0.8), (134, 0.8), (143, 0.3), (150, 0.3), (160, 0.8),
                      (216, 0.8), (228, 0.6), (296, 0.6), (306, 0.35)):
            r.motion_blur_shutter = sh; r.keyframe_insert('motion_blur_shutter', frame=f)
    except Exception as ex:
        log('shutter keys skipped', ex)
        r.motion_blur_shutter = 0.6


def build_city_and_cars():
    C['build_materials'](); log('materials')
    C['build_world']()
    C['wheel_meshes'](); C['build_palm_variants'](); C['build_furniture_meshes']()
    C['build_city'](); C['build_bay'](); C['build_far_field'](); log('city built, objects:', len(bpy.data.objects))
    hero = C['build_car']('Hero', C['SPORT'], M['paint_red'], hero=True)
    C['animate_car'](hero, C['S'])
    C['car_lights'](hero)
    pol = C['build_car']('Police', C['SEDAN'], M['paint_police'], police=True)
    C['animate_car'](pol, lambda f: C['S'](f) - 8.5, hidden=lambda f: f < T0 - 2, drifting=False)
    C['car_lights'](pol); C['police_bar'](pol)
    parked = [(9.8, -40, pi / 2), (9.8, -70, pi / 2), (-9.8, -20, -pi / 2), (-9.8, 10, -pi / 2), (9.8, 20, pi / 2),
              (35, 66.4, pi), (61, 66.4, pi), (98, 66.4, pi), (118, 66.4, pi), (72, 66.4, pi), (-9.8, 85, -pi / 2)]
    for i, (x, y, a) in enumerate(parked):
        c = C['build_car']('Parked%d' % i, C['SEDAN'], random.choice(M['paints']))
        c['root'].location = (x, y, 0); c['root'].rotation_euler = (0, 0, a + random.uniform(-0.02, 0.02))
    C['tyre_smoke_and_marks'](C['SPORT'])


def build():
    build_city_and_cars()
    dg = probe_setup()
    path = Path(dg)
    check_clearance(path, dg)
    rig = build_hero()
    data = animate_hero(rig, path)
    build_web_lines(path, data)
    build_streaks(path, data)
    build_night_fill(path)
    build_camera(path, data, dg)
    hz = bpy.data.objects.get('HazeVolume')
    if hz:
        hz.hide_viewport = False
    C['apply_keys']()
    setup_render()
    log('scene ready')


# ================================================================== POSE TEST (rig check without the city)
def posetest():
    C['build_materials']()
    w = bpy.data.worlds.new('W'); scene.world = w
    w.use_nodes = True
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.35, 0.37, 0.4, 1)
    w.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0
    rig = build_hero()
    C['add_light']('key', 'SUN', (0, 0, 10), 4.0, rot=(rad(50), 0, rad(-30)))
    fl = MB(); fl.box(-5, -5, -0.02, 5, 5, 0.0, 0); fl.obj('floor', [M['concrete']])
    cd = bpy.data.cameras.new('c'); cam = link(bpy.data.objects.new('c', cd)); scene.camera = cam
    cd.lens = 50
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1920
    scene.render.resolution_percentage = 40
    scene.eevee.taa_render_samples = 16
    scene.view_settings.view_transform = 'AgX'
    out = arg_val('--out', os.path.join(HERE, 'swing_posetest'))
    os.makedirs(out, exist_ok=True)
    names = ['stand', 'fall', 'swingR', 'release', 'tuck', 'open', 'preland', 'crouch']
    views = arg_val('--views', '30,120').split(',')
    for f, nm in enumerate(names, 1):
        dirs = dict(POSES[nm])
        ik = {}
        if nm == 'swingR':
            ik['upperarm.R'] = (('aim', V(-0.6, 0.0, 12.0)), V(-1, 0.6, -0.2), 1.0)
        Mx, basis = rig.solve(dirs, POSE_TWIST.get(nm, {}), ik)
        rig.ob.location = (0, 0, 0)
        for b in ORDER:
            rig.ob.pose.bones[b].rotation_quaternion = basis[b]
        for va in views:
            a = rad(float(va))
            tgt = V(0, 0, 1.0)
            cam.location = tgt + V(math.sin(a) * -4.6, -math.cos(a) * 4.6, 0.6)
            cam.rotation_euler = (tgt - cam.location).to_track_quat('-Z', 'Y').to_euler()
            scene.render.filepath = os.path.join(out, 'pose_%s_%s.png' % (nm, va))
            bpy.ops.render.render(write_still=True)
        log('posetest', nm)


def render():
    if MODE == 'stills':
        out = arg_val('--out', os.path.join(HERE, 'swing_stills'))
        os.makedirs(out, exist_ok=True)
        only = [int(k) for k in arg_val('--only', '1,2,3,4').split(',')]
        times = []
        for i, (f, name) in enumerate(STILLS, 1):
            if i not in only:
                continue
            scene.frame_set(f)
            scene.render.filepath = os.path.join(out, name + '.png')
            t = time.time()
            bpy.ops.render.render(write_still=True)
            dt = time.time() - t
            times.append((name, f, dt))
            log('RENDERED %s (frame %d) in %.1f s' % (name, f, dt))
        for n, f, dt in times:
            log('render time %-26s frame %3d  %.1f s' % (n, f, dt))
    else:
        out = arg_val('--out', os.path.join(HERE, 'swing_frames'))
        os.makedirs(out, exist_ok=True)
        a, b = (int(v) for v in arg_val('--frames', '1-%d' % FRAMES).split('-'))
        step = int(arg_val('--step', 1))
        scene.frame_start, scene.frame_end, scene.frame_step = a, b, step
        scene.render.filepath = os.path.join(out, 'frame_')
        t = time.time()
        bpy.ops.render.render(animation=True)
        log('animation %d-%d step %d rendered in %.1f s' % (a, b, step, time.time() - t))


if MODE == 'posetest':
    posetest()
else:
    build()
    if '--build-only' in argv:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'swing_built.blend'))
    else:
        render()
log('done')
