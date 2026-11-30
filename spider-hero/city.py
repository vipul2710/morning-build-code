"""
city.py - procedural sunny coastal city + sports car, built and rendered entirely from code.
Blender 5.3, EEVEE (raytracing on).  No external models, textures or HDRIs.

  blender -b --python city.py -- --stills        4 portrait stills (1080x1920) -> ./stills/
  blender -b --python city.py -- --anim          12 s @ 30 fps PNG frames      -> ./frames/

Options (after --):
  --quick          30% resolution, 8 samples (layout check)
  --samples N      EEVEE render samples (default 32 stills / 16 anim)
  --res PCT        resolution percentage (default 100)
  --frames A-B     frame range for --anim (default 1-360)
  --only 1,3       render only some of the 4 stills
  --cycles         force Cycles (low samples + denoise) instead of EEVEE
  --build-only     build the scene, save city_built.blend, no render
"""
import bpy, math, random, sys, os, time
from mathutils import Vector, Matrix, Euler
from mathutils import noise as mnoise
from mathutils.bvhtree import BVHTree

T_START = time.time()
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg_val(name, default):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default


MODE = 'anim' if '--anim' in argv else 'stills'
QUICK = '--quick' in argv
HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()

FPS = 30
FRAMES = 360
T0, T1 = 168, 186                 # golden hour -> night transition (hidden by the camera move)
STILLS = [45, 135, 245, 345]      # the 4 hero moments inside the 12 s move
pi = math.pi
rad = math.radians

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
random.seed(1977)
prefs = bpy.context.preferences.edit
prefs.keyframe_new_interpolation_type = 'LINEAR'


def log(*a):
    print('[city %6.1fs]' % (time.time() - T_START), *a, flush=True)


# ------------------------------------------------------------------ math utils
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ss(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def spline(tab, x):
    """Cubic Hermite through (x, y) keys - smooth body profiles."""
    xs = [p[0] for p in tab]; ys = [p[1] for p in tab]; n = len(tab)
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = max(k for k in range(n - 1) if xs[k] <= x)

    def tang(k):
        if k == 0:
            return (ys[1] - ys[0]) / (xs[1] - xs[0])
        if k == n - 1:
            return (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return (ys[k + 1] - ys[k - 1]) / (xs[k + 1] - xs[k - 1])
    h = xs[i + 1] - xs[i]; t = (x - xs[i]) / h
    m0 = tang(i) * h; m1 = tang(i + 1) * h
    t2 = t * t; t3 = t2 * t
    return (2 * t3 - 3 * t2 + 1) * ys[i] + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * ys[i + 1] + (t3 - t2) * m1


def cr_closed(pts, sub):
    out = []; n = len(pts)
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        for k in range(sub):
            t = k / sub; t2 = t * t; t3 = t2 * t
            out.append(tuple(0.5 * (2 * p1[d] + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2
                                    + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3) for d in range(2)))
    return out


def link(ob):
    scene.collection.objects.link(ob)
    return ob


def empty(name, loc=(0, 0, 0), parent=None):
    ob = link(bpy.data.objects.new(name, None))
    ob.location = loc; ob.empty_display_size = 0.5
    if parent:
        ob.parent = parent
    return ob


# ------------------------------------------------------------------ shader node helper
NIGHT_KEYS = []    # (socket, day value, night value) keyed across T0..T1
LIGHT_KEYS = []    # (id/struct, prop, day, night)


class NT:
    def __init__(self, tree):
        self.t = tree
        tree.nodes.clear()

    def n(self, typ, i=None, **props):
        nd = self.t.nodes.new(typ)
        for k, v in props.items():
            setattr(nd, k, v)
        if i:
            for k, v in i.items():
                self.s(nd.inputs[k], v)
        return nd

    def s(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.t.links.new(v.outputs[0], sock)
        else:
            dv = sock.default_value
            if isinstance(v, (int, float)) and hasattr(dv, '__len__'):
                ln = len(dv)
                sock.default_value = [float(v)] * 3 + [1.0] if ln == 4 else [float(v)] * ln
            elif isinstance(v, (tuple, list)) and hasattr(dv, '__len__') and len(dv) == 4 and len(v) == 3:
                sock.default_value = list(v) + [1.0]
            else:
                sock.default_value = v

    def m(self, op, a, b=None, c=None, clamp=False):
        nd = self.n('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.s(nd.inputs[0], a)
        if b is not None:
            self.s(nd.inputs[1], b)
        if c is not None:
            self.s(nd.inputs[2], c)
        return nd.outputs[0]

    def add(self, a, b): return self.m('ADD', a, b)
    def sub(self, a, b): return self.m('SUBTRACT', a, b)
    def mul(self, a, b): return self.m('MULTIPLY', a, b)
    def gt(self, a, b): return self.m('GREATER_THAN', a, b)
    def lt(self, a, b): return self.m('LESS_THAN', a, b)
    def mx(self, a, b): return self.m('MAXIMUM', a, b)

    def band(self, x, lo, hi):
        return self.mul(self.gt(x, lo), self.lt(x, hi))

    def vm(self, op, a, b=None, scale=None):
        nd = self.n('ShaderNodeVectorMath', operation=op)
        self.s(nd.inputs[0], a)
        if b is not None:
            self.s(nd.inputs[1], b)
        if scale is not None:
            self.s(nd.inputs['Scale'], scale)
        return nd.outputs[1] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else nd.outputs[0]

    def mixf(self, f, a, b):
        nd = self.n('ShaderNodeMix', data_type='FLOAT', clamp_factor=True)
        self.s(nd.inputs[0], f); self.s(nd.inputs[2], a); self.s(nd.inputs[3], b)
        return nd.outputs[0]

    def mixc(self, f, a, b, blend='MIX'):
        nd = self.n('ShaderNodeMix', data_type='RGBA', blend_type=blend, clamp_factor=True)
        self.s(nd.inputs[0], f); self.s(nd.inputs[6], a); self.s(nd.inputs[7], b)
        return nd.outputs[2]

    def mr(self, x, a, b, c=0.0, d=1.0, smooth=False):
        nd = self.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR', clamp=True)
        for k, v in enumerate((x, a, b, c, d)):
            self.s(nd.inputs[k], v)
        return nd.outputs[0]

    def noise(self, vec, scale, detail=4.0, rough=0.5, dist=0.0):
        return self.n('ShaderNodeTexNoise', i={'Vector': vec, 'Scale': scale, 'Detail': detail,
                                              'Roughness': rough, 'Distortion': dist})

    def mapping(self, vec, scale=(1, 1, 1), loc=(0, 0, 0)):
        return self.n('ShaderNodeMapping', i={'Vector': vec, 'Scale': scale, 'Location': loc}).outputs[0]

    def xyz(self, vec):
        nd = self.n('ShaderNodeSeparateXYZ'); self.s(nd.inputs[0], vec)
        return nd.outputs[0], nd.outputs[1], nd.outputs[2]

    def comb(self, x, y, z):
        nd = self.n('ShaderNodeCombineXYZ')
        self.s(nd.inputs[0], x); self.s(nd.inputs[1], y); self.s(nd.inputs[2], z)
        return nd.outputs[0]

    def pos(self):
        return self.n('ShaderNodeNewGeometry').outputs['Position']

    def obj(self):
        return self.n('ShaderNodeTexCoord').outputs['Object']

    def night(self, day=0.0, night=1.0):
        nd = self.n('ShaderNodeValue'); nd.outputs[0].default_value = day
        NIGHT_KEYS.append((nd.outputs[0], day, night))
        return nd.outputs[0]

    def bump(self, height, strength, dist=0.02, normal=None):
        b = self.n('ShaderNodeBump', i={'Height': height, 'Strength': strength, 'Distance': dist})
        if normal is not None:
            self.s(b.inputs['Normal'], normal)
        return b.outputs[0]

    def bsdf(self, base=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, **kw):
        names = {'coat': 'Coat Weight', 'coat_rough': 'Coat Roughness', 'emit': 'Emission Color',
                 'emit_str': 'Emission Strength', 'normal': 'Normal', 'coat_normal': 'Coat Normal',
                 'spec': 'Specular IOR Level', 'ior': 'IOR', 'alpha': 'Alpha', 'sheen': 'Sheen Weight'}
        b = self.n('ShaderNodeBsdfPrincipled')
        self.s(b.inputs['Base Color'], base); self.s(b.inputs['Roughness'], rough); self.s(b.inputs['Metallic'], metal)
        for k, v in kw.items():
            self.s(b.inputs[names[k]], v)
        return b

    def out(self, surface=None, volume=None, world=False):
        o = self.n('ShaderNodeOutputWorld' if world else 'ShaderNodeOutputMaterial')
        if surface is not None:
            self.s(o.inputs['Surface'], surface)
        if volume is not None:
            self.s(o.inputs['Volume'], volume)
        return o


def newmat(name):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    return m, NT(m.node_tree)


# ------------------------------------------------------------------ mesh builder
class MB:
    def __init__(self):
        self.v = []; self.f = []; self.mi = []; self.uv = []; self.has_uv = False

    def face(self, idx, mat=0, uv=None):
        self.f.append(list(idx)); self.mi.append(mat)
        if uv:
            self.has_uv = True
        self.uv.append(uv or [(0.0, 0.0)] * len(idx))

    def addv(self, p):
        self.v.append(tuple(p)); return len(self.v) - 1

    def obox(self, c, ax, ay, az, hx, hy, hz, side=0, top=None, bottom=None):
        c = Vector(c); ax = Vector(ax); ay = Vector(ay); az = Vector(az)
        top = side if top is None else top
        bottom = top if bottom is None else bottom
        b = len(self.v)
        for sz in (-1, 1):
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                self.v.append(tuple(c + ax * (sx * hx) + ay * (sy * hy) + az * (sz * hz)))
        faces = [((0, 3, 2, 1), bottom), ((4, 5, 6, 7), top), ((0, 1, 5, 4), side),
                 ((1, 2, 6, 5), side), ((2, 3, 7, 6), side), ((3, 0, 4, 7), side)]
        flip = ax.cross(ay).dot(az) < 0
        for idx, mat in faces:
            idx = [b + i for i in idx]
            self.face(idx[::-1] if flip else idx, mat)

    def box(self, x0, y0, z0, x1, y1, z1, side=0, top=None, bottom=None):
        x0, x1 = min(x0, x1), max(x0, x1); y0, y1 = min(y0, y1), max(y0, y1); z0, z1 = min(z0, z1), max(z0, z1)
        self.obox(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                  (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2, side, top, bottom)

    def cyl(self, base, axis, r, length, segs=12, mat=0, r2=None, caps=True):
        a = Vector(axis).normalized(); base = Vector(base)
        u = a.orthogonal().normalized(); w = a.cross(u)
        r2 = r if r2 is None else r2
        b = len(self.v)
        for k in range(segs):
            t = 2 * pi * k / segs; d = u * math.cos(t) + w * math.sin(t)
            self.v.append(tuple(base + d * r)); self.v.append(tuple(base + a * length + d * r2))
        for k in range(segs):
            k2 = (k + 1) % segs
            self.face([b + 2 * k, b + 2 * k2, b + 2 * k2 + 1, b + 2 * k + 1], mat)
        if caps:
            self.face([b + 2 * k + 1 for k in range(segs)], mat)
            self.face([b + 2 * k for k in reversed(range(segs))], mat)

    def sphere(self, c, radii, segs=12, rings=8, mat=0):
        c = Vector(c); b = len(self.v)
        for i in range(1, rings):
            th = pi * i / rings
            for k in range(segs):
                ph = 2 * pi * k / segs
                self.v.append((c.x + radii[0] * math.sin(th) * math.cos(ph), c.y + radii[1] * math.sin(th) * math.sin(ph),
                               c.z + radii[2] * math.cos(th)))
        top = self.addv((c.x, c.y, c.z + radii[2])); bot = self.addv((c.x, c.y, c.z - radii[2]))
        for i in range(rings - 2):
            for k in range(segs):
                k2 = (k + 1) % segs
                self.face([b + i * segs + k, b + (i + 1) * segs + k, b + (i + 1) * segs + k2, b + i * segs + k2], mat)
        for k in range(segs):
            k2 = (k + 1) % segs
            self.face([top, b + k, b + k2], mat)
            last = b + (rings - 2) * segs
            self.face([bot, last + k2, last + k], mat)

    def lathe(self, prof, segs, mat=0, center=(0, 0, 0)):
        """Revolve (r, y) profile around the Y axis."""
        c = Vector(center); b = len(self.v); n = len(prof)
        for k in range(segs):
            a = 2 * pi * k / segs
            for r, y in prof:
                self.v.append((c.x + r * math.cos(a), c.y + y, c.z + r * math.sin(a)))
        for k in range(segs):
            k2 = (k + 1) % segs
            for i in range(n - 1):
                self.face([b + k * n + i, b + k * n + i + 1, b + k2 * n + i + 1, b + k2 * n + i], mat)

    def mesh(self, name, mats, smooth=False, sharp=None):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for m in mats:
            me.materials.append(m)
        if self.mi:
            me.polygons.foreach_set('material_index', self.mi)
        if self.has_uv:
            uvl = me.uv_layers.new(name='UVMap')
            flat = [c for uvs in self.uv for p in uvs for c in p]
            if len(flat) == 2 * len(uvl.data):
                uvl.data.foreach_set('uv', flat)
        if smooth:
            me.shade_smooth()
            if sharp:
                try:
                    me.set_sharp_from_angle(angle=rad(sharp))
                except Exception:
                    pass
        me.update()
        return me

    def obj(self, name, mats, smooth=False, sharp=None, parent=None):
        ob = link(bpy.data.objects.new(name, self.mesh(name, mats, smooth, sharp)))
        if parent:
            ob.parent = parent
        return ob


def inst(name, mesh, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None):
    ob = link(bpy.data.objects.new(name, mesh))
    ob.location = loc; ob.rotation_euler = rot; ob.scale = scale
    if parent:
        ob.parent = parent
    return ob


# ================================================================== MATERIALS
M = {}


def mat_asphalt():
    m, t = newmat('Asphalt')
    night = t.night()
    p = t.pos()
    n1 = t.noise(p, 0.35, 6, 0.6).outputs[0]
    n2 = t.noise(p, 7.0, 8, 0.65).outputs[0]
    vor = t.n('ShaderNodeTexVoronoi', i={'Vector': p, 'Scale': 70.0})
    speck = t.mr(vor.outputs[0], 0.0, 0.22, 1.0, 0.0)
    # cracks: distance-to-edge voronoi on a warped domain, only in patches
    warp = t.vm('ADD', p, t.vm('SCALE', t.noise(p, 0.6, 3).outputs[1], scale=0.9))
    cv = t.n('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE', i={'Vector': warp, 'Scale': 0.28})
    crack = t.mul(t.mr(cv.outputs[0], 0.0, 0.010, 1.0, 0.0), t.mr(t.noise(p, 0.05, 2).outputs[0], 0.5, 0.58))
    grey = t.add(t.add(0.022, t.mul(n1, 0.022)), t.add(t.mul(n2, 0.014), t.mul(speck, 0.02)))
    grey = t.mul(grey, t.sub(1.0, t.mul(crack, 0.7)))
    # oil / tyre darkening in the lanes
    grey = t.mul(grey, t.mr(t.noise(t.mapping(p, (0.6, 0.6, 1)), 1.0, 3).outputs[0], 0.3, 0.7, 0.8, 1.05))
    pn = t.noise(p, 0.07, 4, 0.55).outputs[0]
    thr = t.sub(0.64, t.mul(night, 0.09))
    puddle = t.mr(pn, thr, t.add(thr, 0.025), 0.0, 1.0, smooth=True)
    wet = t.mx(t.mul(night, 0.85), puddle)
    col = t.mul(grey, t.sub(1.0, t.mul(wet, 0.45)))
    rough = t.mixf(t.mul(night, 0.85), t.add(0.62, t.mul(n2, 0.25)), 0.2)
    rough = t.mixf(puddle, rough, 0.025)
    h = t.sub(t.add(t.mul(n2, 0.5), t.mul(speck, 0.6)), crack)
    nrm = t.bump(h, t.mul(t.sub(1.0, puddle), 0.35), 0.01)
    t.out(t.bsdf(col, rough, normal=nrm))
    return m


def mat_paint_line(name, col):
    m, t = newmat(name)
    night = t.night()
    p = t.pos()
    wear = t.mr(t.noise(p, 3.0, 5).outputs[0], 0.35, 0.7, 0.55, 1.0)
    c = t.mixc(wear, (0.05, 0.05, 0.05), col)
    t.out(t.bsdf(c, t.mixf(night, 0.55, 0.12), normal=t.bump(t.noise(p, 40, 3).outputs[0], 0.2, 0.005)))
    return m


def mat_pavers():
    m, t = newmat('Pavers')
    night = t.night()
    p = t.pos()
    br = t.n('ShaderNodeTexBrick', i={'Vector': p, 'Scale': 1.5, 'Color1': (0.42, 0.40, 0.37), 'Color2': (0.33, 0.32, 0.30),
                                      'Mortar': (0.16, 0.16, 0.15), 'Mortar Size': 0.012, 'Bias': 0.1})
    grime = t.mr(t.noise(p, 0.8, 5).outputs[0], 0.4, 0.75, 1.0, 0.6)
    c = t.mixc(1.0, br.outputs[0], grime, 'MULTIPLY')
    c = t.mixc(t.mul(night, 0.5), c, t.vm('SCALE', c, scale=0.55))
    rough = t.mixf(night, 0.8, 0.3)
    t.out(t.bsdf(c, rough, normal=t.bump(t.sub(1.0, br.outputs[1]), 0.4, 0.01)))
    return m


def mat_concrete(name, base=(0.45, 0.44, 0.42), grime_amt=0.5):
    m, t = newmat(name)
    p = t.pos()
    X, Y, Z = t.xyz(p)
    n1 = t.noise(p, 1.5, 6).outputs[0]
    streak = t.noise(t.mapping(p, (6, 6, 0.25)), 1.0, 4).outputs[0]
    bottom = t.mr(Z, 0.0, 2.0, 1.0, 0.0)
    grime = t.mul(t.mx(t.mr(streak, 0.45, 0.8), bottom), grime_amt)
    c = t.vm('SCALE', base, scale=t.mul(t.add(0.8, t.mul(n1, 0.4)), t.sub(1.0, t.mul(grime, 0.55))))
    t.out(t.bsdf(c, 0.85, normal=t.bump(t.noise(p, 25, 6).outputs[0], 0.25, 0.01)))
    return m


def mat_grass():
    m, t = newmat('Grass')
    p = t.pos()
    n1 = t.noise(p, 0.4, 5).outputs[0]
    c = t.mixc(t.mr(n1, 0.4, 0.7), (0.035, 0.09, 0.02), (0.13, 0.12, 0.05))
    t.out(t.bsdf(c, 0.9, normal=t.bump(t.noise(p, 60, 4).outputs[0], 0.6, 0.02)))
    return m


def mat_simple(name, base, rough=0.5, metal=0.0, coat=0.0, emit=None, ed=0.0, en=0.0):
    m, t = newmat(name)
    kw = {}
    if coat:
        kw.update(coat=coat, coat_rough=0.03)
    b = t.bsdf(base, rough, metal, **kw)
    if emit is not None:
        t.s(b.inputs['Emission Color'], emit)
        t.s(b.inputs['Emission Strength'], ed)
        if en != ed:
            NIGHT_KEYS.append((b.inputs['Emission Strength'], ed, en))
    t.out(b)
    return m


def mat_emit(name, col, ed, en):
    m, t = newmat(name)
    e = t.n('ShaderNodeEmission', i={'Color': col, 'Strength': ed})
    NIGHT_KEYS.append((e.inputs['Strength'], ed, en))
    t.out(e)
    return m


def window_cells(t, bw, fh):
    p = t.pos()
    X, Y, Z = t.xyz(p)
    u = t.add(X, Y)
    uu = t.m('DIVIDE', u, bw); vv = t.m('DIVIDE', Z, fh)
    fu = t.m('FRACT', uu); fv = t.m('FRACT', vv)
    oi = t.n('ShaderNodeObjectInfo')
    cell = t.comb(t.m('FLOOR', uu), t.m('FLOOR', vv), t.mul(oi.outputs['Random'], 311.0))
    wn = t.n('ShaderNodeTexWhiteNoise', noise_dimensions='3D', i={'Vector': cell})
    wn2 = t.n('ShaderNodeTexWhiteNoise', noise_dimensions='3D', i={'Vector': t.vm('ADD', cell, (17.3, 5.1, 3.7))})
    return p, Z, fu, fv, wn.outputs[0], wn.outputs[1], wn2.outputs[0]


def interior(t, rcol, fv, lo, hi):
    """Interior light colour: warm/cool mix, brighter toward the ceiling."""
    warmcool = t.mixc(t.gt(t.n('ShaderNodeSeparateColor', i={'Color': rcol}).outputs[1], 0.72),
                      (1.0, 0.68, 0.38), (0.75, 0.85, 1.0))
    grad = t.mr(fv, lo, hi, 0.35, 1.0)
    return t.vm('SCALE', warmcool, scale=t.mul(grad, t.add(0.5, t.mul(t.n('ShaderNodeSeparateColor', i={'Color': rcol}).outputs[0], 0.9))))


def mat_plaster(name, wall, bw=3.2, fh=3.3, lit=0.42, winw=0.5, winh=0.52, shop=True, frame=(0.75, 0.74, 0.70)):
    m, t = newmat(name)
    night = t.night()
    wall = tuple(c * 0.78 for c in wall)
    p, Z, fu, fv, rnd, rcol, rnd2 = window_cells(t, bw, fh)
    a = (1 - winw) / 2
    win = t.mul(t.band(fu, a, 1 - a), t.band(fv, 0.32, 0.32 + winh))
    frm = t.mul(t.band(fu, a - 0.03, 1 - a + 0.03), t.band(fv, 0.29, 0.32 + winh + 0.03))
    if shop:
        upper = t.gt(Z, 4.6)
        swin = t.mul(t.band(fu, 0.06, 0.94), t.band(Z, 0.55, 3.7))
        sfrm = t.mul(t.band(fu, 0.035, 0.965), t.band(Z, 0.35, 3.9))
        glass = t.add(t.mul(win, upper), t.mul(swin, t.sub(1.0, upper)))
        fmask = t.add(t.mul(t.sub(frm, win), upper), t.mul(t.sub(sfrm, swin), t.sub(1.0, upper)))
        litmask = t.add(t.mul(t.lt(rnd, lit), t.mul(upper, 4.0)), t.mul(t.lt(rnd, 0.85), t.mul(t.sub(1.0, upper), 9.0)))
    else:
        glass = win; fmask = t.sub(frm, win); litmask = t.mul(t.lt(rnd, lit), 4.0)
    icol = interior(t, rcol, fv, 0.3, 0.85)
    estr = t.mul(t.mul(night, glass), litmask)
    # wall with grime streaks and dirty base
    n1 = t.noise(p, 2.0, 5).outputs[0]
    streak = t.noise(t.mapping(p, (7, 7, 0.3)), 1.0, 4).outputs[0]
    grime = t.mx(t.mul(t.mr(streak, 0.5, 0.8), 0.6), t.mr(Z, 0.15, 2.5, 0.7, 0.0))
    wc = t.vm('SCALE', wall, scale=t.mul(t.add(0.85, t.mul(n1, 0.3)), t.sub(1.0, t.mul(grime, 0.5))))
    gbase = t.mixc(t.gt(rnd2, 0.7), (0.025, 0.028, 0.03), t.vm('SCALE', rcol, scale=0.12))
    c = t.mixc(fmask, wc, frame)
    c = t.mixc(glass, c, gbase)
    rough = t.mixf(glass, t.mixf(fmask, 0.85, 0.4), 0.05)
    nrm = t.bump(t.noise(p, 30, 5).outputs[0], t.mul(t.sub(1.0, glass), 0.2), 0.01)
    t.out(t.bsdf(c, rough, normal=nrm, emit=icol, emit_str=estr))
    return m


def mat_glass_tower(name, tint, mull=(0.5, 0.52, 0.55), bw=1.5, fh=3.7, lit=0.38):
    m, t = newmat(name)
    night = t.night()
    p, Z, fu, fv, rnd, rcol, rnd2 = window_cells(t, bw, fh)
    mullion = t.sub(1.0, t.mul(t.band(fu, 0.035, 0.965), t.band(fv, 0.045, 0.97)))
    spandrel = t.mul(t.lt(fv, 0.24), t.sub(1.0, mullion))
    vision = t.mul(t.sub(1.0, mullion), t.sub(1.0, spandrel))
    gcol = t.vm('SCALE', tint, scale=t.add(0.8, t.mul(rnd2, 0.4)))
    c = t.mixc(spandrel, gcol, t.vm('SCALE', tint, scale=0.55))
    c = t.mixc(mullion, c, mull)
    metal = t.mixf(mullion, 0.8, 1.0)
    rough = t.mixf(mullion, t.add(0.02, t.mul(rnd2, 0.06)), 0.35)
    icol = interior(t, rcol, fv, 0.24, 0.97)
    estr = t.mul(t.mul(night, vision), t.mul(t.lt(rnd, lit), 4.0))
    t.out(t.bsdf(c, rough, metal, emit=icol, emit_str=estr))
    return m


def mat_awning(name, c1, c2):
    m, t = newmat(name)
    w = t.n('ShaderNodeTexWave', wave_type='BANDS', bands_direction='X', i={'Vector': t.pos(), 'Scale': 0.9})
    c = t.mixc(t.gt(t.m('SINE', t.mul(t.add(t.xyz(t.pos())[0], t.xyz(t.pos())[1]), 4.0)), 0.0), c1, c2)
    t.out(t.bsdf(c, 0.8, sheen=0.4))
    return m


def mat_carpaint(name, col, police=False):
    m, t = newmat(name)
    o = t.obj()
    vor = t.n('ShaderNodeTexVoronoi', i={'Vector': o, 'Scale': 1400.0})
    fl = t.n('ShaderNodeSeparateColor', i={'Color': vor.outputs[1]}).outputs[0]
    base = col
    if police:
        X, Y, Z = t.xyz(o)
        white = t.mul(t.lt(t.m('ABSOLUTE', t.sub(X, 0.05)), 1.25), t.band(Z, 0.28, 0.86))
        base = t.mixc(white, (0.01, 0.01, 0.012), (0.85, 0.85, 0.85))
    else:
        X, Y, Z = t.xyz(o)
        # door shut-lines
        gap = t.mx(t.lt(t.m('ABSOLUTE', t.sub(X, 0.92)), 0.004), t.lt(t.m('ABSOLUTE', t.add(X, 0.55)), 0.004))
        gap = t.mul(gap, t.mul(t.lt(Z, 0.86), t.gt(t.m('ABSOLUTE', Y), 0.8)))
        base = t.mixc(gap, base, (0.01, 0.0, 0.0))
    c = t.vm('SCALE', base, scale=t.add(0.85, t.mul(fl, 0.3)))
    flake_n = t.bump(fl, 0.06, 0.001)
    peel = t.bump(t.noise(o, 250, 2).outputs[0], 0.015, 0.001)
    t.out(t.bsdf(c, 0.32 if not police else 0.25, 0.55 if not police else 0.2, coat=1.0, coat_rough=0.025,
                 normal=flake_n, coat_normal=peel))
    return m


def mat_rubber():
    m, t = newmat('Rubber')
    o = t.obj()
    X, Y, Z = t.xyz(o)
    ang = t.m('ARCTAN2', Z, X)
    tread = t.mul(t.gt(t.m('SINE', t.mul(ang, 70.0)), 0.3), t.lt(t.m('ABSOLUTE', Y), 0.1))
    t.out(t.bsdf((0.022, 0.022, 0.024), 0.78, normal=t.bump(t.sub(t.noise(o, 80, 3).outputs[0], tread), 0.3, 0.004)))
    return m


def mat_bark():
    m, t = newmat('PalmBark')
    o = t.obj()
    X, Y, Z = t.xyz(o)
    rings = t.m('FRACT', t.mul(t.add(Z, t.mul(t.noise(o, 3, 2).outputs[0], 0.04)), 7.0))
    ridge = t.mr(rings, 0.0, 0.25, 1.0, 0.0)
    n1 = t.noise(t.mapping(o, (5, 5, 0.6)), 4, 6).outputs[0]
    c = t.mixc(t.mr(n1, 0.35, 0.7), (0.11, 0.09, 0.07), (0.30, 0.27, 0.22))
    c = t.vm('SCALE', c, scale=t.sub(1.0, t.mul(ridge, 0.35)))
    t.out(t.bsdf(c, 0.9, normal=t.bump(t.add(t.mul(ridge, 0.8), t.mul(n1, 0.4)), 0.9, 0.02)))
    return m


def mat_frond(name, green=(0.05, 0.11, 0.022), tip=(0.17, 0.16, 0.04)):
    m, t = newmat(name)
    uv = t.n('ShaderNodeTexCoord').outputs['UV']
    U, V, _ = t.xyz(uv)
    oi = t.n('ShaderNodeObjectInfo')
    leaf = t.lt(t.m('FRACT', t.sub(t.mul(U, 44.0), t.mul(V, 1.4))), 0.6)
    edge = t.lt(V, t.sub(0.97, t.mul(t.m('FRACT', t.mul(U, 44.0)), 0.25)))
    alpha = t.mx(t.mul(leaf, edge), t.lt(V, 0.05))
    c = t.mixc(t.mr(U, 0.4, 1.0), green, tip)
    c = t.vm('SCALE', c, scale=t.add(0.75, t.mul(t.add(oi.outputs['Random'], t.noise(uv, 8, 2).outputs[0]), 0.35)))
    b = t.bsdf(c, 0.5, spec=0.35)
    tr = t.n('ShaderNodeBsdfTranslucent', i={'Color': t.vm('SCALE', c, scale=1.4)})
    mix = t.n('ShaderNodeMixShader', i={0: 0.3})
    t.s(mix.inputs[1], b); t.s(mix.inputs[2], tr)
    tp = t.n('ShaderNodeBsdfTransparent')
    mx2 = t.n('ShaderNodeMixShader')
    t.s(mx2.inputs[0], alpha); t.s(mx2.inputs[1], tp); t.s(mx2.inputs[2], mix)
    t.out(mx2)
    m.surface_render_method = 'DITHERED'
    try:
        m.use_transparent_shadow = True
    except Exception:
        pass
    return m


def mat_water():
    m, t = newmat('Sea')
    p = t.pos()
    n1 = t.noise(t.mapping(p, (0.06, 0.15, 1)), 1.0, 6, 0.55).outputs[0]
    wv = t.n('ShaderNodeTexWave', wave_type='BANDS', bands_direction='Y',
             i={'Vector': p, 'Scale': 0.05, 'Distortion': 6.0, 'Detail': 4.0}).outputs[1]
    fine = t.noise(t.mapping(p, (0.6, 1.2, 1)), 1.0, 4).outputs[0]
    h = t.add(t.add(t.mul(n1, 0.6), t.mul(wv, 0.25)), t.mul(fine, 0.15))
    dist = t.n('ShaderNodeCameraData').outputs['View Distance']
    att = t.mr(dist, 20.0, 900.0, 0.12, 0.015)
    t.out(t.bsdf((0.004, 0.016, 0.02), 0.02, spec=0.5, ior=1.333, normal=t.bump(h, att, 0.3)))
    return m


def mat_smoke():
    m, t = newmat('TyreSmoke')
    o = t.obj()
    oi = t.n('ShaderNodeObjectInfo')
    fall = t.mr(t.vm('LENGTH', o), 0.25, 1.0, 1.0, 0.0, smooth=True)
    nz = t.mr(t.noise(t.vm('ADD', o, t.vm('SCALE', (1, 1, 1), scale=t.mul(oi.outputs['Random'], 50))), 2.2, 4).outputs[0],
              0.35, 0.75)
    fade = t.n('ShaderNodeSeparateColor', i={'Color': oi.outputs['Color']}).outputs[0]
    dens = t.mul(t.mul(fall, nz), t.mul(fade, 7.0))
    v = t.n('ShaderNodeVolumePrincipled', i={'Color': (0.85, 0.85, 0.87), 'Density': dens, 'Anisotropy': 0.45})
    t.out(volume=v)
    return m


def build_materials():
    M['asphalt'] = mat_asphalt()
    M['line_w'] = mat_paint_line('LineWhite', (0.75, 0.75, 0.72))
    M['line_y'] = mat_paint_line('LineYellow', (0.8, 0.55, 0.06))
    M['pavers'] = mat_pavers()
    M['concrete'] = mat_concrete('Concrete')
    M['kerb'] = mat_concrete('Kerb', (0.55, 0.54, 0.52), 0.8)
    M['roof'] = mat_concrete('Roof', (0.38, 0.37, 0.36), 0.7)
    M['trim'] = mat_concrete('Trim', (0.70, 0.68, 0.64), 0.6)
    M['grass'] = mat_grass()
    M['rail'] = mat_simple('BalconyGlass', (0.05, 0.08, 0.08), 0.03, 0.6)
    M['metal'] = mat_simple('Metal', (0.35, 0.36, 0.37), 0.4, 0.8)
    M['pole'] = mat_simple('PolePaint', (0.035, 0.04, 0.045), 0.45, 0.3)
    M['plaster'] = [mat_plaster('Plaster_Cream', (0.80, 0.70, 0.55)), mat_plaster('Plaster_Peach', (0.86, 0.58, 0.44)),
                    mat_plaster('Plaster_Mint', (0.52, 0.74, 0.63)), mat_plaster('Plaster_White', (0.82, 0.81, 0.78)),
                    mat_plaster('Plaster_Salmon', (0.85, 0.48, 0.42)), mat_plaster('Plaster_Sky', (0.52, 0.66, 0.78)),
                    mat_plaster('Plaster_Sand', (0.70, 0.60, 0.43), frame=(0.15, 0.13, 0.12))]
    M['resi'] = [mat_plaster('Resi_White', (0.80, 0.80, 0.78), bw=3.0, winw=0.62, winh=0.6, shop=False),
                 mat_plaster('Resi_Beige', (0.72, 0.64, 0.52), bw=3.0, winw=0.62, winh=0.6, shop=False),
                 mat_plaster('Resi_Grey', (0.55, 0.56, 0.56), bw=3.0, winw=0.66, winh=0.6, shop=False)]
    M['glass'] = [mat_glass_tower('Glass_Teal', (0.20, 0.36, 0.37)), mat_glass_tower('Glass_Blue', (0.16, 0.24, 0.38)),
                  mat_glass_tower('Glass_Bronze', (0.36, 0.27, 0.19), mull=(0.18, 0.14, 0.11)),
                  mat_glass_tower('Glass_Silver', (0.42, 0.44, 0.47))]
    M['awn'] = [mat_awning('Awning_Red', (0.5, 0.04, 0.03), (0.8, 0.78, 0.72)),
                mat_awning('Awning_Teal', (0.02, 0.3, 0.3), (0.8, 0.78, 0.72)),
                mat_awning('Awning_Navy', (0.03, 0.05, 0.18), (0.75, 0.6, 0.2))]
    M['paint_red'] = mat_carpaint('Paint_HeroRed', (0.55, 0.012, 0.008))
    M['paint_police'] = mat_carpaint('Paint_Police', (0.01, 0.01, 0.01), police=True)
    M['paints'] = [mat_carpaint('Paint_White', (0.75, 0.75, 0.74)), mat_carpaint('Paint_Silver', (0.45, 0.46, 0.48)),
                   mat_carpaint('Paint_Black', (0.012, 0.012, 0.014)), mat_carpaint('Paint_Blue', (0.03, 0.08, 0.25)),
                   mat_carpaint('Paint_Teal', (0.02, 0.2, 0.2))]
    M['carglass'] = mat_simple('CarGlass', (0.008, 0.009, 0.011), 0.01)
    M['black'] = mat_simple('BlackPlastic', (0.018, 0.018, 0.02), 0.5)
    M['gblack'] = mat_simple('GlossBlack', (0.008, 0.008, 0.009), 0.08, coat=1.0)
    M['chrome'] = mat_simple('Chrome', (0.92, 0.92, 0.94), 0.06, 1.0)
    M['alloy'] = mat_simple('Alloy', (0.75, 0.76, 0.78), 0.18, 1.0)
    M['disc'] = mat_simple('BrakeDisc', (0.32, 0.31, 0.30), 0.35, 1.0)
    M['caliper'] = mat_simple('Caliper', (0.75, 0.32, 0.01), 0.3, coat=1.0)
    M['rubber'] = mat_rubber()
    M['head'] = mat_simple('Headlight', (0.6, 0.6, 0.6), 0.1, emit=(1.0, 0.96, 0.9), ed=6.0, en=45.0)
    M['tail'] = mat_simple('Taillight', (0.25, 0.0, 0.0), 0.1, emit=(1.0, 0.02, 0.01), ed=3.0, en=14.0)
    M['head_off'] = mat_simple('HeadlightOff', (0.5, 0.5, 0.52), 0.08, 0.6)
    M['tail_off'] = mat_simple('TaillightOff', (0.18, 0.0, 0.0), 0.08)
    M['plate'] = mat_simple('Plate', (0.8, 0.8, 0.78), 0.4)
    M['bark'] = mat_bark()
    M['frond'] = mat_frond('PalmFrond')
    M['frond_dead'] = mat_frond('PalmFrondDead', (0.16, 0.11, 0.05), (0.25, 0.19, 0.09))
    M['boot'] = mat_simple('PalmBoot', (0.12, 0.09, 0.06), 0.95)
    M['water'] = mat_water()
    M['smoke'] = mat_smoke()
    M['lamp_glow'] = mat_simple('LampGlow', (0.8, 0.8, 0.8), 0.3, emit=(1.0, 0.72, 0.42), ed=0.0, en=40.0)
    M['sig_red'] = mat_simple('SignalRed', (0.2, 0.0, 0.0), 0.2, emit=(1.0, 0.03, 0.01), ed=8.0, en=20.0)
    M['sig_green'] = mat_simple('SignalGreen', (0.0, 0.15, 0.05), 0.2, emit=(0.1, 1.0, 0.45), ed=8.0, en=20.0)
    M['sig_off'] = mat_simple('SignalOff', (0.03, 0.03, 0.03), 0.2)
    M['neon'] = [mat_emit('Neon_Pink', (1.0, 0.08, 0.45), 2.0, 30.0), mat_emit('Neon_Cyan', (0.1, 0.75, 1.0), 2.0, 30.0),
                 mat_emit('Neon_Purple', (0.55, 0.15, 1.0), 2.0, 30.0), mat_emit('Neon_Orange', (1.0, 0.4, 0.05), 2.0, 30.0),
                 mat_emit('Neon_Green', (0.2, 1.0, 0.35), 2.0, 30.0)]
    M['crown'] = mat_emit('CrownLight', (0.55, 0.8, 1.0), 0.0, 3.0)
    M['avi'] = mat_emit('AviationRed', (1.0, 0.02, 0.0), 0.5, 60.0)
    M['pol_red'] = mat_emit('PoliceRed', (1.0, 0.02, 0.02), 0.0, 0.0)
    M['pol_blue'] = mat_emit('PoliceBlue', (0.05, 0.15, 1.0), 0.0, 0.0)
    del NIGHT_KEYS[-2:]          # police bar is keyed by its own flash pattern
    M['board'] = mat_simple('SignBoard', (0.02, 0.02, 0.025), 0.4, 0.5)
    M['wood'] = mat_simple('Wood', (0.22, 0.13, 0.07), 0.7)
    M['hydrant'] = mat_simple('HydrantRed', (0.5, 0.03, 0.02), 0.4)
    M['ground_far'] = mat_concrete('FarGround', (0.12, 0.12, 0.11), 0.2)
    M['hill'] = mat_simple('Hills', (0.05, 0.06, 0.035), 0.95)
    M['hull'] = mat_simple('Hull', (0.8, 0.8, 0.8), 0.25, coat=1.0)


# ================================================================== SKY, SUN, ATMOSPHERE
SUN_EL = rad(16.0)
SUN_ROT = rad(75.0)          # sky azimuth; sun sits toward (-sin r, cos r) = west-north-west
SKY_STRENGTH = 0.20
# The physical sky is in real-world radiance, so the matching sun lamp needs a large value
# (calibrated by test renders: ~130 gives a golden-hour sun:sky ratio of roughly 3:1).
SUN_ENERGY = 130.0
SUN_COL = (1.0, 0.52, 0.26)
DAY_EXPOSURE = -1.6


def sun_dir(el, rot):
    return Vector((-math.cos(el) * math.sin(rot), math.cos(el) * math.cos(rot), math.sin(el)))


def build_world():
    w = bpy.data.worlds.new('World')
    scene.world = w
    if w.node_tree is None:
        w.use_nodes = True
    t = NT(w.node_tree)
    night = t.night()
    skies = []
    for disc in (False, True):
        s = t.n('ShaderNodeTexSky')
        s.sky_type = 'MULTIPLE_SCATTERING'
        s.sun_disc = disc
        s.sun_elevation = SUN_EL
        s.sun_rotation = SUN_ROT
        s.sun_size = rad(0.545)
        for k, v in (('altitude', 20.0), ('air_density', 1.0), ('aerosol_density', 1.8), ('ozone_density', 1.0)):
            try:
                setattr(s, k, v)
            except Exception:
                pass
        skies.append(s)
    lp = t.n('ShaderNodeLightPath')
    # camera sees the sun disc; lighting uses the disc-free sky + the matched sun lamp (no double sun)
    day = t.mixc(lp.outputs['Is Camera Ray'], skies[0].outputs[0], skies[1].outputs[0])
    day = t.vm('SCALE', day, scale=SKY_STRENGTH)
    # night: deep blue gradient + orange city glow at the horizon + procedural stars
    d = t.n('ShaderNodeTexCoord').outputs['Generated']
    dz = t.xyz(d)[2]
    ncol = t.mixc(t.mr(dz, -0.05, 0.35, 0.0, 1.0, smooth=True), (0.030, 0.022, 0.020), (0.0025, 0.004, 0.011))
    vor = t.n('ShaderNodeTexVoronoi', i={'Vector': d, 'Scale': 420.0})
    star = t.mul(t.mr(vor.outputs[0], 0.0, 0.06, 1.0, 0.0),
                 t.gt(t.n('ShaderNodeSeparateColor', i={'Color': vor.outputs[1]}).outputs[0], 0.9))
    star = t.mul(star, t.mr(dz, 0.05, 0.3))
    ncol = t.vm('ADD', ncol, t.vm('SCALE', (1, 1, 1), scale=t.mul(star, 0.6)))
    col = t.mixc(night, day, ncol)
    bg = t.n('ShaderNodeBackground', i={'Color': col, 'Strength': 1.0})
    t.out(bg, world=True)
    # Atmosphere: EEVEE 5.x treats a *world* volume as infinite and swallows sun + sky light,
    # so the aerial haze is a huge volume box around the whole scene instead.
    hm, ht = newmat('Haze')
    hz = ht.pos()
    hfall = ht.mr(ht.xyz(hz)[2], 0.0, 260.0, 1.0, 0.25)          # denser near the ground / sea
    hv = ht.n('ShaderNodeVolumePrincipled', i={'Color': (0.85, 0.88, 0.95), 'Anisotropy': 0.3})
    dn = ht.night(0.0005, 0.0004)
    ht.s(hv.inputs['Density'], ht.mul(dn, hfall))
    ht.out(volume=hv)
    hb = MB(); hb.box(-1400, -2000, -2.0, 3000, 2000, 600, 0)
    hb.obj('HazeVolume', [hm])

    sd = bpy.data.lights.new('Sun', 'SUN')
    sd.energy = SUN_ENERGY; sd.color = SUN_COL; sd.angle = rad(0.8)
    sun = link(bpy.data.objects.new('Sun', sd))
    sun.rotation_euler = sun_dir(SUN_EL, SUN_ROT).to_track_quat('Z', 'Y').to_euler()
    moon = sun_dir(rad(38), rad(-120)).to_track_quat('Z', 'Y').to_euler()
    LIGHT_KEYS.append((sd, 'energy', SUN_ENERGY, 0.08))
    LIGHT_KEYS.append((sd, 'color', SUN_COL, (0.55, 0.65, 1.0)))
    LIGHT_KEYS.append((sun, 'rotation_euler', tuple(sun.rotation_euler), tuple(moon)))
    LIGHT_KEYS.append((scene.view_settings, 'exposure', DAY_EXPOSURE, 0.6))


def add_light(name, typ, loc, energy, color=(1, 1, 1), size=0.1, shadow=False, rot=None, data=None, parent=None):
    if data is None:
        data = bpy.data.lights.new(name, typ)
        data.energy = energy; data.color = color; data.use_shadow = shadow
        if typ == 'AREA':
            data.size = size
        else:
            data.shadow_soft_size = size
    ob = link(bpy.data.objects.new(name, data))
    ob.location = loc
    if rot is not None:
        ob.rotation_euler = rot
    if parent:
        ob.parent = parent
    return ob


def aim(direction):
    return Vector(direction).to_track_quat('-Z', 'Y').to_euler()


# ================================================================== CARS
SPORT = dict(
    L=(-2.25, 2.25), wr=0.34, track=0.835, axles=(1.38, -1.30),
    zb=[(-2.25, 0.36), (-2.05, 0.24), (-1.7, 0.19), (-1.2, 0.17), (1.2, 0.16), (1.75, 0.17), (2.05, 0.2), (2.25, 0.27)],
    belt=[(-2.25, 0.78), (-2.05, 0.90), (-1.55, 0.95), (-1.0, 0.93), (-0.3, 0.90), (0.5, 0.86), (1.1, 0.80),
          (1.6, 0.74), (2.0, 0.66), (2.25, 0.54)],
    w=[(-2.25, 0.80), (-2.05, 0.92), (-1.5, 0.99), (-1.1, 0.985), (-0.5, 0.95), (0.4, 0.945), (1.2, 0.965),
       (1.75, 0.93), (2.1, 0.85), (2.25, 0.72)],
    cab=[(-2.3, -0.05), (-2.0, 0.0), (-1.75, 0.03), (-1.35, 0.12), (-0.8, 0.235), (-0.2, 0.28), (0.3, 0.265),
         (0.65, 0.17), (0.95, 0.07), (1.2, 0.0), (1.5, -0.05)],
    side=(-1.45, 0.95), ws=(0.42, 1.2), rw=(-1.85, -0.7), spoiler=True)
SEDAN = dict(
    L=(-2.35, 2.35), wr=0.33, track=0.80, axles=(1.42, -1.38),
    zb=[(-2.35, 0.42), (-2.15, 0.28), (-1.8, 0.22), (1.8, 0.21), (2.15, 0.26), (2.35, 0.36)],
    belt=[(-2.35, 0.86), (-2.1, 0.98), (-1.5, 1.0), (0.0, 0.97), (1.0, 0.92), (1.7, 0.86), (2.15, 0.80), (2.35, 0.66)],
    w=[(-2.35, 0.78), (-2.1, 0.88), (-1.5, 0.92), (0.0, 0.92), (1.5, 0.91), (2.1, 0.85), (2.35, 0.72)],
    cab=[(-2.3, -0.05), (-2.0, 0.0), (-1.75, 0.05), (-1.3, 0.30), (-0.9, 0.42), (0.0, 0.45), (0.5, 0.43),
         (0.95, 0.25), (1.3, 0.05), (1.5, 0.0), (1.8, -0.05)],
    side=(-1.55, 1.0), ws=(0.55, 1.35), rw=(-1.8, -0.95), spoiler=False)

SUB = 4
CAR_CACHE = {}


def car_body_mb(spec):
    PAINT, GLASS, BLACK, GBLACK = 0, 1, 2, 3
    L0, L1 = spec['L']
    NST = 70
    xs = [L0 + (L1 - L0) * (0.5 - 0.5 * math.cos(pi * i / (NST - 1))) for i in range(NST)]
    rings = []
    for x in xs:
        b = spline(spec['zb'], x); t = spline(spec['belt'], x); W = spline(spec['w'], x)
        cab = max(0.0, spline(spec['cab'], x)); top = t + 0.055 + cab; c = clamp(cab / 0.16)
        half = [(0, b), (0.78 * W, b), (0.965 * W, b + 0.09), (W, b + 0.45 * (t - b)), (0.975 * W, t - 0.10),
                (0.90 * W, t - 0.015), (lerp(0.76, 0.82, c) * W, t + 0.03),
                (lerp(0.45, 0.66, c) * W, lerp(t + 0.05, top - 0.06, c)),
                (lerp(0.22, 0.42, c) * W, lerp(t + 0.058, top - 0.012, c)), (0, max(t + 0.06, top))]
        loop = half + [(-y, z) for (y, z) in reversed(half[1:-1])]
        rings.append([x, cr_closed(loop, SUB), b, t, c])

    def shrink(r, s, dx):
        x, pts, b, t, c = r; zc = (b + t) / 2
        return [x + dx, [(y * s, zc + (z - zc) * s) for (y, z) in pts], b, t, 0.0]
    caps = [(0.85, 0.03), (0.6, 0.052), (0.25, 0.066)]
    rings = [shrink(rings[0], s, -d) for s, d in reversed(caps)] + rings + [shrink(rings[-1], s, d) for s, d in caps]
    mb = MB()
    n = len(rings[0][1])
    for x, pts, b, t, c in rings:
        for (y, z) in pts:
            mb.v.append((x, y, z))
    for i in range(len(rings) - 1):
        xm = (rings[i][0] + rings[i + 1][0]) / 2
        cm = min(rings[i][4], rings[i + 1][4])
        for j in range(n):
            j2 = (j + 1) % n
            seg = j // SUB; sb = j % SUB
            hs, sb = (seg, sb) if seg <= 8 else (17 - seg, SUB - 1 - sb)
            mat = PAINT
            if hs == 0:
                mat = BLACK
            elif hs == 6 and cm > 0.45 and spec['side'][0] < xm < spec['side'][1]:
                mat = GBLACK if sb == 0 else GLASS
            elif hs in (7, 8) and cm > 0.10:
                if spec['ws'][0] < xm < spec['ws'][1] or spec['rw'][0] < xm < spec['rw'][1]:
                    mat = GBLACK if (hs == 7 and sb == 0) else GLASS
            mb.face([i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j], mat)
    for r_i, sign in ((0, -1), (len(rings) - 1, 1)):
        x, pts, b, t, c = rings[r_i]
        ci = mb.addv((x + sign * 0.004, 0, (b + t) / 2))
        for j in range(n):
            j2 = (j + 1) % n
            a, bb = r_i * n + j, r_i * n + j2
            mb.face([ci, bb, a] if sign > 0 else [ci, a, bb], PAINT)
    return mb


def car_parts(spec, name, hero):
    """Build (once per spec) body mesh with wheel arches cut + detail mesh. Returns cached data."""
    key = (name, hero)
    if key in CAR_CACHE:
        return CAR_CACHE[key]
    mb = car_body_mb(spec)
    bvh = BVHTree.FromPolygons(mb.v, mb.f)
    body = mb.obj(name + '_body', [M['paint_red'], M['carglass'], M['black'], M['gblack']], smooth=True)
    wr = spec['wr']
    cut = MB()
    for ax in spec['axles']:
        for sgn in (1, -1):
            cut.cyl((ax, sgn * 0.60, wr), (0, sgn, 0), wr + 0.055, 0.8, 32, 0)
    cutter = cut.obj(name + '_cut', [M['black']])
    mod = body.modifiers.new('arches', 'BOOLEAN')
    mod.operation = 'DIFFERENCE'; mod.object = cutter
    try:
        mod.solver = 'EXACT'; mod.material_mode = 'TRANSFER'
    except Exception:
        pass
    dg = bpy.context.evaluated_depsgraph_get()
    newme = bpy.data.meshes.new_from_object(body.evaluated_get(dg))
    body.modifiers.clear()
    old = body.data; body.data = newme
    bpy.data.meshes.remove(old)
    bpy.data.objects.remove(cutter)
    newme.shade_smooth()
    try:
        newme.set_sharp_from_angle(angle=rad(50))
    except Exception:
        pass
    bodyme = newme
    bpy.data.objects.remove(body)

    # --- details placed on the surface by ray casting the body
    BLACK, GBLACK, CHROME, HEAD, TAIL, PLATE = range(6)
    d = MB()
    belt = lambda x: spline(spec['belt'], x)

    def hit(o, dvec):
        r = bvh.ray_cast(Vector(o), Vector(dvec))
        return (r[0], r[1]) if r[0] is not None else (None, None)

    def strip(ys, z, xfrom, dx, hx, hz, mat, gap=1.05, push=0.004):
        for k in range(len(ys)):
            p, nrm = hit((xfrom, ys[k], z), (dx, 0, 0))
            if p is None:
                continue
            hy = abs(ys[1] - ys[0]) * 0.5 * gap
            ax = nrm.normalized(); up = Vector((0, 0, 1)); ay = up.cross(ax).normalized(); az = ax.cross(ay)
            d.obox(p + ax * (push), ax, ay, az, hx, hy, hz, mat)
    lin = lambda a, b, n: [a + (b - a) * i / (n - 1) for i in range(n)]
    L0, L1 = spec['L']
    zh = belt(L1 - 0.2) - 0.07
    for sgn in (1, -1):
        strip(lin(sgn * 0.42, sgn * 0.80, 9), zh, 4.0, -1, 0.02, 0.05, HEAD)        # headlight units
        strip(lin(sgn * 0.45, sgn * 0.78, 9), zh + 0.065, 4.0, -1, 0.012, 0.008, HEAD)   # DRL strip
    strip(lin(-0.86, 0.86, 26), belt(L0 + 0.15) - 0.06, -4.0, 1, 0.015, 0.022, TAIL)   # full-width tail bar
    pn, _ = hit((4.0, 0.0, 0.31), (-1, 0, 0))                                              # lower intake
    if pn is not None:
        d.box(pn.x - 0.25, -0.5, 0.25, pn.x + 0.004, 0.5, 0.36, GBLACK)
    strip(lin(-0.26, 0.26, 4), 0.47, -4.0, 1, 0.012, 0.06, PLATE)                       # rear plate
    d.box(L0 + 0.05, -0.72, 0.13, L0 + 0.5, 0.72, 0.24, BLACK)                           # diffuser
    for sgn in (1, -1):
        d.cyl((L0 + 0.12, sgn * 0.38, 0.27), (-1, 0, 0), 0.045, 0.12, 16, CHROME)       # exhaust tips
        p, nrm = hit((0.62, sgn * 2.0, belt(0.62) + 0.06), (0, -sgn, 0))
        if p is not None:                                                                  # mirrors
            c = p + Vector((0, sgn * 0.16, 0.03))
            d.sphere(c, (0.11, 0.08, 0.055), 12, 8, GBLACK)
            d.box(c.x - 0.03, p.y, c.z - 0.02, c.x + 0.03, c.y, c.z + 0.0, GBLACK)
    if spec.get('spoiler'):
        z = belt(L0 + 0.25) + 0.13
        d.box(L0 + 0.12, -0.82, z, L0 + 0.40, 0.82, z + 0.025, GBLACK)
        for sgn in (1, -1):
            d.box(L0 + 0.22, sgn * 0.5 - 0.02, z - 0.13, L0 + 0.30, sgn * 0.5 + 0.02, z, GBLACK)
    detme = d.mesh(name + '_det', [M['black'], M['gblack'], M['chrome'], M['head'], M['tail'], M['plate']], smooth=False)
    info = dict(body=bodyme, det=detme, head_pos=[], tail_z=belt(L0 + 0.15) - 0.06, zh=zh)
    for sgn in (1, -1):
        p, n_ = hit((4.0, sgn * 0.62, zh), (-1, 0, 0))
        info['head_pos'].append(p if p is not None else Vector((L1, sgn * 0.62, zh)))
    CAR_CACHE[key] = info
    return info


WHEEL = {}


def wheel_meshes():
    mb = MB()
    prof = [(0.235, 0.112), (0.285, 0.13), (0.322, 0.128), (0.337, 0.113), (0.343, 0.07), (0.344, 0.0),
            (0.343, -0.07), (0.337, -0.113), (0.322, -0.128), (0.285, -0.13), (0.235, -0.112)]
    mb.lathe(prof, 48, 0)
    WHEEL['tyre'] = mb.mesh('Tyre', [M['rubber']], smooth=True)
    mb = MB()
    mb.lathe([(0.234, -0.125), (0.231, -0.105), (0.228, 0.095), (0.236, 0.105), (0.239, 0.122), (0.226, 0.127),
              (0.206, 0.113)], 48, 0)
    mb.cyl((0, 0.07, 0), (0, 1, 0), 0.075, 0.05, 24, 1)
    mb.cyl((0, 0.12, 0), (0, 1, 0), 0.042, 0.012, 16, 2)
    for k in range(5):
        for off in (-0.12, 0.12):
            a = k * 2 * pi / 5 + off
            dvec = Vector((math.cos(a), 0, math.sin(a)))
            ay = Vector((0, 1, 0)); az = dvec.cross(ay)
            mb.obox(dvec * 0.142 + Vector((0, 0.103, 0)), dvec, ay, az, 0.07, 0.014, 0.016, 1)
    mb.cyl((0, -0.03, 0), (0, 1, 0), 0.19, 0.026, 40, 3)
    WHEEL['rim'] = mb.mesh('Rim', [M['chrome'], M['alloy'], M['black'], M['disc']], smooth=True, sharp=35)
    mb = MB()
    c = Vector((-0.13, 0.025, 0.11)); ax = Vector((0.76, 0, 0.65)); ay = Vector((0, 1, 0)); az = ax.cross(ay)
    mb.obox(c, ax, ay, az, 0.075, 0.03, 0.035, 0)
    WHEEL['caliper'] = mb.mesh('Caliper', [M['caliper']])


CARS = []


def build_car(name, spec, paint, hero=False, police=False):
    info = car_parts(spec, 'Sport' if spec is SPORT else 'Sedan', hero or police)
    root = empty(name)
    rig = empty(name + '_rig', parent=root)
    body = inst(name + '_body', info['body'], parent=rig)
    body.material_slots[0].link = 'OBJECT'; body.material_slots[0].material = paint
    det = inst(name + '_det', info['det'], parent=rig)
    if not (hero or police):
        for i, mname in ((3, 'head_off'), (4, 'tail_off')):
            det.material_slots[i].link = 'OBJECT'; det.material_slots[i].material = M[mname]
    wheels = []
    for ax in spec['axles']:
        for sgn in (1, -1):
            st = empty('%s_steer_%d_%d' % (name, ax > 0, sgn), (ax, sgn * spec['track'], spec['wr']), root)
            st.scale = (1, sgn, 1)
            sp = empty(st.name + '_spin', parent=st)
            s = spec['wr'] / 0.344
            inst(st.name + '_tyre', WHEEL['tyre'], scale=(s, 1, s), parent=sp)
            inst(st.name + '_rim', WHEEL['rim'], scale=(s, 1, s), parent=sp)
            inst(st.name + '_cal', WHEEL['caliper'], parent=st)
            wheels.append((st, sp, ax > 0))
    car = dict(root=root, rig=rig, wheels=wheels, spec=spec, info=info)
    CARS.append(car)
    return car


# ================================================================== PALMS
PALMS = []


def palm_mesh(H, lean, seed):
    rnd = random.Random(seed)
    mb = MB()
    NS, NR = 30, 10
    for i in range(NS + 1):
        s = i / NS
        cx, cz = lean * s * s, H * s
        r = 0.21 - 0.07 * s + 0.22 * math.exp(-s * 22) + (0.012 if i % 2 else 0.0)
        for k in range(NR):
            a = 2 * pi * k / NR
            mb.v.append((cx + r * math.cos(a), r * math.sin(a), cz))
    for i in range(NS):
        for k in range(NR):
            k2 = (k + 1) % NR
            mb.face([i * NR + k, i * NR + k2, (i + 1) * NR + k2, (i + 1) * NR + k], 0)
    T = Vector((lean, 0, H))
    mb.sphere(T + Vector((0, 0, 0.15)), (0.42, 0.42, 0.62), 10, 7, 2)
    up = Vector((0, 0, 1))
    nf = 18
    for f in range(nf + 4):
        dead = f >= nf
        a = f * rad(137.5) + rnd.uniform(-0.2, 0.2)
        if dead:
            e = rad(rnd.uniform(-80, -65)); Lf = rnd.uniform(2.2, 3.0)
        else:
            e = rad(lerp(62, -18, f / nf) + rnd.uniform(-8, 8)); Lf = rnd.uniform(3.4, 4.3) * (0.8 + H / 60)
        h = Vector((math.cos(a), math.sin(a), 0))
        g = 0.10 if not dead else 0.02
        NSEG = 14
        prev = None
        base = len(mb.v)
        for i in range(NSEG + 1):
            s = i / NSEG
            p = T + Vector((0, 0, 0.35)) + h * (Lf * s * math.cos(e)) + up * (Lf * s * math.sin(e) - g * (Lf * s) ** 2)
            s2 = min(1.0, (i + 1) / NSEG)
            p2 = T + Vector((0, 0, 0.35)) + h * (Lf * s2 * math.cos(e)) + up * (Lf * s2 * math.sin(e) - g * (Lf * s2) ** 2)
            tan = (p2 - p) if i < NSEG else (p - prev)
            prev = p
            side = tan.cross(up).normalized() if tan.length > 1e-6 else h.cross(up)
            w = 0.62 * (Lf / 3.8) * (math.sin(pi * min(1.0, s * 1.02)) ** 0.6) * (0.0 if s < 0.06 else 1.0)
            fold = rad(28)
            for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
                q = p + side * (v * w * math.cos(fold)) - up * (abs(v) * w * math.sin(fold) * (1.0 if abs(v) > 0.6 else 0.7))
                mb.v.append(tuple(q))
        for i in range(NSEG):
            for j in range(4):
                a0 = base + i * 5 + j; b0 = base + (i + 1) * 5 + j
                v0 = abs([-1.0, -0.5, 0.0, 0.5, 1.0][j]); v1 = abs([-1.0, -0.5, 0.0, 0.5, 1.0][j + 1])
                s0 = i / NSEG; s1 = (i + 1) / NSEG
                mb.face([a0, a0 + 1, b0 + 1, b0], 3 if dead else 1, uv=[(s0, v0), (s0, v1), (s1, v1), (s1, v0)])
    return mb.mesh('Palm_%d' % seed, [M['bark'], M['frond'], M['boot'], M['frond_dead']], smooth=True)


def build_palm_variants():
    for k, (H, lean) in enumerate([(11.0, 0.6), (13.5, -0.9), (9.0, 0.35), (15.5, 1.3), (12.0, 1.8)]):
        PALMS.append(palm_mesh(H, lean, 100 + k))


def palm(x, y, z=0.15, s=None):
    me = random.choice(PALMS)
    s = s or random.uniform(0.85, 1.15)
    return inst('palm', me, (x, y, z), (0, 0, random.uniform(0, 2 * pi)), (s, s, s))


# ================================================================== STREET FURNITURE
FURN = {}


def build_furniture_meshes():
    mb = MB()                                  # street lamp: pole + arm toward +X + head
    mb.cyl((0, 0, 0.15), (0, 0, 1), 0.11, 0.6, 12, 0, r2=0.09)
    mb.cyl((0, 0, 0.75), (0, 0, 1), 0.085, 8.0, 12, 0, r2=0.06)
    mb.cyl((0, 0, 8.6), (1, 0, 0.12), 0.05, 2.2, 8, 0)
    mb.box(1.8, -0.18, 8.72, 2.55, 0.18, 8.92, 0)
    mb.box(1.84, -0.14, 8.69, 2.51, 0.14, 8.72, 1)
    FURN['lamp'] = mb.mesh('StreetLamp', [M['pole'], M['lamp_glow']], smooth=True, sharp=40)
    for state in ('red', 'green'):            # traffic signal mast arm toward +X
        mb = MB()
        mb.cyl((0, 0, 0.15), (0, 0, 1), 0.14, 6.8, 12, 0, r2=0.11)
        mb.cyl((0, 0, 6.5), (1, 0, 0), 0.07, 7.0, 8, 0)
        for hx in (3.6, 6.4):
            mb.box(hx - 0.2, -0.17, 5.3, hx + 0.2, 0.17, 6.45, 0)
            for k, col in enumerate(('red', 'amber', 'green')):
                zc = 6.15 - k * 0.36
                mat = 2 if (col == state == 'red') else 3 if (col == state == 'green') else 1
                mb.cyl((hx, -0.17, zc), (0, -1, 0), 0.12, 0.02, 14, mat)
        mb.box(-0.2, -0.17, 2.4, 0.2, 0.17, 3.4, 0)
        for k, col in enumerate(('red', 'amber', 'green')):
            mat = 2 if (col == state == 'red') else 3 if (col == state == 'green') else 1
            mb.cyl((0, -0.17, 3.15 - k * 0.33), (0, -1, 0), 0.1, 0.02, 12, mat)
        FURN['sig_' + state] = mb.mesh('Signal_' + state, [M['pole'], M['sig_off'], M['sig_red'], M['sig_green']])
    mb = MB()
    mb.cyl((0, 0, 0.15), (0, 0, 1), 0.13, 0.55, 12, 0); mb.sphere((0, 0, 0.72), (0.13, 0.13, 0.1), 10, 6, 0)
    mb.cyl((0, -0.2, 0.5), (0, 1, 0), 0.05, 0.4, 8, 0)
    FURN['hydrant'] = mb.mesh('Hydrant', [M['hydrant']], smooth=True)
    mb = MB()
    mb.box(-0.9, -0.22, 0.55, 0.9, 0.22, 0.6, 0); mb.box(-0.9, 0.2, 0.6, 0.9, 0.25, 1.0, 0)
    for x in (-0.75, 0.75):
        mb.box(x - 0.04, -0.2, 0.15, x + 0.04, 0.2, 0.55, 1)
    FURN['bench'] = mb.mesh('Bench', [M['wood'], M['pole']])
    mb = MB()
    mb.cyl((0, 0, 0.15), (0, 0, 1), 0.1, 0.9, 12, 0)
    FURN['bollard'] = mb.mesh('Bollard', [M['pole']], smooth=True)


LAMP_DATA = None


def street_lamp(x, y, facing):
    """facing: angle (rad) the arm points to."""
    global LAMP_DATA
    inst('lamp', FURN['lamp'], (x, y, 0), (0, 0, facing))
    hx = x + math.cos(facing) * 2.18; hy = y + math.sin(facing) * 2.18
    if LAMP_DATA is None:
        LAMP_DATA = bpy.data.lights.new('StreetLamp', 'SPOT')
        LAMP_DATA.energy = 0.0; LAMP_DATA.color = (1.0, 0.72, 0.45); LAMP_DATA.use_shadow = False
        LAMP_DATA.spot_size = rad(125); LAMP_DATA.spot_blend = 0.6; LAMP_DATA.shadow_soft_size = 0.25
        LIGHT_KEYS.append((LAMP_DATA, 'energy', 0.0, 1800.0))
    add_light('lampL', 'SPOT', (hx, hy, 8.6), 0, data=LAMP_DATA, rot=(0, 0, 0))


# ================================================================== BUILDINGS
FAC, ROOF, TRIM, RAIL, METAL, AWN = range(6)
DOWNTOWN = Vector((55, -150, 0))


def parapet(mb, r, z, hgt=1.1, th=0.35):
    x0, y0, x1, y1 = r
    mb.box(x0, y0, z, x1, y0 + th, z + hgt, TRIM); mb.box(x0, y1 - th, z, x1, y1, z + hgt, TRIM)
    mb.box(x0, y0, z, x0 + th, y1, z + hgt, TRIM); mb.box(x1 - th, y0, z, x1, y1, z + hgt, TRIM)


def rooftop(mb, r, z, n=3):
    x0, y0, x1, y1 = r
    for _ in range(n):
        w = random.uniform(2, min(7, (x1 - x0) * 0.4)); d = random.uniform(2, min(6, (y1 - y0) * 0.4))
        cx = random.uniform(x0 + w / 2 + 1, x1 - w / 2 - 1); cy = random.uniform(y0 + d / 2 + 1, y1 - d / 2 - 1)
        mb.box(cx - w / 2, cy - d / 2, z, cx + w / 2, cy + d / 2, z + random.uniform(1.2, 3.5), METAL, ROOF)


def b_glass(mb, r, h):
    tiers = random.choice([1, 2, 2, 3, 3])
    fr = {1: [1.0], 2: [0.62, 0.38], 3: [0.5, 0.3, 0.2]}[tiers]
    z = 0.15; r = list(r)
    for f in fr:
        z1 = z + f * h
        mb.box(r[0], r[1], z, r[2], r[3], z1, FAC, ROOF)
        parapet(mb, r, z1, 1.2)
        w = r[2] - r[0]; d = r[3] - r[1]
        sx = random.uniform(0.08, 0.2) * w; sy = random.uniform(0.08, 0.2) * d
        if min(w - 2 * sx, d - 2 * sy) < 9:
            break
        k = random.uniform(0.4, 1.6); k2 = random.uniform(0.4, 1.6)
        r = [r[0] + sx * k, r[1] + sy * k2, r[2] - sx * (2 - k), r[3] - sy * (2 - k2)]
        z = z1
    rooftop(mb, r, z1, random.randint(1, 3))
    if random.random() < 0.4:
        cx, cy = (r[0] + r[2]) / 2, (r[1] + r[3]) / 2
        mb.cyl((cx, cy, z1), (0, 0, 1), 0.5, random.uniform(10, 25), 8, METAL, r2=0.12)
    return z1


def b_res(mb, r, h):
    x0, y0, x1, y1 = r
    mb.box(x0, y0, 0.15, x1, y1, h, FAC, ROOF)
    parapet(mb, r, h, 1.1); rooftop(mb, r, h, 2)
    fl = 3.3; n = int((h - 0.15) / fl)
    sides = [('y', y0, -1, x0, x1), ('y', y1, 1, x0, x1), ('x', x0, -1, y0, y1), ('x', x1, 1, y0, y1)]
    for axis, c, sg, a, b in sides:
        if random.random() < 0.25:
            continue
        L = b - a; spans = []
        k = max(1, int(L / 9))
        for i in range(k):
            m0 = a + L * (i + 0.5) / k; hw = min(L / k * 0.35, random.uniform(1.8, 3.2))
            spans.append((m0 - hw, m0 + hw))
        for f in range(1, n):
            zb = 0.15 + f * fl
            for s0, s1 in spans:
                if axis == 'y':
                    mb.box(s0, c, zb, s1, c + sg * 1.4, zb + 0.2, TRIM)
                    mb.box(s0, c + sg * 1.36, zb + 0.2, s1, c + sg * 1.4, zb + 1.2, RAIL)
                else:
                    mb.box(c, s0, zb, c + sg * 1.4, s1, zb + 0.2, TRIM)
                    mb.box(c + sg * 1.36, s0, zb + 0.2, c + sg * 1.4, s1, zb + 1.2, RAIL)
    return h


def b_mid(mb, r, h, front=None):
    x0, y0, x1, y1 = r
    mb.box(x0, y0, 0.15, x1, y1, h, FAC, ROOF)
    mb.box(x0 - 0.4, y0 - 0.4, h - 0.7, x1 + 0.4, y1 + 0.4, h - 0.2, TRIM)
    parapet(mb, r, h - 0.2, 0.9, 0.3)
    mb.box(x0 - 0.15, y0 - 0.15, 4.45, x1 + 0.15, y1 + 0.15, 4.75, TRIM)
    if random.random() < 0.6:
        cx, cy = random.uniform(x0 + 3, x1 - 3), random.uniform(y0 + 3, y1 - 3)
        mb.cyl((cx, cy, h - 0.2), (0, 0, 1), 1.3, 2.8, 12, METAL)
    rooftop(mb, r, h - 0.2, 2)
    if front:
        axis, c, sg, a, b = front
        n = max(1, int((b - a) / 4.8))
        for i in range(n):
            s0 = a + (b - a) * i / n + 0.35; s1 = a + (b - a) * (i + 1) / n - 0.35
            if axis == 'y':
                p = [mb.addv((s0, c, 4.15)), mb.addv((s1, c, 4.15)), mb.addv((s1, c + sg * 1.6, 3.45)), mb.addv((s0, c + sg * 1.6, 3.45))]
                q = [p[3], p[2], mb.addv((s1, c + sg * 1.6, 3.2)), mb.addv((s0, c + sg * 1.6, 3.2))]
            else:
                p = [mb.addv((c, s0, 4.15)), mb.addv((c, s1, 4.15)), mb.addv((c + sg * 1.6, s1, 3.45)), mb.addv((c + sg * 1.6, s0, 3.45))]
                q = [p[3], p[2], mb.addv((c + sg * 1.6, s1, 3.2)), mb.addv((c + sg * 1.6, s0, 3.2))]
            mb.face(p, AWN); mb.face(q, AWN)
    return h


SIGN_NAMES = ['LUNA LOUNGE', 'MOTEL AZUL', 'KAI NOODLES', 'SOLAR CLUB', 'BAR CORAL', 'HOTEL MARISOL', 'PALM DINER',
              'NEON TACO', 'CLUB TROPIK', 'SALTWATER', 'VELVET ROOM', 'CASA BRISA', 'DRIVE-IN 24', 'PINK PELICAN',
              'ORBIT ARCADE', 'BLUE MARLIN']
BLADE = ['HOTEL', 'BAR', 'CAFE', 'OPEN', 'CLUB', '24H']
sign_i = [0]


def text_obj(body, size, mat, loc, rot, extrude=0.03):
    cu = bpy.data.curves.new('txt', 'FONT')
    cu.body = body; cu.size = size; cu.align_x = 'CENTER'; cu.align_y = 'CENTER'
    cu.extrude = extrude; cu.bevel_depth = 0.006
    ob = link(bpy.data.objects.new('sign_' + body.replace('\n', ''), cu))
    ob.data.materials.append(mat)
    ob.location = loc; ob.rotation_euler = rot
    return ob


def neon_sign(cx, cy, normal_y, width, strong=True):
    """Sign above a shopfront on a facade whose outward normal is +/-Y."""
    name = SIGN_NAMES[sign_i[0] % len(SIGN_NAMES)]; sign_i[0] += 1
    k = random.randrange(len(M['neon'])); mat = M['neon'][k]
    col = mat.node_tree.nodes['Emission'].inputs['Color'].default_value
    size = min(1.25, width * 0.85 / max(4, len(name)) * 1.6)
    rotz = 0.0 if normal_y < 0 else pi
    y = cy + normal_y * 0.12
    mb = MB()
    mb.box(cx - width * 0.42, cy, 5.0, cx + width * 0.42, cy + normal_y * 0.1, 6.5, 0)
    mb.obj('signboard', [M['board']])
    text_obj(name, size, mat, (cx, y + normal_y * 0.02, 5.75), (rad(90), 0, rotz))
    if random.random() < 0.45:     # vertical blade sign sticking out of the facade
        bx = cx + random.choice((-1, 1)) * width * 0.35
        mb = MB(); mb.box(bx - 0.08, cy, 7.0, bx + 0.08, cy + normal_y * 1.3, 11.5, 0); mb.obj('blade', [M['board']])
        word = random.choice(BLADE)
        m2 = M['neon'][(k + 2) % len(M['neon'])]
        for sx in (-1, 1):
            text_obj('\n'.join(word), 0.62, m2, (bx + sx * 0.1, cy + normal_y * 0.65, 9.25), (rad(90), 0, sx * pi / 2))
    if strong:
        ld = add_light('neonL', 'POINT', (cx, cy + normal_y * 1.2, 5.6), 0.0, tuple(col[:3]), size=0.6)
        LIGHT_KEYS.append((ld.data, 'energy', 0.0, 450.0))
        sl = add_light('shopL', 'AREA', (cx, cy + normal_y * 0.6, 3.8), 0.0, (1.0, 0.75, 0.5), size=width * 0.7,
                       rot=(rad(90) * (-normal_y) + 0 * 0, 0, 0))
        sl.rotation_euler = aim((0, normal_y, -0.8))
        LIGHT_KEYS.append((sl.data, 'energy', 0.0, 260.0))


class Acc:
    """Merges many small meshes into one object. Integrated GPUs drop draws when a scene has
    hundreds of multi-material objects, so each city block becomes a single mesh."""
    def __init__(self):
        self.mb = MB(); self.mats = []

    def add(self, mb, mats):
        off = len(self.mb.v)
        self.mb.v += mb.v
        remap = []
        for m in mats:
            if m not in self.mats:
                self.mats.append(m)
            remap.append(self.mats.index(m))
        for f, mi in zip(mb.f, mb.mi):
            self.mb.face([i + off for i in f], remap[mi])

    def obj(self, name):
        if self.mb.f:
            return self.mb.obj(name, self.mats)


ACC = [None]


def building(r, kind, front=None, h=None, sign=None):
    mb = MB()
    if kind == 'glass':
        fac = random.choice(M['glass']); h = b_glass(mb, r, h)
    elif kind == 'res':
        fac = random.choice(M['resi']); h = b_res(mb, r, h)
    else:
        fac = random.choice(M['plaster']); h = b_mid(mb, r, h, front)
    mats = [fac, M['roof'], M['trim'], M['rail'], M['metal'], random.choice(M['awn'])]
    if ACC[0] is not None:
        ACC[0].add(mb, mats)
    else:
        mb.obj('bldg_' + kind, mats)
    if sign:
        neon_sign(*sign)
    return h


# ================================================================== CITY LAYOUT
XST = [(-310, 6), (-180, 6), (-60, 6), (60, 8), (180, 6)]       # streets running along X: (y, half width)
YST = [(-220, 6), (-110, 6), (0, 11), (95, 6)]                   # streets running along Y: (x, half width)
CITY_X = (-330, 150); CITY_Y = (-460, 270)
SEA_X = 165.0


def intervals(lo, hi, streets):
    edges = [lo]
    for c, hw in sorted(streets):
        edges += [c - hw, c + hw]
    edges.append(hi)
    return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]


def split_lots(r, maxs=34):
    x0, y0, x1, y1 = r
    w, d = x1 - x0, y1 - y0
    if w <= maxs and d <= maxs:
        return [r]
    if w >= d:
        c = x0 + w * random.uniform(0.38, 0.62)
        return split_lots((x0, y0, c, y1), maxs) + split_lots((c, y0, x1, y1), maxs)
    c = y0 + d * random.uniform(0.38, 0.62)
    return split_lots((x0, y0, x1, c), maxs) + split_lots((x0, c, x1, y1), maxs)


def tall_height(cx, cy):
    dd = (Vector((cx, cy, 0)) - DOWNTOWN).length
    return 45 + 170 * math.exp(-dd * dd / (2 * 170.0 ** 2))


def fill_block(bx0, by0, bx1, by1):
    ground = MB()
    ground.box(bx0, by0, 0.0, bx1, by1, 0.15, 1, 0)
    ground.obj('block', [M['pavers'], M['kerb']])
    park = (bx0, by0, bx1, by1) == (-104, -54, -11, 52)
    if park:
        g = MB(); g.box(bx0 + 6, by0 + 6, 0.15, bx1 - 6, by1 - 6, 0.2, 1, 0); g.obj('lawn', [M['grass'], M['kerb']])
        for _ in range(22):      # kept away from the boulevard so the low sun reaches the hero lane
            palm(random.uniform(bx0 + 8, -50), random.uniform(by0 + 8, by1 - 8), 0.2)
        for y in range(int(by0) + 10, int(by1) - 5, 14):
            inst('bench', FURN['bench'], (bx1 - 4.5, y, 0), (0, 0, pi / 2))
        return
    inner = (bx0 + 5, by0 + 5, bx1 - 5, by1 - 5)
    # low-rise district west of the boulevard: keeps the low western sun on the hero lane
    low_nw = bx1 <= -11 and bx0 >= -230
    ACC[0] = Acc()
    fill_lots(inner, bx0, by0, bx1, by1, low_nw)
    ACC[0].obj('block_bldgs')
    ACC[0] = None


def fill_lots(inner, bx0, by0, bx1, by1, low_nw):
    for lot in split_lots(inner):
        x0, y0, x1, y1 = lot
        g = 0.6
        x0 += g; y0 += g; x1 -= g; y1 -= g
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        front = None; sign = None
        on_cross = (by1 == 52 and y1 >= 52 - 5 - 1.0) or (by0 == 68 and y0 <= 68 + 5 + 1.0)
        on_blvd = (bx0 == 11 and x0 <= 16 + 1.0) or (bx1 == -11 and x1 >= -16 - 1.0)
        if low_nw:
            near = bx0 >= -110
            building((x0, y0, x1, y1), 'mid', h=4.6 + 3.3 * random.randint(1, 2 if near else 5))
            continue
        if on_cross and bx0 >= 11:
            # shop strip facing the neon street, tower behind if the lot is deep
            if by1 == 52:
                fr = (x0, max(y0, y1 - 15), x1, y1); back = (x0, y0, x1, y1 - 16) if y1 - y0 > 30 else None
                front = ('y', y1, 1, x0, x1); sign = ((x0 + x1) / 2, y1, 1, x1 - x0)
            else:
                fr = (x0, y0, x1, min(y1, y0 + 15)); back = (x0, y0 + 16, x1, y1) if y1 - y0 > 30 else None
                front = ('y', y0, -1, x0, x1); sign = ((x0 + x1) / 2, y0, -1, x1 - x0)
            building(fr, 'mid', front, h=4.6 + 3.3 * random.randint(1, 4), sign=sign)
            if back:
                building(back, random.choice(['glass', 'res']), h=random.uniform(0.5, 1.0) * tall_height(cx, cy))
            continue
        if on_blvd:
            if bx0 == 11:
                fr = (x0, y0, min(x1, x0 + 15), y1); back = (x0 + 16, y0, x1, y1) if x1 - x0 > 30 else None
                front = ('x', x0, -1, y0, y1)
            else:
                fr = (max(x0, x1 - 15), y0, x1, y1); back = (x0, y0, x1 - 16, y1) if x1 - x0 > 30 else None
                front = ('x', x1, 1, y0, y1)
            building(fr, 'mid', front, h=4.6 + 3.3 * random.randint(1, 5))
            if back:
                building(back, random.choice(['glass', 'glass', 'res']), h=random.uniform(0.55, 1.0) * tall_height(cx, cy))
            continue
        th = tall_height(cx, cy)
        roll = random.random()
        if roll < 0.45:
            building(lot, 'glass', h=random.uniform(0.5, 1.0) * th)
        elif roll < 0.8:
            building(lot, 'res', h=random.uniform(0.35, 0.8) * th)
        else:
            building(lot, 'mid', h=4.6 + 3.3 * random.randint(2, 6))


def build_city():
    g = MB()
    g.box(-900, -1000, -0.5, SEA_X, 700, 0.0, 0, 0)
    g.obj('Asphalt', [M['asphalt']])
    for bx0, bx1 in intervals(*CITY_X, YST):
        for by0, by1 in intervals(*CITY_Y, XST):
            fill_block(bx0, by0, bx1, by1)
    log('blocks done')
    # waterfront promenade + sea wall + railing
    pr = MB(); pr.box(150, CITY_Y[0], 0.0, SEA_X, CITY_Y[1], 0.15, 1, 0); pr.obj('promenade', [M['pavers'], M['kerb']])
    sw = MB(); sw.box(SEA_X, -1000, -4.0, SEA_X + 1.0, 700, 0.15, 0); sw.obj('seawall', [M['concrete']])
    rl = MB()
    for y in range(CITY_Y[0], CITY_Y[1], 2):
        rl.box(SEA_X - 0.35, y - 0.03, 0.15, SEA_X - 0.29, y + 0.03, 1.15, 0)
    rl.box(SEA_X - 0.38, CITY_Y[0], 1.1, SEA_X - 0.26, CITY_Y[1], 1.18, 0)
    rl.box(SEA_X - 0.34, CITY_Y[0], 0.6, SEA_X - 0.30, CITY_Y[1], 0.64, 0)
    rl.obj('railing', [M['chrome']])
    for y in range(-440, 270, 20):
        street_lamp(151.0, y + 10, 0.0 if False else pi)
        palm(158, y, 0.15)
    for y in range(54, 67, 3):
        inst('bollard', FURN['bollard'], (150.6, y, 0))
    # median with palms on the boulevard
    md = MB()
    for y0, y1 in intervals(*CITY_Y, XST):
        md.box(-1.6, y0 + 2, 0.0, 1.6, y1 - 2, 0.18, 1, 0)
        for y in range(int(y0) + 8, int(y1) - 4, 12):
            palm(random.uniform(-0.2, 0.2), y, 0.18)
    md.obj('median', [M['grass'], M['kerb']])
    # sidewalk palms, lamps, hydrants along the boulevard
    for y in range(CITY_Y[0] + 6, CITY_Y[1], 16):
        if any(abs(y - c) < hw + 4 for c, hw in XST):
            continue
        palm(13.6, y); palm(-13.6, y)
    for y in range(CITY_Y[0] + 14, CITY_Y[1], 32):
        if any(abs(y - c) < hw + 4 for c, hw in XST):
            continue
        street_lamp(11.8, y, pi); street_lamp(-11.8, y, 0.0)
    for y in (-30, 8, 30, -90):
        inst('hydrant', FURN['hydrant'], (11.9, y, 0))
    # cross-street lamps (the neon street)
    for x in range(26, 146, 28):
        street_lamp(x, 52.8, pi / 2); street_lamp(x + 14, 67.2, -pi / 2)
    for x in range(20, 145, 31):
        palm(x + 7, 49.8, 0.15, 0.8)
    # traffic signals at the hero intersection
    inst('sig', FURN['sig_green'], (12.2, 50.2, 0), (0, 0, pi))
    inst('sig', FURN['sig_green'], (-12.2, 69.8, 0), (0, 0, 0))
    inst('sig', FURN['sig_red'], (12.2, 69.8, 0), (0, 0, -pi / 2))
    inst('sig', FURN['sig_red'], (-12.2, 50.2, 0), (0, 0, pi / 2))
    build_markings()


def build_markings():
    w = MB(); yl = MB()
    gaps = lambda y: any(abs(y - c) < hw + 1.0 for c, hw in XST)
    for xl in (-5.0, 5.0):
        y = CITY_Y[0]
        while y < CITY_Y[1]:
            if not gaps(y) and not gaps(y + 3):
                w.box(xl - 0.075, y, 0.0, xl + 0.075, y + 3, 0.008, 0)
            y += 9
    for xl in (-8.6, 8.6):
        for y0, y1 in intervals(*CITY_Y, XST):
            w.box(xl - 0.07, y0 + 1, 0.0, xl + 0.07, y1 - 1, 0.008, 0)
    for xl in (-1.85, 1.85):
        for y0, y1 in intervals(*CITY_Y, XST):
            yl.box(xl - 0.07, y0 + 1, 0.0, xl + 0.07, y1 - 1, 0.008, 0)
    # X streets: double yellow centre + dashed lanes on the wide cross street
    for c, hw in XST:
        for x0, x1 in intervals(CITY_X[0], 150, YST):
            yl.box(x0 + 1, c - 0.2, 0.0, x1 - 1, c - 0.08, 0.008, 0); yl.box(x0 + 1, c + 0.08, 0.0, x1 - 1, c + 0.2, 0.008, 0)
            if hw >= 8:
                for off in (-4.0, 4.0):
                    x = x0 + 2
                    while x < x1 - 4:
                        w.box(x, c + off - 0.075, 0.0, x + 3, c + off + 0.075, 0.008, 0); x += 9
    for c, hw in YST:
        if c == 0:
            continue
        for y0, y1 in intervals(*CITY_Y, XST):
            yl.box(c - 0.07, y0 + 1, 0.0, c + 0.07, y1 - 1, 0.008, 0)
    # zebra crossings + stop lines around the hero intersection
    for k in range(14):
        x = -10.3 + k * 1.5
        w.box(x, 46.0, 0.0, x + 0.6, 50.5, 0.008, 0); w.box(x, 69.5, 0.0, x + 0.6, 74.0, 0.008, 0)
    for k in range(10):
        y = 52.8 + k * 1.5
        w.box(12.0, y, 0.0, 16.5, y + 0.6, 0.008, 0); w.box(-16.5, y, 0.0, -12.0, y + 0.6, 0.008, 0)
    w.box(1.5, 44.8, 0.0, 10.8, 45.3, 0.008, 0)
    w.obj('markings_w', [M['line_w']]); yl.obj('markings_y', [M['line_y']])


def build_bay():
    s = MB(); s.box(SEA_X, -2600, -1.6, 3600, 2600, -1.2, 0); s.obj('Sea', [M['water']])
    fs = MB(); fs.box(640, -1500, -1.6, 3600, 1500, 0.4, 0); fs.obj('FarShore', [M['ground_far']])
    crowns = MB(); avi = MB(); acc = Acc()
    for _ in range(70):
        x = random.uniform(660, 980); y = random.uniform(-650, 650)
        w = random.uniform(16, 38); d = random.uniform(16, 38)
        h = random.uniform(25, 90) + 150 * math.exp(-(y - 80) ** 2 / (2 * 260.0 ** 2)) * random.uniform(0.4, 1.0)
        mb = MB()
        kind = random.random()
        fac = random.choice(M['glass']) if kind < 0.6 else random.choice(M['resi'])
        mb.box(x, y, 0.4, x + w, y + d, h, 0, 1)
        if random.random() < 0.5:
            mb.box(x + w * 0.2, y + d * 0.2, h, x + w * 0.8, y + d * 0.8, h + h * 0.18, 0, 1)
            h = h * 1.18
        acc.add(mb, [fac, M['roof']])
        if random.random() < 0.35:
            parapet(crowns, (x - 0.15, y - 0.15, x + w + 0.15, y + d + 0.15), h - 1.6, 0.5, 0.15)
        if h > 110:
            avi.sphere((x + w / 2, y + d / 2, h + 3), (0.8, 0.8, 0.8), 8, 5, 0)
            avi.cyl((x + w / 2, y + d / 2, h), (0, 0, 1), 0.2, 3, 6, 0)
    acc.obj('farshore_bldgs')
    crowns.obj('crowns', [M['crown']] * 3); avi.obj('aviation', [M['avi']])
    # hills behind the far shore
    hm = MB(); NX, NY = 50, 70
    for i in range(NX):
        for j in range(NY):
            x = 1050 + i * 45; y = -1600 + j * 46
            hgt = max(0.0, 260 * (mnoise.noise(Vector((x / 700, y / 700, 0.3))) * 0.5 + 0.5) * clamp((x - 1050) / 600))
            hm.v.append((x, y, hgt))
    for i in range(NX - 1):
        for j in range(NY - 1):
            hm.face([i * NY + j, (i + 1) * NY + j, (i + 1) * NY + j + 1, i * NY + j + 1], 0)
    hm.obj('hills', [M['hill']], smooth=True)
    # a few anchored boats
    for k in range(7):
        bx = random.uniform(220, 520); by = random.uniform(-200, 300)
        bm = MB(); L = random.uniform(9, 16)
        bm.box(bx - L / 2, by - L * 0.16, -1.5, bx + L / 2, by + L * 0.16, -0.4, 0)
        bm.box(bx - L * 0.25, by - L * 0.12, -0.4, bx + L * 0.15, by + L * 0.12, 0.8, 0)
        bm.cyl((bx, by, 0.8), (0, 0, 1), 0.06, L * 0.9, 6, 1)
        bm.obj('boat', [M['hull'], M['metal']])
        bl = add_light('boatL', 'POINT', (bx, by, L * 0.9 + 1.0), 0, (1, 0.9, 0.7), 0.1)
        LIGHT_KEYS.append((bl.data, 'energy', 0.0, 60.0))


def build_far_field():
    """Cheap towers outside the core grid so every view has a skyline (boulevard vista kept open)."""
    acc = Acc()
    for _ in range(110):
        x = random.uniform(-850, 140); y = random.uniform(-950, 650)
        if CITY_X[0] - 10 < x < CITY_X[1] and CITY_Y[0] - 10 < y < CITY_Y[1] + 10:
            continue
        if abs(x) < 25:
            continue
        w = random.uniform(18, 40); d = random.uniform(18, 40)
        h = random.uniform(20, 70) + 120 * math.exp(-((Vector((x, y, 0)) - DOWNTOWN).length / 400) ** 2)
        mb = MB()
        mb.box(x, y, 0, x + w, y + d, h, 0, 1)
        fac = random.choice(M['glass'] + M['resi'] + M['plaster'][:3])
        acc.add(mb, [fac, M['roof']])
    acc.obj('farfield_bldgs')


# ================================================================== ANIMATION: car path, drift, police, smoke
R_ARC = 12.0
ARC_C = Vector((3.5 + R_ARC, 44.0, 0))
ARC_LEN = pi / 2 * R_ARC
LANE_Y = 56.0
SPEED = [(0, 0.85), (95, 0.85), (112, 0.55), (162, 0.55), (200, 0.70), (300, 0.70), (348, 0.0), (500, 0.0)]


def speed(f):
    for (f0, v0), (f1, v1) in zip(SPEED, SPEED[1:]):
        if f <= f1:
            return lerp(v0, v1, (f - f0) / (f1 - f0))
    return 0.0


S_TAB = {}
acc = 0.0
for _f in range(-5, FRAMES + 6):
    S_TAB[_f] = acc
    acc += 0.5 * (speed(_f) + speed(_f + 1))
S_OFF = S_TAB[115]


def S(f):
    f0 = math.floor(f); t = f - f0
    return lerp(S_TAB[f0], S_TAB[f0 + 1], t) - S_OFF


def path_pt(s):
    if s < 0:
        return Vector((3.5, 44.0 + s, 0)), pi / 2
    if s <= ARC_LEN:
        a = s / R_ARC
        return Vector((ARC_C.x - R_ARC * math.cos(a), ARC_C.y + R_ARC * math.sin(a), 0)), pi / 2 - a
    return Vector((ARC_C.x + (s - ARC_LEN), LANE_Y, 0)), 0.0


def drift(f):
    return rad(36) * ss(112, 128, f) * (1 - ss(148, 166, f))


def car_xf(f):
    p, hd = path_pt(S(f))
    return p, hd - drift(f)


def rotz(v, a):
    return Vector((v.x * math.cos(a) - v.y * math.sin(a), v.x * math.sin(a) + v.y * math.cos(a), v.z))


def animate_car(car, s_func, hidden=None, drifting=True):
    spec = car['spec']; wr = spec['wr']
    prev_spin = 0.0
    for f in range(0, FRAMES + 2):
        s = s_func(f)
        p, hd = path_pt(s)
        dr = drift(f) if drifting else 0.0
        root = car['root']
        if hidden and hidden(f):
            root.location = (0, 0, -60)
        else:
            root.location = p
        root.rotation_euler = (0, 0, hd - dr)
        root.keyframe_insert('location', frame=f); root.keyframe_insert('rotation_euler', frame=f)
        if drifting:
            brake = ss(90, 100, f) * (1 - ss(108, 116, f))
            accel = ss(162, 175, f) * (1 - ss(195, 210, f))
            car['rig'].rotation_euler = (-0.035 * dr / rad(36), 0.018 * brake - 0.012 * accel, 0)
            car['rig'].keyframe_insert('rotation_euler', frame=f)
        spin = s / wr
        for st, sp, front in car['wheels']:
            extra = 0.0 if front else 1.4 * (S(f) - S(110)) / wr * ss(110, 120, f) * (1 - ss(150, 165, f)) if drifting else 0.0
            sp.rotation_euler = (0, spin + extra, 0); sp.keyframe_insert('rotation_euler', frame=f)
            if front and drifting:
                steer = -0.30 * ss(100, 112, f) * (1 - ss(114, 122, f)) + 0.8 * dr
                st.rotation_euler = (0, 0, steer); st.keyframe_insert('rotation_euler', frame=f)


def car_lights(car, police=False):
    info = car['info']; rig = car['rig']
    hl = []
    for p in info['head_pos']:
        o = add_light('headL', 'SPOT', p + Vector((0.05, 0, 0)), 0.0, (1.0, 0.95, 0.88), 0.05, shadow=True, parent=rig)
        o.rotation_euler = aim((1, 0, -0.07)); o.data.spot_size = rad(55); o.data.spot_blend = 0.5
        LIGHT_KEYS.append((o.data, 'energy', 0.0, 700.0)); hl.append(o)
    L0 = car['spec']['L'][0]
    tl = add_light('tailL', 'POINT', (L0 - 0.25, 0, info['tail_z']), 0.0, (1.0, 0.03, 0.02), 0.3, parent=rig)
    LIGHT_KEYS.append((tl.data, 'energy', 2.0, 25.0))


def police_bar(car):
    rig = car['rig']
    z = spline(SEDAN['belt'], 0.0) + 0.055 + 0.45
    mb = MB()
    mb.box(-0.18, -0.62, z, 0.18, 0.62, z + 0.05, 0)
    mb.box(-0.15, 0.02, z + 0.05, 0.15, 0.6, z + 0.14, 1)
    mb.box(-0.15, -0.6, z + 0.05, 0.15, -0.02, z + 0.14, 2)
    mb.box(2.2, -0.75, 0.25, 2.45, 0.75, 0.55, 0)      # push bar
    mb.obj('policebar', [M['black'], M['pol_red'], M['pol_blue']], parent=rig)
    red = add_light('polRed', 'POINT', (0, 0.35, z + 0.35), 0.0, (1.0, 0.03, 0.02), 0.15, parent=rig)
    blue = add_light('polBlue', 'POINT', (0, -0.35, z + 0.35), 0.0, (0.05, 0.2, 1.0), 0.15, parent=rig)
    prefs.keyframe_new_interpolation_type = 'CONSTANT'
    er = M['pol_red'].node_tree.nodes['Emission'].inputs['Strength']
    eb = M['pol_blue'].node_tree.nodes['Emission'].inputs['Strength']
    for f in range(0, FRAMES + 2, 2):
        on = f >= T0
        ph = (f // 4) % 2 == 0
        r_on = on and ph; b_on = on and not ph
        red.data.energy = (900.0 if r_on else 120.0 * on); red.data.keyframe_insert('energy', frame=f)
        blue.data.energy = (1100.0 if b_on else 150.0 * on); blue.data.keyframe_insert('energy', frame=f)
        er.default_value = 60.0 if r_on else 8.0 * on; er.keyframe_insert('default_value', frame=f)
        eb.default_value = 70.0 if b_on else 8.0 * on; eb.keyframe_insert('default_value', frame=f)
    prefs.keyframe_new_interpolation_type = 'LINEAR'


def tyre_smoke_and_marks(spec):
    sm = MB(); sm.sphere((0, 0, 0), (1, 1, 1), 14, 9, 0)
    me = sm.mesh('puff', [M['smoke']], smooth=True)
    wr_off = [Vector((spec['axles'][1], s * spec['track'], 0.25)) for s in (1, -1)]
    for f0 in range(114, 162, 3):
        p, yaw = car_xf(f0)
        for k, off in enumerate(wr_off):
            w = p + rotz(off, yaw)
            ob = inst('smoke', me, w)
            ob.color = (0, 0, 0, 1); ob.scale = (0.05, 0.05, 0.05)
            ob.keyframe_insert('color', frame=f0 - 1); ob.keyframe_insert('scale', frame=f0 - 1)
            strength = (0.45 if k == 0 else 0.3) * (drift(f0) / rad(36))
            for df, sc, a, dz in ((0, 0.35, strength, 0.0), (12, 1.2, strength * 0.8, 0.3), (45, 2.8, 0.0, 1.3)):
                ob.location = w + Vector((0.4 * df / 45, -0.3 * df / 45, dz))
                ob.scale = (sc * 1.3, sc * 1.3, sc * 0.75)
                ob.color = (a, a, a, 1)
                for prop in ('color', 'scale', 'location'):
                    ob.keyframe_insert(prop, frame=f0 + df)
    # skid marks laid behind the car up to still #2
    mk = MB()
    for off in wr_off:
        pts = []
        for f in range(113, 135):
            p, yaw = car_xf(f)
            pts.append(p + rotz(Vector((off.x, off.y, 0)), yaw))
        for i in range(len(pts) - 1):
            dvec = (pts[i + 1] - pts[i]); side = Vector((-dvec.y, dvec.x, 0)).normalized() * 0.14
            a = [mk.addv(pts[i] - side + Vector((0, 0, 0.004))), mk.addv(pts[i] + side + Vector((0, 0, 0.004))),
                 mk.addv(pts[i + 1] + side + Vector((0, 0, 0.004))), mk.addv(pts[i + 1] - side + Vector((0, 0, 0.004)))]
            mk.face(a, 0)
    skid = mat_simple('SkidMark', (0.008, 0.008, 0.008), 0.55)
    mk.obj('skidmarks', [skid])


# ================================================================== CAMERA (one continuous 12 s move)
def seg_A(f):      # golden-hour low hero angle ahead of the car, boulevard + towers behind
    p, _ = car_xf(f)
    pos = Vector((2.3, p.y + lerp(9.0, 5.5, f / 100), lerp(0.42, 0.62, f / 100)))
    tgt = p + Vector((0.6, -1.6, 2.1))
    return pos, tgt, 24.0


def seg_B(f):      # low tripod at the corner exit, panning with the drift
    p, _ = car_xf(f)
    return Vector((22.0, 61.8, 0.75)), p + Vector((0, 0, 1.0)), 28.0


def seg_C(f):      # night tracking shot: ahead of the car, looking back at it and the police car
    p, _ = car_xf(f)
    orbit = lerp(-0.15, 0.2, ss(186, 290, f))
    off = rotz(Vector((7.8, 2.0, 0)), orbit)
    return p + off + Vector((0, 0, 0.75)), p + Vector((-5.0, -0.6, 0.85)), 30.0


def seg_D(f):      # crane up at the waterfront, turning to the skyline across the bay
    e = ss(282, 360, f)
    pos = Vector((lerp(136, 192, e), lerp(58, 50, e), lerp(1.5, 52, e ** 0.8)))
    return pos, Vector((900, 30, 25)), 26.0


def yaw_pitch(pos, tgt):
    d = tgt - pos
    return math.atan2(d.y, d.x), math.atan2(d.z, math.hypot(d.x, d.y))


def camera_state(f):
    segs = [seg_A(f), seg_B(f), seg_C(f), seg_D(f)]
    wB = ss(90, 112, f); wC = ss(166, 188, f); wD = ss(284, 336, f)
    w = [1 - wB, wB * (1 - wC), wC * (1 - wD), wD]
    pos = sum((s[0] * wi for s, wi in zip(segs, w)), Vector())
    yp = [yaw_pitch(s[0], s[1]) for s in segs]
    ref = yp[0][0]; yaw = 0.0; pitch = 0.0; lens = 0.0
    for (yw, pt), wi, s in zip(yp, w, segs):
        while yw - ref > pi:
            yw -= 2 * pi
        while yw - ref < -pi:
            yw += 2 * pi
        ref = yw
        yaw += yw * wi; pitch += pt * wi; lens += s[2] * wi
    p, _ = car_xf(f)
    focus = lerp((p - pos).length, 800.0, wD)
    return pos, yaw, pitch, lens, focus


def build_camera():
    cd = bpy.data.cameras.new('Cam')
    cd.sensor_fit = 'AUTO'; cd.sensor_width = 36.0
    cd.clip_start = 0.1; cd.clip_end = 5000
    cd.dof.use_dof = True; cd.dof.aperture_fstop = 2.8; cd.dof.aperture_blades = 7
    cam = link(bpy.data.objects.new('Camera', cd))
    scene.camera = cam
    prev = None
    for f in range(0, FRAMES + 2):
        pos, yaw, pitch, lens, focus = camera_state(f)
        # gentle handheld: layered incommensurate sines
        hx = 0.018 * math.sin(f * 0.21 + 1.3) + 0.008 * math.sin(f * 0.57 + 0.2)
        hy = 0.015 * math.sin(f * 0.17 + 2.1) + 0.007 * math.sin(f * 0.63 + 1.0)
        hz = 0.012 * math.sin(f * 0.23 + 0.4) + 0.006 * math.sin(f * 0.71 + 2.5)
        cam.location = pos + Vector((hx, hy, hz))
        rx = pi / 2 + pitch + rad(0.25) * math.sin(f * 0.19 + 0.7) + rad(0.1) * math.sin(f * 0.61)
        rz = yaw - pi / 2 + rad(0.3) * math.sin(f * 0.13 + 1.9)
        ry = rad(0.6) * math.sin(f * 0.09 + 0.3)
        e = Euler((rx, ry, rz), 'XYZ')
        if prev is not None:
            e.make_compatible(prev)
        prev = e.copy()
        cam.rotation_euler = e
        cam.keyframe_insert('location', frame=f); cam.keyframe_insert('rotation_euler', frame=f)
        cd.lens = lens; cd.keyframe_insert('lens', frame=f)
        cd.dof.focus_distance = max(0.5, focus); cd.dof.keyframe_insert('focus_distance', frame=f)
        cd.dof.aperture_fstop = lerp(2.8, 5.6, ss(284, 336, f)); cd.dof.keyframe_insert('aperture_fstop', frame=f)
    return cam


# ================================================================== RENDER SETUP
def apply_keys():
    prefs.keyframe_new_interpolation_type = 'LINEAR'
    for sock, d, n in NIGHT_KEYS:
        sock.default_value = d; sock.keyframe_insert('default_value', frame=T0)
        sock.default_value = n; sock.keyframe_insert('default_value', frame=T1)
    for obj, prop, d, n in LIGHT_KEYS:
        setattr(obj, prop, d); obj.keyframe_insert(prop, frame=T0)
        setattr(obj, prop, n); obj.keyframe_insert(prop, frame=T1)


def setup_render():
    r = scene.render
    use_cycles = '--cycles' in argv
    r.engine = 'CYCLES' if use_cycles else 'BLENDER_EEVEE'
    r.resolution_x, r.resolution_y = 1080, 1920
    r.resolution_percentage = 30 if QUICK else int(arg_val('--res', 100))
    r.fps = FPS
    scene.frame_start, scene.frame_end = 1, FRAMES
    r.use_motion_blur = True; r.motion_blur_shutter = 0.5
    r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGB'; r.image_settings.compression = 15
    samples = 8 if QUICK else int(arg_val('--samples', 32 if MODE == 'stills' else 16))
    e = scene.eevee
    e.taa_render_samples = samples
    for k, v in (('use_raytracing', True), ('ray_tracing_method', 'SCREEN'), ('use_fast_gi', True),
                 ('use_volumetric_shadows', True), ('volumetric_tile_size', '8'), ('volumetric_samples', 96),
                 ('volumetric_sample_distribution', 0.95),
                 ('volumetric_start', 0.5), ('volumetric_end', 1400.0), ('volumetric_shadow_samples', 12),
                 ('motion_blur_steps', 1), ('shadow_ray_count', 1), ('shadow_step_count', 6),
                 ('clamp_surface_indirect', 10.0)):
        try:
            setattr(e, k, v)
        except Exception as ex:
            log('eevee setting skipped', k, ex)
    try:
        o = e.ray_tracing_options
        o.resolution_scale = '2'; o.use_denoise = True; o.trace_max_roughness = 0.4; o.screen_trace_quality = 0.3
    except Exception as ex:
        log('raytrace opts skipped', ex)
    if use_cycles:
        c = scene.cycles
        c.samples = 48 if not QUICK else 12; c.use_denoising = True; c.max_bounces = 4
    vs = scene.view_settings
    vs.view_transform = 'AgX'
    for look in ('AgX - Medium High Contrast', 'AgX - Punchy', 'Medium High Contrast'):
        try:
            vs.look = look; break
        except Exception:
            pass
    vs.exposure = 0.0
    if '--nocomp' not in argv:
        setup_compositor()


def setup_compositor():
    try:
        ng = bpy.data.node_groups.new('Post', 'CompositorNodeTree')
        ng.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
        rl = ng.nodes.new('CompositorNodeRLayers')
        gl = ng.nodes.new('CompositorNodeGlare')
        for v in ('Bloom', 'BLOOM'):
            try:
                gl.inputs['Type'].default_value = v; break
            except Exception:
                pass
        gl.inputs['Threshold'].default_value = 2.0
        gl.inputs['Strength'].default_value = 0.22
        gl.inputs['Size'].default_value = 0.55
        ld = ng.nodes.new('CompositorNodeLensdist')
        try:
            ld.inputs['Dispersion'].default_value = 0.012
        except Exception:
            pass
        out = ng.nodes.new('NodeGroupOutput')
        ng.links.new(rl.outputs['Image'], gl.inputs['Image'])
        ng.links.new(gl.outputs['Image'], ld.inputs['Image'])
        ng.links.new(ld.outputs['Image'], out.inputs[0])
        scene.compositing_node_group = ng
        scene.render.use_compositing = True
        log('compositor: bloom + lens dispersion')
    except Exception as ex:
        log('compositor skipped:', ex)


# ================================================================== MAIN
def build():
    build_materials(); log('materials')
    build_world()
    wheel_meshes(); build_palm_variants(); build_furniture_meshes(); log('templates')
    build_city(); build_bay(); build_far_field(); log('city built, objects:', len(bpy.data.objects))
    hero = build_car('Hero', SPORT, M['paint_red'], hero=True)
    animate_car(hero, S)
    car_lights(hero)
    pol = build_car('Police', SEDAN, M['paint_police'], police=True)
    animate_car(pol, lambda f: S(f) - 8.5, hidden=lambda f: f < T0 - 2, drifting=False)
    car_lights(pol); police_bar(pol)
    parked = [(9.8, -40, pi / 2), (9.8, -70, pi / 2), (-9.8, -20, -pi / 2), (-9.8, 10, -pi / 2), (9.8, 20, pi / 2),
              (35, 66.4, pi), (61, 66.4, pi), (98, 66.4, pi), (118, 66.4, pi), (72, 66.4, pi), (-9.8, 85, -pi / 2)]
    for i, (x, y, a) in enumerate(parked):
        c = build_car('Parked%d' % i, SEDAN, random.choice(M['paints']))
        c['root'].location = (x, y, 0); c['root'].rotation_euler = (0, 0, a + random.uniform(-0.02, 0.02))
    tyre_smoke_and_marks(SPORT)
    build_camera()
    apply_keys()
    setup_render()
    log('scene ready')


def render():
    os.makedirs(os.path.join(HERE, 'stills'), exist_ok=True)
    if MODE == 'stills':
        only = [int(k) for k in arg_val('--only', '1,2,3,4').split(',')]
        names = {1: 'still1_golden_boulevard', 2: 'still2_drift_corner', 3: 'still3_night_police', 4: 'still4_skyline_bay'}
        times = []
        for i, f in enumerate(STILLS, 1):
            if i not in only:
                continue
            scene.frame_set(f)
            scene.render.filepath = os.path.join(HERE, 'stills', names[i] + '.png')
            t = time.time()
            bpy.ops.render.render(write_still=True)
            dt = time.time() - t
            times.append((names[i], dt))
            log('RENDERED %s (frame %d) in %.1f s' % (names[i], f, dt))
        for n, dt in times:
            log('render time %-28s %.1f s' % (n, dt))
    else:
        os.makedirs(os.path.join(HERE, 'frames'), exist_ok=True)
        a, b = (int(v) for v in arg_val('--frames', '1-%d' % FRAMES).split('-'))
        scene.frame_start, scene.frame_end = a, b
        scene.render.filepath = os.path.join(HERE, 'frames', 'frame_')
        t = time.time()
        bpy.ops.render.render(animation=True)
        log('animation %d-%d rendered in %.1f s' % (a, b, time.time() - t))


build()
if '--build-only' in argv:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'city_built.blend'))
else:
    render()
log('done')
