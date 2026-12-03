"""
board.py - "The Jungle Box": a cursed carved wooden jungle board game coming alive.
Everything is procedural / built from code. Drives Blender 5.x (EEVEE).

  blender -b --python board.py -- --stills            4 portrait stills -> ./stills/
  blender -b --python board.py -- --anim              360 frames (12 s @ 30 fps) -> ./frames/
  options: --res N (percent, default 100)  --samples N (default 64)
           --only 1,3  (stills subset)     --frame F (render one extra test frame)
"""
import bpy, bmesh, sys, os, math, time, random, functools, builtins
import numpy as np
print = functools.partial(builtins.print, flush=True)
from mathutils import Vector, Matrix, Quaternion, Euler

T_BUILD = time.time()
ARGV = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default, typ):
    if name in ARGV:
        return typ(ARGV[ARGV.index(name) + 1])
    return default


MODE_STILLS = '--stills' in ARGV
MODE_ANIM = '--anim' in ARGV
RES = arg('--res', 100, int)
SAMPLES = arg('--samples', 64, int)
ONLY = arg('--only', '', str)
TEST_FRAME = arg('--frame', -1, int)
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = os.getcwd()

FPS = 30
F_END = 359
TABLE_Z = -0.055          # table top; board top (field) is z = 0
SEED = 7
random.seed(SEED)
np.random.seed(SEED)

# ----------------------------------------------------------------------------- helpers


def sa(obj, attr, val):
    try:
        setattr(obj, attr, val)
        return True
    except Exception as e:
        print(f'  [skip] {type(obj).__name__}.{attr}: {e}')
        return False


SC = bpy.context.scene


def new_obj(name, data):
    o = bpy.data.objects.new(name, data)
    SC.collection.objects.link(o)
    return o


def bm_to_obj(name, bm, mat=None, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        me.shade_smooth()
    o = new_obj(name, me)
    if mat is not None:
        if isinstance(mat, (list, tuple)):
            for m in mat:
                me.materials.append(m)
        else:
            me.materials.append(mat)
    return o


def add_bevel(o, width, seg=3, angle=True, harden=True):
    m = o.modifiers.new('Bevel', 'BEVEL')
    m.width = width
    m.segments = seg
    if angle:
        m.limit_method = 'ANGLE'
    if harden:
        sa(m, 'harden_normals', True)
    return m


def cube_into(bm, size, loc, rot=None, mat_index=0):
    r = bmesh.ops.create_cube(bm, size=1.0)
    M = Matrix.Translation(Vector(loc))
    if rot is not None:
        M = M @ rot.to_4x4()
    M = M @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.transform(bm, matrix=M, verts=r['verts'])
    for f in {f for v in r['verts'] for f in v.link_faces}:
        f.material_index = mat_index
    return r['verts']


def box_obj(name, size, loc, mat, bevel=None, rot=None):
    bm = bmesh.new()
    cube_into(bm, size, (0, 0, 0))
    o = bm_to_obj(name, bm, mat)
    o.location = loc
    if rot:
        o.rotation_euler = rot
    if bevel:
        add_bevel(o, bevel)
    return o


def key_frames(obj, path, frames_values, index=-1):
    for f, v in frames_values:
        setattr(obj, path, v) if not isinstance(v, tuple) or True else None
        obj.keyframe_insert(path, frame=f, index=index)


def smoothstep(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)

# ----------------------------------------------------------------------------- materials


def sock(coll, key):
    if isinstance(key, int):
        return coll[key]
    for s in coll:
        if s.identifier == key:
            return s
    return coll[key]


class NB:
    """tiny node-builder"""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        try:
            self.mat.use_nodes = True
        except Exception:
            pass
        self.nt = self.mat.node_tree
        self.nt.nodes.clear()
        self.out = self.nt.nodes.new('ShaderNodeOutputMaterial')

    def n(self, typ, props=None, ins=None):
        node = self.nt.nodes.new(typ)
        for k, v in (props or {}).items():
            sa(node, k, v)
        for k, v in (ins or {}).items():
            self.feed(sock(node.inputs, k), v)
        return node

    def feed(self, s, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, s)
        else:
            if isinstance(v, (tuple, list)) and len(v) == 3 and s.type == 'RGBA':
                v = (v[0], v[1], v[2], 1.0)
            s.default_value = v

    def l(self, a, b):
        self.nt.links.new(a, b)

    def math(self, op, a, b=0.0, c=None, clamp=False):
        m = self.n('ShaderNodeMath', {'operation': op, 'use_clamp': clamp})
        self.feed(m.inputs[0], a)
        self.feed(m.inputs[1], b)
        if c is not None:
            self.feed(m.inputs[2], c)
        return m.outputs[0]

    def mix(self, fac, a, b):
        m = self.n('ShaderNodeMix', {'data_type': 'RGBA'})
        self.feed(sock(m.inputs, 'Factor_Float'), fac)
        self.feed(sock(m.inputs, 'A_Color'), a)
        self.feed(sock(m.inputs, 'B_Color'), b)
        return sock(m.outputs, 'Result_Color')

    def ramp(self, fac, stops):
        r = self.n('ShaderNodeValToRGB')
        self.feed(r.inputs['Fac'], fac)
        els = r.color_ramp.elements
        while len(els) < len(stops):
            els.new(0.5)
        for e, (p, c) in zip(els, stops):
            e.position = p
            e.color = (c[0], c[1], c[2], 1.0)
        return r.outputs['Color']

    def mr(self, v, a, b, lo=0.0, hi=1.0, interp='SMOOTHSTEP'):
        m = self.n('ShaderNodeMapRange', {'interpolation_type': interp, 'clamp': True})
        self.feed(m.inputs[0], v)
        m.inputs[1].default_value = a
        m.inputs[2].default_value = b
        m.inputs[3].default_value = lo
        m.inputs[4].default_value = hi
        return m.outputs[0]

    def vmath(self, op, a, b=(0.0, 0.0, 0.0)):
        m = self.n('ShaderNodeVectorMath', {'operation': op})
        self.feed(m.inputs[0], a)
        if op == 'SCALE':
            self.feed(sock(m.inputs, 'Scale'), b)
        else:
            self.feed(m.inputs[1], b)
        return m.outputs[0]

    def xyz(self, v):
        s = self.n('ShaderNodeSeparateXYZ', ins={0: v})
        return s.outputs[0], s.outputs[1], s.outputs[2]

    def comb(self, x, y, z):
        c = self.n('ShaderNodeCombineXYZ', ins={0: x, 1: y, 2: z})
        return c.outputs[0]

    def attr(self, name):
        return self.n('ShaderNodeAttribute', {'attribute_name': name}).outputs['Fac']

    def principled(self, **ins):
        p = self.n('ShaderNodeBsdfPrincipled')
        for k, v in ins.items():
            try:
                self.feed(p.inputs[k.replace('_', ' ')], v)
            except Exception as e:
                print('  [skip] principled', k, e)
        return p

    def surface(self, shader_out):
        self.l(shader_out, self.out.inputs['Surface'])


def mat_wood(name, dark, light, attr=False, sc=1.0, rough=0.42, coat=0.3,
             dust_col=(0.22, 0.19, 0.155), bump=0.12, axis='Y'):
    b = NB(name)
    tc = b.n('ShaderNodeTexCoord')
    obj = tc.outputs['Object']
    mp = b.n('ShaderNodeMapping', ins={'Vector': obj, 'Scale': (0.35 * sc, 1.0 * sc, 1.0 * sc)
                                       if axis == 'Y' else (1.0 * sc, 0.35 * sc, 1.0 * sc)})
    nz = b.n('ShaderNodeTexNoise', ins={'Vector': obj, 'Scale': 4.0 * sc, 'Detail': 2.0})
    vm = b.n('ShaderNodeVectorMath', {'operation': 'MULTIPLY_ADD'})
    b.l(nz.outputs['Color'], vm.inputs[0])
    vm.inputs[1].default_value = (0.03, 0.03, 0.03)
    b.l(mp.outputs['Vector'], vm.inputs[2])
    # growth lines: fine, nearly straight
    wv = b.n('ShaderNodeTexWave', {'wave_type': 'BANDS', 'bands_direction': axis},
             {'Vector': vm.outputs[0], 'Scale': 30.0 * sc, 'Distortion': 2.2, 'Detail': 3.0,
              'Detail Scale': 2.5, 'Detail Roughness': 0.55})
    # fibres: noise stretched hard along the grain
    mp2 = b.n('ShaderNodeMapping', ins={'Vector': obj, 'Scale': (3.0 * sc, 260 * sc, 260 * sc)
                                        if axis == 'Y' else (260 * sc, 3.0 * sc, 260 * sc)})
    st = b.n('ShaderNodeTexNoise', ins={'Vector': mp2.outputs['Vector'], 'Scale': 1.0,
                                        'Detail': 8.0, 'Roughness': 0.7})
    fig = b.n('ShaderNodeTexNoise', ins={'Vector': mp.outputs['Vector'], 'Scale': 9.0 * sc,
                                         'Detail': 3.0})
    wsh = b.ramp(wv.outputs['Fac'], [(0.0, (0, 0, 0)), (0.75, (0.55, 0.55, 0.55)), (1.0, (1, 1, 1))])
    wsep = b.n('ShaderNodeSeparateColor', ins={0: wsh})
    g = b.math('MULTIPLY_ADD', wsep.outputs[0], 0.14)
    g2 = b.math('MULTIPLY_ADD', st.outputs['Fac'], 0.55)
    b.feed(g2.node.inputs[2], b.math('MULTIPLY', fig.outputs['Fac'], 0.40))
    b.feed(g.node.inputs[2], g2)
    col = b.ramp(g, [(0.25, dark), (0.55, tuple(0.45 * d + 0.55 * l for d, l in zip(dark, light))),
                     (0.85, light)])
    rough_v = b.math('MULTIPLY_ADD', st.outputs['Fac'], 0.14)
    b.feed(rough_v.node.inputs[2], rough - 0.07)
    coat_v = coat
    if attr:
        dust = b.n('ShaderNodeAttribute', {'attribute_name': 'dust'}).outputs['Fac']
        wear = b.n('ShaderNodeAttribute', {'attribute_name': 'wear'}).outputs['Fac']
        col = b.mix(b.math('MULTIPLY', wear, 0.30), col, tuple(min(1, c * 1.25) for c in light))
        col = b.mix(b.math('MULTIPLY', dust, 0.65), col, dust_col)
        rough_v = b.math('MULTIPLY_ADD', dust, 0.45)
        b.feed(rough_v.node.inputs[2], b.math('MULTIPLY_ADD', wear, -0.12))
        b.feed(rough_v.node.inputs[2].links[0].from_node.inputs[2], rough)
        coat_v = b.math('MULTIPLY_ADD', dust, -coat)
        b.feed(coat_v.node.inputs[2], coat)
    bp = b.n('ShaderNodeBump', ins={'Height': g, 'Strength': bump, 'Distance': 0.0006})
    p = b.principled(Base_Color=col, Roughness=rough_v, Normal=bp.outputs['Normal'])
    b.feed(p.inputs['Coat Weight'], coat_v)
    b.feed(p.inputs['Coat Roughness'], 0.22)
    b.surface(p.outputs[0])
    return b.mat


def mat_oldwood(name, dark, light, attr=False, sc=1.0, axis='X', plank_w=0.0, rough=(0.52, 0.86),
                bump=0.30, knots=True, scratches=True, scallop=0.0, seed=0.0, ring_scale=22.0, obj_tint=False):
    """old, dark, hand-worked hardwood. grain fibres run along `axis` (object space).
    attr=True reads mesh attributes dust (recess grime), wear (hand-polished high points), inner (field)."""
    b = NB(name)
    tc = b.n('ShaderNodeTexCoord')
    P = tc.outputs['Object']
    if axis == 'Y':   # rotate so fibres run along local X
        x_, y_, z_ = b.xyz(P)
        P = b.comb(y_, b.math('MULTIPLY', x_, -1.0), z_)
    P = b.vmath('ADD', P, (seed * 3.17, seed * 1.31, seed * 0.71))
    px, py, pz = b.xyz(P)
    # ---- planks: per-plank random offset/tint, seams across Y
    prnd_v, prnd_c = 0.5, (0.5, 0.5, 0.5)
    seam = 0.0
    if plank_w > 0:
        pid = b.math('FLOOR', b.math('DIVIDE', py, plank_w))
        wn = b.n('ShaderNodeTexWhiteNoise', {'noise_dimensions': '1D'}, {'W': b.math('ADD', pid, seed * 7.0)})
        prnd_v, prnd_c = wn.outputs['Value'], wn.outputs['Color']
        P = b.vmath('ADD', P, b.vmath('SCALE', prnd_c, 9.0))
        fr = b.math('FRACT', b.math('DIVIDE', py, plank_w))
        seam = b.math('SUBTRACT', 1.0, b.mr(b.math('MINIMUM', fr, b.math('SUBTRACT', 1.0, fr)), 0.0, 0.0016 / plank_w))
        if attr:
            seam = b.math('MULTIPLY', seam, b.attr('inner'))
    # ---- multi-scale warp (big wobble + mid + fine)
    n1 = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 2.2 * sc, 'Detail': 2.0})
    n2 = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 11.0 * sc, 'Detail': 3.0})
    Pw = b.vmath('ADD', P, b.vmath('SCALE', b.vmath('SUBTRACT', n1.outputs['Color'], (0.5, 0.5, 0.5)), 0.09 / sc))
    Pw = b.vmath('ADD', Pw, b.vmath('SCALE', b.vmath('SUBTRACT', n2.outputs['Color'], (0.5, 0.5, 0.5)), 0.008 / sc))
    # ---- knots: stretched voronoi, only some cells hold a knot
    km = 0.0
    kring = 0.0
    if knots:
        mpk = b.n('ShaderNodeMapping', ins={'Vector': Pw, 'Scale': (2.2 * sc, 6.5 * sc, 6.5 * sc)})
        vo = b.n('ShaderNodeTexVoronoi', {'feature': 'F1'}, {'Vector': mpk.outputs['Vector'], 'Scale': 1.0,
                                                               'Randomness': 0.9})
        csep = b.n('ShaderNodeSeparateColor', ins={0: vo.outputs['Color']})
        has = b.mr(csep.outputs[0], 0.62, 0.70)
        km = b.math('MULTIPLY', b.mr(vo.outputs['Distance'], 0.42, 0.06), has)
        kring = b.math('MULTIPLY', b.math('ADD', b.math('SINE', b.math('MULTIPLY', vo.outputs['Distance'], 70.0)), 1.0), 0.5)
        kcore = b.math('MULTIPLY', b.mr(vo.outputs['Distance'], 0.10, 0.03), has)
    # ---- growth rings (flat-sawn: bands across Y, cathedral wobble from the warp)
    wv = b.n('ShaderNodeTexWave', {'wave_type': 'BANDS', 'bands_direction': 'Y', 'wave_profile': 'SIN'},
             {'Vector': Pw, 'Scale': ring_scale * sc, 'Distortion': 7.0, 'Detail': 3.0,
              'Detail Scale': 1.2, 'Detail Roughness': 0.65})
    # ring contrast varies across the board so it never reads as even stripes
    rc = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 4.0 * sc, 'Detail': 2.0}).outputs['Fac']
    ring = b.math('MULTIPLY', b.mr(wv.outputs['Fac'], 0.1, 1.0), b.mr(rc, 0.3, 0.7, 0.35, 1.0))
    if knots:
        ring = b.n('ShaderNodeMix', {'data_type': 'FLOAT'}, {'Factor_Float': b.math('MULTIPLY', km, 0.9),
                                                            'A_Float': ring, 'B_Float': kring})
        ring = sock(ring.outputs, 'Result_Float')
    # ---- fibres / pores (stretched along X), mottling
    mpf = b.n('ShaderNodeMapping', ins={'Vector': Pw, 'Scale': (4.0 * sc, 320 * sc, 320 * sc)})
    fib = b.n('ShaderNodeTexNoise', ins={'Vector': mpf.outputs['Vector'], 'Scale': 1.0, 'Detail': 6.0,
                                         'Roughness': 0.65}).outputs['Fac']
    mot = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 3.0 * sc, 'Detail': 3.0}).outputs['Fac']
    g = b.math('MULTIPLY_ADD', ring, 0.24, b.math('MULTIPLY', fib, 0.46))
    g = b.math('MULTIPLY_ADD', mot, 0.50, b.math('SUBTRACT', g, 0.17))
    mid = tuple(0.5 * d + 0.5 * l for d, l in zip(dark, light))
    col = b.ramp(g, [(0.22, tuple(c * 0.55 for c in dark)), (0.42, dark), (0.62, mid), (0.88, light)])
    if knots:
        col = b.mix(b.math('MULTIPLY', kcore, 0.85), col, tuple(c * 0.35 for c in dark))
    # plank tint variation
    if plank_w > 0:
        tint = b.ramp(prnd_v, [(0.0, (0.72, 0.70, 0.66)), (0.5, (1.0, 1.0, 1.0)), (1.0, (1.28, 1.12, 0.95))])
        col = b.n('ShaderNodeMix', {'data_type': 'RGBA', 'blend_type': 'MULTIPLY'},
                  {'Factor_Float': 1.0, 'A_Color': col, 'B_Color': tint})
        col = sock(col.outputs, 'Result_Color')
        col = b.mix(b.math('MULTIPLY', seam, 0.92), col, (0.003, 0.002, 0.0015))
    # ---- scratches (two directions) and dents
    scr = 0.0
    dent = 0.0
    if scratches:
        sc_list = []
        for ang, s_, thr in ((0.35, 1.0, 0.010), (-1.05, 1.7, 0.008), (1.4, 0.7, 0.006)):
            mps = b.n('ShaderNodeMapping', ins={'Vector': P, 'Rotation': (0, 0, ang),
                                                'Scale': (6.0 * s_ * sc, 170.0 * s_ * sc, 170.0 * s_ * sc)})
            ns = b.n('ShaderNodeTexNoise', ins={'Vector': mps.outputs['Vector'], 'Scale': 1.0, 'Detail': 1.0})
            line = b.mr(b.math('ABSOLUTE', b.math('SUBTRACT', ns.outputs['Fac'], 0.5)), thr, 0.0)
            msk = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 7.0 * sc * s_, 'Detail': 2.0}).outputs['Fac']
            sc_list.append(b.math('MULTIPLY', line, b.mr(msk, 0.56, 0.66)))
        scr = b.math('MAXIMUM', b.math('MAXIMUM', sc_list[0], sc_list[1]), sc_list[2])
        vd = b.n('ShaderNodeTexVoronoi', {'feature': 'F1'}, {'Vector': P, 'Scale': 55.0 * sc})
        dsep = b.n('ShaderNodeSeparateColor', ins={0: vd.outputs['Color']})
        dent = b.math('MULTIPLY', b.mr(vd.outputs['Distance'], 0.32, 0.0), b.mr(dsep.outputs[0], 0.86, 0.9))
        col = b.mix(b.math('MULTIPLY', scr, 0.55), col, tuple(min(1.0, c * 2.1) for c in light))
        col = b.mix(b.math('MULTIPLY', dent, 0.4), col, tuple(c * 0.6 for c in dark))
    # ---- roughness: worn wax is patchy; base fairly matte
    wax = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 5.0 * sc, 'Detail': 4.0, 'Roughness': 0.6}).outputs['Fac']
    rgh = b.mr(wax, 0.35, 0.65, rough[0], rough[1])
    rgh = b.math('MULTIPLY_ADD', fib, 0.10, rgh)
    if scratches:
        rgh = b.math('MULTIPLY_ADD', scr, 0.12, rgh)
    if attr:
        dust = b.attr('dust')
        wear = b.attr('wear')
        grime = (0.0045, 0.003, 0.002)
        col = b.mix(b.math('MULTIPLY', b.mr(dust, 0.0, 0.7), 0.85), col, grime)
        col = b.mix(b.math('MULTIPLY', b.mr(dust, 0.65, 1.0), 0.30), col, (0.07, 0.062, 0.052))
        col = b.mix(b.math('MULTIPLY', wear, 0.55), col, tuple(min(1.0, c * 1.9) for c in light))
        rgh = b.n('ShaderNodeMix', {'data_type': 'FLOAT'}, {'Factor_Float': b.mr(dust, 0.1, 0.8),
                                                           'A_Float': rgh, 'B_Float': 0.96})
        rgh = sock(rgh.outputs, 'Result_Float')
        rgh = b.n('ShaderNodeMix', {'data_type': 'FLOAT'}, {'Factor_Float': b.math('MULTIPLY', wear, 0.75),
                                                           'A_Float': rgh, 'B_Float': 0.36})
        rgh = sock(rgh.outputs, 'Result_Float')
    # ---- bump
    h = b.math('MULTIPLY_ADD', ring, 0.25, b.math('MULTIPLY', fib, 0.5))
    if scratches:
        h = b.math('MULTIPLY_ADD', scr, -1.2, h)
        h = b.math('MULTIPLY_ADD', dent, -1.6, h)
    if plank_w > 0:
        h = b.math('MULTIPLY_ADD', seam, -1.5, h)
    if scallop > 0:
        vs = b.n('ShaderNodeTexVoronoi', {'feature': 'SMOOTH_F1'}, {'Vector': P, 'Scale': scallop, 'Smoothness': 0.2})
        h = b.math('MULTIPLY_ADD', vs.outputs['Distance'], 0.9, h)
        col = b.mix(b.math('MULTIPLY', b.mr(vs.outputs['Distance'], 0.25, 0.6), 0.12), col,
                    tuple(min(1.0, c * 1.5) for c in light))
    if obj_tint:     # one shared material, per-object stain from Object.color
        oi = b.n('ShaderNodeObjectInfo')
        col = b.n('ShaderNodeMix', {'data_type': 'RGBA', 'blend_type': 'MULTIPLY'},
                  {'Factor_Float': 1.0, 'A_Color': col, 'B_Color': oi.outputs['Color']})
        col = sock(col.outputs, 'Result_Color')
    bp = b.n('ShaderNodeBump', ins={'Height': h, 'Strength': bump, 'Distance': 0.0004})
    p = b.principled(Base_Color=col, Roughness=rgh, Normal=bp.outputs['Normal'])
    b.feed(p.inputs['Specular IOR Level'], 0.38)
    b.feed(p.inputs['Coat Weight'], 0.0)
    b.surface(p.outputs[0])
    return b.mat


def mat_brass(name='Brass'):
    """warm worn brass: polished highs, dull mid, dark brown patina in crevices (AO) and blotches"""
    b = NB(name)
    tc = b.n('ShaderNodeTexCoord')
    P = tc.outputs['Object']
    ao = b.n('ShaderNodeAmbientOcclusion', ins={'Distance': 0.006})
    crev = b.mr(ao.outputs['AO'], 0.92, 0.45)
    bl = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 70.0, 'Detail': 8.0, 'Roughness': 0.65}).outputs['Fac']
    blot = b.mr(bl, 0.56, 0.74)
    fine = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 900.0, 'Detail': 3.0}).outputs['Fac']
    mps = b.n('ShaderNodeMapping', ins={'Vector': P, 'Rotation': (0, 0, 0.6), 'Scale': (8, 1400, 8)})
    brush = b.n('ShaderNodeTexNoise', ins={'Vector': mps.outputs['Vector'], 'Scale': 1.0, 'Detail': 2.0}).outputs['Fac']
    col = b.mix(b.mr(brush, 0.3, 0.7), (0.86, 0.58, 0.26), (0.70, 0.46, 0.19))
    pat = b.math('MAXIMUM', crev, b.math('MULTIPLY', blot, 0.75))
    col = b.mix(b.math('MULTIPLY', pat, 0.88), col, (0.075, 0.045, 0.020))
    metal = b.math('SUBTRACT', 0.9, b.math('MULTIPLY', pat, 0.6))
    # satin, hand-worn brass: broad highlights pick up the warm candle side instead of mirroring the moonlit wall
    rgh = b.math('MULTIPLY_ADD', pat, 0.30, b.math('MULTIPLY_ADD', fine, 0.14, 0.50))
    h = b.math('MULTIPLY_ADD', brush, 0.4, b.math('MULTIPLY', fine, 0.6))
    h = b.math('MULTIPLY_ADD', blot, 0.6, h)
    bp = b.n('ShaderNodeBump', ins={'Height': h, 'Strength': 0.12, 'Distance': 0.0002})
    p = b.principled(Base_Color=col, Metallic=metal, Roughness=rgh, Normal=bp.outputs['Normal'])
    b.feed(p.inputs['Specular Tint'], col)      # metal F82 tint: grazing reflections stay brass, not white/grey
    b.surface(p.outputs[0])
    return b.mat


def mat_simple(name, col, rough=0.5, metal=0.0, **kw):
    b = NB(name)
    p = b.principled(Base_Color=col, Roughness=rough, Metallic=metal, **kw)
    b.surface(p.outputs[0])
    return b.mat, p


def mat_ivory(name='Ivory', pips=True):
    """slightly yellowed old ivory with growth lines, subsurface; attrs pip (drilled, black-filled) + chip"""
    b = NB(name)
    tc = b.n('ShaderNodeTexCoord')
    P = tc.outputs['Object']
    nz = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 140.0, 'Detail': 5.0}).outputs['Fac']
    mpg = b.n('ShaderNodeMapping', ins={'Vector': P, 'Rotation': (0.3, 0.5, 0.2), 'Scale': (1, 1, 1)})
    gl = b.n('ShaderNodeTexWave', {'wave_type': 'RINGS'}, {'Vector': mpg.outputs['Vector'], 'Scale': 260.0,
                                                          'Distortion': 6.0, 'Detail': 2.0}).outputs['Fac']
    v = b.math('MULTIPLY_ADD', nz, 0.6, b.math('MULTIPLY', gl, 0.25))
    col = b.ramp(v, [(0.25, (0.62, 0.50, 0.32)), (0.55, (0.80, 0.70, 0.50)), (0.85, (0.90, 0.83, 0.66))])
    ao = b.n('ShaderNodeAmbientOcclusion', ins={'Distance': 0.0025})
    col = b.mix(b.mr(ao.outputs['AO'], 0.95, 0.5, 0.0, 0.55), col, (0.30, 0.20, 0.10))
    rgh = b.math('MULTIPLY_ADD', nz, 0.18, 0.26)
    h = b.math('MULTIPLY', gl, 0.3)
    if pips:
        pip = b.attr('pip')
        chip = b.attr('chip')
        pv = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 900.0, 'Detail': 2.0}).outputs['Fac']
        pipcol = b.mix(b.mr(pv, 0.5, 0.75, 0.0, 0.35), (0.012, 0.008, 0.006), (0.10, 0.07, 0.045))
        col = b.mix(b.mr(chip, 0.05, 0.6, 0.0, 0.7), col, (0.95, 0.91, 0.80))
        col = b.mix(b.mr(pip, 0.25, 0.65), col, pipcol)
        rgh = b.n('ShaderNodeMix', {'data_type': 'FLOAT'}, {'Factor_Float': b.mr(pip, 0.25, 0.65),
                                                           'A_Float': rgh, 'B_Float': 0.55})
        rgh = sock(rgh.outputs, 'Result_Float')
        rgh = b.math('MULTIPLY_ADD', chip, 0.4, rgh)
        h = b.math('MULTIPLY_ADD', chip, 0.0, h)
    bp = b.n('ShaderNodeBump', ins={'Height': h, 'Strength': 0.05, 'Distance': 0.0002})
    p = b.principled(Base_Color=col, Roughness=rgh, Normal=bp.outputs['Normal'])
    b.feed(p.inputs['Subsurface Weight'], 0.35)
    b.feed(p.inputs['Subsurface Radius'], (1.0, 0.62, 0.35))
    b.feed(p.inputs['Subsurface Scale'], 0.0016)
    b.feed(p.inputs['Specular IOR Level'], 0.45)
    b.surface(p.outputs[0])
    return b.mat


def mat_glass():
    b = NB('DomeGlass')
    # additive glass: transparent base + fresnel-weighted reflection (never darkens what is behind)
    lw = b.n('ShaderNodeLayerWeight', ins={'Blend': 0.10})
    tr = b.n('ShaderNodeBsdfTransparent', ins={'Color': (0.95, 0.98, 0.96)})
    fac = b.math('MULTIPLY_ADD', lw.outputs['Fresnel'], 0.9)
    b.feed(fac.node.inputs[2], 0.05)
    fcol = b.n('ShaderNodeCombineColor', ins={0: fac, 1: fac, 2: fac})
    gl = b.n('ShaderNodeBsdfGlossy', ins={'Roughness': 0.02, 'Color': fcol.outputs[0]})
    mx = b.n('ShaderNodeAddShader', ins={0: tr.outputs[0], 1: gl.outputs[0]})
    b.surface(mx.outputs[0])
    sa(b.mat, 'surface_render_method', 'BLENDED')
    sa(b.mat, 'blend_method', 'BLEND')
    sa(b.mat, 'use_backface_culling', False)
    return b.mat


def mat_emit(name, col, strength, blended=False, alpha=None):
    b = NB(name)
    em = b.n('ShaderNodeEmission', ins={'Color': col, 'Strength': strength})
    if blended:
        tr = b.n('ShaderNodeBsdfTransparent')
        mx = b.n('ShaderNodeMixShader', ins={0: alpha if alpha is not None else 1.0,
                                             1: tr.outputs[0], 2: em.outputs[0]})
        b.surface(mx.outputs[0])
        sa(b.mat, 'surface_render_method', 'BLENDED')
        sa(b.mat, 'blend_method', 'BLEND')
        return b.mat, em, mx
    b.surface(em.outputs[0])
    return b.mat, em, None


def mat_leaf(name='Leaf'):
    """leaf mesh local coords: x = 0..1 along the blade, y = across (midrib at 0).
    per-object hue variation, midrib + chevron veins, insect holes (alpha), darker duller underside, translucency"""
    b = NB(name)
    tc = b.n('ShaderNodeTexCoord')
    P = tc.outputs['Object']
    lx, ly, lz = b.xyz(P)
    on = b.n('ShaderNodeObjectInfo')
    rnd = on.outputs['Random']
    nz = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 6.0, 'Detail': 4.0}).outputs['Fac']
    v = b.math('MULTIPLY_ADD', nz, 0.45, b.math('MULTIPLY', rnd, 0.75))
    col = b.ramp(v, [(0.15, (0.004, 0.018, 0.004)), (0.40, (0.010, 0.045, 0.007)),
                     (0.62, (0.025, 0.075, 0.010)), (0.82, (0.060, 0.090, 0.016)), (0.95, (0.10, 0.075, 0.02))])
    ay = b.math('ABSOLUTE', ly)
    rib = b.mr(ay, 0.010, 0.0)
    chev = b.math('FRACT', b.math('MULTIPLY', b.math('SUBTRACT', lx, b.math('MULTIPLY', ay, 1.5)), 9.0))
    vein = b.math('MULTIPLY', b.mr(b.math('ABSOLUTE', b.math('SUBTRACT', chev, 0.5)), 0.46, 0.5), b.mr(ay, 0.02, 0.04))
    vn = b.math('MAXIMUM', rib, b.math('MULTIPLY', vein, 0.7))
    col = b.mix(b.math('MULTIPLY', vn, 0.55), col, (0.09, 0.16, 0.035))
    # browned, eaten edges
    edge = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 14.0, 'Detail': 3.0}).outputs['Fac']
    brown = b.math('MULTIPLY', b.mr(edge, 0.6, 0.75), b.mr(rnd, 0.55, 0.8))
    col = b.mix(b.math('MULTIPLY', brown, 0.8), col, (0.10, 0.055, 0.015))
    geo = b.n('ShaderNodeNewGeometry')
    under = geo.outputs['Backfacing']
    col = b.mix(under, col, b.n('ShaderNodeMix', {'data_type': 'RGBA', 'blend_type': 'MULTIPLY'},
                                {'Factor_Float': 1.0, 'A_Color': col, 'B_Color': (0.45, 0.55, 0.42)}).outputs[2])
    rgh = b.math('MULTIPLY_ADD', under, 0.35, 0.42)
    h = b.math('MULTIPLY_ADD', vn, -1.0, b.math('MULTIPLY', nz, 0.3))
    bp = b.n('ShaderNodeBump', ins={'Height': h, 'Strength': 0.35, 'Distance': 0.002})
    p = b.principled(Base_Color=col, Roughness=rgh, Normal=bp.outputs['Normal'])
    b.feed(p.inputs['Specular IOR Level'], 0.4)
    tl = b.n('ShaderNodeBsdfTranslucent', ins={'Color': (0.05, 0.14, 0.015), 'Normal': bp.outputs['Normal']})
    mx = b.n('ShaderNodeMixShader', ins={0: 0.22, 1: p.outputs[0], 2: tl.outputs[0]})
    # insect holes on some leaves
    hv = b.n('ShaderNodeTexVoronoi', {'feature': 'F1'}, {'Vector': P, 'Scale': 9.0, 'W': 0.0})
    hsep = b.n('ShaderNodeSeparateColor', ins={0: hv.outputs['Color']})
    hole = b.math('MULTIPLY', b.math('LESS_THAN', hv.outputs['Distance'], 0.16),
                  b.math('MULTIPLY', b.math('GREATER_THAN', hsep.outputs[0], 0.72), b.math('GREATER_THAN', rnd, 0.45)))
    tr = b.n('ShaderNodeBsdfTransparent')
    mx2 = b.n('ShaderNodeMixShader', ins={0: hole, 1: mx.outputs[0], 2: tr.outputs[0]})
    b.surface(mx2.outputs[0])
    sa(b.mat, 'surface_render_method', 'DITHERED')
    sa(b.mat, 'use_backface_culling', False)
    return b.mat


def mat_vine():
    """bark: GN stores vlen (arc length) and vang (0..1 around); fissures along the stem, twisting, nodes"""
    b = NB('VineBark')
    tc = b.n('ShaderNodeTexCoord')
    P = tc.outputs['Object']
    vlen = b.attr('vlen')
    vang = b.attr('vang')
    a = b.math('MULTIPLY_ADD', vang, 2 * math.pi, b.math('MULTIPLY', vlen, 40.0))
    C = b.comb(b.math('MULTIPLY', vlen, 18.0), b.math('MULTIPLY', b.math('COSINE', a), 0.5),
               b.math('MULTIPLY', b.math('SINE', a), 0.5))
    mpb = b.n('ShaderNodeMapping', ins={'Vector': C, 'Scale': (1.0, 5.0, 5.0)})
    fis = b.n('ShaderNodeTexVoronoi', {'feature': 'DISTANCE_TO_EDGE'}, {'Vector': mpb.outputs['Vector'], 'Scale': 1.6})
    crack = b.mr(fis.outputs['Distance'], 0.0, 0.08)
    nz = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 220.0, 'Detail': 6.0, 'Roughness': 0.7}).outputs['Fac']
    big = b.n('ShaderNodeTexNoise', ins={'Vector': P, 'Scale': 25.0, 'Detail': 2.0}).outputs['Fac']
    v = b.math('MULTIPLY_ADD', nz, 0.5, b.math('MULTIPLY', big, 0.6))
    col = b.ramp(v, [(0.25, (0.012, 0.010, 0.005)), (0.45, (0.028, 0.026, 0.010)),
                     (0.65, (0.050, 0.038, 0.020)), (0.85, (0.075, 0.055, 0.032))])
    col = b.mix(b.math('SUBTRACT', 1.0, crack), col, (0.006, 0.006, 0.003))
    moss = b.mr(big, 0.6, 0.75)
    col = b.mix(b.math('MULTIPLY', moss, 0.45), col, (0.018, 0.045, 0.008))
    h = b.math('MULTIPLY_ADD', crack, 1.0, b.math('MULTIPLY', nz, 0.35))
    bp = b.n('ShaderNodeBump', ins={'Height': h, 'Strength': 1.0, 'Distance': 0.0018})
    p = b.principled(Base_Color=col, Roughness=b.math('MULTIPLY_ADD', crack, -0.1, 0.9), Normal=bp.outputs['Normal'])
    b.feed(p.inputs['Specular IOR Level'], 0.25)
    b.feed(p.inputs['Subsurface Weight'], 0.06)
    b.feed(p.inputs['Subsurface Scale'], 0.002)
    b.surface(p.outputs[0])
    return b.mat


def mat_flame():
    b = NB('Flame')
    tc = b.n('ShaderNodeTexCoord')
    sep = b.n('ShaderNodeSeparateXYZ', ins={0: tc.outputs['Generated']})
    col = b.ramp(sep.outputs['Z'], [(0.0, (0.15, 0.3, 1.0)), (0.16, (1.0, 0.30, 0.04)),
                                    (0.45, (1.0, 0.62, 0.20)), (1.0, (1.0, 0.92, 0.70))])
    em = b.n('ShaderNodeEmission', ins={'Color': col, 'Strength': 40.0})
    lw = b.n('ShaderNodeLayerWeight', ins={'Blend': 0.45})
    a = b.math('SUBTRACT', 1.0, lw.outputs['Facing'], clamp=True)
    tr = b.n('ShaderNodeBsdfTransparent')
    mx = b.n('ShaderNodeMixShader', ins={0: b.math('POWER', a, 0.6), 1: tr.outputs[0], 2: em.outputs[0]})
    b.surface(mx.outputs[0])
    sa(b.mat, 'surface_render_method', 'BLENDED')
    sa(b.mat, 'blend_method', 'BLEND')
    return b.mat


def mat_table():
    b = NB('TablePine')
    tc = b.n('ShaderNodeTexCoord')
    obj = tc.outputs['Object']
    mp = b.n('ShaderNodeMapping', ins={'Vector': obj, 'Scale': (0.25, 1.0, 1.0)})
    nz = b.n('ShaderNodeTexNoise', ins={'Vector': obj, 'Scale': 4.0, 'Detail': 3.0})
    vm = b.n('ShaderNodeVectorMath', {'operation': 'MULTIPLY_ADD'})
    b.l(nz.outputs['Color'], vm.inputs[0])
    vm.inputs[1].default_value = (0.08, 0.08, 0.08)
    b.l(mp.outputs['Vector'], vm.inputs[2])
    wv = b.n('ShaderNodeTexWave', {'wave_type': 'BANDS', 'bands_direction': 'Y'},
             {'Vector': vm.outputs[0], 'Scale': 9.0, 'Distortion': 6.0, 'Detail': 4.0})
    col = b.ramp(wv.outputs['Fac'], [(0.25, (0.07, 0.045, 0.025)), (0.85, (0.24, 0.15, 0.08))])
    sep = b.n('ShaderNodeSeparateXYZ', ins={0: obj})
    md = b.math('FLOORED_MODULO', sep.outputs['Y'], 0.16)
    seam = b.math('LESS_THAN', md, 0.0022)
    col = b.mix(b.math('MULTIPLY', seam, 0.9), col, (0.01, 0.007, 0.005))
    dn = b.n('ShaderNodeTexNoise', ins={'Vector': obj, 'Scale': 9.0, 'Detail': 8.0, 'Roughness': 0.7})
    dust = b.ramp(dn.outputs['Fac'], [(0.35, (0.25, 0.25, 0.25)), (0.75, (0.75, 0.75, 0.75))])
    dsep = b.n('ShaderNodeSeparateColor', ins={0: dust})
    col = b.mix(dsep.outputs[0], col, (0.30, 0.28, 0.25))
    bp = b.n('ShaderNodeBump', ins={'Height': wv.outputs['Fac'], 'Strength': 0.1})
    p = b.principled(Base_Color=col, Roughness=b.math('MULTIPLY_ADD', dsep.outputs[0], 0.4),
                     Normal=bp.outputs['Normal'])
    rr = p.inputs['Roughness'].links[0].from_node
    rr.inputs[2].default_value = 0.45
    b.surface(p.outputs[0])
    return b.mat


def mat_dust(name, alpha=1.0, emit=0.4):
    b = NB(name)
    p = b.principled(Base_Color=(0.75, 0.72, 0.66), Roughness=0.9, Alpha=alpha)
    b.feed(p.inputs['Emission Color'], (1.0, 0.95, 0.85))
    b.feed(p.inputs['Emission Strength'], emit)
    b.surface(p.outputs[0])
    sa(b.mat, 'surface_render_method', 'BLENDED')
    sa(b.mat, 'blend_method', 'BLEND')
    return b.mat, p

# ----------------------------------------------------------------------------- 2D SDF relief carving


def sd_ellipse(U, V, cx, cy, rx, ry, ang=0.0):
    du, dv = U - cx, V - cy
    c, s = math.cos(ang), math.sin(ang)
    a = c * du + s * dv
    b = -s * du + c * dv
    k = np.sqrt((a / rx) ** 2 + (b / ry) ** 2)
    return (k - 1.0) * min(rx, ry)


def sd_chain(U, V, pts, rads):
    if not isinstance(rads, (list, tuple)):
        rads = [rads] * len(pts)
    d = np.full(U.shape, 1e3)
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        ra, rb = rads[i], rads[i + 1]
        bax, bay = bx - ax, by - ay
        L2 = bax * bax + bay * bay + 1e-12
        h = np.clip(((U - ax) * bax + (V - ay) * bay) / L2, 0, 1)
        dd = np.hypot(U - ax - bax * h, V - ay - bay * h) - (ra + (rb - ra) * h)
        d = np.minimum(d, dd)
    return d


def eval_prims(U, V, prims, edge=0.0016):
    h = np.zeros_like(U)
    for p in prims:
        k = p[0]
        if k == 'e':
            d = sd_ellipse(U, V, *p[1:6])
        elif k == 'c':
            d = np.hypot(U - p[1], V - p[2]) - p[3]
        elif k == 's':
            d = sd_chain(U, V, p[1], p[2])
        else:
            continue
        prof = np.sqrt(np.clip(-d / edge, 0, 1))
        dome = np.clip(-d / (edge * 3.5), 0, 1)
        h = np.maximum(h, p[-1] * prof * (0.75 + 0.25 * dome))
    for p in prims:
        k = p[0]
        if k == 'pit':
            f = np.clip(1 - np.hypot(U - p[1], V - p[2]) / p[3], 0, 1)
            h -= p[4] * np.sqrt(f) * (h > 0.0005)
        elif k == 'g':
            d = sd_chain(U, V, p[1], 0.0)
            f = np.clip(1 - d / p[2], 0, 1)
            h -= p[3] * f ** 0.7 * (h > 0.0005)
    return np.maximum(h, 0)


# animals in local units: about 0.05 long, v in [-0.015, 0.012], facing +u
ELEPHANT = [
    ('e', -0.002, 0.000, 0.0150, 0.0095, 0.0, 0.0050),
    ('c', 0.0145, 0.0035, 0.0068, 0.0056),
    ('e', 0.0100, 0.0030, 0.0046, 0.0064, -0.2, 0.0064),
    ('s', [(0.0195, 0.0010), (0.0225, -0.0040), (0.0232, -0.0090), (0.0265, -0.0122)],
     [0.0030, 0.0024, 0.0019, 0.0015], 0.0054),
    ('s', [(0.0180, -0.0015), (0.0212, -0.0052), (0.0250, -0.0047)], [0.0011, 0.0009, 0.0006], 0.0062),
    ('s', [(0.0075, -0.004), (0.0080, -0.0135)], [0.0033, 0.0030], 0.0048),
    ('s', [(0.0030, -0.004), (0.0026, -0.0135)], [0.0031, 0.0028], 0.0040),
    ('s', [(-0.0110, -0.004), (-0.0115, -0.0135)], [0.0034, 0.0030], 0.0048),
    ('s', [(-0.0068, -0.004), (-0.0062, -0.0135)], [0.0031, 0.0028], 0.0040),
    ('s', [(-0.0165, 0.002), (-0.0195, -0.004), (-0.0196, -0.0072)], [0.0009, 0.0008, 0.0013], 0.0040),
    ('pit', 0.0168, 0.0060, 0.0011, 0.0018),
    ('g', [(0.0072, 0.0068), (0.0062, 0.0020), (0.0080, -0.0020)], 0.0005, 0.0012),
    ('g', [(-0.0140, -0.0010), (-0.0050, -0.0045), (0.0040, -0.0040)], 0.0004, 0.0008),
]
MONKEY = [
    ('e', 0.000, -0.002, 0.0062, 0.0085, -0.25, 0.0052),
    ('c', 0.0040, 0.0083, 0.0050, 0.0056),
    ('e', 0.0078, 0.0073, 0.0026, 0.0022, 0.0, 0.0063),
    ('c', 0.0008, 0.0104, 0.0019, 0.0060),
    ('s', [(0.0035, 0.0020), (0.0090, 0.0058), (0.0118, 0.0128)], [0.0019, 0.0016, 0.0015], 0.0058),
    ('s', [(0.0020, -0.0010), (0.0070, -0.0060), (0.0102, -0.0068)], 0.0017, 0.0057),
    ('s', [(-0.0020, -0.0080), (0.0040, -0.0105), (0.0030, -0.0140)], [0.0026, 0.0020, 0.0016], 0.0055),
    ('s', [(-0.0050, -0.0085), (-0.0110, -0.0100), (-0.0160, -0.0060), (-0.0170, 0.0010),
           (-0.0140, 0.0055), (-0.0100, 0.0050), (-0.0095, 0.0022)],
     [0.0013, 0.0012, 0.0011, 0.0010, 0.0010, 0.0009, 0.0008], 0.0046),
    ('pit', 0.0061, 0.0097, 0.0008, 0.0015),
    ('g', [(0.0072, 0.0062), (0.0092, 0.0064)], 0.0004, 0.0010),
]
CROC = [
    ('e', 0.000, 0.000, 0.0200, 0.0055, 0.0, 0.0048),
    ('e', 0.0235, 0.0012, 0.0080, 0.0042, 0.05, 0.0050),
    ('s', [(0.0260, 0.0010), (0.0400, 0.0002)], [0.0034, 0.0022], 0.0048),
    ('c', 0.0230, 0.0052, 0.0018, 0.0062),
    ('s', [(-0.0180, 0.0), (-0.0300, 0.0025), (-0.0400, -0.0010), (-0.0480, 0.0030)],
     [0.0045, 0.0030, 0.0020, 0.0008], 0.0044),
    ('s', [(0.0110, -0.0030), (0.0150, -0.0080), (0.0185, -0.0090)], [0.0022, 0.0018, 0.0014], 0.0046),
    ('s', [(-0.0100, -0.0030), (-0.0070, -0.0085), (-0.0035, -0.0092)], [0.0022, 0.0018, 0.0014], 0.0046),
    ('s', [(0.0090, 0.0030), (0.0130, 0.0078)], 0.0016, 0.0040),
    ('s', [(-0.0120, 0.0030), (-0.0090, 0.0078)], 0.0016, 0.0040),
] + [('c', -0.016 + i * 0.0045, 0.0042, 0.0013, 0.0058) for i in range(8)] + [
    ('pit', 0.0236, 0.0055, 0.0007, 0.0012),
    ('g', [(0.0270, -0.0002), (0.0400, -0.0004)], 0.0005, 0.0012),
    ('g', [(-0.0170, -0.0010), (0.0170, -0.0010)], 0.0004, 0.0007),
]
ANIMALS = {'elephant': ELEPHANT, 'monkey': MONKEY, 'croc': CROC}
ANIMAL_R = {'elephant': 0.032, 'monkey': 0.022, 'croc': 0.050}


def stamp(Hf, X, Y, prims, cx, cy, s, ang, flip=False, hscale=1.0, edge=0.0016, R=0.05):
    Rw = R * s
    m = (np.abs(X - cx) < Rw) & (np.abs(Y - cy) < Rw)
    if not m.any():
        return
    x = X[m] - cx
    y = Y[m] - cy
    c, sn = math.cos(ang), math.sin(ang)
    u = (c * x + sn * y) / s
    v = (-sn * x + c * y) / s
    if flip:
        u = -u
    h = eval_prims(u, v, prims, edge) * hscale
    Hf[m] = np.maximum(Hf[m], h)


def blur2(A, k):
    P = np.pad(A, k, mode='edge')
    c = np.pad(P.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = 2 * k + 1
    S = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
    return S / (n * n)


BAND = 0.045
BOX_W, BOX_D = 0.46, 0.40
GAP = 0.006
LID_CY = BOX_D + GAP          # lid centre y
WELL_R = 0.068


def board_heights(X, Y, W, D, w, kind):
    """kind = 'base' or 'lid'. returns H, dust, wear (2D arrays)"""
    ax, ay = np.abs(X), np.abs(Y)
    dx, dy = W / 2 - ax, D / 2 - ay
    dout = np.minimum(dx, dy)
    prof_x = [0, 0.0014, 0.00275, 0.0041, 0.0055, 0.0075, w - 0.0075, w - 0.0055, w - 0.00275,
              w - 0.0008, w, w + 0.0012, 1.0]
    prof_h = [0.0078, 0.0097, 0.0102, 0.0097, 0.0080, 0.0042, 0.0042, 0.0072, 0.0094, 0.0090,
              0.0060, 0.0, 0.0]
    H = np.interp(dout, prof_x, prof_h)
    # ---- band relief (t along band, n across, positive inwards)
    side_fb = dy < dx
    t = np.where(side_fb, np.where(Y < 0, X, -X), np.where(X < 0, -Y, Y))
    n = dout - w / 2
    zone = np.clip((dout - 0.0068) / 0.0012, 0, 1) * np.clip((w - 0.0068 - dout) / 0.0012, 0, 1)
    inband = zone > 0
    feat = np.zeros_like(H)
    # animals in band: (kind, t position on which side) -> global placement
    if kind == 'base':
        placements = [('croc', 'front', 0.02, False), ('elephant', 'left', 0.0, False),
                      ('monkey', 'right', 0.0, True), ('elephant', 'back', 0.075, True),
                      ('monkey', 'back', -0.07, False), ('monkey', 'front', -0.12, False),
                      ('elephant', 'front', 0.13, True)]
    else:
        placements = [('croc', 'back', 0.0, True), ('elephant', 'left', 0.0, False),
                      ('monkey', 'right', 0.0, False), ('monkey', 'front', 0.08, True),
                      ('elephant', 'front', -0.08, False)]
    supp = np.ones_like(H)
    for an, side, tp, flip in placements:
        if side == 'front':
            cx, cy, ang = tp, -D / 2 + w / 2, 0.0
        elif side == 'back':
            cx, cy, ang = -tp, D / 2 - w / 2, math.pi
        elif side == 'left':
            cx, cy, ang = -W / 2 + w / 2, -tp, -math.pi / 2
        else:
            cx, cy, ang = W / 2 - w / 2, tp, math.pi / 2
        s = 0.9
        stamp(feat, X, Y, ANIMALS[an], cx, cy, s, ang, flip)
        # suppress vines around the animal (along band direction)
        R = ANIMAL_R[an] * s
        d = np.hypot(X - cx, Y - cy)
        supp = np.minimum(supp, np.clip((d - R) / 0.006, 0, 1))
    # vine
    A, k, rv = 0.0068, 2 * math.pi / 0.072, 0.0017
    tb, nb = t[inband], n[inband]
    n0 = A * np.sin(k * tb)
    slope = A * k * np.cos(k * tb)
    dist = np.abs(nb - n0) / np.sqrt(1 + slope ** 2)
    hv = 0.0030 * np.sqrt(np.clip(1 - (dist / rv) ** 2, 0, 1))
    hl = np.zeros_like(tb)
    for j in range(-10, 11):
        tj = (j + 0.5) * math.pi / k
        sgn = 1 if j % 2 == 0 else -1
        for (dt, dn, ang, sz) in ((0.0032, 0.0052, 0.85, 1.0), (-0.0042, 0.0030, 2.4, 0.7)):
            cx, cy = tj + dt, sgn * (A + dn) * (1 if sz == 1.0 else -0.2)
            if sz != 1.0:
                cy = sgn * (A - 0.0010) - sgn * 0.0050
            a = sgn * ang
            rx, ry = 0.0062 * sz, 0.0028 * sz
            d = sd_ellipse(tb, nb, cx, cy, rx, ry, a)
            prof = np.sqrt(np.clip(-d / 0.0012, 0, 1)) * (0.8 + 0.2 * np.clip(-d / 0.003, 0, 1))
            c, s_ = math.cos(a), math.sin(a)
            la = c * (tb - cx) + s_ * (nb - cy)
            lb = -s_ * (tb - cx) + c * (nb - cy)
            rib = np.clip(1 - np.abs(lb) / 0.00045, 0, 1) * (np.abs(la) < rx * 0.85)
            hl = np.maximum(hl, 0.0034 * prof - 0.0008 * rib * (prof > 0))
    fv = np.maximum(hv, hl) * supp[inband]
    feat[inband] = np.maximum(feat[inband], fv)
    chisel = 0.00012 * np.sin(X * 2300 + np.sin(Y * 900) * 3) * np.sin(Y * 1700 + X * 300)
    Hband = 0.0042 + feat * zone + chisel * zone
    H = np.where(inband, np.maximum(H, Hband), H)
    # corners under brass caps
    corner = (dx < 0.053) & (dy < 0.053)
    H = np.where(corner, 0.0102, H)
    # ---- inner area
    inner = dout > w + 0.0012
    if kind == 'base':
        r = np.hypot(X, Y)
        H -= 0.0006 * np.clip(1 - np.abs(r - 0.090) / 0.0007, 0, 1) * inner
        H -= 0.0005 * np.clip(1 - np.abs(r - 0.096) / 0.0005, 0, 1) * inner
    else:
        panel = np.clip((dout - (w + 0.004)) / 0.0015, 0, 1)
        pf = np.zeros_like(H)
        lid_scene(pf, X, Y)
        tool = 0.00018 * np.sin(X * 1500 + 2 * np.sin(Y * 600)) * np.sin(Y * 1300)
        Hp = -0.0025 + pf + tool
        H = np.where(panel > 0, H * (1 - panel) + Hp * panel, H)
    blur = blur2(H, 3)
    dust = np.clip((blur - H) / 0.0010, 0, 1)
    dust = np.clip(dust + 0.55 * zone * (1 - np.clip(feat / 0.0015, 0, 1)), 0, 1)
    if kind == 'lid':
        dust = np.clip(dust + 0.5 * (pf < 0.0006) * (dout > w + 0.006), 0, 1)
    wear = np.clip((H - blur) / 0.0007, 0, 1)
    wear = np.maximum(wear, np.clip((H - 0.0095) / 0.0006, 0, 1))
    # uneven hand wear: strongest on the front rim and near the corners, patchy
    rng = np.random.default_rng(5 if kind == 'base' else 6)
    patch = blur2(blur2(rng.random(H.shape), 12), 12)
    patch = np.clip((patch - patch.mean()) / (patch.std() + 1e-9) * 0.35 + 0.5, 0, 1)
    front = np.clip((-Y / (D / 2) + 0.2), 0, 1) if kind == 'base' else np.clip(Y / (D / 2) + 0.2, 0, 1)
    rim = np.clip(1 - dout / 0.012, 0, 1)
    wear = np.clip(wear * (0.35 + 0.9 * patch) + rim * front * patch * 0.8, 0, 1)
    # grime collects at the inner foot of the band
    foot = np.clip(1 - np.abs(dout - (w + 0.0015)) / 0.003, 0, 1)
    dust = np.clip(dust + 0.6 * foot, 0, 1)
    inner = np.clip((dout - (w + 0.0035)) / 0.002, 0, 1)
    if kind != 'base':
        inner = inner * 0.0
    return H, dust, wear, inner


def lid_scene(pf, X, Y):
    """big carved jungle panel on the inside of the open lid (lid-local coords, up = +Y)"""
    stamp(pf, X, Y, ELEPHANT, -0.070, -0.040, 3.0, 0.0, False, 1.25, edge=0.0011)
    stamp(pf, X, Y, CROC, 0.060, -0.108, 1.85, 0.0, True, 1.2, edge=0.0012)
    stamp(pf, X, Y, MONKEY, 0.105, 0.030, 2.6, 0.0, True, 1.25, edge=0.0011)
    hv = np.zeros_like(pf)
    vine = [(-0.185, 0.108), (-0.12, 0.128), (-0.05, 0.104), (0.02, 0.122), (0.09, 0.112),
            (0.15, 0.128), (0.185, 0.115)]
    d = sd_chain(X, Y, vine, 0.0035)
    hv = np.maximum(hv, 0.0050 * np.sqrt(np.clip(-d / 0.0016, 0, 1)))
    d = sd_chain(X, Y, [(0.071, 0.116), (0.067, 0.095), (0.074, 0.066)], [0.0026, 0.0022, 0.0020])
    hv = np.maximum(hv, 0.0050 * np.sqrt(np.clip(-d / 0.0014, 0, 1)))
    rnd = random.Random(3)
    leaves = []
    for (cx, cy, base_a) in [(-0.165, 0.128, -0.6), (0.16, 0.128, -2.5), (-0.17, -0.135, 0.7),
                             (0.172, -0.13, 2.3), (-0.02, 0.110, -1.4), (-0.17, 0.02, 0.1)]:
        for i in range(6):
            a = base_a + (i - 2.5) * 0.42
            L = 0.026 + rnd.uniform(-0.004, 0.006)
            leaves.append((cx + math.cos(a) * L * 0.55, cy + math.sin(a) * L * 0.55, L * 0.5, L * 0.17, a))
    for i in range(10):
        tt = i / 9
        x = -0.17 + tt * 0.34
        y = 0.115 + 0.01 * math.sin(tt * 9) + (0.012 if i % 2 else -0.012)
        a = (0.9 if i % 2 else -0.9) + 1.57 * (1 if i % 2 else -1) * 0.0
        leaves.append((x, y, 0.009, 0.0042, a))
    for (cx, cy, rx, ry, a) in leaves:
        d = sd_ellipse(X, Y, cx, cy, rx, ry, a)
        prof = np.sqrt(np.clip(-d / 0.0016, 0, 1))
        c, s_ = math.cos(a), math.sin(a)
        lb = -s_ * (X - cx) + c * (Y - cy)
        la = c * (X - cx) + s_ * (Y - cy)
        rib = np.clip(1 - np.abs(lb) / 0.0006, 0, 1) * (np.abs(la) < rx * 0.85)
        hv = np.maximum(hv, (0.0045 - 0.0012 * rib) * prof)
    # sun medallion with rays (a nod to our mascot)
    sx, sy = -0.035, 0.065
    r = np.hypot(X - sx, Y - sy)
    hv = np.maximum(hv, 0.0058 * np.sqrt(np.clip((0.020 - r) / 0.0016, 0, 1)))
    hv -= 0.0012 * np.clip(1 - np.abs(r - 0.014) / 0.0006, 0, 1) * (r < 0.021)
    ang = np.arctan2(Y - sy, X - sx)
    ray = (np.cos(ang * 12) > 0.55) & (r > 0.023) & (r < 0.036)
    hv = np.maximum(hv, 0.0040 * ray * np.clip((0.036 - r) / 0.003, 0, 1))
    # grass under elephant and water ripples by the croc
    for i in range(14):
        gx = -0.16 + i * 0.012
        d = sd_chain(X, Y, [(gx, -0.088), (gx + 0.004, -0.074)], [0.0012, 0.0004])
        hv = np.maximum(hv, 0.0030 * np.sqrt(np.clip(-d / 0.0008, 0, 1)))
    for j in range(3):
        yy = -0.128 - j * 0.007
        pts = [(x, yy + 0.002 * math.sin(x * 160 + j)) for x in np.linspace(-0.03, 0.17, 30)]
        d = sd_chain(X, Y, pts, 0.0)
        hv -= 0.0010 * np.clip(1 - d / 0.0007, 0, 1)
    pf[:] = np.maximum(pf, hv)
    pf[:] = np.maximum(pf, 0.0) if False else pf


def grid_obj(name, cx, cy, W, D, res, kind, mat):
    nx = int(round(W / res)) + 1
    ny = int(round(D / res)) + 1
    xs = np.linspace(-W / 2, W / 2, nx)
    ys = np.linspace(-D / 2, D / 2, ny)
    X, Y = np.meshgrid(xs, ys)
    H, dust, wear, inner = board_heights(X, Y, W, D, BAND, kind)
    verts = np.column_stack([X.ravel(), Y.ravel(), H.ravel()]).astype(np.float32)
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    faces = np.column_stack([i, i + 1, i + 1 + nx, i + nx])
    if kind == 'base':
        fc = verts[faces].mean(1)
        faces = faces[np.hypot(fc[:, 0], fc[:, 1]) > WELL_R]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set('co', verts.ravel())
    nf = len(faces)
    me.loops.add(nf * 4)
    me.loops.foreach_set('vertex_index', faces.ravel().astype(np.int32))
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * 4, 4, dtype=np.int32))
    me.update(calc_edges=True)
    for kname, arr in (('dust', dust), ('wear', wear), ('inner', inner)):
        at = me.attributes.new(kname, 'FLOAT', 'POINT')
        at.data.foreach_set('value', arr.ravel().astype(np.float32))
    me.shade_smooth()
    me.materials.append(mat)
    o = new_obj(name, me)
    o.location = (cx, cy, 0.0)
    return o


# ============================================================================= BUILD SCENE
print('[build] clearing scene')
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

WOOD_DARK, WOOD_LIGHT = (0.019, 0.0090, 0.0045), (0.088, 0.047, 0.025)
M_WOOD = mat_oldwood('CarvedHardwood', WOOD_DARK, WOOD_LIGHT, attr=True, axis='X', plank_w=0.062,
                     rough=(0.50, 0.86), bump=0.32)
M_WOOD_SIDE = mat_oldwood('BoxHardwood', WOOD_DARK, WOOD_LIGHT, axis='X', rough=(0.55, 0.88), seed=1.0,
                          scratches=False)
M_WOOD_SIDE_X = M_WOOD_SIDE      # one material for all box walls (keeps EEVEE shader compile time sane)
M_SPLINTER, _ = mat_simple('Splinter', (0.16, 0.10, 0.05), 0.8)   # fresh pale wood inside the break
M_BRASS = mat_brass()
M_IVORY = mat_ivory()
M_IVORY_PLAIN = mat_ivory('IvoryPlain', pips=False)
M_PIP, _ = mat_simple('Pip', (0.015, 0.010, 0.007), 0.35)
M_EYE, _ = mat_simple('BeadEye', (0.008, 0.006, 0.005), 0.12)
M_TILE_A = mat_oldwood('TileBoxwood', (0.25, 0.165, 0.080), (0.50, 0.36, 0.19), sc=2.2, rough=(0.55, 0.8),
                       bump=0.18, knots=False, scratches=False, seed=3.0, ring_scale=40.0)
M_TILE_B = mat_oldwood('TileJade', (0.022, 0.065, 0.040), (0.070, 0.165, 0.095), sc=2.2, rough=(0.5, 0.78),
                       bump=0.18, knots=False, scratches=False, seed=4.0, ring_scale=40.0)
M_GLASS = mat_glass()
def mat_well():
    b = NB('Well')
    tc = b.n('ShaderNodeTexCoord')
    nz = b.n('ShaderNodeTexNoise', ins={'Vector': tc.outputs['Object'], 'Scale': 45.0, 'Detail': 6.0,
                                        'Distortion': 2.5, 'Roughness': 0.6})
    col = b.ramp(nz.outputs['Fac'], [(0.50, (0, 0, 0)), (0.72, (0.12, 0.9, 0.25)), (0.85, (0.5, 1.0, 0.55))])
    em = b.n('ShaderNodeEmission', ins={'Color': col, 'Strength': 0.0})
    p = b.principled(Base_Color=(0.004, 0.004, 0.0035), Roughness=0.6)
    add = b.n('ShaderNodeAddShader', ins={0: p.outputs[0], 1: em.outputs[0]})
    b.surface(add.outputs[0])
    return b.mat, em


M_WELL, EM_WELL = mat_well()
M_LEAF = mat_leaf()
M_VINE = mat_vine()
M_TABLE = mat_table()
M_WAX, _ = mat_simple('Wax', (0.82, 0.74, 0.58), 0.38)
for k, v in (('Subsurface Weight', 0.7), ('Subsurface Scale', 0.008)):
    try:
        _.inputs[k].default_value = v
    except Exception:
        pass
M_WICK, _ = mat_simple('Wick', (0.01, 0.008, 0.006), 0.8)
M_FLAME = mat_flame()
M_WALL, _ = mat_simple('Plaster', (0.075, 0.072, 0.075), 0.92)
M_FRAME = mat_wood('WindowWood', (0.02, 0.014, 0.01), (0.07, 0.05, 0.03), axis='X', coat=0.0, rough=0.7)
M_SKY, _, _ = mat_emit('NightSky', (0.025, 0.045, 0.10), 1.0)
M_MOON, _, _ = mat_emit('MoonDisc', (0.85, 0.90, 1.0), 6.0)
M_PAWN = mat_oldwood('PawnWood', (0.30, 0.30, 0.30), (0.95, 0.95, 0.95), sc=5, bump=0.35, rough=(0.36, 0.6),
                     scallop=520.0, knots=False, scratches=False, seed=5.0, obj_tint=True)
# per-pawn stain (Object.color): honey, red-brown, ebony, olive
PAWN_MATS = [(0.46, 0.27, 0.10), (0.24, 0.075, 0.035), (0.05, 0.04, 0.034), (0.17, 0.16, 0.065)]

# ---------------------------------------------------------------- carved board halves
t0 = time.time()
BASE = grid_obj('BoardBase', 0.0, 0.0, BOX_W, BOX_D, 0.0011, 'base', M_WOOD)
LID = grid_obj('BoardLid', 0.0, LID_CY, BOX_W, BOX_D, 0.0011, 'lid', M_WOOD)
print(f'[build] carved heightfields {time.time() - t0:.1f}s')

WALL_TOP = 0.0074


def box_walls(prefix, cy):
    th = 0.005
    hgt = WALL_TOP - TABLE_Z
    zc = (WALL_TOP + TABLE_Z) / 2
    e = 0.0005
    for nm, size, loc, mat in (
            ('F', (BOX_W - 2 * e, th, hgt), (0, cy - BOX_D / 2 + e + th / 2, zc), M_WOOD_SIDE_X),
            ('B', (BOX_W - 2 * e, th, hgt), (0, cy + BOX_D / 2 - e - th / 2, zc), M_WOOD_SIDE_X),
            ('L', (th, BOX_D - 2 * e - 2 * th, hgt), (-BOX_W / 2 + e + th / 2, cy, zc), M_WOOD_SIDE),
            ('R', (th, BOX_D - 2 * e - 2 * th, hgt), (BOX_W / 2 - e - th / 2, cy, zc), M_WOOD_SIDE)):
        o = box_obj(f'{prefix}Wall{nm}', size, loc, mat, bevel=0.0014)


box_walls('Base', 0.0)
box_walls('Lid', LID_CY)


def brass_cap(name, cx, cy, sx, sy):
    """corner fitting: top plate + two side flanges + rivets. sx,sy = +-1 corner direction"""
    bm = bmesh.new()
    S = 0.054
    out = 0.0011
    top_z = 0.0102
    t = 0.0022
    px = cx + sx * (BOX_W / 2 - S / 2 + out)
    py = cy + sy * (BOX_D / 2 - S / 2 + out)
    cube_into(bm, (S, S, t), (px, py, top_z + t / 2 - 0.0002))
    fl = 0.0018
    zc = (top_z + t + TABLE_Z + 0.012) / 2
    hz = (top_z + t) - (TABLE_Z + 0.012)
    cube_into(bm, (fl, S, hz), (cx + sx * (BOX_W / 2 + 0.0002 + fl / 2), py, zc))
    cube_into(bm, (S, fl, hz), (px, cy + sy * (BOX_D / 2 + 0.0002 + fl / 2), zc))
    o = bm_to_obj(name, bm, M_BRASS)
    add_bevel(o, 0.0008, 2)
    # rivets
    bm = bmesh.new()
    for (ox, oy) in ((0.4, 0.4), (-0.25, 0.4), (0.4, -0.25)):
        r = bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=6, radius=0.0019)
        bmesh.ops.transform(bm, verts=r['verts'], matrix=Matrix.Translation(
            (px + sx * ox * S * 0.8, py + sy * oy * S * 0.8, top_z + t - 0.0006)) @
            Matrix.Diagonal((1, 1, 0.55, 1)))
    bm_to_obj(name + 'Rivets', bm, M_BRASS)
    return o


for (cy, nm) in ((0.0, 'Base'), (LID_CY, 'Lid')):
    for sx in (-1, 1):
        for sy in (-1, 1):
            brass_cap(f'{nm}Cap{sx}{sy}', 0.0, cy, sx, sy)

# hinges across the gap
for hx in (-0.13, 0.13):
    bm = bmesh.new()
    r = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=0.0042, radius2=0.0042, depth=0.05)
    bmesh.ops.transform(bm, verts=r['verts'], matrix=Matrix.Translation((hx, BOX_D / 2 + GAP / 2, 0.0136)) @
                        Matrix.Rotation(math.pi / 2, 4, 'Y'))
    cube_into(bm, (0.05, 0.0050, 0.0012), (hx, BOX_D / 2 - 0.0028, 0.0104))
    cube_into(bm, (0.05, 0.0050, 0.0012), (hx, BOX_D / 2 + GAP + 0.0028, 0.0104))
    o = bm_to_obj(f'Hinge{hx}', bm, M_BRASS)
    add_bevel(o, 0.0005, 2)

# ---------------------------------------------------------------- dark well, brass ring, glass dome
bm = bmesh.new()
r = bmesh.ops.create_cone(bm, cap_ends=False, segments=64, radius1=WELL_R + 0.0006,
                          radius2=WELL_R + 0.0006, depth=0.038)
bmesh.ops.translate(bm, verts=r['verts'], vec=(0, 0, 0.0015 - 0.019))
bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
r2 = bmesh.ops.create_circle(bm, cap_ends=True, segments=64, radius=WELL_R + 0.0006)
bmesh.ops.translate(bm, verts=r2['verts'], vec=(0, 0, -0.0365))
WELL = bm_to_obj('Well', bm, M_WELL)

bm = bmesh.new()
bmesh.ops.create_circle(bm, segments=1, radius=0.001)  # dummy to init
bm.clear()
# torus ring
R0, r0 = 0.0725, 0.0058
nu, nv = 96, 16
vs = []
for i in range(nu):
    a = 2 * math.pi * i / nu
    for j in range(nv):
        b = 2 * math.pi * j / nv
        x = (R0 + r0 * math.cos(b)) * math.cos(a)
        y = (R0 + r0 * math.cos(b)) * math.sin(a)
        z = 0.0032 + r0 * math.sin(b) * 0.8
        vs.append(bm.verts.new((x, y, z)))
for i in range(nu):
    for j in range(nv):
        a = vs[i * nv + j]
        b_ = vs[((i + 1) % nu) * nv + j]
        c = vs[((i + 1) % nu) * nv + (j + 1) % nv]
        d = vs[i * nv + (j + 1) % nv]
        bm.faces.new((a, b_, c, d))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
RING = bm_to_obj('DomeRing', bm, M_BRASS)

DOME_R, DOME_ZS, DOME_Z0 = 0.0712, 1.18, 0.0040
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=72, v_segments=36, radius=DOME_R)
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < -1e-6], context='VERTS')
for v in bm.verts:
    v.co.z *= DOME_ZS
DOME = bm_to_obj('GlassDome', bm, M_GLASS)
DOME.location = (0, 0, DOME_Z0)

# ---------------------------------------------------------------- track tiles (two curving paths)
TILES = []   # (x, y, ang)


def track(sign):
    pts = []
    th = math.radians(246)
    end = math.radians(100)
    n = 400
    for i in range(n + 1):
        t = th + (end - th) * i / n
        rr = 0.120 + 0.011 * math.sin(2.6 * (t - th))
        x, y = rr * math.cos(t), rr * math.sin(t)
        pts.append((sign * x, y))
    # resample by arc length
    out = []
    acc = 0.0
    nxt = 0.0
    step = 0.0238
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        seg = math.hypot(x1 - x0, y1 - y0)
        while acc + seg >= nxt:
            f = (nxt - acc) / seg
            x, y = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
            out.append((x, y, math.atan2(y1 - y0, x1 - x0)))
            nxt += step
        acc += seg
    return out


TRACK_L = track(1)
TRACK_R = track(-1)
bm = bmesh.new()
TS = 0.0196
for ti, tr_ in enumerate((TRACK_L, TRACK_R)):
    for i, (x, y, a) in enumerate(tr_):
        idx = (i + ti) % 2
        cube_into(bm, (TS, TS, 0.0030), (x, y, 0.0), Matrix.Rotation(a, 3, 'Z'), idx)
        TILES.append((x, y, a))
TILE_OBJ = bm_to_obj('Tiles', bm, [M_TILE_A, M_TILE_B])
add_bevel(TILE_OBJ, 0.0012, 3)
TILE_TOP = 0.0015
print(f'[build] tiles: {len(TRACK_L)} + {len(TRACK_R)}')

# tile mask raster for dice ground lookup
TM_RES = 0.001
TM = np.zeros((420, 480), dtype=bool)   # y from -0.21, x from -0.24
_yy, _xx = np.mgrid[0:420, 0:480]
_X = -0.24 + _xx * TM_RES
_Y = -0.21 + _yy * TM_RES
for (x, y, a) in TILES:
    c, s = math.cos(a), math.sin(a)
    u = c * (_X - x) + s * (_Y - y)
    v = -s * (_X - x) + c * (_Y - y)
    TM |= (np.abs(u) < TS / 2) & (np.abs(v) < TS / 2)


def tile_at(x, y):
    i = int((y + 0.21) / TM_RES)
    j = int((x + 0.24) / TM_RES)
    if 0 <= i < 420 and 0 <= j < 480:
        return TM[i, j]
    return False

# ---------------------------------------------------------------- pawns (carved animal figures, ~2x v1)
PAWN_LEN, PAWN_WID, PAWN_HGT = 0.042, 0.032, 0.048
PED_R, PED_H = 0.0165, 0.0058


def lathe(bm, prof, seg=48, mat_index=0):
    """prof: list of (r, z) bottom->top; closed with centre caps"""
    rings = []
    for (r, z) in prof:
        ring = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for k in range(seg):
            f = bm.faces.new((rings[i][k], rings[i][(k + 1) % seg], rings[i + 1][(k + 1) % seg], rings[i + 1][k]))
            f.material_index = mat_index
    for ring, up in ((rings[0], False), (rings[-1], True)):
        f = bm.faces.new(ring if up else ring[::-1])
        f.material_index = mat_index
    return rings


def tube_into(bm, pts, r0, r1, seg=10, mat_index=0):
    """tapered tube along a polyline (model units), pointed tip"""
    pts = [Vector(p) for p in pts]
    # densify
    dense = []
    for i in range(len(pts) - 1):
        for k in range(6):
            dense.append(pts[i].lerp(pts[i + 1], k / 6))
    dense.append(pts[-1])
    n = len(dense)
    rings = []
    prev_n = None
    for i, p in enumerate(dense):
        t = (dense[min(i + 1, n - 1)] - dense[max(i - 1, 0)]).normalized()
        if prev_n is None:
            prev_n = t.orthogonal().normalized()
        nrm = (prev_n - t * prev_n.dot(t)).normalized()
        prev_n = nrm
        bi = t.cross(nrm)
        r = r0 + (r1 - r0) * (i / (n - 1))
        ring = [bm.verts.new(p + (nrm * math.cos(2 * math.pi * k / seg) + bi * math.sin(2 * math.pi * k / seg)) * r)
                for k in range(seg)]
        rings.append(ring)
    for i in range(n - 1):
        for k in range(seg):
            f = bm.faces.new((rings[i][k], rings[i][(k + 1) % seg], rings[i + 1][(k + 1) % seg], rings[i + 1][k]))
            f.material_index = mat_index
    tip = bm.verts.new(dense[-1] + (dense[-1] - dense[-2]).normalized() * r1 * 1.5)
    for k in range(seg):
        f = bm.faces.new((rings[-1][k], rings[-1][(k + 1) % seg], tip))
        f.material_index = mat_index
    f = bm.faces.new(rings[0][::-1])
    f.material_index = mat_index


def sphere_into(bm, p, r, mat_index, sz=(1, 1, 1)):
    res = bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=8, radius=r)
    bmesh.ops.transform(bm, verts=res['verts'], matrix=Matrix.Translation(p) @ Matrix.Diagonal((*sz, 1)))
    for f in {f for v in res['verts'] for f in v.link_faces}:
        f.material_index = mat_index


def build_pawn(name, kind, mat, x, y, yaw):
    mb = bpy.data.metaballs.new(name + 'MB')
    mb.resolution = 0.032
    mb.render_resolution = 0.032
    mb.threshold = 0.6
    o = bpy.data.objects.new(name + 'MB', mb)
    SC.collection.objects.link(o)
    xb = bmesh.new()      # extras in model units: 0 wood, 1 ivory, 2 eye

    def ball(p, r):
        e = mb.elements.new(type='BALL')
        e.co = p
        e.radius = r

    def ell(p, r, sz):
        e = mb.elements.new(type='ELLIPSOID')
        e.co = p
        e.radius = r
        e.size_x, e.size_y, e.size_z = sz

    def chain(a, b, ra, rb, n=6):
        for i in range(n + 1):
            t = i / n
            ball(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)), ra + (rb - ra) * t)

    def path(pts, ra, rb, n=4):
        tot = len(pts) - 1
        for i in range(tot):
            chain(pts[i], pts[i + 1], ra + (rb - ra) * i / tot, ra + (rb - ra) * (i + 1) / tot, n)

    def eyes(px, py, pz, r=0.085):
        for sy in (-1, 1):
            sphere_into(xb, (px, sy * py, pz), r, 2)

    if kind == 'elephant':
        ball((-0.55, 0, 1.75), 1.2); ball((0.4, 0, 1.8), 1.12); ell((-0.1, 0, 1.35), 1.0, (1.3, 0.9, 0.7))
        ball((1.35, 0, 2.3), 0.85); ball((1.5, 0, 2.8), 0.5)
        for sy in (-1, 1):
            ell((0.92, sy * 0.78, 2.2), 0.8, (0.22, 0.95, 1.15))
            ell((0.85, sy * 0.92, 2.0), 0.5, (0.18, 0.8, 0.9))
            for sx in (-1, 1):
                chain((sx * 0.68 - 0.05, sy * 0.48, 1.3), (sx * 0.68 - 0.05, sy * 0.48, 0.30), 0.47, 0.44)
                ell((sx * 0.68 - 0.02, sy * 0.48, 0.24), 0.5, (1.05, 1.0, 0.55))
                for t_ in (-0.25, 0.0, 0.25):
                    sphere_into(xb, (sx * 0.68 + 0.36, sy * 0.48 + t_, 0.17), 0.085, 1, (0.7, 1, 0.8))
        path([(1.95, 0, 2.05), (2.35, 0, 1.45), (2.62, 0, 0.98), (2.98, 0, 1.18), (3.08, 0, 1.68),
              (2.86, 0, 2.02)], 0.40, 0.15)
        for sy in (-1, 1):
            tube_into(xb, [(1.82, sy * 0.34, 1.72), (2.22, sy * 0.40, 1.30), (2.55, sy * 0.38, 1.38)], 0.13, 0.03, 10, 1)
        chain((-1.62, 0, 1.95), (-1.88, 0, 1.1), 0.13, 0.08)
        ball((-1.92, 0, 0.98), 0.13)
        eyes(1.88, 0.47, 2.45)
    elif kind == 'monkey':
        ell((0, 0, 1.3), 0.9, (0.85, 0.8, 1.15))
        ball((0.2, 0, 2.45), 0.72)
        ell((0.55, 0, 2.66), 0.3, (0.6, 1.5, 0.45))
        ell((0.75, 0, 2.25), 0.38, (0.8, 1.0, 0.8))
        for sy in (-1, 1):
            ell((0.05, sy * 0.70, 2.55), 0.32, (0.5, 0.35, 1.0))
            path([(0.1, sy * 0.62, 1.85), (0.5, sy * 0.60, 1.15), (0.82, sy * 0.40, 0.78)], 0.27, 0.21)
            ball((0.9, sy * 0.33, 0.72), 0.22)
            chain((0.2, sy * 0.48, 0.55), (0.82, sy * 0.44, 0.35), 0.38, 0.30)
            ell((0.98, sy * 0.46, 0.18), 0.28, (1.3, 0.8, 0.5))
        path([(-0.6, 0, 0.55), (-1.3, 0, 0.45), (-1.75, 0, 1.1), (-1.65, 0, 1.9), (-1.2, 0, 2.18),
              (-0.95, 0, 1.88)], 0.20, 0.13)
        sphere_into(xb, (1.08, 0, 0.92), 0.27, 1)      # a nut held in its hands
        eyes(0.80, 0.19, 2.5, 0.075)
    elif kind == 'croc':
        ell((0, 0, 0.62), 1.0, (1.8, 0.82, 0.50))
        chain((1.25, 0, 0.78), (2.95, 0, 1.0), 0.40, 0.21, 9)       # upper jaw, open
        chain((1.25, 0, 0.48), (2.80, 0, 0.24), 0.34, 0.17, 9)      # lower jaw
        for sy in (-1, 1):
            ball((1.40, sy * 0.30, 1.08), 0.24)
            for sx in (-1, 1):
                chain((sx * 0.92, sy * 0.72, 0.45), (sx * 1.10, sy * 1.12, 0.14), 0.25, 0.22, 4)
                ell((sx * 1.14, sy * 1.16, 0.10), 0.22, (1.3, 1.0, 0.5))
            for i in range(9):
                ball((-1.6 + i * 0.34, sy * 0.26, 1.02 - 0.02 * abs(i - 4)), 0.15)
            for i in range(6):     # teeth
                tx = 1.75 + i * 0.2
                zu = 0.78 + (tx - 1.25) / 1.7 * 0.22 - 0.30
                tube_into(xb, [(tx, sy * 0.22, zu + 0.06), (tx, sy * 0.24, zu - 0.10)], 0.055, 0.012, 6, 1)
                zl = 0.48 - (tx - 1.25) / 1.55 * 0.24 + 0.24
                tube_into(xb, [(tx + 0.1, sy * 0.20, zl - 0.06), (tx + 0.1, sy * 0.22, zl + 0.09)], 0.05, 0.011, 6, 1)
        path([(-1.4, 0, 0.58), (-2.4, 0.3, 0.45), (-3.2, -0.1, 0.34), (-3.8, 0.25, 0.27)], 0.50, 0.14)
        for i in range(8):
            ball((-1.7 - i * 0.28, 0.3 * math.sin(i * 0.5) * (i / 8), 0.85 - i * 0.065), 0.12)
        eyes(1.50, 0.32, 1.20, 0.08)
    else:  # rhino
        ball((-0.4, 0, 1.42), 1.2); ball((0.5, 0, 1.45), 1.12); ball((0.55, 0, 1.95), 0.8)
        ell((1.55, 0, 1.15), 0.75, (1.3, 0.75, 0.75)); ball((2.18, 0, 0.98), 0.45)
        ell((0.02, 0, 1.45), 1.18, (0.22, 1.02, 1.04)); ell((1.02, 0, 1.55), 1.0, (0.2, 0.98, 1.0))
        for sy in (-1, 1):
            ell((1.12, sy * 0.40, 1.98), 0.28, (0.45, 0.4, 1.0))
            for sx in (-1, 1):
                chain((sx * 0.75, sy * 0.52, 1.0), (sx * 0.75, sy * 0.52, 0.28), 0.46, 0.44)
                ell((sx * 0.75 + 0.03, sy * 0.52, 0.22), 0.48, (1.05, 1.0, 0.5))
        tube_into(xb, [(2.30, 0, 1.12), (2.52, 0, 1.58), (2.46, 0, 2.05)], 0.27, 0.03, 12, 0)
        tube_into(xb, [(1.95, 0, 1.45), (2.02, 0, 1.78)], 0.17, 0.03, 10, 0)
        chain((-1.55, 0, 1.75), (-1.75, 0, 1.15), 0.13, 0.09)
        eyes(1.68, 0.42, 1.32, 0.08)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.metaballs.remove(mb)
    if len(me.vertices) == 0:
        print('  [warn] metaball produced no mesh for', name)
    co = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    xv = np.array([v.co[:] for v in xb.verts]) if len(xb.verts) else np.zeros((0, 3))
    allc = np.vstack([co, xv]) if len(xv) else co
    mn, mx_ = allc.min(0), allc.max(0)
    ext = mx_ - mn
    s = min(PAWN_HGT / max(ext[2], 1e-6), PAWN_LEN / max(ext[0], 1e-6), PAWN_WID / max(ext[1], 1e-6))
    cxy = (mn + mx_) / 2
    base_z = PED_H - 0.0009
    M = Matrix.Translation((0, 0, base_z)) @ Matrix.Diagonal((s, s, s, 1)) @ \
        Matrix.Translation((-cxy[0], -cxy[1], -mn[2]))
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.transform(bm, matrix=M, verts=bm.verts[:])
    for f in bm.faces:
        f.smooth = True
    if len(xb.verts):
        bmesh.ops.transform(xb, matrix=M, verts=xb.verts[:])
        tmp = bpy.data.meshes.new(name + 'X')
        xb.to_mesh(tmp)
        bm.from_mesh(tmp)
        bpy.data.meshes.remove(tmp)
    xb.free()
    # turned pedestal with a bead and a cove
    r, h = PED_R, PED_H
    prof = [(r * 0.96, 0.0), (r, 0.0004), (r, h * 0.28), (r * 0.93, h * 0.36), (r * 0.90, h * 0.55),
            (r * 0.95, h * 0.68), (r * 0.97, h * 0.78), (r * 0.94, h * 0.92), (r * 0.86, h), (r * 0.5, h)]
    lathe(bm, prof, 56, 0)
    bm.to_mesh(me)
    bm.free()
    me.materials.clear()
    for m_ in (M_PAWN, M_IVORY_PLAIN, M_EYE):
        me.materials.append(m_)
    me.shade_smooth()
    po = new_obj(name, me)
    po.color = (*mat, 1.0)
    po.location = (x, y, 0)
    po.rotation_euler = (0, 0, yaw)
    print(f'  pawn {name}: {len(me.vertices)} verts, scale {s:.4f}')
    return po


PAWNS = []
for (kind, tr_, i, mat) in (('elephant', TRACK_L, 3, PAWN_MATS[2]), ('croc', TRACK_L, 6, PAWN_MATS[3]),
                            ('monkey', TRACK_R, 3, PAWN_MATS[0]), ('rhino', TRACK_R, 6, PAWN_MATS[1])):
    x, y, a = tr_[i]
    to_cam = math.atan2(-0.45 - y, 0.0 - x)
    yaw = to_cam + (0.95 if x < 0 else -0.95)
    PAWNS.append((build_pawn('Pawn_' + kind, kind, mat, x, y, yaw) if '--simonly' not in ARGV else None, x, y))

# ---------------------------------------------------------------- ivory dice (rounded, drilled pips, chips)
DIE_S = 0.016
DIE_R = 0.0021            # corner / edge rounding radius
PIP_R, PIP_D, PIP_O = 0.00148, 0.00060, 0.0042
FACE_N = {1: (0, 0, 1), 6: (0, 0, -1), 2: (1, 0, 0), 5: (-1, 0, 0), 3: (0, 1, 0), 4: (0, -1, 0)}
_o = PIP_O
PIP_LAYOUT = {1: [(0, 0)], 2: [(-_o, -_o), (_o, _o)], 3: [(-_o, -_o), (0, 0), (_o, _o)],
              4: [(-_o, -_o), (-_o, _o), (_o, -_o), (_o, _o)],
              5: [(-_o, -_o), (-_o, _o), (_o, -_o), (_o, _o), (0, 0)],
              6: [(-_o, -_o), (-_o, 0), (-_o, _o), (_o, -_o), (_o, 0), (_o, _o)]}


def build_die(name, seed):
    rng = np.random.default_rng(seed)
    h = DIE_S / 2
    N = 64
    lin = np.linspace(-h, h, N + 1)
    A, B = np.meshgrid(lin, lin)
    all_v, all_pip, all_f = [], [], []
    base = 0
    for num, nn in FACE_N.items():
        n = np.array(nn, float)
        u = np.array((1.0, 0, 0)) if abs(n[2]) > 0.5 else np.array((0, 0, 1.0))
        v = np.cross(n, u)
        P = n * h + A[..., None] * u + B[..., None] * v
        # round the cube
        q = np.clip(P, -(h - DIE_R), h - DIE_R)
        d = P - q
        L = np.linalg.norm(d, axis=-1, keepdims=True)
        P = q + d / np.maximum(L, 1e-12) * DIE_R
        # drilled spherical pips
        Rs = (PIP_R ** 2 + PIP_D ** 2) / (2 * PIP_D)
        pip = np.zeros(A.shape)
        for (pa, pb) in PIP_LAYOUT[num]:
            dd = np.hypot(A - pa, B - pb)
            inside = dd < PIP_R
            z = np.where(inside, PIP_D - (Rs - np.sqrt(np.maximum(Rs * Rs - dd * dd, 0))), 0.0)
            P = P - n * z[..., None]
            pip = np.maximum(pip, np.clip((PIP_R * 1.06 - dd) / (PIP_R * 0.18), 0, 1))
        all_v.append(P.reshape(-1, 3))
        all_pip.append(pip.ravel())
        idx = np.arange((N + 1) * (N + 1)).reshape(N + 1, N + 1) + base
        f = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
        all_f.append(f)
        base += (N + 1) * (N + 1)
    V = np.vstack(all_v)
    PIPV = np.concatenate(all_pip)
    F = np.vstack(all_f)
    bm = bmesh.new()
    lay_pip = bm.verts.layers.float.new('pip')
    lay_chip = bm.verts.layers.float.new('chip')
    bv = [bm.verts.new(tuple(p)) for p in V]
    for i, b_ in enumerate(bv):
        b_[lay_pip] = float(PIPV[i])
    for f in F:
        bm.faces.new([bv[k] for k in f])
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-7)
    # small chips: planar breaks off a few corners / edges
    for k in range(3):
        s = rng.choice([-1, 1], 3)
        m = Vector((s[0], s[1], s[2] * rng.uniform(0.0, 1.0) if k == 2 else s[2])).normalized()
        dmax = max(v.co.dot(m) for v in bm.verts)
        cut = rng.uniform(0.00045, 0.0009)
        kk = dmax - cut
        for v in bm.verts:
            dv = v.co.dot(m)
            if dv > kk:
                v.co -= m * (dv - kk) * (1.0 - 0.15 * rng.random())
                v[lay_chip] = 1.0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    o = bm_to_obj(name, bm, M_IVORY)
    o.rotation_mode = 'QUATERNION'
    return o


DICE = [build_die('DieA', 1), build_die('DieB', 2)]

# ---------------------------------------------------------------- tiny rigid-body solver for the two dice
FIELD_X = BOX_W / 2 - BAND
FIELD_Y = BOX_D / 2 - BAND


def ground_h(x, y, z):
    ax, ay = abs(x), abs(y)
    if ax < BOX_W / 2 and ay < BOX_D / 2:
        if ax < FIELD_X and ay < FIELD_Y:
            return TILE_TOP if tile_at(x, y) else 0.0
        return 0.0103 if z > 0.006 else 0.0
    return TABLE_Z


DIE_M = 1.0
DIE_I = DIE_M * DIE_S * DIE_S / 6.0
DIE_HC = DIE_S / 2 * 0.955
DIE_CORNERS = [Vector((sx * DIE_HC, sy * DIE_HC, sz * DIE_HC)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
REST_E, FRICTION = 0.68, 0.20
DICE_TIME_SCALE = 0.62


def apply_impulse(bA, rA, bB, rB, nrm, vn, e):
    invI = 1.0 / DIE_I
    rnA = rA.cross(nrm)
    k = 1 / DIE_M + invI * rnA.dot(rnA)
    if bB is not None:
        rnB = rB.cross(nrm)
        k += 1 / DIE_M + invI * rnB.dot(rnB)
    jn = -(1 + e) * vn / k
    bA['v'] += nrm * (jn / DIE_M)
    bA['w'] += rA.cross(nrm * jn) * invI
    if bB is not None:
        bB['v'] -= nrm * (jn / DIE_M)
        bB['w'] -= rB.cross(nrm * jn) * invI
    # friction
    vr = bA['v'] + bA['w'].cross(rA)
    if bB is not None:
        vr = vr - (bB['v'] + bB['w'].cross(rB))
    vt = vr - nrm * vr.dot(nrm)
    vtl = vt.length
    if vtl > 1e-7:
        tt = vt / vtl
        rtA = rA.cross(tt)
        kt = 1 / DIE_M + invI * rtA.dot(rtA)
        if bB is not None:
            rtB = rB.cross(tt)
            kt += 1 / DIE_M + invI * rtB.dot(rtB)
        jt = min(vtl / kt, FRICTION * jn)
        bA['v'] -= tt * (jt / DIE_M)
        bA['w'] -= rA.cross(tt * jt) * invI
        if bB is not None:
            bB['v'] += tt * (jt / DIE_M)
            bB['w'] += rB.cross(tt * jt) * invI
    return jn


def simulate_dice(inits, starts, f1, sub=60):
    bodies = []
    for (x0, v0, w0, q0), fs in zip(inits, starts):
        bodies.append({'x': Vector(x0), 'v': Vector(v0), 'w': Vector(w0), 'q': Quaternion(q0).normalized(),
                       'f0': fs, 'rec': {}, 'settled': None, 'bounces': 0, 'incontact': False})
    g = Vector((0, 0, -9.81))
    dt = DICE_TIME_SCALE / FPS / sub      # macro slow-motion: real physics, played at 0.62x
    invI = 1.0 / DIE_I
    touches = 0
    for f in range(min(starts), f1 + 1):
        for b_ in bodies:
            b_['rec'][f] = (b_['x'].copy(), b_['q'].copy())
        for _ in range(sub):
            act = [b_ for b_ in bodies if f >= b_['f0']]
            for b_ in act:
                b_['v'] += g * dt
                b_['R'] = b_['q'].to_matrix()
            # die - die (corners of one inside the box of the other)
            if len(act) == 2:
                for bA, bB in ((act[0], act[1]), (act[1], act[0])):
                    RBt = bB['R'].transposed()
                    for c in DIE_CORNERS:
                        rA = bA['R'] @ c
                        p = bA['x'] + rA
                        l = RBt @ (p - bB['x'])
                        hb = DIE_S / 2 * 0.97
                        if abs(l.x) < hb and abs(l.y) < hb and abs(l.z) < hb:
                            ax = max(range(3), key=lambda i: abs(l[i]))
                            nl = Vector((0, 0, 0))
                            nl[ax] = 1.0 if l[ax] > 0 else -1.0
                            nrm = bB['R'] @ nl
                            depth = hb - abs(l[ax])
                            rB = p - bB['x']
                            vr = (bA['v'] + bA['w'].cross(rA)) - (bB['v'] + bB['w'].cross(rB))
                            vn = vr.dot(nrm)
                            if vn < 0:
                                apply_impulse(bA, rA, bB, rB, nrm, vn, 0.4)
                                touches += 1
                            bA['x'] += nrm * depth * 0.25
                            bB['x'] -= nrm * depth * 0.25
            for b_ in act:
                x, R = b_['x'], b_['R']
                contact = False
                for c in DIE_CORNERS:
                    r = R @ c
                    p = x + r
                    contacts = []
                    gh = ground_h(p.x, p.y, p.z)
                    if p.z < gh:
                        contacts.append((Vector((0, 0, 1)), gh - p.z))
                    if abs(x.x) < FIELD_X + 0.003 and abs(x.y) < FIELD_Y + 0.003 and p.z < 0.03:
                        if p.x > FIELD_X:
                            contacts.append((Vector((-1, 0, 0)), p.x - FIELD_X))
                        if p.x < -FIELD_X:
                            contacts.append((Vector((1, 0, 0)), -FIELD_X - p.x))
                        if p.y < -FIELD_Y:
                            contacts.append((Vector((0, 1, 0)), -FIELD_Y - p.y))
                        if p.y > FIELD_Y:
                            contacts.append((Vector((0, -1, 0)), p.y - FIELD_Y))
                    dd = math.hypot(p.x, p.y)
                    if dd < 0.079 and p.z < 0.07:
                        contacts.append((Vector((p.x / dd, p.y / dd, 0)), 0.079 - dd))
                    if p.z < 0.034:
                        for (_, qx, qy) in PAWNS:
                            dd = math.hypot(p.x - qx, p.y - qy)
                            if 1e-6 < dd < PED_R + 0.001:
                                contacts.append((Vector(((p.x - qx) / dd, (p.y - qy) / dd, 0)), PED_R + 0.001 - dd))
                    for nrm, depth in contacts:
                        contact = True
                        vr = b_['v'] + b_['w'].cross(r)
                        vn = vr.dot(nrm)
                        if vn < 0:
                            e = REST_E if vn < -0.09 else 0.0
                            if vn < -0.25 and not b_['incontact']:
                                b_['bounces'] += 1
                            apply_impulse(b_, r, None, None, nrm, vn, e)
                        x += nrm * depth * 0.4
                b_['incontact'] = contact
                if contact:
                    b_['v'] *= (1 - 0.15 * dt)
                    b_['w'] *= (1 - 0.6 * dt)
                x += b_['v'] * dt
                w = b_['w']
                q = b_['q']
                dq = Quaternion((0.0, w.x, w.y, w.z)) @ q
                b_['q'] = Quaternion((q.w + 0.5 * dt * dq.w, q.x + 0.5 * dt * dq.x,
                                      q.y + 0.5 * dt * dq.y, q.z + 0.5 * dt * dq.z)).normalized()
        for b_ in bodies:
            if b_['settled'] is None and f > b_['f0'] + 10 and b_['v'].length < 0.012 and b_['w'].length < 0.5:
                b_['settled'] = f
    return bodies, touches


def snap_quat(q):
    """nearest orientation with a face pointing straight up, keeping yaw"""
    R = q.to_matrix()
    best = None
    for i in range(3):
        for sgn in (1, -1):
            ax = Vector(R.col[i]) * sgn
            if best is None or ax.z > best[0].z:
                best = (ax, i, sgn)
    fix = best[0].rotation_difference(Vector((0, 0, 1)))
    return (fix @ q).normalized()


def relabel(q_final, want):
    """cube symmetry Rs (body frame) so that face `want` ends on top; the motion is unchanged"""
    b_up = q_final.inverted() @ Vector((0, 0, 1))
    i = max(range(3), key=lambda k: abs(b_up[k]))
    up_ax = Vector((0, 0, 0))
    up_ax[i] = 1.0 if b_up[i] > 0 else -1.0
    nk = Vector(FACE_N[want])
    if nk.dot(up_ax) > 0.99:
        return Quaternion()
    if nk.dot(up_ax) < -0.99:
        perp = Vector((1, 0, 0)) if abs(nk.x) < 0.5 else Vector((0, 1, 0))
        return Quaternion(perp, math.pi)
    return nk.rotation_difference(up_ax)


DICE_F0, DICE_F1 = 84, 175
DICE_WANT = (5, 6)
dice_init = [
    # found with --dicesearch (trial 125): ~1.2 s on the board, 2-3 clear bounces, the dice knock together
    ((0.3000, -0.1150, 0.1812), (-0.8116, 0.0467, 0.0421), (26.32, -23.82, 3.47),
     Quaternion((0.54737, -0.72548, -0.27386, -0.31475))),
    ((0.3200, -0.1229, 0.1932), (-0.7921, -0.0006, 0.1626), (-30.34, -11.52, 14.35),
     Quaternion((-0.38997, 0.54753, -0.59015, -0.44704))),
]


def score_throw(bodies, touches):
    sc_ = 0.0
    info = []
    for b_ in bodies:
        fs = sorted(b_['rec'])
        first = next((f for f in fs if b_['rec'][f][0].z < 0.02 and f > b_['f0']), None)
        st = b_['settled']
        if st is None or first is None:
            return -1e9, 'no settle'
        x = b_['rec'][min(st + 8, fs[-1])][0]
        dur = st - first
        info.append((first, st, dur, round(x.x, 3), round(x.y, 3), b_['bounces']))
        if not (abs(x.x) < FIELD_X - 0.012 and abs(x.y) < FIELD_Y - 0.012) or math.hypot(x.x, x.y) < 0.09:
            return -1e9, 'outside'
        if min(math.hypot(x.x - qx, x.y - qy) for (_, qx, qy) in PAWNS) < PED_R + 0.016:
            return -1e9, 'on pawn'
        sc_ -= abs(dur - 28) * 1.0
        sc_ -= max(0, abs(x.x) - 0.07) * 300 + max(0, -0.085 - x.y) * 0 + max(0, x.y + 0.085) * 300
        sc_ += min(b_['bounces'], 5) * 1.5
    pa, pb = bodies[0]['rec'][max(bodies[0]['rec'])][0], bodies[1]['rec'][max(bodies[1]['rec'])][0]
    d = (pa - pb).length
    sc_ -= max(0, 0.024 - d) * 800 + max(0, d - 0.065) * 300
    sc_ += 12 if touches > 0 else 0
    return sc_, info


if '--dicesearch' in ARGV:
    rs = random.Random(99)
    best = []
    for trial in range(int(arg('--trials', 60, int))):
        ini = []
        z0 = rs.uniform(0.12, 0.22)
        vx = rs.uniform(-0.95, -0.5)
        ya = rs.uniform(-0.125, -0.100)
        for k in range(2):
            ini.append(((0.30 + 0.02 * k, ya - 0.016 * k + rs.uniform(-0.006, 0.006), z0 + 0.012 * k),
                        (vx + rs.uniform(-0.12, 0.12), rs.uniform(-0.05, 0.07), rs.uniform(-0.05, 0.25)),
                        tuple(rs.uniform(-32, 32) for _ in range(3)),
                        Euler(tuple(rs.uniform(0, 6.28) for _ in range(3))).to_quaternion()))
        bodies, touches = simulate_dice(ini, (DICE_F0, DICE_F0 + 2), DICE_F1)
        s_, info = score_throw(bodies, touches)
        best.append((s_, trial, info, touches, ini))
        print(f'  trial {trial}: score {s_:.1f} touches {touches} {info}')
    best.sort(key=lambda t: -t[0])
    for s_, trial, info, touches, ini in best[:3]:
        print('BEST', round(s_, 1), trial, info, touches)
        for (x0, v0, w0, q0) in ini:
            print('    ((%.4f, %.4f, %.4f), (%.4f, %.4f, %.4f), (%.2f, %.2f, %.2f), Quaternion((%.5f, %.5f, %.5f, %.5f))),'
                  % (*x0, *v0, *w0, q0.w, q0.x, q0.y, q0.z))
    sys.exit(0)

DICE_REST = []
DICE_TRACK = {}
t0 = time.time()
BODIES, TOUCHES = simulate_dice(dice_init, (DICE_F0, DICE_F0 + 2), DICE_F1)
for di, (die, bd) in enumerate(zip(DICE, BODIES)):
    rec, settled = bd['rec'], bd['settled']
    fs = sorted(rec)
    if settled is not None:      # freeze once it has come to rest (no slow creep)
        for f in fs:
            if f > settled + 8:
                del rec[f]
        fs = sorted(rec)
    last = fs[-1]
    xr, qr = rec[last]
    qs = snap_quat(qr)
    RS = relabel(qs, DICE_WANT[di])
    qs = (qs @ RS).normalized()
    rest_z = DIE_S / 2 + (TILE_TOP if tile_at(xr.x, xr.y) else 0.0)
    prev_q = None
    for f in range(0, F_END + 1):
        if f < fs[0]:
            x, q = rec[fs[0]]
        elif f in rec:
            x, q = rec[f]
        else:
            x, q = xr, qs
        x = x.copy()
        q = (q @ RS).normalized() if (f in rec or f < fs[0]) else q.copy()
        if settled is not None and f >= settled:
            k = smoothstep(settled, settled + 8, f)
            q = q.slerp(qs, k)
            x.z = x.z + (rest_z - x.z) * k
        if f > last:
            x = Vector((xr.x, xr.y, rest_z))
            q = qs
        if prev_q is not None and prev_q.dot(q) < 0:
            q = Quaternion((-q.w, -q.x, -q.y, -q.z))
        prev_q = q
        DICE_TRACK.setdefault(di, {})[f] = x.copy()
        if f < fs[0] - 1 or (f > last + 1 and f % 30 != 0 and f != F_END):
            continue
        die.location = x
        die.rotation_quaternion = q
        die.keyframe_insert('location', frame=f)
        die.keyframe_insert('rotation_quaternion', frame=f)
    DICE_REST.append(Vector((xr.x, xr.y, rest_z)))
    print(f'[dice] die {di}: settled frame {settled}, bounces {bd["bounces"]}, rest at ({xr.x:.3f},{xr.y:.3f}), '
          f'top face {DICE_WANT[di]}')
print(f'[dice] die-die contacts (substeps): {TOUCHES}')
print(f'[build] dice sim {time.time() - t0:.1f}s')
if '--simonly' in ARGV:
    for f in range(DICE_F0, DICE_F1, 3):
        print('   f', f, ' '.join(f'({DICE_TRACK[d][f].x:.3f},{DICE_TRACK[d][f].y:.3f},{DICE_TRACK[d][f].z:.3f})'
                                  for d in (0, 1)))
    sys.exit(0)

# ---------------------------------------------------------------- riddle text inside the dome
RIDDLE = "ROLL AGAIN\nIF YOU DARE\nTHE JUNGLE IS\nALREADY THERE"
font = None
for fp in (r'C:\Windows\Fonts\georgiab.ttf', r'C:\Windows\Fonts\timesbd.ttf',
           '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf'):
    if os.path.exists(fp):
        try:
            font = bpy.data.fonts.load(fp)
            print('[text] font', fp)
            break
        except Exception:
            pass


def make_text(name, extrude, bevel, mat, size):
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = RIDDLE
    if font:
        cu.font = font
    cu.align_x = 'CENTER'
    cu.align_y = 'CENTER'
    cu.size = size
    cu.space_line = 1.08
    cu.extrude = extrude
    cu.bevel_depth = bevel
    cu.bevel_resolution = 2
    cu.resolution_u = 6
    o = new_obj(name, cu)
    cu.materials.append(mat)
    return o


M_TEXT, EM_TEXT, _ = mat_emit('RiddleGlow', (0.30, 1.0, 0.38), 0.0)
M_HALO, EM_HALO, MX_HALO = mat_emit('RiddleHalo', (0.25, 1.0, 0.35), 3.0, blended=True, alpha=0.0)
TEXT_SIZE = 0.0102
TEXT = make_text('Riddle', 0.0007, 0.00018, M_TEXT, TEXT_SIZE)
HALO = make_text('RiddleHalo', 0.0, 0.0011, M_HALO, TEXT_SIZE)
TEXT_TILT = math.radians(64)
TEXT_Z = 0.041
for o, dy in ((TEXT, 0.0), (HALO, 0.0016)):
    o.rotation_euler = (TEXT_TILT, 0, 0)
    for f, z, s in ((0, -0.04, 0.0), (149, -0.04, 0.0), (150, -0.04, 0.85), (196, TEXT_Z, 1.0), (225, TEXT_Z, 1.0),
                    (227, TEXT_Z + 0.004, 1.06), (238, -0.012, 0.55), (260, -0.04, 0.3)):
        o.location = (0, dy, z)
        o.scale = (s, s, s)
        o.keyframe_insert('location', frame=f)
        o.keyframe_insert('scale', frame=f)
for f, v in ((0, 0.0), (152, 0.0), (175, 2.5), (200, 7.0), (224, 8.0), (227, 25.0), (236, 0.0)):
    EM_TEXT.inputs['Strength'].default_value = v
    EM_TEXT.inputs['Strength'].keyframe_insert('default_value', frame=f)
for f, v in ((0, 0.0), (152, 0.0), (172, 0.55), (195, 0.22), (215, 0.10), (227, 0.5), (236, 0.0)):
    MX_HALO.inputs[0].default_value = v
    MX_HALO.inputs[0].keyframe_insert('default_value', frame=f)
# well glow
for f, v in ((0, 0.0), (150, 0.0), (200, 0.9), (225, 1.2), (228, 5.0), (250, 0.6), (F_END, 0.4)):
    EM_WELL.inputs['Strength'].default_value = v
    EM_WELL.inputs['Strength'].keyframe_insert('default_value', frame=f)

# dome pops off on the first burst
DOME.rotation_mode = 'XYZ'
for f, loc, rot, s in ((0, (0, 0, DOME_Z0), (0, 0, 0), 1), (225, (0, 0, DOME_Z0), (0, 0, 0), 1),
                       (227, (0, 0.002, 0.016), (0.05, 0.02, 0), 1),
                       (234, (0.06, 0.24, 0.30), (1.1, 0.5, 0.3), 1),
                       (241, (0.11, 0.48, 0.60), (2.2, 1.0, 0.6), 1),
                       (242, (0.11, 0.48, 0.60), (2.2, 1.0, 0.6), 0)):
    DOME.location = loc
    DOME.rotation_euler = rot
    DOME.scale = (s, s, s)
    for p in ('location', 'rotation_euler', 'scale'):
        DOME.keyframe_insert(p, frame=f)

# ---------------------------------------------------------------- candle
CANDLE_XY = (-0.150, 0.700)
CH = 0.105
bm = bmesh.new()
r = bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=0.046, radius2=0.042, depth=0.006)
bmesh.ops.translate(bm, verts=r['verts'], vec=(CANDLE_XY[0], CANDLE_XY[1], TABLE_Z + 0.003))
o = bm_to_obj('CandleDish', bm, M_BRASS)
add_bevel(o, 0.0015, 2)
bm = bmesh.new()
r = bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=0.021, radius2=0.0205, depth=CH)
top = [f for f in bm.faces if f.normal.z > 0.9][0]
ins = bmesh.ops.inset_region(bm, faces=[top], thickness=0.004)
bmesh.ops.translate(bm, verts=top.verts[:], vec=(0, 0, -0.005))
# wax drips
for i in range(7):
    a = i * 0.9 + 0.3
    L = 0.012 + (i % 3) * 0.01
    rr = bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=8, radius=0.0035)
    bmesh.ops.transform(bm, verts=rr['verts'], matrix=Matrix.Translation(
        (0.0205 * math.cos(a), 0.0205 * math.sin(a), CH / 2 - L / 2 - 0.002)) @
        Matrix.Rotation(a, 4, 'Z') @ Matrix.Diagonal((0.5, 0.8, L / 0.007, 1)))
bmesh.ops.translate(bm, verts=bm.verts[:], vec=(CANDLE_XY[0], CANDLE_XY[1], TABLE_Z + 0.006 + CH / 2))
CANDLE = bm_to_obj('CandleWax', bm, M_WAX)
add_bevel(CANDLE, 0.0012, 2)
WICK_BASE = Vector((CANDLE_XY[0], CANDLE_XY[1], TABLE_Z + 0.006 + CH - 0.005))
bm = bmesh.new()
r = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.0008, radius2=0.0006, depth=0.010)
bmesh.ops.translate(bm, verts=r['verts'], vec=(0, 0, 0.005))
bmesh.ops.translate(bm, verts=bm.verts[:], vec=WICK_BASE)
bm_to_obj('Wick', bm, M_WICK)
# flame: teardrop, origin at its base
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0)
for v in bm.verts:
    z = (v.co.z + 1) / 2
    w_ = math.sin(math.pi * min(1.0, z * 1.15)) ** 0.8 if z < 0.87 else 0.0
    w_ = max(w_, 0.0) * (1.0 - 0.55 * z)
    rxy = math.hypot(v.co.x, v.co.y)
    sc_ = (w_ / rxy) if rxy > 1e-6 else 0.0
    v.co.x *= sc_ * 0.0052
    v.co.y *= sc_ * 0.0052
    v.co.z = z * 0.024
FLAME = bm_to_obj('Flame', bm, M_FLAME)
FLAME.location = WICK_BASE + Vector((0, 0, 0.0075))
CANDLE_LIGHT = bpy.data.lights.new('CandleLight', 'POINT')
CANDLE_LIGHT.color = (1.0, 0.56, 0.24)
CANDLE_LIGHT.shadow_soft_size = 0.006
CL = new_obj('CandleLight', CANDLE_LIGHT)
CL.location = WICK_BASE + Vector((0, 0, 0.018))

# ---------------------------------------------------------------- table, attic wall, window, sky
box_obj('Table', (1.9, 1.75, 0.045), (0.0, 0.10, TABLE_Z - 0.0225), M_TABLE, bevel=0.004)
WALL_Y = 0.98
WX0, WX1, WZ0, WZ1 = -0.08, 0.66, 0.04, 0.86
th = 0.07
box_obj('WallL', (WX0 + 2.0, th, 3.0), ((WX0 - 2.0) / 2, WALL_Y, 1.0), M_WALL)
box_obj('WallR', (2.0 - WX1, th, 3.0), ((WX1 + 2.0) / 2, WALL_Y, 1.0), M_WALL)
box_obj('WallB', (WX1 - WX0, th, WZ0 + 0.5), ((WX0 + WX1) / 2, WALL_Y, (WZ0 - 0.5) / 2), M_WALL)
box_obj('WallT', (WX1 - WX0, th, 2.5 - WZ1), ((WX0 + WX1) / 2, WALL_Y, (WZ1 + 2.5) / 2), M_WALL)
fw = 0.03
for nm, size, loc in (('FrameL', (fw, th + 0.02, WZ1 - WZ0), (WX0 + fw / 2, WALL_Y, (WZ0 + WZ1) / 2)),
                      ('FrameR', (fw, th + 0.02, WZ1 - WZ0), (WX1 - fw / 2, WALL_Y, (WZ0 + WZ1) / 2)),
                      ('FrameB', (WX1 - WX0, th + 0.03, fw), ((WX0 + WX1) / 2, WALL_Y - 0.005, WZ0 + fw / 2)),
                      ('FrameT', (WX1 - WX0, th + 0.02, fw), ((WX0 + WX1) / 2, WALL_Y, WZ1 - fw / 2)),
                      ('MullV', (0.018, 0.03, WZ1 - WZ0), ((WX0 + WX1) / 2, WALL_Y, (WZ0 + WZ1) / 2)),
                      ('MullH', (WX1 - WX0, 0.03, 0.018), ((WX0 + WX1) / 2, WALL_Y, (WZ0 + WZ1) / 2))):
    box_obj(nm, size, loc, M_FRAME, bevel=0.003)
box_obj('Sky', (6.0, 0.01, 4.0), (0.3, 3.2, 1.0), M_SKY)
bm = bmesh.new()
bmesh.ops.create_circle(bm, cap_ends=True, segments=40, radius=0.12)
o = bm_to_obj('Moon', bm, M_MOON)
o.location = (0.95, 3.15, 1.75)
o.rotation_euler = (math.pi / 2, 0, 0)

# ---------------------------------------------------------------- lights
MOON = bpy.data.lights.new('Moonlight', 'SPOT')
MOON.color = (0.25, 0.45, 1.0)
MOON.energy = 2600.0
sa(MOON, 'specular_factor', 0.15)   # keeps brass caps from blowing out white
MOON.spot_size = math.radians(19)      # a tighter beam reads as a shaft instead of room-filling haze
MOON.spot_blend = 0.3
MOON.shadow_soft_size = 0.02
sa(MOON, 'volume_factor', 4.0)      # light shafts through the window mullions
mo = new_obj('Moonlight', MOON)
mo.location = (0.62, 2.55, 1.62)
mo.rotation_euler = (Vector((0.0, 0.05, 0.0)) - mo.location).to_track_quat('-Z', 'Y').to_euler()

KEY = bpy.data.lights.new('CandleFill', 'AREA')
KEY.shape = 'DISK'
KEY.size = 0.35
KEY.color = (1.0, 0.66, 0.38)
KEY.energy = 17.0
sa(KEY, 'volume_factor', 0.0)
sa(KEY, 'specular_factor', 0.2)
ko = new_obj('CandleFill', KEY)
ko.location = (-0.42, -0.12, 0.42)
ko.rotation_euler = (Vector((0.0, -0.03, 0.0)) - ko.location).to_track_quat('-Z', 'Y').to_euler()

FRONT = bpy.data.lights.new('SoftFront', 'AREA')
FRONT.shape = 'RECTANGLE'
FRONT.size = 0.6
FRONT.size_y = 0.3
FRONT.color = (1.0, 0.80, 0.62)
FRONT.energy = 4.5
sa(FRONT, 'volume_factor', 0.0)
sa(FRONT, 'specular_factor', 0.0)
fo = new_obj('SoftFront', FRONT)
fo.location = (0.25, -0.75, 0.55)
fo.rotation_euler = (Vector((0.0, 0.0, 0.0)) - fo.location).to_track_quat('-Z', 'Y').to_euler()

GREEN = bpy.data.lights.new('DomeGlow', 'POINT')
GREEN.color = (0.30, 1.0, 0.40)
GREEN.shadow_soft_size = 0.02
go = new_obj('DomeGlow', GREEN)
go.location = (0, -0.02, 0.055)
for f, v in ((0, 0.0), (152, 0.0), (200, 1.0), (224, 1.3), (228, 5.0), (245, 0.6), (290, 0.25), (F_END, 0.2)):
    GREEN.energy = v
    GREEN.keyframe_insert('energy', frame=f)

# ---------------------------------------------------------------- world + volumetric attic air
world = bpy.data.worlds.new('AtticNight')
SC.world = world
try:
    world.use_nodes = True
except Exception:
    pass
wn = world.node_tree
wn.nodes.clear()
bg = wn.nodes.new('ShaderNodeBackground')
bg.inputs['Color'].default_value = (0.010, 0.012, 0.020, 1)
bg.inputs['Strength'].default_value = 1.0
wo = wn.nodes.new('ShaderNodeOutputWorld')
wn.links.new(bg.outputs[0], wo.inputs['Surface'])

vb = NB('AtticAir')
tc = vb.n('ShaderNodeTexCoord')
nz = vb.n('ShaderNodeTexNoise', ins={'Vector': tc.outputs['Object'], 'Scale': 2.5, 'Detail': 2.0})
nz2 = vb.n('ShaderNodeTexNoise', ins={'Vector': tc.outputs['Object'], 'Scale': 9.0, 'Detail': 3.0})
_vx, _vy, _vz = vb.xyz(tc.outputs['Object'])
near_fade = vb.mr(_vy, 0.0, 0.80, 0.03, 1.0)       # thin air near the lens, dusty toward the window
dens = vb.math('MULTIPLY', vb.math('ADD', vb.math('MULTIPLY', nz.outputs['Fac'], nz2.outputs['Fac']), 0.10), 0.050)
dens = vb.math('MULTIPLY', vb.math('MULTIPLY', dens, near_fade), arg('--volmul', 3.0, float))
pv = vb.n('ShaderNodeVolumePrincipled', ins={'Density': dens, 'Anisotropy': 0.62,
                                            'Color': (0.92, 0.92, 0.95)})
vb.l(pv.outputs[0], vb.out.inputs['Volume'])
vol = box_obj('AtticAir', (2.6, 1.95, 1.6), (0.0, 0.0, 0.73), vb.mat)
vol.display_type = 'BOUNDS'
if '--novol' in ARGV:
    vol.hide_render = True

# ---------------------------------------------------------------- dust motes


def mote_cloud(name, n, bounds, rmin, rmax, mat, seed, center_bias=None):
    rnd = np.random.default_rng(seed)
    bm = bmesh.new()
    for i in range(n):
        if center_bias is None:
            p = [rnd.uniform(*bounds[k]) for k in range(3)]
        else:
            d = rnd.normal(size=3)
            d /= np.linalg.norm(d)
            rr = center_bias * rnd.uniform(0.15, 1.0) ** 0.6
            p = [d[0] * rr, d[1] * rr, abs(d[2]) * rr * 0.8]
        rad = rnd.uniform(rmin, rmax)
        r = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rad)
        bmesh.ops.translate(bm, verts=r['verts'], vec=p)
    return bm_to_obj(name, bm, mat, smooth=True)


M_MOTE, _ = mat_dust('Motes', 1.0, 0.6)
MOTES = mote_cloud('DustMotes', 900, [(-0.35, 0.45), (-0.08, 0.95), (0.0, 0.65)], 0.00035, 0.0009, M_MOTE, 1)
for f in (0, F_END):
    MOTES.location = (0.0 if f == 0 else -0.025, 0.0, 0.0 if f == 0 else 0.03)
    MOTES.rotation_euler = (0, 0, 0 if f == 0 else 0.03)
    MOTES.keyframe_insert('location', frame=f)
    MOTES.keyframe_insert('rotation_euler', frame=f)

M_PUFF, P_PUFF = mat_dust('PuffDust', 1.0, 0.08)
PUFF = mote_cloud('BurstDust', 500, None, 0.0002, 0.0007, M_PUFF, 2, center_bias=0.12)
for f, s, z, a in ((0, 0.01, 0.0, 0.0), (225, 0.01, 0.0, 0.0), (227, 0.3, 0.01, 0.8),
                   (240, 1.1, 0.05, 0.45), (262, 1.5, 0.08, 0.2), (300, 2.0, 0.10, 0.0)):
    PUFF.scale = (s, s, s)
    PUFF.location = (0, 0, z)
    PUFF.keyframe_insert('scale', frame=f)
    PUFF.keyframe_insert('location', frame=f)
    P_PUFF.inputs['Alpha'].default_value = a
    P_PUFF.inputs['Alpha'].keyframe_insert('default_value', frame=f)

# ---------------------------------------------------------------- vines (geometry-nodes tubes: bark, nodes, twist)
BURSTS = [226, 244, 262]


def leaf_mesh(kind, seed):
    """leaf in local units: x 0..1 along blade, y across, z up. kinds: ovate, heart, lance, torn, split"""
    rnd = random.Random(seed)
    nu, nv = 20, 11
    verts, faces = [], []
    notch = [(rnd.uniform(0.3, 0.5), rnd.uniform(0.05, 0.10), rnd.uniform(0.35, 0.7)),
             (rnd.uniform(0.6, 0.8), rnd.uniform(0.04, 0.08), rnd.uniform(0.3, 0.6))]
    for i in range(nu):
        u = i / (nu - 1)
        if kind == 'lance':
            w = 0.13 * math.sin(math.pi * min(u * 1.02, 1.0)) ** 0.8 * (1 - 0.3 * u)
        elif kind == 'heart':
            w = 0.36 * math.sin(math.pi * min(u, 1.0)) ** 0.65 * (1 - 0.55 * u) + 0.06 * (1 - u) ** 6
        else:
            w = 0.27 * math.sin(math.pi * min(u * 1.03, 1.0)) ** 0.85 * (1 - 0.35 * u)
        w += 0.012 * (1 - u)
        for j in range(nv):
            v = (j / (nv - 1)) * 2 - 1
            ww = w
            if kind == 'torn' and v > 0:
                for (c, wd, dep) in notch:
                    ww *= 1 - dep * max(0.0, 1 - abs(u - c) / wd)
            if kind == 'split' and abs(v) > 0.25:
                ww *= 1 - 0.18 * (math.sin(u * 30) > 0.85)
            y = v * ww
            z = 0.14 * abs(v) * ww + 0.10 * u * u - 0.03 * math.sin(u * math.pi) + 0.012 * math.sin(u * 23 + v * 3) * abs(v)
            verts.append((u, y, z))
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j
            if kind == 'split' and j in (2, 7) and 4 < i < nu - 3 and i % 4 == 1:
                continue      # monstera-like slits
            faces.append((a, a + nv, a + nv + 1, a + 1))
    # petiole
    me = bpy.data.meshes.new(f'Leaf_{kind}')
    me.from_pydata(verts, [], faces)
    me.update()
    me.shade_smooth()
    me.materials.append(M_LEAF)
    return me


LEAF_KINDS = ['ovate', 'heart', 'lance', 'torn', 'split', 'ovate', 'torn', 'heart']
LEAF_MES = [leaf_mesh(k, 300 + i) for i, k in enumerate(LEAF_KINDS)]
LEAF_ME = LEAF_MES[0]


def surf_h(x, y):
    for cy in (0.0, LID_CY):
        lx, ly = x, y - cy
        if abs(lx) <= BOX_W / 2 + 0.002 and abs(ly) <= BOX_D / 2 + 0.002:
            dout = min(BOX_W / 2 - abs(lx), BOX_D / 2 - abs(ly))
            if cy == 0.0:
                rr = math.hypot(lx, ly)
                if rr < 0.0795:
                    return 0.0094 if rr > 0.0655 else -0.035
            if BOX_W / 2 - abs(lx) < 0.056 and BOX_D / 2 - abs(ly) < 0.056:
                return 0.0128
            if dout < BAND + 0.0015:
                return 0.0104
            return 0.0018 if cy == 0.0 else 0.0048
    if abs(x) <= BOX_W / 2 + 0.004 and -BOX_D / 2 - 0.004 <= y <= LID_CY + BOX_D / 2 + 0.004:
        return 0.0136  # hinge / cap flange region
    d = math.hypot(x - CANDLE_XY[0], y - CANDLE_XY[1])
    if d < 0.048:
        return TABLE_Z + 0.007
    return TABLE_Z


# raster of vine tops so later vines climb over earlier ones
VR_X0, VR_Y0, VR_RES = -0.70, -0.60, 0.002
VR = np.full((800, 700), -1.0)


def vr_get(x, y):
    i = int((y - VR_Y0) / VR_RES)
    j = int((x - VR_X0) / VR_RES)
    if 0 <= i < VR.shape[0] and 0 <= j < VR.shape[1]:
        return VR[i, j]
    return -1.0


def vr_stamp(P, rads):
    for (x, y, z), r in zip(P, rads):
        if z < -0.02:
            continue
        i0 = int((y - r - VR_Y0) / VR_RES)
        i1 = int((y + r - VR_Y0) / VR_RES) + 1
        j0 = int((x - r - VR_X0) / VR_RES)
        j1 = int((x + r - VR_X0) / VR_RES) + 1
        if i0 < 0 or j0 < 0 or i1 >= VR.shape[0] or j1 >= VR.shape[1]:
            continue
        ys = VR_Y0 + (np.arange(i0, i1) + 0.5) * VR_RES
        xs = VR_X0 + (np.arange(j0, j1) + 0.5) * VR_RES
        d2 = (ys[:, None] - y) ** 2 + (xs[None, :] - x) ** 2
        top = z + np.sqrt(np.clip(r * r - d2, 0, None)) * 0.9
        top[d2 > r * r] = -1
        VR[i0:i1, j0:j1] = np.maximum(VR[i0:i1, j0:j1], top)


def surf_all(x, y):
    return max(surf_h(x, y), vr_get(x, y))


def surf_dil(x, y, rad):
    h = surf_all(x, y)
    for k in range(8):
        a = k * math.pi / 4
        h = max(h, surf_all(x + math.cos(a) * rad, y + math.sin(a) * rad))
    return h


OBST = [(p.x, p.y, 0.016) for p in DICE_REST] + [(x, y, PED_R + 0.012) for (_, x, y) in PAWNS] + \
       [(CANDLE_XY[0], CANDLE_XY[1], 0.055)]
STEP = 0.003


def vine_xy(x, y, heading, L, rnd, wig=0.6, from_well=True):
    base = heading
    pts = [(x, y)]
    s = 0.0
    ph = rnd.uniform(0, 6.28)
    fr = rnd.uniform(6, 11)
    amp = rnd.uniform(0.35, 0.65) * wig
    while s < L:
        base += rnd.gauss(0, 0.03)
        for (ox, oy, orad) in OBST:
            d = math.hypot(x - ox, y - oy)
            if d < orad + 0.03:
                away = math.atan2(y - oy, x - ox)
                diff = (away - base + math.pi) % (2 * math.pi) - math.pi
                base += diff * 0.16 * (1 - max(d - orad, 0) / 0.03)
        rad = math.hypot(x, y)
        if from_well and rad < 0.13:
            out = math.atan2(y, x)
            diff = (out - base + math.pi) % (2 * math.pi) - math.pi
            base += diff * 0.10
        a = base + amp * math.sin(fr * s + ph) * min(1.0, s / 0.06)
        x += STEP * math.cos(a)
        y += STEP * math.sin(a)
        s += STEP
        pts.append((x, y))
    return pts


def vine_group():
    ng = bpy.data.node_groups.new('VineGrow', 'GeometryNodeTree')
    itf = ng.interface
    itf.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    itf.new_socket(name='Grow', in_out='INPUT', socket_type='NodeSocketFloat')
    itf.new_socket(name='Tip', in_out='INPUT', socket_type='NodeSocketFloat')
    itf.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N, Ln = ng.nodes, ng.links
    gi = N.new('NodeGroupInput')
    go = N.new('NodeGroupOutput')

    def mth(op, a, b=None, clamp=False):
        m = N.new('ShaderNodeMath')
        m.operation = op
        m.use_clamp = clamp
        for k, v in ((0, a), (1, b)):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                Ln.new(v, m.inputs[k])
            else:
                m.inputs[k].default_value = v
        return m.outputs[0]

    sp0 = N.new('GeometryNodeSplineParameter')
    st = N.new('GeometryNodeStoreNamedAttribute')
    st.data_type = 'FLOAT'
    st.domain = 'POINT'
    st.inputs['Name'].default_value = 'vlen'
    Ln.new(gi.outputs[0], st.inputs['Geometry'])
    Ln.new(sp0.outputs['Length'], st.inputs['Value'])
    tr = N.new('GeometryNodeTrimCurve')
    tr.mode = 'FACTOR'
    Ln.new(st.outputs[0], tr.inputs['Curve'])
    tr.inputs[2].default_value = 0.0
    Ln.new(gi.outputs[1], tr.inputs[3])
    sp1 = N.new('GeometryNodeSplineParameter')
    sl = N.new('GeometryNodeSplineLength')
    rem = mth('SUBTRACT', sl.outputs['Length'], sp1.outputs['Length'])
    tap = mth('DIVIDE', rem, gi.outputs[2])
    tap = mth('MINIMUM', tap, 1.0)
    tap = mth('POWER', mth('MAXIMUM', tap, 0.0), 0.65)
    tap = mth('MAXIMUM', tap, 0.06)
    rad = N.new('GeometryNodeInputRadius')
    scr = N.new('GeometryNodeSetCurveRadius')
    Ln.new(tr.outputs[0], scr.inputs['Curve'])
    rad_tap = mth('MULTIPLY', rad.outputs[0], tap)
    Ln.new(rad_tap, scr.inputs['Radius'])
    circ = N.new('GeometryNodeCurvePrimitiveCircle')
    sa(circ, 'mode', 'RADIUS')
    circ.inputs['Resolution'].default_value = 16
    circ.inputs['Radius'].default_value = 1.0
    idx = N.new('GeometryNodeInputIndex')
    ridge = mth('MULTIPLY', mth('SINE', mth('MULTIPLY', idx.outputs[0], 2 * math.pi * 5 / 16)), 0.09)
    pos = N.new('GeometryNodeInputPosition')
    vs = N.new('ShaderNodeVectorMath')
    vs.operation = 'SCALE'
    Ln.new(pos.outputs[0], vs.inputs[0])
    Ln.new(ridge, sock(vs.inputs, 'Scale'))
    setp = N.new('GeometryNodeSetPosition')
    Ln.new(circ.outputs['Curve'], setp.inputs['Geometry'])
    Ln.new(vs.outputs[0], setp.inputs['Offset'])
    sp2 = N.new('GeometryNodeSplineParameter')
    stp = N.new('GeometryNodeStoreNamedAttribute')
    stp.data_type = 'FLOAT'
    stp.domain = 'POINT'
    stp.inputs['Name'].default_value = 'vang'
    Ln.new(setp.outputs[0], stp.inputs['Geometry'])
    Ln.new(sp2.outputs['Factor'], stp.inputs['Value'])
    c2m = N.new('GeometryNodeCurveToMesh')
    Ln.new(scr.outputs[0], c2m.inputs['Curve'])
    Ln.new(stp.outputs[0], c2m.inputs['Profile Curve'])
    c2m.inputs['Fill Caps'].default_value = True
    if 'Scale' in c2m.inputs:      # Blender 5.x: profile scale is an explicit field, radius is not implicit
        rad2 = N.new('GeometryNodeInputRadius')
        Ln.new(rad2.outputs[0], c2m.inputs['Scale'])
    sm = N.new('GeometryNodeSetShadeSmooth')
    Ln.new(c2m.outputs[0], sm.inputs[0])
    smat = N.new('GeometryNodeSetMaterial')
    Ln.new(sm.outputs[0], smat.inputs['Geometry'])
    smat.inputs['Material'].default_value = M_VINE
    Ln.new(smat.outputs[0], go.inputs[0])
    ids = {it.name: it.identifier for it in itf.items_tree if getattr(it, 'in_out', '') == 'INPUT'}
    return ng, ids['Grow'], ids['Tip']


VINE_NG, GROW_ID, TIP_ID = vine_group()
PREFS_EDIT = bpy.context.preferences.edit


def grow_keys(f_start, dur):
    return [(0, 0.0), (f_start, 0.0), (f_start + dur * 0.14, 0.34), (f_start + dur * 0.45, 0.74),
            (f_start + dur, 1.0)]


def frame_for(gk, frac):
    for (fa, va), (fb, vb_) in zip(gk[1:-1], gk[2:]):
        if va <= frac <= vb_:
            return fa + (fb - fa) * (frac - va) / max(vb_ - va, 1e-6)
    return gk[-1][0]


VINE_INFO = []
N_LEAVES = 0


def make_vine(name, xy, z, rads, tilt, gk, tip):
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = 0.0
    sp = cu.splines.new('POLY')
    n = len(xy)
    sp.points.add(n - 1)
    for i in range(n):
        sp.points[i].co = (xy[i][0], xy[i][1], float(z[i]), 1.0)
        sp.points[i].radius = float(rads[i])
        sp.points[i].tilt = float(tilt[i])
    o = new_obj(name, cu)
    md = o.modifiers.new('Grow', 'NODES')
    md.node_group = VINE_NG
    # Blender 5.x: modifier inputs live in md.properties.inputs.<identifier>.value
    getattr(md.properties.inputs, TIP_ID).value = tip
    g_in = getattr(md.properties.inputs, GROW_ID)
    g_path = g_in.path_from_id('value')
    PREFS_EDIT.keyframe_new_interpolation_type = 'LINEAR'
    for f, v in gk:
        g_in.value = v
        o.keyframe_insert(g_path, frame=f)
    PREFS_EDIT.keyframe_new_interpolation_type = 'BEZIER'
    return o


def add_leaves(idx, P, rads, cum, gk, rnd, spacing, size_rng, s0=0.05):
    global N_LEAVES
    tot = cum[-1]
    n = len(P)
    s = s0 + rnd.uniform(0, spacing * 0.5)
    sgn = rnd.choice((-1, 1))
    k = 0
    while s < tot - 0.015:
        i = int(np.searchsorted(cum, s))
        i = min(max(i, 1), n - 2)
        p = Vector(P[i])
        tng = Vector(P[i + 1] - P[i - 1]).normalized()
        up = Vector((0, 0, 1))
        side = tng.cross(up)
        if side.length < 0.2:
            side = Vector((1, 0, 0))
        side.normalize()
        for rep in range(2 if rnd.random() < 0.3 else 1):
            sg = sgn if rep == 0 else -sgn
            elev = rnd.uniform(0.05, 0.75) if p.z < 0.03 else rnd.uniform(-0.3, 0.9)
            d = (side * sg * 0.85 + tng * rnd.uniform(0.25, 0.7) + up * elev).normalized()
            nrm = (up - d * up.dot(d)).normalized()
            roll = rnd.uniform(-0.6, 0.6)
            nrm = (Quaternion(d, roll) @ nrm).normalized()
            yv = nrm.cross(d)
            R = Matrix((d, yv, nrm)).transposed()
            lo = new_obj(f'Leaf{idx}_{k}', LEAF_MES[rnd.randrange(len(LEAF_MES))])
            lo.location = p + side * sg * rads[i] * 0.75
            frac = s / tot
            L_leaf = rnd.uniform(*size_rng) * (1.0 - 0.45 * frac)
            fa = frame_for(gk, frac) + 1
            e_fin = R.to_euler()
            e_rol = (R @ Matrix.Rotation(1.3 * sg, 3, 'X') @ Matrix.Rotation(-0.6, 3, 'Y')).to_euler('XYZ', e_fin)
            for f, kk, e in ((0, 0.0, e_rol), (fa, 0.0, e_rol), (fa + 4, 0.8, e_rol), (fa + 8, 1.12, e_fin),
                             (fa + 12, 1.0, e_fin)):
                lo.scale = (L_leaf * kk,) * 3
                lo.rotation_euler = e
                lo.keyframe_insert('scale', frame=f)
                lo.keyframe_insert('rotation_euler', frame=f)
            k += 1
            N_LEAVES += 1
        sgn = -sgn
        s += spacing * rnd.uniform(0.75, 1.25)


def build_vine(idx, sx, sy, sz, heading, L, r0, f_start, dur, seed, arc=True, wig=1.0, leaves=True):
    rnd = random.Random(seed)
    xy = vine_xy(sx, sy, heading, L, rnd, wig, from_well=arc)
    n = len(xy)
    s_arr = np.arange(n) * STEP
    period = rnd.uniform(0.034, 0.05)
    node = 1 + 0.30 * np.exp(-((s_arr % period) - period / 2) ** 2 / (2 * 0.0032 ** 2))
    rads = r0 * (1 - 0.62 * s_arr / L) * node
    rads = rads * (1 + 0.25 * np.exp(-s_arr / 0.02)) if arc else rads
    floor = np.array([surf_dil(x, y, rads[i] * 1.2) + rads[i] * 0.92 for i, (x, y) in enumerate(xy)])
    if arc:
        arc_len = rnd.uniform(0.09, 0.15)
        arc_h = rnd.uniform(0.035, 0.10)
        prof = np.where(s_arr < arc_len, sz + (arc_h - sz) * np.sin(np.pi * np.minimum(s_arr / arc_len, 1.0)) ** 0.8, -1)
        prof = np.where((s_arr < arc_len) & (s_arr > arc_len * 0.5),
                        np.maximum(prof, sz + (arc_h - sz) * np.sin(np.pi * s_arr / arc_len)), prof)
        z = np.maximum(floor, prof)
        z[0] = sz
    else:
        z = floor.copy()
        z[0] = sz
    for _ in range(12):
        zs = z.copy()
        zs[1:-1] = 0.25 * z[:-2] + 0.5 * z[1:-1] + 0.25 * z[2:]
        z = np.maximum(zs, floor)
        z[0] = sz
    tilt = s_arr * rnd.uniform(30, 55) * rnd.choice((-1, 1))
    gk = grow_keys(f_start, dur)
    o = make_vine(f'Vine{idx}', xy, z, rads, tilt, gk, tip=min(0.05, L * 0.25))
    P = np.column_stack([np.array(xy), z])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    vr_stamp(P, rads)
    if leaves:
        add_leaves(idx, P, rads, cum, gk, rnd, spacing=period * rnd.uniform(0.9, 1.3),
                   size_rng=(0.05, 0.085) if r0 > 0.007 else (0.035, 0.06))
    VINE_INFO.append({'P': P, 'rads': rads, 'cum': cum, 'gk': gk, 'L': L, 'r0': r0})
    return o


t0 = time.time()
rv = random.Random(2024)
MAIN = []
n_main = 26
for k in range(n_main):
    burst = 0 if k < 10 else (1 if k < 18 else 2)
    th = (k * 137.508 + rv.uniform(-12, 12)) % 360          # golden-angle spread
    if 20 < th < 160 and rv.random() < 0.35:
        th = 360 - th                                       # bias toward the camera side
    th = math.radians(th)
    r0 = (rv.uniform(0.0095, 0.0135), rv.uniform(0.0075, 0.010), rv.uniform(0.006, 0.0085))[burst]
    L = rv.uniform(0.40, 0.78) if burst < 2 else rv.uniform(0.30, 0.55)
    fs = BURSTS[burst] + rv.randint(0, 3)
    dur = rv.uniform(26, 40)
    sr = rv.uniform(0.008, 0.04)
    MAIN.append((th, L, r0, fs, dur, sr))
MAIN.sort(key=lambda m: m[3])
for i, (th, L, r0, fs, dur, sr) in enumerate(MAIN):
    sx, sy = sr * math.cos(th + 1.3), sr * math.sin(th + 1.3)
    build_vine(i, sx, sy, -0.03, th, L, r0, fs, dur, 40 + i)
# branches from the main stems
nb = 0
for i, vi in enumerate(list(VINE_INFO)):
    for b_ in range(rv.choice((1, 2, 2))):
        sb = rv.uniform(0.25, 0.65) * vi['cum'][-1]
        j = int(np.searchsorted(vi['cum'], sb))
        j = min(max(j, 1), len(vi['P']) - 2)
        p = vi['P'][j]
        if p[2] > 0.05:
            continue
        tng = vi['P'][j + 1] - vi['P'][j - 1]
        hd = math.atan2(tng[1], tng[0]) + rv.choice((-1, 1)) * rv.uniform(0.7, 1.3)
        fb = frame_for(vi['gk'], sb / vi['cum'][-1])
        r_b = max(0.0028, vi['rads'][j] * rv.uniform(0.40, 0.55))
        build_vine(100 + nb, p[0], p[1], p[2], hd, rv.uniform(0.10, 0.26), r_b, fb, rv.uniform(16, 26),
                   900 + nb, arc=False, wig=1.4)
        nb += 1
print(f'[build] vines: {n_main} main + {nb} branches, {N_LEAVES} leaves, {time.time() - t0:.1f}s')

# ---------------------------------------------------------------- leaf spray, splinters, drifting leaves
rnd = random.Random(11)
SPL_ME = None


def splinter_mesh():
    bm = bmesh.new()
    r = bmesh.ops.create_cube(bm, size=1.0)
    for v in r['verts']:
        v.co.x *= 1.0
        v.co.y *= 0.14
        v.co.z *= 0.10
        if v.co.x > 0:
            v.co.y *= 0.35
            v.co.z *= 0.5
    me = bpy.data.meshes.new('Splinter')
    bm.to_mesh(me)
    bm.free()
    me.materials.append(M_SPLINTER)
    return me


SPL_ME = splinter_mesh()


def ballistic(name, me, p0, v0, f0, f1, size, spin, drag=3.5, g=4.0, flutter=0.0, rest_dz=0.0015):
    lo = new_obj(name, me)
    lo.scale = (0, 0, 0)
    lo.keyframe_insert('scale', frame=0)
    lo.keyframe_insert('scale', frame=f0 - 1)
    lo.scale = size if isinstance(size, tuple) else (size,) * 3
    lo.keyframe_insert('scale', frame=f0)
    p = Vector(p0)
    v = Vector(v0)
    rot = Vector((rnd.uniform(0, 6), rnd.uniform(0, 6), rnd.uniform(0, 6)))
    landed = False
    dt = 1 / FPS
    for f in range(f0, f1 + 1):
        if not landed:
            for _ in range(4):
                v += Vector((0, 0, -g)) * (dt / 4)
                v -= v * drag * (dt / 4)
                if flutter:
                    v.x += math.sin(f * 0.25 + p0[1] * 50) * flutter * dt / 4
                p += v * (dt / 4)
            gh = surf_all(p.x, p.y) + rest_dz
            if p.z <= gh and v.z < 0:
                p.z = gh
                landed = True
                rot = Vector((rnd.uniform(-0.15, 0.15), rnd.uniform(-0.15, 0.15), rot.z))
            else:
                rot += Vector(spin) * dt
        lo.location = p
        lo.rotation_euler = rot
        lo.keyframe_insert('location', frame=f)
        lo.keyframe_insert('rotation_euler', frame=f)
        if landed:
            break
    return lo


for bi, bf in enumerate(BURSTS):
    for k in range((34, 20, 20)[bi]):
        a = rnd.uniform(0, 2 * math.pi)
        sp = rnd.uniform(0.35, 1.3)
        ballistic(f'Spray{bi}_{k}', LEAF_MES[rnd.randrange(len(LEAF_MES))],
                  (0.03 * math.cos(a), 0.03 * math.sin(a), 0.02),
                  (sp * math.cos(a), sp * math.sin(a), rnd.uniform(1.0, 2.3)), bf + rnd.randint(0, 4),
                  F_END, rnd.uniform(0.022, 0.045), (rnd.uniform(-9, 9), rnd.uniform(-9, 9), rnd.uniform(-6, 6)))
    for k in range((40, 18, 14)[bi]):
        a = rnd.uniform(0, 2 * math.pi)
        r_ = rnd.uniform(0.066, 0.082)
        sp = rnd.uniform(0.3, 1.1)
        L_ = rnd.uniform(0.005, 0.016)
        ballistic(f'Splinter{bi}_{k}', SPL_ME, (r_ * math.cos(a), r_ * math.sin(a), 0.006),
                  (sp * math.cos(a), sp * math.sin(a), rnd.uniform(0.6, 1.8)), bf + rnd.randint(0, 2), F_END,
                  (L_, L_, L_), (rnd.uniform(-30, 30), rnd.uniform(-30, 30), rnd.uniform(-20, 20)),
                  drag=1.2, g=9.81, rest_dz=0.0006)
for k in range(22):
    ballistic(f'Drift{k}', LEAF_MES[rnd.randrange(len(LEAF_MES))],
              (rnd.uniform(-0.22, 0.22), rnd.uniform(-0.22, 0.3), rnd.uniform(0.25, 0.45)),
              (0, 0, -0.1), rnd.randint(280, 320), F_END, rnd.uniform(0.03, 0.05),
              (rnd.uniform(-2, 2), rnd.uniform(-2, 2), rnd.uniform(-1.5, 1.5)), drag=6.0, g=0.9, flutter=0.6)

# volumetric dust cloud thrown up by the burst (lit green by the well)
cb = NB('BurstCloud')
tcc = cb.n('ShaderNodeTexCoord')
gx, gy, gz = cb.xyz(cb.vmath('SUBTRACT', tcc.outputs['Generated'], (0.5, 0.5, 0.15)))
ln_ = cb.n('ShaderNodeVectorMath', {'operation': 'LENGTH'}, {0: cb.comb(gx, gy, cb.math('MULTIPLY', gz, 1.4))})
rr_ = ln_.outputs['Value']
fall = cb.mr(rr_, 0.5, 0.05)
cn = cb.n('ShaderNodeTexNoise', ins={'Vector': tcc.outputs['Object'], 'Scale': 30.0, 'Detail': 4.0}).outputs['Fac']
dens_node = cb.n('ShaderNodeMath', {'operation': 'MULTIPLY'})
cb.feed(dens_node.inputs[0], cb.math('MULTIPLY', fall, cb.mr(cn, 0.35, 0.75)))
dens_node.inputs[1].default_value = 0.0
pvc = cb.n('ShaderNodeVolumePrincipled', ins={'Density': dens_node.outputs[0], 'Color': (0.75, 0.70, 0.62),
                                             'Anisotropy': 0.3})
cb.l(pvc.outputs[0], cb.out.inputs['Volume'])
CLOUD = box_obj('BurstCloud', (1, 1, 1), (0, 0, 0.0), cb.mat)
CLOUD.display_type = 'BOUNDS'
for f, d_, s_, z_ in ((0, 0.0, 0.05, 0.0), (225, 0.0, 0.05, 0.0), (228, 70.0, 0.14, 0.04), (236, 40.0, 0.30, 0.08),
                      (246, 30.0, 0.40, 0.10), (264, 22.0, 0.48, 0.12), (290, 6.0, 0.60, 0.15), (F_END, 1.0, 0.7, 0.18)):
    dens_node.inputs[1].default_value = d_
    dens_node.inputs[1].keyframe_insert('default_value', frame=f)
    CLOUD.scale = (s_, s_, s_ * 0.7)
    CLOUD.location = (0, 0, z_)
    CLOUD.keyframe_insert('scale', frame=f)
    CLOUD.keyframe_insert('location', frame=f)
if '--novol' in ARGV:
    CLOUD.hide_render = True

# ---------------------------------------------------------------- candle flicker / flame bend
EM_FLAME = next(n for n in M_FLAME.node_tree.nodes if n.type == 'EMISSION')
_fr = random.Random(77)
_flk = 0.0
for f in range(0, F_END + 1):
    tt = f / FPS
    _flk = 0.55 * _flk + 0.45 * _fr.gauss(0, 1)           # smoothed random flicker
    dip = 0.22 * math.exp(-((f % 97) - 40) ** 2 / 18.0)    # an occasional draught dip
    fl = 1 + 0.10 * math.sin(tt * 23.1) + 0.07 * math.sin(tt * 41.7 + 1.3) + 0.05 * math.sin(tt * 67.3 + 0.4) \
        + 0.07 * _flk - dip
    EM_FLAME.inputs['Strength'].default_value = 40.0 * (0.75 + 0.25 * fl)
    EM_FLAME.inputs['Strength'].keyframe_insert('default_value', frame=f)
    bend = 0.0
    for bf in BURSTS:
        if f >= bf:
            k = (f - bf) / FPS
            bend += -0.75 * math.exp(-k * 3.0) * math.cos(k * 9.0) * (1 if bf == BURSTS[0] else 0.6)
    gust = sum(1 for bf in BURSTS if 0 <= f - bf < 10)
    CANDLE_LIGHT.energy = 3.4 * fl * (0.8 if gust else 1.0)
    CANDLE_LIGHT.keyframe_insert('energy', frame=f)
    FLAME.rotation_euler = (0.04 * math.sin(tt * 5.1) + 0.03 * _flk, bend + 0.05 * math.sin(tt * 3.7), 0)
    FLAME.scale = (1 - 0.06 * _flk, 1 - 0.06 * _flk, fl * (0.85 if gust else 1.0))
    FLAME.keyframe_insert('rotation_euler', frame=f)
    FLAME.keyframe_insert('scale', frame=f)
    CL.location = WICK_BASE + Vector((0.001 * math.sin(tt * 13) + bend * 0.006, 0.0008 * math.sin(tt * 17), 0.018))
    CL.keyframe_insert('location', frame=f)

# ---------------------------------------------------------------- camera
cam_data = bpy.data.cameras.new('MacroCam')
cam_data.lens = 34
cam_data.sensor_width = 36
cam_data.clip_start = 0.01
cam_data.clip_end = 20
cam_data.dof.use_dof = True
cam_data.dof.aperture_fstop = 2.8
cam_data.dof.aperture_blades = 7
CAM = new_obj('Camera', cam_data)
SC.camera = CAM
dice_mid = (DICE_REST[0] + DICE_REST[1]) / 2

CAM_KEYS = [  # frame, position, look-at
    (0, (0.000, -0.400, 0.420), (0.0, 0.030, 0.0)),
    (75, (0.008, -0.350, 0.350), (0.0, 0.000, 0.0)),
    (150, (0.012, -0.330, 0.300), (0.0, -0.040, 0.008)),
    (205, (0.004, -0.235, 0.150), (0.0, -0.005, 0.042)),
    (225, (0.000, -0.222, 0.142), (0.0, 0.000, 0.044)),
    (270, (-0.010, -0.420, 0.420), (0.0, 0.040, 0.0)),
    (330, (-0.015, -0.480, 0.500), (0.0, 0.060, 0.0)),
    (F_END, (-0.016, -0.490, 0.515), (0.0, 0.060, 0.0)),
]
FOCUS_KEYS = [
    (0, (0.0, -0.06, 0.004)), (75, (0.0, -0.09, 0.004)), (150, tuple(dice_mid)), (172, tuple(dice_mid)),
    (198, (0.0, 0.0, TEXT_Z)), (225, (0.0, 0.0, TEXT_Z)), (262, (0.0, -0.06, 0.02)),
    (F_END, (0.0, -0.05, 0.01)),
]


def hermite(keys, f, idx):
    fs = [k[0] for k in keys]
    if f <= fs[0]:
        return Vector(keys[0][idx])
    if f >= fs[-1]:
        return Vector(keys[-1][idx])
    i = max(j for j in range(len(fs) - 1) if fs[j] <= f)
    P = [Vector(keys[max(0, min(len(keys) - 1, i + o))][idx]) for o in (-1, 0, 1, 2)]
    T = [keys[max(0, min(len(keys) - 1, i + o))][0] for o in (-1, 0, 1, 2)]
    t1, t2 = T[1], T[2]
    t = (f - t1) / (t2 - t1)
    m1 = (P[2] - P[0]) * ((t2 - t1) / max(T[2] - T[0], 1e-6)) if i > 0 else (P[2] - P[1]) * 0.0
    m2 = (P[3] - P[1]) * ((t2 - t1) / max(T[3] - T[1], 1e-6)) if i + 2 < len(keys) else (P[2] - P[1]) * 0.0
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1
    h10 = t ** 3 - 2 * t ** 2 + t
    h01 = -2 * t ** 3 + 3 * t ** 2
    h11 = t ** 3 - t ** 2
    return P[1] * h00 + m1 * h10 + P[2] * h01 + m2 * h11


prev_e = None
for f in range(0, F_END + 1):
    tt = f / FPS
    pos = hermite(CAM_KEYS, f, 1)
    tgt = hermite(CAM_KEYS, f, 2)
    # handheld drift
    pos += Vector((0.0016 * (math.sin(tt * 1.31 + 0.5) + 0.5 * math.sin(tt * 3.17 + 1.1)),
                   0.0010 * math.sin(tt * 1.07 + 2.0),
                   0.0013 * (math.sin(tt * 1.53 + 0.2) + 0.4 * math.sin(tt * 3.91))))
    shake = Vector((0, 0, 0))
    for bf in BURSTS:
        if f >= bf:
            k = (f - bf)
            amp = 0.0042 * math.exp(-k / 5.0) * (1.0 if bf == BURSTS[0] else 0.75)
            shake += Vector((math.sin(k * 2.3), math.sin(k * 3.1 + 1), math.sin(k * 2.7 + 2))) * amp
    pos += shake
    fwd = (tgt - pos).normalized()
    q = fwd.to_track_quat('-Z', 'Y')
    e = q.to_euler('XYZ', prev_e) if prev_e is not None else q.to_euler('XYZ')
    e.x += 0.0025 * math.sin(tt * 1.9 + 0.3) + shake.z * 0.8
    e.z += 0.0030 * math.sin(tt * 1.4 + 1.7) + shake.x * 0.8
    e.y += 0.0020 * math.sin(tt * 1.1 + 0.9)
    prev_e = e
    CAM.location = pos
    CAM.rotation_euler = e
    CAM.keyframe_insert('location', frame=f)
    CAM.keyframe_insert('rotation_euler', frame=f)
    fp = hermite(FOCUS_KEYS, f, 1)
    cam_data.dof.focus_distance = max(0.05, (fp - pos).dot(fwd))
    cam_data.dof.keyframe_insert('focus_distance', frame=f)
    fst = 2.8 if f < 150 else (2.2 if f < 226 else 3.2)
    cam_data.dof.aperture_fstop = fst
    cam_data.dof.keyframe_insert('aperture_fstop', frame=f)

# ---------------------------------------------------------------- render settings
print('[render] configuring EEVEE')
for eng in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
    try:
        SC.render.engine = eng
        break
    except Exception:
        pass
print('  engine', SC.render.engine)
ee = SC.eevee
sa(ee, 'taa_render_samples', SAMPLES)
sa(ee, 'use_raytracing', True)
sa(ee, 'ray_tracing_method', 'SCREEN')
if hasattr(ee, 'ray_tracing_options'):
    ro = ee.ray_tracing_options
    sa(ro, 'resolution_scale', '2')
    sa(ro, 'use_denoise', True)
    sa(ro, 'trace_max_roughness', 0.5)
sa(ee, 'use_shadows', True)
sa(ee, 'shadow_ray_count', 2)
sa(ee, 'shadow_step_count', 6)
sa(ee, 'shadow_resolution_scale', 1.0)
sa(ee, 'use_fast_gi', True)
sa(ee, 'fast_gi_method', 'GLOBAL_ILLUMINATION')
sa(ee, 'volumetric_tile_size', '4')     # finer froxels so the mullion shadows survive in the shafts
sa(ee, 'volumetric_samples', 64)
sa(ee, 'volumetric_start', 0.05)
sa(ee, 'volumetric_end', 4.5)
sa(ee, 'use_volumetric_shadows', True)
sa(ee, 'volumetric_shadow_samples', 16)
sa(ee, 'volumetric_light_clamp', 0.0)
sa(ee, 'clamp_surface_indirect', 8.0)
sa(SC.render, 'use_motion_blur', True)
sa(SC.render, 'motion_blur_shutter', 0.5)
sa(ee, 'use_motion_blur', True)
sa(ee, 'motion_blur_shutter', 0.5)
SC.render.resolution_x = 1080
SC.render.resolution_y = 1920
SC.render.resolution_percentage = RES
SC.render.fps = FPS
SC.frame_start = 0
SC.frame_end = F_END
SC.render.image_settings.file_format = 'PNG'
SC.render.film_transparent = False
SC.view_settings.view_transform = 'AgX'
for look in ('AgX - High Contrast', 'High Contrast', 'AgX - Medium High Contrast', 'None'):
    if sa(SC.view_settings, 'look', look):
        print('  look', look)
        break
SC.view_settings.exposure = -0.25
SC.view_settings.gamma = 1.0


def setup_comp():
    try:
        if hasattr(SC, 'compositing_node_group'):
            tree = bpy.data.node_groups.new('Comp', 'CompositorNodeTree')
            SC.compositing_node_group = tree
            tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
            out = tree.nodes.new('NodeGroupOutput')
        else:
            SC.use_nodes = True
            tree = SC.node_tree
            tree.nodes.clear()
            out = tree.nodes.new('CompositorNodeComposite')
        rl = tree.nodes.new('CompositorNodeRLayers')
        gl = tree.nodes.new('CompositorNodeGlare')
        sa(gl, 'glare_type', 'BLOOM') or sa(gl, 'glare_type', 'FOG_GLOW')
        print('  glare inputs:', [s.name for s in gl.inputs])
        for nm, val in (('Type', 'Bloom'), ('Threshold', 1.0), ('Strength', 0.2), ('Size', 0.6),
                        ('Smoothness', 0.3), ('Quality', 'Medium')):
            if nm in gl.inputs:
                try:
                    gl.inputs[nm].default_value = val
                except Exception as e:
                    print('  [skip] glare', nm, e)
        sa(gl, 'threshold', 1.0)
        sa(gl, 'mix', -0.65)
        sa(gl, 'size', 7)
        tree.links.new(rl.outputs['Image'], gl.inputs['Image'])
        tree.links.new(gl.outputs['Image'], out.inputs[0])
        sa(SC.render, 'use_compositing', True)
        print('  compositor bloom ok')
    except Exception as e:
        print('  [comp] skipped:', e)


if '--nobloom' not in ARGV:
    setup_comp()
for _pre in [s for s in arg('--hide', '', str).split(',') if s]:      # debug: hide objects by name prefix
    for _o in SC.objects:
        if _o.name.startswith(_pre):
            _o.hide_render = True
print(f'[build] scene built in {time.time() - T_BUILD:.1f}s')

# ---------------------------------------------------------------- render
STILLS = [(1, 0, 'still_1_pushin'), (2, 100, 'still_2_dice'), (3, 214, 'still_3_riddle'),
          (4, 258, 'still_4_vines')]


def render_still(frame, path):
    t = time.time()
    SC.frame_set(frame)
    print(f'[still] frame_set {frame} took {time.time() - t:.1f}s, rendering...')
    SC.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t


if MODE_STILLS:
    outdir = os.path.join(HERE, 'stills')
    os.makedirs(outdir, exist_ok=True)
    sel = [int(s) for s in ONLY.split(',') if s.strip()] if ONLY else [1, 2, 3, 4]
    log = []
    for idx, frame, nm in STILLS:
        if idx not in sel:
            continue
        dt = render_still(frame, os.path.join(outdir, nm + '.png'))
        line = f'{nm}.png  frame {frame}  {dt:.1f}s  (res {RES}%, {SAMPLES} samples)'
        print('[still]', line)
        log.append(line)
    with open(os.path.join(outdir, 'render_times.txt'), 'w') as fh:
        fh.write('\n'.join(log) + '\n')
if TEST_FRAME >= 0:
    outdir = os.path.join(HERE, 'stills')
    os.makedirs(outdir, exist_ok=True)
    dt = render_still(TEST_FRAME, os.path.join(outdir, f'test_{TEST_FRAME:03d}.png'))
    print(f'[test] frame {TEST_FRAME} {dt:.1f}s')
if MODE_ANIM:
    outdir = os.path.join(HERE, 'frames')
    os.makedirs(outdir, exist_ok=True)
    SC.render.filepath = os.path.join(outdir, 'frame_')
    t = time.time()
    bpy.ops.render.render(animation=True)
    print(f'[anim] 360 frames in {time.time() - t:.1f}s')
