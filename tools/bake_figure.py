#!/usr/bin/env python3
"""Sculpts the figure (athletic adult woman in sports bra and leggings) as smooth distance fields,
meshes it, and stores skin weights, muscle map and clothing in assets/figure.bin.

  node tools/export-rig.mjs > tools/bind.json
  python3 tools/bake_figure.py          (needs numpy, scipy, scikit-image)

Bind pose: Y up, +Z front, figure's right side = -X, arms 55 degrees from the body."""
import json, struct, os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, 'bind.json')))
BONES = ['pelvis', 's0', 's1', 's2', 's3', 'neck', 'head', 'clavR', 'clavL', 'uaR', 'faR', 'twR', 'uaL', 'faL', 'twL',
         'thR', 'snR', 'ftR', 'thL', 'snL', 'ftL', 'handR', 'handL', 'hipR', 'hipL', 'kneeR', 'kneeL', 'elbR', 'elbL', 'shoR', 'shoL']
B = {n: i for i, n in enumerate(BONES)}
MUSCLES = ['gmax', 'gmed', 'quad', 'ham', 'add', 'calf', 'tib', 'foot', 'erec', 'mult', 'obl', 'serr', 'lat', 'trap', 'pec',
           'delt', 'tri', 'bic', 'fore', 'cuff', 'rect', 'tva', 'pelv', 'diaph']
A = lambda v: np.array(v, dtype=np.float64)
norm = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

# ------------------------------------------------------------------ distance-field primitives
def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)

def ellipsoid(P, c, r, R=None):
    q = P - A(c)
    if R is not None: q = q @ R
    r = A(r)
    k0 = np.linalg.norm(q / r, axis=-1); k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1) / (k1 + 1e-12)

def cone(P, a, b, ra, rb):
    a, b = A(a), A(b); ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)

def loft(P, a, d, u, v, table, n=2.0):
    """Swept elliptic cross-section. table rows: distance, radius_u, radius_v, offset_u, offset_v"""
    T = A(table); f = [PchipInterpolator(T[:, 0], T[:, i]) for i in range(1, 5)]
    q = P - A(a); s = q @ A(d); sc = np.clip(s, T[0, 0], T[-1, 0])
    ru, rv, ou, ov = (g(sc) for g in f)
    x = q @ A(u) - ou; y = q @ A(v) - ov
    k = (np.abs(x / ru) ** n + np.abs(y / rv) ** n) ** (1 / n)
    d2 = (k - 1) * np.minimum(ru, rv)
    over = np.maximum(np.maximum(T[0, 0] - s, s - T[-1, 0]), 0)
    return np.where(over > 0, np.sqrt(np.maximum(d2, 0) ** 2 + over ** 2) + np.minimum(d2, 0) * 0, d2)

# ------------------------------------------------------------------ body parts
S3 = lambda k: A(J[k])
def arm_frame(side):
    sh, el, wr = A(J[side]['sh']), A(J[side]['elbow']), A(J[side]['wrist'])
    d1, d2 = norm(el - sh), norm(wr - el); front = A([0, 0, 1])
    u1 = norm(front - d1 * (front @ d1)); u2 = norm(front - d2 * (front @ d2))
    return sh, el, wr, d1, d2, u1, u2

def leg_frame(side):
    hp, kn, an = A(J[side]['hip']), A(J[side]['knee']), A(J[side]['ankle'])
    d1, d2 = norm(kn - hp), norm(an - kn); front = A([0, 0, 1])
    f1 = norm(front - d1 * (front @ d1)); f2 = norm(front - d2 * (front @ d2))
    out = A([-1 if side == 'R' else 1, 0, 0])
    o1 = norm(out - d1 * (out @ d1) - f1 * (out @ f1)); o2 = norm(out - d2 * (out @ d2) - f2 * (out @ f2))
    return hp, kn, an, d1, d2, f1, f2, o1, o2

# torso cross-sections: height, half width, front z, back z
# Refined for a more feminine athletic hourglass: fuller hips/glutes, softer waist, natural bust under sports bra
TORSO = A([
    [.790, .048, .032, -.052], [.820, .105, .050, -.085], [.850, .155, .065, -.105], [.885, .172, .070, -.112],
    [.930, .165, .072, -.108], [.975, .142, .070, -.090], [1.030, .118, .068, -.075], [1.085, .108, .062, -.072],
    [1.130, .112, .066, -.080], [1.180, .128, .078, -.098], [1.240, .142, .082, -.108], [1.300, .148, .074, -.110],
    [1.345, .145, .055, -.098], [1.385, .115, .032, -.082], [1.420, .058, .018, -.064], [1.445, .032, .010, -.052]])

def torso(P):
    y = TORSO[:, 0]
    tab = np.stack([y - y[0], TORSO[:, 1], (TORSO[:, 2] - TORSO[:, 3]) / 2, np.zeros(len(y)), (TORSO[:, 2] + TORSO[:, 3]) / 2], 1)
    d = loft(P, [0, y[0], 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], tab, n=2.15)
    for s in (-1, 1):
        # slightly fuller, higher, more rounded bust (still sports-bra appropriate, natural cleavage line)
        d = smin(d, ellipsoid(P, [s * .062, 1.248, .062], [.054, .050, .044]), .032)
        # fuller, rounder, higher-set glutes with soft transition
        d = smin(d, ellipsoid(P, [s * .074, .875, -.068], [.090, .098, .070]), .038)
        d = smin(d, cone(P, [s * .022, 1.445, -.040], [s * .140, 1.368, -.030], .030, .020), .045)   # trapezius slope
        d = smin(d, cone(P, [s * .018, 1.347, .046], [s * .140, 1.385, .010], .0085, .010), .016)    # clavicle
        d = smin(d, ellipsoid(P, [s * .085, 1.285, -.094], [.050, .062, .018]), .030)         # shoulder blade
    d = -smin(-d, cone(P, [0, .96, -.103], [0, 1.30, -.122], .006, .006), .030)               # spinal furrow
    d = -smin(-d, ellipsoid(P, [0, 1.055, .074], [.005, .007, .008]), .008)                   # navel
    return d

def neck(P):
    return smin(cone(P, [0, 1.385, -.022], [0, 1.470, -.016], .050, .042), cone(P, [0, 1.470, -.016], [0, 1.545, -.006], .042, .043), .015)

def leg(P, side):
    hp, kn, an, d1, d2, f1, f2, o1, o2 = leg_frame(side)
    # fuller upper thigh + soft outer sweep for feminine athletic shape, still functional
    thigh = loft(P, hp, d1, o1, f1, [[-.045, .062, .068, -.002, -.008], [.000, .086, .090, .005, -.008], [.060, .088, .091, .005, -.003],
                                     [.160, .075, .080, .003, .002], [.260, .062, .066, 0, .003], [.350, .050, .054, -.001, .002], [.440, .043, .046, 0, 0]])
    shin = loft(P, kn, d2, o2, f2, [[0, .043, .046, 0, 0], [.060, .042, .045, 0, -.006], [.125, .047, .053, 0, -.013], [.190, .044, .048, 0, -.010],
                                    [.270, .034, .036, 0, -.004], [.340, .027, .029, 0, -.002], [.385, .025, .028, 0, -.003], [.420, .028, .031, 0, -.002]])
    d = smin(thigh, shin, .022)
    return smin(d, ellipsoid(P, kn + A([0, .014, .030]), [.022, .028, .018]), .022)

def arm(P, side):
    sh, el, wr, d1, d2, u1, u2 = arm_frame(side)
    v1, v2 = np.cross(d1, u1), np.cross(d2, u2)
    # slightly softer, more feminine upper arm while keeping athletic tone
    ua = loft(P, sh, d1, v1, u1, [[-.012, .035, .037, 0, 0], [.050, .039, .042, 0, 0], [.130, .033, .038, 0, .002], [.200, .0295, .0335, 0, .001], [.290, .0275, .029, 0, 0]])
    fa = loft(P, el, d2, v2, u2, [[-.005, .0285, .029, 0, 0], [.055, .033, .030, 0, .001], [.130, .028, .025, 0, 0], [.200, .024, .0195, 0, 0], [.250, .0230, .0170, 0, 0], [.262, .0215, .0160, 0, 0]])
    d = smin(ua, fa, .016)
    zz = norm(np.cross(v1, d1)); R = np.stack([v1, d1, zz], 1)
    # more rounded, natural deltoid
    delt = ellipsoid(P, sh + d1 * .040 + A([(-1 if side == 'R' else 1) * .004, .007, 0]), [.042, .068, .046], R)
    return smin(d, delt, .030)

# ------------------------------------------------------------------ meshing helpers
def mesh(fn, lo, hi, h, smooth_iter=6):
    axes = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
    vol = np.concatenate([fn(G[i:i + 24]) for i in range(0, len(G), 24)], 0).astype(np.float32)
    V, F, _, _ = marching_cubes(vol, 0.0, spacing=(h, h, h))
    V = V + A(lo); F = F.astype(np.int64)
    # merge near-identical vertices left by marching cubes
    key = np.round(V / (h * .30)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V = V[first]; F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    adj = adjacency(len(V), F)
    for _ in range(smooth_iter):                 # Taubin smoothing: removes voxel terraces without shrinking
        V = V + .50 * (adj @ V - V); V = V - .53 * (adj @ V - V)
    e = h * .5
    N = norm(np.stack([fn(V + A(o) * e) - fn(V - A(o) * e) for o in ([1, 0, 0], [0, 1, 0], [0, 0, 1])], -1))
    fnrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.mean(np.sum(fnrm * N[F[:, 0]], 1) > 0) < .5: F = F[:, [0, 2, 1]]
    return V, F, N

def adjacency(n, F):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    M = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); M.data[:] = 1
    deg = np.asarray(M.sum(1)).ravel(); M.data /= np.repeat(deg, np.diff(M.indptr))
    return M

def chain_weights(s, table):
    """piecewise-linear blend along a bone chain. table: [(position, bone index), ...]"""
    W = np.zeros((len(s), len(BONES)))
    pos = A([p for p, _ in table])
    for i, (p, b) in enumerate(table):
        e = np.zeros(len(table)); e[i] = 1
        W[:, b] += np.interp(s, pos, e)
    return W

# ------------------------------------------------------------------ body
def body_field(P):
    t = torso(P); d = smin(t, neck(P), .022)
    for side in 'RL':
        d = np.minimum(d, smin(t, leg(P, side), .030))
        d = np.minimum(d, smin(t, arm(P, side), .020))
        hp, kn, an = A(J[side]['hip']), A(J[side]['knee']), A(J[side]['ankle'])
    return d

def build_body():
    V, F, N = mesh(body_field, [-.66, .045, -.20], [.66, 1.565, .17], .0080)
    n = len(V); x, y, z = V[:, 0], V[:, 1], V[:, 2]
    parts = ['torso', 'neck', 'legR', 'legL', 'armR', 'armL']
    dist = np.stack([torso(V), neck(V), leg(V, 'R'), leg(V, 'L'), arm(V, 'R'), arm(V, 'L')], 1)
    label = np.argmin(dist, 1)
    return _weigh(V, F, N, label)

def _weigh(V, F, N, label):
    n = len(V); x, y, z = V[:, 0], V[:, 1], V[:, 2]
    W = np.zeros((n, len(BONES)))
    # torso + neck
    m = label <= 1
    Wt = chain_weights(y, [(.93, B['pelvis']), (1.035, B['s0']), (1.135, B['s1']), (1.24, B['s2']), (1.35, B['s3']), (1.455, B['neck']), (1.525, B['head'])])
    for side, s in (('R', -1), ('L', 1)):
        c = smooth(.050, .140, x * s) * smooth(1.265, 1.345, y) * .9
        Wt *= (1 - c)[:, None]; Wt[:, B['clav' + side]] += c
    W[m] = Wt[m]
    for pi, side in ((2, 'R'), (3, 'L')):
        m = label == pi
        hp, kn, an, d1, d2 = leg_frame(side)[:5]
        t1 = (V - hp) @ d1; t2 = (V - kn) @ d2
        s = np.where(t2 > 0, .43 + t2, t1)
        s = s - .045 * smooth(0, .07, -z) * (1 - smooth(.05, .16, t1))       # buttock stays with the pelvis
        Wl = chain_weights(s, [(-.085, B['pelvis']), (.010, B['hip' + side]), (.125, B['th' + side]), (.355, B['th' + side]),
                               (.430, B['knee' + side]), (.505, B['sn' + side]), (.800, B['sn' + side]), (.868, B['ft' + side])])
        W[m] = Wl[m]
    for pi, side in ((4, 'R'), (5, 'L')):
        m = label == pi
        sh, el, wr, d1, d2 = arm_frame(side)[:5]
        t1 = (V - sh) @ d1; t2 = (V - el) @ d2
        s = np.where(t2 > 0, .285 + t2, t1)
        Wa = chain_weights(s, [(-.040, B['clav' + side]), (.012, B['sho' + side]), (.090, B['ua' + side]), (.240, B['ua' + side]),
                               (.285, B['elb' + side]), (.335, B['fa' + side]), (.365, B['fa' + side]), (.495, B['tw' + side]), (.515, B['tw' + side]), (.548, B['hand' + side])])
        W[m] = Wa[m]
    adj = adjacency(n, F)
    for _ in range(14): W = .4 * W + .6 * (adj @ W)
    idx = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, idx, 1)
    w /= w.sum(1, keepdims=True)
    wb = np.round(w * 255).astype(np.int32); wb[:, 0] += 255 - wb.sum(1)
    return V, F, N, label, idx.astype(np.uint8), np.clip(wb, 0, 255).astype(np.uint8)

# ------------------------------------------------------------------ muscle map
def muscle_map(V, N, label):
    n = len(V); x, y, z = V[:, 0], V[:, 1], V[:, 2]; ax = np.abs(x)
    W = np.zeros((n, 48)); FIB = np.zeros((n, 48))
    torsoM = (label <= 1)
    front = smooth(-.05, .45, N[:, 2]); back = smooth(-.05, .45, -N[:, 2])

    def blob(cx, cy, rx, ry, angle=0.0):
        c, s = np.cos(angle), np.sin(angle)
        u = (ax - cx) * c + (y - cy) * s; v = -(ax - cx) * s + (y - cy) * c
        return 1 - smooth(.72, 1.12, np.sqrt((u / rx) ** 2 + (v / ry) ** 2))

    def put(name, w, fib, mask=None):
        m = MUSCLES.index(name)
        for side, sm in ((0, x <= 0), (1, x > 0)):
            ww = w * sm * (torsoM if mask is None else mask)
            sel = ww > W[:, m + 24 * side]
            W[sel, m + 24 * side] = ww[sel]; FIB[sel, m + 24 * side] = fib[sel]

    anyT = torsoM | (label == 2) | (label == 3)          # hips: torso and top of the thighs
    put('gmax', blob(.075, .882, .082, .088, -.5) * back, (ax * .55 + y * .83), anyT)
    put('gmed', blob(.135, .955, .048, .052) * np.maximum(back, smooth(.3, .8, np.abs(N[:, 0]))), (ax * .9 - y * .4), anyT)
    put('erec', blob(.032, 1.165, .030, .215) * back, ax)
    put('mult', blob(.010, 1.035, .013, .090) * back, ax + y * .35)
    put('lat', blob(.092, 1.170, .052, .130, -.45) * np.maximum(back, smooth(.4, .8, np.abs(N[:, 0])) * (z < -.01)), np.arctan2(y - 1.33, ax - .17) * .12)
    tw = (1 - smooth(.80, 1.08, ax / (.026 + .125 * np.clip(1 - np.abs(y - 1.375) / np.where(y > 1.375, .11, .165), 0, 1)))) * smooth(1.215, 1.235, y)
    put('trap', tw * smooth(-.25, .25, -N[:, 2]), np.arctan2(y - 1.37, .17 - ax) * .14)
    put('cuff', blob(.112, 1.298, .040, .042, .3) * back, np.arctan2(y - 1.34, .17 - ax) * .1)
    put('pec', blob(.078, 1.322, .072, .038, .25) * front, np.arctan2(y - 1.33, .175 - ax) * .14)
    put('serr', blob(.122, 1.205, .030, .065, -.5) * smooth(-.25, .2, N[:, 2]) * smooth(.3, .7, np.abs(N[:, 0])), y * 2.2 - ax)
    put('obl', blob(.104, 1.085, .040, .085, -.25) * smooth(-.35, .1, N[:, 2]), ax * .75 + y * .66)
    # rectus abdominis with tendinous intersections
    rect = (1 - smooth(.80, 1.10, np.abs(ax - .030) / .022)) * smooth(.940, .965, y) * (1 - smooth(1.160, 1.182, y))
    for yy in (1.000, 1.055, 1.108): rect *= smooth(.0025, .0085, np.abs(y - yy))
    put('rect', rect * front, ax)
    put('tva', blob(.078, 1.008, .050, .032) * front, y)
    put('pelv', blob(.0, .835, .050, .040) * smooth(-.6, .1, N[:, 2]) * (z > -.03), y)
    put('diaph', (1 - smooth(.8, 1.1, np.abs(y - (1.178 - 1.2 * ax * ax)) / .011)) * (ax < .10) * front, ax)

    for li, side, si in ((2, 'R', 0), (3, 'L', 1)):
        hp, kn, an, d1, d2, f1, f2, o1, o2 = leg_frame(side)
        for name, frame, t0, t1, th0, half, r, lm in (
                ('quad', 1, .045, .405, 18, 62, .060, None), ('ham', 1, .085, .390, 180, 55, .060, None),
                ('add', 1, .030, .300, -92, 38, .065, None), ('calf', 2, .035, .235, 180, 68, .045, None),
                ('calf', 2, .210, .385, 180, 22, .030, None), ('tib', 2, .045, .310, 38, 32, .040, None)):
            a, d, f, o = (hp, d1, f1, o1) if frame == 1 else (kn, d2, f2, o2)
            q = V - a; t = q @ d; th = np.degrees(np.arctan2(q @ o, q @ f))
            da = np.abs((th - th0 + 180) % 360 - 180)
            w = smooth(t0 - .012, t0 + .030, t) * (1 - smooth(t1 - .035, t1 + .010, t)) * (1 - smooth(half * .72, half * 1.08, da))
            if name == 'quad':                      # separate the quadriceps heads
                w *= 1 - .75 * (1 - smooth(2, 9, np.abs(th - 14 - 40 * (t - .2)))) * smooth(.12, .2, t)
            if name in ('ham', 'calf') and half > 30: w *= 1 - .7 * (1 - smooth(3, 10, da))
            m = MUSCLES.index(name)
            ww = w * (label == li)
            sel = ww > W[:, m + 24 * si]; W[sel, m + 24 * si] = ww[sel]; FIB[sel, m + 24 * si] = np.radians(th)[sel] * r

    for li, side, si in ((4, 'R', 0), (5, 'L', 1)):
        sh, el, wr, d1, d2, u1, u2 = arm_frame(side)
        outv = A([-1 if side == 'R' else 1, 0, 0])
        for name, frame, t0, t1, th0, half, r in (
                ('delt', 1, -.030, .115, 0, 400, .040), ('bic', 1, .095, .255, 0, 70, .034), ('tri', 1, .075, .265, 180, 95, .036),
                ('fore', 2, .010, .185, 0, 400, .028)):
            a, d, u = (sh, d1, u1) if frame == 1 else (el, d2, u2)
            o = norm(outv - d * (outv @ d) - u * (outv @ u))
            q = V - a; t = q @ d; th = np.degrees(np.arctan2(q @ o, q @ u))
            da = np.abs((th - th0 + 180) % 360 - 180)
            w = smooth(t0 - .012, t0 + .022, t) * (1 - smooth(t1 - .040, t1 + .008, t)) * (1 - smooth(half * .72, half * 1.08, da))
            if name == 'delt': w = (1 - smooth(.080, .118, t + .022 * np.cos(np.radians(th - 90)) * -1)) * smooth(-.062, -.030, t)
            if name == 'fore': w *= 1 - .7 * (1 - smooth(4, 14, np.abs((th - 90) % 180 - 90)))
            lm = (label == li) | ((label == 0) & (name == 'delt') & (np.linalg.norm(V - sh, axis=1) < .085))
            m = MUSCLES.index(name); ww = w * lm
            sel = ww > W[:, m + 24 * si]; W[sel, m + 24 * si] = ww[sel]; FIB[sel, m + 24 * si] = np.radians(th)[sel] * r

    order = np.argsort(-W, 1)[:, :2]; w2 = np.take_along_axis(W, order, 1); f2 = np.take_along_axis(FIB, order, 1)
    mus = np.stack([order[:, 0], np.round(w2[:, 0] * 255), order[:, 1], np.round(w2[:, 1] * 255)], 1).astype(np.uint8)
    return mus, f2[:, 0]

# ------------------------------------------------------------------ clothing & colour
SKIN = A([.86, .645, .535])

def clothing(V, N, label):
    x, y, z = V[:, 0], V[:, 1], V[:, 2]; ax = np.abs(x)
    n = len(V); cloth = np.full(n, -.05); ctype = np.zeros(n)
    low = (label == 0) | (label == 2) | (label == 3)
    waist = 1.028 + .016 * smooth(-.02, -.09, z) - .010 * smooth(.03, .07, z)
    legs = np.minimum(waist - y, y - .165)
    cloth = np.where(low, legs, cloth)
    top_front = 1.312 + 5.0 * np.minimum(ax, .075) ** 2
    top = np.where(z > -.025, top_front, 1.318 + 3.0 * np.minimum(ax, .075) ** 2)
    band = np.minimum(np.minimum(y - 1.168, top - y), .150 - ax)
    strap = np.minimum(np.minimum(.0125 - np.abs(ax - (.078 + .10 * np.clip(1.40 - y, 0, .1))), y - 1.29), 1.47 - y)
    bra = np.maximum(band, strap)
    up = (label == 0) | (label == 1) | (label == 4) | (label == 5)
    use = up & (bra > cloth) & (y > 1.10) & (ax < .16)
    cloth = np.where(use, bra, cloth); ctype = np.where(use, 1.0, ctype)
    trim = np.where(ctype == 0, y - (waist - .032), .018 - (y - 1.168))       # waistband / underband
    trim = np.where((ctype == 1) & (y > 1.26), -.05, trim)
    return np.clip(cloth, -.05, .05), ctype, np.clip(trim, -.05, .05)

# ------------------------------------------------------------------ head
HC = A([0, 1.619, -.008])

def head_skin(P):
    d = ellipsoid(P, [0, 1.637, -.012], [.072, .086, .090])
    d = smin(d, ellipsoid(P, [0, 1.600, .014], [.058, .068, .062]), .030)
    d = smin(d, ellipsoid(P, [0, 1.563, .028], [.040, .028, .046]), .026)
    d = smin(d, cone(P, [0, 1.490, -.018], [0, 1.575, -.008], .0415, .040), .018)
    d = smin(d, cone(P, [0, 1.622, .072], [0, 1.592, .086], .0055, .0085), .010)
    d = smin(d, ellipsoid(P, [0, 1.551, .056], [.015, .012, .015]), .014)
    for s in (-1, 1):
        d = smin(d, ellipsoid(P, [s * .040, 1.595, .048], [.019, .014, .019]), .018)
        d = smin(d, ellipsoid(P, [s * .0072, 1.5915, .0795], [.0055, .0048, .0058]), .004)
        d = -smin(-d, ellipsoid(P, [s * .027, 1.618, .092], [.020, .012, .016]), .012)
        d = smin(d, ellipsoid(P, [s * .027, 1.615, .070], [.0135, .0085, .0095]), .005)
        d = smin(d, ellipsoid(P, [s * .071, 1.603, -.012], [.0085, .025, .016]), .006)
    for s in (-1, 1):
        d = smin(d, ellipsoid(P, [s * .0055, 1.5678, .0750], [.0125, .0046, .0082]), .004)
    d = smin(d, ellipsoid(P, [0, 1.5585, .0732], [.0155, .0060, .0090]), .004)
    return d

def hair(P):
    cap = ellipsoid(P, [0, 1.646, -.018], [.080, .091, .099])
    face = ellipsoid(P, [0, 1.585, .078], [.069, .106, .078])
    d = -smin(-cap, face, .012)
    y, z = P[..., 1], P[..., 2]
    hairline = np.where(z > -.035, 1.612 - y, 1.572 - y)
    d = np.maximum(d, hairline)
    d = smin(d, ellipsoid(P, [0, 1.700, -.092], [.038, .034, .036]), .016)
    d = smin(d, cone(P, [0, 1.702, -.105], [0, 1.645, -.150], .028, .027), .014)
    d = smin(d, cone(P, [0, 1.645, -.150], [0, 1.540, -.126], .027, .006), .014)
    return d

def build_head():
    fn = lambda P: np.minimum(head_skin(P), hair(P))
    V, F, N = mesh(fn, [-.10, 1.475, -.19], [.10, 1.755, .11], .0022, smooth_iter=4)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]; ax = np.abs(x)
    col = np.tile(SKIN, (len(V), 1))
    mix = lambda w, c: col + (A(c) - col) * w[:, None]
    blush = np.exp(-(((ax - .038) / .016) ** 2 + ((y - 1.590) / .012) ** 2)) * (z > .03)
    col = mix(blush * .35, [.86, .47, .43])
    front = z > .060
    u = np.clip(1 - (x / .019) ** 2, 0, 1)
    top = 1.5642 + .0070 * u - .0018 * np.exp(-(x / .0035) ** 2)
    low = 1.5636 - .0088 * u
    lips = smooth(-.0012, .0008, np.minimum(top - y, y - low)) * (ax < .019) * front
    col = mix(lips * .9, [.72, .36, .36])
    col = mix(lips * np.exp(-(((x) / .008) ** 2 + ((y - 1.5590) / .0025) ** 2)) * .45, [.86, .54, .52])
    col = mix((1 - smooth(.0006, .0016, np.abs(y - 1.5640 + .0008 * (x / .019) ** 2))) * (ax < .018) * front * .7, [.42, .17, .18])
    ex = ax - .027
    eye = (1 - smooth(.85, 1.1, np.sqrt((ex / .0118) ** 2 + ((y - 1.6148) / .0052) ** 2))) * (z > .064)
    col = mix(eye * .97, [.84, .80, .78])
    ir = np.hypot(ex, y - 1.6150)
    col = mix(eye * (1 - smooth(.0040, .0052, ir)), [.31, .19, .11])
    col = mix(eye * (1 - smooth(.0015, .0026, ir)), [.04, .025, .02])
    col = mix(eye * (1 - smooth(.0007, .0016, np.hypot(x - np.sign(x) * .027 - .0014, y - 1.6166))), [.97, .97, .98])
    arc = np.sqrt(np.clip(1 - (ex / .0135) ** 2, 0, 1))
    side = (np.abs(ex) < .0135) * (z > .060)
    col = mix((1 - smooth(.0007, .0019, np.abs(y - (1.6148 + .0052 * arc)))) * side * .9, [.12, .07, .06])
    col = mix((1 - smooth(.0008, .0022, np.abs(y - (1.6170 + .0075 * arc)))) * side * .35, [.55, .34, .30])
    col = mix((1 - smooth(.0005, .0014, np.abs(y - (1.6146 - .0052 * arc)))) * side * .4, [.42, .24, .20])
    brow = np.abs(y - (1.6340 - 6.0 * (ax - .031) ** 2))
    hairs = .72 + .28 * np.sin(x * 2600 + y * 1400)
    col = mix((1 - smooth(.0010, .0036, brow)) * smooth(.008, .016, ax) * (1 - smooth(.040, .050, ax)) * (z > .05) * .8 * hairs, [.27, .16, .10])
    col = col * (1 + .022 * np.sin(x * 910 + y * 530) * np.sin(y * 870 - z * 690))[:, None]
    hr = hair(V) < head_skin(V) + .0012
    a = np.arctan2(x, z - .02)
    strand = .5 + .3 * np.sin(a * 46 + y * 90) + .2 * np.sin(a * 103 - y * 41)
    col = np.where(hr[:, None], A([.175, .095, .062]) + strand[:, None] * A([.055, .034, .022]), col)
    tie = (np.abs(np.linalg.norm(V - A([0, 1.695, -.108]), axis=1) - .030) < .006) & hr
    col = np.where(tie[:, None], A([.31, .89, .76]), col)
    return V, F, N, col

exec(open(os.path.join(HERE, 'bake_extra.py')).read())
exec(open(os.path.join(HERE, 'mh_body.py'), encoding='utf-8').read())
exec(open(os.path.join(HERE, 'stl_body.py'), encoding='utf-8').read())

# ------------------------------------------------------------------ write
def main():
    out = {}; blobs = []; offset = 0
    def add(mesh_name, key, arr):
        nonlocal offset
        raw = np.ascontiguousarray(arr).tobytes(); pad = (-len(raw)) % 4
        out[mesh_name][key] = [offset, int(arr.size), arr.dtype.str[1:]]; blobs.append(raw + b'\0' * pad); offset += len(raw) + pad
    def common(name, V, F, N, col):
        assert len(V) < 65536, (name, len(V))
        out[name] = {}
        add(name, 'pos', np.round(V * 1e4).astype('<i2')); add(name, 'nor', np.round(N * 127).astype('i1'))
        add(name, 'col', np.round(np.clip(col, 0, 1) * 255).astype('u1')); add(name, 'idx', F.astype('<u2').ravel())
        print(f'{name}: {len(V)} vertices, {len(F)} triangles')

    V, F, N, label, bi, bw = build_body()
    mus, fib = muscle_map(V, N, label)
    cloth, ctype, trim = clothing(V, N, label)
    tone = np.sin(V[:, 0] * 47 + V[:, 1] * 31) * np.sin(V[:, 1] * 53 - V[:, 2] * 61)
    col = SKIN + tone[:, None] * A([.010, .006, .004])
    common('body', V, F, N, col)
    add('body', 'mus', mus)
    add('body', 'ext', np.round(np.stack([fib * 1000, cloth * 1e4, ctype * 1000, trim * 1e4], 1)).astype('<i2'))
    add('body', 'bi', bi); add('body', 'bw', bw)
    y, z = V[:, 1], V[:, 2]
    breath = smooth(1.13, 1.23, y) * (1 - smooth(1.28, 1.37, y)) * (label == 0) * (np.abs(V[:, 0]) < .17)
    add('body', 'swell', np.round(breath * 255).astype('u1'))

    V, F, N, col = build_head()
    common('head', V, F, N, col)
    hr = build_head.hair
    add('head', 'ext', np.round(np.stack([V[:, 0] * 0, np.where(hr, 300, -300), V[:, 0] * 0 + 2000, V[:, 0] * 0 - 500], 1)).astype('<i2'))

    for name, builder in (('hand', build_hand), ('foot', build_foot), ('handB', build_hand_bones), ('footB', build_foot_bones), ('skel', build_skeleton)):
        V, F, N, col, bi, bw = builder()
        common(name, V, F, N, col)
        add(name, 'bi', bi); add(name, 'bw', bw)

    head = json.dumps(out).encode(); head += b' ' * ((-len(head)) % 4)
    path = os.path.join(HERE, '..', 'assets', 'figure.bin')
    with open(path, 'wb') as f:
        f.write(struct.pack('<I', len(head))); f.write(head); f.write(b''.join(blobs))
    print('wrote', os.path.normpath(path), os.path.getsize(path), 'bytes')

if __name__ == '__main__':
    main()
