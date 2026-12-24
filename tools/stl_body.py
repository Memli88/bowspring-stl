# Body + head from female_yoga_pose.stl (decimated in stl_mesh.npz), un-posed onto the app's bind pose. exec'd by bake_figure.py
from scipy.spatial.transform import Rotation as Rot
_M = np.load(os.path.join(HERE, 'stl_mesh.npz'))
_old = build_body()[0], build_head()[0]          # depth centre line of the previous body
def _mid(V, y, half, hw):
    out = []
    for t in y:
        s = V[(np.abs(V[:, 1] - t) < hw) & (np.abs(V[:, 0]) < half), 2]
        out.append((s.min() + s.max()) / 2)
    return A(out)
_K = .0072
_ys = A([0, 14, 74, 82, 140]); _yt = A([.81, .914, 1.364, 1.364 + 8 * .0142, 1.477 + 58 * _K])
_yt[3] = 1.477
_sy = np.arange(18, 79, 4.); _sc = _mid(_M['bv'], _sy, 5, 2); _sy = np.r_[_sy, 84, 140]; _sc = np.r_[_sc, 21, 21]
_ty = np.linspace(.93, 1.44, 27); _tc = _mid(np.concatenate(_old), _ty, .04, .012)
_ty = np.r_[_ty, 1.477, 1.8]; _tc = np.r_[_tc, -.010, -.010]
def _torso(P):
    y = np.interp(P[:, 1], _ys, _yt)
    kx = np.interp(P[:, 1], [14, 55, 74, 82], [.0082, .0075, .0092, _K])
    kz = np.interp(P[:, 1], [74, 82], [.0073, _K])
    return np.stack([P[:, 0] * kx, y, (P[:, 2] - np.interp(P[:, 1], _sy, _sc)) * kz + np.interp(y, _ty, _tc)], 1)
SRC = {'R': dict(sh=(-17, 73, 9), el=(-27.5, 104, 13), wr=(-4, 131, 22), hp=(-10, 14, 14), kn=(-62, 12, 17), an=(-109, 8, 13), ant=(0, 0, 1)),
       'L': dict(sh=(17, 73, 9), el=(27.5, 104, 13), wr=(4, 131, 22), hp=(10, 14, 14), kn=(58, 19, 9), an=(100, 11, 10), ant=(0, 1, 0))}
def _minrot(u, v):
    x = np.cross(u, v); n = np.linalg.norm(x)
    return Rot.from_rotvec(x / max(n, 1e-9) * np.arctan2(n, u @ v))
def _frame(d, a):
    a = norm(a - d * (a @ d)); return np.stack([d, a, np.cross(d, a)], 1)
def _seg(P, pts, r):
    best = np.full(len(P), 1e9)
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = A(a), A(b); ab = b - a; t = np.clip((P - a) @ ab / (ab @ ab), 0, 1)
        best = np.minimum(best, np.linalg.norm(P - a - t[:, None] * ab, axis=1))
    return best - r

def build_body():
    V = _M['bv'].astype(float); F = _M['bf'].astype(int); adj = adjacency(len(V), F)
    names = ['torso', 'thR', 'thL', 'uaR', 'uaL']
    D = [_seg(V, [(0, 16, 13), (0, 35, 25), (0, 55, 22), (0, 70, 11), (0, 84, 15)], 15)]
    for s in 'RL':
        q = SRC[s]; D.append(_seg(V, [q['hp'], q['kn'], q['an'], np.add(q['an'], (30 if s == 'L' else -30, -4, 0))], 9))
    for s in 'RL':
        q = SRC[s]; D.append(_seg(V, [q['sh'], q['el'], q['wr'], np.add(q['wr'], (0, 18, 3))], 5))
    lab = np.argmin(D, 0)
    S = np.eye(len(names))[lab]
    for _ in range(45): S = .3 * S + .7 * (adj @ S)
    for i, sx in ((1, -1), (2, 1), (3, -1), (4, 1)):        # never blend left with right
        S[:, i] *= smooth(-4, 4, V[:, 0] * sx) if i < 3 else (V[:, 0] * sx > 0)
    out = _torso(V); cut = V[:, 1] > 128
    for i, name in enumerate(names[1:], 1):
        side = name[-1]; q = SRC[side]; arm = name.startswith('ua')
        a, b, c = (A(q[k]) for k in (('sh', 'el', 'wr') if arm else ('hp', 'kn', 'an')))
        T = [A(J[side][k]) for k in (('sh', 'elbow', 'wrist') if arm else ('hip', 'knee', 'ankle'))]
        d1, d2 = norm(b - a), norm(c - b); e1, e2 = norm(T[1] - T[0]), norm(T[2] - T[1])
        R = _minrot(d1, e1) if arm else Rot.from_matrix(_frame(e1, A([0, 0, 1.])) @ _frame(d1, A(q['ant'])).T)
        hinge = _minrot(d2, norm(R.inv().apply(e2)))
        kr = .0078 if arm else .0076
        low = smooth(-5, 5, (V - b) @ norm(d1 + d2))     # 0 = upper bone, 1 = lower bone
        def bone(P, o, d, length):
            p = P - o; t = p @ d
            return (p - np.outer(t, d)) * kr + np.outer(t * length, d)
        up = bone(V, a, d1, np.linalg.norm(T[1] - T[0]) / np.linalg.norm(b - a))
        dn = bone(V, b, d2, np.linalg.norm(T[2] - T[1]) / np.linalg.norm(c - b))
        dn = up * 0 + d1 * np.linalg.norm(T[1] - T[0]) + Rot.from_rotvec(low[:, None] * hinge.as_rotvec()).apply(dn)
        limb = up * (1 - low[:, None]) + dn * low[:, None]
        m = S[:, i] > .002
        w = smooth(.08, .92, S[m, i])[:, None]
        o = (out[m] - T[0]) * (1 - w) + limb[m] * w
        out[m] = T[0] + Rot.from_rotvec(w * R.as_rotvec()).apply(o)
        cut |= (lab == i) & ((V - c) @ d2 > (0 if arm else -1))
    for s in 'RL':
        e, wr = A(J[s]['elbow']), A(J[s]['wrist']); cut |= ((out - wr) @ norm(wr - e) > .004) & (out[:, 0] * wr[0] > .2)
    keep = ~cut[F].any(1) & ((np.linalg.norm(out[F] - out[np.roll(F, 1, 1)], axis=2).max(1) < .04) | (np.abs(out[F, 0]).min(1) < .45))
    V2, F2, L = _part(out, F, lab, keep)
    adj = adjacency(len(V2), F2)
    joint = np.zeros(len(V2), bool)
    for s in 'RL':
        for k, r in (('sh', .09), ('hip', .11)): joint |= np.linalg.norm(V2 - A(J[s][k]), axis=1) < r
    for _ in range(6): V2[joint] += .5 * (adj @ V2 - V2)[joint]
    from scipy.spatial import cKDTree
    y = V2[:, 1]                                         # the split pose folds the groin: borrow the previous pelvis surface there
    w = smooth(.70, .82, y) * (1 - smooth(.93, 1.01, y)) * (np.abs(V2[:, 0]) < .25)
    V2 += w[:, None] * (_old[0][cKDTree(_old[0]).query(V2)[1]] - V2)
    for s in 'RL':                                       # same for the shoulders, bunched by the raised arms
        u = 1 - smooth(.12, .20, np.linalg.norm(V2 - A(J[s]['sh']), axis=1))
        V2 += u[:, None] * (_old[0][cKDTree(_old[0]).query(V2)[1]] - V2); w = np.maximum(w, u)
    for _ in range(16): V2 += .6 * np.minimum(1, 2 * w)[:, None] * (adj @ V2 - V2)
    for sx in (-1, 1):                                   # sports wear is painted on: smooth what it hides
        m = (V2[:, 0] * sx > .03) & (V2[:, 1] > 1.15) & (V2[:, 1] < 1.32)
        tip = V2[np.where(m)[0][np.argmax(V2[m, 2])]]; near = np.linalg.norm(V2 - tip, axis=1) < .022
        for _ in range(25): V2[near] = (adj @ V2)[near]
    label = np.where(V2[:, 1] > 1.40, 1, 0)
    for li, i in ((2, 1), (3, 2), (4, 3), (5, 4)): label[L == i] = li
    return _weigh(V2, F2, _normals(V2, F2), label)

def build_head():
    P = _M['hv'].astype(float); F = _M['hf'].astype(int); x, y, z = P.T; ax = np.abs(x)
    V = np.stack([x * _K, 1.477 + (y - 82) * _K, (z - 21) * _K - .010], 1)
    col = np.tile(SKIN, (len(V), 1))
    def paint(w, c):
        col[:] += (A(c) - col) * np.clip(w, 0, 1)[:, None]
    g = lambda cx, cy, rx, ry: np.exp(-(((ax - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) ** 2)
    front = z > 28
    paint(g(0, 90.4, 2.7, 1.15) * front * .85, [.70, .34, .36])
    paint(np.exp(-((y - (102.4 - .06 * (ax - 4.5) ** 2)) / .55) ** 2) * ((ax > 1.6) & (ax < 7.6)) * front * .8, [.24, .14, .09])
    paint(g(4.3, 99.6, 1.6, .7) * front * .8, [.88, .84, .82])
    paint(g(4.3, 99.6, .7, .7) * front, [.22, .13, .08])
    line = np.interp(z, [6, 14, 19, 25, 31, 35], [89, 93, 101, 105, 108.5, 109.5])
    ear = (ax > 8.5) & (y < 101.5) & (z > 14) & (z < 26)
    hr = ((y > line) & ~ear) | ((z < 7.5) & (y > 87) & (y < 104))
    a = np.arctan2(x, z - 21); strand = .5 + .3 * np.sin(a * 46 + y * .65) + .2 * np.sin(a * 103 - y * .3)
    col[hr] = A([.175, .095, .062]) + strand[hr, None] * A([.055, .034, .022])
    build_head.hair = hr
    return V, F, _normals(V, F), col
