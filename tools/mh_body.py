# MakeHuman (CC0) athletic female, retargeted onto the app's bind pose. exec'd by bake_figure.py
import gzip
MH = os.path.join(HERE, 'mh')
def _load():
    V, F, g = [], {}, None
    for l in open(os.path.join(MH, 'base.obj')):
        p = l.split()
        if not p: continue
        if p[0] == 'v': V.append([float(t) for t in p[1:4]])
        elif p[0] == 'g': g = p[1]
        elif p[0] == 'f':
            f = [int(t.split('/')[0]) - 1 for t in p[1:]]
            F.setdefault(g, []).extend([f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1))
    V = A(V)
    for name, k in (('universal-female-young-maxmuscle-averageweight', .6), ('universal-female-young-averagemuscle-averageweight', .4),
                    ('caucasian-female-young', 1.0), ('female-young-averagemuscle-averageweight-idealproportions', .8)):
        for l in gzip.open(os.path.join(MH, name + '.target.gz'), 'rt'):
            p = l.split()
            if len(p) == 4 and p[0].isdigit(): V[int(p[0])] += k * A([float(t) for t in p[1:]])
    return V, F

def _subdivide(V, F, W):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    U, inv = np.unique(E, axis=0, return_inverse=True); m = inv.reshape(3, -1).T + len(V)
    V2 = np.concatenate([V, (V[U[:, 0]] + V[U[:, 1]]) / 2]); W2 = np.concatenate([W, (W[U[:, 0]] + W[U[:, 1]]) / 2])
    a, b, c = F.T; ab, bc, ca = m.T
    F2 = np.concatenate([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
    adj = adjacency(len(V2), F2)
    for lam in (.45, -.47): V2 = V2 + lam * (adj @ V2 - V2)      # Taubin smoothing keeps the volume
    return V2, F2, W2

def _normals(V, F):
    f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], f)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]

def _part(V, F, W, keep):
    F = F[keep]; used = np.unique(F); r = np.zeros(len(V), int); r[used] = np.arange(len(used))
    return V[used], r[F], W[used]

V0, FG = _load()
J0 = lambda n: V0[np.unique(A(FG['joint-' + n]).astype(int))].mean(0)
WJ = json.load(open(os.path.join(MH, 'weights.game_engine.json')))['weights']
SEG = ['torso', 'head', 'uaR', 'faR', 'uaL', 'faL', 'thR', 'snR', 'thL', 'snL']
def _seg(b):
    s = 'R' if b.endswith('_r') else 'L'
    for keys, n in ((('upperarm',), 'ua'), (('lowerarm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'), 'fa'), (('thigh',), 'th'), (('calf', 'foot', 'ball'), 'sn')):
        if b.startswith(keys): return n + s
    return 'head' if b == 'head' else 'torso'
W0 = np.zeros((len(V0), len(SEG)))
for b, l in WJ.items():
    for i, w in l: W0[i, SEG.index(_seg(b))] += w
for side in 'lr':   # eyeballs follow the head
    W0[np.unique(A(FG[f'helper-{side}-eye']).astype(int)), 1] = 1
W0[W0.sum(1) == 0, 0] = 1; W0 /= W0.sum(1, keepdims=True)

top = V0[np.unique(A(FG['body']).astype(int)), 1].max()
sides = (('R', 'r'), ('L', 'l'))
hipY = J0('r-upper-leg')[1]; shY = J0('r-shoulder')[1]; nkY = J0('neck')[1]
ourHip, ourSh = J['R']['hip'][1], J['R']['sh'][1]
k = (ourSh - ourHip) / (shY - hipY)
def _place(P):     # torso: height follows our hips, shoulders and neck
    y = np.interp(P[:, 1], [hipY - 1, hipY, shY, nkY, nkY + 1], [ourHip - k, ourHip, ourSh, 1.455, 1.455 + k])
    wid = J['L']['sh'][0] / J0('l-shoulder')[0]
    return np.stack([P[:, 0] * np.interp(P[:, 1], [hipY, shY], [k * 1.02, wid]), y, (P[:, 2] - J0('r-shoulder')[2]) * k + J['R']['sh'][2]], 1)
def _bone(P, a, b, a2, b2):
    u, v = norm(b - a), norm(b2 - a2); c = u @ v; x = np.cross(u, v)
    K = A([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]); R = np.eye(3) + K + K @ K / (1 + c)
    q = P - a; t = q @ u
    return a2 + (q - np.outer(t, u)) @ R.T * k + np.outer(t * np.linalg.norm(b2 - a2) / np.linalg.norm(b - a), v)

def _retarget(P, W):
    T = [_place(P)]
    hk = (1.722 - 1.552) / (top - J0('mouth')[1] + .42)
    headC = A([0, top, J0('head')[2] + .25])
    T.append((P - headC) * hk + A([0, 1.722, -.010]))
    B_ = {}
    for S, s in sides:
        j = J[S]; sh, el, wr = A(j['sh']), A(j['elbow']), A(j['wrist']); hp, kn, an = A(j['hip']), A(j['knee']), A(j['ankle'])
        msh, mel, mwr = J0(s + '-shoulder'), J0(s + '-elbow'), J0(s + '-hand'); mhp, mkn, man = J0(s + '-upper-leg'), J0(s + '-knee'), J0(s + '-ankle')
        B_['ua' + S] = _bone(P, msh, mel, sh, el); B_['fa' + S] = _bone(P, mel, mwr, el, wr)
        B_['th' + S] = _bone(P, mhp, mkn, hp, kn); B_['sn' + S] = _bone(P, mkn, man, kn, an)
    T += [B_[n] for n in SEG[2:]]
    return (np.stack(T, 1) * W[:, :, None]).sum(1)

P0 = _retarget(V0, W0)
ids = lambda n: np.unique(A(FG[n]).astype(int))
EYES = [P0[ids(f'helper-{s}-eye')].mean(0) for s in 'lr']
MOUTH = EYES[0] - A([0, .0565, 0])     # lip line below the eyes

_sdf_weights = build_body
def build_body():
    V, F, W = _part(P0, A(FG['body']).astype(int), W0, slice(None))
    # cut at wrists and ankles: the app's articulated hands and feet continue from there
    bad = np.zeros(len(V), bool)
    for S, _ in sides:
        for a, b, segs in ((J[S]['elbow'], J[S]['wrist'], ('fa' + S,)), (J[S]['knee'], J[S]['ankle'], ('sn' + S,))):
            a, b = A(a), A(b); d = norm(b - a)
            bad |= (W[:, [SEG.index(s) for s in segs]].sum(1) > .5) & ((V - b) @ d > .006)
    V, F, W = _part(V, F, W, ~bad[F].any(1) & (W[F, 1] < .9).any(1))
    V, F, W = _subdivide(V, F, W)
    adj = adjacency(len(V), F)
    for sx in (-1, 1):      # sports wear is painted on the skin, so smooth what a garment would hide
        m = (V[:, 0] * sx > .03) & (V[:, 1] > 1.17) & (V[:, 1] < 1.31)
        tip = V[np.where(m)[0][np.argmax(V[m, 2])]]; near = np.linalg.norm(V - tip, axis=1) < .024
        for _ in range(40): V[near] = (adj @ V)[near]
    near = (np.abs(V[:, 0]) < .035) & (V[:, 1] < .93) & (V[:, 1] > .80) & (V[:, 2] > 0)
    for _ in range(25): V[near] = (adj @ V)[near]
    arms = W[:, 2:6]; legs = W[:, 6:10]
    label = np.where(V[:, 1] > 1.40, 1, 0)
    for li, cols in ((2, legs[:, :2]), (3, legs[:, 2:]), (4, arms[:, :2]), (5, arms[:, 2:])):
        label[cols.sum(1) > .5] = li
    return _weigh(V, F, _normals(V, F), label)

def build_head():
    parts = []
    for n, times in (('body', 1), ('helper-l-eye', 2), ('helper-r-eye', 2)):
        faces = A(FG[n]).astype(int)
        v, f, w = _part(P0, faces, W0, (W0[faces, 1] > .3).all(1))
        for _ in range(times): v, f, w = _subdivide(v, f, w)
        parts.append((v, f))
    off = np.cumsum([0] + [len(v) for v, _ in parts])
    V = np.concatenate([v for v, _ in parts]); F = np.concatenate([f + o for (_, f), o in zip(parts, off)])
    isEye = np.arange(len(V)) >= off[1]
    x, y, z = V.T; skinv = ~isEye & (z > EYES[0][2] - .03)     # close the parted lips and add a faint smile
    shut = .0030 * np.exp(-(x / .019) ** 2 - ((y - MOUTH[1] + .006) / .011) ** 2) * (y < MOUTH[1]) * skinv
    smile = .0022 * np.exp(-((np.abs(x) - .021) / .008) ** 2 - ((y - MOUTH[1]) / .009) ** 2) * skinv
    V[:, 1] += shut + smile
    x, y, z = V.T; ax = np.abs(x)
    col = np.tile(SKIN, (len(V), 1))
    mix = lambda w, c: col + (A(c) - col) * w[:, None]
    g = lambda cx, cy, rx, ry: np.exp(-(((ax - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))
    ey, ez = EYES[0][1], EYES[0][2]; ex = abs(EYES[0][0]); front = z > ez - .012
    col = mix(g(.040, ey - .028, .017, .013) * front * .3, [.86, .47, .43])
    lip = smooth(.75, 1.15, 1 - np.sqrt((x / .021) ** 2 + ((y - MOUTH[1]) / .0085) ** 2) + .95) * (z > ez - .006)
    col = mix(lip * .85, [.72, .37, .37])
    brow = np.exp(-((y - (ey + .0205 - 6 * (ax - .033) ** 2)) / .0027) ** 2) * smooth(.008, .017, ax) * (1 - smooth(.046, .056, ax))
    col = mix(brow * front * .85, [.27, .16, .10])
    e = np.sqrt(((ax - ex) / .0135) ** 2 + ((y - ey) / .0062) ** 2)
    col = mix((1 - smooth(.08, .34, np.abs(e - 1))) * (y > ey) * front * ~isEye * .85, [.13, .08, .07])
    col = mix((1 - smooth(.0008, .0022, np.abs(y - MOUTH[1]))) * (np.abs(x) < .019) * (z > ez - .025) * .85, [.36, .15, .16])
    for c in EYES:
        d = V - c; ball = isEye & (np.linalg.norm(d, axis=1) < .025); rr = np.hypot(d[:, 0], d[:, 1])
        col[ball] = [.86, .83, .81]; col[ball & (rr < .0058) & (d[:, 2] > 0)] = [.32, .20, .12]; col[ball & (rr < .0026) & (d[:, 2] > 0)] = [.04, .025, .02]
    hairV, hairF, _ = mesh(lambda P: np.maximum(hair(P), -ellipsoid(P, [0, 1.590, .078], [.0735, .097, .115])), [-.10, 1.475, -.19], [.10, 1.755, .11], .0030, smooth_iter=3)
    a = np.arctan2(hairV[:, 0], hairV[:, 2] - .02); strand = .5 + .3 * np.sin(a * 46 + hairV[:, 1] * 90) + .2 * np.sin(a * 103 - hairV[:, 1] * 41)
    hcol = A([.175, .095, .062]) + strand[:, None] * A([.055, .034, .022])
    F = np.concatenate([F, hairF + len(V)])
    n0 = len(V); V = np.concatenate([V, hairV]); col = np.concatenate([col, hcol])
    build_head.hair = np.arange(len(V)) >= n0
    return V, F, _normals(V, F), col

