// Pose data (numeric). Right-lead authoring; left variants are mirrored automatically.
// Conventions: Y up, mat along Z, figure faces +Z when standing, figure's RIGHT = -X.
// Euler: Ry(yaw)Rx(pitch)Rz(roll). pitch>0 = torso tips forward (flexion). Spine angles: pitch(+flex/-ext), roll(+ right), yaw(+ left).
import { V, Q, D2R } from './math.js';
import { solve, fitPelvis, mirrorPose, clone, DIM, ARM } from './skeleton.js';
import { SHAPES } from './hand.js';

export const MUSCLE_IDS = ['gmax', 'gmed', 'quad', 'ham', 'add', 'calf', 'tib', 'foot', 'erec', 'mult', 'obl', 'serr', 'lat', 'trap', 'pec', 'delt', 'tri', 'bic', 'fore', 'cuff', 'rect', 'tva', 'pelv', 'diaph'];
export const UNPAIRED = ['rect', 'tva', 'pelv', 'diaph'];

const eu = (yaw, pitch, roll) => Q.eul(yaw, pitch, roll);
const comp = (...ops) => { let q = [0, 0, 0, 1]; for (const [a, d] of ops) q = Q.mul(q, Q.axis(a === 'x' ? [1, 0, 0] : a === 'y' ? [0, 1, 0] : [0, 0, 1], d * D2R)); return q; };
export const SP = (o = {}) => {
  const { lum = 0, thor = 0, neck = 0, head = 0, lr = 0, tr = 0, nr = 0, hr = 0, ly = 0, ty = 0, ny = 0, hy = 0 } = o;
  return [lum / 2, lr / 2, ly / 2, lum / 2, lr / 2, ly / 2, thor / 2, tr / 2, ty / 2, thor / 2, tr / 2, ty / 2, neck, nr, ny, head, hr, hy];
};
const GIRDLE = [.010, .014];   // collar blades: broad and lifted
const hand = (k, o) => ({ g: 1, p: [0, 0, 0], o: [0, 0, 0], dir: [0, -1, 0], cf: 0, ext: .996, pole: [k === 'R' ? -.6 : .6, 0, -.8], palm: [0, 0, 1], wr: 0, sh: (o && o.g === 0 ? SHAPES.seed : SHAPES.dome).slice(), lift: 0, ...o });
// free arm described by upper-arm and forearm directions for the RIGHT side as [outward, up, forward] in the ribcage frame
const arm = (ua, fa, o = {}) => {
  const u = V.norm([-ua[0], ua[1], ua[2]]), f = V.norm([-fa[0], fa[1], fa[2]]), w = V.madd(V.scale(u, DIM.ua), f, DIM.fa), d = V.norm(w);
  let pole = V.sub(u, V.scale(d, V.dot(u, d))); pole = V.len(pole) < .02 ? [0, -.3, -1] : V.norm(pole);
  const palm = o.palm || [0, 0, 1];
  return { g: 0, cf: 1, dir: d, ext: Math.min(.996, V.len(w) / ARM), pole, wr: 0, ...o, palm: [-palm[0], palm[1], palm[2]] };
};
const soft = () => SHAPES.soft.slice(), rest = () => SHAPES.rest.slice(), globe = () => SHAPES.globe.slice();
const foot = (k, o) => ({ g: 1, p: [0, 0, 0], o: [0, 0, 0], dir: [0, -1, 0], cf: 0, ext: .9, pole: [k === 'R' ? -.2 : .2, 0, 1], pf: 0, te: 0, lift: 0, ...o });
const HERO = { lum: -14, thor: -8, neck: -6, head: -6 };
const mir = (v) => [-v[0], v[1], v[2]];

// RAW poses: only the RIGHT-lead (or symmetric) version is authored.
const RAW = {
  seedKata: {
    sym: true, pel: [0, .52, -.15], q: eu(0, 92, 0), sp: SP({ ...HERO, neck: -8 }),
    RH: { p: [-.16, 0, .33], pole: [-.7, 0, -.5] },
    RF: { p: [-.10, 0, -.60], o: [0, 80, 0], pole: [-.15, -.3, 1] },
  },
  crouchingCat: {
    sym: true, pel: [0, .74, -.30], q: eu(0, 120, 0), sp: SP(HERO),
    RH: { p: [-.17, 0, .42], pole: [-.6, .2, -.7] },
    RF: { p: [-.12, 0, -.47], o: [0, 50, 0], pole: [-.25, .1, 1] },
  },
  catWave: {
    sym: true, pel: [0, .56, -.14], q: eu(0, 98, 0), sp: SP({ ...HERO, lum: -16 }),
    RH: { p: [-.16, 0, .40], pole: [-.7, 0, -.5] },
    RF: { p: [-.12, 0, -.47], o: [0, 50, 0], pole: [-.25, .1, 1] },
  },
  wristPrep: {
    sym: true, pel: [0, .50, 0], q: eu(0, 0, 0), sp: SP({ lum: -14, thor: -8, neck: -4, head: -4 }),
    RH: arm([.10, -.90, .42], [-.02, .10, 1], { palm: [0, -1, 0], sh: soft() }),
    RF: { p: [-.10, 0, -.40], o: [0, 80, 0], pole: [-.05, -.3, 1] },
  },
  levelOne: {
    sym: true, pel: [0, .50, 0], q: eu(0, 0, 0), sp: SP({ lum: -14, thor: -10, neck: -6, head: -6 }),
    RH: arm([.06, .03, 1], [.06, .03, 1], { palm: [-1, 0, 0], sh: SHAPES.seed.slice() }),
    RF: { p: [-.10, 0, -.40], o: [0, 80, 0], pole: [-.05, -.3, 1] },
  },
  serviceArms: {
    sym: true, pel: [0, .50, 0], q: eu(0, 0, 0), sp: SP({ lum: -14, thor: -8, neck: -4, head: -4 }),
    RH: arm([.20, -.80, .57], [.04, .55, .83], { palm: [0, 1, 0], wr: 8, sh: rest() }),
    RF: { p: [-.10, 0, -.40], o: [0, 80, 0], pole: [-.05, -.3, 1] },
  },
  ecstasyArms: {
    sym: true, pel: [0, .50, 0], q: eu(0, 0, 0), sp: SP({ lum: -14, thor: -12, neck: -6, head: -8 }), wing: [.012, .022],
    RH: arm([.02, .70, .71], [-.20, .02, -.98], { palm: [-1, 0, 0], wr: -28, sh: SHAPES.seed.slice() }),
    RF: { p: [-.10, 0, -.40], o: [0, 80, 0], pole: [-.05, -.3, 1] },
  },
  globeHands: {
    sym: true, pel: [0, .50, 0], q: eu(0, 0, 0), sp: SP({ lum: -14, thor: -10, neck: -4, head: -4 }),
    RH: arm([.55, -.22, .75], [-.85, .02, .75], { palm: [0, -.5, -.87], sh: globe() }),
    RF: { p: [-.10, 0, -.40], o: [0, 80, 0], pole: [-.05, -.3, 1] },
  },
  springStep: {
    pel: [-.02, .40, -.06], q: eu(0, 78, 0), sp: SP({ ...HERO, neck: -8 }),
    RH: { p: [-.17, 0, .34], pole: [-.7, 0, -.5] },
    LH: { p: [.17, 0, .34], pole: [.7, 0, -.5] },
    RF: { p: [-.34, 0, .30], o: [-18, 0, 0], pole: [-.6, .2, .8] },
    LF: { p: [.10, 0, -.62], o: [0, 62, 0], pole: [0, -.3, 1] },
  },
  lowBowLunge: {
    pel: [0, .50, -.05], q: eu(0, 22, 0), sp: SP({ lum: -16, thor: -8, neck: -2, head: -2 }),
    RH: { g: 0, dir: [-.12, .15, .98], ext: .72, pole: [-.1, -1, -.1], palm: [0, 1, 0], wr: 6 },
    LH: { g: 0, dir: [.12, .15, .98], ext: .72, pole: [.1, -1, -.1], palm: [0, 1, 0], wr: 6 },
    RF: { p: [-.12, 0, .42], pole: [-.2, 0, 1] },
    LF: { p: [.10, 0, -.52], o: [0, 64, 0], pole: [.1, -.3, 1] },
  },
  twistedCatLunge: {
    pel: [-.041, .503, -.073], q: eu(0, 80, 0), sp: SP({ lum: -12, thor: -8, neck: -4, head: -4, ly: -14, ty: -46, ny: -10 }),
    RH: { g: 0, dir: [-.15, 1, .06], ext: .996, pole: [-.3, 0, -1], palm: [0, 0, 1], wr: 0 },
    LH: { p: [.042, 0, .398], pole: [.7, 0, -.5] },
    RF: { p: [-.40, 0, .32], o: [-15, 0, 0], pole: [-.6, .2, .8] },
    LF: { p: [.12, 0, -.60], o: [0, 62, 0], pole: [.1, -.3, 1] },
  },
  risingBow: {
    pel: [0, .62, -.02], q: eu(0, 8, 0), sp: SP({ lum: -16, thor: -10, neck: -4, head: -6 }),
    RH: { g: 0, dir: [-.25, .75, .6], ext: .996, pole: [-.3, 0, -1], palm: [1, 0, 0], wr: 0 },
    LH: { g: 0, dir: [.25, .75, .6], ext: .996, pole: [.3, 0, -1], palm: [-1, 0, 0], wr: 0 },
    RF: { p: [-.12, 0, .46], pole: [-.15, 0, 1] },
    LF: { p: [.10, 0, -.50], o: [0, 70, 0], pole: [.1, -.2, 1] },
  },
  wideStance: {
    pel: [0, .58, 0], q: eu(0, 0, 0), sp: SP({ lum: -14, thor: -8, neck: 0, head: 0 }),
    RH: arm([.80, .02, .60], [-.15, .97, .19]),
    LH: mirrorHand(arm([.80, .02, .60], [-.15, .97, .19])),
    RF: { p: [-.14, 0, .55], pole: [-.1, 0, 1] },
    LF: { p: [.20, 0, -.55], o: [45, 0, 0], pole: [.6, 0, .8] },
  },
  sideBow: {
    pel: [0, .58, 0], q: eu(0, 0, 0), sp: SP({ lum: -8, thor: -4, neck: 0, head: 0, lr: 14, tr: 16 }),
    RH: arm([.24, -.90, .36], [-.02, -.88, .47], { palm: [-1, 0, 0], sh: rest() }),
    LH: { g: 0, dir: [-.45, .85, .05], ext: .996, pole: [.3, 0, -1], palm: [-1, 0, 0], wr: 0 },
    RF: { p: [-.14, 0, .55], pole: [-.1, 0, 1] },
    LF: { p: [.20, 0, -.55], o: [45, 0, 0], pole: [.6, 0, .8] },
  },
  infinityBalance: {
    pel: [-.043, .848, .134], q: eu(0, 126, 0), sp: SP({ lum: -12, thor: -6, neck: -8, head: -8, ly: 8, ty: 36, ny: 10 }),
    RH: { p: [-.191, 0, .546], pole: [-.7, 0, -.5] },
    LH: { g: 0, dir: [.2, 1, 0], ext: .996, pole: [.3, 0, -1], palm: [0, 0, 1], wr: 0 },
    RF: { p: [-.10, 0, .08], pole: [-.15, 0, 1] },
    LF: { g: 0, dir: [.12, .05, -.99], ext: .82, pole: [0, -1, -.2], pf: 35 },
  },
  hopWide: {
    sym: true, pel: [0, .62, -.22], q: eu(0, 118, 0), sp: SP(HERO),
    RH: { p: [-.17, 0, .40], pole: [-.6, .2, -.7] },
    RF: { p: [-.34, 0, -.40], o: [-20, 50, 0], pole: [-1, 0, .4] },
  },
  hopNarrow: {
    sym: true, pel: [0, .78, -.30], q: eu(0, 120, 0), sp: SP(HERO),
    RH: { p: [-.17, 0, .40], pole: [-.6, .2, -.7] },
    RF: { p: [-.07, 0, -.50], o: [0, 50, 0], pole: [.2, 0, 1] },
  },
  sidePlankBow: {
    pel: [0, .534, -.218], q: comp(['y', -90], ['z', -52]), sp: SP({ lum: -4, thor: -2, lr: -12, tr: -14 }),
    LH: { p: [.033, 0, .24], o: [-90, 0, 0], pole: [0, 0, -1] },
    RH: { g: 0, dir: [-.12, .85, .5], ext: .996, pole: [0, 0, -1], palm: [-1, 0, 0], wr: 0 },
    LF: { p: [0, 0, -.881], o: [-90, 0, -90], pole: [-1, 0, 0] },
    RF: { p: [-.12, 0, -.70], o: [-90, 0, 0], pole: [-1, 0, 0] },
  },
  blueMoonPrep: {
    sym: true, pel: [0, .98, .25], q: eu(0, 170, 0), sp: SP({ lum: -12, thor: -6, neck: -6, head: -6 }),
    RH: { p: [-.17, 0, .45], pole: [-.6, .2, -.7] },
    RF: { p: [-.12, 0, .16], o: [0, 75, 0], pole: [-.1, 0, 1] },
  },
  humbleCat: {
    sym: true, pel: [0, .48, -.30], q: eu(0, 128, 0), sp: SP({ lum: -14, thor: -6, neck: 4, head: 6 }),
    RH: { p: [-.18, 0, .58], pole: [-.7, 0, -.5] },
    RF: { p: [-.38, 0, -.60], o: [0, 78, 0], pole: [-1, -.3, .3] },
  },
  gluteBridge: {
    sym: true, pel: [0, .36, 0], q: comp(['y', 180], ['x', -120]), sp: SP({ lum: -8, thor: 6, neck: 10, head: 0 }),
    RH: { p: [.28, 0, -.146], o: [180, 0, 0], pole: [.5, .2, 0], sh: soft() },
    RF: { p: [.10, 0, -.52], o: [180, 0, 0], pole: [0, 1, .3] },
  },
  twistRest: {
    wing: [0, 0], pel: [0, .17, 0], q: comp(['z', -78], ['y', 180], ['x', -90]), sp: SP({ lum: -2, ly: 39, ty: 39 }),
    RH: { g: 0, cf: 1, dir: [-1, -.05, 0], ext: .96, pole: [0, 0, -1], palm: [0, 1, 0], wr: 0, sh: rest() },
    LH: { g: 0, cf: 1, dir: [1, -.05, 0], ext: .96, pole: [0, 0, -1], palm: [0, 1, 0], wr: 0, sh: rest() },
    RF: { g: 0, cf: 1, dir: [0, -.69, .73], ext: .57, pole: [0, 0, 1], pf: 10 },
    LF: { g: 0, cf: 1, dir: [0, -.69, .73], ext: .57, pole: [0, 0, 1], pf: 10 },
  },
  savasana: {
    wing: [0, 0], sym: true, pel: [0, .10, 0], q: eu(180, -90, 0), sp: SP({ lum: -4, thor: 2 }),
    RH: { p: [.266, 0, -.072], o: [180, 0, 180], pole: [.5, .2, 0], sh: rest() },
    RF: { p: [.13, 0, -.78], o: [180, -62, 0], pole: [0, 1, 0] },
  },

  // ========== NEW ADVANCED POWER FLOW POSES ==========
  // Bowspring Warrior 1 (right lead)
  warrior1: {
    pel: [-.04, .52, -.08], q: eu(0, 12, 0), sp: SP({ lum: -16, thor: -12, neck: -6, head: -6 }),
    RH: arm([.05, .85, .52], [-.18, .15, -.97], { palm: [-1, 0, 0], wr: -18, sh: SHAPES.seed.slice() }),
    LH: arm([-.05, .85, .52], [.18, .15, -.97], { palm: [1, 0, 0], wr: -18, sh: SHAPES.seed.slice() }),
    RF: { p: [-.18, 0, .48], o: [-8, 8, 0], pole: [-.25, .1, 1] },
    LF: { p: [.14, 0, -.58], o: [0, 68, 0], pole: [.15, -.25, 1] },
  },
  // Bowspring Warrior 2 (right lead)
  warrior2: {
    pel: [0, .55, 0], q: eu(0, 0, 0), sp: SP({ lum: -14, thor: -10, neck: -4, head: -4 }),
    RH: arm([.92, .05, .38], [-.12, .98, .12], { palm: [0, 1, 0], wr: 4, sh: SHAPES.seed.slice() }),
    LH: arm([-.92, .05, .38], [.12, .98, .12], { palm: [0, 1, 0], wr: 4, sh: SHAPES.seed.slice() }),
    RF: { p: [-.22, 0, .52], o: [-12, 12, 0], pole: [-.3, .15, .9] },
    LF: { p: [.22, 0, -.52], o: [12, -12, 0], pole: [.3, .15, .9] },
  },
  // Bowspring Warrior 3 (right lead – balancing)
  warrior3: {
    pel: [-.02, .78, .05], q: eu(0, 85, 0), sp: SP({ lum: -14, thor: -10, neck: -8, head: -8 }),
    RH: arm([.08, .15, .98], [.04, .12, .99], { palm: [-1, 0, 0], wr: -10, sh: SHAPES.seed.slice() }),
    LH: arm([-.08, .15, .98], [-.04, .12, .99], { palm: [1, 0, 0], wr: -10, sh: SHAPES.seed.slice() }),
    RF: { p: [-.08, 0, .05], pole: [-.12, 0, 1] },
    LF: { g: 0, dir: [.05, .08, -.99], ext: .92, pole: [0, -1, -.15], pf: 18 },
  },
  // Bowspring Pigeon (right lead)
  pigeon: {
    pel: [-.06, .38, -.12], q: eu(0, 25, 0), sp: SP({ lum: -12, thor: -8, neck: -4, head: -4 }),
    RH: arm([.35, -.25, .90], [-.55, .35, .75], { palm: [0, -.6, -.8], sh: SHAPES.seed.slice() }),
    LH: arm([-.35, -.25, .90], [.55, .35, .75], { palm: [0, -.6, -.8], sh: SHAPES.seed.slice() }),
    RF: { p: [-.28, 0, .18], o: [25, 55, -15], pole: [-.7, .3, .5] },
    LF: { p: [.12, 0, -.62], o: [0, 70, 0], pole: [.1, -.3, 1] },
  },
  // Enhanced Seed Hands standing for fascia power
  seedPower: {
    sym: true, pel: [0, .50, 0], q: eu(0, 0, 0), sp: SP({ lum: -16, thor: -12, neck: -6, head: -6 }),
    RH: arm([.12, .08, 1], [.08, .05, 1], { palm: [-1, 0, 0], sh: SHAPES.seed.slice() }),
    RF: { p: [-.10, 0, -.40], o: [0, 80, 0], pole: [-.05, -.3, 1] },
  },
  // Deep fascia spiral lunge
  spiralLunge: {
    pel: [-.05, .48, -.06], q: eu(0, 18, 0), sp: SP({ lum: -14, thor: -10, neck: -4, head: -4, ly: -18, ty: -32 }),
    RH: arm([.25, .65, .70], [-.35, .20, -.90], { palm: [-1, 0, 0], wr: -22, sh: SHAPES.seed.slice() }),
    LH: arm([-.15, .55, .80], [.25, .30, -.90], { palm: [1, 0, 0], wr: -12, sh: SHAPES.seed.slice() }),
    RF: { p: [-.16, 0, .45], o: [-10, 10, 0], pole: [-.25, .1, 1] },
    LF: { p: [.12, 0, -.55], o: [0, 66, 0], pole: [.1, -.25, 1] },
  },
};

function mirrorHand(h) { const mx = (v) => [-v[0], v[1], v[2]]; return { ...h, dir: mx(h.dir), pole: mx(h.pole), palm: mx(h.palm) }; }

export function bakeRaw(name, raw, opts = {}) {
  const P = {
    pel: raw.pel.slice(), pq: raw.q.slice(), sp: raw.sp.slice(), wing: raw.wing || GIRDLE.slice(),
    H: { R: hand('R', raw.RH || {}), L: hand('L', raw.LH || mirrorOf(hand('L', {}), hand('R', raw.RH || {}), 'H')) },
    F: { R: foot('R', raw.RF || {}), L: foot('L', raw.LF || {}) },
    mus: {}, band: [0, 0, 0, 0],
  };
  if (raw.sym) {  // derive the opposite limb by mirroring the right
    const M = mirrorPose({ ...P, mus: {} });
    if (!raw.LH) P.H.L = M.H.L; if (!raw.LF) P.F.L = M.F.L;
  } else {
    if (!raw.LH) P.H.L = mirrorPose({ ...P, mus: {} }).H.L;
    if (!raw.LF) P.F.L = mirrorPose({ ...P, mus: {} }).F.L;
  }
  for (const id of MUSCLE_IDS) P.mus[id] = [.1, .1];
  return P;
}
function mirrorOf(a) { return a; }

export function buildAll() {
  const out = {};
  for (const [name, raw] of Object.entries(RAW)) {
    const P = bakeRaw(name, raw);
    P.name = name;
    if (!raw.noFit) fitPelvis(P);
    out[name + '@R'] = P;
    out[name + '@L'] = raw.sym ? P : mirrorPose(P);
  }
  return out;
}
export { RAW };
