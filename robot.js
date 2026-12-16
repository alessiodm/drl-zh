/* drlzh.ai hero robot.
 *
 * A four-legged robot that balances on a few hand-written rules, drawn as a hidden-line
 * engineering drawing on a 2D canvas. Plain script, no dependencies. Defines window.DRLZHRobot:
 *
 *   DRLZHRobot.mount(container, { theme, onEpisode, reducedMotion, zoom }) -> handle
 *   handle.setTheme(theme) / push(newtons) / reset() / start() / pause() / destroy()
 *   DRLZHRobot.stillSVG(theme, { zoom }) -> "<svg ...>"
 *
 * theme: { paper, ink, pencil, floor, amber, shadow? }; shadow is optional (default: the paper
 * darkened). zoom (default 1) draws the whole scene that many times larger, with the robot's mark
 * on the floor kept where it is: a bigger robot grows upwards and outwards.
 *
 * Physics (SI units): one rigid body stepped at a fixed 240 Hz with real gravity. Massless legs.
 * Planted feet are pinned and act as springs on the body; a foot-placement rule picks recovery
 * steps; two-joint inverse kinematics draws each leg. Past 55 degrees of tilt the legs go limp,
 * the body falls on the floor, and a new episode starts with the same rules.
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------ vectors
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function len(a) { return Math.hypot(a[0], a[1], a[2]); }
  function norm(a) { var l = len(a); return l > 1e-12 ? mul(a, 1 / l) : [0, 0, 0]; }
  function clamp(x, a, b) { return x < a ? a : x > b ? b : x; }
  function clampLen(a, m) { var l = len(a); return l > m ? mul(a, m / l) : a; }
  function lerp(a, b, t) { return add(a, mul(sub(b, a), t)); }
  var DEG = Math.PI / 180;

  // ------------------------------------------------------------------ the robot
  var G = 9.81;
  var MASS = 12;                       // kg, legs included
  var DT = 1 / 240;                    // fixed physics step
  var INERTIA = [0.30, 0.75, 0.62];    // body frame: roll (x), yaw (y), pitch (z), legs included
  var BODY = [0.60, 0.14, 0.27];       // shell: length, height, width
  var SHELL_INSET = 0.035;             // the top face is inset: a chamfered shell
  var L1 = 0.22, L2 = 0.22;            // thigh, shin
  var REACH = 0.985 * (L1 + L2);       // never fully straight: no knee snap
  var FOOT_R = 0.025;
  var STAND_Y = 0.43;                  // body centre height when standing
  var LEGS = [
    { name: "FL", root: [0.25, -0.05, 0.155], pair: 0 },
    { name: "FR", root: [0.25, -0.05, -0.155], pair: 1 },
    { name: "HL", root: [-0.25, -0.05, 0.155], pair: 1 },
    { name: "HR", root: [-0.25, -0.05, -0.155], pair: 0 }
  ];
  var HIP_DROP = STAND_Y - 0.05 - FOOT_R;          // hip to foot centre when standing
  var GRAB = [0.05, BODY[1] / 2, 0];               // where pulls and shoves attach (top of shell)

  // The hand-written rules.
  var KV = 1900, CV = 95;                          // per planted leg: vertical spring, damper
  var H0 = HIP_DROP + MASS * G / (4 * KV);         // spring rest length, so standing is at STAND_Y
  var KH = 160, CH = 32;                           // per planted leg, standing: sideways spring
  var CS = 50;                                     // per planted leg, stepping: sideways damper
  var MU = 0.8;                                    // foot friction
  var FV_MAX = 2.0 * MASS * G / 2;                 // the most one leg can push
  var FH_MAX = 45;                                 // sideways force the feet may use (tip guard)
  var ATT_KP = 120, ATT_KD = 10, ATT_MAX = 30;     // keep the shell level
  var YAW_KP = 12, YAW_KD = 2.5, YAW_MAX = 5;      // keep facing forward
  var SWING_T = 0.2, STEP_H = 0.065;               // trot: swing time, foot lift
  var KR = 0.10, STEP_MAX = 0.16;                  // Raibert foot placement gain, step limit
  var V_HOME = 0.3, K_HOME = 1.6;                  // walking back to the mark
  var STEP_V = 0.32, STEP_OFF = 0.075;             // when standing turns into stepping
  var FALL_TILT = 55 * DEG;
  var TRIP_T = 0.15, TRIP_C = 60;                  // while falling, planted legs buckle within 0.15 s
  var V_GIVEUP = 1.1, GIVEUP_T = 0.12;             // carried faster than this for this long: a leg gives way
  var W_CAP = 1.8;                                 // the legs cannot spin the shell faster than this (rad/s)
  var LIFT_REACH = 0.92 * (L1 + L2);               // a planted leg stretched this far steps now
  var LIFT_BEHIND = 0.17;                          // ... or when its hip has moved this far past it
  var LAND_REACH = 0.86 * (L1 + L2);               // a step lands within this reach of the hip
  var KC = 9000, CC = 420, MU_C = 0.7, CF = 400;   // the shell against the floor: no bounce
  var C_ROLL = 4;                                  // per touching corner: rolling resistance (N m s)
  var KDRAG = 320, CDRAG = 25, F_MAX = 220;        // the visitor's pull
  var DRAFT_T = 1.5, DROP = 0.10;
  var DEMO_DELAY = 1.1, DEMO_N = 70, DEMO_T = 0.3;

  function Sim(opts) {
    opts = opts || {};
    this.episode = 1;
    this.onEpisode = null;
    this.home = [0, 0];
    this.t = 0;
    this.shoves = [];
    this.pull = null;
    this.footprints = [];
    this.demo = !!opts.demo;
    this.demoAt = -1;
    this.stand(opts.intro ? "draft" : "stand");
  }

  Sim.prototype.stand = function (mode) {
    var h = this.home;
    this.p = [h[0], STAND_Y + (mode === "draft" ? DROP : 0), h[1]];
    this.v = [0, 0, 0];
    this.ex = [1, 0, 0]; this.ey = [0, 1, 0]; this.ez = [0, 0, 1];
    this.w = [0, 0, 0];
    this.mode = mode;
    this.draftT = 0;
    this.fallenT = 0; this.restT = 0;
    this.shoves = [];
    this.pull = null;
    this.legs = [];
    for (var i = 0; i < 4; i++) {
      var d = LEGS[i];
      var footB = [d.root[0], d.root[1] - HIP_DROP, d.root[2]];
      var leg = { def: d, idx: i, footB: footB, stance: mode === "stand", swing: null, foot: null };
      leg.foot = this.toWorld(footB);
      if (mode === "stand") leg.foot[1] = FOOT_R;
      this.legs.push(leg);
    }
  };

  Sim.prototype.toWorld = function (b) {
    return [this.p[0] + this.ex[0] * b[0] + this.ey[0] * b[1] + this.ez[0] * b[2],
            this.p[1] + this.ex[1] * b[0] + this.ey[1] * b[1] + this.ez[1] * b[2],
            this.p[2] + this.ex[2] * b[0] + this.ey[2] * b[1] + this.ez[2] * b[2]];
  };
  Sim.prototype.dirWorld = function (b) {
    return [this.ex[0] * b[0] + this.ey[0] * b[1] + this.ez[0] * b[2],
            this.ex[1] * b[0] + this.ey[1] * b[1] + this.ez[1] * b[2],
            this.ex[2] * b[0] + this.ey[2] * b[1] + this.ez[2] * b[2]];
  };
  Sim.prototype.dirBody = function (d) { return [dot(this.ex, d), dot(this.ey, d), dot(this.ez, d)]; };
  Sim.prototype.toBody = function (wp) {
    var r = sub(wp, this.p);
    return [dot(this.ex, r), dot(this.ey, r), dot(this.ez, r)];
  };
  // Across the body, away from the viewer (the robot's left side faces the camera).
  Sim.prototype.sideDir = function () { return norm([-this.ez[0], 0, -this.ez[2]]); };
  Sim.prototype.pointVel = function (wp) { return add(this.v, cross(this.w, sub(wp, this.p))); };
  Sim.prototype.tilt = function () { return Math.acos(clamp(this.ey[1], -1, 1)); };
  Sim.prototype.yaw = function () { return Math.atan2(-this.ex[2], this.ex[0]); };

  // A shove: a world force for a while, at a body point (default: the top of the shell).
  Sim.prototype.shove = function (F, dur, at) {
    this.shoves.push({ F: F, t0: this.t, t1: this.t + dur, at: at || GRAB });
  };
  Sim.prototype.setPull = function (target) {
    if (!this.pull) this.pull = { at: GRAB, target: target, F: [0, 0, 0] };
    else this.pull.target = target;
  };
  Sim.prototype.clearPull = function () { this.pull = null; };

  Sim.prototype.newEpisode = function () {
    this.stand("stand");
    this.footprints = [];
    this.episode += 1;
    if (this.onEpisode) this.onEpisode(this.episode);
  };

  Sim.prototype.vdes = function () {
    var dx = this.home[0] - this.p[0], dz = this.home[1] - this.p[2];
    var v = clampLen([K_HOME * dx, 0, K_HOME * dz], V_HOME);
    return [v[0], v[2]];
  };

  // Where a swinging foot should land (Raibert): under the hip at touchdown, plus half the
  // distance the body travels during stance, plus a correction for the velocity error.
  Sim.prototype.target = function (leg, tLeft) {
    var vd = this.vdes();
    var r = leg.def.root;
    // Heading uses the same rule as speed: where the hip will be, plus half a stance of turning,
    // plus a correction towards the turning rate that brings the robot back to facing forward.
    var psi = this.yaw(), wy = this.w[1];
    var wDes = clamp(-2 * psi, -1, 1);
    var yaw = psi + wy * (tLeft + SWING_T / 2) + KR * (wy - wDes);
    var c = Math.cos(yaw), s = Math.sin(yaw);
    var off = [r[0] * c + r[2] * s, -r[0] * s + r[2] * c];
    var hx = this.p[0] + this.v[0] * tLeft * 0.7 + off[0];
    var hz = this.p[2] + this.v[2] * tLeft * 0.7 + off[1];
    var dx = this.v[0] * SWING_T / 2 + KR * (this.v[0] - vd[0]);
    var dz = this.v[2] * SWING_T / 2 + KR * (this.v[2] - vd[1]);
    var d = clampLen([dx, 0, dz], STEP_MAX);
    // Never further than the leg reaches from where the hip is now.
    var hip = this.toWorld(leg.def.root);
    var h = hip[1] - FOOT_R, rmax = Math.sqrt(Math.max(0, LAND_REACH * LAND_REACH - h * h));
    var fromHip = clampLen([hx + d[0] - hip[0], 0, hz + d[2] - hip[2]], rmax);
    return [hip[0] + fromHip[0], FOOT_R, hip[2] + fromHip[2]];
  };

  Sim.prototype.startSwing = function (leg, spot) {
    leg.stance = false;
    leg.swing = { from: leg.foot.slice(), to: spot || this.target(leg, SWING_T), t: 0, T: SWING_T, lift: 1, fixed: !!spot };
  };
  // A foot's own spot around the mark.
  Sim.prototype.spot = function (leg) {
    return [this.home[0] + leg.def.root[0], FOOT_R, this.home[1] + leg.def.root[2]];
  };

  Sim.prototype.legOffset = function (leg) {
    var hip = this.toWorld(leg.def.root);
    return Math.hypot(hip[0] - leg.foot[0], hip[2] - leg.foot[2]);
  };
  Sim.prototype.overReach = function (leg) {
    var hip = this.toWorld(leg.def.root);
    if (len(sub(leg.foot, hip)) > LIFT_REACH) return true;
    // The hip has moved on past the foot: the foot is being left behind.
    var bx = hip[0] - leg.foot[0], bz = hip[2] - leg.foot[2];
    var sp = Math.hypot(this.v[0], this.v[2]);
    return sp > 0.05 && (bx * this.v[0] + bz * this.v[2]) / sp > LIFT_BEHIND;
  };

  Sim.prototype.enterStep = function () {
    this.mode = "step";
    var a = 0, b = 0;
    for (var i = 0; i < 4; i++) {
      var o = this.legOffset(this.legs[i]);
      if (this.legs[i].def.pair === 0) a += o; else b += o;
    }
    var pair = a >= b ? 0 : 1;
    this.swingPair = pair;
    for (i = 0; i < 4; i++) if (this.legs[i].def.pair === pair) this.startSwing(this.legs[i]);
  };

  Sim.prototype.enterFallen = function () {
    this.mode = "fallen";
    this.fallenT = 0; this.restT = 0;
    this.pull = null;
    // The leg on the side it is moving towards gives way first; the others buckle a moment later.
    var worst = -1, best = -1e9, i, leg;
    for (i = 0; i < 4; i++) {
      leg = this.legs[i];
      if (!leg.stance) continue;
      var hd = sub(this.toWorld(leg.def.root), this.p);
      var score = hd[0] * this.v[0] + hd[2] * this.v[2];
      if (score > best) { best = score; worst = i; }
    }
    for (i = 0; i < 4; i++) {
      leg = this.legs[i];
      leg.pivot = leg.stance && i !== worst ? leg.foot.slice() : null;
      leg.stance = false; leg.swing = null;
      leg.footB = this.toBody(leg.foot);
    }
  };

  // Contact points of the shell (and of limp legs) against the floor.
  var SHELL_CORNERS = (function () {
    var out = [], hx = BODY[0] / 2, hy = BODY[1] / 2, hz = BODY[2] / 2;
    for (var sx = -1; sx <= 1; sx += 2) for (var sz = -1; sz <= 1; sz += 2) {
      out.push([sx * hx, -hy, sz * hz]);
      out.push([sx * (hx - SHELL_INSET), hy, sz * (hz - SHELL_INSET)]);
    }
    return out;
  })();

  Sim.prototype.contact = function (wp, r, F, T) {
    var pen = r - wp[1];
    if (pen <= 0) return 0;
    var vel = this.pointVel(wp);
    var fy = KC * pen - CC * vel[1];
    if (fy <= 0) return 0;
    var ft = clampLen([-CF * vel[0], 0, -CF * vel[2]], MU_C * fy);
    var f = [ft[0], fy, ft[2]];
    F[0] += f[0]; F[1] += f[1]; F[2] += f[2];
    var tq = cross(sub(wp, this.p), f);
    T[0] += tq[0]; T[1] += tq[1]; T[2] += tq[2];
    return 1;
  };

  // A folded knee on the floor: soft, and it carries at most a quarter of the weight, so the
  // shell comes down onto the floor instead of rolling along on its knees.
  Sim.prototype.softContact = function (wp, r, F, T) {
    var pen = r - wp[1];
    if (pen <= 0) return 0;
    var vel = this.pointVel(wp);
    var fy = clamp(3000 * pen - 120 * vel[1], 0, MASS * G / 4);
    var ft = clampLen([-CF * vel[0], 0, -CF * vel[2]], MU_C * fy);
    var f = [ft[0], fy, ft[2]];
    F[0] += f[0]; F[1] += f[1]; F[2] += f[2];
    var tq = cross(sub(wp, this.p), f);
    T[0] += tq[0]; T[1] += tq[1]; T[2] += tq[2];
    return 1;
  };

  Sim.prototype.step = function () {
    var dt = DT, i, leg;
    this.t += dt;
    if (this.mode === "draft") {
      this.draftT += dt;
      if (this.draftT >= DRAFT_T) this.mode = "air";
      return;
    }
    var F = [0, -MASS * G, 0], T = [0, 0, 0];
    var p = this.p;

    // The visitor: shoves and the pull.
    var live = [];
    for (i = 0; i < this.shoves.length; i++) {
      var s = this.shoves[i];
      if (this.t > s.t1) continue;
      live.push(s);
      var aw = this.toWorld(s.at);
      F = add(F, s.F); T = add(T, cross(sub(aw, p), s.F));
    }
    this.shoves = live;
    if (this.pull) {
      var a = this.toWorld(this.pull.at);
      var f = clampLen(sub(mul(sub(this.pull.target, a), KDRAG), mul(this.pointVel(a), CDRAG)), F_MAX);
      this.pull.F = f;
      F = add(F, f); T = add(T, cross(sub(a, p), f));
    }

    var tilt = this.tilt();
    if (this.mode === "step" || this.mode === "stand") {
      // The rules give up when carried along faster than they can step: a leg gives way.
      this.overT = Math.hypot(this.v[0], this.v[2]) > V_GIVEUP ? (this.overT || 0) + dt : 0;
    } else this.overT = 0;
    if (this.mode !== "fallen" && this.mode !== "draft" && (tilt > FALL_TILT || p[1] < 0.16 || this.overT > GIVEUP_T)) this.enterFallen();

    // Planted legs: springs between hip and foot, limited by friction and the tip guard.
    var vd = this.vdes();
    var forces = [], nStance = 0, fhx = 0, fhz = 0;
    if (this.mode !== "fallen") {
      for (i = 0; i < 4; i++) if (this.legs[i].stance) nStance++;
      var share = nStance ? MASS * G * (1 / nStance - 0.25) : 0;   // planted legs share the weight
      for (i = 0; i < 4; i++) {
        leg = this.legs[i];
        if (!leg.stance) continue;
        var hip = this.toWorld(leg.def.root);
        var vh = this.pointVel(hip);
        var dy = hip[1] - leg.foot[1];
        var fv = KV * (H0 - dy) - CV * vh[1] + share;
        fv = clamp(fv, 0, FV_MAX);                 // a leg can only push so hard
        var fh;
        if (this.mode === "step") {
          // A springy strut: the force runs along the leg, so where the foot lands brakes the body.
          var q = fv / Math.max(0.15, dy);
          fh = [q * (hip[0] - leg.foot[0]) - CS * (vh[0] - vd[0]), 0, q * (hip[2] - leg.foot[2]) - CS * (vh[2] - vd[1])];
        } else {
          fh = [-KH * (hip[0] - leg.foot[0]) - CH * vh[0], 0, -KH * (hip[2] - leg.foot[2]) - CH * vh[2]];
        }
        fh = clampLen(fh, MU * fv);
        fhx += fh[0]; fhz += fh[2];
        forces.push([leg, [fh[0], fv, fh[2]]]);
      }
      var fhl = Math.hypot(fhx, fhz), k = this.mode !== "step" && fhl > FH_MAX ? FH_MAX / fhl : 1;
      for (i = 0; i < forces.length; i++) {
        var fl = forces[i][1];
        fl[0] *= k; fl[2] *= k;
        var fp = forces[i][0].foot;
        F = add(F, fl); T = add(T, cross(sub(fp, p), fl));
      }
      // Keep the shell level and facing forward, while there is something to push against.
      if (nStance >= 2) {
        var ax = cross(this.ey, [0, 1, 0]), sn = len(ax);
        var kp = this.mode === "stand" ? ATT_KP * 0.25 : ATT_KP;   // standing, the legs' springs do most of it
        var tau = sn > 1e-9 ? mul(ax, kp * tilt / sn) : [0, 0, 0];
        tau = sub(tau, mul([this.w[0], 0, this.w[2]], ATT_KD));
        // The rules give up when tilted too far, or carried along faster than they can step.
        var speed = Math.hypot(this.v[0], this.v[2]);
        var gain = clamp((45 * DEG - tilt) / (15 * DEG), 0, 1) * clamp((V_GIVEUP - speed) / 0.3, 0, 1);
        tau = mul(clampLen(tau, ATT_MAX), gain);
        tau[1] += clamp(-YAW_KP * this.yaw() - YAW_KD * this.w[1], -YAW_MAX, YAW_MAX);
        T = add(T, tau);
      }
    }

    // The shell, and limp legs, against the floor.
    var rolling = 0;
    for (i = 0; i < SHELL_CORNERS.length; i++) rolling += this.contact(this.toWorld(SHELL_CORNERS[i]), 0, F, T);
    if (this.mode === "fallen") {
      var kk = 1 - Math.exp(-dt / 0.18);
      for (i = 0; i < 4; i++) {
        leg = this.legs[i];
        var r = leg.def.root, side = r[2] > 0 ? 1 : -1;
        if (leg.pivot && this.fallenT < TRIP_T) {
          // Still a strut for a moment: it holds the hip up a little and stops the foot end.
          var hp = this.toWorld(r), vhp = this.pointVel(hp);
          var nPiv = this.legs.filter(function (l) { return l.pivot; }).length;
          var fy = nPiv < 2 ? 0 : clamp(KV * (H0 - (hp[1] - leg.pivot[1])) - CV * vhp[1], 0, FV_MAX) * 0.5 * (1 - this.fallenT / TRIP_T);
          var fx = clampLen([-TRIP_C * vhp[0], 0, -TRIP_C * vhp[2]], MU * Math.max(fy, MASS * G / 4));
          var ft = [fx[0], fy, fx[2]];
          F = add(F, ft); T = add(T, cross(sub(leg.pivot, p), ft));
          leg.foot = leg.pivot.slice();
          leg.footB = this.toBody(leg.foot);
          if (len(sub(leg.foot, hp)) > REACH) leg.pivot = null;
          continue;
        }
        leg.pivot = null;
        // Limp: the thigh folds back along the shell, the shin forward under it, both a little out
        // to the side (tucked in on the side facing the floor). Segment directions ease towards the
        // fold, lengths stay fixed: the leg folds, it does not stretch.
        var rootW = this.toWorld(r);
        if (!leg.thighB) {
          var k0 = ik(rootW, leg.foot, this.ez);
          leg.thighB = norm(this.dirBody(sub(k0.knee, rootW)));
          leg.shinB = norm(this.dirBody(sub(k0.foot, k0.knee)));
        }
        var out = this.ez[1] * side < -0.5 ? -0.05 : 0.35;
        leg.thighB = norm(lerp(leg.thighB, norm([-0.93, 0.05, side * out]), kk));
        leg.shinB = norm(lerp(leg.shinB, norm([0.95, -0.02, side * out * 0.3]), kk));
        var kB = add(r, mul(leg.thighB, L1));
        leg.footB = add(kB, mul(leg.shinB, L2));
        leg.kneeW = this.toWorld(kB);
        leg.foot = this.toWorld(leg.footB);
        rolling += this.softContact(leg.kneeW, 0.033, F, T);
      }
    }

    // Whatever touches the floor does not roll freely: the impact is inelastic and takes the spin out.
    if (rolling) T = sub(T, mul(this.w, C_ROLL * rolling));

    // Integrate (semi-implicit Euler).
    this.v = add(this.v, mul(F, dt / MASS));
    this.p = add(this.p, mul(this.v, dt));
    var wb = [dot(this.ex, this.w), dot(this.ey, this.w), dot(this.ez, this.w)];
    var tb = [dot(this.ex, T), dot(this.ey, T), dot(this.ez, T)];
    var Iw = [INERTIA[0] * wb[0], INERTIA[1] * wb[1], INERTIA[2] * wb[2]];
    var gyro = cross(wb, Iw);
    var ab = [(tb[0] - gyro[0]) / INERTIA[0], (tb[1] - gyro[1]) / INERTIA[1], (tb[2] - gyro[2]) / INERTIA[2]];
    this.w = add(this.w, mul(this.dirWorld(ab), dt));
    if (this.mode === "stand" || this.mode === "step") {
      var wh = Math.hypot(this.w[0], this.w[2]);
      if (wh > W_CAP) { this.w[0] *= W_CAP / wh; this.w[2] *= W_CAP / wh; }
    }
    this.ex = add(this.ex, mul(cross(this.w, this.ex), dt));
    this.ey = add(this.ey, mul(cross(this.w, this.ey), dt));
    this.ex = norm(this.ex);
    this.ez = norm(cross(this.ex, this.ey));
    this.ey = cross(this.ez, this.ex);

    // Legs after the body moved.
    if (this.mode === "air") {
      var down = 0;
      for (i = 0; i < 4; i++) {
        leg = this.legs[i];
        if (!leg.stance) {
          leg.foot = this.toWorld(leg.footB);
          if (leg.foot[1] <= FOOT_R) { leg.foot[1] = FOOT_R; leg.stance = true; }
        }
        if (leg.stance) down++;
      }
      if (down === 4) {
        this.mode = "stand";
        if (this.demo && this.demoAt < 0) this.demoAt = this.t + DEMO_DELAY;
      }
    } else if (this.mode === "stand") {
      var trigger = Math.hypot(this.v[0], this.v[2]) > STEP_V;
      for (i = 0; i < 4 && !trigger; i++) {
        if (!this.legs[i].stance) continue;
        trigger = this.legOffset(this.legs[i]) > STEP_OFF || this.overReach(this.legs[i]);
      }
      if (trigger) {
        for (i = 0; i < 4; i++) if (!this.legs[i].stance) this.legs[i].swing.fixed = false;  // a shuffle step keeps going
        this.enterStep();
      } else this.shuffle(dt);
    } else if (this.mode === "step") {
      this.stepGait(dt);
    } else if (this.mode === "fallen") {
      this.fallenT += dt;
      if (len(this.v) < 0.1 && len(this.w) < 0.6) this.restT += dt; else this.restT = 0;
      if (this.restT > 1.0 || this.fallenT > 4.5) this.newEpisode();
    }

    // The single demo nudge after the first landing.
    if (this.demoAt > 0 && this.t >= this.demoAt) {
      this.demoAt = 0;
      this.shove(mul(PUSH_DIR, DEMO_N), DEMO_T);
    }
    // Footprints fade in two seconds.
    while (this.footprints.length && this.t - this.footprints[0].t > 2) this.footprints.shift();
  };

  Sim.prototype.stepGait = function (dt) {
    var i, leg;
    for (i = 0; i < 4; i++) {
      leg = this.legs[i];
      // Scramble: a foot being left behind steps now, before the leg is dragged out straight.
      if (leg.stance && this.overReach(leg)) this.startSwing(leg);
    }
    if (!this.updateSwings(dt)) return;
    for (i = 0; i < 4; i++) if (!this.legs[i].stance) return;   // wait for the whole pair
    var speed = Math.hypot(this.v[0], this.v[2]);
    var dh = Math.hypot(this.p[0] - this.home[0], this.p[2] - this.home[1]);
    // Slow and near the mark: stand; single steps then put each foot back on its spot.
    if (speed < 0.12 && dh < 0.06 && !this.pull) { this.mode = "stand"; return; }
    // The other pair lifts.
    this.swingPair = this.swingPair === 0 ? 1 : 0;
    for (i = 0; i < 4; i++) if (this.legs[i].def.pair === this.swingPair) this.startSwing(this.legs[i]);
  };

  // Standing: when calm, one foot at a time steps back onto its spot around the mark.
  Sim.prototype.shuffle = function (dt) {
    var i, leg, swinging = false;
    for (i = 0; i < 4; i++) if (!this.legs[i].stance) swinging = true;
    if (swinging) { this.updateSwings(dt); return; }
    if (Math.hypot(this.v[0], this.v[2]) > 0.06 || len(this.w) > 0.3 || this.pull || this.shoves.length) return;
    var worst = null, err = 0.015;
    for (i = 0; i < 4; i++) {
      leg = this.legs[i];
      var sp = this.spot(leg), e = Math.hypot(leg.foot[0] - sp[0], leg.foot[2] - sp[2]);
      if (e > err) { err = e; worst = leg; }
    }
    if (worst) this.startSwing(worst, this.spot(worst));
  };

  Sim.prototype.updateSwings = function (dt) {
    var i, leg, landed = false;
    for (i = 0; i < 4; i++) {
      leg = this.legs[i];
      if (leg.stance) continue;
      var sw = leg.swing;
      sw.t += dt;
      var s = Math.min(1, sw.t / sw.T);
      if (s < 0.6 && !sw.fixed) sw.to = this.target(leg, sw.T - sw.t);
      var e = s * s * (3 - 2 * s);
      var f = lerp(sw.from, sw.to, e);
      f[1] = FOOT_R + (sw.from[1] - FOOT_R) * (1 - e) + sw.lift * STEP_H * Math.pow(Math.sin(Math.PI * s), 0.6);  // lift early
      // A swinging foot is carried by its hip: never further than the leg reaches.
      var hipW = this.toWorld(leg.def.root), rel = sub(f, hipW);
      if (len(rel) > LIFT_REACH) { f = add(hipW, mul(norm(rel), LIFT_REACH)); f[1] = Math.max(FOOT_R, f[1]); }
      leg.foot = f;
      if (s >= 1) {
        // Land only if the floor is within reach under the foot; otherwise keep reaching for it.
        var landAt = [f[0], FOOT_R, f[2]];
        if (len(sub(landAt, hipW)) > LIFT_REACH) {
          // Keep reaching from where it is, without lifting again.
          leg.foot = f;
          leg.swing = { from: f.slice(), to: this.target(leg, SWING_T / 2), t: 0, T: SWING_T / 2, lift: 0, fixed: false };
          continue;
        }
        leg.foot = landAt;
        leg.stance = true; leg.swing = null;
        this.footprints.push({ x: leg.foot[0], z: leg.foot[2], t: this.t });
        landed = true;
      }
    }
    return landed;
  };

  Sim.prototype.quiet = function () {
    for (var i = 0; i < 4; i++) if (!this.legs[i].stance) return false;
    return this.mode === "stand" && len(this.v) < 0.01 && len(this.w) < 0.02 && !this.pull &&
      this.shoves.length === 0 && this.footprints.length === 0 && !(this.demoAt > 0);
  };

  // Two-joint inverse kinematics: the knee bends backwards (against the body's x axis).
  function ik(rootW, footW, lat) {
    var d = sub(footW, rootW);
    var dist = len(d);
    var dh = norm(d);
    var foot = footW;
    if (dist > REACH) { dist = REACH; foot = add(rootW, mul(dh, REACH)); }
    var a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist);
    var h = Math.sqrt(Math.max(0, L1 * L1 - a * a));
    var perp = norm(cross(dh, lat));
    return { knee: add(add(rootW, mul(dh, a)), mul(perp, h)), foot: foot };
  }

  // ------------------------------------------------------------------ camera
  var CAM_POS = [1.25, 0.95, 2.05], CAM_TARGET = [0.02, 0.27, 0];
  var HALF_W = 1.05, HALF_H = 0.70;                // framed world at the target: 3:2
  var CAM_FWD = norm(sub(CAM_TARGET, CAM_POS));
  var CAM_RIGHT = norm(cross(CAM_FWD, [0, 1, 0]));
  var CAM_UP = cross(CAM_RIGHT, CAM_FWD);
  var PUSH_DIR = norm([CAM_RIGHT[0], 0, CAM_RIGHT[2]]);   // "sideways" on screen, on the floor
  var AWAY_DIR = norm([CAM_FWD[0], 0, CAM_FWD[2]]);

  function makeCamera(W, H, zoom) {
    var d = len(sub(CAM_TARGET, CAM_POS));
    var k = W < 440 ? 0.8 : 1;                     // narrow screens frame tighter: a bigger robot
    var focal = Math.min((W / 2) / (k * HALF_W / d), (H / 2) / (k * HALF_H / d));
    var cam = { W: W, H: H, focal: focal, cx: W / 2, cy: H / 2, lw: clamp(focal / 1420, 0.62, 1.3), zoom: 1 };
    var z = +zoom > 0 ? +zoom : 1;
    if (z === 1) return cam;
    // Zoom: everything z times larger about the mark on the floor, which stays where it was.
    var m = project(cam, [0, 0, 0]);
    cam.focal *= z; cam.lw *= z; cam.zoom = z;
    cam.cx = m[0] + (cam.cx - m[0]) * z; cam.cy = m[1] + (cam.cy - m[1]) * z;
    return cam;
  }
  function project(cam, p) {
    var v = sub(p, CAM_POS);
    var z = dot(v, CAM_FWD);
    return [cam.cx + cam.focal * dot(v, CAM_RIGHT) / z, cam.cy - cam.focal * dot(v, CAM_UP) / z, z];
  }
  function unproject(cam, x, y, z) {
    var rx = (x - cam.cx) * z / cam.focal, ry = -(y - cam.cy) * z / cam.focal;
    return add(add(add(CAM_POS, mul(CAM_FWD, z)), mul(CAM_RIGHT, rx)), mul(CAM_UP, ry));
  }

  // ------------------------------------------------------------------ the drawing
  // A scene is a list of ops in painter's order. Strokes name a theme role (ink, pencil, floor,
  // amber); fills are always paper. Each robot op has a drafting slot (start, duration).

  function capsuleOutline(cam, a3, b3, r) {
    var a = project(cam, a3), b = project(cam, b3);
    var ra = r * cam.focal / a[2], rb = r * cam.focal / b[2];
    var out = [], N = 36, k, t;
    var d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (d < Math.abs(ra - rb) + 0.5) {
      var c = ra > rb ? a : b, rr = Math.max(ra, rb);
      for (k = 0; k < N; k++) { t = k / N * 2 * Math.PI; out.push([c[0] + rr * Math.cos(t), c[1] + rr * Math.sin(t)]); }
      return out;
    }
    var ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    var th = Math.acos(clamp((ra - rb) / d, -1, 1));
    for (k = 0; k <= N / 2; k++) { t = ang - th + 2 * th * k / (N / 2); out.push([b[0] + rb * Math.cos(t), b[1] + rb * Math.sin(t)]); }
    for (k = 0; k <= N / 2; k++) { t = ang + th + (2 * Math.PI - 2 * th) * k / (N / 2); out.push([a[0] + ra * Math.cos(t), a[1] + ra * Math.sin(t)]); }
    return out;
  }

  // A section ring around a limb, with its back half removed.
  function ringFront(cam, a3, b3, r, t) {
    var axis = norm(sub(b3, a3));
    var P = lerp(a3, b3, t);
    var e1 = norm(cross(axis, Math.abs(axis[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
    var e2 = cross(axis, e1);
    var N = 32, ps = [], k;
    for (k = 0; k < N; k++) {
      var th = k / N * 2 * Math.PI;
      var off = add(mul(e1, r * Math.cos(th)), mul(e2, r * Math.sin(th)));
      var q = add(P, off);
      ps.push({ p: project(cam, q), vis: dot(off, sub(CAM_POS, q)) > 0 });
    }
    var start = -1;
    for (k = 0; k < N; k++) if (ps[k].vis && !ps[(k + N - 1) % N].vis) { start = k; break; }
    if (start < 0) return null;
    var run = [];
    for (k = 0; k < N; k++) { var o = ps[(start + k) % N]; if (!o.vis) break; run.push(o.p); }
    return run.length > 1 ? run : null;
  }

  function boxFaces(sim, cam, center, size, inset) {
    var hx = size[0] / 2, hy = size[1] / 2, hz = size[2] / 2, v = [], sx, sy, sz;
    for (sx = -1; sx <= 1; sx += 2) for (sy = -1; sy <= 1; sy += 2) for (sz = -1; sz <= 1; sz += 2) {
      var k = sy > 0 ? inset : 0;
      v.push(sim.toWorld(add(center, [sx * (hx - k), sy * hy, sz * (hz - k)])));
    }
    var faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
    var cw = sim.toWorld(center), out = [];
    for (var f = 0; f < 6; f++) {
      var q = faces[f].map(function (i) { return v[i]; });
      var fc = mul(add(add(q[0], q[1]), add(q[2], q[3])), 0.25);
      var n = cross(sub(q[1], q[0]), sub(q[2], q[0]));
      if (dot(n, sub(fc, cw)) < 0) n = mul(n, -1);
      if (dot(n, sub(CAM_POS, fc)) <= 0) continue;
      out.push({ pts: q.map(function (p) { return project(cam, p); }), up: f === 3 });
    }
    return out;
  }

  var floorCache = { key: "", segs: null };
  function floorSegments(cam) {
    var key = cam.W + "x" + cam.H + "x" + cam.zoom;
    if (floorCache.key === key) return floorCache.segs;
    var segs = [], S = 0.25, N = 10;
    for (var i = -N; i <= N; i++) for (var dir = 0; dir < 2; dir++) for (var j = -N; j < N; j++) {
      var k = i * S, s0 = j * S, s1 = (j + 1) * S;
      var p0 = dir ? [k, 0, s0] : [s0, 0, k], p1 = dir ? [k, 0, s1] : [s1, 0, k];
      var mx = (p0[0] + p1[0]) / 2 - 0.05, mz = (p0[2] + p1[2]) / 2;
      var dist = Math.hypot(mx, mz);
      var o = Math.pow(clamp(1 - dist / 2.3, 0, 1), 1.3);
      if (o < 0.03) continue;
      var a = project(cam, p0), b = project(cam, p1);
      if (a[2] < 0.3 || b[2] < 0.3) continue;
      segs.push({ a: a, b: b, o: o, d: dist });
    }
    floorCache = { key: key, segs: segs };
    return segs;
  }

  function groundEllipse(cam, cx, cz, rx, rz, yaw, n) {
    var out = [], c = Math.cos(yaw), s = Math.sin(yaw);
    for (var k = 0; k < n; k++) {
      var t = k / n * 2 * Math.PI, x = rx * Math.cos(t), z = rz * Math.sin(t);
      out.push(project(cam, [cx + x * c + z * s, 0, cz - x * s + z * c]));
    }
    return out;
  }

  // An ellipse on the floor as the screen affine map of the unit disc: centre c, axes u and v.
  function groundSpot(cam, cx, cz, rx, rz, yaw) {
    var c = Math.cos(yaw), s = Math.sin(yaw);
    var a = project(cam, [cx + rx * c, 0, cz - rx * s]), b = project(cam, [cx - rx * c, 0, cz + rx * s]);
    var p = project(cam, [cx + rz * s, 0, cz + rz * c]), q = project(cam, [cx - rz * s, 0, cz - rz * c]);
    return { c: [(a[0] + b[0] + p[0] + q[0]) / 4, (a[1] + b[1] + p[1] + q[1]) / 4],
             u: [(a[0] - b[0]) / 2, (a[1] - b[1]) / 2], v: [(p[0] - q[0]) / 2, (p[1] - q[1]) / 2] };
  }

  // Build the robot's ops in painter's order, with drafting slots.
  function robotOps(sim, cam) {
    var groups = [], i;
    var lw = cam.lw;
    var toCam = sub(CAM_POS, sim.p);
    for (i = 0; i < 4; i++) {
      var leg = sim.legs[i], d = leg.def;
      var side = d.root[2] > 0 ? 1 : -1;
      // Which side faces the viewer, with hysteresis so that lines do not swap tone while it lies still.
      var facing = dot(mul(sim.ez, side), norm(toCam));
      var near = leg.near === undefined ? facing > 0 : leg.near ? facing > -0.15 : facing > 0.15;
      leg.near = near;
      var role = near ? "ink" : "pencil", w = near ? 1.9 * lw : 1.4 * lw;
      var rootW = sim.toWorld(d.root);
      var k = leg.kneeW ? { knee: leg.kneeW, foot: leg.foot } : ik(rootW, leg.foot, sim.ez);
      var hipA = sim.toWorld(add(d.root, [-0.05, 0.02, -side * 0.02]));
      var hipB = sim.toWorld(add(d.root, [0.05, 0.02, -side * 0.02]));
      var st = i * 0.035, ops = [];
      ops.push({ kind: "shape", pts: capsuleOutline(cam, hipA, hipB, 0.04), role: role, w: w, slot: [0.6 + st, 0.3] });
      ops.push({ kind: "shape", pts: capsuleOutline(cam, k.knee, k.foot, 0.022), role: role, w: w, slot: [0.2 + st, 0.3] });
      ops.push({ kind: "line", pts: ringFront(cam, k.knee, k.foot, 0.022, 0.3), role: role, w: 0.6 * w, slot: [0.3 + st, 0.2] });
      ops.push({ kind: "line", pts: ringFront(cam, k.knee, k.foot, 0.022, 0.7), role: role, w: 0.6 * w, slot: [0.3 + st, 0.2] });
      ops.push({ kind: "shape", pts: capsuleOutline(cam, rootW, k.knee, 0.033), role: role, w: w, slot: [0.4 + st, 0.3] });
      ops.push({ kind: "line", pts: ringFront(cam, rootW, k.knee, 0.033, 0.3), role: role, w: 0.6 * w, slot: [0.5 + st, 0.2] });
      ops.push({ kind: "line", pts: ringFront(cam, rootW, k.knee, 0.033, 0.7), role: role, w: 0.6 * w, slot: [0.5 + st, 0.2] });
      ops.push({ kind: "shape", pts: capsuleOutline(cam, k.foot, k.foot, 0.03), role: role, w: w, slot: [0.0 + st, 0.3] });
      groups.push({ near: near, depth: project(cam, rootW)[2], ops: ops });
    }
    var body = [];
    var faces = boxFaces(sim, cam, [0, 0, 0], BODY, SHELL_INSET);
    for (i = 0; i < faces.length; i++) body.push({ kind: "shape", pts: faces[i].pts, role: "ink", w: 1.9 * lw, slot: [0.8 + 0.06 * i, 0.32] });
    var panel = [[-0.21, 0.07, -0.075], [0.17, 0.07, -0.075], [0.17, 0.07, 0.075], [-0.21, 0.07, 0.075], [-0.21, 0.07, -0.075]];
    if (dot(sim.ey, toCam) > 0) body.push({ kind: "line", pts: panel.map(function (q) { return project(cam, sim.toWorld(q)); }), role: "ink", w: 1.1 * lw, slot: [1.1, 0.25] });
    var sensor = boxFaces(sim, cam, [0.315, -0.005, 0], [0.05, 0.08, 0.17], 0.012);
    for (i = 0; i < sensor.length; i++) body.push({ kind: "shape", pts: sensor[i].pts, role: "ink", w: 1.9 * lw, slot: [1.15 + 0.04 * i, 0.2] });

    var far = groups.filter(function (g) { return !g.near; }).sort(function (a, b) { return b.depth - a.depth; });
    var nearG = groups.filter(function (g) { return g.near; }).sort(function (a, b) { return b.depth - a.depth; });
    var out = [];
    far.forEach(function (g) { out = out.concat(g.ops); });
    out = out.concat(body);
    nearG.forEach(function (g) { out = out.concat(g.ops); });
    return out.filter(function (o) { return o.pts; });
  }

  function buildScene(sim, cam) {
    var ops = [];
    var lw = cam.lw;
    var drafting = sim.mode === "draft", T = sim.draftT;
    // Contact shadow: soft, darkest under the body. On a dark paper it lies in a pool of light,
    // drawn under the floor grid.
    var hk = clamp(1 - (sim.p[1] - STAND_Y) * 1.6, 0.45, 1.15);
    var spot = groundSpot(cam, sim.p[0], sim.p[2], 0.36 * hk * SHADOW_R, 0.21 * hk * SHADOW_R, sim.yaw());
    var shadowAlpha = drafting ? clamp((T - 0.9) / 0.6, 0, 1) : 1;
    ops.push({ kind: "pool", c: spot.c, u: spot.u, v: spot.v, alpha: shadowAlpha });
    // Floor grid, drawn outwards from the robot while drafting.
    var segs = floorSegments(cam);
    var reach = drafting ? T / 0.9 * 2.4 : 99;
    var buckets = {};
    for (var i = 0; i < segs.length; i++) {
      var s = segs[i];
      if (s.d > reach) continue;
      var o = Math.round(s.o * clamp((reach - s.d) / 0.4, 0, 1) * 10) / 10;   // a few opacity steps
      if (o <= 0) continue;
      (buckets[o] = buckets[o] || []).push(s);
    }
    Object.keys(buckets).forEach(function (o) {
      ops.push({ kind: "segs", list: buckets[o], role: "floor", w: 1.1 * lw, alpha: +o });
    });
    // The shadow and the home mark.
    ops.push({ kind: "shadow", c: spot.c, u: spot.u, v: spot.v, alpha: shadowAlpha });
    var hm = sim.home, m = 0.045;
    ops.push({ kind: "line", pts: [project(cam, [hm[0] - m, 0, hm[1]]), project(cam, [hm[0] + m, 0, hm[1]])], role: "ink", w: 1.4 * lw, alpha: drafting ? clamp(T / 0.3, 0, 1) : 1 });
    ops.push({ kind: "line", pts: [project(cam, [hm[0], 0, hm[1] - m]), project(cam, [hm[0], 0, hm[1] + m])], role: "ink", w: 1.4 * lw, alpha: drafting ? clamp(T / 0.3, 0, 1) : 1 });
    for (i = 0; i < sim.footprints.length; i++) {
      var fp = sim.footprints[i], age = sim.t - fp.t;
      var e = groundEllipse(cam, fp.x, fp.z, 0.034, 0.022, 0, 20); e.push(e[0]);
      ops.push({ kind: "line", pts: e, role: "pencil", w: 1.1 * lw, alpha: 0.6 * clamp(1 - age / 2, 0, 1) });
    }
    var robot = robotOps(sim, cam);
    var bbox = [1e9, 1e9, -1e9, -1e9];
    robot.forEach(function (o) {
      o.pts.forEach(function (q) { bbox[0] = Math.min(bbox[0], q[0]); bbox[1] = Math.min(bbox[1], q[1]); bbox[2] = Math.max(bbox[2], q[0]); bbox[3] = Math.max(bbox[3], q[1]); });
      if (drafting) o.reveal = clamp((T - o.slot[0]) / o.slot[1], 0, 1);
    });
    ops = ops.concat(robot);
    // The visitor's force: an amber band with an ink core, labelled in newtons.
    var bands = [];
    if (sim.pull) bands.push({ from: sim.toWorld(sim.pull.at), to2d: sim.pull.screen, F: sim.pull.F });
    sim.shoves.forEach(function (s) {
      var a = sim.toWorld(s.at);
      var fl = len(s.F);
      bands.push({ from: a, to: add(a, mul(norm(s.F), 0.22 + 0.0018 * fl)), F: s.F });
    });
    bands.forEach(function (b) {
      var a = project(cam, b.from);
      var c = b.to2d || project(cam, b.to);
      ops.push({ kind: "band", a: a, b: c, w: lw, zoom: cam.zoom || 1, label: Math.round(len(b.F)) + " N" });
    });
    return { ops: ops, bbox: bbox, center: project(cam, sim.p) };
  }

  // Theme helpers. The shadow is theme.shadow, or else the paper darkened, whatever the theme. It
  // is soft: darkest under the body, fading to nothing at its edge. A dark shadow on a dark paper
  // reads as a hole, so on a dark paper it lies in a faint pool of floor-coloured light.
  var SHADOW_R = 1.2;                              // the soft edge, relative to the old hard one
  var SHADOW_STOPS = [[0, 1], [0.4, 0.97], [0.6, 0.82], [0.76, 0.5], [0.88, 0.2], [1, 0]];
  var POOL_K = 2.1, POOL_A = 0.55;                 // the pool: size relative to the shadow, strength
  var POOL_STOPS = [[0, 1], [0.3, 0.9], [0.55, 0.6], [0.78, 0.25], [1, 0]];
  function hexRGB(h) {
    h = h.replace("#", "");
    if (h.length === 3) h = h.replace(/./g, function (c) { return c + c; });
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  function paperLum(theme) {
    var c = hexRGB(theme.paper);
    return (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255;
  }
  function shadowColor(theme) {
    if (theme.shadow) return theme.shadow;
    var c = hexRGB(theme.paper);
    var k = paperLum(theme) > 0.5 ? 0.86 : 0.62;
    return "rgb(" + c.map(function (x) { return Math.round(x * k); }).join(",") + ")";
  }
  // Any CSS colour as [r, g, b, a], through the canvas's own parser.
  var rgbaCache = {};
  function cssRGBA(ctx, css) {
    if (rgbaCache[css]) return rgbaCache[css];
    ctx.fillStyle = "#000"; ctx.fillStyle = css;
    var s = String(ctx.fillStyle), out = null, n;
    if (s.charAt(0) === "#") { n = hexRGB(s); out = [n[0], n[1], n[2], 1]; }
    else if (/^rgba?\(/.test(s)) { n = s.match(/[\d.]+/g).map(Number); out = [n[0], n[1], n[2], n.length > 3 ? n[3] : 1]; }
    if (out) rgbaCache[css] = out;
    return out || [0, 0, 0, 0.3];
  }
  // The soft shadow, or its pool of light, as a radial falloff in the floor ellipse (c, u, v).
  function drawSpot(ctx, o, theme) {
    var pool = o.kind === "pool";
    if (pool && paperLum(theme) > 0.5) return;
    var s = pool ? POOL_K : 1, stops = pool ? POOL_STOPS : SHADOW_STOPS, a0 = pool ? POOL_A : 1;
    var rgba = cssRGBA(ctx, pool ? theme.floor : shadowColor(theme));
    ctx.save();
    ctx.transform(o.u[0] * s, o.u[1] * s, o.v[0] * s, o.v[1] * s, o.c[0], o.c[1]);
    var g = ctx.createRadialGradient(0, 0, 0, 0, 0, 1);
    for (var i = 0; i < stops.length; i++) {
      g.addColorStop(stops[i][0], "rgba(" + rgba[0] + "," + rgba[1] + "," + rgba[2] + "," + (stops[i][1] * a0 * rgba[3]).toFixed(3) + ")");
    }
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(0, 0, 1, 0, 2 * Math.PI); ctx.fill();
    ctx.restore();
  }

  function partial(pts, f) {
    if (f >= 1) return pts;
    var L = 0, i, segl = [];
    for (i = 1; i < pts.length; i++) { var l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); segl.push(l); L += l; }
    var want = L * f, out = [pts[0]];
    for (i = 1; i < pts.length; i++) {
      if (want >= segl[i - 1]) { out.push(pts[i]); want -= segl[i - 1]; continue; }
      var t = segl[i - 1] > 0 ? want / segl[i - 1] : 0;
      out.push([pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * t, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * t]);
      break;
    }
    return out;
  }

  function drawScene(ctx, scene, theme, font) {
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    var ops = scene.ops;
    for (var i = 0; i < ops.length; i++) {
      var o = ops[i], k;
      var rev = o.reveal === undefined ? 1 : o.reveal;
      if (rev <= 0) continue;
      ctx.globalAlpha = o.alpha === undefined ? 1 : o.alpha;
      if (o.kind === "segs") {
        ctx.strokeStyle = theme[o.role]; ctx.lineWidth = o.w;
        ctx.beginPath();
        for (k = 0; k < o.list.length; k++) { ctx.moveTo(o.list[k].a[0], o.list[k].a[1]); ctx.lineTo(o.list[k].b[0], o.list[k].b[1]); }
        ctx.stroke();
      } else if (o.kind === "shadow" || o.kind === "pool") {
        drawSpot(ctx, o, theme);
      } else if (o.kind === "shape") {
        ctx.beginPath(); ctx.moveTo(o.pts[0][0], o.pts[0][1]);
        for (k = 1; k < o.pts.length; k++) ctx.lineTo(o.pts[k][0], o.pts[k][1]);
        ctx.closePath();
        ctx.globalAlpha = rev < 1 ? rev * rev : 1;
        ctx.fillStyle = theme.paper; ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = theme[o.role]; ctx.lineWidth = o.w;
        if (rev >= 1) ctx.stroke();
        else { strokePoly(ctx, partial(o.pts.concat([o.pts[0]]), rev)); }
      } else if (o.kind === "line") {
        ctx.strokeStyle = theme[o.role]; ctx.lineWidth = o.w;
        strokePoly(ctx, rev < 1 ? partial(o.pts, rev) : o.pts);
      } else if (o.kind === "band") {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = theme.amber; ctx.lineWidth = 8 * o.w;
        ctx.beginPath(); ctx.moveTo(o.a[0], o.a[1]); ctx.lineTo(o.b[0], o.b[1]); ctx.stroke();
        ctx.strokeStyle = theme.ink; ctx.lineWidth = 1.5 * o.w;
        ctx.beginPath(); ctx.moveTo(o.a[0], o.a[1]); ctx.lineTo(o.b[0], o.b[1]); ctx.stroke();
        ctx.fillStyle = theme.ink;
        ctx.beginPath(); ctx.arc(o.a[0], o.a[1], 4 * o.w, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = theme.amber; ctx.lineWidth = 1.5 * o.w;
        ctx.beginPath(); ctx.arc(o.b[0], o.b[1], 9 * o.w, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        ctx.fillStyle = theme.ink;
        var zb = o.zoom || 1;
        ctx.font = "600 " + Math.round(15 * clamp(o.w / zb, 0.85, 1.2) * zb) + "px " + (font || "system-ui, sans-serif");
        // The label sits beyond the end of the band and above it, clear of the shell.
        var right = o.b[0] >= o.a[0];
        ctx.textAlign = right ? "left" : "right"; ctx.textBaseline = "bottom";
        ctx.fillText(o.label, o.b[0] + (right ? 10 : -10) * o.w, o.b[1] - 10 * o.w);
      }
    }
    ctx.globalAlpha = 1;
  }
  function strokePoly(ctx, pts) {
    if (pts.length < 2) return;
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
    for (var k = 1; k < pts.length; k++) ctx.lineTo(pts[k][0], pts[k][1]);
    ctx.stroke();
  }

  // ------------------------------------------------------------------ the still (SVG)
  var LIGHT = { paper: "#EEF0EF", ink: "#1A1F26", pencil: "#5B646E", floor: "#C9CFD1", amber: "#F2A60D" };
  var DARK = { paper: "#141B24", ink: "#DCE4EA", pencil: "#8793A0", floor: "#2A3542", amber: "#F2A60D" };

  var svgCount = 0;
  function stillSVG(theme, opts) {
    theme = Object.assign({}, LIGHT, theme || {});
    var W = 1200, H = 800, cam = makeCamera(W, H, opts && opts.zoom), sim = new Sim();
    var scene = buildScene(sim, cam);
    var f = function (x) { return Math.round(x * 10) / 10; };
    var pts = function (a) { return a.map(function (q) { return f(q[0]) + "," + f(q[1]); }).join(" "); };
    var out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Drawing of a four-legged robot standing on a floor grid">'];
    out.push('<rect width="' + W + '" height="' + H + '" fill="' + theme.paper + '"/>');
    // The soft shadow and its pool of light: radial gradients in the floor ellipse.
    var gid = "drlzh-robot-" + (++svgCount);
    var spot = function (o) {
      var pool = o.kind === "pool";
      if (pool && paperLum(theme) > 0.5) return "";
      var s = pool ? POOL_K : 1, stops = pool ? POOL_STOPS : SHADOW_STOPS, a0 = pool ? POOL_A : 1;
      var id = gid + "-" + o.kind, col = pool ? theme.floor : shadowColor(theme);
      var m = [o.u[0] * s, o.u[1] * s, o.v[0] * s, o.v[1] * s, o.c[0], o.c[1]].map(function (x) { return Math.round(x * 100) / 100; });
      return '<radialGradient id="' + id + '">' + stops.map(function (st) {
        return '<stop offset="' + st[0] + '" stop-color="' + col + '" stop-opacity="' + Math.round(st[1] * a0 * 1000) / 1000 + '"/>';
      }).join("") + '</radialGradient><circle r="1" transform="matrix(' + m.join(" ") + ')" fill="url(#' + id + ')"/>';
    };
    scene.ops.forEach(function (o) { if (o.kind === "pool") out.push(spot(o)); });
    // The floor: one path per opacity step.
    scene.ops.forEach(function (o) {
      if (o.kind !== "segs") return;
      var d = o.list.map(function (sg) { return "M" + f(sg.a[0]) + " " + f(sg.a[1]) + "L" + f(sg.b[0]) + " " + f(sg.b[1]); }).join("");
      out.push('<path d="' + d + '" stroke="' + theme.floor + '" stroke-opacity="' + o.alpha + '" stroke-width="' + f(o.w) + '" fill="none" stroke-linecap="round"/>');
    });
    out.push('<g stroke-linejoin="round" stroke-linecap="round">');
    scene.ops.forEach(function (o) {
      if (o.kind === "shadow") out.push(spot(o));
      else if (o.kind === "shape") out.push('<polygon points="' + pts(o.pts) + '" fill="' + theme.paper + '" stroke="' + theme[o.role] + '" stroke-width="' + f(o.w) + '"/>');
      else if (o.kind === "line") out.push('<polyline points="' + pts(o.pts) + '" fill="none" stroke="' + theme[o.role] + '" stroke-width="' + f(o.w) + '"' + (o.alpha !== undefined && o.alpha < 1 ? ' stroke-opacity="' + f(o.alpha) + '"' : "") + "/>");
    });
    out.push("</g></svg>");
    return out.join("");
  }

  // ------------------------------------------------------------------ mount
  var LABEL = "Drawing of a four-legged robot that balances on hand-written rules. " +
    "Drag it to pull it, or focus it and use the arrow keys to push it; Enter puts it back on its mark.";

  function mount(container, options) {
    options = options || {};
    var theme = Object.assign({}, LIGHT, options.theme || {});
    var reduced = !!options.reducedMotion;
    var zoom = +options.zoom > 0 ? +options.zoom : 1;
    var sim = new Sim({ intro: !reduced, demo: !reduced });
    sim.onEpisode = function (n) { if (options.onEpisode) options.onEpisode(n); };

    var canvas = document.createElement("canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", LABEL);
    canvas.tabIndex = 0;
    canvas.style.cssText = "display:block;width:100%;height:100%;touch-action:pan-y;cursor:grab;-webkit-tap-highlight-color:transparent";
    container.appendChild(canvas);
    var ctx = canvas.getContext("2d");
    var cam = makeCamera(1, 1), dpr = 1, scene = null, font = "";

    var started = !reduced, paused = false, visible = !document.hidden, onscreen = true;
    var raf = 0, last = 0, acc = 0, quietT = 0, destroyed = false;

    function resize() {
      var r = container.getBoundingClientRect();
      var W = Math.max(1, r.width), H = Math.max(1, r.height);
      dpr = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      cam = makeCamera(W, H, zoom);
      font = getComputedStyle(container).fontFamily;
      draw();
    }
    function draw() {
      if (destroyed) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = theme.paper;
      ctx.fillRect(0, 0, cam.W, cam.H);
      scene = buildScene(sim, cam);
      drawScene(ctx, scene, theme, font);
    }
    function frame(now) {
      raf = 0;
      var dt = Math.min(0.1, (now - last) / 1000); last = now;
      acc += dt;
      while (acc >= DT) { sim.step(); acc -= DT; }
      draw();
      quietT = sim.quiet() ? quietT + dt : 0;
      if (quietT > 3) return;                       // at rest: stop drawing until something happens
      raf = requestAnimationFrame(frame);
    }
    function wake() {
      quietT = 0;
      if (raf || destroyed || !started || paused || !visible || !onscreen) return;
      last = performance.now(); acc = 0;
      raf = requestAnimationFrame(frame);
    }
    function sleep() { if (raf) cancelAnimationFrame(raf); raf = 0; }

    // Input.
    var drag = null, tap = null;
    function local(e) { var r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
    function onRobot(q) {
      var b = scene && scene.bbox;
      return b && q[0] > b[0] - 24 && q[0] < b[2] + 24 && q[1] > b[1] - 24 && q[1] < b[3] + 24;
    }
    function shoveSide(n) { if (sim.mode !== "draft") sim.shove(mul(PUSH_DIR, n), 0.2); wake(); }
    function onDown(e) {
      if (!started || sim.mode === "draft" || sim.mode === "fallen") return;
      var q = local(e);
      tap = { x: q[0], y: q[1], t: performance.now(), robot: onRobot(q) };
      if (!tap.robot) return;
      var z = project(cam, sim.toWorld(GRAB))[2];
      drag = { z: z, samples: [[q[0], q[1], performance.now()]], moved: 0 };
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      canvas.style.cursor = "grabbing";
    }
    function onMove(e) {
      if (!drag) return;
      var q = local(e), s0 = drag.samples[0];
      drag.moved = Math.max(drag.moved, Math.hypot(q[0] - s0[0], q[1] - s0[1]));
      drag.samples.push([q[0], q[1], performance.now()]);
      if (drag.samples.length > 8) drag.samples.shift();
      if (drag.moved > 6) {
        sim.setPull(unproject(cam, q[0], q[1], drag.z));
        sim.pull.screen = [q[0], q[1]];
        wake();
      }
    }
    function onUp(e) {
      var q = local(e), now = performance.now();
      if (drag) {
        var ss = drag.samples, a = ss[0], b = ss[ss.length - 1];
        for (var i = 0; i < ss.length; i++) if (now - ss[i][2] < 100) { a = ss[i]; break; }
        var dtm = Math.max(16, b[2] - a[2]) / 1000;
        var vx = (b[0] - a[0]) / dtm, vy = (b[1] - a[1]) / dtm;
        var released = !!sim.pull;
        sim.clearPull();
        if (released && Math.hypot(vx, vy) > 500) {             // a flick: shove along it
          var vw = add(mul(CAM_RIGHT, vx * drag.z / cam.focal), mul(CAM_UP, -vy * drag.z / cam.focal));
          vw[1] = Math.max(0, vw[1]) * 0.3;
          sim.shove(clampLen(mul(vw, 45), F_MAX), 0.12);
        }
        if (drag.moved <= 6 && now - tap.t < 300) shoveSide(q[0] < scene.center[0] ? 80 : -80);
        drag = null;
        canvas.style.cursor = "grab";
        wake();
      } else if (tap && Math.hypot(q[0] - tap.x, q[1] - tap.y) < 10 && now - tap.t < 300) {
        shoveSide(q[0] < scene.center[0] ? 80 : -80);                 // a tap nudges it away
      }
      tap = null;
    }
    function onCancel() { if (drag) { sim.clearPull(); drag = null; canvas.style.cursor = "grab"; } tap = null; }
    function onKey(e) {
      if (!started) return;
      var n = 90, F = null;
      if (e.key === "ArrowLeft") F = mul(PUSH_DIR, -n);
      else if (e.key === "ArrowRight") F = mul(PUSH_DIR, n);
      else if (e.key === "ArrowUp") F = mul(AWAY_DIR, n);
      else if (e.key === "ArrowDown") F = mul(AWAY_DIR, -n);
      else if (e.key === "Enter") { e.preventDefault(); handle.reset(); return; }
      if (!F) return;
      e.preventDefault();
      if (sim.mode !== "draft" && sim.mode !== "fallen") sim.shove(F, 0.2);
      wake();
    }
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointercancel", onCancel);
    canvas.addEventListener("keydown", onKey);

    var ro = new ResizeObserver(resize);
    ro.observe(container);
    var io = "IntersectionObserver" in window ? new IntersectionObserver(function (es) {
      onscreen = es[es.length - 1].isIntersecting;
      if (onscreen) wake(); else sleep();
    }) : null;
    if (io) io.observe(container);
    function onVis() { visible = !document.hidden; if (visible) wake(); else sleep(); }
    document.addEventListener("visibilitychange", onVis);

    var handle = {
      setTheme: function (t) { theme = Object.assign({}, theme, t || {}); draw(); },
      // A sideways shove, across the body: positive from the viewer's side (away from the viewer),
      // negative from the far side (towards the viewer).
      push: function (newtons) {
        if (!started) handle.start();
        if (sim.mode === "draft" || sim.mode === "fallen") return;
        sim.shove(mul(sim.sideDir(), +newtons || 0), 0.2);
        wake();
      },
      reset: function () { sim.demoAt = 0; sim.newEpisode(); draw(); wake(); },
      start: function () {
        if (!started) { started = true; sim.demoAt = 0; }
        paused = false; wake();
      },
      pause: function () { paused = true; sleep(); },
      destroy: function () {
        destroyed = true; sleep();
        ro.disconnect(); if (io) io.disconnect();
        document.removeEventListener("visibilitychange", onVis);
        if (canvas.parentNode) canvas.parentNode.removeChild(canvas);
      }
    };
    resize();
    setTimeout(function () { if (!destroyed && options.onEpisode) options.onEpisode(1); }, 0);
    wake();
    return handle;
  }

  root.DRLZHRobot = {
    mount: mount,
    stillSVG: stillSVG,
    themes: { light: LIGHT, dark: DARK },
    // For the test page and the contact sheets: the deterministic simulation and the drawing.
    _dev: { Sim: Sim, DT: DT, sideDir: function (sim) { return sim.sideDir(); }, makeCamera: makeCamera, buildScene: buildScene, drawScene: drawScene, PUSH_DIR: PUSH_DIR }
  };
})(typeof window !== "undefined" ? window : globalThis);
