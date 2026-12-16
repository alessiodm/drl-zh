/* Deep Reinforcement Learning: Zero to Hero. The page's behaviour: the header, the robot's stage,
   the copy buttons, the clips, the exercise cell, the map of the notebooks, the trailer.
   Everything it touches is already in the HTML; without this script the page reads the same. */
(function () {
  'use strict';

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const root = document.documentElement;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const SVGNS = 'http://www.w3.org/2000/svg';

  /* ---------- theme ---------- */
  let robot = null;
  // The robot takes its palette as an object: the page's CSS gives it (--robot-paper, --robot-ink,
  // --robot-pencil, --robot-floor, --robot-amber, --robot-shadow, as hex); else the robot's own
  // palette for the theme. Its scale comes from the CSS too (--robot-zoom).
  function robotZoom() {
    const z = parseFloat(getComputedStyle(root).getPropertyValue('--robot-zoom'));
    return z > 0 ? z : 1;
  }
  function robotTheme(t) {
    const cs = getComputedStyle(root);
    const own = {};
    ['paper', 'ink', 'pencil', 'floor', 'amber', 'shadow'].forEach((k) => {
      const v = cs.getPropertyValue('--robot-' + k).trim();
      if (v) own[k] = v;
    });
    if (own.paper) return own;
    const themes = window.DRLZHRobot && window.DRLZHRobot.themes;
    return themes ? (t === 'dark' ? themes.dark : themes.light) : undefined;
  }

  /* ---------- the robot (robot.js), or the still drawing if it is missing ---------- */
  const slot = $('#robot');
  const episodeLine = $('#episode-line');
  const pushes = $('#pushes');
  if (slot && window.DRLZHRobot && typeof window.DRLZHRobot.mount === 'function') {
    try {
      robot = window.DRLZHRobot.mount(slot, {
        theme: robotTheme('dark'),
        zoom: robotZoom(),
        reducedMotion: reducedMotion,
        onEpisode: (n) => { if (episodeLine) episodeLine.textContent = `Episode ${String(n).padStart(2, '0')}`; },
      });
      root.classList.add('robot-live');
      placeLight();
      if ('ResizeObserver' in window) new ResizeObserver(placeLight).observe(slot);
      if (pushes && robot && typeof robot.push === 'function') {
        pushes.hidden = false;
        // A shove across the body, from alternating sides; the harder one knocks it over.
        let side = 1;
        $('#push').addEventListener('click', () => { robot.push(80 * side); side = -side; });
        $('#push-hard').addEventListener('click', () => robot.push(140));
      }
    } catch (err) {
      robot = null;
      console.error('The robot could not start; the still drawing stays.', err);
    }
  }

  // The stage's light follows the robot's mark on the floor: the warm pool lies on it and the cone
  // falls on it. The robot's own camera says where the mark is, for this stage and this zoom.
  function placeLight() {
    const dev = window.DRLZHRobot && window.DRLZHRobot._dev;
    const stage = slot && slot.parentElement;
    if (!dev || !stage) return;
    const r = slot.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return;
    try {
      const scene = dev.buildScene(new dev.Sim(), dev.makeCamera(r.width, r.height, robotZoom()));
      const pool = scene.ops.find((o) => o.kind === 'pool');
      if (!pool) return;
      stage.style.setProperty('--pool-x', pool.c[0].toFixed(1) + 'px');
      stage.style.setProperty('--pool-y', pool.c[1].toFixed(1) + 'px');
    } catch (err) { /* the light keeps its default place */ }
  }

  /* ---------- the header: transparent over the stage, a bar once the stage has gone ---------- */
  const top = $('#top');
  const hero = $('#hero');
  if (top && hero && 'IntersectionObserver' in window) {
    new IntersectionObserver((entries) => {
      entries.forEach((e) => top.classList.toggle('solid', !e.isIntersecting));
    }, { rootMargin: '-72px 0px 0px 0px' }).observe(hero);
  }

  /* ---------- copy buttons ---------- */
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    const area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    area.remove();
    return ok ? Promise.resolve() : Promise.reject(new Error('copy failed'));
  }
  $$('.copy').forEach((button) => {
    button.addEventListener('click', () => {
      const pre = button.parentElement.querySelector('pre');
      const text = button.dataset.copy || (pre ? pre.innerText.replace(/\s+$/, '') : '');
      copyText(text).then(
        () => { button.textContent = 'Copied'; button.classList.add('done'); },
        () => { button.textContent = 'Select and copy'; }
      ).finally(() => setTimeout(() => { button.textContent = 'Copy'; button.classList.remove('done'); }, 1800));
    });
  });

  /* ---------- clips: play while the strip is on screen (posters with reduced motion); a click
     plays or pauses one ---------- */
  const frames = $$('.clip .frame');
  function labelFrame(f, v) {
    const name = f.closest('.clip').querySelector('figcaption b').textContent;
    f.setAttribute('aria-label', (v.paused ? 'Play the clip: ' : 'Pause the clip: ') + name);
  }
  frames.forEach((f) => {
    const v = f.querySelector('video');
    v.addEventListener('play', () => labelFrame(f, v));
    v.addEventListener('pause', () => labelFrame(f, v));
    labelFrame(f, v);
    f.addEventListener('click', () => {
      if (v.paused) { v.dataset.held = ''; const p = v.play(); if (p) p.catch(() => {}); }
      else { v.dataset.held = '1'; v.pause(); }
    });
  });
  if (!reducedMotion && 'IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        const v = e.target.querySelector('video');
        if (e.isIntersecting) { if (v.dataset.held !== '1') { const p = v.play(); if (p) p.catch(() => {}); } }
        else if (!v.paused) v.pause();
      });
    }, { threshold: 0.35 });
    frames.forEach((f) => io.observe(f));
  }

  /* ---------- the exercise cell ---------- */
  const cell = $('#cell');
  const toggle = $('#cell-toggle');
  if (cell && toggle) {
    toggle.hidden = false;
    toggle.addEventListener('click', () => {
      const showSolution = cell.dataset.view !== 'solution';
      cell.dataset.view = showSolution ? 'solution' : 'exercise';
      toggle.textContent = showSolution ? 'Show the exercise' : 'Show the solution';
    });
  }

  /* ---------- the map, drawn from the list ---------- */
  const syllabus = $('#syllabus');
  const mapHost = $('#map');
  if (syllabus && mapHost) buildMap();

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVGNS, tag);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(node);
    return node;
  }

  function buildMap() {
    const notebooks = $$('.nb', syllabus).map((li) => ({
      n: li.dataset.n,
      short: li.dataset.short,
      needs: (li.dataset.needs || '').split(/\s+/).filter(Boolean),
      track: li.closest('.group').dataset.track,
      title: li.querySelector('a').textContent.replace(/^\s*\d+\s*/, '').trim(),
      li: li,
    }));
    const byN = {};
    notebooks.forEach((d) => { byN[d.n] = d; });

    // Everything a notebook builds on, directly or not.
    function closure(n) {
      const seen = new Set();
      const stack = [n];
      while (stack.length) {
        const k = stack.pop();
        if (seen.has(k) || !byN[k]) continue;
        seen.add(k);
        byN[k].needs.forEach((m) => stack.push(m));
      }
      return seen;
    }

    // Layout: the foundations as a numbered line; from its last notebook a trunk goes down, and
    // each track branches off it to the right, in the order of the list.
    const W = 1184, FX0 = 40, FX1 = 620, FY = 64, ROW0 = 168, ROWH = 70, TX0 = 704, TDX = 168;
    const foundations = notebooks.filter((d) => d.track === 'Foundations');
    const tracks = [];
    notebooks.forEach((d) => {
      if (d.track === 'Foundations') return;
      let t = tracks.find((x) => x.name === d.track);
      if (!t) { t = { name: d.track, items: [] }; tracks.push(t); }
      t.items.push(d);
    });
    foundations.forEach((d, i) => { d.x = FX0 + (i * (FX1 - FX0)) / (foundations.length - 1); d.y = FY; });
    tracks.forEach((t, r) => {
      t.y = ROW0 + r * ROWH;
      t.items.forEach((d, j) => { d.x = TX0 + j * TDX; d.y = t.y; });
    });
    const H = tracks[tracks.length - 1].y + 48;

    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'group', 'aria-label': 'Map of the twenty notebooks' });
    const gLines = el('g', {}, svg);
    const gNodes = el('g', {}, svg);
    const lines = []; // {node, lit: (S, sel) => bool}

    function line(x1, y1, x2, y2, cls, litWhen) {
      const d = x1 === x2 ? `M${x1} ${y1}V${y2}` : `M${x1} ${y1}H${x2}`;
      const p = el('path', { d: d, class: cls }, gLines);
      lines.push({ node: p, litWhen: litWhen });
      return p;
    }
    function arrowHead(x, y, litWhen) {
      const p = el('path', { d: `M${x} ${y}l-9 -5v10z`, class: 'm-arrow' }, gLines);
      lines.push({ node: p, litWhen: litWhen });
    }

    const R = 17;
    el('text', { x: FX0 - R, y: FY - 34, class: 'm-track' }, svg).textContent = 'Foundations, in order';
    for (let i = 0; i + 1 < foundations.length; i++) {
      const a = foundations[i], b = foundations[i + 1];
      line(a.x + R, FY, b.x - R, FY, 'm-line', (S) => S.has(b.n));
    }
    // The trunk, down from the last foundation notebook to the last track.
    tracks.forEach((t, r) => {
      const yTop = r === 0 ? FY + R : tracks[r - 1].y;
      line(FX1, yTop, FX1, t.y, 'm-line', (S, sel) => {
        const s = byN[sel];
        if (!s || s.track === 'Foundations') return false;
        return tracks.findIndex((x) => x.name === s.track) >= r;
      });
      el('text', { x: FX1 - 22, y: t.y + 5, 'text-anchor': 'end', class: 'm-track' }, svg).textContent = t.name;
      // Along the row: solid with an arrow where a notebook builds on the previous one, dotted
      // where the notebooks of a track can be done in any order.
      const inRow = (S) => t.items.reduce((m, d, j) => (S.has(d.n) ? j : m), -1);
      t.items.forEach((d, j) => {
        const x0 = j === 0 ? FX1 : t.items[j - 1].x + R;
        const x1 = d.x - R;
        const builds = j > 0 && d.needs.indexOf(t.items[j - 1].n) >= 0;
        const lit = (S) => inRow(S) >= j;
        line(x0, t.y, x1 - (builds ? 2 : 0), t.y, j === 0 || builds ? 'm-line' : 'm-rail', lit);
        if (builds || j === 0) arrowHead(x1, t.y, lit);
      });
    });

    // The notebooks.
    notebooks.forEach((d) => {
      const g = el('g', {
        class: 'm-node', tabindex: '0', role: 'button', 'aria-pressed': 'false',
        'aria-label': `${d.n} ${d.title}: light what it builds on`,
      }, gNodes);
      el('circle', { cx: d.x, cy: d.y, r: R + 6, class: 'm-ring' }, g);
      el('circle', { cx: d.x, cy: d.y, r: R, class: 'm-dot' }, g);
      el('text', { x: d.x, y: d.y + 5, 'text-anchor': 'middle', class: 'm-num' }, g).textContent = d.n;
      // The trunk leaves the last foundation notebook downwards: its label goes beside the trunk.
      const beside = d === foundations[foundations.length - 1];
      el('text', beside
        ? { x: d.x + 10, y: d.y + R + 22, class: 'm-label' }
        : { x: d.x, y: d.y + R + 22, 'text-anchor': 'middle', class: 'm-label' }, g).textContent = d.short;
      d.node = g;
      g.addEventListener('click', () => select(d.n, true));
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select(d.n, true); }
      });
      d.li.addEventListener('focusin', () => select(d.n, false));
      d.li.addEventListener('click', (e) => { if (!e.target.closest('a')) select(d.n, true); });
    });

    // A panel in the empty corner of the map: the selected notebook, what it builds on, its links.
    const panel = document.createElement('div');
    panel.className = 'm-panel';
    panel.setAttribute('aria-live', 'polite');
    const idle = '<p class="m-panel-idle">Select a notebook on the map to see what it builds on.</p>';
    panel.innerHTML = idle;
    mapHost.appendChild(panel);
    function range(ns) {
      // 00 01 02 ... 07 -> "00 to 07"
      const out = [];
      ns.forEach((n) => {
        const last = out[out.length - 1];
        if (last && +n === +last[1] + 1 && byN[n].track === byN[last[0]].track) last[1] = n; else out.push([n, n]);
      });
      return out.map(([a, b]) => (a === b ? a : `${a} to ${b}`)).join(', ');
    }
    function fillPanel(n, S) {
      if (!n) { panel.innerHTML = idle; return; }
      const d = byN[n];
      const name = d.li.querySelector('a').getAttribute('href').split('/').pop();
      const before = Array.from(S).filter((k) => k !== n).sort();
      const links = [`<a href="${d.li.querySelector('a').getAttribute('href')}">The exercise</a>`];
      if (d.li.dataset.solution !== 'none') links.push(`<a href="https://github.com/alessiodm/drl-zh/blob/main/solution/${name}">The solution</a>`);
      panel.innerHTML = `<p class="m-panel-title"><span>${d.n}</span> ${d.title}</p>` +
        `<p>${d.li.querySelector('p').innerHTML}</p>` +
        `<p class="m-panel-needs">${before.length ? 'Builds on ' + range(before) + '.' : 'The first notebook.'}</p>` +
        `<p class="m-panel-links">${links.join('')}</p>`;
    }

    let selected = null;
    function select(n, toggleOff) {
      if (toggleOff && selected === n) n = null;
      selected = n;
      const S = n ? closure(n) : new Set();
      notebooks.forEach((d) => {
        const lit = S.has(d.n);
        d.node.classList.toggle('lit', lit);
        d.node.classList.toggle('sel', d.n === n);
        d.node.setAttribute('aria-pressed', String(d.n === n));
        d.li.classList.toggle('lit', lit);
        d.li.classList.toggle('sel', d.n === n);
      });
      lines.forEach((l) => l.node.classList.toggle('lit', !!n && l.litWhen(S, n)));
      fillPanel(n, S);
    }

    mapHost.appendChild(svg);

    // A link to #nb-13 selects notebook 13.
    function fromHash() {
      const m = /^#nb-(\d\d)$/.exec(location.hash);
      if (m && byN[m[1]]) { select(m[1], false); showGroup(byN[m[1]].li); }
    }
    // The row lands under the header; when its group fits on the screen, its heading shows too.
    function showGroup(li) {
      requestAnimationFrame(() => {
        const top = li.closest('.group').querySelector('h3').getBoundingClientRect().top;
        const bottom = li.getBoundingClientRect().bottom;
        const pad = parseFloat(getComputedStyle(root).scrollPaddingTop) || 0;
        if (top < pad && bottom - top <= innerHeight - pad) window.scrollBy(0, top - pad);
      });
    }
    window.addEventListener('hashchange', fromHash);
    fromHash();
  }

  /* ---------- the trailer: YouTube loads only on click ---------- */
  const poster = $('#video-poster');
  if (poster) {
    poster.addEventListener('click', (e) => {
      e.preventDefault();
      const frame = document.createElement('iframe');
      frame.src = 'https://www.youtube-nocookie.com/embed/kdmickVUd3c?autoplay=1&rel=0';
      frame.title = 'Deep Reinforcement Learning: Zero to Hero, the trailer';
      frame.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
      frame.allowFullscreen = true;
      poster.parentElement.replaceChildren(frame);
      frame.focus();
    });
  }
})();
