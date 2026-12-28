/* ═══════════════════════════════════════════════════════════════════════════
   AURELIUS — Analog Quant Zine & CRT FX Engine
   Single requestAnimationFrame manager:
     • #bg-canvas halftone ripple, oscilloscope waves, dust & registration ticks
     • #globeCanvas interactive 3D wireframe Global Markets Globe (10 markets)
     • #terrainCanvas isometric wireframe market terrain + radial fisheye warp
     • #bootWireframeCanvas rotating octahedron resolving during inference boot
     • Fisheye dock magnification on .market-tab / .symbol-chip
     • Scroll-velocity micro-bend on torn dividers & ticker ribbon
     • Procedural radial fisheye displacement map & Blueprint draw-on observer
     • Floating FX Dial state manager (Full Zine FX <-> Calm Reading Mode)
   ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  'use strict';

  const FX_STORAGE_KEY = 'aurelius-fx-mode';
  const systemReduced = () =>
    window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const isCoarsePointer = () =>
    window.matchMedia && window.matchMedia('(hover: none)').matches;
  const isLightTheme = () =>
    document.documentElement.classList.contains('light-theme');
  const isCalmMode = () =>
    document.documentElement.dataset.fxMode === 'calm';

  // ── FX DIAL STATE ──────────────────────────────────────────────────────────
  function getInitialFxMode() {
    try {
      const saved = localStorage.getItem(FX_STORAGE_KEY);
      if (saved === 'full' || saved === 'calm') return saved;
    } catch (e) {}
    return systemReduced() ? 'calm' : 'full';
  }

  function applyFxMode(mode, persist = true) {
    const clean = mode === 'calm' ? 'calm' : 'full';
    document.documentElement.dataset.fxMode = clean;
    if (persist) {
      try {
        localStorage.setItem(FX_STORAGE_KEY, clean);
      } catch (e) {}
    }
    const dial = document.getElementById('fxDialToggle');
    if (dial) {
      const full = clean === 'full';
      dial.setAttribute('aria-pressed', String(!full));
      dial.classList.toggle('is-calm', !full);
      const modeLbl = dial.querySelector('.fx-dial-mode');
      if (modeLbl) modeLbl.textContent = full ? 'FULL FX' : 'CALM';
      dial.title = full
        ? 'Switch to Calm Reading Mode (pauses ambient canvas & fisheye motion)'
        : 'Switch to Full Zine FX mode';
    }
    document.dispatchEvent(new CustomEvent('aurelius:fx-mode-change', { detail: { mode: clean } }));
  }

  function initFxDial() {
    applyFxMode(getInitialFxMode(), false);
    const dial = document.getElementById('fxDialToggle');
    if (dial) {
      dial.addEventListener('click', () => {
        applyFxMode(isCalmMode() ? 'full' : 'calm', true);
      });
    }
  }

  // ── SHARED POINTER STATE ───────────────────────────────────────────────────
  const mouse = { x: -9999, y: -9999, active: false, nx: 0, ny: 0 };
  window.addEventListener('pointermove', (e) => {
    mouse.x = e.clientX;
    mouse.y = e.clientY;
    mouse.nx = (e.clientX / Math.max(window.innerWidth, 1)) * 2 - 1;
    mouse.ny = (e.clientY / Math.max(window.innerHeight, 1)) * 2 - 1;
    mouse.active = true;
  }, { passive: true });
  document.addEventListener('pointerleave', () => {
    mouse.active = false;
  }, { passive: true });

  // ── REGISTERED ANIMATORS (demand-driven single RAF manager) ───────────────
  const animators = [];
  let rafId = null;
  let lastTs = 0;

  function tick(ts) {
    rafId = null;
    if (document.hidden) return;
    const dt = lastTs ? Math.min(50, ts - lastTs) : 16.67;
    lastTs = ts;
    let keepGoing = false;
    for (let i = 0; i < animators.length; i++) {
      if (animators[i](ts, dt)) keepGoing = true;
    }
    if (keepGoing && !document.hidden) {
      rafId = requestAnimationFrame(tick);
    }
  }

  function ensureRaf() {
    if (rafId == null && !document.hidden) {
      lastTs = 0;
      rafId = requestAnimationFrame(tick);
    }
  }

  window.aureliusKickFx = ensureRaf;

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) ensureRaf();
  });
  window.addEventListener('scroll', ensureRaf, { passive: true });
  window.addEventListener('resize', ensureRaf, { passive: true });
  document.addEventListener('aurelius:fx-mode-change', ensureRaf);
  document.addEventListener('aurelius:theme-change', ensureRaf);

  // ── 1. LIVING BACKGROUND CANVAS (#bg-canvas) ───────────────────────────────
  function setupBgCanvas() {
    const canvas = document.getElementById('bg-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const coverEl = document.getElementById('cover-page');
    const dotCanvas = document.createElement('canvas');
    const dotCtx = dotCanvas.getContext('2d');

    let w = 0, h = 0, coverH = window.innerHeight, spacing = 38;
    let dotDirty = true;
    let lastDrawTs = 0;
    const dust = [];
    const crosshairs = [];

    function rebuildDotGrid(light) {
      spacing = w < 700 ? 44 : 38;
      dotCanvas.width = Math.max(1, w);
      dotCanvas.height = Math.max(1, h + spacing * 2);
      dotCtx.clearRect(0, 0, dotCanvas.width, dotCanvas.height);
      dotCtx.fillStyle = light ? 'rgba(21, 21, 19, 0.085)' : 'rgba(217, 230, 255, 0.06)';
      for (let gx = spacing * 0.5; gx < w + spacing; gx += spacing) {
        const stagger = ((Math.floor(gx / spacing) % 2) * spacing) / 2;
        for (let gy = stagger; gy < dotCanvas.height; gy += spacing) {
          dotCtx.fillRect(gx - 0.525, gy - 0.525, 1.05, 1.05);
        }
      }
      dotDirty = false;
    }

    function resize() {
      // Cap DPR at 1 for ambient background halftone dots & waves (75% less GPU fill on Retina)
      w = window.innerWidth;
      h = window.innerHeight;
      coverH = coverEl ? coverEl.offsetHeight : h;
      canvas.width = Math.max(1, w);
      canvas.height = Math.max(1, h);
      canvas.style.width = w + 'px';
      canvas.style.height = h + 'px';
      dotDirty = true;
    }
    resize();
    window.addEventListener('resize', resize, { passive: true });

    for (let i = 0; i < 30; i++) {
      dust.push({
        x: Math.random() * 1920,
        y: Math.random() * 1080,
        vx: (Math.random() - 0.5) * 0.22,
        vy: -0.06 - Math.random() * 0.18,
        r: Math.random() * 1.9 + 0.6,
        a: Math.random() * 0.34 + 0.08,
        kind: i % 3 === 0 ? 'amber' : (i % 5 === 0 ? 'chalk' : 'green'),
      });
    }
    for (let i = 0; i < 10; i++) {
      crosshairs.push({
        x: Math.random() * 1920,
        y: Math.random() * 1080,
        vx: (Math.random() - 0.5) * 0.08,
        vy: (Math.random() - 0.5) * 0.08,
        size: 5 + Math.random() * 5,
      });
    }

    let phase = 0;
    let drewCalmSnapshot = false;

    function drawStaticOrFrame(ts, dt) {
      const calm = isCalmMode();
      const scrollY = window.scrollY || 0;

      // Skip painting completely while opaque #cover-page fills the viewport
      if (coverEl && scrollY < Math.max(0, coverH - 24)) {
        return false;
      }

      if (calm && drewCalmSnapshot) return false;

      // Throttle ambient background canvas to ~30fps
      if (!calm && ts - lastDrawTs < 32) {
        return true;
      }
      lastDrawTs = ts;

      const light = isLightTheme();
      if (dotDirty) rebuildDotGrid(light);
      if (!calm) phase += Math.min(dt, 50) * 0.001;

      ctx.clearRect(0, 0, w, h);

      // Blit pre-baked halftone dot-screen layer
      const offsetY = -(scrollY * 0.12) % spacing;
      ctx.drawImage(dotCanvas, 0, offsetY - spacing);

      // Cursor ripple dots strictly within the 170px interaction radius
      if (!calm && mouse.active && !isCoarsePointer()) {
        const radius = 170;
        const startGx = Math.max(spacing * 0.5, Math.floor((mouse.x - radius) / spacing) * spacing + spacing * 0.5);
        const endGx = Math.min(w + spacing, mouse.x + radius + spacing);
        ctx.fillStyle = light ? 'rgba(11, 107, 58, 0.24)' : 'rgba(57, 255, 136, 0.26)';
        ctx.beginPath();
        for (let gx = startGx; gx <= endGx; gx += spacing) {
          const stagger = ((Math.floor(gx / spacing) % 2) * spacing) / 2;
          const baseY = offsetY + stagger;
          const minGy = Math.floor((mouse.y - radius - baseY) / spacing) * spacing + baseY;
          for (let gy = minGy; gy <= mouse.y + radius; gy += spacing) {
            const dx = gx - mouse.x;
            const dy = gy - mouse.y;
            const distSq = dx * dx + dy * dy;
            if (distSq < radius * radius) {
              const dist = Math.sqrt(distSq);
              const f = 1 - dist / radius;
              const ripple = Math.sin(dist * 0.07 - phase * 4.5) * 0.35 + 0.65;
              const r = 1.05 + f * f * 2.2 * ripple;
              ctx.moveTo(gx + r, gy);
              ctx.arc(gx, gy, r, 0, Math.PI * 2);
            }
          }
        }
        ctx.fill();
      }

      // Oscilloscope / tape waves drifting along bottom & mid edges
      const waves = light
        ? [
            { y: h * 0.84, amp: 24, freq: 0.007, spd: 0.7, col: 'rgba(11, 107, 58, 0.10)', lw: 1.4 },
            { y: h * 0.89, amp: 16, freq: 0.011, spd: -0.5, col: 'rgba(184, 93, 0, 0.09)', lw: 1.0 },
            { y: h * 0.22, amp: 12, freq: 0.009, spd: 0.35, col: 'rgba(29, 60, 120, 0.06)', lw: 0.9 },
          ]
        : [
            { y: h * 0.84, amp: 28, freq: 0.007, spd: 0.8, col: 'rgba(57, 255, 136, 0.11)', lw: 1.4 },
            { y: h * 0.89, amp: 18, freq: 0.011, spd: -0.55, col: 'rgba(255, 186, 66, 0.09)', lw: 1.0 },
            { y: h * 0.20, amp: 13, freq: 0.009, spd: 0.38, col: 'rgba(217, 230, 255, 0.06)', lw: 0.85 },
          ];
      for (const wv of waves) {
        const yShift = wv.y + Math.sin(scrollY * 0.002 + wv.spd) * 14;
        ctx.beginPath();
        ctx.strokeStyle = wv.col;
        ctx.lineWidth = wv.lw;
        for (let x = 0; x <= w; x += 12) {
          const y =
            yShift +
            Math.sin(x * wv.freq + phase * wv.spd) * wv.amp +
            Math.sin(x * wv.freq * 2.3 - phase * 1.1) * (wv.amp * 0.25);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // Blueprint registration crosshairs
      ctx.strokeStyle = light ? 'rgba(29, 60, 120, 0.14)' : 'rgba(217, 230, 255, 0.10)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const ch of crosshairs) {
        if (!calm) {
          ch.x = (ch.x + ch.vx + w) % w;
          ch.y = (ch.y + ch.vy + h) % h;
        }
        const cx = ch.x % w;
        const cy = ch.y % h;
        const s = ch.size;
        ctx.moveTo(cx - s, cy);
        ctx.lineTo(cx + s, cy);
        ctx.moveTo(cx, cy - s);
        ctx.lineTo(cx, cy + s);
      }
      ctx.stroke();

      // Drifting phosphor dust
      for (const p of dust) {
        if (!calm) {
          p.x = (p.x + p.vx + w) % w;
          p.y = (p.y + p.vy + h) % h;
        }
        const px = p.x % w;
        const py = p.y % h;
        ctx.beginPath();
        ctx.arc(px, py, p.r, 0, Math.PI * 2);
        if (light) {
          ctx.fillStyle = p.kind === 'amber'
            ? `rgba(184, 93, 0, ${p.a * 0.6})`
            : `rgba(11, 107, 58, ${p.a * 0.5})`;
        } else {
          ctx.fillStyle = p.kind === 'amber'
            ? `rgba(255, 186, 66, ${p.a})`
            : p.kind === 'chalk'
              ? `rgba(217, 230, 255, ${p.a * 0.7})`
              : `rgba(57, 255, 136, ${p.a})`;
        }
        ctx.fill();
      }

      drewCalmSnapshot = calm;
      return !calm;
    }

    document.addEventListener('aurelius:fx-mode-change', () => { drewCalmSnapshot = false; });
    document.addEventListener('aurelius:theme-change', () => { drewCalmSnapshot = false; dotDirty = true; });
    animators.push(drawStaticOrFrame);
  }

  // ── 2. INTERACTIVE WIREFRAME GLOBAL MARKETS GLOBE (#globeCanvas) ───────────
  const MARKETS = {
    ALL:       { label: 'ALL · 10 global markets · 140+ tickers', lat: 26, lon: 15, autoSpin: true },
    US:        { label: 'US · S&P 500 (SPY) benchmark · NYSE/NASDAQ ($)', lat: 40.7, lon: -74.0 },
    India:     { label: 'India · NIFTY 50 benchmark · NSE (₹)', lat: 19.1, lon: 72.9 },
    Europe:    { label: 'Europe · EURO STOXX 50 · XETRA / Euronext (€)', lat: 50.1, lon: 8.7 },
    UK:        { label: 'UK · FTSE 100 benchmark · LSE (£)', lat: 51.5, lon: -0.1 },
    Japan:     { label: 'Japan · Nikkei 225 benchmark · TSE (¥)', lat: 35.7, lon: 139.7 },
    Canada:    { label: 'Canada · TSX Composite · TSX (C$)', lat: 43.7, lon: -79.4 },
    Australia: { label: 'Australia · ASX 200 benchmark · ASX (A$)', lat: -33.9, lon: 151.2 },
    Asia:      { label: 'SG / HK · SGX & HKEX · DBS & AIA (S$/HK$)', lat: 12.0, lon: 109.0 },
    Crypto:    { label: 'Crypto · 24/7 BTC-USD · Global Decentralized ($)', lat: 14.0, lon: -20.0, orbit: true },
  };

  const GLOBE_NODES = [
    { key: 'US',        code: 'US',  lat: 40.7,  lon: -74.0 },
    { key: 'India',     code: 'IN',  lat: 19.1,  lon: 72.9 },
    { key: 'Europe',    code: 'EU',  lat: 50.1,  lon: 8.7 },
    { key: 'UK',        code: 'UK',  lat: 51.5,  lon: -0.1 },
    { key: 'Japan',     code: 'JP',  lat: 35.7,  lon: 139.7 },
    { key: 'Canada',    code: 'CA',  lat: 43.7,  lon: -79.4 },
    { key: 'Australia', code: 'AU',  lat: -33.9, lon: 151.2 },
    { key: 'Asia',      code: 'SG',  lat: 1.3,   lon: 103.8 },
    { key: 'Asia',      code: 'HK',  lat: 22.3,  lon: 114.2 },
  ];

  function setupMarketsGlobe() {
    const canvas = document.getElementById('globeCanvas');
    const readout = document.getElementById('globeReadout');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let w = 0, h = 0, dpr = 1;
    let visible = false;
    let calmSettled = false;
    let activeKey = 'ALL';
    let lon = 15 * Math.PI / 180;
    let lat = 24 * Math.PI / 180;
    let targetLon = lon;
    let targetLat = lat;
    let dragging = false;
    let dragX = 0, dragY = 0;
    let hoverLocal = { x: 0.5, y: 0.5, active: false };

    function resize() {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      w = rect.width;
      h = rect.height;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      calmSettled = false;
    }
    resize();
    window.addEventListener('resize', resize, { passive: true });

    window.setGlobeMarket = function (key) {
      activeKey = MARKETS[key] ? key : 'ALL';
      const m = MARKETS[activeKey];
      targetLon = m.lon * Math.PI / 180;
      targetLat = Math.max(-0.9, Math.min(0.9, m.lat * Math.PI / 180));
      calmSettled = false;
      if (readout) readout.textContent = m.label;
      ensureRaf();
    };

    canvas.addEventListener('pointerdown', (e) => {
      dragging = true;
      calmSettled = false;
      dragX = e.clientX;
      dragY = e.clientY;
      canvas.setPointerCapture && canvas.setPointerCapture(e.pointerId);
      ensureRaf();
    });
    canvas.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      hoverLocal.x = (e.clientX - r.left) / Math.max(r.width, 1);
      hoverLocal.y = (e.clientY - r.top) / Math.max(r.height, 1);
      hoverLocal.active = true;
      if (dragging) {
        const dx = e.clientX - dragX;
        const dy = e.clientY - dragY;
        dragX = e.clientX;
        dragY = e.clientY;
        targetLon -= dx * 0.012;
        targetLat = Math.max(-1.05, Math.min(1.05, targetLat + dy * 0.012));
        lon = targetLon;
        lat = targetLat;
        calmSettled = false;
        ensureRaf();
      }
    });
    const endDrag = () => { dragging = false; };
    canvas.addEventListener('pointerup', endDrag);
    canvas.addEventListener('pointercancel', endDrag);
    canvas.addEventListener('pointerleave', () => { dragging = false; hoverLocal.active = false; });

    if ('IntersectionObserver' in window) {
      new IntersectionObserver((entries) => {
        visible = entries.some(en => en.isIntersecting);
        if (visible) {
          calmSettled = false;
          ensureRaf();
        }
      }, { threshold: 0.05 }).observe(canvas);
    } else {
      visible = true;
    }

    document.addEventListener('aurelius:fx-mode-change', () => { calmSettled = false; });
    document.addEventListener('aurelius:theme-change', () => { calmSettled = false; });

    function project(degLat, degLon, radius, cx, cy, curLon, curLat, fisheye) {
      const phi = degLat * Math.PI / 180;
      const lam = degLon * Math.PI / 180 - curLon;
      const x3 = Math.cos(phi) * Math.sin(lam);
      const y3 = Math.sin(phi) * Math.cos(curLat) - Math.cos(phi) * Math.cos(lam) * Math.sin(curLat);
      const z3 = Math.sin(phi) * Math.sin(curLat) + Math.cos(phi) * Math.cos(lam) * Math.cos(curLat);

      let px = x3 * radius;
      let py = -y3 * radius;

      // Playful radial fisheye bulge toward hover point
      if (fisheye && hoverLocal.active && !isCalmMode() && !isCoarsePointer()) {
        const hx = (hoverLocal.x - 0.5) * w;
        const hy = (hoverLocal.y - 0.5) * h;
        const dx = px - hx;
        const dy = py - hy;
        const dist = Math.hypot(dx, dy);
        if (dist < radius * 0.72) {
          const boost = 1 + (1 - dist / (radius * 0.72)) * 0.14;
          px = hx + dx * boost;
          py = hy + dy * boost;
        }
      }

      return { x: cx + px, y: cy + py, z: z3 };
    }

    function drawGlobe(ts, dt) {
      if (!visible) return false;
      if (!w || !h) { resize(); if (!w || !h) return false; }
      const light = isLightTheme();
      const calm = isCalmMode();
      const now = ts * 0.001;

      if (calm && calmSettled && !dragging) {
        const remLon = Math.abs((((targetLon - lon + Math.PI * 3) % (Math.PI * 2)) - Math.PI));
        const remLat = Math.abs(targetLat - lat);
        if (remLon < 0.002 && remLat < 0.002) return false;
      }

      if (!dragging) {
        if (MARKETS[activeKey]?.autoSpin && !calm) {
          targetLon += dt * 0.00028;
        }
        // Shortest-angle longitude ease
        let diffLon = ((targetLon - lon + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
        lon += diffLon * (calm ? 0.25 : 0.065);
        lat += (targetLat - lat) * (calm ? 0.25 : 0.07);
      }

      ctx.clearRect(0, 0, w, h);
      const cx = w * 0.5;
      const cy = h * 0.5;
      const R = Math.min(w, h) * 0.39;

      const wireCol = light ? 'rgba(29, 60, 120, 0.24)' : 'rgba(57, 255, 136, 0.20)';
      const wireBack = light ? 'rgba(29, 60, 120, 0.08)' : 'rgba(217, 230, 255, 0.06)';
      const rimCol = light ? 'rgba(11, 107, 58, 0.55)' : 'rgba(57, 255, 136, 0.50)';
      const accentCol = light ? '#b85d00' : '#ffba42';
      const primaryCol = light ? '#0b6b3a' : '#39ff88';

      // Subtle CRT radar rings behind globe
      ctx.save();
      ctx.strokeStyle = light ? 'rgba(11, 107, 58, 0.12)' : 'rgba(57, 255, 136, 0.12)';
      ctx.setLineDash([3, 5]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, R * 1.18, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Wireframe latitudes
      for (let gl = -60; gl <= 60; gl += 30) {
        ctx.beginPath();
        let started = false;
        for (let go = -180; go <= 180; go += 10) {
          const p = project(gl, go, R, cx, cy, lon, lat, true);
          if (p.z > -0.1) {
            if (!started) { ctx.moveTo(p.x, p.y); started = true; }
            else ctx.lineTo(p.x, p.y);
          } else {
            started = false;
          }
        }
        ctx.strokeStyle = gl === 0 ? (light ? 'rgba(11,107,58,0.34)' : 'rgba(57,255,136,0.34)') : wireCol;
        ctx.lineWidth = gl === 0 ? 1.15 : 0.8;
        ctx.stroke();
      }

      // Wireframe longitudes
      for (let go = -180; go < 180; go += 30) {
        ctx.beginPath();
        let started = false;
        for (let gl = -80; gl <= 80; gl += 8) {
          const p = project(gl, go, R, cx, cy, lon, lat, true);
          if (p.z > -0.1) {
            if (!started) { ctx.moveTo(p.x, p.y); started = true; }
            else ctx.lineTo(p.x, p.y);
          } else {
            started = false;
          }
        }
        ctx.strokeStyle = wireCol;
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }

      // Faint horizon backface circle
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.strokeStyle = rimCol;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      // Orbital ring for 24/7 Crypto market
      ctx.save();
      ctx.beginPath();
      const orbitTilt = -0.32;
      for (let i = 0; i <= 64; i++) {
        const a = (i / 64) * Math.PI * 2 + (calm ? 0 : now * 0.2);
        const ox = Math.cos(a) * R * 1.14;
        const oy = Math.sin(a) * R * 0.36;
        const rx = cx + ox * Math.cos(orbitTilt) - oy * Math.sin(orbitTilt);
        const ry = cy + ox * Math.sin(orbitTilt) + oy * Math.cos(orbitTilt);
        if (i === 0) ctx.moveTo(rx, ry);
        else ctx.lineTo(rx, ry);
      }
      ctx.strokeStyle = activeKey === 'Crypto'
        ? accentCol
        : (light ? 'rgba(184, 93, 0, 0.20)' : 'rgba(255, 186, 66, 0.22)');
      ctx.lineWidth = activeKey === 'Crypto' ? 1.8 : 0.8;
      ctx.setLineDash([4, 4]);
      ctx.stroke();
      ctx.restore();

      // Arc connecting active hub to US/London reference node
      const activeNodes = GLOBE_NODES.filter(n => n.key === activeKey);
      if (activeNodes.length) {
        const origin = activeNodes[0];
        const ref = GLOBE_NODES[0].key === activeKey ? GLOBE_NODES[2] : GLOBE_NODES[0];
        const p1 = project(origin.lat, origin.lon, R, cx, cy, lon, lat, false);
        const p2 = project(ref.lat, ref.lon, R, cx, cy, lon, lat, false);
        if (p1.z > -0.25 && p2.z > -0.25) {
          const midX = (p1.x + p2.x) * 0.5;
          const midY = (p1.y + p2.y) * 0.5 - 22;
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.quadraticCurveTo(midX, midY, p2.x, p2.y);
          ctx.strokeStyle = accentCol;
          ctx.lineWidth = 1.3;
          ctx.stroke();
        }
      }

      // Draw market nodes
      ctx.font = '600 9px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      for (const n of GLOBE_NODES) {
        const p = project(n.lat, n.lon, R, cx, cy, lon, lat, true);
        const isActive = activeKey === n.key || activeKey === 'ALL';
        const isFocus = activeKey === n.key;
        if (p.z < -0.15) {
          ctx.beginPath();
          ctx.arc(p.x, p.y, 1.8, 0, Math.PI * 2);
          ctx.fillStyle = wireBack;
          ctx.fill();
          continue;
        }
        const pulse = calm ? 1 : (0.85 + Math.sin(now * 4 + n.lat) * 0.35);
        if (isFocus) {
          ctx.beginPath();
          ctx.arc(p.x, p.y, 8 * pulse, 0, Math.PI * 2);
          ctx.strokeStyle = accentCol;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(p.x, p.y, isFocus ? 4.2 : (isActive ? 2.9 : 2.1), 0, Math.PI * 2);
        ctx.fillStyle = isFocus ? accentCol : primaryCol;
        ctx.fill();

        if (isFocus || (activeKey === 'ALL' && p.z > 0.35)) {
          ctx.fillStyle = light ? '#151513' : '#ece5d5';
          ctx.fillText(n.code, p.x, p.y - 8);
        }
      }

      // Orbiting BTC marker
      const ba = (calm ? 0.8 : now * 0.9);
      const box = Math.cos(ba) * R * 1.14;
      const boy = Math.sin(ba) * R * 0.36;
      const bx = cx + box * Math.cos(orbitTilt) - boy * Math.sin(orbitTilt);
      const by = cy + box * Math.sin(orbitTilt) + boy * Math.cos(orbitTilt);
      ctx.beginPath();
      ctx.arc(bx, by, activeKey === 'Crypto' ? 4.6 : 2.5, 0, Math.PI * 2);
      ctx.fillStyle = accentCol;
      ctx.fill();
      if (activeKey === 'Crypto') {
        ctx.fillStyle = light ? '#151513' : '#ece5d5';
        ctx.fillText('BTC', bx, by - 8);
      }

      if (calm && !dragging) {
        const remLon = Math.abs((((targetLon - lon + Math.PI * 3) % (Math.PI * 2)) - Math.PI));
        const remLat = Math.abs(targetLat - lat);
        calmSettled = remLon < 0.002 && remLat < 0.002;
        return !calmSettled;
      }
      return true;
    }

    animators.push(drawGlobe);
  }

  // ── 3. ISOMETRIC WIREFRAME MARKET TERRAIN (#terrainCanvas) ─────────────────
  function setupTerrainCanvas() {
    const canvas = document.getElementById('terrainCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let w = 0, h = 0, dpr = 1;
    let visible = true;
    const hover = { x: 0.5, y: 0.5, active: false };

    function resize() {
      const r = canvas.getBoundingClientRect();
      if (!r.width || !r.height) return;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = r.width;
      h = r.height;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener('resize', resize, { passive: true });

    canvas.parentElement.addEventListener('pointermove', (e) => {
      const r = canvas.getBoundingClientRect();
      hover.x = (e.clientX - r.left) / Math.max(r.width, 1);
      hover.y = (e.clientY - r.top) / Math.max(r.height, 1);
      hover.active = true;
    });
    canvas.parentElement.addEventListener('pointerleave', () => {
      hover.active = false;
    });

    if ('IntersectionObserver' in window) {
      new IntersectionObserver((entries) => {
        visible = entries.some(en => en.isIntersecting);
      }, { threshold: 0.05 }).observe(canvas);
    }

    const COLS = 28;
    const ROWS = 9;

    function drawTerrain(ts) {
      if (!visible) return;
      if (!w || !h) { resize(); if (!w || !h) return; }
      const light = isLightTheme();
      const calm = isCalmMode();
      const t = calm ? 1.4 : ts * 0.0012;

      ctx.clearRect(0, 0, w, h);

      const tiltX = hover.active && !calm ? (hover.x - 0.5) * 28 : 0;
      const tiltY = hover.active && !calm ? (hover.y - 0.5) * 10 : 0;

      // Subtle horizon glow line
      ctx.strokeStyle = light ? 'rgba(11, 107, 58, 0.16)' : 'rgba(57, 255, 136, 0.18)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h * 0.24);
      ctx.lineTo(w, h * 0.24);
      ctx.stroke();

      // Isometric wireframe surface rows
      const gridPts = [];
      for (let r = 0; r < ROWS; r++) {
        const depth = r / (ROWS - 1);
        const persp = 0.52 + depth * 0.54;
        const rowPts = [];
        for (let c = 0; c < COLS; c++) {
          const u = c / (COLS - 1);
          const ridge =
            Math.sin(u * 9.5 + t + r * 0.52) * 11 +
            Math.cos(u * 17.0 - t * 0.7 + r * 0.9) * 5.2 +
            (u > 0.35 && u < 0.75 ? -Math.sin((u - 0.35) / 0.4 * Math.PI) * 11 : 0);

          let px = w * 0.5 + (u - 0.5) * w * 1.06 * persp + tiltX * (1 - depth) * 0.5;
          let py = h * (0.28 + depth * 0.64) + ridge * persp + tiltY * (depth - 0.3);

          // Radial fisheye bulge near cursor
          if (hover.active && !calm && !isCoarsePointer()) {
            const hx = hover.x * w;
            const hy = hover.y * h;
            const dist = Math.hypot(px - hx, py - hy);
            if (dist < 85) {
              const f = 1 - dist / 85;
              py -= f * f * 15;
              px += (px - hx) * f * 0.18;
            }
          }
          rowPts.push({ x: px, y: py });
        }
        gridPts.push(rowPts);
      }

      // Draw longitudinal lines
      for (let c = 0; c < COLS; c += 2) {
        ctx.beginPath();
        for (let r = 0; r < ROWS; r++) {
          const p = gridPts[r][c];
          if (r === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        }
        ctx.strokeStyle = light ? 'rgba(29, 60, 120, 0.18)' : 'rgba(217, 230, 255, 0.14)';
        ctx.lineWidth = 0.75;
        ctx.stroke();
      }

      // Draw contour rows with front phosphor emphasis
      for (let r = 0; r < ROWS; r++) {
        const depth = r / (ROWS - 1);
        ctx.beginPath();
        for (let c = 0; c < COLS; c++) {
          const p = gridPts[r][c];
          if (c === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        }
        if (light) {
          ctx.strokeStyle = r === ROWS - 1
            ? 'rgba(11, 107, 58, 0.90)'
            : `rgba(11, 107, 58, ${(0.18 + depth * 0.55).toFixed(2)})`;
        } else {
          ctx.strokeStyle = r === ROWS - 1
            ? 'rgba(57, 255, 136, 0.95)'
            : r === ROWS - 3
              ? 'rgba(255, 186, 66, 0.55)'
              : `rgba(57, 255, 136, ${(0.12 + depth * 0.48).toFixed(2)})`;
        }
        ctx.lineWidth = r === ROWS - 1 ? 1.8 : 0.95;
        ctx.stroke();
      }
    }

    animators.push(drawTerrain);
  }

  // ── 4. WIREFRAME LOADING OCTAHEDRON (#bootWireframeCanvas) ─────────────────
  function setupBootWireframe() {
    const canvas = document.getElementById('bootWireframeCanvas');
    const loadingView = document.getElementById('loading-view');
    const loadProgress = document.getElementById('loadProgress');
    if (!canvas || !loadingView) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const verts = [
      [0, 1.15, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1], [0, -1.15, 0],
    ];
    const edges = [
      [0, 1], [0, 2], [0, 3], [0, 4],
      [5, 1], [5, 2], [5, 3], [5, 4],
      [1, 2], [2, 3], [3, 4], [4, 1],
    ];

    function drawBoot(ts) {
      if (!loadingView.classList.contains('show')) return false;
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const size = 128;
      if (canvas.width !== size * dpr) {
        canvas.width = size * dpr;
        canvas.height = size * dpr;
        canvas.style.width = size + 'px';
        canvas.style.height = size + 'px';
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size, size);

      const light = isLightTheme();
      const primary = light ? '#0b6b3a' : '#39ff88';
      const amber = light ? '#b85d00' : '#ffba42';
      const pct = loadProgress ? (parseFloat(loadProgress.style.width) || 10) / 100 : 0.4;
      const t = isCalmMode() ? 0.6 : ts * 0.0014;
      const cx = size / 2;
      const cy = size / 2;
      const scale = 36;

      // Reticle frame
      ctx.strokeStyle = light ? 'rgba(21,21,19,0.22)' : 'rgba(217,230,255,0.20)';
      ctx.lineWidth = 1;
      const b = 10;
      ctx.beginPath();
      ctx.moveTo(b, b + 12); ctx.lineTo(b, b); ctx.lineTo(b + 12, b);
      ctx.moveTo(size - b - 12, b); ctx.lineTo(size - b, b); ctx.lineTo(size - b, b + 12);
      ctx.moveTo(b, size - b - 12); ctx.lineTo(b, size - b); ctx.lineTo(b + 12, size - b);
      ctx.moveTo(size - b - 12, size - b); ctx.lineTo(size - b, size - b); ctx.lineTo(size - b, size - b - 12);
      ctx.stroke();

      // Rotate vertices
      const ry = t;
      const rx = 0.42 + Math.sin(t * 0.7) * 0.14;
      const proj = verts.map(([x, y, z]) => {
        const x1 = x * Math.cos(ry) - z * Math.sin(ry);
        const z1 = x * Math.sin(ry) + z * Math.cos(ry);
        const y2 = y * Math.cos(rx) - z1 * Math.sin(rx);
        const z2 = y * Math.sin(rx) + z1 * Math.cos(rx);
        const k = 3.2 / (3.2 - z2 * 0.6);
        return { x: cx + x1 * scale * k, y: cy + y2 * scale * k, z: z2 };
      });

      // Stage 1 -> dotted vertices, Stage 2 -> dashed edges, Stage 3 -> solid luminous wireframe
      if (pct >= 0.25) {
        ctx.save();
        ctx.strokeStyle = pct >= 0.68 ? primary : amber;
        ctx.lineWidth = pct >= 0.68 ? 1.55 : 1.15;
        if (pct < 0.68) ctx.setLineDash([4, 4]);
        for (const [a, e] of edges) {
          ctx.beginPath();
          ctx.moveTo(proj[a].x, proj[a].y);
          ctx.lineTo(proj[e].x, proj[e].y);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Vertices always visible
      for (const p of proj) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, pct >= 0.68 ? 2.6 : 3.2, 0, Math.PI * 2);
        ctx.fillStyle = p.z >= 0 ? primary : amber;
        ctx.fill();
      }

      // Scanline sweep when nearing completion
      if (pct >= 0.62 && !isCalmMode()) {
        const sy = ((ts * 0.09) % size);
        ctx.fillStyle = light ? 'rgba(11,107,58,0.16)' : 'rgba(57,255,136,0.22)';
        ctx.fillRect(b, sy, size - b * 2, 2);
      }
      return true;
    }

    animators.push(drawBoot);
  }

  // ── 5. FISHEYE DOCK MAGNIFICATION (cached rects to prevent layout thrash) ──
  function setupFisheyeDock(containerSelector, itemSelector) {
    const bind = () => {
      const container = document.querySelector(containerSelector);
      if (!container) return;
      let cachedItems = [];

      const refreshCache = () => {
        const items = container.querySelectorAll(itemSelector);
        cachedItems = Array.from(items, item => {
          const r = item.getBoundingClientRect();
          return { el: item, cx: r.left + r.width / 2 };
        });
      };

      container.addEventListener('pointerenter', refreshCache, { passive: true });
      window.addEventListener('resize', () => { cachedItems = []; }, { passive: true });

      container.addEventListener('pointermove', (e) => {
        if (isCalmMode() || isCoarsePointer() || e.pointerType === 'touch') return;
        if (!cachedItems.length) refreshCache();
        for (let i = 0; i < cachedItems.length; i++) {
          const { el: item, cx } = cachedItems[i];
          const dist = Math.abs(e.clientX - cx);
          const radius = 115;
          if (dist < radius) {
            const norm = dist / radius;
            const curve = Math.cos(norm * Math.PI * 0.5);
            const scale = 1 + curve * 0.14;
            const lift = -curve * 4.5;
            item.style.transform = `translateY(${lift.toFixed(2)}px) scale(${scale.toFixed(3)})`;
            item.style.zIndex = String(Math.round(2 + curve * 10));
          } else {
            item.style.transform = '';
            item.style.zIndex = '';
          }
        }
      });

      container.addEventListener('pointerleave', () => {
        container.querySelectorAll(itemSelector).forEach(item => {
          item.style.transform = '';
          item.style.zIndex = '';
        });
        cachedItems = [];
      });
    };
    bind();
  }

  // ── 6. BLUEPRINT DRAW-ON OBSERVER ──────────────────────────────────────────
  function setupBlueprintDrawObserver() {
    const targets = document.querySelectorAll('.wireframe-draw, .highlight-sweep');
    if (!targets.length) return;
    if (!('IntersectionObserver' in window)) {
      targets.forEach(el => el.classList.add('is-drawn'));
      return;
    }
    const io = new IntersectionObserver((entries) => {
      entries.forEach(en => {
        if (en.isIntersecting) {
          en.target.classList.add('is-drawn');
          io.unobserve(en.target);
        }
      });
    }, { threshold: 0.18 });
    targets.forEach(el => io.observe(el));
  }

  // ── 7. SCROLL-VELOCITY OPTICAL MICRO-BEND (disabled for calm, crisp tape) ──
  function setupScrollBend() {
    // Kept as a no-op so the live tape and dividers remain steady and legible
  }

  // ── BOOT ALL FX ────────────────────────────────────────────────────────────
  function initAll() {
    initFxDial();
    setupBgCanvas();
    setupMarketsGlobe();
    setupTerrainCanvas();
    setupBootWireframe();
    setupFisheyeDock('#marketFilterRow', '.market-tab');
    setupFisheyeDock('#quickChipsRow', '.symbol-chip');
    setupBlueprintDrawObserver();
    setupScrollBend();
    ensureRaf();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initAll);
  } else {
    initAll();
  }
})();
