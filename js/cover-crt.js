/* ═══════════════════════════════════════════════════════════════════════════
   AURELIUS — Liquid Cursor Reveal -> CRT Distortion Title Layer
   Strictly layered onto .cover-title inside #cover-page.
   At rest (no pointer activity), the canvas is completely clear (0px diff).
   Zero CORS taint: pure procedural Canvas2D + Range char-level metrics.
   ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  'use strict';

  function initCoverTitleCRT() {
    const coverPage = document.getElementById('cover-page');
    const titleEl = coverPage && coverPage.querySelector('.cover-title');
    if (!coverPage || !titleEl) return;

    const canvas = document.createElement('canvas');
    canvas.className = 'cover-title-crt-canvas';
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.position = 'absolute';
    canvas.style.pointerEvents = 'none';
    canvas.style.zIndex = '3';
    canvas.style.left = '0';
    canvas.style.top = '0';
    canvas.style.opacity = '0';
    canvas.style.transition = 'opacity 140ms ease';

    const parent = titleEl.offsetParent || coverPage;
    parent.appendChild(canvas);

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Offscreen layers
    const textCanvas = document.createElement('canvas');
    const textCtx = textCanvas.getContext('2d');
    const silhouetteCanvas = document.createElement('canvas');
    const silCtx = silhouetteCanvas.getContext('2d');
    const rCanvas = document.createElement('canvas');
    const rCtx = rCanvas.getContext('2d');
    const gCanvas = document.createElement('canvas');
    const gCtx = gCanvas.getContext('2d');
    const bCanvas = document.createElement('canvas');
    const bCtx = bCanvas.getContext('2d');
    const maskCanvas = document.createElement('canvas');
    const maskCtx = maskCanvas.getContext('2d');
    const fxCanvas = document.createElement('canvas');
    const fxCtx = fxCanvas.getContext('2d');

    const PAD_X = 64;
    const PAD_Y = 48;
    let dpr = 1;
    let cw = 0;
    let ch = 0;
    let titleRect = null;
    let coverRect = null;
    let parentRect = null;
    let canvasOriginX = 0;
    let canvasOriginY = 0;

    let rafId = null;
    let isCoverVisible = true;
    let isHovering = false;
    let hasShownTouchHint = false;
    let fontsReady = false;
    let metricsDirty = true;

    // Spring-smoothed pointer in canvas-local CSS pixels
    const pointer = {
      active: false,
      tx: 0,
      ty: 0,
      x: 0,
      y: 0,
      vx: 0,
      vy: 0,
      lastSpawnX: -999,
      lastSpawnY: -999,
      speed: 0,
    };

    const blobs = [];
    let scanPhase = 0;
    let glitchTimer = 0;
    let activeGlitchSlices = [];

    function prefersReducedMotion() {
      if (document.documentElement.dataset.fxMode === 'calm') return true;
      return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }

    function measureAndCacheText() {
      if (!fontsReady) return;
      parentRect = parent.getBoundingClientRect();
      titleRect = titleEl.getBoundingClientRect();
      coverRect = coverPage.getBoundingClientRect();
      if (!titleRect.width || !titleRect.height) return;

      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      cw = Math.ceil(titleRect.width + PAD_X * 2);
      ch = Math.ceil(titleRect.height + PAD_Y * 2);

      canvasOriginX = titleRect.left - PAD_X;
      canvasOriginY = titleRect.top - PAD_Y;

      canvas.style.left = (canvasOriginX - parentRect.left) + 'px';
      canvas.style.top = (canvasOriginY - parentRect.top) + 'px';
      canvas.style.width = cw + 'px';
      canvas.style.height = ch + 'px';

      const pxW = Math.max(1, Math.round(cw * dpr));
      const pxH = Math.max(1, Math.round(ch * dpr));

      [canvas, textCanvas, silhouetteCanvas, rCanvas, gCanvas, bCanvas, maskCanvas, fxCanvas].forEach(c => {
        if (c.width !== pxW || c.height !== pxH) {
          c.width = pxW;
          c.height = pxH;
        }
      });

      const cs = getComputedStyle(titleEl);
      const fontSpec = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;

      const setupCtx = (c) => {
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
        c.clearRect(0, 0, cw, ch);
        c.font = fontSpec;
        c.textBaseline = 'alphabetic';
        c.textAlign = 'left';
      };

      setupCtx(textCtx);
      setupCtx(silCtx);
      setupCtx(rCtx);
      setupCtx(gCtx);
      setupCtx(bCtx);
      maskCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      fxCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Character-level Range positioning for sub-pixel alignment with DOM <h1>
      const textNode = titleEl.firstChild;
      const chars = [];
      let avgBaselineY = PAD_Y + titleRect.height * 0.78;

      if (textNode && textNode.nodeType === Node.TEXT_NODE) {
        const str = textNode.textContent || '';
        const range = document.createRange();
        for (let i = 0; i < str.length; i++) {
          range.setStart(textNode, i);
          range.setEnd(textNode, i + 1);
          const rects = range.getClientRects();
          const rc = rects.length ? rects[0] : null;
          const m = textCtx.measureText(str[i]);
          if (rc) {
            const ascent = m.fontBoundingBoxAscent ?? (parseFloat(cs.fontSize) * 0.76);
            const descent = m.fontBoundingBoxDescent ?? (parseFloat(cs.fontSize) * 0.22);
            const lineH = ascent + descent;
            const baseline = (rc.top - canvasOriginY) + (rc.height - lineH) / 2 + ascent;
            chars.push({
              ch: str[i],
              x: rc.left - canvasOriginX,
              y: baseline,
              w: rc.width,
            });
            avgBaselineY = baseline;
          }
        }
        range.detach && range.detach();
      }

      const drawTitle = (c) => {
        if (chars.length) {
          for (const g of chars) {
            c.fillText(g.ch, g.x, g.y);
          }
        } else {
          c.textAlign = 'center';
          c.fillText(titleEl.textContent || 'Aurelius', cw / 2, avgBaselineY);
        }
      };

      // Base crisp white title
      textCtx.fillStyle = '#ffffff';
      drawTitle(textCtx);

      // Dilated dark CRT glass backing strictly behind the letter shapes so
      // original white letters disappear cleanly inside the liquid reveal puddle.
      silCtx.fillStyle = '#070b09';
      silCtx.strokeStyle = '#070b09';
      silCtx.lineWidth = 7.5;
      silCtx.lineJoin = 'round';
      if (chars.length) {
        for (const g of chars) {
          silCtx.strokeText(g.ch, g.x, g.y);
          silCtx.fillText(g.ch, g.x, g.y);
        }
      } else {
        silCtx.textAlign = 'center';
        silCtx.strokeText(titleEl.textContent || 'Aurelius', cw / 2, avgBaselineY);
        silCtx.fillText(titleEl.textContent || 'Aurelius', cw / 2, avgBaselineY);
      }

      // RGB phosphor tinted duplicates matching the warm 1980s trading-pit CRT palette
      const tintLayer = (c, color, glow) => {
        c.clearRect(0, 0, cw, ch);
        c.save();
        c.drawImage(textCanvas, 0, 0, cw, ch);
        c.globalCompositeOperation = 'source-in';
        c.fillStyle = color;
        c.fillRect(0, 0, cw, ch);
        c.restore();
        if (glow) {
          c.save();
          c.globalCompositeOperation = 'destination-over';
          c.shadowColor = glow;
          c.shadowBlur = 12;
          c.fillStyle = color;
          if (chars.length) {
            for (const g of chars) c.fillText(g.ch, g.x, g.y);
          } else {
            c.textAlign = 'center';
            c.fillText(titleEl.textContent || 'Aurelius', cw / 2, avgBaselineY);
          }
          c.restore();
        }
      };

      tintLayer(rCtx, '#ff4f47', 'rgba(255, 82, 82, 0.55)');
      tintLayer(gCtx, '#39ff88', 'rgba(57, 255, 136, 0.72)');
      tintLayer(bCtx, '#d9e6ff', 'rgba(217, 230, 255, 0.55)');

      metricsDirty = false;
    }

    function spawnBlob(x, y, vx, vy, radiusScale = 1, maxAge = 680) {
      const speed = Math.hypot(vx, vy);
      const baseR = (38 + Math.min(speed * 0.65, 22)) * radiusScale;
      const lobeOffsets = [];
      for (let i = 0; i < 6; i++) {
        lobeOffsets.push(Math.random() * Math.PI * 2);
      }
      blobs.push({
        x,
        y,
        r: baseR,
        age: 0,
        maxAge,
        angle: Math.atan2(vy, vx),
        stretch: Math.min(speed * 0.018, 0.42),
        seed: Math.random() * 100,
        lobes: lobeOffsets,
      });
      if (blobs.length > 36) blobs.shift();
    }

    function traceOrganicBlob(targetCtx, b, nowSec, rMult = 1) {
      const t = b.age / b.maxAge;
      const env = t < 0.14 ? (t / 0.14) : Math.pow(1 - (t - 0.14) / 0.86, 1.35);
      const rad = Math.max(2, b.r * (0.68 + env * 0.46) * rMult);
      const pts = 18;
      const coords = [];

      for (let i = 0; i < pts; i++) {
        const a = (i / pts) * Math.PI * 2;
        const wob =
          Math.sin(a * 3 + nowSec * 5.2 + b.seed) * 0.13 +
          Math.cos(a * 5 - nowSec * 3.9 + b.lobes[0]) * 0.08 +
          Math.sin(a * 2 + b.lobes[1] + nowSec * 2.7) * 0.09;
        let rx = Math.cos(a) * rad * (1 + wob);
        let ry = Math.sin(a) * rad * (1 + wob);

        if (b.stretch > 0.02) {
          const cos = Math.cos(-b.angle);
          const sin = Math.sin(-b.angle);
          const px = rx * cos - ry * sin;
          const py = rx * sin + ry * cos;
          const sx = px * (1 + b.stretch);
          const sy = py * (1 - b.stretch * 0.35);
          rx = sx * Math.cos(b.angle) - sy * Math.sin(b.angle);
          ry = sx * Math.sin(b.angle) + sy * Math.cos(b.angle);
        }
        coords.push({ x: b.x + rx, y: b.y + ry });
      }

      targetCtx.beginPath();
      for (let i = 0; i < pts; i++) {
        const curr = coords[i];
        const next = coords[(i + 1) % pts];
        const mx = (curr.x + next.x) / 2;
        const my = (curr.y + next.y) / 2;
        if (i === 0) {
          const prev = coords[pts - 1];
          targetCtx.moveTo((prev.x + curr.x) / 2, (prev.y + curr.y) / 2);
        }
        targetCtx.quadraticCurveTo(curr.x, curr.y, mx, my);
      }
      targetCtx.closePath();
      return Math.max(0, Math.min(1, env));
    }

    function renderFrame(nowMs) {
      rafId = null;
      if (!isCoverVisible || document.hidden || prefersReducedMotion()) {
        ctx.clearRect(0, 0, cw, ch);
        canvas.style.opacity = '0';
        blobs.length = 0;
        return;
      }

      if (metricsDirty) measureAndCacheText();
      if (!cw || !ch) return;

      const dt = 16.67;
      const nowSec = nowMs * 0.001;
      scanPhase = (scanPhase + 1.45) % 4;

      // Spring cursor smoothing
      const springK = 0.24;
      const damp = 0.68;
      pointer.vx = (pointer.vx + (pointer.tx - pointer.x) * springK) * damp;
      pointer.vy = (pointer.vy + (pointer.ty - pointer.y) * springK) * damp;
      pointer.x += pointer.vx;
      pointer.y += pointer.vy;
      pointer.speed = Math.hypot(pointer.vx, pointer.vy);

      if (pointer.active && isHovering) {
        const dist = Math.hypot(pointer.x - pointer.lastSpawnX, pointer.y - pointer.lastSpawnY);
        if (dist > 8) {
          const steps = Math.min(4, Math.max(1, Math.floor(dist / 10)));
          for (let s = 1; s <= steps; s++) {
            const f = s / steps;
            const sx = pointer.lastSpawnX + (pointer.x - pointer.lastSpawnX) * f;
            const sy = pointer.lastSpawnY + (pointer.y - pointer.lastSpawnY) * f;
            spawnBlob(sx, sy, pointer.vx, pointer.vy, 1, 660);
          }
          pointer.lastSpawnX = pointer.x;
          pointer.lastSpawnY = pointer.y;
        } else if (blobs.length === 0 || blobs[blobs.length - 1].age > 110) {
          spawnBlob(pointer.x, pointer.y, pointer.vx, pointer.vy, 0.92, 540);
        }
      }

      // Advance blobs
      for (let i = blobs.length - 1; i >= 0; i--) {
        blobs[i].age += dt;
        if (blobs[i].age >= blobs[i].maxAge) {
          blobs.splice(i, 1);
        }
      }

      // Idle clear: guarantee 0px diff when pointer leaves
      if (!blobs.length && !isHovering) {
        ctx.clearRect(0, 0, cw, ch);
        canvas.style.opacity = '0';
        return;
      }

      canvas.style.opacity = '1';

      // 1. Build viscous liquid alpha mask
      maskCtx.clearRect(0, 0, cw, ch);
      maskCtx.globalCompositeOperation = 'source-over';
      for (const b of blobs) {
        const env = traceOrganicBlob(maskCtx, b, nowSec, 1);
        const grd = maskCtx.createRadialGradient(b.x, b.y, b.r * 0.1, b.x, b.y, b.r * 1.18);
        grd.addColorStop(0, `rgba(255,255,255,${(env * 0.98).toFixed(3)})`);
        grd.addColorStop(0.72, `rgba(255,255,255,${(env * 0.92).toFixed(3)})`);
        grd.addColorStop(1, 'rgba(255,255,255,0)');
        maskCtx.fillStyle = grd;
        maskCtx.fill();
      }

      // 2. Render CRT-distorted duplicate of "Aurelius" onto fxCanvas
      fxCtx.clearRect(0, 0, cw, ch);
      fxCtx.globalCompositeOperation = 'source-over';

      // Dark CRT glass backing strictly inside the letter silhouettes
      fxCtx.drawImage(silhouetteCanvas, 0, 0, cw, ch);

      // Velocity-driven chromatic aberration RGB split
      const splitMag = 2.6 + Math.min(pointer.speed * 0.22, 8.5) + Math.sin(nowSec * 14) * 0.7;
      const vJit = Math.sin(nowSec * 29) * Math.min(pointer.speed * 0.06, 1.8);

      // Subtle barrel ripple wave
      const bands = 12;
      const bandH = ch / bands;
      const drawBarrelChannel = (src, dx, dy, alpha, comp) => {
        fxCtx.save();
        fxCtx.globalAlpha = alpha;
        fxCtx.globalCompositeOperation = comp;
        for (let bi = 0; bi < bands; bi++) {
          const sy = bi * bandH;
          const wave = Math.sin(nowSec * 7.5 + bi * 0.85) * (0.9 + Math.min(pointer.speed * 0.07, 2.2));
          fxCtx.drawImage(
            src,
            0, sy * dpr, cw * dpr, bandH * dpr,
            dx + wave, sy + dy, cw, bandH
          );
        }
        fxCtx.restore();
      };

      drawBarrelChannel(rCanvas, -splitMag, -vJit * 0.4, 0.88, 'screen');
      drawBarrelChannel(bCanvas, splitMag * 0.9, vJit * 0.4, 0.65, 'screen');
      drawBarrelChannel(gCanvas, 0, 0, 0.98, 'screen');

      // Occasional horizontal slice-tear glitches
      glitchTimer -= dt;
      if (glitchTimer <= 0 && (pointer.speed > 2.2 || Math.random() < 0.08)) {
        activeGlitchSlices = [];
        const count = pointer.speed > 6 ? 4 : 2;
        for (let k = 0; k < count; k++) {
          activeGlitchSlices.push({
            y: PAD_Y + Math.random() * (ch - PAD_Y * 2),
            h: 2 + Math.random() * 5,
            shift: (Math.random() - 0.5) * (10 + Math.min(pointer.speed * 1.1, 14)),
          });
        }
        glitchTimer = 85 + Math.random() * 140;
      } else if (glitchTimer <= -40) {
        activeGlitchSlices = [];
      }

      if (activeGlitchSlices.length) {
        for (const sl of activeGlitchSlices) {
          fxCtx.drawImage(
            gCanvas,
            0, sl.y * dpr, cw * dpr, sl.h * dpr,
            sl.shift, sl.y, cw, sl.h
          );
        }
      }

      // Crisp animated horizontal CRT scanlines
      fxCtx.save();
      fxCtx.globalCompositeOperation = 'source-atop';
      fxCtx.fillStyle = 'rgba(0, 0, 0, 0.42)';
      for (let y = Math.floor(scanPhase); y < ch; y += 4) {
        fxCtx.fillRect(0, y, cw, 1.6);
      }

      // Rolling amber/green phosphor tracking bar
      const barY = ((nowSec * 62) % (ch + 34)) - 17;
      const trackGrd = fxCtx.createLinearGradient(0, barY - 10, 0, barY + 10);
      trackGrd.addColorStop(0, 'rgba(57, 255, 136, 0)');
      trackGrd.addColorStop(0.5, 'rgba(255, 186, 66, 0.34)');
      trackGrd.addColorStop(1, 'rgba(57, 255, 136, 0)');
      fxCtx.fillStyle = trackGrd;
      fxCtx.fillRect(0, barY - 10, cw, 20);
      fxCtx.restore();

      // 3. Apply liquid mask onto fxCanvas
      fxCtx.save();
      fxCtx.globalCompositeOperation = 'destination-in';
      fxCtx.drawImage(maskCanvas, 0, 0, cw, ch);
      fxCtx.restore();

      // 4. Composite final canvas: faint meniscus rim + masked CRT title
      ctx.clearRect(0, 0, cw, ch);

      // Subtle liquid CRT lens meniscus rim around blobs
      ctx.save();
      ctx.globalAlpha = 0.24;
      for (const b of blobs) {
        const env = traceOrganicBlob(ctx, b, nowSec, 1.03);
        ctx.strokeStyle = `rgba(57, 255, 136, ${(env * 0.55).toFixed(3)})`;
        ctx.lineWidth = 1.15;
        ctx.stroke();
      }
      ctx.restore();

      ctx.drawImage(fxCanvas, 0, 0, cw, ch);

      rafId = requestAnimationFrame(renderFrame);
    }

    function ensureLoop() {
      if (rafId == null && isCoverVisible && !document.hidden && !prefersReducedMotion()) {
        rafId = requestAnimationFrame(renderFrame);
      }
    }

    function refreshTitleRectOnly() {
      titleRect = titleEl.getBoundingClientRect();
      canvasOriginX = titleRect.left - PAD_X;
      canvasOriginY = titleRect.top - PAD_Y;
    }

    function isInsideHitBox(clientX, clientY) {
      if (!titleRect) return false;
      const padX = 56;
      const padY = 44;
      return (
        clientX >= titleRect.left - padX &&
        clientX <= titleRect.right + padX &&
        clientY >= titleRect.top - padY &&
        clientY <= titleRect.bottom + padY
      );
    }

    function handlePointerMove(e) {
      if (prefersReducedMotion() || !fontsReady) return;
      if (!titleRect) refreshTitleRectOnly();
      const inside = isInsideHitBox(e.clientX, e.clientY);
      if (inside) {
        if (metricsDirty) {
          measureAndCacheText();
          if (!titleRect) return;
        }
        const lx = e.clientX - canvasOriginX;
        const ly = e.clientY - canvasOriginY;
        if (!isHovering) {
          pointer.x = lx;
          pointer.y = ly;
          pointer.lastSpawnX = lx;
          pointer.lastSpawnY = ly;
          pointer.vx = 0;
          pointer.vy = 0;
          spawnBlob(lx, ly, 1, 0, 1.15, 720);
        }
        pointer.active = true;
        pointer.tx = lx;
        pointer.ty = ly;
        isHovering = true;
        ensureLoop();
      } else if (isHovering) {
        isHovering = false;
        pointer.active = false;
      }
    }

    function handlePointerLeave() {
      isHovering = false;
      pointer.active = false;
    }

    function handleTouchStart(e) {
      if (prefersReducedMotion() || !fontsReady) return;
      if (!e.touches || !e.touches.length) return;
      refreshTitleRectOnly();
      if (!titleRect) return;
      const t = e.touches[0];
      if (!isInsideHitBox(t.clientX, t.clientY)) return;
      if (metricsDirty) {
        measureAndCacheText();
        if (!titleRect) return;
      }

      const lx = t.clientX - canvasOriginX;
      const ly = t.clientY - canvasOriginY;
      pointer.x = pointer.tx = lx;
      pointer.y = pointer.ty = ly;
      pointer.lastSpawnX = lx;
      pointer.lastSpawnY = ly;
      isHovering = true;
      pointer.active = true;
      spawnBlob(lx, ly, 3, -1, 1.25, 860);

      // Friendly ambient sweep on first touch so mobile users discover the effect
      if (!hasShownTouchHint) {
        hasShownTouchHint = true;
        for (let i = 0; i < 6; i++) {
          setTimeout(() => {
            if (!isCoverVisible) return;
            const hx = PAD_X + (titleRect.width * (i + 0.5)) / 6;
            const hy = PAD_Y + titleRect.height * (0.48 + Math.sin(i) * 0.12);
            spawnBlob(hx, hy, 4, Math.cos(i) * 2, 1.05, 780);
            ensureLoop();
          }, i * 70);
        }
      }
      ensureLoop();
    }

    coverPage.addEventListener('pointermove', handlePointerMove, { passive: true });
    coverPage.addEventListener('pointerleave', handlePointerLeave, { passive: true });
    coverPage.addEventListener('touchstart', handleTouchStart, { passive: true });
    coverPage.addEventListener('touchend', handlePointerLeave, { passive: true });
    window.addEventListener('resize', () => {
      metricsDirty = true;
      titleRect = null;
    }, { passive: true });
    window.addEventListener('scroll', () => {
      titleRect = null;
    }, { passive: true });

    // Reduced-motion / FX dial sync
    document.addEventListener('aurelius:fx-mode-change', () => {
      if (prefersReducedMotion()) {
        blobs.length = 0;
        ctx.clearRect(0, 0, cw, ch);
        canvas.style.opacity = '0';
      }
    });

    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((entries) => {
        isCoverVisible = entries.some(en => en.isIntersecting);
        if (isCoverVisible) {
          titleRect = null;
        }
      }, { threshold: 0.05 });
      io.observe(coverPage);
    }

    // Defer heavy 8-canvas glyph rasterization until first hover/touch over .cover-title
    const startReady = () => {
      fontsReady = true;
    };

    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(startReady).catch(startReady);
    } else {
      window.addEventListener('load', startReady);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initCoverTitleCRT);
  } else {
    initCoverTitleCRT();
  }
})();
