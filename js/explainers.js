/* ═══════════════════════════════════════════════════════════════════════════
   AURELIUS — Plain-English Explainers, Glossary Tooltips & Guide Card
   Keyboard-accessible (hover / focus / click / Escape) zero-dependency UI.
   ═══════════════════════════════════════════════════════════════════════════ */
(function () {
  'use strict';

  const GLOSSARY = {
    rsi: {
      title: 'RSI(14) — Relative Strength Index',
      body: 'A 0–100 speedometer for recent buying vs. selling pressure over 14 trading days. Above 70 often means "running hot / overbought"; below 30 means "beaten down / oversold".',
    },
    macd: {
      title: 'MACD — Moving Average Convergence Divergence',
      body: 'Compares a fast 12-day price trend against a slower 26-day trend. Positive means short-term momentum is accelerating upward; negative means downward pressure has the wheel.',
    },
    vol_ratio: {
      title: 'VOL RATIO — Trading Volume vs. Average',
      body: 'How busy today’s trading is compared to a normal day. 1.5x means 50% more shares changed hands than usual — big moves carry more weight when volume backs them up.',
    },
    bb_width: {
      title: 'BB WIDTH — Bollinger Band Squeeze',
      body: 'Measures how wide the price swing envelope has been over the last 20 days. Very narrow bands ("a squeeze") mean calm before a possible breakout; wide bands mean choppy turbulence.',
    },
    ma: {
      title: 'MA(5/10/20) — Moving Averages',
      body: 'Smoothed average closing prices over the past 5, 10, and 20 sessions. Traders watch whether price sits above or below these lines to tell uptrends from pullbacks.',
    },
    attention: {
      title: 'softmax(QKᵀ/√dk) — Attention Score',
      body: 'The math formula behind sequence models weighing which past trading days matter most to today’s setup. Aurelius uses stationary features and calibrated ensembles for live reliability.',
    },
    finbert: {
      title: 'FinBERT NLP — Financial News Reader',
      body: 'A language model fine-tuned specifically on financial news. It reads recent headlines for this ticker and scores each one as positive, neutral, or negative before nudging the forecast.',
    },
    obv: {
      title: 'OBV — On-Balance Volume',
      body: 'A running total that adds volume on up-days and subtracts volume on down-days. It helps spot whether big money is quietly accumulating or slipping out the back door.',
    },
    vix: {
      title: 'VIX — Market Fear Gauge',
      body: 'Measures how much wildness options traders expect over the next 30 days. Under 15 is calm; above 25 means markets are jittery and surprises happen faster.',
    },
    beta: {
      title: 'Beta (60D) — Sensitivity to the Market',
      body: 'How sharply this stock moves compared to its regional benchmark. Beta 1.5 means a 1% index move typically swings this stock ~1.5%; under 1.0 tends to ride calmer.',
    },
    rel_ret_20: {
      title: '20D vs Benchmark — Relative Strength',
      body: 'How much this stock outperformed (+) or lagged (−) its home market index (like S&P 500 or NIFTY 50) over the past 20 trading days.',
    },
    vol_20_ann: {
      title: '20D Vol — Annualized Volatility',
      body: 'How bumpy the last month of daily swings has been, scaled to a yearly pace. Higher % means wider day-to-day price swings — buckle up.',
    },
    holdout_auc: {
      title: 'Holdout ROC-AUC — Ranking Skill',
      body: 'How often the model ranks a real UP outcome higher than a real DOWN outcome on unseen future data. 0.50 is a coin flip; even 0.53–0.58 is meaningful in noisy daily markets.',
    },
    calibration_ece: {
      title: 'Calibration ECE — Honesty Score',
      body: 'Expected Calibration Error measures how closely stated probabilities match real hit rates. Lower is better (0.00 = perfect honesty: when it says 60%, it hits ~60% of the time).',
    },
    brier_score: {
      title: 'Brier Score — Probability Accuracy',
      body: 'Grades how close predicted probabilities land to actual outcomes (0 or 1). Lower is better; a blind 50/50 guess scores 0.2500.',
    },
    calibrator: {
      title: 'Calibrator — Probability Tuner',
      body: 'A lightweight post-processing step (like temperature scaling on out-of-sample data) that prevents the model from sounding overconfident or timid.',
    },
    treeshap: {
      title: 'TreeSHAP / Linear Attribution',
      body: 'Breaks down today’s exact call into tug-of-war votes. Green (+) bars pushed the forecast toward UP; red (−) bars tugged it toward DOWN.',
    },
    finbert_logodds: {
      title: 'FinBERT Log-Odds Fusion',
      body: 'Instead of letting one dramatic headline hijack the entire forecast, news sentiment applies a capped, gentle nudge to the technical model’s odds.',
    },
    conviction_band: {
      title: '3-State Conviction Band',
      body: 'If calibrated probability falls inside the middle Neutral "dead zone", Aurelius stays honest and calls Neutral instead of forcing a shaky guess.',
    },
    tech_prob: {
      title: 'Tech P(UP) — Chart-Only Odds',
      body: 'The calibrated probability of a positive 3-day move computed strictly from price, volume, and macro features before reading the news.',
    },
    news_delta: {
      title: 'News Δ — Headline Nudge',
      body: 'How many percentage points recent FinBERT news sentiment shifted the technical odds (+ pushed higher, − pulled lower).',
    },
    features_count: {
      title: 'Stationary Features (62)',
      body: 'Scale-free ratios like returns, momentum, and relative volume instead of raw dollar prices — so a ₹1,000 stock and a $200 stock speak the same math.',
    },
    horizon: {
      title: '3D Horizon — Forecast Window',
      body: 'Aurelius estimates whether the split/dividend-adjusted closing price 3 trading sessions from now finishes higher than today’s close.',
    },
    sentiment_score: {
      title: 'FinBERT Score (−1 to +1)',
      body: 'Average sentiment tone across recent relevant headlines for this ticker. Around 0 is mixed or quiet; above +0.12 leans positive; below −0.12 leans negative.',
    },
    conviction_tier: {
      title: 'Conviction Tier (HIGH / MED / LOW)',
      body: 'Plain-English confidence grade combining how far probability sits past the Neutral band and whether news agrees with the technical picture.',
    },
  };

  function explainFeatureDriver(featureKey, label, direction, value) {
    const k = String(featureKey || '').toLowerCase();
    const push = direction === 'bearish' ? 'downward (bearish)' : 'upward (bullish)';
    const valText = Number.isFinite(Number(value)) ? ` Current reading: ${Number(value).toFixed(3)}.` : '';

    if (k.includes('rsi')) {
      return `Measures recent buying vs. selling exhaustion. Today’s reading pushed the model ${push}.${valText}`;
    }
    if (k.includes('macd')) {
      return `Tracks short-term vs. medium-term trend acceleration, nudging the forecast ${push}.${valText}`;
    }
    if (k.includes('co_ret') || k.includes('candle_body')) {
      return `Captures intraday open-to-close conviction inside the daily candle, voting ${push}.${valText}`;
    }
    if (k.includes('wick')) {
      return `Reflects price rejection tails during the session — pushing today’s odds ${push}.${valText}`;
    }
    if (k.includes('gap_ret')) {
      return `Measures the overnight jump between yesterday’s close and today’s open, nudging ${push}.${valText}`;
    }
    if (k.includes('log_ret') || k.includes('vol_norm_ret')) {
      return `Recent price return over this lookback window (normalized for volatility), tilting the call ${push}.${valText}`;
    }
    if (k.includes('bb_')) {
      return `Shows where price sits inside its Bollinger volatility envelope, pushing ${push}.${valText}`;
    }
    if (k.includes('cci')) {
      return `Commodity Channel Index tracks stretched deviations from the typical price, leaning ${push}.${valText}`;
    }
    if (k.includes('stoch')) {
      return `Stochastic oscillator checks where the close landed inside its recent high-low range, voting ${push}.${valText}`;
    }
    if (k.includes('obv') || k.includes('vpt')) {
      return `Tracks whether trading volume backs recent buyers or sellers (money flow), nudging ${push}.${valText}`;
    }
    if (k.includes('vol_ratio') || k.includes('vol_z') || k.includes('log_vol')) {
      return `Compares current activity/volatility to its recent baseline, tilting odds ${push}.${valText}`;
    }
    if (k.includes('parkinson') || k.includes('atr') || k === 'vol_5' || k === 'vol_20' || k === 'vol_60') {
      return `Gauges how choppy or calm recent trading swings have been, nudging ${push}.${valText}`;
    }
    if (k.includes('rel_ret') || k.includes('excess_mom')) {
      return `Compares this stock’s pace against its home market benchmark, tilting the call ${push}.${valText}`;
    }
    if (k.includes('spy_') || k.includes('vix')) {
      return `Broad market mood and fear regime context, nudging the forecast ${push}.${valText}`;
    }
    if (k.includes('beta')) {
      return `Measures how sensitively this stock amplifies broader market swings, voting ${push}.${valText}`;
    }
    if (k.includes('ma') || k.includes('ema')) {
      return `Trend distance/alignment versus key moving averages, nudging the model ${push}.${valText}`;
    }
    if (k.includes('dist_from_') || k.includes('price_range_pos')) {
      return `Shows how close price trades to its 20-day high or low, pushing ${push}.${valText}`;
    }
    if (k.includes('up_days') || k.includes('consec_down')) {
      return `Tracks recent winning/losing streak pressure (momentum vs. snapback), leaning ${push}.${valText}`;
    }
    return `${label || featureKey || 'This feature'} contributed a ${push} vote inside the calibrated ensemble.${valText}`;
  }

  let popover = null;
  let activeTrigger = null;

  function ensurePopover() {
    if (popover) return popover;
    popover = document.createElement('div');
    popover.id = 'zineTooltip';
    popover.className = 'zine-tooltip';
    popover.setAttribute('role', 'tooltip');
    popover.setAttribute('aria-hidden', 'true');
    popover.innerHTML = `<div class="zt-title"></div><div class="zt-body"></div>`;
    document.body.appendChild(popover);
    return popover;
  }

  function positionPopover(trigger) {
    if (!popover || !trigger) return;
    const rect = trigger.getBoundingClientRect();
    const popRect = popover.getBoundingClientRect();
    const margin = 10;
    let top = rect.top - popRect.height - 10;
    if (top < 64) {
      top = rect.bottom + 10;
    }
    let left = rect.left + rect.width / 2 - popRect.width / 2;
    left = Math.max(margin, Math.min(window.innerWidth - popRect.width - margin, left));
    top = Math.max(margin, Math.min(window.innerHeight - popRect.height - margin, top));
    popover.style.left = `${left}px`;
    popover.style.top = `${top}px`;
  }

  function showTooltip(trigger, title, body) {
    const el = ensurePopover();
    el.querySelector('.zt-title').textContent = title;
    el.querySelector('.zt-body').textContent = body;
    el.classList.add('is-open');
    el.setAttribute('aria-hidden', 'false');
    activeTrigger = trigger;
    trigger.setAttribute('aria-describedby', 'zineTooltip');
    positionPopover(trigger);
  }

  function hideTooltip() {
    if (!popover) return;
    popover.classList.remove('is-open');
    popover.setAttribute('aria-hidden', 'true');
    if (activeTrigger) {
      activeTrigger.removeAttribute('aria-describedby');
      activeTrigger = null;
    }
  }

  function bindTooltipDelegates() {
    let clickPinned = false;

    const getEntry = (el) => {
      if (!el) return null;
      const key = el.dataset.glossary;
      if (key && GLOSSARY[key]) return GLOSSARY[key];
      if (el.dataset.tipTitle && el.dataset.tipBody) {
        return { title: el.dataset.tipTitle, body: el.dataset.tipBody };
      }
      return null;
    };

    const safeClosest = (target, sel) =>
      (target && target.nodeType === 1 && typeof target.closest === 'function')
        ? target.closest(sel)
        : null;

    document.addEventListener('pointerenter', (e) => {
      if (e.pointerType === 'touch') return;
      const t = safeClosest(e.target, '[data-glossary], [data-tip-title]');
      if (!t || clickPinned) return;
      // Don't double-show popover over a formula stamp whose taped card is already open
      if (t.classList.contains('formula-tag') && t.getAttribute('aria-pressed') === 'true') return;
      const entry = getEntry(t);
      if (entry) showTooltip(t, entry.title, entry.body);
    }, true);

    document.addEventListener('pointerleave', (e) => {
      if (e.pointerType === 'touch') return;
      const t = safeClosest(e.target, '[data-glossary], [data-tip-title]');
      if (t && !clickPinned && t === activeTrigger) hideTooltip();
    }, true);

    document.addEventListener('focusin', (e) => {
      const t = safeClosest(e.target, '[data-glossary], [data-tip-title]');
      if (!t) return;
      if (t.classList.contains('formula-tag') && t.getAttribute('aria-pressed') === 'true') return;
      const entry = getEntry(t);
      if (entry) showTooltip(t, entry.title, entry.body);
    });

    document.addEventListener('focusout', (e) => {
      const t = safeClosest(e.target, '[data-glossary], [data-tip-title]');
      if (t && t === activeTrigger && !clickPinned) hideTooltip();
    });

    document.addEventListener('click', (e) => {
      const t = safeClosest(e.target, '.q-tip, [data-glossary-click]');
      if (t) {
        e.preventDefault();
        e.stopPropagation();
        const entry = getEntry(t);
        if (!entry) return;
        if (clickPinned && activeTrigger === t) {
          clickPinned = false;
          hideTooltip();
        } else {
          clickPinned = true;
          showTooltip(t, entry.title, entry.body);
        }
        return;
      }
      if (clickPinned && (!popover || !popover.contains(e.target))) {
        clickPinned = false;
        hideTooltip();
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        clickPinned = false;
        hideTooltip();
      }
    });

    window.addEventListener('scroll', () => {
      if (activeTrigger) positionPopover(activeTrigger);
    }, { passive: true });
    window.addEventListener('resize', () => {
      if (activeTrigger) positionPopover(activeTrigger);
    }, { passive: true });
  }

  function initFormulaStamps() {
    const tags = document.querySelectorAll('.formula-tag[data-glossary]');
    const card = document.getElementById('formulaExplainerCard');
    if (!tags.length || !card) return;
    let openKey = null;

    tags.forEach(tag => {
      tag.addEventListener('click', () => {
        const key = tag.dataset.glossary;
        const entry = GLOSSARY[key];
        if (!entry) return;
        hideTooltip();

        if (openKey === key && card.classList.contains('is-open')) {
          card.classList.remove('is-open');
          tags.forEach(t => t.setAttribute('aria-pressed', 'false'));
          openKey = null;
          return;
        }
        openKey = key;
        tags.forEach(t => t.setAttribute('aria-pressed', t === tag ? 'true' : 'false'));
        const titleEl = card.querySelector('.fe-title');
        const bodyEl = card.querySelector('.fe-body');
        if (titleEl) titleEl.textContent = entry.title;
        if (bodyEl) bodyEl.textContent = entry.body;
        card.classList.add('is-open');
      });
    });

    const closeBtn = card.querySelector('.fe-close');
    if (closeBtn) {
      closeBtn.addEventListener('click', () => {
        card.classList.remove('is-open');
        tags.forEach(t => t.setAttribute('aria-pressed', 'false'));
        openKey = null;
      });
    }
  }

  function initHowToReadGuide() {
    const card = document.getElementById('howToReadCard');
    const toggle = document.getElementById('howToReadToggle');
    const dismiss = document.getElementById('howToReadDismiss');
    if (!card || !toggle) return;

    const STORAGE_KEY = 'aurelius-guide-dismissed';
    let dismissed = false;
    try {
      dismissed = localStorage.getItem(STORAGE_KEY) === '1';
    } catch (e) {}

    const setOpen = (open) => {
      card.classList.toggle('is-open', open);
      toggle.setAttribute('aria-expanded', String(open));
    };

    // Expanded for first-time readers, collapsed after first dismissal
    setOpen(!dismissed);

    toggle.addEventListener('click', () => {
      const next = !card.classList.contains('is-open');
      setOpen(next);
    });

    if (dismiss) {
      dismiss.addEventListener('click', () => {
        setOpen(false);
        try {
          localStorage.setItem(STORAGE_KEY, '1');
        } catch (e) {}
      });
    }
  }

  window.AURELIUS_GLOSSARY = GLOSSARY;
  window.explainFeatureDriver = explainFeatureDriver;

  function boot() {
    bindTooltipDelegates();
    initFormulaStamps();
    initHowToReadGuide();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
