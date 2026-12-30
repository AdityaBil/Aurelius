/* ═══════════════════════════════════════════════════════════════════════════
   AURELIUS — Main Application Logic (Zero-Build Vanilla JS)
   Preserves EVERY existing ID, API contract, fallback, XSS escape, and global
   function name while powering the new calibrated arc gauge, VU-meter needle,
   candlestick chart + volume histogram, thermal receipt tooltips, warning
   sticky note, diverging Engine Room tug-of-war bars, and keyboard nav.
   ═══════════════════════════════════════════════════════════════════════════ */

// ── WATCHLIST TAPE (live /api/market_tape when served via Flask, no fake prices) ──
const DEFAULT_WATCHLIST = [
  'SPY','AAPL','MSFT','NVDA','RELIANCE.NS','TCS.NS','ASML.AS','SAP.DE',
  'AZN.L','7203.T','RY.TO','CBA.AX','D05.SI','1299.HK','BTC-USD'
];

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function currencyPrefix(code) {
  const map = {
    USD: '$',
    INR: '₹',
    EUR: '€',
    GBP: '£',
    GBp: '£',
    JPY: '¥',
    CAD: 'C$',
    AUD: 'A$',
    SGD: 'S$',
    HKD: 'HK$',
    CHF: 'CHF ',
    DKK: 'DKK ',
  };
  return map[code] || map[String(code || 'USD').toUpperCase()] || `${code} `;
}

function buildTicker(quotes) {
  const scroll = document.getElementById('tickerScroll');
  if (!scroll) return;
  const items = (quotes && quotes.length)
    ? quotes
    : DEFAULT_WATCHLIST.map(sym => ({ sym, price: 'LIVE', currency: 'USD', chg: 'DELAYED', up: true }));
  let html = '';
  for (let r = 0; r < 2; r++) {
    for (const t of items) {
      const curSym = currencyPrefix(t.currency || 'USD');
      const valStr = typeof t.price === 'number' ? curSym + t.price.toFixed(2) : t.price;
      const arrow = typeof t.price === 'number' ? (t.up ? '▲' : '▼') : '●';
      const isDelayed = String(t.chg || '').toUpperCase().includes('DELAY');
      html += `<div class="ticker-item ${isDelayed ? 'is-delayed' : ''}">
        <span class="sym">${escapeHtml(t.sym)}</span>
        <span class="val">${escapeHtml(valStr)}</span>
        <span class="chg ${t.up ? 'up' : 'dn'}"><span class="t-arr">${arrow}</span> ${escapeHtml(t.chg)}</span>
      </div>`;
    }
  }
  scroll.innerHTML = html;
  // Brief analog jitter pulse on live quote updates
  if (quotes && quotes.length) {
    scroll.classList.remove('tape-jitter');
    void scroll.offsetWidth;
    scroll.classList.add('tape-jitter');
  }
}

buildTicker([]);

// ── WAVEFORM MINI (reactive oscilloscope equalizer in #models-card) ──
function buildWaveform() {
  const w = document.getElementById('waveformMini');
  if (!w) return;
  const heights = [30,55,45,70,60,40,80,50,65,75,55,90,70,45,60,50,85,40,70,30,55,48,62];
  w.innerHTML = heights.map((h, i) =>
    `<div class="wave-bar" style="height:${h}%;animation-delay:${(i * 0.08).toFixed(2)}s"></div>`
  ).join('');
}
buildWaveform();

// ── SYNC MODEL DIAGNOSTICS & DIVERGING FEATURE DRIVERS ──
function syncEngineDiagnostics(diag, featureDrivers, isLivePrediction = false) {
  if (!diag) return;
  const el = id => document.getElementById(id);

  if (diag.num_features != null && el('miFeatures')) {
    el('miFeatures').textContent = String(diag.num_features);
  }
  if (diag.forward_days != null && el('miHorizon')) {
    el('miHorizon').textContent = `${diag.forward_days}D`;
  }
  if (diag.holdout_roc_auc != null && el('miHoldoutAuc')) {
    el('miHoldoutAuc').textContent = Number(diag.holdout_roc_auc).toFixed(4);
  }
  if (diag.holdout_ece != null && el('miHoldoutEce')) {
    el('miHoldoutEce').textContent = Number(diag.holdout_ece).toFixed(4);
  }
  if (diag.active_model_type && el('modelActiveBadge')) {
    el('modelActiveBadge').innerHTML =
      `<div class="status-dot" style="width:6px;height:6px;"></div>${escapeHtml(String(diag.active_model_type).toUpperCase())}`;
  }
  if (diag.num_features != null && el('archInputLabel')) {
    el('archInputLabel').textContent = `STATIONARY FEATURES (${diag.num_features})`;
  }
  if (diag.active_model_type && el('archBaseLabel')) {
    el('archBaseLabel').textContent = String(diag.active_model_type);
  }
  if (diag.active_model_type && el('pipelineModelDesc')) {
    el('pipelineModelDesc').textContent =
      `${diag.active_model_type} · ${diag.calibrator || 'logit'} calibration + bounded FinBERT fusion`;
  }

  if (el('erHoldoutAuc') && diag.holdout_roc_auc != null) {
    el('erHoldoutAuc').textContent = Number(diag.holdout_roc_auc).toFixed(4);
  }
  if (el('erHoldoutEce') && diag.holdout_ece != null) {
    el('erHoldoutEce').textContent = Number(diag.holdout_ece).toFixed(4);
  }
  if (el('erBrier') && diag.holdout_brier_score != null) {
    el('erBrier').textContent = Number(diag.holdout_brier_score).toFixed(4);
  }
  if (el('erCalibrator') && diag.calibrator) {
    el('erCalibrator').textContent = String(diag.calibrator).replace('_logit', '');
  }

  const listEl = el('engineFeatureList');
  if (listEl) {
    const items = (featureDrivers && featureDrivers.length)
      ? featureDrivers
      : (diag.global_feature_importances || []);
    if (items.length) {
      if (el('featureCardTitle')) {
        el('featureCardTitle').textContent = isLivePrediction ? 'Live Prediction Drivers' : 'Top Trained Features';
      }
      if (el('featureCardSubtitle')) {
        el('featureCardSubtitle').textContent = isLivePrediction
          ? 'Real-Time Tug-of-War: TreeSHAP & Linear Attribution'
          : 'Walk-Forward Global Gain Importance';
      }
      const maxPct = Math.max(...items.map(it => Number(it.share_pct ?? it.importance_pct ?? 0)), 1);
      const hasDirection = items.some(it => it.direction === 'bullish' || it.direction === 'bearish');

      listEl.innerHTML = items.slice(0, 6).map(it => {
        const pct = Number(it.share_pct ?? it.importance_pct ?? 0);
        const label = it.label || it.feature || 'Feature';
        const isBearish = it.direction === 'bearish';
        const dirTag = it.direction ? (isBearish ? ' (−)' : ' (+)') : '';
        const explainText = (window.explainFeatureDriver)
          ? window.explainFeatureDriver(it.feature, label, it.direction || 'bullish', it.value)
          : `${label} accounts for ${pct.toFixed(1)}% of model influence.`;

        if (hasDirection) {
          // Diverging green (+) / red (−) tug-of-war bar centered at 50%
          const halfW = Math.min(48, Math.max(5, (pct / maxPct) * 48));
          const leftStyle = isBearish ? `${(50 - halfW).toFixed(1)}%` : '50%';
          return `<div class="feature-item is-diverging" tabindex="0"
              data-tip-title="${escapeHtml(label + dirTag)}"
              data-tip-body="${escapeHtml(explainText)}">
            <div class="feature-name">
              <span class="feat-dir-chip ${isBearish ? 'bear' : 'bull'}">${isBearish ? '▼' : '▲'}</span>
              <span>${escapeHtml(label)}</span>
            </div>
            <div class="feature-bar feature-bar-diverging" aria-hidden="true">
              <div class="feature-midline"></div>
              <div class="feature-bar-fill ${isBearish ? 'bearish' : 'bullish'}"
                   style="left:${leftStyle};width:${halfW.toFixed(1)}%;"></div>
            </div>
            <div class="feature-percent ${isBearish ? 'bear' : 'bull'}">${isBearish ? '−' : '+'}${pct.toFixed(1)}%</div>
          </div>`;
        }

        const width = Math.min(100, Math.max(6, (pct / maxPct) * 100));
        return `<div class="feature-item" tabindex="0"
            data-tip-title="${escapeHtml(label)}"
            data-tip-body="${escapeHtml(explainText)}">
          <div class="feature-name">${escapeHtml(label)}</div>
          <div class="feature-bar">
            <div class="feature-bar-fill" style="width:${width.toFixed(1)}%;"></div>
          </div>
          <div class="feature-percent">${pct.toFixed(1)}%</div>
        </div>`;
      }).join('');
    }
  }
}

function isStaticHostedOrigin() {
  const h = window.location.hostname || '';
  return window.location.protocol === 'file:' || h.endsWith('.onrender.com');
}

const HF_ORIGIN = 'https://adityabil-aureliusapp.hf.space';
const CHART_JS_URL = 'https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js';
let chartJsPromise = null;

function ensureChartJs() {
  if (typeof Chart !== 'undefined') return Promise.resolve();
  if (chartJsPromise) return chartJsPromise;
  chartJsPromise = new Promise((resolve) => {
    const s = document.createElement('script');
    s.src = CHART_JS_URL;
    s.async = true;
    s.crossOrigin = 'anonymous';
    s.onload = () => resolve();
    s.onerror = () => {
      chartJsPromise = null;
      resolve();
    };
    document.head.appendChild(s);
  });
  return chartJsPromise;
}

function scheduleIdleTask(fn, fallbackMs = 1500) {
  if (typeof window.requestIdleCallback === 'function') {
    window.requestIdleCallback(fn, { timeout: 3000 });
  } else {
    setTimeout(fn, fallbackMs);
  }
}

(function warmStaticResources() {
  const kick = () => scheduleIdleTask(() => {
    if (isStaticHostedOrigin()) {
      // Silently wake sleeping HF Space and warm TLS before user clicks Analyze
      fetch(`${HF_ORIGIN}/config`, { method: 'GET', mode: 'cors', cache: 'no-store' }).catch(() => {});
    }
    ensureChartJs();
  }, 1200);
  if (document.readyState === 'complete') kick();
  else window.addEventListener('load', kick, { once: true });
})();

(async function loadModelCard() {
  if (isStaticHostedOrigin()) {
    const el = id => document.getElementById(id);
    if (el('miHoldoutAuc')) el('miHoldoutAuc').textContent = 'ON ANALYZE';
    if (el('miHoldoutEce')) el('miHoldoutEce').textContent = 'CALIBRATED';
    return;
  }
  const fetchJsonSafe = async (url) => {
    try {
      const r = await fetch(url);
      const ct = r.headers.get('content-type') || '';
      if (!r.ok || !ct.includes('application/json')) return null;
      return await r.json();
    } catch {
      return null;
    }
  };
  const [j, tj, uj] = await Promise.all([
    fetchJsonSafe('/model_info'),
    fetchJsonSafe('/api/market_tape'),
    fetchJsonSafe('/api/universe'),
  ]);
  if (j) {
    const cfg = j.config || {};
    const hold = (j.validation_metrics && j.validation_metrics.holdout) || {};
    syncEngineDiagnostics({
      active_model_type: j.runtime_model || cfg.active_model_type,
      num_features: (j.runtime_features && j.runtime_features.length) || cfg.num_features,
      forward_days: cfg.forward_days || 3,
      calibrator: (cfg.calibrator && cfg.calibrator.method) || (j.hyperparameters && j.hyperparameters.calibrator),
      holdout_roc_auc: hold.roc_auc,
      holdout_ece: hold.ece,
      holdout_brier_score: hold.brier_score,
      global_feature_importances: j.feature_importances || [],
    }, null, false);
  }
  if (tj && tj.quotes && tj.quotes.length) buildTicker(tj.quotes);
  if (uj && Array.isArray(uj.assets) && uj.assets.length) {
    universeAssets = uj.assets;
    const countEl = document.getElementById('universeCountLabel');
    if (countEl) countEl.textContent = String(universeAssets.length);
  }
})();

// ── MULTI-MARKET UNIVERSE EXPLORER ──
const EMBEDDED_UNIVERSE_ROWS = [["AAPL","Apple Inc.","US","USD","NASDAQ"],["AMD","Advanced Micro Devices, Inc.","US","USD","NASDAQ"],["AMZN","Amazon.com, Inc.","US","USD","NASDAQ"],["AVGO","Broadcom Inc.","US","USD","NASDAQ"],["BAC","Bank of America Corporation","US","USD","NYSE"],["BRK-B","Berkshire Hathaway Inc.","US","USD","NYSE"],["CAT","Caterpillar Inc.","US","USD","NYSE"],["COST","Costco Wholesale Corporation","US","USD","NASDAQ"],["CRM","Salesforce, Inc.","US","USD","NYSE"],["CVX","Chevron Corporation","US","USD","NYSE"],["GOOGL","Alphabet Inc.","US","USD","NASDAQ"],["GS","The Goldman Sachs Group, Inc.","US","USD","NYSE"],["HD","The Home Depot, Inc.","US","USD","NYSE"],["INTC","Intel Corporation","US","USD","NASDAQ"],["JNJ","Johnson & Johnson","US","USD","NYSE"],["JPM","JPMorgan Chase & Co.","US","USD","NYSE"],["LLY","Eli Lilly and Company","US","USD","NYSE"],["META","Meta Platforms, Inc.","US","USD","NASDAQ"],["MSFT","Microsoft Corporation","US","USD","NASDAQ"],["NVDA","NVIDIA Corporation","US","USD","NASDAQ"],["PG","The Procter & Gamble Company","US","USD","NYSE"],["QCOM","QUALCOMM Incorporated","US","USD","NASDAQ"],["QQQ","Invesco QQQ Trust","US","USD","NASDAQ"],["SPY","SPDR S&P 500 ETF Trust","US","USD","NYSEArca"],["TSLA","Tesla, Inc.","US","USD","NASDAQ"],["UNH","UnitedHealth Group Incorporated","US","USD","NYSE"],["V","Visa Inc.","US","USD","NYSE"],["WMT","Walmart Inc.","US","USD","NASDAQ"],["XOM","Exxon Mobil Corporation","US","USD","NYSE"],["ADANIENT.NS","Adani Enterprises Limited","India","INR","NSE"],["ADANIPORTS.NS","Adani Ports and Special Economic Zone Limited","India","INR","NSE"],["APOLLOHOSP.NS","Apollo Hospitals Enterprise Limited","India","INR","NSE"],["ASIANPAINT.NS","Asian Paints Limited","India","INR","NSE"],["AXISBANK.NS","Axis Bank Limited","India","INR","NSE"],["BAJAJ-AUTO.NS","Bajaj Auto Limited","India","INR","NSE"],["BAJAJFINSV.NS","Bajaj Finserv Ltd.","India","INR","NSE"],["BAJFINANCE.NS","Bajaj Finance Limited","India","INR","NSE"],["BEL.NS","Bharat Electronics Limited","India","INR","NSE"],["BHARTIARTL.NS","Bharti Airtel Limited","India","INR","NSE"],["BSE.NS","BSE Limited","India","INR","NSE"],["CIPLA.NS","Cipla Limited","India","INR","NSE"],["COALINDIA.NS","Coal India Limited","India","INR","NSE"],["DRREDDY.NS","Dr. Reddy's Laboratories Limited","India","INR","NSE"],["EICHERMOT.NS","Eicher Motors Limited","India","INR","NSE"],["ETERNAL.NS","Eternal Limited","India","INR","NSE"],["GRASIM.NS","Grasim Industries Limited","India","INR","NSE"],["HCLTECH.NS","HCL Technologies Limited","India","INR","NSE"],["HDFCBANK.NS","HDFC Bank Limited","India","INR","NSE"],["HDFCLIFE.NS","HDFC Life Insurance Company Limited","India","INR","NSE"],["HINDALCO.NS","Hindalco Industries Limited","India","INR","NSE"],["HINDUNILVR.NS","Hindustan Unilever Limited","India","INR","NSE"],["ICICIBANK.NS","ICICI Bank Limited","India","INR","NSE"],["INDIGO.NS","InterGlobe Aviation Limited","India","INR","NSE"],["INFY.NS","Infosys Limited","India","INR","NSE"],["ITC.NS","ITC Limited","India","INR","NSE"],["JIOFIN.NS","Jio Financial Services Limited","India","INR","NSE"],["JSWSTEEL.NS","JSW Steel Limited","India","INR","NSE"],["KOTAKBANK.NS","Kotak Mahindra Bank Limited","India","INR","NSE"],["LT.NS","Larsen & Toubro Limited","India","INR","NSE"],["M&M.NS","Mahindra & Mahindra Limited","India","INR","NSE"],["MARUTI.NS","Maruti Suzuki India Limited","India","INR","NSE"],["MAXHEALTH.NS","Max Healthcare Institute Limited","India","INR","NSE"],["NESTLEIND.NS","Nestlé India Limited","India","INR","NSE"],["NTPC.NS","NTPC Limited","India","INR","NSE"],["ONGC.NS","Oil and Natural Gas Corporation Limited","India","INR","NSE"],["POWERGRID.NS","Power Grid Corporation of India Limited","India","INR","NSE"],["RELIANCE.NS","Reliance Industries Limited","India","INR","NSE"],["SBILIFE.NS","SBI Life Insurance Company Limited","India","INR","NSE"],["SBIN.NS","State Bank of India","India","INR","NSE"],["SHRIRAMFIN.NS","Shriram Finance Limited","India","INR","NSE"],["SUNPHARMA.NS","Sun Pharmaceutical Industries Limited","India","INR","NSE"],["TATACONSUM.NS","Tata Consumer Products Limited","India","INR","NSE"],["TATASTEEL.NS","Tata Steel Limited","India","INR","NSE"],["TCS.NS","Tata Consultancy Services Limited","India","INR","NSE"],["TECHM.NS","Tech Mahindra Limited","India","INR","NSE"],["TITAN.NS","Titan Company Limited","India","INR","NSE"],["TMPV.NS","Tata Motors Passenger Vehicles Limited","India","INR","NSE"],["TRENT.NS","Trent Limited","India","INR","NSE"],["ULTRACEMCO.NS","UltraTech Cement Limited","India","INR","NSE"],["ABBN.SW","ABB Ltd","Europe","CHF","SIX Swiss Exchange"],["AIR.PA","Airbus SE","Europe","EUR","Euronext Paris"],["ALV.DE","Allianz SE","Europe","EUR","XETRA"],["ASML.AS","ASML Holding N.V.","Europe","EUR","Euronext Amsterdam"],["CFR.SW","Compagnie Financière Richemont SA","Europe","CHF","SIX Swiss Exchange"],["DTE.DE","Deutsche Telekom AG","Europe","EUR","XETRA"],["IBE.MC","Iberdrola, S.A.","Europe","EUR","BME Spanish Exchanges"],["ITX.MC","Industria de Diseño Textil, S.A.","Europe","EUR","BME Spanish Exchanges"],["MC.PA","LVMH Moët Hennessy - Louis Vuitton, Société Européenne","Europe","EUR","Euronext Paris"],["NESN.SW","Nestlé S.A.","Europe","CHF","SIX Swiss Exchange"],["NOVN.SW","Novartis AG","Europe","CHF","SIX Swiss Exchange"],["NOVO-B.CO","Novo Nordisk A/S","Europe","DKK","Nasdaq Copenhagen"],["OR.PA","L'Oréal S.A.","Europe","EUR","Euronext Paris"],["RACE.MI","Ferrari N.V.","Europe","EUR","Borsa Italiana"],["RMS.PA","Hermès International Société en commandite par actions","Europe","EUR","Euronext Paris"],["RO.SW","Roche Holding AG","Europe","CHF","SIX Swiss Exchange"],["SAN.MC","Banco Santander, S.A.","Europe","EUR","BME Spanish Exchanges"],["SAN.PA","Sanofi","Europe","EUR","Euronext Paris"],["SAP.DE","SAP SE","Europe","EUR","XETRA"],["SIE.DE","Siemens Aktiengesellschaft","Europe","EUR","XETRA"],["SU.PA","Schneider Electric S.E.","Europe","EUR","Euronext Paris"],["TTE.PA","TotalEnergies SE","Europe","EUR","Euronext Paris"],["UBSG.SW","UBS Group AG","Europe","CHF","SIX Swiss Exchange"],["UCG.MI","UniCredit S.p.A.","Europe","EUR","Borsa Italiana"],["AZN.L","AstraZeneca PLC","UK","GBP","LSE"],["BP.L","BP p.l.c.","UK","GBP","LSE"],["GSK.L","GSK plc","UK","GBP","LSE"],["HSBA.L","HSBC Holdings plc","UK","GBP","LSE"],["LSEG.L","London Stock Exchange Group plc","UK","GBP","LSE"],["REL.L","RELX PLC","UK","GBP","LSE"],["RIO.L","Rio Tinto Group","UK","GBP","LSE"],["RR.L","Rolls-Royce Holdings plc","UK","GBP","LSE"],["SHEL.L","Shell plc","UK","GBP","LSE"],["ULVR.L","Unilever PLC","UK","GBP","LSE"],["4063.T","Shin-Etsu Chemical Co., Ltd.","Japan","JPY","TSE"],["6098.T","Recruit Holdings Co., Ltd.","Japan","JPY","TSE"],["6501.T","Hitachi, Ltd.","Japan","JPY","TSE"],["6758.T","Sony Group Corporation","Japan","JPY","TSE"],["6861.T","Keyence Corporation","Japan","JPY","TSE"],["7203.T","Toyota Motor Corporation","Japan","JPY","TSE"],["7974.T","Nintendo Co., Ltd.","Japan","JPY","TSE"],["8035.T","Tokyo Electron Limited","Japan","JPY","TSE"],["8306.T","Mitsubishi UFJ Financial Group, Inc.","Japan","JPY","TSE"],["8316.T","Sumitomo Mitsui Financial Group, Inc.","Japan","JPY","TSE"],["9983.T","Fast Retailing Co., Ltd.","Japan","JPY","TSE"],["9984.T","SoftBank Group Corp.","Japan","JPY","TSE"],["BMO.TO","Bank of Montreal","Canada","CAD","TSX"],["BN.TO","Brookfield Corporation","Canada","CAD","TSX"],["CNQ.TO","Canadian Natural Resources Limited","Canada","CAD","TSX"],["CSU.TO","Constellation Software Inc.","Canada","CAD","TSX"],["ENB.TO","Enbridge Inc.","Canada","CAD","TSX"],["RY.TO","Royal Bank of Canada","Canada","CAD","TSX"],["SHOP.TO","Shopify Inc.","Canada","CAD","TSX"],["TD.TO","The Toronto-Dominion Bank","Canada","CAD","TSX"],["BHP.AX","BHP Group Limited","Australia","AUD","ASX"],["CBA.AX","Commonwealth Bank of Australia","Australia","AUD","ASX"],["CSL.AX","CSL Limited","Australia","AUD","ASX"],["NAB.AX","National Australia Bank Limited","Australia","AUD","ASX"],["D05.SI","DBS Group Holdings Ltd","Singapore","SGD","SGX"],["1299.HK","AIA Group Limited","Hong Kong","HKD","HKEX"],["BTC-USD","Bitcoin USD","Crypto","USD","CCC"]];
let universeAssets = EMBEDDED_UNIVERSE_ROWS.map(r => ({
  ticker: r[0], name: r[1], market: r[2], currency: r[3], exchange: r[4],
}));
let activeMarketFilter = 'ALL';
let suggestionsOpen = false;
let activeSuggestionIdx = -1;

const MARKET_QUICK_PICKS = {
  ALL: ['NVDA', 'AAPL', 'RELIANCE.NS', 'ASML.AS', 'AZN.L', '7203.T', 'RY.TO', 'BTC-USD'],
  US: ['NVDA', 'AAPL', 'MSFT', 'AMZN', 'META', 'BRK-B', 'JPM', 'SPY'],
  India: ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS', 'SBIN.NS', 'LT.NS', 'M&M.NS'],
  Europe: ['ASML.AS', 'SAP.DE', 'MC.PA', 'NOVO-B.CO', 'SIE.DE', 'RACE.MI', 'NESN.SW', 'RO.SW'],
  UK: ['AZN.L', 'SHEL.L', 'HSBA.L', 'ULVR.L', 'BP.L', 'RR.L', 'GSK.L', 'RIO.L'],
  Japan: ['7203.T', '6758.T', '8306.T', '9984.T', '8035.T', '7974.T', '6861.T', '9983.T'],
  Canada: ['RY.TO', 'SHOP.TO', 'TD.TO', 'ENB.TO', 'BN.TO', 'CNQ.TO', 'BMO.TO', 'CSU.TO'],
  Australia: ['CBA.AX', 'BHP.AX', 'CSL.AX', 'NAB.AX'],
  Asia: ['D05.SI', '1299.HK'],
  Crypto: ['BTC-USD'],
};

function matchesMarketFilter(asset, filter) {
  if (!filter || filter === 'ALL') return true;
  if (filter === 'Asia') return asset.market === 'Singapore' || asset.market === 'Hong Kong';
  return asset.market === filter;
}

function renderQuickChips(market) {
  const row = document.getElementById('quickChipsRow');
  if (!row) return;
  const picks = MARKET_QUICK_PICKS[market] || MARKET_QUICK_PICKS.ALL;
  const chipsHtml = picks.map(sym =>
    `<button type="button" class="symbol-chip">${escapeHtml(sym)}</button>`
  ).join('');
  row.innerHTML = `<span class="chip-label">QUICK:</span>${chipsHtml}`;
  row.querySelectorAll('.symbol-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      document.getElementById('stockSymbol').value = btn.textContent;
      hideSuggestions();
    });
  });
}

function updateActiveSuggestion(items) {
  items.forEach((el, idx) => {
    const active = idx === activeSuggestionIdx;
    el.classList.toggle('is-active', active);
    el.setAttribute('aria-selected', String(active));
    if (active) el.scrollIntoView({ block: 'nearest' });
  });
}

function renderSuggestions(query = '', forceShowAll = false) {
  const box = document.getElementById('tickerSuggestions');
  if (!box) return;
  activeSuggestionIdx = -1;
  const q = String(query || '').trim().toLowerCase();
  let pool = universeAssets.filter(a => matchesMarketFilter(a, activeMarketFilter));
  if (q && !forceShowAll) {
    pool = pool.filter(a =>
      a.ticker.toLowerCase().includes(q) ||
      a.name.toLowerCase().includes(q) ||
      a.market.toLowerCase().includes(q) ||
      a.exchange.toLowerCase().includes(q)
    );
    pool.sort((a, b) => {
      const aExact = a.ticker.toLowerCase().startsWith(q) ? 0 : 1;
      const bExact = b.ticker.toLowerCase().startsWith(q) ? 0 : 1;
      if (aExact !== bExact) return aExact - bExact;
      return a.ticker.localeCompare(b.ticker);
    });
  }
  const shown = pool.slice(0, 60);
  if (!shown.length) {
    box.innerHTML = `<div class="suggestion-header"><span>CUSTOM SYMBOL · PRESS ANALYZE</span><span>${escapeHtml(activeMarketFilter)}</span></div>`;
    box.classList.remove('hidden');
    suggestionsOpen = true;
    return;
  }
  const headerText = q && !forceShowAll
    ? `${pool.length} MATCH${pool.length === 1 ? '' : 'ES'} IN ${activeMarketFilter.toUpperCase()}`
    : `${pool.length} TICKERS · ${activeMarketFilter.toUpperCase()} UNIVERSE`;
  const rowsHtml = shown.map(a => `
    <button type="button" class="suggestion-item" role="option" aria-selected="false" data-ticker="${escapeHtml(a.ticker)}">
      <div class="suggestion-left">
        <span class="suggestion-sym">${escapeHtml(a.ticker)}</span>
        <span class="suggestion-name">${escapeHtml(a.name)}</span>
      </div>
      <span class="suggestion-meta">${escapeHtml(a.market)} · ${escapeHtml(a.currency)}</span>
    </button>
  `).join('');
  box.innerHTML = `<div class="suggestion-header"><span>${escapeHtml(headerText)}</span><span>${shown.length < pool.length ? `TOP ${shown.length}` : 'ALL SHOWN'}</span></div>${rowsHtml}`;
  box.classList.remove('hidden');
  suggestionsOpen = true;
  box.querySelectorAll('.suggestion-item').forEach(btn => {
    btn.addEventListener('click', () => {
      document.getElementById('stockSymbol').value = btn.dataset.ticker;
      hideSuggestions();
    });
  });
}

function hideSuggestions() {
  const box = document.getElementById('tickerSuggestions');
  const toggleBtn = document.getElementById('universeBrowseBtn');
  if (box) box.classList.add('hidden');
  if (toggleBtn) toggleBtn.classList.remove('active');
  suggestionsOpen = false;
  activeSuggestionIdx = -1;
}

function initUniverseExplorer() {
  const countEl = document.getElementById('universeCountLabel');
  if (countEl) countEl.textContent = String(universeAssets.length);
  renderQuickChips(activeMarketFilter);

  document.querySelectorAll('.market-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.market-tab').forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      activeMarketFilter = tab.dataset.market || 'ALL';
      renderQuickChips(activeMarketFilter);
      if (typeof window.setGlobeMarket === 'function') {
        window.setGlobeMarket(activeMarketFilter);
      }
      if (suggestionsOpen) {
        renderSuggestions('', true);
      }
    });
  });

  const browseBtn = document.getElementById('universeBrowseBtn');
  if (browseBtn) {
    browseBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (suggestionsOpen) {
        hideSuggestions();
      } else {
        browseBtn.classList.add('active');
        renderSuggestions('', true);
      }
    });
  }

  document.addEventListener('click', (e) => {
    const sc = document.querySelector('.search-container');
    if (suggestionsOpen && sc && !sc.contains(e.target)) {
      hideSuggestions();
    }
  });
}
initUniverseExplorer();

// ── SYMBOL INPUT WITH KEYBOARD ARROW NAVIGATION ──
const stockInput = document.getElementById('stockSymbol');
if (stockInput) {
  stockInput.addEventListener('input', e => {
    e.target.value = e.target.value.toUpperCase();
    const q = e.target.value.trim();
    if (q.length >= 1) {
      renderSuggestions(q, false);
    } else {
      hideSuggestions();
    }
  });
  stockInput.addEventListener('keydown', e => {
    const box = document.getElementById('tickerSuggestions');
    const items = box ? Array.from(box.querySelectorAll('.suggestion-item')) : [];
    if (e.key === 'ArrowDown' && suggestionsOpen && items.length) {
      e.preventDefault();
      activeSuggestionIdx = (activeSuggestionIdx + 1) % items.length;
      updateActiveSuggestion(items);
    } else if (e.key === 'ArrowUp' && suggestionsOpen && items.length) {
      e.preventDefault();
      activeSuggestionIdx = activeSuggestionIdx <= 0 ? items.length - 1 : activeSuggestionIdx - 1;
      updateActiveSuggestion(items);
    } else if (e.key === 'Escape') {
      hideSuggestions();
    } else if (e.key === 'Enter') {
      if (suggestionsOpen && activeSuggestionIdx >= 0 && items[activeSuggestionIdx]) {
        e.preventDefault();
        stockInput.value = items[activeSuggestionIdx].dataset.ticker;
        hideSuggestions();
        return;
      }
      hideSuggestions();
      runPredict();
    }
  });
}

// ── PREDICT ──
let priceChart = null;
let currentStockData = [];
let currentCurrency = 'USD';
let currentChartMode = 'line'; // 'line' | 'candles'
const HF_API_BASE = `${HF_ORIGIN}/gradio_api`;
const PREDICT_CACHE_TTL_MS = 90 * 1000;
const PREDICT_CACHE_MAX = 20;
const predictCache = new Map();
let predictInFlight = null;

function getCachedPrediction(sym) {
  const entry = predictCache.get(sym);
  if (!entry) return null;
  if (Date.now() - entry.ts > PREDICT_CACHE_TTL_MS) {
    predictCache.delete(sym);
    return null;
  }
  return entry.data;
}

function setCachedPrediction(sym, data) {
  if (predictCache.size >= PREDICT_CACHE_MAX) {
    const oldestKey = predictCache.keys().next().value;
    if (oldestKey !== undefined) predictCache.delete(oldestKey);
  }
  predictCache.set(sym, { ts: Date.now(), data });
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 60000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function predictWithSameOrigin(symbol) {
  const res = await fetchWithTimeout('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol }),
  }, 45000);
  const ct = res.headers.get('content-type') || '';
  if (!ct.includes('application/json')) {
    throw new Error('NON_JSON_SAME_ORIGIN');
  }
  const data = await res.json();
  if (!res.ok || data.error) {
    const err = new Error(data.error || `Prediction failed (${res.status})`);
    err.isValidation = res.status >= 400 && res.status < 500;
    throw err;
  }
  return data;
}

async function predictWithHuggingFace(symbol, attempt = 1) {
  const submit = await fetchWithTimeout(`${HF_API_BASE}/call/predict_ui`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data: [symbol] }),
  }, 60000);

  if ((submit.status === 502 || submit.status === 503 || submit.status === 504) && attempt < 2) {
    appendTerminalLine('<span class="t-loading">[~~]</span> <span class="t-text">Space is waking from sleep — retrying connection...</span>');
    await new Promise(r => setTimeout(r, 2500));
    return predictWithHuggingFace(symbol, attempt + 1);
  }
  if (!submit.ok) throw new Error(`Hugging Face request failed (${submit.status})`);

  const { event_id: eventId } = await submit.json();
  if (!eventId) throw new Error('Hugging Face did not return an event ID');

  const resultResponse = await fetchWithTimeout(`${HF_API_BASE}/call/predict_ui/${eventId}`, {
    headers: { 'Accept': 'text/event-stream' },
  }, 60000);
  const stream = await resultResponse.text();
  const blocks = stream.split(/\r?\n\r?\n/);
  const errorBlock = blocks.find(block => block.includes('event: error'));
  if (errorBlock) {
    const errorData = errorBlock.match(/^data:\s*(.*)$/m);
    throw new Error(errorData ? errorData[1] : 'Hugging Face prediction failed');
  }

  const completeBlock = blocks.find(block => block.includes('event: complete'));
  const dataLine = completeBlock && completeBlock.match(/^data:\s*(.*)$/m);
  if (!dataLine) throw new Error('Hugging Face returned no prediction result');

  const outputs = JSON.parse(dataLine[1]);
  const details = outputs[0];
  if (!details || details.error) throw new Error(details?.error || 'Prediction failed');
  return details;
}

async function runPredict() {
  const sym = document.getElementById('stockSymbol').value.trim().toUpperCase();
  if (!sym) return;

  // Prevent duplicate concurrent requests for double-clicks
  if (predictInFlight) return;

  // Instant serve from short-TTL client cache on repeat symbol clicks
  const cached = getCachedPrediction(sym);
  if (cached) {
    closeError();
    await ensureChartJs();
    renderResults(cached);
    return;
  }

  // Tactile ink-stamp ripple on Analyze button
  const btn = document.getElementById('predictBtn');
  if (btn) {
    btn.classList.remove('btn-stamp-flash');
    requestAnimationFrame(() => btn.classList.add('btn-stamp-flash'));
  }

  closeError();
  showLoading(sym);

  const chartReady = ensureChartJs();
  const fetchTask = (async () => {
    if (!isStaticHostedOrigin()) {
      try {
        return await predictWithSameOrigin(sym);
      } catch (localErr) {
        if (localErr.isValidation) throw localErr;
        return await predictWithHuggingFace(sym);
      }
    }
    return await predictWithHuggingFace(sym);
  })();

  predictInFlight = fetchTask;
  try {
    const [data] = await Promise.all([fetchTask, chartReady]);
    setCachedPrediction(sym, data);
    if (data.symbol && data.symbol !== sym) {
      setCachedPrediction(String(data.symbol).toUpperCase(), data);
    }
    hideLoading();
    renderResults(data);
  } catch (err) {
    hideLoading();
    const msg = err.name === 'AbortError'
      ? 'Inference request timed out (Hugging Face Space may be cold-starting — please retry in a moment).'
      : err.message;
    showError(msg);
  } finally {
    predictInFlight = null;
  }
}

const predictBtn = document.getElementById('predictBtn');
if (predictBtn) predictBtn.addEventListener('click', runPredict);

// ── LOADING TERMINAL & WIREFRAME BOOT SEQUENCE ──
let loadTimers = [];
function appendTerminalLine(htmlLine) {
  const body = document.getElementById('terminalBody');
  if (!body) return;
  const d = document.createElement('div');
  d.className = 't-line';
  d.innerHTML = htmlLine;
  d.style.animationDelay = '0s';
  body.appendChild(d);
  body.scrollTop = body.scrollHeight;
}

function showLoading(sym) {
  const view = document.getElementById('loading-view');
  const body = document.getElementById('terminalBody');
  const prog = document.getElementById('loadProgress');
  const caption = document.getElementById('loadingStepCaption');
  view.classList.add('show');
  if (typeof window.aureliusKickFx === 'function') window.aureliusKickFx();
  loadTimers.forEach(clearTimeout);
  loadTimers = [];
  prog.style.width = '0%';

  const safeSym = escapeHtml(sym);
  const steps = [
    {
      log: `<span class="t-prompt">$</span> <span class="t-text">aurelius analyze --symbol ${safeSym} --horizon 3d</span>`,
      cap: `Step 1/5: Dialing up ${sym} & calibrating exchange tape...`,
    },
    {
      log: `<span class="t-ok">[OK]</span> <span class="t-text">Fetching 1Y split/dividend-adjusted OHLCV + regional benchmark &amp; VIX regime...</span>`,
      cap: `Step 2/5: Pulling 1 year of prices & broad market fear gauges...`,
    },
    {
      log: `<span class="t-ok">[OK]</span> <span class="t-text">Computing 62 stationary features (Wilder RSI, TP-CCI, Parkinson vol, rolling flow)...</span>`,
      cap: `Step 3/5: Measuring momentum, trend & volatility over the past year...`,
    },
    {
      log: `<span class="t-loading">[~~]</span> <span class="t-text">Scoring multi-source financial headlines with FinBERT...</span>`,
      cap: `Step 4/5: Reading recent headlines for bullish or bearish tone...`,
    },
    {
      log: `<span class="t-ok">[OK]</span> <span class="t-text">Evaluating calibrated walk-forward ensemble + bounded log-odds fusion...</span>`,
      cap: `Step 5/5: Fusing technical odds + news into a calibrated 3-day call...`,
    },
    {
      log: `<span class="t-loading">[~~]</span> <span class="t-text">Computing TreeSHAP feature drivers &amp; 3-state conviction band...</span>`,
      cap: `Finalizing: Calculating which indicators tugged UP vs. DOWN...`,
    },
  ];

  body.innerHTML = '';
  if (caption) caption.textContent = steps[0].cap;
  steps.forEach((step, i) => {
    const t = setTimeout(() => {
      appendTerminalLine(step.log);
      if (caption) caption.textContent = step.cap;
      prog.style.width = ((i + 1) / steps.length * 90) + '%';
    }, i * 450);
    loadTimers.push(t);
  });

  const coldStartTimer = setTimeout(() => {
    appendTerminalLine('<span class="t-loading">[..]</span> <span class="t-text">Waiting on Hugging Face Space runtime (cold start can take 15–30s)...</span>');
    if (caption) caption.textContent = 'Warming up remote model server — thanks for hanging tight!';
  }, 5500);
  loadTimers.push(coldStartTimer);
}

function hideLoading() {
  loadTimers.forEach(clearTimeout);
  loadTimers = [];
  const prog = document.getElementById('loadProgress');
  if (prog) prog.style.width = '100%';
  setTimeout(() => {
    const lv = document.getElementById('loading-view');
    if (lv) lv.classList.remove('show');
  }, 60);
}

// ── ERROR ──
function showError(msg) {
  const p = document.getElementById('errorPanel');
  document.getElementById('errorMsg').textContent = msg;
  p.classList.remove('hidden');
  p.style.display = 'flex';
}
function closeError() {
  const p = document.getElementById('errorPanel');
  p.classList.add('hidden');
  p.style.display = 'none';
}

// ── EXCHANGE-AWARE MARKET SESSION STATUS ──
const US_MARKET_HOLIDAYS = new Set([
  '2025-01-01','2025-01-09','2025-01-20','2025-02-17','2025-04-18','2025-05-26',
  '2025-06-19','2025-07-04','2025-09-01','2025-11-27','2025-12-25',
  '2026-01-01','2026-01-19','2026-02-16','2026-04-03','2026-05-25',
  '2026-06-19','2026-07-03','2026-09-07','2026-11-26','2026-12-25',
  '2027-01-01','2027-01-18','2027-02-15','2027-03-26','2027-05-31',
  '2027-06-18','2027-07-05','2027-09-06','2027-11-25','2027-12-24',
]);

function getMarketSessionStatus(symbol, assetMeta = {}, now = new Date()) {
  const ex = String(assetMeta.exchange_name || '').toUpperCase();
  const tz = assetMeta.exchange_timezone || 'America/New_York';
  if (symbol.endsWith('-USD') || ex.includes('CCC') || ex.includes('CRYPTO')) {
    return { label: '● 24/7 Market Open', color: 'var(--green)' };
  }
  try {
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: tz,
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      weekday: 'short',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }).formatToParts(now);
    const get = t => (parts.find(p => p.type === t) || {}).value || '';
    const dateStr = `${get('year')}-${get('month')}-${get('day')}`;
    const wd = get('weekday').toLowerCase();
    if (wd.startsWith('sat') || wd.startsWith('sun')) {
      return { label: '● Market Closed (Weekend)', color: 'var(--red)' };
    }
    if (tz === 'America/New_York' && US_MARKET_HOLIDAYS.has(dateStr)) {
      return { label: '● Market Holiday', color: 'var(--red)' };
    }
    const mins = parseInt(get('hour'), 10) * 60 + parseInt(get('minute'), 10);
    if (tz === 'Asia/Kolkata') {
      return (mins >= 9 * 60 + 15 && mins < 15 * 60 + 30)
        ? { label: '● NSE Session Open', color: 'var(--green)' }
        : { label: '● NSE Closed', color: 'var(--red)' };
    }
    if (tz === 'Europe/London') {
      return (mins >= 8 * 60 && mins < 16 * 60 + 30)
        ? { label: '● LSE Session Open', color: 'var(--green)' }
        : { label: '● LSE Closed', color: 'var(--red)' };
    }
    if (['Europe/Paris','Europe/Berlin','Europe/Amsterdam','Europe/Madrid','Europe/Milan','Europe/Zurich','Europe/Copenhagen'].includes(tz)) {
      return (mins >= 9 * 60 && mins < 17 * 60 + 30)
        ? { label: '● EU Session Open', color: 'var(--green)' }
        : { label: '● EU Closed', color: 'var(--red)' };
    }
    if (tz === 'Asia/Tokyo') {
      if ((mins >= 9 * 60 && mins < 11 * 60 + 30) || (mins >= 12 * 60 + 30 && mins < 15 * 60 + 30)) {
        return { label: '● TSE Session Open', color: 'var(--green)' };
      }
      if (mins >= 11 * 60 + 30 && mins < 12 * 60 + 30) {
        return { label: '● TSE Midday Break', color: 'var(--amber)' };
      }
      return { label: '● TSE Closed', color: 'var(--red)' };
    }
    if (tz === 'America/Toronto') {
      return (mins >= 9 * 60 + 30 && mins < 16 * 60)
        ? { label: '● TSX Session Open', color: 'var(--green)' }
        : { label: '● TSX Closed', color: 'var(--red)' };
    }
    if (tz === 'Australia/Sydney') {
      return (mins >= 10 * 60 && mins < 16 * 60)
        ? { label: '● ASX Session Open', color: 'var(--green)' }
        : { label: '● ASX Closed', color: 'var(--red)' };
    }
    if (tz === 'Asia/Singapore') {
      return (mins >= 9 * 60 && mins < 17 * 60)
        ? { label: '● SGX Session Open', color: 'var(--green)' }
        : { label: '● SGX Closed', color: 'var(--red)' };
    }
    if (tz === 'Asia/Hong_Kong') {
      if ((mins >= 9 * 60 + 30 && mins < 12 * 60) || (mins >= 13 * 60 && mins < 16 * 60)) {
        return { label: '● HKEX Session Open', color: 'var(--green)' };
      }
      if (mins >= 12 * 60 && mins < 13 * 60) {
        return { label: '● HKEX Midday Break', color: 'var(--amber)' };
      }
      return { label: '● HKEX Closed', color: 'var(--red)' };
    }
    if (mins >= 9 * 60 + 30 && mins < 16 * 60) return { label: '● Regular Session Open', color: 'var(--green)' };
    if (mins >= 4 * 60 && mins < 9 * 60 + 30) return { label: '● Pre-Market (US)', color: 'var(--amber)' };
    if (mins >= 16 * 60 && mins < 20 * 60) return { label: '● After-Hours (US)', color: 'var(--amber)' };
    return { label: '● Market Closed', color: 'var(--red)' };
  } catch {
    return { label: '● Market Status N/A', color: 'var(--text-dim)' };
  }
}

// ── CALIBRATED 3-STATE SIGNAL ARC GAUGE ──
function polarPoint(cx, cy, r, p) {
  // p in [0, 1] maps left (180deg) -> top (90deg) -> right (0deg)
  const rad = Math.PI * (1 - Math.max(0, Math.min(1, p)));
  return { x: cx + Math.cos(rad) * r, y: cy - Math.sin(rad) * r };
}

function arcSegmentPath(cx, cy, r, p0, p1) {
  const s = polarPoint(cx, cy, r, p0);
  const e = polarPoint(cx, cy, r, p1);
  return `M ${s.x.toFixed(2)} ${s.y.toFixed(2)} A ${r} ${r} 0 0 1 ${e.x.toFixed(2)} ${e.y.toFixed(2)}`;
}

function updateSignalArcGauge(probUp, techProb, lowerThr, upperThr, signalClass) {
  const bearArc = document.getElementById('gaugeBearArc');
  const neutArc = document.getElementById('gaugeNeutralArc');
  const bullArc = document.getElementById('gaugeBullArc');
  const needle = document.getElementById('gaugeNeedleGroup');
  const techTick = document.getElementById('gaugeTechTick');
  const lowerLbl = document.getElementById('gaugeLowerLbl');
  const upperLbl = document.getElementById('gaugeUpperLbl');
  if (!bearArc || !neutArc || !bullArc || !needle) return;

  const lo = Math.max(0.05, Math.min(0.49, Number.isFinite(lowerThr) ? lowerThr : 0.495));
  const hi = Math.max(lo + 0.02, Math.min(0.95, Number.isFinite(upperThr) ? upperThr : 0.56));
  const cx = 110, cy = 110, r = 82;

  bearArc.setAttribute('d', arcSegmentPath(cx, cy, r, 0, lo));
  neutArc.setAttribute('d', arcSegmentPath(cx, cy, r, lo, hi));
  bullArc.setAttribute('d', arcSegmentPath(cx, cy, r, hi, 1));

  if (lowerLbl) lowerLbl.textContent = `${Math.round(lo * 100)}%`;
  if (upperLbl) upperLbl.textContent = `${Math.round(hi * 100)}%`;

  // Final fused probability needle rotation (-90deg left -> +90deg right)
  const p = Math.max(0, Math.min(1, Number.isFinite(probUp) ? probUp : 0.5));
  const deg = (p - 0.5) * 180;
  needle.style.transform = `rotate(${deg.toFixed(2)}deg)`;
  needle.dataset.signal = signalClass;

  // Faint ghost tick for chart-only Technical P(UP)
  if (techTick) {
    if (Number.isFinite(techProb)) {
      const tp = Math.max(0, Math.min(1, techProb));
      const tDeg = (tp - 0.5) * 180;
      techTick.style.display = '';
      techTick.style.transform = `rotate(${tDeg.toFixed(2)}deg)`;
    } else {
      techTick.style.display = 'none';
    }
  }
}

function buildPlainVerdict(signal, probUp, techProb, newsDeltaPct, isCalibrated, conflict) {
  if (!isCalibrated) {
    return 'Running on a backup heuristic score right now — treat this as a rough chart glance, not a calibrated probability.';
  }
  const pPct = Number.isFinite(probUp) ? (probUp * 100).toFixed(1) : '--';
  const movedBy = Math.abs(newsDeltaPct) >= 0.4
    ? ` News headlines nudged the chart odds by ${newsDeltaPct >= 0 ? '+' : ''}${newsDeltaPct.toFixed(1)}%.`
    : ' Recent headlines barely budged the technical odds.';
  if (signal === 'UP') {
    return `The model spots a bullish 3-day edge (${pPct}% UP) above the Neutral band — promising, though never a guarantee.${movedBy}`;
  }
  if (signal === 'DOWN') {
    return `The model leans bearish over the next 3 sessions (${pPct}% UP, below the band) — caution warranted.${movedBy}`;
  }
  if (conflict) {
    return `Price charts and news headlines are pulling opposite ways, keeping this call parked inside the Neutral zone.${movedBy}`;
  }
  return `No strong edge yet — ${pPct}% sits right inside the Neutral "wait-and-see" band rather than forcing a guess.${movedBy}`;
}

// ── RENDER RESULTS ──
function renderResults(data) {
  const sec = document.getElementById('results-section');
  sec.style.display = 'block';
  sec.classList.remove('is-visible');
  void sec.offsetWidth;
  sec.classList.add('is-visible');
  if (!document.documentElement.classList.contains('embed-mode')) {
    sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  const meta = data.asset_meta || {};
  currentCurrency = meta.currency || 'USD';
  const curSym = currencyPrefix(currentCurrency);

  // Header
  const shortName = meta.short_name && meta.short_name !== data.symbol ? meta.short_name : '';
  document.getElementById('resSymbol').textContent = data.symbol;
  const px = data.current_price != null ? data.current_price : data.latest_price;
  const dayChg = data.day_change_pct != null ? Number(data.day_change_pct) : null;
  const chgStr = dayChg != null ? ` (${dayChg >= 0 ? '+' : ''}${dayChg.toFixed(2)}%)` : '';
  const priceEl = document.getElementById('resPrice');
  priceEl.textContent = `${curSym}${Number(px).toFixed(2)}${chgStr}`;
  priceEl.classList.toggle('is-up', dayChg != null && dayChg >= 0);
  priceEl.classList.toggle('is-dn', dayChg != null && dayChg < 0);

  const utcStr = new Date().toUTCString().replace('GMT', 'UTC');
  document.getElementById('resTimestamp').textContent =
    `${shortName ? shortName + ' · ' : ''}Updated (UTC): ${utcStr}`;

  const ms = document.getElementById('resMarketStatus');
  if (ms) {
    const sess = getMarketSessionStatus(data.symbol, meta);
    ms.textContent = sess.label;
    ms.style.color = sess.color;
    ms.classList.remove('stamp-pop');
    void ms.offsetWidth;
    ms.classList.add('stamp-pop');
  }

  // Signal
  const signal = (data.prediction || data.signal || 'UNKNOWN').toUpperCase();
  const isUp = signal === 'UP';
  const isNeutral = signal === 'NEUTRAL';
  const signalClass = isNeutral ? 'neutral' : (isUp ? 'up' : 'down');
  const signalLabel = isNeutral ? 'NEUTRAL' : (isUp ? 'BULLISH' : 'BEARISH');
  const ring = document.getElementById('signalRing');
  const stext = document.getElementById('signalText');
  ring.className = 'signal-ring ' + signalClass;
  stext.className = 'signal-text rubber-stamp stamp-pop ' + signalClass;
  stext.textContent = signalLabel;

  // Restrained phosphor pulse matching call direction
  sec.classList.remove('pulse-up', 'pulse-down', 'pulse-neutral');
  void sec.offsetWidth;
  sec.classList.add(`pulse-${signalClass}`);

  const sb = document.getElementById('signalBadge');
  if (sb) {
    sb.style.color = isNeutral ? 'var(--amber)' : (isUp ? 'var(--green)' : 'var(--red)');
    sb.textContent = data.confidence_status === 'calibrated' ? 'CALIBRATED' : 'UNCALIBRATED';
    sb.className = `panel-title rubber-stamp mini-stamp stamp-pop ${data.confidence_status === 'calibrated' ? 'up' : 'neutral'}`;
  }

  const cv = document.getElementById('confValue');
  const confidence = data.confidence;
  const isCalibrated = data.confidence_status === 'calibrated' && Number.isFinite(Number(confidence));
  cv.className = 'conf-value ' + signalClass;
  if (isCalibrated) {
    animateNumber(cv, 0, Number(confidence), 900, v => v.toFixed(1) + '%');
  } else {
    const rawScore = Number(data.model_score ?? data.raw_model_score);
    if (Number.isFinite(rawScore)) {
      animateNumber(cv, 0, rawScore, 900, v => v.toFixed(1) + '/100');
    } else {
      cv.textContent = '—';
    }
  }

  const confLabelText = document.getElementById('confLabelText');
  if (confLabelText) {
    confLabelText.textContent = isCalibrated ? 'CALIBRATED CONVICTION' : 'UNCALIBRATED SCORE';
  }
  const confNote = document.getElementById('confNote');
  if (confNote) {
    confNote.textContent = isCalibrated
      ? (isNeutral ? 'CALIBRATED P(DIR) — INSIDE NEUTRAL DEAD ZONE' : 'CALIBRATED 3-DAY OUT-OF-SAMPLE PROBABILITY')
      : 'UNCALIBRATED FALLBACK SCORE — NOT A PROBABILITY';
  }

  // Arc Gauge with thresholds + Tech ghost tick
  const thr = data.decision_thresholds || {};
  const probUpNum = data.probability_up != null
    ? Number(data.probability_up)
    : (Number.isFinite(Number(data.raw_model_score)) ? Number(data.raw_model_score) / 100 : 0.5);
  const techProbNum = data.technical_probability_up != null ? Number(data.technical_probability_up) : NaN;
  updateSignalArcGauge(probUpNum, techProbNum, Number(thr.lower ?? 0.495), Number(thr.upper ?? 0.56), signalClass);

  // Breakdown chips
  const techEl = document.getElementById('techProbChip');
  const newsEl = document.getElementById('newsDeltaChip');
  const tierEl = document.getElementById('tierChip');
  const deltaPct = Number(data.sentiment_probability_delta || 0) * 100;
  if (techEl) {
    techEl.textContent = Number.isFinite(techProbNum)
      ? `Tech P(UP): ${(techProbNum * 100).toFixed(1)}%`
      : 'Tech P(UP): --';
  }
  if (newsEl) {
    newsEl.textContent = `News Δ: ${deltaPct >= 0 ? '+' : ''}${deltaPct.toFixed(2)}%`;
    newsEl.classList.toggle('is-pos', deltaPct > 0.05);
    newsEl.classList.toggle('is-neg', deltaPct < -0.05);
  }
  if (tierEl) {
    const tier = String(data.conviction_tier || 'LOW').toUpperCase();
    tierEl.textContent = `Tier: ${tier}`;
    tierEl.className = `chip-tier tier-${tier.toLowerCase()}`;
  }

  // Plain-English one-liner
  const verdictEl = document.getElementById('signalPlainVerdict');
  if (verdictEl) {
    verdictEl.textContent = buildPlainVerdict(
      signal, probUpNum, techProbNum, deltaPct, isCalibrated, Boolean(data.signal_conflict)
    );
  }

  // Tape Check / Mixed Signals Sticky Note
  const warnNote = document.getElementById('conflictStickyNote');
  const warnBody = document.getElementById('conflictStickyBody');
  const reasons = Array.isArray(data.uncertainty_reasons) ? data.uncertainty_reasons.filter(Boolean) : [];
  if (warnNote && warnBody) {
    if (data.signal_conflict || reasons.length || !isCalibrated) {
      const notes = [];
      if (data.signal_conflict) {
        notes.push('Technical price momentum and FinBERT news sentiment disagree — Neutral band widened conservatively.');
      }
      if (!isCalibrated) {
        notes.push('Verified model bundle unavailable; showing uncalibrated fallback score instead of calibrated probability.');
      }
      reasons.forEach(r => notes.push(String(r)));
      warnBody.innerHTML = notes.map(n => `<li>${escapeHtml(n)}</li>`).join('');
      warnNote.classList.remove('hidden');
      warnNote.classList.remove('stamp-pop');
      void warnNote.offsetWidth;
      warnNote.classList.add('stamp-pop');
    } else {
      warnNote.classList.add('hidden');
    }
  }

  // Sentiment VU-Meter + Track
  const score = Number((data.sentiment_score !== undefined ? data.sentiment_score : data.avg_sentiment) || 0);
  const clampedScore = Math.max(-1, Math.min(1, score));
  const norm = (clampedScore + 1) / 2;
  const pct = Math.min(Math.max(norm * 100, 5), 95);
  const track = document.getElementById('sentimentTrack');
  if (track) track.style.width = pct + '%';
  const vuNeedle = document.getElementById('vuNeedleGroup');
  if (vuNeedle) {
    const vuDeg = clampedScore * 58; // -58deg .. +58deg arc
    vuNeedle.style.transform = `rotate(${vuDeg.toFixed(1)}deg)`;
  }

  let tagLabel = 'Neutral';
  let tagColor = 'var(--amber)';
  if (score > 0.12) { tagLabel = 'Positive'; tagColor = 'var(--green)'; }
  else if (score < -0.12) { tagLabel = 'Negative'; tagColor = 'var(--red)'; }

  const sl = document.getElementById('sentimentLabel');
  const ss = document.getElementById('sentimentScore');
  const sm = document.getElementById('sentimentMeta');
  if (sl) {
    sl.textContent = tagLabel;
    sl.style.color = tagColor;
  }
  if (ss) {
    ss.textContent = `FinBERT score: ${score >= 0 ? '+' : ''}${score.toFixed(3)} (${String(data.sentiment_status || 'active').replace(/_/g, ' ')})`;
  }
  if (sm) {
    const nArt = data.articles_analysed != null ? data.articles_analysed : (data.headlines || []).length;
    sm.textContent = `${nArt} ARTICLES`;
  }

  if (document.getElementById('sentBar')) {
    setIndicator('sentBar', 'sentVal', pct, 100, tagColor, score.toFixed(3));
  }

  // Torn-slip news marquee
  const hl = document.getElementById('headlinesList');
  if (hl) {
    hl.innerHTML = '';
    const detailsList = Array.isArray(data.headline_details) && data.headline_details.length
      ? data.headline_details.slice(0, 12)
      : (data.headlines || []).map(h => ({ title: String(h), source: 'Market News', label: tagLabel.toLowerCase(), score }));

    const itemsToShow = detailsList.length
      ? detailsList
      : [{ title: 'No relevant recent headlines available', source: 'System', label: 'neutral', score: 0 }];

    const nodes = itemsToShow.map(item => {
      const hTitle = String(item.title || '').trim();
      const hSource = String(item.source || 'Market News').trim();
      const hLbl = String(item.label || 'neutral').toLowerCase();
      const hScore = Number(item.score || 0);
      const itemTagKind = hLbl === 'positive' ? 'pos' : (hLbl === 'negative' ? 'neg' : 'neu');
      const shortCode = hLbl === 'positive' ? 'POS' : (hLbl === 'negative' ? 'NEG' : 'NEU');
      const itemTagText = `${hScore >= 0 ? '+' : ''}${hScore.toFixed(2)} ${shortCode}`;

      const d = document.createElement('div');
      d.className = 'headline-item news-slip';
      d.title = `${hTitle} — ${hSource}`;

      const tag = document.createElement('span');
      tag.className = 'news-tag ' + itemTagKind;
      tag.textContent = itemTagText;
      d.appendChild(tag);

      const txt = document.createElement('span');
      txt.className = 'news-headline';
      txt.textContent = hTitle;
      d.appendChild(txt);

      const src = document.createElement('span');
      src.className = 'news-source';
      src.textContent = hSource;
      d.appendChild(src);

      return d;
    });

    nodes.forEach(n => hl.appendChild(n));
    nodes.forEach(n => hl.appendChild(n.cloneNode(true)));
  }

  // Market regime pills with plain-English tooltips
  const reg = data.market_regime || {};
  const rp = document.getElementById('regimePills');
  if (rp) {
    const pillSpecs = [];
    if (reg.vix_level != null) {
      pillSpecs.push({ key: 'vix', text: `VIX: ${Number(reg.vix_level).toFixed(1)}` });
    }
    if (reg.vol_20_ann_pct != null) {
      pillSpecs.push({ key: 'vol_20_ann', text: `20D Vol: ${Number(reg.vol_20_ann_pct).toFixed(1)}%` });
    }
    if (reg.rel_ret_20_pct != null) {
      const r20 = Number(reg.rel_ret_20_pct);
      const bm = reg.benchmark_symbol || 'SPY';
      pillSpecs.push({ key: 'rel_ret_20', text: `20D vs ${bm}: ${r20 >= 0 ? '+' : ''}${r20.toFixed(1)}%` });
    }
    if (reg.beta_60 != null) {
      pillSpecs.push({ key: 'beta', text: `Beta: ${Number(reg.beta_60).toFixed(2)}` });
    }
    rp.innerHTML = pillSpecs.map(p =>
      `<button type="button" class="regime-pill q-tip" data-glossary="${escapeHtml(p.key)}">${escapeHtml(p.text)}</button>`
    ).join('');
  }

  // Prediction reasoning
  const rsi = data.rsi != null ? Number(data.rsi) : null;
  const macd = data.macd != null ? Number(data.macd) : null;
  const bbw = data.bb_width != null ? Number(data.bb_width) : null;

  const rsiMsg = rsi == null ? '' :
    (rsi > 70 ? `RSI(14) is overbought (${rsi.toFixed(0)}).` :
    (rsi < 30 ? `RSI(14) is oversold (${rsi.toFixed(0)}).` :
     `RSI(14) is balanced (${rsi.toFixed(0)}).`));
  const macdMsg = macd == null ? '' :
    (macd > 0 ? `MACD is positive (${macd.toFixed(2)}).` : `MACD is negative (${macd.toFixed(2)}).`);
  const uncertMsg = reasons.length ? ` Caution: ${reasons.join('; ')}.` : '';

  const pr = document.getElementById('predictionReasoning');
  if (pr) {
    pr.textContent =
      `Signal: ${isNeutral ? 'Neutral' : (isUp ? 'Bullish' : 'Bearish')} (${data.conviction_tier || 'LOW'} conviction). ` +
      (isCalibrated
        ? `Calibrated P(UP)=${(Number(data.probability_up) * 100).toFixed(1)}%, P(DOWN)=${(Number(data.probability_down) * 100).toFixed(1)}%. `
        : `Uncalibrated fallback score=${Number(data.raw_model_score ?? 50).toFixed(1)}/100. `) +
      `${rsiMsg} ${macdMsg}${uncertMsg}`;
  }

  if (rsi != null) {
    setIndicator('rsiBar', 'rsiVal', rsi, 100, rsi > 70 ? 'var(--red)' : rsi < 30 ? 'var(--green)' : 'var(--amber)', rsi.toFixed(0));
  }
  if (macd != null) {
    const macdNorm = Math.min(Math.abs(macd) / (Math.max(Number(px), 1) * 0.02) * 50 + 50, 100);
    setIndicator('macdBar', 'macdVal', macdNorm, 100, macd > 0 ? 'var(--green)' : 'var(--red)', macd.toFixed(4));
  }
  if (data.volume_ratio != null) {
    const vr = Number(data.volume_ratio);
    setIndicator('volBar', 'volVal', Math.min(vr / 3 * 100, 100), 100, 'var(--chalk)', vr.toFixed(2) + 'x');
  }
  if (bbw != null) {
    setIndicator('bbBar', 'bbVal', Math.min(bbw * 500, 100), 100, 'var(--green)', bbw.toFixed(4));
  }

  // Sync live Engine Room diagnostics & TreeSHAP drivers
  if (data.model_diagnostics || data.feature_drivers) {
    syncEngineDiagnostics(data.model_diagnostics || {}, data.feature_drivers || [], true);
  }

  currentStockData = data.recent_data || [];
  const defaultSlice = currentStockData.slice(-10);

  const tabs = document.querySelectorAll('.chart-tab');
  if (tabs && tabs.length > 0) {
    tabs.forEach(t => t.classList.remove('active'));
    const first = Array.from(tabs).find(t => t.innerText.trim().includes('10'));
    (first || tabs[0]).classList.add('active');
  }

  renderChart(defaultSlice);
  renderTable(defaultSlice);
}

function setIndicator(barId, valId, value, max, color, label) {
  const bar = document.getElementById(barId);
  const val = document.getElementById(valId);
  if (!bar || !val) return;
  bar.style.width = '0%';
  bar.style.background = color;
  val.style.color = color;
  val.textContent = label;
  setTimeout(() => {
    bar.style.transition = 'width 0.9s cubic-bezier(0.4,0,0.2,1)';
    bar.style.width = Math.min(100, Math.max(0, value / max * 100)) + '%';
  }, 60);
}

function animateNumber(el, from, to, duration, formatter) {
  const start = performance.now();
  function frame(now) {
    const t = Math.min((now - start) / duration, 1);
    const ease = 1 - Math.pow(1 - t, 3);
    el.textContent = formatter(from + (to - from) * ease);
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

// ── CUSTOM CHART.JS PLUGINS (Crosshair + Candlesticks + Thermal Receipt Tooltip) ──
const crosshairPlugin = {
  id: 'aureliusCrosshair',
  afterDatasetsDraw(chart) {
    const active = chart.tooltip && chart.tooltip.getActiveElements && chart.tooltip.getActiveElements();
    if (!active || !active.length) return;
    const pricePt = active.find(a => a.datasetIndex === 0) || active[0];
    const x = pricePt.element.x;
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    const light = document.documentElement.classList.contains('light-theme');
    ctx.save();
    ctx.strokeStyle = light ? 'rgba(21, 21, 19, 0.32)' : 'rgba(255, 186, 66, 0.42)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.restore();
  },
};

const candlestickPlugin = {
  id: 'aureliusCandles',
  beforeDatasetsDraw(chart) {
    const opts = chart.config.options && chart.config.options.plugins && chart.config.options.plugins.aureliusCandles;
    if (!opts || !opts.enabled || !Array.isArray(opts.ohlcv)) return;
    const { ctx, scales: { x, y } } = chart;
    if (!x || !y) return;

    const light = document.documentElement.classList.contains('light-theme');
    const upCol = light ? '#0b6b3a' : '#39ff88';
    const dnCol = light ? '#b91c1c' : '#ff5252';
    const n = opts.ohlcv.length;
    const cw = Math.max(4, Math.min(18, (chart.chartArea.width / Math.max(n, 1)) * 0.62));

    ctx.save();
    opts.ohlcv.forEach((row, i) => {
      const open = Number(row.Open ?? row.Close ?? 0);
      const high = Number(row.High ?? Math.max(open, Number(row.Close ?? 0)));
      const low = Number(row.Low ?? Math.min(open, Number(row.Close ?? 0)));
      const close = Number(row.Close ?? open);
      const isBull = close >= open;
      const color = isBull ? upCol : dnCol;
      const xp = x.getPixelForValue(i);
      const yHigh = y.getPixelForValue(high);
      const yLow = y.getPixelForValue(low);
      const yOpen = y.getPixelForValue(open);
      const yClose = y.getPixelForValue(close);
      const top = Math.min(yOpen, yClose);
      const bodyH = Math.max(1.5, Math.abs(yClose - yOpen));

      // Wick
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(xp, yHigh);
      ctx.lineTo(xp, yLow);
      ctx.stroke();

      // Body
      ctx.fillStyle = isBull ? color : color;
      if (isBull && !light) {
        ctx.fillStyle = 'rgba(57, 255, 136, 0.25)';
        ctx.strokeStyle = upCol;
        ctx.lineWidth = 1.4;
        ctx.fillRect(xp - cw / 2, top, cw, bodyH);
        ctx.strokeRect(xp - cw / 2, top, cw, bodyH);
      } else {
        ctx.fillRect(xp - cw / 2, top, cw, bodyH);
      }
    });
    ctx.restore();
  },
};

function renderChart(data) {
  if (!data || data.length === 0) return;
  const canvas = document.getElementById('priceChart');
  if (!canvas) return;
  if (typeof Chart === 'undefined') {
    const body = canvas.parentElement;
    if (body) {
      const msg = document.createElement('div');
      msg.className = 'chart-offline-msg';
      msg.textContent = 'Chart library unavailable offline — inspect full OHLCV rows in the table.';
      body.appendChild(msg);
    }
    return;
  }
  const ctx = canvas.getContext('2d');
  if (priceChart) { priceChart.destroy(); priceChart = null; }

  const labels = data.map(r => r.Date ? r.Date.slice(5) : '');
  const closes = data.map(r => +r.Close || 0);
  const lows = data.map(r => Number(r.Low ?? r.Close ?? 0));
  const highs = data.map(r => Number(r.High ?? r.Close ?? 0));
  const vols = data.map(r => +r.Volume || 0);
  const isUp = closes[closes.length - 1] >= closes[0];
  const curSym = currencyPrefix(currentCurrency);

  const isLight = document.documentElement.classList.contains('light-theme');
  const upCol = isLight ? '#0b6b3a' : '#39ff88';
  const dnCol = isLight ? '#b91c1c' : '#ff5252';
  const stroke = isUp ? upCol : dnCol;
  const isCandles = currentChartMode === 'candles';

  const fillGrad = ctx.createLinearGradient(0, 0, 0, 260);
  fillGrad.addColorStop(0, isUp
    ? (isLight ? 'rgba(11, 107, 58, 0.20)' : 'rgba(57, 255, 136, 0.24)')
    : (isLight ? 'rgba(185, 28, 28, 0.18)' : 'rgba(255, 82, 82, 0.24)'));
  fillGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');

  const tickColor = isLight ? '#4a473f' : '#c7c1b2';
  const gridColor = isLight ? 'rgba(21, 21, 19, 0.10)' : 'rgba(217, 230, 255, 0.08)';
  // Thermal receipt / Xerox ticker slip tooltip
  const tooltipBg = isLight ? '#151513' : '#ece5d5';
  const tooltipInk = isLight ? '#ece5d5' : '#151513';
  const tooltipBorder = stroke;

  const minP = isCandles ? Math.min(...lows) : Math.min(...closes);
  const maxP = isCandles ? Math.max(...highs) : Math.max(...closes);
  const rawSpan = maxP - minP;
  const span = rawSpan > 0 ? rawSpan : Math.max(maxP * 0.02, 1);
  const padTop = Math.max(span * 0.12, maxP * 0.004);
  // Extra bottom headroom keeps volume bars tucked below the price line/candles
  const padBot = Math.max(span * 0.28, maxP * 0.006);
  const maxVol = Math.max(...vols, 1);

  const priceDataset = isCandles
    ? {
        type: 'line',
        label: 'Close',
        data: closes,
        yAxisID: 'y',
        borderColor: 'transparent',
        backgroundColor: 'transparent',
        pointRadius: 0,
        pointHoverRadius: 0,
      }
    : {
        type: 'line',
        label: 'Close',
        data: closes,
        yAxisID: 'y',
        borderColor: stroke,
        backgroundColor: fillGrad,
        borderWidth: isLight ? 2.2 : 2.3,
        fill: 'start',
        tension: 0.2,
        pointRadius: 0,
        pointHoverRadius: 5,
        pointBackgroundColor: stroke,
        pointBorderColor: isLight ? '#efeae0' : '#0d0f0e',
        pointBorderWidth: 2,
      };

  const volDataset = {
    type: 'bar',
    label: 'Volume',
    data: vols,
    yAxisID: 'yVol',
    backgroundColor: data.map(r => {
      const o = Number(r.Open ?? r.Close ?? 0);
      const c = Number(r.Close ?? o);
      return c >= o
        ? (isLight ? 'rgba(11, 107, 58, 0.22)' : 'rgba(57, 255, 136, 0.20)')
        : (isLight ? 'rgba(185, 28, 28, 0.20)' : 'rgba(255, 82, 82, 0.20)');
    }),
    borderWidth: 0,
    barPercentage: 0.72,
    categoryPercentage: 0.84,
    order: 2,
  };

  priceChart = new Chart(ctx, {
    type: 'bar',
    plugins: [crosshairPlugin, candlestickPlugin],
    data: {
      labels,
      datasets: [priceDataset, volDataset],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      hover: { mode: 'index', intersect: false },
      transitions: {
        active: { animation: { duration: 0 } },
      },
      plugins: {
        legend: { display: false },
        aureliusCandles: { enabled: isCandles, ohlcv: data },
        tooltip: {
          backgroundColor: tooltipBg,
          borderColor: tooltipBorder,
          borderWidth: 2,
          cornerRadius: 2,
          titleColor: tooltipInk,
          bodyColor: tooltipInk,
          titleFont: { family: '"JetBrains Mono", monospace', size: 11, weight: 'bold' },
          bodyFont: { family: '"JetBrains Mono", monospace', size: 11 },
          padding: 12,
          displayColors: false,
          callbacks: {
            title: items => {
              const idx = items[0] ? items[0].dataIndex : 0;
              const row = data[idx] || {};
              return `── ${row.Date || labels[idx] || ''} ──`;
            },
            label: () => null,
            afterBody: items => {
              const idx = items[0] ? items[0].dataIndex : 0;
              const row = data[idx] || {};
              const o = Number(row.Open ?? row.Close ?? 0);
              const h = Number(row.High ?? row.Close ?? 0);
              const l = Number(row.Low ?? row.Close ?? 0);
              const c = Number(row.Close ?? 0);
              const v = Number(row.Volume ?? 0);
              return [
                `OPEN : ${curSym}${o.toFixed(2)}`,
                `HIGH : ${curSym}${h.toFixed(2)}`,
                `LOW  : ${curSym}${l.toFixed(2)}`,
                `CLOSE: ${curSym}${c.toFixed(2)}`,
                `VOL  : ${v ? (v / 1e6).toFixed(2) + 'M' : '--'}`,
              ];
            },
          },
        },
      },
      scales: {
        x: {
          grid: { display: false, drawTicks: false },
          ticks: {
            color: tickColor,
            font: { family: '"JetBrains Mono", monospace', size: 10 },
            maxTicksLimit: 7,
          },
        },
        y: {
          position: 'right',
          beginAtZero: false,
          min: Math.max(0, minP - padBot),
          max: maxP + padTop,
          grid: { color: gridColor, drawBorder: false },
          ticks: {
            color: tickColor,
            maxTicksLimit: 6,
            font: { family: '"JetBrains Mono", monospace', size: 10 },
            callback: v => curSym + Number(v).toLocaleString(undefined, {
              minimumFractionDigits: Math.abs(v) < 10 ? 2 : 0,
              maximumFractionDigits: Math.abs(v) < 10 ? 2 : 0,
            }),
          },
        },
        yVol: {
          display: false,
          position: 'left',
          min: 0,
          max: maxVol * 4.6, // Tuck volume histogram cleanly into lower ~22% of chart
          grid: { display: false },
        },
      },
      animation: { duration: 480, easing: 'easeOutCubic' },
    },
  });
}

function renderTable(data) {
  const tbody = document.getElementById('tableBody');
  if (!tbody) return;
  tbody.innerHTML = '';
  const curSym = currencyPrefix(currentCurrency);
  const rows = data || [];
  const maxVol = Math.max(...rows.map(r => +r.Volume || 0), 1);
  const offset = Math.max(0, currentStockData.length - rows.length);

  const recent = rows.slice().reverse();
  recent.forEach((row, idx) => {
    const prevRow = recent[idx + 1] || (offset > 0 ? currentStockData[offset - 1] : null);
    const close = +row.Close || 0;
    const prevClose = prevRow ? (+prevRow.Close || close) : (+row.Open || close);
    const chgPct = prevClose > 0 ? ((close - prevClose) / prevClose) * 100 : 0;
    const isUp = chgPct >= 0;
    const vol = +row.Volume || 0;
    const volPct = Math.min(100, Math.max(4, (vol / maxVol) * 100));

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${escapeHtml((row.Date || '').slice(5))}</td>
      <td class="td-close">${escapeHtml(curSym)}${close.toFixed(2)}</td>
      <td class="td-chg ${isUp ? 'up' : 'dn'}">${isUp ? '▲' : '▼'} ${Math.abs(chgPct).toFixed(1)}%</td>
      <td class="td-vol">
        <div class="td-vol-inner">
          <div class="vol-spark-wrap">
            <div class="vol-spark-bar ${isUp ? 'up' : 'dn'}" style="width:${volPct.toFixed(0)}%;"></div>
          </div>
          <span>${vol ? (vol / 1e6).toFixed(2) + 'M' : '--'}</span>
        </div>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

// ── CHART RANGE TABS + LINE/CANDLES MODE TOGGLE ──
function getActiveSliceCount() {
  const activeTab = document.querySelector('.chart-tab.active');
  const label = activeTab ? (activeTab.innerText || '').trim() : '10D';
  if (label.startsWith('60')) return 60;
  if (label.startsWith('30')) return 30;
  return 10;
}

document.querySelectorAll('.chart-tab').forEach(tab => {
  tab.addEventListener('click', function () {
    document.querySelectorAll('.chart-tab').forEach(t => t.classList.remove('active'));
    this.classList.add('active');
    if (!currentStockData || currentStockData.length === 0) return;
    const subset = currentStockData.slice(-getActiveSliceCount());
    renderChart(subset);
    renderTable(subset);
  });
});

document.querySelectorAll('.chart-mode-btn').forEach(btn => {
  btn.addEventListener('click', function () {
    const mode = this.dataset.mode === 'candles' ? 'candles' : 'line';
    currentChartMode = mode;
    document.querySelectorAll('.chart-mode-btn').forEach(b => {
      const active = b === this;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    });
    if (currentStockData && currentStockData.length > 0) {
      renderChart(currentStockData.slice(-getActiveSliceCount()));
    }
  });
});

// ── NAVIGATION (top bar — behavior unchanged) ──
function setupTopNav() {
  const links = document.querySelectorAll('.nav-link');
  if (!links || links.length === 0) return;

  const scrollToId = (id) => {
    const el = document.getElementById(id) || document.querySelector(id);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  links.forEach(link => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const label = (link.textContent || '').trim().toUpperCase();
      let targetId = 'results-section';
      if (label === 'DASHBOARD') targetId = 'cover-page';
      else if (label === 'ANALYZE') targetId = 'app-hero';
      else if (label === 'THE ENGINE ROOM') targetId = 'engine-room-section';
      else if (label === 'ABOUT') targetId = 'footer';

      links.forEach(l => l.classList.remove('active'));
      link.classList.add('active');

      if (targetId === 'footer') {
        const f = document.querySelector('footer');
        if (f) f.scrollIntoView({ behavior: 'smooth', block: 'start' });
      } else {
        scrollToId(targetId);
      }
    });
  });
}
setupTopNav();

// ── THEME TOGGLE (behavior & storage key unchanged) ──
(function () {
  const themeToggle = document.getElementById('themeToggle');
  const html = document.documentElement;
  const STORAGE_KEY = 'aurelius-theme';

  function getStoredTheme() {
    try {
      return localStorage.getItem(STORAGE_KEY) === 'light' ? 'light' : 'dark';
    } catch (e) {
      return 'dark';
    }
  }

  function refreshChartTheme() {
    if (!priceChart || !currentStockData || currentStockData.length === 0) return;
    renderChart(currentStockData.slice(-getActiveSliceCount()));
  }

  function setTheme(theme, persist = true) {
    const isLight = theme === 'light';
    html.classList.toggle('light-theme', isLight);
    if (themeToggle) {
      const label = isLight ? 'Switch to dark mode' : 'Switch to light mode';
      themeToggle.innerHTML = isLight
        ? '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>'
        : '<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
      themeToggle.title = label;
      themeToggle.setAttribute('aria-label', label);
      themeToggle.setAttribute('aria-pressed', String(isLight));
    }
    if (persist) {
      try {
        localStorage.setItem(STORAGE_KEY, isLight ? 'light' : 'dark');
      } catch (e) {}
    }
    refreshChartTheme();
    document.dispatchEvent(new CustomEvent('aurelius:theme-change', { detail: { theme: isLight ? 'light' : 'dark' } }));
  }

  function toggleTheme() {
    const next = html.classList.contains('light-theme') ? 'dark' : 'light';
    setTheme(next, true);
  }

  if (themeToggle) {
    themeToggle.addEventListener('click', toggleTheme);
  }
  setTheme(getStoredTheme(), false);
})();

// ── URL DEEP-LINKING (?symbol=) & COMPACT EMBED MODE (?embed=1) ──
(function initUrlParams() {
  const params = new URLSearchParams(window.location.search);
  const isEmbed = params.get('embed') === '1';

  if (isEmbed) {
    document.documentElement.classList.add('embed-mode');
    if (document.body) {
      document.body.classList.add('embed-mode');
    }
  }

  const rawSymbol = params.get('symbol');
  if (!rawSymbol) return;

  const cleanSymbol = rawSymbol.trim().toUpperCase();
  if (!/^[A-Z0-9.\-^=]{1,16}$/.test(cleanSymbol)) return;

  const input = document.getElementById('stockSymbol');
  if (input) {
    input.value = cleanSymbol;
  }
  hideSuggestions();

  window.setTimeout(() => {
    runPredict();
  }, 0);
})();
