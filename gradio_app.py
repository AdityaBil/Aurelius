"""Gradio entry point for the free Hugging Face Space.

The existing Flask application remains the prediction backend. A Flask test
client lets the Gradio UI reuse the same validation, model inference, news,
and sentiment code without opening a second HTTP server.
"""

import html
import os

# Hugging Face provides this package in ZeroGPU Spaces. Import it before
# torch/transformers when available; local runs can still work without it.
try:
    import spaces  # noqa: F401
except ImportError:
    spaces = None

import gradio as gr
import pandas as pd

import app as backend


if spaces is not None:
    # ZeroGPU requires at least one decorated function at startup. The ML
    # inference below is intentionally run on CPU.
    @spaces.GPU
    def _zero_gpu_registration():
        return None


def predict_ui(symbol):
    symbol = (symbol or "").strip().upper()
    if not symbol:
        return (
            {"error": "Enter a stock ticker, for example AAPL"},
            "### Enter a ticker",
            pd.DataFrame(),
            "",
        )

    response = backend.app.test_client().post(
        "/api/predict",
        json={"symbol": symbol},
    )
    payload = response.get_json(silent=True) or {
        "error": "The prediction service returned no data"
    }

    if response.status_code >= 400:
        return (
            payload,
            f"### Error\n{html.escape(str(payload.get('error', 'Prediction failed')))}",
            pd.DataFrame(),
            "",
        )

    signal = str(payload.get("signal", "UNKNOWN")).upper()
    confidence = float(payload.get("confidence", 0.0))
    conf_status = payload.get("confidence_status", "uncalibrated")
    tier = payload.get("conviction_tier", "LOW")
    tech_p = payload.get("technical_probability_up")
    sent_delta = payload.get("sentiment_probability_delta")

    if signal == "UP":
        color = "#00c878"
    elif signal == "NEUTRAL":
        color = "#ffb800"
    else:
        color = "#e05252"

    diag = payload.get("model_diagnostics") or {}
    regime = payload.get("market_regime") or {}
    tech_str = f"{float(tech_p) * 100:.1f}%" if tech_p is not None else "—"
    delta_str = f"{float(sent_delta) * 100:+.2f}%" if sent_delta is not None else "0.00%"

    status = (
        f"### <span style='color:{color}'>{html.escape(signal)}</span> "
        f"· {confidence:.2f}% ({html.escape(conf_status)}, {html.escape(tier)} conviction)\n\n"
        f"Latest price: **{payload.get('latest_price', '—')}** · "
        f"Technical P(UP): **{tech_str}** · "
        f"News Δ: **{delta_str}** · "
        f"FinBERT: **{payload.get('sentiment_score', '—')}**\n\n"
        f"Regime: VIX **{regime.get('vix_level', '—')}** · "
        f"20D Ann Vol **{regime.get('vol_20_ann_pct', '—')}%** · "
        f"Model: `{html.escape(str(diag.get('active_model_type', payload.get('model_used', '—'))))}`"
    )

    recent = pd.DataFrame(payload.get("recent_data", []))
    details_list = payload.get("headline_details") or []
    if details_list:
        headline_md = "\n".join(
            f"- **[{html.escape(str(d.get('label', 'neutral')).upper())} {float(d.get('score', 0.0)):+.2f}]** "
            f"{html.escape(str(d.get('title', '')))} "
            f"_({html.escape(str(d.get('source', 'News')))})_"
            for d in details_list
        )
    else:
        headlines = payload.get("headlines", [])
        headline_md = (
            "\n".join(f"- {html.escape(str(h))}" for h in headlines)
            or "_No relevant headlines were available._"
        )

    return payload, status, recent, headline_md


css = """
.gradio-container { max-width: 1100px !important; }
.title { text-align: center; margin-bottom: 1rem; }
"""


with gr.Blocks(title="Aurelius Stock Predictor") as demo:
    gr.Markdown(
        "# 📈 Aurelius Stock Predictor\n"
        "Calibrated 3-day stock movement forecast across 140+ global tickers "
        "(US, India NIFTY 50, Europe, UK, Japan, Canada, Australia, SG/HK & Crypto) "
        "using stationary regional-benchmark features and FinBERT sentiment.",
        elem_classes=["title"],
    )

    with gr.Row():
        symbol = gr.Textbox(
            label="Ticker symbol",
            value="AAPL",
            placeholder="AAPL, RELIANCE.NS, ASML.AS, AZN.L, 7203.T, RY.TO, CBA.AX, BTC-USD…",
            scale=3,
        )
        predict_button = gr.Button("Predict", variant="primary", scale=1)

    if hasattr(gr, "Examples"):
        gr.Examples(
            examples=[
                ["AAPL"],
                ["NVDA"],
                ["BRK-B"],
                ["RELIANCE.NS"],
                ["TCS.NS"],
                ["ASML.AS"],
                ["SAP.DE"],
                ["AZN.L"],
                ["7203.T"],
                ["RY.TO"],
                ["CBA.AX"],
                ["D05.SI"],
                ["1299.HK"],
                ["BTC-USD"],
            ],
            inputs=symbol,
            label="Quick global tickers",
        )

    status = gr.Markdown("Enter a ticker and click Predict.")

    with gr.Row():
        details = gr.JSON(label="Prediction details")
        headlines = gr.Markdown()

    recent_data = gr.Dataframe(
        label="Recent OHLCV data",
        headers=["Date", "Open", "High", "Low", "Close", "Volume"],
        datatype=["str", "number", "number", "number", "number", "number"],
        interactive=False,
    )

    predict_button.click(
        predict_ui,
        inputs=symbol,
        outputs=[details, status, recent_data, headlines],
    )
    symbol.submit(
        predict_ui,
        inputs=symbol,
        outputs=[details, status, recent_data, headlines],
    )

demo.queue()


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        ssr_mode=False,
        css=css,
        theme=gr.themes.Soft(),
    )
