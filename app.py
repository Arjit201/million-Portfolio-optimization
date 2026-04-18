"""
Streamlit frontend for MILLION Portfolio Optimizer.

Run with:  streamlit run app.py
Requires FastAPI backend on port 8000: uvicorn api.server:app --port 8000
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import requests
from datetime import date

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="MILLION Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.mc{background:#f8f9fa;border-radius:8px;padding:.85rem 1rem;text-align:center}
.mc-val{font-size:1.5rem;font-weight:600}
.mc-lab{font-size:.75rem;color:#666;margin-top:3px}
.mc-sub{font-size:.72rem;color:#999;margin-top:2px}
.pos{color:#1a7a4a}.neg{color:#c0392b}.neu{color:#1a56a4}
.obj-badge{display:inline-block;padding:3px 10px;border-radius:12px;
           font-size:.75rem;font-weight:600;margin:2px}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")

    # ── Market ────────────────────────────────────────────────────────────────
    st.subheader("Market & Period")
    market = st.selectbox("Market", ["dow30", "nas100", "crypto10", "custom"])
    if market == "custom":
        raw = st.text_input("Tickers (comma-separated)", "AAPL,MSFT,GOOGL,AMZN,META,NVDA,TSLA,JPM")
        tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
    else:
        tickers = None

    c1, c2 = st.columns(2)
    train_start = c1.date_input("Train start", date(2015, 1, 1))
    train_end   = c2.date_input("Train end",   date(2022, 1, 1))
    c3, c4 = st.columns(2)
    test_start  = c3.date_input("Test start",  date(2022, 1, 1))
    test_end    = c4.date_input("Test end",    date(2023, 6, 1))

    st.divider()

    # ── Model ─────────────────────────────────────────────────────────────────
    st.subheader("Budget & Model")
    budget     = st.number_input("Total budget (USD)", min_value=1000, value=100_000, step=1000)
    tc         = st.slider("Transaction cost (%)", 0.0, 1.0, 0.1, 0.05) / 100
    epochs     = st.slider("Training epochs", 10, 150, 60)
    hidden_dim = st.selectbox("Hidden dim", [32, 64, 128], index=1)

    st.divider()

    # ── Multi-objective config ─────────────────────────────────────────────────
    st.subheader("Multi-Objective Weights")
    st.caption(
        "MILLION always trains with **all three objectives simultaneously**. "
        "These sliders set how much each contributes to the combined loss."
    )

    primary_obj = st.selectbox(
        "Primary objective (dominant signal)",
        ["sharpe", "cum", "mindown"],
        format_func=lambda x: {
            "sharpe": "MaxSharpe — risk-adjusted return",
            "cum":    "MaxCum — maximise total return",
            "mindown":"MinDown — minimise drawdown",
        }[x],
        help=(
            "This sets which portfolio loss is the main training signal. "
            "Prediction + ranking losses are always active alongside it."
        )
    )

    st.markdown("**Auxiliary loss weights** (always active)")
    w_pred = st.slider("Return prediction weight",  0.0, 1.0, 0.3, 0.05,
                       help="L2 loss on predicted vs actual per-asset returns")
    w_rank = st.slider("Return ranking weight",     0.0, 0.5, 0.1, 0.05,
                       help="Pairwise ranking loss — correct asset ordering")

    st.markdown("**Regularisation**")
    w_entropy  = st.slider("Entropy (diversification)", 0.0, 0.5, 0.1, 0.01,
                            help="Higher = more diversified portfolio forced")
    w_conc     = st.slider("Concentration penalty",     0.0, 2.0, 0.5, 0.05,
                            help="Quadratic penalty above max weight per asset")
    max_weight = st.slider("Max weight per asset (%)",  10,  50,  30) / 100

    st.divider()

    # ── Risk control ──────────────────────────────────────────────────────────
    st.subheader("Risk Control")
    risk_method = st.selectbox(
        "Method",
        ["none", "interp", "improve"],
        index=1,
        format_func=lambda x: {
            "none":    "None — direct model output",
            "interp":  "Interpolation — guaranteed σ control",
            "improve": "Improvement — higher return, same σ",
        }[x]
    )
    sigma_g    = st.slider("Target annualised volatility σ", 0.05, 0.50, 0.15, 0.01)
    min_weight = st.slider("Min weight per asset (%)", 0, 10, 0) / 100
    epochs_improve = st.slider("Improvement epochs", 5, 50, 30) if risk_method == "improve" else 30

    run = st.button("🚀 Run MILLION Optimizer", type="primary", use_container_width=True)


# ── Main ──────────────────────────────────────────────────────────────────────
st.title("MILLION Portfolio Optimizer")
st.caption("Multi-Objective Framework with Controllable Risk — Deng et al. PVLDB 2024")

if not run:
    st.info("Configure parameters in the sidebar and click **Run MILLION Optimizer**.")

    with st.expander("About MILLION — how the multi-objective system works"):
        st.markdown("""
MILLION trains **all objectives simultaneously** in every forward pass:

| Loss | Role | Controlled by |
|------|------|---------------|
| **Portfolio loss** (Sharpe/Cum/MinDown) | Primary signal — shapes allocation strategy | Primary objective selector |
| **Prediction loss** | Forces LSTM to learn asset return forecasts | Prediction weight slider |
| **Ranking loss** | Ensures correct rank ordering of assets | Ranking weight slider |
| **Entropy regularisation** | Prevents concentration in single assets | Entropy slider |
| **Concentration penalty** | Hard-caps any single asset weight | Max weight slider |

The combined loss at each step is:
```
L = L_portfolio + w_pred·L_pred + w_rank·L_rank + w_entropy·L_ent + w_conc·L_conc
```

**Risk control** happens *after* training — the trained portfolio is adjusted to
hit your exact target volatility σ via interpolation with the min-variance portfolio.
        """)
    st.stop()


# ── API call ──────────────────────────────────────────────────────────────────
payload = {
    "market":          market,
    "tickers":         tickers,
    "train_start":     str(train_start),
    "train_end":       str(train_end),
    "test_start":      str(test_start),
    "test_end":        str(test_end),
    "budget":          budget,
    "objective":       primary_obj,
    "risk_method":     risk_method,
    "sigma_g":         sigma_g,
    "tc":              tc,
    "min_weight":      min_weight,
    "epochs":          epochs,
    "hidden_dim":      hidden_dim,
    "epochs_improve":  epochs_improve,
    "w_pred":          w_pred,
    "w_rank":          w_rank,
    "w_entropy":       w_entropy,
    "w_conc":          w_conc,
    "max_weight":      max_weight,
}

with st.spinner("Training model and running backtest..."):
    try:
        resp = requests.post(f"{BACKEND_URL}/api/optimize", json=payload, timeout=900)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach backend. Run: `uvicorn api.server:app --port 8000`")
        st.stop()
    except Exception as e:
        st.error(f"Backend error: {e}")
        st.stop()

metrics = data["metrics"]
mkt_m   = data["mkt_metrics"]
mv_m    = data["mv_metrics"]
alloc   = data["allocation"]
N_assets = len(data["tickers"])

st.success(f"Done in {data['elapsed_sec']:.1f}s  |  {N_assets} assets  |  "
           f"Primary: {primary_obj.upper()}  |  Risk method: {risk_method}")

# Show active objectives as badges
st.markdown(
    '<span class="obj-badge" style="background:#dbeafe;color:#1e40af">MaxSharpe</span>'
    '<span class="obj-badge" style="background:#dcfce7;color:#166534">Prediction</span>'
    '<span class="obj-badge" style="background:#fef9c3;color:#854d0e">Ranking</span>'
    '<span class="obj-badge" style="background:#fce7f3;color:#9d174d">Entropy reg</span>'
    '&nbsp;<small style="color:#999">all active during training</small>',
    unsafe_allow_html=True
)

st.divider()

# ── Metric cards ──────────────────────────────────────────────────────────────
st.subheader("Performance Metrics")
cols = st.columns(5)
defs = [
    ("APR",  "Ann. Return",    lambda v: f"{v:.2f}%",  lambda v: "pos" if v > 0 else "neg"),
    ("ASR",  "Sharpe Ratio",   lambda v: f"{v:.3f}",   lambda v: "pos" if v > 0 else "neg"),
    ("AVOL", "Ann. Volatility",lambda v: f"{v:.2f}%",  lambda v: "neu"),
    ("MDD",  "Max Drawdown",   lambda v: f"{v:.2f}%",  lambda v: "neg"),
    ("ACR",  "Calmar Ratio",   lambda v: f"{v:.3f}",   lambda v: "pos" if v > 0 else "neg"),
]
for col, (key, label, fmt, cls) in zip(cols, defs):
    v  = metrics[key]
    vm = mkt_m[key]
    delta = v - vm
    arrow = "▲" if delta > 0 else "▼"
    col.markdown(f"""
    <div class="mc">
      <div class="mc-val {cls(v)}">{fmt(v)}</div>
      <div class="mc-lab">{label}</div>
      <div class="mc-sub">vs Market {arrow} {fmt(abs(delta))}</div>
    </div>""", unsafe_allow_html=True)

st.divider()

# ── Charts row 1 ──────────────────────────────────────────────────────────────
col_cw, col_pie = st.columns([3, 2])

with col_cw:
    st.subheader("Cumulative wealth")
    T    = len(data["cum_model"])
    days = list(range(T))
    fig  = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=data["cum_model"], name="MILLION",
                             line=dict(color="#2563eb", width=2.5)))
    fig.add_trace(go.Scatter(x=days, y=data["cum_mkt"], name="Market (equal weight)",
                             line=dict(color="#9ca3af", dash="dash", width=1.5)))
    fig.add_trace(go.Scatter(x=days, y=data["cum_mv"], name="Min-variance",
                             line=dict(color="#059669", dash="dot", width=1.5)))
    fig.update_layout(
        height=300, margin=dict(l=0,r=0,t=10,b=0),
        yaxis_title="Cumulative wealth",
        xaxis_title="Trading days",
        legend=dict(orientation="h", y=-0.25),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

with col_pie:
    st.subheader("Final allocation")
    adf  = pd.DataFrame(alloc)
    fig2 = px.pie(adf, values="weight", names="ticker", hole=0.4,
                  color_discrete_sequence=px.colors.qualitative.Pastel)
    fig2.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0), showlegend=False)
    fig2.update_traces(textposition="inside", textinfo="label+percent",
                       textfont_size=11)
    st.plotly_chart(fig2, use_container_width=True)

# ── Charts row 2 ──────────────────────────────────────────────────────────────
col_fr, col_gam = st.columns(2)

with col_fr:
    st.subheader("Risk–return frontier")

    # Annualise the frontier returns (they come back as daily mean returns)
    # multiply by 252 to get annual and convert to %
    f_risks = [r * 100 for r in data["frontier_risk"]]          # already as fraction, *100 for %
    f_rets  = [r * 252 * 100 for r in data["frontier_ret"]]     # daily → annual %

    # The selected point: realised annualised risk & return from backtest
    sel_risk   = metrics["AVOL"]            # already annualised %
    sel_return = metrics["APR"]             # already annualised %

    # Axis bounds — include both frontier and selected point
    all_risks = f_risks + [sel_risk]
    all_rets  = f_rets  + [sel_return]
    x_pad = max(1.0, (max(all_risks) - min(all_risks)) * 0.15)
    y_pad = max(1.0, (max(all_rets)  - min(all_rets))  * 0.15)

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=f_risks, y=f_rets,
        mode="lines+markers", name="Interpolated frontier",
        line=dict(color="#93c5fd", width=2),
        marker=dict(color="#3b82f6", size=5),
    ))
    fig3.add_trace(go.Scatter(
        x=[sel_risk], y=[sel_return],
        mode="markers", name=f"Selected (σ={sigma_g*100:.0f}%)",
        marker=dict(color="#f97316", size=14, symbol="star"),
    ))
    # Target σ vertical line
    fig3.add_vline(
        x=sigma_g * 100, line_dash="dot", line_color="#f97316",
        annotation_text=f"target σ={sigma_g*100:.0f}%",
        annotation_position="top right",
    )
    fig3.update_layout(
        height=300, margin=dict(l=0,r=0,t=10,b=0),
        xaxis=dict(title="Annualised risk σ (%)",
                   range=[max(0, min(all_risks)-x_pad), max(all_risks)+x_pad]),
        yaxis=dict(title="Annualised return (%)",
                   range=[min(all_rets)-y_pad, max(all_rets)+y_pad]),
        legend=dict(orientation="h", y=-0.25),
        hovermode="closest",
    )
    st.plotly_chart(fig3, use_container_width=True)

    mean_g = float(np.mean(data["gamma_series"]))
    st.caption(
        f"Mean γ = {mean_g:.3f} — "
        + ("model portfolio already below target σ, minimal interpolation needed."
           if mean_g < 0.05 else
           f"{mean_g*100:.0f}% blended toward min-variance to hit target σ.")
    )

with col_gam:
    st.subheader("γ interpolation weight over time")
    gammas = data["gamma_series"]
    mean_g = float(np.mean(gammas))
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        y=gammas, mode="lines", fill="tozeroy",
        line=dict(color="#8b5cf6", width=1.5),
        fillcolor="rgba(139,92,246,0.08)",
        name="γ",
    ))
    fig4.add_hline(
        y=mean_g, line_dash="dash", line_color="#8b5cf6",
        annotation_text=f"mean = {mean_g:.3f}",
        annotation_position="bottom right",
    )
    fig4.update_layout(
        height=300, margin=dict(l=0,r=0,t=10,b=0),
        yaxis=dict(range=[0, 1], title="γ  (0=model, 1=min-var)"),
        xaxis_title="Trading days",
        hovermode="x unified",
    )
    st.plotly_chart(fig4, use_container_width=True)
    st.caption("γ = 0: full model portfolio.  γ = 1: full min-variance.  "
               "Values near 0 mean the model's own risk is already below target.")

# ── Active objectives breakdown ───────────────────────────────────────────────
with st.expander("Multi-objective loss breakdown"):
    st.markdown(f"""
All five losses were **active simultaneously** during training:

| Loss term | Weight | Role |
|-----------|--------|------|
| **{primary_obj.upper()} (primary)** | 1.0 (fixed) | Main portfolio signal |
| Prediction | {w_pred} | LSTM learns to forecast per-asset returns |
| Ranking | {w_rank} | Correct asset return ordering |
| Entropy regularisation | {w_entropy} | Diversification enforcement |
| Concentration penalty | {w_conc} | Max {max_weight*100:.0f}% per asset cap |

Combined loss: `L = L_{primary_obj} + {w_pred}·L_pred + {w_rank}·L_rank + {w_entropy}·L_ent + {w_conc}·L_conc`
    """)

# ── Tables ────────────────────────────────────────────────────────────────────
st.subheader("Full allocation table")
alloc_df_full = pd.DataFrame([{
    "Rank":         a["rank"],
    "Ticker":       a["ticker"],
    "Weight (%)":   round(a["weight"] * 100, 2),
    "Amount (USD)": f"${a['amount_usd']:,.2f}",
} for a in alloc])
st.dataframe(alloc_df_full, use_container_width=True, hide_index=True)

st.subheader("Benchmark comparison")
bench_df = pd.DataFrame([
    {"Strategy": "MILLION",   **{k: round(v, 3) for k, v in metrics.items()}},
    {"Strategy": "Market",    **{k: round(v, 3) for k, v in mkt_m.items()}},
    {"Strategy": "Min-Var",   **{k: round(v, 3) for k, v in mv_m.items()}},
])
st.dataframe(bench_df, use_container_width=True, hide_index=True)

st.download_button(
    "⬇️ Download allocation CSV",
    data=alloc_df_full.to_csv(index=False),
    file_name="million_allocation.csv",
    mime="text/csv",
)
