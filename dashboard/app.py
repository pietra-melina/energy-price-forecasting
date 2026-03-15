"""
Dashboard Streamlit — Energy Price Forecasting (ENTSO-E)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

st.set_page_config(
    page_title="Energy Price Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stMetric { background: #1e1e2e; border-radius: 10px; padding: 0.5rem 1rem; }
    [data-testid="metric-container"] { border: 1px solid #333; border-radius: 10px; padding: 0.5rem 1rem; }
</style>
""", unsafe_allow_html=True)

MERGED_PATH = Path("data/processed/merged_dataset.parquet")
QUALITY_PATH = Path("data/processed/data_quality_report.json")
PYTHON = Path(sys.executable)


# ------------------------------------------------------------------
# Data loading (cached)
# ------------------------------------------------------------------

@st.cache_data(ttl=3600)
def load_data():
    if not MERGED_PATH.exists():
        return None
    df = pd.read_parquet(MERGED_PATH)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


@st.cache_data
def load_quality_report():
    if not QUALITY_PATH.exists():
        return None
    with open(QUALITY_PATH) as f:
        return json.load(f)


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------

with st.sidebar:
    st.title("⚡ Energy Forecast")
    st.caption("Dados reais · ENTSO-E Transparency Platform")
    st.divider()
    page = st.radio(
        "Navegação",
        ["🏠 Visão Geral", "📊 EDA & Análise", "🤖 Modelos", "🔮 Previsões", "🗄️ Dados & Qualidade"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("PT · 2021–2024 · Hourly")

df = load_data()
report = load_quality_report()

if df is None:
    st.error("Dados não encontrados. Execute: `make fetch-data`")
    if "Dados" not in page:
        st.stop()


# ------------------------------------------------------------------
# Página 1: Visão Geral
# ------------------------------------------------------------------

if "Visão" in page:
    st.title("⚡ Energy Price Forecasting")
    st.caption("Preços Day-Ahead · Portugal · ENTSO-E")

    if df is not None and "price_eur_mwh" in df.columns:
        prices = df["price_eur_mwh"]

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Preço Médio", f"{prices.mean():.1f} €/MWh")
        col2.metric("Máximo", f"{prices.max():.1f} €/MWh")
        col3.metric("Mínimo", f"{prices.min():.1f} €/MWh")
        col4.metric("Preços Negativos", f"{(prices < 0).sum():,}")
        col5.metric("Registos", f"{len(df):,}")

        st.divider()

        resample_opt = st.select_slider(
            "Resolução temporal",
            ["1h", "1D", "1W", "1ME"],
            value="1D",
            label_visibility="collapsed",
        )
        chart_data = prices.resample(resample_opt).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=chart_data.index,
            y=chart_data.values,
            mode="lines",
            name="EUR/MWh",
            line=dict(color="#7c6af7", width=1.5),
            fill="tozeroy",
            fillcolor="rgba(124,106,247,0.08)",
        ))
        fig.update_layout(
            title="Histórico de Preços Day-Ahead",
            xaxis_title=None,
            yaxis_title="EUR/MWh",
            hovermode="x unified",
            height=380,
            margin=dict(l=0, r=0, t=40, b=0),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

        if "renewable_share_pct" in df.columns:
            col_a, col_b = st.columns(2)
            with col_a:
                corr = df[["price_eur_mwh", "renewable_share_pct"]].dropna().corr().iloc[0, 1]
                st.metric("Correlação Preço × Renovável", f"{corr:.3f}", help="Esperado: negativo")
                sample = df[["price_eur_mwh", "renewable_share_pct"]].dropna().sample(
                    min(2000, len(df)), random_state=42
                )
                fig2 = px.scatter(
                    sample, x="renewable_share_pct", y="price_eur_mwh",
                    opacity=0.3, color_discrete_sequence=["#2ecc71"],
                    labels={"renewable_share_pct": "Quota Renovável (%)", "price_eur_mwh": "EUR/MWh"},
                    title="Preço vs Renovável",
                    trendline="ols",
                )
                fig2.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0),
                                   plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig2, use_container_width=True)

            with col_b:
                ren_monthly = df["renewable_share_pct"].resample("ME").mean()
                fig3 = px.area(
                    ren_monthly, color_discrete_sequence=["#2ecc71"],
                    labels={"value": "%", "index": ""},
                    title="Quota Renovável Mensal (%)",
                )
                fig3.update_layout(height=340, showlegend=False, margin=dict(l=0, r=0, t=40, b=0),
                                   plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig3, use_container_width=True)


# ------------------------------------------------------------------
# Página 2: EDA
# ------------------------------------------------------------------

elif "EDA" in page:
    st.title("📊 Análise Exploratória de Dados")

    if df is None:
        st.stop()

    if "price_eur_mwh" not in df.columns:
        st.warning("Coluna price_eur_mwh não encontrada.")
        st.stop()

    prices = df["price_eur_mwh"].dropna()

    st.subheader("Estatísticas Descritivas")
    stats = prices.describe().rename("EUR/MWh")
    st.dataframe(stats.to_frame().T.style.format("{:.2f}"), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            prices, nbins=120,
            title="Distribuição de Preços",
            labels={"value": "EUR/MWh", "count": "Frequência"},
            color_discrete_sequence=["#7c6af7"],
        )
        fig.update_layout(height=320, showlegend=False, margin=dict(l=0, r=0, t=40, b=0),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        hourly_avg = df.copy()
        hourly_avg["hour"] = hourly_avg.index.hour
        h_avg = hourly_avg.groupby("hour")["price_eur_mwh"].mean().reset_index()
        fig2 = px.bar(
            h_avg, x="hour", y="price_eur_mwh",
            title="Perfil Diário Médio",
            labels={"hour": "Hora", "price_eur_mwh": "EUR/MWh"},
            color_discrete_sequence=["#f39c12"],
        )
        fig2.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        monthly = df.copy()
        monthly["month"] = monthly.index.month
        month_names = {1:"Jan",2:"Fev",3:"Mar",4:"Abr",5:"Mai",6:"Jun",
                       7:"Jul",8:"Ago",9:"Set",10:"Out",11:"Nov",12:"Dez"}
        m_avg = monthly.groupby("month")["price_eur_mwh"].mean().reset_index()
        m_avg["month_name"] = m_avg["month"].map(month_names)
        fig3 = px.bar(
            m_avg, x="month_name", y="price_eur_mwh",
            title="Sazonalidade Mensal",
            labels={"month_name": "", "price_eur_mwh": "EUR/MWh"},
            color_discrete_sequence=["#2ecc71"],
        )
        fig3.update_layout(height=320, margin=dict(l=0, r=0, t=40, b=0),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        df_box = df.copy()
        df_box["year"] = df_box.index.year.astype(str)
        fig4 = px.box(
            df_box, x="year", y="price_eur_mwh",
            title="Distribuição por Ano",
            labels={"year": "Ano", "price_eur_mwh": "EUR/MWh"},
            color="year",
        )
        fig4.update_layout(height=320, showlegend=False, margin=dict(l=0, r=0, t=40, b=0),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig4, use_container_width=True)

    neg_prices = df[df["price_eur_mwh"] < 0]
    if not neg_prices.empty:
        st.subheader(f"Preços Negativos — {len(neg_prices)} eventos")
        st.info("Ocorrem quando sobre-geração renovável força os produtores a pagar para despachar energia.")
        neg_monthly = neg_prices["price_eur_mwh"].resample("ME").count().reset_index()
        neg_monthly.columns = ["data", "eventos"]
        fig5 = px.bar(neg_monthly, x="data", y="eventos",
                      color_discrete_sequence=["#e74c3c"],
                      labels={"data": "", "eventos": "Eventos/mês"})
        fig5.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig5, use_container_width=True)


# ------------------------------------------------------------------
# Página 3: Modelos
# ------------------------------------------------------------------

elif "Modelos" in page:
    st.title("🤖 Modelos de Previsão")

    if df is not None and "price_eur_mwh" in df.columns and len(df) >= 336:
        st.subheader("Baseline: Seasonal Naive (168h)")
        st.caption("Usa os preços da semana anterior como previsão.")

        n_eval = st.slider("Horas de avaliação", 24, 336, 168)
        actual = df["price_eur_mwh"].iloc[-n_eval:]
        naive = df["price_eur_mwh"].iloc[-n_eval - 168:-168]
        naive.index = actual.index

        mae = float((actual - naive).abs().mean())
        rmse = float(np.sqrt(((actual - naive) ** 2).mean()))

        c1, c2 = st.columns(2)
        c1.metric("MAE", f"{mae:.2f} €/MWh")
        c2.metric("RMSE", f"{rmse:.2f} €/MWh")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=actual.index, y=actual.values, name="Real",
                                 line=dict(color="#7c6af7", width=2)))
        fig.add_trace(go.Scatter(x=naive.index, y=naive.values, name="Seasonal Naive",
                                 line=dict(color="#f39c12", width=1.5, dash="dash")))
        fig.update_layout(title="Real vs Seasonal Naive", hovermode="x unified",
                          height=380, margin=dict(l=0, r=0, t=40, b=0),
                          plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Features ENTSO-E")
    st.markdown("""
    | Feature | Correlação esperada | Importância |
    |---------|---------------------|-------------|
    | `renewable_share_pct` | Negativa (↑ renovável → ↓ preço) | Alta |
    | `load_actual_mw` | Positiva (↑ consumo → ↑ preço) | Alta |
    | `gas_share_pct` | Positiva (proxy custo marginal) | Média |
    | `lag_24h` | — (padrão diário) | Alta |
    | `lag_168h` | — (padrão semanal) | Alta |
    """)

    st.info("Para treinar XGBoost / SARIMA / Prophet, abra o notebook `notebooks/02_modeling.ipynb`.")


# ------------------------------------------------------------------
# Página 4: Previsões
# ------------------------------------------------------------------

elif "Previsões" in page:
    st.title("🔮 Previsões de Preço")

    if df is None:
        st.stop()

    if "price_eur_mwh" not in df.columns or len(df) < 168:
        st.warning("Dados insuficientes para previsão.")
        st.stop()

    col_cfg, col_info = st.columns([1, 2])
    with col_cfg:
        horizon = st.slider("Horizonte (horas)", 1, 168, 24)
        context_hours = st.slider("Contexto histórico (horas)", 24, 336, 168)

    prices = df["price_eur_mwh"]
    last_ts = prices.index[-1]

    # Forecast: seasonal naive (semana anterior)
    forecast_values = prices.iloc[-168: -168 + horizon].values
    forecast_index = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=horizon,
        freq="1h",
    )

    # Banda de incerteza: ±1 std das últimas 4 semanas
    std = float(prices.iloc[-672:].std())
    upper = forecast_values + std
    lower = forecast_values - std

    with col_info:
        st.metric("Próxima hora (previsão)", f"{forecast_values[0]:.2f} €/MWh")
        st.metric("Média do horizonte", f"{forecast_values.mean():.2f} €/MWh")
        st.metric("Máx / Mín previstos",
                  f"{forecast_values.max():.1f} / {forecast_values.min():.1f} €/MWh")

    # Gráfico: histórico + previsão
    historical = prices.iloc[-context_hours:]

    fig = go.Figure()

    # Histórico
    fig.add_trace(go.Scatter(
        x=historical.index, y=historical.values,
        name="Histórico", mode="lines",
        line=dict(color="#7c6af7", width=1.5),
    ))

    # Banda de incerteza
    fig.add_trace(go.Scatter(
        x=list(forecast_index) + list(forecast_index[::-1]),
        y=list(upper) + list(lower[::-1]),
        fill="toself",
        fillcolor="rgba(243,156,18,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="±1σ",
        hoverinfo="skip",
    ))

    # Previsão
    fig.add_trace(go.Scatter(
        x=forecast_index, y=forecast_values,
        name="Previsão (Seasonal Naive)",
        mode="lines",
        line=dict(color="#f39c12", width=2, dash="dash"),
    ))

    # Linha vertical "agora"
    fig.add_shape(type="line", x0=last_ts.isoformat(), x1=last_ts.isoformat(),
                  y0=0, y1=1, xref="x", yref="paper",
                  line=dict(dash="dot", color="gray", width=1))
    fig.add_annotation(x=last_ts.isoformat(), y=1, xref="x", yref="paper",
                       text="agora", showarrow=False, yanchor="bottom",
                       font=dict(color="gray", size=11))

    fig.update_layout(
        title=f"Previsão para as próximas {horizon}h · Seasonal Naive",
        xaxis_title=None,
        yaxis_title="EUR/MWh",
        hovermode="x unified",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=60, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption("Modelo baseline: Seasonal Naive 168h. Banda ±1σ baseada nas últimas 4 semanas.")

    with st.expander("Ver valores da previsão"):
        forecast_df = pd.DataFrame({
            "Timestamp": forecast_index,
            "Previsão (€/MWh)": forecast_values.round(2),
            "Lower (€/MWh)": lower.round(2),
            "Upper (€/MWh)": upper.round(2),
        })
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------
# Página 5: Dados & Qualidade
# ------------------------------------------------------------------

elif "Dados" in page:
    st.title("🗄️ Dados & Qualidade · ENTSO-E")
    st.caption("Fonte: ENTSO-E Transparency Platform")

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        if st.button("🔄 Atualizar dados"):
            with st.spinner("A descarregar dados da ENTSO-E..."):
                import subprocess
                result = subprocess.run(
                    [str(PYTHON), "scripts/fetch_all_data.py", "--fast"],
                    capture_output=True, text=True,
                )
                if result.returncode == 0:
                    st.success("Dados atualizados!")
                    st.cache_data.clear()
                else:
                    st.error(f"Erro: {result.stderr[-500:]}")

    if report:
        st.subheader("Relatório de Qualidade")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Completude", f"{report.get('completeness', {}).get('overall_completeness_pct', 0):.1f}%")
        c2.metric("Registos", f"{report.get('total_records', 0):,}")
        c3.metric("Preços Negativos", report.get("outliers", {}).get("negative_price_events", 0))
        c4.metric("Spikes >500€", report.get("outliers", {}).get("spike_events", 0))

        if "price_stats" in report:
            st.subheader("Estatísticas de Preço")
            st.dataframe(pd.DataFrame([report["price_stats"]]).style.format("{:.2f}"),
                         use_container_width=True)

        monthly_comp = report.get("completeness", {}).get("monthly_completeness", {})
        if monthly_comp:
            st.subheader("Completude Mensal")
            comp_series = pd.Series(
                monthly_comp.values(),
                index=pd.to_datetime(list(monthly_comp.keys())),
            )
            fig = px.bar(comp_series.reset_index(), x="index", y=0,
                         labels={"index": "", 0: "Completude (%)"},
                         color_discrete_sequence=["#17becf"])
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0),
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

    if df is not None:
        st.subheader("Dataset")
        col_a, col_b, col_c = st.columns(3)
        col_a.write(f"**Início:** {df.index.min().date()}")
        col_b.write(f"**Fim:** {df.index.max().date()}")
        col_c.write(f"**Colunas:** {len(df.columns)}")
        st.dataframe(df.tail(48).style.format("{:.2f}", na_rep="—"), use_container_width=True)

    st.subheader("Países disponíveis")
    countries_df = pd.DataFrame({
        "Código": ["PT", "ES", "DE", "FR", "IT", "NL", "BE", "PL"],
        "País": ["Portugal", "Espanha", "Alemanha", "França", "Itália", "Holanda", "Bélgica", "Polónia"],
        "Dados desde": ["2015"] * 7 + ["2016"],
        "Preços negativos": ["Raros", "Raros", "Frequentes", "Ocasionais", "Raros", "Frequentes", "Frequentes", "Raros"],
    })
    st.dataframe(countries_df, use_container_width=True, hide_index=True)
