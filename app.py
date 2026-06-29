# =============================================================================
# PREVISOR DE DEMANDA SEMANAL
# Aplicação Streamlit para previsão de demanda com múltiplos métodos
# Bibliotecas: streamlit, pandas, numpy, plotly, scikit-learn
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# =============================================================================
# CONFIGURAÇÃO DA PÁGINA
# =============================================================================
st.set_page_config(
    page_title="Previsor de Demanda Semanal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS personalizado para uma aparência mais profissional
st.markdown("""
    <style>
        .titulo-app {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1a3a5c;
            margin-bottom: 0.2rem;
        }
        .subtitulo-app {
            font-size: 1rem;
            color: #5a7a9a;
            margin-bottom: 1.5rem;
        }
        .card-metrica {
            background: #f0f6ff;
            border-left: 4px solid #2563eb;
            border-radius: 6px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.5rem;
        }
        .card-interpretacao {
            background: #f0fdf4;
            border-left: 4px solid #16a34a;
            border-radius: 6px;
            padding: 1rem 1.4rem;
            font-size: 0.97rem;
            line-height: 1.7;
        }
        .secao-titulo {
            font-size: 1.1rem;
            font-weight: 600;
            color: #1a3a5c;
            margin-top: 1.5rem;
            margin-bottom: 0.5rem;
            border-bottom: 2px solid #e2eaf4;
            padding-bottom: 0.3rem;
        }
    </style>
""", unsafe_allow_html=True)


# =============================================================================
# FUNÇÕES DE PREVISÃO
# =============================================================================

def media_movel_simples(historico: list, janela: int, n_semanas: int) -> list:
    """
    Média Móvel Simples: calcula a média das últimas 'janela' observações
    e repete esse valor para todas as semanas futuras.
    """
    if len(historico) < janela:
        janela = len(historico)  # ajusta janela se histórico for curto
    ultima_media = np.mean(historico[-janela:])
    return [round(ultima_media, 2)] * n_semanas


def suavizacao_exponencial(historico: list, alpha: float, n_semanas: int) -> list:
    """
    Suavização Exponencial Simples (SES): pondera observações recentes
    mais fortemente usando o parâmetro alpha (0 < alpha < 1).
    Maior alpha = mais peso nas observações recentes.
    """
    nivel = historico[0]
    for valor in historico[1:]:
        nivel = alpha * valor + (1 - alpha) * nivel

    previsoes = []
    for _ in range(n_semanas):
        previsoes.append(round(nivel, 2))
        # Na SES clássica, a previsão futura é constante (o nível atual)
        # porque não há tendência capturada
    return previsoes


def regressao_linear(historico: list, n_semanas: int) -> list:
    """
    Regressão Linear Simples: ajusta uma reta ao histórico (semana vs demanda)
    e extrapola para as semanas futuras. Captura tendências de crescimento
    ou queda ao longo do tempo.
    """
    n = len(historico)
    X = np.arange(1, n + 1).reshape(-1, 1)
    y = np.array(historico)

    modelo = LinearRegression()
    modelo.fit(X, y)

    X_futuro = np.arange(n + 1, n + n_semanas + 1).reshape(-1, 1)
    previsoes = modelo.predict(X_futuro)
    return [round(max(0, p), 2) for p in previsoes]  # sem valores negativos


def calcular_mae(historico: list, metodo: str, janela: int, alpha: float) -> float:
    """
    Calcula o Erro Médio Absoluto (MAE) usando validação retrospectiva simples:
    divide o histórico em treino (80%) e validação (20%) e mede o erro médio.
    Retorna None se não houver dados suficientes para a divisão.
    """
    n = len(historico)
    n_treino = int(n * 0.8)
    n_val = n - n_treino

    if n_treino < 2 or n_val < 1:
        return None

    treino = historico[:n_treino]
    real = historico[n_treino:]

    if metodo == "Média Móvel Simples":
        prev = media_movel_simples(treino, janela, n_val)
    elif metodo == "Suavização Exponencial Simples":
        prev = suavizacao_exponencial(treino, alpha, n_val)
    else:  # Regressão Linear
        prev = regressao_linear(treino, n_val)

    erros = [abs(r - p) for r, p in zip(real, prev)]
    return round(np.mean(erros), 2)


def gerar_interpretacao(metodo: str, previsoes: list, historico: list,
                        produto: str, mae: float) -> str:
    """
    Gera um texto de interpretação gerencial baseado nos resultados.
    Analisa tendência, variação e sugere ações.
    """
    media_hist = np.mean(historico)
    media_prev = np.mean(previsoes)
    variacao_pct = ((media_prev - media_hist) / media_hist) * 100 if media_hist != 0 else 0

    if variacao_pct > 5:
        tendencia = f"📈 **Alta esperada de {variacao_pct:.1f}%** em relação ao histórico."
        acao = "Recomenda-se aumentar os pedidos de reposição e garantir estoque adequado."
    elif variacao_pct < -5:
        tendencia = f"📉 **Queda esperada de {abs(variacao_pct):.1f}%** em relação ao histórico."
        acao = "Considere revisar pedidos para evitar excesso de estoque e obsolescência."
    else:
        tendencia = "➡️ **Demanda estável**, sem variação significativa esperada."
        acao = "Mantenha o padrão atual de reposição com pequenas margens de segurança."

    mae_txt = (
        f"O erro médio absoluto (MAE) estimado é de **{mae:.1f} unidades**."
        if mae is not None
        else "Dados insuficientes para calcular o erro do modelo."
    )

    return f"""
**Produto:** {produto}
**Método utilizado:** {metodo}

{tendencia}

**Média histórica:** {media_hist:.1f} unid./semana → **Média prevista:** {media_prev:.1f} unid./semana

{mae_txt}

**Recomendação:** {acao}

> *Esta previsão é uma estimativa estatística. Considere fatores externos (sazonalidade, promoções, eventos) ao tomar decisões.*
"""


# =============================================================================
# INTERFACE PRINCIPAL — BARRA LATERAL (sidebar)
# =============================================================================

with st.sidebar:
    st.markdown("### ⚙️ Configurações")
    st.markdown("---")

    # Campo para nome do produto
    nome_produto = st.text_input(
        "🏷️ Nome do Produto",
        value="Produto A",
        help="Informe o nome do produto para identificação no relatório."
    )

    st.markdown("---")
    st.markdown("**📥 Demanda Histórica Semanal**")
    st.caption("Informe os valores separados por vírgula ou enter (ex: 120, 135, 128)")

    # Campo de texto para inserção do histórico
    historico_raw = st.text_area(
        "Demandas semanais",
        value="110, 120, 115, 130, 125, 140, 135, 150, 145, 160",
        height=100,
        label_visibility="collapsed",
        help="Separe os valores por vírgula. Mínimo de 3 semanas recomendado."
    )

    st.markdown("---")

    # Número de semanas futuras para previsão
    n_semanas_futuras = st.slider(
        "📅 Semanas a Prever",
        min_value=1,
        max_value=12,
        value=4,
        help="Quantas semanas futuras deseja prever."
    )

    # Escolha do método de previsão
    metodo = st.selectbox(
        "🔮 Método de Previsão",
        options=[
            "Média Móvel Simples",
            "Suavização Exponencial Simples",
            "Regressão Linear Simples"
        ],
        help="Selecione o algoritmo para gerar as previsões."
    )

    # Parâmetros específicos de cada método
    if metodo == "Média Móvel Simples":
        janela = st.slider(
            "Janela da Média (semanas)",
            min_value=2, max_value=8, value=3,
            help="Quantas semanas anteriores usar no cálculo da média."
        )
        alpha = 0.3  # valor padrão não usado neste método
    elif metodo == "Suavização Exponencial Simples":
        alpha = st.slider(
            "Alpha (peso das recentes)",
            min_value=0.05, max_value=0.95, value=0.3, step=0.05,
            help="Valores altos dão mais peso às semanas recentes."
        )
        janela = 3  # valor padrão não usado neste método
    else:
        janela = 3
        alpha = 0.3

    st.markdown("---")
    gerar = st.button("🚀 Gerar Previsão", use_container_width=True, type="primary")


# =============================================================================
# ÁREA PRINCIPAL
# =============================================================================

st.markdown('<div class="titulo-app">📈 Previsor de Demanda Semanal</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitulo-app">Analise o histórico e projete demandas futuras com métodos estatísticos.</div>', unsafe_allow_html=True)

# Processamento do histórico inserido pelo usuário
historico_valido = []
erro_entrada = False

if historico_raw.strip():
    try:
        # Aceita vírgula ou newline como separador
        valores_str = historico_raw.replace("\n", ",").split(",")
        historico_valido = [float(v.strip()) for v in valores_str if v.strip() != ""]
        if len(historico_valido) < 3:
            st.warning("⚠️ Informe pelo menos 3 semanas de histórico para resultados confiáveis.")
            erro_entrada = True
    except ValueError:
        st.error("❌ Formato inválido. Use apenas números separados por vírgula (ex: 100, 120, 115).")
        erro_entrada = True

# Executa a previsão quando o botão é clicado e os dados são válidos
if gerar and not erro_entrada and len(historico_valido) >= 2:

    n_hist = len(historico_valido)

    # --- Geração das previsões conforme método escolhido ---
    if metodo == "Média Móvel Simples":
        previsoes = media_movel_simples(historico_valido, janela, n_semanas_futuras)
    elif metodo == "Suavização Exponencial Simples":
        previsoes = suavizacao_exponencial(historico_valido, alpha, n_semanas_futuras)
    else:
        previsoes = regressao_linear(historico_valido, n_semanas_futuras)

    # --- Cálculo do MAE (erro médio) ---
    mae = calcular_mae(historico_valido, metodo, janela, alpha)

    # ==========================================================================
    # SEÇÃO 1 — MÉTRICAS RESUMO
    # ==========================================================================
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📦 Semanas Históricas", n_hist)
    col2.metric("🔮 Semanas Previstas", n_semanas_futuras)
    col3.metric("📊 Média Histórica", f"{np.mean(historico_valido):.1f}")
    col4.metric(
        "🎯 Erro Médio (MAE)",
        f"{mae:.1f}" if mae is not None else "N/D",
        help="Erro Médio Absoluto estimado por validação retrospectiva."
    )

    st.markdown("---")

    # ==========================================================================
    # SEÇÃO 2 — GRÁFICO HISTÓRICO + PREVISÃO
    # ==========================================================================
    st.markdown('<div class="secao-titulo">📊 Histórico e Previsão</div>', unsafe_allow_html=True)

    semanas_hist = [f"S{i+1}" for i in range(n_hist)]
    semanas_prev = [f"S{n_hist + i + 1}" for i in range(n_semanas_futuras)]

    # Eixo X numérico para o gráfico — evita problemas com add_vline em eixos categóricos.
    # Os rótulos de semana são exibidos via ticktext/tickvals.
    x_hist_num = list(range(1, n_hist + 1))
    x_prev_num = list(range(n_hist + 1, n_hist + n_semanas_futuras + 1))
    todos_x_num  = x_hist_num + x_prev_num
    todos_x_labels = semanas_hist + semanas_prev

    fig = go.Figure()

    # Linha do histórico
    fig.add_trace(go.Scatter(
        x=x_hist_num,
        y=historico_valido,
        mode="lines+markers",
        name="Demanda Real",
        line=dict(color="#2563eb", width=2.5),
        marker=dict(size=8, color="#2563eb"),
        hovertemplate="Semana: %{text}<br>Demanda: %{y:.1f}<extra></extra>",
        text=semanas_hist
    ))

    # Ponto de conexão entre a última observação e a primeira previsão
    fig.add_trace(go.Scatter(
        x=[x_hist_num[-1], x_prev_num[0]],
        y=[historico_valido[-1], previsoes[0]],
        mode="lines",
        name="_conector",
        line=dict(color="#f97316", width=2, dash="dot"),
        showlegend=False,
        hoverinfo="skip"
    ))

    # Linha de previsão
    fig.add_trace(go.Scatter(
        x=x_prev_num,
        y=previsoes,
        mode="lines+markers",
        name="Previsão",
        line=dict(color="#f97316", width=2.5, dash="dash"),
        marker=dict(size=9, color="#f97316", symbol="diamond"),
        hovertemplate="Semana: %{text}<br>Previsão: %{y:.1f}<extra></extra>",
        text=semanas_prev
    ))

    # Área sombreada da previsão (±10% como zona de incerteza)
    margem = [p * 0.1 for p in previsoes]
    fig.add_trace(go.Scatter(
        x=x_prev_num + x_prev_num[::-1],
        y=[p + m for p, m in zip(previsoes, margem)] + [p - m for p, m in zip(previsoes, margem)][::-1],
        fill="toself",
        fillcolor="rgba(249,115,22,0.12)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Intervalo ±10%",
        hoverinfo="skip"
    ))

    # Linha vertical separando histórico de previsão.
    # Usamos o índice numérico do último ponto histórico + 0.5 para ficar entre as séries.
    fig.add_vline(
        x=n_hist + 0.5,
        line_dash="longdash",
        line_color="#94a3b8",
        annotation_text="Início da Previsão",
        annotation_position="top right",
        annotation_font_color="#64748b"
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{nome_produto}</b> — {metodo}",
            font=dict(size=16, color="#1a3a5c")
        ),
        xaxis=dict(
            title="Semana",
            tickvals=todos_x_num,
            ticktext=todos_x_labels,
            tickangle=-45 if len(todos_x_num) > 10 else 0,
        ),
        yaxis=dict(title="Demanda (unidades)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        plot_bgcolor="#f8fafc",
        paper_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", size=13),
        margin=dict(l=40, r=20, t=60, b=40),
        height=420
    )

    st.plotly_chart(fig, use_container_width=True)

    # ==========================================================================
    # SEÇÃO 3 — TABELAS DE DADOS
    # ==========================================================================
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="secao-titulo">📋 Dados Históricos</div>', unsafe_allow_html=True)
        df_hist = pd.DataFrame({
            "Semana": semanas_hist,
            "Demanda Real (un.)": historico_valido
        })
        # Adiciona estatísticas ao final da tabela
        df_hist_display = df_hist.copy()
        df_hist_display.loc[""] = ["**Média**", round(np.mean(historico_valido), 2)]
        df_hist_display.loc[" "] = ["**Máximo**", max(historico_valido)]
        df_hist_display.loc["  "] = ["**Mínimo**", min(historico_valido)]
        st.dataframe(
            df_hist,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Semana": st.column_config.TextColumn("Semana"),
                "Demanda Real (un.)": st.column_config.NumberColumn(
                    "Demanda Real (un.)", format="%.1f"
                )
            }
        )
        st.caption(
            f"Média: **{np.mean(historico_valido):.1f}** | "
            f"Máx: **{max(historico_valido):.1f}** | "
            f"Mín: **{min(historico_valido):.1f}**"
        )

    with col_b:
        st.markdown('<div class="secao-titulo">🔮 Previsões Futuras</div>', unsafe_allow_html=True)
        df_prev = pd.DataFrame({
            "Semana": semanas_prev,
            "Previsão (un.)": previsoes,
            "Mínimo Estimado": [round(p * 0.9, 1) for p in previsoes],
            "Máximo Estimado": [round(p * 1.1, 1) for p in previsoes],
        })
        st.dataframe(
            df_prev,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Semana": st.column_config.TextColumn("Semana"),
                "Previsão (un.)": st.column_config.NumberColumn("Previsão (un.)", format="%.1f"),
                "Mínimo Estimado": st.column_config.NumberColumn("Mín. (-10%)", format="%.1f"),
                "Máximo Estimado": st.column_config.NumberColumn("Máx. (+10%)", format="%.1f"),
            }
        )
        st.caption(f"Média das previsões: **{np.mean(previsoes):.1f}** un./semana")

    # ==========================================================================
    # SEÇÃO 4 — INTERPRETAÇÃO GERENCIAL
    # ==========================================================================
    st.markdown('<div class="secao-titulo">🗂️ Interpretação Gerencial</div>', unsafe_allow_html=True)

    interpretacao = gerar_interpretacao(metodo, previsoes, historico_valido, nome_produto, mae)

    with st.container(border=True):
        st.markdown(interpretacao)

    # ==========================================================================
    # SEÇÃO 5 — DOWNLOAD DOS DADOS
    # ==========================================================================
    st.markdown("---")
    st.markdown('<div class="secao-titulo">💾 Exportar Resultados</div>', unsafe_allow_html=True)

    # Prepara o CSV combinando histórico e previsão para download
    df_export = pd.DataFrame({
        "Semana": semanas_hist + semanas_prev,
        "Tipo": ["Histórico"] * n_hist + ["Previsão"] * n_semanas_futuras,
        "Valor (un.)": historico_valido + previsoes
    })

    csv_bytes = df_export.to_csv(index=False, sep=";", decimal=",").encode("utf-8")

    st.download_button(
        label="⬇️ Baixar CSV com Histórico + Previsão",
        data=csv_bytes,
        file_name=f"previsao_{nome_produto.replace(' ', '_').lower()}.csv",
        mime="text/csv",
        use_container_width=True
    )

elif not gerar:
    # Estado inicial — antes de clicar em Gerar
    st.info(
        "👈 **Configure os parâmetros na barra lateral e clique em 'Gerar Previsão'** "
        "para visualizar as projeções de demanda.",
        icon="ℹ️"
    )
    st.markdown("#### 💡 Guia Rápido dos Métodos")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **📐 Média Móvel Simples**
        Ideal para demandas estáveis.
        Calcula a média das últimas *N* semanas.
        Simples e fácil de interpretar.
        """)
    with col2:
        st.markdown("""
        **📉 Suavização Exponencial**
        Reage mais rápido a mudanças recentes.
        O parâmetro *alpha* controla a memória.
        Bom para demandas com leve variação.
        """)
    with col3:
        st.markdown("""
        **📈 Regressão Linear**
        Captura tendências de alta ou queda.
        Melhor quando a demanda cresce/cai ao longo do tempo.
        Extrapola a tendência histórica.
        """)
