import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Aplicação Streamlit: Previsor de Demanda Semanal
# Interface em português e comentários explicativos em todo o código.


def sma_forecast(history, n_forecast, window=3):
	"""Previsão por Média Móvel Simples (SMA).

	Aqui usamos a média móvel dos últimos `window` períodos e repetimos
	esse valor para todos os períodos futuros.
	"""
	if len(history) == 0:
		return [0] * n_forecast
	window = max(1, min(window, len(history)))
	last_ma = np.mean(history[-window:])
	return [last_ma] * n_forecast


def ses_forecast(history, n_forecast, alpha=0.3):
	"""Previsão por Suavização Exponencial Simples (SES).

	Calcula o nível de série pelo método de suavização exponencial e
	projeta esse nível para frente (previsão inercial).
	"""
	if len(history) == 0:
		return [0] * n_forecast
	level = history[0]
	for y in history[1:]:
		level = alpha * y + (1 - alpha) * level
	return [level] * n_forecast


def lr_forecast(history, n_forecast):
	"""Previsão por Regressão Linear Simples usando índice semanal como X.

	Ajusta `y ~ week_index` e estima os próximos `n_forecast` pontos.
	"""
	if len(history) == 0:
		return [0] * n_forecast
	X = np.arange(len(history)).reshape(-1, 1)
	y = np.array(history)
	model = LinearRegression()
	model.fit(X, y)
	future_idx = np.arange(len(history), len(history) + n_forecast).reshape(-1, 1)
	preds = model.predict(future_idx)
	return preds.tolist()


def compute_backtest_mae(history, n_forecast, method, **kwargs):
	"""Calcula MAE usando separação simples treino/teste quando possível.

	- Se houver dados suficientes (len(history) > n_forecast), usa os
	  últimos `n_forecast` pontos como teste e o restante como treino.
	- Gera previsões a partir do treino e calcula MAE contra o teste.
	Retorna None se não houver dados suficientes para backtest.
	"""
	if len(history) <= n_forecast:
		return None
	train = history[:-n_forecast]
	test = history[-n_forecast:]
	if method == "Média Móvel":
		preds = sma_forecast(train, n_forecast, window=kwargs.get("window", 3))
	elif method == "Suavização Exponencial":
		preds = ses_forecast(train, n_forecast, alpha=kwargs.get("alpha", 0.3))
	elif method == "Regressão Linear":
		preds = lr_forecast(train, n_forecast)
	else:
		return None
	mae = np.mean(np.abs(np.array(preds) - np.array(test)))
	return mae


def managerial_interpretation(history, forecast):
	"""Gera uma interpretação gerencial simples a partir da série e previsão.

	Comentários baseados em tendência (regressão), nível e incerteza.
	"""
	interp = []
	if len(history) == 0:
		interp.append("Sem dados históricos para interpretação.")
		return "\n".join(interp)

	# Tendência via regressão simples
	X = np.arange(len(history)).reshape(-1, 1)
	y = np.array(history)
	model = LinearRegression()
	model.fit(X, y)
	slope = model.coef_[0]

	if slope > 0.01 * np.mean(np.abs(y)):
		interp.append("Tendência de alta detectada: recomenda-se aumentar estoques gradualmente.")
	elif slope < -0.01 * np.mean(np.abs(y)):
		interp.append("Tendência de queda detectada: avaliar redução de compras/produção.")
	else:
		interp.append("Sem tendência clara: manter políticas atuais e monitorar semanalmente.")

	hist_mean = np.mean(history)
	fut_mean = np.mean(forecast) if len(forecast) > 0 else hist_mean
	if fut_mean > 1.1 * hist_mean:
		interp.append("Previsão indica aumento relevante na demanda (>10%). Planejar capacidade.")
	elif fut_mean < 0.9 * hist_mean:
		interp.append("Previsão indica redução relevante na demanda (>10%). Revisar excesso de estoque.")
	else:
		interp.append("Previsão indica estabilidade de demanda no curto prazo.")

	interp.append("Considere margem de segurança e revisões semanais conforme novos dados chegarem.")
	return "\n".join(interp)


def parse_history_input(raw_text):
	"""Converte entrada do usuário (texto) em lista de floats.

	O usuário pode fornecer números separados por vírgula, espaço ou nova linha.
	Valores não numéricos são ignorados e o usuário é notificado.
	"""
	if not raw_text:
		return []
	# Normalize separadores e dividir
	cleaned = raw_text.replace("\n", ",").replace(";", ",")
	parts = [p.strip() for p in cleaned.split(",") if p.strip() != ""]
	nums = []
	bad = []
	for p in parts:
		try:
			nums.append(float(p))
		except ValueError:
			bad.append(p)
	return nums, bad


def main():
	# Título e descrição da aplicação
	st.set_page_config(page_title="Previsor de Demanda Semanal", layout="wide")
	st.title("Previsor de Demanda Semanal")
	st.markdown("Aplicação simples para prever demanda semanal usando métodos estatísticos básicos.")

	# Painel lateral para parâmetros e entrada de dados
	st.sidebar.header("Parâmetros da Previsão")
	product_name = st.sidebar.text_input("Nome do produto", value="Produto A")

	st.sidebar.markdown("**Entrada de dados históricos (demandas semanais)**")
	st.sidebar.markdown("Insira números separados por vírgula, espaço, ponto-e-vírgula ou nova linha.")
	raw_text = st.sidebar.text_area("Demandas históricas (semanas)" , height=160, value="100, 120, 130, 125, 140")

	# Alternativa: permitir upload de CSV com coluna única
	uploaded = st.sidebar.file_uploader("Ou faça upload de um CSV com uma coluna de demandas", type=["csv"])

	if uploaded is not None:
		try:
			df_up = pd.read_csv(uploaded, header=None)
			# assumir primeira coluna como demandas
			raw_list = df_up.iloc[:, 0].astype(float).tolist()
			history = raw_list
			bad = []
		except Exception as e:
			st.sidebar.error(f"Erro ao ler CSV: {e}")
			history = []
			bad = []
	else:
		history, bad = parse_history_input(raw_text)

	if bad:
		st.sidebar.warning(f"Valores ignorados por não serem numéricos: {bad}")

	n_forecast = st.sidebar.number_input("Semanas futuras para prever", min_value=1, max_value=52, value=4)

	method = st.sidebar.selectbox("Método de previsão", ["Média Móvel", "Suavização Exponencial", "Regressão Linear"], index=0)

	# Parâmetros específicos por método
	if method == "Média Móvel":
		window = st.sidebar.slider("Janela da média móvel (semanas)", min_value=1, max_value=12, value=3)
	else:
		window = 3

	if method == "Suavização Exponencial":
		alpha = st.sidebar.slider("Alpha (0=mais suave,1=reagir rápido)", min_value=0.01, max_value=0.99, value=0.3, format="%.2f")
	else:
		alpha = 0.3

	st.header(f"Produto: {product_name}")

	# Exibir tabela com dados históricos
	st.subheader("Dados históricos")
	if len(history) == 0:
		st.info("Nenhum dado histórico inserido. Por favor, preencha os dados no painel lateral.")
		return

	hist_df = pd.DataFrame({"Semana": np.arange(1, len(history) + 1), "Demanda": history})
	st.dataframe(hist_df)

	# Gerar previsões conforme método escolhido
	if method == "Média Móvel":
		preds = sma_forecast(history, n_forecast, window=window)
	elif method == "Suavização Exponencial":
		preds = ses_forecast(history, n_forecast, alpha=alpha)
	else:
		preds = lr_forecast(history, n_forecast)

	# Tabela de previsões futuras
	future_weeks = np.arange(len(history) + 1, len(history) + n_forecast + 1)
	pred_df = pd.DataFrame({"Semana (Futura)": future_weeks, "Previsão": np.round(preds, 2)})
	st.subheader("Previsões futuras")
	st.dataframe(pred_df)

	# Gráfico com histórico e previsão
	st.subheader("Gráfico: histórico e previsão")
	fig, ax = plt.subplots(figsize=(10, 4))
	ax.plot(hist_df["Semana"], hist_df["Demanda"], label="Histórico", marker="o")
	ax.plot(pred_df["Semana (Futura)"], pred_df["Previsão"], label="Previsão", marker="o", linestyle="--")
	# linha vertical separando histórico e previsão
	ax.axvline(x=len(history) + 0.5, color="gray", linestyle=":")
	ax.set_xlabel("Semana")
	ax.set_ylabel("Demanda")
	ax.legend()
	st.pyplot(fig)

	# Calcular erro médio se possível
	mae = compute_backtest_mae(history, n_forecast, method, window=window, alpha=alpha)
	st.subheader("Avaliação de erro (quando aplicável)")
	if mae is None:
		st.write("Dados insuficientes para calcular erro médio via backtest. Insira mais observações históricas que excedam o horizonte de previsão.")
	else:
		st.write(f"Erro Médio Absoluto (MAE) estimado via backtest: {mae:.2f}")

	# Interpretação gerencial
	st.subheader("Interpretação gerencial")
	interp = managerial_interpretation(history, preds)
	st.info(interp)

	# Recomendações de ações (simples)
	st.subheader("Recomendações rápidas")
	st.markdown("- Monitore semanalmente: atualize os dados toda semana para recalibrar previsões.")
	st.markdown("- Use margem de segurança sobre a previsão para garantir atendimento de demanda.")
	st.markdown("- Combine com inteligência comercial para eventos especiais ou promoções.")


if __name__ == "__main__":
	main()

