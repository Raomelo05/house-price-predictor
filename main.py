"""
main.py
Executa o pipeline completo: gerar dados → treinar → avaliar → prever.
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ══════════════════════════════════════════════════════════════════
# 1. GERAR DATASET
# ══════════════════════════════════════════════════════════════════

def gerar_dataset(caminho: str = "data/casas.csv", n: int = 500) -> pd.DataFrame:
    """Gera um dataset sintético de casas e salva em CSV."""
    print("─" * 50)
    print("📦 ETAPA 1 — Gerando dataset...")

    np.random.seed(42)

    localizacoes = {"centro": 1.4, "norte": 1.1, "sul": 1.0, "leste": 0.9, "oeste": 0.85}

    tamanho_m2  = np.random.randint(40, 300, size=n).astype(float)
    quartos     = np.random.randint(1, 6, size=n).astype(float)
    loc_nomes   = np.random.choice(list(localizacoes.keys()), size=n)
    loc_mult    = np.array([localizacoes[l] for l in loc_nomes])

    preco_base  = (tamanho_m2 * 3_500 + quartos * 15_000) * loc_mult
    ruido       = np.random.normal(0, 20_000, size=n)
    preco       = np.maximum(preco_base + ruido, 50_000)

    df = pd.DataFrame({
        "tamanho_m2":  tamanho_m2,
        "quartos":     quartos,
        "localizacao": loc_nomes,
        "preco":       preco.round(2),
    })

    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    df.to_csv(caminho, index=False)
    print(f"   ✅ {n} amostras salvas em '{caminho}'")
    return df


# ══════════════════════════════════════════════════════════════════
# 2. TREINAR MODELO
# ══════════════════════════════════════════════════════════════════

def treinar_modelo(df: pd.DataFrame, caminho_modelo: str = "models/modelo_casas.pkl") -> Pipeline:
    """Treina o modelo de Regressão Linear e salva em disco."""
    print("\n─" * 50)
    print("🧠 ETAPA 2 — Treinando modelo...")

    X = df[["tamanho_m2", "quartos", "localizacao"]]
    y = df["preco"]

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Treino: {len(X_treino)} amostras | Teste: {len(X_teste)} amostras")

    preprocessador = ColumnTransformer(transformers=[
        ("num", "passthrough", ["tamanho_m2", "quartos"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["localizacao"]),
    ])

    pipeline = Pipeline(steps=[
        ("preprocessador", preprocessador),
        ("modelo",         LinearRegression()),
    ])

    pipeline.fit(X_treino, y_treino)
    print("   ✅ Modelo treinado!")

    # ── Avaliação ──────────────────────────────────────────────────
    y_pred = pipeline.predict(X_teste)
    mae    = mean_absolute_error(y_teste, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_teste, y_pred))

    print("\n📊 ETAPA 3 — Avaliação:")
    print(f"   MAE  (Erro Absoluto Médio)         : R$ {mae:>12,.2f}")
    print(f"   RMSE (Raiz do Erro Quadrático Médio): R$ {rmse:>12,.2f}")

    # ── Salvar ─────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(caminho_modelo), exist_ok=True)
    with open(caminho_modelo, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\n   ✅ Modelo salvo em '{caminho_modelo}'")

    return pipeline


# ══════════════════════════════════════════════════════════════════
# 3. PREVER EXEMPLOS
# ══════════════════════════════════════════════════════════════════

def exibir_previsoes(modelo: Pipeline) -> None:
    """Exibe previsões para alguns exemplos ilustrativos."""
    print("\n─" * 50)
    print("🏠 ETAPA 4 — Previsões de exemplo:\n")

    exemplos = [
        (90,  3, "centro"),
        (60,  2, "sul"),
        (150, 4, "norte"),
        (40,  1, "oeste"),
        (200, 5, "centro"),
    ]

    print(f"   {'Tamanho':>8}  {'Quartos':>7}  {'Local':>8}  →  {'Preço Estimado':>16}")
    print("   " + "─" * 50)

    for tam, qts, loc in exemplos:
        entrada = pd.DataFrame([{"tamanho_m2": tam, "quartos": qts, "localizacao": loc}])
        preco   = modelo.predict(entrada)[0]
        print(f"   {tam:>6} m²  {qts:>6} qts  {loc:>8}  →  R$ {preco:>13,.2f}")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🏠 PREVISÃO DE PREÇO DE CASAS — Pipeline Completo")
    print("═" * 50)

    df      = gerar_dataset()
    modelo  = treinar_modelo(df)
    exibir_previsoes(modelo)

    print("\n" + "═" * 50)
    print("✅ Pipeline finalizado com sucesso!")
    print("   → Para previsões interativas, rode: python src/prever_preco.py\n")