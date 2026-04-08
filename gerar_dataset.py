"""
gerar_dataset.py
Gera um dataset sintético de preços de casas e salva em CSV.
"""

import numpy as np
import pandas as pd

# Semente para reprodutibilidade
np.random.seed(42)

N = 500  # número de amostras

# Localizações possíveis e seus multiplicadores de preço
localizacoes = {
    "centro":    1.4,
    "norte":     1.1,
    "sul":       1.0,
    "leste":     0.9,
    "oeste":     0.85,
}

# ─── Gerar features ────────────────────────────────────────────────────────────

tamanho_m2 = np.random.randint(40, 300, size=N).astype(float)
quartos     = np.random.randint(1, 6, size=N).astype(float)
loc_nomes   = np.random.choice(list(localizacoes.keys()), size=N)
loc_mult    = np.array([localizacoes[l] for l in loc_nomes])

# ─── Calcular preço base com ruído realista ────────────────────────────────────

# Fórmula:  preço = (tamanho * 3500 + quartos * 15000) * multiplicador_local + ruído
preco_base = (tamanho_m2 * 3_500 + quartos * 15_000) * loc_mult
ruido      = np.random.normal(0, 20_000, size=N)
preco      = np.maximum(preco_base + ruido, 50_000)   # preço mínimo R$ 50.000

# ─── Montar DataFrame e salvar ─────────────────────────────────────────────────

df = pd.DataFrame({
    "tamanho_m2": tamanho_m2,
    "quartos":    quartos,
    "localizacao": loc_nomes,
    "preco":      preco.round(2),
})

df.to_csv("data/casas.csv", index=False)
print(f"Dataset gerado com {N} amostras → data/casas.csv")
print(df.head())
