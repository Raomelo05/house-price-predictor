"""
treinar_modelo.py
Carrega o dataset, treina um modelo de Regressão Linear e salva em disco.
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

# ─── 1. Carregar dados ─────────────────────────────────────────────────────────

df = pd.read_csv("data/casas.csv")
print(f"Dataset carregado: {df.shape[0]} linhas, {df.shape[1]} colunas\n")

X = df[["tamanho_m2", "quartos", "localizacao"]]
y = df["preco"]

# ─── 2. Dividir em treino e teste (80 / 20) ────────────────────────────────────

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Treino: {len(X_treino)} amostras | Teste: {len(X_teste)} amostras\n")

# ─── 3. Pré-processamento + modelo em pipeline ─────────────────────────────────

# Coluna categórica 'localizacao' vira variáveis binárias (One-Hot Encoding)
preprocessador = ColumnTransformer(transformers=[
    ("num", "passthrough", ["tamanho_m2", "quartos"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["localizacao"]),
])

pipeline = Pipeline(steps=[
    ("preprocessador", preprocessador),
    ("modelo",         LinearRegression()),
])

# ─── 4. Treinar ────────────────────────────────────────────────────────────────

pipeline.fit(X_treino, y_treino)
print("Modelo treinado com sucesso!")

# ─── 5. Avaliar ────────────────────────────────────────────────────────────────

y_pred = pipeline.predict(X_teste)

mae  = mean_absolute_error(y_teste, y_pred)
rmse = np.sqrt(mean_squared_error(y_teste, y_pred))

print("\n📊 Avaliação no conjunto de teste:")
print(f"   MAE  (Erro Absoluto Médio)  : R$ {mae:,.2f}")
print(f"   RMSE (Raiz do Erro Quadrático Médio): R$ {rmse:,.2f}")

# ─── 6. Salvar modelo ──────────────────────────────────────────────────────────

os.makedirs("models", exist_ok=True)
with open("models/modelo_casas.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("\n✅ Modelo salvo em models/modelo_casas.pkl")
