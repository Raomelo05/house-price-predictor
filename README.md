# 🏠 Previsão de Preço de Casas

Projeto simples de Machine Learning para estimar o preço de casas com base em três características: tamanho, número de quartos e localização.

---

## 📁 Estrutura de Pastas

```
house_price_predictor/
├── data/
│   └── casas.csv              # Dataset gerado automaticamente
├── models/
│   └── modelo_casas.pkl       # Modelo treinado e salvo
├── src/
│   ├── gerar_dataset.py       # Gera o dataset sintético
│   ├── treinar_modelo.py      # Treina e avalia o modelo
│   └── prever_preco.py        # Faz previsões com o modelo salvo
├── requirements.txt
└── README.md
```

---

## ⚙️ Como Usar

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Gerar o dataset
```bash
cd house_price_predictor
python src/gerar_dataset.py
```

### 3. Treinar o modelo
```bash
python src/treinar_modelo.py
```

### 4. Fazer previsões
```bash
python src/prever_preco.py
```

---

## 🧠 Como Funciona

| Etapa | Descrição |
|---|---|
| **Dataset** | 500 casas sintéticas com tamanho, quartos e localização |
| **Modelo** | Regressão Linear com pipeline scikit-learn |
| **Encoding** | One-Hot Encoding para a coluna de localização |
| **Divisão** | 80% treino / 20% teste |
| **Métricas** | MAE e RMSE em reais |
| **Persistência** | Modelo salvo em `.pkl` com `pickle` |

### Entradas do modelo
- `tamanho_m2` — tamanho da casa em m²
- `quartos` — número de quartos (1 a 5)
- `localizacao` — `centro` · `norte` · `sul` · `leste` · `oeste`

### Saída
- `preco` — valor estimado em Reais (R$)

---

## 📊 Resultados Esperados

Com o dataset sintético, o modelo atinge aproximadamente:
- **MAE** ≈ R$ 20.000
- **RMSE** ≈ R$ 25.000

---

## 🛠 Tecnologias

- Python 3.10+
- scikit-learn
- pandas
- numpy
