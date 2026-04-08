"""
prever_preco.py
Carrega o modelo salvo e faz previsões interativas de preço de casas.
"""

import pickle
import pandas as pd

# ─── Carregar modelo ───────────────────────────────────────────────────────────

with open("models/modelo_casas.pkl", "rb") as f:
    modelo = pickle.load(f)

# ─── Localizações disponíveis ──────────────────────────────────────────────────

LOCALIZACOES_VALIDAS = ["centro", "norte", "sul", "leste", "oeste"]


def prever(tamanho_m2: float, quartos: int, localizacao: str) -> float:
    """
    Recebe as características de uma casa e retorna o preço estimado.

    Parâmetros
    ----------
    tamanho_m2  : tamanho da casa em metros quadrados
    quartos     : número de quartos
    localizacao : região da cidade (centro / norte / sul / leste / oeste)

    Retorna
    -------
    Preço estimado em reais (float)
    """
    if localizacao not in LOCALIZACOES_VALIDAS:
        raise ValueError(
            f"Localização inválida: '{localizacao}'. "
            f"Escolha entre: {LOCALIZACOES_VALIDAS}"
        )

    entrada = pd.DataFrame([{
        "tamanho_m2":  tamanho_m2,
        "quartos":     quartos,
        "localizacao": localizacao,
    }])

    return modelo.predict(entrada)[0]


# ─── Exemplos de uso ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    exemplos = [
        (90,  3, "centro"),
        (60,  2, "sul"),
        (150, 4, "norte"),
        (40,  1, "oeste"),
        (200, 5, "centro"),
    ]

    print("🏠 Previsão de Preços de Casas\n")
    print(f"{'Tamanho':>10} {'Quartos':>9} {'Local':>8}  →  {'Preço Estimado':>18}")
    print("─" * 58)

    for tam, qts, loc in exemplos:
        preco = prever(tam, qts, loc)
        print(f"{tam:>8} m²  {qts:>7} qts  {loc:>8}  →  R$ {preco:>14,.2f}")

    # ─── Modo interativo ───────────────────────────────────────────────────────
    print("\n" + "─" * 58)
    print("✏️  Agora insira os dados da sua casa:\n")

    try:
        tamanho   = float(input("  Tamanho (m²): "))
        quartos   = int(input("  Número de quartos: "))
        print(f"  Localização (opções: {', '.join(LOCALIZACOES_VALIDAS)})")
        localizacao = input("  Sua escolha: ").strip().lower()

        estimativa = prever(tamanho, quartos, localizacao)
        print(f"\n  💰 Preço estimado: R$ {estimativa:,.2f}")

    except (ValueError, KeyboardInterrupt) as e:
        print(f"\n  ⚠️  Entrada inválida: {e}")
