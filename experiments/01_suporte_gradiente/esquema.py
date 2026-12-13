import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import estilo  # noqa: E402
from config import pasta_resultados  # noqa: E402
from estilo import AZUL, CINZA_CLARO, COLUNA, FUNDO, TINTA, TINTA_FRACA  # noqa: E402
from receptive_field import LayerSpec, receptive_set  # noqa: E402

FIGURAS = pasta_resultados("01_suporte_gradiente") / "figuras"

N = 17  # posições por camada no desenho
CAMADAS = 3
K = 3


def cones(dilatacao: int) -> list[set[int]]:
    """Posições do cone em cada nível, da entrada (índice 0) até a saída."""
    camada = LayerSpec(k=K, s=1, p=dilatacao * (K - 1) // 2, d=dilatacao)
    leitura = {N // 2}
    return [receptive_set(leitura, [camada] * n, N) for n in range(CAMADAS, -1, -1)]


def painel(ax, dilatacao: int, titulo: str) -> None:
    niveis = cones(dilatacao)
    # ligações de cada posição do cone às posições que ela lê na camada de baixo
    for y in range(CAMADAS):
        for u in niveis[y + 1]:
            for j in range(K):
                v = u + (j - K // 2) * dilatacao
                if 0 <= v < N:
                    ax.plot([u, v], [y + 1, y], color=AZUL, linewidth=0.6, alpha=0.55, zorder=1)
    for y, nivel in enumerate(niveis):
        for u in range(N):
            dentro = u in nivel
            ax.scatter(u, y, s=16, zorder=2, color=AZUL if dentro else FUNDO,
                       edgecolors=AZUL if dentro else CINZA_CLARO, linewidths=0.7)

    ax.annotate("loss", xy=(N // 2, CAMADAS), xytext=(N // 2, CAMADAS + 0.75), ha="center",
                fontsize=7, arrowprops=dict(arrowstyle="<-", color=TINTA, linewidth=0.7))
    entrada = niveis[0]
    extensao = max(entrada) - min(entrada) + 1
    ax.text(N / 2 - 0.5, -0.65,
            f"{titulo}: {len(entrada)} pixels exposed,\nspan of {extensao} pixels",
            ha="center", va="top", fontsize=6.5)
    ax.set_xlim(-0.8, N - 0.2)
    ax.set_ylim(-1.9, CAMADAS + 0.95)
    ax.axis("off")


def main() -> None:
    estilo.aplicar(7)
    fig, axes = plt.subplots(1, 2, figsize=(COLUNA, 1.65))
    painel(axes[0], 1, "(a) dilation 1")
    painel(axes[1], 2, "(b) dilation 2")
    for y, rotulo in enumerate(["input", "layer 1", "layer 2", "layer 3"]):
        axes[0].text(-1.2, y, rotulo, ha="right", va="center", fontsize=6, color=TINTA_FRACA)
    fig.tight_layout(pad=0.2, w_pad=0.6)
    estilo.salvar(fig, FIGURAS, "fig0_esquema", dpi=250)


if __name__ == "__main__":
    main()
