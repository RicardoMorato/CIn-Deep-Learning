import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import estilo  # noqa: E402
from architectures import chain, dilated_chain  # noqa: E402
from config import TAMANHO_IMAGEM, pasta_resultados  # noqa: E402
from estilo import AZUL, COLUNA, HACHURA, PAGINA, TINTA, TINTA_FRACA, VERMELHO  # noqa: E402
from receptive_field import receptive_span  # noqa: E402
from suporte import medir_suporte  # noqa: E402

FIGURAS = pasta_resultados("01_suporte_gradiente") / "figuras"


def _rgb(cor: str) -> np.ndarray:
    return np.array([int(cor[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def painel(ax, medido: np.ndarray, previsto: np.ndarray, titulo: str) -> None:
    """Pixels medidos em cor (azul dentro do cone, vermelho fora) e o cone tracejado."""
    imagem = np.ones((*medido.shape, 3))
    imagem[medido & previsto] = _rgb(AZUL)
    imagem[medido & ~previsto] = _rgb(VERMELHO)
    ax.imshow(imagem, interpolation="nearest")
    estilo.contorno(ax, previsto)
    ax.set_title(titulo, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ax.spines.values():
        lado.set_linewidth(0.5)


def figura_mascaras() -> None:
    casos = [
        (chain(4), "point", "none", None, "(a) center, $L{=}4$"),
        (chain(8), "point", "none", None, "(b) center, $L{=}8$"),
        (chain(8), "point", "none", (0, 0), "(c) corner, $L{=}8$"),
        (chain(8), "gap", "none", None, "(d) global pool, $L{=}8$"),
        (chain(8), "point", "batch", None, "(e) BatchNorm, $L{=}8$"),
    ]
    fig, axes = plt.subplots(1, len(casos), figsize=(PAGINA, 2.15))
    for ax, (spec, readout, norm, pos, titulo) in zip(axes, casos):
        medido, previsto, _ = medir_suporte(spec, readout=readout, norm=norm, position=pos)
        painel(ax, medido, previsto, f"{titulo}\ncone {previsto.sum()}\nmeasured {medido.sum()}")

    legenda = [
        Patch(facecolor=AZUL, edgecolor="none", label="affects the gradient, inside the cone"),
        Patch(facecolor=VERMELHO, edgecolor="none", label="affects the gradient, outside the cone"),
        Patch(facecolor="white", edgecolor=TINTA, linestyle="--", label="predicted cone"),
    ]
    fig.legend(handles=legenda, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    estilo.salvar(fig, FIGURAS, "fig1_mascaras")


def figura_dilatacao() -> None:
    # Grade 2x2 na largura de uma coluna, para não virar uma figura de página inteira.
    fig, axes = plt.subplots(2, 2, figsize=(COLUNA, 3.7))
    for ax, d in zip(axes.flat, (1, 2, 3, 4)):
        spec = dilated_chain(4, d)
        medido, previsto, _ = medir_suporte(spec)
        extensao = receptive_span(spec, TAMANHO_IMAGEM)
        painel(ax, medido, previsto, f"$d{{=}}{d}$: span {extensao}\n{medido.sum()} exposed pixels")

    legenda = [
        Patch(facecolor=AZUL, edgecolor="none", label="affects the gradient"),
        Patch(facecolor="white", edgecolor=TINTA, linestyle="--", label="cone span"),
    ]
    fig.legend(handles=legenda, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.4)
    estilo.salvar(fig, FIGURAS, "fig4_dilatacao")


def barras(ax, rotulos, valores, cores, hachuras) -> None:
    x = np.arange(len(valores))
    for xi, valor, cor, hachura in zip(x, valores, cores, hachuras):
        ax.bar(xi, valor, width=0.62, color=cor, edgecolor=estilo.FUNDO, linewidth=1.2,
               hatch=hachura, zorder=3)
        ax.text(xi, valor + max(valores) * 0.03, f"{valor}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(rotulos)
    ax.set_ylim(0, max(valores) * 1.18)
    estilo.eixos_limpos(ax, grade_y=True)


def figura_leitura() -> None:
    # Valores do leitura.csv; a figura não entra no relatório final, só no draft.
    fig, ax = plt.subplots(figsize=(COLUNA, 2.1))
    barras(ax, ["(0,0)", "(1,1)", "(3,3)", "(16,16)"], [81, 100, 144, 289], [AZUL] * 4, [None] * 4)
    ax.set_xlabel("output position read by the loss")
    ax.set_ylabel("exposed pixels")
    ax.set_title("16,858 parameters in every bar", color=TINTA_FRACA, pad=6)
    fig.tight_layout()
    estilo.salvar(fig, FIGURAS, "fig2_leitura")


def figura_normalizacao() -> None:
    # Valores do normalizacao.csv; a figura não entra no relatório final, só no draft.
    rotulos = ["none", "Batch", "Group", "Instance", "Layer\n(C,H,W)", "Layer\n(C)"]
    valores = [289, 1024, 1024, 1024, 1024, 289]
    preserva = [True, False, False, False, False, True]

    fig, ax = plt.subplots(figsize=(COLUNA, 2.5))
    barras(ax, rotulos, valores,
           [AZUL if p else VERMELHO for p in preserva],
           [None if p else HACHURA for p in preserva])
    ax.axhline(289, color=TINTA, linewidth=0.8, linestyle=estilo.TRACEJADO, zorder=2)
    ax.set_xlim(-0.6, 6.45)
    ax.text(5.55, 289, "predicted\ncone", fontsize=6.5, color=TINTA_FRACA, ha="left", va="center")
    ax.set_ylabel("exposed pixels")
    ax.set_title("single-position readout, $L{=}8$", color=TINTA_FRACA, pad=6)
    legenda = [
        Patch(facecolor=AZUL, edgecolor="none", label="preserves the protection"),
        Patch(facecolor=VERMELHO, edgecolor="none", hatch=HACHURA, label="voids the protection"),
    ]
    fig.legend(handles=legenda, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    estilo.salvar(fig, FIGURAS, "fig3_normalizacao")


def main() -> None:
    estilo.aplicar(8)
    figura_mascaras()
    figura_dilatacao()
    figura_leitura()
    figura_normalizacao()


if __name__ == "__main__":
    main()
