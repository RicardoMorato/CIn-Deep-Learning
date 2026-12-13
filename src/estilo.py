from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# Larguras do IEEEtran, em polegadas: as figuras são geradas no tamanho em que entram no
# relatório, para o texto não ser reduzido.
COLUNA = 3.5
PAGINA = 7.16

AZUL = "#2a78d6"
VERMELHO = "#e34948"
CINZA = "#9a9994"
CINZA_CLARO = "#c9c8c3"
GRADE = "#e6e5e1"
TINTA = "#0b0b0b"
TINTA_FRACA = "#52514e"
FUNDO = "#fcfcfb"

TRACEJADO = (0, (3, 2))
HACHURA = "///"  # acompanha o vermelho, para a figura funcionar em escala de cinza


def aplicar(tamanho_fonte: float = 8, tamanho_marcas: float | None = None) -> None:
    marcas = tamanho_fonte - 1 if tamanho_marcas is None else tamanho_marcas
    mpl.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "savefig.facecolor": FUNDO,
            "font.size": tamanho_fonte,
            "axes.labelsize": tamanho_fonte,
            "axes.titlesize": tamanho_fonte,
            "xtick.labelsize": marcas,
            "ytick.labelsize": marcas,
            "legend.fontsize": marcas,
            "axes.edgecolor": TINTA_FRACA,
            "axes.linewidth": 0.6,
            "xtick.color": TINTA_FRACA,
            "ytick.color": TINTA_FRACA,
            "text.color": TINTA,
            "axes.labelcolor": TINTA,
            "pdf.fonttype": 42,
        }
    )


def eixos_limpos(ax, grade_y: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grade_y:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRADE, linewidth=0.6)


def contorno(ax, mascara, cor: str = TINTA, espessura: float = 1.0) -> None:
    """Retângulo tracejado em volta da extensão de uma máscara booleana."""
    linhas = np.argwhere(mascara)
    if not len(linhas):
        return
    (r0, c0), (r1, c1) = linhas.min(axis=0), linhas.max(axis=0)
    ax.add_patch(
        Rectangle(
            (c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
            fill=False, edgecolor=cor, linewidth=espessura, linestyle=TRACEJADO,
        )
    )


def salvar(fig, pasta: Path, nome: str, dpi: int = 200) -> None:
    """Grava a figura em PDF, para o relatório, e em PNG, para conferência."""
    pasta.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(pasta / f"{nome}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(pasta / f"{nome}.pdf")
