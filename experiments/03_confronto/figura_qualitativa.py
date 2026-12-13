import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import estilo  # noqa: E402
from config import pasta_resultados  # noqa: E402
from estilo import COLUNA  # noqa: E402

RESULTADOS = pasta_resultados("03_confronto")
DILATACOES = (1, 2, 4)
REGIMES = ((0.0, "without\nTV prior"), (0.2, "with\nTV prior"))


def main() -> None:
    """Original e reconstruções lidas de `qualitativo.npz`, com a extensão do cone tracejada."""
    estilo.aplicar(7)
    dados = np.load(RESULTADOS / "qualitativo.npz")
    fig, axes = plt.subplots(len(REGIMES), 1 + len(DILATACOES), figsize=(COLUNA, 2.05))
    for linha, (tv, rotulo) in enumerate(REGIMES):
        axes[linha, 0].imshow(dados["original"], interpolation="nearest")
        axes[linha, 0].set_ylabel(rotulo, fontsize=7)
        for coluna, d in enumerate(DILATACOES, start=1):
            axes[linha, coluna].imshow(dados[f"rec_d{d}_tv{tv}"], interpolation="nearest")
            estilo.contorno(axes[linha, coluna], dados[f"cone_d{d}"], cor="white", espessura=0.9)

    axes[0, 0].set_title("original")
    for coluna, d in enumerate(DILATACOES, start=1):
        axes[0, coluna].set_title(f"$d{{=}}{d}$")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for lado in ax.spines.values():
            lado.set_linewidth(0.4)
    fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.3)
    estilo.salvar(fig, RESULTADOS / "figuras", "fig_qualitativa", dpi=250)


if __name__ == "__main__":
    main()
