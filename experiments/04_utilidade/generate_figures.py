import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import estilo  # noqa: E402
from config import TAMANHO_IMAGEM, pasta_resultados  # noqa: E402
from estilo import AZUL, CINZA, COLUNA, TINTA, TINTA_FRACA  # noqa: E402

RESULTADOS = pasta_resultados("04_utilidade")

PAINEIS = [
    ("8 layers", [
        ("L8 ponto, sem norm.", "no\nnorm."),
        ("L8 ponto, BatchNorm", "Batch\nNorm"),
        ("L8 ponto, norm. canais", "channel\nnorm."),
        ("L8 media global", "global\npool"),
    ]),
    ("4 layers, same parameters", [
        ("L4 ponto, d=1", "$d{=}1$"),
        ("L4 ponto, d=2", "$d{=}2$"),
        ("L4 ponto, d=4", "$d{=}4$"),
    ]),
]


def ultima_epoca(epocas: int) -> dict[str, list[dict]]:
    """Linhas da última época de cada configuração, uma por semente."""
    final: dict[str, list[dict]] = {}
    for arquivo in sorted(RESULTADOS.glob(f"acuracia_s*_e{epocas}.csv")):
        with arquivo.open() as fh:
            for linha in csv.DictReader(fh):
                if int(linha["epoca"]) == epocas:
                    final.setdefault(linha["config"], []).append(linha)
    return final


def exposicao(linha: dict) -> tuple[int, int]:
    """Pixels expostos e extensão do cone. Com BatchNorm, a imagem inteira (experimento 01)."""
    if linha["norm"] == "batch":
        return TAMANHO_IMAGEM**2, TAMANHO_IMAGEM
    return int(linha["pixels_expostos"]), int(linha["extensao"])


def main(epocas: int = 10) -> None:
    estilo.aplicar(7, tamanho_marcas=6.5)
    final = ultima_epoca(epocas)
    print("sementes por configuração:", {len(v) for v in final.values()})

    fig, axes = plt.subplots(1, 2, figsize=(COLUNA, 2.25), sharey=True,
                             gridspec_kw={"width_ratios": [4, 3]})
    topo = 0.0
    for ax, (titulo, barras) in zip(axes, PAINEIS):
        rotulos, medias, desvios, cores = [], [], [], []
        for config, rotulo in barras:
            linhas = final[config]
            acc = np.array([100 * float(l["acuracia_teste"]) for l in linhas])
            medias.append(acc.mean())
            desvios.append(acc.std(ddof=1) if len(acc) > 1 else 0.0)
            pixels, extensao = exposicao(linhas[0])
            rotulos.append(f"{rotulo}\n{pixels} px\nspan {extensao}")
            cores.append(CINZA if linhas[0]["leitura"] == "gap" else AZUL)

        x = np.arange(len(medias))
        ax.bar(x, medias, width=0.62, color=cores, edgecolor=estilo.FUNDO, linewidth=1, zorder=3)
        ax.errorbar(x, medias, yerr=desvios, fmt="none", ecolor=TINTA, elinewidth=0.7, capsize=2, zorder=4)
        for xi, m, dp in zip(x, medias, desvios):
            ax.text(xi, m + dp + 1.0, f"{m:.1f}", ha="center", fontsize=6.5)
        topo = max(topo, max(m + dp for m, dp in zip(medias, desvios)))
        ax.set_xticks(x)
        ax.set_xticklabels(rotulos)
        ax.set_title(titulo, color=TINTA_FRACA, pad=4)
        estilo.eixos_limpos(ax, grade_y=True)

    axes[0].set_ylabel("test accuracy (%)")
    axes[0].set_ylim(0, topo * 1.15)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    estilo.salvar(fig, RESULTADOS / "figuras", "fig_utilidade", dpi=250)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
