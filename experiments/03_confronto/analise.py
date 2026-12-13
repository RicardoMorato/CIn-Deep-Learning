import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import estilo  # noqa: E402
from config import pasta_resultados  # noqa: E402
from estilo import AZUL, CINZA, COLUNA, HACHURA, TINTA, VERMELHO  # noqa: E402

RESULTADOS = pasta_resultados("03_confronto")
FIGURAS = RESULTADOS / "figuras"
N_CANDIDATOS = 400


def carregar(caminho: Path) -> tuple[list[dict], dict]:
    """Linhas do confronto e, por peso de TV, os erros de todos os pixels dentro e fora."""
    linhas = json.loads(caminho.read_text())
    regimes = {}
    for tv in sorted({l["tv"] for l in linhas}):
        sub = [l for l in linhas if l["tv"] == tv]
        regimes[tv] = (
            np.concatenate([l["erro_dentro"] for l in sub]),
            np.concatenate([l["erro_fora"] for l in sub]),
        )
    return linhas, regimes


def calibrar(dentro: np.ndarray, fora: np.ndarray) -> dict:
    """Limiar de "pixel recuperado" que minimiza a soma das duas taxas de erro.

    Um pixel é recuperado se o erro fica abaixo do limiar. Os candidatos cobrem a faixa
    entre os erros baixos de dentro e os altos de fora, em escala logarítmica.
    """
    candidatos = np.geomspace(max(np.percentile(dentro, 1), 1e-6), np.percentile(fora, 99), N_CANDIDATOS)
    perdidos = np.array([(dentro > c).mean() for c in candidatos])
    falsos = np.array([(fora <= c).mean() for c in candidatos])
    melhor = int(np.argmin(perdidos + falsos))
    return {
        "limiar": float(candidatos[melhor]),
        "fracao_dentro_nao_recuperada": float(perdidos[melhor]),
        "fracao_fora_classificada_recuperada": float(falsos[melhor]),
        "erro_total": float(perdidos[melhor] + falsos[melhor]),
    }


def figura_histograma(regimes: dict, limiares: dict, sufixo: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COLUNA, 2.6), sharey=True)
    bins = np.geomspace(1e-4, 1.0, 46)
    for ax, tv in zip(axes, sorted(regimes)):
        # Fração por bin, e não densidade: com o eixo x em log, a densidade achataria a
        # cauda de erro alto.
        for valores, cor, alfa, hachura in ((regimes[tv][0], AZUL, 0.85, None),
                                            (regimes[tv][1], VERMELHO, 0.55, HACHURA)):
            v = np.clip(valores, bins[0], bins[-1])
            ax.hist(v, bins=bins, color=cor, alpha=alfa, hatch=hachura,
                    weights=np.full(len(v), 1.0 / len(v)))
        ax.axvline(limiares[tv]["limiar"], color=TINTA, linewidth=0.9, linestyle=estilo.TRACEJADO)
        ax.set_xscale("log")
        rotulo = "with TV prior" if tv > 0 else "without TV prior"
        ax.set_title(f"{rotulo}\nfailure rates: {limiares[tv]['erro_total']:.1%}", pad=4)
        ax.set_xlabel("absolute error per pixel")
        estilo.eixos_limpos(ax)

    axes[0].set_ylabel("fraction of pixels")
    axes[0].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:.2f}"))
    legenda = [
        Patch(facecolor=AZUL, edgecolor="none", label="inside the cone"),
        Patch(facecolor=VERMELHO, edgecolor="none", hatch=HACHURA, label="outside the cone"),
        Patch(facecolor="white", edgecolor=TINTA, linestyle="--", label="calibrated threshold"),
    ]
    fig.legend(handles=legenda, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    estilo.salvar(fig, FIGURAS, f"fig5_histograma{sufixo}")


def erro_do_chute(sufixo: str) -> dict[int, float]:
    """Erro mediano do chute da cor média fora do cone, por dilatação (de `chute_trivial.py`)."""
    with (RESULTADOS / f"chute_trivial{sufixo}.csv").open() as fh:
        return {int(l["dilatacao"]): float(l["erro_chute"])
                for l in csv.DictReader(fh) if l["regiao"] == "fora" and float(l["tv"]) == 0}


def figura_erros(linhas: list[dict], chute: dict[int, float], sufixo: str) -> None:
    """Erro mediano dentro e fora do cone, por dilatação, sem e com o prior de suavidade.

    Ponto: mediana entre as imagens do erro mediano de cada imagem; barra: quartis.
    """
    dilatacoes = sorted({l["dilatacao"] for l in linhas})
    fig, axes = plt.subplots(1, 2, figsize=(COLUNA, 2.3), sharey=True)
    for ax, tv in zip(axes, (0.0, 0.2)):
        ax.plot(dilatacoes, [chute[d] for d in dilatacoes], color=CINZA, linewidth=1.2,
                linestyle=estilo.TRACEJADO, label="mean-color guess")
        for chave, cor, marcador, rotulo in (("erro_fora_mediano", VERMELHO, "s", "outside the cone"),
                                             ("erro_dentro_mediano", AZUL, "o", "inside the cone")):
            q1, q2, q3 = np.array([
                np.percentile([l[chave] for l in linhas if l["tv"] == tv and l["dilatacao"] == d],
                              [25, 50, 75])
                for d in dilatacoes
            ]).T
            ax.errorbar(dilatacoes, q2, yerr=[q2 - q1, q3 - q2], color=cor, marker=marcador,
                        linewidth=1.5, markersize=4, capsize=2, elinewidth=0.8, label=rotulo)
        ax.set_title("without TV prior" if tv == 0 else "with TV prior", pad=4)
        ax.set_xticks(dilatacoes)
        ax.set_xlim(0.5, 4.5)
        ax.set_xlabel("dilation")
        estilo.eixos_limpos(ax, grade_y=True)

    axes[0].set_ylim(0, 0.32)
    axes[0].set_ylabel("median error per pixel")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.02), handlelength=1.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1), pad=0.3)
    estilo.salvar(fig, FIGURAS, f"fig6_erros{sufixo}")


def main(amostras: int = 16, iteracoes: int = 8000) -> None:
    sufixo = "" if amostras == 4 else f"_n{amostras}"
    linhas, regimes = carregar(RESULTADOS / f"confronto_it{iteracoes}{sufixo}.json")

    limiares = {tv: calibrar(*regimes[tv]) for tv in sorted(regimes, reverse=True)}
    print(f"{'tv':>5} {'limiar':>9} {'dentro perdido':>15} {'fora falso':>11} {'erro total':>11}")
    for tv, c in limiares.items():
        print(f"{tv:>5} {c['limiar']:>9.4f} {c['fracao_dentro_nao_recuperada']:>15.3f} "
              f"{c['fracao_fora_classificada_recuperada']:>11.3f} {c['erro_total']:>11.3f}")
    (RESULTADOS / f"limiares{sufixo}.json").write_text(json.dumps(limiares, indent=2))

    estilo.aplicar(8)
    figura_histograma(regimes, limiares, sufixo)
    figura_erros(linhas, erro_do_chute(sufixo), sufixo)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
