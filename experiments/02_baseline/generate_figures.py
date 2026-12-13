import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import estilo  # noqa: E402
from config import pasta_resultados  # noqa: E402
from estilo import PAGINA  # noqa: E402

RESULTADOS = pasta_resultados("02_baseline")

# (PNG gravado pelo run.py, JSON da mesma corrida, título). O PSNR do título vem do JSON,
# para figura e texto não divergirem.
PAINEIS = [
    ("bn_u1.png", "bn_24000_u1.json", "(a) BatchNorm, image 1"),
    ("nobn_u1.png", "nobn_24000_u1.json", "(b) no BatchNorm, image 1"),
    ("nobn_u2.png", "nobn_24000_u2.json", "(c) no BatchNorm, image 2"),
    ("nobn_u3.png", "nobn_24000_u3.json", "(d) no BatchNorm, image 3"),
]

# Os PNGs têm títulos próprios; recorta-se só o interior dos dois quadros.
QUADROS = ((slice(45, 327), slice(17, 299)), (slice(45, 327), slice(325, 607)))


def main() -> None:
    estilo.aplicar(8)
    fig = plt.figure(figsize=(PAGINA, 1.55))
    grupos = fig.add_gridspec(1, len(PAINEIS), wspace=0.18)
    pares = []
    for g, (png, resultado, titulo) in enumerate(PAINEIS):
        dados = json.loads((RESULTADOS / resultado).read_text())
        assert dados["iteracoes"] == 24_000, f"{resultado} não usa a configuração original"
        pixels = mpimg.imread(RESULTADOS / png)[..., :3]
        par = grupos[g].subgridspec(1, 2, wspace=0.04)
        eixos = []
        for k, (linhas, colunas) in enumerate(QUADROS):
            ax = fig.add_subplot(par[k])
            ax.imshow(pixels[linhas, colunas], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("original" if k == 0 else "reconstruction", fontsize=7, labelpad=2)
            eixos.append(ax)
        pares.append((eixos, f"{titulo}\nPSNR {dados['psnr']:.2f} dB"))

    # O aspecto quadrado só é aplicado no desenho; os títulos vão sobre os eixos finais.
    fig.canvas.draw()
    for (esquerdo, direito), texto in pares:
        a, b = esquerdo.get_position(), direito.get_position()
        fig.text((a.x0 + b.x1) / 2, a.y1 + 0.03, texto, ha="center", va="bottom", fontsize=7)
    estilo.salvar(fig, RESULTADOS / "figuras", "fig_baseline", dpi=220)


if __name__ == "__main__":
    main()
