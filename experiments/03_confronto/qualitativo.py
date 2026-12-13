import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from architectures import ConvStack, dilated_chain  # noqa: E402
from ataque import atacar  # noqa: E402
from cifar import amostras_de_teste, para_imagem  # noqa: E402
from config import TAMANHO_IMAGEM, pasta_resultados  # noqa: E402
from receptive_field import receptive_mask  # noqa: E402

DILATACOES = (1, 2, 4)
TVS = (0.0, 0.2)
ITERACOES = 8000


def main() -> None:
    """Grava as reconstruções de uma imagem para a figura qualitativa.

    Os tensores ficam em `qualitativo.npz`, para a figura poder ser refeita sem atacar
    de novo.
    """
    x, y = amostras_de_teste(4, seed=0)[0]
    saida = {"original": para_imagem(x)}
    for d in DILATACOES:
        spec = dilated_chain(4, d)
        saida[f"cone_d{d}"] = np.array(receptive_mask(spec, TAMANHO_IMAGEM), dtype=bool)
        for tv in TVS:
            torch.manual_seed(0)
            model = ConvStack(spec).eval()
            saida[f"rec_d{d}_tv{tv}"] = para_imagem(atacar(model, x, y, ITERACOES, tv=tv))
            print(f"d={d} tv={tv} pronto", flush=True)

    destino = pasta_resultados("03_confronto") / "qualitativo.npz"
    np.savez(destino, **saida)
    print("salvo em", destino)


if __name__ == "__main__":
    main()
