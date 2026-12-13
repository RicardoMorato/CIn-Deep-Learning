import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from architectures import dilated_chain  # noqa: E402
from cifar import amostras_de_teste, para_escala_original  # noqa: E402
from config import TAMANHO_IMAGEM, pasta_resultados  # noqa: E402
from receptive_field import receptive_mask  # noqa: E402

RESULTADOS = pasta_resultados("03_confronto")


def regioes_fora_do_cone(dilatacao: int) -> tuple[np.ndarray, np.ndarray]:
    """Cone e, entre os pixels fora dele, quais ficam dentro da extensão (entre a grade).

    A segunda máscara segue a ordem em que o confronto grava `erro_fora`.
    """
    cone = np.array(receptive_mask(dilated_chain(4, dilatacao), TAMANHO_IMAGEM), dtype=bool)
    indices = np.argwhere(cone)
    (r0, c0), (r1, c1) = indices.min(axis=0), indices.max(axis=0)
    extensao = np.zeros_like(cone)
    extensao[r0 : r1 + 1, c0 : c1 + 1] = True
    return cone, (extensao & ~cone)[~cone]


def chute_cor_media(x) -> np.ndarray:
    """Erro por pixel de pintar a imagem inteira com a sua cor média, canal a canal.

    O chute é favorecido: a média usa todos os pixels, inclusive os escondidos.
    """
    original = para_escala_original(x)[0]
    return (original.mean(dim=(1, 2), keepdim=True) - original).abs().mean(dim=0).numpy()


def main(amostras: int = 16, iteracoes: int = 8000) -> None:
    sufixo = "" if amostras == 4 else f"_n{amostras}"
    linhas = json.loads((RESULTADOS / f"confronto_it{iteracoes}{sufixo}.json").read_text())
    imagens = amostras_de_teste(amostras, seed=0)  # as mesmas do confronto

    saida = []
    for d in sorted({l["dilatacao"] for l in linhas}):
        cone, entre = regioes_fora_do_cone(d)
        for tv in sorted({l["tv"] for l in linhas}):
            # mediana por imagem, depois mediana entre as imagens
            regioes = {"fora": ([], []), "entre_grade": ([], []), "alem": ([], [])}
            for i, (x, _) in enumerate(imagens):
                linha = next(l for l in linhas if l["tv"] == tv and l["dilatacao"] == d and l["amostra"] == i)
                ataque = np.array(linha["erro_fora"])
                chute = chute_cor_media(x)[~cone]
                for nome, sel in (("fora", slice(None)), ("entre_grade", entre), ("alem", ~entre)):
                    if np.size(ataque[sel]):
                        regioes[nome][0].append(np.median(ataque[sel]))
                        regioes[nome][1].append(np.median(chute[sel]))
            for nome, (at, ch) in regioes.items():
                if at:
                    saida.append({"dilatacao": d, "tv": tv, "regiao": nome,
                                  "erro_ataque": round(float(np.median(at)), 3),
                                  "erro_chute": round(float(np.median(ch)), 3)})

    with (RESULTADOS / f"chute_trivial{sufixo}.csv").open("w", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(saida[0]))
        escritor.writeheader()
        escritor.writerows(saida)
    for linha in saida:
        print(linha)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
