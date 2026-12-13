import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from architectures import ConvStack, dilated_chain  # noqa: E402
from ataque import atacar, erro_por_pixel  # noqa: E402
from cifar import amostras_de_teste  # noqa: E402
from config import TAMANHO_IMAGEM, pasta_resultados  # noqa: E402
from receptive_field import receptive_mask, receptive_span  # noqa: E402


def arquivo_de_resultados(iteracoes: int, amostras: int) -> Path:
    # A corrida com 4 imagens, usada nos drafts, não tem sufixo; as outras têm.
    sufixo = "" if amostras == 4 else f"_n{amostras}"
    return pasta_resultados("03_confronto") / f"confronto_it{iteracoes}{sufixo}.json"


def confrontar(
    dilatacoes: list[int],
    amostras: int,
    iteracoes: int,
    profundidade: int,
    tvs: list[float],
    seed: int = 0,
) -> list[dict]:
    """Ataca cada imagem em cada rede e separa o erro por pixel em dentro e fora do cone.

    As redes não são treinadas: o cone não depende dos pesos. Cada linha do resultado
    guarda o erro de todos os pixels, para a calibração do limiar em `analise.py`.
    """
    imagens = amostras_de_teste(amostras, seed)
    linhas = []
    for tv in tvs:
        for d in dilatacoes:
            spec = dilated_chain(profundidade, d)
            cone = np.array(receptive_mask(spec, TAMANHO_IMAGEM), dtype=bool)
            for indice, (x, y) in enumerate(imagens):
                torch.manual_seed(seed)
                model = ConvStack(spec).eval()
                erro = erro_por_pixel(atacar(model, x, y, iteracoes, tv=tv), x)
                linhas.append(
                    {
                        "tv": tv,
                        "dilatacao": d,
                        "extensao": receptive_span(spec, TAMANHO_IMAGEM),
                        "amostra": indice,
                        "pixels_no_cone": int(cone.sum()),
                        "erro_dentro_mediano": float(np.median(erro[cone])),
                        "erro_fora_mediano": float(np.median(erro[~cone])),
                        "erro_dentro": erro[cone].tolist(),
                        "erro_fora": erro[~cone].tolist(),
                    }
                )
                print(f"tv={tv} d={d} imagem={indice} "
                      f"dentro={linhas[-1]['erro_dentro_mediano']:.4f} "
                      f"fora={linhas[-1]['erro_fora_mediano']:.4f}", flush=True)
    return linhas


def resumir(linhas: list[dict]) -> None:
    print(f"\n{'tv':>5} {'d':>3} {'extensão':>9} {'erro dentro':>12} {'erro fora':>10} {'razão':>7}")
    for tv in sorted({l["tv"] for l in linhas}):
        for d in sorted({l["dilatacao"] for l in linhas}):
            sub = [l for l in linhas if l["tv"] == tv and l["dilatacao"] == d]
            dentro = np.median([l["erro_dentro_mediano"] for l in sub])
            fora = np.median([l["erro_fora_mediano"] for l in sub])
            print(f"{tv:>5} {d:>3} {sub[0]['extensao']:>9} {dentro:>12.4f} {fora:>10.4f} "
                  f"{fora / max(dentro, 1e-12):>7.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ataque real contra o cone previsto.")
    parser.add_argument("--dilatacoes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--amostras", type=int, default=16)
    parser.add_argument("--iteracoes", type=int, default=8000)
    parser.add_argument("--profundidade", type=int, default=4)
    parser.add_argument("--tv", type=float, nargs="+", default=[0.2, 0.0],
                        help="pesos da variação total; 0 desliga o prior de suavidade")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    linhas = confrontar(args.dilatacoes, args.amostras, args.iteracoes, args.profundidade,
                        args.tv, args.seed)
    destino = arquivo_de_resultados(args.iteracoes, args.amostras)
    destino.write_text(json.dumps(linhas, indent=2))
    resumir(linhas)
    print(f"\nsalvo em {destino}")


if __name__ == "__main__":
    main()
