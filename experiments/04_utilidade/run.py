import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from architectures import ConvStack, chain, dilated_chain  # noqa: E402
from cifar import carregador  # noqa: E402
from config import TAMANHO_IMAGEM, pasta_resultados  # noqa: E402
from receptive_field import mask_size, receptive_mask, receptive_span  # noqa: E402

TAXA_APRENDIZADO = 1e-3
LOTE_TREINO = 128
LOTE_TESTE = 512

# (nome, camadas, leitura, normalização)
CONFIGURACOES = [
    ("L8 ponto, sem norm.", chain(8), "point", "none"),
    ("L8 ponto, BatchNorm", chain(8), "point", "batch"),
    ("L8 ponto, norm. canais", chain(8), "point", "layer_c"),
    ("L8 media global", chain(8), "gap", "none"),
    ("L4 ponto, d=1", dilated_chain(4, 1), "point", "none"),
    ("L4 ponto, d=2", dilated_chain(4, 2), "point", "none"),
    ("L4 ponto, d=4", dilated_chain(4, 4), "point", "none"),
]

COLUNAS = ["seed", "config", "leitura", "norm", "parametros", "pixels_expostos", "extensao",
           "epoca", "perda_treino", "acuracia_teste", "segundos"]


@torch.no_grad()
def acuracia(model: nn.Module, dados, device: str) -> float:
    model.eval()
    acertos = total = 0
    for x, y in dados:
        x, y = x.to(device), y.to(device)
        acertos += (model(x).argmax(dim=1) == y).sum().item()
        total += len(y)
    return acertos / total


def treinar_epoca(model: nn.Module, opt, dados, device: str) -> float:
    """Uma passada pelo conjunto de treino; devolve a perda média."""
    model.train()
    soma = n = 0
    for x, y in dados:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        perda = nn.functional.cross_entropy(model(x), y)
        perda.backward()
        opt.step()
        soma += perda.item() * len(y)
        n += len(y)
    return soma / n


def main(epocas: int, seed: int, device: str, destino: Path) -> None:
    """Treina cada configuração por `epocas` e grava a acurácia de teste a cada época."""
    treino = carregador(treino=True, tamanho_lote=LOTE_TREINO)
    teste = carregador(treino=False, tamanho_lote=LOTE_TESTE)

    with destino.open("w", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=COLUNAS)
        escritor.writeheader()
        for nome, spec, leitura, norm in CONFIGURACOES:
            torch.manual_seed(seed)
            model = ConvStack(spec, readout=leitura, norm=norm).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=TAXA_APRENDIZADO)
            fixos = {
                "seed": seed,
                "config": nome,
                "leitura": leitura,
                "norm": norm,
                "parametros": model.n_parameters(),
                # cone previsto; com BatchNorm, na prática, todos os pixels são expostos
                "pixels_expostos": mask_size(receptive_mask(spec, TAMANHO_IMAGEM, readout=leitura)),
                "extensao": receptive_span(spec, TAMANHO_IMAGEM, readout=leitura),
            }
            for epoca in range(1, epocas + 1):
                inicio = time.time()
                perda = treinar_epoca(model, opt, treino, device)
                segundos = time.time() - inicio
                linha = fixos | {
                    "epoca": epoca,
                    "perda_treino": round(perda, 4),
                    "acuracia_teste": round(acuracia(model, teste, device), 4),
                    "segundos": round(segundos, 1),
                }
                escritor.writerow(linha)
                fh.flush()
                print(f"{nome:>24} época {epoca}: acurácia {linha['acuracia_teste']:.4f}", flush=True)
    print("salvo em", destino)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Acurácia no CIFAR-10 das redes estudadas.")
    parser.add_argument("--epocas", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu",
                        help="cpu, cuda ou mps")
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()
    destino = args.saida or pasta_resultados("04_utilidade") / f"acuracia_s{args.seed}_e{args.epocas}.csv"
    main(args.epocas, args.seed, args.device, destino)
