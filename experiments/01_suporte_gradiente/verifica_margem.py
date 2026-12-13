import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from architectures import ConvStack, chain, dilated_chain  # noqa: E402
from config import N_CLASSES, TAMANHO_IMAGEM  # noqa: E402
from receptive_field import receptive_mask  # noqa: E402
from suporte import derivada_projetada  # noqa: E402

N_SEEDS = 3
N_PROJECOES = 4


def configuracoes() -> list:
    """As 13 configurações sem normalização do experimento 01."""
    casos = [(chain(L), None) for L in (1, 2, 3, 4, 6, 8)]
    casos += [(chain(8), pos) for pos in ((0, 0), (1, 1), (3, 3))]
    casos += [(dilated_chain(4, d), None) for d in (1, 2, 3, 4)]
    return casos


def main() -> None:
    """Mostra que o limiar do experimento 01 é irrelevante: fora do cone tudo é 0,0."""
    maior_fora, menor_dentro, projecoes = 0.0, float("inf"), 0
    casos = configuracoes()
    for spec, pos in casos:
        cone = torch.tensor(receptive_mask(spec, TAMANHO_IMAGEM, position=pos))
        for seed in range(N_SEEDS):
            torch.manual_seed(seed)
            model = ConvStack(spec, position=pos)
            x = torch.randn(1, 3, TAMANHO_IMAGEM, TAMANHO_IMAGEM)
            y = torch.randint(0, N_CLASSES, (1,))
            for _ in range(N_PROJECOES):
                valores = derivada_projetada(model, x, y)
                if (~cone).any():
                    maior_fora = max(maior_fora, valores[~cone].max().item())
                menor_dentro = min(menor_dentro, valores[cone].min().item())
                projecoes += 1

    print(f"{len(casos)} configurações, {projecoes} projeções")
    print(f"maior valor fora do cone: {maior_fora}")
    print(f"menor valor dentro do cone: {menor_dentro:.2e}")


if __name__ == "__main__":
    main()
