import numpy as np
import torch
import torch.nn as nn

from architectures import ConvStack
from config import N_CLASSES, TAMANHO_IMAGEM
from receptive_field import LayerSpec, Posicao, receptive_mask


def derivada_projetada(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """|d(v . g)/dx| por pixel, para o gradiente g dos parâmetros e um v normal aleatório.

    Fora do cone, todas as parcelas de v . g têm derivada zero em relação ao pixel, e o
    valor é exatamente 0. Dentro dele, só seria 0 se v caísse num hiperplano, o que tem
    probabilidade zero. Devolve o máximo sobre os canais, em [H, W].
    """
    params = [p for p in model.parameters() if p.requires_grad]
    xv = x.clone().requires_grad_(True)
    loss = nn.functional.cross_entropy(model(xv), y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    flat = torch.cat([g.reshape(-1) for g in grads])
    (dx,) = torch.autograd.grad((flat * torch.randn_like(flat)).sum(), xv)
    return dx.abs().amax(dim=(0, 1))


def medir_suporte(
    spec: list[LayerSpec],
    readout: str = "point",
    norm: str = "none",
    position: Posicao | None = None,
    n_seeds: int = 3,
    n_projecoes: int = 4,
    in_size: int = TAMANHO_IMAGEM,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compara os pixels que afetam o gradiente com o cone previsto.

    Um pixel conta como exposto se a derivada projetada não for zero em alguma das
    `n_seeds` inicializações e `n_projecoes` projeções. Devolve as máscaras medida e
    prevista e o número de parâmetros da rede.
    """
    medido = torch.zeros(in_size, in_size, dtype=torch.bool)
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        model = ConvStack(spec, in_size=in_size, readout=readout, position=position, norm=norm)
        # Em modo de avaliação o BatchNorm usa estatísticas fixas e não mistura as
        # posições; o efeito sobre o cone só aparece em modo de treino.
        model.train(norm == "batch")
        x = torch.randn(1, 3, in_size, in_size)
        y = torch.randint(0, N_CLASSES, (1,))
        for _ in range(n_projecoes):
            medido |= derivada_projetada(model, x, y) > 0

    previsto = np.array(receptive_mask(spec, in_size, readout=readout, position=position), dtype=bool)
    return medido.numpy(), previsto, model.n_parameters()
