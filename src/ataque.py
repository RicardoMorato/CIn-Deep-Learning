import breaching
import numpy as np
import torch
from omegaconf import DictConfig

from config import CIFAR_MEAN, CIFAR_STD, N_CLASSES, TAMANHO_IMAGEM

CPU = dict(device=torch.device("cpu"), dtype=torch.float)
TV_DOS_AUTORES = 0.2


def _metadados() -> DictConfig:
    # O breaching precisa saber o formato e a normalização dos dados para montar a
    # imagem inicial e os limites da otimização.
    return DictConfig(
        {
            "modality": "vision",
            "task": "classification",
            "size": 50_000,
            "classes": N_CLASSES,
            "shape": [3, TAMANHO_IMAGEM, TAMANHO_IMAGEM],
            "normalize": True,
            "mean": list(CIFAR_MEAN),
            "std": list(CIFAR_STD),
        }
    )


def atacar(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    iteracoes: int,
    tv: float = TV_DOS_AUTORES,
    setup: dict = CPU,
) -> torch.Tensor:
    """Reconstrói `x` a partir do gradiente de um passo de treino, com o ataque de Geiping et al.

    O atacante recebe os pesos, o gradiente e o rótulo `y`. `tv` é o peso da variação
    total; com 0, o ataque usa apenas o gradiente.
    """
    cfg = breaching.get_attack_config("invertinggradients")
    cfg.optim.max_iterations = iteracoes
    cfg.optim.callback = max(iteracoes // 2, 1)
    cfg.regularization.total_variation.scale = tv

    loss_fn = torch.nn.CrossEntropyLoss()
    attacker = breaching.attacks.prepare_attack(model, loss_fn, cfg, setup)

    payload = dict(
        parameters=[p.detach() for p in model.parameters()],
        buffers=[b.detach() for b in model.buffers()],
        metadata=_metadados(),
    )
    gradiente = torch.autograd.grad(loss_fn(model(x), y), model.parameters())
    compartilhado = dict(
        gradients=[g.detach() for g in gradiente],
        buffers=None,
        metadata=dict(num_data_points=1, labels=y, local_hyperparams=None),
    )
    reconstruido, _ = attacker.reconstruct([payload], [compartilhado], {}, dryrun=False)
    return reconstruido["data"].detach()


def erro_por_pixel(x_rec: torch.Tensor, x_true: torch.Tensor) -> np.ndarray:
    """Erro absoluto médio entre os canais, em [H, W], na escala [0, 1] da imagem."""
    std = torch.as_tensor(CIFAR_STD).view(1, 3, 1, 1)
    return ((x_rec - x_true) * std).abs().mean(dim=1)[0].cpu().numpy()
