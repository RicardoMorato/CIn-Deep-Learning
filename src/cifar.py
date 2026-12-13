import numpy as np
import torch
import torchvision

from config import CIFAR_MEAN, CIFAR_STD, DADOS


def _dataset(treino: bool) -> torchvision.datasets.CIFAR10:
    transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        ]
    )
    return torchvision.datasets.CIFAR10(str(DADOS), train=treino, download=False, transform=transform)


def amostras_de_teste(n: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Sorteia `n` imagens do conjunto de teste, cada uma como um lote de tamanho 1."""
    dataset = _dataset(treino=False)
    indices = np.random.default_rng(seed).choice(len(dataset), size=n, replace=False)
    return [(dataset[i][0][None], torch.as_tensor(dataset[i][1])[None]) for i in indices]


def carregador(treino: bool, tamanho_lote: int) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(_dataset(treino), batch_size=tamanho_lote, shuffle=treino)


def para_escala_original(x: torch.Tensor) -> torch.Tensor:
    """Desfaz a normalização por canal e devolve valores em [0, 1]."""
    mean = torch.as_tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.as_tensor(CIFAR_STD, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def para_imagem(x: torch.Tensor) -> np.ndarray:
    """Primeira imagem do lote em [H, W, 3], pronta para o `imshow`."""
    return para_escala_original(x.detach().cpu())[0].permute(1, 2, 0).numpy()
