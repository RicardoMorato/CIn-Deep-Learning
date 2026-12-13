import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "results"

# O CIFAR-10 é lido em formato do torchvision; ver o README para o download.
DADOS = Path(os.environ.get("CIFAR_DIR", Path.home() / "data"))

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

TAMANHO_IMAGEM = 32
LARGURA = 16  # canais por camada em todas as redes do estudo
N_CLASSES = 10


def pasta_resultados(experimento: str) -> Path:
    """Pasta de resultados de um experimento, criada se ainda não existir."""
    pasta = RESULTADOS / experimento
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta
