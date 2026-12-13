import torch
import torch.nn as nn

from config import LARGURA, N_CLASSES, TAMANHO_IMAGEM
from receptive_field import LayerSpec, Posicao, output_size

NORMALIZACOES = ("none", "batch", "group", "instance", "layer_chw", "layer_c")


class ChannelLayerNorm(nn.Module):
    """LayerNorm sobre os canais de cada posição, como no ConvNeXt.

    Não calcula estatísticas sobre altura e largura, então preserva o cone.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


def make_norm(kind: str, channels: int, spatial: int) -> nn.Module | None:
    """Camada de normalização pelo nome (ver `NORMALIZACOES`); None para "none"."""
    if kind == "none":
        return None
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "group":
        return nn.GroupNorm(4, channels)
    if kind == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if kind == "layer_chw":
        return nn.LayerNorm([channels, spatial, spatial])
    if kind == "layer_c":
        return ChannelLayerNorm(channels)
    raise ValueError(f"normalização desconhecida: {kind}")


class ConvStack(nn.Module):
    """Pilha de convoluções com ReLU e uma camada linear sobre a posição lida.

    A rede é montada a partir da mesma `spec` usada no cálculo do cone.
    """

    def __init__(
        self,
        spec: list[LayerSpec],
        in_size: int = TAMANHO_IMAGEM,
        in_channels: int = 3,
        width: int = LARGURA,
        n_classes: int = N_CLASSES,
        readout: str = "point",
        position: Posicao | None = None,
        norm: str = "none",
    ):
        super().__init__()
        if readout not in ("point", "gap"):
            raise ValueError(f"leitura desconhecida: {readout}")
        self.spec = spec
        self.readout = readout
        self.out_size = output_size(in_size, spec)
        self.position = position or (self.out_size // 2, self.out_size // 2)

        layers: list[nn.Module] = []
        channels, spatial = in_channels, in_size
        for layer in spec:
            layers.append(
                nn.Conv2d(channels, width, layer.k, stride=layer.s, padding=layer.p, dilation=layer.d)
            )
            spatial = output_size(spatial, [layer])
            norm_layer = make_norm(norm, width, spatial)
            if norm_layer is not None:
                layers.append(norm_layer)
            layers.append(nn.ReLU())
            channels = width

        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(width, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        if self.readout == "point":
            row, col = self.position
            return self.head(h[:, :, row, col])
        return self.head(h.mean(dim=(2, 3)))

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def chain(depth: int, k: int = 3, s: int = 1, p: int = 1, d: int = 1) -> list[LayerSpec]:
    """`depth` camadas iguais."""
    return [LayerSpec(k=k, s=s, p=p, d=d) for _ in range(depth)]


def dilated_chain(depth: int, dilation: int, k: int = 3) -> list[LayerSpec]:
    """`depth` camadas dilatadas que mantêm o tamanho da imagem.

    O número de parâmetros não depende da dilatação, o que permite comparar cones
    diferentes com a mesma capacidade.
    """
    if k % 2 == 0:
        raise ValueError("filtro de tamanho par não mantém o tamanho da imagem")
    return [LayerSpec(k=k, s=1, p=dilation * (k - 1) // 2, d=dilation) for _ in range(depth)]
