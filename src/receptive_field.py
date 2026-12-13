from dataclasses import dataclass

Posicao = tuple[int, int]


@dataclass(frozen=True)
class LayerSpec:
    """Geometria de uma camada convolucional: filtro, passo, preenchimento e dilatação."""

    k: int = 3
    s: int = 1
    p: int = 1
    d: int = 1

    @property
    def effective_k(self) -> int:
        return (self.k - 1) * self.d + 1


def output_size(in_size: int, spec: list[LayerSpec]) -> int:
    """Lado da saída da pilha para uma entrada quadrada de lado `in_size`."""
    size = in_size
    for layer in spec:
        size = (size + 2 * layer.p - layer.effective_k) // layer.s + 1
        if size <= 0:
            raise ValueError(f"pilha degenerada: tamanho {size} após {layer}")
    return size


def reverse_set(indices: set[int], layer: LayerSpec) -> set[int]:
    """Índices de entrada lidos pelas saídas `indices` de uma camada.

    A saída `o` lê as entradas `o*s - p + j*d`, com `j` de 0 a `k-1`. Os índices podem
    cair fora da imagem (preenchimento); o recorte é feito só no fim.
    """
    return {o * layer.s - layer.p + j * layer.d for o in indices for j in range(layer.k)}


def receptive_set(out_indices: set[int], spec: list[LayerSpec], in_size: int) -> set[int]:
    """Índices de entrada, em uma dimensão, que alcançam as saídas `out_indices`."""
    indices = set(out_indices)
    for layer in reversed(spec):
        indices = reverse_set(indices, layer)
    return {i for i in indices if 0 <= i < in_size}


def receptive_mask(
    spec: list[LayerSpec],
    in_size: int,
    readout: str = "point",
    position: Posicao | None = None,
) -> list[list[bool]]:
    """Máscara do cone: os pixels de entrada dos quais o gradiente pode depender.

    `readout="point"` lê uma única posição da saída (o centro, se `position` for None);
    `readout="gap"` lê a média de todas as posições.
    """
    out_size = output_size(in_size, spec)

    if readout == "gap":
        linhas = colunas = receptive_set(set(range(out_size)), spec, in_size)
    elif readout == "point":
        row, col = position if position is not None else (out_size // 2, out_size // 2)
        if not (0 <= row < out_size and 0 <= col < out_size):
            raise ValueError(f"posição {(row, col)} fora da saída {out_size}x{out_size}")
        linhas = receptive_set({row}, spec, in_size)
        colunas = receptive_set({col}, spec, in_size)
    else:
        raise ValueError(f"leitura desconhecida: {readout}")

    # Filtros quadrados: o cone em 2D é o produto das linhas pelas colunas alcançadas.
    return [[i in linhas and j in colunas for j in range(in_size)] for i in range(in_size)]


def receptive_span(
    spec: list[LayerSpec],
    in_size: int,
    readout: str = "point",
    position: Posicao | None = None,
) -> int:
    """Extensão do cone em uma dimensão, do primeiro ao último pixel alcançado.

    Com dilatação, o cone é uma grade e a extensão é maior que a raiz da contagem.
    """
    mascara = receptive_mask(spec, in_size, readout=readout, position=position)
    linhas = [i for i, linha in enumerate(mascara) if any(linha)]
    return linhas[-1] - linhas[0] + 1 if linhas else 0


def mask_size(mask: list[list[bool]]) -> int:
    return sum(sum(row) for row in mask)
