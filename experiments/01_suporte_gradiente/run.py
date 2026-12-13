import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from architectures import NORMALIZACOES, chain, dilated_chain  # noqa: E402
from config import TAMANHO_IMAGEM, pasta_resultados  # noqa: E402
from receptive_field import output_size, receptive_span  # noqa: E402
from suporte import medir_suporte  # noqa: E402

PROFUNDIDADES = (1, 2, 3, 4, 6, 8)
DILATACOES = (1, 2, 3, 4)
PROFUNDIDADE_FIXA = 8  # varreduras de leitura e de normalização
PROFUNDIDADE_DILATADA = 4


def comparar(spec, **kwargs) -> dict:
    """Mede o suporte e resume a comparação com o cone em colunas do CSV."""
    medido, previsto, parametros = medir_suporte(spec, **kwargs)
    return {
        "parametros": parametros,
        "pixels_preditos": int(previsto.sum()),
        "pixels_medidos": int(medido.sum()),
        "vazamento_fora_do_cone": int((medido & ~previsto).sum()),
        "predicao_exata": bool((medido == previsto).all()),
    }


def varrer_profundidade() -> list[dict]:
    linhas = []
    for readout in ("point", "gap"):
        for depth in PROFUNDIDADES:
            linha = {"profundidade": depth, "leitura": readout, "norm": "none"}
            linha |= comparar(chain(depth), readout=readout)
            linha["pixels_totais"] = TAMANHO_IMAGEM**2
            linhas.append(linha)
    return linhas


def varrer_normalizacao() -> list[dict]:
    linhas = []
    for norm in NORMALIZACOES:
        linha = {"profundidade": PROFUNDIDADE_FIXA, "leitura": "point", "norm": norm}
        linha |= comparar(chain(PROFUNDIDADE_FIXA), norm=norm)
        linha["pixels_totais"] = TAMANHO_IMAGEM**2
        # sem normalização a previsão é exata; a pergunta é se cada camada a mantém
        linha["preserva_cota"] = linha["predicao_exata"]
        linhas.append(linha)
    return linhas


def varrer_posicao() -> list[dict]:
    """Mesma rede e mesmos parâmetros; muda só a posição da saída lida pela perda."""
    spec = chain(PROFUNDIDADE_FIXA)
    centro = output_size(TAMANHO_IMAGEM, spec) // 2
    linhas = []
    for position in [(0, 0), (1, 1), (3, 3), (centro, centro)]:
        linha = {"posicao": f"{position[0]},{position[1]}"}
        linha |= comparar(spec, position=position)
        del linha["vazamento_fora_do_cone"]
        linhas.append(linha)
    return linhas


def varrer_dilatacao() -> list[dict]:
    """Rede de 4 camadas com dilatação crescente e o mesmo número de parâmetros."""
    linhas = []
    for d in DILATACOES:
        spec = dilated_chain(PROFUNDIDADE_DILATADA, d)
        linha = {"dilatacao": d}
        linha |= comparar(spec)
        linha["extensao"] = receptive_span(spec, TAMANHO_IMAGEM)
        linhas.append(linha)
    return linhas


def gravar(linhas: list[dict], destino: Path, colunas: list[str]) -> None:
    with destino.open("w", newline="") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)
    print(f"\n{destino.name}")
    for linha in linhas:
        print("  " + "  ".join(f"{c}={linha[c]}" for c in colunas))


def main() -> None:
    pasta = pasta_resultados("01_suporte_gradiente")
    base = ["parametros", "pixels_preditos", "pixels_medidos", "pixels_totais",
            "vazamento_fora_do_cone", "predicao_exata"]
    gravar(varrer_profundidade(), pasta / "suporte.csv", ["profundidade", "leitura", "norm", *base])
    gravar(varrer_normalizacao(), pasta / "normalizacao.csv",
           ["profundidade", "leitura", "norm", *base, "preserva_cota"])
    gravar(varrer_posicao(), pasta / "leitura.csv",
           ["posicao", "parametros", "pixels_preditos", "pixels_medidos", "predicao_exata"])
    gravar(varrer_dilatacao(), pasta / "dilatacao.csv",
           ["dilatacao", "parametros", "extensao", "pixels_preditos", "pixels_medidos",
            "vazamento_fora_do_cone", "predicao_exata"])


if __name__ == "__main__":
    main()
