import argparse
import json
import sys
import time
from pathlib import Path

import breaching
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from config import pasta_resultados  # noqa: E402

ITERACOES_DOS_AUTORES = 24_000  # config/attack/invertinggradients.yaml do breaching


def salvar_par(original: torch.Tensor, reconstruido: torch.Tensor, cfg, destino: Path) -> None:
    """Original e reconstrução lado a lado, como PNG."""
    mean = torch.as_tensor(cfg.case.data.mean).view(1, 3, 1, 1)
    std = torch.as_tensor(cfg.case.data.std).view(1, 3, 1, 1)
    fig, axes = plt.subplots(1, 2, figsize=(4, 2.2))
    for ax, lote, titulo in zip(axes, (original, reconstruido), ("original", "reconstruída")):
        imagem = (lote.detach().cpu() * std + mean).clamp(0, 1)[0].permute(1, 2, 0).numpy()
        ax.imshow(imagem)
        ax.set_title(titulo, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)


def executar(
    iteracoes: int,
    user_idx: int = 1,
    seed: int = 0,
    modelo: str = "ConvNet",
    ataque: str = "invertinggradients",
    restarts: int = 1,
    imagem: Path | None = None,
) -> dict:
    """Roda o caso CIFAR-10 de imagem única do breaching e devolve as métricas oficiais.

    Só o número de iterações, o modelo e o ataque podem mudar; o resto é a configuração
    dos autores. `modelo="ConvNetSmall"` é a mesma rede sem BatchNorm.
    """
    cfg = breaching.get_config(overrides=["case=1_single_image_small", f"attack={ataque}"])
    cfg.case.model = modelo
    cfg.case.data.partition = "unique-class"
    cfg.case.user.user_idx = user_idx
    cfg.attack.restarts.num_trials = restarts
    cfg.attack.optim.max_iterations = iteracoes
    cfg.attack.optim.callback = max(iteracoes // 4, 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup = dict(device=device, dtype=getattr(torch, cfg.case.impl.dtype))

    torch.manual_seed(seed)
    user, server, _, _ = breaching.cases.construct_case(cfg.case, setup)
    attacker = breaching.attacks.prepare_attack(server.model, server.loss, cfg.attack, setup)
    payload = server.distribute_payload()
    compartilhado, verdadeiro = user.compute_local_updates(payload)

    inicio = time.time()
    reconstruido, _ = attacker.reconstruct([payload], [compartilhado], {}, dryrun=cfg.dryrun)
    duracao = time.time() - inicio

    metricas = breaching.analysis.report(
        reconstruido, verdadeiro, [payload], server.model,
        order_batch=True, compute_full_iip=False, cfg_case=cfg.case, setup=setup,
    )
    if imagem:
        salvar_par(verdadeiro["data"], reconstruido["data"], cfg, imagem)

    return {
        "dispositivo": str(device),
        "modelo": modelo,
        "ataque": ataque,
        "restarts": restarts,
        "dataset": cfg.case.data.name,
        "iteracoes": iteracoes,
        "iteracoes_referencia": ITERACOES_DOS_AUTORES,
        "user_idx": user_idx,
        "seed": seed,
        "segundos": round(duracao, 1),
        "segundos_por_iteracao": round(duracao / iteracoes, 4),
        "mse": float(metricas["mse"]),
        "psnr": float(metricas["psnr"]),
        # sem o pytorch_wavelets o breaching devolve SSIM NaN (ver requirements.txt)
        "ssim": float(metricas.get("ssim", float("nan"))),
        "lpips": float(metricas.get("lpips", float("nan"))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replicação do ataque do artigo base.")
    parser.add_argument("--iteracoes", type=int, default=ITERACOES_DOS_AUTORES)
    parser.add_argument("--user-idx", type=int, default=1, help="qual imagem do CIFAR-10 atacar")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--modelo", default="ConvNet", choices=["ConvNet", "ConvNetSmall"])
    parser.add_argument("--ataque", default="invertinggradients",
                        help="configuração de ataque do breaching, ex.: modern")
    parser.add_argument("--restarts", type=int, default=1)
    parser.add_argument("--saida", type=Path, help="JSON com as métricas")
    parser.add_argument("--imagens", type=Path, help="PNG com original e reconstrução")
    args = parser.parse_args()

    resultado = executar(args.iteracoes, args.user_idx, args.seed, args.modelo, args.ataque,
                         args.restarts, args.imagens)
    print(json.dumps(resultado, indent=2))

    destino = args.saida or pasta_resultados("02_baseline") / f"{args.modelo}_{args.iteracoes}_u{args.user_idx}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(resultado, indent=2))
    print(f"salvo em {destino}")


if __name__ == "__main__":
    main()
