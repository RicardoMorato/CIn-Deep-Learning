# Receptive Fields and Privacy

Code for the final project of the Deep Learning course at CIn-UFPE (2026.2, Prof. Cleber Zanchettin), by Ricardo Morato Rocha. The report is in [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf).

In federated learning, clients share gradients instead of images, and gradient inversion attacks can reconstruct the images from them. This project shows that, in a convolutional network whose loss reads a single output position, the gradient depends only on the pixels inside the receptive field of that position, which the report calls the cone. Pixels outside the cone cannot be recovered by any attacker, and the cone can be computed from the layer description before training.

The attack is the one from Geiping et al., _Inverting Gradients_ (NeurIPS 2020, arXiv:2003.14053), run through the authors' framework, [`breaching`](https://github.com/JonasGeiping/breaching). The setting is the same as in the paper: an honest-but-curious server receives the gradient of one training step on a single image.

## Results

The numbers below are the ones in the report.

- The predicted cone matched the pixels that affect the gradient in all 13 configurations without normalization. Outside the cone the measured derivative was exactly 0.0; inside, the smallest value was 1.4e-7.
- With 8 layers and the same 16,858 parameters, reading the corner of the output exposes 81 pixels and reading the center exposes 289.
- BatchNorm, GroupNorm, InstanceNorm and LayerNorm over (C, H, W) make all 1024 pixels affect the gradient. LayerNorm over the channels of each position, as in ConvNeXt, keeps the cone.
- With BatchNorm, the replication of the attack failed (PSNR 13.75 dB, against 12.35 dB for a constant image). Without it, three images reached 20.05 ± 2.26 dB.
- On 16 images, without the attacker's smoothness prior, the error outside the cone stayed at the level of the initial noise (0.25) and the error inside was 0.009 to 0.013. With the prior, the attack did no better than a mean-color guess beyond the span of the cone, but interpolated the pixels between the points of a dilated cone.
- Test accuracy over 3 seeds: channel-only normalization reached 48.8%, against 50.8% with BatchNorm and 45.0% with no normalization. With dilation 1, 2 and 4 and the same parameters, the 4-layer network reached 36.4%, 46.6% and 50.0%, following the span of the cone (9, 17 and 29 pixels).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

git clone https://github.com/JonasGeiping/breaching vendor/breaching
pip install -e vendor/breaching
```

CIFAR-10 is read from `~/data` (set `CIFAR_DIR` to change it):

```bash
mkdir -p ~/data && cd ~/data
curl -sSL -o cifar-10-python.tar.gz https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz
tar xzf cifar-10-python.tar.gz
```

## Code

| Module | Contents |
| --- | --- |
| `src/receptive_field.py` | the cone, computed from the layers (`receptive_mask`, `receptive_span`) |
| `src/architectures.py` | `ConvStack`, the normalizations tested, `chain` and `dilated_chain` |
| `src/suporte.py` | which pixels affect the gradient (`medir_suporte`) |
| `src/ataque.py` | the attack, through `breaching`, and the error per pixel |
| `src/cifar.py` | CIFAR-10 loading |
| `src/config.py` | paths and constants |
| `src/estilo.py` | figure style |

Each folder in `experiments/` has a `run.py` that writes to `results/`, plus scripts that read those results and draw the figures. All results are already in `results/`, so the figures can be redrawn without rerunning anything.

## Reproducing the report

| Report | Scripts | Results |
| --- | --- | --- |
| Fig. 1 | `01_suporte_gradiente/esquema.py` | |
| Fig. 2, Table I | `02_baseline/run.py`, `generate_figures.py` | `02_baseline/*.json` |
| Figs. 3 and 4, Table II | `01_suporte_gradiente/run.py`, `generate_figures.py` | `01_suporte_gradiente/*.csv` |
| Test margin (0.0 and 1.4e-7) | `01_suporte_gradiente/verifica_margem.py` | |
| Fig. 5 | `03_confronto/qualitativo.py`, `figura_qualitativa.py` | `03_confronto/qualitativo.npz` |
| Figs. 6 and 7 | `03_confronto/run.py`, `analise.py` | `03_confronto/confronto_it8000_n16.json` |
| Table III | `03_confronto/chute_trivial.py` | `03_confronto/chute_trivial_n16.csv` |
| Fig. 8 | `04_utilidade/run.py`, `generate_figures.py` | `04_utilidade/acuracia_s*_e10.csv` |

Scripts are under `experiments/` and results under `results/`.

```bash
# 01: measured and predicted cones, a few minutes on CPU
python experiments/01_suporte_gradiente/run.py
python experiments/01_suporte_gradiente/verifica_margem.py
python experiments/01_suporte_gradiente/generate_figures.py
python experiments/01_suporte_gradiente/esquema.py

# 02: replication, about 1 h per run on CPU (ConvNetSmall is ConvNet without BatchNorm)
python experiments/02_baseline/run.py --modelo ConvNet --imagens results/02_baseline/bn_u1.png \
    --saida results/02_baseline/bn_24000_u1.json
python experiments/02_baseline/generate_figures.py

# 03: attack against the cone, 16 images, about 14 h on CPU
python experiments/03_confronto/run.py
python experiments/03_confronto/chute_trivial.py
python experiments/03_confronto/analise.py
python experiments/03_confronto/qualitativo.py
python experiments/03_confronto/figura_qualitativa.py

# 04: accuracy, about 1 h 20 on an Apple GPU with the three seeds in parallel
for s in 0 1 2; do python experiments/04_utilidade/run.py --seed $s; done
python experiments/04_utilidade/generate_figures.py
```

## Troubleshooting

- `breaching` must stay in `vendor/`. A `breaching/` folder at the project root shadows the installed package.
- `CERTIFICATE_VERIFY_FAILED` on macOS: `export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"`
- SSIM comes out as NaN if `pytorch_wavelets` is missing.
