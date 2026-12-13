# Campo receptivo e privacidade em inversao de gradiente

Projeto da disciplina de Deep Learning, CIn-UFPE, 2026.2. Prof. Cleber Zanchettin.

**Aluno:** Ricardo Morato Rocha (rmr@cin.ufpe.br)

Hipotese: o campo receptivo reverso do ponto de leitura que alimenta a perda determina
exatamente quais pixels sao recuperaveis a partir do gradiente compartilhado no
aprendizado federado. Cenario de ameaca: FedSGD, o mesmo do artigo base.

- Artigo base: Geiping et al., *Inverting Gradients*, NeurIPS 2020, arXiv:2003.14053
- Codigo base: https://github.com/JonasGeiping/breaching

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

git clone https://github.com/JonasGeiping/breaching vendor/breaching
pip install -e vendor/breaching
```

O clone fica em `vendor/`, ignorado pelo git. Nao clone na raiz do projeto: uma pasta
`breaching/` ali e importada como pacote vazio no lugar do framework.

### Certificados

Em alguns ambientes macOS o Python nao encontra o bundle de CAs do sistema, e todo
download (dataset, pesos do LPIPS) falha com `CERTIFICATE_VERIFY_FAILED`. A correcao e
apontar o Python para o bundle do `certifi`:

```bash
export SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"
```

### CIFAR-10

O `breaching` espera o dataset em `~/data`. Se o download automatico falhar, baixe a mao.
Atencao: `www.cs.toronto.edu` redireciona para `cave.cs.toronto.edu`, entao `curl` precisa
de `-L`, ou salva a pagina de redirecionamento como se fosse o arquivo.

```bash
mkdir -p ~/data && cd ~/data
curl -sSL -o cifar-10-python.tar.gz https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz
md5 cifar-10-python.tar.gz   # c58f30108f718f92721af3b95e74349a
tar xzf cifar-10-python.tar.gz
```

## Do codigo ao relatorio final

Cada figura e tabela do relatorio final (`../entrega_final/relatorio.tex`) sai de um
script deste repositorio. As figuras sao geradas em ingles, na largura em que entram no
relatorio.

| No relatorio | Script | Resultado lido |
|---|---|---|
| Fig. 1, esquema do cone | `experiments/01_suporte_gradiente/esquema.py` | nenhum |
| Fig. 3 e 4, mascaras e dilatacao; Tabela II | `experiments/01_suporte_gradiente/run.py` e `generate_figures.py` | `results/01_suporte_gradiente/*.csv` |
| Margem do teste exato (0,0 fora; 1,4e-7 dentro) | `experiments/01_suporte_gradiente/verifica_margem.py` | nenhum |
| Fig. 2 e Tabela I, replicacao | `experiments/02_baseline/run.py` e `generate_figures.py` | `results/02_baseline/*.json` |
| Fig. 5, qualitativa | `experiments/03_confronto/qualitativo.py` e `figura_qualitativa.py` | `results/03_confronto/qualitativo.npz` |
| Fig. 6 e 7, histograma e erros dentro e fora do cone | `experiments/03_confronto/run.py --amostras 16` e `analise.py 16` | `results/03_confronto/confronto_it8000_n16.json` |
| Tabela III, chute trivial | `experiments/03_confronto/chute_trivial.py 16` | `results/03_confronto/chute_trivial_n16.csv` |
| Fig. 8, acuracia | `experiments/04_utilidade/run.py --seed S --epocas 10 --device mps` e `generate_figures.py 10` | `results/04_utilidade/acuracia_s{0,1,2}_e10.csv` |

## Organizacao do codigo

`src/` guarda o que os experimentos compartilham:

| Modulo | Conteudo |
|---|---|
| `receptive_field.py` | calculo exato do cone a partir das camadas (`receptive_mask`, `receptive_span`) |
| `architectures.py` | `ConvStack`, as normalizacoes testadas e as pilhas `chain` e `dilated_chain` |
| `suporte.py` | teste exato de quais pixels afetam o gradiente (`medir_suporte`) |
| `ataque.py` | ataque de Geiping et al. via `breaching` e erro por pixel |
| `cifar.py` | carregamento do CIFAR-10 e conversao para a escala [0, 1] |
| `config.py` | caminhos e constantes; `CIFAR_DIR` muda a pasta do dataset |
| `estilo.py` | paleta, tamanhos e gravacao das figuras |

Cada pasta em `experiments/` tem um `run.py`, que gera os resultados, e scripts que so
leem esses resultados para montar figuras e tabelas. Os `run.py` aceitam `--help`.

## Experimentos

### 01: suporte do gradiente (CPU, cerca de 2 min)

```bash
python experiments/01_suporte_gradiente/run.py
python experiments/01_suporte_gradiente/verifica_margem.py
python experiments/01_suporte_gradiente/generate_figures.py
```

Compara, pixel a pixel, os pixels que afetam o gradiente com o cone previsto, sem treinar
e sem atacar.

### 02: replicacao do baseline (CPU, cerca de 45 min por corrida)

```bash
python experiments/02_baseline/run.py --modelo ConvNet --imagens results/02_baseline/bn_u1.png \
    --saida results/02_baseline/bn_24000_u1.json
python experiments/02_baseline/run.py --modelo ConvNetSmall --user-idx 2 \
    --imagens results/02_baseline/nobn_u2.png --saida results/02_baseline/nobn_24000_u2.json
```

Caso CIFAR-10 de imagem unica do `breaching`, com a configuracao dos autores (24.000
iteracoes). `ConvNetSmall` e a mesma rede sem BatchNorm; `--ataque modern` troca a
configuracao do ataque.

### 03: confronto entre o cone e o ataque real (CPU, cerca de 14 h)

```bash
python experiments/03_confronto/run.py            # 16 imagens, d = 1, 2, 4, 8.000 iteracoes
python experiments/03_confronto/analise.py 16     # limiar, Fig. 6 e 7
python experiments/03_confronto/chute_trivial.py 16
python experiments/03_confronto/qualitativo.py && python experiments/03_confronto/figura_qualitativa.py
```

### 04: acuracia (GPU de Mac, cerca de 1 h 40 por semente)

```bash
for s in 0 1 2; do python experiments/04_utilidade/run.py --seed $s --epocas 10; done
python experiments/04_utilidade/generate_figures.py 10
```

## O que ja esta estabelecido

**A predicao geometrica e exata.** Leitura pontual, pilha convolucional pura, 6
profundidades, 3 sementes: o conjunto medido coincide pixel a pixel com o predito, com
zero vazamento fora do cone. O campo receptivo segue `(2L + 1)^2` para kernel 3 com passo
1, como a aritmetica preve.

**A leitura e o eixo mais barato e mais forte.** Profundidade 8, 16858 parametros em
todos os casos, muda so qual posicao da saida alimenta a perda:

| posicao lida | parametros | pixels expostos |
|---|---|---|
| canto (0,0) | 16858 | 81 |
| (1,1) | 16858 | 100 |
| (3,3) | 16858 | 144 |
| centro (16,16) | 16858 | 289 |

Nenhum peso a mais, uma linha de codigo de diferenca, e a superficie de ataque varia
3,6 vezes. E o analogo classico direto do par `Z0` contra `Z7` do lado quantico.

**O average pooling global e o controle negativo, e ele confirma.** Ler a media de todas
as posicoes leva o campo receptivo aos 1024 pixels da imagem em qualquer profundidade. A
protecao desaparece por completo, como a teoria exige.

**Quase toda normalizacao usual destroi a cota.** Profundidade 8, leitura pontual, cone
geometrico de 289 pixels:

| normalizacao | reduz sobre | parametros | pixels medidos | fora do cone | preserva |
|---|---|---|---|---|---|
| nenhuma | --- | 16858 | 289 | 0 | sim |
| BatchNorm2d | N, H, W | 17114 | 1024 | 735 | nao |
| GroupNorm | C/g, H, W | 17114 | 1024 | 735 | nao |
| InstanceNorm2d | H, W | 17114 | 1024 | 735 | nao |
| LayerNorm (C,H,W) | C, H, W | 279002 | 1024 | 735 | nao |
| LayerNorm so nos canais | C | 17114 | 289 | 0 | **sim** |

O criterio e mecanico e dispensa experimento novo: **se a normalizacao reduz sobre H ou
W, ela acopla todas as posicoes e a cota morre.** Quatro das cinco normalizacoes padrao
do PyTorch reduzem. A unica que sobrevive e a normalizacao por posicao, apenas sobre os
canais, que e a usada pelo ConvNeXt e esta implementada aqui como `ChannelLayerNorm`.

Isso e maior que este projeto. BatchNorm esta em praticamente toda CNN treinada desde
2015, inclusive nos ResNets que o `breaching` usa por padrao, o que significa que a
linha de base do artigo base e exatamente o regime em que a cota nao vale.

**Dilatacao separa extensao de exposicao, e isso e o achado mais util ate aqui.** A
dilatacao e o unico eixo que move o cone sem tocar em nenhum peso. Profundidade 4,
leitura pontual, 7578 parametros em todas as linhas:

| dilatacao | parametros | extensao do cone | pixels expostos |
|---|---|---|---|
| 1 | 7578 | 9 | 81 |
| 2 | 7578 | 17 | 81 |
| 3 | 7578 | 25 | 81 |
| 4 | 7578 | 29 | 64 |

A extensao mais que triplica e a contagem de pixels expostos nao se move. O motivo e que
um kernel dilatado le posicoes espacadas, e a composicao de camadas dilatadas produz uma
**sub-rede**, nao um bloco contiguo: o modelo enxerga longe sem expor o que ha no meio.

> **Correcao.** Uma versao anterior deste README concluia daqui que "alcance deixa de
> custar superficie de ataque", e isso esta **errado**. O experimento 03 refuta. A
> afirmacao sobre o canal do gradiente continua exata, mas a conclusao de privacidade nao
> segue: contra um atacante com prior de suavidade a sub-rede e o **pior** caso, porque
> cada pixel escondido fica vizinho de um exposto e a interpolacao preenche as lacunas.
> Ver a secao do experimento 03.

**Correcao de metodo.** A primeira versao do preditor compunha **intervalos** e errou 3
de 4 casos dilatados, prevendo 289 onde o medido era 81. A cota continuava valida, pois o
suporte verdadeiro estava contido na predicao e o vazamento fora dela era zero, mas era
frouxa: com `d = 2` o bloco teria 17 x 17 = 289 pixels, contra 81 na grade real. A versao por **conjuntos** de indices e exata,
4/4. O erro so apareceu porque a dilatacao entrou na varredura: em pilhas com `d = 1` as
duas versoes coincidem.

**O ataque real confirma a cota, e o prior do atacante a contorna.** O experimento 03 roda
o ataque de inversao contra estas arquiteturas e classifica o erro por pixel em dentro e
fora do cone. Quatro amostras do CIFAR-10, 8.000 iteracoes, tres dilatacoes.

Sem regularizacao, isto e medindo so o que o gradiente determina:

| dilatacao | erro dentro | erro fora | razao |
|---|---|---|---|
| 1 | 0,0278 | 0,2537 | 9x |
| 2 | 0,0147 | 0,2542 | 17x |
| 4 | 0,0036 | 0,2518 | **71x** |

O erro fora fica **constante em torno de 0,25** nas tres configuracoes, que e o nivel de
quem esta chutando. Nenhum pixel fora do cone tem erro abaixo da mediana de dentro. Com
limiar calibrado pelo vale do histograma (0,0885), o cone classifica os pixels com
**14,3% de erro total**.

Com a regularizacao dos autores (variacao total em 0,2), tudo muda:

| dilatacao | erro dentro | erro fora | razao |
|---|---|---|---|
| 1 | 0,0661 | 0,1668 | 3x |
| 2 | 0,0990 | 0,1707 | 2x |
| 4 | 0,1027 | 0,1535 | **1x** |

A razao **cai** com a dilatacao, em vez de subir, e o erro de classificacao vai a 73,2%,
ou seja o cone deixa de predizer o que foi recuperado. A explicacao e geometrica: o prior
de suavidade interpola a partir dos vizinhos, e numa sub-rede de espacamento `d` todo
pixel escondido tem vizinho exposto. Quanto mais esparso o cone, mais facil preencher.

> **Correcao (05/11).** A leitura acima esta errada, e o paragrafo que a
> sustentava foi removido. A queda do erro fora do cone com o regularizador nao e
> informacao recuperada: comparado a um chute que nao usa o gradiente (a cor media da
> propria imagem), o ataque com regularizador erra **mais** fora do cone, alem da
> extensao do cone, em todas as dilatacoes (`experiments/03_confronto/chute_trivial.py`).
> A queda vem de duas coisas: o regularizador degrada o que esta dentro do cone (erro
> sobe de 0,066 para 0,103 entre d = 1 e d = 4) e troca o ruido inicial de fora por um
> tom liso, que erra menos so por estar perto da media. A unica recuperacao real e entre
> os pontos de uma grade pouco espacada: com d = 2, erro 0,115 contra 0,143 do chute. Com
> d = 4 a distancia ja e grande demais. Tambem por isso a explicacao "quanto mais esparso
> o cone, mais facil preencher" esta invertida: quanto mais esparso, mais dificil.

**Confronto com 16 imagens (25/11).** Refeito com 16 amostras (`run.py --amostras 16`,
resultados com sufixo `_n16`), duas conclusoes tiradas das 4 amostras nao se sustentam:

- a separacao sem regularizador **nao** cresce de 9x para 71x com a dilatacao. As medianas
  sao 18x, 19x e 27x, com variacao enorme entre imagens (quartis de 12x a 37x, 13x a 349x,
  15x a 69x). O 71x era efeito de amostra pequena;
- com d = 4, os pixels entre os pontos da grade **sao** estimados por interpolacao (erro
  0,139 contra 0,168 do chute), como com d = 2 (0,119 contra 0,149).

Confirmado: erro fora do cone constante em 0,25 sem regularizador; erro de classificacao do
cone de 12,1% sem e 75,4% com regularizador; alem da extensao do cone o ataque com
regularizador erra mais que o chute trivial em todas as dilatacoes. Consequencia de projeto:
o que protege contra o atacante com prior e ficar **alem da extensao** do cone, e a
dilatacao larga, que estende o cone por quase toda a imagem, e a configuracao menos
protetora contra ele, apesar de expor menos pixels no gradiente.

## Acuracia com tres sementes (12/12)

Com 3 sementes e 10 epocas (MPS), uma conclusao do draft caiu e outra ganhou forma:

- A normalizacao sobre os canais recupera dois tercos do ganho do BatchNorm (48,8 +- 0,3
  contra 50,8 +- 0,3, partindo de 45,0 +- 2,1 sem normalizacao), e nao um terco, como
  dizia o draft com uma semente e 5 epocas.
- A acuracia acompanha a extensao do cone, e nao a contagem de pixels: d=1, 2 e 4 dao
  36,4, 46,6 e 50,0 com extensoes 9, 17 e 29; a rede de 8 camadas sem normalizacao, com
  extensao 17, da 45,0. A extensao e a mesma grandeza que o atacante com prior explora.
- Media global: 52,8 +- 0,5.

## Pendente

- Ataques que estimam as estatisticas do BatchNorm, contra o caso com BatchNorm, para
  testar se a dificuldade que ela impoe e so de custo.
- Confronto em CIFAR-100 e em subconjunto do ImageNet, e com redes treinadas.
- Acuracia com redes maiores e em tarefas de predicao densa, em que uma leitura local e
  natural.
