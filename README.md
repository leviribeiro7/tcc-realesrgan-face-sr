# Super-Resolução Facial com Real-ESRGAN: Análise de Degradação e Escala de Dados

Repositório oficial de código, figuras, registros experimentais e auditoria estatística referente ao Trabalho de Conclusão de Curso (TCC) desenvolvido por **Levi Ribeiro Santiago de Mendonça** no Departamento de Computação (DCOMP) da Universidade Federal de Sergipe (UFS).

## Sobre o Projeto

Este trabalho investiga o comportamento da arquitetura **Real-ESRGAN** (gerador RRDBNet $2\times$ com 23 blocos RRDB e discriminador U-Net com Normalização Espectral — **21.080.068 parâmetros treináveis**) com inicialização aleatória de $G$ e $D$ (sem pesos pré-treinados de super-resolução e sem *priors* faciais externos) para super-resolução facial $2\times$ ($64\times64 \rightarrow 128\times128$ pixels) sobre o subconjunto **FFHQ Small** (3.143 imagens).

Sob particionamento determinístico (`SEED = 42`) e conjunto de teste cego fixo ($N = 300$), o protocolo experimental avalia:
1. **Severidade da degradação sintética sob volume constante (500 imagens):** contraste entre degradação leve (`E1`) e severa (`E2`).
2. **Escalonamento conjunto de dados e orçamento de otimização sob degradação severa:** progressão de 500 (`E2`, 1.350 passos) para 1.500 (`E3`, 4.000 passos) e 2.843 imagens (`E4`, 7.600 passos) em 50 épocas fixas.

---

## Matriz Experimental e Resultados no Teste Cego ($N = 300$)

| Exp. | Tag Git | Regime | Base (Treino / Val.) | Passos (50 ép.) | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | W&B Run ID |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bicúbica (Leve)** | — | Leve | — | — | $30{,}19 \pm 1{,}99$ | $0{,}9256 \pm 0{,}0216$ | $0{,}1274 \pm 0{,}0277$ | — |
| **E1** | `v1.0-E1` | Leve | 500 (425 / 75) | 1.350 | $27{,}27 \pm 1{,}46$ | $0{,}8887 \pm 0{,}0244$ | $\mathbf{0{,}0496 \pm 0{,}0167}$ | `m3s4eqb1` |
| **Bicúbica (Severa)** | — | Severa | — | — | $25{,}17 \pm 1{,}54$ | $0{,}7422 \pm 0{,}0457$ | $0{,}3397 \pm 0{,}0510$ | — |
| **E2** | `v1.0-E2` | Severa | 500 (425 / 75) | 1.350 | $22{,}70 \pm 1{,}28$ | $0{,}7135 \pm 0{,}0421$ | $\mathbf{0{,}1503 \pm 0{,}0403}$ | `xe1mefdy` |
| **E3** | `v1.0-E3` | Severa | 1.500 (1.275 / 225) | 4.000 | $24{,}30 \pm 1{,}46$ | $0{,}7455 \pm 0{,}0459$ | $\mathbf{0{,}1097 \pm 0{,}0341}$ | `pgo3lgpq` |
| **E4** | `v1.0-E4` | Severa | 2.843 (2.417 / 426) | 7.600 | $24{,}67 \pm 1{,}49$ | $\mathbf{0{,}7485 \pm 0{,}0487}$ | $\mathbf{0{,}1035 \pm 0{,}0341}$ | `x5b2whtb` |

> Valores em negrito indicam superioridade estatisticamente significativa da Real-ESRGAN frente à interpolação bicúbica no respectivo regime após ajuste de Holm–Bonferroni ($p_{\text{Holm}} < 0{,}05$). Em `E4` (SSIM), $p_{\text{Holm}} = 0{,}028$ no teste pareado de Wilcoxon, sem confirmação no teste exato dos sinais ($p = 0{,}149$).
>
> Os identificadores `W&B Run ID` remetem ao projeto acadêmico privado `tcc-realesrgan-face-sr`; os históricos completos de treinamento e validação das 50 épocas estão exportados em `results/training_history_E1.csv` a `training_history_E4.csv`.

## Ambiente Computacional e Telemetria (Weights & Biases)

As quatro execuções ocorreram em novembro de 2026 com aceleração por GPU **NVIDIA Tesla T4** (15,00 GiB de VRAM), `SEED = 42`, resolução `64×64 → 128×128`, lote `16`, taxa de aprendizado `1×10⁻⁴` e `50` épocas. O orçamento acumulado de treinamento totalizou **7h 16m 24s** (`26.184 s`).

| Atributo / Métrica | E1 | E2 | E3 | E4 |
| :--- | :---: | :---: | :---: | :---: |
| **Plataforma** | Google Colab | Google Colab | Kaggle | Kaggle |
| **Run ID (W&B)** | `m3s4eqb1` | `xe1mefdy` | `pgo3lgpq` | `x5b2whtb` |
| **Commit Git (prefixo W&B)** | `5a18c55` | `5a18c55` | `a876c53`\* | `34b32cb` |
| **Degradação / base total** | leve / 500 | severa / 500 | severa / 1.500 | severa / 2.843 |
| **Passos totais (50 ép.)** | 1.350 | 1.350 | 4.000 | 7.600 |
| **Início (horário de Brasília)** | 16/11 22:50:50 | 16/11 23:47:21 | 18/11 12:36:45 | 18/11 17:46:46 |
| **Kernel Linux** | `6.6.159+` | `6.6.159+` | `6.18.55+` | `6.18.55+` |
| **Python / CUDA / wandb / lpips** | `3.13.16` / `13.0` / `0.28.1` / `0.1.4` | `3.13.16` / `13.0` / `0.28.1` / `0.1.4` | `3.13.16` / `13.0` / `0.28.1` / `0.1.4` | `3.13.16` / `13.0` / `0.28.1` / `0.1.4` |
| **PyTorch** | `2.14.1+cu130` | `2.14.1+cu130` | `2.11.0+cu130` | `2.11.0+cu130` |
| **CPU (fís./lóg.) e RAM** | 1/2; 12,67 GiB | 1/2; 12,67 GiB | 2/4; 31,35 GiB | 2/4; 31,35 GiB |
| **GPUs disp. (utilizadas)** | 1×T4 (1) | 1×T4 (1) | 2×T4 (1) | 2×T4 (1) |
| **Tempo total** | 40m 10s (2.410 s) | 40m 19s (2.419 s) | 2h 05m 45s (7.545 s) | 3h 50m 10s (13.810 s) |
| **Tempo médio / época** | 48,20 s | 48,38 s | 150,90 s | 276,20 s |
| **Tempo médio / passo** | 1,79 s | 1,79 s | 1,89 s | 1,82 s |
| **Pico VRAM (`gpu.0`)** | 5,95 GiB (39,68%) | 5,95 GiB (39,68%) | 6,04 GiB (40,28%) | 6,19 GiB (41,27%) |
| **Cobertura série GPU** | 99,61% | 99,86% | 54,09% | 99,93% |

\* **Correspondência com as tags publicadas (`v1.0-E1` a `v1.0-E4`):** apenas `v1.0-E4` (`34b32cb`) coincide integralmente com o commit registrado pelo W&B; `v1.0-E1` (`2b2cf89`) difere de `5a18c55` apenas no notebook `notebooks/Experimento_GAN.ipynb` (sem mudanças em `src/`); `v1.0-E2` (`7f9d6dd`) altera frente a `5a18c55` somente `EXPERIMENT_NAME` e `DEGRADATION_MODE` em `src/realesrgan/config.py`; e `a876c53` (E3) não consta mais no histórico alcançável deste repositório, onde a configuração equivalente está marcada por `v1.0-E3` (`83a1b1b`).

**Notas de reprodutibilidade:**
- No Colab (E1/E2), o *freeze* registrou ainda `torchvision 0.29.1+cu130`, `opencv-python-headless 5.0.0.93`, `pillow 11.3.0`, `scikit-image 0.25.2`, `tqdm 4.67.3`, `pandas 2.2.3`, `scipy 1.16.3`, `numpy 2.4.6` e `nvidia-cudnn-cu13 9.24.0.43` (com pacotes residuais de sistema/CUDA 12). As versões exatas de cuDNN e dependências secundárias no Kaggle não foram preservadas nos logs consolidados.
- Nas instâncias duplas do Kaggle (E3/E4), o treinamento usou apenas a `gpu.0` (`2,88 MiB` residuais na `gpu.1`). Em E3, a telemetria de memória encerrou a amostragem em `4.080,76 s` (`54,09%` da execução).
- Não foi preservado *lockfile* completo de execução nem manifesto nominal das 3.143 imagens antes da renomeação sequencial.
---

## Estrutura do Repositório

```text
tcc-realesrgan-face-sr/
├── prepare_data.py                         # Particionamento determinístico (SEED=42) e degradações leve/severa (autoral)
├── evaluate.py                             # Avaliação cega (PSNR, SSIM, LPIPS) vs. bicúbica (autoral)
├── audit_statistics.py                     # Auditoria estatística completa das Tabelas 3, 4 e 5 do TCC (autoral)
├── train_realesrgan.py                     # Loop de treinamento adversarial em estágio único + telemetria W&B (adaptado)
├── model.py                                # RRDBNet 2x (16,70M) e UNetDiscriminatorSN (4,38M) (adaptado)
├── loss.py                                 # Perda composta L1 + VGG-19 perceptual + BCEWithLogitsLoss (adaptado)
├── dataset.py                              # Carregamento pareado (I_LR, I_HR) (adaptado)
├── config.py                               # Hiperparâmetros fixos (50 épocas, batch=16, lr=1e-4) (adaptado)
├── utils.py                                # Salvamento de checkpoints e painéis visuais (adaptado)
├── requirements.txt                        # Dependências Python
├── assets/                                 # Figuras, gráficos e painéis qualitativos do TCC
├── results/
│   ├── training_history_E1.csv             # Curvas de perda e validação por época (E1–E4)
│   ├── training_history_E2.csv
│   ├── training_history_E3.csv
│   ├── training_history_E4.csv
│   ├── test_metrics_E1_500imgs_light.csv   # Métricas pareadas das 300 imagens de teste (E1–E4)
│   ├── test_metrics_E2_500imgs_severe.csv
│   ├── test_metrics_E3_1500imgs_severe.csv
│   └── test_metrics_E4_2843imgs_severe.csv
└── CITATION.cff                            # Metadados de citação do repositório
```

---

## Como Reproduzir

### 1. Clonar o Repositório
Recomenda-se Python 3.10+. Para treinamento e avaliação completos, utilize GPU CUDA (execuções originais realizadas em NVIDIA Tesla T4 15 GiB no Google Colab e Kaggle). Se desejar apenas executar a auditoria estatística em CPU, pule a instalação de `requirements.txt` e siga diretamente para o passo 2.

```bash
git clone [https://github.com/leviribeiro7/tcc-realesrgan-face-sr.git](https://github.com/leviribeiro7/tcc-realesrgan-face-sr.git)
cd tcc-realesrgan-face-sr
```

### 2. Auditoria Estatística dos Resultados (Sem Necessidade de GPU)
Os registros brutos das quatro execuções já estão versionados em `results/` no ramo `main`. Para reproduzir integralmente as estatísticas descritivas (média, desvio-padrão, mediana e IIQ), os testes inferenciais das **Tabelas 3 e 4** (Wilcoxon pareado com ajuste de Holm–Bonferroni, intervalos de confiança *bootstrap* com `SEED = 42`, tamanho de efeito $r_{rb}$, teste exato dos sinais e teste de permutação pareado), a estratificação por tercis de nitidez da **Tabela 5** e as correlações de Pearson/Spearman reportadas no TCC:

```bash
pip install numpy pandas scipy
python audit_statistics.py --data-dir results
```

### 3. Ambiente Completo e Base de Dados (FFHQ Small)
Para reexecutar o *pipeline* de preparação, treinamento e avaliação do zero, instale todas as dependências:

```bash
pip install -r requirements.txt
```

Em seguida, baixe o conjunto **Faces Dataset Small (FFHQ Small)** no [Kaggle](https://www.kaggle.com/datasets/tommykamaz/faces-dataset-small) (3.143 imagens) e extraia as imagens no diretório configurado em `config.py`.

### 4. Preparação dos Dados, Treinamento e Avaliação
Para reproduzir uma configuração específica, faça *checkout* da *tag* correspondente (`v1.0-E1` a `v1.0-E4`):

```bash
# Exemplo para a configuração E4 (2.843 imagens, degradação severa)
git checkout v1.0-E4

# 1. Particionamento determinístico e geração dos pares (64x64 -> 128x128)
python prepare_data.py

# 2. Treinamento por 50 épocas (salva gen_best_lpips.pth.tar)
python train_realesrgan.py

# 3. Avaliação cega sobre as 300 imagens de teste
python evaluate.py
```

> Caso deseje voltar aos registros consolidados e ao script de auditoria após testar uma *tag* experimental, retorne ao ramo principal com `git checkout main`.

---

## Créditos, Código Herdado e Licenciamento

- **Base de dados:** Derivada da base *Flickr-Faces-HQ* (FFHQ, Karras et al., 2019, licença original **CC BY-NC-SA 4.0**) via recorte FFHQ Small (Soldatov, 2021, etiquetado como CC BY 4.0 no Kaggle). Em respeito à licença original da FFHQ, este projeto observa uso estritamente **não comercial e acadêmico**.
- **Código base herdado:** Os arquivos `config.py`, `dataset.py`, `loss.py`, `model.py`, `train_realesrgan.py` e `utils.py` foram adaptados da implementação de [Cristiano Lima Oliveira (2024)](https://github.com/CristianoLimaOliveira/Master-s-degree) (*commit* `41393e3ab49271364ae3254a7efad74ded3f46f9`, sem arquivo de licença explícito na origem), baseada na arquitetura Real-ESRGAN (Wang et al., 2021).
- **Componentes autorais:** `prepare_data.py`, `evaluate.py`, `audit_statistics.py`, figuras em `assets/` e registros consolidados em `results/` foram desenvolvidos para este TCC e disponibilizados para fins acadêmicos e de reprodutibilidade.

---

## Como Citar

Você também pode usar o botão **Cite this repository** do GitHub (alimentado pelo `CITATION.cff`, versão `1.0.0`).

```bibtex
@misc{mendonca2026realesrganfacesr,
  author       = {Mendon{\c c}a, Levi Ribeiro Santiago de},
  title        = {Super-Resolu{\c c}{\~a}o Facial com {Real-ESRGAN}: An{\'a}lise de Degrada{\c c}{\~a}o e Escala de Dados},
  year         = {2026},
  version      = {1.0.0},
  howpublished = {Reposit{\'o}rio GitHub, Universidade Federal de Sergipe (DCOMP/UFS)},
  url          = {[https://github.com/leviribeiro7/tcc-realesrgan-face-sr](https://github.com/leviribeiro7/tcc-realesrgan-face-sr)}
}
```