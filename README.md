# Análise da Aplicação de Real-ESRGAN para Super-Resolução Facial: Impacto da Degradação e do Volume de Dados

Repositório oficial de código, figuras e registros experimentais referente ao Trabalho de Conclusão de Curso (TCC) desenvolvido por **Levi Ribeiro Santiago de Mendonça** no Departamento de Computação (DCOMP) da Universidade Federal de Sergipe (UFS).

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
| **E1** | `v1.0-E1` | Leve | 500 (425 / 75) | 1.350 | $27{,}27 \pm 1{,}46$ | $0{,}8887 \pm 0{,}0244$ | **$0{,}0496 \pm 0{,}0167$** | `m3s4eqb1` |
| **Bicúbica (Severa)** | — | Severa | — | — | $25{,}17 \pm 1{,}54$ | $0{,}7422 \pm 0{,}0457$ | $0{,}3397 \pm 0{,}0510$ | — |
| **E2** | `v1.0-E2` | Severa | 500 (425 / 75) | 1.350 | $22{,}70 \pm 1{,}28$ | $0{,}7135 \pm 0{,}0421$ | **$0{,}1503 \pm 0{,}0403$** | `xe1mefdy` |
| **E3** | `v1.0-E3` | Severa | 1.500 (1.275 / 225) | 4.000 | $24{,}30 \pm 1{,}46$ | $0{,}7455 \pm 0{,}0459$ | **$0{,}1097 \pm 0{,}0341$** | `pgo3lgpq` |
| **E4** | `v1.0-E4` | Severa | 2.843 (2.417 / 426) | 7.600 | $24{,}67 \pm 1{,}49$ | **$0{,}7485 \pm 0{,}0487$** | **$0{,}1035 \pm 0{,}0341$** | `x5b2whtb` |

---

## Estrutura do Repositório

```text
tcc-realesrgan-face-sr/
├── prepare_data.py               # Particionamento determinístico (SEED=42) e degradações leve/severa (autoral)
├── evaluate.py                   # Avaliação cega (PSNR, SSIM, LPIPS) vs. bicúbica (autoral)
├── train_realesrgan.py           # Loop de treinamento adversarial em estágio único + telemetria W&B (adaptado)
├── model.py                      # RRDBNet 2x (16,70M) e UNetDiscriminatorSN (4,38M) (adaptado)
├── loss.py                       # Perda composta L1 + VGG-19 perceptual + BCEWithLogitsLoss (adaptado)
├── dataset.py                    # Carregamento pareado (I_LR, I_HR) (adaptado)
├── config.py                     # Hiperparâmetros fixos (50 épocas, batch=16, lr=1e-4) (adaptado)
├── utils.py                      # Salvamento de checkpoints e painéis visuais (adaptado)
├── requirements.txt              # Dependências Python
├── assets/                       # Figuras, gráficos e painéis qualitativos do TCC
├── results/
│   ├── training_history_E1..E4.csv   # Curvas de perda e validação (50 épocas)
│   └── test_metrics_E1..E4.csv       # Métricas pareadas das 300 imagens de teste
├── CITATION.cff                  # Metadados de citação do repositório

```

---

## Como Reproduzir

### 1. Ambiente e Dependências
Recomenda-se Python 3.10+ com GPU CUDA (execuções originais realizadas em NVIDIA Tesla T4 15 GiB no Google Colab e Kaggle):

```bash
git clone https://github.com/leviribeiro7/tcc-realesrgan-face-sr.git
cd tcc-realesrgan-face-sr
pip install -r requirements.txt
```

### 2. Base de Dados (FFHQ Small)
Baixe o conjunto **Faces Dataset Small (FFHQ Small)** no Kaggle (`[https://www.kaggle.com/datasets/tommykamaz/faces-dataset-small](https://www.kaggle.com/datasets/tommykamaz/faces-dataset-small)`, 3.143 imagens) e extraia as imagens no diretório configurado em `config.py`.

### 3. Preparação dos Dados, Treinamento e Avaliação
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

---

## Créditos, Código Herdado e Licenciamento

* **Base de dados:** Derivada da base *Flickr-Faces-HQ* (FFHQ, Karras et al., 2019, licença original **CC BY-NC-SA 4.0**) via recorte FFHQ Small (Soldatov, 2021, etiquetado como CC BY 4.0 no Kaggle). Em respeito à licença original da FFHQ, este projeto observa uso estritamente **não comercial e acadêmico**.
* **Código base herdado:** Os arquivos `config.py`, `dataset.py`, `loss.py`, `model.py`, `train_realesrgan.py` e `utils.py` foram adaptados da implementação de [Cristiano Lima Oliveira (2024)](https://github.com/CristianoLimaOliveira/Master-s-degree) (*commit* `41393e3ab49271364ae3254a7efad74ded3f46f9`, sem arquivo de licença explícito na origem), baseada na arquitetura Real-ESRGAN (Wang et al., 2021).
* **Componentes autorais:** `prepare_data.py`, `evaluate.py`, figuras em `assets/` e registros consolidados em `results/` foram desenvolvidos para este TCC e disponibilizados para fins acadêmicos e de reprodutibilidade.

---

## Como Citar

```bibtex
@misc{mendonca2026realesrganfacesr,
  author       = {Mendon{\c c}a, Levi Ribeiro Santiago de},
  title        = {An{\'a}lise da Aplica{\c c}{\~a}o de {Real-ESRGAN} para Super-Resolu{\c c}{\~a}o Facial: Impacto da Degrada{\c c}{\~a}o e do Volume de Dados},
  year         = {2026},
  howpublished = {Reposit{\'o}rio GitHub, Universidade Federal de Sergipe (DCOMP/UFS)},
  url          = {https://github.com/leviribeiro7/tcc-realesrgan-face-sr}
}
```