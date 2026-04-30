# Classificação de Superfícies de Vias

Projeto de classificação supervisionada de imagens para identificar o tipo de superfície de vias em três classes:

- `asphalt`
- `belgian_blocks`
- `offroad`

O projeto utiliza transfer learning com uma ResNet18 pré-treinada no ImageNet e compara diferentes estratégias para lidar com desbalanceamento de classes e variabilidade visual das imagens.

## Objetivo

O objetivo é construir e avaliar modelos capazes de classificar imagens de vias conforme o tipo de superfície. Além da acurácia, o projeto analisa métricas mais adequadas para dados desbalanceados, como recall por classe, F1-score e Macro F1.

Como o dataset possui predominância da classe `asphalt`, a análise busca verificar se técnicas como pesos por classe e data augmentation melhoram o desempenho nas classes minoritárias `belgian_blocks` e `offroad`.

## Abordagem

A solução principal foi desenvolvida em um notebook Jupyter:

- baseline com ResNet18 pré-treinada;
- avaliação com accuracy, Macro F1, classification report e matriz de confusão;
- experimento com pesos por classe na `CrossEntropyLoss`;
- experimento com data augmentation;
- experimento combinando pesos por classe e data augmentation.

## Estrutura do projeto

```text
.
├── README.md
├── notebook.ipynb
├── requirements.txt
└── data/
    └── dataset_processed/
        ├── train/
        │   ├── asphalt/
        │   ├── belgian_blocks/
        │   └── offroad/
        └── test/
            ├── asphalt/
            ├── belgian_blocks/
            └── offroad/
```

O dataset deve seguir a estrutura esperada pelo `torchvision.datasets.ImageFolder`, em que cada subpasta representa uma classe.

## Requisitos

- Python 3.10 ou superior
- Jupyter Notebook ou JupyterLab
- PyTorch
- torchvision
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

As dependências estão listadas em `requirements.txt`.

## Como rodar

1. Crie e ative um ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

No Windows:

```bash
.venv\Scripts\activate
```

2. Instale as dependências:

```bash
pip install -r requirements.txt
```

3. Confirme que o dataset está na pasta:

```text
data/dataset_processed/
```

Com as subpastas `train/` e `test/`, cada uma contendo as classes `asphalt`, `belgian_blocks` e `offroad`.

4. Abra o notebook:

```bash
jupyter notebook notebook.ipynb
```

Ou, se estiver usando JupyterLab:

```bash
jupyter lab
```

5. Execute as células do notebook em ordem.

Na primeira execução, o PyTorch pode baixar automaticamente os pesos pré-treinados da ResNet18.

## Resultados obtidos

Resumo dos principais resultados no conjunto de teste:

| Experimento | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline | 0.8433 | 0.6821 |
| Class weights | 0.9100 | 0.8313 |
| Data augmentation | 0.8767 | 0.7310 |
| Class weights + Data augmentation | 0.9000 | 0.8371 |

O experimento com `Class weights` obteve a maior accuracy. Já a combinação `Class weights + Data augmentation` obteve o maior Macro F1, sendo a opção mais equilibrada para este problema, pois melhora o desempenho médio entre as classes e reduz o viés para a classe majoritária.

## Observações

- A variável `DATA_DIR` no notebook aponta para `data/dataset_processed`.
- O treinamento foi configurado inicialmente com `NUM_EPOCHS = 5`.
- O notebook usa CPU quando GPU não está disponível.
- Como o dataset é desbalanceado, o Macro F1 e os recalls por classe são mais importantes que a accuracy isolada.
