# PodVision

Aplicativo acadêmico de visão computacional em Python. Analisa imagens da webcam ou fotos locais e apresenta caixas, classes, confiança e contagem por quadro quando há um modelo YOLO treinado para o tema.

Projeto acadêmico desenvolvido em equipe. Este repositório reúne o código do protótipo.

## Executar no Windows

Abra a pasta `PodVision` no VS Code e execute no terminal PowerShell. O exemplo usa Python 3.13. Use a versão indicada pelo professor se ela for diferente e compatível com as dependências.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

- **Iniciar câmera** mostra a webcam. Para experimentar primeiro sem a webcam, clique em **Abrir imagem** e selecione uma foto local.
- **Selecionar modelo** abre outro arquivo `.pt` treinado para o tema. Por padrão, o app carrega `modelos/vape.pt` ao lado de `main.py`.
- **Confiança mínima** altera o filtro para os próximos quadros. Para comparar dois valores numa foto, altere o controle e abra a mesma foto novamente.
- **Salvar foto** grava a imagem exibida em `capturas/`, com as marcações quando houver detecções.
- **Parar câmera** libera a webcam. **Sair** fecha o programa depois de liberar os recursos.

Sem pesos especializados, o app abre em **Modo prévia**, com a detecção desativada. Use somente pesos de origem confiável. Se houver mais de uma câmera, teste `.\.venv\Scripts\python.exe main.py --camera 1`. As imagens são processadas no computador.

## Modelo experimental

O experimento usou um ajuste fino do YOLO11n para uma única classe, `vape`. O resultado indica a presença de um possível cigarro eletrônico. Para distinguir pod, mod, cartucho ou outros tipos, use um conjunto de imagens anotado com essas classes e treine novos pesos.

A fonte da amostra é o conjunto **smoking-object-detection**, versão 5, de **Stelar**, identificado sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) nos metadados do export. O arquivo acessível veio do [espelho no Kaggle](https://www.kaggle.com/datasets/izzulhaqmahardika/cigarette-vape-yolo-dataset). A [origem indicada no export](https://universe.roboflow.com/stelar/smoking-object-detection-ad28u/dataset/5) é o Roboflow Universe.

A amostra usa 600 imagens de treino, 135 de validação e 135 de teste. O script `preparar_base.py` remove os rótulos de cigarro comum, exclui nomes com sufixos de aumento de dados e limita a seleção a uma imagem por nome de origem ou identificador de vídeo. As imagens de teste e validação saem de grupos diferentes da pasta `valid` do ZIP, porque o espelho não inclui uma pasta `test`. O código de preparação está neste repositório. Para usar a detecção, treine os pesos seguindo o exemplo abaixo ou selecione pesos compatíveis de uma fonte confiável.

Para reproduzir o ajuste fino com o ZIP da base ao lado de `main.py` e o PyTorch com CUDA, execute:

```powershell
.\.venv\Scripts\python.exe preparar_base.py cigarette-vape-yolo-dataset.zip dataset-amostra
.\.venv\Scripts\yolo.exe detect train model=yolo11n.pt data=dataset-amostra/data.yaml epochs=12 imgsz=416 batch=8 workers=0 device=0 amp=False freeze=10 seed=23 plots=False project="$PWD/treinos" name=podvision
```

Para treinar em CPU, use `device=cpu batch=4`. O comando pode baixar os pesos iniciais. O resultado fica em `treinos/podvision/weights/best.pt` na primeira execução. Selecione esse arquivo no app.

## Treinar novas classes

1. Defina com a equipe o que conta como cada classe. Para começar, use uma única classe, `vape`, para os dispositivos, ou adote classes distintas, como `pod`, `electronic-cigarette` e `mod`, se as imagens e anotações sustentarem essa distinção. Cartucho é uma classe opcional.
2. Use fotos anotadas em formato YOLO e inclua imagens de objetos parecidos sem nenhum vape, como canetas e marcadores. Mantenha fotos quase idênticas e quadros da mesma gravação em uma única divisão. Reserve imagens novas para testar.
3. Uma base candidata é [vape, do Roboflow Universe](https://universe.roboflow.com/object-detection-jkf8r/vape-prtt0-kx0h9), listada sob CC BY 4.0. Confira os rótulos e as amostras antes de usar, especialmente as classes com nomes pouco claros. Se usar a base, registre autor, URL, versão e eventuais alterações no relatório. Alternativamente, use fotos e anotações da própria equipe.
4. Exporte no formato YOLO11 e extraia o conjunto numa pasta `dataset/`. Verifique se o `data.yaml` aponta para as pastas reais. Uma estrutura comum tem `train/images`, `valid/images` e `test/images`, com pastas `labels` correspondentes e os nomes das classes declarados no YAML.
5. Execute o ajuste fino a partir dos pesos oficiais. A linha abaixo é uma configuração inicial em CPU. Com PyTorch instalado para CUDA e GPU disponível, troque `device=cpu` por `device=0`.

```powershell
.\.venv\Scripts\yolo.exe detect train model=yolo11n.pt data=dataset/data.yaml epochs=30 imgsz=416 batch=4 workers=0 device=cpu project="$PWD/treinos" name=novas_classes
```

Selecione `treinos/novas_classes/weights/best.pt` no app. O `yolo11n.pt` original serve de ponto de partida e tem as classes gerais do COCO. O aplicativo verifica se o arquivo escolhido possui classes do tema.

Referências do modelo e do ajuste fino. [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Treinamento Ultralytics](https://docs.ultralytics.com/modes/train/)

O código deste repositório acompanha a licença AGPL-3.0. Consulte o arquivo LICENSE.

## Resultado desta versão

Caixas foram consideradas corretas quando tinham ao menos 50% de interseção sobre união (IoU) com uma caixa anotada e cada anotação foi associada a no máximo uma detecção.

| Confiança | Precisão na validação | Sensibilidade na validação |
| --- | --- | --- |
| 0,20 | 65% | 62% |
| 0,40 | 72% | 30% |
| 0,60 | 93% | 12% |
| 0,80 | 100% (2 caixas) | 2% |

O limiar inicial de **0,20** teve o maior F1 entre os quatro valores comparados na validação. No teste separado, o modelo encontrou **71 das 114 caixas anotadas** e produziu **40 caixas incorretas**, resultando em **64% de precisão** e **62% de sensibilidade**. Nove das 45 fotos sem rótulo de vape produziram pelo menos uma detecção. Esses números descrevem a amostra de teste. A webcam do grupo requer uma avaliação própria.

## Como o código funciona

**Webcam → OpenCV → YOLO11 → conversão BGR para RGB e Pillow → Tkinter.**

- `detector.py` executa a captura e a inferência em uma thread separada. Ela disponibiliza o quadro mais recente e libera a câmera em `finally`.
- `main.py` mantém os widgets na thread principal. `after()` agenda a atualização da tela sem usar um laço de captura no Tkinter.
- A contagem se refere ao quadro mostrado. Um mesmo objeto pode aparecer novamente em quadros seguintes.
- O painel usa nomes em português quando há um equivalente. As caixas mostram os rótulos do próprio modelo.

## Evidências para a disciplina

Compare os limiares **0,20, 0,40, 0,60 e 0,80** com as mesmas imagens. Anote o objeto esperado, a classe detectada, a confiança e os erros. Inclua uma foto sem alvos, um objeto parecido e exemplos sob diferentes iluminações. Na webcam, teste iniciar, parar, iniciar novamente e sair. Guarde os prints e resultados reais na pasta `evidencias/` da entrega e mantenha a pasta `.venv` fora do ZIP.
