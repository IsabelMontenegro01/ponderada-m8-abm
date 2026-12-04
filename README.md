# Ponderada: um Transformer para o abM

**Nome:** Isabel Montenegro
**Matrícula:** A2025.1A.0197

## Contexto

Implementação, do zero em PyTorch, de um Transformer (só o encoder) para resolver o problema **abM**: numa
sequência de símbolos (`a`, `b`, `c`, `d`) há um `M` numa posição sorteada, e a resposta é o símbolo que está
`gap` posições antes do `M`. O modelo responde lendo o vetor que sai na posição do `M`.

```
gap = 2:   b a a b M a b a   ->  a   (posição 4 - 2 = 2)
           0 1 2 3 4 5 6 7
```

A matrícula define a variante. Nesta entrega: `gap = 4` e `k = 4` símbolos.

A atenção foi implementada à mão, sem `nn.MultiheadAttention`, `nn.TransformerEncoder` nem
`F.scaled_dot_product_attention`.

### Arquivos

- `abm.py`: dados, variante da matrícula, RNN de comparação e treino. Veio pronto.
- `modelo.py`: codificação posicional, atenção multi-cabeça e bloco do encoder.
- `analise.py`: regra da maioria (baseline sem ordem) e teste de troca (troca o símbolo alvo para ver se a
  resposta acompanha).
- `ponderada.ipynb`: os experimentos, executado com as saídas. Inclui o modelo completo, o modelo sem
  posição, a variação da escala da posição, posições do `M` não vistas no treino, os mapas de atenção, o
  teste de troca, a comparação com RNN/LSTM e as sequências de 40 símbolos.
- `resultados.json`: os números gerados pelo notebook.
- `extras_caderno.py`: código que acrescentei para calcular os números do caderno que o notebook não gera
  (ver a seção "Código acrescentado para preencher o caderno").
- `resultados_extras.json`: os números gerados pelo `extras_caderno.py`.
- `testes/`: testes automatizados das partes implementadas e do `extras_caderno.py`.

## Como rodar os testes

```sh
python -m pip install -r requirements.txt
python -m pytest testes -q
```

## Perguntas

### 1) Um Transformer resolve o abM melhor que uma RNN?

**Não dá para afirmar isso em geral.** Nesta configuração (hiperparâmetros fixos), o Transformer **igualou a
LSTM** e **superou a RNN simples apenas com sequências de 40 símbolos**. Com 16 símbolos, os três
empataram.

| Acurácia no teste         | Transformer         | RNN                          | LSTM                |
|---------------------------|---------------------|------------------------------|---------------------|
| Parâmetros                | 17 444              | 13 028                       | 16 100              |
| Sequências de 16 símbolos | 1,000 (3 seeds)     | 1,000 (3 seeds)              | 1,000 (1 treino)    |
| Sequências de 40 símbolos | 1,000 (3 seeds)    | 0,238 / 0,243 / 0,2615 (3 seeds) | 1,000 (1 treino) |

Referências: acaso = 0,25; regra da maioria = 0,3925 (16 símbolos) e 0,3425 (40 símbolos). Os números de
3 seeds vêm do `resultados_extras.json`; os de 1 treino, do `resultados.json` do notebook.

- Com 16 símbolos, Transformer e RNN chegam a 1,0 nas 3 seeds, também no teste sem repetição (2000 de 2000
  sequências do teste não estavam no treino). A RNN simples resolve a tarefa nesse comprimento.
- Com 40 símbolos, a RNN fica entre 0,238 e 0,2615 nas 3 seeds, abaixo da regra da maioria e perto do acaso,
  enquanto o Transformer (3 seeds) e a LSTM (1 treino) chegam a 1,0. Então o Transformer ganha da RNN
  simples, mas não da LSTM.

Em resumo: o Transformer **não é melhor que uma RNN em geral**. Ele foi melhor que uma RNN simples, e só
no comprimento maior.

### 2) O que os seus próprios números sustentam, e o que não sustentam?

#### O que os números sustentam

- **Os três modelos resolvem o abM com 16 símbolos.** Não há diferença entre eles nesse comprimento.
- **Com 40 símbolos, o Transformer vence a RNN simples e empata com a LSTM.** A RNN ficou entre 0,238 e
  0,2615 nas 3 seeds; o Transformer chegou a 1,0 nas 3 seeds e a LSTM a 1,0 em um treino.
- **O Transformer usa de fato o símbolo certo.** Na última camada (camada 1 no notebook, camada 2 no
  caderno), o M dá entre 0,80 e 0,98 do peso à posição do alvo nas 3 seeds (atenção uniforme seria
  0,0625). No teste de troca, trocar o alvo faz a resposta acompanhar em 100% dos casos
  (`segue_troca = 1,0`) e trocar o vizinho não muda nada (`muda_controle = 0,0`), nas 3 seeds. Nenhuma
  sequência do teste aparece no treino (`fracao_teste_no_treino = 0,0`), então não é memorização.
- **A informação de posição é necessária.** Sem ela, o Transformer fica em 0,3955 na média das 3 seeds
  (0,3975, 0,384 e 0,405), praticamente igual à regra da maioria (0,3925), e concorda com ela em 78% a 87%
  das respostas. Ele só enxerga quais símbolos aparecem e quantas vezes. Com escala de posição 0,3 ou maior,
  a acurácia vai a 1,0 (um treino).
- **Uma entrada numérica não impede o modelo de resolver.** Com o símbolo representado como número
  (a = 1, b = 2, ..., M = 5), o Transformer chega a 1,0 nas 3 seeds. Aqui a atenção escolhe a posição, não
  o símbolo, então a ordem imposta entre os números não atrapalha.

#### O que os números não sustentam

- **Que o Transformer é "melhor" em geral.** Com 1,0 em quase tudo, a tarefa está saturada e não separa os
  modelos. Um erro de 0 em 2000 exemplos só garante erro abaixo de cerca de 0,15%, e o erro-padrão perto de
  0,25 é de cerca de 1 ponto percentual. Para distinguir seria preciso sequências mais longas, menos dados
  ou épocas, e comparar a velocidade de convergência (as curvas de perda da RNN e da LSTM não foram
  guardadas).
- **Que a RNN falhou por "esquecer o que está longe".** Com 40 símbolos, a RNN fica em torno de 0,24 em
  todas as faixas de distância, inclusive em `0-9`, onde o alvo está a no máximo 9 passos do fim, uma
  distância que a mesma RNN resolveu com 16 símbolos. Na seed 0, a metade do teste com o alvo mais perto do
  fim dá 0,239 e a metade com o alvo mais longe dá 0,237. Isso aponta mais para uma falha de treino (o
  modelo não saiu do platô) do que para um limite de memória. Gradiente evanescente é uma hipótese
  plausível, mas não foi testada.
- **Que a RNN "não consegue" resolver.** As 3 seeds falham com 40 símbolos, então a falha não é acaso de
  uma semente. Mas é um learning rate, 30 épocas, um tamanho de rede e nenhum ajuste de hiperparâmetros
  para ela. O que se sustenta é que *esta configuração* não treinou. Do outro lado, o Transformer chegou
  a 1,0 nas 3 seeds com 40 símbolos, e a LSTM tem um treino só.
- **Que a escala da posição tem um limiar claro.** Com escala 0,1, as 3 seeds deram 0,403, 0,639 e 0,3865:
  duas ficam na regra da maioria e uma passa bastante dela. O comportamento com sinal de posição fraco varia
  de seed para seed, e o 1,0 da escala 0,3 vem de um treino só.
- **Que o Transformer aprendeu a regra geral "volte `gap` posições".** Treinado com o `M` só antes da
  posição 11, ele acerta 1,0 nas posições vistas, mas cai para 0,2755 nas posições não vistas, perto do
  acaso e abaixo da regra da maioria (um treino). A solução dele depende das posições que viu no treino.
- **Qualquer comparação de mecanismo ou de generalização com a RNN/LSTM.** O teste de posições não vistas e
  o teste de troca foram aplicados só ao Transformer (o de troca, também ao modelo sem posição). Não sei
  se a LSTM passaria no teste de troca ou se generalizaria melhor ou pior para posições não vistas.
- **Que a comparação é perfeitamente justa em tamanho.** Os parâmetros são parecidos, mas não iguais
  (13,0 mil na RNN, 16,1 mil na LSTM e 17,4 mil no Transformer).
- **Que os mapas de atenção, sozinhos, explicam o modelo.** Na primeira camada, nenhuma cabeça passa de 0,4
  em nenhuma das 3 seeds (M → letra pedida entre 0,09 e 0,18; letras → M no máximo 0,36), então o mapa não
  mostra o que ela faz. O teste de troca é a evidência causal. Os mapas servem de apoio.

#### Para sustentar uma vantagem de verdade, faltaria

O teste de troca e o de posições não vistas aplicados à RNN e à LSTM, mais seeds para a LSTM (hoje um
treino só), ajuste de hiperparâmetros da RNN (learning rate, épocas,
tamanho), um teste de generalização de comprimento (treinar com 16 e testar com 40) e tarefas mais difíceis
que tirem os modelos do teto.

## Código acrescentado para preencher o caderno

O caderno pede alguns números que o `ponderada.ipynb` não calcula: o notebook treina cada modelo uma vez
só e não mede tudo o que o caderno cobra. Para não mexer no notebook nem nos arquivos que vieram prontos,
acrescentei três arquivos:

- `extras_caderno.py`: as funções e experimentos novos.
- `testes/test_extras.py`: 11 testes das funções novas.
- `resultados_extras.json`: o resultado do script (ele grava esse arquivo ao terminar cada parte).

`abm.py`, `analise.py`, `modelo.py` e `ponderada.ipynb` **não foram alterados**. O script usa os mesmos dados
e hiperparâmetros do notebook (lidos do `resultados.json`).

| Pág. | O que o caderno pede | O que faltava no notebook | O que acrescentei |
|---|---|---|---|
| 2 | Sem posição e escala 0,1 em 3 seeds | Só 1 treino de cada | `parte_sem_posicao_escala`: 3 seeds de cada |
| 3 | Acurácia só no que não estava no treino | `fracao_no_treino` devolve só a fração | `mascara_sem_repeticao`: máscara por sequência, para medir a acurácia nesse subconjunto |
| 4 e 5 | Mapas de atenção por coluna (letras → M, M → letra pedida, leitura → M) | `atencao_no_alvo` só mede o M → letra pedida | `colunas_de_atencao`: as três direções, por camada e por cabeça |
| 5 | Teste de troca em mais de uma seed | Só 1 modelo | `parte_seeds16`: o `teste_de_troca` em 3 seeds |
| 7 | RNN e Transformer em 3 seeds, no teste sem repetição | Só 1 treino de cada | `parte_seeds16`: 3 seeds de cada |
| 7 | Transformer com 40 símbolos em 3 seeds | Só 1 treino | `parte_transformer40`: 3 seeds, a seed 0 com o mesmo offset do notebook |
| 7 | RNN com 40 símbolos: metade com a letra pedida mais perto do fim e metade mais longe | O notebook só separa em faixas de 10 | `metades_por_distancia` e `parte_rnn40` (e a mesma RNN em 3 seeds, para ver se a falha se repete) |
| Extensão | Transformer com a entrada como número | Não existia | `EmbeddingNumerico` e `parte_numero`: 3 seeds |

### Como rodar

```sh
python extras_caderno.py                   # roda tudo e grava resultados_extras.json
python extras_caderno.py seeds16 numero    # só algumas partes
python extras_caderno.py --resumo          # imprime o que já foi gravado, ligando cada número ao campo do caderno
```

As partes são `sem_posicao_escala`, `seeds16`, `rnn40`, `transformer40` e `numero`. O `resultados.json` precisa existir
(o notebook o gera).

### Decisões e limites

- **Sementes.** A seed 0 de cada modelo usa o mesmo offset do notebook, e as seeds 1 e 2 somam 100 e 200
  a ele. Os offsets estão no topo do `extras_caderno.py`.
- **Token de leitura.** O caderno descreve um token separado que fecha a sequência. No meu modelo a leitura
  é feita no próprio M (`TransformerAbM` lê o vetor na posição do M). Por isso, "leitura → letra pedida" é o
  mesmo número que "M → letra pedida", e "leitura → M" é o peso do M nele mesmo.
- **Entrada como número.** O vetor do símbolo é `x * w + c`, com `x = id + 1` (a = 1, b = 2, c = 3, d = 4,
  M = 5) e um único par `(w, c)` aprendido, inicializado com distribuição normal. O caderno não especifica
  esses detalhes, então foram escolhas minhas.
- **Reprodução.** Na minha máquina, a seed 0 reproduziu o notebook (a parte `rnn40` imprime
  `reproduz_o_notebook: True`). Em outra máquina ou versão do torch os números podem variar um pouco.
- **De onde vêm os números do caderno.** Onde o `resultados.json` tem o número (variante, regra da maioria,
  seed 0, parâmetros, 40 símbolos), o caderno usa o dele. As seeds 1 e 2, as metades da RNN e a entrada como
  número vêm do `resultados_extras.json`.
- **Seção Perguntas.** Usa os resultados do notebook (um treino por modelo) e os do `resultados_extras.json`
  (3 seeds). Onde só há um treino (LSTM com 16 e com 40 símbolos, escala 0,3 e posições não vistas), o texto diz isso.

## Entrega

O link deste repositório no GitHub, com:

- `modelo.py` e `analise.py` implementados;
- `ponderada.ipynb` executado, com as saídas;
- `resultados.json`;
- [`caderno.pdf`](caderno.pdf), o caderno preenchido;
- este README com nome, matrícula e o comando dos testes.

Arquivos extras, além do que o enunciado pede:

- `extras_caderno.py`: o código acrescentado para calcular os números do caderno que o notebook não gera;
- `resultados_extras.json`: os números gerados pelo `extras_caderno.py`;
- `testes/test_extras.py`: os testes do `extras_caderno.py`.
