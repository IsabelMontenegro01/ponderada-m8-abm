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

**Não dá para afirmar isso em geral.** Nesta configuração (uma semente por modelo, hiperparâmetros fixos), o
Transformer **igualou a LSTM** e **superou a RNN simples apenas com sequências de 40 símbolos**. Com 16
símbolos, os três empataram.

| Acurácia no teste         | Transformer | RNN    | LSTM   |
|---------------------------|-------------|--------|--------|
| Parâmetros                | 17 444      | 13 028 | 16 100 |
| Sequências de 16 símbolos | 1,000       | 1,000  | 1,000  |
| Sequências de 40 símbolos | 1,000       | 0,238  | 1,000  |

Referências: acaso = 0,25; regra da maioria = 0,3925 (16 símbolos) e 0,3425 (40 símbolos).

- Com 16 símbolos, os três modelos chegam a 1,0 em todas as faixas de distância (`0-4`, `5-9`, `10+`). A
  RNN simples também resolve a tarefa nesse comprimento.
- Com 40 símbolos, a RNN fica em 0,238, abaixo da regra da maioria e no nível do acaso, enquanto Transformer
  e LSTM chegam a 1,0. Então o Transformer ganha da RNN simples, mas não da LSTM.

Em resumo: o Transformer **não é melhor que uma RNN em geral**. Ele foi melhor que uma RNN simples, e só
no comprimento maior.

### 2) O que os seus próprios números sustentam, e o que não sustentam?

#### O que os números sustentam

- **Os três modelos resolvem o abM com 16 símbolos.** Não há diferença entre eles nesse comprimento.
- **Com 40 símbolos, o Transformer vence a RNN simples e empata com a LSTM** (1,0, 0,238 e 1,0).
- **O Transformer usa de fato o símbolo certo.** Na camada 1, a consulta do `M` dá 0,93 e 0,98 de peso à
  posição do alvo (atenção uniforme seria 0,0625). No teste de troca, trocar o alvo faz a resposta
  acompanhar em 100% dos casos (`segue_troca = 1,0`) e trocar o vizinho não muda nada
  (`muda_controle = 0,0`). Nenhuma sequência do teste aparece no treino (`fracao_teste_no_treino = 0,0`),
  então não é memorização.
- **A informação de posição é necessária.** Sem ela, o Transformer fica em 0,3975, praticamente igual à
  regra da maioria (0,3925), com 87,4% de concordância com ela. Ele só enxerga quais símbolos aparecem e
  quantas vezes. Com escala de posição 0,3 ou maior, a acurácia vai a 1,0.

#### O que os números não sustentam

- **Que o Transformer é "melhor" em geral.** Com 1,0 em quase tudo, a tarefa está saturada e não separa os
  modelos. Um erro de 0 em 2000 exemplos só garante erro abaixo de cerca de 0,15%, e o erro-padrão perto de
  0,25 é de cerca de 1 ponto percentual. Para distinguir seria preciso sequências mais longas, menos dados
  ou épocas, e comparar a velocidade de convergência (as curvas de perda da RNN e da LSTM não foram
  guardadas).
- **Que a RNN falhou por "esquecer o que está longe".** Com 40 símbolos, a RNN fica em torno de 0,24 em
  todas as faixas de distância, inclusive em `0-9`, onde o alvo está a no máximo 9 passos do fim, uma
  distância que a mesma RNN resolveu com 16 símbolos. Isso aponta mais para uma falha de treino (o modelo
  não saiu do platô) do que para um limite de memória. Gradiente evanescente é uma hipótese plausível, mas
  não foi testada.
- **Que a RNN "não consegue" resolver.** Foi uma semente, um learning rate, 30 épocas e nenhum ajuste de
  hiperparâmetros para ela. O que se sustenta é que *esta configuração* não treinou. O mesmo cuidado vale
  para o salto de 0,403 (escala 0,1) para 1,0 (escala 0,3): com uma semente só, não dá para chamá-lo de
  limiar.
- **Que o Transformer aprendeu a regra geral "volte `gap` posições".** Treinado com o `M` só antes da
  posição 11, ele acerta 1,0 nas posições vistas, mas cai para 0,2755 nas posições não vistas, perto do
  acaso e abaixo da regra da maioria. A solução dele depende das posições que viu no treino.
- **Qualquer comparação de mecanismo ou de generalização com a RNN/LSTM.** O teste de posições não vistas e
  o teste de troca foram aplicados só ao Transformer (o de troca, também ao modelo sem posição). Não sei
  se a LSTM passaria no teste de troca ou se generalizaria melhor ou pior para posições não vistas.
- **Que a comparação é perfeitamente justa em tamanho.** Os parâmetros são parecidos, mas não iguais
  (13,0 mil na RNN, 16,1 mil na LSTM e 17,4 mil no Transformer).
- **Que os mapas de atenção, sozinhos, explicam o modelo.** Na camada 0 a atenção no alvo é só 0,14 a 0,18
  (2 a 3 vezes o uniforme). O teste de troca é a evidência causal. Os mapas servem de apoio.

#### Para sustentar uma vantagem de verdade, faltaria

Várias sementes (em especial para a RNN com 40 símbolos), o teste de troca e o de posições não vistas
aplicados à RNN e à LSTM, um teste de generalização de comprimento (treinar com 16 e testar com 40) e
tarefas mais difíceis que tirem os modelos do teto.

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
| 7 | RNN com 40 símbolos: metade com a letra pedida mais perto do fim e metade mais longe | O notebook só separa em faixas de 10 | `metades_por_distancia` e `parte_rnn40` (e a mesma RNN em 3 seeds, para ver se a falha se repete) |
| Extensão | Transformer com a entrada como número | Não existia | `EmbeddingNumerico` e `parte_numero`: 3 seeds |

### Como rodar

```sh
python extras_caderno.py                   # roda tudo e grava resultados_extras.json
python extras_caderno.py seeds16 numero    # só algumas partes
python extras_caderno.py --resumo          # imprime o que já foi gravado, ligando cada número ao campo do caderno
```

As partes são `sem_posicao_escala`, `seeds16`, `rnn40` e `numero`. O `resultados.json` precisa existir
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
- **Reprodução.** Os números podem variar um pouco entre máquinas e versões do torch. A parte `rnn40`
  compara a seed 0 com o `resultados.json` e imprime `reproduz_o_notebook`. Os números do caderno devem vir
  da mesma execução.
- **Seção Perguntas.** Ela foi escrita com os resultados de um treino por modelo (os do notebook). Os
  resultados com mais seeds estão em `resultados_extras.json`.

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