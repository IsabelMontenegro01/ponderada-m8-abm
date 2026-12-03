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
- `testes/`: testes automatizados das partes implementadas.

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

## Entrega

O link deste repositório no GitHub, com:

- `modelo.py` e `analise.py` implementados;
- `ponderada.ipynb` executado, com as saídas;
- `resultados.json`;
- `caderno.pdf`;
- este README com nome, matrícula e o comando dos testes.