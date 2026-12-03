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

## Entrega

O link deste repositório no GitHub, com:

- `modelo.py` e `analise.py` implementados;
- `ponderada.ipynb` executado, com as saídas;
- `resultados.json`;
- `caderno.pdf`;
- este README com nome, matrícula e o comando dos testes.
