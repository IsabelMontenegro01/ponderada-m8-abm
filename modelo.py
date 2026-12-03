"""Um Transformer pequeno, do zero, para o abM.

Você implementa três partes, marcadas com TODO:

  1. codificacao_posicional   (a codificação senoidal de posição)
  2. AtencaoMultiCabeca.forward (atenção com várias cabeças)
  3. BlocoEncoder.forward      (o bloco do encoder, com pré-normalização)

Regras:
  - Não use nn.MultiheadAttention, nn.TransformerEncoder(Layer) nem
    F.scaled_dot_product_attention. Os testes conferem.
  - Não mude nada fora dos TODO: nomes, assinaturas e o __init__ são usados pelos
    testes e pelo notebook.

Rode os testes com:  python -m pytest testes -q
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def codificacao_posicional(comprimento: int, d_modelo: int) -> torch.Tensor:
    """Codificação de posição senoidal (Vaswani et al., 2017).

    Devolve um tensor (comprimento, d_modelo) com

        PE[pos, 2i]     = sin(pos / 10000^(2i / d_modelo))
        PE[pos, 2i + 1] = cos(pos / 10000^(2i / d_modelo))

    para pos = 0, 1, ..., comprimento - 1 e i = 0, 1, ..., d_modelo/2 - 1.
    d_modelo é sempre par.
    """
    pos = torch.arange(comprimento, dtype=torch.float32).unsqueeze(1)  # (comprimento, 1)
    i2 = torch.arange(0, d_modelo, 2, dtype=torch.float32)            # 2i = 0, 2, 4, ...
    divisor = torch.pow(10000.0, i2 / d_modelo)                       # 10000^(2i/d_modelo)
    pe = torch.zeros(comprimento, d_modelo)
    pe[:, 0::2] = torch.sin(pos / divisor)
    pe[:, 1::2] = torch.cos(pos / divisor)
    return pe


class AtencaoMultiCabeca(nn.Module):
    """Autoatenção com várias cabeças, sem máscara.

    Entrada x: (lote, T, d_modelo).
    Saída: (y, pesos), com y (lote, T, d_modelo) e pesos (lote, n_cabecas, T, T).
    pesos[b, h, i, j] é quanto a posição i (consulta) olha para a posição j (chave)
    na cabeça h; cada linha soma 1.
    """

    def __init__(self, d_modelo: int, n_cabecas: int):
        super().__init__()
        assert d_modelo % n_cabecas == 0, "d_modelo precisa ser múltiplo de n_cabecas"
        self.d_modelo = d_modelo
        self.n_cabecas = n_cabecas
        self.d_cabeca = d_modelo // n_cabecas
        self.Wq = nn.Linear(d_modelo, d_modelo)
        self.Wk = nn.Linear(d_modelo, d_modelo)
        self.Wv = nn.Linear(d_modelo, d_modelo)
        self.Wo = nn.Linear(d_modelo, d_modelo)

    def forward(self, x: torch.Tensor):
        # Passos:
        #   1. Q, K, V = Wq(x), Wk(x), Wv(x)
        #   2. separe em cabeças: (lote, T, d_modelo) -> (lote, n_cabecas, T, d_cabeca)
        #      (a cabeça h fica com as dimensões h*d_cabeca até (h+1)*d_cabeca - 1,
        #      que é o que view(lote, T, n_cabecas, d_cabeca) faz)
        #   3. notas = Q K^T / sqrt(d_cabeca)          -> (lote, n_cabecas, T, T)
        #   4. pesos = softmax das notas na última dimensão
        #   5. junte as cabeças de pesos @ V de volta em (lote, T, d_modelo) e aplique Wo
        lote, T, _ = x.shape

        def separar(t):
            return t.view(lote, T, self.n_cabecas, self.d_cabeca).transpose(1, 2)

        q = separar(self.Wq(x))  # (lote, n_cabecas, T, d_cabeca)
        k = separar(self.Wk(x))
        v = separar(self.Wv(x))

        notas = q @ k.transpose(-2, -1) / math.sqrt(self.d_cabeca)  # (lote, n_cabecas, T, T)
        pesos = torch.softmax(notas, dim=-1)

        y = (pesos @ v).transpose(1, 2).reshape(lote, T, self.d_modelo)
        return self.Wo(y), pesos


class BlocoEncoder(nn.Module):
    """Um bloco do encoder com pré-normalização:

        x = x + atencao(norm1(x))
        x = x + ff(norm2(x))

    Devolve (x, pesos_da_atencao).
    """

    def __init__(self, d_modelo: int, n_cabecas: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_modelo)
        self.atencao = AtencaoMultiCabeca(d_modelo, n_cabecas)
        self.norm2 = nn.LayerNorm(d_modelo)
        self.ff = nn.Sequential(
            nn.Linear(d_modelo, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_modelo),
        )

    def forward(self, x: torch.Tensor):
        saida_atencao, pesos = self.atencao(self.norm1(x))
        x = x + saida_atencao
        x = x + self.ff(self.norm2(x))
        return x, pesos


class TransformerAbM(nn.Module):
    """O modelo completo (já pronto).

    embedding + escala_posicao * codificação de posição -> n_camadas blocos ->
    LayerNorm -> lê o vetor na posição do M -> camada linear com n_classes saídas.

    Com escala_posicao = 0 o modelo não recebe nenhuma informação de posição.
    """

    def __init__(self, vocab: int, n_classes: int, id_m: int, d_modelo: int = 32,
                 n_cabecas: int = 2, n_camadas: int = 2, d_ff: int = 64,
                 escala_posicao: float = 1.0, comprimento_max: int = 64):
        super().__init__()
        self.id_m = id_m
        self.escala_posicao = escala_posicao
        self.embedding = nn.Embedding(vocab, d_modelo)
        self.register_buffer("pe", codificacao_posicional(comprimento_max, d_modelo))
        self.blocos = nn.ModuleList(
            [BlocoEncoder(d_modelo, n_cabecas, d_ff) for _ in range(n_camadas)]
        )
        self.norm = nn.LayerNorm(d_modelo)
        self.saida = nn.Linear(d_modelo, n_classes)

    def forward(self, x: torch.Tensor, devolver_atencao: bool = False):
        T = x.shape[1]
        h = self.embedding(x) + self.escala_posicao * self.pe[:T]
        mapas = []
        for bloco in self.blocos:
            h, pesos = bloco(h)
            mapas.append(pesos)
        h = self.norm(h)
        pos_m = (x == self.id_m).float().argmax(dim=1)
        logits = self.saida(h[torch.arange(len(x)), pos_m])
        if devolver_atencao:
            return logits, mapas
        return logits
