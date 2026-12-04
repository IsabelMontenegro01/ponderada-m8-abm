import numpy as np
import torch
import torch.nn as nn

import abm
import extras_caderno as ex
from modelo import TransformerAbM


class ModeloFalso(nn.Module):
    """Devolve mapas de atenção conhecidos, para testar `colunas_de_atencao` na mão."""

    def __init__(self, construir_mapas):
        super().__init__()
        self.construir_mapas = construir_mapas

    def forward(self, x, devolver_atencao=False):
        logits = torch.zeros(len(x), 2)
        return logits, self.construir_mapas(x)


def _sequencias(n=6, T=8, gap=2, k=2, seed=0):
    rng = np.random.default_rng(seed)
    return abm.gerar(n, T, gap, k, rng)


def test_atencao_uniforme_da_1_sobre_T_em_todas_as_colunas():
    X, _, p = _sequencias()
    T = X.shape[1]
    uniforme = lambda x: [torch.full((len(x), 2, T, T), 1 / T)] * 2
    cols = ex.colunas_de_atencao(ModeloFalso(uniforme), X, p, gap=2)
    for nome, v in cols.items():
        assert v.shape == (2, 2), nome
        assert np.allclose(v, 1 / T), nome


def test_atencao_toda_no_alvo():
    X, _, p = _sequencias()
    T = X.shape[1]

    def no_alvo(x):
        pesos = torch.zeros(len(x), 1, T, T)
        for i, pi in enumerate(p):
            pesos[i, 0, :, pi - 2] = 1.0  # toda consulta olha para o alvo
        return [pesos]

    cols = ex.colunas_de_atencao(ModeloFalso(no_alvo), X, p, gap=2)
    assert np.allclose(cols["m_para_letra_pedida"], 1.0)
    assert np.allclose(cols["letras_para_m"], 0.0)
    assert np.allclose(cols["m_para_si"], 0.0)


def test_letras_para_m_ignora_o_proprio_m():
    # só o M olha para si mesmo: letras_para_m tem de ser 0, m_para_si tem de ser 1
    X, _, p = _sequencias()
    T = X.shape[1]

    def m_para_si(x):
        pesos = torch.zeros(len(x), 1, T, T)
        for i, pi in enumerate(p):
            pesos[i, 0, :, pi - 2] = 1.0   # as letras olham para o alvo
            pesos[i, 0, pi, :] = 0.0
            pesos[i, 0, pi, pi] = 1.0      # o M olha para si
        return [pesos]

    cols = ex.colunas_de_atencao(ModeloFalso(m_para_si), X, p, gap=2)
    assert np.allclose(cols["m_para_si"], 1.0)
    assert np.allclose(cols["letras_para_m"], 0.0)
    assert np.allclose(cols["m_para_letra_pedida"], 0.0)


def test_colunas_com_o_transformer_de_verdade_tem_a_forma_certa():
    X, _, p = _sequencias(n=10, T=16, gap=4, k=4)
    modelo = TransformerAbM(5, 4, 4, d_modelo=16, n_cabecas=2, n_camadas=2, d_ff=32)
    cols = ex.colunas_de_atencao(modelo, X, p, gap=4)
    for v in cols.values():
        assert v.shape == (2, 2)
        assert (v >= 0).all() and (v <= 1).all()


def test_mascara_sem_repeticao():
    treino = np.array([[0, 1, 2], [1, 1, 2]])
    teste = np.array([[0, 1, 2], [0, 0, 2], [1, 1, 2]])
    assert ex.mascara_sem_repeticao(treino, teste).tolist() == [False, True, False]


def test_mascara_sem_repeticao_bate_com_fracao_no_treino():
    from analise import fracao_no_treino
    rng = np.random.default_rng(1)
    X, _, _ = abm.gerar(200, 6, 2, 2, rng)
    Xt, _, _ = abm.gerar(100, 6, 2, 2, rng)
    mascara = ex.mascara_sem_repeticao(X, Xt)
    assert np.isclose(1 - mascara.mean(), fracao_no_treino(X, Xt))


def test_metades_por_distancia_sao_metades_exatas():
    dist = np.array([9, 1, 5, 3, 7, 2])
    perto, longe = ex.metades_por_distancia(dist)
    assert perto.sum() == 3 and longe.sum() == 3
    assert not (perto & longe).any()
    assert dist[perto].max() < dist[longe].min()


def test_metades_com_empates_continuam_exatas():
    dist = np.array([4, 4, 4, 4, 4, 4])
    perto, longe = ex.metades_por_distancia(dist)
    assert perto.sum() == 3 and longe.sum() == 3


def test_embedding_numerico_e_x_vezes_w_mais_c():
    torch.manual_seed(0)
    emb = ex.EmbeddingNumerico(4)
    x = torch.tensor([[0, 1, 4]])  # a, b, M (k = 4 -> M = id 4 -> número 5)
    saida = emb(x)
    assert saida.shape == (1, 3, 4)
    for i, numero in enumerate([1, 2, 5]):
        assert torch.allclose(saida[0, i], numero * emb.w + emb.c)


def test_embedding_numerico_impoe_b_entre_a_e_m():
    # a ideia da extensão: com entrada numérica, o vetor de b (x=2) é a média dos de a (1) e M (3)
    emb = ex.EmbeddingNumerico(3)
    a, b, m = (emb(torch.tensor([i])).detach()[0] for i in (0, 1, 2))
    assert torch.allclose(b, (a + m) / 2, atol=1e-6)


def test_transformer_numerico_roda_e_tem_menos_parametros():
    X, _, _ = _sequencias(n=4, T=16, gap=4, k=4)
    modelo = TransformerAbM(5, 4, 4, d_modelo=16, n_cabecas=2, n_camadas=2, d_ff=32)
    n_antes = abm.contar_parametros(modelo)
    modelo.embedding = ex.EmbeddingNumerico(16)
    assert modelo(torch.as_tensor(X)).shape == (4, 4)
    assert abm.contar_parametros(modelo) == n_antes - 5 * 16 + 2 * 16
