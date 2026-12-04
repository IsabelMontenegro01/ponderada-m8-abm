"""Complementos para preencher o caderno (PDF) da ponderada.

O `ponderada.ipynb` treina cada modelo uma vez só e não mede algumas coisas que o
caderno pede. Este arquivo acrescenta só isso, SEM alterar o `abm.py`, o `analise.py`,
o `modelo.py` nem o notebook. Ele reusa os mesmos dados, hiperparâmetros (lidos do
`resultados.json`) e a mesma convenção de sementes do notebook.

Convenção de sementes
---------------------
No notebook, cada modelo usa `semente_da_matricula + offset`. Aqui, a "seed 0" de cada
modelo usa exatamente o mesmo offset do notebook (então deve reproduzir o número dele),
e as seeds 1 e 2 somam 100 e 200 a esse offset.

    modelo                         offset da seed 0
    Transformer completo           1
    Transformer sem posição        2
    Transformer escala 0,1         10
    RNN (16 símbolos)              30
    Transformer (40 símbolos)      40
    RNN (40 símbolos)              41
    Transformer com entrada número 50   (experimento novo, só deste arquivo)

O que cada parte calcula (e que campo do caderno ela alimenta)
---------------------------------------------------------------
    sem_posicao_escala  3 seeds do modelo sem posição e da escala 0,1        (pág. 2)
    seeds16             3 seeds do Transformer e da RNN com 16 símbolos:
                        acurácia no teste inteiro e no teste sem repetição     (págs. 3 e 7)
                        mapas de atenção por coluna e teste de troca           (págs. 4 e 5)
    rnn40               RNN com 40 símbolos, metade do teste com a letra
                        pedida mais perto do fim e metade mais longe           (pág. 7)
                        (+ a mesma RNN em 3 seeds, para ver se a falha se repete)
    transformer40       Transformer com 40 símbolos em 3 seeds (o notebook
                        treina só uma)                                         (pág. 7)
    numero              Transformer com a entrada como número, 3 seeds         (extensão)

Uso
---
    python extras_caderno.py                       # roda tudo
    python extras_caderno.py seeds16 numero        # só algumas partes
    python extras_caderno.py --resumo              # só imprime o que já foi gravado

Grava `resultados_extras.json` e imprime um resumo ligando cada número ao campo do caderno.
"""
from __future__ import annotations

import json
import pathlib
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

import abm
from abm import acuracia, contar_parametros, prever, treinar
from analise import regra_da_maioria, teste_de_troca
from modelo import TransformerAbM

RAIZ = pathlib.Path(__file__).resolve().parent
ARQUIVO_BASE = RAIZ / "resultados.json"
ARQUIVO_EXTRAS = RAIZ / "resultados_extras.json"

N_SEEDS = 3
PASSO_SEED = 100  # seed s usa offset_da_seed_0 + PASSO_SEED * s

OFFSET_COMPLETO = 1
OFFSET_SEM_POSICAO = 2
OFFSET_ESCALA_0_1 = 10
OFFSET_RNN = 30
OFFSET_TRANSFORMER_LONGO = 40
OFFSET_RNN_LONGO = 41
OFFSET_NUMERO = 50

PARTES = ("sem_posicao_escala", "seeds16", "rnn40", "transformer40", "numero")


# ----------------------------------------------------------------------------
# Preparação: mesmos dados e hiperparâmetros do notebook
# ----------------------------------------------------------------------------
def preparar() -> SimpleNamespace:
    """Lê matrícula e hiperparâmetros do resultados.json e refaz os dados do notebook."""
    if not ARQUIVO_BASE.exists():
        raise FileNotFoundError(
            "Falta o resultados.json: rode o ponderada.ipynb antes (ele grava esse arquivo)."
        )
    base = json.loads(ARQUIVO_BASE.read_text(encoding="utf-8"))
    D = abm.conjuntos(base["matricula"])
    V = D["variante"]
    return SimpleNamespace(
        base=base,
        HP=base["hiperparametros"],
        D=D,
        gap=V["gap"],
        k=V["k"],
        semente=V["semente"],
        vocab=V["k"] + 1,
        id_m=abm.id_m(V["k"]),
    )


def offset_da_seed(offset_base: int, s: int) -> int:
    return offset_base + PASSO_SEED * s


def novo_transformer(c, escala: float, offset: int) -> TransformerAbM:
    torch.manual_seed(c.semente + offset)
    return TransformerAbM(c.vocab, c.k, c.id_m, d_modelo=c.HP["d_modelo"],
                          n_cabecas=c.HP["n_cabecas"], n_camadas=c.HP["n_camadas"],
                          d_ff=c.HP["d_ff"], escala_posicao=escala)


def nova_rnn(c, tipo: str, offset: int) -> abm.RNNAbM:
    torch.manual_seed(c.semente + offset)
    return abm.RNNAbM(c.vocab, c.k, d_embedding=c.HP["d_modelo"],
                      d_oculto=c.HP[tipo + "_d_oculto"], tipo=tipo)


def treina(c, modelo, X, y, offset: int):
    return treinar(modelo, X, y, epocas=c.HP["epocas"], lr=c.HP["lr"],
                   tamanho_lote=c.HP["tamanho_lote"], semente=c.semente + offset)


# ----------------------------------------------------------------------------
# Ferramentas novas
# ----------------------------------------------------------------------------
def mascara_sem_repeticao(X_treino, X_teste) -> np.ndarray:
    """True nas sequências de teste que NÃO aparecem idênticas no treino.

    Usa a mesma codificação de `analise.fracao_no_treino`, mas devolve a máscara por
    sequência em vez de só a fração, para dar para medir a acurácia só nesse subconjunto.
    """
    vistas = {bytes(np.asarray(x, dtype=np.int8)) for x in X_treino}
    return np.array([bytes(np.asarray(x, dtype=np.int8)) not in vistas for x in X_teste],
                    dtype=bool)


def metades_por_distancia(dist) -> tuple[np.ndarray, np.ndarray]:
    """Divide as sequências em duas metades exatas: a do alvo mais perto do fim e a mais longe.

    Ordena pela distância (empates pela ordem original) e corta no meio.
    Devolve duas máscaras booleanas (perto, longe).
    """
    dist = np.asarray(dist)
    ordem = np.argsort(dist, kind="stable")
    perto = np.zeros(len(dist), dtype=bool)
    perto[ordem[: len(dist) // 2]] = True
    return perto, ~perto


@torch.no_grad()
def colunas_de_atencao(modelo, X, p, gap: int) -> dict:
    """Peso médio de atenção, por camada e cabeça, em três direções.

    O caderno descreve um token de leitura separado, mas neste modelo a leitura é feita no
    próprio M (`TransformerAbM` lê o vetor na posição do M). Por isso:

      letras_para_m        média, sobre as posições que NÃO são o M, do peso que dão ao M
      m_para_letra_pedida  peso do M na posição do alvo (p - gap)  == "leitura -> letra pedida"
      m_para_si            peso do M nele mesmo                    == "leitura -> M"

    Cada valor é um array (n_camadas, n_cabecas), média sobre as sequências.
    """
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.long)
    p_t = torch.as_tensor(np.asarray(p))
    _, mapas = modelo(X_t, devolver_atencao=True)
    n, T = X_t.shape
    linhas = torch.arange(n)
    eh_letra = torch.ones(n, T, dtype=torch.bool)
    eh_letra[linhas, p_t] = False

    letras_m, m_alvo, m_si = [], [], []
    for pesos in mapas:  # (n, cabeças, T consulta, T chave)
        para_m = pesos[linhas, :, :, p_t]                       # (n, cabeças, T consulta)
        letras_m.append((para_m * eh_letra[:, None, :]).sum(-1).div(T - 1).mean(0).numpy())
        m_alvo.append(pesos[linhas, :, p_t, p_t - gap].mean(0).numpy())
        m_si.append(pesos[linhas, :, p_t, p_t].mean(0).numpy())
    # float64 para o arredondamento do JSON não carregar ruído de float32 (0.97469997...)
    return {
        "letras_para_m": np.stack(letras_m).astype(np.float64),
        "m_para_letra_pedida": np.stack(m_alvo).astype(np.float64),
        "m_para_si": np.stack(m_si).astype(np.float64),
    }


class EmbeddingNumerico(nn.Module):
    """Troca o `nn.Embedding` por uma entrada numérica: o vetor do símbolo é x * w + c.

    x é o id + 1 (a = 1, b = 2, ..., e o M = k + 1), como na RNN da aula (a = 1, b = 2, M = 3).
    w e c são vetores aprendidos, um único par para todos os símbolos.
    """

    def __init__(self, d_modelo: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d_modelo))
        self.c = nn.Parameter(torch.randn(d_modelo))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.to(self.w.dtype) + 1).unsqueeze(-1) * self.w + self.c


def novo_transformer_numerico(c, offset: int) -> TransformerAbM:
    modelo = novo_transformer(c, 1.0, offset)
    modelo.embedding = EmbeddingNumerico(c.HP["d_modelo"])
    return modelo


# ----------------------------------------------------------------------------
# Partes (cada uma devolve um dicionário que vai para o resultados_extras.json)
# ----------------------------------------------------------------------------
def _log(msg: str) -> None:
    print(msg, flush=True)


def _resumo_lista(valores: list[float]) -> dict:
    return {"por_seed": [round(v, 4) for v in valores], "media": round(float(np.mean(valores)), 4)}


def parte_sem_posicao_escala(c) -> dict:
    X, y, _ = c.D["treino"]
    Xt, yt, _ = c.D["teste"]
    maioria = regra_da_maioria(Xt, c.k)
    sem_pos, conc, esc = [], [], []
    for s in range(N_SEEDS):
        off = offset_da_seed(OFFSET_SEM_POSICAO, s)
        _log(f"  sem posição, seed {s} (offset {off})")
        m = novo_transformer(c, 0.0, off)
        treina(c, m, X, y, off)
        pred = prever(m, Xt)
        sem_pos.append(acuracia(pred, yt))
        conc.append(float(np.mean(pred == maioria)))

        off = offset_da_seed(OFFSET_ESCALA_0_1, s)
        _log(f"  escala 0,1, seed {s} (offset {off})")
        m = novo_transformer(c, 0.1, off)
        treina(c, m, X, y, off)
        esc.append(acuracia(prever(m, Xt), yt))
    return {
        "regra_maioria_acc": round(acuracia(maioria, yt), 4),
        "sem_posicao": {"acc": _resumo_lista(sem_pos), "concordancia_com_maioria": _resumo_lista(conc)},
        "escala_0_1": {"acc": _resumo_lista(esc)},
    }


def parte_seeds16(c) -> dict:
    X, y, _ = c.D["treino"]
    Xt, yt, pt = c.D["teste"]
    sem_rep = mascara_sem_repeticao(X, Xt)
    out = {
        "n_teste": int(len(Xt)),
        "n_teste_sem_repeticao": int(sem_rep.sum()),
        "fracao_teste_que_estava_no_treino": round(float(1 - sem_rep.mean()), 4),
        "uniforme": round(1 / abm.COMPRIMENTO, 4),
        "transformer": {"params": None, "acc_teste": [], "acc_sem_repeticao": [],
                        "atencao": [], "troca": []},
        "rnn": {"params": None, "acc_teste": [], "acc_sem_repeticao": []},
    }
    for s in range(N_SEEDS):
        off = offset_da_seed(OFFSET_COMPLETO, s)
        _log(f"  Transformer completo, seed {s} (offset {off})")
        m = novo_transformer(c, 1.0, off)
        treina(c, m, X, y, off)
        pred = prever(m, Xt)
        out["transformer"]["params"] = contar_parametros(m)
        out["transformer"]["acc_teste"].append(round(acuracia(pred, yt), 4))
        out["transformer"]["acc_sem_repeticao"].append(round(acuracia(pred[sem_rep], yt[sem_rep]), 4))
        cols = colunas_de_atencao(m, Xt, pt, c.gap)
        out["transformer"]["atencao"].append(
            {nome: np.round(v, 4).tolist() for nome, v in cols.items()})
        out["transformer"]["troca"].append(
            {k_: round(v, 4) for k_, v in teste_de_troca(m, Xt, pt, c.gap, c.k).items()})

        off = offset_da_seed(OFFSET_RNN, s)
        _log(f"  RNN com 16 símbolos, seed {s} (offset {off})")
        r = nova_rnn(c, "rnn", off)
        treina(c, r, X, y, off)
        pred = prever(r, Xt)
        out["rnn"]["params"] = contar_parametros(r)
        out["rnn"]["acc_teste"].append(round(acuracia(pred, yt), 4))
        out["rnn"]["acc_sem_repeticao"].append(round(acuracia(pred[sem_rep], yt[sem_rep]), 4))
    return out


def parte_rnn40(c) -> dict:
    Xl, yl, _ = c.D["treino_longo"]
    Xlt, ylt, plt_ = c.D["teste_longo"]
    dist = abm.distancia_ao_fim(plt_, c.gap, abm.COMPRIMENTO_LONGO)
    _log(f"  RNN com 40 símbolos, seed 0 (offset {OFFSET_RNN_LONGO})")
    r = nova_rnn(c, "rnn", OFFSET_RNN_LONGO)
    treina(c, r, Xl, yl, OFFSET_RNN_LONGO)
    pred = prever(r, Xlt)
    perto, longe = metades_por_distancia(dist)
    acc_nb = c.base.get("longo", {}).get("rnn", {}).get("acc")
    acc = round(acuracia(pred, ylt), 4)
    # a "falha da RNN" no notebook vem de um treino só: repete em mais seeds (só a acurácia)
    por_seed = [acc]
    for s in range(1, N_SEEDS):
        off = offset_da_seed(OFFSET_RNN_LONGO, s)
        _log(f"  RNN com 40 símbolos, seed {s} (offset {off})")
        r = nova_rnn(c, "rnn", off)
        treina(c, r, Xl, yl, off)
        por_seed.append(round(acuracia(prever(r, Xlt), ylt), 4))
    return {
        "acc_teste_inteiro": acc,
        "acc_teste_inteiro_por_seed": por_seed,
        "acc_no_notebook": acc_nb,
        "reproduz_o_notebook": (acc == acc_nb) if acc_nb is not None else None,
        "metade_alvo_mais_perto_do_fim": {
            "acc": round(acuracia(pred[perto], ylt[perto]), 4), "n": int(perto.sum()),
            "distancia_max": int(dist[perto].max()),
        },
        "metade_alvo_mais_longe_do_fim": {
            "acc": round(acuracia(pred[longe], ylt[longe]), 4), "n": int(longe.sum()),
            "distancia_min": int(dist[longe].min()),
        },
        "regra_maioria_acc": c.base.get("longo", {}).get("regra_maioria_acc"),
    }


def parte_transformer40(c) -> dict:
    """Transformer com 40 símbolos em 3 seeds (o notebook treina só a seed 0)."""
    Xl, yl, _ = c.D["treino_longo"]
    Xlt, ylt, _ = c.D["teste_longo"]
    accs = []
    for s in range(N_SEEDS):
        off = offset_da_seed(OFFSET_TRANSFORMER_LONGO, s)
        _log(f"  Transformer com 40 símbolos, seed {s} (offset {off})")
        m = novo_transformer(c, 1.0, off)
        treina(c, m, Xl, yl, off)
        accs.append(acuracia(prever(m, Xlt), ylt))
    acc_nb = c.base.get("longo", {}).get("transformer", {}).get("acc")
    return {
        "acc_teste_inteiro": _resumo_lista(accs),
        "acc_no_notebook": acc_nb,
        "reproduz_o_notebook": (round(accs[0], 4) == acc_nb) if acc_nb is not None else None,
        "regra_maioria_acc": c.base.get("longo", {}).get("regra_maioria_acc"),
    }


def parte_numero(c) -> dict:
    X, y, _ = c.D["treino"]
    Xt, yt, _ = c.D["teste"]
    accs, params = [], None
    for s in range(N_SEEDS):
        off = offset_da_seed(OFFSET_NUMERO, s)
        _log(f"  entrada como número, seed {s} (offset {off})")
        m = novo_transformer_numerico(c, off)
        treina(c, m, X, y, off)
        accs.append(acuracia(prever(m, Xt), yt))
        params = contar_parametros(m)
    return {
        "codificacao": "a = 1, b = 2, c = 3, d = 4, M = 5; vetor = x * w + c",
        "params": params,
        "acc": _resumo_lista(accs),
        "regra_maioria_acc": round(acuracia(regra_da_maioria(Xt, c.k), yt), 4),
    }


FUNCOES = {
    "sem_posicao_escala": parte_sem_posicao_escala,
    "seeds16": parte_seeds16,
    "rnn40": parte_rnn40,
    "transformer40": parte_transformer40,
    "numero": parte_numero,
}


# ----------------------------------------------------------------------------
# Resumo: liga cada número ao campo do caderno
# ----------------------------------------------------------------------------
def imprimir_resumo(R: dict) -> None:
    print("\n=== Campos do caderno (valores de resultados_extras.json) ===")
    if "sem_posicao_escala" in R:
        r = R["sem_posicao_escala"]
        print("\nPágina 2")
        print(f"  Regra da maioria no seu teste:        {r['regra_maioria_acc']}")
        print(f"  Sem posição, média das 3 seeds:       {r['sem_posicao']['acc']['media']}"
              f"   (seeds: {r['sem_posicao']['acc']['por_seed']})")
        print(f"  Escala 0,1, 3 seeds:                  {r['escala_0_1']['acc']['por_seed']}")
    if "seeds16" in R:
        r = R["seeds16"]
        t, n = r["transformer"], r["rnn"]
        print("\nPágina 3")
        print(f"  Teste que estava no treino:           {r['fracao_teste_que_estava_no_treino']}")
        print(f"  Seed 0, acurácia no teste inteiro:    {t['acc_teste'][0]}")
        print(f"  Só no que não estava no treino:       {t['acc_sem_repeticao'][0]}"
              f"   (n = {r['n_teste_sem_repeticao']} de {r['n_teste']})")
        print("\nPágina 4 (seed 0, camada 2, peso do M na letra pedida; sem preferência = "
              f"{r['uniforme']})")
        print(f"  Cabeça 1 / Cabeça 2:                  {t['atencao'][0]['m_para_letra_pedida'][1]}")
        print("\nPágina 5 (teste de troca, uma linha por seed)")
        for s, tr in enumerate(t["troca"]):
            print(f"  seed {s}: trocar a letra pedida muda {tr['segue_troca']}"
                  f" | trocar outra letra muda {tr['muda_controle']}")
        print("  Mapas por coluna (camada x cabeça), seed 0:")
        for nome, v in t["atencao"][0].items():
            print(f"    {nome:20s} {v}")
        print("\nPágina 7")
        print(f"  Teste sem repetição, RNN, 3 seeds:    {n['acc_sem_repeticao']}")
        print(f"  Teste sem repetição, Transformer:     {t['acc_sem_repeticao']}")
        print(f"  Parâmetros, RNN / Transformer:        {n['params']} / {t['params']}")
    if "rnn40" in R:
        r = R["rnn40"]
        print("\nPágina 7 (RNN, seed 0, 40 símbolos)")
        print(f"  Teste inteiro:                        {r['acc_teste_inteiro']}"
              f"   (reproduz o notebook: {r['reproduz_o_notebook']})")
        print(f"  Metade com a letra pedida mais perto: {r['metade_alvo_mais_perto_do_fim']['acc']}")
        print(f"  Metade com a letra pedida mais longe: {r['metade_alvo_mais_longe_do_fim']['acc']}")
        print(f"  (extra) teste inteiro nas 3 seeds:    {r['acc_teste_inteiro_por_seed']}"
              f"   (regra da maioria: {r['regra_maioria_acc']})")
    if "transformer40" in R:
        r = R["transformer40"]
        print("\nPágina 7 (Transformer, 40 símbolos, teste inteiro, 3 seeds)")
        print(f"  Transformer:                          {r['acc_teste_inteiro']['por_seed']}"
              f"   (reproduz o notebook: {r['reproduz_o_notebook']})")
    if "numero" in R:
        r = R["numero"]
        print("\nExtensão")
        print(f"  Entrada como número, 3 seeds:         {r['acc']['por_seed']}"
              f"   (regra da maioria: {r['regra_maioria_acc']})")


def carregar_extras() -> dict:
    if ARQUIVO_EXTRAS.exists():
        return json.loads(ARQUIVO_EXTRAS.read_text(encoding="utf-8"))
    return {}


def main(argv: list[str]) -> None:
    if "--resumo" in argv:
        imprimir_resumo(carregar_extras())
        return
    partes = [a for a in argv if not a.startswith("--")] or list(PARTES)
    desconhecidas = [a for a in partes if a not in FUNCOES]
    if desconhecidas:
        raise SystemExit(f"Parte(s) desconhecida(s): {desconhecidas}. Opções: {list(PARTES)}")

    c = preparar()
    R = carregar_extras()
    R["ambiente"] = {"python": platform.python_version(), "torch": torch.__version__,
                     "n_seeds": N_SEEDS, "passo_seed": PASSO_SEED}
    R.setdefault("minutos", {})
    for nome in partes:
        _log(f"[{nome}]")
        t0 = time.time()
        R[nome] = FUNCOES[nome](c)
        R["minutos"][nome] = round((time.time() - t0) / 60, 2)
        # grava a cada parte: se uma falhar ou for interrompida, as anteriores ficam salvas
        ARQUIVO_EXTRAS.write_text(json.dumps(R, indent=2, ensure_ascii=False), encoding="utf-8")
        _log(f"  pronto em {R['minutos'][nome]} min")
    imprimir_resumo(R)


if __name__ == "__main__":
    main(sys.argv[1:])
