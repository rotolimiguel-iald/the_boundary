#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A PREVISAO DO ECO COM SIGMA (v421, 29/12/2026) -- conta de runtime ao lado do modulo
TGLExt/APrevisaoDoEcoComSigma.lean. Nao emite veredito; nao abre dado de strain.

Tres partes, cada uma com o seu estatuto dito:
  (A) PREVISAO por evento [KERNEL + INPUT]: amplitude a = 1 (eco = -sqrt(beta) x burst, sinal -1),
      peso beta, e, PARA CADA lei de atraso de entrada (MAY, KMS, DEC), o atraso tau em ms e o
      fator do ringdown Q = 1 - sqrt(beta) e^{omega_I tau} e^{i omega_R tau} (teorema o_fator_previsto;
      na lei de maio |Q - 1| = beta^(1/2 - 2 M omega_I), teorema o_desvio_na_lei_de_maio).
  (B) PREVISAO DE PODER [MEDIDA SELADA como calibracao + HIPOTESE de escala]: o sigma esperado
      do estimador marginalizado na amostra cega GWTC-6.0 (O4c) e na amostra toda, a partir dos
      sigmas por evento SELADOS na Fase 6 V5 (01/10/2026). Escala sigma^2 = 1/sum w (teorema
      o_sigma_da_pilha); o descasamento de molde vira erro INDEPENDENTE por evento
      (o_erro_independente_cai) e a familia de moldes fica como vies COERENTE (o_erro_coerente_nao_cai).
  (C) SIMULACAO PEQUENA [conferencia]: ruido branco branqueado, burst de brinquedo; confere que o
      estimador marginalizado e nao enviesado com sigma = sigma_n/||u|| (o_incomodo_cancela,
      o_sigma_do_estimador), mede a fracao ||u||/||e|| por atraso para tres espacos tangentes, e
      confere as taxas de erro da regra e da varredura (a_regra_nao_exclui_o_verdadeiro,
      excluir_nao_paga_a_varredura, detectar_paga_a_varredura).

betatgl = alpha*sqrt(e) em runtime. Nunca alpha2.
"""
import json, math, hashlib, os, sys
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", ".."))
BANC = os.path.join(RAIZ, "cache", "bancada_01out")

# ---------------------------------------------------------------- constantes
ALPHA_CODATA2018 = 7.2973525693e-3      # o valor que o runtime selado usa (beta = 0.0120313004008...)
ALPHA_SIGMA_2018 = 1.1e-12
BETA = ALPHA_CODATA2018 * math.sqrt(math.e)
SIGMA_BETA = ALPHA_SIGMA_2018 * math.sqrt(math.e)
SQB = math.sqrt(BETA)
GM_SUN_S = 4.925490947e-6               # G M_sun / c^3 em segundos

# ---------------------------------------------------------------- QNM 220 (Berti, Cardoso, Will 2006)
def qnm220(a):
    """devolve (M omega_R, M omega_I, fator de qualidade Q) do modo 220 de Kerr."""
    wR = 1.5251 - 1.1568 * (1.0 - a) ** 0.1292
    Qf = 0.7000 + 1.4187 * (1.0 - a) ** (-0.4990)
    return wR, wR / (2.0 * Qf), Qf

def leis_lambda(a):
    """atrasos em unidades de M_f (det): MAY [INPUT], KMS [ONTO/GWECO-05], DEC [DECLARADO]."""
    s = math.sqrt(1.0 - a * a)
    return {"MAY": 2.0 * math.log(1.0 / BETA),
            "KMS": 4.0 * math.pi * (1.0 + s) / s,
            "DEC": 2.0 / BETA}

def fator_Q(a, lam):
    """Q = 1 - sqrt(beta) e^{i omega tau} com omega = omega_R - i omega_I (teorema o_fator_previsto)."""
    wR, wI, _ = qnm220(a)
    dev = SQB * math.exp(wI * lam)                  # |Q - 1| (o_tamanho_do_desvio)
    ph = wR * lam
    Q = 1.0 - dev * complex(math.cos(ph), math.sin(ph))
    return Q, dev, ph

# ---------------------------------------------------------------- (A) previsao por evento
def previsao_por_evento(rem, frac_sig_M=0.05, sig_a=0.03):
    out = []
    for ev, x in sorted(rem.items()):
        if x.get("status") != "OK":
            continue
        M, a = x["Mf_det"], x["a_f_HBR2016"]
        wR, wI, Qf = qnm220(a)
        row = {"evento": ev, "Mf_det": M, "a_f": round(a, 4), "M_omega_R": round(wR, 5),
               "M_omega_I": round(wI, 5), "leis": {}}
        for lei, lam in leis_lambda(a).items():
            tau = lam * M * GM_SUN_S * 1e3
            # sigma do atraso: so a massa (5% ilustrativo) e, na KMS, o spin; beta tem sigma ~1e-10
            dl = (leis_lambda(min(a + sig_a, 0.99))[lei] - leis_lambda(max(a - sig_a, 0.0))[lei]) / 2.0
            sig_tau = tau * math.hypot(frac_sig_M, dl / lam)
            row["leis"][lei] = {"lambda": round(lam, 4), "tau_ms": round(tau, 4),
                                "sigma_tau_ms": round(sig_tau, 4)}
            if lei == "MAY":
                # o fator do ringdown so tem sentido quando o eco chega DENTRO do ringdown
                # (lambda < 1/(M omega_I), a vida do modo); nas leis longas o eco e um burst separado
                Q, dev, ph = fator_Q(a, lam)
                row["leis"][lei].update({"Q_mod": round(abs(Q), 4),
                                         "Q_fase_rad": round(math.atan2(Q.imag, Q.real), 4),
                                         "desvio_mod": round(dev, 4),
                                         "dentro_do_ringdown": bool(lam * wI < 1.0)})
        out.append(row)
    return out

# ---------------------------------------------------------------- (B) previsao de poder
def previsao_de_poder(v5):
    res = {}
    for lei in ("MAY", "KMS", "DEC"):
        R = {}
        for sub in ("todos", "o4"):
            x = v5["resultados"][sub][lei]
            s = np.array([e["sigma"] for e in x["por_evento"]])
            w = 1.0 / s ** 2
            neff = w.sum() ** 2 / (w ** 2).sum()
            d = x["descasamento"]
            # resposta coerente a 1 sigma (media dos lados a +-0,5 sigma, lida como linear)
            r_chi = (abs(d["chi+0.5s"]) + abs(d["chi-0.5s"])) / 2.0 / 0.5
            r_m = (abs(d["m+0.5s"]) + abs(d["m-0.5s"])) / 2.0 / 0.5
            r1 = math.hypot(r_chi, r_m)
            R[sub] = {"n": len(s), "W": float(w.sum()), "Neff": float(neff),
                      "sigma_off": x["sigma_off"], "sigma_jack": x["sigma_jack"],
                      "fator_jack": x["sigma_jack"] / x["sigma_off"],
                      "resposta_coerente_1sigma": r1, "familia": abs(x["familia"]),
                      "recuperacao": x["recuperacao_R1"], "a_selado": x["a"]}
        # O4c: mesma distribuicao de SNR que a O4 selada (hipotese de escala); n_novos eventos
        o4 = R["o4"]; td = R["todos"]
        cenarios = {}
        for nome, n_novo in (("O4c_cega_95", 95), ("O4c_cega_60", 60)):
            W_novo = o4["W"] / o4["n"] * n_novo
            neff_novo = o4["Neff"] / o4["n"] * n_novo
            for amostra in ("so_cega", "todos_mais_cega"):
                W = W_novo if amostra == "so_cega" else td["W"] + W_novo
                ne = neff_novo if amostra == "so_cega" else td["Neff"] + neff_novo
                s_stat = 1.0 / math.sqrt(W) * td["fator_jack"]
                s_mod = td["resposta_coerente_1sigma"] / math.sqrt(ne)
                s = math.hypot(s_stat, s_mod)
                b = td["familia"]
                rec = td["recuperacao"]
                cenarios[nome + "|" + amostra] = {
                    "sigma_estat": round(s_stat, 4), "sigma_molde_indep": round(s_mod, 4),
                    "sigma_total": round(s, 4), "vies_familia_coerente": round(b, 4),
                    "poder_R1": round(rec / s, 2),
                    "sistematica_relativa": round(b / rec, 3),
                    "decide_k3": bool(2 * (3 * s + b) < rec), "decide_k5": bool(2 * (5 * s + b) < rec),
                    "z_excl_esperado_sem_eco": round((rec - 0.0) / s, 2)}
        # amostra necessaria para decidir nos dois mundos (k = 5 e k = 3), com o vies da familia
        need = {}
        for k in (3, 5):
            b = td["familia"]; rec = td["recuperacao"]
            s_max = (rec / 2.0 - b) / k
            if s_max <= 0:
                need["k%d" % k] = None
                continue
            # s^2 = (fj^2)/W + r1^2/Neff, com Neff/W fixo como na amostra toda
            fj = td["fator_jack"]; r1 = td["resposta_coerente_1sigma"]; c = td["Neff"] / td["W"]
            W_need = (fj ** 2 + r1 ** 2 / c) / s_max ** 2
            need["k%d" % k] = {"sigma_max": round(s_max, 4), "W_necessario": round(W_need, 1),
                               "multiplo_da_amostra_selada": round(W_need / td["W"], 2)}
        res[lei] = {"calibracao_selada": R, "cenarios": cenarios, "amostra_necessaria": need}
    return res

# ---------------------------------------------------------------- (C) simulacao pequena
def burst(t, M, a, fase=0.0, so_pos=False):
    """burst de brinquedo: subida pre-pico + modo 220 pos-pico (tempo em s, M em M_sun det)."""
    wR, wI, _ = qnm220(a)
    T = M * GM_SUN_S
    om, ga = wR / T, wI / T
    h = np.zeros_like(t)
    pos = t >= 0
    h[pos] = np.exp(-ga * t[pos]) * np.cos(om * t[pos] + fase)
    if not so_pos:
        pre = ~pos
        tt = t[pre] / T                                   # em unidades de M (negativo)
        fr = np.exp(tt / 20.0)                            # frequencia sobe ate o pico
        ph = om * T * 20.0 * (np.exp(tt / 20.0) - 1.0)    # integral da frequencia
        h[pre] = np.exp(tt / 6.0) * np.cos(ph + fase) * np.sqrt(fr)
    return h

def atrasa(x, lag):
    y = np.zeros_like(x)
    if lag > 0:
        y[lag:] = x[:-lag]
    else:
        y[:] = x
    return y

def tangente(t, M, a, conjunto):
    """espaco tangente K do primario (colunas), para tres leituras do que se marginaliza."""
    h0 = burst(t, M, a)
    cols = [h0, burst(t, M, a, fase=math.pi / 2)]                      # amplitude e fase
    dt = t[1] - t[0]
    cols.append(np.gradient(h0, dt) * (M * GM_SUN_S))                  # tempo (escala M)
    if conjunto in ("imr", "livre"):
        eps = 1e-3
        cols.append((burst(t, M * (1 + eps), a) - burst(t, M * (1 - eps), a)) / (2 * eps))
        cols.append((burst(t, M, min(a + eps, .99)) - burst(t, M, a - eps)) / (2 * eps))
    if conjunto == "livre":                                             # ringdown com amplitude e fase livres
        p = burst(t, M, a, so_pos=True)
        q = burst(t, M, a, fase=math.pi / 2, so_pos=True)
        cols += [p, q]
    return np.array(cols).T

def residuo_marginal(e, K):
    coef, *_ = np.linalg.lstsq(K, e, rcond=None)
    return e - K @ coef

def simulacao(seed=20261229, n_mc=1500):
    rng = np.random.default_rng(seed)
    fs = 4096.0
    t = np.arange(-0.08, 0.20, 1.0 / fs)
    M, a = 68.0, 0.69                      # tipo GW150914 / GW250114 (massa do detector)
    T = M * GM_SUN_S
    h = burst(t, M, a)
    hp = burst(t, M, a, so_pos=True)       # o eco copia o burst pos-pico (definicao da Fase 6)
    rho_alvo = 25.0                        # SNR do burst pos-pico
    sig_n = np.linalg.norm(hp) / rho_alvo  # ruido branco por amostra
    lams = [4.42, 6.25, 8.84, 12.5, 17.7, 25.0, 35.0, 50.0, 70.0, 100.0, 166.2]
    tab = {}
    for conj in ("ancorado", "imr", "livre"):
        K = tangente(t, M, a, conj)
        linha = {}
        for lam in lams:
            lag = int(round(lam * T * fs))
            e = -SQB * atrasa(hp, lag)
            u = residuo_marginal(e, K)
            linha["%.2f" % lam] = round(float(np.linalg.norm(u) / np.linalg.norm(e)), 4)
        tab[conj] = linha
    # Monte Carlo na lei de maio, espaco "imr": vies e sigma do estimador
    lam = 2.0 * math.log(1.0 / BETA)
    lag = int(round(lam * T * fs))
    e = -SQB * atrasa(hp, lag)
    K = tangente(t, M, a, "imr")
    u = residuo_marginal(e, K)
    nu2 = float(u @ u)
    sig_prev = sig_n / math.sqrt(nu2)
    est = {}
    for a_true in (0.0, 1.0):
        vals = []
        for _ in range(n_mc):
            v = K @ rng.normal(0, 1, K.shape[1])          # primario com parametros quaisquer em K
            d = v + a_true * e + rng.normal(0, sig_n, t.size)
            vals.append(float(u @ d) / nu2)
        vals = np.array(vals)
        est["a=%g" % a_true] = {"media": round(float(vals.mean()), 4), "sd": round(float(vals.std(ddof=1)), 4),
                               "sd_previsto": round(sig_prev, 4)}
    # regra (k = 3, b = 0) e varredura de 11 atrasos com o eco num so atraso
    k = 3.0
    def regra(ah, s, b=0.0):
        if 1 - ah > k * s + b: return "exclui"
        if ah > k * s + b and abs(ah - 1) <= k * s + b: return "compativel"
        return "inconclusivo"
    sig = 0.25                                            # sigma de pilha fixo para a conferencia
    excl_true = np.mean([regra(1 + rng.normal(0, sig), sig) == "exclui" for _ in range(20000)])
    comp_null = np.mean([regra(rng.normal(0, sig), sig) == "compativel" for _ in range(20000)])
    G = 11
    tudo_excl = 0; algum_comp = 0; nrep = 20000
    for _ in range(nrep):
        z = rng.normal(0, sig, G)
        ah_eco = z.copy(); ah_eco[3] += 1.0               # eco vive no atraso 3
        tudo_excl += all(regra(x, sig) == "exclui" for x in ah_eco)
        algum_comp += any(regra(x, sig) == "compativel" for x in z)
    from math import erf
    cauda = 0.5 * (1 - erf(k / math.sqrt(2)))
    return {"fs": fs, "M_det": M, "a_f": a, "rho_burst_pos_pico": rho_alvo,
            "fracao_u_sobre_e": tab,
            "mc_lei_de_maio_imr": est,
            "regra_k3": {"taxa_exclui_o_verdadeiro": float(excl_true), "cota_teorema_Phi(-k)": cauda,
                         "taxa_compativel_sem_eco": float(comp_null)},
            "varredura_11": {"P_excluir_tudo_com_eco_num_ponto": tudo_excl / nrep,
                             "cota_excluir_nao_paga": cauda,
                             "P_algum_compativel_sem_eco": algum_comp / nrep,
                             "cota_detectar_paga_G_vezes_p": G * cauda}}

# ---------------------------------------------------------------- principal
def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def main():
    p_rem = os.path.join(BANC, "remanescentes_v3.json")
    p_v5 = os.path.join(BANC, "RESULTADO_V5_FASE6_20261001.json")
    rem = json.load(open(p_rem))["eventos"]
    v5 = json.load(open(p_v5))
    a = previsao_por_evento(rem)
    b = previsao_de_poder(v5)
    c = simulacao()
    lam_may = 2.0 * math.log(1.0 / BETA)
    univ = {}
    for af in (0.60, 0.65, 0.69, 0.75, 0.80):
        wR, wI, _ = qnm220(af)
        Q, dev, ph = fator_Q(af, lam_may)
        univ["%.2f" % af] = {"desvio_mod=beta^(1/2-2Mw_I)": round(BETA ** (0.5 - 2 * wI), 4),
                             "fase_do_eco_rad": round(ph, 4),
                             "Q_mod": round(abs(Q), 4), "Q_fase_rad": round(math.atan2(Q.imag, Q.real), 4)}
    out = {
        "versao": "PREVISAO_ECO_SIGMA_V1 (v421, 29/12/2026)",
        "modulo_lean": "TGLExt/APrevisaoDoEcoComSigma.lean",
        "betatgl": BETA, "sigma_betatgl": SIGMA_BETA, "sqrt_betatgl": SQB,
        "previsao_teorema": {"a": 1.0, "amplitude_relativa": -SQB, "sinal": -1, "peso": BETA,
                             "sigma_teorico_relativo": SIGMA_BETA / BETA,
                             "atraso": "NAO fixado pelo kernel (a_parede_do_atraso); leis de entrada MAY/KMS/DEC"},
        "lei_de_maio_universal_no_ringdown": {"lambda_MAY": lam_may, "por_spin": univ},
        "fontes": {"remanescentes_v3.json": sha256(p_rem), "RESULTADO_V5_FASE6_20261001.json": sha256(p_v5)},
        "previsao_de_poder": b,
        "simulacao": c,
        "por_evento_ilustrativo_amostra_selada": a,
        "nota": "A parte (A) usa a amostra SELADA so para ilustrar o formato; a previsao cega sai da "
                "GWTC-6.0 (O4c) com M_f, a_f e sigmas do PE da LVK, rodada na Bancada. Nada aqui e veredito.",
    }
    dst = os.path.join(AQUI, "previsao_eco_sigma_resultado.json")
    json.dump(out, open(dst, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("betatgl", "previsao_teorema", "lei_de_maio_universal_no_ringdown")},
                     ensure_ascii=False, indent=1))
    print(json.dumps(b["MAY"]["cenarios"], indent=1))
    print(json.dumps(b["MAY"]["amostra_necessaria"], indent=1))
    print(json.dumps({l: b[l]["cenarios"]["O4c_cega_95|so_cega"] for l in ("KMS", "DEC")}, indent=1))
    print(json.dumps(c, indent=1))
    print("gravado:", dst, sha256(dst))

if __name__ == "__main__":
    main()
