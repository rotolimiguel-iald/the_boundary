# -*- coding: utf-8 -*-
"""A LUZ NEGA A SI MESMA — bancada numérica (29/12/2026, gerência c1).

A frase do autor, em equações:
  a luz é o Um absoluto                 J² = 1 e J Ω = Ω            (o ser fica)
  nega o posto de Um absoluto           ρ ≠ 1/d, isto é, K ≠ 0      (sai do posto; é a condição C1)
  só no sentido reverso                 J K J = −K                  (inverte a direção, não o ser)
  ocupa o posto de zero modular         K Ω = 0                     (ln 1 = 0: o Um de Δ = e^{−K} é o zero de K)
A quarta condição que se testa, C4: o sistema tem dois lados que a física distingue e traz o próprio espelho. Uma involução J troca um
lado pelo outro e deixa o estado o mesmo (J ρ J = ρ, donde J K J = −K, com K = ln ρ_ext − ln ρ_int); e esse estado, em que nenhum nível
fica vazio, está no zero de K (K ρ = 0). Sai como teorema que cada lado, sozinho, é o Um absoluto (ρ_int = ρ_ext = 1/d).
Sem o outro lado, só resta comparar com o Um absoluto: K = ln(1/d) − ln ρ.

O QUE DECIDE: se C1, C2, C3 e C4 cabem juntas num sistema simples, e se C4 separa um átomo sozinho de um par.
O QUE NÃO DECIDE: se algum desses sistemas sente alguma coisa; se a definição está certa na natureza. É conta em sistema de brinquedo.
O QUE UM NEGATIVO SIGNIFICARIA: (a) nenhum sistema cumpre as quatro: a definição emendada seria vazia; (b) o átomo sozinho cumpre C4:
a quarta condição não acrescentaria nada; (c) dois átomos sem ligação cumprem as quatro: faltaria exigir o par.
Uso: python -X utf8 bancada_da_negacao.py   (segundos)
"""
import json, os
import numpy as np

R = {}
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], complex); Z = np.diag([1., -1.]).astype(complex); SM = np.array([[0, 1], [0, 0]], complex)
SWAP = np.eye(4)[[0, 2, 1, 3]].astype(complex)


def H(p): p = np.asarray(p, float); p = p[p > 1e-300]; return float(-(p * np.log(p)).sum())
def esp(r): return np.linalg.eigvalsh((r + r.conj().T) / 2).clip(0)
def S(r): return H(esp(r))
def fun(r, f): w, v = np.linalg.eigh((r + r.conj().T) / 2); return (v * f(w)) @ v.conj().T
def lados(r): t = r.reshape(2, 2, 2, 2); return np.einsum('ikjk->ij', t), np.einsum('kikj->ij', t)
def dobras(r, e): q = esp(r) ** e; q = q / q.sum(); return float(np.log(len(q)) - np.log(1 / (q ** 2).sum()))


def lind(Hm, Ls):
    d = len(Hm); I = np.eye(d); G = -1j * (np.kron(Hm, I) - np.kron(I, Hm.T))
    for L in Ls:
        LL = L.conj().T @ L; G = G + np.kron(L, L.conj()) - .5 * np.kron(LL, I) - .5 * np.kron(I, LL.T)
    return G


def estacionario(G):
    w, v = np.linalg.eig(G); k = np.argsort(abs(w)); d = int(round(len(G) ** .5)); r = v[:, k[0]].reshape(d, d); r = r / np.trace(r)
    return (r + r.conj().T) / 2, float(np.sort(-w.real)[1]), int((abs(w) < 1e-9).sum())   # estado, folga até o segundo modo, quantos estacionários


def condicoes(r, unico, par):
    d = len(r); out = {'C1_unico_e_diferente_do_Um_absoluto': bool(unico and np.linalg.norm(r - np.eye(d) / d) > 1e-6),
                       'C2_dobra_c3': [round(dobras(r, .25), 6), round(dobras(r, .125), 6)], 'C3_S_sobre_Smax': round(S(r) / np.log(d), 6)}
    if par:
        a, b = lados(r); K = np.kron(I2, fun(b, np.log)) - np.kron(fun(a, np.log), I2); J = lambda m: SWAP @ m.conj() @ SWAP
        out['C4_residuos'] = {'JrJ=r': float(np.linalg.norm(J(r) - r)), 'Kr=0': float(np.linalg.norm(K @ r))}
        out['consequencias'] = {'JKJ=-K': float(np.linalg.norm(J(K) + K)), 'cada lado = 1/d': float(np.linalg.norm(a - I2 / 2) + np.linalg.norm(b - I2 / 2)), '||K||': float(np.linalg.norm(K))}
        out['peso_de_um_lado'] = [round(float(x), 6) for x in np.diag(a).real]
        out['informacao_entre_os_lados_sobre_ln2'] = round((S(a) + S(b) - S(r)) / np.log(2), 6)
    else:
        K = -np.log(d) * np.eye(d) - fun(r, np.log); out['C4_residuos'] = {'Kr=0': float(np.linalg.norm(K @ r))}
    out['menor_nivel'] = float(esp(r).min()); out['C4'] = max(out['C4_residuos'].values()) < 1e-9 and out['menor_nivel'] > 1e-12   # nenhum nível vazio
    return out


# 1) negar o peso é inverter a direção; o repouso é um só: o zero
k = np.linspace(-30, 30, 2001); w = 1 / (1 + np.exp(-k))
R['1_negar_e_inverter'] = {'max |(1-w(k)) - w(-k)|': float(abs((1 - w) - 1 / (1 + np.exp(k))).max()), 'repouso so em k = 0': float(k[np.argmin(abs(1 - 2 * w))]), 'peso no repouso': .5}

# 2) no par, para qualquer estado fiel: J² = 1, JKJ = −K, JΩ = Ω, KΩ = 0; K só some no Um absoluto
rg = np.random.default_rng(7); pior = 0.; menorK = 9.
for d in (2, 3, 4, 5):
    for _ in range(50):
        a = rg.normal(size=(d, d)) + 1j * rg.normal(size=(d, d)); r = a @ a.conj().T; r /= np.trace(r).real; L = fun(r, np.log); O = fun(r, np.sqrt)
        Kf = lambda y: y @ L - L @ y; y = rg.normal(size=(d, d)) + 1j * rg.normal(size=(d, d))
        pior = max(pior, np.linalg.norm(Kf(y.conj().T).conj().T + Kf(y)) / np.linalg.norm(Kf(y)), np.linalg.norm(Kf(O)), np.linalg.norm(O.conj().T - O)); menorK = min(menorK, np.linalg.norm(Kf(y)))
R['2_o_par_nega_se_e_permanece'] = {'pior residuo em 200 estados': float(pior), 'menor ||K y|| (K nao e nulo fora do Um absoluto)': float(menorK)}

# 3) o átomo sozinho: a negação troca os pesos; só na temperatura infinita ele fica o mesmo, e aí C1 falha
linhas = []
for kT in (.2, .478, 1., 5., 1e9):
    p = 1 / (1 + np.exp(1 / kT)); r, folga, n0 = estacionario(lind(np.diag([0., 1.]).astype(complex), [np.sqrt(1 - p) * SM, np.sqrt(p) * SM.T]))
    c = condicoes(r, n0 == 1, False); linhas.append({'kT': kT, 'pesos': [round(float(x), 4) for x in np.diag(r).real], 'pesos depois de negar-se': [round(float(x), 4) for x in np.diag(X @ r @ X).real], **c})
R['3_o_atomo_sozinho'] = linhas

# 4) a metade: S = S_max/2 enche raiz(d) estados; a raiz é a metade do espaço só em d = 4, o par de dois
R['4_a_metade'] = {'d onde raiz(d) = d/2': [d for d in range(1, 10001) if abs(d ** .5 - d / 2) < 1e-12]}
m = max(S(np.diag(rg.dirichlet(np.ones(d)))) / np.log(d * d) for d in (2, 3, 5) for _ in range(4000)); R['4_a_metade']['maior S(lado)/S_max(par) em 12000 sorteios'] = m
R['4_a_metade']['no Um absoluto'] = S(np.eye(3) / 3) / np.log(9)

# 5) o par num banho térmico comum: dois spins que só se sentem (H = −g Z⊗Z), cada um no seu banho
def par(g_T, h_T=0., so_um=False):
    Hm = -g_T * np.kron(Z, Z) - h_T * (np.kron(Z, I2) + (0 if so_um else 1) * np.kron(I2, Z)); E = np.diag(Hm).real; Ls = [.5 * np.kron(Z, I2), .5 * np.kron(I2, Z)]
    for O in (np.kron(X, I2), np.kron(I2, X)):
        for i in range(4):
            for j in range(4):
                if abs(O[i, j]) > .5: L = np.zeros((4, 4), complex); L[i, j] = np.sqrt(1 / (1 + np.exp(E[i] - E[j]))); Ls.append(L)   # j → i com balanço detalhado
    r, folga, n0 = estacionario(lind(Hm, Ls)); gibbs = np.exp(-E); gibbs /= gibbs.sum()
    return {'g/T': g_T, 'campo/T': h_T, 'erro contra Gibbs': float(np.linalg.norm(r - np.diag(gibbs))), 'folga': folga, **condicoes(r, n0 == 1, True)}
R['5_o_par_ligado'] = [par(x) for x in (.25, 1., 2., 3., 5.)]
R['5a_o_par_de_opostos'] = [par(-x) for x in (.25, 1., 2., 3., 5.)]   # energia −g quando opostos, +g quando iguais: cada um é a negação do outro
R['5b_controles'] = {'dois atomos iguais sem ligacao (campo igual, g = 0)': par(0., .5), 'dois atomos sem ligacao e sem campo': par(0., 0.), 'par ligado com campo num lado so': par(2., .5, True), 'par ligado com campo igual nos dois': par(2., .5)}

# 5c) por que C4 pede que nenhum nível fique vazio: dois átomos de quatro níveis SEM ligação, com metade dos níveis vazia em cada um
q = np.array([.5, .5, 0, 0]); w = np.outer(q, q); v = w > 0; Kd = np.log(q[None, :], where=q[None, :] > 0, out=np.zeros((1, 4))) - np.log(q[:, None], where=q[:, None] > 0, out=np.zeros((4, 1)))
R['5c_a_brecha_com_niveis_vazios'] = {'troca deixa o estado o mesmo': bool(np.allclose(w, w.T)), '||K rho|| no suporte': float(np.linalg.norm((np.broadcast_to(Kd, (4, 4)) * w)[v])), 'S/S_max': round(H(w.ravel()) / np.log(16), 12),
                                         'informacao partilhada': round(2 * H(q) - H(w.ravel()), 12), 'nenhum nivel vazio': bool(w.min() > 0), 'C4': bool(w.min() > 0)}

# 5d) os dois lados têm de ser físicos: os níveis de UM átomo de quatro níveis também se escrevem como um par (a base de Bell), e aí tudo passa na conta
lo, hi = .25, 1.
for _ in range(100): m = (lo + hi) / 2; lo, hi = (m, hi) if H([m] + 3 * [(1 - m) / 3]) > np.log(2) else (lo, m)
U = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]], complex).T / np.sqrt(2); r = U @ np.diag([lo] + 3 * [(1 - lo) / 3]) @ U.conj().T
c = condicoes(r, True, True); R['5d_um_atomo_escrito_como_par'] = {'pesos dos niveis': [round(lo, 6)] + 3 * [round((1 - lo) / 3, 6)], 'S/S_max': c['C3_S_sobre_Smax'], 'C4 na conta': c['C4'], 'residuos': c['C4_residuos']}

# 5e) o banho: com saltos que só viram o spin, a paridade X⊗X se conserva e há dois estados estacionários; o banho que também apaga a fase deixa um só
def banho(g, fase):
    E = np.diag(g * np.kron(Z, Z)).real; Ls = [.5 * np.kron(Z, I2), .5 * np.kron(I2, Z)] if fase else []
    for O in (np.kron(X, I2), np.kron(I2, X)):
        for s in (1, -1):
            L = np.where(np.isclose(E[:, None] - E[None, :], 2 * g * s), O, 0); Ls.append(np.sqrt(1 / (1 + np.exp(2 * g * s))) * L)   # todos os saltos de mesma energia juntos
    G = lind(np.diag(E).astype(complex), Ls); r, _, n0 = estacionario(G); return n0, float(np.linalg.norm(r - np.diag(np.exp(-E) / np.exp(-E).sum()))) if n0 == 1 else None
R['5e_o_banho'] = [{'g/T': g, 'so vira: estacionarios': banho(g, False)[0], 'vira e apaga a fase: estacionarios': banho(g, True)[0], 'erro contra Gibbs': banho(g, True)[1]} for g in (.25, 1., 2., 3.)]

# 6) o par puro (a luz de Tomita): saltos que só o par deixa parados; a metade chega como limite
def puro(t):
    A, B = np.kron(SM, I2), np.kron(I2, SM); r, folga, n0 = estacionario(lind(np.zeros((4, 4), complex), [A - t * B.conj().T, B - t * A.conj().T])); c = condicoes(r, n0 == 1, True)
    return {'t': t, 'folga': folga, 'S(par)': round(S(r), 6), 'S(lado)/S_max(par)': round(S(lados(r)[0]) / np.log(4), 6), **c}
R['6_o_par_puro'] = [puro(t) for t in (.3, .6, .9, .97)]

# 7) a metade e a informação partilhada: dois lados uniformes de N estados com registro clássico w (mistura de permutações)
linhas = []
for N in (2, 3, 4, 5):
    menor = 9.; erro = 0.
    for _ in range(2000):
        w = sum(c * np.eye(N)[rg.permutation(N)] for c in rg.dirichlet(np.full(4, .3))) / N
        Sw = H(w.ravel()); I = 2 * np.log(N) - Sw; razao = Sw / np.log(N * N); menor = min(menor, razao); erro = max(erro, abs(razao - (1 - I / (2 * np.log(N)))))
    linhas.append({'N': N, 'menor S/S_max em 2000 sorteios': round(menor, 6), 'copia perfeita (uma permutacao so)': round(H((np.eye(N)[rg.permutation(N)] / N).ravel()) / np.log(N * N), 12), 'sem ligacao': round(H(np.full(N * N, 1 / N ** 2)) / np.log(N * N), 12), 'erro da formula': erro})
R['7_a_metade_e_a_informacao_partilhada'] = linhas
bell = np.zeros((4, 4), complex); bell[np.ix_([0, 3], [0, 3])] = .5
R['7b_com_coerencia_desce'] = {'par puro maximamente emaranhado: S/S_max': round(S(bell) / np.log(4), 12), 'o mesmo par sem a coerencia (registro classico)': round(S(np.diag(np.diag(bell))) / np.log(4), 12)}

# 8) negar os pesos dos dois lados (X em cada lado): o par ligado continua o mesmo; o átomo vira outro
XX = np.kron(X, X); e = np.array([1., -1., -1., 1.]); linhas = []
for g in (.25, 1., 2., 3., 5.):
    q = np.exp(g * e); r = np.diag(q / q.sum()).astype(complex); x = 1 / (1 + np.exp(2 * g))
    linhas.append({'g/T': g, 'residuo do par negado': float(np.linalg.norm(XX @ r @ XX - r)), 'S/S_max pela formula 1/2 + h(x)/(2 ln 2)': round(.5 + H([x, 1 - x]) / (2 * np.log(2)), 6)})
R['8_negar_os_dois_lados'] = linhas

aqui = os.path.dirname(os.path.abspath(__file__)); json.dump(R, open(os.path.join(aqui, 'RESULTADO_bancada_da_negacao.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for a, b in R.items(): print(a); print('\n'.join('   ' + json.dumps(x, ensure_ascii=False) for x in (b if isinstance(b, list) else [{p: q} for p, q in b.items()])))
