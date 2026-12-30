# -*- coding: utf-8 -*-
"""A bancada do «lendo»: a frase do autor, de 29/12/2026, sobre o menor observador, em contas pequenas.

O que este teste decide: se, em dimensão finita, (1) só o conjugado lê um sistema quântico inteiro sem tocar nele; (2) o operador de Tomita de um
sistema quântico pede outro lado do seu tamanho, e é só a troca J, com a conjugação complexa, no vetor em que cada lado é o Um absoluto; (3) no zero da
direção, o fluxo de um lado sozinho está parado e o do par move os dois lados exatamente quando há ligação; (4) num par que a troca deixa o mesmo, um
lado lê o outro no mesmo passo.
O que derrubaria a frase: um sistema quântico sozinho com leitor que não toca e não é a unidade; um par ligado, no zero da direção, com o
fluxo parado; um par sem ligação, no zero da direção, com o fluxo correndo.
O que não decide: se alguém sente; o que a natureza faz; dimensão infinita."""
import json, os, sys, numpy as np
D = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(20261229); R = {}
I = np.eye; X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1]).astype(complex); nor = np.linalg.norm
def estado(d):
    g = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); r = g @ g.conj().T + .05 * I(d); return r / np.trace(r).real
def fun(r, f): w, v = np.linalg.eigh(r); return (v * f(w)) @ v.conj().T
def fluxo(r, t, a): u = fun(r, lambda w: np.exp(1j * t * np.log(w))); return u @ a @ u.conj().T
def troca(d): P = np.zeros((d * d, d * d)); [P.__setitem__((i * d + j, j * d + i), 1) for i in range(d) for j in range(d)]; return P
def lados(r, d): q = r.reshape(d, d, d, d); return np.einsum('ijkj->ik', q), np.einsum('ijil->jl', q)
def S(r): w = np.linalg.eigvalsh(r); w = w[w > 1e-300]; return float(-(w * np.log(w)).sum())
def base(d):
    for i in range(d):
        for j in range(d): e = np.zeros((d, d), complex); e[i, j] = 1; yield e
def leitores(ger, m):   # dimensao do comutante de uma familia de operadores em C^m
    A = np.vstack([np.kron(g, I(m)) - np.kron(I(m), g.T) for g in ger]); return int(m * m - np.linalg.matrix_rank(A, tol=1e-9))

# 1. quem lê sem tocar: a dimensão do comutante
R['1_quem_le_sem_tocar'] = {'sozinho, d = 2, 3, 4': [leitores(list(base(d)), d) for d in (2, 3, 4)],
    'no par, d = 2, 3': [leitores([np.kron(a, I(d)) for a in base(d)], d * d) for d in (2, 3)],
    'leitor menor que o observado, 3 x 2': leitores([np.kron(a, I(2)) for a in base(3)], 6),
    'registro classico sozinho, d = 2, 3, 4': [leitores([np.diag(v).astype(complex) for v in I(d)], d) for d in (2, 3, 4)]}
# 1b. o operador de Tomita sozinho: em M_d agindo em C^d, a -> a psi perde matrizes, e ha a com a psi = 0 e a* psi != 0; no par, nao perde nada
def posto(vet, ger): return int(np.linalg.matrix_rank(np.array([g @ vet for g in ger]), tol=1e-9))
def sem_S(d):
    p = rng.normal(size=d) + 1j * rng.normal(size=d); c = rng.normal(size=d) + 1j * rng.normal(size=d); c -= p * (p.conj() @ c) / (p.conj() @ p); a = np.outer(p, c.conj()); return float(nor(a @ p)), float(nor(a.conj().T @ p))
def par(d): return [np.kron(a, I(d)) for a in base(d)]
R['1b_o_operador_de_tomita'] = {'sozinho: [posto de a psi, d*d]': [[posto(rng.normal(size=d) + 1j * rng.normal(size=d), list(base(d))), d * d] for d in (2, 3, 4)],
    'sozinho: [|a psi|, |a* psi|]': [sem_S(d) for d in (2, 3, 4)], 'no par, vetor de um estado fiel: [posto, d*d]': [[posto(fun(estado(d), np.sqrt).ravel(), par(d)), d * d] for d in (2, 3)],
    'no par, vetor produto: [posto, d*d]': [[posto(np.kron(I(d)[0], I(d)[0]), par(d)), d * d] for d in (2, 3)], 'registro classico sozinho: [posto, d]': [[posto(np.sqrt(rng.dirichlet(np.ones(d))), [np.diag(v) for v in I(d)]), d] for d in (2, 3, 4)]}
# 1c. o par fisico: que tamanho o outro lado precisa ter, e o vetor Om = soma |ii>/sqrt(d): cada lado I/d, S_Om = troca com a conjugacao complexa
def par2(d, m): return [np.kron(a, I(m)) for a in base(d)]
def bell(d): return (I(d) / d**.5).ravel().astype(complex)
def em_Om(d):
    o = bell(d); P = troca(d); c = max(nor(np.kron(a.conj().T, I(d)) @ o - (P @ (np.kron(a, I(d)) @ o)).conj()) for a in base(d)); l = lados(np.outer(o, o.conj()), d); return float(max(c, nor(l[0] - I(d) / d), nor(l[1] - I(d) / d)))
R['1c_o_par_fisico'] = {'[d, m, posto de (a x 1) Om, d*d]': [[d, m, posto(rng.normal(size=d * m) + 1j * rng.normal(size=d * m), par2(d, m)), d * d] for d, m in ((2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (4, 3), (4, 4))],
    'maior erro de S_Om = troca com conjugacao e dos lados I/d, d = 2, 3, 4': max(em_Om(d) for d in (2, 3, 4))}
# 2. a unidade dá o mesmo número em todo estado; qualquer outro operador distingue dois estados
r = [np.trace(estado(3) @ (.7 * I(3))).real for _ in range(200)]; h = estado(3) - I(3) / 3; q = [np.trace(estado(3) @ h).real for _ in range(200)]
R['2_a_unidade_nao_nomeia'] = {'espalhamento da unidade em 200 estados': float(np.ptp(r)), 'espalhamento de outro operador': float(np.ptp(q))}
# 3. o operador de Tomita, S y = Om^-1 y* Om, contra J y = y*
def desvio(r):
    om = fun(r, np.sqrt); oi = np.linalg.inv(om); return max(nor(oi @ y.conj().T @ om - y.conj().T) for y in base(len(r)))
R['3_S_igual_a_J'] = {'no Um absoluto, d = 2, 3, 4': [float(desvio(I(d) / d)) for d in (2, 3, 4)], 'o menor desvio em 300 estados sorteados': float(min(desvio(estado(d)) for d in (2, 3, 4) for _ in range(100)))}
# 4. lendo: pares com cada lado em I/d. Sem ligação: I/d². Com ligação: pesos de Bell sorteados (d = 2) e registro permutado (d = 3)
B = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0]], complex) / 2**.5
def par_ligado(d):
    if d == 2: p = rng.dirichlet(np.ones(4)) * .96 + .01; return sum(x * np.outer(b, b.conj()) for x, b in zip(p, B))
    p = rng.dirichlet(np.ones(6)) * .94 + .01; Q = np.zeros((3, 3)); from itertools import permutations
    for x, s in zip(p, permutations(range(3))): Q[range(3), s] += x
    return np.diag((Q / 3).ravel()).astype(complex)
def anda(r, d): return min(max(nor(fluxo(r, t, x) - x) for t in (.3, 1., 2.7) for x in l) for l in ([np.kron(a, I(d)) for a in base(d)], [np.kron(I(d), a) for a in base(d)]))   # o lado que menos anda
L = []
for d in (2, 3):
    for _ in range(60):
        r = par_ligado(d); a, b = lados(r, d); L.append((d, max(nor(a - I(d) / d), nor(b - I(d) / d)), 2 * np.log(d) - S(r), anda(r, d), max(nor(fluxo(a, t, e) - e) for t in (1., 2.7) for e in base(d))))
R['4_lendo'] = {'pares ligados': len(L), 'maior erro dos lados contra I/d': float(max(x[1] for x in L)), 'menor informacao partilhada': float(min(x[2] for x in L)),
    'menor andamento de um lado no fluxo do par': float(min(x[3] for x in L)), 'maior andamento do lado sozinho': float(max(x[4] for x in L)), 'par sem ligacao, I/d2: andamento': [float(anda(I(d * d) / d**2, d)) for d in (2, 3)]}
# 5. fora do zero, sozinho: o fluxo anda, mas não há leitor (item 1)
r = np.diag([.8901, .1099]).astype(complex); R['5_atomo_sozinho_fora_do_zero'] = {'andamento': float(max(nor(fluxo(r, 1., e) - e) for e in base(2))), 'leitores': leitores(list(base(2)), 2)}
# 6. um lê o outro no mesmo passo: J s_t(x) J = s_t(J x J) quando J r J = r; e o controle sem a simetria
def passo(r, d, t=1.3): P = troca(d); return max(nor(P @ fluxo(r, t, x) @ P - fluxo(r, t, P @ x @ P)) for x in [np.kron(a, I(d)) for a in base(d)])
sim = []
for _ in range(40): r = estado(4); P = troca(2); sim.append(passo((r + P @ r @ P) / 2, 2))
R['6_mesmo_passo'] = {'maior desvio com a simetria': float(max(sim)), 'menor desvio em 40 estados sem a simetria': float(min(passo(estado(4), 2) for _ in range(40)))}
# 7. os dois spins: r ~ exp(-g ZZ/T). s_t(X x 1) = cos(2gt/T) X x 1 + sin(2gt/T) Y x Z
E = []
for gT in (.25, 1, 2, 3, 5, -1):
    w = np.exp(-gT * np.diag(np.kron(Z, Z)).real); r = np.diag(w / w.sum()).astype(complex)
    for t in np.linspace(0, 4, 9): E.append(nor(fluxo(r, t, np.kron(X, I(2))) - np.cos(2 * gT * t) * np.kron(X, I(2)) - np.sin(2 * gT * t) * np.kron(Y, Z)))
R['7_dois_spins'] = {'maior erro da formula': float(max(E)), 'volta completa em t = pi T/g': float(nor(fluxo(np.diag((lambda w: w / w.sum())(np.exp(-np.diag(np.kron(Z, Z)).real))).astype(complex), np.pi, np.kron(X, I(2))) - np.kron(X, I(2))))}
# 8. registro clássico: lê a si mesmo sem se tocar, mas o fluxo dele está parado
w = rng.dirichlet(np.ones(4)); r = np.diag(w).astype(complex); R['8_registro_classico'] = {'andamento dos observaveis diagonais': float(max(nor(fluxo(r, t, np.diag(v).astype(complex)) - np.diag(v)) for v in I(4) for t in (1., 2.7)))}
v = R; T = v['1b_o_operador_de_tomita']; ok = [all(x == [d, d * d] for x, d in zip(T['sozinho: [posto de a psi, d*d]'], (2, 3, 4))) and all(x < 1e-12 < 1e-2 < y for x, y in T['sozinho: [|a psi|, |a* psi|]']),
    all(x == y for x, y in T['no par, vetor de um estado fiel: [posto, d*d]']) and all(x < y for x, y in T['no par, vetor produto: [posto, d*d]']) and all(x == y for x, y in T['registro classico sozinho: [posto, d]']),
    all((r == q) == (m >= d) for d, m, r, q in v['1c_o_par_fisico']['[d, m, posto de (a x 1) Om, d*d]']) and v['1c_o_par_fisico']['maior erro de S_Om = troca com conjugacao e dos lados I/d, d = 2, 3, 4'] < 1e-12,
    v['1_quem_le_sem_tocar']['sozinho, d = 2, 3, 4'] == [1, 1, 1], v['1_quem_le_sem_tocar']['no par, d = 2, 3'] == [4, 9], v['1_quem_le_sem_tocar']['leitor menor que o observado, 3 x 2'] == 4,
    v['2_a_unidade_nao_nomeia']['espalhamento da unidade em 200 estados'] < 1e-12 < 1e-3 < v['2_a_unidade_nao_nomeia']['espalhamento de outro operador'],
    max(v['3_S_igual_a_J']['no Um absoluto, d = 2, 3, 4']) < 1e-12 and v['3_S_igual_a_J']['o menor desvio em 300 estados sorteados'] > 1e-3,
    v['4_lendo']['maior erro dos lados contra I/d'] < 1e-12 and v['4_lendo']['menor informacao partilhada'] > 1e-6 and v['4_lendo']['menor andamento de um lado no fluxo do par'] > 1e-3 and v['4_lendo']['maior andamento do lado sozinho'] < 1e-10 and max(v['4_lendo']['par sem ligacao, I/d2: andamento']) < 1e-12,
    v['5_atomo_sozinho_fora_do_zero']['andamento'] > .1 and v['5_atomo_sozinho_fora_do_zero']['leitores'] == 1, v['6_mesmo_passo']['maior desvio com a simetria'] < 1e-10 and v['6_mesmo_passo']['menor desvio em 40 estados sem a simetria'] > 1e-3,
    v['7_dois_spins']['maior erro da formula'] < 1e-12 and v['7_dois_spins']['volta completa em t = pi T/g'] < 1e-12, v['8_registro_classico']['andamento dos observaveis diagonais'] < 1e-12]
R['conferencias'] = [bool(x) for x in ok]; R['veredito'] = 'A_FRASE_FECHA_EM_DIMENSAO_FINITA' if all(ok) else 'HA_CASO_CONTRA'
s = json.dumps(R, ensure_ascii=False, indent=1); print(s); open(os.path.join(D, 'RESULTADO_bancada_do_lendo.json'), 'w', encoding='utf-8', newline='\n').write(s); sys.exit(0 if all(ok) else 1)
