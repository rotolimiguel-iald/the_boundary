"""Colisões de nomes entre módulos Lean candidatos e o kernel selado (v419).

Uso:
    python colisoes_de_nomes.py <TGLExt_selado> <TGLExt_com_candidatos>

Os dois argumentos são pastas `TGLExt` (a do selo e a da branch com os candidatos).
O script lê os arquivos `.lean`, acompanha `namespace`/`end`, e junta os nomes completos
das declarações públicas (theorem, lemma, def, abbrev, structure, inductive, class,
instance nomeada, opaque). Imprime:

1. os módulos candidatos que declaram um nome que outro módulo (selado ou candidato)
   também declara: esses não podem ser importados juntos na raiz `TGLExt.lean`;
2. os módulos candidatos sem colisão que importam, direta ou indiretamente, um módulo
   com colisão.

É levantamento por texto (não roda o Lean): conferir no build da raiz.
"""
import collections
import os
import re
import sys

PAT_NS = re.compile(r"^\s*namespace\s+([\w.'’]+)")
PAT_END = re.compile(r"^\s*end(\s+[\w.'’]+)?\s*$")
PAT_SEC = re.compile(r"^\s*(noncomputable\s+)?section\b")
PAT_DECL = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)?(?:(?:protected|noncomputable|unsafe|partial|nonrec)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|inductive|class|instance|opaque|axiom)\s+([^\s:({\[]+)")
PAT_IMP = re.compile(r"^import\s+(\S+)", re.M)


def modulos(raiz):
    out = {}
    base = os.path.dirname(os.path.abspath(raiz))
    for dp, _, fn in os.walk(raiz):
        for f in fn:
            if f.endswith('.lean'):
                p = os.path.join(dp, f)
                out[os.path.relpath(p, base)[:-5].replace(os.sep, '.')] = p
    return out


def declaracoes(caminho):
    pilha, em_comentario, nomes = [], False, []
    for linha in open(caminho, encoding='utf-8').read().split('\n'):
        if em_comentario:
            if '-/' in linha:
                em_comentario = False
            continue
        if linha.lstrip().startswith('/-') and '-/' not in linha:
            em_comentario = True
            continue
        if re.match(r'^\s*private\s', linha):
            continue
        m = PAT_NS.match(linha)
        if m:
            pilha.append(('ns', m.group(1)))
            continue
        if PAT_SEC.match(linha):
            pilha.append(('sec', ''))
            continue
        if PAT_END.match(linha):
            if pilha:
                pilha.pop()
            continue
        m = PAT_DECL.match(linha)
        if m:
            tipo, nome = m.group(1), m.group(2)
            if tipo == 'instance' and nome[0] in ':([':
                continue
            ns = '.'.join(x[1] for x in pilha if x[0] == 'ns')
            nomes.append(nome[7:] if nome.startswith('_root_.') else (ns + '.' + nome if ns else nome))
    return nomes


def main():
    selado, cand = modulos(sys.argv[1]), modulos(sys.argv[2])
    novos = {m: p for m, p in cand.items() if m not in selado}
    donos = collections.defaultdict(set)
    for m, p in list(selado.items()) + list(novos.items()):
        for d in declaracoes(p):
            donos[d].add(m)
    ruins = collections.defaultdict(collections.Counter)
    for m, p in novos.items():
        for d in declaracoes(p):
            for o in donos[d] - {m}:
                ruins[m][o] += 1
    print('# Módulos candidatos com colisão de nomes (%d de %d novos)' % (len(ruins), len(novos)))
    for m in sorted(ruins):
        alvo = ', '.join('%s%s (%d)' % (o, ' [selado]' if o in selado else '', n)
                         for o, n in ruins[m].most_common(4))
        print('%s -> %s' % (m, alvo))
    imp = {m: [i for i in PAT_IMP.findall(open(p, encoding='utf-8').read()) if i in novos]
           for m, p in novos.items()}
    memo = {}

    def fecho(m):
        if m not in memo:
            memo[m] = set()
            for i in imp.get(m, []):
                memo[m] |= {i} | fecho(i)
        return memo[m]
    print('\n# Módulos sem colisão que importam módulo com colisão')
    for m in sorted(novos):
        if m not in ruins and fecho(m) & set(ruins):
            print('%s <- %s' % (m, ', '.join(sorted(fecho(m) & set(ruins)))))


if __name__ == '__main__':
    main()
