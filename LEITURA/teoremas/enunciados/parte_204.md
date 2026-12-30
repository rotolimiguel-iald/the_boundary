<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 204 of 224 · parte 204 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_203.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_205.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ODAGDaEliminacao` · v421 · 1319 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ODAGDaEliminacao.lean)

> # DAG da eliminação sem distribuir os ramos
>
> Um circuito booleano guarda `E` e `OU` sem transformar a disjunção dos ramos num produto de
> cláusulas. A restrição substitui uma letra; a eliminação forma a disjunção das duas fibras.
> A correção é provada na avaliação: os decisores do DAG (direto, canônico, nomeado, indexado, internado, por
> hash, por suporte, memoizado, topológico, canônico, compactado, canônico desde a entrada e internamente
> canônico) devolvem exatamente `SAT` (nos de valor opcional, `some true` exatamente em `SAT`).
>
> Na fita, as peças da execução são máquinas TM2 com relógio polinomial: a procura de um nó numa tabela
> codificada (`procuraNo_computaEmTempoPolinomial`), a cópia da tabela, o interning de um nó, as células
> canônicas `internoE` e `internoOU`, a volta do laço pós-fixado que interna um DAG codificado
> (`rodada_computaEmTempoPolinomial`) e o leitor do bit da resposta (`leitorResposta_computaEmTempoPolinomial`).
> A eliminação das letras não é feita na fita: para cada decisor, existir uma TM2 polinomial que o compute na
> entrada crua é exatamente `AFronteira` (`fronteiraDoSuporte_e_fronteira`,
> `fronteiraDoCompactadoCanonico_e_fronteira`, `fronteiraDoDag_e_fronteira`,
> `fronteiraDoCompactadoCanonicoInterno_e_fronteira`), e escrever em tempo polinomial o DAG constante da
> resposta também (`escritorRespostaZero_e_fronteira`).
>
> As cotas provadas são superiores: uma eliminação canônica no máximo duplica o circuito e acrescenta um nó
> (`tamanho_eliminaCanon`); a tabela indexada fica em `2^n·(tamanho (dagFormula f) + 1)` nós
> (`tabela_indexada_tamanho`); na ordem intercalada x₀, y₀, x₁, y₁, … das igualdades, partindo de um estado
> limpo e sem repetição, toda tabela fica em 24·(número de pares) + 5 (`cota_take_ordemPares`). As condições
> de cota polinomial das tabelas em toda fórmula ficam como proposições; a de toda lista de letras e a dos
> prefixos da ordem natural são refutadas em `ACotaDosEstadosCanonicosNaoExiste` e
> `ACotaNosPrefixosNaoExiste`. Não há cota polinomial do decisor em toda fórmula; `AFronteira` segue [OPEN].

**instance** `(instance)`

> Igualdade computável das letras para a canonicalização estrutural.

```lean
local instance : DecidableEq (Literal n) := fun a b => by
  rcases a with ⟨i, s⟩
  rcases b with ⟨j, t⟩
  exact decidable_of_iff (i = j ∧ s = t) (by simp)
```

**instance** `(instance)`

> Igualdade booleana computável das letras, adequada ao mapa hash.

```lean
local instance : BEq (Literal n) := ⟨fun a b => decide (a = b)⟩
```

**instance** `(instance)`

```lean
local instance : ReflBEq (Literal n) where
  rfl := by intro a; simp [BEq.beq]
```

**instance** `(instance)`

```lean
local instance : LawfulBEq (Literal n) where
  eq_of_beq := by
    intro a b h
    exact of_decide_eq_true h
```

**instance** `(instance)`

> Hash estrutural da letra por coordenada e sinal.

```lean
local instance : Hashable (Literal n) where
  hash l := hash (l.var.val, l.pos)
```

**instance** `(instance)`

```lean
local instance : LawfulHashable (Literal n) where
  hash_eq := by
    intro a b h
    have hab : a = b := of_decide_eq_true h
    subst b
    rfl
```

**inductive** `TGLExt.ODAGDaEliminacao.Dag`

> Circuito booleano com as letras da fórmula, sem expansão para CNF.

```lean
inductive Dag (n : ℕ) where
  | falso
  | verdadeiro
  | letra (l : Literal n)
  | e (a b : Dag n)
  | ou (a b : Dag n)
  deriving DecidableEq
```

**def** `TGLExt.ODAGDaEliminacao.avalia`

> Avaliação do circuito numa palavra.

```lean
def avalia (x : Fin n → Bool) : Dag n → Bool
  | .falso => false
  | .verdadeiro => true
  | .letra l => l.vale x
  | .e a b => avalia x a && avalia x b
  | .ou a b => avalia x a || avalia x b
```

**def** `TGLExt.ODAGDaEliminacao.dagClausula`

> Uma cláusula vira uma disjunção, sem produto.

```lean
def dagClausula : Clausula n → Dag n
  | [] => .falso
  | l :: c => .ou (.letra l) (dagClausula c)
```

**def** `TGLExt.ODAGDaEliminacao.dagFormula`

> Uma fórmula vira uma conjunção, sem eliminação ou expansão.

```lean
def dagFormula : CNF n → Dag n
  | [] => .verdadeiro
  | c :: f => .e (dagClausula c) (dagFormula f)
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_dagClausula` (proof elided · prova elidida)

> A cláusula e seu circuito têm a mesma leitura.

```lean
theorem avalia_dagClausula (x : Fin n → Bool) (c : Clausula n) :
    avalia x (dagClausula c) = satisfeita c x := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_dagFormula` (proof elided · prova elidida)

> A fórmula e seu circuito têm a mesma leitura.

```lean
theorem avalia_dagFormula (x : Fin n → Bool) (f : CNF n) :
    avalia x (dagFormula f) = passes f x := …
```

**theorem** `TGLExt.ODAGDaEliminacao.dagFormula_sat` (proof elided · prova elidida)

> O circuito lê exatamente a satisfazibilidade da fórmula.

```lean
theorem dagFormula_sat (f : CNF n) :
    (∃ x : Fin n → Bool, avalia x (dagFormula f) = true) ↔ SAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.restringe`

> Restringir uma letra dentro do circuito, sem reconstruir a fórmula.

```lean
def restringe (i : Fin n) (b : Bool) : Dag n → Dag n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => if l.var = i then (if b = l.pos then .verdadeiro else .falso) else .letra l
  | .e a c => .e (restringe i b a) (restringe i b c)
  | .ou a c => .ou (restringe i b a) (restringe i b c)
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_restringe` (proof elided · prova elidida)

> A restrição do circuito é a atualização da palavra.

```lean
theorem avalia_restringe (x : Fin n → Bool) (i : Fin n) (b : Bool) (d : Dag n) :
    avalia x (restringe i b d) = avalia (Function.update x i b) d := …
```

**def** `TGLExt.ODAGDaEliminacao.elimina`

> A eliminação existencial é uma disjunção de fibras, não um merge de cláusulas.

```lean
def elimina (i : Fin n) (d : Dag n) : Dag n :=
  .ou (restringe i false d) (restringe i true d)
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_elimina` (proof elided · prova elidida)

> Correção da eliminação: alguma das duas faces vale exatamente quando existe um valor para a letra.

```lean
theorem avalia_elimina (x : Fin n → Bool) (i : Fin n) (d : Dag n) :
    avalia x (elimina i d) = true ↔ ∃ b, avalia (Function.update x i b) d = true := …
```

**def** `TGLExt.ODAGDaEliminacao.concordaFora`

> Duas palavras concordam fora de uma lista de letras.

```lean
def concordaFora (is : List (Fin n)) (x y : Fin n → Bool) : Prop :=
  ∀ i, i ∉ is → y i = x i
```

**def** `TGLExt.ODAGDaEliminacao.eliminaLista`

> Eliminação sucessiva das letras da lista.

```lean
def eliminaLista : List (Fin n) → Dag n → Dag n
  | [], d => d
  | i :: is, d => eliminaLista is (elimina i d)
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_eliminaLista` (proof elided · prova elidida)

> A eliminação de uma lista abre exatamente os valores dessas letras e preserva as demais.

```lean
theorem avalia_eliminaLista (is : List (Fin n)) (d : Dag n) (x : Fin n → Bool) :
    avalia x (eliminaLista is d) = true ↔
      ∃ y, concordaFora is x y ∧ avalia y d = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_eliminaTodas` (proof elided · prova elidida)

> Depois de eliminar todas as letras, a leitura não depende mais da palavra inicial.

```lean
theorem avalia_eliminaTodas (d : Dag n) (x : Fin n → Bool) :
    avalia x (eliminaLista (List.finRange n) d) = true ↔ ∃ y, avalia y d = true := …
```

**def** `TGLExt.ODAGDaEliminacao.decideDAG`

> O decisor completo no DAG: elimina todas as letras e lê o terminal.

```lean
def decideDAG (f : CNF n) : Bool :=
  avalia (fun _ => false) (eliminaLista (List.finRange n) (dagFormula f))
```

**theorem** `TGLExt.ODAGDaEliminacao.decideDAG_e_sat` (proof elided · prova elidida)

> O decisor do DAG é exatamente SAT, sem `search`.

```lean
theorem decideDAG_e_sat (f : CNF n) : decideDAG f = true ↔ SAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.eCanon`

> Conjunção canônica: constantes e ramos iguais não geram trabalho novo.

```lean
def eCanon : Dag n → Dag n → Dag n
  | .falso, _ => .falso
  | _, .falso => .falso
  | .verdadeiro, d => d
  | d, .verdadeiro => d
  | a, b => if a = b then a else .e a b
```

**def** `TGLExt.ODAGDaEliminacao.ouCanon`

> Disjunção canônica: constantes e ramos iguais não geram trabalho novo.

```lean
def ouCanon : Dag n → Dag n → Dag n
  | .verdadeiro, _ => .verdadeiro
  | _, .verdadeiro => .verdadeiro
  | .falso, d => d
  | d, .falso => d
  | a, b => if a = b then a else .ou a b
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_eCanon` (proof elided · prova elidida)

> A conjunção canônica preserva a leitura.

```lean
theorem avalia_eCanon (x : Fin n → Bool) (a b : Dag n) :
    avalia x (eCanon a b) = (avalia x a && avalia x b) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_ouCanon` (proof elided · prova elidida)

> A disjunção canônica preserva a leitura.

```lean
theorem avalia_ouCanon (x : Fin n → Bool) (a b : Dag n) :
    avalia x (ouCanon a b) = (avalia x a || avalia x b) := …
```

**def** `TGLExt.ODAGDaEliminacao.canon`

> Canonicalização recursiva do circuito.

```lean
def canon : Dag n → Dag n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b => eCanon (canon a) (canon b)
  | .ou a b => ouCanon (canon a) (canon b)
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_canon` (proof elided · prova elidida)

> A canonicalização não muda nenhuma leitura.

```lean
theorem avalia_canon (x : Fin n → Bool) (d : Dag n) :
    avalia x (canon d) = avalia x d := …
```

**def** `TGLExt.ODAGDaEliminacao.eliminaCanon`

> Eliminação seguida de canonicalização.

```lean
def eliminaCanon (i : Fin n) (d : Dag n) : Dag n :=
  canon (elimina i d)
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_eliminaCanon` (proof elided · prova elidida)

> A eliminação canonicalizada conserva a semântica existencial.

```lean
theorem avalia_eliminaCanon (x : Fin n → Bool) (i : Fin n) (d : Dag n) :
    avalia x (eliminaCanon i d) = true ↔ ∃ b, avalia (Function.update x i b) d = true := …
```

**def** `TGLExt.ODAGDaEliminacao.eliminaListaCanonica`

> Eliminação completa canonicalizando depois de cada ato.

```lean
def eliminaListaCanonica : List (Fin n) → Dag n → Dag n
  | [], d => d
  | i :: is, d => eliminaListaCanonica is (eliminaCanon i d)
```

**theorem** `TGLExt.ODAGDaEliminacao.eliminaLista_respeita` (proof elided · prova elidida)

> A eliminação em lista depende apenas da leitura do circuito de entrada.

```lean
theorem eliminaLista_respeita (is : List (Fin n)) (a b : Dag n)
    (h : ∀ y, avalia y a = avalia y b) (x : Fin n → Bool) :
    avalia x (eliminaLista is a) = avalia x (eliminaLista is b) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_eliminaListaCanonica` (proof elided · prova elidida)

> Canonicalizar depois de cada ato não muda o resultado da eliminação completa.

```lean
theorem avalia_eliminaListaCanonica (is : List (Fin n)) (d : Dag n) (x : Fin n → Bool) :
    avalia x (eliminaListaCanonica is d) = avalia x (eliminaLista is d) := …
```

**def** `TGLExt.ODAGDaEliminacao.decideDAGCanonica`

> O decisor completo com canonicalização depois de cada eliminação.

```lean
def decideDAGCanonica (f : CNF n) : Bool :=
  avalia (fun _ => false) (eliminaListaCanonica (List.finRange n) (dagFormula f))
```

**theorem** `TGLExt.ODAGDaEliminacao.decideDAGCanonica_e_sat` (proof elided · prova elidida)

> O decisor canonicalizado é o mesmo decisor SAT.

```lean
theorem decideDAGCanonica_e_sat (f : CNF n) : decideDAGCanonica f = true ↔ SAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.subDags`

> Todos os subcircuitos de um DAG, deduplicados por igualdade estrutural computável.

```lean
def subDags : Dag n → List (Dag n)
  | .falso => [.falso]
  | .verdadeiro => [.verdadeiro]
  | .letra l => [.letra l]
  | .e a b => ((.e a b) :: (subDags a ++ subDags b)).dedup
  | .ou a b => ((.ou a b) :: (subDags a ++ subDags b)).dedup
```

**theorem** `TGLExt.ODAGDaEliminacao.mem_subDags` (proof elided · prova elidida)

> A raiz está entre seus próprios nomes.

```lean
theorem mem_subDags (d : Dag n) : d ∈ subDags d := …
```

**def** `TGLExt.ODAGDaEliminacao.tabela`

> A tabela computável de nomes únicos.

```lean
def tabela (d : Dag n) : List (Dag n) := subDags d
```

**theorem** `TGLExt.ODAGDaEliminacao.tabela_nodup` (proof elided · prova elidida)

> A tabela não repete nomes.

```lean
theorem tabela_nodup (d : Dag n) : (tabela d).Nodup := …
```

**theorem** `TGLExt.ODAGDaEliminacao.mem_tabela` (proof elided · prova elidida)

> A raiz está na tabela.

```lean
theorem mem_tabela (d : Dag n) : d ∈ tabela d := …
```

**def** `TGLExt.ODAGDaEliminacao.indiceDe`

> Índice estrutural de um nome numa lista.

```lean
def indiceDe (d : Dag n) : List (Dag n) → ℕ
  | [] => 0
  | a :: as => if a = d then 0 else indiceDe d as + 1
```

**theorem** `TGLExt.ODAGDaEliminacao.getElem?_indiceDe` (proof elided · prova elidida)

> O índice de um nome presente devolve esse mesmo nome.

```lean
theorem getElem?_indiceDe (d : Dag n) (t : List (Dag n)) (h : d ∈ t) :
    t[indiceDe d t]? = some d := …
```

**def** `TGLExt.ODAGDaEliminacao.nomeia`

> O nome numérico da raiz na sua tabela única.

```lean
def nomeia (d : Dag n) : ℕ := indiceDe d (tabela d)
```

**def** `TGLExt.ODAGDaEliminacao.avaliaNome`

> A leitura de um nome pela tabela.

```lean
def avaliaNome (x : Fin n → Bool) (d : Dag n) : Option Bool :=
  ((tabela d)[nomeia d]?).map (avalia x)
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_nomeia` (proof elided · prova elidida)

> O nome da raiz devolve exatamente a leitura da raiz.

```lean
theorem avalia_nomeia (x : Fin n → Bool) (d : Dag n) :
    avaliaNome x d = some (avalia x d) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_nomeia_canon` (proof elided · prova elidida)

> Nomear o circuito canonicalizado preserva a leitura original.

```lean
theorem avalia_nomeia_canon (x : Fin n → Bool) (d : Dag n) :
    avaliaNome x (canon d) = some (avalia x d) := …
```

**def** `TGLExt.ODAGDaEliminacao.leituraNomeada`

> A fórmula lida pelo nome do circuito final, depois de toda a eliminação canonicalizada.

```lean
def leituraNomeada (f : CNF n) : Option Bool :=
  avaliaNome (fun _ => false) (eliminaListaCanonica (List.finRange n) (dagFormula f))
```

**theorem** `TGLExt.ODAGDaEliminacao.leituraNomeada_e_sat` (proof elided · prova elidida)

> A leitura nomeada da fórmula é exatamente SAT.

```lean
theorem leituraNomeada_e_sat (f : CNF n) : leituraNomeada f = some true ↔ SAT f := …
```

**inductive** `TGLExt.ODAGDaEliminacao.No`

> Nó armazenado: os filhos são índices, não subcircuitos copiados.

```lean
inductive No (n : ℕ) where
  | falso
  | verdadeiro
  | letra (l : Literal n)
  | e (a b : ℕ)
  | ou (a b : ℕ)
  deriving DecidableEq, Hashable
```

**instance** `(instance)`

> Igualdade booleana dos nós, decidida pela igualdade estrutural.

```lean
local instance : BEq (No n) := ⟨fun a b => decide (a = b)⟩
```

**instance** `(instance)`

```lean
local instance : ReflBEq (No n) where
  rfl := by intro a; simp [BEq.beq]
```

**instance** `(instance)`

```lean
local instance : LawfulBEq (No n) where
  eq_of_beq := by
    intro a b h
    exact of_decide_eq_true h
```

**instance** `(instance)`

```lean
local instance : PartialEquivBEq (No n) where
  symm := by
    intro a b h
    have hab : a = b := of_decide_eq_true h
    subst b
    simp [BEq.beq]
  trans := by
    intro a b c hab hbc
    have hab' : a = b := of_decide_eq_true hab
    have hbc' : b = c := of_decide_eq_true hbc
    subst b
    subst c
    simp [BEq.beq]
```

**instance** `(instance)`

```lean
local instance : EquivBEq (No n) := ⟨⟩
```

**instance** `(instance)`

```lean
local instance : LawfulHashable (No n) where
  hash_eq := by
    intro a b h
    have hab : a = b := of_decide_eq_true h
    subst b
    rfl
```

**def** `TGLExt.ODAGDaEliminacao.Extensao`

> Uma tabela é extensão de outra quando só acrescenta nomes ao fim.

```lean
def Extensao (a b : List (No n)) : Prop := ∃ extra, b = a ++ extra
```

**theorem** `TGLExt.ODAGDaEliminacao.extensao_refl` (proof elided · prova elidida)

```lean
theorem extensao_refl (t : List (No n)) : Extensao t t := …
```

**theorem** `TGLExt.ODAGDaEliminacao.extensao_trans` (proof elided · prova elidida)

```lean
theorem extensao_trans {a b c : List (No n)} :
    Extensao a b → Extensao b c → Extensao a c := …
```

**theorem** `TGLExt.ODAGDaEliminacao.extensao_getElem?` (proof elided · prova elidida)

> Uma extensão preserva a leitura de todos os nomes antigos.

```lean
theorem extensao_getElem? {a b : List (No n)} (h : Extensao a b) (i : ℕ)
    (hi : i < a.length) : b[i]? = a[i]? := …
```

**def** `TGLExt.ODAGDaEliminacao.procuraNo`

> Busca estrutural que devolve a posição da primeira ocorrência, sem alterar a tabela.

```lean
def procuraNo (no : No n) : List (No n) → Option ℕ
  | [] => none
  | a :: as => if a = no then some 0 else (procuraNo no as).map fun i => i + 1
```

**theorem** `TGLExt.ODAGDaEliminacao.procuraNo_some` (proof elided · prova elidida)

> Uma posição encontrada é válida e aponta para o nó procurado.

```lean
theorem procuraNo_some (no : No n) (t : List (No n)) (i : ℕ)
    (h : procuraNo no t = some i) : i < t.length ∧ t[i]? = some no := …
```

**theorem** `TGLExt.ODAGDaEliminacao.procuraNo_append` (proof elided · prova elidida)

> A procura numa tabela acrescentada primeiro procura na tabela antiga.

```lean
theorem procuraNo_append (k no : No n) (t : List (No n)) :
    procuraNo k (t ++ [no]) =
      match procuraNo k t with
      | some i => some i
      | none => if no = k then some t.length else none := …
```

**def** `TGLExt.ODAGDaEliminacao.internoNo`

> Interning em duas fases: tabela intacta se encontra; acréscimo ao fim se não encontra.

```lean
def internoNo (no : No n) (t : List (No n)) : List (No n) × ℕ :=
  match procuraNo no t with
  | some i => (t, i)
  | none => (t ++ [no], t.length)
```

**theorem** `TGLExt.ODAGDaEliminacao.internoNo_extensao` (proof elided · prova elidida)

> O interning só estende a tabela.

```lean
theorem internoNo_extensao (no : No n) (t : List (No n)) :
    Extensao t (internoNo no t).1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoNo_getElem?` (proof elided · prova elidida)

> O nome devolvido pelo interning recupera exatamente o nó pedido.

```lean
theorem internoNo_getElem? (no : No n) (t : List (No n)) :
    (internoNo no t).1[(internoNo no t).2]? = some no := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoNo_limite` (proof elided · prova elidida)

> O índice devolvido pelo interning é válido na tabela resultante.

```lean
theorem internoNo_limite (no : No n) (t : List (No n)) :
    (internoNo no t).2 < (internoNo no t).1.length := …
```

**structure** `TGLExt.ODAGDaEliminacao.EstadoHash`

> Estado do interning hash, coerente com a procura estrutural na tabela.

```lean
structure EstadoHash (n : ℕ) where
  tabela : List (No n)
  mapa : Std.HashMap (No n) ℕ
  coerente : ∀ no, mapa.get? no = procuraNo no tabela
```

**def** `TGLExt.ODAGDaEliminacao.inicialHash`

> Estado hash vazio.

```lean
def inicialHash : EstadoHash n where
  tabela := []
  mapa := Std.HashMap.emptyWithCapacity
  coerente := by
    intro no
    simp [procuraNo]
```

**def** `TGLExt.ODAGDaEliminacao.internoHash`

> Interning com mapa hash: mesma tabela quando encontra, inserção ao fim quando não encontra.

```lean
def internoHash (no : No n) (s : EstadoHash n) : EstadoHash n × ℕ :=
  match hs : s.mapa.get? no with
  | some i => (s, i)
  | none =>
      ({ tabela := s.tabela ++ [no]
         mapa := s.mapa.insert no s.tabela.length
         coerente := by
           intro k
           have hs' : procuraNo no s.tabela = none := by
             rw [← s.coerente no]
             exact hs
           rw [Std.HashMap.get?_insert, procuraNo_append, s.coerente k]
           by_cases hnk : no = k
           · subst k
             simp [hs']
           · have hbeq : (no == k) = false := by simp [BEq.beq, hnk]
             cases hk : procuraNo k s.tabela with
             | some i => simp [hbeq]
             | none => simp [hbeq, hnk] },
       s.tabela.length)
```

**theorem** `TGLExt.ODAGDaEliminacao.hash_algum_none_absurdo` (proof elided · prova elidida)

> Uma consulta não pode dizer simultaneamente algum e nenhum.

```lean
theorem hash_algum_none_absurdo {s : EstadoHash n} {no : No n} {i : ℕ} :
    s.mapa[no]? = some i → s.mapa.get? no = none → False := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoHash_e_internoNo` (proof elided · prova elidida)

> O interning hash tem exatamente a mesma tabela e o mesmo ID que o interning por lista.

```lean
theorem internoHash_e_internoNo (no : No n) (s : EstadoHash n) :
    (internoHash no s).1.tabela = (internoNo no s.tabela).1 ∧
      (internoHash no s).2 = (internoNo no s.tabela).2 := …
```

**def** `TGLExt.ODAGDaEliminacao.internoDAG`

> Interning recursivo do circuito, com identidades estáveis e partilha de subcircuitos.

```lean
def internoDAG : Dag n → List (No n) → List (No n) × ℕ
  | .falso, t => internoNo .falso t
  | .verdadeiro, t => internoNo .verdadeiro t
  | .letra l, t => internoNo (.letra l) t
  | .e a b, t =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      internoNo (.e ra.2 rb.2) rb.1
  | .ou a b, t =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      internoNo (.ou ra.2 rb.2) rb.1
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAG_extensao` (proof elided · prova elidida)

> O interning do circuito só estende a tabela.

```lean
theorem internoDAG_extensao (d : Dag n) (t : List (No n)) :
    Extensao t (internoDAG d t).1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAG_limite` (proof elided · prova elidida)

> O índice da raiz do interning é válido.

```lean
theorem internoDAG_limite (d : Dag n) (t : List (No n)) :
    (internoDAG d t).2 < (internoDAG d t).1.length := …
```

**def** `TGLExt.ODAGDaEliminacao.noDaRaiz`

> O nó esperado na raiz de um interning.

```lean
def noDaRaiz (d : Dag n) (t : List (No n)) : No n :=
  match d with
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      .e ra.2 rb.2
  | .ou a b =>
      let ra := internoDAG a t
      let rb := internoDAG b ra.1
      .ou ra.2 rb.2
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAG_getElem?` (proof elided · prova elidida)

> O nome da raiz recupera exatamente o nó esperado.

```lean
theorem internoDAG_getElem? (d : Dag n) (t : List (No n)) :
    (internoDAG d t).1[(internoDAG d t).2]? = some (noDaRaiz d t) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.extensao_length` (proof elided · prova elidida)

> Uma extensão nunca diminui o comprimento da tabela.

```lean
theorem extensao_length {a b : List (No n)} (h : Extensao a b) : a.length ≤ b.length := …
```

**def** `TGLExt.ODAGDaEliminacao.filhosID`

> Validade de uma tabela cujos campos dos filhos são IDs absolutos.

```lean
def filhosID (no : No n) (i : ℕ) : Prop :=
  match no with
  | .e a b => a < i ∧ b < i
  | .ou a b => a < i ∧ b < i
  | _ => True
```

**def** `TGLExt.ODAGDaEliminacao.ValidaID`

> Em uma tabela válida por IDs, os filhos têm identidades anteriores ao pai.

```lean
def ValidaID (t : List (No n)) : Prop :=
  ∀ i no, t[i]? = some no → filhosID no i
```

**theorem** `TGLExt.ODAGDaEliminacao.validaID_snoc` (proof elided · prova elidida)

> Um pai com filhos anteriores pode ser acrescentado sem alterar os IDs antigos.

```lean
theorem validaID_snoc {t : List (No n)} {no : No n}
    (ht : ValidaID t) (hno : filhosID no t.length) : ValidaID (t ++ [no]) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoNo_validaID` (proof elided · prova elidida)

> O interning preserva a validade absoluta: reutilização devolve a tabela intacta.

```lean
theorem internoNo_validaID (no : No n) (t : List (No n))
    (ht : ValidaID t) (hno : filhosID no t.length) : ValidaID (internoNo no t).1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAG_validaID` (proof elided · prova elidida)

> O interning do DAG produz uma tabela válida por IDs absolutos.

```lean
theorem internoDAG_validaID (d : Dag n) (t : List (No n)) (ht : ValidaID t) :
    ValidaID (internoDAG d t).1 := …
```

**def** `TGLExt.ODAGDaEliminacao.avaliaID`

> Avaliação recursiva por IDs absolutos, com combustível explícito.

```lean
def avaliaID (t : List (No n)) (x : Fin n → Bool) : ℕ → ℕ → Option Bool
  | 0, _ => none
  | fuel + 1, i =>
      match t[i]? with
      | none => none
      | some no =>
          match no with
          | .falso => some false
          | .verdadeiro => some true
          | .letra l => some (l.vale x)
          | .e a b =>
              (avaliaID t x fuel a).bind fun va =>
                (avaliaID t x fuel b).map fun vb => va && vb
          | .ou a b =>
              (avaliaID t x fuel a).bind fun va =>
                (avaliaID t x fuel b).map fun vb => va || vb
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_extensao` (proof elided · prova elidida)

> Uma extensão preserva a avaliação dos IDs antigos, desde que haja combustível para o nome.

```lean
theorem avaliaID_extensao {t u : List (No n)} (he : Extensao t u) (x : Fin n → Bool)
    (hv : ValidaID t) (f i : ℕ) (hi : i < t.length) (hf : i < f) :
    avaliaID u x f i = avaliaID t x f i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_internoDAG` (proof elided · prova elidida)

> O circuito internado avalia exatamente como o DAG original, com qualquer combustível maior que a raiz.

```lean
theorem avalia_internoDAG (d : Dag n) (x : Fin n → Bool) :
    ∀ (t : List (No n)) (f : ℕ), ValidaID t → (internoDAG d t).2 < f →
      avaliaID (internoDAG d t).1 x f (internoDAG d t).2 = some (avalia x d) := …
```

**def** `TGLExt.ODAGDaEliminacao.internoDAGHash`

> Interning recursivo do circuito com estado hash coerente.

```lean
def internoDAGHash : Dag n → EstadoHash n → EstadoHash n × ℕ
  | .falso, s => internoHash .falso s
  | .verdadeiro, s => internoHash .verdadeiro s
  | .letra l, s => internoHash (.letra l) s
  | .e a b, s =>
      let ra := internoDAGHash a s
      let rb := internoDAGHash b ra.1
      internoHash (.e ra.2 rb.2) rb.1
  | .ou a b, s =>
      let ra := internoDAGHash a s
      let rb := internoDAGHash b ra.1
      internoHash (.ou ra.2 rb.2) rb.1
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAGHash_e_internoDAG` (proof elided · prova elidida)

> O DAG internado por hash tem a mesma tabela e a mesma raiz que o interning por lista.

```lean
theorem internoDAGHash_e_internoDAG (d : Dag n) (s : EstadoHash n) :
    (internoDAGHash d s).1.tabela = (internoDAG d s.tabela).1 ∧
      (internoDAGHash d s).2 = (internoDAG d s.tabela).2 := …
```

**def** `TGLExt.ODAGDaEliminacao.mapeiaNo`

> Traduz os filhos de um nó por um mapa de reindexação.

```lean
def mapeiaNo (ρ : ℕ → ℕ) : No n → No n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => .letra l
  | .e a b => .e (ρ a) (ρ b)
  | .ou a b => .ou (ρ a) (ρ b)
```

**def** `TGLExt.ODAGDaEliminacao.Reindexa`

> Uma reindexação correta conserva cada nó e traduz seus filhos pelo mesmo mapa.

```lean
def Reindexa (ρ : ℕ → ℕ) (origem destino : List (No n)) : Prop :=
  ∀ i no, origem[i]? = some no → destino[ρ i]? = some (mapeiaNo ρ no)
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_reindexa` (proof elided · prova elidida)

> A avaliação é invariante por toda reindexação correta de uma tabela válida.

```lean
theorem avaliaID_reindexa (ρ : ℕ → ℕ) {origem destino : List (No n)}
    (hr : Reindexa ρ origem destino) (x : Fin n → Bool) (hv : ValidaID origem)
    (f i : ℕ) (hi : i < origem.length) (hf : i < f) :
    avaliaID destino x f (ρ i) = avaliaID origem x f i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.reindexa_id` (proof elided · prova elidida)

> A identidade é uma reindexação correta.

```lean
theorem reindexa_id (t : List (No n)) : Reindexa id t t := …
```

**def** `TGLExt.ODAGDaEliminacao.ReindexaEm`

> Reindexação exigida apenas nos nós vivos.

```lean
def ReindexaEm (ρ : ℕ → ℕ) (vivos : List ℕ) (origem destino : List (No n)) : Prop :=
  ∀ i, i ∈ vivos → ∀ no, origem[i]? = some no → destino[ρ i]? = some (mapeiaNo ρ no)
```

**def** `TGLExt.ODAGDaEliminacao.filhosPertencem`

> Os filhos de um nó pertencem à lista dos vivos.

```lean
def filhosPertencem (no : No n) (vivos : List ℕ) : Prop :=
  match no with
  | .e a b => a ∈ vivos ∧ b ∈ vivos
  | .ou a b => a ∈ vivos ∧ b ∈ vivos
  | _ => True
```

**def** `TGLExt.ODAGDaEliminacao.Fechado`

> A lista dos vivos é fechada pelos filhos.

```lean
def Fechado (vivos : List ℕ) (origem : List (No n)) : Prop :=
  ∀ i no, i ∈ vivos → origem[i]? = some no → filhosPertencem no vivos
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_reindexa_vivos` (proof elided · prova elidida)

> A reindexação dos vivos preserva a avaliação de toda raiz viva.

```lean
theorem avaliaID_reindexa_vivos (ρ : ℕ → ℕ) {origem destino : List (No n)} {vivos : List ℕ}
    (hr : ReindexaEm ρ vivos origem destino) (hf : Fechado vivos origem)
    (x : Fin n → Bool) (hv : ValidaID origem)
    (f i : ℕ) (hi : i < origem.length) (hivi : i ∈ vivos) (hcomb : i < f) :
    avaliaID destino x f (ρ i) = avaliaID origem x f i := …
```

**def** `TGLExt.ODAGDaEliminacao.indiceNat`

> Posição de um natural numa lista.

```lean
def indiceNat (i : ℕ) : List ℕ → ℕ
  | [] => 0
  | a :: as => if a = i then 0 else indiceNat i as + 1
```

**theorem** `TGLExt.ODAGDaEliminacao.getElem?_indiceNat` (proof elided · prova elidida)

> A posição de um natural presente recupera esse natural.

```lean
theorem getElem?_indiceNat (i : ℕ) (t : List ℕ) (h : i ∈ t) :
    t[indiceNat i t]? = some i := …
```

**def** `TGLExt.ODAGDaEliminacao.leituraNo`

> Leitura de um nó da origem, com default que não é usado quando o índice está presente.

```lean
def leituraNo (origem : List (No n)) (i : ℕ) : No n := (origem[i]?).getD .falso
```

**def** `TGLExt.ODAGDaEliminacao.compactacaoDosVivos`

> A compactação concreta pelos nós vivos: o novo ID é a posição na lista.

```lean
def compactacaoDosVivos (vivos : List ℕ) (origem : List (No n)) : List (No n) :=
  vivos.map fun i => mapeiaNo (fun j => indiceNat j vivos) (leituraNo origem i)
```

**theorem** `TGLExt.ODAGDaEliminacao.reindexa_compactacaoDosVivos` (proof elided · prova elidida)

> A compactação concreta satisfaz a reindexação nos nós vivos.

```lean
theorem reindexa_compactacaoDosVivos (vivos : List ℕ) (origem : List (No n)) :
    ReindexaEm (fun i => indiceNat i vivos) vivos origem (compactacaoDosVivos vivos origem) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.compactacaoDosVivos_tamanho` (proof elided · prova elidida)

> O destino tem exatamente o número de nomes vivos fornecidos.

```lean
theorem compactacaoDosVivos_tamanho (vivos : List ℕ) (origem : List (No n)) :
    (compactacaoDosVivos vivos origem).length = vivos.length := …
```

**def** `TGLExt.ODAGDaEliminacao.filhosLista`

> Os filhos de um nó como lista computável.

```lean
def filhosLista : No n → List ℕ
  | .e a b => [a, b]
  | .ou a b => [a, b]
  | _ => []
```

**def** `TGLExt.ODAGDaEliminacao.expandeVivos`

> Uma expansão conserva os vivos e acrescenta os filhos de cada um, sem duplicatas.

```lean
def expandeVivos (origem : List (No n)) (vivos : List ℕ) : List ℕ :=
  (vivos ++ vivos.flatMap fun i => filhosLista (leituraNo origem i)).dedup
```

**theorem** `TGLExt.ODAGDaEliminacao.mem_expandeVivos` (proof elided · prova elidida)

> Caracterização da expansão por pertencimento.

```lean
theorem mem_expandeVivos (origem : List (No n)) (vivos : List ℕ) (i : ℕ) :
    i ∈ expandeVivos origem vivos ↔
      i ∈ vivos ∨ ∃ j, j ∈ vivos ∧ i ∈ filhosLista (leituraNo origem j) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.expandeVivos_nodup` (proof elided · prova elidida)

> A expansão não tem duplicatas.

```lean
theorem expandeVivos_nodup (origem : List (No n)) (vivos : List ℕ) :
    (expandeVivos origem vivos).Nodup := …
```

**theorem** `TGLExt.ODAGDaEliminacao.filhosLista_validos` (proof elided · prova elidida)

> A validade de um nó limita todos os membros da sua lista de filhos.

```lean
theorem filhosLista_validos {no : No n} {j : ℕ} (h : filhosID no j) {i : ℕ}
    (hi : i ∈ filhosLista no) : i < j := …
```

**theorem** `TGLExt.ODAGDaEliminacao.expandeVivos_validos` (proof elided · prova elidida)

> Toda expansão de nós válidos continua dentro da tabela.

```lean
theorem expandeVivos_validos (origem : List (No n)) (hv : ValidaID origem) (vivos : List ℕ)
    (hb : ∀ i ∈ vivos, i < origem.length) :
    ∀ i ∈ expandeVivos origem vivos, i < origem.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.expandeVivos_len_le` (proof elided · prova elidida)

> A expansão nunca diminui o número de nomes quando a entrada não tem duplicatas.

```lean
theorem expandeVivos_len_le (origem : List (No n)) (vivos : List ℕ) (hn : vivos.Nodup) :
    vivos.length ≤ (expandeVivos origem vivos).length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.lista_ids_tamanho_limitado` (proof elided · prova elidida)

> Uma lista sem duplicatas de IDs menores que `N` tem no máximo `N` entradas.

```lean
theorem lista_ids_tamanho_limitado (l : List ℕ) (n : ℕ) (hn : l.Nodup)
    (hb : ∀ i ∈ l, i < n) : l.length ≤ n := …
```

**theorem** `TGLExt.ODAGDaEliminacao.expandeVivos_mesmo_tamanho_mem` (proof elided · prova elidida)

> Se a expansão conserva o tamanho, ela conserva exatamente os membros.

```lean
theorem expandeVivos_mesmo_tamanho_mem (origem : List (No n)) (vivos : List ℕ)
    (hn : vivos.Nodup) (hlen : (expandeVivos origem vivos).length = vivos.length) (i : ℕ) :
    i ∈ expandeVivos origem vivos ↔ i ∈ vivos := …
```

**theorem** `TGLExt.ODAGDaEliminacao.fechado_de_expansao_mesmo_tamanho` (proof elided · prova elidida)

> Quando a expansão não cresce, os filhos de todos os vivos já estão presentes.

```lean
theorem fechado_de_expansao_mesmo_tamanho (origem : List (No n)) (vivos : List ℕ)
    (hn : vivos.Nodup) (hlen : (expandeVivos origem vivos).length = vivos.length) :
    Fechado vivos origem := …
```

**def** `TGLExt.ODAGDaEliminacao.coletaVivos`

> Coleta o fechamento por expansões que crescem estritamente até estabilizar.

```lean
def coletaVivos (origem : List (No n)) (hv : ValidaID origem) (vivos : List ℕ)
    (_hn : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length) : List ℕ :=
  if _h : (expandeVivos origem vivos).length = vivos.length then vivos
  else coletaVivos origem hv (expandeVivos origem vivos) (expandeVivos_nodup origem vivos)
    (expandeVivos_validos origem hv vivos hb)
```

**theorem** `TGLExt.ODAGDaEliminacao.coletaVivos_propriedades` (proof elided · prova elidida)

> A coleta produz uma lista sem duplicatas, limitada pela tabela e fechada pelos filhos.

```lean
theorem coletaVivos_propriedades (origem : List (No n)) (hv : ValidaID origem) :
    ∀ (vivos : List ℕ) (hn : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length),
      let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_compactacaoDosVivos` (proof elided · prova elidida)

> A compactação concreta preserva a avaliação de toda raiz viva.

```lean
theorem avaliaID_compactacaoDosVivos {origem : List (No n)} {vivos : List ℕ}
    (hf : Fechado vivos origem) (x : Fin n → Bool) (hv : ValidaID origem)
    (f i : ℕ) (hi : i < origem.length) (hivi : i ∈ vivos) (hcomb : i < f) :
    avaliaID (compactacaoDosVivos vivos origem) x f (indiceNat i vivos) = avaliaID origem x f i := …
```

**def** `TGLExt.ODAGDaEliminacao.coletaDasRaizes`

> Coleta o fechamento a partir de uma lista de raízes, deduplicada antes da primeira expansão.

```lean
def coletaDasRaizes (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) : List ℕ :=
  coletaVivos origem hv raizes.dedup (List.nodup_dedup _) (by
    intro i hi
    exact hb i (by simpa using hi))
```

**theorem** `TGLExt.ODAGDaEliminacao.coletaDasRaizes_propriedades` (proof elided · prova elidida)

> A coleta das raízes é nodup, limitada, fechada e contém todas as raízes.

```lean
theorem coletaDasRaizes_propriedades (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) :
    let r := …
```

**def** `TGLExt.ODAGDaEliminacao.compactacaoDasRaizes`

> Compactação completa a partir das raízes.

```lean
def compactacaoDasRaizes (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) : List (No n) :=
  compactacaoDosVivos (coletaDasRaizes origem hv raizes hb) origem
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_compactacaoDasRaizes` (proof elided · prova elidida)

> A compactação a partir das raízes preserva a avaliação de cada uma delas.

```lean
theorem avaliaID_compactacaoDasRaizes (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) (x : Fin n → Bool) (f i : ℕ)
    (hi : i ∈ raizes) (hcomb : i < f) :
    avaliaID (compactacaoDasRaizes origem hv raizes hb) x f
      (indiceNat i (coletaDasRaizes origem hv raizes hb)) = avaliaID origem x f i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.compactacaoDasRaizes_nao_aumenta` (proof elided · prova elidida)

> A compactação a partir das raízes nunca excede o tamanho da origem.

```lean
theorem compactacaoDasRaizes_nao_aumenta (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) :
    (compactacaoDasRaizes origem hv raizes hb).length ≤ origem.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.all_eq_of_pointwise` (proof elided · prova elidida)

> Congruência de `List.all` por igualdade pontual nos membros.

```lean
theorem all_eq_of_pointwise {α : Type} (f g : α → Bool) (l : List α)
    (h : ∀ a ∈ l, f a = g a) : l.all f = l.all g := …
```

**theorem** `TGLExt.ODAGDaEliminacao.indiceNat_limite` (proof elided · prova elidida)

> A posição de um natural presente é um índice válido na lista.

```lean
theorem indiceNat_limite (i : ℕ) (t : List ℕ) (h : i ∈ t) : indiceNat i t < t.length := …
```

**def** `TGLExt.ODAGDaEliminacao.avaliaRaizesCom`

> Leitura conjunta de raízes pendentes com um combustível comum.

```lean
def avaliaRaizesCom (f : ℕ) (t : List (No n)) (x : Fin n → Bool) (raizes : List ℕ) : Bool :=
  raizes.all fun i => (avaliaID t x f i).getD false
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizes_compactacao` (proof elided · prova elidida)

> A compactação preserva a leitura conjunta das raízes pendentes.

```lean
theorem avaliaRaizes_compactacao (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ raizes, i < f) :
    avaliaRaizesCom f (compactacaoDasRaizes origem hv raizes hb) x
      (raizes.map fun i => indiceNat i (coletaDasRaizes origem hv raizes hb)) =
      avaliaRaizesCom f origem x raizes := …
```

**theorem** `TGLExt.ODAGDaEliminacao.raizesCompactadas_validas` (proof elided · prova elidida)

> As raízes mapeadas são índices válidos na tabela compactada.

```lean
theorem raizesCompactadas_validas (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) :
    ∀ j ∈ (raizes.map fun i => indiceNat i (coletaDasRaizes origem hv raizes hb)),
      j < (compactacaoDasRaizes origem hv raizes hb).length := …
```

**structure** `TGLExt.ODAGDaEliminacao.EstadoPendente`

> Estado de fatores pendentes: tabela, raízes e prova de que elas existem.

```lean
structure EstadoPendente (n : ℕ) where
  tabela : List (No n)
  raizes : List ℕ
  hb : ∀ i ∈ raizes, i < tabela.length
```

**def** `TGLExt.ODAGDaEliminacao.compactaPendente`

> Compacta os fatores pendentes, preservando os IDs das raízes pelo mapa da coleta.

```lean
def compactaPendente (s : EstadoPendente n) (hv : ValidaID s.tabela) : EstadoPendente n :=
  { tabela := compactacaoDasRaizes s.tabela hv s.raizes s.hb
    raizes := s.raizes.map fun i => indiceNat i (coletaDasRaizes s.tabela hv s.raizes s.hb)
    hb := raizesCompactadas_validas s.tabela hv s.raizes s.hb }
```

**def** `TGLExt.ODAGDaEliminacao.avaliaPendente`

> Leitura conjunta de um estado pendente.

```lean
def avaliaPendente (f : ℕ) (s : EstadoPendente n) (x : Fin n → Bool) : Bool :=
  avaliaRaizesCom f s.tabela x s.raizes
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaPendente_compacta` (proof elided · prova elidida)

> A transição de compactação preserva a leitura conjunta dos pendentes.

```lean
theorem avaliaPendente_compacta (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (x : Fin n → Bool) (f : ℕ) (hf : ∀ i ∈ s.raizes, i < f) :
    avaliaPendente f (compactaPendente s hv) x = avaliaPendente f s x := …
```

**def** `TGLExt.ODAGDaEliminacao.restringeID`

> Restrição de um ID por uma letra, usando interning e combustível estrutural.

```lean
def restringeID (t : List (No n)) (v : Fin n) (b : Bool) : ℕ → ℕ → List (No n) × ℕ
  | 0, i => (t, i)
  | fuel + 1, i =>
      match t[i]? with
      | none => (t, i)
      | some no =>
          match no with
          | .falso => (t, i)
          | .verdadeiro => (t, i)
          | .letra l =>
              if l.var = v then
                internoNo (if b = l.pos then .verdadeiro else .falso) t
              else (t, i)
          | .e a c =>
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              internoNo (.e ra.2 rc.2) rc.1
          | .ou a c =>
              let ra : List (No n) × ℕ := restringeID t v b fuel a
              let rc : List (No n) × ℕ := restringeID ra.1 v b fuel c
              internoNo (.ou ra.2 rc.2) rc.1
```

**theorem** `TGLExt.ODAGDaEliminacao.restringeID_propriedades` (proof elided · prova elidida)

> Toda restrição válida produz tabela válida, extensão da origem e raiz válida.

```lean
theorem restringeID_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool) :
    ∀ (fuel i : ℕ), i < t.length → i < fuel →
      let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_restringeID` (proof elided · prova elidida)

> A restrição por IDs lê exatamente a avaliação original com a letra atualizada.

```lean
theorem avaliaID_restringeID (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool) :
    ∀ (fuel i : ℕ), i < t.length → i < fuel →
      let r := …
```

**def** `TGLExt.ODAGDaEliminacao.ouOpcao`

> Disjunção de leituras opcionais, com a mesma forma usada pela avaliação dos nós.

```lean
def ouOpcao : Option Bool → Option Bool → Option Bool
  | a, b => a.bind fun va => b.map fun vb => va || vb
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_estavel` (proof elided · prova elidida)

> Em uma tabela válida, quaisquer dois combustíveis maiores que o ID dão a mesma leitura.

```lean
theorem avaliaID_estavel (t : List (No n)) (x : Fin n → Bool) (hv : ValidaID t)
    (f g i : ℕ) (hf : i < f) (hg : i < g) :
    avaliaID t x f i = avaliaID t x g i := …
```

**def** `TGLExt.ODAGDaEliminacao.eliminaID`

> Eliminação existencial de um ID: disjunção das duas restrições, com interning.

```lean
def eliminaID (t : List (No n)) (v : Fin n) (fuel i : ℕ) : List (No n) × ℕ :=
  let a := restringeID t v false fuel i
  let b := restringeID a.1 v true fuel i
  internoNo (.ou a.2 b.2) b.1
```

**theorem** `TGLExt.ODAGDaEliminacao.eliminaID_propriedades` (proof elided · prova elidida)

> A eliminação existencial por IDs produz tabela válida, extensão e raiz válida.

```lean
theorem eliminaID_propriedades (t : List (No n)) (hv : ValidaID t) (v : Fin n) (fuel i : ℕ)
    (hi : i < t.length) (hf : i < fuel) :
    let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_eliminaID` (proof elided · prova elidida)

> A eliminação existencial por IDs é a disjunção das avaliações das duas faces.

```lean
theorem avaliaID_eliminaID (t : List (No n)) (hv : ValidaID t) (v : Fin n) (fuel i : ℕ)
    (hi : i < t.length) (hf : i < fuel) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaID t v fuel i).2 < f) :
    avaliaID (eliminaID t v fuel i).1 x f (eliminaID t v fuel i).2 =
      ouOpcao (avaliaID t (Function.update x v false) f i)
        (avaliaID t (Function.update x v true) f i) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_presente` (proof elided · prova elidida)

> Uma leitura válida com combustível suficiente sempre produz um valor.

```lean
theorem avaliaID_presente (t : List (No n)) (x : Fin n → Bool) (hv : ValidaID t) :
    ∀ (f i : ℕ), i < t.length → i < f → ∃ v, avaliaID t x f i = some v := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_eliminaID_existe` (proof elided · prova elidida)

> A eliminação por IDs realiza exatamente o quantificador existencial booleano.

```lean
theorem avaliaID_eliminaID_existe (t : List (No n)) (hv : ValidaID t) (v : Fin n) (fuel i : ℕ)
    (hi : i < t.length) (hf : i < fuel) (x : Fin n → Bool) (f : ℕ)
    (hif : i + 1 < f) (hrf : (eliminaID t v fuel i).2 < f) :
    avaliaID (eliminaID t v fuel i).1 x f (eliminaID t v fuel i).2 = some true ↔
      ∃ b, avaliaID t (Function.update x v b) f i = some true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaLista_estavel` (proof elided · prova elidida)

> Estabilidade da leitura de uma lista inteira quando ambos os combustíveis são suficientes.

```lean
theorem avaliaLista_estavel (t : List (No n)) (hv : ValidaID t) (x : Fin n → Bool)
    (f g : ℕ) (is : List ℕ) (hf : ∀ i ∈ is, i < f) (hg : ∀ i ∈ is, i < g) :
    (is.all fun i => (avaliaID t x f i).getD false) =
      (is.all fun i => (avaliaID t x g i).getD false) := …
```

**def** `TGLExt.ODAGDaEliminacao.juntaIDs`

> Junção de uma lista de IDs numa única raiz, com interning.

```lean
def juntaIDs (t : List (No n)) : List ℕ → List (No n) × ℕ
  | [] => internoNo .verdadeiro t
  | i :: is =>
      let r := juntaIDs t is
      internoNo (.e i r.2) r.1
```

**theorem** `TGLExt.ODAGDaEliminacao.juntaIDs_propriedades` (proof elided · prova elidida)

> A junção produz tabela válida, extensão da origem e raiz válida.

```lean
theorem juntaIDs_propriedades (t : List (No n)) (hv : ValidaID t) :
    ∀ (is : List ℕ), (∀ i ∈ is, i < t.length) →
      let r := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_juntaIDs` (proof elided · prova elidida)

> A junção de IDs lê exatamente a conjunção das avaliações dos fatores.

```lean
theorem avaliaID_juntaIDs (t : List (No n)) (hv : ValidaID t) (is : List ℕ)
    (hb : ∀ i ∈ is, i < t.length) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ is, i + 1 < f) (hrf : (juntaIDs t is).2 < f) :
    avaliaID (juntaIDs t is).1 x f (juntaIDs t is).2 =
      some (is.all fun i => (avaliaID t x f i).getD false) := …
```

**def** `TGLExt.ODAGDaEliminacao.filhosAntes`

> Referências relativas válidas: cada filho existe e fica estritamente antes do pai.
> Os campos `a` e `b` são distâncias para trás; o filho do nó `i` está em `i - a` ou `i - b`.

```lean
def filhosAntes (no : No n) (i : ℕ) : Prop :=
  match no with
  | .e a b => 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i
  | .ou a b => 1 ≤ a ∧ a ≤ i ∧ 1 ≤ b ∧ b ≤ i
  | _ => True
```

**def** `TGLExt.ODAGDaEliminacao.Valida`

> Validade da tabela indexada.

```lean
def Valida (t : List (No n)) : Prop :=
  ∀ i no, t[i]? = some no → filhosAntes no i
```

**def** `TGLExt.ODAGDaEliminacao.avaliaNo`

> Avaliação por índices com combustível explícito. `none` indica falta de combustível ou índice inválido.

```lean
def avaliaNo (t : List (No n)) (x : Fin n → Bool) : ℕ → ℕ → Option Bool
  | 0, _ => none
  | fuel + 1, i =>
      match t[i]? with
      | none => none
      | some no =>
          match no with
          | .falso => some false
          | .verdadeiro => some true
          | .letra l => some (l.vale x)
          | .e a b =>
              (avaliaNo t x fuel (i - a)).bind fun va =>
                (avaliaNo t x fuel (i - b)).map fun vb => va && vb
          | .ou a b =>
              (avaliaNo t x fuel (i - a)).bind fun va =>
                (avaliaNo t x fuel (i - b)).map fun vb => va || vb
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaNo_estavel` (proof elided · prova elidida)

> Em tabela válida, qualquer combustível maior que o índice dá a mesma leitura.

```lean
theorem avaliaNo_estavel (t : List (No n)) (x : Fin n → Bool) (hv : Valida t)
    (f g i : ℕ) (hf : i < f) (hg : i < g) :
    avaliaNo t x f i = avaliaNo t x g i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaNo_prefix` (proof elided · prova elidida)

> Acrescentar um sufixo não muda a leitura de um nó válido do prefixo.

```lean
theorem avaliaNo_prefix (t u : List (No n)) (x : Fin n → Bool) (hv : Valida t)
    (f i : ℕ) (hi : i < t.length) (hf : i < f) :
    avaliaNo (t ++ u) x f i = avaliaNo t x f i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaNo_sufixo` (proof elided · prova elidida)

> Retirar um prefixo não muda a leitura de uma tabela válida com referências relativas.

```lean
theorem avaliaNo_sufixo (u t : List (No n)) (x : Fin n → Bool) (hv : Valida t)
    (f i : ℕ) (hi : i < t.length) (hf : u.length + i < f) :
    avaliaNo (u ++ t) x f (u.length + i) = avaliaNo t x f i := …
```

**theorem** `TGLExt.ODAGDaEliminacao.valida_append` (proof elided · prova elidida)

> Tabelas válidas podem ser concatenadas sem renumeração.

```lean
theorem valida_append {t u : List (No n)} (ht : Valida t) (hu : Valida u) :
    Valida (t ++ u) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.valida_snoc` (proof elided · prova elidida)

> Um pai pode ser acrescentado quando suas referências relativas cabem na tabela anterior.

```lean
theorem valida_snoc {t : List (No n)} {no : No n}
    (ht : Valida t) (hno : filhosAntes no t.length) : Valida (t ++ [no]) := …
```

**def** `TGLExt.ODAGDaEliminacao.compilaDAG`

> Compilador em pós-ordem. O pai guarda a distância até cada raiz; nenhum ramo é renumerado.

```lean
def compilaDAG : Dag n → List (No n)
  | .falso => [.falso]
  | .verdadeiro => [.verdadeiro]
  | .letra l => [.letra l]
  | .e a b => (compilaDAG a ++ compilaDAG b) ++ [No.e ((compilaDAG b).length + 1) 1]
  | .ou a b => (compilaDAG a ++ compilaDAG b) ++ [No.ou ((compilaDAG b).length + 1) 1]
```

**theorem** `TGLExt.ODAGDaEliminacao.compilaDAG_pos` (proof elided · prova elidida)

> Toda compilação produz ao menos um nó.

```lean
theorem compilaDAG_pos (d : Dag n) : 0 < (compilaDAG d).length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.compilaDAG_valida` (proof elided · prova elidida)

> Toda compilação produz uma tabela válida.

```lean
theorem compilaDAG_valida (d : Dag n) : Valida (compilaDAG d) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avalia_compilaDAG` (proof elided · prova elidida)

> A raiz compilada tem exatamente a leitura do DAG original.

```lean
theorem avalia_compilaDAG (x : Fin n → Bool) (d : Dag n) :
    avaliaNo (compilaDAG d) x ((compilaDAG d).length + 1) ((compilaDAG d).length - 1) =
      some (avalia x d) := …
```

**def** `TGLExt.ODAGDaEliminacao.decideIndexado`

> Decisor SAT inteiramente compilado para nós com referências relativas.

```lean
def decideIndexado (f : CNF n) : Option Bool :=
  let d := eliminaListaCanonica (List.finRange n) (dagFormula f)
  avaliaNo (compilaDAG d) (fun _ => false) ((compilaDAG d).length + 1) ((compilaDAG d).length - 1)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideIndexado_e_sat` (proof elided · prova elidida)

> O decisor indexado é exatamente SAT.

```lean
theorem decideIndexado_e_sat (f : CNF n) : decideIndexado f = some true ↔ SAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.tamanho`

> Número de construtores do circuito.

```lean
def tamanho : Dag n → ℕ
  | .falso => 1
  | .verdadeiro => 1
  | .letra _ => 1
  | .e a b => tamanho a + tamanho b + 1
  | .ou a b => tamanho a + tamanho b + 1
```

**theorem** `TGLExt.ODAGDaEliminacao.internoNo_tamanho_tabela` (proof elided · prova elidida)

> Um interning acrescenta no máximo um registro à tabela.

```lean
theorem internoNo_tamanho_tabela (no : No n) (t : List (No n)) :
    (internoNo no t).1.length ≤ t.length + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.internoDAG_tamanho_tabela` (proof elided · prova elidida)

> O interning de um DAG acrescenta no máximo um registro por construtor sintático.

```lean
theorem internoDAG_tamanho_tabela (d : Dag n) (t : List (No n)) :
    (internoDAG d t).1.length ≤ t.length + tamanho d := …
```

**theorem** `TGLExt.ODAGDaEliminacao.compilaDAG_tamanho` (proof elided · prova elidida)

> O compilador produz exatamente um nó por construtor.

```lean
theorem compilaDAG_tamanho (d : Dag n) : (compilaDAG d).length = tamanho d := …
```

**theorem** `TGLExt.ODAGDaEliminacao.tamanho_restringe` (proof elided · prova elidida)

> Restringir uma letra nunca aumenta o circuito.

```lean
theorem tamanho_restringe (i : Fin n) (b : Bool) (d : Dag n) :
    tamanho (restringe i b d) ≤ tamanho d := …
```

**theorem** `TGLExt.ODAGDaEliminacao.tamanho_eCanon` (proof elided · prova elidida)

> A conjunção canônica não excede o tamanho da conjunção comum.

```lean
theorem tamanho_eCanon (a b : Dag n) :
    tamanho (eCanon a b) ≤ tamanho a + tamanho b + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.tamanho_ouCanon` (proof elided · prova elidida)

> A disjunção canônica não excede o tamanho da disjunção comum.

```lean
theorem tamanho_ouCanon (a b : Dag n) :
    tamanho (ouCanon a b) ≤ tamanho a + tamanho b + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.tamanho_canon` (proof elided · prova elidida)

> A canonicalização nunca aumenta o circuito.

```lean
theorem tamanho_canon (d : Dag n) : tamanho (canon d) ≤ tamanho d := …
```

**theorem** `TGLExt.ODAGDaEliminacao.tamanho_eliminaCanon` (proof elided · prova elidida)

> Uma eliminação canonicalizada no máximo duplica o circuito e acrescenta um nó.

```lean
theorem tamanho_eliminaCanon (i : Fin n) (d : Dag n) :
    tamanho (eliminaCanon i d) ≤ 2 * tamanho d + 1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.tamanho_eliminaListaCanonica` (proof elided · prova elidida)

> Depois de `k` eliminações canônicas, a cota é `2^k · (tamanho inicial + 1)`.

```lean
theorem tamanho_eliminaListaCanonica (is : List (Fin n)) (d : Dag n) :
    tamanho (eliminaListaCanonica is d) ≤ 2 ^ is.length * (tamanho d + 1) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.tabela_indexada_tamanho` (proof elided · prova elidida)

> Cota explícita do número de nós indexados depois de todas as eliminações.

```lean
theorem tabela_indexada_tamanho (f : CNF n) :
    (compilaDAG (eliminaListaCanonica (List.finRange n) (dagFormula f))).length ≤
      2 ^ n * (tamanho (dagFormula f) + 1) := …
```

**def** `TGLExt.ODAGDaEliminacao.avaliaRaizInternada`

> Avaliação da raiz internada, partindo da tabela vazia.

```lean
def avaliaRaizInternada (d : Dag n) (x : Fin n → Bool) : Option Bool :=
  let r := internoDAG d []
  avaliaID r.1 x (r.2 + 1) r.2
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizInternada_correta` (proof elided · prova elidida)

> A raiz internada lê exatamente o DAG fornecido.

```lean
theorem avaliaRaizInternada_correta (d : Dag n) (x : Fin n → Bool) :
    avaliaRaizInternada d x = some (avalia x d) := …
```

**def** `TGLExt.ODAGDaEliminacao.decideInternado`

> O decisor SAT pelo interning incremental do DAG final.

```lean
def decideInternado (f : CNF n) : Option Bool :=
  avaliaRaizInternada (eliminaListaCanonica (List.finRange n) (dagFormula f)) (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideInternado_e_sat` (proof elided · prova elidida)

> O decisor internado é exatamente SAT.

```lean
theorem decideInternado_e_sat (f : CNF n) : decideInternado f = some true ↔ SAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.avaliaRaizHash`

> Avaliação da raiz produzida pelo interning hash, partindo do estado vazio.

```lean
def avaliaRaizHash (d : Dag n) (x : Fin n → Bool) : Option Bool :=
  let r := internoDAGHash d inicialHash
  avaliaID r.1.tabela x (r.2 + 1) r.2
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizHash_e_lista` (proof elided · prova elidida)

> A avaliação hash é a avaliação pela tabela de lista.

```lean
theorem avaliaRaizHash_e_lista (d : Dag n) (x : Fin n → Bool) :
    avaliaRaizHash d x = avaliaRaizInternada d x := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizHash_correta` (proof elided · prova elidida)

> A avaliação hash da raiz é a avaliação do DAG.

```lean
theorem avaliaRaizHash_correta (d : Dag n) (x : Fin n → Bool) :
    avaliaRaizHash d x = some (avalia x d) := …
```

**def** `TGLExt.ODAGDaEliminacao.decideHash`

> O decisor SAT inteiramente internado por hash.

```lean
def decideHash (f : CNF n) : Option Bool :=
  avaliaRaizHash (eliminaListaCanonica (List.finRange n) (dagFormula f)) (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideHash_e_sat` (proof elided · prova elidida)

> O decisor hash é exatamente SAT.

```lean
theorem decideHash_e_sat (f : CNF n) : decideHash f = some true ↔ SAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_raiz_reindexada` (proof elided · prova elidida)

> Forma da reindexação para uma raiz viva com o combustível padrão.

```lean
theorem avaliaID_raiz_reindexada (ρ : ℕ → ℕ) {origem destino : List (No n)}
    (hr : Reindexa ρ origem destino) (x : Fin n → Bool) (hv : ValidaID origem)
    (i : ℕ) (hi : i < origem.length) :
    avaliaID destino x (origem.length + 1) (ρ i) = avaliaID origem x (origem.length + 1) i := …
```

**def** `TGLExt.ODAGDaEliminacao.contemVarID`

> O suporte alcançável de um ID contém a variável quando alguma folha alcançada a contém.
> O combustível zero não afirma ausência: este predicado só é usado com combustível maior que o ID.

```lean
def contemVarID (t : List (No n)) (v : Fin n) : ℕ → ℕ → Bool
  | 0, _ => false
  | fuel + 1, i =>
      match t[i]? with
      | none => false
      | some no =>
          match no with
          | .falso => false
          | .verdadeiro => false
          | .letra l => decide (l.var = v)
          | .e a b => contemVarID t v fuel a || contemVarID t v fuel b
          | .ou a b => contemVarID t v fuel a || contemVarID t v fuel b
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_sem_variavel` (proof elided · prova elidida)

> Fora do suporte, a leitura não depende do valor atribuído à variável.

```lean
theorem avaliaID_sem_variavel (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    ∀ (fuel i : ℕ), i < t.length → i < fuel → contemVarID t v fuel i = false →
      ∀ (x : Fin n → Bool) (b : Bool) (f : ℕ), i < f →
        avaliaID t (Function.update x v b) f i = avaliaID t x f i := …
```

**def** `TGLExt.ODAGDaEliminacao.usaVariavel`

> Suporte computável com o combustível canônico de uma tabela válida.

```lean
def usaVariavel (t : List (No n)) (v : Fin n) (i : ℕ) : Bool :=
  contemVarID t v (t.length + 1) i
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaID_usaVariavel_false` (proof elided · prova elidida)

> Na forma canônica, um fator que não usa a variável é invariante sob sua atualização.

```lean
theorem avaliaID_usaVariavel_false (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) (hc : usaVariavel t v i = false)
    (x : Fin n → Bool) (b : Bool) (f : ℕ) (hf : i < f) :
    avaliaID t (Function.update x v b) f i = avaliaID t x f i := …
```

**def** `TGLExt.ODAGDaEliminacao.dentroDaVariavel`

> Fatores que contêm a variável escolhida.

```lean
def dentroDaVariavel (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (usaVariavel t v)
```

**def** `TGLExt.ODAGDaEliminacao.foraDaVariavel`

> Fatores que não contêm a variável escolhida.

```lean
def foraDaVariavel (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => !usaVariavel t v i)
```

**theorem** `TGLExt.ODAGDaEliminacao.mem_dentroDaVariavel` (proof elided · prova elidida)

```lean
@[simp] theorem mem_dentroDaVariavel {t : List (No n)} {v : Fin n} {raizes : List ℕ} {i : ℕ} :
    i ∈ dentroDaVariavel t v raizes ↔ i ∈ raizes ∧ usaVariavel t v i = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.mem_foraDaVariavel` (proof elided · prova elidida)

```lean
@[simp] theorem mem_foraDaVariavel {t : List (No n)} {v : Fin n} {raizes : List ℕ} {i : ℕ} :
    i ∈ foraDaVariavel t v raizes ↔ i ∈ raizes ∧ usaVariavel t v i = false := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizesCom_eq_true` (proof elided · prova elidida)

> A leitura conjunta é verdadeira exatamente quando cada fator lê verdadeiro.

```lean
theorem avaliaRaizesCom_eq_true (f : ℕ) (t : List (No n)) (x : Fin n → Bool) (raizes : List ℕ) :
    avaliaRaizesCom f t x raizes = true ↔
      ∀ i ∈ raizes, (avaliaID t x f i).getD false = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizesCom_particao` (proof elided · prova elidida)

> A partição por suporte preserva a conjunção: original equivale a `fora ∧ dentro`.

```lean
theorem avaliaRaizesCom_particao (f : ℕ) (t : List (No n)) (x : Fin n → Bool)
    (v : Fin n) (raizes : List ℕ) :
    avaliaRaizesCom f t x raizes = true ↔
      avaliaRaizesCom f t x (foraDaVariavel t v raizes) = true ∧
        avaliaRaizesCom f t x (dentroDaVariavel t v raizes) = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizesCom_fora_update` (proof elided · prova elidida)

> Atualizar a variável não altera a leitura conjunta dos fatores de fora.

```lean
theorem avaliaRaizesCom_fora_update (t : List (No n)) (hv : ValidaID t) (v : Fin n)
    (raizes : List ℕ) (hb : ∀ i ∈ raizes, i < t.length)
    (x : Fin n → Bool) (b : Bool) (f : ℕ) (hf : ∀ i ∈ raizes, i < f) :
    avaliaRaizesCom f t (Function.update x v b) (foraDaVariavel t v raizes) =
      avaliaRaizesCom f t x (foraDaVariavel t v raizes) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizesCom_append_eq_true` (proof elided · prova elidida)

> A conjunção de duas listas de fatores é a conjunção das duas leituras.

```lean
theorem avaliaRaizesCom_append_eq_true (f : ℕ) (t : List (No n)) (x : Fin n → Bool)
    (a b : List ℕ) :
    avaliaRaizesCom f t x (a ++ b) = true ↔
      avaliaRaizesCom f t x a = true ∧ avaliaRaizesCom f t x b = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaRaizesCom_singleton_eq_true` (proof elided · prova elidida)

> Uma lista com um único fator lê verdadeiro exatamente quando sua leitura é `some true`.

```lean
theorem avaliaRaizesCom_singleton_eq_true (f : ℕ) (t : List (No n)) (x : Fin n → Bool) (i : ℕ) :
    avaliaRaizesCom f t x [i] = true ↔ avaliaID t x f i = some true := …
```

**def** `TGLExt.ODAGDaEliminacao.passoVariavel`

> Um passo da eliminação por suporte: conjunção dos fatores internos, projeção da variável
>  e devolução dos fatores externos junto do residual. A validade é necessária para produzir IDs válidos.

```lean
def passoVariavel (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) : EstadoPendente n := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavel_tabela` (proof elided · prova elidida)

```lean
@[simp] theorem passoVariavel_tabela (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavel s hv v).tabela =
      (eliminaID (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).1 v
        ((juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1)
        (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2).1 := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavel_raizes` (proof elided · prova elidida)

```lean
@[simp] theorem passoVariavel_raizes (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavel s hv v).raizes =
      foraDaVariavel s.tabela v s.raizes ++
        [(eliminaID (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).1 v
          ((juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1)
          (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2).2] := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavel_validaID` (proof elided · prova elidida)

> O passo por suporte produz uma tabela válida.

```lean
theorem passoVariavel_validaID (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    ValidaID (passoVariavel s hv v).tabela := …
```

**theorem** `TGLExt.ODAGDaEliminacao.passoVariavel_tamanho` (proof elided · prova elidida)

> O passo por suporte nunca diminui a tabela.

```lean
theorem passoVariavel_tamanho (s : EstadoPendente n) (hv : ValidaID s.tabela) (v : Fin n) :
    s.tabela.length ≤ (passoVariavel s hv v).tabela.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.avaliaPendente_passoVariavel` (proof elided · prova elidida)

> Correção do passo por suporte com um combustível comum suficiente para os estados.

```lean
theorem avaliaPendente_passoVariavel (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) (f : ℕ)
    (hf : ∀ i ∈ s.raizes, i + 1 < f)
    (hjf : (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1 < f)
    (hef : (eliminaID (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).1 v
      ((juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2 + 1)
      (juntaIDs s.tabela (dentroDaVariavel s.tabela v s.raizes)).2).2 < f) :
    avaliaPendente f (passoVariavel s hv v) x = true ↔
      ∃ b, avaliaPendente f s (Function.update x v b) = true := …
```

**def** `TGLExt.ODAGDaEliminacao.leituraPendente`

> Leitura de um estado com o combustível canônico da sua própria tabela.

```lean
def leituraPendente (s : EstadoPendente n) (x : Fin n → Bool) : Bool :=
  avaliaPendente (s.tabela.length + 1) s x
```

**theorem** `TGLExt.ODAGDaEliminacao.leituraPendente_passoVariavel` (proof elided · prova elidida)

> O passo por suporte realiza exatamente a eliminação existencial da variável na leitura conjunta.

```lean
theorem leituraPendente_passoVariavel (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (v : Fin n) (x : Fin n → Bool) :
    leituraPendente (passoVariavel s hv v) x = true ↔
      ∃ b, leituraPendente s (Function.update x v b) = true := …
```

**structure** `TGLExt.ODAGDaEliminacao.EstadoValido`

> Estado pendente acompanhado da validade global da sua tabela.

```lean
structure EstadoValido (n : ℕ) where
  estado : EstadoPendente n
  valida : ValidaID estado.tabela
```

**def** `TGLExt.ODAGDaEliminacao.passoValido`

> Um passo no tipo que transporta a validade necessária ao passo seguinte.

```lean
def passoValido (s : EstadoValido n) (v : Fin n) : EstadoValido n where
  estado := passoVariavel s.estado s.valida v
  valida := passoVariavel_validaID s.estado s.valida v
```

**theorem** `TGLExt.ODAGDaEliminacao.passoValido_estado` (proof elided · prova elidida)

```lean
@[simp] theorem passoValido_estado (s : EstadoValido n) (v : Fin n) :
    (passoValido s v).estado = passoVariavel s.estado s.valida v := …
```

**def** `TGLExt.ODAGDaEliminacao.iteraSuporte`

> Eliminação incremental por suporte, na ordem fornecida.

```lean
def iteraSuporte : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraSuporte vs (passoValido s v)
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporte` (proof elided · prova elidida)

> A iteração abre exatamente as variáveis da lista e preserva as demais coordenadas.

```lean
theorem leitura_iteraSuporte (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporte vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := …
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_iteraSuporte_todas` (proof elided · prova elidida)

> Depois de eliminar todas as variáveis, a palavra inicial é irrelevante.

```lean
theorem leitura_iteraSuporte_todas (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraSuporte (List.finRange n) s).estado x = true ↔
      ∃ y, leituraPendente s.estado y = true := …
```

**def** `TGLExt.ODAGDaEliminacao.inicialSuporte`

> Estado inicial: uma única raiz, a fórmula inteira internada na tabela antes vazia.

```lean
def inicialSuporte (f : CNF n) : EstadoValido n :=
  let r : List (No n) × ℕ := internoDAG (dagFormula f) []
  { estado :=
      { tabela := r.1
        raizes := [r.2]
        hb := by
          intro i hi
          have hie : i = r.2 := by simpa using hi
          subst i
          exact internoDAG_limite (dagFormula f) [] }
    valida := by
      exact internoDAG_validaID (dagFormula f) [] (by
        intro i no h
        simp at h) }
```

**theorem** `TGLExt.ODAGDaEliminacao.leitura_inicialSuporte` (proof elided · prova elidida)

> A leitura do estado inicial é exatamente a leitura da fórmula.

```lean
theorem leitura_inicialSuporte (f : CNF n) (x : Fin n → Bool) :
    leituraPendente (inicialSuporte f).estado x = true ↔ avalia x (dagFormula f) = true := …
```

**def** `TGLExt.ODAGDaEliminacao.decideSuporte`

> Decisor SAT pela eliminação incremental por suporte, sem canonicalização para OBDD.

```lean
def decideSuporte (f : CNF n) : Bool :=
  leituraPendente (iteraSuporte (List.finRange n) (inicialSuporte f)).estado (fun _ => false)
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporte_e_sat` (proof elided · prova elidida)

> O decisor incremental por suporte é exatamente SAT.

```lean
theorem decideSuporte_e_sat (f : CNF n) : decideSuporte f = true ↔ SAT f := …
```

**theorem** `TGLExt.ODAGDaEliminacao.decideSuporte_paraCNF` (proof elided · prova elidida)

> O decisor por suporte, aplicado à CNF da fórmula crua, é o `decideSAT` da fronteira.

```lean
theorem decideSuporte_paraCNF (f : FormulaCrua) :
    decideSuporte (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.ODAGDaEliminacao.FronteiraDoSuporte`

> A fronteira escrita para o decisor incremental por suporte: uma TM2 polinomial que o compute.

```lean
def FronteiraDoSuporte : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
    (fun f => decideSuporte (paraCNF f)))
```

**theorem** `TGLExt.ODAGDaEliminacao.fronteiraDoSuporte_e_fronteira` (proof elided · prova elidida)

> Existir uma TM2 polinomial para o decisor por suporte é exatamente `AFronteira`, sem hipótese semântica extra.

```lean
theorem fronteiraDoSuporte_e_fronteira : FronteiraDoSuporte ↔ AFronteira := …
```

**theorem** `TGLExt.ODAGDaEliminacao.fronteira_se_relogio_do_suporte` (proof elided · prova elidida)

> A forma de tempo isolada: basta uma TM2 que execute o decisor por suporte com relógio polinomial.

```lean
theorem fronteira_se_relogio_do_suporte
    (h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida
      (fun f => decideSuporte (paraCNF f)))
    (hp : RelogioPolinomial h.time) : AFronteira := …
```

**def** `TGLExt.ODAGDaEliminacao.trabalhoProcura`

> Trabalho estrutural da procura: uma unidade por chamada, sem contar transições TM2.

```lean
def trabalhoProcura (no : No n) : List (No n) → ℕ
  | [] => 1
  | a :: as => if a = no then 1 else trabalhoProcura no as + 1
```

**theorem** `TGLExt.ODAGDaEliminacao.trabalhoProcura_limitado` (proof elided · prova elidida)

> A procura examina no máximo toda a tabela e termina.

```lean
theorem trabalhoProcura_limitado (no : No n) (t : List (No n)) :
    trabalhoProcura no t ≤ t.length + 1 := …
```

**def** `TGLExt.ODAGDaEliminacao.trabalhoContem`

> Trabalho da travessia de suporte, contando revisitações aos mesmos IDs.

```lean
def trabalhoContem (t : List (No n)) (v : Fin n) : ℕ → ℕ → ℕ
  | 0, _ => 1
  | fuel + 1, i =>
      1 +
        match t[i]? with
        | none => 0
        | some no =>
            match no with
            | .falso => 0
            | .verdadeiro => 0
            | .letra _ => 0
            | .e a b => trabalhoContem t v fuel a + trabalhoContem t v fuel b
            | .ou a b => trabalhoContem t v fuel a + trabalhoContem t v fuel b
```

**theorem** `TGLExt.ODAGDaEliminacao.trabalhoContem_cota` (proof elided · prova elidida)

> Sem memoização, a travessia de suporte tem uma cota exponencial no combustível.
> Esta é uma cota superior do procedimento, não uma cota inferior nem um relógio TM2.

```lean
theorem trabalhoContem_cota (t : List (No n)) (v : Fin n) :
    ∀ (fuel i : ℕ), trabalhoContem t v fuel i + 1 ≤ 2 ^ (fuel + 1) := …
```

**def** `TGLExt.ODAGDaEliminacao.trabalhoJuntaIDs`

> Trabalho da junção: cada fator realiza uma procura para o novo nó `E`.

```lean
def trabalhoJuntaIDs (t : List (No n)) : List ℕ → ℕ
  | [] => 1 + trabalhoProcura .verdadeiro t
  | i :: is =>
      let r := juntaIDs t is
      1 + trabalhoJuntaIDs t is + trabalhoProcura (.e i r.2) r.1
```

**def** `TGLExt.ODAGDaEliminacao.trabalhoRestringeID`

> Trabalho da restrição recursiva, incluindo as procuras dos nós produzidos.

```lean
def trabalhoRestringeID (t : List (No n)) (v : Fin n) (b : Bool) : ℕ → ℕ → ℕ
  | 0, _ => 1
  | fuel + 1, i =>
      1 +
        match t[i]? with
        | none => 0
        | some no =>
            match no with
            | .falso => 0
            | .verdadeiro => 0
            | .letra l =>
                if l.var = v then
                  trabalhoProcura (if b = l.pos then No.verdadeiro else No.falso) t
                else 0
            | .e a c =>
                let ra := …
```

**def** `TGLExt.ODAGDaEliminacao.trabalhoEliminaID`

> Trabalho da eliminação: duas restrições e a procura do nó `OU`.

```lean
def trabalhoEliminaID (t : List (No n)) (v : Fin n) (fuel i : ℕ) : ℕ :=
  let a := restringeID t v false fuel i
  let b := restringeID a.1 v true fuel i
  1 + trabalhoRestringeID t v false fuel i + trabalhoRestringeID a.1 v true fuel i +
    trabalhoProcura (.ou a.2 b.2) b.1
```

**theorem** `TGLExt.ODAGDaEliminacao.trabalhoJuntaIDs_procura_limitada` (proof elided · prova elidida)

> Cada procura feita pela junção é limitada pela tabela existente naquele momento.

```lean
theorem trabalhoJuntaIDs_procura_limitada (t : List (No n)) :
    ∀ is : List ℕ, trabalhoJuntaIDs t is ≤
      is.length + 1 + (is.length + 1) * ((juntaIDs t is).1.length + 1) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.contemVarID_estavel` (proof elided · prova elidida)

> O teste de suporte não muda quando ambos os combustíveis são maiores que o ID.

```lean
theorem contemVarID_estavel (t : List (No n)) (v : Fin n) (hv : ValidaID t) :
    ∀ (f g i : ℕ), i < f → i < g → contemVarID t v f i = contemVarID t v g i := …
```

**def** `TGLExt.ODAGDaEliminacao.suporteNo`

> Valor de um nó quando o suporte dos filhos já foi calculado.

```lean
def suporteNo (v : Fin n) (no : No n) (s : List Bool) : Bool :=
  match no with
  | .falso => false
  | .verdadeiro => false
  | .letra l => decide (l.var = v)
  | .e a b => (s[a]?.getD false) || (s[b]?.getD false)
  | .ou a b => (s[a]?.getD false) || (s[b]?.getD false)
```

**def** `TGLExt.ODAGDaEliminacao.suporteAte`

> Suporte das primeiras `k` posições, calculado uma vez por posição.

```lean
def suporteAte (t : List (No n)) (v : Fin n) : ℕ → List Bool
  | 0 => []
  | k + 1 =>
      let s := suporteAte t v k
      s ++ [suporteNo v (t[k]?.getD .falso) s]
```

**theorem** `TGLExt.ODAGDaEliminacao.suporteAte_length` (proof elided · prova elidida)

> A construção até `k ≤ |t|` produz exatamente `k` entradas.

```lean
theorem suporteAte_length (t : List (No n)) (v : Fin n) :
    ∀ k : ℕ, k ≤ t.length → (suporteAte t v k).length = k := …
```

**def** `TGLExt.ODAGDaEliminacao.suporteTabela`

> Tabela completa de suporte, compartilhando o resultado de todos os IDs.

```lean
def suporteTabela (t : List (No n)) (v : Fin n) : List Bool :=
  suporteAte t v t.length
```

**theorem** `TGLExt.ODAGDaEliminacao.suporteTabela_length` (proof elided · prova elidida)

> A tabela completa tem uma entrada para cada ID.

```lean
theorem suporteTabela_length (t : List (No n)) (v : Fin n) :
    (suporteTabela t v).length = t.length := …
```

**theorem** `TGLExt.ODAGDaEliminacao.suporteAte_correto` (proof elided · prova elidida)

> Cada prefixo calculado contém exatamente o suporte recursivo com o combustível do prefixo.

```lean
theorem suporteAte_correto (t : List (No n)) (hv : ValidaID t) (v : Fin n) :
    ∀ k : ℕ, k ≤ t.length → ∀ i : ℕ, i < k →
      (suporteAte t v k)[i]? = some (contemVarID t v k i) := …
```

**theorem** `TGLExt.ODAGDaEliminacao.suporteTabela_correto` (proof elided · prova elidida)

> Na tabela completa, cada entrada é o suporte canônico usado pela partição.

```lean
theorem suporteTabela_correto (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    (suporteTabela t v)[i]? = some (usaVariavel t v i) := …
```

**def** `TGLExt.ODAGDaEliminacao.usaVariavelMemo`

> Consulta ao suporte memoizado na tabela fixa.

```lean
def usaVariavelMemo (t : List (No n)) (v : Fin n) (i : ℕ) : Bool :=
  (suporteTabela t v)[i]?.getD false
```

**theorem** `TGLExt.ODAGDaEliminacao.usaVariavelMemo_e` (proof elided · prova elidida)

> A consulta memoizada é exatamente o teste recursivo original nos IDs válidos.

```lean
theorem usaVariavelMemo_e (t : List (No n)) (hv : ValidaID t) (v : Fin n) (i : ℕ)
    (hi : i < t.length) :
    usaVariavelMemo t v i = usaVariavel t v i := …
```

**def** `TGLExt.ODAGDaEliminacao.dentroDaVariavelMemo`

> Partição interna usando a tabela de suporte já calculada.

```lean
def dentroDaVariavelMemo (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (usaVariavelMemo t v)
```

**def** `TGLExt.ODAGDaEliminacao.foraDaVariavelMemo`

> Partição externa usando a tabela de suporte já calculada.

```lean
def foraDaVariavelMemo (t : List (No n)) (v : Fin n) (raizes : List ℕ) : List ℕ :=
  raizes.filter (fun i => !usaVariavelMemo t v i)
```

**theorem** `TGLExt.ODAGDaEliminacao.dentroDaVariavelMemo_e` (proof elided · prova elidida)

> Nos fatores válidos, a partição interna memoizada é a partição original.

```lean
theorem dentroDaVariavelMemo_e (t : List (No n)) (hv : ValidaID t) (v : Fin n)
