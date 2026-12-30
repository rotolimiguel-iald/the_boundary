<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 210 of 224 · parte 210 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_209.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_211.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

**theorem** `TGLExt.NodupCanonica.nodup_map_de_inj` (proof elided · prova elidida)

> Um mapa injetivo sobre os membros de uma lista preserva Nodup.

```lean
theorem nodup_map_de_inj {α β : Type} (f : α → β) (l : List α) (hn : l.Nodup)
    (h : ∀ i ∈ l, ∀ j ∈ l, f i = f j → i = j) : (l.map f).Nodup := …
```

**theorem** `TGLExt.NodupCanonica.indiceNat_inj_de_mem` (proof elided · prova elidida)

> indiceNat é injetivo entre membros da lista.

```lean
theorem indiceNat_inj_de_mem {l : List ℕ} {i j : ℕ} (hi : i ∈ l) (hj : j ∈ l)
    (h : indiceNat i l = indiceNat j l) : i = j := …
```

**theorem** `TGLExt.NodupCanonica.no_eq_de_mapaNo_indice` (proof elided · prova elidida)

> A reindexação é injetiva entre nós cujos filhos pertencem aos vivos.

```lean
theorem no_eq_de_mapaNo_indice (vivos : List ℕ) {ni nj : No n}
    (hi : filhosPertencem ni vivos) (hj : filhosPertencem nj vivos)
    (h : mapeiaNo (fun k => indiceNat k vivos) ni =
      mapeiaNo (fun k => indiceNat k vivos) nj) : ni = nj := …
```

**theorem** `TGLExt.NodupCanonica.id_eq_de_mapaNo_indice` (proof elided · prova elidida)

> Se dois vivos têm o mesmo nó reindexado, eles são o mesmo ID.

```lean
theorem id_eq_de_mapaNo_indice (origem : List (No n)) (hnOrig : origem.Nodup)
    (vivos : List ℕ) (_hnV : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length)
    (hf : Fechado vivos origem) {i j : ℕ} (hi : i ∈ vivos) (hj : j ∈ vivos)
    (h : mapeiaNo (fun k => indiceNat k vivos) (leituraNo origem i) =
      mapeiaNo (fun k => indiceNat k vivos) (leituraNo origem j)) : i = j := …
```

**theorem** `TGLExt.NodupCanonica.compactacaoDosVivos_nodup` (proof elided · prova elidida)

> A compactação concreta por vivos preserva Nodup.

```lean
theorem compactacaoDosVivos_nodup (origem : List (No n)) (hnOrig : origem.Nodup)
    (vivos : List ℕ) (hnV : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length)
    (hf : Fechado vivos origem) : (compactacaoDosVivos vivos origem).Nodup := …
```

**theorem** `TGLExt.NodupCanonica.compactacaoOrdenada_nodup` (proof elided · prova elidida)

> A compactação ordenada preserva Nodup.

```lean
theorem compactacaoOrdenada_nodup (origem : List (No n)) (hv : ValidaID origem)
    (hnOrig : origem.Nodup) (vivos : List ℕ) (hf : Fechado vivos origem) :
    (compactacaoOrdenada vivos origem).Nodup := …
```

**theorem** `TGLExt.NodupCanonica.compactaPendenteOrdenado_nodup` (proof elided · prova elidida)

> A compactação de um estado pendente preserva Nodup.

```lean
theorem compactaPendenteOrdenado_nodup (s : EstadoPendente n) (hv : ValidaID s.tabela)
    (hn : s.tabela.Nodup) : (compactaPendenteOrdenado s hv).tabela.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.passoVariavelCanonicoInternoCompactado_nodup` (proof elided · prova elidida)

> O passo interno completo, incluindo a compactação, preserva Nodup.

```lean
theorem passoVariavelCanonicoInternoCompactado_nodup (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) (hn : s.tabela.Nodup) :
    (passoVariavelCanonicoInternoCompactado s hv v).tabela.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.inicialDagCanonicoCompactado_nodup` (proof elided · prova elidida)

> A forma limpa de qualquer DAG não tem nós duplicados.

```lean
theorem inicialDagCanonicoCompactado_nodup (d : Dag n) :
    (inicialDagCanonicoCompactado d).estado.tabela.Nodup := …
```

**theorem** `TGLExt.NodupCanonica.iteraSuporteCompactadoInterno_nodup` (proof elided · prova elidida)

> A iteração interna preserva Nodup em todos os prefixos.

```lean
theorem iteraSuporteCompactadoInterno_nodup (vs : List (Fin n)) (s : EstadoValido n)
    (hs : s.estado.tabela.Nodup) :
    (iteraSuporteCompactadoInterno vs s).estado.tabela.Nodup := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.eliminaCanon_canon` (proof elided · prova elidida)

> Eliminar de um DAG já canônico é o mesmo que eliminar do DAG original.

```lean
theorem eliminaCanon_canon (i : Fin n) (d : Dag n) :
    eliminaCanon i (canon d) = eliminaCanon i d := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.eliminaListaCanonica_canon_cons` (proof elided · prova elidida)

> Numa sequência não vazia, canonicalizar a entrada não altera as eliminações seguintes.

```lean
theorem eliminaListaCanonica_canon_cons (i : Fin n) (is : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (i :: is) (canon d) = eliminaListaCanonica (i :: is) d := …
```

**def** `TGLExt.OrdemIntercaladaPares.formulaPares`

> Conjunção dos pares de igualdade na ordem da lista.

```lean
def formulaPares : List (Fin n × Fin n) → CNF n
  | [] => []
  | p :: ps => parIgualdade p.1 p.2 ++ formulaPares ps
```

**def** `TGLExt.OrdemIntercaladaPares.ordemPares`

> Ordem intercalada das duas letras de cada par.

```lean
def ordemPares : List (Fin n × Fin n) → List (Fin n)
  | [] => []
  | p :: ps => [p.1, p.2] ++ ordemPares ps
```

**theorem** `TGLExt.OrdemIntercaladaPares.semVar_parIgualdade` (proof elided · prova elidida)

> A ausência de v num par decorre de desigualdades nas duas coordenadas.

```lean
theorem semVar_parIgualdade (v x y : Fin n) (hx : x ≠ v) (hy : y ≠ v) :
    SemVarCNF v (parIgualdade x y) := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.semVarCNF_append` (proof elided · prova elidida)

> A ausência é preservada pela concatenação de CNFs.

```lean
theorem semVarCNF_append (v : Fin n) (a b : CNF n) :
    SemVarCNF v a → SemVarCNF v b → SemVarCNF v (a ++ b) := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.semVar_formulaPares_head` (proof elided · prova elidida)

> As duas letras do primeiro par estão ausentes de todos os pares seguintes.

```lean
theorem semVar_formulaPares_head (p : Fin n × Fin n) (ps : List (Fin n × Fin n))
    (h : ∀ q ∈ ps, p.1 ≠ q.1 ∧ p.1 ≠ q.2 ∧ p.2 ≠ q.1 ∧ p.2 ≠ q.2) :
    SemVarCNF p.1 (formulaPares ps) ∧ SemVarCNF p.2 (formulaPares ps) := …
```

**def** `TGLExt.OrdemIntercaladaPares.ParesValidos`

> Condição de pares: nomes distintos dentro do par e coordenadas disjuntas entre pares.

```lean
def ParesValidos (ps : List (Fin n × Fin n)) : Prop :=
  (∀ p ∈ ps, p.1 ≠ p.2) ∧
    List.Pairwise (fun p q => p.1 ≠ q.1 ∧ p.1 ≠ q.2 ∧ p.2 ≠ q.1 ∧ p.2 ≠ q.2) ps
```

**theorem** `TGLExt.OrdemIntercaladaPares.eliminaListaCanonica_ordemPares` (proof elided · prova elidida)

> Toda família de pares válidos colapsa estruturalmente a verdadeiro na ordem intercalada.

```lean
theorem eliminaListaCanonica_ordemPares (ps : List (Fin n × Fin n))
    (hv : ParesValidos ps) :
    eliminaListaCanonica (ordemPares ps) (dagFormula (formulaPares ps)) = .verdadeiro := …
```

**def** `TGLExt.OrdemIntercaladaPares.paresDe`

> Pares indexados pelas posições de finRange k.

```lean
def paresDe {k n : ℕ} (X Y : Fin k → Fin n) : List (Fin n × Fin n) :=
  (List.finRange k).map fun i => (X i, Y i)
```

**theorem** `TGLExt.OrdemIntercaladaPares.formulaPares_paresDe` (proof elided · prova elidida)

> A fórmula dos pares indexados é igualdadesEm.

```lean
theorem formulaPares_paresDe {k n : ℕ} (X Y : Fin k → Fin n) :
    formulaPares (paresDe X Y) = CotaInicialLimpa.igualdadesEm X Y := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.ordemPares_paresDe` (proof elided · prova elidida)

> A ordem dos pares indexados é a intercalada.

```lean
theorem ordemPares_paresDe {k n : ℕ} (X Y : Fin k → Fin n) :
    ordemPares (paresDe X Y) = (List.finRange k).flatMap fun i => [X i, Y i] := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.pairwise_paresDe_list` (proof elided · prova elidida)

> Pairwise para os pares, usando que finRange não repete índices.

```lean
theorem pairwise_paresDe_list {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') : ∀ l : List (Fin k), l.Nodup →
      List.Pairwise (fun p q => p.1 ≠ q.1 ∧ p.1 ≠ q.2 ∧ p.2 ≠ q.1 ∧ p.2 ≠ q.2)
        (l.map fun i => (X i, Y i)) := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.paresValidos_paresDe` (proof elided · prova elidida)

> Injetividade das duas famílias e disjunção das imagens implicam ParesValidos.

```lean
theorem paresValidos_paresDe {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') : ParesValidos (paresDe X Y) := …
```

**theorem** `TGLExt.OrdemIntercaladaPares.eliminaListaCanonica_igualdadesEm` (proof elided · prova elidida)

> A família uniforme das igualdades colapsa a verdadeiro na ordem intercalada.

```lean
theorem eliminaListaCanonica_igualdadesEm {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') :
    eliminaListaCanonica ((List.finRange k).flatMap fun i => [X i, Y i])
      (dagFormula (CotaInicialLimpa.igualdadesEm X Y)) = .verdadeiro := …
```

**theorem** `TGLExt.CotaInternaCanonica.internoRestritoCanonico_tamanho_tabela` (proof elided · prova elidida)

> Cada nó da restrição interna acrescenta no máximo um registro.

```lean
theorem internoRestritoCanonico_tamanho_tabela (v : Fin n) (b : Bool) (mapa : List ℕ)
    (no : No n) (t : List (No n)) :
    (internoRestritoCanonico v b mapa no t).1.length ≤ t.length + 1 := …
```

**theorem** `TGLExt.CotaInternaCanonica.passoRestricaoCanonico_tamanho_tabela` (proof elided · prova elidida)

> Um passo da restrição interna tem a cota de um interning.

```lean
theorem passoRestricaoCanonico_tamanho_tabela (t : List (No n)) (v : Fin n) (b : Bool)
    (k : ℕ) (s : EstadoRestricao n) :
    (passoRestricaoCanonico t v b k s).tabela.length ≤ s.tabela.length + 1 := …
```

**theorem** `TGLExt.CotaInternaCanonica.restringeAteCanonico_tamanho_tabela` (proof elided · prova elidida)

> Processar k nós antigos acrescenta no máximo k registros à base.

```lean
theorem restringeAteCanonico_tamanho_tabela (t : List (No n)) (v : Fin n) (b : Bool)
    (base : List (No n)) : ∀ k : ℕ,
      (restringeAteCanonico t v b base k).tabela.length ≤ base.length + k := …
```

**theorem** `TGLExt.CotaInternaCanonica.restringeIDMemoCanonico_tamanho_tabela` (proof elided · prova elidida)

> A restrição completa de um ID tem cota base + tabela antiga.

```lean
theorem restringeIDMemoCanonico_tamanho_tabela (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (b : Bool) (base : List (No n)) (i : ℕ) :
    (restringeIDMemoCanonico t hv v b base i).1.length ≤ base.length + t.length := …
```

**theorem** `TGLExt.CotaInternaCanonica.eliminaIDMemoCanonicaInterna_tamanho_tabela` (proof elided · prova elidida)

> A eliminação interna inteira tem cota 3|t|+1.

```lean
theorem eliminaIDMemoCanonicaInterna_tamanho_tabela (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (i : ℕ) :
    (eliminaIDMemoCanonicaInterna t hv v i).1.length ≤ 3 * t.length + 1 := …
```

**theorem** `TGLExt.CotaInternaCanonica.passoVariavelCanonicoInterno_cota_superior` (proof elided · prova elidida)

> Antes da compactação, o passo interno é dominado por tabela e raízes de entrada.

```lean
theorem passoVariavelCanonicoInterno_cota_superior (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInterno s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := …
```

**theorem** `TGLExt.CotaInternaCanonica.passoVariavelCanonicoInternoCompactado_cota_superior` (proof elided · prova elidida)

> A compactação preserva a cota superior do passo interno.

```lean
theorem passoVariavelCanonicoInternoCompactado_cota_superior (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInternoCompactado s hv v).tabela.length ≤
      3 * (s.tabela.length + s.raizes.length + 1) + 1 := …
```

**theorem** `TGLExt.CotaInternaCanonica.passoVariavelCanonicoInterno_raizes_length` (proof elided · prova elidida)

> O passo interno acrescenta no máximo uma raiz pendente.

```lean
theorem passoVariavelCanonicoInterno_raizes_length (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInterno s hv v).raizes.length ≤ s.raizes.length + 1 := …
```

**theorem** `TGLExt.CotaInternaCanonica.passoVariavelCanonicoInternoCompactado_raizes_length` (proof elided · prova elidida)

> A compactação preserva essa cota de raízes.

```lean
theorem passoVariavelCanonicoInternoCompactado_raizes_length (s : EstadoPendente n)
    (hv : ValidaID s.tabela) (v : Fin n) :
    (passoVariavelCanonicoInternoCompactado s hv v).raizes.length ≤ s.raizes.length + 1 := …
```

**theorem** `TGLExt.CotaInternaCanonica.iteraSuporteCompactadoInterno_raizes_length` (proof elided · prova elidida)

> Após k passos internos há no máximo k raízes além das iniciais.

```lean
theorem iteraSuporteCompactadoInterno_raizes_length (vs : List (Fin n)) (s : EstadoValido n) :
    (iteraSuporteCompactadoInterno vs s).estado.raizes.length ≤
      s.estado.raizes.length + vs.length := …
```

**theorem** `TGLExt.CanonNormalForma.canon_eCanon` (proof elided · prova elidida)

> canon comuta com eCanon.

```lean
theorem canon_eCanon (a b : Dag n) :
    canon (eCanon a b) = eCanon (canon a) (canon b) := …
```

**theorem** `TGLExt.CanonNormalForma.canon_ouCanon` (proof elided · prova elidida)

> canon comuta com ouCanon.

```lean
theorem canon_ouCanon (a b : Dag n) :
    canon (ouCanon a b) = ouCanon (canon a) (canon b) := …
```

**theorem** `TGLExt.CanonNormalForma.canon_idem` (proof elided · prova elidida)

> canon é idempotente.

```lean
theorem canon_idem (d : Dag n) : canon (canon d) = canon d := …
```

**theorem** `TGLExt.CanonNormalForma.eliminaListaCanonica_de_canon`

> Canonicalizar a entrada e fazer a sequência canônica é canon da eliminação simples.

```lean
theorem eliminaListaCanonica_de_canon :
    ∀ (is : List (Fin n)) (d : Dag n),
      eliminaListaCanonica is (canon d) = canon (eliminaLista is d)
  | [], _ => rfl
  | i :: is, d => by
      show eliminaListaCanonica is (eliminaCanon i (canon d)) = canon (eliminaLista is (elimina i d))
      rw [eliminaCanon_canon]
      exact eliminaListaCanonica_de_canon is (elimina i d)
```

**theorem** `TGLExt.CanonNormalForma.eliminaListaCanonica_cons` (proof elided · prova elidida)

> Uma sequência não vazia canonicalizada é canon da eliminação simples.

```lean
theorem eliminaListaCanonica_cons (i : Fin n) (is : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (i :: is) d = canon (eliminaLista (i :: is) d) := …
```

**def** `TGLExt.FormaDeDag.FormaDe`

> Um ID representa um DAG pelo seu nó e, recursivamente, pelos IDs dos filhos.

```lean
def FormaDe (t : List (No n)) (i : ℕ) : Dag n → Prop
  | .falso => t[i]? = some No.falso
  | .verdadeiro => t[i]? = some No.verdadeiro
  | .letra l => t[i]? = some (No.letra l)
  | .e a b => ∃ ia ib, t[i]? = some (No.e ia ib) ∧ FormaDe t ia a ∧ FormaDe t ib b
  | .ou a b => ∃ ia ib, t[i]? = some (No.ou ia ib) ∧ FormaDe t ia a ∧ FormaDe t ib b
```

**theorem** `TGLExt.FormaDeDag.formaDe_limite` (proof elided · prova elidida)

> Um ID que representa um DAG está dentro da tabela.

```lean
theorem formaDe_limite {t : List (No n)} {i : ℕ} {d : Dag n} (h : FormaDe t i d) :
    i < t.length := …
```

**theorem** `TGLExt.FormaDeDag.formaDe_extensao` (proof elided · prova elidida)

> Toda extensão da tabela preserva a forma representada por um ID antigo.

```lean
theorem formaDe_extensao {t u : List (No n)} (he : Extensao t u) {i : ℕ} {d : Dag n}
    (h : FormaDe t i d) : FormaDe u i d := …
```

**theorem** `TGLExt.FormaDeDag.formaDe_unica` (proof elided · prova elidida)

> Um mesmo ID representa no máximo um DAG.

```lean
theorem formaDe_unica {t : List (No n)} :
    ∀ (a b : Dag n) {i : ℕ}, FormaDe t i a → FormaDe t i b → a = b := …
```

**theorem** `TGLExt.FormaDeDag.formaDe_id_unica` (proof elided · prova elidida)

> Numa tabela Nodup, um mesmo DAG tem no máximo um ID.

```lean
theorem formaDe_id_unica {t : List (No n)} (hn : t.Nodup) {d : Dag n} :
    ∀ {i j : ℕ}, FormaDe t i d → FormaDe t j d → i = j := …
```

**theorem** `TGLExt.FormaDeDag.internoE_forma` (proof elided · prova elidida)

> internoE transporta as formas dos dois argumentos para eCanon.

```lean
theorem internoE_forma {t : List (No n)} (hn : t.Nodup) {a b : ℕ} {da db : Dag n}
    (ha : FormaDe t a da) (hb : FormaDe t b db) :
    let r := …
```

**theorem** `TGLExt.FormaDeDag.internoOU_forma` (proof elided · prova elidida)

> internoOU transporta as formas dos dois argumentos para ouCanon.

```lean
theorem internoOU_forma {t : List (No n)} (hn : t.Nodup) {a b : ℕ} {da db : Dag n}
    (ha : FormaDe t a da) (hb : FormaDe t b db) :
    let r := …
```

**theorem** `TGLExt.FormaDeDag.internoDAGCanonica_forma` (proof elided · prova elidida)

> A raiz do interning canônico representa exatamente a forma canônica do DAG.

```lean
theorem internoDAGCanonica_forma (d : Dag n) :
    ∀ (t : List (No n)), ValidaID t → t.Nodup →
      let r := …
```

**def** `TGLExt.TransporteForma.desenrolaID`

> Desenrola um ID em um DAG, usando ValidaID para descer aos filhos estritamente menores.

```lean
def desenrolaID (t : List (No n)) (hv : ValidaID t) (i : ℕ) : Dag n :=
  match h : t[i]? with
  | some (No.e a b) => .e (desenrolaID t hv a) (desenrolaID t hv b)
  | some (No.ou a b) => .ou (desenrolaID t hv a) (desenrolaID t hv b)
  | some No.falso => .falso
  | some No.verdadeiro => .verdadeiro
  | some (No.letra l) => .letra l
  | none => .falso
```

**theorem** `TGLExt.TransporteForma.formaDe_desenrolaID` (proof elided · prova elidida)

> Todo ID representa o DAG que ele desenrola.

```lean
theorem formaDe_desenrolaID (t : List (No n)) (hv : ValidaID t) (i : ℕ)
    (hi : i < t.length) : FormaDe t i (desenrolaID t hv i) := …
```

**theorem** `TGLExt.TransporteForma.formaDe_compactacaoDosVivos` (proof elided · prova elidida)

> A compactação concreta preserva a forma de todo ID vivo.

```lean
theorem formaDe_compactacaoDosVivos (t : List (No n)) (vivos : List ℕ)
    (hf : Fechado vivos t) {i : ℕ} (hi : i ∈ vivos) {d : Dag n} (hd : FormaDe t i d) :
    FormaDe (compactacaoDosVivos vivos t) (indiceNat i vivos) d := …
```

**theorem** `TGLExt.TransporteForma.formaDe_compactacaoOrdenada` (proof elided · prova elidida)

> A compactação ordenada preserva a forma dos vivos.

```lean
theorem formaDe_compactacaoOrdenada (t : List (No n)) (hv : ValidaID t)
    (vivos : List ℕ) (hf : Fechado vivos t) {i : ℕ} (hi : i ∈ vivos)
    (hi0 : i < t.length) {d : Dag n} (hd : FormaDe t i d) :
    FormaDe (compactacaoOrdenada vivos t) (indiceNat i (ordenaVivos vivos t)) d := …
```

**theorem** `TGLExt.TransporteForma.desenrolaID_falso` (proof elided · prova elidida)

> Equações controladas do desenrolamento, sem expansão recursiva pelo simplificador.

```lean
theorem desenrolaID_falso (t : List (No n)) (hv : ValidaID t) {i : ℕ}
    (h : t[i]? = some No.falso) : desenrolaID t hv i = .falso := …
```

**theorem** `TGLExt.TransporteForma.desenrolaID_verdadeiro` (proof elided · prova elidida)

```lean
theorem desenrolaID_verdadeiro (t : List (No n)) (hv : ValidaID t) {i : ℕ}
    (h : t[i]? = some No.verdadeiro) : desenrolaID t hv i = .verdadeiro := …
```

**theorem** `TGLExt.TransporteForma.desenrolaID_letra` (proof elided · prova elidida)

```lean
theorem desenrolaID_letra (t : List (No n)) (hv : ValidaID t) {i : ℕ} {l : Literal n}
    (h : t[i]? = some (No.letra l)) : desenrolaID t hv i = .letra l := …
```

**theorem** `TGLExt.TransporteForma.desenrolaID_e` (proof elided · prova elidida)

```lean
theorem desenrolaID_e (t : List (No n)) (hv : ValidaID t) {i a b : ℕ}
    (h : t[i]? = some (No.e a b)) :
    desenrolaID t hv i = .e (desenrolaID t hv a) (desenrolaID t hv b) := …
```

**theorem** `TGLExt.TransporteForma.desenrolaID_ou` (proof elided · prova elidida)

```lean
theorem desenrolaID_ou (t : List (No n)) (hv : ValidaID t) {i a b : ℕ}
    (h : t[i]? = some (No.ou a b)) :
    desenrolaID t hv i = .ou (desenrolaID t hv a) (desenrolaID t hv b) := …
```

**theorem** `TGLExt.TransporteForma.restringeAteCanonico_forma` (proof elided · prova elidida)

> Cada ID processado pela restrição representa o seu DAG desenrolado, restringido e canonicalizado.

```lean
theorem restringeAteCanonico_forma (t : List (No n)) (hv : ValidaID t) (v : Fin n) (b : Bool)
    (base : List (No n)) (hbV : ValidaID base) (hbN : base.Nodup) :
    ∀ (k : ℕ), k ≤ t.length → ∀ (i : ℕ), i < k →
      FormaDe (restringeAteCanonico t v b base k).tabela
        ((restringeAteCanonico t v b base k).mapa[i]?.getD 0)
        (canon (restringe v b (desenrolaID t hv i))) := …
```

**theorem** `TGLExt.TransporteForma.restringeIDMemoCanonico_forma` (proof elided · prova elidida)

> A restrição completa de um ID representa a restrição canônica do DAG desenrolado.

```lean
theorem restringeIDMemoCanonico_forma (t : List (No n)) (hv : ValidaID t) (hn : t.Nodup)
    (v : Fin n) (b : Bool) (base : List (No n)) (hbV : ValidaID base) (hbN : base.Nodup)
    (i : ℕ) (hi : i < t.length) :
    FormaDe (restringeIDMemoCanonico t hv v b base i).1
      (restringeIDMemoCanonico t hv v b base i).2
      (canon (restringe v b (desenrolaID t hv i))) := …
```

**theorem** `TGLExt.TransporteForma.eliminaIDMemoCanonicaInterna_forma` (proof elided · prova elidida)

> A eliminação interna representa exatamente eliminaCanon do DAG desenrolado.

```lean
theorem eliminaIDMemoCanonicaInterna_forma (t : List (No n)) (hv : ValidaID t) (hn : t.Nodup)
    (v : Fin n) (i : ℕ) (hi : i < t.length) :
    let r := …
```

**theorem** `TGLExt.IsoPorDesenrolamento.desenrolaID_inj` (proof elided · prova elidida)

> O desenrolamento é injetivo entre IDs válidos de uma tabela Nodup.

```lean
theorem desenrolaID_inj (t : List (No n)) (hv : ValidaID t) (hn : t.Nodup)
    {i j : ℕ} (hi : i < t.length) (hj : j < t.length)
    (h : desenrolaID t hv i = desenrolaID t hv j) : i = j := …
```

**def** `TGLExt.IsoPorDesenrolamento.mapaUnroll`

> Mapa escolhido pela cobertura dos DAGs desenrolados.

```lean
def mapaUnroll (A B : EstadoPendente n) (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (h : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i) :
    ℕ → ℕ :=
  fun i => if hi : i < A.tabela.length then Classical.choose (h i hi) else 0
```

**theorem** `TGLExt.IsoPorDesenrolamento.mapaUnroll_spec` (proof elided · prova elidida)

> A especificação do mapa escolhido para um ID válido.

```lean
theorem mapaUnroll_spec (A B : EstadoPendente n) (hvA : ValidaID A.tabela)
    (hvB : ValidaID B.tabela)
    (h : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i)
    {i : ℕ} (hi : i < A.tabela.length) :
    mapaUnroll A B hvA hvB h i < B.tabela.length ∧
      desenrolaID B.tabela hvB (mapaUnroll A B hvA hvB h i) = desenrolaID A.tabela hvA i := …
```

**theorem** `TGLExt.IsoPorDesenrolamento.nos_mapaUnroll` (proof elided · prova elidida)

> O mapa por cobertura preserva os nós e traduz os filhos pelo mesmo mapa.

```lean
theorem nos_mapaUnroll (A B : EstadoPendente n) (hvA : ValidaID A.tabela)
    (hvB : ValidaID B.tabela) (hnB : B.tabela.Nodup)
    (h : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i)
    {i : ℕ} {no : No n} (hi : A.tabela[i]? = some no) :
    B.tabela[mapaUnroll A B hvA hvB h i]? =
      some (mapaNo (mapaUnroll A B hvA hvB h) no) := …
```

**def** `TGLExt.IsoPorDesenrolamento.isomorfismoUnroll`

> Cobertura nos dois sentidos e raízes únicas equivalentes induzem um isomorfismo de IDs.

```lean
def isomorfismoUnroll {A B : EstadoPendente n} (hvA : ValidaID A.tabela)
    (hvB : ValidaID B.tabela) (hnA : A.tabela.Nodup) (hnB : B.tabela.Nodup)
    (hAB : ∀ i, i < A.tabela.length →
      ∃ j, j < B.tabela.length ∧ desenrolaID B.tabela hvB j = desenrolaID A.tabela hvA i)
    (hBA : ∀ i, i < B.tabela.length →
      ∃ j, j < A.tabela.length ∧ desenrolaID A.tabela hvA j = desenrolaID B.tabela hvB i)
    (hroots : ∃ rA rB, A.raizes = [rA] ∧ B.raizes = [rB] ∧
      desenrolaID A.tabela hvA rA = desenrolaID B.tabela hvB rB) :
    IsomorfismoIDs A B := …
```

**theorem** `TGLExt.CoberturaPorForma.desenrola_mem_subDags_de_alc` (proof elided · prova elidida)

> Todo ID alcançável desenrola um sub-DAG da raiz.

```lean
theorem desenrola_mem_subDags_de_alc (t : List (No n)) (hv : ValidaID t)
    {root i : ℕ} (hAlc : Alc t root i) :
    desenrolaID t hv i ∈ subDags (desenrolaID t hv root) := …
```

**theorem** `TGLExt.CoberturaPorForma.existe_desenrola_subDag` (proof elided · prova elidida)

> Toda sub-DAG de uma raiz representada ocorre como desenrolamento de algum ID.

```lean
theorem existe_desenrola_subDag (t : List (No n)) (hv : ValidaID t) {r : ℕ} {d : Dag n}
    (hr : FormaDe t r d) :
    ∀ {d' : Dag n}, d' ∈ subDags d →
      ∃ j, j < t.length ∧ desenrolaID t hv j = d' := …
```

**theorem** `TGLExt.AlcanceDaCompactacao.alc_trans` (proof elided · prova elidida)

> Alcance por concatenação de caminhos.

```lean
theorem alc_trans {t : List (No n)} {i j k : ℕ} (h1 : Alc t i j) (h2 : Alc t j k) :
    Alc t i k := …
```

**def** `TGLExt.AlcanceDaCompactacao.AlcDeRaizes`

> Ser alcançável de alguma das raízes fornecidas.

```lean
def AlcDeRaizes (t : List (No n)) (raizes : List ℕ) (i : ℕ) : Prop :=
  ∃ r, r ∈ raizes ∧ Alc t r i
```

**theorem** `TGLExt.AlcanceDaCompactacao.alc_de_expande` (proof elided · prova elidida)

> Uma expansão mantém a propriedade de ser alcançável das raízes.

```lean
theorem alc_de_expande (origem : List (No n)) (raizes vivos : List ℕ)
    (hb : ∀ i ∈ vivos, i < origem.length)
    (hc : ∀ i ∈ vivos, AlcDeRaizes origem raizes i) :
    ∀ i ∈ expandeVivos origem vivos, AlcDeRaizes origem raizes i := …
```

**theorem** `TGLExt.AlcanceDaCompactacao.coletaVivos_alc` (proof elided · prova elidida)

> A coleta por expansões preserva o alcance das raízes iniciais.

```lean
theorem coletaVivos_alc (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ) :
    ∀ (vivos : List ℕ) (hn : vivos.Nodup) (hb : ∀ i ∈ vivos, i < origem.length),
      (∀ i ∈ vivos, AlcDeRaizes origem raizes i) →
      ∀ i ∈ coletaVivos origem hv vivos hn hb, AlcDeRaizes origem raizes i := …
```

**theorem** `TGLExt.AlcanceDaCompactacao.coletaDasRaizes_alc` (proof elided · prova elidida)

> A coleta das raízes contém apenas IDs alcançáveis delas.

```lean
theorem coletaDasRaizes_alc (origem : List (No n)) (hv : ValidaID origem) (raizes : List ℕ)
    (hb : ∀ i ∈ raizes, i < origem.length) {i : ℕ}
    (hi : i ∈ coletaDasRaizes origem hv raizes hb) : AlcDeRaizes origem raizes i := …
```

**theorem** `TGLExt.CoberturaCompactada.existe_antigo_alcancavel_desenrola_compacta` (proof elided · prova elidida)

> Cada ID compactado tem um antigo alcançável com o mesmo DAG desenrolado.

```lean
theorem existe_antigo_alcancavel_desenrola_compacta (s : EstadoPendente n)
    (hv : ValidaID s.tabela) {p : ℕ}
    (hp : p < (compactaPendenteOrdenado s hv).tabela.length) :
    ∃ i, AlcDeRaizes s.tabela s.raizes i ∧
      desenrolaID s.tabela hv i =
        desenrolaID (compactaPendenteOrdenado s hv).tabela
          (compactaPendenteOrdenado_validaID s hv) p := …
```

**def** `TGLExt.EstadosLimposIsomorfos.LimpoEm`

> Um estado limpo de d: raiz única que representa d e todos os nós são sub-DAGs de d.

```lean
def LimpoEm (A : EstadoPendente n) (hv : ValidaID A.tabela) (d : Dag n) : Prop :=
  ∃ r, A.raizes = [r] ∧ FormaDe A.tabela r d ∧
    ∀ i, i < A.tabela.length → desenrolaID A.tabela hv i ∈ subDags d
```

**def** `TGLExt.EstadosLimposIsomorfos.isomorfismo_de_limpos`

> Duas formas limpas do mesmo DAG são isomorfas.

```lean
def isomorfismo_de_limpos {A B : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hvB : ValidaID B.tabela)
    (hnA : A.tabela.Nodup) (hnB : B.tabela.Nodup)
    (hA : LimpoEm A hvA d) (hB : LimpoEm B hvB d) : IsomorfismoIDs A B := …
```

**theorem** `TGLExt.EstadosLimposIsomorfos.limpo_compactaPendenteOrdenado` (proof elided · prova elidida)

> A compactação de uma raiz que representa d produz uma forma limpa de d.

```lean
theorem limpo_compactaPendenteOrdenado (u : EstadoPendente n) (hv : ValidaID u.tabela)
    {r : ℕ} {d : Dag n} (hroots : u.raizes = [r]) (hform : FormaDe u.tabela r d) :
    LimpoEm (compactaPendenteOrdenado u hv) (compactaPendenteOrdenado_validaID u hv) d := …
```

**theorem** `TGLExt.EstadosLimposIsomorfos.limpo_inicialDagCanonicoCompactado` (proof elided · prova elidida)

> Toda inicialização canônica compactada é uma forma limpa de canon d.

```lean
theorem limpo_inicialDagCanonicoCompactado (d : Dag n) :
    LimpoEm (inicialDagCanonicoCompactado d).estado
      (inicialDagCanonicoCompactado d).valida (canon d) := …
```

**theorem** `TGLExt.EstadosLimposIsomorfos.juntaIDsCanonica_singleton_usa` (proof elided · prova elidida)

> Uma única raiz que usa a variável passa pela junção sem mudar de identidade.

```lean
theorem juntaIDsCanonica_singleton_usa (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) (r : ℕ) (hr : r < t.length) (hu : usaVariavel t v r = true) :
    juntaIDsCanonica t [r] = ((internoNo No.verdadeiro t).1, r) := …
```

**theorem** `TGLExt.EstadosLimposIsomorfos.limpo_passo_interno` (proof elided · prova elidida)

> O passo interno compactado de uma forma limpa cuja raiz usa v é limpo de eliminaCanon v d.

```lean
theorem limpo_passo_interno {A : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA d)
    (v : Fin n) (hu : usaVariavel A.tabela v (Classical.choose hA) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado A hvA v)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA v) (eliminaCanon v d) := …
```

**def** `TGLExt.EstadosLimposIsomorfos.isomorfismo_passo_limpo`

> O passo interno de uma forma limpa com ocorrência é isomorfo à inicialização limpa do eliminado.

```lean
def isomorfismo_passo_limpo {A : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA d)
    (v : Fin n) (hu : usaVariavel A.tabela v (Classical.choose hA) = true) :
    IsomorfismoIDs (passoVariavelCanonicoInternoCompactado A hvA v)
      (inicialDagCanonicoCompactado (eliminaCanon v d)).estado := by
  have hC := limpo_passo_interno hvA hnA hA v hu
  have hT := limpo_inicialDagCanonicoCompactado (eliminaCanon v d)
  have hid : canon (eliminaCanon v d) = eliminaCanon v d := by
    simpa [eliminaCanon] using canon_idem (elimina v d)
  rw [hid] at hT
  exact isomorfismo_de_limpos
    (passoVariavelCanonicoInternoCompactado_validaID A hvA v)
    (inicialDagCanonicoCompactado (eliminaCanon v d)).valida
    (passoVariavelCanonicoInternoCompactado_nodup A hvA v hnA)
    (inicialDagCanonicoCompactado_nodup (eliminaCanon v d)) hC hT
```

**theorem** `TGLExt.EstadosLimposIsomorfos.tamanho_passo_limpo` (proof elided · prova elidida)

> O tamanho da tabela é transportado exatamente pelo isomorfismo do passo limpo.

```lean
theorem tamanho_passo_limpo {A : EstadoPendente n} {d : Dag n}
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA d)
    (v : Fin n) (hu : usaVariavel A.tabela v (Classical.choose hA) = true) :
    (passoVariavelCanonicoInternoCompactado A hvA v).tabela.length =
      (inicialDagCanonicoCompactado (eliminaCanon v d)).estado.tabela.length := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.tabela_inicial_dag_le_tamanho` (proof elided · prova elidida)

> A inicialização limpa nunca excede o número de construtores do DAG.

```lean
theorem tabela_inicial_dag_le_tamanho (d : Dag n) :
    (inicialDagCanonicoCompactado d).estado.tabela.length ≤ tamanho d := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.tamanho_residuo_x` (proof elided · prova elidida)

> O residual após x tem no máximo 2|R|+5 construtores.

```lean
theorem tamanho_residuo_x (x y : Fin n) (R : CNF n) (hxy : x ≠ y) (hx : SemVarCNF x R) :
    tamanho (eliminaCanon x (dagFormula (parIgualdade x y ++ R))) ≤
      2 * tamanho (dagFormula R) + 5 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.limpo_depois_x` (proof elided · prova elidida)

> A forma limpa após x é exatamente o residual com as duas faces de y.

```lean
theorem limpo_depois_x {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R)
    (hu : usaVariavel A.tabela x (Classical.choose hA) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x)
      (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
        (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.elimina_y_residuo` (proof elided · prova elidida)

> Eliminar y do residual recupera o restante canônico.

```lean
theorem elimina_y_residuo (x y : Fin n) (R : CNF n) (hxy : x ≠ y)
    (hx : SemVarCNF x R) (hy : SemVarCNF y R) :
    eliminaCanon y (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
      (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))) = canon (dagFormula R) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.limpo_depois_xy` (proof elided · prova elidida)

> A forma limpa após x,y é o restante canônico, quando as duas ocorrências são fornecidas.

```lean
theorem limpo_depois_xy {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R) (hy : SemVarCNF y R)
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true)
    (huY : usaVariavel (passoVariavelCanonicoInternoCompactado A hvA x).tabela y
      (Classical.choose (limpo_depois_x x y R hvA hnA hA hxy hx huX)) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y)
      (passoVariavelCanonicoInternoCompactado_validaID _ _ y) (canon (dagFormula R)) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.tabela_depois_x` (proof elided · prova elidida)

> A tabela depois de x tem no máximo 2|R|+5 nós.

```lean
theorem tabela_depois_x {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R)
    (hu : usaVariavel A.tabela x (Classical.choose hA) = true) :
    (passoVariavelCanonicoInternoCompactado A hvA x).tabela.length ≤
      2 * tamanho (dagFormula R) + 5 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.tabela_depois_xy` (proof elided · prova elidida)

> Depois do par inteiro, a tabela não excede o tamanho do restante.

```lean
theorem tabela_depois_xy {A : EstadoPendente n} (x y : Fin n) (R : CNF n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ R))))
    (hxy : x ≠ y) (hx : SemVarCNF x R) (hy : SemVarCNF y R)
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true)
    (huY : usaVariavel (passoVariavelCanonicoInternoCompactado A hvA x).tabela y
      (Classical.choose (limpo_depois_x x y R hvA hnA hA hxy hx huX)) = true) :
    (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y).tabela.length ≤
      tamanho (dagFormula R) := …
```

**def** `TGLExt.CotaOrdemIntercalada.TemFolha`

> O DAG tem uma folha com a variável v.

```lean
def TemFolha (v : Fin n) : Dag n → Prop
  | .falso => False
  | .verdadeiro => False
  | .letra l => l.var = v
  | .e a b => TemFolha v a ∨ TemFolha v b
  | .ou a b => TemFolha v a ∨ TemFolha v b
```

**theorem** `TGLExt.CotaOrdemIntercalada.temFolha_eCanon_esq` (proof elided · prova elidida)

> eCanon conserva uma folha do ramo esquerdo quando o direito não é falso.

```lean
theorem temFolha_eCanon_esq (v : Fin n) (a b : Dag n)
    (ha : TemFolha v a) (hb : b ≠ .falso) : TemFolha v (eCanon a b) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.temFolha_ouCanon_esq` (proof elided · prova elidida)

> ouCanon conserva uma folha do ramo esquerdo quando o direito não é verdadeiro.

```lean
theorem temFolha_ouCanon_esq (v : Fin n) (a b : Dag n)
    (ha : TemFolha v a) (hb : b ≠ .verdadeiro) : TemFolha v (ouCanon a b) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.eCanon_ne_true_esq` (proof elided · prova elidida)

> eCanon não produz verdadeiro quando o ramo esquerdo já não é verdadeiro.

```lean
theorem eCanon_ne_true_esq (a b : Dag n) (ha : a ≠ .verdadeiro) :
    eCanon a b ≠ .verdadeiro := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.existe_folha_alc_de_forma` (proof elided · prova elidida)

> Toda folha de um DAG representado ocorre em um ID alcançável da raiz.

```lean
theorem existe_folha_alc_de_forma (t : List (No n)) (v : Fin n) {r : ℕ} {d : Dag n}
    (hr : FormaDe t r d) (h : TemFolha v d) :
    ∃ (j : ℕ) (l : Literal n), Alc t r j ∧ t[j]? = some (No.letra l) ∧ l.var = v := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.usaVariavel_de_temFolha` (proof elided · prova elidida)

> Uma folha alcançável força o suporte da raiz a conter a variável.

```lean
theorem usaVariavel_de_temFolha (t : List (No n)) (hv : ValidaID t)
    (v : Fin n) {r : ℕ} {d : Dag n} (hr : FormaDe t r d) (h : TemFolha v d) :
    usaVariavel t v r = true := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.temFolha_residual` (proof elided · prova elidida)

> O residual tem uma folha y quando o restante canônico não é falso.

```lean
theorem temFolha_residual (y : Fin n) (R : CNF n) (hR : canon (dagFormula R) ≠ .falso) :
    TemFolha y (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
      (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.usaVariavel_residual` (proof elided · prova elidida)

> A raiz do residual usa y quando o restante canônico não é falso.

```lean
theorem usaVariavel_residual (t : List (No n)) (hv : ValidaID t)
    (y : Fin n) (R : CNF n) {r : ℕ}
    (hr : FormaDe t r (ouCanon (eCanon (.letra ⟨y, false⟩) (canon (dagFormula R)))
      (eCanon (.letra ⟨y, true⟩) (canon (dagFormula R)))))
    (hR : canon (dagFormula R) ≠ .falso) : usaVariavel t y r = true := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.avalia_formulaPares_false` (proof elided · prova elidida)

> A palavra toda falsa satisfaz qualquer fórmula formada por pares x↔y.

```lean
theorem avalia_formulaPares_false (ps : List (Fin n × Fin n)) :
    avalia (fun _ => false) (dagFormula (formulaPares ps)) = true := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.canon_formulaPares_ne_falso` (proof elided · prova elidida)

> O restante de uma família de pares não canonicaliza a falso.

```lean
theorem canon_formulaPares_ne_falso (ps : List (Fin n × Fin n)) :
    canon (dagFormula (formulaPares ps)) ≠ .falso := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.usaVariavel_y_depois_x` (proof elided · prova elidida)

> A ocorrência de y depois de x é derivada para qualquer restante de pares.

```lean
theorem usaVariavel_y_depois_x {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) (hx : SemVarCNF x (formulaPares ps))
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true) :
    usaVariavel (passoVariavelCanonicoInternoCompactado A hvA x).tabela y
      (Classical.choose (limpo_depois_x x y (formulaPares ps) hvA hnA hA hxy hx huX)) = true := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.limpo_depois_xy_pares` (proof elided · prova elidida)

> O par inteiro, sem huY como premissa, devolve uma forma limpa do restante canônico.

```lean
theorem limpo_depois_xy_pares {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) (hx : SemVarCNF x (formulaPares ps)) (hy : SemVarCNF y (formulaPares ps))
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true) :
    LimpoEm (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y)
      (passoVariavelCanonicoInternoCompactado_validaID _ _ y)
      (canon (dagFormula (formulaPares ps))) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.tabela_depois_xy_pares` (proof elided · prova elidida)

> A cota depois do par inteiro vale sem premissa adicional sobre y.

```lean
theorem tabela_depois_xy_pares {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) (hx : SemVarCNF x (formulaPares ps)) (hy : SemVarCNF y (formulaPares ps))
    (huX : usaVariavel A.tabela x (Classical.choose hA) = true) :
    (passoVariavelCanonicoInternoCompactado
      (passoVariavelCanonicoInternoCompactado A hvA x)
      (passoVariavelCanonicoInternoCompactado_validaID A hvA x) y).tabela.length ≤
      tamanho (dagFormula (formulaPares ps)) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.avaliaID_formaDe` (proof elided · prova elidida)

> A forma estrutural determina a leitura de um ID com qualquer combustível acima dele.

```lean
theorem avaliaID_formaDe (t : List (No n)) (hv : ValidaID t) {r : ℕ} {d : Dag n}
    (hr : FormaDe t r d) (x : Fin n → Bool) (f : ℕ) (hf : r < f) :
    avaliaID t x f r = some (avalia x d) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.usaVariavel_de_diferenca` (proof elided · prova elidida)

> Uma diferença de leituras ao atualizar v força a ocorrência de v.

```lean
theorem usaVariavel_de_diferenca (t : List (No n)) (hv : ValidaID t) (v : Fin n) (r : ℕ)
    (hr : r < t.length) (x : Fin n → Bool) (b : Bool) (f : ℕ) (hf : r < f)
    (hdiff : avaliaID t x f r ≠ avaliaID t (Function.update x v b) f r) :
    usaVariavel t v r = true := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.avalia_dagFormula_append` (proof elided · prova elidida)

> A avaliação de uma concatenação de CNFs é a conjunção das avaliações.

```lean
theorem avalia_dagFormula_append (a b : CNF n) (x : Fin n → Bool) :
    avalia x (dagFormula (a ++ b)) = (avalia x (dagFormula a) && avalia x (dagFormula b)) := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.usaVariavel_x_na_raiz` (proof elided · prova elidida)

> A raiz de uma forma limpa com o par x↔y à frente usa x.

```lean
theorem usaVariavel_x_na_raiz {A : EstadoPendente n} (x y : Fin n)
    (ps : List (Fin n × Fin n)) (hvA : ValidaID A.tabela)
    (hA : LimpoEm A hvA (canon (dagFormula (parIgualdade x y ++ formulaPares ps))))
    (hxy : x ≠ y) : usaVariavel A.tabela x (Classical.choose hA) = true := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.pesoCNF_append_local` (proof elided · prova elidida)

> A concatenação de CNFs soma seus pesos.

```lean
theorem pesoCNF_append_local (a b : CNF n) :
    pesoCNF (a ++ b) = pesoCNF a + pesoCNF b := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.formulaPares_length` (proof elided · prova elidida)

> A fórmula de ps pares tem 2·|ps| cláusulas.

```lean
theorem formulaPares_length (ps : List (Fin n × Fin n)) :
    (formulaPares ps).length = 2 * ps.length := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.formulaPares_peso` (proof elided · prova elidida)

> Cada par contribui com quatro literais.

```lean
theorem formulaPares_peso (ps : List (Fin n × Fin n)) :
    pesoCNF (formulaPares ps) = 4 * ps.length := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.tamanho_dagFormula_formulaPares` (proof elided · prova elidida)

> O DAG de ps pares tem exatamente 12·|ps|+1 construtores.

```lean
theorem tamanho_dagFormula_formulaPares (ps : List (Fin n × Fin n)) :
    tamanho (dagFormula (formulaPares ps)) = 12 * ps.length + 1 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.tabela_limpo_canon_le_tamanho` (proof elided · prova elidida)

> Toda forma limpa canônica é transportada para a cota da inicialização.

```lean
theorem tabela_limpo_canon_le_tamanho {A : EstadoPendente n} (d : Dag n)
    (hvA : ValidaID A.tabela) (hnA : A.tabela.Nodup) (hA : LimpoEm A hvA (canon d)) :
    A.tabela.length ≤ tamanho d := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.cota_take_ordemPares_aux` (proof elided · prova elidida)

> Envelope linear para qualquer prefixo da ordem intercalada, em qualquer estado limpo.

```lean
theorem cota_take_ordemPares_aux (m : ℕ) (ps : List (Fin n × Fin n)) (S : EstadoValido n)
    (hnS : S.estado.tabela.Nodup)
    (hS : LimpoEm S.estado S.valida (canon (dagFormula (formulaPares ps))))
    (hp : ParesValidos ps)
    (hbase : S.estado.tabela.length ≤ tamanho (dagFormula (formulaPares ps))) :
    (iteraSuporteCompactadoInterno ((ordemPares ps).take m) S).estado.tabela.length ≤
      24 * ps.length + 5 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.cota_take_ordemPares` (proof elided · prova elidida)

> A hipótese numérica da recorrência decorre da forma limpa e de Nodup.

```lean
theorem cota_take_ordemPares (m : ℕ) (ps : List (Fin n × Fin n)) (S : EstadoValido n)
    (hnS : S.estado.tabela.Nodup)
    (hS : LimpoEm S.estado S.valida (canon (dagFormula (formulaPares ps))))
    (hp : ParesValidos ps) :
    (iteraSuporteCompactadoInterno ((ordemPares ps).take m) S).estado.tabela.length ≤
      24 * ps.length + 5 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.cota_ordemPares` (proof elided · prova elidida)

> A ordem intercalada inteira mantém uma tabela linear no número de pares.

```lean
theorem cota_ordemPares (ps : List (Fin n × Fin n)) (S : EstadoValido n)
    (hnS : S.estado.tabela.Nodup)
    (hS : LimpoEm S.estado S.valida (canon (dagFormula (formulaPares ps))))
    (hp : ParesValidos ps) :
    (iteraSuporteCompactadoInterno (ordemPares ps) S).estado.tabela.length ≤
      24 * ps.length + 5 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.cota_ordemPares_inicial` (proof elided · prova elidida)

> A cota linear vale desde a inicialização canônica compactada.

```lean
theorem cota_ordemPares_inicial (ps : List (Fin n × Fin n)) (hp : ParesValidos ps) :
    (iteraSuporteCompactadoInterno (ordemPares ps)
      (inicialDagCanonicoCompactado (dagFormula (formulaPares ps)))).estado.tabela.length ≤
        24 * ps.length + 5 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.cota_ordem_intercalada_igualdadesEm` (proof elided · prova elidida)

> Especialização às igualdades indexadas: no máximo 24k+5 nós.

```lean
theorem cota_ordem_intercalada_igualdadesEm {k n : ℕ} (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') :
    (iteraSuporteCompactadoInterno ((List.finRange k).flatMap fun i => [X i, Y i])
      (inicialDagCanonicoCompactado
        (dagFormula (TGLExt.CotaInicialLimpa.igualdadesEm X Y)))).estado.tabela.length ≤
          24 * k + 5 := …
```

**theorem** `TGLExt.CotaOrdemIntercalada.cota_take_ordem_intercalada_igualdadesEm` (proof elided · prova elidida)

> Todos os prefixos da família indexada têm a mesma cota linear uniforme.

```lean
theorem cota_take_ordem_intercalada_igualdadesEm {k n : ℕ} (m : ℕ) (X Y : Fin k → Fin n)
    (hX : Function.Injective X) (hY : Function.Injective Y)
    (hXY : ∀ i i', X i ≠ Y i') :
    (iteraSuporteCompactadoInterno
      (((List.finRange k).flatMap fun i => [X i, Y i]).take m)
      (inicialDagCanonicoCompactado
        (dagFormula (TGLExt.CotaInicialLimpa.igualdadesEm X Y)))).estado.tabela.length ≤
          24 * k + 5 := …
```

