<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 219 of 224 · parte 219 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_218.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_220.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OsPasseiosDeWigner` · v421 · 70 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsPasseiosDeWigner.lean)

> ## Passeios, arestas e vértices

**def** `TGLExt.OsPasseiosDeWigner.arestas`

> As arestas (não orientadas) do passeio `x → l₁ → l₂ → ⋯`.

```lean
def arestas : α → List α → List (Sym2 α)
  | _, [] => []
  | x, y :: l => s(x, y) :: arestas y l
```

**def** `TGLExt.OsPasseiosDeWigner.fim`

> O último vértice do passeio `x → l₁ → ⋯`.

```lean
def fim : α → List α → α
  | x, [] => x
  | _, y :: l => fim y l
```

**theorem** `TGLExt.OsPasseiosDeWigner.arestas_nil` (proof elided · prova elidida)

```lean
@[simp] theorem arestas_nil (x : α) : arestas x [] = [] := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.arestas_cons` (proof elided · prova elidida)

```lean
@[simp] theorem arestas_cons (x y : α) (l : List α) :
    arestas x (y :: l) = s(x, y) :: arestas y l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.fim_nil` (proof elided · prova elidida)

```lean
@[simp] theorem fim_nil (x : α) : fim x [] = x := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.fim_cons` (proof elided · prova elidida)

```lean
@[simp] theorem fim_cons (x y : α) (l : List α) : fim x (y :: l) = fim y l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.fim_append` (proof elided · prova elidida)

```lean
theorem fim_append (x : α) (p q : List α) : fim x (p ++ q) = fim (fim x p) q := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.arestas_append` (proof elided · prova elidida)

```lean
theorem arestas_append (x : α) (p q : List α) :
    arestas x (p ++ q) = arestas x p ++ arestas (fim x p) q := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.length_arestas` (proof elided · prova elidida)

```lean
theorem length_arestas (x : α) (l : List α) : (arestas x l).length = l.length := …
```

**def** `TGLExt.OsPasseiosDeWigner.vert`

> Os vértices visitados pelo passeio.

```lean
def vert (x : α) (l : List α) : Finset α := insert x l.toFinset
```

**def** `TGLExt.OsPasseiosDeWigner.arestasNL`

> As arestas distintas que não são laços.

```lean
def arestasNL (x : α) (l : List α) : Finset (Sym2 α) :=
  (arestas x l).toFinset.filter (fun e => ¬ e.IsDiag)
```

**theorem** `TGLExt.OsPasseiosDeWigner.vert_cons` (proof elided · prova elidida)

```lean
theorem vert_cons (x y : α) (l : List α) : vert x (y :: l) = insert x (vert y l) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.mem_vert` (proof elided · prova elidida)

```lean
theorem mem_vert {x v : α} {l : List α} : v ∈ vert x l ↔ v = x ∨ v ∈ l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.mem_vert_self` (proof elided · prova elidida)

```lean
theorem mem_vert_self (x : α) (l : List α) : x ∈ vert x l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.fim_mem_vert` (proof elided · prova elidida)

```lean
theorem fim_mem_vert (x : α) (l : List α) : fim x l ∈ vert x l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.fim_mem` (proof elided · prova elidida)

```lean
theorem fim_mem {x : α} {l : List α} (h : l ≠ []) : fim x l ∈ l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.vert_append` (proof elided · prova elidida)

```lean
theorem vert_append (x : α) (p q : List α) :
    vert x (p ++ q) = vert x p ∪ vert (fim x p) q := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.mem_vert_of_mem_arestas` (proof elided · prova elidida)

```lean
theorem mem_vert_of_mem_arestas {x : α} {l : List α} {e : Sym2 α} (he : e ∈ arestas x l)
    {v : α} (hv : v ∈ e) : v ∈ vert x l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.mem_arestas_of_mem_arestasNL` (proof elided · prova elidida)

```lean
theorem mem_arestas_of_mem_arestasNL {x : α} {l : List α} {e : Sym2 α}
    (he : e ∈ arestasNL x l) : e ∈ arestas x l := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.arestasNL_sub` (proof elided · prova elidida)

```lean
theorem arestasNL_sub (x : α) (l : List α) : arestasNL x l ⊆ (arestas x l).toFinset := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.arestasNL_nil` (proof elided · prova elidida)

```lean
theorem arestasNL_nil (x : α) : arestasNL x ([] : List α) = ∅ := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.arestasNL_cons` (proof elided · prova elidida)

```lean
theorem arestasNL_cons (x y : α) (l : List α) :
    arestasNL x (y :: l) = if x = y then arestasNL y l else insert s(x, y) (arestasNL y l) := …
```

**def** `TGLExt.OsPasseiosDeWigner.Fechado`

> As extremidades das arestas de `F` estão em `S`.

```lean
def Fechado (S : Finset α) (F : Finset (Sym2 α)) : Prop := ∀ e ∈ F, ∀ v ∈ e, v ∈ S
```

**theorem** `TGLExt.OsPasseiosDeWigner.fechado_vert` (proof elided · prova elidida)

```lean
theorem fechado_vert (x : α) (l : List α) : Fechado (vert x l) (arestasNL x l) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cota_estendida` (proof elided · prova elidida)

> Cada vértice novo entra por uma aresta nova: se `x ∈ S` e as extremidades das arestas de `F`
>     estão em `S`, então `#(S ∪ vert x l) + #F ≤ #(F ∪ arestasNL x l) + #S`.

```lean
theorem cota_estendida (l : List α) : ∀ (x : α) (S : Finset α) (F : Finset (Sym2 α)),
    x ∈ S → Fechado S F →
    #(S ∪ vert x l) + #F ≤ #(F ∪ arestasNL x l) + #S := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cota_um` (proof elided · prova elidida)

> ★★ A cota grossa de um passeio: `#vértices ≤ #arestas distintas (sem laços) + 1`.

```lean
theorem cota_um (x : α) (l : List α) : #(vert x l) ≤ #(arestasNL x l) + 1 := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cota_passo` (proof elided · prova elidida)

> O passo da cadeia: se `#S ≤ #F + 1`, as extremidades das arestas de `F` estão em `S` e
>     `x ∈ S`, então `S ∪ vert x l` e `F ∪ arestasNL x l` satisfazem a mesma cota e o mesmo fecho.

```lean
theorem cota_passo {S : Finset α} {F : Finset (Sym2 α)} (hS : #S ≤ #F + 1)
    (hF : Fechado S F) {x : α} (hx : x ∈ S) (l : List α) :
    #(S ∪ vert x l) ≤ #(F ∪ arestasNL x l) + 1 ∧ Fechado (S ∪ vert x l) (F ∪ arestasNL x l) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cota_tres` (proof elided · prova elidida)

> Três passeios, o segundo partindo de um vértice do primeiro e o terceiro de um vértice dos dois
>     anteriores: `#vértices da união ≤ #arestas distintas sem laços da união + 1`.

```lean
theorem cota_tres {x₁ x₂ x₃ : α} {l₁ l₂ l₃ : List α} (h₂ : x₂ ∈ vert x₁ l₁)
    (h₃ : x₃ ∈ vert x₁ l₁ ∪ vert x₂ l₂) :
    #(vert x₁ l₁ ∪ vert x₂ l₂ ∪ vert x₃ l₃)
      ≤ #(arestasNL x₁ l₁ ∪ arestasNL x₂ l₂ ∪ arestasNL x₃ l₃) + 1 := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cota_dois` (proof elided · prova elidida)

> Dois passeios, o segundo partindo de um vértice do primeiro:
>     `#vértices da união ≤ #arestas distintas sem laços da união + 1`.

```lean
theorem cota_dois {x₁ x₂ : α} {l₁ l₂ : List α} (h₂ : x₂ ∈ vert x₁ l₁) :
    #(vert x₁ l₁ ∪ vert x₂ l₂) ≤ #(arestasNL x₁ l₁ ∪ arestasNL x₂ l₂) + 1 := …
```

**def** `TGLExt.OsPasseiosDeWigner.ParL`

> Uma lista de arestas é par se toda aresta aparece um número par de vezes.

```lean
def ParL (L : List (Sym2 α)) : Prop := ∀ e ∈ L, Even (L.count e)
```

**instance** `(instance)`

```lean
instance (L : List (Sym2 α)) : Decidable (ParL L) := by
  unfold ParL
  infer_instance
```

**theorem** `TGLExt.OsPasseiosDeWigner.ParL.even_count` (proof elided · prova elidida)

```lean
theorem ParL.even_count {L : List (Sym2 α)} (h : ParL L) (e : Sym2 α) : Even (L.count e) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.parL_of_even_count` (proof elided · prova elidida)

```lean
theorem parL_of_even_count {L : List (Sym2 α)} (h : ∀ e, Even (L.count e)) : ParL L := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.dois_le_count` (proof elided · prova elidida)

```lean
theorem dois_le_count {L : List (Sym2 α)} (h : ParL L) {e : Sym2 α} (he : e ∈ L) :
    2 ≤ L.count e := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.dois_card_le_length` (proof elided · prova elidida)

> ★★ Numa lista par, `2 · #arestas distintas ≤ comprimento da lista`.

```lean
theorem dois_card_le_length {L : List (Sym2 α)} (h : ParL L) : 2 * #L.toFinset ≤ L.length := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.even_length` (proof elided · prova elidida)

```lean
theorem even_length {L : List (Sym2 α)} (h : ParL L) : Even L.length := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.parL_append` (proof elided · prova elidida)

```lean
theorem parL_append {L₁ L₂ : List (Sym2 α)} (h₁ : ParL L₁) (h₂ : ParL L₂) : ParL (L₁ ++ L₂) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cota_par` (proof elided · prova elidida)

> ★★★ Um passeio par de comprimento `m` visita no máximo `m/2 + 1` vértices.

```lean
theorem cota_par {x : α} {l : List α} (h : ParL (arestas x l)) :
    2 * #(vert x l) ≤ l.length + 2 := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.maximo_card_D` (proof elided · prova elidida)

```lean
theorem maximo_card_D {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) : 2 * #(arestas x l).toFinset = l.length := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.maximo_sem_lacos` (proof elided · prova elidida)

```lean
theorem maximo_sem_lacos {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) : arestasNL x l = (arestas x l).toFinset := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.maximo_nao_laco` (proof elided · prova elidida)

```lean
theorem maximo_nao_laco {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) {e : Sym2 α} (he : e ∈ arestas x l) : ¬ e.IsDiag := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.maximo_conta_dois` (proof elided · prova elidida)

```lean
theorem maximo_conta_dois {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) {e : Sym2 α} (he : e ∈ arestas x l) :
    (arestas x l).count e = 2 := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.sem_aresta_sobrando` (proof elided · prova elidida)

> ★★★ No caso extremo nenhuma aresta sobra: se o passeio é par, `2·#vértices = comprimento + 2` e
>     `F` está contido nas arestas distintas do passeio menos uma aresta `e₀` dele, então não vale
>     `#vértices ≤ #F + 1`.

```lean
theorem sem_aresta_sobrando {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) {e₀ : Sym2 α} (he₀ : e₀ ∈ arestas x l)
    {F : Finset (Sym2 α)} (hF : F ⊆ (arestas x l).toFinset.erase e₀)
    (hV : #(vert x l) ≤ #F + 1) : False := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.separa_aresta` (proof elided · prova elidida)

```lean
theorem separa_aresta {x : α} {l : List α} {e : Sym2 α} (he : e ∈ arestas x l) :
    ∃ p z q, l = p ++ z :: q ∧ e = s(fim x p, z) ∧ e ∉ arestas x p := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.separa_vertice` (proof elided · prova elidida)

```lean
theorem separa_vertice {x v : α} {l : List α} (hv : v ∈ vert x l) :
    ∃ p q, l = p ++ q ∧ fim x p = v := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.primeira_ocorrencia` (proof elided · prova elidida)

```lean
theorem primeira_ocorrencia {r : α} {l : List α} (h : r ∈ l) :
    ∃ u R, l = u ++ r :: R ∧ r ∉ u := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.separa_unica` (proof elided · prova elidida)

```lean
theorem separa_unica {r : α} {q : List α} : ∀ {q' R R' : List α}, r ∉ q → r ∉ q' →
    q ++ r :: R = q' ++ r :: R' → q = q' ∧ R = R' := …
```

**def** `TGLExt.OsPasseiosDeWigner.listas`

> As listas de comprimento `n` com entradas em `S`.

```lean
def listas (S : Finset α) : ℕ → Finset (List α)
  | 0 => {[]}
  | n + 1 => (S ×ˢ listas S n).image (fun p => p.1 :: p.2)
```

**theorem** `TGLExt.OsPasseiosDeWigner.mem_listas` (proof elided · prova elidida)

```lean
theorem mem_listas {S : Finset α} {n : ℕ} {l : List α} :
    l ∈ listas S n ↔ l.length = n ∧ ∀ y ∈ l, y ∈ S := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.card_listas` (proof elided · prova elidida)

```lean
theorem card_listas (S : Finset α) (n : ℕ) : #(listas S n) = #S ^ n := …
```

**def** `TGLExt.OsPasseiosDeWigner.arvores`

> Os passeios de árvore em `S` com raiz `r`: fechados, pares, de comprimento `2k`, com
>     `k + 1` vértices (o máximo que `cota_par` permite a um passeio par de comprimento `2k`).

```lean
def arvores (S : Finset α) (r : α) (k : ℕ) : Finset (List α) :=
  (listas S (2 * k)).filter (fun l => fim r l = r ∧ ParL (arestas r l) ∧ #(vert r l) = k + 1)
```

**theorem** `TGLExt.OsPasseiosDeWigner.mem_arvores` (proof elided · prova elidida)

```lean
theorem mem_arvores {S : Finset α} {r : α} {k : ℕ} {l : List α} :
    l ∈ arvores S r k ↔ (l.length = 2 * k ∧ ∀ y ∈ l, y ∈ S) ∧
      fim r l = r ∧ ParL (arestas r l) ∧ #(vert r l) = k + 1 := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.decompoe` (proof elided · prova elidida)

> ★★★ O PRIMEIRO RETORNO: todo passeio de árvore de comprimento `2k + 2` é
>     `r → a → T₁ → r → T₂`, com `a ∈ S ∖ {r}`, `T₁` um passeio de árvore em `S ∖ {r}` com raiz `a` e
>     comprimento `2i` (volta a `a`), `T₂` um passeio de árvore em `S ∖ vert(a, T₁)` com raiz `r` e
>     comprimento `2(k − i)`, e `i ≤ k`.

```lean
theorem decompoe {S : Finset α} {r : α} {k : ℕ} {l : List α} (hl : l ∈ arvores S r (k + 1)) :
    ∃ a q R, l = a :: (q ++ r :: R) ∧ a ∈ S.erase r ∧ ∃ i ∈ range (k + 1),
      q ∈ arvores (S.erase r) a i ∧ R ∈ arvores (S \ vert a q) r (k - i) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cola` (proof elided · prova elidida)

> A colagem inversa: dois passeios de árvore disjuntos, ligados por `r — a`, formam um.

```lean
theorem cola {S : Finset α} {r a : α} {k i : ℕ} {q R : List α} (hr : r ∈ S) (ha : a ∈ S.erase r)
    (hi : i ∈ range (k + 1)) (hq : q ∈ arvores (S.erase r) a i)
    (hR : R ∈ arvores (S \ vert a q) r (k - i)) : a :: (q ++ r :: R) ∈ arvores S r (k + 1) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.desc_add` (proof elided · prova elidida)

```lean
theorem desc_add (a i j : ℕ) :
    a.descFactorial (i + j) = a.descFactorial i * (a - i).descFactorial j := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.desc_succ'` (proof elided · prova elidida)

```lean
theorem desc_succ' (n k : ℕ) : n.descFactorial (k + 1) = n * (n - 1).descFactorial k := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.card_arvores` (proof elided · prova elidida)

> ★★★★ OS PASSEIOS DE ÁRVORE SÃO CONTADOS PELOS NÚMEROS DE CATALAN:
>     `#árvores(S, r, k) = C_k · (|S| − 1)(|S| − 2)⋯(|S| − k)`, para `r ∈ S`.

```lean
theorem card_arvores (k : ℕ) : ∀ (S : Finset α) (r : α), r ∈ S →
    #(arvores S r k) = catalan k * (#S - 1).descFactorial k := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.card_arvores_total` (proof elided · prova elidida)

> Somando sobre as raízes: `∑_r #árvores(α, r, k) = C_k · N(N − 1)⋯(N − k)`, com `N = |α|`.

```lean
theorem card_arvores_total [Fintype α] (k : ℕ) :
    ∑ r : α, #(arvores univ r k) = catalan k * (Fintype.card α).descFactorial (k + 1) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.card_poucos` (proof elided · prova elidida)

> ★★ Listas de comprimento `n` com entradas em `S` e no máximo `t` valores distintos:
>     no máximo `(t + 1)ⁿ (|S| + 1)ᵗ` delas.

```lean
theorem card_poucos (S : Finset α) (n : ℕ) : ∀ t : ℕ,
    #((listas S n).filter fun l => #l.toFinset ≤ t) ≤ (t + 1) ^ n * (#S + 1) ^ t := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.card_filtro_produto` (proof elided · prova elidida)

```lean
theorem card_filtro_produto {β : Type*} (s : Finset β) (L : Finset (List α))
    (p : β × List α → Prop) [DecidablePred p] :
    #((s ×ˢ L).filter p) = ∑ r ∈ s, #(L.filter fun l => p (r, l)) := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.partilha_aresta` (proof elided · prova elidida)

```lean
theorem partilha_aresta {L₁ L₂ : List (Sym2 α)} (hp : ParL (L₁ ++ L₂))
    (hn : ¬ (ParL L₁ ∧ ParL L₂)) : ∃ e ∈ L₁, e ∈ L₂ := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.cota_covariancia` (proof elided · prova elidida)

> ★★★ Dois passeios, o segundo fechado, cuja concatenação de arestas é par sem que as duas partes
>     o sejam, visitam juntos no máximo `(m₁ + m₂)/2 + 1` vértices.

```lean
theorem cota_covariancia {r₁ r₂ : α} {l₁ l₂ : List α} (hf₂ : fim r₂ l₂ = r₂)
    (hp : ParL (arestas r₁ l₁ ++ arestas r₂ l₂))
    (hn : ¬ (ParL (arestas r₁ l₁) ∧ ParL (arestas r₂ l₂))) :
    2 * #(vert r₁ l₁ ∪ vert r₂ l₂) ≤ l₁.length + l₂.length + 2 := …
```

**def** `TGLExt.OsPasseiosDeWigner.fechados`

> Os passeios fechados de comprimento `m`: raiz `r` e lista `l` com `fim r l = r`.

```lean
def fechados (m : ℕ) : Finset (α × List α) :=
  (univ ×ˢ listas univ m).filter fun w => fim w.1 w.2 = w.1
```

**theorem** `TGLExt.OsPasseiosDeWigner.mem_fechados` (proof elided · prova elidida)

```lean
theorem mem_fechados {m : ℕ} {w : α × List α} :
    w ∈ fechados m ↔ w.2.length = m ∧ fim w.1 w.2 = w.1 := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.card_poucos_passeios` (proof elided · prova elidida)

```lean
theorem card_poucos_passeios (m t : ℕ) :
    #((univ ×ˢ listas (univ : Finset α) m).filter fun w => #(vert w.1 w.2) ≤ t)
      ≤ (t + 1) ^ (m + 1) * (Fintype.card α + 1) ^ t := …
```

**def** `TGLExt.OsPasseiosDeWigner.numPares`

> O número de passeios fechados pares de comprimento `m` (é `E tr(Xᵐ)`, `AMatrizDeSinais.esp_traco`, para `X` simétrica de sinais ±1 independentes e
>     uniformes, diagonal inclusive, sem normalização).

```lean
def numPares (m : ℕ) : ℕ := #((fechados (α := α) m).filter fun w => ParL (arestas w.1 w.2))
```

**theorem** `TGLExt.OsPasseiosDeWigner.numPares_impar` (proof elided · prova elidida)

> ★★★ Os momentos ímpares: não há passeio fechado par de comprimento ímpar.

```lean
theorem numPares_impar (k : ℕ) : numPares (α := α) (2 * k + 1) = 0 := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.desc_le_pow_cota` (proof elided · prova elidida)

```lean
theorem desc_le_pow_cota (N : ℕ) : ∀ k : ℕ,
    N ^ (k + 1) ≤ N.descFactorial (k + 1) + (k + 1) ^ 2 * N ^ k := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.numPares_par` (proof elided · prova elidida)

> ★★★★ OS MOMENTOS PARES: o número de passeios fechados pares de comprimento `2k` em `N`
>     vértices fica entre `C_k · N(N−1)⋯(N−k)` e esse número mais `(k+1)^{2k+1} (N+1)ᵏ`.

```lean
theorem numPares_par (k : ℕ) :
    catalan k * (Fintype.card α).descFactorial (k + 1) ≤ numPares (α := α) (2 * k) ∧
    numPares (α := α) (2 * k) ≤ catalan k * (Fintype.card α).descFactorial (k + 1)
      + (k + 1) ^ (2 * k + 1) * (Fintype.card α + 1) ^ k := …
```

**theorem** `TGLExt.OsPasseiosDeWigner.card_pares_ligados` (proof elided · prova elidida)

> ★★★ Os pares `(w₁, w₂)` de passeios fechados de comprimento `m` cuja concatenação de arestas é
>     par sem que as duas partes o sejam são no máximo `(m+2)^{2m+2} (N+1)^{m+1}`, com `N = |α|`.

```lean
theorem card_pares_ligados (m : ℕ) :
    #(((fechados (α := α) m) ×ˢ (fechados (α := α) m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
        ¬ (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2)))
      ≤ (m + 2) ^ (2 * m + 2) * (Fintype.card α + 1) ^ (m + 1) := …
```

### `TGLExt.OsRelogiosInteirosDoVacuo` · v421 · 51 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsRelogiosInteirosDoVacuo.lean)

> # Os relógios inteiros de um vácuo modular
>
> `VacuoModular N`: uma álgebra de von Neumann `N` com grupo unitário fortemente contínuo que a preserva, vetor `Ω` fixo, cíclico
> e separador, e KMS na faixa (o formato do kernel). Daí sai o que
> `ATorcaoEACurvaturaEmTodoTipo` pede; a única hipótese a mais é a dimensão infinita, em
> `existem_pernas` e no teorema final.
>
> * ★★★ `inteira_de_forte`: analítica vetor a vetor e localmente limitada é analítica em norma.
> * ★★★ `suave_inteira`, `suave_aproxima`: a média gaussiana `∫e^{−b(t−z)²}σ_t(x)dt` é inteira em norma e aproxima `x`.
> * ★★★★ `suavizado_inteiro`, `inteiros_densos`: os elementos inteiros da álgebra, e os vetores `xΩ` densos.
> * ★★★★★ `o_vacuo_e_kms`: o estado do vácuo é KMS na álgebra; `o_vacuo_e_positivo`, `o_vacuo_e_fiel`.
> * ★★★★★ `existem_pernas`: em dimensão infinita há pernas independentes em qualquer número.
> * ★★★★★ `VacuoModular.o_vacuo_escreve_toda_geometria`: em dimensão infinita, pernas fixas do vácuo
>   escrevem toda métrica suave, simétrica e invertível, com torção zero na 1ª ordem e a curvatura de
>   Riemann na 2ª.
>
> ## Estatuto
>
> Vale em qualquer tipo; a aplicação à cunha de Maxwell do kernel, que cumpre o critério do núcleo
> contínuo para o tipo III₁ (`Vinculo.IsTypeIII1`), está em `OVacuoDaCunhaDeMaxwell`. `AFronteira`
> não se move. Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.inteira_de_forte` (proof elided · prova elidida)

```lean
theorem inteira_de_forte {f : ℂ → H →L[ℂ] H} (hf : ∀ v, Differentiable ℂ fun z => f z v)
    (hb : ∀ R : ℝ, ∃ C : ℝ, ∀ z : ℂ, ‖z‖ ≤ R → ‖f z‖ ≤ C) : Differentiable ℂ f := …
```

**def** `TGLExt.OsRelogiosInteirosDoVacuo.peso`

> [DEF] O peso gaussiano deslocado `e^{−b(t − z)²}`, inteiro em `z`.

```lean
def peso (b : ℝ) (z : ℂ) (t : ℝ) : ℂ := Complex.exp (-(b:ℂ) * ((t:ℂ) - z) ^ 2)
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.peso_continuo` (proof elided · prova elidida)

```lean
theorem peso_continuo (b : ℝ) (z : ℂ) : Continuous (peso b z) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.peso_norma` (proof elided · prova elidida)

```lean
theorem peso_norma (b : ℝ) (z : ℂ) (t : ℝ) :
    ‖peso b z t‖ = Real.exp (b * z.im ^ 2) * Real.exp (-b * (t - z.re) ^ 2) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.peso_integravel` (proof elided · prova elidida)

```lean
theorem peso_integravel (hb : 0 < b) (z : ℂ) : Integrable fun t => ‖peso b z t‖ := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.peso_massa` (proof elided · prova elidida)

```lean
theorem peso_massa (b : ℝ) (z : ℂ) :
    ∫ t, ‖peso b z t‖ = Real.exp (b * z.im ^ 2) * ∫ t : ℝ, Real.exp (-b * t ^ 2) := …
```

**structure** `TGLExt.OsRelogiosInteirosDoVacuo.OrbitaForte`

> [DEF] Uma ÓRBITA FORTE: contínua vetor a vetor e limitada.

```lean
structure OrbitaForte (a : ℝ → H →L[ℂ] H) (C : ℝ) : Prop where
  cont : ∀ v, Continuous fun t => a t v
  cota : ∀ t, ‖a t‖ ≤ C
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.OrbitaForte.cota_vetor` (proof elided · prova elidida)

```lean
theorem OrbitaForte.cota_vetor (ha : OrbitaForte a C) (t : ℝ) (v : H) : ‖a t v‖ ≤ C * ‖v‖ := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.OrbitaForte.integravel` (proof elided · prova elidida)

```lean
theorem OrbitaForte.integravel (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) (v : H) :
    Integrable fun t => peso b z t • a t v := …
```

**def** `TGLExt.OsRelogiosInteirosDoVacuo.suave`

> [DEF] A MÉDIA GAUSSIANA `∫ e^{−b(t−z)²} a_t dt`, vetor a vetor.

```lean
def suave (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) : H →L[ℂ] H :=
  LinearMap.mkContinuous
    { toFun := fun v => ∫ t, peso b z t • a t v
      map_add' := fun v w => by
        rw [← integral_add (ha.integravel hb z v) (ha.integravel hb z w)]
        simp only [map_add, smul_add]
      map_smul' := fun c v => by
        rw [RingHom.id_apply, ← integral_smul]
        exact integral_congr_ae (Eventually.of_forall fun t => by simp only [map_smul]; rw [smul_comm]) }
    ((∫ t, ‖peso b z t‖) * C) fun v => by
      show ‖∫ t, peso b z t • a t v‖ ≤ _
      rw [mul_assoc, ← integral_mul_const]
      refine norm_integral_le_of_norm_le ((peso_integravel hb z).mul_const _) (Eventually.of_forall fun t => ?_)
      rw [norm_smul]
      exact mul_le_mul_of_nonneg_left (ha.cota_vetor t v) (norm_nonneg _)
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.suave_apply` (proof elided · prova elidida)

```lean
theorem suave_apply (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) (v : H) :
    suave ha hb z v = ∫ t, peso b z t • a t v := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.suave_cota` (proof elided · prova elidida)

```lean
theorem suave_cota (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) :
    ‖suave ha hb z‖ ≤ (∫ t, ‖peso b z t‖) * C := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.peso_derivada` (proof elided · prova elidida)

```lean
theorem peso_derivada (b : ℝ) (t : ℝ) (z : ℂ) :
    HasDerivAt (fun z => peso b z t) (2 * b * ((t:ℂ) - z) * peso b z t) z := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.suave_forte` (proof elided · prova elidida)

```lean
theorem suave_forte (ha : OrbitaForte a C) (hb : 0 < b) (v : H) : Differentiable ℂ fun z => suave ha hb z v := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.suave_inteira` (proof elided · prova elidida)

> ★★★ A MÉDIA GAUSSIANA É INTEIRA EM NORMA.

```lean
theorem suave_inteira (ha : OrbitaForte a C) (hb : 0 < b) : Differentiable ℂ fun z => suave ha hb z := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.suave_aproxima` (proof elided · prova elidida)

> ★★★ A MÉDIA APROXIMA: `n·∫ e^{−n²t²} a_t v dt → √π·a₀ v`.

```lean
theorem suave_aproxima (ha : OrbitaForte a C) (v : H) :
    Tendsto (fun n : ℕ => ((n:ℝ) + 1) • suave ha (b := ((n:ℝ) + 1) ^ 2) (by positivity) 0 v) atTop
      (𝓝 ((∫ t : ℝ, Real.exp (-1 * t ^ 2)) • a 0 v)) := …
```

**structure** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular`

> [DEF] UM VÁCUO MODULAR de `N`: grupo unitário fortemente contínuo que preserva `N` e fixa `Ω`, com `Ω` unitário, cíclico
> e separador, e a condição KMS (temperatura inversa 1) na faixa, no formato do kernel (`KMSBody` com `α_t = U(−t)`).

```lean
structure VacuoModular (N : VonNeumannAlgebra H) where
  U : ℝ → H ≃ₗᵢ[ℂ] H
  soma : ∀ s t v, U (s + t) v = U s (U t v)
  forte : ∀ v, Continuous fun t => U t v
  preserva : ∀ t, ∀ x ∈ N, ((U t).toContinuousLinearEquiv : H →L[ℂ] H) * x *
    ((U (-t)).toContinuousLinearEquiv : H →L[ℂ] H) ∈ N
  Ω : H
  fixo : ∀ t, U t Ω = Ω
  um : ‖Ω‖ = 1
  ciclico : Dense {v : H | ∃ x ∈ N, x Ω = v}
  separador : ∀ x ∈ N, x Ω = 0 → x = 0
  kms : ∀ x ∈ N, ∀ y ∈ N, ∃ G : ℂ → ℂ, DiffContOnCl ℂ G {z | 0 < z.im ∧ z.im < 1} ∧
    (∃ C : ℝ, ∀ z : ℂ, 0 ≤ z.im → z.im ≤ 1 → ‖G z‖ ≤ C) ∧
    (∀ t : ℝ, G t = inner ℂ ((star x) Ω) (U (-t) (y Ω))) ∧
    (∀ t : ℝ, G (t + Complex.I) = inner ℂ ((star y) Ω) (U t (x Ω)))
```

**instance** `(instance)`

```lean
instance (N : VonNeumannAlgebra H) : IsClosed (N.toStarSubalgebra : Set (H →L[ℂ] H)) := by
  rw [VonNeumannAlgebra.coe_toStarSubalgebra, ← N.centralizer_centralizer]
  exact Set.isClosed_centralizer _
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.U_zero` (proof elided · prova elidida)

```lean
theorem U_zero (v : H) : V.U 0 v = v := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.U_neg` (proof elided · prova elidida)

```lean
theorem U_neg (t : ℝ) (v : H) : V.U t (V.U (-t) v) = v := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.U_neg'` (proof elided · prova elidida)

```lean
theorem U_neg' (t : ℝ) (v : H) : V.U (-t) (V.U t v) = v := …
```

**def** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.ad`

> [DEF] `σ_t(x) = U_t x U_{−t}` nos operadores.

```lean
def ad (t : ℝ) (x : H →L[ℂ] H) : H →L[ℂ] H :=
  ((V.U t).toContinuousLinearEquiv : H →L[ℂ] H) * x * ((V.U (-t)).toContinuousLinearEquiv : H →L[ℂ] H)
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.ad_apply` (proof elided · prova elidida)

```lean
@[simp] theorem ad_apply (t : ℝ) (x : H →L[ℂ] H) (v : H) : V.ad t x v = V.U t (x (V.U (-t) v)) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.ad_soma` (proof elided · prova elidida)

```lean
theorem ad_soma (s t : ℝ) (x : H →L[ℂ] H) : V.ad (s + t) x = V.ad s (V.ad t x) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.ad_zero` (proof elided · prova elidida)

```lean
theorem ad_zero (x : H →L[ℂ] H) : V.ad 0 x = x := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.ad_mul` (proof elided · prova elidida)

```lean
theorem ad_mul (t : ℝ) (x y : H →L[ℂ] H) : V.ad t (x * y) = V.ad t x * V.ad t y := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.U_inner` (proof elided · prova elidida)

```lean
theorem U_inner (t : ℝ) (v w : H) : inner ℂ (V.U t v) w = inner ℂ v (V.U (-t) w) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.ad_star` (proof elided · prova elidida)

```lean
theorem ad_star (t : ℝ) (x : H →L[ℂ] H) : V.ad t (star x) = star (V.ad t x) := …
```

**abbrev** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.Alg`

> [DEF] A álgebra do vácuo como C*-álgebra.

```lean
abbrev Alg (_ : VacuoModular N) : Type _ := N.toStarSubalgebra
```

**def** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.fluxo`

> [DEF] O FLUXO MODULAR do vácuo na álgebra.

```lean
def fluxo : Fluxo V.Alg where …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.fluxo_coe` (proof elided · prova elidida)

```lean
@[simp] theorem fluxo_coe (t : ℝ) (x : V.Alg) : ((V.fluxo.σ t x : V.Alg) : H →L[ℂ] H) = V.ad t x := …
```

**def** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.vac`

> [DEF] O ESTADO DO VÁCUO: `ω(x) = ⟪Ω, xΩ⟫`.

```lean
def vac : V.Alg →L[ℂ] ℂ :=
  ((innerSL ℂ V.Ω).comp (ContinuousLinearMap.apply ℂ H V.Ω)).comp N.toStarSubalgebra.toSubmodule.subtypeL
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.vac_apply` (proof elided · prova elidida)

```lean
@[simp] theorem vac_apply (x : V.Alg) : V.vac x = inner ℂ V.Ω ((x : H →L[ℂ] H) V.Ω) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.orbitaForte` (proof elided · prova elidida)

```lean
theorem orbitaForte (x : H →L[ℂ] H) : OrbitaForte (fun t => V.ad t x) ‖x‖ := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.suave_mem` (proof elided · prova elidida)

```lean
theorem suave_mem (hb : 0 < b) (z : ℂ) {x : H →L[ℂ] H} (hx : x ∈ N) : suave (V.orbitaForte x) hb z ∈ N := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.suave_covariante` (proof elided · prova elidida)

```lean
theorem suave_covariante (hb : 0 < b) (r : ℝ) (x : H →L[ℂ] H) :
    V.ad r (suave (V.orbitaForte x) hb 0) = suave (V.orbitaForte x) hb r := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.inteira_na_algebra` (proof elided · prova elidida)

> Uma função inteira de operadores com valores em `N` é inteira na álgebra.

```lean
theorem inteira_na_algebra (V : VacuoModular N) {f : ℂ → H →L[ℂ] H} (hf : Differentiable ℂ f) (hN : ∀ z, f z ∈ N) :
    Differentiable ℂ fun z => (⟨f z, hN z⟩ : V.Alg) := …
```

**def** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.suavizado`

> [DEF] O elemento suavizado.

```lean
def suavizado (hb : 0 < b) (x : V.Alg) : V.Alg := ⟨suave (V.orbitaForte x) hb 0, V.suave_mem hb 0 x.2⟩
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.suavizado_inteiro` (proof elided · prova elidida)

> ★★★★ O ELEMENTO SUAVIZADO É INTEIRO para o fluxo do vácuo.

```lean
theorem suavizado_inteiro (hb : 0 < b) (x : V.Alg) : V.fluxo.Inteiro (V.suavizado hb x) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.inteiros_densos` (proof elided · prova elidida)

> ★★★★ OS VETORES `xΩ` COM `x` INTEIRO SÃO DENSOS.

```lean
theorem inteiros_densos : Dense {v : H | ∃ x : V.Alg, V.fluxo.Inteiro x ∧ (x : H →L[ℂ] H) V.Ω = v} := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.limitada_na_faixa` (proof elided · prova elidida)

> A órbita de um elemento inteiro é limitada na faixa.

```lean
theorem limitada_na_faixa {x : V.Alg} (hx : V.fluxo.Inteiro x) :
    ∃ C : ℝ, ∀ z : ℂ, |z.im| ≤ 1 → ‖V.fluxo.em x z‖ ≤ C := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.nula_no_bordo` (proof elided · prova elidida)

> Uma função holomorfa e limitada na faixa, nula no bordo real, é nula no outro bordo.

```lean
theorem nula_no_bordo {f : ℂ → ℂ} (hd : DiffContOnCl ℂ f {z | 0 < z.im ∧ z.im < 1})
    (hb : ∃ C : ℝ, ∀ z : ℂ, 0 ≤ z.im → z.im ≤ 1 → ‖f z‖ ≤ C) (h0 : ∀ t : ℝ, f t = 0) : f Complex.I = 0 := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.o_vacuo_e_kms` (proof elided · prova elidida)

> ★★★★★ O ESTADO DO VÁCUO É KMS PARA O SEU FLUXO na álgebra: `ω(x·y) = ω(y·σ_{−i}(x))` para todo `x` inteiro.

```lean
theorem o_vacuo_e_kms : KMS V.fluxo V.vac := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.vac_quadrado` (proof elided · prova elidida)

```lean
theorem vac_quadrado (x : V.Alg) : V.vac (star x * x) = ((‖(x : H →L[ℂ] H) V.Ω‖ ^ 2 : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.o_vacuo_e_positivo` (proof elided · prova elidida)

```lean
theorem o_vacuo_e_positivo : Positivo V.vac := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.o_vacuo_e_fiel` (proof elided · prova elidida)

```lean
theorem o_vacuo_e_fiel : Fiel V.vac := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.o_vacuo_e_normalizado` (proof elided · prova elidida)

```lean
theorem o_vacuo_e_normalizado : V.vac 1 = 1 := …
```

**def** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.relogios`

> [DEF] O espaço real dos relógios do vácuo: autoadjuntos e inteiros.

```lean
def relogios : Submodule ℝ V.Alg where
  carrier := {x | Relogio V.fluxo x}
  add_mem' h h' := h.soma h'
  zero_mem' := Relogio.zero
  smul_mem' r _ h := h.escala r
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.relogios_infinitos` (proof elided · prova elidida)

> ★★★★ O VÁCUO TEM INFINITOS RELÓGIOS INDEPENDENTES quando o espaço tem dimensão infinita.

```lean
theorem relogios_infinitos (hH : ¬ FiniteDimensional ℂ H) : ¬ Module.Finite ℝ V.relogios := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.existem_pernas` (proof elided · prova elidida)

> ★★★★★ EXISTEM PERNAS EM QUALQUER NÚMERO: relógios independentes do vácuo, autoadjuntos e inteiros.

```lean
theorem existem_pernas (hH : ¬ FiniteDimensional ℂ H) (ι : Type) [Fintype ι] : Nonempty (Pernas V.fluxo ι) := …
```

**theorem** `TGLExt.OsRelogiosInteirosDoVacuo.VacuoModular.o_vacuo_escreve_toda_geometria` (proof elided · prova elidida)

> ★★★★★ **TODO VÁCUO MODULAR EM DIMENSÃO INFINITA ESCREVE TODA GEOMETRIA.** Há pernas `L` do vácuo, escolhidas uma vez
> só, tais que toda métrica suave `g` de qualquer aberto (de qualquer assinatura) é a de uma família de estados do vácuo
> perturbado, a regra de transporte é a dos próprios estados (Levi-Civita), e os cociclos de Connes entre eles têm primeira
> ordem nula (torção zero) e segunda ordem igual à curvatura de Riemann de `g`.

```lean
theorem o_vacuo_escreve_toda_geometria (hH : ¬ FiniteDimensional ℂ H) :
    ∃ L : Pernas V.fluxo Indice, ∀ (U : Set Coordinate4) (_ : IsOpen U) (g G : TensorField4) (_ : SmoothMatrixOn U g)
      (_ : SmoothMatrixOn U G) (_ : ∀ x ∈ U, (g x)ᵀ = g x) (_ : ∀ x ∈ U, G x * g x = 1) (x : Coordinate4) (_ : x ∈ U),
      metrica forma (relogiosDe g) x = g x ∧
      conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
      (∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L (relogiosDe g) x u w s t - 1))
        (𝓝[≠] 0) (𝓝 0)) ∧
      ∀ i j v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ •
          (cocicloDaVoltaDaFamilia L forma (relogiosDe g) G x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (tangente (relogiosDe g) x *ᵥ v)
          (tangente (relogiosDe g) x *ᵥ (coordinateCurvature (leviCivitaField g G) x i j *ᵥ v)) t)) := …
```

### `TGLExt.OsSaltosNaoAutoadjuntos` · v421 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OsSaltosNaoAutoadjuntos.lean)

> # Os saltos não autoadjuntos: o balanço dos cortes decide o centro
>
> `AConvergenciaSemEsconderijo` pede `Lᴴ = L`. Este módulo diz, em teorema, o que vale sem isso.
>
> * `balanco L = ∑ₖ (L k · (L k)ᴴ − (L k)ᴴ · L k)`, e ★ `lind_da_identidade`: `lind H L 1 = balanco L`
>   (o balanço é o que o gerador faz com a identidade).
> * ★★★ `a_energia_do_gerador_geral`: com `H = Hᴴ`, para TODO salto,
>   `Re tr(Xᴴ · lind X) = −½ ∑ₖ ‖[L k, X]‖² + ½ Re tr(Xᴴ X · balanco L)`.
>   `AEnergiaDoGerador` é o caso `balanco = 0`; a correção é exatamente o termo do balanço.
> * ★★★★ `com_balanco_nulo_toda_solucao_tende_ao_centro`: com `H = Hᴴ`, saltos QUAISQUER de balanço
>   nulo (por exemplo normais, `L Lᴴ = Lᴴ L`) e sem esconderijo, toda solução tende a
>   `(tr σ(0)/n)·1`. ★ `as_dez_folhas_sao_o_caso_autoadjunto`: o enunciado de
>   `AConvergenciaSemEsconderijo` sai daqui.
> * ★★ `o_limite_de_uma_solucao_e_estacionario`: se uma solução converge, o limite é estacionário.
> * ★★★ `se_tudo_vai_ao_centro_o_balanco_e_nulo` e ★★★★
>   `a_convergencia_ao_centro_sse_balanco_nulo_e_sem_esconderijo`: toda solução tende ao centro
>   ⇔ balanço nulo ∧ sem esconderijo (com `H = Hᴴ`). Fora do balanço nulo, nem toda solução tende
>   ao centro.
> * PAREDE ★★★ `sem_estado_fiel_o_comutante_nao_basta`: em `Fin 3`, com os dois saltos `|0⟩⟨2|` e
>   `|1⟩⟨2|`, não há esconderijo e há dois estacionários de traço um diferentes (dois chãos).
>   Sem estado fiel, o critério do comutante não dá atrator único.
> * PAREDE ★★ `no_decaimento_a_energia_do_gerador_e_positiva`: no decaimento `|0⟩⟨1|`, em
>   `X = diag(3/4, 1/4)`, `Re tr(Xᴴ lind X) = 1/8 > 0`: a identidade de `AEnergiaDoGerador` falha
>   nesse ponto, e o seu lado esquerdo é positivo. `OConvergenciaDeFrigerio` usa a norma pesada.
>
> Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.

**def** `TGLExt.OsSaltosNaoAutoadjuntos.balanco`

> O balanço dos saltos: `∑ₖ (L k · (L k)ᴴ − (L k)ᴴ · L k)`.

```lean
noncomputable def balanco (L : Fin m → Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ∑ k, (L k * (L k)ᴴ - (L k)ᴴ * L k)
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.lind_da_identidade` (proof elided · prova elidida)

> ★ O gerador na identidade é o balanço.

```lean
theorem lind_da_identidade (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) :
    lind H L 1 = balanco L := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.os_saltos_normais_tem_balanco_nulo` (proof elided · prova elidida)

> Saltos normais (em particular autoadjuntos) têm balanço nulo.

```lean
theorem os_saltos_normais_tem_balanco_nulo (L : Fin m → Matrix ι ι ℂ)
    (hN : ∀ k, L k * (L k)ᴴ = (L k)ᴴ * L k) : balanco L = 0 := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.os_saltos_autoadjuntos_tem_balanco_nulo` (proof elided · prova elidida)

```lean
theorem os_saltos_autoadjuntos_tem_balanco_nulo (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) : balanco L = 0 := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.a_energia_do_gerador_geral` (proof elided · prova elidida)

> ★★★ A ENERGIA DO GERADOR, PARA TODO SALTO:
>     `Re tr(Xᴴ · lind X) = −½ ∑ₖ ‖[L k, X]‖² + ½ Re tr(Xᴴ X · balanco L)`.

```lean
theorem a_energia_do_gerador_geral (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) :
    (trace (Xᴴ * lind H L X)).re = -(1 / 2 : ℝ) * ∑ k, normaHS (L k * X - X * L k)
      + (1 / 2 : ℝ) * (trace (Xᴴ * X * balanco L)).re := …
```

**def** `TGLExt.OsSaltosNaoAutoadjuntos.centro`

> O centro `(1/n)·1`.

```lean
noncomputable def centro (ι : Type*) [Fintype ι] [DecidableEq ι] : Matrix ι ι ℂ :=
  ((Fintype.card ι : ℂ)⁻¹) • (1 : Matrix ι ι ℂ)
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.o_centro_e_fiel` (proof elided · prova elidida)

```lean
theorem o_centro_e_fiel [Nonempty ι] : (centro ι).PosDef := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.o_traco_do_centro` (proof elided · prova elidida)

```lean
theorem o_traco_do_centro [Nonempty ι] : trace (centro ι) = 1 := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.o_centro_e_estacionario_sse_balanco_nulo` (proof elided · prova elidida)

```lean
theorem o_centro_e_estacionario_sse_balanco_nulo [Nonempty ι] (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) : lind H L (centro ι) = 0 ↔ balanco L = 0 := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.com_balanco_nulo_toda_solucao_tende_ao_centro` (proof elided · prova elidida)

> ★★★★ COM BALANÇO NULO, TODA SOLUÇÃO TENDE AO CENTRO: `H = Hᴴ`, saltos quaisquer com
>     `∑ₖ (L k (L k)ᴴ − (L k)ᴴ L k) = 0`, sem esconderijo ⇒ `σ(t) → (tr σ(0)/n)·1`.

```lean
theorem com_balanco_nulo_toda_solucao_tende_ao_centro (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hB : balanco L = 0) (hS : SemEsconderijo H L)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.as_dez_folhas_sao_o_caso_autoadjunto` (proof elided · prova elidida)

> ★ O caso autoadjunto: com `Lᴴ = L` o balanço é nulo, e sai o enunciado de
>     `AConvergenciaSemEsconderijo`.

```lean
theorem as_dez_folhas_sao_o_caso_autoadjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.as_duas_rotas_coincidem` (proof elided · prova elidida)

> O mesmo enunciado, por `AConvergenciaSemEsconderijo`: as duas rotas dão o mesmo fim.

```lean
theorem as_duas_rotas_coincidem (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.o_limite_de_uma_solucao_e_estacionario` (proof elided · prova elidida)

> ★★ Se uma solução converge (entrada a entrada), o limite é estacionário.

```lean
theorem o_limite_de_uma_solucao_e_estacionario (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (W : Matrix ι ι ℂ)
    (hW : ∀ p q, Tendsto (fun t => σ t p q) atTop (𝓝 (W p q))) : lind H L W = 0 := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.se_tudo_vai_ao_centro_o_balanco_e_nulo` (proof elided · prova elidida)

> ★★★ Se toda solução tende ao centro, o balanço é nulo (para todo `H` e todos os saltos).

```lean
theorem se_tudo_vai_ao_centro_o_balanco_e_nulo [Nonempty ι] (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ)
    (hconv : ∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ p q, Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q))) :
    balanco L = 0 := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.a_convergencia_ao_centro_sse_balanco_nulo_e_sem_esconderijo` (proof elided · prova elidida)

> ★★★★ TODA SOLUÇÃO TENDE AO CENTRO ⇔ BALANÇO NULO E SEM ESCONDERIJO (`H = Hᴴ`, saltos
>     quaisquer).

```lean
theorem a_convergencia_ao_centro_sse_balanco_nulo_e_sem_esconderijo [Nonempty ι]
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    (∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ p q, Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q))) ↔
      (balanco L = 0 ∧ SemEsconderijo H L) := …
```

**def** `TGLExt.OsSaltosNaoAutoadjuntos.doisChaos`

> Os dois saltos para os dois chãos, em `Fin 3`: `|0⟩⟨2|` e `|1⟩⟨2|`.

```lean
noncomputable def doisChaos : Fin 2 → Matrix (Fin 3) (Fin 3) ℂ :=
  ![Matrix.single 0 2 1, Matrix.single 1 2 1]
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.doisChaos_sem_esconderijo` (proof elided · prova elidida)

```lean
theorem doisChaos_sem_esconderijo : SemEsconderijo (0 : Matrix (Fin 3) (Fin 3) ℂ) doisChaos := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.doisChaos_estacionario` (proof elided · prova elidida)

```lean
theorem doisChaos_estacionario (i : Fin 3) (hi : i ≠ 2) :
    lind 0 doisChaos (Matrix.single i i (1 : ℂ)) = 0 := …
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.sem_estado_fiel_o_comutante_nao_basta` (proof elided · prova elidida)

> ★★★ PAREDE: sem estado fiel, o critério do comutante não dá atrator único. Em `Fin 3`, com os
>     saltos `|0⟩⟨2|` e `|1⟩⟨2|`, não há esconderijo, e `|0⟩⟨0|` e `|1⟩⟨1|` são estacionários de traço
>     um e diferentes: nenhuma matriz atrai todas as soluções de traço um.

```lean
theorem sem_estado_fiel_o_comutante_nao_basta :
    SemEsconderijo (0 : Matrix (Fin 3) (Fin 3) ℂ) doisChaos ∧
      lind 0 doisChaos (Matrix.single 0 0 1) = 0 ∧ lind 0 doisChaos (Matrix.single 1 1 1) = 0 ∧
      trace (Matrix.single (0 : Fin 3) 0 (1 : ℂ)) = 1 ∧
      trace (Matrix.single (1 : Fin 3) 1 (1 : ℂ)) = 1 ∧
      (Matrix.single 0 0 1 : Matrix (Fin 3) (Fin 3) ℂ) ≠ Matrix.single 1 1 1 ∧
      ¬ ∃ W : Matrix (Fin 3) (Fin 3) ℂ, ∀ σ : ℝ → Matrix (Fin 3) (Fin 3) ℂ,
        Solucao 0 doisChaos σ → trace (σ 0) = 1 → ∀ p q,
          Tendsto (fun t => σ t p q) atTop (𝓝 (W p q)) := …
```

**def** `TGLExt.OsSaltosNaoAutoadjuntos.decaimento`

> O decaimento `|0⟩⟨1|` em `Fin 2`.

```lean
noncomputable def decaimento : Fin 1 → Matrix (Fin 2) (Fin 2) ℂ := ![Matrix.single 0 1 1]
```

**theorem** `TGLExt.OsSaltosNaoAutoadjuntos.no_decaimento_a_energia_do_gerador_e_positiva` (proof elided · prova elidida)

> ★★ PAREDE: no decaimento, em `X = diag(3/4, 1/4)`, `Re tr(Xᴴ · lind X) = 1/8 > 0`, e a
>     identidade de `AEnergiaDoGerador`, `Re tr(Xᴴ · lind X) = −½ ∑ₖ ‖[L k, X]‖²`, falha nesse
>     ponto.

```lean
theorem no_decaimento_a_energia_do_gerador_e_positiva :
    (trace ((Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4])ᴴ *
      lind 0 decaimento (Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]))).re = 1 / 8 ∧
    ¬ ((trace ((Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4])ᴴ *
      lind 0 decaimento (Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]))).re
        = -(1 / 2 : ℝ) * ∑ k, normaHS (decaimento k * Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4]
          - Matrix.diagonal ![(3 / 4 : ℂ), 1 / 4] * decaimento k)) := …
```

