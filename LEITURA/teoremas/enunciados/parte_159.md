<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 159 of 179 · parte 159 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_158.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_160.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ALarguraInduzida` · v419 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALarguraInduzida.lean)

> # A largura induzida da fórmula dá os baldes
>
> Passo (1) de `ALarguraEAResolucao`: os baldes não são mais hipótese externa; saem da própria fórmula.
>
> `G φ k`: o grafo de eliminação depois de `k` mortes (na ordem das letras). `G φ 0` liga duas letras que
> aparecem juntas numa cláusula; ao matar a letra `k`, todos os seus vizinhos ficam ligados entre si
> (preenchimento). `balde φ j`: a letra `j` e os seus vizinhos posteriores no grafo do momento da sua morte.
> `LarguraInduzida φ w`: todo balde tem no máximo `w + 1` letras (é a largura induzida da ordem; a largura de
> árvore é o mínimo dela sobre as ordens [KNOWN, fora do kernel]).
>
> **Derivado.**
>
> 1. ★ `a_clausula_e_clique`: em toda etapa `k` das mortes, as letras de cada cláusula são vizinhas duas a duas
>    em `G φ k`. (A morte só junta letras vizinhas da letra que morre.)
> 2. ★ `os_baldes_contem`: toda cláusula de toda etapa cabe no balde da sua primeira letra.
> 3. ★ `a_largura_induzida_fecha`: com largura induzida `w`, o tempo (mortes + sombras) é no máximo
>    `n + n·(n·4^(w+1))`; ★ `com_largura_induzida_logaritmica_o_tempo_e_polinomial`: se `2^(w+1) ≤ n^c`, o
>    tempo é no máximo `n + n·(n·n^(2c))`. POLINOMIAL, só da fórmula.
>
> O que falta para a fita: a máquina FinTM2 que faz as mortes sobre a sombra (passo 2).

**def** `TGLExt.ALarguraInduzida.G`

> O grafo de eliminação depois de `k` mortes.

```lean
def G (φ : CNF n) : ℕ → Fin n → Fin n → Prop
  | 0, u, v => ∃ C ∈ φ, (∃ l ∈ C, l.var = u) ∧ (∃ l ∈ C, l.var = v)
  | k + 1, u, v => G φ k u v ∨ ∃ w : Fin n, w.val = k ∧ G φ k w u ∧ G φ k w v
```

**theorem** `TGLExt.ALarguraInduzida.G_mono` (proof elided · prova elidida)

```lean
theorem G_mono (φ : CNF n) {k k' : ℕ} (h : k ≤ k') (u v : Fin n) : G φ k u v → G φ k' u v := …
```

**theorem** `TGLExt.ALarguraInduzida.mortes_append`

```lean
theorem mortes_append : ∀ (l : List (Fin n)) (i : Fin n) (ψ : CNF n),
    mortes (l ++ [i]) ψ = morte i (mortes l ψ)
  | [], _, _ => rfl
  | j :: l, i, ψ => mortes_append l i (morte j ψ)
```

**theorem** `TGLExt.ALarguraInduzida.take_succ_eq` (proof elided · prova elidida)

```lean
theorem take_succ_eq (k : ℕ) (hk : k < n) :
    (List.finRange n).take (k + 1) = (List.finRange n).take k ++ [⟨k, hk⟩] := …
```

**theorem** `TGLExt.ALarguraInduzida.mem_take` (proof elided · prova elidida)

```lean
theorem mem_take (k : ℕ) (x : Fin n) (hx : x.val < k) : x ∈ (List.finRange n).take k := …
```

**theorem** `TGLExt.ALarguraInduzida.letra_de_afirma` (proof elided · prova elidida)

```lean
theorem letra_de_afirma (i : Fin n) (C : Clausula n) (h : afirma i C = true) : ∃ a ∈ C, a.var = i := …
```

**theorem** `TGLExt.ALarguraInduzida.letra_de_nega` (proof elided · prova elidida)

```lean
theorem letra_de_nega (i : Fin n) (C : Clausula n) (h : nega i C = true) : ∃ a ∈ C, a.var = i := …
```

**theorem** `TGLExt.ALarguraInduzida.a_clausula_e_clique` (proof elided · prova elidida)

> ★ **A CLÁUSULA É CLIQUE.**

```lean
theorem a_clausula_e_clique (φ : CNF n) : ∀ k, k ≤ n →
    ∀ E ∈ mortes ((List.finRange n).take k) φ, ∀ l ∈ E, ∀ l' ∈ E, G φ k l.var l'.var
  | 0, _ => by
    intro E hE l hl l' hl'
    simp only [List.take_zero, mortes] at hE
    rw [G]
    exact ⟨E, hE, ⟨l, hl, rfl⟩, ⟨l', hl', rfl⟩⟩
  | k + 1, hk => by
    intro E hE l hl l' hl'
    have ih := …
```

**def** `TGLExt.ALarguraInduzida.balde`

> O balde da letra `j`: ela e os seus vizinhos posteriores no grafo do momento da sua morte.

```lean
noncomputable def balde (φ : CNF n) (j : Fin n) : Finset (Fin n) :=
  Finset.univ.filter fun v => v = j ∨ (j < v ∧ G φ j.val j v)
```

**theorem** `TGLExt.ALarguraInduzida.mem_balde` (proof elided · prova elidida)

```lean
theorem mem_balde (φ : CNF n) (j v : Fin n) : v ∈ balde φ j ↔ v = j ∨ (j < v ∧ G φ j.val j v) := …
```

**def** `TGLExt.ALarguraInduzida.baldes`

> Os baldes, um por letra.

```lean
noncomputable def baldes (φ : CNF n) : List (Finset (Fin n)) := (List.finRange n).map (balde φ)
```

**def** `TGLExt.ALarguraInduzida.LarguraInduzida`

> A largura induzida da ordem das letras é no máximo `w`.

```lean
def LarguraInduzida (φ : CNF n) (w : ℕ) : Prop := ∀ j, (balde φ j).card ≤ w + 1
```

**theorem** `TGLExt.ALarguraInduzida.a_largura_dos_baldes` (proof elided · prova elidida)

```lean
theorem a_largura_dos_baldes (φ : CNF n) (w : ℕ) (h : LarguraInduzida φ w) :
    Largura (baldes φ) w := …
```

**theorem** `TGLExt.ALarguraInduzida.os_baldes_contem` (proof elided · prova elidida)

> ★ **OS BALDES CONTÊM.**

```lean
theorem os_baldes_contem (φ : CNF n) (k : ℕ) (hk : k < n) :
    ∀ E ∈ mortes ((List.finRange n).take k) φ, cabe (baldes φ) E := …
```

**theorem** `TGLExt.ALarguraInduzida.a_largura_induzida_fecha` (proof elided · prova elidida)

> ★ **A LARGURA INDUZIDA FECHA.**

```lean
theorem a_largura_induzida_fecha (φ : CNF n) (w : ℕ) (h : LarguraInduzida φ w) :
    AFronteiraComoClausulaVazia.tempo φ ≤ n + n * (n * 4 ^ (w + 1)) := …
```

**theorem** `TGLExt.ALarguraInduzida.com_largura_induzida_logaritmica_o_tempo_e_polinomial` (proof elided · prova elidida)

> ★ **COM LARGURA INDUZIDA LOGARÍTMICA O TEMPO É POLINOMIAL.**

```lean
theorem com_largura_induzida_logaritmica_o_tempo_e_polinomial (φ : CNF n) (w c : ℕ)
    (h : LarguraInduzida φ w) (hlog : 2 ^ (w + 1) ≤ n ^ c) :
    AFronteiraComoClausulaVazia.tempo φ ≤ n + n * (n * n ^ (2 * c)) := …
```

### `TGLExt.AMaquinaDasMortes` · v419 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaDasMortes.lean)

> # A máquina das mortes, sobre a sombra (passo 2, primeira etapa)
>
> O algoritmo que a máquina na fita vai executar: as mortes feitas diretamente sobre a sombra (conjuntos de
> faces, sem repetição), com a contagem das operações.
>
> `morteS i S`: as cláusulas da sombra sem a letra `i`, mais, para cada par (uma que só afirma `i`, uma que só a
> nega), a união das duas sem a letra `i`.
>
> **Derivado.**
>
> 1. ★ `a_sombra_comuta_com_a_morte`: `sombra (morte i φ) = morteS i (sombra φ)`. Matar e depois projetar é
>    projetar e depois matar: a máquina pode trabalhar só na sombra, sem repetição.
> 2. ★ `as_sombras_comutam` e ★ `o_algoritmo_decide`: há Nome ⇔ depois das `n` mortes na sombra resta `∅`.
> 3. ★ `as_operacoes_pela_largura`: cada morte na sombra `S` custa `|S| + |S|²` operações sobre conjuntos de no
>    máximo `2n` faces; com largura induzida `w`, o total é no máximo `n·(M + M²)`, `M = n·4^(w+1)`.
>    ★ `com_largura_logaritmica_as_operacoes_sao_polinomiais`: se `2^(w+1) ≤ n^c`, no máximo
>    `n·(M' + M'²)`, `M' = n·n^(2c)`.
>
> Falta (segunda etapa): escrever este algoritmo como `Turing.FinTM2` e cotar os passos de fita de cada
> operação (polinomial em `n`).

**theorem** `TGLExt.AMaquinaDasMortes.afirma_eq` (proof elided · prova elidida)

```lean
theorem afirma_eq (i : Fin n) (C : Clausula n) : afirma i C = decide ((i, true) ∈ marca C) := …
```

**theorem** `TGLExt.AMaquinaDasMortes.nega_eq` (proof elided · prova elidida)

```lean
theorem nega_eq (i : Fin n) (C : Clausula n) : nega i C = decide ((i, false) ∈ marca C) := …
```

**theorem** `TGLExt.AMaquinaDasMortes.marca_tira` (proof elided · prova elidida)

```lean
theorem marca_tira (i : Fin n) (C D : Clausula n) :
    marca (tira i C ++ tira i D) = (marca C ∪ marca D).filter (fun p => p.1 ≠ i) := …
```

**def** `TGLExt.AMaquinaDasMortes.soAfirma`

> A face só afirma / só nega / não tem a letra.

```lean
def soAfirma (i : Fin n) (c : Finset (Fin n × Bool)) : Bool :=
  decide ((i, true) ∈ c) && !decide ((i, false) ∈ c)
```

**def** `TGLExt.AMaquinaDasMortes.soNega`

```lean
def soNega (i : Fin n) (c : Finset (Fin n × Bool)) : Bool :=
  decide ((i, false) ∈ c) && !decide ((i, true) ∈ c)
```

**def** `TGLExt.AMaquinaDasMortes.semLetra`

```lean
def semLetra (i : Fin n) (c : Finset (Fin n × Bool)) : Bool :=
  !decide ((i, true) ∈ c) && !decide ((i, false) ∈ c)
```

**def** `TGLExt.AMaquinaDasMortes.morteS`

> A morte sobre a sombra.

```lean
def morteS (i : Fin n) (S : Finset (Finset (Fin n × Bool))) : Finset (Finset (Fin n × Bool)) :=
  S.filter (fun c => semLetra i c = true) ∪
    ((S.filter fun c => soAfirma i c = true) ×ˢ (S.filter fun d => soNega i d = true)).image
      (fun cd => (cd.1 ∪ cd.2).filter (fun p => p.1 ≠ i))
```

**def** `TGLExt.AMaquinaDasMortes.mortesS`

> As mortes sobre a sombra.

```lean
def mortesS : List (Fin n) → Finset (Finset (Fin n × Bool)) → Finset (Finset (Fin n × Bool))
  | [], S => S
  | i :: l, S => mortesS l (morteS i S)
```

**theorem** `TGLExt.AMaquinaDasMortes.sombra_append` (proof elided · prova elidida)

```lean
theorem sombra_append (A B : CNF n) : sombra (A ++ B) = sombra A ∪ sombra B := …
```

**theorem** `TGLExt.AMaquinaDasMortes.filtro_comuta` (proof elided · prova elidida)

```lean
theorem filtro_comuta (φ : CNF n) (Q : Finset (Fin n × Bool) → Bool) :
    sombra (φ.filter fun C => Q (marca C)) = (sombra φ).filter (fun c => Q c = true) := …
```

**theorem** `TGLExt.AMaquinaDasMortes.produto_comuta` (proof elided · prova elidida)

```lean
theorem produto_comuta (i : Fin n) (A B : CNF n) :
    sombra (A.flatMap fun C => B.map fun D => tira i C ++ tira i D) =
      ((sombra A ×ˢ sombra B).image fun cd => (cd.1 ∪ cd.2).filter (fun p => p.1 ≠ i)) := …
```

**theorem** `TGLExt.AMaquinaDasMortes.a_sombra_comuta_com_a_morte` (proof elided · prova elidida)

> ★ **A SOMBRA COMUTA COM A MORTE.**

```lean
theorem a_sombra_comuta_com_a_morte (i : Fin n) (φ : CNF n) :
    sombra (morte i φ) = morteS i (sombra φ) := …
```

**theorem** `TGLExt.AMaquinaDasMortes.as_sombras_comutam`

```lean
theorem as_sombras_comutam : ∀ (l : List (Fin n)) (φ : CNF n),
    sombra (mortes l φ) = mortesS l (sombra φ)
  | [], _ => rfl
  | i :: l, φ => by
    show sombra (mortes l (morte i φ)) = mortesS l (morteS i (sombra φ))
    rw [as_sombras_comutam l, a_sombra_comuta_com_a_morte]
```

**theorem** `TGLExt.AMaquinaDasMortes.o_algoritmo_decide` (proof elided · prova elidida)

> ★ **O ALGORITMO DECIDE.**

```lean
theorem o_algoritmo_decide (φ : CNF n) : SAT φ ↔ mortesS (List.finRange n) (sombra φ) = ∅ := …
```

**def** `TGLExt.AMaquinaDasMortes.operacoes`

> As operações: em cada etapa, uma passada e os pares.

```lean
def operacoes (φ : CNF n) : ℕ :=
  ((List.range n).map fun k =>
    (sombra (mortes ((List.finRange n).take k) φ)).card +
      (sombra (mortes ((List.finRange n).take k) φ)).card *
        (sombra (mortes ((List.finRange n).take k) φ)).card).sum
```

**theorem** `TGLExt.AMaquinaDasMortes.as_operacoes_pela_largura` (proof elided · prova elidida)

> ★ **AS OPERAÇÕES PELA LARGURA.**

```lean
theorem as_operacoes_pela_largura (φ : CNF n) (w : ℕ) (h : LarguraInduzida φ w) :
    operacoes φ ≤ n * (n * 4 ^ (w + 1) + (n * 4 ^ (w + 1)) * (n * 4 ^ (w + 1))) := …
```

**theorem** `TGLExt.AMaquinaDasMortes.com_largura_logaritmica_as_operacoes_sao_polinomiais` (proof elided · prova elidida)

> ★ **COM LARGURA LOGARÍTMICA AS OPERAÇÕES SÃO POLINOMIAIS.**

```lean
theorem com_largura_logaritmica_as_operacoes_sao_polinomiais (φ : CNF n) (w c : ℕ)
    (h : LarguraInduzida φ w) (hlog : 2 ^ (w + 1) ≤ n ^ c) :
    operacoes φ ≤ n * (n * n ^ (2 * c) + (n * n ^ (2 * c)) * (n * n ^ (2 * c))) := …
```

### `TGLExt.AMaquinaDasMortesDecide` · v419 · 55 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaDasMortesDecide.lean)

> # A máquina das mortes decide (passo 2, terceira etapa: a ponte)
>
> A ponte entre a máquina de `TGLExt.AMaquinaDasMortesNaFita` (vetores de bits na fita) e as mortes sobre a
> sombra de `TGLExt.AMaquinaDasMortes` (conjuntos de faces).
>
> * `dec L k v`: o vetor `v`, que começa na letra `k`, lido como conjunto de faces (`2(L−k)` bits, a letra `j`
>   nas posições `2(j−k)` (afirma) e `2(j−k)+1` (nega)).
> * `cnf f`: a fórmula da fita como CNF sobre `L` letras, `L` = comprimento da entrada.
>
> **Derivado.**
>
> 1. ★ `rodada_dec`: uma rodada da máquina é a morte da letra do topo, lida na sombra:
>    `dec (k+1) (rodada S) = morteS k (dec k S)`. ★ `invariante`: depois de `k` rodadas a máquina guarda,
>    sem repetição, a sombra depois das `k` primeiras mortes; ★ `o_tamanho_e_a_sombra`: o número de vetores
>    é o tamanho dessa sombra.
> 2. ★ `a_ponte`: para TODA fórmula, `algo f = decideSAT f`. O bit que a máquina escreve é o SAT.
> 3. ★ `a_sombra_da_maquina_pela_largura`: com largura induzida `w`, toda rodada tem no máximo
>    `L·4^(w+1) + 1` vetores; ★ `com_largura_na_fita`: a máquina escreve `decideSAT f` em
>    `tempo L (L·4^(w+1) + 1)` passos.
> 4. ★★ `a_largura_logaritmica_esta_em_P`: nas fórmulas cuja largura induzida `w`, na ordem das letras, cumpre `2^(w+1) ≤ L^c`,
>    `Turing.TM2ComputableInPolyTime` para `decideSAT`, com relógio `400·(L+1)³·(L·L^(2c) + 2)³`.
>
> **Onde para.** A maior sombra não é polinomial em toda fórmula: na casa dos pombos de Haken, sem a diagonal (`n + 1` pombos em `n` buracos), ela cresce exponencialmente no número de buracos (Haken [KNOWN], fora do kernel), e então a cota do relógio da máquina também. `AFronteira`
> segue [OPEN].

**def** `TGLExt.AMaquinaDasMortesDecide.idx`

> A posição da face `p` no vetor que começa na letra `k`.

```lean
def idx (k : ℕ) (p : Fin L × Bool) : ℕ := 2 * (p.1.val - k) + (if p.2 then 0 else 1)
```

**def** `TGLExt.AMaquinaDasMortesDecide.dec`

> A leitura do vetor como conjunto de faces (as letras de `k` em diante).

```lean
def dec (k : ℕ) (v : List Bool) : Finset (Fin L × Bool) :=
  Finset.univ.filter fun p => k ≤ p.1.val ∧ v[idx L k p]? = some true
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_dec` (proof elided · prova elidida)

```lean
theorem mem_dec (k : ℕ) (v : List Bool) (p : Fin L × Bool) :
    p ∈ dec L k v ↔ k ≤ p.1.val ∧ v[idx L k p]? = some true := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_cons` (proof elided · prova elidida)

```lean
theorem dec_cons (k : ℕ) (b1 b2 : Bool) (t : List Bool) (p : Fin L × Bool) :
    p ∈ dec L (k + 1) t ↔ p ∈ dec L k (b1 :: b2 :: t) ∧ p.1.val ≠ k := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_topo_t` (proof elided · prova elidida)

```lean
theorem dec_topo_t (k : ℕ) (hk : k < L) (b1 b2 : Bool) (t : List Bool) :
    ((⟨k, hk⟩, true) ∈ dec L k (b1 :: b2 :: t)) ↔ b1 = true := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_topo_f` (proof elided · prova elidida)

```lean
theorem dec_topo_f (k : ℕ) (hk : k < L) (b1 b2 : Bool) (t : List Bool) :
    ((⟨k, hk⟩, false) ∈ dec L k (b1 :: b2 :: t)) ↔ b2 = true := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.ou_get` (proof elided · prova elidida)

```lean
theorem ou_get (a b : List Bool) (h : a.length = b.length) (i : ℕ) :
    (ou a b)[i]? = some true ↔ a[i]? = some true ∨ b[i]? = some true := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_ou` (proof elided · prova elidida)

```lean
theorem dec_ou (k : ℕ) (a b : List Bool) (h : a.length = b.length) :
    dec L k (ou a b) = dec L k a ∪ dec L k b := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_inj` (proof elided · prova elidida)

```lean
theorem dec_inj (k : ℕ) (a b : List Bool) (ha : a.length = 2 * (L - k)) (hb : b.length = 2 * (L - k))
    (h : dec L k a = dec L k b) : a = b := …
```

**def** `TGLExt.AMaquinaDasMortesDecide.lit`

> A letra de índice `q.1`, lida módulo `L`.

```lean
def lit (hL : 0 < L) (q : ℕ × Bool) : Literal L := ⟨⟨q.1 % L, Nat.mod_lt _ hL⟩, q.2⟩
```

**def** `TGLExt.AMaquinaDasMortesDecide.comoC`

```lean
def comoC (hL : 0 < L) (C : List (ℕ × Bool)) : Clausula L := C.map (lit L hL)
```

**def** `TGLExt.AMaquinaDasMortesDecide.comoCNF`

> A fórmula da fita como CNF sobre `L` letras.

```lean
def comoCNF (hL : 0 < L) (f : List (List (ℕ × Bool))) : CNF L := f.map (comoC L hL)
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.bit_inj` (proof elided · prova elidida)

```lean
theorem bit_inj (a c : ℕ) (b d : Bool) :
    2 * a + (if b then 0 else 1) = 2 * c + (if d then 0 else 1) ↔ a = c ∧ b = d := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.foldl_passoLit_get` (proof elided · prova elidida)

```lean
theorem foldl_passoLit_get : ∀ (C : List (ℕ × Bool)) (v : List Bool), v.length = 2 * L →
    (∀ q ∈ C, q.1 < L) → ∀ i, (C.foldl passoLit v)[i]? = some true ↔
      v[i]? = some true ∨ ∃ q ∈ C, i = 2 * q.1 + (if q.2 then 0 else 1)
  | [], v, _, _, i => by simp
  | q :: C, v, hv, hC, i => by
    rw [List.foldl_cons]
    have hq := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.vetor_get` (proof elided · prova elidida)

```lean
theorem vetor_get (C : List (ℕ × Bool)) (hC : ∀ q ∈ C, q.1 < L) (i : ℕ) :
    (vetor L C)[i]? = some true ↔ ∃ q ∈ C, i = 2 * q.1 + (if q.2 then 0 else 1) := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_vetor` (proof elided · prova elidida)

```lean
theorem dec_vetor (hL : 0 < L) (C : List (ℕ × Bool)) (hC : ∀ q ∈ C, q.1 < L) :
    dec L 0 (vetor L C) = marca (comoC L hL C) := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_ins` (proof elided · prova elidida)

```lean
theorem mem_ins (S : List (List Bool)) (r x : List Bool) : x ∈ ins S r ↔ x ∈ S ∨ x = r := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.nodup_ins` (proof elided · prova elidida)

```lean
theorem nodup_ins (S : List (List Bool)) (r : List Bool) (h : S.Nodup) : (ins S r).Nodup := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_foldl_insG`

```lean
theorem mem_foldl_insG {α : Type} (g : α → List Bool) : ∀ (l : List α) (S : List (List Bool)) (x : List Bool),
    x ∈ l.foldl (fun S a => ins S (g a)) S ↔ x ∈ S ∨ ∃ a ∈ l, x = g a
  | [], S, x => by simp
  | a :: l, S, x => by
    rw [List.foldl_cons, mem_foldl_insG g l, mem_ins]
    simp only [List.mem_cons, exists_eq_or_imp]
    tauto
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.nodup_foldl_insG`

```lean
theorem nodup_foldl_insG {α : Type} (g : α → List Bool) : ∀ (l : List α) (S : List (List Bool)),
    S.Nodup → (l.foldl (fun S a => ins S (g a)) S).Nodup
  | [], _, h => h
  | a :: l, S, h => by
    rw [List.foldl_cons]; exact nodup_foldl_insG g l _ (nodup_ins _ _ h)
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_foldl_ins` (proof elided · prova elidida)

```lean
theorem mem_foldl_ins (l S : List (List Bool)) (x : List Bool) :
    x ∈ l.foldl ins S ↔ x ∈ S ∨ x ∈ l := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.nodup_foldl_ins` (proof elided · prova elidida)

```lean
theorem nodup_foldl_ins (l S : List (List Bool)) (h : S.Nodup) : (l.foldl ins S).Nodup := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_comTodos` (proof elided · prova elidida)

```lean
theorem mem_comTodos (B S : List (List Bool)) (a x : List Bool) :
    x ∈ comTodos B S a ↔ x ∈ S ∨ ∃ b ∈ B, x = ou a b := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.nodup_comTodos` (proof elided · prova elidida)

```lean
theorem nodup_comTodos (B S : List (List Bool)) (a : List Bool) (h : S.Nodup) :
    (comTodos B S a).Nodup := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_foldl_comTodos`

```lean
theorem mem_foldl_comTodos (B : List (List Bool)) : ∀ (A S : List (List Bool)) (x : List Bool),
    x ∈ A.foldl (comTodos B) S ↔ x ∈ S ∨ ∃ a ∈ A, ∃ b ∈ B, x = ou a b
  | [], S, x => by simp
  | a :: A, S, x => by
    rw [List.foldl_cons, mem_foldl_comTodos B A, mem_comTodos]
    simp only [List.mem_cons, exists_eq_or_imp]
    rw [or_assoc]
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.nodup_foldl_comTodos`

```lean
theorem nodup_foldl_comTodos (B : List (List Bool)) : ∀ (A S : List (List Bool)),
    S.Nodup → (A.foldl (comTodos B) S).Nodup
  | [], _, h => h
  | a :: A, S, h => by
    rw [List.foldl_cons]; exact nodup_foldl_comTodos B A _ (nodup_comTodos _ _ _ h)
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_parte` (proof elided · prova elidida)

```lean
theorem mem_parte : ∀ (S : List (List Bool)) (abc : List (List Bool) × List (List Bool) × List (List Bool))
    (x : List Bool),
    (x ∈ (S.foldl parte abc).1 ↔ x ∈ abc.1 ∨ (true :: false :: x) ∈ S) ∧
    (x ∈ (S.foldl parte abc).2.1 ↔ x ∈ abc.2.1 ∨ (false :: true :: x) ∈ S) ∧
    (x ∈ (S.foldl parte abc).2.2 ↔ x ∈ abc.2.2 ∨ (false :: false :: x) ∈ S)
  | [], abc, x => by simp
  | v :: S, abc, x => by
    rw [List.foldl_cons]
    obtain ⟨h1, h2, h3⟩ := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_rodada` (proof elided · prova elidida)

```lean
theorem mem_rodada (S : List (List Bool)) (x : List Bool) :
    x ∈ rodada S ↔ (false :: false :: x) ∈ S ∨
      ∃ a b, (true :: false :: a) ∈ S ∧ (false :: true :: b) ∈ S ∧ x = ou a b := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.nodup_rodada` (proof elided · prova elidida)

```lean
theorem nodup_rodada (S : List (List Bool)) : (rodada S).Nodup := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.nodup_inicial` (proof elided · prova elidida)

```lean
theorem nodup_inicial (f : List (List (ℕ × Bool))) : (inicial L f).Nodup := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_inicial` (proof elided · prova elidida)

```lean
theorem mem_inicial (f : List (List (ℕ × Bool))) (x : List Bool) :
    x ∈ inicial L f ↔ ∃ C ∈ f, x = vetor L C := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.cabeca` (proof elided · prova elidida)

```lean
theorem cabeca (k : ℕ) (hk : k < L) (v : List Bool) (hv : v.length = 2 * (L - k)) :
    ∃ b1 b2 t, v = b1 :: b2 :: t ∧ t.length = 2 * (L - (k + 1)) := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_tira` (proof elided · prova elidida)

```lean
theorem dec_tira (k : ℕ) (hk : k < L) (b1 b2 : Bool) (t : List Bool) :
    dec L (k + 1) t = (dec L k (b1 :: b2 :: t)).filter (fun p => p.1 ≠ ⟨k, hk⟩) := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.dec_sem_letra` (proof elided · prova elidida)

```lean
theorem dec_sem_letra (k : ℕ) (hk : k < L) (t : List Bool) :
    dec L (k + 1) t = dec L k (false :: false :: t) := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mem_toFinset_map` (proof elided · prova elidida)

```lean
theorem mem_toFinset_map (g : List Bool → Finset (Fin L × Bool)) (S : List (List Bool))
    (c : Finset (Fin L × Bool)) : c ∈ (S.map g).toFinset ↔ ∃ v ∈ S, g v = c := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.rodada_dec` (proof elided · prova elidida)

```lean
theorem rodada_dec (k : ℕ) (hk : k < L) (S : List (List Bool)) (hS : ∀ v ∈ S, v.length = 2 * (L - k)) :
    ((rodada S).map (dec L (k + 1))).toFinset = morteS ⟨k, hk⟩ ((S.map (dec L k)).toFinset) := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.mortesS_append`

```lean
theorem mortesS_append : ∀ (l : List (Fin L)) (i : Fin L) (S : Finset (Finset (Fin L × Bool))),
    mortesS (l ++ [i]) S = morteS i (mortesS l S)
  | [], _, _ => rfl
  | j :: l, i, S => by
    show mortesS (l ++ [i]) (morteS j S) = morteS i (mortesS l (morteS j S))
    exact mortesS_append l i _
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.take_finRange` (proof elided · prova elidida)

```lean
theorem take_finRange (k : ℕ) (hk : k < L) :
    (List.finRange L).take (k + 1) = (List.finRange L).take k ++ [⟨k, hk⟩] := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.invariante` (proof elided · prova elidida)

> O invariante: depois de `k` rodadas, os vetores têm `2(L − k)` bits e são, sem repetição, a sombra
> depois das `k` primeiras mortes.

```lean
theorem invariante (hL : 0 < L) (f : List (List (ℕ × Bool))) (hf : ∀ C ∈ f, ∀ q ∈ C, q.1 < L) :
    ∀ k ≤ L, (∀ v ∈ rodada^[k] (inicial L f), v.length = 2 * (L - k)) ∧
      ((rodada^[k] (inicial L f)).map (dec L k)).toFinset =
        mortesS ((List.finRange L).take k) (sombra (comoCNF L hL f))
  | 0, _ => by
    refine ⟨fun v hv => ?_, ?_⟩
    · obtain ⟨C, _, rfl⟩ := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.o_tamanho_e_a_sombra` (proof elided · prova elidida)

```lean
theorem o_tamanho_e_a_sombra (hL : 0 < L) (f : List (List (ℕ × Bool)))
    (hf : ∀ C ∈ f, ∀ q ∈ C, q.1 < L) (k : ℕ) (hk : k ≤ L) :
    (rodada^[k] (inicial L f)).length =
      (mortesS ((List.finRange L).take k) (sombra (comoCNF L hL f))).card := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.a_formula_volta` (proof elided · prova elidida)

```lean
theorem a_formula_volta (hL : 0 < L) (f : List (List (ℕ × Bool))) (hf : ∀ C ∈ f, ∀ q ∈ C, q.1 < L) :
    aFormulaNaFita (comoCNF L hL f) = f := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.sat_sse` (proof elided · prova elidida)

```lean
theorem sat_sse (hL : 0 < L) (f : List (List (ℕ × Bool))) (hf : ∀ C ∈ f, ∀ q ∈ C, q.1 < L) :
    satisfazivel f ↔ SAT (comoCNF L hL f) := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.L_pos` (proof elided · prova elidida)

```lean
theorem L_pos (f : List (List (ℕ × Bool))) : 0 < (codificaSoFormula f).length := …
```

**def** `TGLExt.AMaquinaDasMortesDecide.cnf`

> A fórmula da fita como CNF sobre `L` letras, `L` = comprimento da entrada.

```lean
def cnf (f : List (List (ℕ × Bool))) : CNF (codificaSoFormula f).length :=
  comoCNF (codificaSoFormula f).length (L_pos f) f
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.a_ponte` (proof elided · prova elidida)

> ★ **O BIT DA MÁQUINA É O SAT.** Para toda fórmula, o que a máquina das mortes escreve é `decideSAT`.

```lean
theorem a_ponte (f : List (List (ℕ × Bool))) : algo f = decideSAT f := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.a_ultima_cabe` (proof elided · prova elidida)

```lean
theorem a_ultima_cabe (S : List (List Bool)) (hS : S.Nodup) (h : ∀ v ∈ S, v.length = 0) :
    S.length ≤ 1 := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.a_sombra_da_maquina_pela_largura` (proof elided · prova elidida)

> ★ **A MAIOR SOMBRA PELA LARGURA.** Com largura induzida `w` (na ordem das letras), toda rodada da
> máquina tem no máximo `L·4^(w+1) + 1` vetores.

```lean
theorem a_sombra_da_maquina_pela_largura (f : List (List (ℕ × Bool))) (w : ℕ)
    (h : ALarguraInduzida.LarguraInduzida (cnf f) w) :
    ∀ k ≤ (codificaSoFormula f).length,
      (rodada^[k] (inicial (codificaSoFormula f).length f)).length ≤
        (codificaSoFormula f).length * 4 ^ (w + 1) + 1 := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.com_largura_na_fita` (proof elided · prova elidida)

> ★ **COM LARGURA `w`, NA FITA.** A máquina das mortes escreve `decideSAT f` dentro de
> `tempo L (L·4^(w+1) + 1)` passos.

```lean
theorem com_largura_na_fita (f : List (List (ℕ × Bool))) (w : ℕ)
    (h : ALarguraInduzida.LarguraInduzida (cnf f) w) :
    Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f) (some (codificaSaida (decideSAT f)))
      (tempo (codificaSoFormula f).length ((codificaSoFormula f).length * 4 ^ (w + 1) + 1))) := …
```

**def** `TGLExt.AMaquinaDasMortesDecide.saida_mono`

```lean
def saida_mono {tm : Turing.FinTM2} {l : List (tm.Γ tm.k₀)} {o : Option (List (tm.Γ tm.k₁))}
    {m m' : ℕ} (h : Turing.TM2OutputsInTime tm l o m) (hm : m ≤ m') : Turing.TM2OutputsInTime tm l o m' :=
  { toEvalsTo := h.toEvalsTo, steps_le_m := h.steps_le_m.trans hm }
```

**def** `TGLExt.AMaquinaDasMortesDecide.relogio`

> O relógio com largura logarítmica: `400·(X+1)³·(X·X^(2c) + 2)³`.

```lean
noncomputable def relogio (c : ℕ) : Polynomial ℕ :=
  400 * (Polynomial.X + 1) ^ 3 * (Polynomial.X * Polynomial.X ^ (2 * c) + 2) ^ 3
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.relogio_eval` (proof elided · prova elidida)

```lean
theorem relogio_eval (c L : ℕ) : (relogio c).eval L = 400 * (L + 1) ^ 3 * (L * L ^ (2 * c) + 2) ^ 3 := …
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.o_relogio_logaritmico` (proof elided · prova elidida)

```lean
theorem o_relogio_logaritmico (f : List (List (ℕ × Bool))) (w c : ℕ)
    (hlog : 2 ^ (w + 1) ≤ (codificaSoFormula f).length ^ c) :
    tempo (codificaSoFormula f).length ((codificaSoFormula f).length * 4 ^ (w + 1) + 1) ≤
      (relogio c).eval (codificaSoFormula f).length := …
```

**def** `TGLExt.AMaquinaDasMortesDecide.LarguraLogaritmica`

> As fórmulas de largura induzida logarítmica no comprimento da entrada: `2^(w+1) ≤ L^c`.

```lean
def LarguraLogaritmica (c : ℕ) : Type :=
  { f : List (List (ℕ × Bool)) //
    ∃ w, ALarguraInduzida.LarguraInduzida (cnf f) w ∧ 2 ^ (w + 1) ≤ (codificaSoFormula f).length ^ c }
```

**def** `TGLExt.AMaquinaDasMortesDecide.aLarguraLogaritmicaNaFita`

> ★★ **A LARGURA INDUZIDA LOGARÍTMICA ESTÁ EM P, NA FITA.** Para cada `c`, a máquina das mortes
> decide `decideSAT` nas fórmulas de largura induzida `w` com `2^(w+1) ≤ L^c`, no contrato
> `Turing.TM2ComputableInPolyTime` do Mathlib, com o relógio polinomial `relogio c`.

```lean
noncomputable def aLarguraLogaritmicaNaFita (c : ℕ) :
    Turing.TM2ComputableInPolyTime (fun F : LarguraLogaritmica c => codificaSoFormula F.1) codificaSaida
      (fun F : LarguraLogaritmica c => decideSAT F.1) where
  tm := mortesTM
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl Bool
  time := relogio c
  outputsFun := fun F => by
    show Turing.TM2OutputsInTime mortesTM (List.map id (codificaSoFormula F.1))
      (some (List.map id (codificaSaida (decideSAT F.1))))
      ((relogio c).eval (codificaSoFormula F.1).length)
    rw [List.map_id, List.map_id]
    exact saida_mono (Classical.choice (com_largura_na_fita F.1 F.2.choose F.2.choose_spec.1))
      (o_relogio_logaritmico F.1 F.2.choose c F.2.choose_spec.2)
```

**theorem** `TGLExt.AMaquinaDasMortesDecide.a_largura_logaritmica_esta_em_P` (proof elided · prova elidida)

> ★★ **ESTÁ EM P.**

```lean
theorem a_largura_logaritmica_esta_em_P (c : ℕ) :
    Nonempty (Turing.TM2ComputableInPolyTime (fun F : LarguraLogaritmica c => codificaSoFormula F.1)
      codificaSaida (fun F : LarguraLogaritmica c => decideSAT F.1)) := …
```

