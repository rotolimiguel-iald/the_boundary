<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 166 of 179 · parte 166 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_165.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_167.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.ChainMortesS` · v419 · 33 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesS.lean)

> # As cláusulas finais de `Chain418` na sombra das mortes
>
> Nesta primeira etapa fixamos a ordem de eliminação e provamos que escolhas
> booleanas distintas produzem cláusulas finais distintas.

**def** `Chain418.MortesS.X`

> O pivô da etapa, já como letra finita.

```lean
def X (n t : ℕ) : Fin (Chain418.dim n) :=
  ⟨Chain418.x n t, Chain418.x_inside n t⟩
```

**def** `Chain418.MortesS.elim`

> A ordem explícita dos pivôs usada pelos caminhos de `Chain418`.

```lean
def elim (n : ℕ) : List (Fin (Chain418.dim n)) :=
  (List.range (n + 1)).map (X n)
```

**def** `Chain418.MortesS.chainCNF`

> A entrada da cadeia como CNF sobre suas letras finitas.

```lean
def chainCNF (n : ℕ) : CNF (Chain418.dim n) :=
  comoCNF (Chain418.dim n) (by simp [Chain418.dim]) (Chain418.chain n)
```

**def** `Chain418.MortesS.rowS`

> Uma cláusula crua como conjunto finito de faces, pela mesma codificação de `chainCNF`.

```lean
def rowS (n : ℕ) (C : Chain418.Row) : Finset (Fin (Chain418.dim n) × Bool) :=
  marca (comoC (Chain418.dim n) (by simp [Chain418.dim]) C)
```

**theorem** `Chain418.MortesS.sombra_chainCNF` (proof elided · prova elidida)

> A sombra da cadeia é obtida aplicando `rowS` às suas cláusulas cruas.

```lean
theorem sombra_chainCNF (n : ℕ) :
    sombra (chainCNF n) = ((Chain418.chain n).map (rowS n)).toFinset := …
```

**theorem** `Chain418.MortesS.rowS_mem_sombra_chainCNF` (proof elided · prova elidida)

> Toda cláusula crua da cadeia aparece na sombra de sua CNF finita.

```lean
theorem rowS_mem_sombra_chainCNF {n : ℕ} {C : Chain418.Row}
    (hC : C ∈ Chain418.chain n) : rowS n C ∈ sombra (chainCNF n) := …
```

**theorem** `Chain418.MortesS.mem_rowS` (proof elided · prova elidida)

> Numa cláusula limitada, pertencer a `rowS` é pertencer à cláusula crua.

```lean
theorem mem_rowS {n : ℕ} {C : Chain418.Row}
    (hC : ∀ p ∈ C, p.1 < Chain418.dim n) (q : Fin (Chain418.dim n) × Bool) :
    q ∈ rowS n C ↔ (q.1.val, q.2) ∈ C := …
```

**theorem** `Chain418.MortesS.rowS_resolvente` (proof elided · prova elidida)

> A sombra de um resolvente, quando cada entrada só tem um sinal do pivô.

```lean
theorem rowS_resolvente {n i : ℕ} {C D : Chain418.Row} (hi : i < Chain418.dim n)
    (hC : ∀ p ∈ C, p.1 < Chain418.dim n) (hD : ∀ p ∈ D, p.1 < Chain418.dim n)
    (hCf : (i, false) ∉ C) (hDt : (i, true) ∉ D) :
    rowS n (resolvente i C D) =
      (rowS n C ∪ rowS n D).filter (fun p => p.1 ≠ ⟨i, hi⟩) := …
```

**def** `Chain418.MortesS.pathRow`

> O representante cru do caminho: o pivô atual e os lados já escolhidos.

```lean
def pathRow (n t : ℕ) (choice : ℕ → Bool) : Chain418.Row :=
  (Chain418.x n t, true) ::
    (List.range t).map (fun j => (Chain418.side n j (choice j), true))
```

**def** `Chain418.MortesS.pathS`

> O caminho cru como cláusula da sombra.

```lean
def pathS (n t : ℕ) (choice : ℕ → Bool) : Finset (Fin (Chain418.dim n) × Bool) :=
  rowS n (pathRow n t choice)
```

**theorem** `Chain418.MortesS.mem_pathRow` (proof elided · prova elidida)

> A descrição de `pathRow` coincide com a usada em `Chain418.path`.

```lean
theorem mem_pathRow (n t : ℕ) (choice : ℕ → Bool) (p : ℕ × Bool) :
    p ∈ pathRow n t choice ↔
      p = (Chain418.x n t, true) ∨ Chain418.picks n t choice p := …
```

**theorem** `Chain418.MortesS.pathRow_positive` (proof elided · prova elidida)

> Todas as faces do caminho são positivas.

```lean
theorem pathRow_positive (n t : ℕ) (choice : ℕ → Bool) {p : ℕ × Bool}
    (hp : p ∈ pathRow n t choice) : p.2 = true := …
```

**theorem** `Chain418.MortesS.pathRow_bounded` (proof elided · prova elidida)

> O caminho até `t ≤ n` usa somente letras da cadeia.

```lean
theorem pathRow_bounded {n t : ℕ} (ht : t ≤ n) (choice : ℕ → Bool) :
    ∀ p ∈ pathRow n t choice, p.1 < Chain418.dim n := …
```

**theorem** `Chain418.MortesS.pathRow_not_false` (proof elided · prova elidida)

> O caminho não contém a face negativa de seu pivô.

```lean
theorem pathRow_not_false (n t : ℕ) (choice : ℕ → Bool) :
    (Chain418.x n t, false) ∉ pathRow n t choice := …
```

**theorem** `Chain418.MortesS.edge_not_true` (proof elided · prova elidida)

> A aresta não contém a face positiva de seu primeiro pivô.

```lean
theorem edge_not_true {n t : ℕ} (ht : t < n) (s : Bool) :
    (Chain418.x n t, true) ∉ Chain418.edge n t s := …
```

**theorem** `Chain418.MortesS.mem_pathRow_resolvente` (proof elided · prova elidida)

> O passo cru de resolução tem exatamente as faces do próximo caminho.

```lean
theorem mem_pathRow_resolvente {n t : ℕ} (ht : t < n) (choice : ℕ → Bool) (p : ℕ × Bool) :
    p ∈ resolvente (Chain418.x n t) (pathRow n t choice) (Chain418.edge n t (choice t)) ↔
      p ∈ pathRow n (t + 1) choice := …
```

**theorem** `Chain418.MortesS.pathS_succ` (proof elided · prova elidida)

> Um passo do caminho na sombra resolve com a aresta escolhida e apaga o pivô.

```lean
theorem pathS_succ {n t : ℕ} (ht : t < n) (choice : ℕ → Bool) :
    pathS n (t + 1) choice =
      (pathS n t choice ∪ rowS n (Chain418.edge n t (choice t))).filter
        (fun p => p.1 ≠ X n t) := …
```

**theorem** `Chain418.MortesS.mem_mortesS_of_semLetra` (proof elided · prova elidida)

> Uma cláusula sem as letras eliminadas sobrevive a toda a sucessão de mortes.

```lean
theorem mem_mortesS_of_semLetra {n : ℕ} {c : Finset (Fin n × Bool)} :
    ∀ (l : List (Fin n)) (S : Finset (Finset (Fin n × Bool))),
      c ∈ S → (∀ i ∈ l, semLetra i c = true) → c ∈ mortesS l S := …
```

**theorem** `Chain418.MortesS.pathS_succ_mem_morteS` (proof elided · prova elidida)

> O passo do caminho é produzido pela morte do pivô na sombra.

```lean
theorem pathS_succ_mem_morteS {n t : ℕ} (ht : t < n) (choice : ℕ → Bool)
    (S : Finset (Finset (Fin (Chain418.dim n) × Bool)))
    (hpath : pathS n t choice ∈ S) (hedge : rowS n (Chain418.edge n t (choice t)) ∈ S) :
    pathS n (t + 1) choice ∈ morteS (X n t) S := …
```

**theorem** `Chain418.MortesS.edge_semLetra_of_lt` (proof elided · prova elidida)

> Uma aresta não contém nenhum pivô de uma etapa anterior.

```lean
theorem edge_semLetra_of_lt {n j t : ℕ} (hjt : j < t) (ht : t < n) (choice : ℕ → Bool) :
    semLetra (X n j) (rowS n (Chain418.edge n t (choice t))) = true := …
```

**theorem** `Chain418.MortesS.pathS_mem_mortesS` (proof elided · prova elidida)

> O caminho até `t` pertence à sombra depois das mortes dos `t` primeiros pivôs.

```lean
theorem pathS_mem_mortesS {n : ℕ} (choice : ℕ → Bool) : ∀ t, t ≤ n →
    pathS n t choice ∈ mortesS ((List.range t).map (X n)) (sombra (chainCNF n)) := …
```

**def** `Chain418.MortesS.finalS`

> A cláusula final associada a uma escolha booleana.

```lean
def finalS (n : ℕ) (choice : Fin n → Bool) : Finset (Fin (Chain418.dim n) × Bool) :=
  Finset.univ.image fun j : Fin n =>
    (⟨Chain418.side n j (Chain418.extend choice j),
      Chain418.inside j.isLt _⟩, true)
```

**theorem** `Chain418.MortesS.mem_finalS` (proof elided · prova elidida)

> A imagem de uma escolha contém sua letra em cada posto.

```lean
theorem mem_finalS (n : ℕ) (choice : Fin n → Bool) (j : Fin n) :
    (⟨Chain418.side n j (Chain418.extend choice j),
      Chain418.inside j.isLt _⟩, true) ∈ finalS n choice := …
```

**theorem** `Chain418.MortesS.finalS_injective` (proof elided · prova elidida)

> Escolhas diferentes não produzem a mesma cláusula final.

```lean
theorem finalS_injective (n : ℕ) : Function.Injective (finalS n) := …
```

**theorem** `Chain418.MortesS.lastUnit_bounded` (proof elided · prova elidida)

> A unitária negativa do último pivô é limitada.

```lean
theorem lastUnit_bounded (n : ℕ) :
    ∀ p ∈ [(Chain418.x n n, false)], p.1 < Chain418.dim n := …
```

**theorem** `Chain418.MortesS.lastUnit_semLetra_of_lt` (proof elided · prova elidida)

> A unitária final não contém nenhum pivô anterior.

```lean
theorem lastUnit_semLetra_of_lt {n j : ℕ} (hj : j < n) :
    semLetra (X n j) (rowS n [(Chain418.x n n, false)]) = true := …
```

**theorem** `Chain418.MortesS.mem_pathRow_last_resolvent` (proof elided · prova elidida)

> A última resolução crua retém exatamente os lados escolhidos.

```lean
theorem mem_pathRow_last_resolvent (n : ℕ) (choice : ℕ → Bool) (p : ℕ × Bool) :
    p ∈ resolvente (Chain418.x n n) (pathRow n n choice) [(Chain418.x n n, false)] ↔
      Chain418.picks n n choice p := …
```

**theorem** `Chain418.MortesS.mem_finalS_iff_picks` (proof elided · prova elidida)

> As faces de `finalS` são exatamente os lados escolhidos até `n`.

```lean
theorem mem_finalS_iff_picks {n : ℕ} (u : Fin n → Bool)
    (q : Fin (Chain418.dim n) × Bool) :
    q ∈ finalS n u ↔ Chain418.picks n n (Chain418.extend u) (q.1.val, q.2) := …
```

**theorem** `Chain418.MortesS.rowS_last_resolvent` (proof elided · prova elidida)

> A sombra da última resolução é a cláusula final indexada pela escolha.

```lean
theorem rowS_last_resolvent (n : ℕ) (u : Fin n → Bool) :
    rowS n (resolvente (Chain418.x n n) (pathRow n n (Chain418.extend u))
      [(Chain418.x n n, false)]) = finalS n u := …
```

**theorem** `Chain418.MortesS.finalS_mem_morteS` (proof elided · prova elidida)

> A última morte produz `finalS` a partir do caminho e da unitária negativa.

```lean
theorem finalS_mem_morteS {n : ℕ} (u : Fin n → Bool)
    (S : Finset (Finset (Fin (Chain418.dim n) × Bool)))
    (hpath : pathS n n (Chain418.extend u) ∈ S)
    (hunit : rowS n [(Chain418.x n n, false)] ∈ S) :
    finalS n u ∈ morteS (X n n) S := …
```

**theorem** `Chain418.MortesS.finalS_mem_mortesS_elim` (proof elided · prova elidida)

> Toda cláusula final aparece depois de toda a ordem de eliminação.

```lean
theorem finalS_mem_mortesS_elim (n : ℕ) (u : Fin n → Bool) :
    finalS n u ∈ mortesS (elim n) (sombra (chainCNF n)) := …
```

**theorem** `Chain418.MortesS.chain_mortesS_lower` (proof elided · prova elidida)

> Há pelo menos `2^n` cláusulas na sombra depois da eliminação.

```lean
theorem chain_mortesS_lower (n : ℕ) :
    2 ^ n ≤ (mortesS (elim n) (sombra (chainCNF n))).card := …
```

**theorem** `Chain418.MortesS.chain_sombra_mortes_lower` (proof elided · prova elidida)

> A mesma cota para a sombra obtida pelas mortes sobre a CNF finita.

```lean
theorem chain_sombra_mortes_lower (n : ℕ) :
    2 ^ n ≤ (sombra (mortes (elim n) (chainCNF n))).card := …
```

### `TGLExt.Fronteira418.ChainMortesSCanonico` · v419 · 31 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesSCanonico.lean)

> # A cota da cadeia na ordem canônica da máquina
>
> A involução que reverte as letras envia os pivôs descendentes `X n t` aos
> índices canônicos `t`.  Este arquivo transporta a cota já provada para essa
> ordem.  O resultado é um residual intermediário sobre a CNF renomeada, não um
> teorema terminal sobre a máquina sem renomeação.

**def** `Chain418.MortesS.Canonico.rev`

> A reversão `i ↦ dim n − 1 − i` como função em `Fin`.

```lean
def rev (n : ℕ) (i : Fin (Chain418.dim n)) : Fin (Chain418.dim n) :=
  ⟨Chain418.dim n - 1 - i.val, by
    have hi := i.isLt
    omega⟩
```

**theorem** `Chain418.MortesS.Canonico.rev_involutive` (proof elided · prova elidida)

> A reversão é involutiva.

```lean
theorem rev_involutive (n : ℕ) : Function.Involutive (rev n) := …
```

**def** `Chain418.MortesS.Canonico.mirror`

> A equivalência que reverte as letras.

```lean
def mirror (n : ℕ) : Fin (Chain418.dim n) ≃ Fin (Chain418.dim n) where
  toFun := rev n
  invFun := rev n
  left_inv := rev_involutive n
  right_inv := rev_involutive n
```

**theorem** `Chain418.MortesS.Canonico.mirror_X` (proof elided · prova elidida)

> A reversão envia o pivô descendente da etapa `t` ao índice `t`.

```lean
theorem mirror_X {n t : ℕ} (ht : t ≤ n) :
    mirror n (Chain418.MortesS.X n t) =
      (⟨t, by simp [Chain418.dim]; omega⟩ : Fin (Chain418.dim n)) := …
```

**def** `Chain418.MortesS.Canonico.faceEquiv`

> A equivalência induzida nas faces, sem alterar o sinal.

```lean
def faceEquiv (n : ℕ) : (Fin (Chain418.dim n) × Bool) ≃ (Fin (Chain418.dim n) × Bool) :=
  Equiv.prodCongr (mirror n) (Equiv.refl Bool)
```

**def** `Chain418.MortesS.Canonico.rowMap`

> Renomeação de uma cláusula da sombra.

```lean
def rowMap (n : ℕ) (c : Finset (Fin (Chain418.dim n) × Bool)) :
    Finset (Fin (Chain418.dim n) × Bool) := c.map (faceEquiv n).toEmbedding
```

**theorem** `Chain418.MortesS.Canonico.mem_rowMap` (proof elided · prova elidida)

```lean
@[simp] theorem mem_rowMap {n : ℕ} {c : Finset (Fin (Chain418.dim n) × Bool)}
    {q : Fin (Chain418.dim n) × Bool} :
    q ∈ rowMap n c ↔ ∃ p ∈ c, faceEquiv n p = q := …
```

**theorem** `Chain418.MortesS.Canonico.rowMap_injective` (proof elided · prova elidida)

> A renomeação de cláusulas é injetiva.

```lean
theorem rowMap_injective (n : ℕ) : Function.Injective (rowMap n) := …
```

**def** `Chain418.MortesS.Canonico.rowEmbedding`

> A renomeação de cláusulas como embedding.

```lean
def rowEmbedding (n : ℕ) : Finset (Fin (Chain418.dim n) × Bool) ↪
    Finset (Fin (Chain418.dim n) × Bool) where
  toFun := rowMap n
  inj' := rowMap_injective n
```

**def** `Chain418.MortesS.Canonico.shadowMap`

> Renomeação de toda uma sombra.

```lean
def shadowMap (n : ℕ) (S : Finset (Finset (Fin (Chain418.dim n) × Bool))) :
    Finset (Finset (Fin (Chain418.dim n) × Bool)) := S.map (rowEmbedding n)
```

**theorem** `Chain418.MortesS.Canonico.mem_shadowMap` (proof elided · prova elidida)

```lean
@[simp] theorem mem_shadowMap {n : ℕ} {S : Finset (Finset (Fin (Chain418.dim n) × Bool))}
    {c : Finset (Fin (Chain418.dim n) × Bool)} :
    c ∈ shadowMap n S ↔ ∃ d ∈ S, rowMap n d = c := …
```

**theorem** `Chain418.MortesS.Canonico.card_shadowMap` (proof elided · prova elidida)

> A renomeação preserva o número de cláusulas da sombra.

```lean
@[simp] theorem card_shadowMap (n : ℕ) (S : Finset (Finset (Fin (Chain418.dim n) × Bool))) :
    (shadowMap n S).card = S.card := …
```

**theorem** `Chain418.MortesS.Canonico.mirror_mem_rowMap` (proof elided · prova elidida)

```lean
@[simp] theorem mirror_mem_rowMap (n : ℕ) (p c) :
    faceEquiv n p ∈ rowMap n c ↔ p ∈ c := …
```

**theorem** `Chain418.MortesS.Canonico.mem_face_rowMap` (proof elided · prova elidida)

```lean
@[simp] theorem mem_face_rowMap (n : ℕ) (i : Fin (Chain418.dim n)) (b : Bool)
    (c : Finset (Fin (Chain418.dim n) × Bool)) :
    (mirror n i, b) ∈ rowMap n c ↔ (i, b) ∈ c := …
```

**theorem** `Chain418.MortesS.Canonico.semLetra_rowMap` (proof elided · prova elidida)

> As três condições usadas por `morteS` são invariantes pela renomeação.

```lean
theorem semLetra_rowMap (n : ℕ) (i : Fin (Chain418.dim n))
    (c : Finset (Fin (Chain418.dim n) × Bool)) :
    semLetra (mirror n i) (rowMap n c) = semLetra i c := …
```

**theorem** `Chain418.MortesS.Canonico.soAfirma_rowMap` (proof elided · prova elidida)

```lean
theorem soAfirma_rowMap (n : ℕ) (i : Fin (Chain418.dim n))
    (c : Finset (Fin (Chain418.dim n) × Bool)) :
    soAfirma (mirror n i) (rowMap n c) = soAfirma i c := …
```

**theorem** `Chain418.MortesS.Canonico.soNega_rowMap` (proof elided · prova elidida)

```lean
theorem soNega_rowMap (n : ℕ) (i : Fin (Chain418.dim n))
    (c : Finset (Fin (Chain418.dim n) × Bool)) :
    soNega (mirror n i) (rowMap n c) = soNega i c := …
```

**theorem** `Chain418.MortesS.Canonico.rowMap_union` (proof elided · prova elidida)

> A renomeação preserva uniões de cláusulas.

```lean
theorem rowMap_union (n : ℕ) (c d : Finset (Fin (Chain418.dim n) × Bool)) :
    rowMap n (c ∪ d) = rowMap n c ∪ rowMap n d := …
```

**theorem** `Chain418.MortesS.Canonico.rowMap_filter_ne` (proof elided · prova elidida)

> A renomeação comuta com a retirada do pivô.

```lean
theorem rowMap_filter_ne (n : ℕ) (i : Fin (Chain418.dim n))
    (c : Finset (Fin (Chain418.dim n) × Bool)) :
    rowMap n (c.filter (fun p => p.1 ≠ i)) =
      (rowMap n c).filter (fun p => p.1 ≠ mirror n i) := …
```

**theorem** `Chain418.MortesS.Canonico.rowMap_resolvent` (proof elided · prova elidida)

> A renomeação do resolvente usado por `morteS`.

```lean
theorem rowMap_resolvent (n : ℕ) (i : Fin (Chain418.dim n))
    (c d : Finset (Fin (Chain418.dim n) × Bool)) :
    rowMap n ((c ∪ d).filter (fun p => p.1 ≠ i)) =
      ((rowMap n c ∪ rowMap n d).filter (fun p => p.1 ≠ mirror n i)) := …
```

**def** `Chain418.MortesS.Canonico.canonClause`

> Renomeação de uma cláusula finita, literal a literal.

```lean
def canonClause (n : ℕ) (C : Clausula (Chain418.dim n)) : Clausula (Chain418.dim n) :=
  C.map (fun l => ⟨mirror n l.var, l.pos⟩)
```

**def** `Chain418.MortesS.Canonico.canonCNF`

> A CNF da cadeia depois da reversão das letras.

```lean
def canonCNF (n : ℕ) : CNF (Chain418.dim n) :=
  (Chain418.MortesS.chainCNF n).map (canonClause n)
```

**theorem** `Chain418.MortesS.Canonico.marca_canonClause` (proof elided · prova elidida)

> `marca` comuta com a renomeação de cada cláusula.

```lean
theorem marca_canonClause (n : ℕ) (C : Clausula (Chain418.dim n)) :
    marca (canonClause n C) = rowMap n (marca C) := …
```

**theorem** `Chain418.MortesS.Canonico.sombra_canonCNF` (proof elided · prova elidida)

> A sombra da CNF renomeada é a imagem da sombra original.

```lean
theorem sombra_canonCNF (n : ℕ) :
    sombra (canonCNF n) = shadowMap n (sombra (Chain418.MortesS.chainCNF n)) := …
```

**theorem** `Chain418.MortesS.Canonico.morteS_shadowMap` (proof elided · prova elidida)

> Uma morte comuta com a renomeação da sombra.

```lean
theorem morteS_shadowMap (n : ℕ) (i : Fin (Chain418.dim n))
    (S : Finset (Finset (Fin (Chain418.dim n) × Bool))) :
    shadowMap n (morteS i S) = morteS (mirror n i) (shadowMap n S) := …
```

**theorem** `Chain418.MortesS.Canonico.mortesS_shadowMap` (proof elided · prova elidida)

> Toda sucessão de mortes comuta com a renomeação.

```lean
theorem mortesS_shadowMap (n : ℕ) : ∀ (l : List (Fin (Chain418.dim n)))
    (S : Finset (Finset (Fin (Chain418.dim n) × Bool))),
    shadowMap n (mortesS l S) = mortesS (l.map (mirror n)) (shadowMap n S) := …
```

**theorem** `Chain418.MortesS.Canonico.mirror_range_X` (proof elided · prova elidida)

> Os primeiros pivôs renomeados são o prefixo canônico de `finRange`.

```lean
theorem mirror_range_X (n : ℕ) : ∀ k, k ≤ n + 1 →
    (List.range k).map (fun t => mirror n (Chain418.MortesS.X n t)) =
      (List.finRange (Chain418.dim n)).take k := …
```

**theorem** `Chain418.MortesS.Canonico.mirror_elim` (proof elided · prova elidida)

> A ordem descendente inteira é renomeada para o prefixo canônico.

```lean
theorem mirror_elim (n : ℕ) :
    (Chain418.MortesS.elim n).map (mirror n) =
      (List.finRange (Chain418.dim n)).take (n + 1) := …
```

**theorem** `Chain418.MortesS.Canonico.shadowMap_mortesS_elim` (proof elided · prova elidida)

> A sombra final renomeada é a sombra na ordem canônica da CNF renomeada.

```lean
theorem shadowMap_mortesS_elim (n : ℕ) :
    shadowMap n (mortesS (Chain418.MortesS.elim n)
      (sombra (Chain418.MortesS.chainCNF n))) =
    mortesS ((List.finRange (Chain418.dim n)).take (n + 1)) (sombra (canonCNF n)) := …
```

**theorem** `Chain418.MortesS.Canonico.chain_mortesS_canonico_lower` (proof elided · prova elidida)

> Cota exponencial intermediária na ordem canônica da máquina.

```lean
theorem chain_mortesS_canonico_lower (n : ℕ) :
    2 ^ n ≤ (mortesS ((List.finRange (Chain418.dim n)).take (n + 1))
      (sombra (canonCNF n))).card := …
```

**theorem** `Chain418.MortesS.Canonico.chain_sombra_mortes_canonico_lower` (proof elided · prova elidida)

> A mesma cota residual para a sombra das mortes sobre a CNF renomeada.

```lean
theorem chain_sombra_mortes_canonico_lower (n : ℕ) :
    2 ^ n ≤ (sombra (mortes ((List.finRange (Chain418.dim n)).take (n + 1))
      (canonCNF n))).card := …
```

### `TGLExt.Fronteira418.ChainMortesSNaMaquina` · v419 · 39 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ChainMortesSNaMaquina.lean)

> # A cota da cadeia na representação crua da máquina
>
> Este módulo identifica a CNF canônica com a conversão de uma fórmula crua e
> preenche as letras excedentes da representação na fita.  A cota obtida é um
> residual intermediário para as primeiras `n+1` rodadas, não uma afirmação
> `P ≠ NP` nem uma cota inferior universal de tempo.

**def** `Chain418.MortesS.NaMaquina.canonRawClause`

> Uma cláusula crua depois da reversão canônica das letras.

```lean
def canonRawClause (n : ℕ) (C : Chain418.Row) : Chain418.Row :=
  C.map (fun p =>
    ((mirror n (lit (Chain418.dim n) (by simp [Chain418.dim]) p).var).val, p.2))
```

**def** `Chain418.MortesS.NaMaquina.canonRaw`

> A cadeia crua com os índices invertidos.

```lean
def canonRaw (n : ℕ) : List (List (ℕ × Bool)) :=
  (Chain418.chain n).map (canonRawClause n)
```

**theorem** `Chain418.MortesS.NaMaquina.canonClause_comoC` (proof elided · prova elidida)

> A cláusula canônica é a conversão da cláusula crua invertida.

```lean
theorem canonClause_comoC (n : ℕ) (C : Chain418.Row) :
    canonClause n (comoC (Chain418.dim n) (by simp [Chain418.dim]) C) =
      comoC (Chain418.dim n) (by simp [Chain418.dim]) (canonRawClause n C) := …
```

**theorem** `Chain418.MortesS.NaMaquina.canonCNF_eq_comoCNF` (proof elided · prova elidida)

> A CNF canônica é exatamente `comoCNF` da cadeia crua invertida.

```lean
theorem canonCNF_eq_comoCNF (n : ℕ) :
    canonCNF n = comoCNF (Chain418.dim n) (by simp [Chain418.dim]) (canonRaw n) := …
```

**theorem** `Chain418.MortesS.NaMaquina.canonRaw_bounded` (proof elided · prova elidida)

> Todos os índices da fórmula crua canônica são menores que `dim n`.

```lean
theorem canonRaw_bounded (n : ℕ) :
    ∀ C ∈ canonRaw n, ∀ q ∈ C, q.1 < Chain418.dim n := …
```

**theorem** `Chain418.MortesS.NaMaquina.chain_has_zero` (proof elided · prova elidida)

> A cadeia original contém uma face crua de índice zero.

```lean
theorem chain_has_zero (n : ℕ) : ∃ C ∈ Chain418.chain n, (0, true) ∈ C := …
```

**theorem** `Chain418.MortesS.NaMaquina.canonRaw_has_last` (proof elided · prova elidida)

> A fórmula crua canônica contém a última letra de `Fin (dim n)`.

```lean
theorem canonRaw_has_last (n : ℕ) :
    ∃ C ∈ canonRaw n, (Chain418.dim n - 1, true) ∈ C := …
```

**theorem** `Chain418.MortesS.NaMaquina.dim_le_tapeL` (proof elided · prova elidida)

> O comprimento da representação na fita acomoda todas as letras canônicas.

```lean
theorem dim_le_tapeL (n : ℕ) :
    Chain418.dim n ≤ (codificaSoFormula (canonRaw n)).length := …
```

**def** `Chain418.MortesS.NaMaquina.pad`

> Inclusão das primeiras `d` letras em `Fin L`.

```lean
def pad {d L : ℕ} (h : d ≤ L) (i : Fin d) : Fin L := Fin.castLE h i
```

**theorem** `Chain418.MortesS.NaMaquina.pad_injective` (proof elided · prova elidida)

```lean
theorem pad_injective {d L : ℕ} (h : d ≤ L) : Function.Injective (pad h) := …
```

**def** `Chain418.MortesS.NaMaquina.padFace`

> Inclusão correspondente nas faces.

```lean
def padFace {d L : ℕ} (h : d ≤ L) : (Fin d × Bool) ↪ (Fin L × Bool) where
  toFun p := (pad h p.1, p.2)
  inj' := by
    intro p q he
    apply Prod.ext
    · exact pad_injective h (congrArg (fun r : Fin L × Bool => r.1) he)
    · exact congrArg (fun r : Fin L × Bool => r.2) he
```

**def** `Chain418.MortesS.NaMaquina.padRow`

> Inclusão de uma cláusula pequena nas faces grandes.

```lean
def padRow {d L : ℕ} (h : d ≤ L) (c : Finset (Fin d × Bool)) : Finset (Fin L × Bool) :=
  c.map (padFace h)
```

**theorem** `Chain418.MortesS.NaMaquina.mem_padRow` (proof elided · prova elidida)

```lean
@[simp] theorem mem_padRow {d L : ℕ} {h : d ≤ L} {c : Finset (Fin d × Bool)} {q : Fin L × Bool} :
    q ∈ padRow h c ↔ ∃ p ∈ c, padFace h p = q := …
```

**theorem** `Chain418.MortesS.NaMaquina.padRow_injective` (proof elided · prova elidida)

> A inclusão de cláusulas é injetiva.

```lean
theorem padRow_injective {d L : ℕ} (h : d ≤ L) : Function.Injective (padRow h) := …
```

**def** `Chain418.MortesS.NaMaquina.padRowEmbedding`

> A inclusão de cláusulas como embedding.

```lean
def padRowEmbedding {d L : ℕ} (h : d ≤ L) : Finset (Fin d × Bool) ↪ Finset (Fin L × Bool) where
  toFun := padRow h
  inj' := padRow_injective h
```

**def** `Chain418.MortesS.NaMaquina.padShadow`

> Inclusão de uma sombra pequena na sombra grande.

```lean
def padShadow {d L : ℕ} (h : d ≤ L) (S : Finset (Finset (Fin d × Bool))) :
    Finset (Finset (Fin L × Bool)) := S.map (padRowEmbedding h)
```

**theorem** `Chain418.MortesS.NaMaquina.mem_padShadow` (proof elided · prova elidida)

```lean
@[simp] theorem mem_padShadow {d L : ℕ} {h : d ≤ L} {S : Finset (Finset (Fin d × Bool))}
    {c : Finset (Fin L × Bool)} :
    c ∈ padShadow h S ↔ ∃ d' ∈ S, padRow h d' = c := …
```

**theorem** `Chain418.MortesS.NaMaquina.card_padShadow` (proof elided · prova elidida)

> O padding preserva a cardinalidade da sombra.

```lean
@[simp] theorem card_padShadow {d L : ℕ} (h : d ≤ L) (S : Finset (Finset (Fin d × Bool))) :
    (padShadow h S).card = S.card := …
```

**theorem** `Chain418.MortesS.NaMaquina.pad_mem_padRow` (proof elided · prova elidida)

```lean
@[simp] theorem pad_mem_padRow {d L : ℕ} (h : d ≤ L) (p : Fin d × Bool) (c : Finset (Fin d × Bool)) :
    padFace h p ∈ padRow h c ↔ p ∈ c := …
```

**theorem** `Chain418.MortesS.NaMaquina.mem_padFace` (proof elided · prova elidida)

```lean
@[simp] theorem mem_padFace {d L : ℕ} (h : d ≤ L) (i : Fin d) (b : Bool) (c : Finset (Fin d × Bool)) :
    (pad h i, b) ∈ padRow h c ↔ (i, b) ∈ c := …
```

**theorem** `Chain418.MortesS.NaMaquina.semLetra_padRow` (proof elided · prova elidida)

> Os predicados da morte são invariantes pelo padding.

```lean
theorem semLetra_padRow {d L : ℕ} (h : d ≤ L) (i : Fin d) (c : Finset (Fin d × Bool)) :
    semLetra (pad h i) (padRow h c) = semLetra i c := …
```

**theorem** `Chain418.MortesS.NaMaquina.soAfirma_padRow` (proof elided · prova elidida)

```lean
theorem soAfirma_padRow {d L : ℕ} (h : d ≤ L) (i : Fin d) (c : Finset (Fin d × Bool)) :
    soAfirma (pad h i) (padRow h c) = soAfirma i c := …
```

**theorem** `Chain418.MortesS.NaMaquina.soNega_padRow` (proof elided · prova elidida)

```lean
theorem soNega_padRow {d L : ℕ} (h : d ≤ L) (i : Fin d) (c : Finset (Fin d × Bool)) :
    soNega (pad h i) (padRow h c) = soNega i c := …
```

**theorem** `Chain418.MortesS.NaMaquina.padRow_union` (proof elided · prova elidida)

> O padding preserva uniões.

```lean
theorem padRow_union {d L : ℕ} (h : d ≤ L) (c d' : Finset (Fin d × Bool)) :
    padRow h (c ∪ d') = padRow h c ∪ padRow h d' := …
```

**theorem** `Chain418.MortesS.NaMaquina.padRow_filter_ne` (proof elided · prova elidida)

> O padding comuta com a retirada do pivô.

```lean
theorem padRow_filter_ne {d L : ℕ} (h : d ≤ L) (i : Fin d) (c : Finset (Fin d × Bool)) :
    padRow h (c.filter (fun p => p.1 ≠ i)) =
      (padRow h c).filter (fun p => p.1 ≠ pad h i) := …
```

**theorem** `Chain418.MortesS.NaMaquina.padRow_resolvent` (proof elided · prova elidida)

> O padding do resolvente usado por `morteS`.

```lean
theorem padRow_resolvent {d L : ℕ} (h : d ≤ L) (i : Fin d) (c d' : Finset (Fin d × Bool)) :
    padRow h ((c ∪ d').filter (fun p => p.1 ≠ i)) =
      ((padRow h c ∪ padRow h d').filter (fun p => p.1 ≠ pad h i)) := …
```

**theorem** `Chain418.MortesS.NaMaquina.morteS_padShadow` (proof elided · prova elidida)

> Uma morte pequena comuta com o padding da sombra.

```lean
theorem morteS_padShadow {d L : ℕ} (h : d ≤ L) (i : Fin d)
    (S : Finset (Finset (Fin d × Bool))) :
    padShadow h (morteS i S) = morteS (pad h i) (padShadow h S) := …
```

**theorem** `Chain418.MortesS.NaMaquina.mortesS_padShadow` (proof elided · prova elidida)

> Toda sucessão de mortes pequenas comuta com o padding.

```lean
theorem mortesS_padShadow {d L : ℕ} (h : d ≤ L) : ∀ (l : List (Fin d))
    (S : Finset (Finset (Fin d × Bool))),
    padShadow h (mortesS l S) = mortesS (l.map (pad h)) (padShadow h S) := …
```

**theorem** `Chain418.MortesS.NaMaquina.pad_take_finRange` (proof elided · prova elidida)

> O padding preserva prefixos da ordem canônica.

```lean
theorem pad_take_finRange {d L : ℕ} (h : d ≤ L) : ∀ k, k ≤ d →
    ((List.finRange d).take k).map (pad h) = (List.finRange L).take k := …
```

**def** `Chain418.MortesS.NaMaquina.padLiteral`

> Padding de um literal finito.

```lean
def padLiteral {d L : ℕ} (h : d ≤ L) (l : Literal d) : Literal L :=
  ⟨pad h l.var, l.pos⟩
```

**def** `Chain418.MortesS.NaMaquina.padClause`

> Padding de uma cláusula finita.

```lean
def padClause {d L : ℕ} (h : d ≤ L) (C : Clausula d) : Clausula L :=
  C.map (padLiteral h)
```

**theorem** `Chain418.MortesS.NaMaquina.marca_padClause` (proof elided · prova elidida)

> `marca` comuta com o padding de cláusulas.

```lean
theorem marca_padClause {d L : ℕ} (h : d ≤ L) (C : Clausula d) :
    marca (padClause h C) = padRow h (marca C) := …
```

**theorem** `Chain418.MortesS.NaMaquina.comoC_pad` (proof elided · prova elidida)

> `comoC` comuta com o padding quando todos os índices crus cabem em `d`.

```lean
theorem comoC_pad {d L : ℕ} (hd : 0 < d) (hL : 0 < L) (h : d ≤ L)
    (C : List (ℕ × Bool)) (hC : ∀ q ∈ C, q.1 < d) :
    padClause h (comoC d hd C) = comoC L hL C := …
```

**theorem** `Chain418.MortesS.NaMaquina.sombra_comoCNF_pad` (proof elided · prova elidida)

> A sombra da conversão crua comuta com o padding.

```lean
theorem sombra_comoCNF_pad {d L : ℕ} (hd : 0 < d) (hL : 0 < L) (h : d ≤ L)
    (f : List (List (ℕ × Bool))) (hf : ∀ C ∈ f, ∀ q ∈ C, q.1 < d) :
    padShadow h (sombra (comoCNF d hd f)) = sombra (comoCNF L hL f) := …
```

**theorem** `Chain418.MortesS.NaMaquina.sombra_cnf_canonRaw` (proof elided · prova elidida)

> A sombra inicial da CNF da fita é o padding da sombra canônica.

```lean
theorem sombra_cnf_canonRaw (n : ℕ) :
    padShadow (dim_le_tapeL n) (sombra (canonCNF n)) =
      sombra (cnf (canonRaw n)) := …
```

**theorem** `Chain418.MortesS.NaMaquina.pad_prefix_canonRaw` (proof elided · prova elidida)

> O prefixo canônico pequeno é enviado ao prefixo da fita.

```lean
theorem pad_prefix_canonRaw (n : ℕ) :
    ((List.finRange (Chain418.dim n)).take (n + 1)).map (pad (dim_le_tapeL n)) =
      (List.finRange (codificaSoFormula (canonRaw n)).length).take (n + 1) := …
```

**theorem** `Chain418.MortesS.NaMaquina.padShadow_mortesS_canonical` (proof elided · prova elidida)

> O residual canônico acolchoado é o residual da CNF da fita.

```lean
theorem padShadow_mortesS_canonical (n : ℕ) :
    padShadow (dim_le_tapeL n)
      (mortesS ((List.finRange (Chain418.dim n)).take (n + 1)) (sombra (canonCNF n))) =
    mortesS ((List.finRange (codificaSoFormula (canonRaw n)).length).take (n + 1))
      (sombra (cnf (canonRaw n))) := …
```

**theorem** `Chain418.MortesS.NaMaquina.chain_mortesS_naMaquina_lower` (proof elided · prova elidida)

> Cota exponencial para as primeiras `n+1` mortes da CNF crua na fita.

```lean
theorem chain_mortesS_naMaquina_lower (n : ℕ) :
    2 ^ n ≤ (mortesS ((List.finRange (codificaSoFormula (canonRaw n)).length).take (n + 1))
      (sombra (cnf (canonRaw n)))).card := …
```

**theorem** `Chain418.MortesS.NaMaquina.chain_rodada_length_lower` (proof elided · prova elidida)

> A mesma cota conta os vetores presentes depois de `n+1` rodadas.

```lean
theorem chain_rodada_length_lower (n : ℕ) :
    2 ^ n ≤ (rodada^[n + 1]
      (inicial (codificaSoFormula (canonRaw n)).length (canonRaw n))).length := …
```

### `TGLExt.Fronteira418.ColetaDoSentido` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ColetaDoSentido.lean)

> # A rodada completa, reduzida à coleta condicional
>
> A consulta produz `(bit, estado)`; a coleta escolhe `fixa bit` e acrescenta o
> bit à pilha. Com uma máquina polinomial para essa coleta, `round_run` é a
> execução direta da composição das duas fases.

**abbrev** `Fronteira418.EstadoParcial`

> Fórmula residual e bits já escritos; o contador pertence ao controlador do laço.

```lean
abbrev EstadoParcial := FormulaCrua × List Bool
```

**def** `Fronteira418.consultaParcial`

> A consulta afirmativa sobre a fórmula do estado parcial.

```lean
def consultaParcial (s : EstadoParcial) : FormulaCrua := fixa true s.1
```

**abbrev** `Fronteira418.RespostaParcial`

> A resposta da consulta acompanhada de todo o estado preservado.

```lean
abbrev RespostaParcial := Bool × EstadoParcial
```

**def** `Fronteira418.codificaRespostaParcial`

> A palavra `bit ‖ fórmula ‖ bits`, exatamente a saída de `consultaComEstado`.

```lean
def codificaRespostaParcial (p : RespostaParcial) : List Simbolo :=
  (codificaSaida p.1).map bitParaSimbolo ++ codificaEntrada p.2
```

**def** `Fronteira418.coletaParcial`

> A atualização funcional da rodada: escolher a face e acumular a letra.

```lean
def coletaParcial (p : RespostaParcial) : EstadoParcial :=
  (fixa p.1 p.2.1, p.1 :: p.2.2)
```

**def** `Fronteira418.passoParcial`

> O passo parcial executado pela composição consulta–coleta.

```lean
def passoParcial (σ : FormulaCrua → Bool) (s : EstadoParcial) : EstadoParcial :=
  let b := σ (consultaParcial s)
  (fixa b s.1, b :: s.2)
```

**def** `Fronteira418.consultaParcialComEstado`

> Consulta afirmativa preservando fórmula e pilha.

```lean
noncomputable def consultaParcialComEstado
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (P : Turing.TM2ComputableInPolyTime codificaEntrada codificaSoFormula consultaParcial) :
    Turing.TM2ComputableInPolyTime codificaEntrada codificaRespostaParcial
      (fun s => (decideSAT (consultaParcial s), s)) := by
  let Q := consultaComEstado codificaEntrada P D bitParaSimbolo
    encodeSimbolo decodeSimbolo decode_encodeSimbolo
  exact
    { tm := Q.tm
      inputAlphabet := Q.inputAlphabet
      outputAlphabet := Q.outputAlphabet
      time := Q.time
      outputsFun := fun s => by
        have run := Q.outputsFun s
        simp only [id_eq] at run
        exact run }
```

**def** `Fronteira418.maquinaDaRodada`

> A máquina da rodada: consulta preservadora seguida da coleta condicional.

```lean
noncomputable def maquinaDaRodada
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (P : Turing.TM2ComputableInPolyTime codificaEntrada codificaSoFormula consultaParcial)
    (C : Turing.TM2ComputableInPolyTime codificaRespostaParcial codificaEntrada coletaParcial) :
    Turing.TM2ComputableInPolyTime codificaEntrada codificaEntrada
      (passoParcial decideSAT) := by
  let Q := consultaParcialComEstado D P
  exact
    { tm := Turing.TM2Comp.compMachine Q C
      inputAlphabet := Turing.TM2Comp.compInputAlphabet Q C
      outputAlphabet := Turing.TM2Comp.compOutputAlphabet Q C
      time := Turing.TM2Comp.compTime Q C
      outputsFun := fun s => by
        have run := Turing.TM2Comp.comp_outputsFun Q C s
        simpa [passoParcial, coletaParcial, consultaParcial, Function.comp_def] using run }
```

**def** `Fronteira418.round_run`

> Execução de uma rodada inteira, com a saída e o relógio da máquina composta.

```lean
noncomputable def round_run
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (P : Turing.TM2ComputableInPolyTime codificaEntrada codificaSoFormula consultaParcial)
    (C : Turing.TM2ComputableInPolyTime codificaRespostaParcial codificaEntrada coletaParcial)
    (s : EstadoParcial) :=
  (maquinaDaRodada D P C).outputsFun s
```

**theorem** `Fronteira418.passoParcial_eq_passoSentido` (proof elided · prova elidida)

> O passo parcial é a parte de dados do passo com contador positivo.

```lean
theorem passoParcial_eq_passoSentido (σ : FormulaCrua → Bool) (n : ℕ) (s : EstadoParcial) :
    (passoSentido σ (n + 1, s.1, s.2)).2 = passoParcial σ s := …
```

### `TGLExt.Fronteira418.ColetaOnTape` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ColetaOnTape.lean)

> # A coleta condicional concreta
>
> A resposta e a fórmula são recuperadas por filtros. As duas máquinas `fixa`
> são executadas, a seleção usa o bit decidido por `D`, e a saída termina com a
> testemunha ampliada. O único oráculo computacional restante é o decisor `D`.

**def** `Fronteira418.formulaDaEntrada`

> A fórmula de uma entrada comum, sem a testemunha.

```lean
noncomputable def formulaDaEntrada :
    Turing.TM2ComputableInPolyTime codificaEntrada codificaSoFormula Prod.fst := by
  let B := boundedLoop_computableInPolyTime corpoSoFormula
  exact
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := fun p => by
        simpa only [corpoSoFormula, soFormula_entrada, id_eq] using
          B.outputsFun (codificaEntrada p) }
```

**def** `Fronteira418.formulaDaRespostaCodificada`

> A fórmula da resposta no domínio semântico exigido por `fixaOnTape`.

```lean
noncomputable def formulaDaRespostaCodificada :
    Turing.TM2ComputableInPolyTime codificaRespostaParcial codificaSoFormula
      (fun p => p.2.1) :=
  { tm := formulaDaResposta.tm
    inputAlphabet := formulaDaResposta.inputAlphabet
    outputAlphabet := formulaDaResposta.outputAlphabet
    time := formulaDaResposta.time
    outputsFun := formulaDaResposta.outputsFun }
```

**def** `Fronteira418.ramoDaResposta`

> Uma face da fórmula residual, pronta para a seleção.

```lean
noncomputable def ramoDaResposta (b : Bool) :
    Turing.TM2ComputableInPolyTime codificaRespostaParcial id
      (fun p => codificaSoFormula (fixa b p.2.1)) := by
  let F := fixaOnTape b
  let Q : Turing.TM2ComputableInPolyTime codificaRespostaParcial codificaSoFormula
      (fun p => fixa b p.2.1) :=
    { tm := Turing.TM2Comp.compMachine formulaDaRespostaCodificada F
      inputAlphabet := Turing.TM2Comp.compInputAlphabet formulaDaRespostaCodificada F
      outputAlphabet := Turing.TM2Comp.compOutputAlphabet formulaDaRespostaCodificada F
      time := Turing.TM2Comp.compTime formulaDaRespostaCodificada F
      outputsFun := Turing.TM2Comp.comp_outputsFun formulaDaRespostaCodificada F }
  exact
    { tm := Q.tm
      inputAlphabet := Q.inputAlphabet
      outputAlphabet := Q.outputAlphabet
      time := Q.time
      outputsFun := fun p => by simpa only [id_eq] using Q.outputsFun p }
```

**def** `Fronteira418.coletaOnTape`

> A coleta concreta: fórmula escolhida pela guarda seguida da testemunha ampliada.

```lean
noncomputable def coletaOnTape :
    Turing.TM2ComputableInPolyTime codificaRespostaParcial codificaEntrada coletaParcial := by
  let S := selecaoEntreMaquinas guardaDaResposta
    (ramoDaResposta true) (ramoDaResposta false)
    encodeSimbolo decodeSimbolo decode_encodeSimbolo
  let J := fixedPairSameInputConcat_computableInPolyTime
    encodeSimbolo decodeSimbolo decode_encodeSimbolo S bitsDaResposta
  exact
    { tm := J.tm
      inputAlphabet := J.inputAlphabet
      outputAlphabet := J.outputAlphabet
      time := J.time
      outputsFun := fun p => by
        have run := J.outputsFun p
        simp only [id_eq] at run
        cases h : p.1 <;>
          simpa [coletaParcial, codificaEntrada, codificaSoFormula, codificaBits,
            List.append_assoc, List.map_nil, List.append_nil, List.nil_append, h] using run }
```

**def** `Fronteira418.preparacaoDaConsulta`

> A preparação da consulta afirmativa a partir de uma entrada comum.

```lean
noncomputable def preparacaoDaConsulta :
    Turing.TM2ComputableInPolyTime codificaEntrada codificaSoFormula consultaParcial := by
  let F := fixaOnTape true
  exact
    { tm := Turing.TM2Comp.compMachine formulaDaEntrada F
      inputAlphabet := Turing.TM2Comp.compInputAlphabet formulaDaEntrada F
      outputAlphabet := Turing.TM2Comp.compOutputAlphabet formulaDaEntrada F
      time := Turing.TM2Comp.compTime formulaDaEntrada F
      outputsFun := Turing.TM2Comp.comp_outputsFun formulaDaEntrada F }
```

**def** `Fronteira418.maquinaDaRodadaConcreta`

> A rodada completa depende apenas do decisor polinomial `D`.

```lean
noncomputable def maquinaDaRodadaConcreta
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    Turing.TM2ComputableInPolyTime codificaEntrada codificaEntrada
      (passoParcial decideSAT) :=
  maquinaDaRodada D preparacaoDaConsulta coletaOnTape
```

**def** `Fronteira418.round_run_concreto`

> Execução da rodada concreta, com saída e relógio explícitos.

```lean
noncomputable def round_run_concreto
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (s : EstadoParcial) :=
  (maquinaDaRodadaConcreta D).outputsFun s
```

### `TGLExt.Fronteira418.ComputabilidadeDoSentido` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ComputabilidadeDoSentido.lean)

> Recursividade primitiva das transformações usadas pela autoredutibilidade.

**abbrev** `Fronteira418.ClausulaCrua`

```lean
private abbrev ClausulaCrua := List (ℕ × Bool)
```

**abbrev** `Fronteira418.FormulaCrua`

```lean
private abbrev FormulaCrua := List ClausulaCrua
```

**def** `Fronteira418.passoFixaC`

> O passo de `fixaC`, exposto como função para a prova de recursividade.

```lean
private def passoFixaC (p : ℕ × Bool) (resto : ClausulaCrua) : ClausulaCrua :=
  p.1.casesOn resto (fun k => (k, p.2) :: resto)
```

**theorem** `Fronteira418.passoFixaC_primrec` (proof elided · prova elidida)

```lean
private theorem passoFixaC_primrec : Primrec₂ passoFixaC := …
```

**theorem** `Fronteira418.fixaC_primrec` (proof elided · prova elidida)

> Retirar a variável zero e rebaixar as demais é primitivo recursivo.

```lean
theorem fixaC_primrec : Primrec fixaC := …
```

**def** `Fronteira418.atinge`

> O teste de uma cláusula satisfeita pela primeira letra.

```lean
private def atinge (b : Bool) (C : ClausulaCrua) : Bool :=
  C.any fun p => p.1 == 0 && p.2 == b
```

**theorem** `Fronteira418.atinge_primrec` (proof elided · prova elidida)

```lean
private theorem atinge_primrec : Primrec₂ atinge := …
```

**theorem** `Fronteira418.fixa_primrec` (proof elided · prova elidida)

> A transformação completa entre duas consultas é primitivo recursiva.

```lean
theorem fixa_primrec : Primrec₂ fixa := …
```

### `TGLExt.Fronteira418.ConsultaComEstado` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/ConsultaComEstado.lean)

> # Consulta com preservação do estado
>
> Duas máquinas leem a mesma entrada: a consulta e a identidade do estado. A
> saída é o bit da consulta seguido do estado intacto, pronto para a coleta.

**def** `Fronteira418.decisorComoLista`

> O decisor com sua saída vista apenas como uma lista de booleanos.

```lean
noncomputable def decisorComoLista
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaSaida (decideSAT f)) :=
  { tm := D.tm
    inputAlphabet := D.inputAlphabet
    outputAlphabet := D.outputAlphabet
    time := D.time
    outputsFun := fun f => by simpa only [id_eq] using D.outputsFun f }
```

**def** `Fronteira418.decisorComoSimbolos`

> Converte o bit do decisor para o alfabeto finito escolhido para o estado.

```lean
noncomputable def decisorComoSimbolos {Ω : Type} [Fintype Ω] (bitSymbol : Bool → Ω)
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => (codificaSaida (decideSAT f)).map bitSymbol) := by
  let B := decisorComoLista D
  let M := listMap_computableInPolyTime bitSymbol
  exact
    { tm := Turing.TM2Comp.compMachine B M
      inputAlphabet := Turing.TM2Comp.compInputAlphabet B M
      outputAlphabet := Turing.TM2Comp.compOutputAlphabet B M
      time := Turing.TM2Comp.compTime B M
      outputsFun := Turing.TM2Comp.comp_outputsFun B M }
```

**def** `Fronteira418.identidadeComoPalavra`

> A identidade de um estado codificado como palavra.

```lean
noncomputable def identidadeComoPalavra {S Ω : Type} [Fintype Ω] (eS : S → List Ω) :
    Turing.TM2ComputableInPolyTime eS id eS := by
  let I := Turing.idComputableInPolyTime eS
  exact
    { tm := I.tm
      inputAlphabet := I.inputAlphabet
      outputAlphabet := I.outputAlphabet
      time := I.time
      outputsFun := fun s => by simpa only [id_eq] using I.outputsFun s }
```

**def** `Fronteira418.consultaComEstado`

> Executa a consulta e preserva o estado, produzindo `bit ‖ estado`.

```lean
noncomputable def consultaComEstado {S Ω : Type} [Fintype Ω]
    (eS : S → List Ω) {consulta : S → FormulaCrua}
    (P : Turing.TM2ComputableInPolyTime eS codificaSoFormula consulta)
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (bitSymbol : Bool → Ω)
    (encode : Ω → UnaryFrameSym × UnaryFrameSym)
    (decode : UnaryFrameSym → UnaryFrameSym → Ω)
    (hleft : ∀ symbol, decode (encode symbol).1 (encode symbol).2 = symbol) :
    Turing.TM2ComputableInPolyTime eS id
      (fun s => (codificaSaida (decideSAT (consulta s))).map bitSymbol ++ eS s) := …
```

**def** `Fronteira418.bitParaSimbolo`

> O bit da fronteira no alfabeto da fita.

```lean
def bitParaSimbolo : Bool → Simbolo
  | false => .zero
  | true => .um
```

**def** `Fronteira418.consultaTrueComFormula`

> A consulta afirmativa preservando a fórmula original: `bit ‖ fórmula`.

```lean
noncomputable def consultaTrueComFormula
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (F : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (fixa true)) :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f => (codificaSaida (decideSAT (fixa true f))).map bitParaSimbolo ++
        codificaSoFormula f) :=
  consultaComEstado codificaSoFormula F D bitParaSimbolo
    encodeSimbolo decodeSimbolo decode_encodeSimbolo
```

**def** `Fronteira418.consultaTrueComFormula_run`

> Execução da consulta com a fórmula preservada e o relógio da máquina montada.

```lean
noncomputable def consultaTrueComFormula_run
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    (F : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (fixa true))
    (f : FormulaCrua) :=
  (consultaTrueComFormula D F).outputsFun f
```

### `TGLExt.Fronteira418.EquivalenciaDaRodada` · v419 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/EquivalenciaDaRodada.lean)

> # A rodada polinomial não é uma hipótese mais fraca que a fronteira
>
> A autorredutibilidade fornece as duas direções. Portanto, instanciar a máquina
> da rodada é exatamente o trabalho que resta para obter `AFronteira`; a montagem
> posterior não elimina essa hipótese.

**theorem** `Fronteira418.a_fronteira_equivale_a_rodada` (proof elided · prova elidida)

> Uma decisão polinomial produz a rodada; uma rodada polinomial produz a fronteira.

```lean
theorem a_fronteira_equivale_a_rodada :
    AFronteira ↔ Nonempty DecisorCompleto := …
```

### `TGLExt.Fronteira418.EscritaDoLeitorNaFita` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/EscritaDoLeitorNaFita.lean)

> # Decidir ⇔ escrever o leitor (o laço na fita)
>
> Sobre a rodada concreta (`ColetaOnTape`), o laço (`LoopRun`, `LoopBound`) e a iteração do sentido
> (`NomePorIteracao`). Dado um decisor polinomial `D` de `decideSAT`, a rodada concreta
> `maquinaDaRodadaConcreta D` faz um passo `passoParcial decideSAT`. Aqui ela é posta no laço
> com o combustível certo e a saída é lida:
>
> 1. `empacotador`: a fórmula vira o pacote do laço, com uma marca de combustível por símbolo
>    de cláusula. São `nomesDaFita f − 1` marcas, e o laço faz `nomesDaFita f` rodadas.
> 2. `laco`: o controlador `machine` do laço como máquina polinomial (`preparedOutputs` e
>    `loop_run`, relógio `loopClock_le_bound`).
> 3. `bitsDaEntrada` projeta os bits, e `reverse_computableInPolyTime` os põe na ordem.
> 4. `comp_scratch` compõe as quatro.
>
> ★★ `decidir_sse_escrever_o_leitor`: `AFronteira ↔` existe máquina polinomial que escreve
> `leitorDoSentido`. A volta é `a_fronteira_se_o_nome_for_polinomial`.
>
> Parede: a equivalência é a autorredução de SAT (decisão ⇔ busca), da literatura [KNOWN], aqui escrita como termo do kernel [REAL]. Ela não constrói o decisor.
> `AFronteira` continua [OPEN].

**instance** `Fronteira418.EscritaDoLeitor.fintypeSaidaDaRodada`

> O alfabeto de saída da rodada é finito: está em bijeção com `Simbolo`.

```lean
instance fintypeSaidaDaRodada (M : DecisorCompleto) : Fintype (M.tm.Γ M.tm.k₁) :=
  Fintype.ofEquiv Simbolo M.outputAlphabet.symm
```

**def** `Fronteira418.EscritaDoLeitor.marcaDeRodada`

> Recebe marca de combustível todo símbolo de cláusula: nem o terminador da fórmula nem a
> divisória.

```lean
def marcaDeRodada (s : Simbolo) : Bool := s != Simbolo.fimF && s != Simbolo.sep
```

**def** `Fronteira418.EscritaDoLeitor.emitPack`

> Uma célula de dado por símbolo, precedida de uma marca quando o símbolo é marcado.

```lean
def emitPack (M : DecisorCompleto) (s : Simbolo) :
    List (Option (Sum Simbolo (M.tm.Γ M.tm.k₁))) :=
  if marcaDeRodada s then [none, some (Sum.inl s)] else [some (Sum.inl s)]
```

**def** `Fronteira418.EscritaDoLeitor.empacota`

> O pacote da fórmula.

```lean
def empacota (M : DecisorCompleto) (f : FormulaCrua) :
    List (Option (Sum Simbolo (M.tm.Γ M.tm.k₁))) :=
  (codificaSoFormula f).flatMap (emitPack M)
```

**def** `Fronteira418.EscritaDoLeitor.corpoEmpacota`

> O corpo local do empacotador.

```lean
def corpoEmpacota (M : DecisorCompleto) :
    LoopBody Simbolo (Option (Sum Simbolo (M.tm.Γ M.tm.k₁))) where
  emit := emitPack M
  cost _ := 2
  emit_length_le_cost := by
    intro s
    by_cases h : marcaDeRodada s = true <;> simp [emitPack, h]
```

**def** `Fronteira418.EscritaDoLeitor.empacotador`

> O empacotador é polinomial.

```lean
noncomputable def empacotador (M : DecisorCompleto) :
    Turing.TM2ComputableInPolyTime codificaSoFormula (empacota M) id :=
  let B := boundedLoop_computableInPolyTime (corpoEmpacota M)
  { tm := B.tm
    inputAlphabet := B.inputAlphabet
    outputAlphabet := B.outputAlphabet
    time := B.time
    outputsFun := fun f => B.outputsFun (codificaSoFormula f) }
```

**theorem** `Fronteira418.EscritaDoLeitor.marca_da_clausula` (proof elided · prova elidida)

> Todo símbolo de cláusula é marcado.

```lean
theorem marca_da_clausula (C : List (ℕ × Bool)) (s : Simbolo)
    (hs : s ∈ codificaClausula C) : marcaDeRodada s = true := …
```

**theorem** `Fronteira418.EscritaDoLeitor.marcas_da_formula` (proof elided · prova elidida)

> As marcas da fórmula são uma a menos que os nomes da fita.

```lean
theorem marcas_da_formula (f : FormulaCrua) :
    ((codificaSoFormula f).filter marcaDeRodada).length + 1 = nomesDaFita f := …
```

**theorem** `Fronteira418.EscritaDoLeitor.marcas_empacotadas` (proof elided · prova elidida)

> O número de marcas do pacote.

```lean
theorem marcas_empacotadas (M : DecisorCompleto) (l : List Simbolo) :
    ticks M.tm (l.flatMap (emitPack M)) = (l.filter marcaDeRodada).length := …
```

**theorem** `Fronteira418.EscritaDoLeitor.dados_empacotados` (proof elided · prova elidida)

> Os dados do pacote, lidos pelo controlador, são a entrada da primeira rodada.

```lean
theorem dados_empacotados (M : DecisorCompleto) (l : List Simbolo) :
    ((l.flatMap (emitPack M)).filterMap id).map
        (readSymbol M.tm M.inputAlphabet.invFun (readOutM M)) =
      l.map M.inputAlphabet.invFun := …
```

**theorem** `Fronteira418.EscritaDoLeitor.comprimento_empacotado` (proof elided · prova elidida)

> O pacote tem pelo menos uma célula por símbolo.

```lean
theorem comprimento_empacotado (M : DecisorCompleto) (l : List Simbolo) :
    l.length ≤ (l.flatMap (emitPack M)).length := …
```

**theorem** `Fronteira418.EscritaDoLeitor.ticks_empacota` (proof elided · prova elidida)

```lean
theorem ticks_empacota (M : DecisorCompleto) (f : FormulaCrua) :
    ticks M.tm (empacota M f) = ((codificaSoFormula f).filter marcaDeRodada).length := …
```

**theorem** `Fronteira418.EscritaDoLeitor.dados_empacota` (proof elided · prova elidida)

```lean
theorem dados_empacota (M : DecisorCompleto) (f : FormulaCrua) :
    ((empacota M f).filterMap id).map
        (readSymbol M.tm M.inputAlphabet.invFun (readOutM M)) =
      (codificaSoFormula f).map M.inputAlphabet.invFun := …
```

**abbrev** `Fronteira418.EscritaDoLeitor.maquinaDoLaco`

> O controlador do laço sobre a rodada `M`.

```lean
noncomputable abbrev maquinaDoLaco (M : DecisorCompleto) : FinTM2 :=
  machine M.tm Simbolo.sep M.inputAlphabet.invFun (readOutM M)
```

**def** `Fronteira418.EscritaDoLeitor.tempoDoLaco`

> O relógio do laço inteiro, carga incluída.

```lean
noncomputable def tempoDoLaco (M : DecisorCompleto) : Polynomial ℕ :=
  Polynomial.X + Polynomial.X + 1 + 1 + (loopBound M).comp (Polynomial.X + Polynomial.X)
```

**def** `Fronteira418.EscritaDoLeitor.corre`

> Carga, `nomesDaFita f` rodadas e parada, com o relógio.

```lean
noncomputable def corre (M : DecisorCompleto) (f : FormulaCrua) :
    StateTransition.EvalsToInTime (maquinaDoLaco M).step
      (initList (maquinaDoLaco M) (empacota M f))
      (some (haltList (maquinaDoLaco M)
        (List.map M.outputAlphabet.invFun
          (codificaEntrada ((passoParcial decideSAT)^[nomesDaFita f] (f, []))))))
      ((tempoDoLaco M).eval (empacota M f).length) := …
```

**theorem** `Fronteira418.EscritaDoLeitor.mapa_identidade` (proof elided · prova elidida)

> O alfabeto de entrada do laço é o próprio pacote.

```lean
theorem mapa_identidade (M : DecisorCompleto)
    (l : List (Option (Sum Simbolo (M.tm.Γ M.tm.k₁)))) :
    List.map (Equiv.refl ((maquinaDoLaco M).Γ (maquinaDoLaco M).k₀)).invFun l = l := …
```

**def** `Fronteira418.EscritaDoLeitor.laco`

> ★ O laço de `nomesDaFita f` rodadas é uma máquina polinomial.

```lean
noncomputable def laco (M : DecisorCompleto) :
    Turing.TM2ComputableInPolyTime (empacota M) codificaEntrada
      (fun f => (passoParcial decideSAT)^[nomesDaFita f] (f, [])) where
  tm := maquinaDoLaco M
  inputAlphabet := Equiv.refl ((maquinaDoLaco M).Γ (maquinaDoLaco M).k₀)
  outputAlphabet := M.outputAlphabet
  time := tempoDoLaco M
  outputsFun f := by
    erw [mapa_identidade M (empacota M f)]
    exact corre M f
```

**def** `Fronteira418.EscritaDoLeitor.trocaSaida`

> Troca a codificação da saída quando as palavras coincidem.

```lean
noncomputable def trocaSaida {α β β' Γ Δ : Type} {ea : α → List Γ} {eb : β → List Δ}
    {eb' : β' → List Δ} {f : α → β} {f' : α → β'}
    (C : Turing.TM2ComputableInPolyTime ea eb f) (h : ∀ a, eb (f a) = eb' (f' a)) :
    Turing.TM2ComputableInPolyTime ea eb' f' where
  tm := C.tm
  inputAlphabet := C.inputAlphabet
  outputAlphabet := C.outputAlphabet
  time := C.time
  outputsFun a := by
    rw [← h a]
    exact C.outputsFun a
```

**theorem** `Fronteira418.EscritaDoLeitor.os_bits_do_laco` (proof elided · prova elidida)

> A pilha de bits depois de `nomesDaFita f` rodadas, invertida, é o leitor do sentido.

```lean
theorem os_bits_do_laco (f : FormulaCrua) :
    (codificaBits ((passoParcial decideSAT)^[nomesDaFita f] (f, [])).2).reverse =
      codificaBits (leitorDoSentido f) := …
```

**theorem** `Fronteira418.EscritaDoLeitor.o_escritor_do_leitor` (proof elided · prova elidida)

> ★ Da rodada polinomial sai o escritor polinomial do leitor.

```lean
theorem o_escritor_do_leitor (M : DecisorCompleto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) := …
```

**theorem** `Fronteira418.EscritaDoLeitor.o_decisor_escreve_o_leitor` (proof elided · prova elidida)

> ★ O decisor polinomial escreve o leitor em prazo polinomial.

```lean
theorem o_decisor_escreve_o_leitor
    (D : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) := …
```

**theorem** `Fronteira418.EscritaDoLeitor.decidir_sse_escrever_o_leitor` (proof elided · prova elidida)

> ★★ Decidir ⇔ escrever o leitor.

```lean
theorem decidir_sse_escrever_o_leitor :
    AFronteira ↔
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) := …
```

**theorem** `Fronteira418.EscritaDoLeitor.a_escrita_sse_o_leitor_escrito` (proof elided · prova elidida)

> ★★ A escrita da Lagrangiana (`AEscrita`) ⇔ a máquina que escreve o leitor.

```lean
theorem a_escrita_sse_o_leitor_escrito :
    Nonempty QWEN.AEscrita ↔
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaBits leitorDoSentido) := …
```

### `TGLExt.Fronteira418.EusounadaCorrigida` · v419 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/EusounadaCorrigida.lean)

> # `Eusounada` corrigido: zero por atribuição e existência, sem unicidade

**lemma** `Fronteira418.custoElementar_mem` (proof elided · prova elidida)

> O custo elementar é zero ou um.

```lean
lemma custoElementar_mem {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (j : Fin m) (x : List Bool) : custoElementar clauses j x = 0 ∨ custoElementar clauses j x = 1 := …
```

**lemma** `Fronteira418.custoElementar_zero_iff` (proof elided · prova elidida)

> O custo real é zero exatamente quando a cláusula é verificada.

```lean
lemma custoElementar_zero_iff {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (j : Fin m) (x : List Bool) :
    custoElementar clauses j x = 0 ↔ verificaNaFita [clauses j] x = true := …
```

**theorem** `Fronteira418.lagrange_zero_iff_verifica` (proof elided · prova elidida)

> Se a soma é zero, todos os custos são zero; se todos são zero, a soma é zero.

```lean
theorem lagrange_zero_iff_verifica {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (x : List Bool) (lam : Fin m → ℝ) (hdom : ∀ j, 0 ≤ lam j) :
    lagrangeElementar clauses x lam = 0 ↔ verificaNaFita (List.ofFn clauses) x = true := …
```

**theorem** `Fronteira418.eusounada_existencial` (proof elided · prova elidida)

> Versão existencial correta do caso satisfatível.

```lean
theorem eusounada_existencial {m : ℕ} (clauses : Fin m → List (ℕ × Bool)) :
    satisfazivel (List.ofFn clauses) →
      ∃ x : List Bool, ∃ lam : Fin m → ℝ,
        KKTElementar clauses x lam ∧ lagrangeElementar clauses x lam = 0 := …
```

**theorem** `Fronteira418.decideSAT_de_lagrange_zero` (proof elided · prova elidida)

> O zero também produz `decideSAT = true`; não é necessária unicidade KKT.

```lean
theorem decideSAT_de_lagrange_zero {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (x : List Bool) (lam : Fin m → ℝ) (hdom : ∀ j, 0 ≤ lam j)
    (hz : lagrangeElementar clauses x lam = 0) : decideSAT (List.ofFn clauses) = true := …
```

**theorem** `Fronteira418.lagrange_zero_de_decideSAT` (proof elided · prova elidida)

> Em sentido inverso, SAT fornece uma solução KKT com zero.

```lean
theorem lagrange_zero_de_decideSAT {m : ℕ} (clauses : Fin m → List (ℕ × Bool))
    (hs : decideSAT (List.ofFn clauses) = true) :
    ∃ x : List Bool, ∃ lam : Fin m → ℝ,
      KKTElementar clauses x lam ∧ lagrangeElementar clauses x lam = 0 := …
```

### `TGLExt.Fronteira418.FiltrosDaResposta` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/FiltrosDaResposta.lean)

> # As duas projeções da resposta
>
> A fórmula não contém `um` nem `zero`. Dois laços locais bastam: remover esses
> símbolos devolve a fórmula; conservar somente eles devolve a resposta seguida
> da testemunha acumulada.

**def** `Fronteira418.emitSoFormula`

> Conserva os símbolos da fórmula e remove os bits.

```lean
def emitSoFormula (s : Simbolo) : List Simbolo :=
  if s == .um || s == .zero then [] else [s]
```

**def** `Fronteira418.emitSoBits`

> Conserva somente os bits.

```lean
def emitSoBits (s : Simbolo) : List Simbolo :=
  if s == .um || s == .zero then [s] else []
```

**def** `Fronteira418.corpoSoFormula`

> Corpo polinomial do filtro da fórmula.

```lean
def corpoSoFormula : LoopBody Simbolo Simbolo where
  emit := emitSoFormula
  cost _ := 1
  emit_length_le_cost := by intro s; cases s <;> simp [emitSoFormula]
```

**def** `Fronteira418.corpoSoBits`

> Corpo polinomial do filtro dos bits.

```lean
def corpoSoBits : LoopBody Simbolo Simbolo where
  emit := emitSoBits
  cost _ := 1
  emit_length_le_cost := by intro s; cases s <;> simp [emitSoBits]
```

**theorem** `Fronteira418.flatMap_soFormula_de_lista` (proof elided · prova elidida)

```lean
private theorem flatMap_soFormula_de_lista {l : List Simbolo}
    (h : ∀ s ∈ l, emitSoFormula s = [s]) : l.flatMap emitSoFormula = l := …
```

**theorem** `Fronteira418.flatMap_soBits_de_lista` (proof elided · prova elidida)

```lean
private theorem flatMap_soBits_de_lista {l : List Simbolo}
    (h : ∀ s ∈ l, emitSoBits s = []) : l.flatMap emitSoBits = [] := …
```

**theorem** `Fronteira418.emitSoFormula_de_nao_bit` (proof elided · prova elidida)

```lean
private theorem emitSoFormula_de_nao_bit {s : Simbolo}
    (hum : s ≠ Simbolo.um) (hz : s ≠ Simbolo.zero) : emitSoFormula s = [s] := …
```

**theorem** `Fronteira418.emitSoBits_de_nao_bit` (proof elided · prova elidida)

```lean
private theorem emitSoBits_de_nao_bit {s : Simbolo}
    (hum : s ≠ Simbolo.um) (hz : s ≠ Simbolo.zero) : emitSoBits s = [] := …
```

**theorem** `Fronteira418.um_nao_literal` (proof elided · prova elidida)

```lean
private theorem um_nao_literal (p : ℕ × Bool) : Simbolo.um ∉ codificaLiteral p := …
```

**theorem** `Fronteira418.zero_nao_literal` (proof elided · prova elidida)

```lean
private theorem zero_nao_literal (p : ℕ × Bool) : Simbolo.zero ∉ codificaLiteral p := …
```

**theorem** `Fronteira418.um_nao_clause` (proof elided · prova elidida)

```lean
private theorem um_nao_clause (C : List (ℕ × Bool)) : Simbolo.um ∉ codificaClausula C := …
```

**theorem** `Fronteira418.zero_nao_clause` (proof elided · prova elidida)

```lean
private theorem zero_nao_clause (C : List (ℕ × Bool)) : Simbolo.zero ∉ codificaClausula C := …
```

**theorem** `Fronteira418.um_nao_formula` (proof elided · prova elidida)

```lean
private theorem um_nao_formula (f : FormulaCrua) : Simbolo.um ∉ codificaFormula f := …
```

**theorem** `Fronteira418.zero_nao_formula` (proof elided · prova elidida)

```lean
private theorem zero_nao_formula (f : FormulaCrua) : Simbolo.zero ∉ codificaFormula f := …
```

**theorem** `Fronteira418.soFormula_formula` (proof elided · prova elidida)

```lean
private theorem soFormula_formula (f : FormulaCrua) :
    (codificaFormula f).flatMap emitSoFormula = codificaFormula f := …
```

**theorem** `Fronteira418.soBits_formula` (proof elided · prova elidida)

```lean
private theorem soBits_formula (f : FormulaCrua) :
    (codificaFormula f).flatMap emitSoBits = [] := …
```

**theorem** `Fronteira418.soFormula_bits` (proof elided · prova elidida)

```lean
private theorem soFormula_bits (bs : List Bool) :
    (codificaBits bs).flatMap emitSoFormula = [] := …
```

**theorem** `Fronteira418.soBits_bits` (proof elided · prova elidida)

```lean
private theorem soBits_bits (bs : List Bool) :
    (codificaBits bs).flatMap emitSoBits = codificaBits bs := …
```

**theorem** `Fronteira418.soFormula_entrada` (proof elided · prova elidida)

```lean
theorem soFormula_entrada (p : EstadoParcial) :
    (codificaEntrada p).flatMap emitSoFormula = codificaSoFormula p.1 := …
```

**theorem** `Fronteira418.soBits_entrada` (proof elided · prova elidida)

```lean
theorem soBits_entrada (p : EstadoParcial) :
    (codificaEntrada p).flatMap emitSoBits = codificaBits p.2 := …
```

**theorem** `Fronteira418.soFormula_resposta` (proof elided · prova elidida)

> O filtro da fórmula recupera exatamente a fórmula do estado.

```lean
theorem soFormula_resposta (p : RespostaParcial) :
    (codificaRespostaParcial p).flatMap emitSoFormula = codificaSoFormula p.2.1 := …
```

**theorem** `Fronteira418.soBits_resposta` (proof elided · prova elidida)

> O filtro dos bits recupera exatamente a resposta seguida da testemunha.

```lean
theorem soBits_resposta (p : RespostaParcial) :
    (codificaRespostaParcial p).flatMap emitSoBits = codificaBits (p.1 :: p.2.2) := …
```

**def** `Fronteira418.formulaDaResposta`

> A projeção polinomial da fórmula da resposta.

```lean
noncomputable def formulaDaResposta :
    Turing.TM2ComputableInPolyTime codificaRespostaParcial id
      (fun p => codificaSoFormula p.2.1) := by
  let B := boundedLoop_computableInPolyTime corpoSoFormula
  exact
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := fun p => by
        simpa only [corpoSoFormula, soFormula_resposta, id_eq] using
          B.outputsFun (codificaRespostaParcial p) }
```

**def** `Fronteira418.bitsDaResposta`

> A projeção polinomial da resposta seguida da testemunha.

```lean
noncomputable def bitsDaResposta :
    Turing.TM2ComputableInPolyTime codificaRespostaParcial id
      (fun p => codificaBits (p.1 :: p.2.2)) := by
  let B := boundedLoop_computableInPolyTime corpoSoBits
  exact
    { tm := B.tm
      inputAlphabet := B.inputAlphabet
      outputAlphabet := B.outputAlphabet
      time := B.time
      outputsFun := fun p => by
        simpa only [corpoSoBits, soBits_resposta, id_eq] using
          B.outputsFun (codificaRespostaParcial p) }
```

