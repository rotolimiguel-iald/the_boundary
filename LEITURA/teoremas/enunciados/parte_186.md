<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 186 of 224 · parte 186 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_185.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_187.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AJanelaNaOrdemLida` · v421 · 50 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AJanelaNaOrdemLida.lean)

> # A janela na ordem lida: os blocos que se sobrepõem
>
> Continuação de `OsBlocosNaOrdemLida`. Lá a cota 2ʷ vale para blocos de letras disjuntas, e a
> prova conta o tamanho da árvore da eliminação. Aqui as cláusulas podem partilhar letras: basta
> que cada cláusula caiba numa janela de w letras seguidas da ordem lida da fita
> (`JanelaNaOrdemLida w`), e as janelas podem se sobrepor. A prova conta os nós distintos
> (`subDags`), que é o que a tabela do decisor guarda.
>
> * `tabela_limpa_le_subDags`, `tabela_iteraPulando_subDags`: a tabela do decisor que pula não passa
>   do número de nós distintos da eliminação canônica do DAG ao longo da mesma lista.
> * `canon_restringeLista_eliminaListaCanonica`: restringir letras de fora comuta com eliminar.
> * ★ `cobertura`: todo nó da eliminação de P é a eliminação de um prefixo de P aplicada a uma
>   restrição do resto de P pela palavra x, ou um nó de uma restrição de P inteira.
> * `falso_fora_da_boa`, `igual_na_boa`: restringir Q no DAG da fórmula dá falso quando alguma
>   cláusula inteira em Q cai; senão o resultado só depende das letras de Q que partilham cláusula
>   com letras de fora de Q (a borda).
> * `imagem_le` (por `card_imagem_le`): então cada fatia tem no máximo 2^|borda| + 1 nós distintos.
> * `borda_da_janela`: na janela de largura w, a borda de um trecho da ordem lida tem até 2w letras.
> * ★ `tabela_na_janela`: em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela do
>   decisor que pula fica em (2^(2w) + 1)·(2·tamanho do DAG + 1).
> * ★ `cota_polinomial_na_janela w`: para cada w fixo, na classe da janela, a tabela do decisor que
>   pula tem cota polinomial (linear) no tamanho da fita, em todos os prefixos da ordem lida.
> * ★ `os_blocos_sao_janelas`: a classe dos blocos de largura w está dentro da classe da janela w.
>
> Leitura: para cada w fixo, a tabela do decisor na ordem lida fica polinomial (linear) no tamanho
> da fita em toda fórmula cujas cláusulas cabem em janelas de w letras seguidas da ordem lida da fita,
> partilhando letras à vontade (cadeias, faixas). A cota cresce como 4ʷ com a largura; o tempo do decisor em
> passos de uma máquina de fita não está aqui [OPEN], e `AFronteira` em toda fórmula segue [OPEN].

**theorem** `TGLExt.AJanelaNaOrdemLida.tabela_limpa_le_subDags` (proof elided · prova elidida)

> Um estado limpo de d, sem repetição, não tem mais registros que os nós distintos de d.

```lean
theorem tabela_limpa_le_subDags {A : EstadoPendente n} (hv : ValidaID A.tabela)
    (hn : A.tabela.Nodup) {d : Dag n} (hA : LimpoEm A hv d) :
    A.tabela.length ≤ (subDags d).length := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.tabela_iteraPulando_subDags` (proof elided · prova elidida)

> Ao longo do decisor que pula, a tabela de um estado limpo e sem repetição num DAG canônico
> fica no número de nós distintos da eliminação canônica desse DAG.

```lean
theorem tabela_iteraPulando_subDags (vs : List (Fin n)) : ∀ (S : EstadoValido n) (T : Dag n),
    canon T = T → S.estado.tabela.Nodup → LimpoEm S.estado S.valida T →
      (iteraPulando vs S).estado.tabela.length ≤
        (subDags (eliminaListaCanonica vs T)).length := …
```

**def** `TGLExt.AJanelaNaOrdemLida.restringeLista`

> Restringe as letras de Q pelos valores da palavra x.

```lean
def restringeLista (x : Fin n → Bool) : List (Fin n) → Dag n → Dag n
  | [], d => d
  | v :: Q, d => restringe v (x v) (restringeLista x Q d)
```

**theorem** `TGLExt.AJanelaNaOrdemLida.restringeLista_verdadeiro` (proof elided · prova elidida)

```lean
theorem restringeLista_verdadeiro (x : Fin n → Bool) (Q : List (Fin n)) :
    restringeLista x Q (Dag.verdadeiro : Dag n) = .verdadeiro := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.restringeLista_e` (proof elided · prova elidida)

```lean
theorem restringeLista_e (x : Fin n → Bool) (Q : List (Fin n)) (a b : Dag n) :
    restringeLista x Q (Dag.e a b) = .e (restringeLista x Q a) (restringeLista x Q b) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.restringeLista_update` (proof elided · prova elidida)

```lean
theorem restringeLista_update (x : Fin n → Bool) (v : Fin n) (b : Bool) (d : Dag n) :
    ∀ Q : List (Fin n), v ∉ Q →
      restringeLista (Function.update x v b) Q d = restringeLista x Q d := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.temFolha_restringeLista` (proof elided · prova elidida)

```lean
theorem temFolha_restringeLista (u : Fin n) (x : Fin n → Bool) :
    ∀ (Q : List (Fin n)) (d : Dag n), TemFolha u (restringeLista x Q d) →
      TemFolha u d ∧ u ∉ Q := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.restringeLista_congr` (proof elided · prova elidida)

```lean
theorem restringeLista_congr (x y : Fin n → Bool) (d : Dag n) :
    ∀ Q : List (Fin n), (∀ v ∈ Q, TemFolha v d → x v = y v) →
      restringeLista x Q d = restringeLista y Q d := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.avalia_restringeLista` (proof elided · prova elidida)

```lean
theorem avalia_restringeLista (x : Fin n → Bool) (d : Dag n) :
    ∀ (Q : List (Fin n)) (z : Fin n → Bool),
      avalia z (restringeLista x Q d) = avalia (fun v => if v ∈ Q then x v else z v) d := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.tamanho_restringeLista` (proof elided · prova elidida)

```lean
theorem tamanho_restringeLista (x : Fin n → Bool) (d : Dag n) :
    ∀ Q : List (Fin n), tamanho (restringeLista x Q d) ≤ tamanho d := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.restringe_comuta` (proof elided · prova elidida)

```lean
theorem restringe_comuta (u v : Fin n) (huv : u ≠ v) (b c : Bool) (d : Dag n) :
    restringe u b (restringe v c d) = restringe v c (restringe u b d) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.canon_restringe_eliminaCanon` (proof elided · prova elidida)

```lean
theorem canon_restringe_eliminaCanon (u v : Fin n) (huv : u ≠ v) (b : Bool) (d : Dag n) :
    canon (restringe u b (eliminaCanon v d)) = eliminaCanon v (canon (restringe u b d)) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.canon_restringe_eliminaListaCanonica` (proof elided · prova elidida)

```lean
theorem canon_restringe_eliminaListaCanonica (u : Fin n) (b : Bool) :
    ∀ (P : List (Fin n)) (d : Dag n), u ∉ P →
      canon (restringe u b (eliminaListaCanonica P d)) =
        eliminaListaCanonica P (canon (restringe u b d)) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.canon_eliminaListaCanonica` (proof elided · prova elidida)

```lean
theorem canon_eliminaListaCanonica (P : List (Fin n)) :
    ∀ d : Dag n, canon d = d → canon (eliminaListaCanonica P d) = eliminaListaCanonica P d := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.canon_restringeLista_canon` (proof elided · prova elidida)

```lean
theorem canon_restringeLista_canon (x : Fin n → Bool) (d : Dag n) :
    ∀ Q : List (Fin n), canon (restringeLista x Q (canon d)) = canon (restringeLista x Q d) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.canon_restringeLista_eliminaListaCanonica` (proof elided · prova elidida)

```lean
theorem canon_restringeLista_eliminaListaCanonica (x : Fin n → Bool) (P : List (Fin n))
    (d : Dag n) (hc : canon d = d) :
    ∀ Q : List (Fin n), (∀ u ∈ Q, u ∉ P) →
      canon (restringeLista x Q (eliminaListaCanonica P d)) =
        eliminaListaCanonica P (canon (restringeLista x Q d)) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.canon_restringeLista_eliminaCanon` (proof elided · prova elidida)

```lean
theorem canon_restringeLista_eliminaCanon (x : Fin n → Bool) (v : Fin n) (d : Dag n)
    (hc : canon d = d) (Q : List (Fin n)) (hv : v ∉ Q) :
    canon (restringeLista x Q (eliminaCanon v d)) =
      eliminaCanon v (canon (restringeLista x Q d)) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.subDags_ouCanon` (proof elided · prova elidida)

```lean
theorem subDags_ouCanon (a b t : Dag n) (h : t ∈ subDags (ouCanon a b)) :
    t = ouCanon a b ∨ t ∈ subDags a ∨ t ∈ subDags b := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.cobertura` (proof elided · prova elidida)

> ★ A cobertura: com P sem repetição, num DAG canônico, todo nó da eliminação canônica de P é a
> eliminação de um prefixo de P aplicada a uma restrição do resto de P, ou um nó de uma restrição
> de P inteira.

```lean
theorem cobertura : ∀ (P : List (Fin n)), P.Nodup → ∀ (d : Dag n), canon d = d →
    ∀ t ∈ subDags (eliminaListaCanonica P d),
      (∃ j, j ≤ P.length ∧ ∃ x : Fin n → Bool,
          t = eliminaListaCanonica (P.take j) (canon (restringeLista x (P.drop j) d))) ∨
        ∃ x : Fin n → Bool, t ∈ subDags (canon (restringeLista x P d)) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.subDags_length_le_tamanho` (proof elided · prova elidida)

```lean
theorem subDags_length_le_tamanho (d : Dag n) : (subDags d).length ≤ tamanho d := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.card_biUnion_le_mul` (proof elided · prova elidida)

```lean
theorem card_biUnion_le_mul {α β : Type} [DecidableEq β] (s : Finset α) (t : α → Finset β)
    (K : ℕ) (h : ∀ a ∈ s, (t a).card ≤ K) : (s.biUnion t).card ≤ s.card * K := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.subDags_eliminacao_le` (proof elided · prova elidida)

> Com P sem repetição, num DAG canônico, se cada fatia de restrições tem no máximo K nós
> distintos, a eliminação de P tem no máximo (|P| + 1)·K + K·tamanho nós distintos.

```lean
theorem subDags_eliminacao_le (P : List (Fin n)) (hP : P.Nodup) (d : Dag n) (hc : canon d = d)
    (K : ℕ) (hK : ∀ j, j ≤ P.length →
      (Finset.univ.image fun x : Fin n → Bool =>
        eliminaListaCanonica (P.take j) (canon (restringeLista x (P.drop j) d))).card ≤ K) :
    (subDags (eliminaListaCanonica P d)).length ≤ (P.length + 1) * K + K * tamanho d := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.card_imagem_le` (proof elided · prova elidida)

> Uma família de valores com um valor fixo fora de G e que, em G, só depende das letras de B,
> tem no máximo 2^|B| + 1 valores.

```lean
theorem card_imagem_le {β : Type} [DecidableEq β] (φ : (Fin n → Bool) → β) (c : β)
    (G : (Fin n → Bool) → Prop) (B : List (Fin n))
    (h1 : ∀ x, ¬ G x → φ x = c)
    (h2 : ∀ x y, G x → G y → (∀ v ∈ B, x v = y v) → φ x = φ y) :
    (Finset.univ.image φ).card ≤ 2 ^ B.length + 1 := …
```

**def** `TGLExt.AJanelaNaOrdemLida.BoaEm`

> A palavra x satisfaz toda cláusula que tem todas as letras em Q.

```lean
def BoaEm (Q : List (Fin n)) (f : CNF n) (x : Fin n → Bool) : Prop :=
  ∀ C ∈ f, (∀ l ∈ C, l.var ∈ Q) → satisfeita C x = true
```

**theorem** `TGLExt.AJanelaNaOrdemLida.boaEm_cauda` (proof elided · prova elidida)

```lean
theorem boaEm_cauda {Q : List (Fin n)} {C : Clausula n} {f : CNF n} {x : Fin n → Bool}
    (h : BoaEm Q (C :: f) x) : BoaEm Q f x := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.sem_folha_cheia` (proof elided · prova elidida)

```lean
theorem sem_folha_cheia (x : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) (u : Fin n) :
    ¬ TemFolha u (canon (restringeLista x Q (dagClausula C))) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.avalia_cheia` (proof elided · prova elidida)

```lean
theorem avalia_cheia (x z : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) :
    avalia z (canon (restringeLista x Q (dagClausula C))) = satisfeita C x := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.cheia_verdadeira` (proof elided · prova elidida)

```lean
theorem cheia_verdadeira (x : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) (hs : satisfeita C x = true) :
    canon (restringeLista x Q (dagClausula C)) = .verdadeiro := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.cheia_falsa` (proof elided · prova elidida)

```lean
theorem cheia_falsa (x : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) (hs : satisfeita C x = false) :
    canon (restringeLista x Q (dagClausula C)) = .falso := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.falso_fora_da_boa` (proof elided · prova elidida)

> Fora das palavras boas, restringir Q no DAG da fórmula dá falso.

```lean
theorem falso_fora_da_boa (Q : List (Fin n)) (x : Fin n → Bool) :
    ∀ f : CNF n, ¬ BoaEm Q f x → canon (restringeLista x Q (dagFormula f)) = .falso := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.igual_na_boa` (proof elided · prova elidida)

> Nas palavras boas, restringir Q no DAG da fórmula só depende das letras de Q que partilham
> cláusula com letras de fora de Q.

```lean
theorem igual_na_boa (Q : List (Fin n)) (x y : Fin n → Bool) :
    ∀ f : CNF n, BoaEm Q f x → BoaEm Q f y →
      (∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ Q) → ∀ l ∈ C, l.var ∈ Q → x l.var = y l.var) →
        canon (restringeLista x Q (dagFormula f)) = canon (restringeLista y Q (dagFormula f)) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.imagem_le` (proof elided · prova elidida)

> Cada fatia de restrições do DAG da fórmula tem no máximo 2^|B| + 1 nós distintos, quando B
> contém a borda de Q.

```lean
theorem imagem_le (f : CNF n) (Pj Q B : List (Fin n))
    (hB : ∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ Q) → ∀ l ∈ C, l.var ∈ Q → l.var ∈ B) :
    (Finset.univ.image fun x : Fin n → Bool =>
      eliminaListaCanonica Pj (canon (restringeLista x Q (canon (dagFormula f))))).card ≤
        2 ^ B.length + 1 := …
```

**def** `TGLExt.AJanelaNaOrdemLida.posicao`

> A posição de uma letra numa lista: o índice da primeira ocorrência.

```lean
def posicao (v : Fin n) : List (Fin n) → ℕ
  | [] => 0
  | a :: L => if a = v then 0 else posicao v L + 1
```

**theorem** `TGLExt.AJanelaNaOrdemLida.posicao_cons_self` (proof elided · prova elidida)

```lean
theorem posicao_cons_self (v : Fin n) (L : List (Fin n)) : posicao v (v :: L) = 0 := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.posicao_cons_ne` (proof elided · prova elidida)

```lean
theorem posicao_cons_ne (u v : Fin n) (L : List (Fin n)) (h : u ≠ v) :
    posicao v (u :: L) = posicao v L + 1 := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.mem_take_iff` (proof elided · prova elidida)

```lean
theorem mem_take_iff (v : Fin n) : ∀ (L : List (Fin n)) (b : ℕ),
    v ∈ L.take b ↔ v ∈ L ∧ posicao v L < b := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.mem_take_drop` (proof elided · prova elidida)

> Numa lista sem repetição, o trecho das posições [a, b) é lido pela posição.

```lean
theorem mem_take_drop (v : Fin n) : ∀ (L : List (Fin n)), L.Nodup → ∀ (a b : ℕ),
    v ∈ (L.take b).drop a ↔ v ∈ L ∧ a ≤ posicao v L ∧ posicao v L < b := …
```

**def** `TGLExt.AJanelaNaOrdemLida.JanelaNaOrdemLida`

> Toda cláusula cabe numa janela de w letras seguidas da ordem lida (as janelas podem se
> sobrepor).

```lean
def JanelaNaOrdemLida (w : ℕ) (f : CNF n) : Prop :=
  ∀ C ∈ f, ∃ i, ∀ l ∈ C, l.var ∈ ((ordemLida f).take (i + w)).drop i
```

**theorem** `TGLExt.AJanelaNaOrdemLida.borda_da_janela` (proof elided · prova elidida)

> A borda do trecho [j, m) da ordem lida, na janela w, está nas w primeiras e nas w últimas
> posições do trecho.

```lean
theorem borda_da_janela (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m j : ℕ) :
    ∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ ((ordemLida f).take m).drop j) → ∀ l ∈ C,
      l.var ∈ ((ordemLida f).take m).drop j →
        l.var ∈ ((ordemLida f).take (j + w)).drop j ++ ((ordemLida f).take m).drop (m - w) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.length_primeiraOcorrencia_le` (proof elided · prova elidida)

```lean
theorem length_primeiraOcorrencia_le :
    ∀ l : List (Fin n), (primeiraOcorrencia l).length ≤ l.length
  | [] => le_rfl
  | v :: l => by
      have h1 := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.length_le_tamanho_clausula` (proof elided · prova elidida)

```lean
theorem length_le_tamanho_clausula : ∀ C : Clausula n, C.length ≤ tamanho (dagClausula C)
  | [] => Nat.zero_le _
  | l :: C => by
      have h := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.length_letras_le_tamanho` (proof elided · prova elidida)

```lean
theorem length_letras_le_tamanho :
    ∀ f : CNF n, (letrasDaFormula f).length ≤ tamanho (dagFormula f)
  | [] => Nat.zero_le _
  | C :: f => by
      have h1 := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.tabela_na_janela` (proof elided · prova elidida)

> ★ Em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela do decisor que pula
> fica em (2^(2w) + 1)·(2·tamanho do DAG + 1).

```lean
theorem tabela_na_janela (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m : ℕ) :
    (iteraPulando ((ordemLida f).take m)
      (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        (2 ^ (2 * w) + 1) * (2 * tamanho (dagFormula f) + 1) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.posicao_lt_length` (proof elided · prova elidida)

```lean
theorem posicao_lt_length (v : Fin n) : ∀ L : List (Fin n), v ∈ L → posicao v L < L.length := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.posicao_append_of_mem` (proof elided · prova elidida)

```lean
theorem posicao_append_of_mem (v : Fin n) (L2 : List (Fin n)) :
    ∀ L1 : List (Fin n), v ∈ L1 → posicao v (L1 ++ L2) = posicao v L1 := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.posicao_append_of_not_mem` (proof elided · prova elidida)

```lean
theorem posicao_append_of_not_mem (v : Fin n) (L2 : List (Fin n)) :
    ∀ L1 : List (Fin n), v ∉ L1 → posicao v (L1 ++ L2) = L1.length + posicao v L2 := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.janela_dos_blocos` (proof elided · prova elidida)

```lean
theorem janela_dos_blocos (w : ℕ) : ∀ bs : List (CNF n), BlocosDisjuntos bs →
    (∀ B ∈ bs, (ordemLida B).length ≤ w) → ∀ C ∈ bs.flatten,
      ∃ i, ∀ l ∈ C, l.var ∈ ((bs.flatMap ordemLida).take (i + w)).drop i := …
```

**def** `TGLExt.AJanelaNaOrdemLida.ClasseDaJanela`

> A classe das fórmulas cujas cláusulas cabem, cada uma, numa janela de w letras seguidas da
> ordem lida da fita (as janelas podem se sobrepor).

```lean
def ClasseDaJanela (w : ℕ) (f : FormulaCrua) : Prop := JanelaNaOrdemLida w (paraCNF f)
```

**theorem** `TGLExt.AJanelaNaOrdemLida.cota_polinomial_na_janela` (proof elided · prova elidida)

> ★ Para cada largura w fixa, na classe da janela, a tabela do decisor que pula tem cota
> polinomial (linear) no tamanho da fita, em todos os prefixos da ordem lida.

```lean
theorem cota_polinomial_na_janela (w : ℕ) : CotaPolinomialPulando (ClasseDaJanela w) := …
```

**theorem** `TGLExt.AJanelaNaOrdemLida.os_blocos_sao_janelas` (proof elided · prova elidida)

> ★ A classe dos blocos de largura w está dentro da classe da janela w: a cota polinomial
> da janela vale também na classe dos blocos disjuntos.

```lean
theorem os_blocos_sao_janelas (w : ℕ) (f : FormulaCrua) (hf : ClasseDosBlocos w f) :
    ClasseDaJanela w f := …
```

### `TGLExt.ALagrangianaCompletaEmH4` · v421 · 52 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALagrangianaCompletaEmH4.lean)

> # A Lagrangiana lisa completa da TGL em H4
>
> Leitura [INPUT]: que esta densidade é a Lagrangiana da teoria é entrada; os teoremas são sobre a
> função assim montada. As constantes e os operadores (`κ`, `betatgl`, as massas, `O`, `K`, as
> matrizes de Dirac, `V`) são campos livres de uma estrutura, e os valores dos campos e das suas
> derivadas num ponto são variáveis independentes. Com `Ψ` em H4 = ℂ² ⊗ ℂ², moldura inversa `e` e
> assinatura `(−,+,+,+)`:
>
> `ℒ = ℒ_matéria + ℒ_campo + ℒ_grav + ℒ_modular`
>
> * `LMateria = ψ̄(iγ^μD_μ − m)ψ − ¼F² − ½|Dφ|² − V(φ)`
> * `LCampo = −¼Φ² − g^{μν}Re⟨∇_μΨ, ∇_νΨ⟩ − m_Ψ²|Ψ|² − betatgl·⟨Ψ, KΨ⟩`
> * `LGrav = (1/(2κ²) − (1/6)·⟨Ψ, OΨ⟩)·R`
> * `LModular = ℒ_ΛCDM·betatgl·(1+w)²/√((1+w)² + 4·betatgl²)`
> * e a radicalização `g = √|ℒ_φ|` com o piso: `geometria = (ℒ_φᴴℒ_φ + betatgl²·1)^{1/4}`, em que
>   `ℒ_φ = −(m_Ψ²·1 + (R/6)·O + betatgl·K)` é o operador que a Lagrangiana do campo lê em `Ψ`.
>   Ela é função da Lagrangiana, não uma parcela dela.
>
> Teoremas:
> * ★★★★ `as_quatro_propriedades`: para `betatgl > 0`, o termo modular é real-analítico, vale `0`,
>   tem derivada `0` e curvatura `1/betatgl` em `w = −1`, e para `w ≠ −1` dista de `|1+w|` no
>   máximo `2·betatgl²/|1+w|`.
>   ★★★ `o_piso_sai_da_curvatura`: na família `(1+w)²/√((1+w)²+s²)`, com `s > 0`, a curvatura em
>   `w = −1` é `1/betatgl` se e só se `s = 2·betatgl`. Leitura [INPUT]: a família e a curvatura
>   pedida são entradas.
> * ★★★★ `a_lagrangiana_completa_e_lisa`, ★★★ `a_densidade_completa_e_lisa`, ★★★★ `a_geometria_e_lisa`.
> * ★★★★ `o_coeficiente_de_ricci` (com `|Ψ| = 1` e `‖O‖ < 3/κ²`), ★★★ `o_coeficiente_sem_normalizar`
>   (enquanto `‖O‖·|Ψ|² < 3/κ²`).
> * ★★★★ `a_distancia_a_bruta`: a lisa difere da bruta por no máximo `|ℒ_ΛCDM|·betatgl²`.
> * ★★★ `em_de_sitter_puro`, `o_calibre`, `a_mesma_assinatura`; ★★★★ `a_lagrangiana_da_TGL_em_H4`.
>
> PAREDES: `a_bruta_tem_ponta`; `com_gradiente_a_tensao_some` (se `∂_μΨ_ν` é simétrico em `μ` e `ν`,
> como quando `Ψ_ν` é um gradiente, `Φ = 0`); o corte `‖O‖ < 3/κ²` é hipótese
> (`H4_nao_da_o_corte`).
>
> `R` entra como campo próprio: a sua expressão pela métrica e a variação em `g_{μν}` não são tipadas
> aqui. `AFronteira` não é tocada. Sem sorry, sem axiom.

**def** `TGLExt.ALagrangianaCompletaEmH4.modular`

> `(1+w)²/√((1+w)² + (2·betatgl)²)`.

```lean
noncomputable def modular (betatgl w : ℝ) : ℝ := psi (2 * betatgl) w
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_distancia_ao_modulo` (proof elided · prova elidida)

```lean
theorem a_distancia_ao_modulo {betatgl : ℝ} (hb : 0 < betatgl) (w : ℝ) :
    0 ≤ |1 + w| - modular betatgl w ∧ |1 + w| - modular betatgl w ≤ betatgl ∧
      |1 + w| * (|1 + w| - modular betatgl w) ≤ 2 * betatgl ^ 2 := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.as_quatro_propriedades` (proof elided · prova elidida)

> ★★★★ AS QUATRO PROPRIEDADES JUNTAS: para `betatgl > 0`, real-analítica; valor `0`, derivada
>     `0` e curvatura `1/betatgl` em `w = −1`; e para `w ≠ −1` dista de `|1+w|` no máximo
>     `2·betatgl²/|1+w|`.

```lean
theorem as_quatro_propriedades {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (modular betatgl) ∧ modular betatgl (-1) = 0 ∧
      deriv (modular betatgl) (-1) = 0 ∧ deriv (deriv (modular betatgl)) (-1) = 1 / betatgl ∧
      ∀ w, w ≠ -1 → |(|1 + w| - modular betatgl w)| ≤ 2 * betatgl ^ 2 / |1 + w| := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.o_piso_sai_da_curvatura` (proof elided · prova elidida)

> ★★★ NA FAMÍLIA `(1+w)²/√((1+w)²+s²)`, com `betatgl > 0` e `s > 0`, a curvatura em `w = −1` é
>     `1/betatgl` se e só se `s = 2·betatgl`.

```lean
theorem o_piso_sai_da_curvatura {betatgl s : ℝ} (hb : 0 < betatgl) (hs : 0 < s) :
    deriv (deriv (psi s)) (-1) = 1 / betatgl ↔ s = 2 * betatgl := …
```

**abbrev** `TGLExt.ALagrangianaCompletaEmH4.H4`

> Os índices do espaço de Hilbert do Psibit.

```lean
abbrev H4 : Type := Bool × Bool
```

**def** `TGLExt.ALagrangianaCompletaEmH4.eta`

> A métrica de Minkowski `(−, +, +, +)`.

```lean
def eta : Matrix (Fin 4) (Fin 4) ℝ := diagonal ![-1, 1, 1, 1]
```

**structure** `TGLExt.ALagrangianaCompletaEmH4.Campos`

> Os valores dos campos e das suas derivadas num ponto do espaço-tempo. `N` é o número de
>     componentes do campo de calibre e `d` o do escalar de Higgs.

```lean
structure Campos (N d : ℕ) where
  /-- a moldura inversa `e^μ_a` -/
  e : Matrix (Fin 4) (Fin 4) ℝ
  /-- o escalar de Ricci -/
  R : ℝ
  /-- `ℒ_ΛCDM` -/
  lcdm : ℝ
  /-- a equação de estado efetiva `w` -/
  w : ℝ
  /-- o campo de fronteira `Ψ`, em H4 -/
  Psi : H4 → ℂ
  /-- `∇_μ Ψ` -/
  dPsi : Fin 4 → H4 → ℂ
  /-- `∂_μ Ψ_ν`, do potencial luminodinâmico -/
  A : Fin 4 → Fin 4 → ℝ
  /-- o espinor da matéria -/
  chi : Fin 4 → ℂ
  /-- `D_μ` do espinor -/
  dchi : Fin 4 → Fin 4 → ℂ
  /-- a curvatura do campo de calibre -/
  F : Fin N → Fin 4 → Fin 4 → ℝ
  /-- o escalar de Higgs -/
  h : Fin d → ℝ
  /-- `D_μ` do Higgs -/
  dh : Fin 4 → Fin d → ℝ
```

**structure** `TGLExt.ALagrangianaCompletaEmH4.Acao`

> As constantes e os operadores fixos da ação.

```lean
structure Acao (d : ℕ) where
  /-- a constante gravitacional, `κ² = 8πG` -/
  kappa : ℝ
  /-- o acoplamento da TGL -/
  betatgl : ℝ
  /-- a massa do campo de fronteira -/
  mPsi : ℝ
  /-- a massa do espinor -/
  mchi : ℝ
  /-- o operador limitado que lê `|Ψ|²` -/
  O : Matrix H4 H4 ℂ
  /-- o gerador modular da fronteira -/
  K : Matrix H4 H4 ℂ
  /-- as matrizes de Dirac -/
  gam : Fin 4 → Matrix (Fin 4) (Fin 4) ℂ
  /-- a matriz do conjugado de Dirac -/
  gam0 : Matrix (Fin 4) (Fin 4) ℂ
  /-- o potencial do Higgs -/
  V : (Fin d → ℝ) → ℝ
```

**def** `TGLExt.ALagrangianaCompletaEmH4.gInv`

> A métrica inversa `g^{μν} = e^μ_a η^{ab} e^ν_b`.

```lean
def gInv (q : Campos N d) (μ ν : Fin 4) : ℝ := ∑ a, q.e μ a * eta a a * q.e ν a
```

**def** `TGLExt.ALagrangianaCompletaEmH4.raizG`

> `√−g = 1/|det e|`.

```lean
noncomputable def raizG (q : Campos N d) : ℝ := |q.e.det|⁻¹
```

**def** `TGLExt.ALagrangianaCompletaEmH4.prod`

> `Re⟨u, v⟩` em H4.

```lean
def prod (u v : H4 → ℂ) : ℝ := ∑ i, (star (u i) * v i).re
```

**def** `TGLExt.ALagrangianaCompletaEmH4.media`

> `Re⟨u, M u⟩`.

```lean
def media (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) : ℝ := prod u (M *ᵥ u)
```

**def** `TGLExt.ALagrangianaCompletaEmH4.Phi`

> `Φ_{μν} = ∂_μΨ_ν − ∂_νΨ_μ`.

```lean
def Phi (q : Campos N d) (μ ν : Fin 4) : ℝ := q.A μ ν - q.A ν μ
```

**def** `TGLExt.ALagrangianaCompletaEmH4.quadrado`

> `T_{μν} T^{μν}`.

```lean
def quadrado (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) : ℝ :=
  ∑ μ, ∑ ν, ∑ μ', ∑ ν', gInv q μ μ' * gInv q ν ν' * T μ ν * T μ' ν'
```

**def** `TGLExt.ALagrangianaCompletaEmH4.LMateria`

> `ψ̄(iγ^μ D_μ − m)ψ − ¼F² − ½|Dφ|² − V(φ)`.

```lean
noncomputable def LMateria (a : Acao d) (q : Campos N d) : ℝ :=
  (star q.chi ⬝ᵥ (a.gam0 *ᵥ
      (∑ μ, ∑ b, ((q.e μ b : ℝ) : ℂ) • (Complex.I • (a.gam b *ᵥ q.dchi μ))
        - ((a.mchi : ℝ) : ℂ) • q.chi))).re
    - 1 / 4 * ∑ c, quadrado q (q.F c)
    - 1 / 2 * ∑ μ, ∑ ν, gInv q μ ν * ∑ j, q.dh μ j * q.dh ν j - a.V q.h
```

**def** `TGLExt.ALagrangianaCompletaEmH4.LCampo`

> `−¼Φ² − g^{μν}Re⟨∇_μΨ, ∇_νΨ⟩ − m²|Ψ|² − betatgl·⟨Ψ, KΨ⟩`.

```lean
noncomputable def LCampo (a : Acao d) (q : Campos N d) : ℝ :=
  -(1 / 4) * quadrado q (Phi q) - ∑ μ, ∑ ν, gInv q μ ν * prod (q.dPsi μ) (q.dPsi ν)
    - a.mPsi ^ 2 * prod q.Psi q.Psi - a.betatgl * media a.K q.Psi
```

**def** `TGLExt.ALagrangianaCompletaEmH4.LGrav`

> `R/(2κ²) − (1/6)·R·⟨Ψ, OΨ⟩`.

```lean
noncomputable def LGrav (a : Acao d) (q : Campos N d) : ℝ :=
  (1 / (2 * a.kappa ^ 2) - 1 / 6 * media a.O q.Psi) * q.R
```

**def** `TGLExt.ALagrangianaCompletaEmH4.LModular`

> `ℒ_ΛCDM·betatgl·|1+w|`, com o módulo suavizado.

```lean
noncomputable def LModular (a : Acao d) (q : Campos N d) : ℝ :=
  q.lcdm * a.betatgl * modular a.betatgl q.w
```

**def** `TGLExt.ALagrangianaCompletaEmH4.lagrangiana`

> A LAGRANGIANA LISA COMPLETA EM H4.

```lean
noncomputable def lagrangiana (a : Acao d) (q : Campos N d) : ℝ :=
  LMateria a q + LCampo a q + LGrav a q + LModular a q
```

**def** `TGLExt.ALagrangianaCompletaEmH4.densidade`

> A densidade `√−g·ℒ`.

```lean
noncomputable def densidade (a : Acao d) (q : Campos N d) : ℝ := raizG q * lagrangiana a q
```

**def** `TGLExt.ALagrangianaCompletaEmH4.operadorDoCampo`

> O operador da Lagrangiana do campo em H4: `ℒ_φ = −(m²·1 + (R/6)·O + betatgl·K)`.

```lean
noncomputable def operadorDoCampo (a : Acao d) (q : Campos N d) : Matrix H4 H4 ℂ :=
  -(((a.mPsi ^ 2 : ℝ) : ℂ) • (1 : Matrix H4 H4 ℂ) + ((q.R / 6 : ℝ) : ℂ) • a.O
    + ((a.betatgl : ℝ) : ℂ) • a.K)
```

**def** `TGLExt.ALagrangianaCompletaEmH4.geometria`

> A radicalização `g = √|ℒ_φ|` com o piso: `(ℒ_φᴴℒ_φ + betatgl²·1)^{1/4}`.

```lean
noncomputable def geometria (a : Acao d) (q : Campos N d) : Matrix H4 H4 ℂ :=
  radicalizacao a.betatgl (operadorDoCampo a q)
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.o_operador_e_a_parte_lida` (proof elided · prova elidida)

> ★★ O operador é a parte da Lagrangiana que se lê em `Ψ`:
>     `⟨Ψ, ℒ_φ Ψ⟩ = −m²|Ψ|² − (R/6)⟨Ψ, OΨ⟩ − betatgl·⟨Ψ, KΨ⟩`.

```lean
theorem o_operador_e_a_parte_lida (a : Acao d) (q : Campos N d) :
    media (operadorDoCampo a q) q.Psi
      = -(a.mPsi ^ 2 * prod q.Psi q.Psi) - q.R / 6 * media a.O q.Psi
        - a.betatgl * media a.K q.Psi := …
```

**structure** `TGLExt.ALagrangianaCompletaEmH4.Liso`

> Campos `C^n` ao longo de `E`.

```lean
structure Liso {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (n : WithTop ℕ∞)
    (q : E → Campos N d) : Prop where
  e : ∀ i j, ContDiff ℝ n fun x => (q x).e i j
  R : ContDiff ℝ n fun x => (q x).R
  lcdm : ContDiff ℝ n fun x => (q x).lcdm
  w : ContDiff ℝ n fun x => (q x).w
  Psi : ∀ i, ContDiff ℝ n fun x => (q x).Psi i
  dPsi : ∀ μ i, ContDiff ℝ n fun x => (q x).dPsi μ i
  A : ∀ μ ν, ContDiff ℝ n fun x => (q x).A μ ν
  chi : ∀ i, ContDiff ℝ n fun x => (q x).chi i
  dchi : ∀ μ i, ContDiff ℝ n fun x => (q x).dchi μ i
  F : ∀ c μ ν, ContDiff ℝ n fun x => (q x).F c μ ν
  h : ContDiff ℝ n fun x => (q x).h
  dh : ∀ μ j, ContDiff ℝ n fun x => (q x).dh μ j
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.re_liso` (proof elided · prova elidida)

```lean
theorem re_liso {f : E → ℂ} (hf : ContDiff ℝ n f) : ContDiff ℝ n fun x => (f x).re := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.star_liso` (proof elided · prova elidida)

```lean
theorem star_liso {f : E → ℂ} (hf : ContDiff ℝ n f) : ContDiff ℝ n fun x => star (f x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.ofReal_liso` (proof elided · prova elidida)

```lean
theorem ofReal_liso {f : E → ℝ} (hf : ContDiff ℝ n f) : ContDiff ℝ n fun x => ((f x : ℝ) : ℂ) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.prod_liso` (proof elided · prova elidida)

```lean
theorem prod_liso {u v : E → H4 → ℂ} (hu : ∀ i, ContDiff ℝ n fun x => u x i)
    (hv : ∀ i, ContDiff ℝ n fun x => v x i) : ContDiff ℝ n fun x => prod (u x) (v x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.media_liso` (proof elided · prova elidida)

```lean
theorem media_liso (M : Matrix H4 H4 ℂ) {u : E → H4 → ℂ} (hu : ∀ i, ContDiff ℝ n fun x => u x i) :
    ContDiff ℝ n fun x => media M (u x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.gInv_liso` (proof elided · prova elidida)

```lean
theorem gInv_liso {q : E → Campos N d} (hq : Liso n q) (μ ν : Fin 4) :
    ContDiff ℝ n fun x => gInv (q x) μ ν := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.quadrado_liso` (proof elided · prova elidida)

```lean
theorem quadrado_liso {q : E → Campos N d} (hq : Liso n q) {T : E → Fin 4 → Fin 4 → ℝ}
    (hT : ∀ μ ν, ContDiff ℝ n fun x => T x μ ν) :
    ContDiff ℝ n fun x => quadrado (q x) (T x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.materia_lisa` (proof elided · prova elidida)

```lean
theorem materia_lisa (a : Acao d) (hV : ContDiff ℝ n a.V) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LMateria a (q x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.campo_liso` (proof elided · prova elidida)

```lean
theorem campo_liso (a : Acao d) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LCampo a (q x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.grav_lisa` (proof elided · prova elidida)

```lean
theorem grav_lisa (a : Acao d) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LGrav a (q x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.modular_lisa` (proof elided · prova elidida)

```lean
theorem modular_lisa (a : Acao d) (hb : 0 < a.betatgl) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LModular a (q x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_lagrangiana_completa_e_lisa` (proof elided · prova elidida)

> ★★★★ A LAGRANGIANA COMPLETA É LISA: com `betatgl > 0` e `V` de classe `C^n`, ao longo de campos
>     `C^n` (também `n = ∞` e `n = ω`) ela é `C^n`.

```lean
theorem a_lagrangiana_completa_e_lisa (a : Acao d) (hb : 0 < a.betatgl) (hV : ContDiff ℝ n a.V)
    {q : E → Campos N d} (hq : Liso n q) : ContDiff ℝ n fun x => lagrangiana a (q x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_densidade_completa_e_lisa` (proof elided · prova elidida)

> ★★★ E a densidade `√−g·ℒ` também, onde a moldura é invertível.

```lean
theorem a_densidade_completa_e_lisa (a : Acao d) (hb : 0 < a.betatgl) (hV : ContDiff ℝ n a.V)
    {q : E → Campos N d} (hq : Liso n q) (he : ∀ x, (q x).e.det ≠ 0) :
    ContDiff ℝ n fun x => densidade a (q x) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_geometria_e_lisa` (proof elided · prova elidida)

> ★★★★ A GEOMETRIA `g = √|ℒ_φ|` É LISA E TEM PISO: para `betatgl > 0`, ao longo de campos `C^n`
>     a radicalização é `C^n`, e em todo ponto `g ≥ √betatgl·1`.

```lean
theorem a_geometria_e_lisa (a : Acao d) (hb : 0 < a.betatgl) {q : E → Campos N d}
    (hq : Liso n q) : ContDiff ℝ n (fun x => geometria a (q x)) ∧
      ∀ x, (geometria a (q x) - ((Real.sqrt a.betatgl : ℝ) : ℂ) • 1).PosSemidef := …
```

**def** `TGLExt.ALagrangianaCompletaEmH4.puro`

> O estado puro de um vetor de H4: `|Ψ⟩⟨Ψ|`.

```lean
def puro (u : H4 → ℂ) : Matrix H4 H4 ℂ := vecMulVec u (star u)
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_media_e_a_leitura` (proof elided · prova elidida)

> `⟨Ψ, OΨ⟩ = Tr(ρO)` com `ρ = |Ψ⟩⟨Ψ|`.

```lean
theorem a_media_e_a_leitura (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) :
    media M u = leitura M (puro u) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.o_puro_e_estado` (proof elided · prova elidida)

> Um vetor de norma um dá um estado.

```lean
theorem o_puro_e_estado {u : H4 → ℂ} (hu : prod u u = 1) : Estado (puro u) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.o_coeficiente_de_ricci` (proof elided · prova elidida)

> ★★★★ O COEFICIENTE DE RICCI É POSITIVO: com `κ > 0`, `O ≥ 0`, `‖O‖ < 3/κ²` e `|Ψ| = 1`, o
>     coeficiente do escalar de Ricci na Lagrangiana é `F_eff` do estado puro de `Ψ`, é positivo, e
>     não passa de `1/(2κ²)`.

```lean
theorem o_coeficiente_de_ricci (a : Acao d) (hκ : 0 < a.kappa) (hO : a.O.PosSemidef)
    (hc : ‖a.O‖ < 3 / a.kappa ^ 2) (q : Campos N d) (hq : prod q.Psi q.Psi = 1) :
    LGrav a q = fEff a.kappa a.O (puro q.Psi) * q.R ∧ 0 < fEff a.kappa a.O (puro q.Psi) ∧
      fEff a.kappa a.O (puro q.Psi) ≤ 1 / (2 * a.kappa ^ 2) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_cota_da_media` (proof elided · prova elidida)

> `⟨Ψ, OΨ⟩ ≤ ‖O‖·|Ψ|²`.

```lean
theorem a_cota_da_media {M : Matrix H4 H4 ℂ} (hM : M.IsHermitian) (u : H4 → ℂ) :
    media M u ≤ ‖M‖ * prod u u := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.o_coeficiente_sem_normalizar` (proof elided · prova elidida)

> ★★★ SEM NORMALIZAR `Ψ`: com `κ > 0` e `O` hermitiano, o coeficiente de Ricci é positivo
>     enquanto `‖O‖·|Ψ|² < 3/κ²`. É a região aberta em que as variações livres de `Ψ` cabem.

```lean
theorem o_coeficiente_sem_normalizar (a : Acao d) (hκ : 0 < a.kappa) (hO : a.O.IsHermitian)
    (q : Campos N d) (hc : ‖a.O‖ * prod q.Psi q.Psi < 3 / a.kappa ^ 2) :
    0 < 1 / (2 * a.kappa ^ 2) - 1 / 6 * media a.O q.Psi := …
```

**def** `TGLExt.ALagrangianaCompletaEmH4.lagrangianaBruta`

> A Lagrangiana bruta, com a ponta `|1+w|`.

```lean
noncomputable def lagrangianaBruta (a : Acao d) (q : Campos N d) : ℝ :=
  LMateria a q + LCampo a q + LGrav a q + q.lcdm * a.betatgl * |1 + q.w|
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_distancia_a_bruta` (proof elided · prova elidida)

> ★★★★ A SUAVIZAÇÃO É DE SEGUNDA ORDEM: para `betatgl > 0`, em todo ponto a Lagrangiana lisa
>     difere da bruta por no máximo `|ℒ_ΛCDM|·betatgl²`.

```lean
theorem a_distancia_a_bruta (a : Acao d) (hb : 0 < a.betatgl) (q : Campos N d) :
    |lagrangiana a q - lagrangianaBruta a q| ≤ |q.lcdm| * a.betatgl ^ 2 := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.em_de_sitter_puro` (proof elided · prova elidida)

> ★★★ EM `w = −1`, para `betatgl > 0`, o termo modular é nulo, a lisa e a bruta são iguais, e a
>     derivada da lisa em `w` é nula.

```lean
theorem em_de_sitter_puro (a : Acao d) (hb : 0 < a.betatgl) (q : Campos N d) (hw : q.w = -1) :
    LModular a q = 0 ∧ lagrangiana a q = lagrangianaBruta a q ∧
      HasDerivAt (fun w : ℝ => lagrangiana a { q with w := w }) 0 (-1) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_bruta_tem_ponta` (proof elided · prova elidida)

> ★★★ PAREDE: para `betatgl > 0` e `ℒ_ΛCDM ≠ 0`, a bruta não é derivável em `w` no ponto
>     `w = −1`.

```lean
theorem a_bruta_tem_ponta (a : Acao d) (hb : 0 < a.betatgl) (q : Campos N d) (hl : q.lcdm ≠ 0) :
    ¬ DifferentiableAt ℝ (fun w : ℝ => lagrangianaBruta a { q with w := w }) (-1) := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.o_calibre` (proof elided · prova elidida)

> ★★★ O CALIBRE: somar a `∂_μΨ_ν` uma parcela simétrica em `μ` e `ν` (a derivada de um gradiente
>     `∂_νλ` é uma Hessiana, simétrica) não muda a Lagrangiana.

```lean
theorem o_calibre (a : Acao d) (q : Campos N d) (S : Fin 4 → Fin 4 → ℝ) (hS : ∀ μ ν, S μ ν = S ν μ) :
    lagrangiana a { q with A := fun μ ν => q.A μ ν + S μ ν } = lagrangiana a q := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.com_gradiente_a_tensao_some` (proof elided · prova elidida)

> ★★ PAREDE: se `∂_μΨ_ν` é simétrico em `μ` e `ν`, como quando `Ψ_ν` é um gradiente, a tensão
>     `Φ` é nula.

```lean
theorem com_gradiente_a_tensao_some (q : Campos N d) (hA : ∀ μ ν, q.A μ ν = q.A ν μ) :
    Phi q = 0 := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_mesma_assinatura` (proof elided · prova elidida)

> ★★★ A MESMA ASSINATURA: na moldura de repouso e com derivada só no tempo, `−g^{μν}∇Ψ*∇Ψ` e
>     `−½g^{μν}Dφ·Dφ` da matéria são as duas não negativas. Com `+g^{μν}∇Ψ*∇Ψ` o campo de fronteira
>     teria energia cinética de sinal oposto ao da matéria.

```lean
theorem a_mesma_assinatura (q : Campos N d) (he : q.e = 1) (hP : ∀ μ, μ ≠ 0 → q.dPsi μ = 0)
    (hh : ∀ μ, μ ≠ 0 → q.dh μ = 0) :
    -∑ μ, ∑ ν, gInv q μ ν * prod (q.dPsi μ) (q.dPsi ν) = prod (q.dPsi 0) (q.dPsi 0) ∧
      0 ≤ prod (q.dPsi 0) (q.dPsi 0) ∧
      -(1 / 2) * ∑ μ, ∑ ν, gInv q μ ν * ∑ j, q.dh μ j * q.dh ν j
        = 1 / 2 * ∑ j, q.dh 0 j ^ 2 ∧ 0 ≤ 1 / 2 * ∑ j, q.dh 0 j ^ 2 := …
```

**theorem** `TGLExt.ALagrangianaCompletaEmH4.a_lagrangiana_da_TGL_em_H4` (proof elided · prova elidida)

> ★★★★ A LAGRANGIANA LISA COMPLETA DA TGL EM H4. Com `betatgl > 0`, `κ > 0`, o potencial `V`
>     real-analítico e o corte `0 ≤ O`, `‖O‖ < 3/κ²`, em todos os campos reais-analíticos com moldura
>     invertível e `|Ψ| = 1`:
>     a densidade `√−g·ℒ` e a geometria `g = √|ℒ_φ|` são real-analíticas; o coeficiente de Ricci é
>     positivo; e a distância à Lagrangiana bruta é no máximo `|ℒ_ΛCDM|·betatgl²`.

```lean
theorem a_lagrangiana_da_TGL_em_H4 {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a : Acao d) (hκ : 0 < a.kappa) (hb : 0 < a.betatgl) (hV : ContDiff ℝ ω a.V)
    (hO : a.O.PosSemidef) (hc : ‖a.O‖ < 3 / a.kappa ^ 2) {q : E → Campos N d} (hq : Liso ω q)
    (he : ∀ x, (q x).e.det ≠ 0) (hn : ∀ x, prod (q x).Psi (q x).Psi = 1) :
    ContDiff ℝ ω (fun x => densidade a (q x)) ∧ ContDiff ℝ ω (fun x => geometria a (q x)) ∧
      (∀ x, 0 < fEff a.kappa a.O (puro (q x).Psi)) ∧
      ∀ x, |lagrangiana a (q x) - lagrangianaBruta a (q x)| ≤ |(q x).lcdm| * a.betatgl ^ 2 := …
```

### `TGLExt.ALagrangianaLisaEmH4` · v421 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALagrangianaLisaEmH4.lean)

> # A Lagrangiana em H4: `F_eff(ρ) > 0` e a densidade sem pontas
>
> Com o acoplamento conforme `ξ = 1/6`, o coeficiente do escalar de Ricci é
> `F_eff(ρ) = 1/(2κ²) − (1/6)·⟨O⟩_ρ`. Aqui se diz exatamente quando ele é positivo, e que a densidade
> montada com o termo modular `φ` e com a radicalização `𝒢(L)` é real-analítica em todos os campos.
>
> * ★★★ `o_corte_da_o_piso_de_ricci`: `O ≤ Λ²·1` e `Λ² < 3/κ²` dão `F_eff ≥ 1/(2κ²) − Λ²/6 > 0`.
> * ★★★★ `o_criterio_de_ricci`: `F_eff > 0` em TODO estado ⇔ `(3/κ²)·1 − O` positivo definido;
>   ★★★★ `o_corte_e_a_norma`: com `O ≥ 0`, ⇔ `‖O‖ < 3/κ²`.
> * ★★★ `o_newton_efetivo`: dentro do corte, `G ≤ G_eff ≤ G/(1 − κ²Λ²/3)`.
> * ★★★★ `a_lagrangiana_e_lisa`: a densidade é `ContDiff ℝ ω` em `(R, w, ρ, D, L)` juntos;
>   ★★★ `ao_longo_dos_campos`; ★★★ `em_de_sitter_o_termo_modular_se_cala`;
>   ★★★★ `a_lagrangiana_lisa_em_H4`: a síntese.
>
> PAREDES: ★★★ `H4_nao_da_o_corte`: há `O ≥ 0` em H4 com `F_eff < 0` em todo estado, logo
> `‖O‖ < 3/κ²` é hipótese física e não sai da dimensão quatro. ★★★ `crua_ha_ponta_em_de_sitter`: com o
> módulo cru a densidade tem ponta em `w = −1`.
>
> Leitura [INPUT]: a forma da densidade é entrada. Aqui os coeficientes e os sinais ficam livres
> (`c : Fin 4 → ℝ`), `betatgl` é um parâmetro real positivo, e os teoremas não dizem que ela é a
> Lagrangiana de uma teoria; a densidade com os sinais fixados está em `ALagrangianaCompletaEmH4`.
> `ξ = 1/6` e `betatgl` entram em lugares distintos e não se fundem. `AFronteira` não é tocada. Sem
> sorry, sem axiom.

**instance** `TGLExt.ALagrangianaLisaEmH4.matrizesCEstrelaL`

> As matrizes com a norma de operador são uma C⋆-álgebra.

```lean
noncomputable local instance matrizesCEstrelaL : CStarAlgebra (Matrix ι ι ℂ) where
```

**def** `TGLExt.ALagrangianaLisaEmH4.leitura`

> `⟨O⟩_ρ = Re tr(ρ O)`.

```lean
noncomputable def leitura (O ρ : Matrix ι ι ℂ) : ℝ := (trace (ρ * O)).re
```

**def** `TGLExt.ALagrangianaLisaEmH4.Estado`

> Estado: positivo e de traço um.

```lean
def Estado (ρ : Matrix ι ι ℂ) : Prop := ρ.PosSemidef ∧ ρ.trace = 1
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.estado_nao_e_nulo` (proof elided · prova elidida)

```lean
theorem estado_nao_e_nulo {ρ : Matrix ι ι ℂ} (hρ : Estado ρ) : ρ ≠ 0 := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_leitura_da_diferenca` (proof elided · prova elidida)

```lean
theorem a_leitura_da_diferenca (A B ρ : Matrix ι ι ℂ) :
    leitura (A - B) ρ = leitura A ρ - leitura B ρ := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_leitura_do_escalar` (proof elided · prova elidida)

```lean
theorem a_leitura_do_escalar (c : ℝ) {ρ : Matrix ι ι ℂ} (hρ : Estado ρ) :
    leitura (((c : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)) ρ = c := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_leitura_do_positivo` (proof elided · prova elidida)

> A leitura de um positivo num positivo não é negativa.

```lean
theorem a_leitura_do_positivo {A ρ : Matrix ι ι ℂ} (hA : A.PosSemidef) (hρ : ρ.PosSemidef) :
    0 ≤ leitura A ρ := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_leitura_do_fiel` (proof elided · prova elidida)

> ★★ A leitura de um positivo definido em todo positivo não nulo é estritamente positiva.

```lean
theorem a_leitura_do_fiel {A ρ : Matrix ι ι ℂ} (hA : A.PosDef) (hρ : ρ.PosSemidef)
    (h0 : ρ ≠ 0) : 0 < leitura A ρ := …
```

**def** `TGLExt.ALagrangianaLisaEmH4.fEff`

> `F_eff(ρ) = 1/(2κ²) − (1/6)·⟨O⟩_ρ`, com o acoplamento conforme `ξ = 1/6`.

```lean
noncomputable def fEff (κ : ℝ) (O ρ : Matrix ι ι ℂ) : ℝ :=
  1 / (2 * κ ^ 2) - 1 / 6 * leitura O ρ
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.fEff_como_leitura` (proof elided · prova elidida)

```lean
theorem fEff_como_leitura {κ : ℝ} (hκ : 0 < κ) (O : Matrix ι ι ℂ) {ρ : Matrix ι ι ℂ}
    (hρ : Estado ρ) :
    fEff κ O ρ = 1 / 6 * leitura (((3 / κ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O) ρ := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.o_corte_da_o_piso_de_ricci` (proof elided · prova elidida)

> ★★★ Com `O ≤ Λ²·1` o coeficiente tem piso `1/(2κ²) − Λ²/6`; com `Λ² < 3/κ²` o piso é
>     positivo.

```lean
theorem o_corte_da_o_piso_de_ricci {κ Λ : ℝ} (hκ : 0 < κ) (hΛ : Λ ^ 2 < 3 / κ ^ 2)
    {O ρ : Matrix ι ι ℂ} (hO : (((Λ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O).PosSemidef)
    (hρ : Estado ρ) :
    0 < 1 / (2 * κ ^ 2) - Λ ^ 2 / 6 ∧ 1 / (2 * κ ^ 2) - Λ ^ 2 / 6 ≤ fEff κ O ρ := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.o_estado_puro` (proof elided · prova elidida)

> O estado puro sobre um vetor não nulo.

```lean
theorem o_estado_puro {x : ι → ℂ} (hx : x ≠ 0) (A : Matrix ι ι ℂ) :
    ∃ ρ : Matrix ι ι ℂ, ∃ c : ℝ, 0 < c ∧ Estado ρ ∧
      leitura A ρ = c * (star x ⬝ᵥ (A *ᵥ x)).re := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.o_criterio_de_ricci` (proof elided · prova elidida)

> ★★★★ O CRITÉRIO EXATO: `F_eff > 0` em TODO estado se, e só se, `(3/κ²)·1 − O` é positivo
>     definido.

```lean
theorem o_criterio_de_ricci {κ : ℝ} (hκ : 0 < κ) {O : Matrix ι ι ℂ} (hO : O.IsHermitian) :
    (∀ ρ, Estado ρ → 0 < fEff κ O ρ) ↔
      (((3 / κ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O).PosDef := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.o_corte_e_a_norma` (proof elided · prova elidida)

> ★★★★ O CORTE É A NORMA: com `O ≥ 0`, `F_eff > 0` em todo estado se, e só se,
>     `‖O‖ < 3/κ²`.

```lean
theorem o_corte_e_a_norma [Nonempty ι] {κ : ℝ} (hκ : 0 < κ) {O : Matrix ι ι ℂ}
    (hO : O.PosSemidef) :
    (∀ ρ, Estado ρ → 0 < fEff κ O ρ) ↔ ‖O‖ < 3 / κ ^ 2 := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_leitura_pela_norma` (proof elided · prova elidida)

> ★★ A leitura não passa da norma vezes o traço: para `O` hermitiano e `ρ ≥ 0`,
>     `⟨O⟩_ρ ≤ ‖O‖·tr ρ`.

```lean
theorem a_leitura_pela_norma {O ρ : Matrix ι ι ℂ} (hO : O.IsHermitian) (hρ : ρ.PosSemidef) :
    leitura O ρ ≤ ‖O‖ * (trace ρ).re := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.H4_nao_da_o_corte` (proof elided · prova elidida)

> ★★★ PAREDE: a dimensão finita não dá o corte. Em H4 há um `O ≥ 0` limitado para o qual o
>     coeficiente é negativo em todo estado: `‖O‖ < 3/κ²` entra como hipótese física.

```lean
theorem H4_nao_da_o_corte {κ : ℝ} (hκ : 0 < κ) :
    ∃ O : Matrix (Bool × Bool) (Bool × Bool) ℂ, O.PosSemidef ∧
      ∀ ρ, Estado ρ → fEff κ O ρ = -(1 / (2 * κ ^ 2)) ∧ fEff κ O ρ < 0 := …
```

**def** `TGLExt.ALagrangianaLisaEmH4.gEff`

> `G_eff = G/(1 − κ²⟨O⟩/3)`.

```lean
noncomputable def gEff (G κ : ℝ) (O ρ : Matrix ι ι ℂ) : ℝ := G / (1 - κ ^ 2 * leitura O ρ / 3)
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.o_newton_efetivo` (proof elided · prova elidida)

> ★★★ Dentro do corte (`0 ≤ O ≤ Λ²·1`, `Λ² < 3/κ²`, `G > 0`), em todo estado,
>     `G ≤ G_eff ≤ G/(1 − κ²Λ²/3)` e `F_eff = (1/2κ²)·(G/G_eff)`: `G_eff` é positivo e limitado.

```lean
theorem o_newton_efetivo {G κ Λ : ℝ} (hG : 0 < G) (hκ : 0 < κ) (hΛ : Λ ^ 2 < 3 / κ ^ 2)
    {O ρ : Matrix ι ι ℂ} (h0 : O.PosSemidef)
    (hO : (((Λ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O).PosSemidef) (hρ : Estado ρ) :
    G ≤ gEff G κ O ρ ∧ gEff G κ O ρ ≤ G / (1 - κ ^ 2 * Λ ^ 2 / 3) ∧
      fEff κ O ρ = 1 / (2 * κ ^ 2) * (G / gEff G κ O ρ) := …
```

**abbrev** `TGLExt.ALagrangianaLisaEmH4.Campos`

> Os campos num ponto: curvatura escalar `R`, razão modular `w`, estado `ρ`, derivada do
>     campo `D` e operador modular `L`.

```lean
abbrev Campos (ι : Type*) [Fintype ι] [DecidableEq ι] : Type _ :=
  ℝ × ℝ × Matrix ι ι ℂ × Matrix ι ι ℂ × Matrix ι ι ℂ
```

**def** `TGLExt.ALagrangianaLisaEmH4.lagrangiana`

> A densidade montada com as peças da Lagrangiana em H4:
>     `F_eff(ρ)·R + c₀·Re tr(DᴴD) + c₁·betatgl·⟨K⟩_ρ + c₂·betatgl·φ(w) + c₃·⟨𝒢(L)⟩_ρ`.
>     Os coeficientes e os sinais ficam livres, porque a lisura não depende deles.

```lean
noncomputable def lagrangiana (κ betatgl : ℝ) (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ)
    (p : Campos ι) : ℝ :=
  fEff κ O p.2.2.1 * p.1 + c 0 * leitura p.2.2.2.1 (p.2.2.2.1)ᴴ
    + c 1 * betatgl * leitura K p.2.2.1 + c 2 * betatgl * phi betatgl p.2.1
    + c 3 * leitura (radicalizacao betatgl p.2.2.2.2) p.2.2.1
```

**def** `TGLExt.ALagrangianaLisaEmH4.reTr`

> `M ↦ Re tr M`, linear contínuo real.

```lean
noncomputable def reTr : Matrix ι ι ℂ →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun M => (trace M).re
      map_add' := fun A B => by simp [trace_add]
      map_smul' := fun r A => by simp [trace_smul] }
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.reTr_apply` (proof elided · prova elidida)

```lean
theorem reTr_apply (M : Matrix ι ι ℂ) : reTr M = (trace M).re := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_leitura_e_lisa` (proof elided · prova elidida)

> A leitura é lisa no operador e no estado juntos.

```lean
theorem a_leitura_e_lisa {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {A B : E → Matrix ι ι ℂ} {n : WithTop ℕ∞} (hA : ContDiff ℝ n A) (hB : ContDiff ℝ n B) :
    ContDiff ℝ n fun e => leitura (A e) (B e) := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_lagrangiana_e_lisa` (proof elided · prova elidida)

> ★★★★ A LAGRANGIANA EM H4 É REAL-ANALÍTICA em todos os campos juntos, para todo
>     `betatgl > 0`, todo operador `O` e `K` e todos os coeficientes.

```lean
theorem a_lagrangiana_e_lisa (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl) (c : Fin 4 → ℝ)
    (O K : Matrix ι ι ℂ) : ContDiff ℝ ω (lagrangiana κ betatgl c O K) := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.ao_longo_dos_campos` (proof elided · prova elidida)

> ★★★ Ao longo de campos `C^n` num espaço normado real a densidade é `C^n`: nenhuma derivada
>     se perde nas pontas.

```lean
theorem ao_longo_dos_campos {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl) (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ)
    {n : WithTop ℕ∞} {q : E → Campos ι} (hq : ContDiff ℝ n q) :
    ContDiff ℝ n fun x => lagrangiana κ betatgl c O K (q x) := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.em_de_sitter_o_termo_modular_se_cala` (proof elided · prova elidida)

> ★★★ EM `w = −1`, para `betatgl > 0`, a densidade é a mesma com `c 2 = 0`, e a sua derivada
>     em `w` é zero.

```lean
theorem em_de_sitter_o_termo_modular_se_cala (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl)
    (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ) (R : ℝ) (ρ D L : Matrix ι ι ℂ) :
    lagrangiana κ betatgl c O K (R, -1, ρ, D, L)
        = lagrangiana κ betatgl (Function.update c 2 0) O K (R, -1, ρ, D, L) ∧
      HasDerivAt (fun w : ℝ => lagrangiana κ betatgl c O K (R, w, ρ, D, L)) 0 (-1) := …
```

**def** `TGLExt.ALagrangianaLisaEmH4.lagrangianaCrua`

> A mesma densidade com o módulo cru `|1 + w|` no lugar de `φ`.

```lean
noncomputable def lagrangianaCrua (κ betatgl : ℝ) (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ)
    (p : Campos ι) : ℝ :=
  fEff κ O p.2.2.1 * p.1 + c 0 * leitura p.2.2.2.1 (p.2.2.2.1)ᴴ
    + c 1 * betatgl * leitura K p.2.2.1 + c 2 * betatgl * |1 + p.2.1|
    + c 3 * leitura (radicalizacao betatgl p.2.2.2.2) p.2.2.1
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.crua_ha_ponta_em_de_sitter` (proof elided · prova elidida)

> ★★★ PAREDE: com o módulo cru a densidade não tem derivada em `w` em de Sitter, sempre que o
>     termo modular está presente.

```lean
theorem crua_ha_ponta_em_de_sitter (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl) {c : Fin 4 → ℝ}
    (hc : c 2 ≠ 0) (O K : Matrix ι ι ℂ) (R : ℝ) (ρ D L : Matrix ι ι ℂ) :
    ¬ DifferentiableAt ℝ (fun w : ℝ => lagrangianaCrua κ betatgl c O K (R, w, ρ, D, L)) (-1) := …
```

**theorem** `TGLExt.ALagrangianaLisaEmH4.a_lagrangiana_lisa_em_H4` (proof elided · prova elidida)

> ★★★★ A SÍNTESE EM H4: com `betatgl > 0` e o corte `‖O‖ < 3/κ²`, a densidade é
>     real-analítica em todos os campos, o coeficiente de Ricci é positivo em todo estado e o
>     termo modular se cala em de Sitter.

```lean
theorem a_lagrangiana_lisa_em_H4 {κ betatgl : ℝ} (hκ : 0 < κ) (hb : 0 < betatgl)
    (c : Fin 4 → ℝ) {O : Matrix (Bool × Bool) (Bool × Bool) ℂ}
    (K : Matrix (Bool × Bool) (Bool × Bool) ℂ) (hO : O.PosSemidef) (hc : ‖O‖ < 3 / κ ^ 2) :
    ContDiff ℝ ω (lagrangiana κ betatgl c O K) ∧ (∀ ρ, Estado ρ → 0 < fEff κ O ρ) ∧
      ∀ R ρ D L, HasDerivAt
        (fun w : ℝ => lagrangiana κ betatgl c O K (R, w, ρ, D, L)) 0 (-1) := …
```

### `TGLExt.ALeiDasRaizes` · v421 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALeiDasRaizes.lean)

> # A lei das raízes: `Γ_pq = ½·betatgl·(√k_p − √k_q)²`
>
> O gerador com o salto `√betatgl·√K` está escrito por entrada em
> `TGLExt.OLindbladDaFronteiraEmH4` (`o_gerador_por_entrada`), com `taxa` e `semigrupo` em
> `TGLExt.OSemigrupoDeLindbladDaFronteira`. Aqui a lei passa do gerador para TODA solução da equação
> mestra com `H = 0` e esse salto único, e ganha o que dela se pode medir. `betatgl` é um parâmetro
> real, com o sinal que cada enunciado diz.
>
> * ★★★★ `a_lei_das_raizes`: `σ(t)_pq = e^{−Γ_pq t}·σ(0)_pq` em toda solução;
>   ★★★ `a_taxa_lida_e_a_prevista`: `−log|σ(t)_pq/σ(0)_pq|/t = Γ_pq` em qualquer `t > 0`;
>   ★★★ `a_lei_das_raizes_para_todo_K`: para todo `K ≥ 0`, na base própria.
> * ★★★ `as_raizes_das_taxas_somam`: `√Γ_pr = √Γ_pq + √Γ_qr`: assinatura SEM o valor de `betatgl`.
> * ★★★ `no_infravermelho_e_quadratico` (`Γ/ω² → betatgl/(8a)`, nível `a > 0`) e
>   ★★★ `no_ultravioleta_e_linear` (`Γ/ω → betatgl/2`).
> * ★★★★ `o_fluxo_do_radical`: o semigrupo é a média de `e^{is√K} ρ e^{−is√K}` na gaussiana de
>   variância `betatgl·t`. ★★★ `para_tras_nao_e_positivo`: o inverso não guarda o positivo.
> * ★★★★ `no_salto_da_raiz_a_entropia_nao_decresce` e `no_salto_da_raiz_a_entropia_ao_lido_vai_a_zero`:
>   Spohn neste salto, com o atrator igual ao estado lido na base de `K`.
>
> PAREDES: `do_nivel_zero_a_taxa_e_sempre_linear` (a partir do nível zero não há infravermelho
> quadrático); `a_escala_nao_e_so_um_sobre_betatgl` (o tempo do decaimento é `2/(betatgl·(Δ√k)²)`, que
> os níveis levam a qualquer valor). O valor de `betatgl` é entrada, não sai daqui.
>
> Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.

**def** `TGLExt.ALeiDasRaizes.saltoUnico`

> O salto único `√betatgl·√K`, como família de um salto.

```lean
noncomputable def saltoUnico (betatgl : ℝ) (k : ι → ℝ) : Fin 1 → Matrix ι ι ℂ :=
  fun _ => salto betatgl k
```

**theorem** `TGLExt.ALeiDasRaizes.lind_do_salto_unico` (proof elided · prova elidida)

```lean
theorem lind_do_salto_unico (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    lind 0 (saltoUnico betatgl k) ρ = gerador betatgl k ρ := …
```

**theorem** `TGLExt.ALeiDasRaizes.a_lei_das_raizes` (proof elided · prova elidida)

> ★★★★ A LEI DAS RAÍZES: na equação mestra com `H = 0` e o salto único `√betatgl·√K`
>     (`K = diagonal k`), TODA solução cumpre
>     `σ(t)ₚ_q = e^{−t·½·betatgl·(√kₚ − √k_q)²}·σ(0)ₚ_q`.

```lean
theorem a_lei_das_raizes (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ι → ℝ) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao 0 (saltoUnico betatgl k) σ) (t : ℝ) (ht : 0 ≤ t) (p q : ι) :
    σ t p q = ((Real.exp (-(t * (1 / 2 * betatgl * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2))) : ℝ)
      : ℂ) * σ 0 p q := …
```

**theorem** `TGLExt.ALeiDasRaizes.a_taxa_lida_e_a_prevista` (proof elided · prova elidida)

> ★★★ A TAXA LIDA É A TAXA PREVISTA: em qualquer tempo `t > 0`,
>     `−log(|σ(t)ₚ_q|/|σ(0)ₚ_q|)/t = ½·betatgl·(√kₚ − √k_q)²`, sem erro e sem limite.

```lean
theorem a_taxa_lida_e_a_prevista (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ι → ℝ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao 0 (saltoUnico betatgl k) σ) (t : ℝ) (ht : 0 < t)
    (p q : ι) (h0 : σ 0 p q ≠ 0) :
    -Real.log (‖σ t p q‖ / ‖σ 0 p q‖) / t
      = 1 / 2 * betatgl * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2 := …
```

**theorem** `TGLExt.ALeiDasRaizes.a_lei_das_raizes_para_todo_K` (proof elided · prova elidida)

> ★★★ Para todo `K` positivo: na base própria de `K`, com o salto `√betatgl·√K`
>     (`√K·√K = K`), toda solução decai pela lei das raízes.

```lean
theorem a_lei_das_raizes_para_todo_K (betatgl : ℝ) (hb : 0 ≤ betatgl) (Kq : Matrix ι ι ℂ)
    (hK : Kq.PosSemidef) :
    ∃ (U : Matrix ι ι ℂ) (k : ι → ℝ), Uᴴ * U = 1 ∧ U * Uᴴ = 1 ∧ (∀ p, 0 ≤ k p) ∧
      Kq = U * K k * Uᴴ ∧ raizDe U k * raizDe U k = Kq ∧
      ∀ σ : ℝ → Matrix ι ι ℂ,
        Solucao 0 (fun _ : Fin 1 => ((Real.sqrt betatgl : ℝ) : ℂ) • raizDe U k) σ →
        ∀ t, 0 ≤ t → ∀ p q, (Uᴴ * σ t * U) p q
          = ((Real.exp (-(t * (1 / 2 * betatgl * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2))) : ℝ)
            : ℂ) * (Uᴴ * σ 0 * U) p q := …
```

**theorem** `TGLExt.ALeiDasRaizes.a_taxa_nula_e_a_memoria` (proof elided · prova elidida)

> Para `betatgl > 0` e níveis `k ≥ 0`, a taxa só se anula entre níveis iguais.

```lean
theorem a_taxa_nula_e_a_memoria (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p)
    (p q : ι) : taxa betatgl k p q = 0 ↔ k p = k q := …
```

**theorem** `TGLExt.ALeiDasRaizes.as_raizes_das_taxas_somam` (proof elided · prova elidida)

> ★★★ A ASSINATURA SEM ACOPLAMENTO: as raízes das taxas somam. Com `kₚ ≥ k_q ≥ k_r`,
>     `√Γₚ_r = √Γₚ_q + √Γ_q_r`. Não pede o valor de `betatgl`.

```lean
theorem as_raizes_das_taxas_somam (betatgl : ℝ) (k : ι → ℝ) (p q r : ι) (h1 : k q ≤ k p)
    (h2 : k r ≤ k q) :
    Real.sqrt (taxa betatgl k p r)
      = Real.sqrt (taxa betatgl k p q) + Real.sqrt (taxa betatgl k q r) := …
```

**theorem** `TGLExt.ALeiDasRaizes.betatgl_se_le_na_taxa` (proof elided · prova elidida)

> ★★ `betatgl` se lê em qualquer par de níveis distintos: `betatgl = 2Γ/(√kₚ − √k_q)²`.

```lean
theorem betatgl_se_le_na_taxa (betatgl : ℝ) (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) (p q : ι)
    (h : k p ≠ k q) :
    2 * taxa betatgl k p q / (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2 = betatgl := …
```

**def** `TGLExt.ALeiDasRaizes.taxaDoSalto`

> A taxa entre o nível `a` e o nível `a + ω`.

```lean
noncomputable def taxaDoSalto (betatgl a ω : ℝ) : ℝ :=
  betatgl / 2 * (Real.sqrt (a + ω) - Real.sqrt a) ^ 2
```

**theorem** `TGLExt.ALeiDasRaizes.a_taxa_na_forma_racional` (proof elided · prova elidida)

> A forma racional: `(√(a+ω) − √a)² = ω²/(√(a+ω) + √a)²`.

```lean
theorem a_taxa_na_forma_racional (betatgl a ω : ℝ) (ha : 0 < a) (hω : 0 ≤ a + ω) :
    taxaDoSalto betatgl a ω
      = betatgl / 2 * (ω ^ 2 / (Real.sqrt (a + ω) + Real.sqrt a) ^ 2) := …
```

**theorem** `TGLExt.ALeiDasRaizes.no_infravermelho_e_quadratico` (proof elided · prova elidida)

> ★★★ NO INFRAVERMELHO: `Γ(ω)/ω² → betatgl/(8a)` quando `ω → 0`, para todo nível `a > 0`.

```lean
theorem no_infravermelho_e_quadratico (betatgl a : ℝ) (ha : 0 < a) :
    Tendsto (fun ω => taxaDoSalto betatgl a ω / ω ^ 2) (𝓝[≠] 0) (𝓝 (betatgl / (8 * a))) := …
```

**theorem** `TGLExt.ALeiDasRaizes.no_ultravioleta_e_linear` (proof elided · prova elidida)

> ★★★ NO ULTRAVIOLETA: `Γ(ω)/ω → betatgl/2` quando `ω → ∞`, para todo nível `a ≥ 0`.

```lean
theorem no_ultravioleta_e_linear (betatgl a : ℝ) (ha : 0 ≤ a) :
    Tendsto (fun ω => taxaDoSalto betatgl a ω / ω) atTop (𝓝 (betatgl / 2)) := …
```

**theorem** `TGLExt.ALeiDasRaizes.do_nivel_zero_a_taxa_e_sempre_linear` (proof elided · prova elidida)

> ★★ PAREDE: a partir do nível zero não há infravermelho quadrático: `Γ(ω) = ½·betatgl·ω` em
>     todo `ω ≥ 0`. A passagem de quadrático a linear pede um nível `a > 0`.

```lean
theorem do_nivel_zero_a_taxa_e_sempre_linear (betatgl ω : ℝ) (hω : 0 ≤ ω) :
    taxaDoSalto betatgl 0 ω = betatgl / 2 * ω := …
```

**theorem** `TGLExt.ALeiDasRaizes.a_escala_nao_e_so_um_sobre_betatgl` (proof elided · prova elidida)

> ★★★ PAREDE DO RELÓGIO: `1/betatgl` sozinho não é a escala do decaimento. Para todo tempo `T`
>     há dois níveis distintos cuja coerência ainda guarda mais da metade em `T`.

```lean
theorem a_escala_nao_e_so_um_sobre_betatgl (betatgl T : ℝ) (hb : 0 < betatgl) (hT : 0 < T) :
    ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ a ≠ b ∧
      1 / 2 < Real.exp (-(T * (1 / 2 * betatgl * (Real.sqrt a - Real.sqrt b) ^ 2))) := …
```

**def** `TGLExt.ALeiDasRaizes.giro`

> O giro `V_s = e^{i s √K}`.

```lean
noncomputable def giro (k : ι → ℝ) (s : ℝ) : Matrix ι ι ℂ :=
  diagonal fun p => Complex.exp ((s * Real.sqrt (k p) : ℝ) * Complex.I)
```

**theorem** `TGLExt.ALeiDasRaizes.o_giro_e_unitario` (proof elided · prova elidida)

```lean
theorem o_giro_e_unitario (k : ι → ℝ) (s : ℝ) : (giro k s)ᴴ * giro k s = 1 := …
```

**theorem** `TGLExt.ALeiDasRaizes.o_fluxo_do_radical` (proof elided · prova elidida)

> ★★★★ O FLUXO DO RADICAL: em `t ≥ 0` o semigrupo é a média de `V_s ρ V_sᴴ` na gaussiana de
>     variância `betatgl·t`: `e^{t𝓛}ρ = ∫ V_s ρ V_sᴴ dν_t(s)`, `ν_t = N(0, betatgl·t)`.

```lean
theorem o_fluxo_do_radical (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ι → ℝ) (t : ℝ) (ht : 0 ≤ t)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    semigrupo betatgl k t ρ p q
      = ∫ s, (giro k s * ρ * (giro k s)ᴴ) p q
          ∂(ProbabilityTheory.gaussianReal 0 (Real.toNNReal (betatgl * t))) := …
```

**theorem** `TGLExt.ALeiDasRaizes.para_tras_nao_e_positivo` (proof elided · prova elidida)

> ★★★ A SETA: para trás no tempo o semigrupo não guarda o positivo. Em dois níveis distintos,
>     com `betatgl > 0` e `t > 0`, a coerência plena sai do cone dos positivos.

```lean
theorem para_tras_nao_e_positivo (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ)
    (hk : ∀ p, 0 ≤ k p) (p q : ι) (hpq : k p ≠ k q) (t : ℝ) (ht : 0 < t) :
    ∃ ρ : Matrix ι ι ℂ, ρ.PosSemidef ∧ ¬ (semigrupo betatgl k (-t) ρ).PosSemidef := …
```

**theorem** `TGLExt.ALeiDasRaizes.a_memoria_tem_dimensao_n` (proof elided · prova elidida)

> ★★ Com níveis todos distintos, o núcleo do gerador é o das matrizes diagonais: dimensão `n`.

```lean
theorem a_memoria_tem_dimensao_n (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ)
    (hk : ∀ p, 0 ≤ k p) (hinj : Function.Injective k) :
    Module.finrank ℂ (LinearMap.ker (lindL 0 (saltoUnico betatgl k))) = Fintype.card ι := …
```

**theorem** `TGLExt.ALeiDasRaizes.o_salto_da_raiz_tem_balanco_nulo` (proof elided · prova elidida)

```lean
theorem o_salto_da_raiz_tem_balanco_nulo (betatgl : ℝ) (k : ι → ℝ) :
    balanco (saltoUnico betatgl k) = 0 := …
```

**theorem** `TGLExt.ALeiDasRaizes.no_salto_da_raiz_a_entropia_nao_decresce` (proof elided · prova elidida)

> ★★★★ A ENTROPIA NÃO DECRESCE NO SALTO DA RAIZ: ao longo de toda solução que parte de um
>     estado, a entropia de von Neumann não decresce.

```lean
theorem no_salto_da_raiz_a_entropia_nao_decresce [Nonempty ι] (betatgl : ℝ) (k : ι → ℝ)
    (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao 0 (saltoUnico betatgl k) ρ) (h0 : (ρ 0).PosSemidef)
    (ht0 : trace (ρ 0) = 1) (s t : ℝ) (hs : 0 ≤ s) (hst : s ≤ t) :
    entropiaVN (ρ s) ≤ entropiaVN (ρ t) := …
```

**def** `TGLExt.ALeiDasRaizes.lido`

> A leitura na base de `K`: fica só a coerência entre níveis iguais.

```lean
noncomputable def lido (k : ι → ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Matrix.of fun p q => if k p = k q then ρ p q else 0
```

**theorem** `TGLExt.ALeiDasRaizes.o_semigrupo_vai_ao_lido` (proof elided · prova elidida)

```lean
theorem o_semigrupo_vai_ao_lido (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ)
    (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) :
    Tendsto (fun t => semigrupo betatgl k t ρ) atTop (𝓝 (lido k ρ)) := …
```

**theorem** `TGLExt.ALeiDasRaizes.o_lido_e_positivo` (proof elided · prova elidida)

```lean
theorem o_lido_e_positivo (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) {ρ : Matrix ι ι ℂ}
    (hρ : ρ.PosSemidef) : (lido k ρ).PosSemidef := …
```

**theorem** `TGLExt.ALeiDasRaizes.o_fiel_tem_piso` (proof elided · prova elidida)

> Um estado fiel tem piso: `ρ − ε·1 ≥ 0` com `ε > 0`.

```lean
theorem o_fiel_tem_piso {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) :
    ∃ ε : ℝ, 0 < ε ∧ (ρ - (ε : ℂ) • (1 : Matrix ι ι ℂ)).PosSemidef := …
```

**theorem** `TGLExt.ALeiDasRaizes.o_lido_e_fiel` (proof elided · prova elidida)

```lean
theorem o_lido_e_fiel (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) :
    (lido k ρ).PosDef := …
```

**theorem** `TGLExt.ALeiDasRaizes.no_salto_da_raiz_a_entropia_ao_lido_vai_a_zero` (proof elided · prova elidida)

> ★★★★ SPOHN NO SALTO DA RAIZ: de todo estado fiel, a entropia relativa ao estado lido na base de
>     `K` não cresce, não é negativa e vai a zero.

```lean
theorem no_salto_da_raiz_a_entropia_ao_lido_vai_a_zero (betatgl : ℝ) (hb : 0 < betatgl)
    (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) (ρ : ℝ → Matrix ι ι ℂ)
    (hρ : Solucao 0 (saltoUnico betatgl k) ρ) (h0 : (ρ 0).PosDef) :
    (∀ s t, 0 ≤ s → s ≤ t →
        entropiaRelativa (ρ t) (lido k (ρ 0)) ≤ entropiaRelativa (ρ s) (lido k (ρ 0))) ∧
      (∀ t, 0 ≤ t → 0 ≤ entropiaRelativa (ρ t) (lido k (ρ 0))) ∧
      Tendsto (fun t => entropiaRelativa (ρ t) (lido k (ρ 0))) atTop (𝓝 0) := …
```

### `TGLExt.ALeiDeCampoPelasDuasOrdens` · v421 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALeiDeCampoPelasDuasOrdens.lean)

> # A lei de campo pelas duas ordens do cociclo
>
> Com `ATorcaoEACurvaturaPeloCociclo`: se a 1ª ordem é nula, a 2ª ordem é o tensor de Riemann da
> métrica; e, com a hipótese do equilíbrio nas direções de luz e a fonte simétrica e conservada,
> vale a equação de Einstein com uma constante `Λ`.
>
> * ★★★★ `a_primeira_ordem_nula_sse_levi_civita`: entre as conexões de Lorentz, a 1ª ordem é nula se e só se a conexão é a de
>   Levi-Civita de `g = Eᵀ η E`.
> * ★★★★★ `a_segunda_ordem_e_riemann`: com a 1ª ordem nula, a 2ª ordem é o tensor de Riemann da métrica.
> * ★★★★ `toda_tetrada_tem_a_primeira_ordem_nula`: toda tétrada suave invertível tem essa conexão.
> * ★★★★★ `a_lei_de_campo_pelas_duas_ordens`: 1ª ordem nula e traço da 2ª ordem em equilíbrio com a
>   matéria nas direções de luz, com a fonte simétrica e conservada, dão `G + Λ g = κ T` com a
>   mesma constante `Λ` em todo o aberto conexo (o enunciado é de existência de `Λ`). O equilíbrio
>   nas direções de luz é hipótese do teorema (a 1ª lei modular no ponto); a passagem do cone nulo
>   a Einstein é a de `TGLExt.GeometricEinsteinReconstruction`.
> * ★★★ `leituraDePauli`: a leitura é habitada em `M₂(ℂ)`, e lá `det K(E v) = g(v, v)`; a direção é de luz se e só se o
>   relógio é singular (`a_luz_e_o_relogio_singular`).
>
> Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.derivavel_da_tetrada` (proof elided · prova elidida)

```lean
theorem derivavel_da_tetrada (U : Set Coordinate4) (hU : IsOpen U) (E : TensorField4) (hE : SmoothMatrixOn U E)
    (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) : DifferentiableAt ℝ (fun y => E y i j) x := …
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.derivavel_da_conexao` (proof elided · prova elidida)

```lean
theorem derivavel_da_conexao (U : Set Coordinate4) (hU : IsOpen U) (ω : ConnectionField4)
    (hω : SmoothConnectionOn U ω) (x : Coordinate4) (hx : x ∈ U) (μ i j : Fin 4) :
    DifferentiableAt ℝ (fun y => ω y μ i j) x := …
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.curvatura_so_ve_o_aberto` (proof elided · prova elidida)

```lean
theorem curvatura_so_ve_o_aberto (U : Set Coordinate4) (hU : IsOpen U) (Γ Γ' : ConnectionField4)
    (h : ∀ y ∈ U, Γ y = Γ' y) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
    coordinateCurvature Γ x i j = coordinateCurvature Γ' x i j := …
```

**def** `TGLExt.ALeiDeCampoPelasDuasOrdens.PrimeiraOrdemNula`

> [DEF] A PRIMEIRA ORDEM NULA no aberto `U`: em todo ponto e todo plano, o cociclo do paralelogramo não tem primeira
> ordem.

```lean
def PrimeiraOrdemNula (U : Set Coordinate4) (E : TensorField4) (ω : ConnectionField4) : Prop :=
  ∀ x ∈ U, ∀ u w, HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) 0 0
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.a_primeira_ordem_nula_sse_levi_civita` (proof elided · prova elidida)

> ★★★★ PRIMEIRA ORDEM NULA ⇔ LEVI-CIVITA: entre as conexões de Lorentz, a primeira ordem do cociclo é nula exatamente
> quando a conexão afim é a de Levi-Civita da métrica `g = Eᵀ η E`.

```lean
theorem a_primeira_ordem_nula_sse_levi_civita (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω) :
    PrimeiraOrdemNula L U E ω ↔ ∀ x ∈ U, conexaoAfim E D ω x = frameLeviCivita E D x := …
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.a_segunda_ordem_e_riemann` (proof elided · prova elidida)

> ★★★★★ **COM PRIMEIRA ORDEM NULA, A SEGUNDA ORDEM É O TENSOR DE RIEMANN DA MÉTRICA**: no plano `(i,j)`,
> `gerador/s² → −Σ_a (E·(Riem_{ij} v))^a P_a`, com `Riem` a curvatura da conexão de Levi-Civita de `g = Eᵀ η E`.

```lean
theorem a_segunda_ordem_e_riemann (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω)
    (h1 : PrimeiraOrdemNula L U E ω) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) (v : Coordinate4) :
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s))
      (𝓝[≠] 0) (𝓝 (-(L.relogio (E x *ᵥ (coordinateCurvature (frameLeviCivita E D) x i j *ᵥ v))))) := …
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.toda_tetrada_tem_a_primeira_ordem_nula` (proof elided · prova elidida)

> ★★★★ TODA TÉTRADA TEM ESSA CONEXÃO: a conexão de spin da tétrada é suave, de Lorentz e tem a primeira ordem nula.

```lean
theorem toda_tetrada_tem_a_primeira_ordem_nula (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) :
    SmoothConnectionOn U (conexaoDeSpin E D) ∧ DeLorentz U (conexaoDeSpin E D) ∧
      PrimeiraOrdemNula L U E (conexaoDeSpin E D) := …
```

**def** `TGLExt.ALeiDeCampoPelasDuasOrdens.SegundaOrdemLida`

> [DEF] `Q` É A LEITURA DA SEGUNDA ORDEM: no plano `(i,j)`, a segunda ordem do cociclo da perna `v` é o relógio de
> `−E(Q_{ij} v)`.

```lean
def SegundaOrdemLida (U : Set Coordinate4) (E : TensorField4) (ω : ConnectionField4)
    (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4) : Prop :=
  ∀ x ∈ U, ∀ i j v, Tendsto
    (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s))
    (𝓝[≠] 0) (𝓝 (-(L.relogio (E x *ᵥ (Q x i j *ᵥ v)))))
```

**def** `TGLExt.ALeiDeCampoPelasDuasOrdens.tracoDaSegundaOrdem`

> [DEF] O traço da segunda ordem: `Ric_{bj} = Σ_a (Q_{aj})^a{}_b`.

```lean
def tracoDaSegundaOrdem (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4) (x : Coordinate4) : Tensor4 :=
  fun b j => ∑ a, Q x a j a b
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.a_leitura_e_riemann` (proof elided · prova elidida)

```lean
theorem a_leitura_e_riemann (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω)
    (h1 : PrimeiraOrdemNula L U E ω) (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4)
    (hQ : SegundaOrdemLida L U E ω Q) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
    Q x i j = coordinateCurvature (frameLeviCivita E D) x i j := …
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.a_lei_de_campo_pelas_duas_ordens` (proof elided · prova elidida)

> ★★★★★ **A LEI DE CAMPO PELAS DUAS ORDENS DO COCICLO.** Se a primeira ordem é nula e o traço da
> segunda ordem equilibra o fluxo de matéria em toda direção de luz (a primeira lei modular no
> ponto, hipótese), com a fonte simétrica e conservada, então existe uma constante `Λ` com
> `G + Λ g = κ T` em todo o aberto conexo.

```lean
theorem a_lei_de_campo_pelas_duas_ordens (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
    (E D T : TensorField4) (ω : ConnectionField4) (κ : ℝ) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
    (hω : SmoothConnectionOn U ω) (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1)
    (hL : DeLorentz U ω) (h1 : PrimeiraOrdemNula L U E ω) (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4)
    (hQ : SegundaOrdemLida L U E ω Q) (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
    (hsT : ∀ x ∈ U, (T x)ᵀ = T x)
    (hb : ∀ x ∈ U, ∀ v, tensorQuad (frameMetricField E x) v = 0 →
      tensorQuad (tracoDaSegundaOrdem Q x) v = κ * tensorQuad (T x) v)
    (hdT : ∀ x ∈ U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D) (frameLeviCivita E D) T x j = 0) :
    ∃ Λ : ℝ, ∀ x ∈ U, frameEinsteinTensor E D x + Λ • frameMetricField E x = κ • T x := …
```

**def** `TGLExt.ALeiDeCampoPelasDuasOrdens.pernasDePauli`

> [DEF] As quatro pernas de Pauli em `M₂(ℂ)`: `1, σ₁, σ₂, σ₃`.

```lean
def pernasDePauli : Fin 4 → Matrix (Fin 2) (Fin 2) ℂ :=
  ![1, !![0, 1; 1, 0], !![0, -Complex.I; Complex.I, 0], !![1, 0; 0, -1]]
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.soma_de_pauli` (proof elided · prova elidida)

```lean
theorem soma_de_pauli (c : Coordinate4) : ∑ a, c a • pernasDePauli a =
    !![(c 0 + c 3 : ℂ), c 1 - c 2 * Complex.I; c 1 + c 2 * Complex.I, c 0 - c 3] := …
```

**def** `TGLExt.ALeiDeCampoPelasDuasOrdens.leituraDePauli`

> [DEF] A LEITURA DE PAULI, um termo de `Leitura`: a estrutura é habitada.

```lean
def leituraDePauli : Leitura (Fin 2) where
  P := pernasDePauli
  herm := by
    intro a
    fin_cases a <;> · unfold Matrix.IsHermitian; ext i j; fin_cases i <;> fin_cases j <;> simp [pernasDePauli]
  indep := by
    rw [Fintype.linearIndependent_iff]
    intro c h
    rw [soma_de_pauli] at h
    have h00 := congrFun (congrFun h 0) 0
    have h01 := congrFun (congrFun h 0) 1
    have h11 := congrFun (congrFun h 1) 1
    simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_fin_one, Matrix.zero_apply] at h00 h01 h11
    have r00 := congrArg Complex.re h00
    have r01 := congrArg Complex.re h01
    have i01 := congrArg Complex.im h01
    have r11 := congrArg Complex.re h11
    simp at r00 r01 i01 r11
    intro a
    fin_cases a
    · show c 0 = 0; linarith
    · exact r01
    · exact i01
    · show c 3 = 0; linarith
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.o_determinante_do_relogio_e_a_metrica` (proof elided · prova elidida)

> ★★★ O DETERMINANTE DO RELÓGIO É A MÉTRICA: na leitura de Pauli, `det K(E v) = g_x(v,v)`.

```lean
theorem o_determinante_do_relogio_e_a_metrica (E : TensorField4) (x v : Coordinate4) :
    (leituraDePauli.relogio (E x *ᵥ v)).det = (tensorQuad (frameMetricField E x) v : ℂ) := …
```

**theorem** `TGLExt.ALeiDeCampoPelasDuasOrdens.a_luz_e_o_relogio_singular` (proof elided · prova elidida)

> ★★★ LUZ ⇔ RELÓGIO SEM INVERSO: a perna é nula para a métrica se e só se o seu relógio de Pauli é singular.

```lean
theorem a_luz_e_o_relogio_singular (E : TensorField4) (x v : Coordinate4) :
    tensorQuad (frameMetricField E x) v = 0 ↔ ¬ IsUnit (leituraDePauli.relogio (E x *ᵥ v)) := …
```

