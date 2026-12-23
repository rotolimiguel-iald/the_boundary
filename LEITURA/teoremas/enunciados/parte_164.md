<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 164 of 179 · parte 164 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_163.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_165.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Existencia418.Limits.ReadDeadline` · v419 · 75 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Limits/ReadDeadline.lean)

> # O fecho como projeção
>
> Leitura [ONTO]: Inscrita uma fórmula há uma projeção sobre si mesma de
> ordem sucessória (leitura) e isso é a resposta; a leitura da projeção (matriz) inscrita como
> sucessora de si mesma.
>
> ## 1. A projeção
>
> `fecho S`: as cláusulas que toda leitura que cumpre `S` também cumpre.
>
> * `o_fecho_e_extensivo`, `o_fecho_e_monotono`, `★ o_fecho_e_projecao` (aplicar de novo não
>   muda), `o_fecho_guarda_os_modelos`.
> * `★ a_resposta_esta_no_ponto_fixo`: a cláusula vazia está no fecho da fórmula inscrita se e
>   somente se a fórmula não tem Nome.
> * `o_fecho_do_zero_absoluto_e_tudo`: sem Nome, o fecho é o todo.
>
> ## 2. A ordem sucessória
>
> `suc T k s`: o operador `T` aplicado `k` vezes em sucessão a partir de `s`.
>
> * `★ a_sucessao_para`: todo operador extensivo sobre um universo finito de `N` cláusulas é
>   sucessor de si mesmo depois de `N + 1` sucessões.
> * `a_sucessao_sa_guarda_os_modelos`, `★ a_resposta_lida_na_sucessao`: se cada sucessão só
>   acrescenta consequências, a cláusula sem leitura em qualquer sucessão prova que não há
>   Nome.
> * `as_clausulas_de_largura_k_sao_poucas`: as cláusulas de largura até `k` sobre `n` letras
>   são `(2n + 1)^k`. `★ a_sucessao_de_largura_k_para`: todo fecho truncado em largura `k` para
>   em `(2n + 1)^k + 1` sucessões.
>
> ## O que NÃO está aqui
>
> * Que o fecho truncado em largura `k` seja completo: é correto sempre (segunda estrela da
>   parte 2); que a cláusula vazia apareça nele sempre que não há Nome não está provado nem é
>   afirmado. Para largura 2 a completude está em `OTrianguloAberto.a_regra_da_seta_le_o_sentido`.
> * O custo de cada sucessão. A cota conta sucessões.
> * Sem truncar, o universo das cláusulas sobre `n` letras não é polinomial em `n`.
>
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OFechoComoProjecao.Existencia418.cumpre`

> A leitura `w` cumpre a cláusula `C`.

```lean
def cumpre (w : List Bool) (C : Cl) : Bool := C.any fun p => (w[p.1]? == some p.2)
```

**def** `TGLExt.OFechoComoProjecao.Existencia418.modelo`

> A leitura `w` cumpre todas as cláusulas de `S`.

```lean
def modelo (S : Set Cl) (w : List Bool) : Prop := ∀ C, C ∈ S → cumpre w C = true
```

**def** `TGLExt.OFechoComoProjecao.Existencia418.fecho`

> O fecho: o que toda leitura que cumpre `S` também cumpre.

```lean
def fecho (S : Set Cl) : Set Cl := {C | ∀ w, modelo S w → cumpre w C = true}
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.o_fecho_e_extensivo` (proof elided · prova elidida)

```lean
theorem o_fecho_e_extensivo (S : Set Cl) : S ⊆ fecho S := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.o_fecho_e_monotono` (proof elided · prova elidida)

```lean
theorem o_fecho_e_monotono {S T : Set Cl} (h : S ⊆ T) : fecho S ⊆ fecho T := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.o_fecho_guarda_os_modelos` (proof elided · prova elidida)

```lean
theorem o_fecho_guarda_os_modelos (S : Set Cl) (w : List Bool) :
    modelo (fecho S) w ↔ modelo S w := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.o_fecho_e_projecao` (proof elided · prova elidida)

> ★ O fecho é projeção: aplicado de novo, não muda.

```lean
theorem o_fecho_e_projecao (S : Set Cl) : fecho (fecho S) = fecho S := …
```

**def** `TGLExt.OFechoComoProjecao.Existencia418.inscrita`

> A fórmula inscrita, como conjunto de cláusulas.

```lean
def inscrita (f : Fm) : Set Cl := {C | C ∈ f}
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.modelo_inscrita` (proof elided · prova elidida)

```lean
theorem modelo_inscrita (f : Fm) (w : List Bool) :
    modelo (inscrita f) w ↔ verificaNaFita f w = true := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.a_resposta_esta_no_ponto_fixo` (proof elided · prova elidida)

> ★ A resposta está no ponto fixo: a cláusula vazia está no fecho se e somente se a
> fórmula não tem Nome.

```lean
theorem a_resposta_esta_no_ponto_fixo (f : Fm) :
    ([] : Cl) ∈ fecho (inscrita f) ↔ ¬ satisfazivel f := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.o_fecho_do_zero_absoluto_e_tudo` (proof elided · prova elidida)

> Sem Nome, o fecho é o todo.

```lean
theorem o_fecho_do_zero_absoluto_e_tudo (f : Fm) (h : ¬ satisfazivel f) :
    fecho (inscrita f) = Set.univ := …
```

**def** `TGLExt.OFechoComoProjecao.Existencia418.suc`

> O operador aplicado `k` vezes em sucessão.

```lean
def suc (T : Finset α → Finset α) : ℕ → Finset α → Finset α
  | 0, s => s
  | k + 1, s => T (suc T k s)
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.ponto_fixo_fica`

```lean
theorem ponto_fixo_fica (T : Finset α → Finset α) (s : Finset α) (j : ℕ)
    (hj : T (suc T j s) = suc T j s) : ∀ d : ℕ, suc T (j + d) s = suc T j s
  | 0 => rfl
  | d + 1 => by
      show T (suc T (j + d) s) = suc T j s
      rw [ponto_fixo_fica T s j hj d, hj]
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.para_ou_cresce` (proof elided · prova elidida)

```lean
theorem para_ou_cresce (T : Finset α → Finset α) (hT : ∀ s, s ⊆ T s) (s : Finset α) :
    ∀ k : ℕ, (∃ j, j ≤ k ∧ T (suc T j s) = suc T j s) ∨ k ≤ (suc T k s).card
  | 0 => Or.inr (Nat.zero_le _)
  | k + 1 => by
      rcases para_ou_cresce T hT s k with ⟨j, hj, hf⟩ | hc
      · exact Or.inl ⟨j, Nat.le_succ_of_le hj, hf⟩
      · by_cases hf : T (suc T k s) = suc T k s
        · exact Or.inl ⟨k, Nat.le_succ k, hf⟩
        · right
          have hss : suc T k s ⊂ T (suc T k s) := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.a_sucessao_para` (proof elided · prova elidida)

> ★ A sucessão para: depois de `N + 1` sucessões o operador é sucessor de si mesmo.

```lean
theorem a_sucessao_para [Fintype α] (T : Finset α → Finset α) (hT : ∀ s, s ⊆ T s)
    (s : Finset α) :
    T (suc T (Fintype.card α + 1) s) = suc T (Fintype.card α + 1) s := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.a_sucessao_sa_guarda_os_modelos`

> A sucessão que só acrescenta consequências guarda os modelos.

```lean
theorem a_sucessao_sa_guarda_os_modelos {W : Type} (sat : W → α → Prop)
    (T : Finset α → Finset α)
    (hs : ∀ (s : Finset α) (w : W), (∀ c ∈ s, sat w c) → ∀ c ∈ T s, sat w c)
    (s : Finset α) (w : W) (hw : ∀ c ∈ s, sat w c) : ∀ k : ℕ, ∀ c ∈ suc T k s, sat w c
  | 0 => hw
  | k + 1 => hs _ w (a_sucessao_sa_guarda_os_modelos sat T hs s w hw k)
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.a_resposta_lida_na_sucessao` (proof elided · prova elidida)

> ★ A resposta lida na sucessão: a cláusula sem leitura em qualquer sucessão prova que
> não há leitura que cumpra o ponto de partida.

```lean
theorem a_resposta_lida_na_sucessao {W : Type} (sat : W → α → Prop)
    (T : Finset α → Finset α)
    (hs : ∀ (s : Finset α) (w : W), (∀ c ∈ s, sat w c) → ∀ c ∈ T s, sat w c)
    (s : Finset α) (z : α) (hz : ∀ w, ¬ sat w z) (k : ℕ) (h : z ∈ suc T k s) :
    ¬ ∃ w, ∀ c ∈ s, sat w c := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.as_clausulas_de_largura_k_sao_poucas` (proof elided · prova elidida)

> As cláusulas de largura até `k` sobre `n` letras são `(2n + 1)^k`.

```lean
theorem as_clausulas_de_largura_k_sao_poucas (n k : ℕ) :
    Fintype.card (Fin k → Option (Fin n × Bool)) = (n * 2 + 1) ^ k := …
```

**theorem** `TGLExt.OFechoComoProjecao.Existencia418.a_sucessao_de_largura_k_para` (proof elided · prova elidida)

> ★ Todo fecho truncado em largura `k` para em `(2n + 1)^k + 1` sucessões.

```lean
theorem a_sucessao_de_largura_k_para (n k : ℕ)
    (T : Finset (Fin k → Option (Fin n × Bool)) → Finset (Fin k → Option (Fin n × Bool)))
    (hT : ∀ s, s ⊆ T s) (s : Finset (Fin k → Option (Fin n × Bool))) :
    T (suc T ((n * 2 + 1) ^ k + 1) s) = suc T ((n * 2 + 1) ^ k + 1) s := …
```

**def** `TGLExt.OFechoTruncado.Existencia418.tira`

> A cláusula sem a letra `i` no sinal `b`.

```lean
def tira (i : ℕ) (b : Bool) (C : Cl) : Cl := C.filter fun p => !(p.1 == i && p.2 == b)
```

**def** `TGLExt.OFechoTruncado.Existencia418.resolvente`

> O resolvente de `C` e `D` na letra `i`, sem letra repetida.

```lean
def resolvente (i : ℕ) (C D : Cl) : Cl := (tira i true C ++ tira i false D).dedup
```

**theorem** `TGLExt.OFechoTruncado.Existencia418.o_resolvente_e_consequencia` (proof elided · prova elidida)

> ★ O resolvente é consequência.

```lean
theorem o_resolvente_e_consequencia (w : List Bool) (i : ℕ) (C D : Cl)
    (hC : cumpre w C = true) (hD : cumpre w D = true) :
    cumpre w (resolvente i C D) = true := …
```

**theorem** `TGLExt.OFechoTruncado.Existencia418.a_largura_do_resolvente` (proof elided · prova elidida)

```lean
theorem a_largura_do_resolvente (i : ℕ) (C D : Cl) :
    (resolvente i C D).length ≤ C.length + D.length := …
```

**def** `TGLExt.OFechoTruncado.Existencia418.resolventes`

> Todos os resolventes, nas letras de `0` a `n − 1`: a seta só se faz entre uma cláusula
> que traz a letra `i` afirmada e outra que a traz negada.

```lean
def resolventes (n : ℕ) (f : Fm) : Fm :=
  (List.range n).flatMap fun i =>
    (f.filter fun C => decide ((i, true) ∈ C)).flatMap fun C =>
      (f.filter fun D => decide ((i, false) ∈ D)).map fun D => resolvente i C D
```

**def** `TGLExt.OFechoTruncado.Existencia418.passoK`

> Uma sucessão do fecho truncado em largura `k`.

```lean
def passoK (k n : ℕ) (f : Fm) : Fm :=
  f ++ (resolventes n f).filter fun C => decide (C.length ≤ k)
```

**theorem** `TGLExt.OFechoTruncado.Existencia418.ver_sse` (proof elided · prova elidida)

```lean
theorem ver_sse (f : Fm) (w : List Bool) :
    verificaNaFita f w = true ↔ ∀ C ∈ f, cumpre w C = true := …
```

**theorem** `TGLExt.OFechoTruncado.Existencia418.mem_resolventes` (proof elided · prova elidida)

```lean
theorem mem_resolventes (n : ℕ) (f : Fm) (E : Cl) (h : E ∈ resolventes n f) :
    ∃ i C D, C ∈ f ∧ D ∈ f ∧ E = resolvente i C D := …
```

**theorem** `TGLExt.OFechoTruncado.Existencia418.o_passo_guarda_as_leituras` (proof elided · prova elidida)

> Uma sucessão não ganha nem perde leitura.

```lean
theorem o_passo_guarda_as_leituras (k n : ℕ) (f : Fm) (w : List Bool) :
    verificaNaFita (passoK k n f) w = true ↔ verificaNaFita f w = true := …
```

**def** `TGLExt.OFechoTruncado.Existencia418.sucK`

> O fecho truncado em `t` sucessões.

```lean
def sucK (k n : ℕ) : ℕ → Fm → Fm
  | 0, f => f
  | t + 1, f => passoK k n (sucK k n t f)
```

**theorem** `TGLExt.OFechoTruncado.Existencia418.a_sucessao_guarda_o_sentido` (proof elided · prova elidida)

> Depois de `t` sucessões o sentido é o mesmo.

```lean
theorem a_sucessao_guarda_o_sentido (k n : ℕ) :
    ∀ (t : ℕ) (f : Fm), satisfazivel (sucK k n t f) ↔ satisfazivel f
  | 0, _ => Iff.rfl
  | t + 1, f => by
      have h1 : satisfazivel (passoK k n (sucK k n t f)) ↔ satisfazivel (sucK k n t f) := …
```

**theorem** `TGLExt.OFechoTruncado.Existencia418.o_fecho_truncado_e_correto` (proof elided · prova elidida)

> ★ O fecho truncado é correto: a cláusula vazia em alguma sucessão prova que a fórmula
> não tem Nome.

```lean
theorem o_fecho_truncado_e_correto (k n t : ℕ) (f : Fm)
    (h : ([] : Cl) ∈ sucK k n t f) : ¬ satisfazivel f := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.cumpre_de_letra` (proof elided · prova elidida)

```lean
theorem cumpre_de_letra (w : List Bool) (C : Cl) (p : ℕ × Bool) (hp : p ∈ C)
    (h : w[p.1]? = some p.2) : cumpre w C = true := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.letra_de_cumpre` (proof elided · prova elidida)

```lean
theorem letra_de_cumpre (w : List Bool) (C : Cl) (h : cumpre w C = true) :
    ∃ p, p ∈ C ∧ w[p.1]? = some p.2 := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.ultima` (proof elided · prova elidida)

```lean
theorem ultima (w : List Bool) (b : Bool) (m : ℕ) (hm : w.length = m) :
    (w ++ [b])[m]? = some b := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.antes` (proof elided · prova elidida)

```lean
theorem antes (w : List Bool) (b : Bool) (i : ℕ) (hi : i < w.length) :
    (w ++ [b])[i]? = w[i]? := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.mem_tira` (proof elided · prova elidida)

```lean
theorem mem_tira (i : ℕ) (b : Bool) (C : Cl) (p : ℕ × Bool) (h : p ∈ tira i b C) :
    p ∈ C ∧ ¬ (p.1 = i ∧ p.2 = b) := …
```

**def** `TGLExt.OFechoCompleto.Existencia418.saturado`

> `S` é sucessor de si mesmo nas letras abaixo de `n`.

```lean
def saturado (n : ℕ) (S : Set Cl) : Prop :=
  ∀ i, i < n → ∀ C, C ∈ S → ∀ D, D ∈ S → (i, true) ∈ C → (i, false) ∈ D →
    resolvente i C D ∈ S
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.um_passo` (proof elided · prova elidida)

> A leitura ganha uma letra.

```lean
theorem um_passo (n : ℕ) (S : Set Cl) (hsat : saturado n S) (m : ℕ) (hm : m < n)
    (w : List Bool) (hw : w.length = m)
    (ih : ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m) → cumpre w C = true) :
    ∃ b : Bool, ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m + 1) → cumpre (w ++ [b]) C = true := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.ate_m` (proof elided · prova elidida)

```lean
theorem ate_m (n : ℕ) (S : Set Cl) (hsat : saturado n S) (hv : ([] : Cl) ∉ S) :
    ∀ m : ℕ, m ≤ n → ∃ w : List Bool, w.length = m ∧
      ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m) → cumpre w C = true
  | 0, _ => by
      refine ⟨[], rfl, ?_⟩
      intro C hC hl
      cases C with
      | nil => exact absurd hC hv
      | cons p t => exact absurd (hl p List.mem_cons_self) (Nat.not_lt_zero _)
  | m + 1, hm => by
      obtain ⟨w, hw, ih⟩ := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.o_saturado_sem_vazia_tem_leitura` (proof elided · prova elidida)

> ★ O saturado sem a cláusula vazia tem leitura.

```lean
theorem o_saturado_sem_vazia_tem_leitura (n : ℕ) (S : Set Cl) (hsat : saturado n S)
    (hv : ([] : Cl) ∉ S) :
    ∃ w : List Bool, w.length = n ∧ ∀ C, C ∈ S → (∀ p ∈ C, p.1 < n) → cumpre w C = true := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.sucK_cresce` (proof elided · prova elidida)

```lean
theorem sucK_cresce (k n : ℕ) (f : Fm) (C : Cl) :
    ∀ (t d : ℕ), C ∈ sucK k n t f → C ∈ sucK k n (t + d) f
  | _, 0, h => h
  | t, d + 1, h => by
      have ih := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.mem_resolventes_intro` (proof elided · prova elidida)

```lean
theorem mem_resolventes_intro (n : ℕ) (g : Fm) (i : ℕ) (hi : i < n) (C D : Cl)
    (hC : C ∈ g) (hD : D ∈ g) (hCi : (i, true) ∈ C) (hDi : (i, false) ∈ D) :
    resolvente i C D ∈ resolventes n g := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.o_fecho_e_completo_onde_nao_corta` (proof elided · prova elidida)

> ★ O fecho é completo onde o truncamento não corta.

```lean
theorem o_fecho_e_completo_onde_nao_corta (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k)
    (hns : ¬ satisfazivel f) : ∃ t : ℕ, ([] : Cl) ∈ sucK k n t f := …
```

**theorem** `TGLExt.OFechoCompleto.Existencia418.a_resposta_esta_na_sucessao` (proof elided · prova elidida)

> ★ Onde o truncamento não corta, a resposta está na sucessão.

```lean
theorem a_resposta_esta_na_sucessao (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k) :
    (∃ t : ℕ, ([] : Cl) ∈ sucK k n t f) ↔ ¬ satisfazivel f := …
```

**def** `TGLExt.OFechoInteiro.Existencia418.lits`

> As letras com sinal sobre `n` postos.

```lean
def lits : ℕ → Cl
  | 0 => []
  | n + 1 => (n, true) :: (n, false) :: lits n
```

**theorem** `TGLExt.OFechoInteiro.Existencia418.lits_length`

```lean
theorem lits_length : ∀ n : ℕ, (lits n).length = 2 * n
  | 0 => rfl
  | n + 1 => by
      show ((n, true) :: (n, false) :: lits n).length = 2 * (n + 1)
      rw [List.length_cons, List.length_cons, lits_length n]
      omega
```

**theorem** `TGLExt.OFechoInteiro.Existencia418.mem_lits` (proof elided · prova elidida)

```lean
theorem mem_lits : ∀ (n i : ℕ) (b : Bool), i < n → (i, b) ∈ lits n
  | 0, _, _, h => absurd h (Nat.not_lt_zero _)
  | n + 1, i, b, h => by
      show (i, b) ∈ (n, true) :: (n, false) :: lits n
      by_cases hi : i = n
      · rw [hi]
        cases b
        · exact List.mem_cons_of_mem _ List.mem_cons_self
        · exact List.mem_cons_self
      · have h2 : (i, b) ∈ lits n := …
```

**theorem** `TGLExt.OFechoInteiro.Existencia418.a_clausula_sem_repeticao_e_curta` (proof elided · prova elidida)

```lean
theorem a_clausula_sem_repeticao_e_curta (n : ℕ) (C : Cl) (hnd : C.Nodup)
    (hlim : ∀ p ∈ C, p.1 < n) : C.length ≤ 2 * n := …
```

**theorem** `TGLExt.OFechoInteiro.Existencia418.lim_sucK` (proof elided · prova elidida)

> A sucessão não cria posto novo.

```lean
theorem lim_sucK (k n : ℕ) (f : Fm) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    ∀ t : ℕ, ∀ C ∈ sucK k n t f, ∀ p ∈ C, p.1 < n
  | 0 => hlim
  | t + 1 => by
      intro E hE p hp
      have ih := …
```

**theorem** `TGLExt.OFechoInteiro.Existencia418.a_largura_dois_n_nao_corta` (proof elided · prova elidida)

> Na largura `2n` o truncamento não corta.

```lean
theorem a_largura_dois_n_nao_corta (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    ∀ t : ℕ, ∀ E ∈ resolventes n (sucK (2 * n) n t f), E.length ≤ 2 * n := …
```

**theorem** `TGLExt.OFechoInteiro.Existencia418.a_resposta_esta_na_sucessao_inteira` (proof elided · prova elidida)

> ★ A resposta está na sucessão inteira: para toda fórmula sobre `n` postos.

```lean
theorem a_resposta_esta_na_sucessao_inteira (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    (∃ t : ℕ, ([] : Cl) ∈ sucK (2 * n) n t f) ↔ ¬ satisfazivel f := …
```

**def** `TGLExt.OPrazoDoFecho.Existencia418.listas`

> Todas as cláusulas de largura até `k` com letras de `A`.

```lean
def listas (A : Cl) : ℕ → List Cl
  | 0 => [[]]
  | k + 1 => [] :: A.flatMap fun a => (listas A k).map fun l => a :: l
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.mem_listas` (proof elided · prova elidida)

```lean
theorem mem_listas (A : Cl) : ∀ (k : ℕ) (l : Cl), l.length ≤ k → (∀ x ∈ l, x ∈ A) →
    l ∈ listas A k
  | 0, [], _, _ => List.mem_singleton.mpr rfl
  | 0, _ :: _, h, _ => absurd h (by simp)
  | k + 1, [], _, _ => by
      show ([] : Cl) ∈ [] :: A.flatMap fun a => (listas A k).map fun l => a :: l
      exact List.mem_cons_self
  | k + 1, a :: l, h, hA => by
      have hl : l.length ≤ k := …
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.flat_len`

```lean
theorem flat_len (L : List Cl) : ∀ A : Cl,
    (A.flatMap fun a => L.map fun l => a :: l).length = A.length * L.length
  | [] => by simp
  | a :: A => by
      rw [List.flatMap_cons, List.length_append, List.length_map, flat_len L A,
        List.length_cons]
      ring
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.listas_length` (proof elided · prova elidida)

```lean
theorem listas_length (A : Cl) : ∀ k : ℕ, (listas A k).length ≤ (A.length + 1) ^ k
  | 0 => by
      show ([[]] : List Cl).length ≤ (A.length + 1) ^ 0
      simp
  | k + 1 => by
      have ih := …
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.mem_res_n` (proof elided · prova elidida)

```lean
theorem mem_res_n (n : ℕ) (g : Fm) (E : Cl) (h : E ∈ resolventes n g) :
    ∃ i, i < n ∧ ∃ C, C ∈ g ∧ (i, true) ∈ C ∧ ∃ D, D ∈ g ∧ (i, false) ∈ D ∧
      E = resolvente i C D := …
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.passoK_sub` (proof elided · prova elidida)

```lean
theorem passoK_sub (k n : ℕ) (g g' : Fm) (h : ∀ C, C ∈ g → C ∈ g') (E : Cl)
    (hE : E ∈ passoK k n g) : E ∈ passoK k n g' := …
```

**def** `TGLExt.OPrazoDoFecho.Existencia418.est`

> Na sucessão `t` nada de novo aparece.

```lean
def est (k n : ℕ) (f : Fm) (t : ℕ) : Prop :=
  ∀ C, C ∈ sucK k n (t + 1) f → C ∈ sucK k n t f
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.est_passa` (proof elided · prova elidida)

```lean
theorem est_passa (k n : ℕ) (f : Fm) (t : ℕ) (h : est k n f t) : est k n f (t + 1) := …
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.est_fica`

```lean
theorem est_fica (k n : ℕ) (f : Fm) (j : ℕ) (h : est k n f j) :
    ∀ d : ℕ, est k n f (j + d)
  | 0 => h
  | d + 1 => est_passa k n f (j + d) (est_fica k n f j h d)
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.parado_fica`

```lean
theorem parado_fica (k n : ℕ) (f : Fm) (j : ℕ) (h : est k n f j) (C : Cl) :
    ∀ d : ℕ, C ∈ sucK k n (j + d) f → C ∈ sucK k n j f
  | 0, hC => hC
  | d + 1, hC => parado_fica k n f j h C d (est_fica k n f j h d C hC)
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.no_universo` (proof elided · prova elidida)

```lean
theorem no_universo (k n : ℕ) (f : Fm) :
    ∀ (t : ℕ) (C : Cl), C ∈ sucK k n t f → C ∈ f ∨ C.length ≤ k
  | 0, _, h => Or.inl h
  | t + 1, C, h => by
      have h' : C ∈ sucK k n t f ++
          (resolventes n (sucK k n t f)).filter (fun C => decide (C.length ≤ k)) := …
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.o_tamanho_do_fecho` (proof elided · prova elidida)

```lean
theorem o_tamanho_do_fecho (k n : ℕ) (f : Fm) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (t : ℕ) :
    (sucK k n t f).toFinset.card ≤ f.length + (2 * n + 1) ^ k := …
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.para_ou_cresce` (proof elided · prova elidida)

```lean
theorem para_ou_cresce (k n : ℕ) (f : Fm) :
    ∀ t : ℕ, (∃ j, j ≤ t ∧ est k n f j) ∨ t ≤ (sucK k n t f).toFinset.card
  | 0 => Or.inr (Nat.zero_le _)
  | t + 1 => by
      rcases para_ou_cresce k n f t with ⟨j, hj, hf⟩ | hc
      · exact Or.inl ⟨j, Nat.le_succ_of_le hj, hf⟩
      · by_cases hest : est k n f t
        · exact Or.inl ⟨t, Nat.le_succ t, hest⟩
        · right
          have hsub : (sucK k n t f).toFinset ⊆ (sucK k n (t + 1) f).toFinset := …
```

**def** `TGLExt.OPrazoDoFecho.Existencia418.prazo`

> O prazo do fecho truncado em largura `k`.

```lean
def prazo (k n : ℕ) (f : Fm) : ℕ := f.length + (2 * n + 1) ^ k + 1
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.a_sucessao_do_fecho_para` (proof elided · prova elidida)

> ★ A sucessão do fecho para dentro do prazo.

```lean
theorem a_sucessao_do_fecho_para (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : ∃ j, j ≤ prazo k n f ∧ est k n f j := …
```

**theorem** `TGLExt.OPrazoDoFecho.Existencia418.a_resposta_em_prazo_contado` (proof elided · prova elidida)

> ★ A resposta em prazo contado.

```lean
theorem a_resposta_em_prazo_contado (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k) :
    ([] : Cl) ∈ sucK k n (prazo k n f) f ↔ ¬ satisfazivel f := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.tira_cons_le` (proof elided · prova elidida)

```lean
theorem tira_cons_le (i : ℕ) (b : Bool) (p : ℕ × Bool) (C : Cl) :
    (tira i b (p :: C)).length ≤ (tira i b C).length + 1 := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.tira_cons_self` (proof elided · prova elidida)

```lean
theorem tira_cons_self (i : ℕ) (b : Bool) (C : Cl) :
    tira i b ((i, b) :: C) = tira i b C := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.tira_le` (proof elided · prova elidida)

```lean
theorem tira_le (i : ℕ) (b : Bool) (C : Cl) : (tira i b C).length ≤ C.length := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.tira_curta` (proof elided · prova elidida)

```lean
theorem tira_curta (i : ℕ) (b : Bool) :
    ∀ C : Cl, (i, b) ∈ C → (tira i b C).length + 1 ≤ C.length
  | [], h => by simp at h
  | p :: C, h => by
      by_cases hp : p = (i, b)
      · have e := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.a_seta_de_dois_lados_tem_dois_lados` (proof elided · prova elidida)

```lean
theorem a_seta_de_dois_lados_tem_dois_lados (i : ℕ) (C D : Cl) (hC : C.length ≤ 2)
    (hD : D.length ≤ 2) (hCi : (i, true) ∈ C) (hDi : (i, false) ∈ D) :
    (resolvente i C D).length ≤ 2 := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.dois_lados_na_sucessao` (proof elided · prova elidida)

```lean
theorem dois_lados_na_sucessao (n : ℕ) (f : Fm) (hw : ∀ C ∈ f, C.length ≤ 2) :
    ∀ t : ℕ, ∀ C ∈ sucK 2 n t f, C.length ≤ 2
  | 0 => hw
  | t + 1 => by
      intro C hC
      have hC' : C ∈ sucK 2 n t f ++
          (resolventes n (sucK 2 n t f)).filter (fun C => decide (C.length ≤ 2)) := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.no_triangulo_aberto_o_truncamento_nao_corta` (proof elided · prova elidida)

```lean
theorem no_triangulo_aberto_o_truncamento_nao_corta (n : ℕ) (f : Fm)
    (hw : ∀ C ∈ f, C.length ≤ 2) :
    ∀ t : ℕ, ∀ E ∈ resolventes n (sucK 2 n t f), E.length ≤ 2 := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.Existencia418.o_triangulo_aberto_em_prazo_contado` (proof elided · prova elidida)

> ★ O triângulo aberto em prazo contado.

```lean
theorem o_triangulo_aberto_em_prazo_contado (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hw : ∀ C ∈ f, C.length ≤ 2) :
    ([] : Cl) ∈ sucK 2 n (f.length + (2 * n + 1) ^ 2 + 1) f ↔ ¬ satisfazivel f := …
```

### `TGLExt.Existencia418.Link` · v419 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Link.lean)

**theorem** `Exist418.on_pr` (proof elided · prova elidida)

```lean
theorem on_pr (f : Formula) : answer f = true ↔ satisfazivel f := …
```

**theorem** `Exist418.bit_on_pr` (proof elided · prova elidida)

```lean
theorem bit_on_pr (f : Formula) : answer f = decideSAT f := …
```

**theorem** `Exist418.encoding_size` (proof elided · prova elidida)

```lean
theorem encoding_size (f : Formula) :
    (codificaSoFormula f).length = unary f + 2 := …
```

### `TGLExt.Existencia418.Local` · v419 · 31 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Local.lean)

**abbrev** `Exist418.Word`

```lean
abbrev Word := Nat → Bool
```

**abbrev** `Exist418.Clause`

```lean
abbrev Clause := List (Nat × Bool)
```

**abbrev** `Exist418.Formula`

```lean
abbrev Formula := List Clause
```

**abbrev** `Exist418.Row`

```lean
abbrev Row := List Bool
```

**structure** `Exist418.Factor`

```lean
structure Factor where
  scope : List Nat
  rows : List Row
  allow : Bool
  deriving Repr
```

**abbrev** `Exist418.DB`

```lean
abbrev DB := List Factor
```

**def** `Exist418.holds`

```lean
def holds (c : Factor) (x : Word) : Bool := c.rows.contains (c.scope.map x) == c.allow
```

**def** `Exist418.reads`

```lean
def reads (d : DB) (x : Word) := d.all (fun c => holds c x)
```

**def** `Exist418.encode`

```lean
def encode (c : Clause) : Factor := ⟨c.map Prod.fst, [c.map (fun p => !p.2)], false⟩
```

**def** `Exist418.litOK`

```lean
def litOK (x : Word) (c : Clause) := c.any fun p => x p.1 == p.2
```

**theorem** `Exist418.mismatch` (proof elided · prova elidida)

```lean
theorem mismatch (x : Word) (c : Clause) :
    (c.map Prod.fst).map x = c.map (fun p => !p.2) ↔ litOK x c = false := …
```

**theorem** `Exist418.encode_ok` (proof elided · prova elidida)

```lean
theorem encode_ok (x : Word) (c : Clause) : holds (encode c) x = litOK x c := …
```

**def** `Exist418.keys`

```lean
def keys : List Nat → List Row
  | [] => [[]]
  | _::vs => let r := keys vs; r.map (false :: ·) ++ r.map (true :: ·)
```

**theorem** `Exist418.keys_count` (proof elided · prova elidida)

```lean
theorem keys_count (s : List Nat) : (keys s).length = 2 ^ s.length := …
```

**theorem** `Exist418.keys_complete` (proof elided · prova elidida)

```lean
theorem keys_complete (s : List Nat) (x : Word) : s.map x ∈ keys s := …
```

**def** `Exist418.put`

```lean
def put (x : Word) (i : Nat) (b : Bool) : Word := fun j => if j = i then b else x j
```

**def** `Exist418.unpack`

```lean
def unpack : List Nat → Row → Word
  | i::s, b::r => put (unpack s r) i b
  | _, _ => fun _ => false
```

**theorem** `Exist418.recover` (proof elided · prova elidida)

```lean
theorem recover (s : List Nat) (x : Word) (j : Nat) (hj : j ∈ s) :
    unpack s (s.map x) j = x j := …
```

**def** `Exist418.uniq`

```lean
def uniq : List Nat → List Nat
  | [] => []
  | i::s => if s.contains i then uniq s else i :: uniq s
```

**theorem** `Exist418.mem_uniq` (proof elided · prova elidida)

```lean
theorem mem_uniq (s : List Nat) (j : Nat) : j ∈ uniq s ↔ j ∈ s := …
```

**def** `Exist418.support`

```lean
def support (d : DB) := d.flatMap Factor.scope
```

**def** `Exist418.bucket`

```lean
def bucket (i : Nat) (d : DB) := d.filter fun c => c.scope.contains i
```

**def** `Exist418.rest`

```lean
def rest (i : Nat) (d : DB) := d.filter fun c => !(c.scope.contains i)
```

**def** `Exist418.boundary`

```lean
def boundary (i : Nat) (d : DB) := uniq ((support (bucket i d)).filter fun j => j != i)
```

**def** `Exist418.localTest`

```lean
def localTest (i : Nat) (d : DB) (x : Word) :=
  reads (bucket i d) (put x i false) || reads (bucket i d) (put x i true)
```

**def** `Exist418.collect`

```lean
def collect (i : Nat) (d : DB) : Factor :=
  let s := boundary i d
  ⟨s, (keys s).filter (fun r => localTest i d (unpack s r)), true⟩
```

**def** `Exist418.step`

```lean
def step (i : Nat) (d : DB) := collect i d :: rest i d
```

**theorem** `Exist418.boundary_mem` (proof elided · prova elidida)

```lean
theorem boundary_mem (i j : Nat) (d : DB) :
    j ∈ boundary i d ↔ j ∈ support (bucket i d) ∧ j ≠ i := …
```

**theorem** `Exist418.local_reads` (proof elided · prova elidida)

```lean
theorem local_reads (d : DB) (x y : Word) (h : ∀ j ∈ support d, x j = y j) :
    reads d x = reads d y := …
```

**theorem** `Exist418.restore_local` (proof elided · prova elidida)

```lean
theorem restore_local (i : Nat) (d : DB) (x : Word) :
    localTest i d (unpack (boundary i d) ((boundary i d).map x)) = localTest i d x := …
```

**theorem** `Exist418.collect_ok` (proof elided · prova elidida)

```lean
theorem collect_ok (i : Nat) (d : DB) (x : Word) :
    holds (collect i d) x = localTest i d x := …
```

### `TGLExt.Existencia418.Multiplicity` · v419 · 41 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Multiplicity.lean)

> A support bound is not a bound on the length of the list.
>     Here the two input clauses are distinct, binary and non-tautological.

**abbrev** `Maximum418.Row`

```lean
abbrev Row := List (ℕ × Bool)
```

**abbrev** `Maximum418.Formula`

```lean
abbrev Formula := List Row
```

**def** `Maximum418.pair`

```lean
def pair : Formula := [[(1,true),(0,false)],[(1,false),(0,true)]]
```

**def** `Maximum418.seed`

```lean
def seed : Row := [(0,false),(0,true)]
```

**theorem** `Maximum418.self_row` (proof elided · prova elidida)

```lean
theorem self_row : resolvente 0 seed seed = seed := …
```

**def** `Maximum418.copies`

```lean
def copies : Formula → ℕ
  | [] => 0
  | c::f => if c = seed then copies f + 1 else copies f
```

**theorem** `Maximum418.copies_le` (proof elided · prova elidida)

```lean
theorem copies_le (f : Formula) : copies f ≤ f.length := …
```

**theorem** `Maximum418.copies_add` (proof elided · prova elidida)

```lean
theorem copies_add (a b : Formula) : copies (a++b) = copies a + copies b := …
```

**theorem** `Maximum418.copies_keep` (proof elided · prova elidida)

```lean
theorem copies_keep (p : Row → Bool) (hp : p seed = true) (a : Formula) :
    copies (a.filter p) = copies a := …
```

**theorem** `Maximum418.inner` (proof elided · prova elidida)

```lean
theorem inner (b : Formula) : copies b ≤ copies (b.map (resolvente 0 seed)) := …
```

**theorem** `Maximum418.outer` (proof elided · prova elidida)

```lean
theorem outer (a b : Formula) :
    copies a * copies b ≤ copies (a.flatMap (fun c => b.map (resolvente 0 c))) := …
```

**theorem** `Maximum418.axis` (proof elided · prova elidida)

```lean
theorem axis (f : Formula) :
    copies f * copies f ≤ copies (resolventes 2 f) := …
```

**theorem** `Maximum418.growth` (proof elided · prova elidida)

```lean
theorem growth (f : Formula) :
    copies f + copies f * copies f ≤ copies (passoK 2 2 f) := …
```

**theorem** `Maximum418.positive_input` (proof elided · prova elidida)

```lean
theorem positive_input : satisfazivel pair := …
```

**theorem** `Maximum418.raw_multiplicity` (proof elided · prova elidida)

```lean
theorem raw_multiplicity (t : ℕ) :
    2^(2^t) ≤ copies (sucK 2 2 (t+2) pair) := …
```

**theorem** `Maximum418.raw_length` (proof elided · prova elidida)

```lean
theorem raw_length (t : ℕ) :
    2^(2^t) ≤ (sucK 2 2 (t+2) pair).length := …
```

**theorem** `Maximum418.two_indices` (proof elided · prova elidida)

```lean
theorem two_indices : ∀ c ∈ pair, ∀ p ∈ c, p.1 < 2 := …
```

**theorem** `Maximum418.first_stable` (proof elided · prova elidida)

```lean
theorem first_stable : est 2 2 pair 1 := …
```

**theorem** `Maximum418.three_only` (proof elided · prova elidida)

```lean
theorem three_only (t : ℕ) :
    (sucK 2 2 (1+t) pair).toFinset.card ≤ 3 := …
```

**theorem** `Maximum418.support_and_list` (proof elided · prova elidida)

```lean
theorem support_and_list (t : ℕ) :
    (sucK 2 2 (t+2) pair).toFinset.card ≤ 3 ∧
    2^(2^t) ≤ (sucK 2 2 (t+2) pair).length := …
```

**theorem** `Maximum418.at_deadline` (proof elided · prova elidida)

```lean
theorem at_deadline :
    (∃ j, j ≤ prazo 2 2 pair ∧ est 2 2 pair j) ∧
    2^(2^26) ≤ (sucK 2 2 (prazo 2 2 pair) pair).length := …
```

**def** `Maximum418.uniqueRun`

> Deduplicate entire rows before issuing the next round.

```lean
def uniqueRun (k n : ℕ) (f : Formula) : ℕ → Formula
  | 0 => f.dedup
  | t+1 => (passoK k n (uniqueRun k n f t)).dedup
```

**theorem** `Maximum418.same_rows` (proof elided · prova elidida)

```lean
theorem same_rows (k n : ℕ) (f : Formula) (t : ℕ) (c : Row) :
    c ∈ uniqueRun k n f t ↔ c ∈ sucK k n t f := …
```

**theorem** `Maximum418.unique_bound` (proof elided · prova elidida)

```lean
theorem unique_bound (k n : ℕ) (f : Formula) (lim : ∀ c ∈ f, ∀ p ∈ c, p.1 < n) (t : ℕ) :
    (uniqueRun k n f t).length ≤ f.length + (2*n+1)^k := …
```

**theorem** `Maximum418.unique_binary` (proof elided · prova elidida)

```lean
theorem unique_binary (n : ℕ) (f : Formula) (lim : ∀ c ∈ f, ∀ p ∈ c, p.1 < n)
    (hw : ∀ c ∈ f, c.length ≤ 2) :
    [] ∈ uniqueRun 2 n f (prazo 2 n f) ↔ ¬ satisfazivel f := …
```

**theorem** `Maximum418.flat_bound` (proof elided · prova elidida)

```lean
theorem flat_bound {α β : Type} (a : List α) (g : α → List β) (m : ℕ)
    (h : ∀ x, (g x).length ≤ m) : (a.flatMap g).length ≤ a.length * m := …
```

**theorem** `Maximum418.pairs_bound` (proof elided · prova elidida)

```lean
theorem pairs_bound (n : ℕ) (f : Formula) :
    (resolventes n f).length ≤ n * (f.length * f.length) := …
```

**theorem** `Maximum418.one_round_bound` (proof elided · prova elidida)

```lean
theorem one_round_bound (k n : ℕ) (f : Formula) (lim : ∀ c ∈ f, ∀ p ∈ c, p.1 < n) (t : ℕ) :
    let q := …
```

**def** `Maximum418.alphabet`

```lean
def alphabet (w i : ℕ) : Row :=
  (lits w).map fun p => (i + 1 + p.1 - w, p.2)
```

**theorem** `Maximum418.alphabet_length` (proof elided · prova elidida)

```lean
theorem alphabet_length (w i : ℕ) : (alphabet w i).length = 2*w := …
```

**theorem** `Maximum418.alphabet_mem` (proof elided · prova elidida)

```lean
theorem alphabet_mem {i w : ℕ} {p : ℕ × Bool} (a : p.1 ≤ i) (b : i < p.1+w) :
    p ∈ alphabet w i := …
```

**theorem** `Maximum418.resolution_scope` (proof elided · prova elidida)

```lean
theorem resolution_scope (w k n : ℕ) (f : Formula) (hj : ∀ c ∈ f, janelaC w c)
    (t : ℕ) (e : Row) (he : e ∈ resolventes n (sucK k n t f)) :
    ∃ i < n, e ⊆ alphabet w i ∧ e.length ≤ 2*w := …
```

**theorem** `Maximum418.tight_width` (proof elided · prova elidida)

```lean
theorem tight_width (w n : ℕ) (f : Formula) (hj : ∀ c ∈ f, janelaC w c) :
    ∀ t : ℕ, ∀ e ∈ resolventes n (sucK (2*w) n t f), e.length ≤ 2*w := …
```

**def** `Maximum418.catalog`

```lean
def catalog (w n : ℕ) (f : Formula) : Formula :=
  f ++ (List.range n).flatMap (fun i => listas (alphabet w i) (2*w))
```

**def** `Maximum418.cap`

```lean
def cap (w n : ℕ) (f : Formula) := f.length + n*(2*w+1)^(2*w)
```

**theorem** `Maximum418.catalog_length` (proof elided · prova elidida)

```lean
theorem catalog_length (w n : ℕ) (f : Formula) : (catalog w n f).length ≤ cap w n f := …
```

**theorem** `Maximum418.in_catalog` (proof elided · prova elidida)

```lean
theorem in_catalog (w k n : ℕ) (f : Formula) (hj : ∀ c ∈ f, janelaC w c) (t : ℕ) :
    sucK k n t f ⊆ catalog w n f := …
```

**theorem** `Maximum418.support_bound` (proof elided · prova elidida)

```lean
theorem support_bound (w k n : ℕ) (f : Formula) (hj : ∀ c ∈ f, janelaC w c) (t : ℕ) :
    (sucK k n t f).toFinset.card ≤ cap w n f := …
```

**theorem** `Maximum418.window_round` (proof elided · prova elidida)

```lean
theorem window_round (w k n : ℕ) (f : Formula) (hj : ∀ c ∈ f, janelaC w c) (t : ℕ) :
    (uniqueRun k n f t).length ≤ cap w n f ∧
    (resolventes n (uniqueRun k n f t)).length ≤ n*(cap w n f * cap w n f) := …
```

**theorem** `Maximum418.early_stability` (proof elided · prova elidida)

```lean
theorem early_stability (w k n : ℕ) (f : Formula) (hj : ∀ c ∈ f, janelaC w c) :
    ∃ j, j ≤ cap w n f + 1 ∧ est k n f j := …
```

**theorem** `Maximum418.window_decision` (proof elided · prova elidida)

```lean
theorem window_decision (w n : ℕ) (f : Formula)
    (lim : ∀ c ∈ f, ∀ p ∈ c, p.1 < n) (hj : ∀ c ∈ f, janelaC w c) :
    [] ∈ uniqueRun (2*w) n f (cap w n f + 1) ↔ ¬ satisfazivel f := …
```

### `TGLExt.Existencia418.Narrow` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Narrow.lean)

**def** `Exist418.down`

```lean
def down : Nat → List Nat
  | 0 => []
  | k+1 => k::down k
```

**theorem** `Exist418.down_length` (proof elided · prova elidida)

```lean
theorem down_length (k : Nat) : (down k).length = k := …
```

**theorem** `Exist418.down_mem` (proof elided · prova elidida)

```lean
theorem down_mem (i k : Nat) : i ∈ down k ↔ i < k := …
```

**theorem** `Exist418.uniq_nodup` (proof elided · prova elidida)

```lean
theorem uniq_nodup (s : List Nat) : (uniq s).Nodup := …
```

**def** `Exist418.edgeIndex`

```lean
def edgeIndex (n i : Nat) := (i - (n+1))/2
```

**def** `Exist418.lower`

```lean
def lower (n i j : Nat) : Prop :=
  if i ≤ n then i = j+1
  else j ≤ n ∧ (j = edgeIndex n i ∨ j = edgeIndex n i + 1)
```

**def** `Exist418.aligned`

```lean
def aligned (n k : Nat) (d : DB) : Prop :=
  (∀ j ∈ support d, j < k) ∧
  ∀ c ∈ d, ∀ i ∈ c.scope, ∀ j ∈ c.scope, j < i → lower n i j
```

**theorem** `Exist418.neighbors` (proof elided · prova elidida)

```lean
theorem neighbors (n i : Nat) (d : DB) (h : aligned n (i+1) d)
    (j : Nat) (hj : j ∈ boundary i d) : lower n i j := …
```

**theorem** `Exist418.alignment_step` (proof elided · prova elidida)

```lean
theorem alignment_step (n i : Nat) (d : DB) (h : aligned n (i+1) d) :
    aligned n i (step i d) := …
```

**theorem** `Exist418.width_two` (proof elided · prova elidida)

```lean
theorem width_two (n k : Nat) (d : DB) (h : aligned n k d) :
    width (down k) d ≤ 2 := …
```

**theorem** `Exist418.linear_volume` (proof elided · prova elidida)

```lean
theorem linear_volume (n k : Nat) (d : DB) (h : aligned n k d) :
    volume (down k) d ≤ 2*k + 2*(k-(n+1)) - 1 := …
```

**def** `Exist418.localChain`

```lean
def localChain (n : Nat) : Formula :=
  [(0,true)] :: [(n,false)] ::
    (List.range n).flatMap (fun i =>
      let c := fun (s : Bool) =>
        [(i,false),(n+1+2*i+s.toNat,true),(i+1,true)]
      [c false,c true])
```

**theorem** `Exist418.chain_aligned` (proof elided · prova elidida)

```lean
theorem chain_aligned (n : Nat) : aligned n (3*n+1) ((localChain n).map encode) := …
```

**theorem** `Exist418.same_chain` (proof elided · prova elidida)

```lean
theorem same_chain (n : Nat) :
    width (down (3*n+1)) ((localChain n).map encode) ≤ 2 ∧
    volume (down (3*n+1)) ((localChain n).map encode) ≤ 10*n+1 ∧
    (check (down (3*n+1)) ((localChain n).map encode) = true ↔ finiteSAT (localChain n)) := …
```

### `TGLExt.Existencia418.Padded` · v419 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Padded.lean)

**def** `compareUniverse`

```lean
def compareUniverse (n : Nat) :=
  let f := newLabels n
  let d := f.map encode
  let live := down (3*n+1)
  let all := both f
  (n, unary f, estimate (choose live live.reverse d) (skeleton d),
    estimate all (skeleton d), volume all d, readBoth f)
```

### `TGLExt.Existencia418.Plan` · v419 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Plan.lean)

**def** `Exist418.blank`

```lean
def blank (c : Factor) : Factor := ⟨c.scope,[],false⟩
```

**def** `Exist418.skeleton`

```lean
def skeleton (d : DB) := d.map blank
```

**def** `Exist418.dry`

```lean
def dry (i : Nat) (d : DB) : DB := ⟨boundary i d,[],false⟩ :: rest i d
```

**theorem** `Exist418.shape_support` (proof elided · prova elidida)

```lean
theorem shape_support (d : DB) : support (skeleton d) = support d := …
```

**theorem** `Exist418.shape_parts` (proof elided · prova elidida)

```lean
theorem shape_parts (i : Nat) (d : DB) :
    bucket i (skeleton d) = skeleton (bucket i d) ∧
    rest i (skeleton d) = skeleton (rest i d) := …
```

**theorem** `Exist418.shape_boundary` (proof elided · prova elidida)

```lean
theorem shape_boundary (i : Nat) (d : DB) :
    boundary i (skeleton d) = boundary i d := …
```

**theorem** `Exist418.dry_step` (proof elided · prova elidida)

```lean
theorem dry_step (i : Nat) (d : DB) : dry i (skeleton d) = skeleton (step i d) := …
```

**def** `Exist418.estimate`

```lean
def estimate : List Nat → DB → Nat
  | [], _ => 0
  | i::s, d => 2 ^ (boundary i d).length + estimate s (dry i d)
```

**theorem** `Exist418.forecast` (proof elided · prova elidida)

```lean
theorem forecast (s : List Nat) (d : DB) : estimate s (skeleton d) = volume s d := …
```

**def** `Exist418.sizeShape`

```lean
def sizeShape (d : DB) := 1 + d.length + (support d).length
```

**def** `Exist418.setup`

```lean
def setup : List Nat → DB → Nat
  | [], _ => 0
  | i::s, d => (sizeShape d)^2 + setup s (dry i d)
```

**theorem** `Exist418.dry_storage` (proof elided · prova elidida)

```lean
theorem dry_storage (i : Nat) (d : DB) : sizeShape (dry i d) ≤ sizeShape d + 1 := …
```

**theorem** `Exist418.setup_bound` (proof elided · prova elidida)

```lean
theorem setup_bound (s : List Nat) (d : DB) (b : Nat)
    (h : sizeShape d + s.length ≤ b) : setup s d ≤ s.length*b^2 := …
```

**def** `Exist418.choose`

```lean
def choose (s t : List Nat) (d : DB) :=
  if estimate s (skeleton d) ≤ estimate t (skeleton d) then s else t
```

**theorem** `Exist418.min_volume` (proof elided · prova elidida)

```lean
theorem min_volume (s t : List Nat) (d : DB) :
    volume (choose s t d) d = min (volume s d) (volume t d) := …
```

**theorem** `Exist418.choice_member` (proof elided · prova elidida)

```lean
theorem choice_member (s t : List Nat) (d : DB) : choose s t d = s ∨ choose s t d = t := …
```

**def** `Exist418.both`

```lean
def both (f : Formula) := let s := down (unary f); choose s s.reverse (f.map encode)
```

**def** `Exist418.readBoth`

```lean
def readBoth (f : Formula) := check (both f) (f.map encode)
```

**theorem** `Exist418.both_length` (proof elided · prova elidida)

```lean
theorem both_length (f : Formula) : (both f).length = unary f := …
```

**theorem** `Exist418.both_exact` (proof elided · prova elidida)

```lean
theorem both_exact (f : Formula) : readBoth f = true ↔ finiteSAT f := …
```

**def** `Exist418.pairedCost`

```lean
def pairedCost (f : Formula) :=
  let d := f.map encode
  let s := down (unary f)
  setup s (skeleton d) + setup s.reverse (skeleton d) +
    ((loadDB d)^2 + bill (both f) d)
```

**def** `Exist418.pairedPoly`

```lean
def pairedPoly (m k : Nat) := 2*(m*(1+2*m)^2) + poly m k
```

**theorem** `Exist418.paired_cost` (proof elided · prova elidida)

```lean
theorem paired_cost (f : Formula) (k : Nat)
    (h : min (volume (down (unary f)) (f.map encode))
      (volume (down (unary f)).reverse (f.map encode)) ≤ k) :
    pairedCost f ≤ pairedPoly (unary f) k := …
```

**theorem** `Exist418.paired_window` (proof elided · prova elidida)

```lean
theorem paired_window (w a : Nat) (f : Formula) (h : Window w f)
    (hw : 2^(w-1) ≤ (unary f+1)^a) :
    pairedCost f ≤ pairedPoly (unary f) (unary f * (unary f+1)^a) := …
```

### `TGLExt.Existencia418.Pr.Multiplicity` · v419 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Pr/Multiplicity.lean)

> A support bound is not a bound on the length of the list.
>     Here the two input clauses are distinct, binary and non-tautological.

**abbrev** `Deadline418.Row`

```lean
abbrev Row := List (ℕ × Bool)
```

**abbrev** `Deadline418.Formula`

```lean
abbrev Formula := List Row
```

**def** `Deadline418.pair`

```lean
def pair : Formula := [[(1,true),(0,false)],[(1,false),(0,true)]]
```

**def** `Deadline418.seed`

```lean
def seed : Row := [(0,false),(0,true)]
```

**theorem** `Deadline418.self_row` (proof elided · prova elidida)

```lean
theorem self_row : resolvente 0 seed seed = seed := …
```

**def** `Deadline418.copies`

```lean
def copies : Formula → ℕ
  | [] => 0
  | c::f => if c = seed then copies f + 1 else copies f
```

**theorem** `Deadline418.copies_le` (proof elided · prova elidida)

```lean
theorem copies_le (f : Formula) : copies f ≤ f.length := …
```

**theorem** `Deadline418.copies_add` (proof elided · prova elidida)

```lean
theorem copies_add (a b : Formula) : copies (a++b) = copies a + copies b := …
```

**theorem** `Deadline418.copies_keep` (proof elided · prova elidida)

```lean
theorem copies_keep (p : Row → Bool) (hp : p seed = true) (a : Formula) :
    copies (a.filter p) = copies a := …
```

**theorem** `Deadline418.inner` (proof elided · prova elidida)

```lean
theorem inner (b : Formula) : copies b ≤ copies (b.map (resolvente 0 seed)) := …
```

**theorem** `Deadline418.outer` (proof elided · prova elidida)

```lean
theorem outer (a b : Formula) :
    copies a * copies b ≤ copies (a.flatMap (fun c => b.map (resolvente 0 c))) := …
```

**theorem** `Deadline418.axis` (proof elided · prova elidida)

```lean
theorem axis (f : Formula) :
    copies f * copies f ≤ copies (resolventes 2 f) := …
```

**theorem** `Deadline418.growth` (proof elided · prova elidida)

```lean
theorem growth (f : Formula) :
    copies f + copies f * copies f ≤ copies (passoK 2 2 f) := …
```

**theorem** `Deadline418.positive_input` (proof elided · prova elidida)

```lean
theorem positive_input : satisfazivel pair := …
```

**theorem** `Deadline418.raw_multiplicity` (proof elided · prova elidida)

```lean
theorem raw_multiplicity (t : ℕ) :
    2^(2^t) ≤ copies (sucK 2 2 (t+2) pair) := …
```

**theorem** `Deadline418.raw_length` (proof elided · prova elidida)

```lean
theorem raw_length (t : ℕ) :
    2^(2^t) ≤ (sucK 2 2 (t+2) pair).length := …
```

**theorem** `Deadline418.two_indices` (proof elided · prova elidida)

```lean
theorem two_indices : ∀ c ∈ pair, ∀ p ∈ c, p.1 < 2 := …
```

**theorem** `Deadline418.support_and_list` (proof elided · prova elidida)

```lean
theorem support_and_list (t : ℕ) :
    (sucK 2 2 (t+2) pair).toFinset.card ≤ 27 ∧
    2^(2^t) ≤ (sucK 2 2 (t+2) pair).length := …
```

**theorem** `Deadline418.at_deadline` (proof elided · prova elidida)

```lean
theorem at_deadline :
    (∃ j, j ≤ prazo 2 2 pair ∧ est 2 2 pair j) ∧
    2^(2^26) ≤ (sucK 2 2 (prazo 2 2 pair) pair).length := …
```

**def** `Deadline418.uniqueRun`

> Deduplicate entire rows before issuing the next round.

```lean
def uniqueRun (k n : ℕ) (f : Formula) : ℕ → Formula
  | 0 => f.dedup
  | t+1 => (passoK k n (uniqueRun k n f t)).dedup
```

**theorem** `Deadline418.same_rows` (proof elided · prova elidida)

```lean
theorem same_rows (k n : ℕ) (f : Formula) (t : ℕ) (c : Row) :
    c ∈ uniqueRun k n f t ↔ c ∈ sucK k n t f := …
```

**theorem** `Deadline418.unique_bound` (proof elided · prova elidida)

```lean
theorem unique_bound (k n : ℕ) (f : Formula) (lim : ∀ c ∈ f, ∀ p ∈ c, p.1 < n) (t : ℕ) :
    (uniqueRun k n f t).length ≤ f.length + (2*n+1)^k := …
```

**theorem** `Deadline418.unique_binary` (proof elided · prova elidida)

```lean
theorem unique_binary (n : ℕ) (f : Formula) (lim : ∀ c ∈ f, ∀ p ∈ c, p.1 < n)
    (hw : ∀ c ∈ f, c.length ≤ 2) :
    [] ∈ uniqueRun 2 n f (prazo 2 n f) ↔ ¬ satisfazivel f := …
```

**theorem** `Deadline418.flat_bound` (proof elided · prova elidida)

```lean
theorem flat_bound {α β : Type} (a : List α) (g : α → List β) (m : ℕ)
    (h : ∀ x, (g x).length ≤ m) : (a.flatMap g).length ≤ a.length * m := …
```

**theorem** `Deadline418.pairs_bound` (proof elided · prova elidida)

```lean
theorem pairs_bound (n : ℕ) (f : Formula) :
    (resolventes n f).length ≤ n * (f.length * f.length) := …
```

**theorem** `Deadline418.one_round_bound` (proof elided · prova elidida)

```lean
theorem one_round_bound (k n : ℕ) (f : Formula) (lim : ∀ c ∈ f, ∀ p ∈ c, p.1 < n) (t : ℕ) :
    let q := …
```

### `TGLExt.Existencia418.Reflect` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Reflect.lean)

**def** `Exist418.mirror`

```lean
def mirror (m : Nat) (f : Formula) : Formula :=
  f.map fun c => c.map (fun p => (m-p.1,p.2))
```

**theorem** `Exist418.involution` (proof elided · prova elidida)

```lean
theorem involution (m : Nat) (f : Formula) (h : ∀ c ∈ f, ∀ p ∈ c, p.1 ≤ m) :
    mirror m (mirror m f) = f := …
```

**theorem** `Exist418.pull_model` (proof elided · prova elidida)

```lean
theorem pull_model (m : Nat) (f : Formula) : finiteSAT (mirror m f) → finiteSAT f := …
```

**theorem** `Exist418.finite_mirror` (proof elided · prova elidida)

```lean
theorem finite_mirror (m : Nat) (f : Formula) (h : ∀ c ∈ f, ∀ p ∈ c, p.1 ≤ m) :
    finiteSAT (mirror m f) ↔ finiteSAT f := …
```

**theorem** `Exist418.local_bound` (proof elided · prova elidida)

```lean
theorem local_bound (n : Nat) : ∀ c ∈ localChain n, ∀ p ∈ c, p.1 ≤ 3*n := …
```

**def** `Exist418.newLabels`

```lean
def newLabels (n : Nat) : Formula :=
  [(3*n-0,true)] :: [(3*n-n,false)] ::
    (List.range n).flatMap (fun i =>
      let c := fun (s : Bool) =>
        [(3*n-i,false),(3*n-(n+1+2*i+s.toNat),true),(3*n-(i+1),true)]
      [c false,c true])
```

**theorem** `Exist418.relabel` (proof elided · prova elidida)

```lean
theorem relabel (n : Nat) : mirror (3*n) (localChain n) = newLabels n := …
```

**theorem** `Exist418.undo` (proof elided · prova elidida)

```lean
theorem undo (n : Nat) : mirror (3*n) (newLabels n) = localChain n := …
```

**theorem** `Exist418.same_bit` (proof elided · prova elidida)

```lean
theorem same_bit (n : Nat) : finiteSAT (newLabels n) ↔ finiteSAT (localChain n) := …
```

**theorem** `Exist418.front_load_cons` (proof elided · prova elidida)

```lean
theorem front_load_cons (c : Clause) (d : DB) :
    loadDB (encode c::d) = loadDB d + c.length + 2 := …
```

**theorem** `Exist418.front_load_edges` (proof elided · prova elidida)

```lean
theorem front_load_edges (n : Nat) (l : List Nat) :
    loadDB (((l.flatMap fun i =>
      [[(i,false),(n+1+2*i+false.toNat,true),(i+1,true)], [(i,false),(n+1+2*i+true.toNat,true),(i+1,true)]])).map encode) = 10*l.length + 1 := …
```

**theorem** `Exist418.front_chain_load` (proof elided · prova elidida)

```lean
theorem front_chain_load (n : Nat) :
    loadDB ((localChain n).map encode) = 10*n+7 := …
```

**def** `Exist418.frontPaidDown`

```lean
def frontPaidDown (k : Nat) (f : Formula) :=
  let d := f.map encode
  (loadDB d)^2 + bill (down k) d
```

**theorem** `Exist418.cheap` (proof elided · prova elidida)

```lean
theorem cheap (n : Nat) : frontPaidDown (3*n+1) (localChain n) ≤ (6*n+4)*(30*n+9)^2 := …
```

### `TGLExt.Existencia418.Route` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Route.lean)

**def** `Exist418.binary`

```lean
def binary (f : Formula) := f.all (fun c => decide (c.length ≤ 2))
```

**theorem** `Exist418.is_binary` (proof elided · prova elidida)

```lean
theorem is_binary (f : Formula) : binary f = true ↔ ∀ c ∈ f, c.length ≤ 2 := …
```

**def** `Exist418.smallRead`

```lean
def smallRead (f : Formula) : Bool :=
  let m := unary f
  decide ([] ∉ Maximum418.uniqueRun 2 m f (prazo 2 m f))
```

**def** `Exist418.route`

```lean
def route (f : Formula) := if binary f then smallRead f else readBoth f
```

**theorem** `Exist418.route_correct` (proof elided · prova elidida)

```lean
theorem route_correct (f : Formula) : route f = true ↔ satisfazivel f := …
```

**def** `Exist418.catalog`

```lean
def catalog (m : Nat) := m + (2*m+1)^2
```

**def** `Exist418.binaryReserve`

```lean
def binaryReserve (m : Nat) := (catalog m+1) * (m*(catalog m*catalog m))
```

**theorem** `Exist418.binary_work` (proof elided · prova elidida)

```lean
theorem binary_work (f : Formula) (t : Nat) :
    prazo 2 (unary f) f ≤ catalog (unary f)+1 ∧
    (resolventes (unary f) (Maximum418.uniqueRun 2 (unary f) f t)).length ≤
      unary f * (catalog (unary f)*catalog (unary f)) := …
```

**def** `Exist418.routeCharge`

```lean
def routeCharge (f : Formula) := (unary f+1)^2 +
  if binary f then binaryReserve (unary f) else pairedCost f
```

**theorem** `Exist418.binary_polynomial` (proof elided · prova elidida)

```lean
theorem binary_polynomial (f : Formula) (h : ∀ c ∈ f, c.length ≤ 2) :
    routeCharge f = (unary f+1)^2 + binaryReserve (unary f) := …
```

**theorem** `Exist418.route_window` (proof elided · prova elidida)

```lean
theorem route_window (w a : Nat) (f : Formula) (h : ∀ c ∈ f, janelaC w c)
    (hw : 2^(w-1) ≤ (unary f+1)^a) :
    routeCharge f ≤ (unary f+1)^2 + binaryReserve (unary f) +
      pairedPoly (unary f) (unary f * (unary f+1)^a) := …
```

**theorem** `Exist418.explicit_counterfamily` (proof elided · prova elidida)

```lean
theorem explicit_counterfamily (n : Nat) (h : 2 ≤ n) :
    (∀ c ∈ triples n, c.length = 3) ∧
    unary (triples n) ≤ n*n*(3*n+2) ∧
    route (triples n) = true ∧
    2^(n-1) ≤ routeCharge (triples n) := …
```

### `TGLExt.Existencia418.Tape` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Tape.lean)

**def** `Exist418.finiteSAT`

```lean
def finiteSAT (f : Formula) : Prop :=
  ∃ w : List Bool, (f.all fun c => c.any fun p => w[p.1]? == some p.2) = true
```

**def** `Exist418.slots`

```lean
def slots (f : Formula) := (support (f.map encode)).length
```

**def** `Exist418.unary`

```lean
def unary (f : Formula) :=
  (f.map fun c => 1 + (c.map fun p => p.1 + 1).sum).sum
```

**theorem** `Exist418.unary_cons` (proof elided · prova elidida)

```lean
theorem unary_cons (c : Clause) (f : Formula) :
    unary (c::f) = 1 + (c.map fun p => p.1 + 1).sum + unary f := …
```

**theorem** `Exist418.len_bound` (proof elided · prova elidida)

```lean
theorem len_bound (c : Clause) :
    c.length ≤ (c.map fun p => p.1 + 1).sum := …
```

**theorem** `Exist418.fit` (proof elided · prova elidida)

```lean
theorem fit (f : Formula) : f.length + slots f ≤ unary f := …
```

**theorem** `Exist418.bound_index` (proof elided · prova elidida)

```lean
theorem bound_index (f : Formula) (c : Clause) (hc : c ∈ f) (p : Nat × Bool) (hp : p ∈ c) :
    p.1 < unary f := …
```

**theorem** `Exist418.finite_iff` (proof elided · prova elidida)

```lean
theorem finite_iff (f : Formula) : answer f = true ↔ finiteSAT f := …
```

### `TGLExt.Existencia418.Three` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Three.lean)

**def** `Exist418.mark`

```lean
def mark (n : Nat) (c : Clause) : Clause := (n,c.head? == some (0,false)) :: c
```

**def** `Exist418.triples`

```lean
def triples (n : Nat) := (dense n).map (mark n)
```

**theorem** `Exist418.triples_sat` (proof elided · prova elidida)

```lean
theorem triples_sat (n : Nat) : finiteSAT (triples n) := …
```

**theorem** `Exist418.triples_width` (proof elided · prova elidida)

```lean
theorem triples_width (n : Nat) : ∀ c ∈ triples n, c.length = 3 := …
```

**theorem** `Exist418.triples_size` (proof elided · prova elidida)

```lean
theorem triples_size (n : Nat) : unary (triples n) ≤ n*n*(3*n+2) := …
```

**theorem** `Exist418.triples_clique` (proof elided · prova elidida)

```lean
theorem triples_clique (n : Nat) : clique n (triples n) := …
```

**theorem** `Exist418.triples_obstruction` (proof elided · prova elidida)

```lean
theorem triples_obstruction (n : Nat) (hn : 2 ≤ n) :
    (∃ c ∈ triples n, 2 < c.length) ∧ 2^(n-1) ≤ pairedCost (triples n) := …
```

### `TGLExt.Existencia418.Transfer` · v419 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Transfer.lean)

**def** `Exist418.inv`

```lean
def inv (m j : Nat) := if j ≤ m then m-j else j
```

**theorem** `Exist418.inv_cancel` (proof elided · prova elidida)

```lean
theorem inv_cancel (m i : Nat) : inv m (inv m i) = i := …
```

**theorem** `Exist418.inv_eq` (proof elided · prova elidida)

```lean
theorem inv_eq (m i j : Nat) : inv m i = inv m j ↔ i=j := …
```

**theorem** `Exist418.inv_contains` (proof elided · prova elidida)

```lean
theorem inv_contains (m i : Nat) (s : List Nat) :
    (s.map (inv m)).contains (inv m i) = s.contains i := …
```

**theorem** `Exist418.uniq_map` (proof elided · prova elidida)

```lean
theorem uniq_map (m : Nat) (s : List Nat) :
    uniq (s.map (inv m)) = (uniq s).map (inv m) := …
```

**def** `Exist418.flipRow`

```lean
def flipRow (m : Nat) (c : Factor) : Factor := ⟨c.scope.map (inv m),[],false⟩
```

**def** `Exist418.flipDB`

```lean
def flipDB (m : Nat) (d : DB) := d.map (flipRow m)
```

**theorem** `Exist418.flip_support` (proof elided · prova elidida)

```lean
theorem flip_support (m : Nat) (d : DB) :
    support (flipDB m d) = (support d).map (inv m) := …
```

**theorem** `Exist418.flip_parts` (proof elided · prova elidida)

```lean
theorem flip_parts (m i : Nat) (d : DB) :
    bucket (inv m i) (flipDB m d) = flipDB m (bucket i d) ∧
    rest (inv m i) (flipDB m d) = flipDB m (rest i d) := …
```

**theorem** `Exist418.flip_filter` (proof elided · prova elidida)

```lean
theorem flip_filter (m i : Nat) (s : List Nat) :
    (s.map (inv m)).filter (fun j => j != inv m i) = (s.filter (· != i)).map (inv m) := …
```

**theorem** `Exist418.flip_boundary` (proof elided · prova elidida)

```lean
theorem flip_boundary (m i : Nat) (d : DB) :
    boundary (inv m i) (flipDB m d) = (boundary i d).map (inv m) := …
```

**theorem** `Exist418.flip_estimate` (proof elided · prova elidida)

```lean
theorem flip_estimate (m : Nat) (s : List Nat) (d : DB) :
    estimate (s.map (inv m)) (flipDB m d) = estimate s d := …
```

**theorem** `Exist418.flip_input` (proof elided · prova elidida)

```lean
theorem flip_input (m : Nat) (f : Formula) (h : ∀ c ∈ f, ∀ p ∈ c, p.1 ≤ m) :
    skeleton ((mirror m f).map encode) = flipDB m (skeleton (f.map encode)) := …
```

**theorem** `Exist418.down_as_range` (proof elided · prova elidida)

```lean
theorem down_as_range (k : Nat) : down k = (List.range k).reverse := …
```

**theorem** `Exist418.ascending` (proof elided · prova elidida)

```lean
theorem ascending (m : Nat) : (down (m+1)).map (inv m) = List.range (m+1) := …
```

**theorem** `Exist418.active_transfer` (proof elided · prova elidida)

```lean
theorem active_transfer (n : Nat) :
    volume (List.range (3*n+1)) ((newLabels n).map encode) ≤ 10*n+1 := …
```

**theorem** `Exist418.spent` (proof elided · prova elidida)

```lean
theorem spent (s : List Nat) (d : DB) (empty : ∀ j, j ∉ support d) :
    volume s d = s.length := …
```

**theorem** `Exist418.padding` (proof elided · prova elidida)

```lean
theorem padding (s t : List Nat) (d : DB) (covers : ∀ j ∈ support d, j ∈ s) :
    volume (s++t) d = volume s d + t.length := …
```

**theorem** `Exist418.padded_transfer` (proof elided · prova elidida)

```lean
theorem padded_transfer (n : Nat) :
    volume (down (unary (newLabels n))).reverse ((newLabels n).map encode) ≤
      10*n+1 + (unary (newLabels n)-(3*n+1)) := …
```

**theorem** `Exist418.planned_chain` (proof elided · prova elidida)

```lean
theorem planned_chain (n : Nat) :
    pairedCost (newLabels n) ≤ pairedPoly (unary (newLabels n))
      (10*n+1 + (unary (newLabels n)-(3*n+1))) := …
```

### `TGLExt.Existencia418.Window` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Existencia418/Window.lean)

**def** `Exist418.Window`

```lean
def Window (w : Nat) (f : Formula) :=
  ∀ c ∈ f, ∀ p ∈ c, ∀ q ∈ c, q.1 < p.1 + w
```

**def** `Exist418.Live`

```lean
def Live (w k : Nat) (d : DB) : Prop :=
  (∀ j ∈ support d, j < k) ∧
  ∀ c ∈ d, ∀ a ∈ c.scope, ∀ b ∈ c.scope, b < a + w
```

**theorem** `Exist418.ready` (proof elided · prova elidida)

```lean
theorem ready (w : Nat) (f : Formula) (h : Window w f) :
    Live w (unary f) (f.map encode) := …
```

**theorem** `Exist418.near` (proof elided · prova elidida)

```lean
theorem near (w i : Nat) (d : DB) (h : Live w (i+1) d)
    (j : Nat) (hj : j ∈ boundary i d) : j < i ∧ i < j+w := …
```

**theorem** `Exist418.live_step` (proof elided · prova elidida)

```lean
theorem live_step (w i : Nat) (d : DB) (h : Live w (i+1) d) :
    Live w i (step i d) := …
```

**theorem** `Exist418.window_width` (proof elided · prova elidida)

```lean
theorem window_width (w k : Nat) (d : DB) (h : Live w k d) :
    width (down k) d ≤ w-1 := …
```

**def** `Exist418.windowAnswer`

```lean
def windowAnswer (f : Formula) := check (down (unary f)) (f.map encode)
```

**def** `Exist418.windowCost`

```lean
def windowCost (f : Formula) :=
  let d := f.map encode
  (loadDB d)^2 + bill (down (unary f)) d
```

**theorem** `Exist418.down_exact` (proof elided · prova elidida)

```lean
theorem down_exact (f : Formula) : windowAnswer f = true ↔ finiteSAT f := …
```

**theorem** `Exist418.window_volume` (proof elided · prova elidida)

```lean
theorem window_volume (w : Nat) (f : Formula) (h : Window w f) :
    volume (down (unary f)) (f.map encode) ≤ unary f * 2^(w-1) := …
```

**theorem** `Exist418.by_keys` (proof elided · prova elidida)

```lean
theorem by_keys (f : Formula) (t : Nat)
    (h : volume (down (unary f)) (f.map encode) ≤ t) :
    windowCost f ≤ poly (unary f) t := …
```

**theorem** `Exist418.log_window` (proof elided · prova elidida)

```lean
theorem log_window (w a : Nat) (f : Formula) (h : Window w f)
    (hw : 2^(w-1) ≤ (unary f+1)^a) :
    windowCost f ≤ poly (unary f) (unary f * (unary f+1)^a) := …
```

### `TGLExt.Fatoracao418.FirstLetter` · v419 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/FirstLetter.lean)

> A sufficient syntactic condition for one split to reach binary formulas.
>     The existing reader takes this split only if both earlier tests fail.
>     The second reader always pays for the split whenever fuel is available.
>     Both bounds refer to the row counter of Hybrid, not to machine steps.

**def** `Factored418.FirstHits`

> Every clause has at most three literals. Each triple contains variable 0
>     in at least one polarity. Duplicates and empty clauses are allowed.

```lean
def FirstHits (f : Fm) : Prop :=
  ∀ c ∈ f, c.length ≤ 3 ∧ (c.length = 3 → touched c = true)
```

**theorem** `Factored418.first_shrinks` (proof elided · prova elidida)

```lean
theorem first_shrinks (c : Cl) (h : c.length ≤ 3 ∧ (c.length = 3 → touched c = true)) :
    (fixaC c).length ≤ 2 := …
```

**theorem** `Factored418.first_binary` (proof elided · prova elidida)

```lean
theorem first_binary (f : Fm) (h : FirstHits f) (b : Bool) : Binary (fixa b f) := …
```

**theorem** `Factored418.binary_leaf` (proof elided · prova elidida)

```lean
theorem binary_leaf (n : ℕ) (f : Fm) (hb : Binary f) :
    (hybrid n f).leaves = 1 ∧ (hybrid n f).depth = 0 := …
```

**def** `Factored418.firstSplit`

> Force exactly the root restriction and then return to the standard reader.

```lean
def firstSplit : ℕ → Fm → Reading
  | 0, f => hybrid 0 f
  | n+1, f =>
      let a := hybrid n (fixa true f)
      let b := hybrid n (fixa false f)
      ⟨a.answer || b.answer, fee f.length + (a.cost + b.cost),
        a.leaves + b.leaves, max a.depth b.depth + 1⟩
```

**theorem** `Factored418.first_split_shape` (proof elided · prova elidida)

```lean
theorem first_split_shape (n : ℕ) (f : Fm) (h : FirstHits f) :
    (firstSplit (n+1) f).leaves = 2 ∧ (firstSplit (n+1) f).depth = 1 := …
```

**theorem** `Factored418.first_hybrid_shape` (proof elided · prova elidida)

```lean
theorem first_hybrid_shape (n : ℕ) (f : Fm) (h : FirstHits f)
    (hc : cheapTest f = false) :
    (hybrid n f).leaves ≤ 2 ∧ (hybrid n f).depth ≤ 1 := …
```

**theorem** `Factored418.first_charged_decision` (proof elided · prova elidida)

```lean
theorem first_charged_decision (f : Fm) (h : FirstHits f) (hc : cheapTest f = false) :
    (readRaw f).answer = decideSAT f ∧
    (readRaw f).leaves ≤ 2 ∧ (readRaw f).depth ≤ 1 ∧
    (readRaw f).cost ≤ 2 * allowance (size f) := …
```

**theorem** `Factored418.split_decision` (proof elided · prova elidida)

```lean
theorem split_decision (n : ℕ) (f : Fm) (h : Bounded n f) :
    (firstSplit n f).answer = true ↔ satisfazivel f := …
```

**theorem** `Factored418.split_paid` (proof elided · prova elidida)

```lean
theorem split_paid (n m : ℕ) (f : Fm) (hb : Bounded n f) (hm : f.length ≤ m)
    (hr : 1+2*n*(2*n+1) ≤ m) (h : FirstHits f) :
    (firstSplit n f).cost ≤ 2 * path n m := …
```

**def** `Factored418.readFirst`

```lean
def readFirst (f : Fm) := firstSplit (size f) f
```

**theorem** `Factored418.readFirst_correct` (proof elided · prova elidida)

> The answer of the variant is correct on every formula.

```lean
theorem readFirst_correct (f : Fm) : (readFirst f).answer = decideSAT f := …
```

**theorem** `Factored418.forced_first_charged_decision` (proof elided · prova elidida)

> No cheapTest hypothesis on the variant.

```lean
theorem forced_first_charged_decision (f : Fm) (h : FirstHits f) :
    (readFirst f).answer = decideSAT f ∧
    (readFirst f).leaves ≤ 2 ∧ (readFirst f).depth ≤ 1 ∧
    (readFirst f).cost ≤ 2 * allowance (size f) := …
```

### `TGLExt.Fatoracao418.GridCut` · v419 · 23 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/GridCut.lean)

> # Grid cuts and local parity projections
> Edges use two tags, horizontal and vertical. Their data are a line index and
> two consecutive positions in increasing order, so no edge is counted twice.
> The tree result concerns explicit auxiliary-free CNFs for individual regions.
> It does not bound arbitrary decision procedures or factored representations.

**abbrev** `TGLExt.GridCut418.Cell`

```lean
abbrev Cell (r : ℕ) := Fin r × Fin r
```

**abbrev** `TGLExt.GridCut418.Region`

```lean
abbrev Region (r : ℕ) := Finset (Cell r)
```

**abbrev** `TGLExt.GridCut418.Step`

```lean
abbrev Step (r : ℕ) := Fin r × Fin r × Fin r
```

**abbrev** `TGLExt.GridCut418.Edge`

```lean
abbrev Edge (r : ℕ) := Sum (Step r) (Step r)
```

**def** `TGLExt.GridCut418.row`

```lean
def row (s : Region r) (i j : Fin r) : Bool := decide ((i,j) ∈ s)
```

**def** `TGLExt.GridCut418.col`

```lean
def col (s : Region r) (j i : Fin r) : Bool := row s i j
```

**def** `TGLExt.GridCut418.mixed`

```lean
def mixed (f : Fin r → Fin r → Bool) : Finset (Fin r) :=
  Finset.univ.filter fun i => ∃ j k, f i j ≠ f i k
```

**def** `TGLExt.GridCut418.crossings`

```lean
def crossings (f : Fin r → Fin r → Bool) : Finset (Step r) :=
  Finset.univ.filter fun e =>
    e.2.1.val + 1 = e.2.2.val ∧ f e.1 e.2.1 ≠ f e.1 e.2.2
```

**def** `TGLExt.GridCut418.cut`

```lean
def cut (s : Region r) : Finset (Edge r) :=
  (crossings (row s)).disjSum (crossings (col s))
```

**theorem** `TGLExt.GridCut418.adjacent_change` (proof elided · prova elidida)

```lean
theorem adjacent_change (g : Fin r → Bool) (diff : ∃ a b, g a ≠ g b) :
    ∃ a b : Fin r, a.val + 1 = b.val ∧ g a ≠ g b := …
```

**theorem** `TGLExt.GridCut418.mixed_pays_edge` (proof elided · prova elidida)

```lean
theorem mixed_pays_edge (f : Fin r → Fin r → Bool) :
    (mixed f).card ≤ (crossings f).card := …
```

**theorem** `TGLExt.GridCut418.mono_line` (proof elided · prova elidida)

```lean
theorem mono_line (f : Fin r → Fin r → Bool) {i : Fin r}
    (hi : i ∉ mixed f) (j k : Fin r) : f i j = f i k := …
```

**theorem** `TGLExt.GridCut418.missing_index` (proof elided · prova elidida)

```lean
theorem missing_index (s : Finset (Fin r)) (hs : s.card < r) : ∃ i, i ∉ s := …
```

**theorem** `TGLExt.GridCut418.opposite_rectangle` (proof elided · prova elidida)

> The color opposite a monochromatic intersection lies in the mixed rectangle.

```lean
theorem opposite_rectangle (s : Region r) (i j : Fin r)
    (hi : i ∉ mixed (row s)) (hj : j ∉ mixed (col s)) (p : Cell r)
    (hp : row s p.1 p.2 ≠ row s i j) :
    p ∈ (mixed (row s)).product (mixed (col s)) := …
```

**theorem** `TGLExt.GridCut418.rectangle_small` (proof elided · prova elidida)

```lean
theorem rectangle_small (h c : ℕ) (lt : h+c < r) : 3*(h*c) < r*r := …
```

**theorem** `TGLExt.GridCut418.mixed_lower` (proof elided · prova elidida)

```lean
theorem mixed_lower (s : Region r) (inside : r*r ≤ 3*s.card)
    (outside : r*r ≤ 3*sᶜ.card) :
    r ≤ (mixed (row s)).card + (mixed (col s)).card := …
```

**theorem** `TGLExt.GridCut418.cut_lower` (proof elided · prova elidida)

```lean
theorem cut_lower (s : Region r) (inside : r*r ≤ 3*s.card)
    (outside : r*r ≤ 3*sᶜ.card) : r ≤ (cut s).card := …
```

**inductive** `TGLExt.GridCut418.Fusion`

```lean
inductive Fusion (r : ℕ)
  | leaf (p : Cell r)
  | join (left right : Fusion r)
```

**def** `TGLExt.GridCut418.region`

```lean
def region : Fusion r → Region r
  | .leaf p => {p}
  | .join l h => region l ∪ region h
```

**def** `TGLExt.GridCut418.parts`

```lean
def parts : Fusion r → Finset (Region r)
  | .leaf p => {{p}}
  | .join l h => insert (region l ∪ region h) (parts l ∪ parts h)
```

**theorem** `TGLExt.GridCut418.balanced_part` (proof elided · prova elidida)

> Descend through a child of sufficient size until neither child qualifies.

```lean
theorem balanced_part (hr : 2 ≤ r) (T : Fusion r) (large : r*r ≤ 3*(region T).card) :
    ∃ s ∈ parts T, r*r ≤ 3*s.card ∧ 3*s.card ≤ 2*(r*r) := …
```

**theorem** `TGLExt.GridCut418.every_tree_has_cut` (proof elided · prova elidida)

```lean
theorem every_tree_has_cut (hr : 2 ≤ r) (T : Fusion r) (whole : region T = Finset.univ) :
    ∃ s ∈ parts T, r ≤ (cut s).card := …
```

**theorem** `TGLExt.GridCut418.explicit_tree_lower` (proof elided · prova elidida)

> Every binary fusion tree has an expensive local factor if every region
> is explicitly represented by a pointwise equivalent signed CNF without auxiliaries.

```lean
theorem explicit_tree_lower (hr : 2 ≤ r) (T : Fusion r) (whole : region T = Finset.univ)
    (rhs : Region r → Bool) (f : Region r → CNF (Edge r))
    (spec : ∀ s ∈ parts T, ∀ x, sat x (f s) ↔ parity (cut s) x = rhs s) :
    ∃ s ∈ parts T, 2^(r-1) ≤ (f s).length := …
```

### `TGLExt.Fatoracao418.GridFusion` · v419 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fatoracao418/GridFusion.lean)

> # Elimination across disjoint neighboring grid regions
>
> The edge boundary of the union is the symmetric difference of the two
> boundaries. If the pieces share a boundary edge, their two parity checks
> project to a single check on the union. The projection may hide one common
> edge or all common edges; variables outside the interface remain fixed.

**def** `TGLExt.GridCut418.endpoints`

```lean
def endpoints : Edge r → Cell r × Cell r
  | .inl (i,a,b) => ((i,a),(i,b))
  | .inr (i,a,b) => ((a,i),(b,i))
```

**def** `TGLExt.GridCut418.adjacent`

```lean
def adjacent : Edge r → Prop
  | .inl (_,a,b) => a.val + 1 = b.val
  | .inr (_,a,b) => a.val + 1 = b.val
```

**def** `TGLExt.GridCut418.color`

```lean
def color (s : Region r) (p : Cell r) : Bool := decide (p ∈ s)
```

**theorem** `TGLExt.GridCut418.mem_cut` (proof elided · prova elidida)

```lean
theorem mem_cut (s : Region r) (e : Edge r) :
    e ∈ cut s ↔ adjacent e ∧ color s (endpoints e).1 ≠ color s (endpoints e).2 := …
```

**theorem** `TGLExt.GridCut418.color_union` (proof elided · prova elidida)

```lean
theorem color_union {s t : Region r} (disj : Disjoint s t) (p : Cell r) :
    color (s ∪ t) p = (color s p ^^ color t p) := …
```

**theorem** `TGLExt.GridCut418.crossing_xor` (proof elided · prova elidida)

```lean
theorem crossing_xor (valid : Prop) (a b c d : Bool) :
    (valid ∧ (a ^^ b) ≠ (c ^^ d)) ↔
      (((valid ∧ a ≠ c) ∨ (valid ∧ b ≠ d)) ∧
        ¬ ((valid ∧ a ≠ c) ∧ (valid ∧ b ≠ d))) := …
```

**theorem** `TGLExt.GridCut418.cut_union` (proof elided · prova elidida)

```lean
theorem cut_union {s t : Region r} (disj : Disjoint s t) :
    cut (s ∪ t) = survivors (cut s) (cut t) := …
```

**theorem** `TGLExt.GridCut418.parity_union` (proof elided · prova elidida)

```lean
theorem parity_union {s t : Region r} (disj : Disjoint s t) (x : Edge r → Bool) :
    parity (cut (s ∪ t)) x = (parity (cut s) x ^^ parity (cut t) x) := …
```

**theorem** `TGLExt.GridCut418.fuse_regions` (proof elided · prova elidida)

```lean
theorem fuse_regions {s t : Region r} (disj : Disjoint s t) {e : Edge r}
    (hs : e ∈ cut s) (ht : e ∈ cut t) (x : Edge r → Bool) (a b : Bool) :
    (∃ z : Bool, parity (cut s) (Function.update x e z) = a ∧
      parity (cut t) (Function.update x e z) = b) ↔
      parity (cut (s ∪ t)) x = (a ^^ b) := …
```

**def** `TGLExt.GridCut418.projected`

> Hide the entire interface while keeping every other coordinate unchanged.

```lean
def projected (s t : Region r) (a b : Bool) (x : Edge r → Bool) : Prop :=
  ∃ y : Edge r → Bool, (∀ i, i ∉ cut s ∩ cut t → y i = x i) ∧
    parity (cut s) y = a ∧ parity (cut t) y = b
```

**theorem** `TGLExt.GridCut418.fuse_interface` (proof elided · prova elidida)

```lean
theorem fuse_interface {s t : Region r} (disj : Disjoint s t)
    (touch : (cut s ∩ cut t).Nonempty) (x : Edge r → Bool) (a b : Bool) :
    projected s t a b x ↔ parity (cut (s ∪ t)) x = (a ^^ b) := …
```

**theorem** `TGLExt.GridCut418.projected_lower` (proof elided · prova elidida)

```lean
theorem projected_lower {s t : Region r} (disj : Disjoint s t)
    (touch : (cut s ∩ cut t).Nonempty) (a b : Bool)
    (f : CNF (Edge r)) (spec : ∀ x, sat x f ↔ projected s t a b x)
    (hr : 2 ≤ r) (inside : r*r ≤ 3*(s ∪ t).card) (outside : r*r ≤ 3*(s ∪ t)ᶜ.card) :
    2^(r-1) ≤ f.length := …
```

