<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 157 of 180 · parte 157 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_156.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_158.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OTracoDaAOrdem` · v418 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTracoDaAOrdem.lean)

> # O traço dá a ordem
>
> A mesma fórmula em duas ordens: `igual t` na ordem da fita tem pelo menos `2ᵗ` restos no corte do meio
> (`OAlvoDaCota.os_restos_do_igual`); renomeada pela permutação `alterna t`, que põe cada letra ao lado da sua
> parceira, tem no máximo `3` restos em todo corte.
>
> 1. `alterna t : ℕ ≃ ℕ` e `o_par_e_o_igual_em_outra_ordem`: `renameAll (alterna t) (igual t) = par t`.
> 2. ★ `os_restos_do_par`: `(camada (par t) k).length ≤ 3` para todo `k`.
> 3. ★ `a_ordem_vem_do_traco`: as duas cotas lado a lado, para a mesma fórmula.
> 4. `a_parede_do_conjunto_enganador`: forma geral da parede dos restos, para qualquer fórmula em qualquer ordem:
>    uma família de pares (prefixo, complemento) aceitos na diagonal e nunca aceitos nos dois cruzamentos dá
>    um resto distinto por membro.
> 5. `ParedeEmTodaOrdem`: o enunciado da parede em toda ordem. NÃO está provado aqui para nenhuma família.
>
> `AFronteira` segue [OPEN].

**theorem** `TGLExt.OTracoDaAOrdem.a_parede_do_conjunto_enganador` (proof elided · prova elidida)

> ★ A parede pelo conjunto enganador, para qualquer fórmula e qualquer corte.

```lean
theorem a_parede_do_conjunto_enganador {α : Type} [Fintype α] (f : Fm) (k : ℕ)
    (left right : α → List Bool) (len : ∀ i, (left i).length = k)
    (diag : ∀ i, verificaNaFita f (left i ++ right i) = true)
    (engana : ∀ i j, verificaNaFita f (left i ++ right j) = true →
      verificaNaFita f (left j ++ right i) = true → i = j) :
    Fintype.card α ≤ (camada f k).length := …
```

**def** `TGLExt.OTracoDaAOrdem.ParedeEmTodaOrdem`

> O enunciado da parede em toda ordem das `n` primeiras letras. Não provado aqui.

```lean
def ParedeEmTodaOrdem (n : ℕ) (f : Fm) (N : ℕ) : Prop :=
  ∀ e : ℕ ≃ ℕ, (∀ i, i < n → e i < n) → ∃ k, N ≤ (camada (renameAll e f) k).length
```

**def** `TGLExt.OTracoDaAOrdem.alterna`

> Põe a letra `i` em `2i` e a sua parceira `t + i` em `2i + 1`.

```lean
def alterna (t : ℕ) : ℕ ≃ ℕ where
  toFun n := if n < t then 2 * n else if n < 2 * t then 2 * (n - t) + 1 else n
  invFun m := if m < 2 * t then (if m % 2 = 0 then m / 2 else t + m / 2) else m
  left_inv n := by
    dsimp only
    split_ifs <;> omega
  right_inv m := by
    dsimp only
    split_ifs <;> omega
```

**theorem** `TGLExt.OTracoDaAOrdem.alterna_apply` (proof elided · prova elidida)

```lean
theorem alterna_apply (t n : ℕ) :
    alterna t n = if n < t then 2 * n else if n < 2 * t then 2 * (n - t) + 1 else n := …
```

**def** `TGLExt.OTracoDaAOrdem.sobe`

```lean
def sobe (d : ℕ) (g : Fm) : Fm := g.map fun C => C.map fun p => (p.1 + d, p.2)
```

**def** `TGLExt.OTracoDaAOrdem.par`

> As parceiras lado a lado.

```lean
def par : ℕ → Fm
  | 0 => []
  | t + 1 => [(0, true), (1, false)] :: [(0, false), (1, true)] :: sobe 2 (par t)
```

**def** `TGLExt.OTracoDaAOrdem.parL`

```lean
def parL (t : ℕ) : Fm :=
  (List.range t).flatMap fun i =>
    [[(2 * i, true), (2 * i + 1, false)], [(2 * i, false), (2 * i + 1, true)]]
```

**theorem** `TGLExt.OTracoDaAOrdem.parL_succ` (proof elided · prova elidida)

```lean
theorem parL_succ (t : ℕ) :
    parL (t + 1) = [(0, true), (1, false)] :: [(0, false), (1, true)] :: sobe 2 (parL t) := …
```

**theorem** `TGLExt.OTracoDaAOrdem.parL_eq`

```lean
theorem parL_eq : ∀ t : ℕ, parL t = par t
  | 0 => rfl
  | t + 1 => by rw [parL_succ, parL_eq t]; rfl
```

**theorem** `TGLExt.OTracoDaAOrdem.o_par_e_o_igual_em_outra_ordem` (proof elided · prova elidida)

```lean
theorem o_par_e_o_igual_em_outra_ordem (t : ℕ) : renameAll (alterna t) (igual t) = par t := …
```

**theorem** `TGLExt.OTracoDaAOrdem.sem_zero` (proof elided · prova elidida)

```lean
theorem sem_zero (b : Bool) (d : ℕ) (C : Cl) :
    ((C.map fun p => (p.1 + (d + 1), p.2)).any fun p => p.1 == 0 && p.2 == b) = false := …
```

**theorem** `TGLExt.OTracoDaAOrdem.fixaC_sobe`

```lean
theorem fixaC_sobe (d : ℕ) : ∀ C : Cl,
    fixaC (C.map fun p => (p.1 + (d + 1), p.2)) = C.map fun p => (p.1 + d, p.2)
  | [] => rfl
  | (k, s) :: C => by
      show fixaC ((k + d + 1, s) :: C.map fun p => (p.1 + (d + 1), p.2)) =
        (k + d, s) :: C.map fun p => (p.1 + d, p.2)
      rw [fixaC, fixaC_sobe d C]
```

**theorem** `TGLExt.OTracoDaAOrdem.fixa_sobe`

```lean
theorem fixa_sobe (b : Bool) (d : ℕ) : ∀ g : Fm, fixa b (sobe (d + 1) g) = sobe d g
  | [] => rfl
  | C :: g => by
      show fixa b ((C.map fun p => (p.1 + (d + 1), p.2)) :: sobe (d + 1) g) =
        (C.map fun p => (p.1 + d, p.2)) :: sobe d g
      rw [fixa, sem_zero b d C, if_neg Bool.false_ne_true, fixaC_sobe, fixa_sobe b d g]
```

**theorem** `TGLExt.OTracoDaAOrdem.sobe_zero` (proof elided · prova elidida)

```lean
theorem sobe_zero (g : Fm) : sobe 0 g = g := …
```

**theorem** `TGLExt.OTracoDaAOrdem.fixa_sobe_dois` (proof elided · prova elidida)

```lean
theorem fixa_sobe_dois (b : Bool) (g : Fm) : fixa b (sobe 2 g) = sobe 1 g := …
```

**theorem** `TGLExt.OTracoDaAOrdem.fixa_sobe_um` (proof elided · prova elidida)

```lean
theorem fixa_sobe_um (b : Bool) (g : Fm) : fixa b (sobe 1 g) = g := …
```

**theorem** `TGLExt.OTracoDaAOrdem.fixa_par_t` (proof elided · prova elidida)

```lean
theorem fixa_par_t (t : ℕ) : fixa true (par (t + 1)) = [(0, true)] :: sobe 1 (par t) := …
```

**theorem** `TGLExt.OTracoDaAOrdem.fixa_par_f` (proof elided · prova elidida)

```lean
theorem fixa_par_f (t : ℕ) : fixa false (par (t + 1)) = [(0, false)] :: sobe 1 (par t) := …
```

**theorem** `TGLExt.OTracoDaAOrdem.meio_tt` (proof elided · prova elidida)

```lean
theorem meio_tt (g : Fm) : fixa true ([(0, true)] :: sobe 1 g) = g := …
```

**theorem** `TGLExt.OTracoDaAOrdem.meio_ff` (proof elided · prova elidida)

```lean
theorem meio_ff (g : Fm) : fixa false ([(0, false)] :: sobe 1 g) = g := …
```

**theorem** `TGLExt.OTracoDaAOrdem.meio_tf` (proof elided · prova elidida)

```lean
theorem meio_tf (g : Fm) : fixa false ([(0, true)] :: sobe 1 g) = [] :: g := …
```

**theorem** `TGLExt.OTracoDaAOrdem.meio_ft` (proof elided · prova elidida)

```lean
theorem meio_ft (g : Fm) : fixa true ([(0, false)] :: sobe 1 g) = [] :: g := …
```

**theorem** `TGLExt.OTracoDaAOrdem.res_do_vazio`

```lean
theorem res_do_vazio : ∀ u : List Bool, res ([] : Fm) u = []
  | [] => rfl
  | _ :: u => res_do_vazio u
```

**theorem** `TGLExt.OTracoDaAOrdem.res_do_morto`

```lean
theorem res_do_morto : ∀ u : List Bool, res ([[]] : Fm) u = [[]]
  | [] => rfl
  | _ :: u => res_do_morto u
```

**theorem** `TGLExt.OTracoDaAOrdem.norm_do_morto` (proof elided · prova elidida)

```lean
theorem norm_do_morto : norm ([[]] : Fm) = [[]] := …
```

**theorem** `TGLExt.OTracoDaAOrdem.norm_com_vazia` (proof elided · prova elidida)

```lean
theorem norm_com_vazia (g : Fm) : norm ([] :: g) = [[]] := …
```

**theorem** `TGLExt.OTracoDaAOrdem.morre` (proof elided · prova elidida)

```lean
theorem morre (g : Fm) (u : List Bool) : norm (res ([] :: g) u) = [[]] := …
```

**theorem** `TGLExt.OTracoDaAOrdem.norm_ou` (proof elided · prova elidida)

```lean
theorem norm_ou (g : Fm) : norm g = g ∨ norm g = [[]] := …
```

**def** `TGLExt.OTracoDaAOrdem.est`

> Os estados possíveis depois de `k` letras lidas do `par t`.

```lean
def est : ℕ → ℕ → List Fm
  | 0, _ => [[], [[]]]
  | t + 1, 0 => [par (t + 1), [[]]]
  | t + 1, 1 => [[(0, true)] :: sobe 1 (par t), [(0, false)] :: sobe 1 (par t), [[]]]
  | t + 1, k + 2 => est t k
```

**theorem** `TGLExt.OTracoDaAOrdem.est_curto`

```lean
theorem est_curto : ∀ t k : ℕ, (est t k).length ≤ 3
  | 0, _ => by simp [est]
  | _ + 1, 0 => by simp [est]
  | _ + 1, 1 => by simp [est]
  | t + 1, k + 2 => by
      rw [est]
      exact est_curto t k
```

**theorem** `TGLExt.OTracoDaAOrdem.morto_em_est`

```lean
theorem morto_em_est : ∀ t k : ℕ, ([[]] : Fm) ∈ est t k
  | 0, _ => by simp [est]
  | _ + 1, 0 => by simp [est]
  | _ + 1, 1 => by simp [est]
  | t + 1, k + 2 => by
      rw [est]
      exact morto_em_est t k
```

**theorem** `TGLExt.OTracoDaAOrdem.resto_em_est`

```lean
theorem resto_em_est : ∀ (t : ℕ) (u : List Bool), norm (res (par t) u) ∈ est t u.length
  | 0, u => by
      show norm (res ([] : Fm) u) ∈ est 0 u.length
      rw [res_do_vazio, norm_vazio]
      simp [est]
  | t + 1, [] => by
      show norm (par (t + 1)) ∈ est (t + 1) 0
      rcases norm_ou (par (t + 1)) with h | h <;> rw [h] <;> simp [est]
  | t + 1, [b] => by
      show norm (fixa b (par (t + 1))) ∈ est (t + 1) 1
      cases b
      · rw [fixa_par_f]
        rcases norm_ou ([(0, false)] :: sobe 1 (par t)) with h | h <;> rw [h] <;> simp [est]
      · rw [fixa_par_t]
        rcases norm_ou ([(0, true)] :: sobe 1 (par t)) with h | h <;> rw [h] <;> simp [est]
  | t + 1, b :: c :: u => by
      show norm (res (fixa c (fixa b (par (t + 1)))) u) ∈ est (t + 1) (u.length + 2)
      rw [est]
      cases b <;> cases c
      · rw [fixa_par_f, meio_ff]
        exact resto_em_est t u
      · rw [fixa_par_f, meio_ft, morre]
        exact morto_em_est t _
      · rw [fixa_par_t, meio_tf, morre]
        exact morto_em_est t _
      · rw [fixa_par_t, meio_tt]
        exact resto_em_est t u
```

**theorem** `TGLExt.OTracoDaAOrdem.os_restos_do_par` (proof elided · prova elidida)

> ★ **O LADO BOM.** Com as parceiras lado a lado, todo corte tem no máximo três restos.

```lean
theorem os_restos_do_par (t k : ℕ) : (camada (par t) k).length ≤ 3 := …
```

**theorem** `TGLExt.OTracoDaAOrdem.a_ordem_vem_do_traco` (proof elided · prova elidida)

> ★ **A ORDEM VEM DO TRAÇO.** A mesma fórmula: `2ᵗ` restos na ordem da fita, no máximo `3` na ordem que
> alterna as parceiras.

```lean
theorem a_ordem_vem_do_traco (t : ℕ) :
    2 ^ t ≤ (camada (igual t) t).length ∧
    ∀ k, (camada (renameAll (alterna t) (igual t)) k).length ≤ 3 := …
```

### `TGLExt.OTracoDosBlocosDisjuntos` · v418 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTracoDosBlocosDisjuntos.lean)

> # O traço dos blocos disjuntos é o produto dos traços
>
> A soma lida `Z q φ = Σₓ q^(custoCNF φ x)` é o traço do passo sem salto de `OPassoEOLindblad`
> (com `q = (1 − betatgl)^k`). Este módulo prova a única forma honesta, conhecida aqui, de o
> traço depender da fórmula sem a soma sobre todas as atribuições de uma vez:
>
> 1. `★ o_traco_dos_blocos_disjuntos`: se `φ` só usa letras de `S` e `ψ` só usa letras fora de
>    `S`, então `2ⁿ · Z (φ ++ ψ) = Z φ · Z ψ`. O traço normalizado é multiplicativo: blocos sem
>    letra comum são independentes.
> 2. `★ o_traco_do_passo_dos_blocos_disjuntos`: o mesmo no traço de `passoDaFormula`.
> 3. A PAREDE DO PRODUTO, `★ com_uma_letra_partilhada_o_produto_falha`: com uma só letra
>    partilhada (`x` e `¬x`), a igualdade do produto vale se e somente se `q = 1`, isto é, só
>    quando não há dissipação.
>
> O QUE NÃO ESTÁ AQUI: a cota superior por condicionamento (com `w` letras partilhadas, somar
> `2^w` produtos) e qualquer cota inferior geral. A falha do produto com letra partilhada não é
> cota inferior de custo: é a falha DESTA regra. Nada aqui move `AFronteira` ([OPEN]).
> Sem sorry, sem axiom.

**def** `TGLExt.OTracoDosBlocosDisjuntos.SoLetrasDe`

> A fórmula só usa letras de `S`.

```lean
def SoLetrasDe (S : Finset (Fin n)) (φ : CNF n) : Prop := ∀ C ∈ φ, ∀ l ∈ C, l.var ∈ S
```

**def** `TGLExt.OTracoDosBlocosDisjuntos.SoLetrasForaDe`

> A fórmula só usa letras fora de `S`.

```lean
def SoLetrasForaDe (S : Finset (Fin n)) (φ : CNF n) : Prop := ∀ C ∈ φ, ∀ l ∈ C, l.var ∉ S
```

**def** `TGLExt.OTracoDosBlocosDisjuntos.Z`

> A soma lida.

```lean
noncomputable def Z (q : ℝ) (φ : CNF n) : ℝ := ∑ x : Fin n → Bool, q ^ custoCNF φ x
```

**def** `TGLExt.OTracoDosBlocosDisjuntos.mix`

> A mistura: `x` nas letras de `S`, `y` nas outras.

```lean
def mix (S : Finset (Fin n)) (x y : Fin n → Bool) : Fin n → Bool :=
  fun i => if i ∈ S then x i else y i
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.satisfeita_congr` (proof elided · prova elidida)

```lean
theorem satisfeita_congr (C : Clausula n) (x y : Fin n → Bool)
    (h : ∀ l ∈ C, x l.var = y l.var) : satisfeita C x = satisfeita C y := …
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.custo_congr` (proof elided · prova elidida)

```lean
theorem custo_congr (φ : CNF n) (x y : Fin n → Bool)
    (h : ∀ C ∈ φ, ∀ l ∈ C, x l.var = y l.var) : custoCNF φ x = custoCNF φ y := …
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.custo_append` (proof elided · prova elidida)

```lean
theorem custo_append (φ ψ : CNF n) (x : Fin n → Bool) :
    custoCNF (φ ++ ψ) x = custoCNF φ x + custoCNF ψ x := …
```

**def** `TGLExt.OTracoDosBlocosDisjuntos.troca`

> A troca das partes é uma involução dos pares de atribuições.

```lean
def troca (S : Finset (Fin n)) (p : (Fin n → Bool) × (Fin n → Bool)) :
    (Fin n → Bool) × (Fin n → Bool) := (mix S p.1 p.2, mix S p.2 p.1)
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.troca_involutiva` (proof elided · prova elidida)

```lean
theorem troca_involutiva (S : Finset (Fin n)) : Function.Involutive (troca S) := …
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.o_traco_dos_blocos_disjuntos` (proof elided · prova elidida)

> ★ Blocos sem letra comum: o traço normalizado é multiplicativo.

```lean
theorem o_traco_dos_blocos_disjuntos (S : Finset (Fin n)) (φ ψ : CNF n)
    (hφ : SoLetrasDe S φ) (hψ : SoLetrasForaDe S ψ) (q : ℝ) :
    (2 : ℝ) ^ n * Z q (φ ++ ψ) = Z q φ * Z q ψ := …
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.o_traco_do_passo_dos_blocos_disjuntos` (proof elided · prova elidida)

> ★ O mesmo no traço do passo sem salto de `OPassoEOLindblad`.

```lean
theorem o_traco_do_passo_dos_blocos_disjuntos (S : Finset (Fin n)) (φ ψ : CNF n)
    (hφ : SoLetrasDe S φ) (hψ : SoLetrasForaDe S ψ) (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ℕ) :
    (2 : ℂ) ^ n * ((passoDaFormula betatgl (φ ++ ψ))^[k] 1).trace
      = ((passoDaFormula betatgl φ)^[k] 1).trace * ((passoDaFormula betatgl ψ)^[k] 1).trace := …
```

**def** `TGLExt.OTracoDosBlocosDisjuntos.afirma`

> A letra afirmada.

```lean
def afirma : CNF 1 := [[⟨0, true⟩]]
```

**def** `TGLExt.OTracoDosBlocosDisjuntos.nega`

> A mesma letra negada.

```lean
def nega : CNF 1 := [[⟨0, false⟩]]
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.soma_em_uma_letra` (proof elided · prova elidida)

```lean
theorem soma_em_uma_letra (f : (Fin 1 → Bool) → ℝ) :
    ∑ x : Fin 1 → Bool, f x = f (fun _ => true) + f (fun _ => false) := …
```

**theorem** `TGLExt.OTracoDosBlocosDisjuntos.com_uma_letra_partilhada_o_produto_falha` (proof elided · prova elidida)

> ★ Com uma letra partilhada, o produto dos traços só vale sem dissipação.

```lean
theorem com_uma_letra_partilhada_o_produto_falha (q : ℝ) :
    (2 : ℝ) ^ 1 * Z q (afirma ++ nega) = Z q afirma * Z q nega ↔ q = 1 := …
```

### `TGLExt.OTransporteDoDesenho` · v418 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTransporteDoDesenho.lean)

> # A máquina é o transporte do desenho
>
> Leitura [ONTO]: a máquina é o transporte do desenho.
>
> Um transporte de `f` a `g` leva o desenho `f` ao desenho `g` conservando o sentido, e traz
> consigo a regra que ergue de volta a palavra (`ergue`).
>
> * `Transporte f g`, `Transporte.refl`, `Transporte.comp` (transportes se compõem, e a
>   ressurreição se compõe na ordem inversa).
> * `o_transporte_guarda_o_sentido`.
> * `★ chegando_ao_vazio_a_palavra_ressuscita`: se a cadeia termina no desenho vazio, a palavra
>   erguida passa na verificação da fórmula original.
> * `★ chegando_a_vazia_nao_ha_nome`: se termina num desenho com a cláusula vazia, não há Nome.
> * Instâncias: `daSeta` (inscrever uma seta), `doPasso` (uma sucessão do fecho truncado),
>   `daNominacao` (dar Nome novo a uma cláusula: a letra `n`, nova, com `n ↔ D`; a palavra
>   original ressuscita sem tocar nas letras antigas).
> * `ha_palavra_justa`: fórmula com Nome sobre `n` letras tem Nome de exatamente `n` letras.
> * `relogio`: a soma dos pesos dos desenhos da cadeia; `o_relogio_cabe`.
>
> O que NÃO está aqui: a morte da letra como transporte (falta reerguer a letra em `morre`);
> cota para alguma cadeia geral; ganho provado da nominação (a família dos pombos
> não está feita). `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**structure** `TGLExt.OTransporteDoDesenho.Transporte`

> Um transporte do desenho `f` ao desenho `g`.

```lean
structure Transporte (f g : Fm) where
  ergue : List Bool → List Bool
  ida : satisfazivel f → satisfazivel g
  volta : ∀ w, verificaNaFita g w = true → verificaNaFita f (ergue w) = true
```

**def** `TGLExt.OTransporteDoDesenho.Transporte.refl`

```lean
def Transporte.refl (f : Fm) : Transporte f f :=
  ⟨id, fun h => h, fun _ h => h⟩
```

**def** `TGLExt.OTransporteDoDesenho.Transporte.comp`

```lean
def Transporte.comp {f g h : Fm} (t1 : Transporte f g) (t2 : Transporte g h) :
    Transporte f h :=
  ⟨fun w => t1.ergue (t2.ergue w), fun hs => t2.ida (t1.ida hs),
    fun w hw => t1.volta _ (t2.volta w hw)⟩
```

**theorem** `TGLExt.OTransporteDoDesenho.o_transporte_guarda_o_sentido` (proof elided · prova elidida)

```lean
theorem o_transporte_guarda_o_sentido {f g : Fm} (t : Transporte f g) :
    satisfazivel f ↔ satisfazivel g := …
```

**theorem** `TGLExt.OTransporteDoDesenho.chegando_ao_vazio_a_palavra_ressuscita` (proof elided · prova elidida)

> ★ Chegando ao desenho vazio, a palavra ressuscita.

```lean
theorem chegando_ao_vazio_a_palavra_ressuscita {f : Fm} (t : Transporte f []) :
    verificaNaFita f (t.ergue []) = true := …
```

**theorem** `TGLExt.OTransporteDoDesenho.chegando_a_vazia_nao_ha_nome` (proof elided · prova elidida)

> ★ Chegando à cláusula vazia, não há Nome.

```lean
theorem chegando_a_vazia_nao_ha_nome {f g : Fm} (t : Transporte f g)
    (h : ([] : Cl) ∈ g) : ¬ satisfazivel f := …
```

**theorem** `TGLExt.OTransporteDoDesenho.do_maior_ao_menor` (proof elided · prova elidida)

```lean
theorem do_maior_ao_menor (f g : Fm) (w : List Bool)
    (hw : verificaNaFita (f ++ g) w = true) : verificaNaFita f w = true := …
```

**def** `TGLExt.OTransporteDoDesenho.daSeta`

> Inscrever uma seta é transporte.

```lean
def daSeta (f : Fm) (i : ℕ) (C D : Cl) (hC : C ∈ f) (hD : D ∈ f) :
    Transporte f (f ++ [resolvente i C D]) where
  ergue := id
  ida := by
    rintro ⟨w, hw⟩
    have hall := (ver_sse f w).mp hw
    refine ⟨w, (ver_sse _ w).mpr ?_⟩
    intro E hE
    rcases List.mem_append.mp hE with h | h
    · exact hall E h
    · rw [List.mem_singleton.mp h]
      exact o_resolvente_e_consequencia w i C D (hall C hC) (hall D hD)
  volta := fun w hw => do_maior_ao_menor f _ w hw
```

**def** `TGLExt.OTransporteDoDesenho.doPasso`

> Uma sucessão do fecho truncado é transporte.

```lean
def doPasso (k n : ℕ) (f : Fm) : Transporte f (passoK k n f) where
  ergue := id
  ida := fun ⟨w, hw⟩ => ⟨w, (o_passo_guarda_as_leituras k n f w).mpr hw⟩
  volta := fun w hw => (o_passo_guarda_as_leituras k n f w).mp hw
```

**theorem** `TGLExt.OTransporteDoDesenho.ha_palavra_justa` (proof elided · prova elidida)

> Fórmula com Nome sobre `n` letras tem Nome de exatamente `n` letras.

```lean
theorem ha_palavra_justa (n : ℕ) (f : Fm) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hs : satisfazivel f) : ∃ w : List Bool, w.length = n ∧ verificaNaFita f w = true := …
```

**def** `TGLExt.OTransporteDoDesenho.nomeia`

> As cláusulas que dão o Nome `n` à cláusula `D`: `n → D` e, para cada lado, `lado → n`.

```lean
def nomeia (n : ℕ) (D : Cl) : Fm :=
  ((n, false) :: D) :: D.map fun p => [(n, true), (p.1, !p.2)]
```

**theorem** `TGLExt.OTransporteDoDesenho.bool_ne` (proof elided · prova elidida)

```lean
theorem bool_ne (c d : Bool) (h : c ≠ d) : c = !d := …
```

**theorem** `TGLExt.OTransporteDoDesenho.a_nominacao_vai` (proof elided · prova elidida)

> A nominação conserva o sentido (ida).

```lean
theorem a_nominacao_vai (n : ℕ) (f : Fm) (D : Cl)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hD : ∀ p ∈ D, p.1 < n)
    (hs : satisfazivel f) : satisfazivel (f ++ nomeia n D) := …
```

**def** `TGLExt.OTransporteDoDesenho.daNominacao`

> ★ Dar Nome novo a uma cláusula é transporte; a palavra original ressuscita intacta.

```lean
def daNominacao (n : ℕ) (f : Fm) (D : Cl)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hD : ∀ p ∈ D, p.1 < n) :
    Transporte f (f ++ nomeia n D) where
  ergue := id
  ida := a_nominacao_vai n f D hlim hD
  volta := fun w hw => do_maior_ao_menor f _ w hw
```

**def** `TGLExt.OTransporteDoDesenho.relogio`

> O relógio de uma cadeia de desenhos: a soma dos pesos.

```lean
def relogio (cadeia : List Fm) : ℕ := (cadeia.map List.length).sum
```

**theorem** `TGLExt.OTransporteDoDesenho.o_relogio_cabe` (proof elided · prova elidida)

```lean
theorem o_relogio_cabe (P : ℕ) : ∀ cadeia : List Fm, (∀ g ∈ cadeia, g.length ≤ P) →
    relogio cadeia ≤ cadeia.length * P
  | [], _ => by
      show 0 ≤ _
      exact Nat.zero_le _
  | g :: resto, h => by
      have ih := …
```

### `TGLExt.OTrianguloAberto` · v418 · 54 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTrianguloAberto.lean)

> # O triângulo aberto
>
> Leitura [ONTO]: a solução é triangular. Mas se a menor expressão
> geométrica é triangular, o que acontece se ele perde um traço? Então seria um triângulo
> aberto, perdendo um de seus lados, 1/3 […] é o sentido antes da geometria. Um
> nome invocando o sentido dele mesmo em autorreferência […] é o nome querendo ser ocupado
> pelo zero absoluto. E é essa face que cai.
>
> Este módulo tipa as duas frases sobre as fórmulas da casa.
>
> * `o_triangulo_perde_um_lado`: lida a letra de uma variável que a cláusula toca, a cláusula
>   fica com ao menos um lado a menos.
> * `a_face_que_cai`: se a leitura `b` da primeira letra não deixa Nome, a face `b` cai e o
>   sentido da fórmula é o sentido da outra leitura. `o_zero_absoluto_sao_as_duas_faces_caidas`:
>   a fórmula não tem Nome se e somente se as duas faces caem.
> * `elim f`: a regra da seta. Cada cláusula que toca a primeira letra perde esse lado; os
>   restos da leitura `true` são colados aos restos da leitura `false`.
> * `★ a_seta_preserva_o_sentido`: para TODA fórmula, `f` tem Nome se e somente se `elim f` tem.
> * `largura_da_seta`: se as cláusulas de `f` têm até `w + 1` lados, as de `elim f` têm até
>   `w + 1` ou até `2·w`. `o_triangulo_aberto_se_fecha`: com dois lados, ficam dois.
>   `o_triangulo_fechado_vira_quadrilatero`: com três lados, o teorema só garante quatro, e
>   `o_quadrilatero_acontece` mostra que quatro acontece.
> * `fecha n f`: a regra aplicada letra a letra, sem repetir cláusula; devolve o sentido e o
>   relógio (cláusulas lidas mais cláusulas produzidas).
> * `★ a_regra_da_seta_le_o_sentido`: para TODA fórmula nas `n` primeiras variáveis, o bit
>   devolvido é `decideSAT f`.
> * `★ o_relogio_do_triangulo_aberto`: se toda cláusula tem até dois lados, o relógio é no
>   máximo `custo |f| + n · custo (cota n)`, com `cota n = 4n² + 2n + 1` e
>   `custo m = m + m + m²`: um polinômio.
> * `oito`: os oito triângulos fechados sobre três letras. `oito_nao_tem_nome`; lida a primeira
>   letra, de um jeito ou de outro, toda cláusula que sobra tem exatamente dois lados
>   (`em_oito_nenhuma_face_cai_sozinha`): não aparece cláusula vazia nem cláusula de um lado.
>
> O que NÃO está aqui: cota polinomial para o triângulo fechado. A regra é correta em toda
> fórmula, mas a contagem que dá o polinômio usa que a largura não cresce, e isso só está
> provado para dois lados. `fecha` é um procedimento contado em cláusulas, não uma
> `Turing.FinTM2`. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OTrianguloAberto.tocaC`

> A cláusula toca a primeira letra.

```lean
def tocaC (C : List (ℕ × Bool)) : Bool := C.any fun p => p.1 == 0
```

**theorem** `TGLExt.OTrianguloAberto.fixaC_length` (proof elided · prova elidida)

```lean
theorem fixaC_length : ∀ C : List (ℕ × Bool), (fixaC C).length ≤ C.length
  | [] => by
      have e : fixaC ([] : List (ℕ × Bool)) = [] := …
```

**theorem** `TGLExt.OTrianguloAberto.o_triangulo_perde_um_lado` (proof elided · prova elidida)

> O triângulo perde um lado: lida a letra que a cláusula toca, sobra ao menos um lado a
> menos.

```lean
theorem o_triangulo_perde_um_lado :
    ∀ C : List (ℕ × Bool), tocaC C = true → (fixaC C).length + 1 ≤ C.length
  | [], h => by simp [tocaC] at h
  | (0, s) :: C, _ => by
      have e : fixaC ((0, s) :: C) = fixaC C := …
```

**theorem** `TGLExt.OTrianguloAberto.a_face_que_cai` (proof elided · prova elidida)

> A face que cai: se a leitura `b` não deixa Nome, o sentido é o da outra leitura.

```lean
theorem a_face_que_cai (b : Bool) (f : List (List (ℕ × Bool)))
    (h : ¬ satisfazivel (fixa b f)) : satisfazivel f ↔ satisfazivel (fixa (!b) f) := …
```

**theorem** `TGLExt.OTrianguloAberto.o_zero_absoluto_sao_as_duas_faces_caidas` (proof elided · prova elidida)

> O zero absoluto são as duas faces caídas.

```lean
theorem o_zero_absoluto_sao_as_duas_faces_caidas (f : List (List (ℕ × Bool))) :
    ¬ satisfazivel f ↔ (¬ satisfazivel (fixa true f) ∧ ¬ satisfazivel (fixa false f)) := …
```

**theorem** `TGLExt.OTrianguloAberto.ver_cons` (proof elided · prova elidida)

```lean
theorem ver_cons (C : List (ℕ × Bool)) (f : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita (C :: f) bs =
      ((C.any fun p => (bs[p.1]? == some p.2)) && verificaNaFita f bs) := …
```

**theorem** `TGLExt.OTrianguloAberto.bool_dist` (proof elided · prova elidida)

```lean
theorem bool_dist (x y z : Bool) : ((x || y) && (x || z)) = (x || (y && z)) := …
```

**theorem** `TGLExt.OTrianguloAberto.bool_dist2` (proof elided · prova elidida)

```lean
theorem bool_dist2 (x y z : Bool) : ((x || z) && (y || z)) = ((x && y) || z) := …
```

**def** `TGLExt.OTrianguloAberto.resto`

> As cláusulas que não tocam a primeira letra, já descidas um posto.

```lean
def resto : List (List (ℕ × Bool)) → List (List (ℕ × Bool))
  | [] => []
  | C :: f => if tocaC C = true then resto f else fixaC C :: resto f
```

**def** `TGLExt.OTrianguloAberto.toca`

> As cláusulas que tocam a primeira letra.

```lean
def toca : List (List (ℕ × Bool)) → List (List (ℕ × Bool))
  | [] => []
  | C :: f => if tocaC C = true then C :: toca f else toca f
```

**theorem** `TGLExt.OTrianguloAberto.nao_toca_nao_cumpre` (proof elided · prova elidida)

```lean
theorem nao_toca_nao_cumpre (b : Bool) :
    ∀ C : List (ℕ × Bool), tocaC C = false →
      (C.any fun p => p.1 == 0 && p.2 == b) = false
  | [], _ => rfl
  | p :: C, h => by
      have h' : (p.1 == 0) = false ∧ tocaC C = false := …
```

**theorem** `TGLExt.OTrianguloAberto.parte` (proof elided · prova elidida)

> Ler a primeira letra em `f` é ler o resto e ler as cláusulas tocadas.

```lean
theorem parte (b : Bool) (bs : List Bool) :
    ∀ f : List (List (ℕ × Bool)),
      verificaNaFita (fixa b f) bs =
        (verificaNaFita (resto f) bs && verificaNaFita (fixa b (toca f)) bs)
  | [] => rfl
  | C :: f => by
      have ih := …
```

**def** `TGLExt.OTrianguloAberto.cruz`

> A colagem: cada resto de `A` com cada resto de `B`.

```lean
def cruz (A B : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) :=
  A.flatMap fun a => B.map fun b => a ++ b
```

**theorem** `TGLExt.OTrianguloAberto.ver_cola` (proof elided · prova elidida)

```lean
theorem ver_cola (a : List (ℕ × Bool)) (bs : List Bool) :
    ∀ B : List (List (ℕ × Bool)),
      verificaNaFita (B.map fun b => a ++ b) bs =
        ((a.any fun p => (bs[p.1]? == some p.2)) || verificaNaFita B bs)
  | [] => by simp [verificaNaFita]
  | b :: B => by
      have ih := …
```

**theorem** `TGLExt.OTrianguloAberto.ver_cruz` (proof elided · prova elidida)

> Ler a colagem é ler um lado ou o outro.

```lean
theorem ver_cruz (B : List (List (ℕ × Bool))) (bs : List Bool) :
    ∀ A : List (List (ℕ × Bool)),
      verificaNaFita (cruz A B) bs = (verificaNaFita A bs || verificaNaFita B bs)
  | [] => by simp [cruz, verificaNaFita]
  | a :: A => by
      have ih := …
```

**def** `TGLExt.OTrianguloAberto.elim`

> A regra da seta sobre a primeira letra.

```lean
def elim (f : List (List (ℕ × Bool))) : List (List (ℕ × Bool)) :=
  resto f ++ cruz (fixa true (toca f)) (fixa false (toca f))
```

**theorem** `TGLExt.OTrianguloAberto.ver_elim` (proof elided · prova elidida)

```lean
theorem ver_elim (f : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita (elim f) bs =
      (verificaNaFita (fixa true f) bs || verificaNaFita (fixa false f) bs) := …
```

**theorem** `TGLExt.OTrianguloAberto.a_seta_preserva_o_sentido` (proof elided · prova elidida)

> ★ A seta preserva o sentido, em toda fórmula.

```lean
theorem a_seta_preserva_o_sentido (f : List (List (ℕ × Bool))) :
    satisfazivel f ↔ satisfazivel (elim f) := …
```

**theorem** `TGLExt.OTrianguloAberto.mem_toca` (proof elided · prova elidida)

```lean
theorem mem_toca :
    ∀ (f : List (List (ℕ × Bool))) (C : List (ℕ × Bool)), C ∈ toca f →
      C ∈ f ∧ tocaC C = true
  | [], C, h => by simp [toca] at h
  | D :: f, C, h => by
      by_cases h0 : tocaC D = true
      · have et : toca (D :: f) = D :: toca f := …
```

**theorem** `TGLExt.OTrianguloAberto.mem_resto` (proof elided · prova elidida)

```lean
theorem mem_resto :
    ∀ (f : List (List (ℕ × Bool))) (D : List (ℕ × Bool)), D ∈ resto f →
      ∃ C ∈ f, D = fixaC C
  | [], D, h => by simp [resto] at h
  | E :: f, D, h => by
      by_cases h0 : tocaC E = true
      · have er : resto (E :: f) = resto f := …
```

**theorem** `TGLExt.OTrianguloAberto.mem_fixa` (proof elided · prova elidida)

```lean
theorem mem_fixa (b : Bool) :
    ∀ (f : List (List (ℕ × Bool))) (D : List (ℕ × Bool)), D ∈ fixa b f →
      ∃ C ∈ f, D = fixaC C
  | [], D, h => by simp [fixa] at h
  | E :: f, D, h => by
      by_cases hb : (E.any fun p => p.1 == 0 && p.2 == b) = true
      · have e1 : fixa b (E :: f) = fixa b f := …
```

**theorem** `TGLExt.OTrianguloAberto.mem_cruz` (proof elided · prova elidida)

```lean
theorem mem_cruz (A B : List (List (ℕ × Bool))) (D : List (ℕ × Bool)) (h : D ∈ cruz A B) :
    ∃ a ∈ A, ∃ b ∈ B, D = a ++ b := …
```

**theorem** `TGLExt.OTrianguloAberto.largura_da_seta` (proof elided · prova elidida)

> A largura da seta: de até `w + 1` lados saem até `w + 1` ou até `2·w`.

```lean
theorem largura_da_seta (w : ℕ) (f : List (List (ℕ × Bool)))
    (h : ∀ C ∈ f, C.length ≤ w + 1) :
    ∀ D ∈ elim f, D.length ≤ w + 1 ∨ D.length ≤ 2 * w := …
```

**theorem** `TGLExt.OTrianguloAberto.o_triangulo_aberto_se_fecha` (proof elided · prova elidida)

> O triângulo aberto se fecha: de dois lados saem dois.

```lean
theorem o_triangulo_aberto_se_fecha (f : List (List (ℕ × Bool)))
    (h : ∀ C ∈ f, C.length ≤ 2) : ∀ D ∈ elim f, D.length ≤ 2 := …
```

**theorem** `TGLExt.OTrianguloAberto.o_triangulo_fechado_vira_quadrilatero` (proof elided · prova elidida)

> O triângulo fechado: de três lados o teorema só garante quatro.

```lean
theorem o_triangulo_fechado_vira_quadrilatero (f : List (List (ℕ × Bool)))
    (h : ∀ C ∈ f, C.length ≤ 3) : ∀ D ∈ elim f, D.length ≤ 4 := …
```

**theorem** `TGLExt.OTrianguloAberto.o_quadrilatero_acontece` (proof elided · prova elidida)

> E quatro acontece: dois triângulos que partilham a letra lida.

```lean
theorem o_quadrilatero_acontece :
    elim [[(0, true), (1, true), (2, true)], [(0, false), (3, true), (4, true)]] =
      [[(2, true), (3, true), (0, true), (1, true)]] := …
```

**theorem** `TGLExt.OTrianguloAberto.lim_elim` (proof elided · prova elidida)

```lean
theorem lim_elim (n : ℕ) (f : List (List (ℕ × Bool)))
    (h : ∀ C ∈ f, ∀ p ∈ C, p.1 < n + 1) : ∀ D ∈ elim f, ∀ q ∈ D, q.1 < n := …
```

**def** `TGLExt.OTrianguloAberto.lits`

> Os literais das `n` primeiras variáveis.

```lean
def lits (n : ℕ) : List (ℕ × Bool) :=
  ((List.range n).map fun i => (i, true)) ++ ((List.range n).map fun i => (i, false))
```

**theorem** `TGLExt.OTrianguloAberto.lits_length` (proof elided · prova elidida)

```lean
theorem lits_length (n : ℕ) : (lits n).length = n + n := …
```

**theorem** `TGLExt.OTrianguloAberto.mem_lits` (proof elided · prova elidida)

```lean
theorem mem_lits (n : ℕ) (p : ℕ × Bool) (h : p.1 < n) : p ∈ lits n := …
```

**def** `TGLExt.OTrianguloAberto.todas`

> Todas as cláusulas de até dois lados sobre `n` variáveis.

```lean
def todas (n : ℕ) : List (List (ℕ × Bool)) :=
  [] :: (((lits n).map fun p => [p]) ++ ((lits n ×ˢ lits n).map fun pq => [pq.1, pq.2]))
```

**def** `TGLExt.OTrianguloAberto.cota`

> Quantas são: `(n + n) + (n + n)·(n + n) + 1`.

```lean
def cota (n : ℕ) : ℕ := (n + n) + (n + n) * (n + n) + 1
```

**theorem** `TGLExt.OTrianguloAberto.cota_eq` (proof elided · prova elidida)

```lean
theorem cota_eq (n : ℕ) : cota n = 4 * n * n + 2 * n + 1 := …
```

**theorem** `TGLExt.OTrianguloAberto.todas_length` (proof elided · prova elidida)

```lean
theorem todas_length (n : ℕ) : (todas n).length = cota n := …
```

**theorem** `TGLExt.OTrianguloAberto.cota_mono` (proof elided · prova elidida)

```lean
theorem cota_mono (n : ℕ) : cota n ≤ cota (n + 1) := …
```

**theorem** `TGLExt.OTrianguloAberto.mem_todas`

```lean
theorem mem_todas (n : ℕ) :
    ∀ C : List (ℕ × Bool), C.length ≤ 2 → (∀ p ∈ C, p.1 < n) → C ∈ todas n
  | [], _, _ => List.mem_cons_self
  | [p], _, h =>
      List.mem_cons_of_mem _ (List.mem_append_left _
        (List.mem_map.mpr ⟨p, mem_lits n p (h p (by simp)), rfl⟩))
  | [p, q], _, h =>
      List.mem_cons_of_mem _ (List.mem_append_right _
        (List.mem_map.mpr ⟨(p, q),
          List.mem_product.mpr ⟨mem_lits n p (h p (by simp)), mem_lits n q (h q (by simp))⟩,
          rfl⟩))
  | _ :: _ :: _ :: _, hl, _ => by
      simp only [List.length_cons] at hl
      omega
```

**theorem** `TGLExt.OTrianguloAberto.os_triangulos_abertos_sao_poucos` (proof elided · prova elidida)

> Sem repetição, os triângulos abertos sobre `n` variáveis são no máximo `cota n`.

```lean
theorem os_triangulos_abertos_sao_poucos (n : ℕ) (f : List (List (ℕ × Bool)))
    (hnd : f.Nodup) (hw : ∀ C ∈ f, C.length ≤ 2) (hv : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    f.length ≤ cota n := …
```

**theorem** `TGLExt.OTrianguloAberto.resto_length` (proof elided · prova elidida)

```lean
theorem resto_length : ∀ f : List (List (ℕ × Bool)), (resto f).length ≤ f.length
  | [] => Nat.le_refl _
  | C :: f => by
      have ih := …
```

**theorem** `TGLExt.OTrianguloAberto.toca_length` (proof elided · prova elidida)

```lean
theorem toca_length : ∀ f : List (List (ℕ × Bool)), (toca f).length ≤ f.length
  | [] => Nat.le_refl _
  | C :: f => by
      have ih := …
```

**theorem** `TGLExt.OTrianguloAberto.fixa_length` (proof elided · prova elidida)

```lean
theorem fixa_length (b : Bool) : ∀ f : List (List (ℕ × Bool)), (fixa b f).length ≤ f.length
  | [] => Nat.le_refl _
  | C :: f => by
      have ih := …
```

**theorem** `TGLExt.OTrianguloAberto.cruz_length` (proof elided · prova elidida)

```lean
theorem cruz_length (B : List (List (ℕ × Bool))) :
    ∀ A : List (List (ℕ × Bool)), (cruz A B).length = A.length * B.length
  | [] => by simp [cruz]
  | a :: A => by
      have ih := …
```

**theorem** `TGLExt.OTrianguloAberto.elim_length` (proof elided · prova elidida)

> O que a seta produz numa letra: no máximo `|f| + |f|·|f|` cláusulas.

```lean
theorem elim_length (f : List (List (ℕ × Bool))) :
    (elim f).length ≤ f.length + f.length * f.length := …
```

**def** `TGLExt.OTrianguloAberto.custo`

> O custo de uma letra: ler `m` cláusulas e produzir até `m + m·m`.

```lean
def custo (m : ℕ) : ℕ := m + (m + m * m)
```

**theorem** `TGLExt.OTrianguloAberto.custo_mono` (proof elided · prova elidida)

```lean
theorem custo_mono (a b : ℕ) (h : a ≤ b) : custo a ≤ custo b := …
```

**def** `TGLExt.OTrianguloAberto.fecha`

> A regra da seta letra a letra, sem repetir cláusula: (sentido, relógio). O relógio soma,
> em cada letra, as cláusulas lidas e as cláusulas produzidas.

```lean
def fecha : ℕ → List (List (ℕ × Bool)) → Bool × ℕ
  | 0, f => (verificaNaFita f [], f.length)
  | n + 1, f =>
      ((fecha n (elim f).dedup).1,
        (fecha n (elim f).dedup).2 + (f.length + (elim f).length))
```

**theorem** `TGLExt.OTrianguloAberto.ver_mem_congr` (proof elided · prova elidida)

```lean
theorem ver_mem_congr (f g : List (List (ℕ × Bool))) (bs : List Bool)
    (h : ∀ C, C ∈ f ↔ C ∈ g) : verificaNaFita f bs = verificaNaFita g bs := …
```

**theorem** `TGLExt.OTrianguloAberto.sat_dedup` (proof elided · prova elidida)

```lean
theorem sat_dedup (f : List (List (ℕ × Bool))) : satisfazivel f.dedup ↔ satisfazivel f := …
```

**theorem** `TGLExt.OTrianguloAberto.a_regra_da_seta_le_o_sentido` (proof elided · prova elidida)

> ★ A regra da seta lê o sentido, em toda fórmula.

```lean
theorem a_regra_da_seta_le_o_sentido :
    ∀ (n : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < n) →
      (fecha n f).1 = decideSAT f
  | 0, f, hlim => by
      have h := …
```

**theorem** `TGLExt.OTrianguloAberto.o_relogio_do_triangulo_aberto` (proof elided · prova elidida)

> ★ O relógio do triângulo aberto: se toda cláusula tem até dois lados, o relógio da regra
> é no máximo `custo |f| + n · custo (cota n)`.

```lean
theorem o_relogio_do_triangulo_aberto :
    ∀ (n : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, C.length ≤ 2) →
      (∀ C ∈ f, ∀ p ∈ C, p.1 < n) →
      (fecha n f).2 ≤ custo f.length + n * custo (cota n)
  | 0, f, _, _ => by
      show f.length ≤ custo f.length + 0 * custo (cota 0)
      unfold custo
      omega
  | n + 1, f, hw, hlim => by
      have hg : ∀ C ∈ (elim f).dedup, ∀ p ∈ C, p.1 < n := …
```

**def** `TGLExt.OTrianguloAberto.oito`

> Os oito triângulos fechados sobre três letras.

```lean
def oito : List (List (ℕ × Bool)) :=
  [[(0, true), (1, true), (2, true)], [(0, true), (1, true), (2, false)],
   [(0, true), (1, false), (2, true)], [(0, true), (1, false), (2, false)],
   [(0, false), (1, true), (2, true)], [(0, false), (1, true), (2, false)],
   [(0, false), (1, false), (2, true)], [(0, false), (1, false), (2, false)]]
```

**theorem** `TGLExt.OTrianguloAberto.oito_nas_tres_letras` (proof elided · prova elidida)

```lean
theorem oito_nas_tres_letras : ∀ C ∈ oito, ∀ p ∈ C, p.1 < 3 := …
```

**theorem** `TGLExt.OTrianguloAberto.oito_pela_seta` (proof elided · prova elidida)

```lean
theorem oito_pela_seta : (fecha 3 oito).1 = false := …
```

**theorem** `TGLExt.OTrianguloAberto.oito_nao_tem_nome` (proof elided · prova elidida)

> Os oito triângulos fechados não têm Nome.

```lean
theorem oito_nao_tem_nome : decideSAT oito = false := …
```

**theorem** `TGLExt.OTrianguloAberto.em_oito_nenhuma_face_cai_sozinha` (proof elided · prova elidida)

> Em `oito`, lida a primeira letra de um jeito ou de outro, toda cláusula que sobra tem
> exatamente dois lados: nenhuma vazia, nenhuma de um lado só.

```lean
theorem em_oito_nenhuma_face_cai_sozinha :
    (∀ D ∈ fixa true oito, D.length = 2) ∧ (∀ D ∈ fixa false oito, D.length = 2) := …
```

### `TGLExt.OVacuoNaCunhaTransformada` · v418 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OVacuoNaCunhaTransformada.lean)

> # O vácuo é cíclico e separante em toda cunha transformada
>
> `CunhasCovariantes` prova que o vácuo é KMS (β = 1) para o fluxo da cunha transformada e
> declara, na sua régua, o que falta para identificar esse fluxo com o grupo modular: «exigiria
> o vácuo cíclico e separante para a álgebra transformada, que decorre por conjugação mas não é
> enunciado aqui». Este módulo enuncia e prova essa peça.
>
> * `ciclico_por_conjugacao`, `separante_por_conjugacao`: se `Γ` é unitário, fixa `Ω` e leva a
>   álgebra `M` em `M'`, então `Ω` cíclico (separante) para `M` é cíclico (separante) para `M'`.
> * `vacuo_ciclico_na_cunha_transformada`, `vacuo_separante_na_cunha_transformada`: para todo
>   elemento de Poincaré `g` (Lorentz gerado e translação), o vácuo de Fock é cíclico e
>   separante para a álgebra de Weyl da cunha `g.region physicalRightWedge`.
> * `★ as_tres_pernas_em_toda_cunha`: em toda cunha da família, o vácuo é cíclico, separante e
>   KMS a β = 1 para o fluxo da cunha.
>
> O que NÃO está aqui: a identificação do fluxo com o grupo modular da cunha transformada (com
> estas três pernas ela é o teorema de unicidade de Takesaki [KNOWN], não aplicado aqui); que o
> fluxo seja o fluxo geométrico da região; a forma de área (H3), Clausius, e cunhas de direções
> nulas de um atlas curvo. A família é a do grupo gerado `generatedLorentz` com translações. O
> `β` do KMS é a temperatura inversa; `β_TGL` não aparece. O gate não se move; sem sorry, sem axiom.

**theorem** `TGLExt.OVacuoNaCunhaTransformada.symm_fixa` (proof elided · prova elidida)

```lean
theorem symm_fixa (Γ : F ≃ₗᵢ[ℂ] F) (Ω : F) (hΩ : Γ Ω = Ω) : Γ.symm Ω = Ω := …
```

**theorem** `TGLExt.OVacuoNaCunhaTransformada.ciclico_por_conjugacao` (proof elided · prova elidida)

> A ciclicidade se transporta por conjugação unitária que fixa o vetor.

```lean
theorem ciclico_por_conjugacao {M M' : VonNeumannAlgebra F} (Ω : F) (Γ : F ≃ₗᵢ[ℂ] F)
    (hΩ : Γ Ω = Ω) (hM : ∀ x : F →L[ℂ] F, x ∈ M ↔ Γ.conjStarAlgEquiv x ∈ M')
    (hc : Dense ((Submodule.span ℂ
      ((fun A : F →L[ℂ] F => A Ω) '' (M : Set (F →L[ℂ] F))) : Submodule ℂ F) : Set F)) :
    Dense ((Submodule.span ℂ
      ((fun A : F →L[ℂ] F => A Ω) '' (M' : Set (F →L[ℂ] F))) : Submodule ℂ F) : Set F) := …
```

**theorem** `TGLExt.OVacuoNaCunhaTransformada.separante_por_conjugacao` (proof elided · prova elidida)

> A propriedade de separar se transporta por conjugação unitária que fixa o vetor.

```lean
theorem separante_por_conjugacao {M M' : VonNeumannAlgebra F} (Ω : F) (Γ : F ≃ₗᵢ[ℂ] F)
    (hΩ : Γ Ω = Ω) (hM : ∀ x : F →L[ℂ] F, x ∈ M ↔ Γ.conjStarAlgEquiv x ∈ M')
    (hs : ∀ A : F →L[ℂ] F, A ∈ M → A Ω = 0 → A = 0) :
    ∀ B : F →L[ℂ] F, B ∈ M' → B Ω = 0 → B = 0 := …
```

**theorem** `TGLExt.OVacuoNaCunhaTransformada.vacuo_ciclico_na_cunha_transformada` (proof elided · prova elidida)

> O vácuo é cíclico para a álgebra de toda cunha transformada.

```lean
theorem vacuo_ciclico_na_cunha_transformada (g : PoincareEl) :
    Dense ((Submodule.span ℂ
      ((fun A : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F => A F1Rede.BosonicFock.vacuum) ''
        (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) :
          Set (F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F))) :
        Submodule ℂ F1Rede.BosonicFock.F) : Set F1Rede.BosonicFock.F) := …
```

**theorem** `TGLExt.OVacuoNaCunhaTransformada.vacuo_separante_na_cunha_transformada` (proof elided · prova elidida)

> O vácuo é separante para a álgebra de toda cunha transformada.

```lean
theorem vacuo_separante_na_cunha_transformada (g : PoincareEl) :
    ∀ B : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F,
      B ∈ F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) →
        B F1Rede.BosonicFock.vacuum = 0 → B = 0 := …
```

**theorem** `TGLExt.OVacuoNaCunhaTransformada.as_tres_pernas_em_toda_cunha` (proof elided · prova elidida)

> ★ As três pernas em toda cunha da família: cíclico, separante e KMS a β = 1.

```lean
theorem as_tres_pernas_em_toda_cunha (g : PoincareEl) :
    Dense ((Submodule.span ℂ
      ((fun A : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F => A F1Rede.BosonicFock.vacuum) ''
        (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) :
          Set (F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F))) :
        Submodule ℂ F1Rede.BosonicFock.F) : Set F1Rede.BosonicFock.F) ∧
    (∀ B : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F,
      B ∈ F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) →
        B F1Rede.BosonicFock.vacuum = 0 → B = 0) ∧
    KMSBody (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)))
      F1Rede.BosonicFock.vacuum (fluxoDaCunha g) 1 := …
```

### `TGLExt.OVetorDominadoMoraNaAlgebra` · v418 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OVetorDominadoMoraNaAlgebra.lean)

> # O vetor dominado mora na álgebra
>
> Primeira pedra do teorema de Tomita em dimensão QUALQUER (sem traço, sem dimensão finita).
> É o lema de Radon–Nikodym no comutante, na forma de vetor:
>
> se `Ω` é cíclico para o comutante `M′` e um vetor `η` é dominado por `Ω` sobre `M′`
> (`‖a′ η‖ ≤ C ‖a′ Ω‖` para todo `a′ ∈ M′`), então `η = x Ω` para um `x ∈ M`, com `‖x‖ ≤ C`.
>
> * `extensao`: para uma subálgebra `N` de operadores limitados, `Ω` com `N Ω` denso e `η`
>   dominado, existe `X` limitado com `X (a Ω) = a η`, `X Ω = η`, `‖X y‖ ≤ C ‖y‖`, e `X`
>   comuta com todo elemento de `N`.
> * `★ o_vetor_dominado_mora_na_algebra`: com `N = M′`, o operador `X` está em `M′′ = M`.
>
> O que isto NÃO é: não é o teorema de Tomita (`J M J = M′` com `S` não limitado). É o passo
> que, na prova clássica, devolve à álgebra um vetor produzido pelo resolvente do operador
> modular. Não conta passos de máquina; `AFronteira` segue aberta.

**def** `TGLExt.OVetorDominadoMoraNaAlgebra.noVetor`

> `a ↦ a ξ`, da subálgebra `N` no espaço.

```lean
def noVetor (N : Subalgebra ℂ (H →L[ℂ] H)) (ξ : H) : N →ₗ[ℂ] H where
  toFun a := (a : H →L[ℂ] H) ξ
  map_add' _ _ := rfl
  map_smul' _ _ := rfl
```

**theorem** `TGLExt.OVetorDominadoMoraNaAlgebra.noVetor_apply` (proof elided · prova elidida)

```lean
theorem noVetor_apply (N : Subalgebra ℂ (H →L[ℂ] H)) (ξ : H) (a : N) :
    noVetor N ξ a = (a : H →L[ℂ] H) ξ := …
```

**theorem** `TGLExt.OVetorDominadoMoraNaAlgebra.extensao` (proof elided · prova elidida)

> O operador `a Ω ↦ a η`, estendido ao espaço todo, comuta com `N`.

```lean
theorem extensao (N : Subalgebra ℂ (H →L[ℂ] H)) (Ω η : H)
    (hd : DenseRange (noVetor N Ω)) (C : ℝ)
    (hC : ∀ a : N, ‖(a : H →L[ℂ] H) η‖ ≤ C * ‖(a : H →L[ℂ] H) Ω‖) :
    ∃ X : H →L[ℂ] H,
      (∀ a : N, X ((a : H →L[ℂ] H) Ω) = (a : H →L[ℂ] H) η) ∧
      X Ω = η ∧
      (∀ y, ‖X y‖ ≤ C * ‖y‖) ∧
      (∀ b ∈ N, X * b = b * X) := …
```

**theorem** `TGLExt.OVetorDominadoMoraNaAlgebra.o_vetor_dominado_mora_na_algebra` (proof elided · prova elidida)

> ★ Radon–Nikodym no comutante, na forma de vetor: o vetor dominado por `Ω` sobre `M′`
> é `x Ω` com `x ∈ M`.

```lean
theorem o_vetor_dominado_mora_na_algebra (M : VonNeumannAlgebra H) (Ω η : H)
    (hd : DenseRange (noVetor M.commutant.toStarSubalgebra.toSubalgebra Ω)) (C : ℝ)
    (hC : ∀ a ∈ M.commutant, ‖a η‖ ≤ C * ‖a Ω‖) :
    ∃ x ∈ M, x Ω = η ∧ ∀ y, ‖x y‖ ≤ C * ‖y‖ := …
```

### `TGLExt.Omega418.Unit` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Omega418/Unit.lean)

**def** `Omega418.tracePoly`

```lean
def tracePoly (φ : CNF n) (t : ℝ) : ℝ :=
  ∑ x : Assignment n, (1-t) ^ custoCNF φ x
```

**def** `Omega418.normalized`

```lean
def normalized (φ : CNF n) (t : ℝ) : ℝ := tracePoly φ t / (2:ℝ)^n
```

**theorem** `Omega418.starts_at_one` (proof elided · prova elidida)

```lean
theorem starts_at_one (φ : CNF n) : normalized φ 0 = 1 := …
```

**theorem** `Omega418.first_loss` (proof elided · prova elidida)

```lean
theorem first_loss (φ : CNF n) :
    -deriv (normalized φ) 0 = (total φ : ℝ) / (2:ℝ)^n := …
```

**theorem** `Omega418.single_loss` (proof elided · prova elidida)

```lean
theorem single_loss (t : ℝ) (k : ℕ) :
    HasDerivAt (fun u : ℝ => (1-u)^k) ((k:ℝ)*(1-t)^(k-1)*(-1)) t := …
```

**theorem** `Omega418.double_loss` (proof elided · prova elidida)

```lean
theorem double_loss (k : ℕ) :
    HasDerivAt (fun t : ℝ => (k:ℝ)*(1-t)^(k-1)*(-1)) ((k:ℝ)*((k:ℝ)-1)) 0 := …
```

**theorem** `Omega418.second_loss` (proof elided · prova elidida)

```lean
theorem second_loss (φ : CNF n) :
    deriv (deriv (normalized φ)) 0 =
      (∑ x : Assignment n, (custoCNF φ x:ℝ)*((custoCNF φ x:ℝ)-1)) / (2:ℝ)^n := …
```

**theorem** `Omega418.unit_iff` (proof elided · prova elidida)

```lean
theorem unit_iff (φ : CNF n) :
    -deriv (normalized φ) 0 = 1 ↔ total φ = 2^n := …
```

**theorem** `Omega418.centered` (proof elided · prova elidida)

```lean
theorem centered (φ : CNF n) (h : -deriv (normalized φ) 0 = 1) :
    deriv (deriv (normalized φ)) 0 =
      (∑ x : Assignment n, ((custoCNF φ x:ℝ)-1)^2) / (2:ℝ)^n := …
```

**theorem** `Omega418.flat_iff` (proof elided · prova elidida)

```lean
theorem flat_iff (φ : CNF n) (h : -deriv (normalized φ) 0 = 1) :
    deriv (deriv (normalized φ)) 0 = 0 ↔ ∀ x, custoCNF φ x = 1 := …
```

**theorem** `Omega418.operator_iff` (proof elided · prova elidida)

```lean
theorem operator_iff (φ : CNF n) :
    opDaInstancia (custoCNF φ) = 1 ↔ ∀ x, custoCNF φ x = 1 := …
```

**theorem** `Omega418.unit_identity` (proof elided · prova elidida)

```lean
theorem unit_identity (φ : CNF n) (h : -deriv (normalized φ) 0 = 1) :
    opDaInstancia (custoCNF φ) = 1 ↔ deriv (deriv (normalized φ)) 0 = 0 := …
```

**theorem** `Omega418.unit_no_name` (proof elided · prova elidida)

```lean
theorem unit_no_name (φ : CNF n) (h : -deriv (normalized φ) 0 = 1) :
    ¬ SAT φ ↔ ∀ x, custoCNF φ x = 1 := …
```

**theorem** `Omega418.unit_name` (proof elided · prova elidida)

```lean
theorem unit_name (φ : CNF n) (h : -deriv (normalized φ) 0 = 1) :
    SAT φ ↔ 0 < deriv (deriv (normalized φ)) 0 := …
```

### `TGLExt.SoCaiOQueEForcado` · v418 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/SoCaiOQueEForcado.lean)

> # Só cai o que é forçado
>
> Leitura [ONTO]: Quando a palavra coincide com ela
> mesma e mais nada.
>
> Este módulo tipa as duas leituras da frase sobre a primeira letra das fórmulas da casa.
>
> Leitura (a), a letra forçada: `forcada b f` diz que a leitura oposta a `b` não deixa Nome.
>
> * `forcada_sse`: a letra é forçada a `b` se e somente se nenhuma palavra que começa pelo
>   oposto de `b` cumpre a fórmula.
> * `★ so_cai_o_que_e_forcado`: se a letra é forçada a `b`, o sentido da fórmula é o sentido
>   da leitura `b`.
> * `o_nome_unico_forca_a_letra`: se a fórmula tem um só Nome, a letra é forçada à letra dele.
> * `saber_se_e_forcada_e_ler_o_sentido`: a letra é forçada a `b` se e somente se o bit do
>   sentido da leitura oposta é `false`.
> * `★ na_estrela_com_nome_nada_e_forcado`: numa estrela com Nome, a primeira letra não é
>   forçada a nenhum dos dois valores. Aí a regra (a) para.
>
> Leitura (b), a unidade: a cláusula de uma só palavra.
>
> * `★ a_unidade_e_forcada`: se a cláusula `[(0, b)]` está na fórmula, a letra é forçada a `b`.
> * `forcada_sem_unidade`: a recíproca falha; há fórmula com a letra forçada e sem cláusula de
>   um lado.
>
> O que NÃO está aqui: procedimento polinomial que diga se uma letra é forçada. Pelo teorema
> `saber_se_e_forcada_e_ler_o_sentido`, essa pergunta é a pergunta do sentido de uma fórmula
> com uma letra a menos. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.SoCaiOQueEForcado.forcada`

> A primeira letra é forçada a `b`: a leitura oposta não deixa Nome.

```lean
def forcada (b : Bool) (f : List (List (ℕ × Bool))) : Prop := ¬ satisfazivel (fixa (!b) f)
```

**theorem** `TGLExt.SoCaiOQueEForcado.forcada_sse` (proof elided · prova elidida)

```lean
theorem forcada_sse (b : Bool) (f : List (List (ℕ × Bool))) :
    forcada b f ↔ ∀ bs : List Bool, verificaNaFita f ((!b) :: bs) = false := …
```

**theorem** `TGLExt.SoCaiOQueEForcado.so_cai_o_que_e_forcado` (proof elided · prova elidida)

> ★ Só cai o que é forçado: se a letra é forçada a `b`, o sentido é o da leitura `b`.

```lean
theorem so_cai_o_que_e_forcado (b : Bool) (f : List (List (ℕ × Bool))) (h : forcada b f) :
    satisfazivel f ↔ satisfazivel (fixa b f) := …
```

**theorem** `TGLExt.SoCaiOQueEForcado.o_nome_unico_forca_a_letra` (proof elided · prova elidida)

> O Nome único força a letra.

```lean
theorem o_nome_unico_forca_a_letra (b : Bool) (t : List Bool) (f : List (List (ℕ × Bool)))
    (hu : ∀ bs : List Bool, verificaNaFita f bs = true → bs = b :: t) : forcada b f := …
```

**theorem** `TGLExt.SoCaiOQueEForcado.saber_se_e_forcada_e_ler_o_sentido` (proof elided · prova elidida)

> Saber se a letra é forçada é ler o sentido da leitura oposta.

```lean
theorem saber_se_e_forcada_e_ler_o_sentido (b : Bool) (f : List (List (ℕ × Bool))) :
    forcada b f ↔ decideSAT (fixa (!b) f) = false := …
```

**theorem** `TGLExt.SoCaiOQueEForcado.a_estrela_com_nome_tem_as_duas_faces` (proof elided · prova elidida)

> Numa estrela com Nome, as duas leituras da primeira letra deixam Nome.

```lean
theorem a_estrela_com_nome_tem_as_duas_faces (f : List (List (ℕ × Bool)))
    (h : satisfazivel (estrela f)) :
    satisfazivel (fixa true (estrela f)) ∧ satisfazivel (fixa false (estrela f)) := …
```

**theorem** `TGLExt.SoCaiOQueEForcado.na_estrela_com_nome_nada_e_forcado` (proof elided · prova elidida)

> ★ Numa estrela com Nome nada é forçado na primeira letra.

```lean
theorem na_estrela_com_nome_nada_e_forcado (f : List (List (ℕ × Bool)))
    (h : satisfazivel (estrela f)) (b : Bool) : ¬ forcada b (estrela f) := …
```

**theorem** `TGLExt.SoCaiOQueEForcado.a_unidade_e_forcada` (proof elided · prova elidida)

> ★ A unidade é forçada: a cláusula de uma só palavra força a letra.

```lean
theorem a_unidade_e_forcada (b : Bool) (f : List (List (ℕ × Bool)))
    (h : [(0, b)] ∈ f) : forcada b f := …
```

**def** `TGLExt.SoCaiOQueEForcado.semUnidade`

> Uma fórmula de duas cláusulas de dois lados.

```lean
def semUnidade : List (List (ℕ × Bool)) := [[(0, true), (1, true)], [(0, true), (1, false)]]
```

**theorem** `TGLExt.SoCaiOQueEForcado.forcada_sem_unidade` (proof elided · prova elidida)

> A recíproca falha: letra forçada sem cláusula de um lado.

```lean
theorem forcada_sem_unidade :
    forcada true semUnidade ∧ ∀ C ∈ semUnidade, C.length = 2 := …
```

### `TGLExt.AAssinaturaEOGrupoDasCunhas` · v419 · 45 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AAssinaturaEOGrupoDasCunhas.lean)

> # A assinatura e o grupo das cunhas
>
> Três ligações, no espaço plano, entre a assinatura forçada pelos três boosts
> (`ThreeBoostRigidity`) e o grupo das cunhas do campo de Maxwell livre (`generatedLorentz`,
> `CunhasCovariantes`).
>
> 1. O grupo das cunhas é exatamente o grupo de Lorentz ortócrono (`Λ₀₀ > 0`): uma inclusão é
>    `future_lorentz_mem_generated`; a outra é `gerado_e_ortocrono`. Toda imagem da cunha direita por
>    uma transformação de Lorentz (de qualquer das quatro componentes) e uma translação é cunha da
>    família, com as três pernas e Bisognano–Wichmann.
> 2. O boost das cunhas é o fluxo de `K1`; o boost de spin `cosh(χ/2)·𝟙 + 2·senh(χ/2)·Kx`, com
>    `Kx = σx/2`, é o fluxo de `Kx`; e a congruência do bloco hermitiano pelo boost de spin é o boost das
>    cunhas.
> 3. A rigidez com boosts finitos: uma forma bilinear invariante pelos boosts finitos dos três eixos
>    (em particular, pelo grupo das cunhas) é múltipla de `η`; as matrizes do grupo das cunhas são as
>    isometrias ortócronas da forma forçada.
>
> Fora deste módulo: o espaço-tempo curvo (ver `ACinematicaDoAtlasCurvo`).

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.e0`

> O vetor do tempo.

```lean
def e0 : Fin 4 → ℝ := Pi.single 0 1
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.e0_apply_zero` (proof elided · prova elidida)

```lean
theorem e0_apply_zero : e0 0 = 1 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.mulVec_e0` (proof elided · prova elidida)

```lean
theorem mulVec_e0 (A : Matrix (Fin 4) (Fin 4) ℝ) (i : Fin 4) : (A *ᵥ e0) i = A i 0 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.tempo_do_tempo` (proof elided · prova elidida)

> A coordenada temporal da imagem do vetor do tempo é a entrada `(0,0)`.

```lean
theorem tempo_do_tempo (L : LorentzGrp) : lorentzLinear L timeBasis 0 = L.val 0 0 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.ortocrono_mul` (proof elided · prova elidida)

> O produto de duas matrizes de Lorentz ortócronas é ortócrono (Cauchy–Schwarz na coluna e na
>     linha do tempo).

```lean
theorem ortocrono_mul (A B : LorentzGrp) (hA : 0 < A.val 0 0) (hB : 0 < B.val 0 0) :
    0 < (A * B).val 0 0 := …
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.ortocrono`

> O subgrupo ortócrono: as matrizes de Lorentz com `Λ₀₀ > 0`.

```lean
def ortocrono : Subgroup LorentzGrp where
  carrier := {L | 0 < L.val 0 0}
  one_mem' := by
    show (0 : ℝ) < (1 : LorentzGrp).val 0 0
    rw [lorentzGrp_one_val]
    simp
  mul_mem' := by
    intro A B hA hB
    exact ortocrono_mul A B hA hB
  inv_mem' := by
    intro A hA
    show 0 < (A⁻¹).val 0 0
    have h : (A⁻¹).val 0 0 = A.val 0 0 := by
      show lorentzInv A.val 0 0 = A.val 0 0
      simp [lorentzInv, eta4, Matrix.mul_apply, Matrix.diagonal_apply, Matrix.transpose_apply]
    rw [h]
    exact hA
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.espacial_ortocrono` (proof elided · prova elidida)

```lean
theorem espacial_ortocrono (Q : Spatial ≃ₗᵢ[ℝ] Spatial) : 0 < (spatialLorentz Q).val 0 0 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.boost_ortocrono` (proof elided · prova elidida)

```lean
theorem boost_ortocrono (χ : ℝ) : 0 < (theBoost χ).val 0 0 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.gerado_e_ortocrono` (proof elided · prova elidida)

> [KERNEL] Todo elemento do grupo das cunhas é ortócrono.

```lean
theorem gerado_e_ortocrono : generatedLorentz ≤ ortocrono := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.o_grupo_das_cunhas_e_o_ortocrono` (proof elided · prova elidida)

> [KERNEL] ★★★ O GRUPO DAS CUNHAS É O GRUPO DE LORENTZ ORTÓCRONO: uma matriz de Lorentz está no
>     grupo gerado pelas transformações ortogonais do espaço e pelo boost do eixo da cunha se e só se
>     `Λ₀₀ > 0`. Uma inclusão é `future_lorentz_mem_generated`; a outra, `gerado_e_ortocrono`.

```lean
theorem o_grupo_das_cunhas_e_o_ortocrono (L : LorentzGrp) :
    L ∈ generatedLorentz ↔ 0 < L.val 0 0 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.entrada_temporal_nao_nula` (proof elided · prova elidida)

> A entrada `(0,0)` de uma matriz de Lorentz nunca é nula (`Λ₀₀² = 1 + Σ Λᵢ₀² ≥ 1`).

```lean
theorem entrada_temporal_nao_nula (L : LorentzGrp) : L.val 0 0 ≠ 0 := …
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.reversaoMat`

> A reversão do tempo `diag(−1, 1, 1, 1)`.

```lean
def reversaoMat : Matrix (Fin 4) (Fin 4) ℝ := Matrix.diagonal ![-1, 1, 1, 1]
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.reversao_isLorentz` (proof elided · prova elidida)

```lean
theorem reversao_isLorentz : IsLorentz reversaoMat := …
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.reversao`

> A reversão do tempo como elemento do grupo de Lorentz (fora do ortócrono).

```lean
def reversao : LorentzGrp := ⟨reversaoMat, reversao_isLorentz⟩
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.action_mul_apply` (proof elided · prova elidida)

```lean
theorem action_mul_apply (A B : LorentzGrp) (x : Spacetime) :
    action (A * B) x = action A (action B x) := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.reversao_coord` (proof elided · prova elidida)

```lean
theorem reversao_coord (x : Spacetime) (i : Fin 4) :
    action reversao x i = ![-1, 1, 1, 1] i * x i := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.reversao_involucao` (proof elided · prova elidida)

```lean
theorem reversao_involucao (x : Spacetime) : action reversao (action reversao x) = x := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.reversao_na_cunha` (proof elided · prova elidida)

```lean
theorem reversao_na_cunha (x : Spacetime) (hx : x ∈ physicalRightWedge) :
    action reversao x ∈ physicalRightWedge := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.reversao_fixa_a_cunha` (proof elided · prova elidida)

> A reversão do tempo fixa a cunha direita.

```lean
theorem reversao_fixa_a_cunha : action reversao '' physicalRightWedge = physicalRightWedge := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.toda_cunha_de_lorentz_esta_na_familia` (proof elided · prova elidida)

> [KERNEL] ★★★ TODA CUNHA DE LORENTZ É DA FAMÍLIA: a imagem da cunha direita por QUALQUER
>     transformação de Lorentz (das quatro componentes) seguida de uma translação é uma cunha da família
>     `PoincareEl` da rede. Se `Λ₀₀ < 0`, a cunha é a mesma que a de `Λ·T`, que é ortócrona.

```lean
theorem toda_cunha_de_lorentz_esta_na_familia (L : LorentzGrp) (b : Spacetime) :
    ∃ g : PoincareEl, g.region physicalRightWedge =
      translateRegion b (action L '' physicalRightWedge) := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.toda_cunha_de_lorentz_tem_as_tres_pernas_e_bw` (proof elided · prova elidida)

> [KERNEL] ★★★ A FAMÍLIA DE LORENTZ DAS CUNHAS, NO ESPAÇO PLANO, PARA O CAMPO DE MAXWELL LIVRE:
>     toda cunha obtida da cunha direita por uma transformação de Lorentz e uma translação tem o vácuo
>     cíclico e separante, a condição KMS a `β = 1` e a forma de Bisognano–Wichmann.

```lean
theorem toda_cunha_de_lorentz_tem_as_tres_pernas_e_bw (L : LorentzGrp) (b : Spacetime) :
    ∃ g : PoincareEl, g.region physicalRightWedge =
        translateRegion b (action L '' physicalRightWedge) ∧
      (Dense ((Submodule.span ℂ
        ((fun A : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F => A F1Rede.BosonicFock.vacuum) ''
          (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) :
            Set (F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F))) :
          Submodule ℂ F1Rede.BosonicFock.F) : Set F1Rede.BosonicFock.F) ∧
      (∀ B : F1Rede.BosonicFock.F →L[ℂ] F1Rede.BosonicFock.F,
        B ∈ F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) →
          B F1Rede.BosonicFock.vacuum = 0 → B = 0) ∧
      KMSBody (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)))
        F1Rede.BosonicFock.vacuum (fluxoDaCunha g) 1) ∧
      ORDEM016.D6.PairTomitaAnalyticRealizationMeasured
        (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge))).toStarSubalgebra
        F1Rede.BosonicFock.vacuum
        (((F1Rede.BosonicFock.gamma g.unitary).symm.trans F1Fecho.Antilinear.canonicalFockJ).trans
          (F1Rede.BosonicFock.gamma g.unitary))
        (fun t => F1Rede.BosonicFock.gamma ((impulso g (2 * Real.pi * (-t))).unitary)) := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.o_boost_das_cunhas_e_o_fluxo_de_K1` (proof elided · prova elidida)

> [KERNEL] ★ O boost das cunhas é o fluxo do gerador `K1` (entrada a entrada):
>     `d/dχ boostMat χ = K1 · boostMat χ`, com `boostMat 0 = 1`.

```lean
theorem o_boost_das_cunhas_e_o_fluxo_de_K1 (χ : ℝ) (i j : Fin 4) :
    HasDerivAt (fun s => boostMat s i j) ((K1 * boostMat χ) i j) χ := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.boostMat_zero` (proof elided · prova elidida)

```lean
theorem boostMat_zero : boostMat 0 = 1 := …
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.simetrica`

> A matriz real simétrica `[[c, s], [s, c]]` vista no bloco complexo.

```lean
def simetrica (c s : ℝ) : M2 := !![(c : ℂ), (s : ℂ); (s : ℂ), (c : ℂ)]
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.simetrica_conjTranspose` (proof elided · prova elidida)

```lean
theorem simetrica_conjTranspose (c s : ℝ) : (simetrica c s)ᴴ = simetrica c s := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.congruencia_simetrica` (proof elided · prova elidida)

> A congruência do bloco hermitiano por `[[c, s], [s, c]]` com `c² − s² = 1` é um boost no plano
>     `(t, x)`, com `cosh = c² + s²` e `senh = 2cs`.

```lean
theorem congruencia_simetrica (c s t x y z : ℝ) (h1 : c ^ 2 - s ^ 2 = 1) :
    simetrica c s * herm4 t x y z * simetrica c s =
      herm4 ((c ^ 2 + s ^ 2) * t + 2 * c * s * x) (2 * c * s * t + (c ^ 2 + s ^ 2) * x) y z := …
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.spinBoost`

> O boost de spin do eixo da cunha: `cosh(χ/2)·𝟙 + 2·senh(χ/2)·Kx`.

```lean
def spinBoost (χ : ℝ) : M2 := (Real.cosh (χ / 2) : ℂ) • (1 : M2) + (2 * Real.sinh (χ / 2) : ℂ) • Kx
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.spinBoost_eq` (proof elided · prova elidida)

```lean
theorem spinBoost_eq (χ : ℝ) : spinBoost χ = simetrica (Real.cosh (χ / 2)) (Real.sinh (χ / 2)) := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.spinBoost_conjTranspose` (proof elided · prova elidida)

```lean
theorem spinBoost_conjTranspose (χ : ℝ) : (spinBoost χ)ᴴ = spinBoost χ := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.spinBoost_zero` (proof elided · prova elidida)

```lean
theorem spinBoost_zero : spinBoost 0 = 1 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.Kx_mul_Kx` (proof elided · prova elidida)

```lean
theorem Kx_mul_Kx : Kx * Kx = (1 / 4 : ℂ) • (1 : M2) := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.o_boost_de_spin_e_o_fluxo_de_Kx` (proof elided · prova elidida)

> [KERNEL] ★ O boost de spin é o fluxo do gerador `Kx` (entrada a entrada):
>     `d/dχ A(χ) = Kx · A(χ)`, com `A(0) = 𝟙` (`spinBoost_zero`).

```lean
theorem o_boost_de_spin_e_o_fluxo_de_Kx (χ : ℝ) (i j : Fin 2) :
    HasDerivAt (fun s => spinBoost s i j) ((Kx * spinBoost χ) i j) χ := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.a_ponte_do_spin` (proof elided · prova elidida)

> [KERNEL] ★★ A PONTE DO SPIN: o boost das cunhas é a congruência do bloco hermitiano pelo boost de
>     spin, `A(χ)·embed v·A(χ)ᴴ = embed (boostMat χ · v)`, com `A(χ) = cosh(χ/2)·𝟙 + 2·senh(χ/2)·Kx`.

```lean
theorem a_ponte_do_spin (χ : ℝ) (v : Four) :
    spinBoost χ * embed v * (spinBoost χ)ᴴ = embed (boostMat χ *ᵥ v) := …
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.eixo`

> Os três eixos de boost.

```lean
def eixo : Fin 3 → Matrix (Fin 4) (Fin 4) ℝ := ![K1, K2, K3]
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.boostAoLongo`

> O boost finito ao longo do eixo `i`: `1 + senh χ·Kᵢ + (cosh χ − 1)·Kᵢ²`.

```lean
def boostAoLongo (i : Fin 3) (χ : ℝ) : Matrix (Fin 4) (Fin 4) ℝ :=
  1 + Real.sinh χ • eixo i + (Real.cosh χ - 1) • (eixo i * eixo i)
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.boostAoLongo_zero` (proof elided · prova elidida)

> O boost ao longo do primeiro eixo é o boost das cunhas.

```lean
theorem boostAoLongo_zero (χ : ℝ) : boostAoLongo 0 χ = boostMat χ := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.boostAoLongo_isLorentz` (proof elided · prova elidida)

```lean
theorem boostAoLongo_isLorentz (i : Fin 3) (χ : ℝ) : IsLorentz (boostAoLongo i χ) := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.boostAoLongo_tempo` (proof elided · prova elidida)

```lean
theorem boostAoLongo_tempo (i : Fin 3) (χ : ℝ) : boostAoLongo i χ 0 0 = Real.cosh χ := …
```

**def** `TGLExt.AAssinaturaEOGrupoDasCunhas.boostAoLongoGrp`

> O boost finito ao longo do eixo `i` como elemento do grupo de Lorentz.

```lean
def boostAoLongoGrp (i : Fin 3) (χ : ℝ) : LorentzGrp := ⟨boostAoLongo i χ, boostAoLongo_isLorentz i χ⟩
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.eixo_simetrico` (proof elided · prova elidida)

```lean
theorem eixo_simetrico (i : Fin 3) : (eixo i)ᵀ = eixo i := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.infinitesimal_de_finito` (proof elided · prova elidida)

> [KERNEL] ★ DO FINITO AO INFINITESIMAL: se a forma `G` é invariante pelos boosts finitos
>     `1 + senh χ·K + (cosh χ − 1)·K²` de um gerador simétrico `K`, para todo `χ`, então `K` preserva `G`
>     infinitesimalmente. Sem derivada: a parte ímpar em `χ` em dois valores de `χ`.

```lean
theorem infinitesimal_de_finito (G K : Matrix (Fin 4) (Fin 4) ℝ) (hK : Kᵀ = K)
    (h : ∀ χ : ℝ, (1 + Real.sinh χ • K + (Real.cosh χ - 1) • (K * K))ᵀ * G *
      (1 + Real.sinh χ • K + (Real.cosh χ - 1) • (K * K)) = G) :
    InSOEta G K := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.rigidez_com_boosts_finitos` (proof elided · prova elidida)

> [KERNEL] ★★★ A RIGIDEZ COM BOOSTS FINITOS: uma forma bilinear real em quatro dimensões invariante
>     pelos boosts finitos dos três eixos é múltipla de `η = diag(1, −1, −1, −1)`. Nenhuma métrica é
>     suposta: a forma é qualquer.

```lean
theorem rigidez_com_boosts_finitos (G : ThreeBoostRigidity.Form)
    (h : ∀ (i : Fin 3) (χ : ℝ), (boostAoLongo i χ)ᵀ * G * boostAoLongo i χ = G) :
    G = G 0 0 • eta4 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.o_grupo_das_cunhas_forca_a_assinatura` (proof elided · prova elidida)

> [KERNEL] ★★★ O GRUPO DAS CUNHAS FORÇA A ASSINATURA: uma forma bilinear invariante por todo o grupo
>     das cunhas é múltipla de `η`.

```lean
theorem o_grupo_das_cunhas_forca_a_assinatura (G : ThreeBoostRigidity.Form)
    (h : ∀ L ∈ generatedLorentz, (L.val)ᵀ * G * L.val = G) : G = G 0 0 • eta4 := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.o_grupo_da_forma_forcada` (proof elided · prova elidida)

> [KERNEL] ★★ O GRUPO DA FORMA FORÇADA: se `G` é preservada pelos três geradores de impulso do par
>     (`ThreeBoostRigidity.Common G`) e `G₀₀ ≠ 0`, as isometrias de `G` são exatamente as matrizes de
>     Lorentz.

```lean
theorem o_grupo_da_forma_forcada (G : ThreeBoostRigidity.Form) (hG : ThreeBoostRigidity.Common G)
    (h0 : G 0 0 ≠ 0) (A : Matrix (Fin 4) (Fin 4) ℝ) : IsLorentz A ↔ Aᵀ * G * A = G := …
```

**theorem** `TGLExt.AAssinaturaEOGrupoDasCunhas.o_grupo_das_cunhas_e_o_da_forma_forcada` (proof elided · prova elidida)

> [KERNEL] ★★★ O GRUPO DAS CUNHAS É O GRUPO ORTÓCRONO DA FORMA FORÇADA: se `G` é preservada pelos
>     três geradores de impulso do par (`ThreeBoostRigidity.Common G`) e `G₀₀ ≠ 0`, uma matriz está no
>     grupo das cunhas se e só se preserva `G` e tem `A₀₀ > 0`.

```lean
theorem o_grupo_das_cunhas_e_o_da_forma_forcada (G : ThreeBoostRigidity.Form)
    (hG : ThreeBoostRigidity.Common G) (h0 : G 0 0 ≠ 0) (A : Matrix (Fin 4) (Fin 4) ℝ) :
    (∃ L ∈ generatedLorentz, L.val = A) ↔ (Aᵀ * G * A = G ∧ 0 < A 0 0) := …
```

