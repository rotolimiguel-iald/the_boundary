<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 150 of 180 · parte 150 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_149.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_151.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AParedeDaCota` · v418 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AParedeDaCota.lean)

> # A parede da cota
>
> Leitura [ONTO]: cota, não medida: ou é
> uma cota (teorema) ou não vale ser mencionado.
>
> Este módulo não fecha a cota. Ele desenha a parede só com teoremas.
>
> **1. A hipótese que falta, isolada.** `a_parede`: `AFronteira` vale se e somente se existe
> uma máquina `TM2` que computa `decideSAT` nas codificações da casa com relógio dominado por
> um polinômio. É o termo selado `a_fronteira_e_o_relogio`, repetido aqui como o desenho.
>
> **2. O que cada regra tipada dá, e o que ela custa, em teorema.**
> * A regra de Boole no psibit é correta para toda fórmula; na forma literal tem `2^n − 1`
>   apagamentos (`a_regra_de_boole_le_o_sentido`, `apagamentos_eq`).
> * A derivada é bijeção para toda função (`a_derivada_e_a_integral_sao_a_mesma_bijecao`), e
>   `★ o_polinomio_da_clausula_cheia`: a fórmula de UMA cláusula com `n` literais tem
>   polinômio com `2^n − 1` monômios. Escrever o polinômio é exponencial já numa fórmula de
>   tamanho `n`, em qualquer ordem (há uma cláusula só).
> * A cauda em `s = 0` conta os falsos e pode valer `2^n` (`a_cauda_no_zero_pode_ser_o_todo`).
> * O J é o mesmo para toda fórmula e não distingue sentidos (`o_J_nao_le_o_sentido`).
>
> `★ a_parede_desenhada` junta esses enunciados num termo só.
>
> O que NÃO está aqui: prova de que a máquina de relógio polinomial existe (seria fechar a
> cota) nem prova de que não existe (seria a cota inferior geral). As cotas do item 2 são das
> regras na forma em que foram tipadas; não são cota inferior para toda máquina. `AFronteira`
> segue `[OPEN]`; sem sorry, sem axiom.

**theorem** `TGLExt.AParedeDaCota.a_parede` (proof elided · prova elidida)

> ★ A parede: a fronteira é exatamente a máquina com relógio polinomial.

```lean
theorem a_parede :
    AFronteira ↔
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT,
        RelogioPolinomial h.time := …
```

**def** `TGLExt.AParedeDaCota.orF`

> A leitura «alguma letra é verdadeira».

```lean
def orF (w : List Bool) : Bool := w.any id
```

**theorem** `TGLExt.AParedeDaCota.mob_da_constante`

```lean
theorem mob_da_constante : ∀ w : List Bool, mob (fun _ => true) w = !(w.any id)
  | [] => by
      rw [mob_nil]
      rfl
  | false :: t => by
      rw [mob_false]
      exact mob_da_constante t
  | true :: t => by
      rw [mob_true]
      exact mob_do_nulo t
```

**theorem** `TGLExt.AParedeDaCota.mob_da_negacao` (proof elided · prova elidida)

```lean
theorem mob_da_negacao (a : List Bool → Bool) (w : List Bool) :
    mob (fun v => xor (a v) true) w = xor (mob a w) (!(w.any id)) := …
```

**theorem** `TGLExt.AParedeDaCota.mob_orF` (proof elided · prova elidida)

> O polinômio de `orF`: todo monômio não vazio aparece.

```lean
theorem mob_orF : ∀ w : List Bool, mob orF w = w.any id
  | [] => by
      rw [mob_nil]
      rfl
  | false :: t => by
      rw [mob_false]
      exact mob_orF t
  | true :: t => by
      rw [mob_true]
      have h : (fun u => xor (orF (false :: u)) (orF (true :: u))) =
          fun v => xor (orF v) true := …
```

**theorem** `TGLExt.AParedeDaCota.mob_congr`

> A derivada só olha as leituras do mesmo comprimento.

```lean
theorem mob_congr : ∀ (w : List Bool) (a b : List Bool → Bool),
    (∀ u : List Bool, u.length = w.length → a u = b u) → mob a w = mob b w
  | [], a, b, h => by
      rw [mob_nil, mob_nil]
      exact h [] rfl
  | false :: t, a, b, h => by
      rw [mob_false, mob_false]
      apply mob_congr t
      intro u hu
      exact h (false :: u) (by simp [hu])
  | true :: t, a, b, h => by
      rw [mob_true, mob_true]
      apply mob_congr t
      intro u hu
      show xor (a (false :: u)) (a (true :: u)) = xor (b (false :: u)) (b (true :: u))
      rw [h (false :: u) (by simp [hu]), h (true :: u) (by simp [hu])]
```

**theorem** `TGLExt.AParedeDaCota.conta_cons` (proof elided · prova elidida)

```lean
theorem conta_cons (b : Bool) (p : List Bool → Bool) : ∀ l : List (List Bool),
    ((l.map (List.cons b)).filter p).length = (l.filter fun t => p (b :: t)).length
  | [] => rfl
  | x :: l => by
      have ih := …
```

**def** `TGLExt.AParedeDaCota.comLetra`

> Quantas leituras de `n` letras têm alguma letra verdadeira.

```lean
def comLetra (n : ℕ) : ℕ := ((palavras n).filter fun w => w.any id).length
```

**theorem** `TGLExt.AParedeDaCota.comLetra_succ` (proof elided · prova elidida)

```lean
theorem comLetra_succ (n : ℕ) : comLetra (n + 1) = 2 ^ n + comLetra n := …
```

**theorem** `TGLExt.AParedeDaCota.comLetra_eq` (proof elided · prova elidida)

```lean
theorem comLetra_eq : ∀ n : ℕ, comLetra n + 1 = 2 ^ n
  | 0 => by
      simp [comLetra, palavras]
  | n + 1 => by
      have ih := …
```

**def** `TGLExt.AParedeDaCota.cheia`

> A cláusula cheia: os `n` primeiros literais, todos positivos.

```lean
def cheia : ℕ → List (ℕ × Bool)
  | 0 => []
  | n + 1 => (0, true) :: (cheia n).map fun p => (p.1 + 1, p.2)
```

**theorem** `TGLExt.AParedeDaCota.any_da_cheia` (proof elided · prova elidida)

```lean
theorem any_da_cheia : ∀ w : List Bool,
    ((cheia w.length).any fun p => (w[p.1]? == some p.2)) = w.any id
  | [] => rfl
  | b :: t => by
      have ih := …
```

**theorem** `TGLExt.AParedeDaCota.leitura_da_cheia` (proof elided · prova elidida)

> A leitura da fórmula de uma cláusula cheia é `orF`.

```lean
theorem leitura_da_cheia (w : List Bool) : verificaNaFita [cheia w.length] w = orF w := …
```

**theorem** `TGLExt.AParedeDaCota.o_polinomio_da_clausula_cheia` (proof elided · prova elidida)

> ★ O polinômio da fórmula de UMA cláusula com `n` literais tem `2^n − 1` monômios.

```lean
theorem o_polinomio_da_clausula_cheia (n : ℕ) :
    ((palavras n).filter fun w => mob (verificaNaFita [cheia n]) w).length + 1 = 2 ^ n := …
```

**theorem** `TGLExt.AParedeDaCota.a_parede_desenhada` (proof elided · prova elidida)

> ★ A parede desenhada: a hipótese que falta e o que cada regra tipada dá e custa.

```lean
theorem a_parede_desenhada :
    (AFronteira ↔
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida decideSAT,
        RelogioPolinomial h.time) ∧
    (∀ (n : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < n) →
      TGLExt.ARegraDeBooleNoPsibit.arvore n f = decideSAT f) ∧
    (∀ n : ℕ, TGLExt.ARegraDeBooleNoPsibit.apagamentos n + 1 = 2 ^ n) ∧
    (∀ g : List Bool → Bool, mob (mob g) = g) ∧
    (∀ n : ℕ,
      ((palavras n).filter fun w => mob (verificaNaFita [cheia n]) w).length + 1 = 2 ^ n) ∧
    (∀ n : ℕ, TGLExt.OTempoEACauda.cauda (fun _ : Fin n → Bool => 1) 0 = (2 : ℝ) ^ n) ∧
    (∀ n : ℕ, ∃ f g : List (List (ℕ × Bool)),
      jDaCNF n f = jDaCNF n g ∧ decideSAT f = true ∧ decideSAT g = false) := …
```

### `TGLExt.AParidadeDoPsibitEmH4` · v418 · 41 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AParidadeDoPsibitEmH4.lean)

> # A paridade do psibit como operador de H4
>
> Continua `TGLExt.OPsibitEmH4` (o par de bits como base ortonormal de `H4`). Aqui entram:
>
> 1. A CONVENÇÃO DOS BITS, a mesma do código (`_nominate` do ACOM mirror, embutido no um.py):
>    primeiro bit `[L < 0]`, segundo bit `[∂L > 0]`, índice `2·[L<0] + [∂L>0]`.
> 2. OS QUATRO NOMES do Tratado, presos ao PAR DE SINAIS (não ao índice):
>    COLAPSO⁺ (+,−), ASCENSÃO⁺ (+,+), EMERGÊNCIA⁻ (−,+), QUEDA⁻ (−,−).
> 3. A PARIDADE `sign L · sign ∂L`, e o vetor `PARITY = [−1,+1,+1,−1]` do código:
>    `★ o_vetor_do_codigo_e_o_produto_dos_sinais`.
> 4. A DIVERGÊNCIA DA TABELA, em teorema: com a numeração da tabela (|2⟩ = (−,+), |3⟩ = (−,−)) o
>    mesmo vetor `PARITY` dá `sign ∂L`, e não o produto (`com_a_tabela_o_vetor_le_so_o_verbo`,
>    `a_tabela_e_a_formula_divergem`). Este módulo segue a FÓRMULA (o produto), como o
>    `TGLExt.Psibit`. A divergência fica dita; não é corrigida aqui.
> 5. OS OPERADORES em `H4`: `sinalDaPalavra` (lê `sign L`), `sinalDoVerbo` (lê `sign ∂L`) e
>    `paridade` (o produto dos dois). São involuções autoadjuntas que comutam; os kets são os
>    autovetores comuns e o par de autovalores lê o estado (`★ os_dois_sinais_leem_o_estado`).
>    `★ a_paridade_e_involucao_autoadjunta`, `a_paridade_guarda_a_norma`,
>    `a_paridade_parte_o_espaco` (todo vetor é concordante + discordante).
> 6. O OPERADOR DA PALAVRA `W L dL := ket (bits L dL)` e a sua leitura pelos sinais reais
>    (`o_operador_da_palavra_le_os_sinais`), fora dos zeros.
> 7. A FIXAÇÃO DO VERBO À PALAVRA: `L_recon = s · g² · (1 + betatgl · paridade)`. Com
>    `0 < betatgl < 1` e `g ≠ 0`, a reconstrução guarda a Palavra (o sinal) e a paridade se lê
>    de volta (`★ a_fixacao_guarda_a_palavra_e_a_paridade`). `betatgl` entra como PARÂMETRO com
>    a hipótese `0 < betatgl < 1`; o valor `α·√e` não é usado nem afirmado aqui.
>
> O que NÃO está aqui: quem calcula `L` e `∂L` (a dinâmica); a base de Bell (módulo
> `ABaseDeBellEmH4`); nenhum enunciado sobre `AFronteira`, que segue [OPEN].
> Sem sorry, sem axiom.

**def** `TGLExt.AParidadeDoPsibitEmH4.bits`

> Os dois bits do código: `[L < 0]` e `[∂L > 0]`.

```lean
noncomputable def bits (L dL : ℝ) : Bool × Bool := (decide (L < 0), decide (0 < dL))
```

**def** `TGLExt.AParidadeDoPsibitEmH4.indice`

> O índice do código: `2·[L<0] + [∂L>0]`.

```lean
def indice (p : Bool × Bool) : Fin 4 :=
  ⟨2 * p.1.toNat + p.2.toNat, by rcases p with ⟨a, b⟩; cases a <;> cases b <;> decide⟩
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.o_indice_e_bijecao` (proof elided · prova elidida)

```lean
theorem o_indice_e_bijecao : Function.Bijective indice := …
```

**def** `TGLExt.AParidadeDoPsibitEmH4.sL`

> O sinal da Palavra (`sign L`) lido do primeiro bit.

```lean
def sL (p : Bool × Bool) : ℤ := if p.1 then -1 else 1
```

**def** `TGLExt.AParidadeDoPsibitEmH4.sV`

> O sinal do Verbo (`sign ∂L`) lido do segundo bit.

```lean
def sV (p : Bool × Bool) : ℤ := if p.2 then 1 else -1
```

**def** `TGLExt.AParidadeDoPsibitEmH4.par`

> A paridade: o produto dos dois sinais.

```lean
def par (p : Bool × Bool) : ℤ := sL p * sV p
```

**def** `TGLExt.AParidadeDoPsibitEmH4.PARITY`

> O vetor do código: `PARITY = [-1, +1, +1, -1]`, por índice.

```lean
def PARITY : Fin 4 → ℤ := ![-1, 1, 1, -1]
```

**def** `TGLExt.AParidadeDoPsibitEmH4.SIGN_L_OF_STATE`

> O vetor do código: `SIGN_L_OF_STATE = [+1, +1, -1, -1]`, por índice.

```lean
def SIGN_L_OF_STATE : Fin 4 → ℤ := ![1, 1, -1, -1]
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.o_vetor_do_codigo_e_o_produto_dos_sinais` (proof elided · prova elidida)

> ★ Com o índice da fórmula, o vetor `PARITY` do código é o produto `sign L · sign ∂L`, e
>     `SIGN_L_OF_STATE` é `sign L`.

```lean
theorem o_vetor_do_codigo_e_o_produto_dos_sinais :
    (∀ p, PARITY (indice p) = par p) ∧ (∀ p, SIGN_L_OF_STATE (indice p) = sL p) := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_paridade_e_um_sinal` (proof elided · prova elidida)

```lean
theorem a_paridade_e_um_sinal (p : Bool × Bool) : par p = 1 ∨ par p = -1 := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.par_mul_par` (proof elided · prova elidida)

```lean
theorem par_mul_par (p : Bool × Bool) : par p * par p = 1 := …
```

**inductive** `TGLExt.AParidadeDoPsibitEmH4.Nome`

> Os quatro estados do Tratado.

```lean
inductive Nome where
  | colapso | ascensao | emergencia | queda
  deriving DecidableEq, Fintype
```

**def** `TGLExt.AParidadeDoPsibitEmH4.Nome.par`

> O par de bits de cada nome: COLAPSO⁺ (+,−), ASCENSÃO⁺ (+,+), EMERGÊNCIA⁻ (−,+),
>     QUEDA⁻ (−,−).

```lean
def Nome.par : Nome → Bool × Bool
  | .colapso => (false, false)
  | .ascensao => (false, true)
  | .emergencia => (true, true)
  | .queda => (true, false)
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.os_nomes_sao_os_quatro_pares` (proof elided · prova elidida)

```lean
theorem os_nomes_sao_os_quatro_pares : Function.Bijective Nome.par := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.os_sinais_dos_nomes` (proof elided · prova elidida)

> Os sinais de cada nome, como no Tratado.

```lean
theorem os_sinais_dos_nomes :
    (sL Nome.colapso.par = 1 ∧ sV Nome.colapso.par = -1)
    ∧ (sL Nome.ascensao.par = 1 ∧ sV Nome.ascensao.par = 1)
    ∧ (sL Nome.emergencia.par = -1 ∧ sV Nome.emergencia.par = 1)
    ∧ (sL Nome.queda.par = -1 ∧ sV Nome.queda.par = -1) := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_paridade_dos_nomes` (proof elided · prova elidida)

> Concordantes (paridade +1): ASCENSÃO⁺ e QUEDA⁻. Discordantes (−1): COLAPSO⁺ e
>     EMERGÊNCIA⁻. É a leitura do produto.

```lean
theorem a_paridade_dos_nomes :
    par Nome.ascensao.par = 1 ∧ par Nome.queda.par = 1
    ∧ par Nome.colapso.par = -1 ∧ par Nome.emergencia.par = -1 := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.o_indice_dos_nomes` (proof elided · prova elidida)

> O índice da fórmula em cada nome: 0, 1, 3, 2. A tabela do Tratado e da patente numera
>     EMERGÊNCIA⁻ como 2 e QUEDA⁻ como 3.

```lean
theorem o_indice_dos_nomes :
    indice Nome.colapso.par = 0 ∧ indice Nome.ascensao.par = 1
    ∧ indice Nome.emergencia.par = 3 ∧ indice Nome.queda.par = 2 := …
```

**def** `TGLExt.AParidadeDoPsibitEmH4.tabela`

> A numeração da TABELA (Tratado e patente): |0⟩ (+,−), |1⟩ (+,+), |2⟩ (−,+), |3⟩ (−,−).

```lean
def tabela : Fin 4 → Bool × Bool := ![(false, false), (false, true), (true, true), (true, false)]
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.com_a_tabela_o_vetor_le_so_o_verbo` (proof elided · prova elidida)

> Com a numeração da tabela, o vetor `PARITY` do código lê só `sign ∂L` (o Verbo).

```lean
theorem com_a_tabela_o_vetor_le_so_o_verbo : ∀ i, PARITY i = sV (tabela i) := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_tabela_e_a_formula_divergem` (proof elided · prova elidida)

> A tabela e a fórmula divergem exatamente nos índices 2 e 3, e com a tabela o vetor
>     `PARITY` não é o produto dos sinais.

```lean
theorem a_tabela_e_a_formula_divergem :
    (∀ i, indice (tabela i) = i ↔ (i = 0 ∨ i = 1))
    ∧ indice (tabela 2) = 3 ∧ indice (tabela 3) = 2
    ∧ PARITY 2 ≠ par (tabela 2) ∧ PARITY 3 ≠ par (tabela 3) := …
```

**def** `TGLExt.AParidadeDoPsibitEmH4.diag`

> O operador diagonal de um sinal por estado.

```lean
noncomputable def diag (s : Bool × Bool → ℤ) : H4 →ₗ[ℂ] H4 where
  toFun x := WithLp.toLp 2 (fun p => (s p : ℂ) * x p)
  map_add' x y := by
    ext p
    simp [mul_add]
  map_smul' c x := by
    ext p
    simp [mul_left_comm]
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.diag_apply` (proof elided · prova elidida)

```lean
@[simp] theorem diag_apply (s : Bool × Bool → ℤ) (x : H4) (p : Bool × Bool) :
    diag s x p = (s p : ℂ) * x p := …
```

**def** `TGLExt.AParidadeDoPsibitEmH4.sinalDaPalavra`

> O operador que lê `sign L`.

```lean
noncomputable def sinalDaPalavra : H4 →ₗ[ℂ] H4 := diag sL
```

**def** `TGLExt.AParidadeDoPsibitEmH4.sinalDoVerbo`

> O operador que lê `sign ∂L`.

```lean
noncomputable def sinalDoVerbo : H4 →ₗ[ℂ] H4 := diag sV
```

**def** `TGLExt.AParidadeDoPsibitEmH4.paridade`

> O operador de paridade.

```lean
noncomputable def paridade : H4 →ₗ[ℂ] H4 := diag par
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.diag_ket` (proof elided · prova elidida)

```lean
theorem diag_ket (s : Bool × Bool → ℤ) (p : Bool × Bool) :
    diag s (ket p) = (s p : ℂ) • ket p := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.os_kets_sao_autovetores` (proof elided · prova elidida)

> Os kets são autovetores dos três operadores, com os sinais por autovalor.

```lean
theorem os_kets_sao_autovetores (p : Bool × Bool) :
    sinalDaPalavra (ket p) = (sL p : ℂ) • ket p
    ∧ sinalDoVerbo (ket p) = (sV p : ℂ) • ket p
    ∧ paridade (ket p) = (par p : ℂ) • ket p := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_paridade_e_o_produto_dos_operadores` (proof elided · prova elidida)

> A paridade é o produto dos dois operadores de sinal, e eles comutam.

```lean
theorem a_paridade_e_o_produto_dos_operadores (x : H4) :
    paridade x = sinalDaPalavra (sinalDoVerbo x)
    ∧ sinalDaPalavra (sinalDoVerbo x) = sinalDoVerbo (sinalDaPalavra x) := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.diag_invol` (proof elided · prova elidida)

```lean
theorem diag_invol (s : Bool × Bool → ℤ) (hs : ∀ p, s p * s p = 1) (x : H4) :
    diag s (diag s x) = x := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.diag_sim` (proof elided · prova elidida)

```lean
theorem diag_sim (s : Bool × Bool → ℤ) (x y : H4) :
    ⟪diag s x, y⟫_ℂ = ⟪x, diag s y⟫_ℂ := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_paridade_e_involucao_autoadjunta` (proof elided · prova elidida)

> ★ A paridade é uma involução autoadjunta: `P² = 1` e `⟪P x, y⟫ = ⟪x, P y⟫`.

```lean
theorem a_paridade_e_involucao_autoadjunta :
    (∀ x, paridade (paridade x) = x) ∧ (∀ x y, ⟪paridade x, y⟫_ℂ = ⟪x, paridade y⟫_ℂ) := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_paridade_guarda_a_norma` (proof elided · prova elidida)

> A paridade guarda a norma (é unitária).

```lean
theorem a_paridade_guarda_a_norma (x : H4) : ‖paridade x‖ = ‖x‖ := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_paridade_parte_o_espaco` (proof elided · prova elidida)

> A paridade parte o espaço: todo vetor é a soma de um concordante (`P x₊ = x₊`) e de um
>     discordante (`P x₋ = −x₋`).

```lean
theorem a_paridade_parte_o_espaco (x : H4) :
    ∃ xp xm : H4, x = xp + xm ∧ paridade xp = xp ∧ paridade xm = -xm := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_paridade_tem_os_dois_autovalores` (proof elided · prova elidida)

> A paridade não é um múltiplo da identidade: tem os dois autovalores.

```lean
theorem a_paridade_tem_os_dois_autovalores :
    paridade (ket Nome.ascensao.par) = ket Nome.ascensao.par
    ∧ paridade (ket Nome.colapso.par) = -ket Nome.colapso.par := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.os_dois_sinais_leem_o_estado` (proof elided · prova elidida)

> ★ Os dois sinais leem o estado: o par de autovalores `(sign L, sign ∂L)` determina o ket.
>     É o «sem o pareamento não há leitura» em H4: um sinal só não separa os quatro.

```lean
theorem os_dois_sinais_leem_o_estado :
    (∀ p q, sL p = sL q → sV p = sV q → ket p = ket q)
    ∧ (∃ p q, sL p = sL q ∧ ket p ≠ ket q)
    ∧ (∃ p q, sV p = sV q ∧ ket p ≠ ket q)
    ∧ (∃ p q, par p = par q ∧ ket p ≠ ket q) := …
```

**def** `TGLExt.AParidadeDoPsibitEmH4.W`

> O operador da Palavra do artigo, no ponto: leva o par `(L, ∂L)` ao ket dos dois sinais.

```lean
noncomputable def W (L dL : ℝ) : H4 := ket (bits L dL)
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.os_bits_leem_os_sinais` (proof elided · prova elidida)

> Fora dos zeros, os dois bits são os dois sinais reais, e a paridade é o sinal do
>     produto `L · ∂L`.

```lean
theorem os_bits_leem_os_sinais (L dL : ℝ) (hL : L ≠ 0) (hd : dL ≠ 0) :
    ((sL (bits L dL) : ℤ) : ℝ) = (SignType.sign L : ℝ)
    ∧ ((sV (bits L dL) : ℤ) : ℝ) = (SignType.sign dL : ℝ)
    ∧ ((par (bits L dL) : ℤ) : ℝ) = (SignType.sign (L * dL) : ℝ) := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.o_operador_da_palavra_le_os_sinais` (proof elided · prova elidida)

> O operador da Palavra entrega um autovetor dos operadores de sinal com os sinais de
>     `L` e `∂L` (fora dos zeros).

```lean
theorem o_operador_da_palavra_le_os_sinais (L dL : ℝ) :
    sinalDaPalavra (W L dL) = (sL (bits L dL) : ℂ) • W L dL
    ∧ sinalDoVerbo (W L dL) = (sV (bits L dL) : ℂ) • W L dL
    ∧ paridade (W L dL) = (par (bits L dL) : ℂ) • W L dL := …
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.o_operador_da_palavra_atinge_os_quatro` (proof elided · prova elidida)

> Todo ket é atingido: o operador da Palavra é sobre os quatro estados.

```lean
theorem o_operador_da_palavra_atinge_os_quatro (p : Bool × Bool) :
    ∃ L dL : ℝ, L ≠ 0 ∧ dL ≠ 0 ∧ W L dL = ket p := …
```

**def** `TGLExt.AParidadeDoPsibitEmH4.recon`

> `L_recon = s · g² · (1 + betatgl · paridade)`.

```lean
def recon (betatgl : ℝ) (s : ℤ) (g : ℝ) (pi : ℤ) : ℝ := (s : ℝ) * g ^ 2 * (1 + betatgl * (pi : ℝ))
```

**theorem** `TGLExt.AParidadeDoPsibitEmH4.a_fixacao_guarda_a_palavra_e_a_paridade` (proof elided · prova elidida)

> ★ Com `0 < betatgl < 1` e `g ≠ 0`: a reconstrução tem o sinal da Palavra, e do valor
>     reconstruído se leem de volta a Palavra e a paridade (logo também o Verbo).

```lean
theorem a_fixacao_guarda_a_palavra_e_a_paridade (betatgl g : ℝ) (h0 : 0 < betatgl)
    (h1 : betatgl < 1) (hg : g ≠ 0) (s pi s' pi' : ℤ)
    (hs : s = 1 ∨ s = -1) (hp : pi = 1 ∨ pi = -1) (hs' : s' = 1 ∨ s' = -1)
    (hp' : pi' = 1 ∨ pi' = -1) :
    (0 < recon betatgl s g pi ↔ s = 1)
    ∧ (recon betatgl s g pi = recon betatgl s' g pi' → s = s' ∧ pi = pi') := …
```

### `TGLExt.APolarDoAntilinear` · v418 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APolarDoAntilinear.lean)

> # A polar do anti-linear
>
> Sexta pedra da rota de Rieffel e van Daele: a raiz e a conjugação. Num espaço de Hilbert
> complexo `H`:
>
> * `imagem_densa`: um operador limitado auto-adjunto e injetivo tem imagem densa;
> * `polar_com_modulo`: se `T` é auto-adjunto e injetivo e `D` é anti-linear com
>   `‖D x‖ = ‖T x‖`, existe `J` anti-linear contínuo com `J (T x) = D x` e `‖J y‖ = ‖y‖`
>   para todo `y` (uma anti-isometria);
> * `★ a_polar_do_antilinear`: se `G ≥ 0` é injetivo e `D` é anti-linear com
>   `‖D x‖² = Re ⟨G x, x⟩` (isto é, `D² = G` com `D` simétrico na leitura real), então
>   existem `T ≥ 0` com `T² = G` (a raiz, pelo cálculo funcional) e uma anti-isometria `J`
>   com `D = J T`.
>
> No uso, `D = P - Q` e `G = D² = R (2 - R)`: daqui saem o `T = |P - Q|` e o `J` do par.
> O que isto NÃO é: ainda não prova `J² = 1`, nem `J M J = M′`, nem constrói `Δ^{it}`.
> Não conta passos de máquina; `AFronteira` segue aberta.

**theorem** `TGLExt.APolarDoAntilinear.imagem_densa` (proof elided · prova elidida)

> Um operador auto-adjunto injetivo tem imagem densa.

```lean
theorem imagem_densa (T : H →L[ℂ] H) (hsa : ContinuousLinearMap.adjoint T = T)
    (hinj : Function.Injective T) : DenseRange (T : H →ₗ[ℂ] H) := …
```

**theorem** `TGLExt.APolarDoAntilinear.polar_com_modulo` (proof elided · prova elidida)

> A parte polar: `D = J T` com `J` anti-isometria.

```lean
theorem polar_com_modulo (T : H →L[ℂ] H) (hsa : ContinuousLinearMap.adjoint T = T)
    (hinj : Function.Injective T) (D : H →ₛₗ[starRingEnd ℂ] H)
    (hD : ∀ x, ‖D x‖ = ‖T x‖) :
    ∃ J : H →SL[starRingEnd ℂ] H, (∀ x, J (T x) = D x) ∧ ∀ y, ‖J y‖ = ‖y‖ := …
```

**theorem** `TGLExt.APolarDoAntilinear.norma_da_raiz` (proof elided · prova elidida)

> `‖T x‖² = Re ⟨T² x, x⟩` para `T` auto-adjunto.

```lean
theorem norma_da_raiz (T G : H →L[ℂ] H) (hsa : ContinuousLinearMap.adjoint T = T)
    (hTT : T * T = G) (x : H) : ‖T x‖ ^ 2 = RCLike.re (inner ℂ (G x) x) := …
```

**theorem** `TGLExt.APolarDoAntilinear.a_polar_do_antilinear` (proof elided · prova elidida)

> ★ A decomposição polar de um anti-linear `D` com `D² = G ≥ 0` injetivo.

```lean
theorem a_polar_do_antilinear (G : H →L[ℂ] H) (hG : 0 ≤ G) (hinj : Function.Injective G)
    (D : H →ₛₗ[starRingEnd ℂ] H)
    (hD : ∀ x, ‖D x‖ ^ 2 = RCLike.re (inner ℂ (G x) x)) :
    ∃ (T : H →L[ℂ] H) (J : H →SL[starRingEnd ℂ] H),
      0 ≤ T ∧ T * T = G ∧ (∀ x, J (T x) = D x) ∧ ∀ y, ‖J y‖ = ‖y‖ := …
```

### `TGLExt.AProjecaoRealCaiNoIntervalo` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AProjecaoRealCaiNoIntervalo.lean)

> # A projeção real cai no intervalo da álgebra
>
> Décima primeira pedra da rota de Rieffel e van Daele. É a metade geométrica do lema de
> Radon–Nikodym linear de Sakai, em forma de vetor, SEM compacidade fraca: o lugar da
> compacidade é ocupado por `OVetorDominadoMoraNaAlgebra`.
>
> Seja `M` uma álgebra de von Neumann e `Ω` cíclico para o comutante `M′`.
>
> * `intervalo M Ω = { h Ω | h ∈ M, h* = h, 0 ≤ ⟨h y, y⟩, ‖h y‖ ≤ ‖y‖ }`;
> * `★ intervalo_fechado`: esse conjunto é fechado na norma (o limite de `hₙ Ω` é dominado
>   por `Ω` sobre `M′`, logo é `x Ω` com `x ∈ M`, e `x` herda simetria, positividade e norma);
> * `intervalo_convexo`: é convexo;
> * `aproxima`: todo vetor do subespaço real do par é limite de `x Ω`, `x ∈ M` auto-adjunto;
> * `★ a_projecao_real_cai_no_intervalo`: se um vetor `ζ` é, sobre cada auto-adjunto `x ∈ M`,
>   dominado pelo intervalo (`Re ⟨ζ, x Ω⟩ ≤ Re ⟨w, x Ω⟩ + ε` com `w` no intervalo), então a
>   projeção real de `ζ` sobre `Kpar M Ω` é `h Ω` com `h` no intervalo.
>
> O que isto NÃO é: a hipótese de domínio ainda precisa ser descarregada para `ζ = a′ Ω`,
> `a′ ∈ M′`, `0 ≤ a′ ≤ 1` (cálculo funcional da parte positiva); e não é o teorema de Tomita.
> Não conta passos de máquina; `AFronteira` segue aberta.

**abbrev** `TGLExt.AProjecaoRealCaiNoIntervalo.comut`

> O comutante, como subálgebra.

```lean
abbrev comut (M : VonNeumannAlgebra H) : Subalgebra ℂ (H →L[ℂ] H) :=
  M.commutant.toStarSubalgebra.toSubalgebra
```

**def** `TGLExt.AProjecaoRealCaiNoIntervalo.intervalo`

> Os vetores `h Ω` com `h ∈ M` contração positiva.

```lean
def intervalo (M : VonNeumannAlgebra H) (Ω : H) : Set H :=
  {v | ∃ h ∈ M, star h = h ∧ (∀ y, 0 ≤ (inner ℂ (h y) y).re) ∧ (∀ y, ‖h y‖ ≤ ‖y‖) ∧ h Ω = v}
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.sim_de_estrela` (proof elided · prova elidida)

```lean
theorem sim_de_estrela (h : H →L[ℂ] H) (hsa : star h = h) (u w : H) :
    inner ℂ (h u) w = inner ℂ u (h w) := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.estrela_de_sim` (proof elided · prova elidida)

```lean
theorem estrela_de_sim (X : H →L[ℂ] H)
    (hs : ∀ y z, inner ℂ (X y) z = inner ℂ y (X z)) : star X = X := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.smul_mem_vN` (proof elided · prova elidida)

```lean
theorem smul_mem_vN (M : VonNeumannAlgebra H) (c : ℂ) (h : H →L[ℂ] H) (hh : h ∈ M) :
    c • h ∈ M := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.estrela_real` (proof elided · prova elidida)

```lean
theorem estrela_real (r : ℝ) (a : H →L[ℂ] H) (hsa : star a = a) :
    star ((r : ℂ) • a) = (r : ℂ) • a := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.troca` (proof elided · prova elidida)

```lean
theorem troca (M : VonNeumannAlgebra H) (b : H →L[ℂ] H) (hb : b ∈ M.commutant)
    (h : H →L[ℂ] H) (hh : h ∈ M) (v : H) : b (h v) = h (b v) := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.zero_no_intervalo` (proof elided · prova elidida)

```lean
theorem zero_no_intervalo (M : VonNeumannAlgebra H) (Ω : H) : (0 : H) ∈ intervalo M Ω := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.intervalo_convexo` (proof elided · prova elidida)

```lean
theorem intervalo_convexo (M : VonNeumannAlgebra H) (Ω : H) : Convex ℝ (intervalo M Ω) := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.intervalo_fechado` (proof elided · prova elidida)

> ★ O intervalo é fechado na norma: a compacidade fraca de Sakai trocada pelo vetor
> dominado.

```lean
theorem intervalo_fechado (M : VonNeumannAlgebra H) (Ω : H)
    (hd : DenseRange (noVetor (comut M) Ω)) : IsClosed (intervalo M Ω) := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.aproxima` (proof elided · prova elidida)

> Todo vetor do subespaço real do par é limite de `x Ω`, com `x ∈ M` auto-adjunto.

```lean
theorem aproxima (M : VonNeumannAlgebra H) (Ω ξ : H)
    (hξ : ξ ∈ Kpar M.toStarSubalgebra Ω) (δ : ℝ) (hδ : 0 < δ) :
    ∃ x ∈ M, star x = x ∧ ‖ξ - x Ω‖ < δ := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.re_le` (proof elided · prova elidida)

```lean
theorem re_le (u a b : H) :
    (inner ℂ u a).re ≤ (inner ℂ u b).re + ‖u‖ * ‖a - b‖ := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.re_sim` (proof elided · prova elidida)

```lean
theorem re_sim (u w : H) : (inner ℂ u w).re = (inner ℂ w u).re := …
```

**theorem** `TGLExt.AProjecaoRealCaiNoIntervalo.a_projecao_real_cai_no_intervalo` (proof elided · prova elidida)

> ★ A projeção real de um vetor dominado pelo intervalo cai no intervalo.

```lean
theorem a_projecao_real_cai_no_intervalo (M : VonNeumannAlgebra H) (Ω : H)
    (hd : DenseRange (noVetor (comut M) Ω)) (ζ : H)
    (hζ : ∀ x ∈ M, star x = x → ∀ ε : ℝ, 0 < ε →
      ∃ w ∈ intervalo M Ω, (inner ℂ ζ (x Ω)).re ≤ (inner ℂ w (x Ω)).re + ε) :
    (Kpar M.toStarSubalgebra Ω).starProjection ζ ∈ intervalo M Ω := …
```

### `TGLExt.ARegraDeBooleNoPsibit` · v418 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARegraDeBooleNoPsibit.lean)

> # A regra de Boole no psibit
>
> Leitura [ONTO]: esse critério é o do comutante, é do
> psibit, ele é binário segundo a regra de Boole e performa o axioma primitivo da TGL
> {[1=1=V][1=0=F]}, custando um bit o apagamento do falso e leitura dele como resíduo (z).
>
> Este módulo tipa a regra como procedimento sobre as fórmulas da fronteira e conta o que
> ela apaga.
>
> * `bit_se_reparte`: o bit do sentido de `f` é o OU dos bits das duas leituras da primeira
>   letra. É a regra de Boole no par.
> * `arvore n f`: a regra aplicada `n` vezes; na folha, a fórmula sem letras é lida pelo
>   axioma primitivo (vazia = V; sobra cláusula = F).
> * `★ a_regra_de_boole_le_o_sentido`: numa fórmula sobre as `n` primeiras variáveis,
>   `arvore n f = decideSAT f`. A regra é correta e não usa testemunha.
> * `folhas_eq`, `apagamentos_eq`: a árvore tem `2^n` folhas e `2^n - 1` OUs.
> * `o_ou_apaga`: o OU não é injetor (apaga). `o_ou_nao_se_desfaz_com_um_bit`: nenhum resíduo
>   de um bit só torna o OU reversível, porque três pares dão V e um bit tem dois valores.
>
> O que NÃO está aqui: que a árvore podada (apagar o ramo falso assim que ele aparece) tenha
> tamanho polinomial. Isso é medido fora do kernel, não
> provado, e a medida cresce. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**theorem** `TGLExt.ARegraDeBooleNoPsibit.bit_se_reparte` (proof elided · prova elidida)

> A regra de Boole no par: o bit do sentido é o OU dos bits das duas leituras.

```lean
theorem bit_se_reparte (f : List (List (ℕ × Bool))) :
    decideSAT f = (decideSAT (fixa true f) || decideSAT (fixa false f)) := …
```

**def** `TGLExt.ARegraDeBooleNoPsibit.arvore`

> A regra aplicada `n` vezes; na folha lê-se a fórmula sem letras.

```lean
def arvore : ℕ → List (List (ℕ × Bool)) → Bool
  | 0, f => verificaNaFita f []
  | n + 1, f => arvore n (fixa true f) || arvore n (fixa false f)
```

**theorem** `TGLExt.ARegraDeBooleNoPsibit.folha_le_o_sentido` (proof elided · prova elidida)

```lean
theorem folha_le_o_sentido (f : List (List (ℕ × Bool)))
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < 0) : verificaNaFita f [] = decideSAT f := …
```

**theorem** `TGLExt.ARegraDeBooleNoPsibit.a_regra_de_boole_le_o_sentido`

> ★ A regra de Boole lê o sentido, sem testemunha.

```lean
theorem a_regra_de_boole_le_o_sentido :
    ∀ (n : ℕ) (f : List (List (ℕ × Bool))), (∀ C ∈ f, ∀ p ∈ C, p.1 < n) →
      arvore n f = decideSAT f
  | 0, f, hlim => folha_le_o_sentido f hlim
  | n + 1, f, hlim => by
      show (arvore n (fixa true f) || arvore n (fixa false f)) = decideSAT f
      rw [a_regra_de_boole_le_o_sentido n (fixa true f) (lim_fixa n true f hlim),
        a_regra_de_boole_le_o_sentido n (fixa false f) (lim_fixa n false f hlim),
        ← bit_se_reparte f]
```

**def** `TGLExt.ARegraDeBooleNoPsibit.folhas`

> As folhas da árvore de `n` letras.

```lean
def folhas : ℕ → ℕ
  | 0 => 1
  | n + 1 => folhas n + folhas n
```

**theorem** `TGLExt.ARegraDeBooleNoPsibit.folhas_eq`

```lean
theorem folhas_eq : ∀ n : ℕ, folhas n = 2 ^ n
  | 0 => rfl
  | n + 1 => by
      show folhas n + folhas n = 2 ^ (n + 1)
      rw [folhas_eq n]
      ring
```

**def** `TGLExt.ARegraDeBooleNoPsibit.apagamentos`

> Os OUs (apagamentos) da árvore de `n` letras.

```lean
def apagamentos : ℕ → ℕ
  | 0 => 0
  | n + 1 => apagamentos n + apagamentos n + 1
```

**theorem** `TGLExt.ARegraDeBooleNoPsibit.apagamentos_eq` (proof elided · prova elidida)

```lean
theorem apagamentos_eq : ∀ n : ℕ, apagamentos n + 1 = 2 ^ n
  | 0 => rfl
  | n + 1 => by
      show apagamentos n + apagamentos n + 1 + 1 = 2 ^ (n + 1)
      have h := …
```

**theorem** `TGLExt.ARegraDeBooleNoPsibit.o_ou_apaga` (proof elided · prova elidida)

> O OU apaga: não é injetor.

```lean
theorem o_ou_apaga : ¬ Function.Injective (fun p : Bool × Bool => (p.1 || p.2)) := …
```

**theorem** `TGLExt.ARegraDeBooleNoPsibit.tres_em_dois` (proof elided · prova elidida)

```lean
theorem tres_em_dois : ∀ a b c : Bool, a = b ∨ a = c ∨ b = c := …
```

**theorem** `TGLExt.ARegraDeBooleNoPsibit.o_ou_nao_se_desfaz_com_um_bit` (proof elided · prova elidida)

> Um bit de resíduo não desfaz o OU: três pares dão V e um bit tem dois valores.

```lean
theorem o_ou_nao_se_desfaz_com_um_bit :
    ¬ ∃ r : Bool × Bool → Bool,
      Function.Injective (fun p : Bool × Bool => ((p.1 || p.2), r p)) := …
```

### `TGLExt.AResolucaoDoPsibitEmH4` · v418 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AResolucaoDoPsibitEmH4.lean)

> # A resolução do PsiBit em H4
>
> Resolução das definições pendentes do PsiBit em `H4`, lendo os textos já escritos.
> Este módulo tipa o que a resolução fixa e ainda não estava em teorema:
>
> 1. O VÍNCULO DE QUATRO ESTADOS, UM ATERRADO («trifásico com aterramento», artigo do um.py;
>    «lock mínimo `1 − P`», gap 1; «taxas `(0, g, g, g)` na base de Bell»). `trava x = x − ⟪Ω, x⟫ Ω`
>    é o lock sobre o par ligado `Ω = Φ⁺`: `a_trava_aterra_o_par` (vale 0 em `Ω`),
>    `a_trava_guarda_os_outros_tres` (vale 1 nos outros três vetores de Bell),
>    `★ o_vinculo_e_trifasico_com_aterramento` (com `betatgl`: um nível 0 e três níveis
>    `betatgl`), `a_trava_so_se_anula_na_reta_do_par`.
>    É a forma que compila do teorema «Degenerescência de Bell»: três vetores de Bell degenerados
>    em `betatgl` e o quarto aterrado; quatro degenerados em `betatgl` é a parede de
>    `ABaseDeBellEmH4`.
> 2. O SINAL VOLTA INTEIRO COM TAMANHO `1 − betatgl` (o inteiro possível e não 100% o inteiro
>    puro). Para todo idempotente autoadjunto `P`, com `K_∂ = 2 (1 − P)` e o salto
>    `√betatgl · √K_∂`: `★ o_passo_devolve_o_inteiro_possivel`
>    (`ρ + D ρ = E ρ + (1 − betatgl) (ρ − E ρ)`), `★ o_passo_volta_inteiro` (o traço fica
>    inteiro), `o_fluxo_da_dobra` (em tempo contínuo o fator é `exp (−t · betatgl)`).
>    O 2 é o fator da dobra: `com_a_trava_simples_o_fator_e_meio_beta` mostra que com
>    `K_∂ = 1 − P` o fator do passo é `1 − betatgl/2`.
> 3. NO PAR LIGADO DE `H4`: `Ppar` é o projetor `4×4` sobre `Ω` (`Ppar_idempotente`,
>    `Ppar_autoadjunto`, `o_traco_do_par`), e `★ o_par_volta_inteiro_com_um_menos_beta` é o
>    item 2 nele.
>
> HIPÓTESE DE MODELO, NOMEADA: `K_∂ = 2 (1 − P)`. Os textos fixam a forma (`√betatgl √K_∂`, lock
> `1 − P`) e o tamanho do retorno (`1 − betatgl`); o 2 é o que liga as duas coisas.
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**def** `TGLExt.AResolucaoDoPsibitEmH4.trava`

> O lock sobre o par ligado: tira de `x` a sua parte em `Ω`.

```lean
noncomputable def trava (x : H4) : H4 := x - ⟪Ω, x⟫_ℂ • Ω
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.Omega_e_bell` (proof elided · prova elidida)

```lean
theorem Omega_e_bell : Ω = bell (false, false) := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.a_trava_aterra_o_par` (proof elided · prova elidida)

```lean
theorem a_trava_aterra_o_par : trava Ω = 0 := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.a_trava_guarda_os_outros_tres` (proof elided · prova elidida)

```lean
theorem a_trava_guarda_os_outros_tres (i : Bool × Bool) (hi : i ≠ (false, false)) :
    trava (bell i) = bell i := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_vinculo_e_trifasico_com_aterramento` (proof elided · prova elidida)

> ★ Quatro estados, um aterrado: um nível 0 e três níveis `betatgl`.

```lean
theorem o_vinculo_e_trifasico_com_aterramento (betatgl : ℝ) :
    (betatgl : ℂ) • trava Ω = (0 : ℂ) • Ω
    ∧ ∀ i : Bool × Bool, i ≠ (false, false) →
        (betatgl : ℂ) • trava (bell i) = (betatgl : ℂ) • bell i := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.a_trava_so_se_anula_na_reta_do_par` (proof elided · prova elidida)

```lean
theorem a_trava_so_se_anula_na_reta_do_par (x : H4) :
    trava x = 0 ↔ x = ⟪Ω, x⟫_ℂ • Ω := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_complemento_e_idempotente` (proof elided · prova elidida)

```lean
theorem o_complemento_e_idempotente (P : Matrix ι ι ℂ) (hP : P * P = P) :
    (1 - P) * (1 - P) = 1 - P := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_traco_da_leitura` (proof elided · prova elidida)

> A leitura pelos dois cantos guarda o traço.

```lean
theorem o_traco_da_leitura (P : Matrix ι ι ℂ) (hP : P * P = P) (ρ : Matrix ι ι ℂ) :
    (leituraDe P ρ).trace = ρ.trace := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.a_taxa_da_dobra` (proof elided · prova elidida)

```lean
theorem a_taxa_da_dobra (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    (0 - Real.sqrt (2 * betatgl)) ^ 2 / 2 = betatgl := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.a_taxa_da_trava_simples` (proof elided · prova elidida)

```lean
theorem a_taxa_da_trava_simples (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    (0 - Real.sqrt betatgl) ^ 2 / 2 = betatgl / 2 := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_passo_devolve_o_inteiro_possivel` (proof elided · prova elidida)

> ★ Com `K_∂ = 2 (1 − P)`: o passo devolve a leitura inteira e o resto com `1 − betatgl`.

```lean
theorem o_passo_devolve_o_inteiro_possivel (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ
      = leituraDe P ρ + ((1 - betatgl : ℝ) : ℂ) • (ρ - leituraDe P ρ) := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_passo_volta_inteiro` (proof elided · prova elidida)

> ★ E volta inteiro: o traço não muda.

```lean
theorem o_passo_volta_inteiro (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    (ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ).trace = ρ.trace := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.com_a_trava_simples_o_fator_e_meio_beta` (proof elided · prova elidida)

> Com a trava simples `K_∂ = 1 − P` o fator do passo é `1 − betatgl/2`.

```lean
theorem com_a_trava_simples_o_fator_e_meio_beta (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt betatgl)) ρ
      = leituraDe P ρ + ((1 - betatgl / 2 : ℝ) : ℂ) • (ρ - leituraDe P ρ) := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_fluxo_da_dobra` (proof elided · prova elidida)

> Em tempo contínuo, com a dobra, o fator é `exp (−t · betatgl)`.

```lean
theorem o_fluxo_da_dobra (P : Matrix ι ι ℂ) (betatgl : ℝ) (hb : 0 ≤ betatgl) (t : ℝ)
    (ρ : Matrix ι ι ℂ) :
    fluxoDe P 0 (Real.sqrt (2 * betatgl)) t ρ
      = leituraDe P ρ + ((Real.exp (-(t * betatgl)) : ℝ) : ℂ) • (ρ - leituraDe P ρ) := …
```

**def** `TGLExt.AResolucaoDoPsibitEmH4.Ppar`

> O projetor `4×4` sobre o par ligado `Ω`.

```lean
noncomputable def Ppar : Matrix (Bool × Bool) (Bool × Bool) ℂ :=
  Matrix.of fun p q => if p.1 = p.2 ∧ q.1 = q.2 then (1 / 2 : ℂ) else 0
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.Ppar_e_o_projetor_do_par` (proof elided · prova elidida)

> `Ppar` é `|Ω⟩⟨Ω|`.

```lean
theorem Ppar_e_o_projetor_do_par (p q : Bool × Bool) : Ppar p q = Ω p * conj (Ω q) := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.Ppar_idempotente` (proof elided · prova elidida)

```lean
theorem Ppar_idempotente : Ppar * Ppar = Ppar := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.Ppar_autoadjunto` (proof elided · prova elidida)

```lean
theorem Ppar_autoadjunto : Pparᴴ = Ppar := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_traco_do_par` (proof elided · prova elidida)

```lean
theorem o_traco_do_par : Ppar.trace = 1 := …
```

**theorem** `TGLExt.AResolucaoDoPsibitEmH4.o_par_volta_inteiro_com_um_menos_beta` (proof elided · prova elidida)

> ★ No par ligado: o sinal volta inteiro, com tamanho `1 − betatgl`.

```lean
theorem o_par_volta_inteiro_com_um_menos_beta (betatgl : ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) :
    ρ + geradorDe (saltoDe Ppar 0 (Real.sqrt (2 * betatgl))) ρ
        = leituraDe Ppar ρ + ((1 - betatgl : ℝ) : ℂ) • (ρ - leituraDe Ppar ρ)
    ∧ (ρ + geradorDe (saltoDe Ppar 0 (Real.sqrt (2 * betatgl))) ρ).trace = ρ.trace := …
```

### `TGLExt.AsDuasProjecoesReais` · v418 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsDuasProjecoesReais.lean)

> # As duas projeções reais
>
> Quarta pedra da rota de Rieffel e van Daele. Num espaço de Hilbert real `E`, dois subespaços
> `K` e `L` (no uso: `K` e `iK`) em posição padrão, isto é, `K ⊓ L = ⊥` e `(K ⊔ L)ᗮ = ⊥`, com
> projeções ortogonais `P` e `Q`. Então:
>
> * `R_injetivo`: `P x + Q x = 0 → x = 0` (`R = P + Q` é injetivo);
> * `dois_menos_R_injetivo`: `(x - P x) + (x - Q x) = 0 → x = 0` (`2 - R` é injetivo);
> * `★ D_injetivo`: `P x = Q x → x = 0` (`D = P - Q` é injetivo);
> * `★ D_cancelavel`: `(P - Q) * X = 0 → X = 0`, a hipótese de cancelamento que o módulo
>   `OEsqueletoDasDuasProjecoes` pede.
>
> Com `OSubespacoRealDoPar` (que dá a posição padrão do par `(M, Ω)`), fica provado que os
> operadores `R`, `2 - R` e `P - Q` do par não têm núcleo. O que isto NÃO é: ainda não
> constrói `T = |P - Q|` nem `J` (raiz quadrada), nem `Δ^{it}`. Não conta passos de máquina;
> `AFronteira` segue aberta.

**theorem** `TGLExt.AsDuasProjecoesReais.quadrados_nulos` (proof elided · prova elidida)

```lean
theorem quadrados_nulos {a b : ℝ} (h : a ^ 2 + b ^ 2 = 0) : a = 0 ∧ b = 0 := …
```

**theorem** `TGLExt.AsDuasProjecoesReais.inner_proj` (proof elided · prova elidida)

> `⟨P x, x⟩ = ‖P x‖²`.

```lean
theorem inner_proj (x : E) :
    inner ℝ (K.starProjection x) x = ‖K.starProjection x‖ ^ 2 := …
```

**theorem** `TGLExt.AsDuasProjecoesReais.inner_compl` (proof elided · prova elidida)

> `⟨x - P x, x⟩ = ‖x - P x‖²`.

```lean
theorem inner_compl (x : E) :
    inner ℝ (x - K.starProjection x) x = ‖x - K.starProjection x‖ ^ 2 := …
```

**theorem** `TGLExt.AsDuasProjecoesReais.zero_se_as_duas_matam` (proof elided · prova elidida)

> Quem é morto pelas duas projeções é zero.

```lean
theorem zero_se_as_duas_matam (hsup : (K ⊔ L)ᗮ = ⊥) (x : E)
    (hP : K.starProjection x = 0) (hQ : L.starProjection x = 0) : x = 0 := …
```

**theorem** `TGLExt.AsDuasProjecoesReais.R_injetivo` (proof elided · prova elidida)

> `R = P + Q` é injetivo.

```lean
theorem R_injetivo (hsup : (K ⊔ L)ᗮ = ⊥) (x : E)
    (h : K.starProjection x + L.starProjection x = 0) : x = 0 := …
```

**theorem** `TGLExt.AsDuasProjecoesReais.dois_menos_R_injetivo` (proof elided · prova elidida)

> `2 - R` é injetivo.

```lean
theorem dois_menos_R_injetivo (hinf : K ⊓ L = ⊥) (x : E)
    (h : (x - K.starProjection x) + (x - L.starProjection x) = 0) : x = 0 := …
```

**theorem** `TGLExt.AsDuasProjecoesReais.D_injetivo` (proof elided · prova elidida)

> ★ `D = P - Q` é injetivo.

```lean
theorem D_injetivo (hinf : K ⊓ L = ⊥) (hsup : (K ⊔ L)ᗮ = ⊥) (x : E)
    (h : K.starProjection x = L.starProjection x) : x = 0 := …
```

**theorem** `TGLExt.AsDuasProjecoesReais.D_cancelavel` (proof elided · prova elidida)

> ★ `P - Q` é cancelável à esquerda na álgebra de operadores.

```lean
theorem D_cancelavel (hinf : K ⊓ L = ⊥) (hsup : (K ⊔ L)ᗮ = ⊥) (X : E →L[ℝ] E)
    (h : (K.starProjection - L.starProjection) * X = 0) : X = 0 := …
```

### `TGLExt.AsOrdensDoCorte` · v418 · 25 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AsOrdensDoCorte.lean)

> # As ordens do corte: entre a primeira e as `m`
>
> Continuação de `ADerivadaNoZeroELocal`. O que fica entre «a primeira ordem não basta» e «`m` ordens bastam».
>
> **A medida exata.**
>
> 1. ★ `o_resto_e_zero_sse`: o resto da ordem `J` é zero se e só se nenhuma palavra viola mais de `J` cláusulas.
>    `a_ordem_e_exata_sse`: a soma alternada até a ordem `J` é o número de Nomes se e só se isso vale.
> 2. ★ `a_regra_para_sse`: a regra de parada corta na ordem `J` exatamente quando: `J` é ímpar e o resto é menor
>    que o número de Nomes; ou `J` é par, não há Nome e o resto é zero; ou `J = m`.
>
> **O lado em que uma ordem limitada corta.**
>
> 3. `se_o_custo_cabe_a_ordem_decide`: se nenhuma palavra viola mais de `J` cláusulas, a ordem `J` decide.
> 4. ★ `com_J_grupos_a_ordem_J_decide`: condição lida do traço: se as cláusulas se repartem em `J` grupos e, em
>    cada grupo, duas cláusulas quaisquer trazem uma letra em faces opostas, a ordem `J` decide.
>    `o_custo_ate_a_ordem`: até a ordem `J` são no máximo `(J+1)·(m+1)ᴶ` parcelas.
>
> **A parede.**
>
> 5. ★ `sem_nome_o_corte_espera_o_custo_maximo`: sem Nome, a regra não corta antes do maior número de cláusulas
>    violadas por uma palavra.
> 6. ★ `na_dupla_o_corte_nao_vem_antes_da_metade`: na fórmula `dupla n` (`m = 2n` cláusulas distintas, sem Nome)
>    toda palavra viola `n` cláusulas, e o corte não vem antes da ordem `m/2`.
> 7. `nem_a_segunda_ordem_decide`: duas fórmulas de três letras com os mesmos momentos de ordens 0, 1 e 2, uma
>    com Nome e a outra sem.
>
> **A taxa.**
>
> 8. ★ `o_passo_leva_o_ponto_de_leitura`: `k` aplicações do passo `1 − β` são o polinômio dos momentos lido no
>    ponto `t = 1 − (1 − β)ᵏ`. `no_um_o_polinomio_le_os_nomes`: em `t = 1` ele é o número de Nomes.
>    A taxa desloca o ponto de leitura de zero a um; não reduz o número de parcelas do polinômio.
>
> O que NÃO está aqui: família em que os momentos coincidem até uma fração de `m` (a `dupla` é parede da regra
> de parada, e ela se resolve por outra leitura, a seta); `AFronteira` segue [OPEN].

**theorem** `TGLExt.AsOrdensDoCorte.o_resto_e_zero_sse` (proof elided · prova elidida)

> ★ O resto da ordem `J` é zero se e só se nenhuma palavra viola mais de `J` cláusulas.

```lean
theorem o_resto_e_zero_sse (φ : CNF n) (J : ℕ) :
    resto φ J = 0 ↔ ∀ x : Assignment n, custoCNF φ x ≤ J := …
```

**theorem** `TGLExt.AsOrdensDoCorte.a_ordem_e_exata_sse` (proof elided · prova elidida)

```lean
theorem a_ordem_e_exata_sse (φ : CNF n) (J : ℕ) :
    parcial φ J = (nomes φ : ℤ) ↔ ∀ x : Assignment n, custoCNF φ x ≤ J := …
```

**theorem** `TGLExt.AsOrdensDoCorte.a_regra_impar` (proof elided · prova elidida)

```lean
theorem a_regra_impar (φ : CNF n) (J : ℕ) (h : Odd J) :
    0 < parcial φ J ↔ resto φ J < nomes φ := …
```

**theorem** `TGLExt.AsOrdensDoCorte.a_regra_par` (proof elided · prova elidida)

```lean
theorem a_regra_par (φ : CNF n) (J : ℕ) (h : Even J) :
    parcial φ J ≤ 0 ↔ nomes φ = 0 ∧ resto φ J = 0 := …
```

**theorem** `TGLExt.AsOrdensDoCorte.a_regra_para_sse` (proof elided · prova elidida)

> ★ **QUANDO A REGRA CORTA.**

```lean
theorem a_regra_para_sse (φ : CNF n) (J : ℕ) :
    para φ J ↔ (Odd J ∧ resto φ J < nomes φ) ∨ (Even J ∧ nomes φ = 0 ∧ resto φ J = 0) ∨
      J = φ.length := …
```

**theorem** `TGLExt.AsOrdensDoCorte.se_o_custo_cabe_a_ordem_decide` (proof elided · prova elidida)

> Se nenhuma palavra viola mais de `J` cláusulas, a ordem `J` decide.

```lean
theorem se_o_custo_cabe_a_ordem_decide (φ : CNF n) (J : ℕ)
    (h : ∀ x : Assignment n, custoCNF φ x ≤ J) : SAT φ ↔ 0 < parcial φ J := …
```

**def** `TGLExt.AsOrdensDoCorte.conflitam`

> Duas cláusulas trazem uma letra em faces opostas.

```lean
def conflitam (C D : Clausula n) : Prop :=
  ∃ l ∈ C, ∃ l' ∈ D, l.var = l'.var ∧ l.pos = !l'.pos
```

**theorem** `TGLExt.AsOrdensDoCorte.nao_violam_juntas` (proof elided · prova elidida)

```lean
theorem nao_violam_juntas (C D : Clausula n) (h : conflitam C D) (x : Assignment n)
    (hC : satisfeita C x = false) : satisfeita D x = true := …
```

**theorem** `TGLExt.AsOrdensDoCorte.o_grupo_custa_um` (proof elided · prova elidida)

```lean
theorem o_grupo_custa_um (x : Assignment n) : ∀ g : CNF n, g.Pairwise conflitam → custoCNF g x ≤ 1
  | [], _ => by simp [custoCNF]
  | C :: g, hg => by
    rw [List.pairwise_cons] at hg
    rw [custoCNF_cons]
    by_cases hC : satisfeita C x = true
    · rw [if_pos hC]
      exact o_grupo_custa_um x g hg.2
    · have hC' : satisfeita C x = false := …
```

**theorem** `TGLExt.AsOrdensDoCorte.os_grupos_custam` (proof elided · prova elidida)

```lean
theorem os_grupos_custam (x : Assignment n) : ∀ G : List (CNF n),
    (∀ g ∈ G, g.Pairwise conflitam) → custoCNF G.flatten x ≤ G.length
  | [], _ => by simp [custoCNF]
  | g :: G, h => by
    have a := …
```

**theorem** `TGLExt.AsOrdensDoCorte.com_J_grupos_a_ordem_J_decide` (proof elided · prova elidida)

> ★ **COM `J` GRUPOS A ORDEM `J` DECIDE.** Condição lida do traço.

```lean
theorem com_J_grupos_a_ordem_J_decide (G : List (CNF n))
    (h : ∀ g ∈ G, g.Pairwise conflitam) :
    SAT G.flatten ↔ 0 < parcial G.flatten G.length := …
```

**theorem** `TGLExt.AsOrdensDoCorte.o_custo_ate_a_ordem` (proof elided · prova elidida)

> Até a ordem `J` são no máximo `(J+1)·(m+1)ᴶ` parcelas.

```lean
theorem o_custo_ate_a_ordem (φ : CNF n) (J : ℕ) :
    (∑ j ∈ range (J + 1), (φ.sublistsLen j).length) ≤ (J + 1) * (φ.length + 1) ^ J := …
```

**theorem** `TGLExt.AsOrdensDoCorte.sem_nome_o_corte_espera_o_custo_maximo` (proof elided · prova elidida)

> ★ **PAREDE.** Sem Nome, a regra não corta antes do maior número de cláusulas violadas por uma palavra.

```lean
theorem sem_nome_o_corte_espera_o_custo_maximo (φ : CNF n) (hs : ¬ SAT φ) (x : Assignment n) :
    custoCNF φ x ≤ corteDasOrdens φ := …
```

**def** `TGLExt.AsOrdensDoCorte.duplaDe`

> Cada letra afirmada e negada, em cláusulas de uma letra só.

```lean
def duplaDe (l : List (Fin n)) : CNF n :=
  l.flatMap fun i => [[⟨i, true⟩], [⟨i, false⟩]]
```

**def** `TGLExt.AsOrdensDoCorte.dupla`

```lean
def dupla (n : ℕ) : CNF n := duplaDe (List.finRange n)
```

**theorem** `TGLExt.AsOrdensDoCorte.o_custo_da_dupla` (proof elided · prova elidida)

```lean
theorem o_custo_da_dupla (x : Assignment n) : ∀ l : List (Fin n), custoCNF (duplaDe l) x = l.length
  | [] => by simp [duplaDe, custoCNF]
  | a :: l => by
    have ih := …
```

**theorem** `TGLExt.AsOrdensDoCorte.o_tamanho_da_dupla` (proof elided · prova elidida)

```lean
theorem o_tamanho_da_dupla : ∀ l : List (Fin n), (duplaDe l).length = 2 * l.length
  | [] => rfl
  | a :: l => by
    have ih := …
```

**theorem** `TGLExt.AsOrdensDoCorte.na_dupla_o_corte_nao_vem_antes_da_metade` (proof elided · prova elidida)

> ★ **PAREDE: NA DUPLA O CORTE NÃO VEM ANTES DA METADE.** `m = 2n` cláusulas distintas, sem Nome, e a regra
> de parada pelas ordens só corta da ordem `n = m/2` em diante.

```lean
theorem na_dupla_o_corte_nao_vem_antes_da_metade (n : ℕ) (hn : 0 < n) :
    (dupla n).length = 2 * n ∧ ¬ SAT (dupla n) ∧ n ≤ corteDasOrdens (dupla n) := …
```

**def** `TGLExt.AsOrdensDoCorte.tresA`

> Três letras afirmadas.

```lean
def tresA : CNF 3 := [[⟨0, true⟩], [⟨1, true⟩], [⟨2, true⟩]]
```

**def** `TGLExt.AsOrdensDoCorte.tresB`

> Duas letras afirmadas e o par que as amarra; a terceira letra fica livre.

```lean
def tresB : CNF 3 :=
  [[⟨0, true⟩], [⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩], [⟨0, true⟩, ⟨1, true⟩]]
```

**theorem** `TGLExt.AsOrdensDoCorte.tresA_tem_nome` (proof elided · prova elidida)

```lean
theorem tresA_tem_nome : SAT tresA := …
```

**theorem** `TGLExt.AsOrdensDoCorte.tresB_nao_tem_nome` (proof elided · prova elidida)

```lean
theorem tresB_nao_tem_nome : ¬ SAT tresB := …
```

**theorem** `TGLExt.AsOrdensDoCorte.nem_a_segunda_ordem_decide` (proof elided · prova elidida)

> **PAREDE.** Os momentos de ordens 0, 1 e 2 coincidem; uma tem Nome e a outra não.

```lean
theorem nem_a_segunda_ordem_decide :
    momento tresA 0 = momento tresB 0 ∧ momento tresA 1 = momento tresB 1 ∧
    momento tresA 2 = momento tresB 2 ∧ SAT tresA ∧ ¬ SAT tresB := …
```

**theorem** `TGLExt.AsOrdensDoCorte.o_passo_leva_o_ponto_de_leitura` (proof elided · prova elidida)

> ★ **O PASSO LEVA O PONTO DE LEITURA.** `k` aplicações do passo `1 − β` são o polinômio dos momentos lido
> em `t = 1 − (1 − β)ᵏ`.

```lean
theorem o_passo_leva_o_ponto_de_leitura (φ : CNF n) (β : ℝ) (k : ℕ) :
    AMargemEOAcoplamento.feixe φ (1 - β) k =
      ∑ j ∈ range (φ.length + 1), (-(1 - (1 - β) ^ k)) ^ j * (momento φ j : ℝ) := …
```

**theorem** `TGLExt.AsOrdensDoCorte.no_um_o_polinomio_le_os_nomes` (proof elided · prova elidida)

> Em `t = 1` o polinômio dos momentos é o número de Nomes.

```lean
theorem no_um_o_polinomio_le_os_nomes (φ : CNF n) :
    (∑ j ∈ range (φ.length + 1), (-(1 : ℝ)) ^ j * (momento φ j : ℝ)) = (nomes φ : ℝ) := …
```

### `TGLExt.Bloqueio418.Gradient` · v418 · 54 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Bloqueio418/Gradient.lean)

**abbrev** `Exclusion418.Family`

```lean
abbrev Family (X : Type) := List (Finset X)
```

**def** `Exclusion418.cover`

```lean
def cover : Family X → Finset X
  | [] => ∅
  | B :: T => B ∪ cover T
```

**def** `Exclusion418.weight`

```lean
def weight : Family X → ℕ
  | [] => 0
  | B :: T => B.card + weight T
```

**theorem** `Exclusion418.cover_mem` (proof elided · prova elidida)

```lean
theorem cover_mem (T : Family X) (x : X) :
    x ∈ cover T ↔ ∃ B ∈ T, x ∈ B := …
```

**theorem** `Exclusion418.weight_bound` (proof elided · prova elidida)

```lean
theorem weight_bound (T : Family X) : (cover T).card ≤ weight T := …
```

**theorem** `Exclusion418.exact_iff_disjoint` (proof elided · prova elidida)

```lean
theorem exact_iff_disjoint (T : Family X) :
    (cover T).card = weight T ↔ T.Pairwise Disjoint := …
```

**inductive** `Exclusion418.Forest`

> A child can discard a block already accounted for by any later parent.
>     Order makes cycles impossible. These are occurrences, not distinct clauses.

```lean
inductive Forest : Family X → Family X → Prop where
  | nil : Forest [] []
  | root {T U : Family X} (B : Finset X) (rest : Forest T U) :
      Forest (B :: T) (B :: U)
  | child {T U : Family X} (B P : Finset X) (parent : P ∈ T) (rest : Forest T U) :
      Forest (B :: T) ((B \ P) :: U)
```

**theorem** `Exclusion418.unchanged` (proof elided · prova elidida)

```lean
theorem unchanged (T : Family X) : Forest T T := …
```

**theorem** `Exclusion418.forest_cover` (proof elided · prova elidida)

```lean
theorem forest_cover {T U : Family X} (plan : Forest T U) :
    cover U = cover T := …
```

**theorem** `Exclusion418.forest_discount` (proof elided · prova elidida)

```lean
theorem forest_discount {T U : Family X} (plan : Forest T U) :
    weight U ≤ weight T := …
```

**theorem** `Exclusion418.overlap_credit` (proof elided · prova elidida)

```lean
theorem overlap_credit (B P : Finset X) :
    (B \ P).card + (B ∩ P).card = B.card := …
```

**theorem** `Exclusion418.double_debit` (proof elided · prova elidida)

```lean
theorem double_debit (T : Family X) (h : ¬ T.Pairwise Disjoint) :
    ∃ U, Forest T U ∧ weight U < weight T := …
```

**def** `Exclusion418.charge`

```lean
def charge (T : Family X) (D : Finset X) : ℕ := weight (T.map fun B => B ∩ D)
```

**theorem** `Exclusion418.charge_split` (proof elided · prova elidida)

```lean
theorem charge_split (T : Family X) (D : Finset X) (f : X → Bool) :
    charge T (D.filter fun x => f x = false) + charge T (D.filter fun x => f x = true)
      = charge T D := …
```

**def** `Exclusion418.descend`

```lean
def descend (T : Family X) (f : X → Bool) (D : Finset X) : Finset X :=
  let L := D.filter fun x => f x = false
  let R := D.filter fun x => f x = true
  if charge T L + R.card ≤ charge T R + L.card then L else R
```

**theorem** `Exclusion418.step` (proof elided · prova elidida)

```lean
theorem step (T : Family X) (f : X → Bool) (D : Finset X) (h : charge T D < D.card) :
    charge T (descend T f D) < (descend T f D).card := …
```

**def** `Exclusion418.walk`

```lean
def walk (T : Family X) (fs : List (X → Bool)) (D : Finset X) : Finset X :=
  fs.foldl (fun A f => descend T f A) D
```

**theorem** `Exclusion418.walk_margin` (proof elided · prova elidida)

```lean
theorem walk_margin (T : Family X) (fs : List (X → Bool)) (D : Finset X)
    (h : charge T D < D.card) : charge T (walk T fs D) < (walk T fs D).card := …
```

**theorem** `Exclusion418.walk_fiber` (proof elided · prova elidida)

```lean
theorem walk_fiber (T : Family X) (fs : List (X → Bool)) (D : Finset X)
    (x y : X) (hx : x ∈ walk T fs D) (hy : y ∈ walk T fs D) :
    x ∈ D ∧ y ∈ D ∧ ∀ f ∈ fs, f x = f y := …
```

**theorem** `Exclusion418.escape` (proof elided · prova elidida)

```lean
theorem escape (T : Family X) (D : Finset X) (hm : charge T D < D.card) :
    ∃ x ∈ D, x ∉ cover T := …
```

**abbrev** `Exclusion418.Word`

```lean
abbrev Word (n : ℕ) := Fin n → Bool
```

**def** `Exclusion418.bad`

```lean
def bad (C : Clausula n) : Finset (Word n) := univ.filter fun x => satisfeita C x = false
```

**def** `Exclusion418.blocks`

```lean
def blocks (φ : CNF n) : Family (Word n) := φ.map bad
```

**theorem** `Exclusion418.name` (proof elided · prova elidida)

```lean
theorem name (φ : CNF n) (x : Word n) :
    x ∉ cover (blocks φ) ↔ ∀ C ∈ φ, satisfeita C x = true := …
```

**theorem** `Exclusion418.sat_iff_gap` (proof elided · prova elidida)

```lean
theorem sat_iff_gap (φ : CNF n) :
    SAT φ ↔ (cover (blocks φ)).card < 2^n := …
```

**theorem** `Exclusion418.at_one` (proof elided · prova elidida)

```lean
theorem at_one (φ : CNF n) (T : Family (Word n)) (same : cover T = cover (blocks φ))
    (h : weight T = 2^n) : SAT φ ↔ ¬ T.Pairwise Disjoint := …
```

**theorem** `Exclusion418.exact_forest` (proof elided · prova elidida)

```lean
theorem exact_forest (φ : CNF n) {T : Family (Word n)} (plan : Forest (blocks φ) T)
    (hd : T.Pairwise Disjoint) : SAT φ ↔ weight T < 2^n := …
```

**def** `Exclusion418.coordinates`

```lean
def coordinates (n : ℕ) : List (Word n → Bool) := (List.finRange n).map fun i x => x i
```

**theorem** `Exclusion418.constructive` (proof elided · prova elidida)

```lean
theorem constructive (φ : CNF n) (T : Family (Word n)) (same : cover T = cover (blocks φ))
    (h : weight T < 2^n) :
    ∃ x, walk T (coordinates n) univ = {x} ∧ ∀ C ∈ φ, satisfeita C x = true := …
```

**theorem** `Exclusion418.construct_at_one` (proof elided · prova elidida)

```lean
theorem construct_at_one (φ : CNF n) (T : Family (Word n))
    (same : cover T = cover (blocks φ)) (h : weight T = 2^n) (hd : ¬ T.Pairwise Disjoint) :
    ∃ U x, Forest T U ∧ weight U < 2^n ∧ walk U (coordinates n) univ = {x} ∧
      ∀ C ∈ φ, satisfeita C x = true := …
```

**abbrev** `Cube418.Assignment`

```lean
abbrev Assignment (n : ℕ) := Fin n → Bool
```

**def** `Cube418.violation`

```lean
def violation (C : Clausula n) : Finset (Assignment n) :=
  univ.filter fun x => satisfeita C x = false
```

**def** `Cube418.options`

```lean
def options (C : Clausula n) (i : Fin n) : Finset Bool :=
  univ.filter fun b => C.all fun l => if l.var = i then b != l.pos else true
```

**def** `Cube418.volume`

> Only two local bit values per variable are tested.

```lean
def volume (C : Clausula n) : ℕ := ∏ i : Fin n, (options C i).card
```

**theorem** `Cube418.product_form` (proof elided · prova elidida)

```lean
theorem product_form (C : Clausula n) :
    violation C = Fintype.piFinset (options C) := …
```

**theorem** `Cube418.volume_correct` (proof elided · prova elidida)

```lean
theorem volume_correct (C : Clausula n) : (violation C).card = volume C := …
```

**theorem** `Cube418.joint` (proof elided · prova elidida)

```lean
theorem joint (C D : Clausula n) : violation (C ++ D) = violation C ∩ violation D := …
```

**theorem** `Cube418.volume_joint` (proof elided · prova elidida)

```lean
theorem volume_joint (C D : Clausula n) :
    (violation C ∩ violation D).card = volume (C ++ D) := …
```

**theorem** `Cube418.residual_volume` (proof elided · prova elidida)

```lean
theorem residual_volume (C P : Clausula n) :
    (violation C \ violation P).card = volume C - volume (C ++ P) := …
```

**theorem** `Cube418.residual_joint` (proof elided · prova elidida)

> Intersect two residual events using four ordinary volumes.

```lean
theorem residual_joint (C D P R : Clausula n) :
    ((violation C \ violation P) ∩ (violation D \ violation R)).card =
      (volume (C ++ D) - volume ((C ++ D) ++ P)) -
        (volume ((C ++ D) ++ R) - volume (((C ++ D) ++ R) ++ P)) := …
```

**theorem** `Cube418.projection_trace` (proof elided · prova elidida)

```lean
theorem projection_trace (C : Clausula n) :
    (Q (viola C)).trace = (volume C : ℂ) := …
```

**theorem** `Cube418.joint_trace` (proof elided · prova elidida)

```lean
theorem joint_trace (C D : Clausula n) :
    (Q (viola C) * Q (viola D)).trace = (volume (C ++ D) : ℂ) := …
```

**def** `Cube418.total`

```lean
def total (φ : CNF n) : ℕ := (φ.map volume).sum
```

**theorem** `Cube418.trace_weight` (proof elided · prova elidida)

```lean
theorem trace_weight (φ : CNF n) :
    (φ.map fun C => (Q (viola C)).trace).sum = (total φ : ℂ) := …
```

**theorem** `Cube418.occupancy` (proof elided · prova elidida)

```lean
theorem occupancy (φ : CNF n) :
    (∑ x : Assignment n, custoCNF φ x) = total φ := …
```

**theorem** `Cube418.negative_gradient` (proof elided · prova elidida)

> The coefficient of the first loss is the total forbidden volume.

```lean
theorem negative_gradient (φ : CNF n) :
    HasDerivAt (fun t : ℝ => ∑ x : Assignment n, (1 - t) ^ custoCNF φ x)
      (-(total φ : ℝ)) 0 := …
```

**theorem** `Exclusion418.trace_is_charge` (proof elided · prova elidida)

```lean
theorem trace_is_charge (φ : CNF n) : weight (blocks φ) = Cube418.total φ := …
```

**theorem** `Exclusion418.blocks_are_a_gradient` (proof elided · prova elidida)

```lean
theorem blocks_are_a_gradient (φ : CNF n) :
    HasDerivAt (fun t : ℝ => ∑ x : Word n, (1 - t) ^ custoCNF φ x)
      (-(weight (blocks φ) : ℝ)) 0 := …
```

**theorem** `Exclusion418.read_overlap` (proof elided · prova elidida)

```lean
theorem read_overlap (C D : Clausula n) :
    (Q (viola C) * Q (viola D)).trace = ((bad C ∩ bad D).card : ℂ) := …
```

**theorem** `Exclusion418.complete_at_one` (proof elided · prova elidida)

```lean
theorem complete_at_one (φ : CNF n) (h : Cube418.total φ = 2^n) :
    SAT φ ↔ ¬ (blocks φ).Pairwise Disjoint := …
```

**theorem** `Exclusion418.less_than_one` (proof elided · prova elidida)

```lean
theorem less_than_one (φ : CNF n) (h : Cube418.total φ < 2^n) :
    ∃ x, walk (blocks φ) (coordinates n) univ = {x} ∧ ∀ C ∈ φ, satisfeita C x = true := …
```

**theorem** `Exclusion418.forest_at_one` (proof elided · prova elidida)

```lean
theorem forest_at_one (φ : CNF n) {T : Family (Word n)} (hF : Forest (blocks φ) T)
    (h : weight T = 2^n) :
    SAT φ ↔ ¬ T.Pairwise Disjoint := …
```

**theorem** `Exclusion418.no_name_certificate` (proof elided · prova elidida)

```lean
theorem no_name_certificate (φ : CNF n) {T : Family (Word n)}
    (same : cover T = cover (blocks φ)) (h : weight T = 2^n)
    (hd : T.Pairwise Disjoint) : ¬ SAT φ := …
```

**theorem** `Exclusion418.further_discount` (proof elided · prova elidida)

> A strict surplus forces an overlap. Each successful discount removes at least one unit.

```lean
theorem further_discount (φ : CNF n) {T : Family (Word n)}
    (_same : cover T = cover (blocks φ)) (h : 2^n < weight T) :
    ∃ U, Forest T U ∧ weight U < weight T := …
```

### `TGLExt.Cota418.RelogioPago` · v418 · 31 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Cota418/RelogioPago.lean)

> A counted reader. Its measured unit is the generation of a child
> or the comparison of two residual records. The units are distinct from TM2 steps.
> The clock counts the rejected comparisons as well as the successful ones.

**def** `PaidCut418.size`

```lean
def size (f : Fm) := (codificaSoFormula f).length
```

**def** `PaidCut418.mass`

```lean
def mass (f : Fm) := (f.flatMap codificaClausula).length
```

**theorem** `PaidCut418.size_mass` (proof elided · prova elidida)

```lean
theorem size_mass (f : Fm) : size f = mass f + 2 := …
```

**theorem** `PaidCut418.enough_bits` (proof elided · prova elidida)

```lean
theorem enough_bits (f : Fm) : ∀ c ∈ f, ∀ p ∈ c, p.1 < size f := …
```

**theorem** `PaidCut418.short_clause` (proof elided · prova elidida)

```lean
theorem short_clause : ∀ c : List (ℕ × Bool),
    ((fixaC c).flatMap codificaLiteral).length ≤ (c.flatMap codificaLiteral).length
  | [] => Nat.le_refl _
  | (0,b)::t => by
    have h := …
```

**theorem** `PaidCut418.short_child` (proof elided · prova elidida)

```lean
theorem short_child (b : Bool) : ∀ f : Fm, mass (fixa b f) ≤ mass f
  | [] => by simp [fixa,mass]
  | c::t => by
    have ih := …
```

**theorem** `PaidCut418.short_prefix` (proof elided · prova elidida)

```lean
theorem short_prefix (f : Fm) (u : List Bool) : mass (res f u) ≤ mass f := …
```

**theorem** `PaidCut418.record_size` (proof elided · prova elidida)

```lean
theorem record_size (f : Fm) (k : ℕ) (g : Fm) (h : g ∈ camada f k) :
    size g ≤ size f + 1 := …
```

**def** `PaidCut418.lookup`

```lean
def lookup (x : Fm) : List Fm → Bool × ℕ
  | [] => (false,0)
  | y::t => if x = y then (true,1) else
      let q := lookup x t
      (q.1, q.2 + 1)
```

**theorem** `PaidCut418.lookup_spec` (proof elided · prova elidida)

```lean
theorem lookup_spec (x : Fm) (l : List Fm) :
    (lookup x l).1 = decide (x ∈ l) ∧ (lookup x l).2 ≤ l.length := …
```

**def** `PaidCut418.filterLast`

```lean
def filterLast : List Fm → List Fm × ℕ
  | [] => ([],0)
  | x::t =>
    let q := lookup x t
    let r := filterLast t
    (if q.1 then r.1 else x::r.1, q.2 + r.2)
```

**theorem** `PaidCut418.filter_spec` (proof elided · prova elidida)

```lean
theorem filter_spec (l : List Fm) :
    (filterLast l).1 = l.dedup ∧ 2 * (filterLast l).2 ≤ l.length * l.length := …
```

**def** `PaidCut418.children`

```lean
def children (l : List Fm) :=
  l.flatMap fun g => [norm (fixa true g),norm (fixa false g)]
```

**theorem** `PaidCut418.children_count` (proof elided · prova elidida)

```lean
theorem children_count (l : List Fm) : (children l).length = 2 * l.length := …
```

**def** `PaidCut418.advance`

```lean
def advance (l : List Fm) : List Fm × ℕ :=
  let q := filterLast (children l)
  (q.1, 2*l.length + q.2)
```

**theorem** `PaidCut418.advance_paid` (proof elided · prova elidida)

```lean
theorem advance_paid (l : List Fm) : (advance l).1 = passo l ∧
    (advance l).2 ≤ 2*l.length + 2*l.length*l.length := …
```

**def** `PaidCut418.run`

```lean
def run (f : Fm) : ℕ → List Fm × ℕ
  | 0 => ([norm f],1)
  | k+1 =>
    let prev := run f k
    let next := advance prev.1
    (next.1, prev.2 + next.2)
```

**theorem** `PaidCut418.run_spec` (proof elided · prova elidida)

```lean
theorem run_spec (f : Fm) (n : ℕ) : (run f n).1 = camada f n := …
```

**def** `PaidCut418.solve`

```lean
def solve (f : Fm) : Bool × ℕ :=
  let q := run f (size f)
  let a := lookup [] q.1
  (a.1,q.2+a.2)
```

**theorem** `PaidCut418.correct` (proof elided · prova elidida)

```lean
theorem correct (f : Fm) : (solve f).1 = decideSAT f := …
```

**def** `PaidCut418.budget`

```lean
def budget (n r : ℕ) := 1+n*(2*r+2*r*r)+r
```

**theorem** `PaidCut418.run_paid` (proof elided · prova elidida)

```lean
theorem run_paid (f : Fm) (r n : ℕ) (h : ∀ k, k < n → (camada f k).length ≤ r) :
    (run f n).2 ≤ 1+n*(2*r+2*r*r) := …
```

**theorem** `PaidCut418.paid` (proof elided · prova elidida)

```lean
theorem paid (f : Fm) (r : ℕ) (h : ∀ k, k ≤ size f → (camada f k).length ≤ r) :
    (solve f).2 ≤ budget (size f) r := …
```

**theorem** `PaidCut418.log_width` (proof elided · prova elidida)

```lean
theorem log_width (f : Fm) (c : ℕ)
    (h : ∀ k, k ≤ size f → 2 ^ largura f k ≤ (size f + 1) ^ c) :
    (solve f).2 ≤ budget (size f) (1+(size f+1)^c) := …
```

**theorem** `PaidCut418.unconditional` (proof elided · prova elidida)

```lean
theorem unconditional (f : Fm) :
    (solve f).2 ≤ budget (size f) (1+2^size f) := …
```

**theorem** `PaidCut418.stable` (proof elided · prova elidida)

> Repeated extensions are insensitive to merging all dead states.

```lean
theorem stable (g : Fm) (u : List Bool) :
    norm (res (norm g) u) = norm (res g u) := …
```

**theorem** `PaidCut418.accepts_iff` (proof elided · prova elidida)

```lean
theorem accepts_iff (f : Fm) (w : List Bool) :
    verificaNaFita f w = true ↔ norm (res f w) = [] := …
```

**theorem** `PaidCut418.crossing` (proof elided · prova elidida)

> A family of distinguishable completions forces a lower bound on a layer.

```lean
theorem crossing {α : Type} [Fintype α] (f : Fm) (k : ℕ)
    (left right : α → List Bool) (len : ∀ i, (left i).length = k)
    (matchOnly : ∀ i j, verificaNaFita f (left i ++ right j) = true ↔ i = j) :
    Fintype.card α ≤ (camada f k).length := …
```

**theorem** `PaidCut418.generated_size` (proof elided · prova elidida)

```lean
theorem generated_size (f : Fm) (k : ℕ) (g : Fm) (h : g ∈ children (camada f k)) :
    size g ≤ size f + 1 := …
```

**theorem** `PaidCut418.pays_layer` (proof elided · prova elidida)

```lean
theorem pays_layer (f : Fm) (k n : ℕ) (h : k < n) :
    2 * (camada f k).length ≤ (run f n).2 := …
```

**theorem** `PaidCut418.pays_crossing` (proof elided · prova elidida)

```lean
theorem pays_crossing {α : Type} [Fintype α] (f : Fm) (k : ℕ) (hk : k < size f)
    (left right : α → List Bool) (len : ∀ i, (left i).length = k)
    (matchOnly : ∀ i j, verificaNaFita f (left i ++ right j) = true ↔ i = j) :
    2 * Fintype.card α ≤ (solve f).2 := …
```

