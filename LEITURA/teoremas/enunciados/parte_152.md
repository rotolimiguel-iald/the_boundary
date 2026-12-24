<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 152 of 180 · parte 152 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_151.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_153.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OCorteDaJanela` · v418 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCorteDaJanela.lean)

> # O corte da janela
>
> Uma classe geral de fórmulas em que a largura do corte está provada limitada, e por isso o
> relógio do leitor por camadas (`OTetoDoCorte.relogio`) tem cota.
>
> `janela w f`: em toda cláusula de `f`, dois postos quaisquer distam menos que `w`.
>
> * `conta_janela`: a máscara que só marca postos a menos de `w` do corte marca no máximo `w`.
> * `★ a_janela_limita_a_largura`: se `f` é de janela `w`, todo corte tem largura no máximo `w`.
> * `★ o_relogio_da_janela`: se `f` é de janela `w`, o relógio é no máximo `(n + 1)·(1 + 2^w)`,
>   para toda fórmula da classe e todo `n`.
> * `na_janela_o_leitor_por_camadas_le_o_sentido`: e esse leitor devolve `decideSAT f`.
> * `toda_formula_e_janela_do_seu_tamanho`: toda fórmula sobre `n` letras é de janela `n`.
>   A classe só dá cota polinomial quando `w` é limitado (ou logarítmico em `n`).
>
> O que NÃO está aqui: que toda fórmula tenha janela pequena (não tem: o último teorema é o
> melhor que vale em geral nesta ordem de leitura); máquina de fita. O relógio conta restos
> distintos, não passos de fita. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OCorteDaJanela.janela`

> Em toda cláusula, dois postos quaisquer distam menos que `w`.

```lean
def janela (w : ℕ) (f : Fm) : Prop := ∀ C ∈ f, ∀ p ∈ C, ∀ q ∈ C, q.1 < p.1 + w
```

**theorem** `TGLExt.OCorteDaJanela.conta_janela` (proof elided · prova elidida)

```lean
theorem conta_janela : ∀ (k : ℕ) (M : ℕ → Bool) (w : ℕ),
    (∀ i, i < k → M i = true → k < i + w) → conta M k ≤ w
  | 0, _, _, _ => Nat.zero_le _
  | k + 1, M, w, h => by
      have ih := …
```

**theorem** `TGLExt.OCorteDaJanela.a_janela_limita_a_largura` (proof elided · prova elidida)

> ★ A janela limita a largura de todo corte.

```lean
theorem a_janela_limita_a_largura (f : Fm) (w : ℕ) (hj : janela w f) (k : ℕ) :
    largura f k ≤ w := …
```

**theorem** `TGLExt.OCorteDaJanela.o_relogio_da_janela` (proof elided · prova elidida)

> ★ O relógio da janela.

```lean
theorem o_relogio_da_janela (f : Fm) (w : ℕ) (hj : janela w f) (n : ℕ) :
    relogio f n ≤ (n + 1) * (1 + 2 ^ w) := …
```

**theorem** `TGLExt.OCorteDaJanela.na_janela_o_leitor_por_camadas_le_o_sentido` (proof elided · prova elidida)

> Na janela, o leitor por camadas lê o sentido dentro da cota.

```lean
theorem na_janela_o_leitor_por_camadas_le_o_sentido (f : Fm) (w n : ℕ) (hj : janela w f)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    decideSAT f = decide (([] : Fm) ∈ camada f n) ∧ relogio f n ≤ (n + 1) * (1 + 2 ^ w) := …
```

**theorem** `TGLExt.OCorteDaJanela.toda_formula_e_janela_do_seu_tamanho` (proof elided · prova elidida)

> Toda fórmula sobre `n` letras é de janela `n`.

```lean
theorem toda_formula_e_janela_do_seu_tamanho (f : Fm) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : janela n f := …
```

### `TGLExt.OCustoDeUmaAplicacao` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCustoDeUmaAplicacao.lean)

> # O custo de uma aplicação do passo e o funcional A_C
>
> Leitura [ONTO]: o custo de uma aplicação do passo é o funcional mínimo de energia (A_C).
>
> O objeto já está no kernel selado: `MinimoFuncionalDeEnergia`. Lá, `A_C = −H` (`seletora`), com `H` o operador
> do custo da fórmula; `H` é a soma dos vínculos, um por cláusula
> (`o_operador_do_custo_da_formula_e_a_penalidade_das_clausulas`); o funcional é `E(v) = re ⟨v, H v⟩`
> (`a_energia_do_custo`), e vale zero exatamente no Nome (`a_energia_e_zero_exatamente_no_nome`).
>
> Aqui o funcional é lido no estado da fórmula depois de `k` aplicações do passo:
> `energia φ r k = (∑ₓ custo(x)·r^(k·custo(x))) / (∑ₓ r^(k·custo(x)))`.
>
> **Derivado, para toda fórmula.**
>
> 1. `a_energia_do_estado_e_o_a_c`: o numerador é o funcional do kernel selado no estado `r^(k·custo/2)`.
> 2. ★ `no_estado_inicial_a_energia_e_local`: em `k = 0` a energia é a soma por cláusula (a derivada no zero
>    normalizada). `a_energia_cabe_em_m`: em todo `k`, `0 ≤ energia ≤ m`.
> 3. ★ `o_passo_tira_no_maximo_beta_vezes_a_energia`: o que uma aplicação do passo `1 − β` tira da leitura é no
>    máximo `β` vezes a energia: `1 − razão ≤ β·energia`. É aqui que betatgl multiplica o `A_C`.
> 4. ★ `sem_nome_a_energia_nao_desce_de_um` e `com_nome_a_energia_cai` (`≤ m·2ⁿ·rᵏ`): o mínimo zero só é
>    aproximado onde há Nome. ★ `a_energia_decide`: paga a cauda (`m·2ⁿ·rᵏ < 1`), há Nome se e só se a energia
>    é menor que um.
> 5. ★ `o_custo_total_em_energia`: somada ao longo de `k` aplicações, a energia não passa de `k·m`. É cota
>    polinomial NA UNIDADE DO FUNCIONAL.
>
> **Onde para.** ★ PAREDE `a_energia_local_nao_decide`: a energia em `k = 0` (a única que é soma por cláusula) é
> a mesma em duas fórmulas, uma com Nome e a outra sem. De `k = 1` em diante a energia é um quociente de somas
> sobre as `2ⁿ` palavras.
>
> O que NÃO está aqui: que a unidade do funcional seja passo de fita. `AFronteira` segue [OPEN].

**def** `TGLExt.OCustoDeUmaAplicacao.numer`

> O numerador: o custo pesado pelo estado.

```lean
noncomputable def numer (φ : CNF n) (r : ℝ) (k : ℕ) : ℝ :=
  ∑ x : Assignment n, (custoCNF φ x : ℝ) * r ^ (k * custoCNF φ x)
```

**def** `TGLExt.OCustoDeUmaAplicacao.energia`

> A energia do estado da fórmula depois de `k` aplicações do passo.

```lean
noncomputable def energia (φ : CNF n) (r : ℝ) (k : ℕ) : ℝ := numer φ r k / feixe φ r k
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.a_energia_nao_e_negativa` (proof elided · prova elidida)

```lean
theorem a_energia_nao_e_negativa (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) : 0 ≤ energia φ r k := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.a_energia_cabe_em_m` (proof elided · prova elidida)

> Em todo `k`, a energia cabe no número de cláusulas.

```lean
theorem a_energia_cabe_em_m (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) :
    energia φ r k ≤ (φ.length : ℝ) := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.no_estado_inicial_a_energia_e_local` (proof elided · prova elidida)

> ★ **NO ESTADO INICIAL A ENERGIA É LOCAL**: a soma por cláusula, normalizada.

```lean
theorem no_estado_inicial_a_energia_e_local (φ : CNF n) (r : ℝ) :
    energia φ r 0 = (((φ.map volume).sum : ℕ) : ℝ) / (2 : ℝ) ^ n := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.bernoulli` (proof elided · prova elidida)

```lean
theorem bernoulli (β : ℝ) (h1 : β ≤ 1) (c : ℕ) : 1 - (c : ℝ) * β ≤ (1 - β) ^ c := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.o_passo_tira_no_maximo_beta_vezes_a_energia` (proof elided · prova elidida)

> ★ **O PASSO TIRA NO MÁXIMO `β` VEZES A ENERGIA.**

```lean
theorem o_passo_tira_no_maximo_beta_vezes_a_energia (φ : CNF n) (β : ℝ) (hb : 0 ≤ β)
    (h1 : β < 1) (k : ℕ) :
    1 - razao φ (1 - β) k ≤ β * energia φ (1 - β) k := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.sem_nome_a_energia_nao_desce_de_um` (proof elided · prova elidida)

> ★ **SEM NOME A ENERGIA NÃO DESCE DE UM.**

```lean
theorem sem_nome_a_energia_nao_desce_de_um (φ : CNF n) (hs : ¬ SAT φ) (r : ℝ) (hr : 0 < r)
    (k : ℕ) : 1 ≤ energia φ r k := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.com_nome_a_energia_cai` (proof elided · prova elidida)

> ★ **COM NOME A ENERGIA CAI.**

```lean
theorem com_nome_a_energia_cai (φ : CNF n) (hs : SAT φ) (r : ℝ) (hr : 0 < r) (h1 : r ≤ 1)
    (k : ℕ) : energia φ r k ≤ (φ.length : ℝ) * ((2 : ℝ) ^ n * r ^ k) := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.a_energia_decide` (proof elided · prova elidida)

> ★ **A ENERGIA DECIDE.** Paga a cauda, há Nome se e só se a energia é menor que um.

```lean
theorem a_energia_decide (φ : CNF n) (r : ℝ) (hr : 0 < r) (h1 : r ≤ 1) (k : ℕ)
    (hk : (φ.length : ℝ) * ((2 : ℝ) ^ n * r ^ k) < 1) : SAT φ ↔ energia φ r k < 1 := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.o_custo_total_em_energia` (proof elided · prova elidida)

> ★ **O CUSTO TOTAL, NA UNIDADE DO FUNCIONAL.**

```lean
theorem o_custo_total_em_energia (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) :
    (∑ j ∈ range k, energia φ r j) ≤ (k : ℝ) * (φ.length : ℝ) := …
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.a_energia_local_nao_decide` (proof elided · prova elidida)

> ★ **PAREDE.** A energia local (a de `k = 0`) é a mesma em duas fórmulas, uma com Nome e a outra sem.

```lean
theorem a_energia_local_nao_decide (r : ℝ) :
    energia ORelogioDoPareamento.semPar r 0 = energia ORelogioDoPareamento.comPar r 0 ∧
    SAT ORelogioDoPareamento.comPar ∧ ¬ SAT ORelogioDoPareamento.semPar := …
```

**def** `TGLExt.OCustoDeUmaAplicacao.estado`

> O estado da fórmula depois de `k` meias aplicações, como vetor.

```lean
noncomputable def estado (φ : CNF n) (s : ℝ) (k : ℕ) : EuclideanSpace ℂ (Assignment n) :=
  WithLp.toLp 2 fun x => ((s ^ (k * custoCNF φ x) : ℝ) : ℂ)
```

**theorem** `TGLExt.OCustoDeUmaAplicacao.a_energia_do_estado_e_o_a_c` (proof elided · prova elidida)

> O numerador é o funcional do kernel selado (`re ⟨v, H v⟩`, com `A_C = −H`) nesse estado.

```lean
theorem a_energia_do_estado_e_o_a_c (φ : CNF n) (s : ℝ) (k : ℕ) :
    RCLike.re ⟪estado φ s k, opDaInstancia (custoCNF φ) (estado φ s k)⟫_ℂ =
      numer φ (s ^ 2) k := …
```

### `TGLExt.OCustoGeometricoDoZeroAbsoluto` · v418 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCustoGeometricoDoZeroAbsoluto.lean)

> # O custo geométrico do zero absoluto, na fórmula
>
> Leitura [ONTO]: O custo que falta da fórmula na fita é = o custo
> geométrico do zero absoluto: haja luz.
>
> No kernel selado (`TheGeometricCostOfAbsoluteZero`), o custo geométrico do zero absoluto é o que sobra
> quando o piso térmico é esfriado: não depende da temperatura e é estritamente positivo; o nome dele é
> betatgl. Aqui a mesma distinção é derivada para a fórmula.
>
> **Derivado.**
>
> 1. `a_temperatura_do_passo`: `k` aplicações do passo são o peso de Gibbs do custo na temperatura inversa
>    `k·(−ln r)`. Cada aplicação esfria; o zero absoluto é o limite das aplicações.
> 2. `piso φ`: o menor custo de uma palavra. `o_piso_e_zero_sse_ha_nome`.
> 3. ★ `a_energia_nao_desce_do_piso` e `no_zero_absoluto_a_energia_e_o_piso`:
>    `piso ≤ energia ≤ piso + m·2ⁿ·rᵏ`. O que excede o piso é térmico e esfria (`o_termico_esfria`); o piso
>    não depende da temperatura. `o_zero_absoluto_nao_e_tocado`: em nenhum `k` finito a energia chega ao piso,
>    se alguma palavra custa mais que ele.
> 4. ★ `sem_nome_o_pagamento_sobrevive`: sem Nome, toda aplicação paga pelo menos betatgl, em toda temperatura.
>    `com_nome_o_pagamento_esfria`: com Nome, o pagamento cai abaixo de `2ⁿ(1−β)ᵏ`.
>    `o_custo_geometrico_decide`: há Nome se e só se em alguma aplicação o pagamento desce de betatgl.
>    `sem_nome_sse_o_pagamento_nunca_esfria`: não há Nome se e só se betatgl é pago em toda aplicação.
> 5. `os_dois_pisos_na_formula`: o piso térmico do kernel selado desce de betatgl em alguma temperatura; o
>    pagamento sem Nome não desce em nenhuma.
>
> **Parede.** `o_piso_nao_e_local`: duas fórmulas com a mesma energia local, uma com piso zero e a outra não.
>
> O que NÃO está aqui: o piso lido na fita em prazo polinomial. Saber se o piso é zero é saber se há Nome
> (item 2), e o reconhecedor do Nome na fita com relógio polinomial é `AFronteira`
> (`OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira`). `AFronteira` segue [OPEN].

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.a_temperatura_do_passo` (proof elided · prova elidida)

> `k` aplicações do passo são o peso de Gibbs na temperatura inversa `k·(−ln r)`.

```lean
theorem a_temperatura_do_passo (r : ℝ) (hr : 0 < r) (k c : ℕ) :
    r ^ (k * c) = Real.exp (-((k : ℝ) * (-Real.log r)) * (c : ℝ)) := …
```

**def** `TGLExt.OCustoGeometricoDoZeroAbsoluto.piso`

> O piso: o menor custo de uma palavra.

```lean
noncomputable def piso (φ : CNF n) : ℕ := sInf (Set.range (custoCNF φ))
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.o_piso_e_atingido` (proof elided · prova elidida)

```lean
theorem o_piso_e_atingido (φ : CNF n) : ∃ x : Assignment n, custoCNF φ x = piso φ := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.o_piso_fica_abaixo` (proof elided · prova elidida)

```lean
theorem o_piso_fica_abaixo (φ : CNF n) (x : Assignment n) : piso φ ≤ custoCNF φ x := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.o_piso_e_zero_sse_ha_nome` (proof elided · prova elidida)

> O piso é zero exatamente quando há Nome.

```lean
theorem o_piso_e_zero_sse_ha_nome (φ : CNF n) : piso φ = 0 ↔ SAT φ := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.a_energia_nao_desce_do_piso` (proof elided · prova elidida)

> ★ **A ENERGIA NÃO DESCE DO PISO**, em nenhuma temperatura.

```lean
theorem a_energia_nao_desce_do_piso (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) :
    (piso φ : ℝ) ≤ energia φ r k := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.no_zero_absoluto_a_energia_e_o_piso` (proof elided · prova elidida)

> ★ **NO ZERO ABSOLUTO A ENERGIA É O PISO.** O que excede o piso cabe na cauda `m·2ⁿ·rᵏ`.

```lean
theorem no_zero_absoluto_a_energia_e_o_piso (φ : CNF n) (r : ℝ) (hr : 0 < r) (h1 : r ≤ 1) (k : ℕ) :
    energia φ r k ≤ (piso φ : ℝ) + (φ.length : ℝ) * ((2 : ℝ) ^ n * r ^ k) := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.o_termico_esfria` (proof elided · prova elidida)

> O térmico esfria: o excesso sobre o piso desce abaixo de qualquer `ε`.

```lean
theorem o_termico_esfria (φ : CNF n) (r : ℝ) (hr : 0 < r) (h1 : r < 1) (ε : ℝ) (hε : 0 < ε) :
    ∃ k : ℕ, energia φ r k < (piso φ : ℝ) + ε := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.o_zero_absoluto_nao_e_tocado` (proof elided · prova elidida)

> O zero absoluto não é tocado: em `k` finito a energia fica estritamente acima do piso, se alguma
> palavra custa mais que ele.

```lean
theorem o_zero_absoluto_nao_e_tocado (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ)
    (x : Assignment n) (hx : piso φ < custoCNF φ x) : (piso φ : ℝ) < energia φ r k := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.sem_nome_o_pagamento_sobrevive` (proof elided · prova elidida)

> ★ **SEM NOME O PAGAMENTO SOBREVIVE**: toda aplicação paga pelo menos betatgl, em toda temperatura.

```lean
theorem sem_nome_o_pagamento_sobrevive (φ : CNF n) (hs : ¬ SAT φ) (β : ℝ) (hb : 0 < β)
    (h1 : β < 1) (k : ℕ) : β ≤ 1 - razao φ (1 - β) k := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.com_nome_o_pagamento_esfria` (proof elided · prova elidida)

> Com Nome o pagamento esfria.

```lean
theorem com_nome_o_pagamento_esfria (φ : CNF n) (hs : SAT φ) (β : ℝ) (hb : 0 < β)
    (h1 : β < 1) (k : ℕ) : 1 - razao φ (1 - β) k ≤ (2 : ℝ) ^ n * (1 - β) ^ k := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.o_custo_geometrico_decide` (proof elided · prova elidida)

> ★ **O CUSTO GEOMÉTRICO DECIDE.** Há Nome se e só se em alguma aplicação o pagamento desce de betatgl.

```lean
theorem o_custo_geometrico_decide (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    SAT φ ↔ ∃ k : ℕ, 1 - razao φ (1 - β) k < β := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.sem_nome_sse_o_pagamento_nunca_esfria` (proof elided · prova elidida)

> Não há Nome se e só se betatgl é pago em toda aplicação.

```lean
theorem sem_nome_sse_o_pagamento_nunca_esfria (φ : CNF n) (β : ℝ) (hb : 0 < β) (h1 : β < 1) :
    ¬ SAT φ ↔ ∀ k : ℕ, β ≤ 1 - razao φ (1 - β) k := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.os_dois_pisos_na_formula` (proof elided · prova elidida)

> Os dois pisos, na fórmula: o térmico do kernel selado desce de betatgl em alguma temperatura; o
> pagamento sem Nome não desce em nenhuma.

```lean
theorem os_dois_pisos_na_formula (φ : CNF n) (hs : ¬ SAT φ) (β : ℝ) (hb : 0 < β) (h1 : β < 1)
    (kB : ℝ) (hk : 0 < kB) :
    (∃ T : ℝ, 0 < T ∧ kB * T * Real.log 2 < β) ∧ ∀ k : ℕ, β ≤ 1 - razao φ (1 - β) k := …
```

**theorem** `TGLExt.OCustoGeometricoDoZeroAbsoluto.o_piso_nao_e_local` (proof elided · prova elidida)

> ★ **PAREDE.** O piso não é local: a mesma energia local, um piso zero e o outro não.

```lean
theorem o_piso_nao_e_local (r : ℝ) :
    energia ORelogioDoPareamento.semPar r 0 = energia ORelogioDoPareamento.comPar r 0 ∧
    piso ORelogioDoPareamento.comPar = 0 ∧ piso ORelogioDoPareamento.semPar ≠ 0 := …
```

### `TGLExt.ODoisLadosEmPrazo` · v418 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ODoisLadosEmPrazo.lean)

> # O triângulo aberto em prazo contado
>
> A hipótese «o truncamento não corta» de `OPrazoDoFecho` é provada aqui para as cláusulas de
> dois lados: a seta entre duas cláusulas de largura até 2 tem largura até 2.
>
> * `tira_curta`: tirar da cláusula uma letra que ela traz encurta a cláusula.
> * `a_seta_de_dois_lados_tem_dois_lados`: o resolvente de duas cláusulas de largura até 2,
>   numa letra que uma afirma e a outra nega, tem largura até 2.
> * `no_triangulo_aberto_o_truncamento_nao_corta`.
> * `★ o_triangulo_aberto_em_prazo_contado`: para toda fórmula de cláusulas de largura até 2
>   sobre `n` postos, a cláusula vazia está na sucessão de número `|f| + (2n + 1)² + 1` do
>   fecho de largura 2 se e somente se a fórmula não tem Nome. Sem outra hipótese.
>
> O que NÃO está aqui: o triângulo fechado. Com três lados a seta pode ter quatro
> (`OTrianguloAberto.o_quadrilatero_acontece`), e a hipótese deixa de valer. O prazo conta
> sucessões, não passos de fita. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**theorem** `TGLExt.ODoisLadosEmPrazo.tira_cons_le` (proof elided · prova elidida)

```lean
theorem tira_cons_le (i : ℕ) (b : Bool) (p : ℕ × Bool) (C : Cl) :
    (tira i b (p :: C)).length ≤ (tira i b C).length + 1 := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.tira_cons_self` (proof elided · prova elidida)

```lean
theorem tira_cons_self (i : ℕ) (b : Bool) (C : Cl) :
    tira i b ((i, b) :: C) = tira i b C := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.tira_le` (proof elided · prova elidida)

```lean
theorem tira_le (i : ℕ) (b : Bool) (C : Cl) : (tira i b C).length ≤ C.length := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.tira_curta` (proof elided · prova elidida)

```lean
theorem tira_curta (i : ℕ) (b : Bool) :
    ∀ C : Cl, (i, b) ∈ C → (tira i b C).length + 1 ≤ C.length
  | [], h => by simp at h
  | p :: C, h => by
      by_cases hp : p = (i, b)
      · have e := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.a_seta_de_dois_lados_tem_dois_lados` (proof elided · prova elidida)

```lean
theorem a_seta_de_dois_lados_tem_dois_lados (i : ℕ) (C D : Cl) (hC : C.length ≤ 2)
    (hD : D.length ≤ 2) (hCi : (i, true) ∈ C) (hDi : (i, false) ∈ D) :
    (resolvente i C D).length ≤ 2 := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.dois_lados_na_sucessao` (proof elided · prova elidida)

```lean
theorem dois_lados_na_sucessao (n : ℕ) (f : Fm) (hw : ∀ C ∈ f, C.length ≤ 2) :
    ∀ t : ℕ, ∀ C ∈ sucK 2 n t f, C.length ≤ 2
  | 0 => hw
  | t + 1 => by
      intro C hC
      have hC' : C ∈ sucK 2 n t f ++
          (resolventes n (sucK 2 n t f)).filter (fun C => decide (C.length ≤ 2)) := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.no_triangulo_aberto_o_truncamento_nao_corta` (proof elided · prova elidida)

```lean
theorem no_triangulo_aberto_o_truncamento_nao_corta (n : ℕ) (f : Fm)
    (hw : ∀ C ∈ f, C.length ≤ 2) :
    ∀ t : ℕ, ∀ E ∈ resolventes n (sucK 2 n t f), E.length ≤ 2 := …
```

**theorem** `TGLExt.ODoisLadosEmPrazo.o_triangulo_aberto_em_prazo_contado` (proof elided · prova elidida)

> ★ O triângulo aberto em prazo contado.

```lean
theorem o_triangulo_aberto_em_prazo_contado (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hw : ∀ C ∈ f, C.length ≤ 2) :
    ([] : Cl) ∈ sucK 2 n (f.length + (2 * n + 1) ^ 2 + 1) f ↔ ¬ satisfazivel f := …
```

### `TGLExt.OEcoEOPisoDosVazios` · v418 · 43 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEcoEOPisoDosVazios.lean)

> # O ECO E O PISO DOS VAZIOS — uma só estrutura, uma hipótese com nome, uma parede
>
> ## O que este arquivo É
>
> 1. **A forma comum** (`RazaoComPiso b`): uma parte de um todo positivo com `b · todo ≤ parte`.
>    O eco e o vazio são dois habitantes do MESMO tipo, com o mesmo `b`.
> 2. **O eco habita a forma pela reflexão já selada** (`oEco`): em `θ = thetaMiguel β` o peso
>    refletido da matriz-S é `β` (`normSq_reflection`, `sin_thetaMiguel`), e a razão do eco
>    SATURA o piso: é igualdade, não desigualdade (`o_eco_satura`).
> 3. **O vazio habita a forma SOB UMA HIPÓTESE FÍSICA ESCRITA POR EXTENSO**
>    (`HipoteseDaTravessiaUnica`): o vazio começa na densidade média; a parte que sai cruza a
>    fronteira UMA vez pelo canal da matriz-S em `thetaMiguel β`; o peso refletido volta.
>    Sob ela: `ρ_v / ρ̄ ≥ β` (`o_piso_dos_vazios`), com igualdade exatamente no esvaziamento
>    total (`o_piso_satura_sse_tudo_tentou_sair`), e o que saiu é o peso transmitido vezes o
>    que tentou sair (`o_que_saiu_e_o_transmitido`).
> 4. **A conjugação** (`o_eco_e_o_piso_do_vazio`): sob a hipótese, a razão do vazio nunca fica
>    abaixo da razão do eco; o eco é o piso do vazio.
> 5. **A parede, em teorema**:
>    * `a_reflexao_sozinha_nao_da_piso`: sem a hipótese, `|𝓡|² = β` não limita densidade
>      nenhuma (conservação sozinha admite vazio com resto zero);
>    * `a_parede_do_ricochete` e `o_piso_vale_sse_ha_no_maximo_uma_travessia`: se o que sai
>      cruzasse a fronteira `n ≥ 2` vezes (ricochete incoerente, resto `β^n`), o piso seria
>      VIOLADO; na família das `n` travessias o piso vale se e só se `n ≤ 1`;
>    * `duas_travessias_coerentes`: duas travessias coerentes refletem `4β(1−β)`, que também
>      não é `β`.
>    Logo o piso dos vazios pede o eco como retorno ÚNICO, não como sinal que ricocheteia.
>
> 6. **A supersaturação** (§6): com o `Supersaturated` já selado
>    em `TheSupersaturation`, a restrição «ser vazio» supersatura a configuração indistinta
>    (nada saiu, resto = média); há vazio se e só se algo tentou sair
>    (`ha_vazio_sse_algo_tentou_sair`); todo vazio difere do indistinto
>    (`todo_vazio_difere_do_indistinto`); e o vazio nunca é o zero absoluto
>    (`o_vazio_nunca_e_o_zero_absoluto`). O QUE FALTA entre o princípio e a hipótese fica em
>    teorema: `a_supersaturacao_nao_conta_as_travessias` — «há vazio ↔ algo tentou sair» vale
>    igual para QUALQUER número `n ≥ 1` de travessias, logo o princípio força a saída mas não
>    fixa que a travessia é única. A hipótese continua com nome.
>
> 7. **A sonda** (§7): `sonda θ` = UM envio pela fronteira (`rhoOut`, já selado) e a
>    LEITURA do canal de retorno (`ler`, uma projeção). O ganho matemático é um só e é
>    pequeno: ler é idempotente (`ler_idem`), logo a sonda lida muitas vezes devolve o MESMO
>    peso `β` (`a_sonda_lida_muitas_vezes`), enquanto reenviar o retorno pela fronteira
>    devolve `βⁿ` (`a_parede_do_ricochete`). O `β^n` vem de REENVIAR, nunca de reler.
>    ⚠ Que a sonda faça UM envio é DEFINIÇÃO, não teorema: nesse ponto a unicidade …

**structure** `TGLExt.OEcoEOPisoDosVazios.RazaoComPiso`

> [DEF] UMA RAZÃO COM PISO `b`: uma parte de um todo positivo que nunca desce abaixo de
>     `b · todo`. É o enunciado comum ao eco (o que volta) e ao vazio (o que fica).

```lean
structure RazaoComPiso (b : ℝ) where
  parte : ℝ
  todo : ℝ
  todo_pos : 0 < todo
  piso : b * todo ≤ parte
```

**def** `TGLExt.OEcoEOPisoDosVazios.RazaoComPiso.razao`

> A razão `parte / todo`.

```lean
def razao (r : RazaoComPiso b) : ℝ := r.parte / r.todo
```

**def** `TGLExt.OEcoEOPisoDosVazios.RazaoComPiso.Satura`

> A razão SATURA o piso: a parte é exatamente `b · todo`.

```lean
def Satura (r : RazaoComPiso b) : Prop := r.parte = b * r.todo
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.RazaoComPiso.piso_na_razao` (proof elided · prova elidida)

> [REAL] O piso, lido na razão: `b ≤ parte / todo`.

```lean
theorem piso_na_razao (r : RazaoComPiso b) : b ≤ r.razao := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.RazaoComPiso.satura_iff` (proof elided · prova elidida)

> [REAL] Saturar é a razão valer exatamente `b`.

```lean
theorem satura_iff (r : RazaoComPiso b) : r.Satura ↔ r.razao = b := …
```

**def** `TGLExt.OEcoEOPisoDosVazios.pesoRefletido`

> [DEF] O PESO REFLETIDO da fronteira no ângulo `thetaMiguel β`: `|𝓡|²`, a fração que
>     volta. É o termo já selado em `SMatrix` lido no ângulo de `TheVerbalCoupling`.

```lean
def pesoRefletido (β : ℝ) : ℝ :=
  Complex.normSq ((Smat (thetaMiguel β)).mulVec e1 1)
```

**def** `TGLExt.OEcoEOPisoDosVazios.pesoTransmitido`

> [DEF] O PESO TRANSMITIDO no mesmo ângulo: `|𝓣|²`, a fração que atravessa.

```lean
def pesoTransmitido (β : ℝ) : ℝ :=
  Complex.normSq ((Smat (thetaMiguel β)).mulVec e1 0)
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.pesoRefletido_eq` (proof elided · prova elidida)

> [REAL] `|𝓡|² = β` em `thetaMiguel β` (`normSq_reflection` + `sin_thetaMiguel`).

```lean
theorem pesoRefletido_eq {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) : pesoRefletido β = β := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.refletido_add_transmitido` (proof elided · prova elidida)

> [REAL] O que volta e o que atravessa somam 1 (`normSq_reflection_add_transmission`).

```lean
theorem refletido_add_transmitido (β : ℝ) : pesoRefletido β + pesoTransmitido β = 1 := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.pesoTransmitido_eq` (proof elided · prova elidida)

> [REAL] `|𝓣|² = 1 − β` em `thetaMiguel β`.

```lean
theorem pesoTransmitido_eq {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    pesoTransmitido β = 1 - β := …
```

**def** `TGLExt.OEcoEOPisoDosVazios.oEco`

> [DEF] O ECO como razão com piso `β`: de uma energia total `E > 0` que chega à
>     fronteira, a parte que volta é `|𝓡|² · E`.

```lean
def oEco (β : ℝ) (h0 : 0 ≤ β) (h1 : β ≤ 1) (E : ℝ) (hE : 0 < E) : RazaoComPiso β where
  parte := pesoRefletido β * E
  todo := E
  todo_pos := hE
  piso := le_of_eq (by rw [pesoRefletido_eq h0 h1])
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.o_eco_satura` (proof elided · prova elidida)

> [REAL] ★ O ECO SATURA O PISO: a razão do eco é exatamente `β`. No eco o piso é
>     igualdade (é o próprio peso refletido), não desigualdade.

```lean
theorem o_eco_satura (β : ℝ) (h0 : 0 ≤ β) (h1 : β ≤ 1) (E : ℝ) (hE : 0 < E) :
    (oEco β h0 h1 E hE).Satura ∧ (oEco β h0 h1 E hE).razao = β := …
```

**structure** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica`

> [HIPÓTESE FÍSICA, COM NOME] A TRAVESSIA ÚNICA. Um vazio de densidade final `resto`,
>     num meio de densidade média `media > 0`:
> 
>     * `conserva`: o vazio COMEÇA na densidade média, que se reparte entre o que nunca
>       saiu (`fica`) e o que tentou sair (`sai`), ambos não negativos;
>     * `retorno`: o que tentou sair cruza a fronteira do vazio UMA vez, pelo canal da
>       matriz-S no ângulo `thetaMiguel β`; a fração refletida `pesoRefletido β` VOLTA ao
>       vazio, e o resto é o que ficou mais o que voltou.
> 
>     Nada disto é derivado no kernel: é a hipótese sob a qual o piso vira teorema.

```lean
structure HipoteseDaTravessiaUnica (β : ℝ) where
  media : ℝ
  media_pos : 0 < media
  fica : ℝ
  sai : ℝ
  fica_nonneg : 0 ≤ fica
  sai_nonneg : 0 ≤ sai
  conserva : fica + sai = media
  resto : ℝ
  retorno : resto = fica + pesoRefletido β * sai
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.o_piso_dos_vazios` (proof elided · prova elidida)

> [REAL, CONDICIONAL] ★★ O PISO DOS VAZIOS: sob a travessia única,
>     `β · ρ̄ ≤ ρ_v`.

```lean
theorem o_piso_dos_vazios (h0 : 0 ≤ β) (h1 : β ≤ 1) (H : HipoteseDaTravessiaUnica β) :
    β * H.media ≤ H.resto := …
```

**def** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.oVazio`

> [DEF] O VAZIO como razão com piso `β`: a parte é a densidade que resta, o todo é a
>     densidade média. É o mesmo tipo que `oEco` habita.

```lean
def oVazio (h0 : 0 ≤ β) (h1 : β ≤ 1) (H : HipoteseDaTravessiaUnica β) : RazaoComPiso β where
  parte := H.resto
  todo := H.media
  todo_pos := H.media_pos
  piso := H.o_piso_dos_vazios h0 h1
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.o_piso_na_razao` (proof elided · prova elidida)

> [REAL, CONDICIONAL] O piso na razão observável: `β ≤ ρ_v / ρ̄`.

```lean
theorem o_piso_na_razao (h0 : 0 ≤ β) (h1 : β ≤ 1) (H : HipoteseDaTravessiaUnica β) :
    β ≤ H.resto / H.media := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.o_que_saiu_e_o_transmitido` (proof elided · prova elidida)

> [REAL, CONDICIONAL] O QUE SAIU É O TRANSMITIDO: `ρ̄ − ρ_v = |𝓣|² · sai`. O vazio só
>     perde o que atravessa a fronteira.

```lean
theorem o_que_saiu_e_o_transmitido (h0 : 0 ≤ β) (h1 : β ≤ 1)
    (H : HipoteseDaTravessiaUnica β) :
    H.media - H.resto = pesoTransmitido β * H.sai := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.o_esvaziamento_tem_teto` (proof elided · prova elidida)

> [REAL, CONDICIONAL] A fração esvaziada nunca passa do peso transmitido:
>     `(ρ̄ − ρ_v) / ρ̄ ≤ 1 − β`.

```lean
theorem o_esvaziamento_tem_teto (h0 : 0 ≤ β) (h1 : β ≤ 1)
    (H : HipoteseDaTravessiaUnica β) :
    (H.media - H.resto) / H.media ≤ 1 - β := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.o_piso_satura_sse_tudo_tentou_sair` (proof elided · prova elidida)

> [REAL, CONDICIONAL] ★ O PISO SATURA SE E SÓ SE TUDO TENTOU SAIR (para `β < 1`):
>     `ρ_v = β · ρ̄ ↔ fica = 0`. O vazio toca o piso exatamente no esvaziamento total, e aí
>     o que resta é só o que voltou.

```lean
theorem o_piso_satura_sse_tudo_tentou_sair (h0 : 0 ≤ β) (h1 : β < 1)
    (H : HipoteseDaTravessiaUnica β) :
    (H.oVazio h0 h1.le).Satura ↔ H.fica = 0 := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.o_eco_e_o_piso_do_vazio` (proof elided · prova elidida)

> [REAL, CONDICIONAL] ★★★ O ECO E O PISO DO VAZIO. Sob `HipoteseDaTravessiaUnica`, para
>     toda energia `E > 0` que chegue à fronteira:
> 
>     * a razão do eco (o que volta) é exatamente `β`;
>     * a razão do vazio (o que fica) nunca é menor que a razão do eco;
>     * as duas coincidem se e só se tudo tentou sair (`β < 1`).
> 
>     Mesma forma, mesmo `β`, dois observáveis; a ligação é esta e é condicional.

```lean
theorem o_eco_e_o_piso_do_vazio {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1)
    (H : HipoteseDaTravessiaUnica β) (E : ℝ) (hE : 0 < E) :
    (oEco β h0 h1.le E hE).razao = β
    ∧ (oEco β h0 h1.le E hE).razao ≤ (H.oVazio h0 h1.le).razao
    ∧ ((H.oVazio h0 h1.le).razao = (oEco β h0 h1.le E hE).razao ↔ H.fica = 0) := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.a_reflexao_sozinha_nao_da_piso` (proof elided · prova elidida)

> [REAL] A REFLEXÃO SOZINHA NÃO DÁ PISO. Para todo `β` em `(0, 1]`, `|𝓡|² = β` vale e,
>     ainda assim, a conservação sozinha (`fica + sai = media`, resto entre `0` e `media`)
>     admite um vazio com resto ZERO, abaixo de `β · media`. Sem a hipótese do retorno, o
>     teorema da matriz-S não limita densidade nenhuma.

```lean
theorem a_reflexao_sozinha_nao_da_piso {β : ℝ} (h0 : 0 < β) (h1 : β ≤ 1) :
    pesoRefletido β = β ∧
    ∃ media fica sai resto : ℝ, 0 < media ∧ 0 ≤ fica ∧ 0 ≤ sai ∧ fica + sai = media ∧
      0 ≤ resto ∧ resto ≤ media ∧ resto < β * media := …
```

**def** `TGLExt.OEcoEOPisoDosVazios.restoComTravessias`

> [DEF] A FAMÍLIA DAS `n` TRAVESSIAS (ricochete incoerente): o que tenta sair cruza a
>     fronteira `n` vezes seguidas, e só volta o que foi refletido em todas:
>     `resto = fica + |𝓡|²ⁿ · sai`. Para `n = 1` é a hipótese da travessia única.

```lean
def restoComTravessias (β : ℝ) (n : ℕ) (fica sai : ℝ) : ℝ :=
  fica + pesoRefletido β ^ n * sai
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.restoComTravessias_um` (proof elided · prova elidida)

> [REAL] Com uma travessia, é o `retorno` da hipótese.

```lean
theorem restoComTravessias_um (β fica sai : ℝ) :
    restoComTravessias β 1 fica sai = fica + pesoRefletido β * sai := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.a_parede_do_ricochete` (proof elided · prova elidida)

> [REAL] ★★ A PAREDE DO RICOCHETE. Para `0 < β < 1` e `n ≥ 2` travessias, o
>     esvaziamento total (`fica = 0`, `sai = media`) deixa `βⁿ · media < β · media`: o piso
>     é VIOLADO. Um eco que ricocheteia não sustenta o piso dos vazios.

```lean
theorem a_parede_do_ricochete {β : ℝ} (h0 : 0 < β) (h1 : β < 1) {n : ℕ} (hn : 2 ≤ n)
    {media : ℝ} (hm : 0 < media) :
    restoComTravessias β n 0 media < β * media := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.o_piso_vale_sse_ha_no_maximo_uma_travessia` (proof elided · prova elidida)

> [REAL] ★★★ O PISO VALE SE E SÓ SE HÁ NO MÁXIMO UMA TRAVESSIA. Para `0 < β < 1`, na
>     família das `n` travessias: o piso `β · media ≤ resto` vale para TODA repartição
>     `fica + sai = media` se e só se `n ≤ 1`. (Com `n = 0` não há fronteira e nada sai;
>     com `n = 1` é o eco como retorno único; com `n ≥ 2` é a parede do ricochete.)

```lean
theorem o_piso_vale_sse_ha_no_maximo_uma_travessia {β : ℝ} (h0 : 0 < β) (h1 : β < 1)
    (n : ℕ) :
    (∀ media fica sai : ℝ, 0 < media → 0 ≤ fica → 0 ≤ sai → fica + sai = media →
        β * media ≤ restoComTravessias β n fica sai) ↔ n ≤ 1 := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.duas_travessias_coerentes` (proof elided · prova elidida)

> [REAL] DUAS TRAVESSIAS COERENTES: compondo o canal consigo mesmo
>     (`Smat_mul`: os ângulos somam), o peso refletido é `4β(1 − β)`, que também não é `β`
>     (salvo em `β = 0` e `β = 3/4`). Nem o ricochete coerente devolve o piso.

```lean
theorem duas_travessias_coerentes {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    Complex.normSq ((Smat (thetaMiguel β) * Smat (thetaMiguel β)).mulVec e1 1)
      = 4 * β * (1 - β) := …
```

**def** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.EVazio`

> [DEF] SER VAZIO: o resto está estritamente abaixo da média.

```lean
def EVazio (H : HipoteseDaTravessiaUnica β) : Prop := H.resto < H.media
```

**def** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.indistinto`

> [DEF] A CONFIGURAÇÃO INDISTINTA: nada tentou sair, o resto é a própria média. É a fase
>     em que não há vazio nenhum para ler.

```lean
def indistinto (β m : ℝ) (hm : 0 < m) : HipoteseDaTravessiaUnica β where
  media := m
  media_pos := hm
  fica := m
  sai := 0
  fica_nonneg := hm.le
  sai_nonneg := le_rfl
  conserva := add_zero m
  resto := m
  retorno := by rw [mul_zero, add_zero]
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.ha_vazio_sse_algo_tentou_sair` (proof elided · prova elidida)

> [REAL, CONDICIONAL] ★★ HÁ VAZIO SE E SÓ SE ALGO TENTOU SAIR (para `β < 1`):
>     `ρ_v < ρ̄ ↔ 0 < sai`.

```lean
theorem ha_vazio_sse_algo_tentou_sair (h0 : 0 ≤ β) (h1 : β < 1)
    (H : HipoteseDaTravessiaUnica β) : H.EVazio ↔ 0 < H.sai := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.o_vazio_supersatura_o_indistinto` (proof elided · prova elidida)

> [REAL] ★ «SER VAZIO» SUPERSATURA O INDISTINTO (no sentido selado de
>     `TGLExt.Supersaturated`): a configuração em que nada saiu não satisfaz a restrição.

```lean
theorem o_vazio_supersatura_o_indistinto (β m : ℝ) (hm : 0 < m) :
    Supersaturated (fun H : HipoteseDaTravessiaUnica β => H.EVazio) (indistinto β m hm) := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.todo_vazio_difere_do_indistinto` (proof elided · prova elidida)

> [REAL] ★★ TODO VAZIO DIFERE DO INDISTINTO: é `supersaturation_forces_the_instance`
>     lido aqui. A instância (o vazio) é forçada a diferir da fase em que nada saiu.

```lean
theorem todo_vazio_difere_do_indistinto (H : HipoteseDaTravessiaUnica β) (hv : H.EVazio)
    (m : ℝ) (hm : 0 < m) : H ≠ indistinto β m hm := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.HipoteseDaTravessiaUnica.o_vazio_nunca_e_o_zero_absoluto` (proof elided · prova elidida)

> [REAL, CONDICIONAL] ★ O VAZIO NUNCA É O ZERO ABSOLUTO: para `0 < β`, `0 < ρ_v`. O
>     outro extremo também não é admitido: o piso impede o esvaziamento total.

```lean
theorem o_vazio_nunca_e_o_zero_absoluto (h0 : 0 < β) (h1 : β ≤ 1)
    (H : HipoteseDaTravessiaUnica β) : 0 < H.resto := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.a_supersaturacao_nao_conta_as_travessias` (proof elided · prova elidida)

> [REAL] ★★★ A SUPERSATURAÇÃO NÃO CONTA AS TRAVESSIAS. Para `0 < β < 1` e QUALQUER
>     `n ≥ 1`: na família das `n` travessias, «há vazio ↔ algo tentou sair» vale do mesmo
>     jeito. Logo o princípio «só há vazio se algo tentou sair» é satisfeito tanto pela
>     travessia única quanto pelo ricochete: ele força a saída, mas NÃO deriva que a
>     travessia é única. É exatamente o que falta entre o princípio e a hipótese.

```lean
theorem a_supersaturacao_nao_conta_as_travessias {β : ℝ} (h0 : 0 < β) (h1 : β < 1)
    {n : ℕ} (hn : 1 ≤ n) {media fica sai : ℝ} (hs : 0 ≤ sai) (hc : fica + sai = media) :
    restoComTravessias β n fica sai < media ↔ 0 < sai := …
```

**def** `TGLExt.OEcoEOPisoDosVazios.Pret`

> [DEF] O PROJETOR DO CANAL DE RETORNO: `|1⟩⟨1|`, o modo `e2` da matriz-S.

```lean
def Pret : Matrix (Fin 2) (Fin 2) ℂ := !![0, 0; 0, 1]
```

**def** `TGLExt.OEcoEOPisoDosVazios.ler`

> [DEF] LER O RETORNO: projetar o estado no canal de retorno, `P·ρ·P`.

```lean
def ler (ρ : Matrix (Fin 2) (Fin 2) ℂ) : Matrix (Fin 2) (Fin 2) ℂ := Pret * ρ * Pret
```

**def** `TGLExt.OEcoEOPisoDosVazios.sonda`

> [DEF] A SONDA no ângulo `θ`: UM envio pela fronteira (`rhoOut θ = S·E₀₀·Sᴴ`, selado em
>     `SMatrix`) seguido da leitura do retorno. O «um envio» é definição.

```lean
def sonda (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ := ler (rhoOut θ)
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.Pret_mul_Pret` (proof elided · prova elidida)

> [REAL] O projetor do retorno é idempotente: `P·P = P`.

```lean
theorem Pret_mul_Pret : Pret * Pret = Pret := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.ler_idem` (proof elided · prova elidida)

> [REAL] ★ LER É IDEMPOTENTE: reler o retorno não muda nada.

```lean
theorem ler_idem (ρ : Matrix (Fin 2) (Fin 2) ℂ) : ler (ler ρ) = ler ρ := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.ler_iterate` (proof elided · prova elidida)

> [REAL] Ler `n + 1` vezes é ler uma vez.

```lean
theorem ler_iterate (n : ℕ) (ρ : Matrix (Fin 2) (Fin 2) ℂ) : ler^[n + 1] ρ = ler ρ := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.ler_trace` (proof elided · prova elidida)

> [REAL] O peso lido é a entrada do canal de retorno: `Tr (P·ρ·P) = ρ₁₁`.

```lean
theorem ler_trace (ρ : Matrix (Fin 2) (Fin 2) ℂ) : (ler ρ).trace = ρ 1 1 := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.o_peso_da_sonda` (proof elided · prova elidida)

> [REAL] O peso da sonda em `thetaMiguel β` é `β`.

```lean
theorem o_peso_da_sonda {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    (sonda (thetaMiguel β)).trace = (β : ℂ) := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.pesoRefletido_e_o_peso_da_sonda` (proof elided · prova elidida)

> [REAL] O peso refletido usado no `retorno` da hipótese É o peso da sonda.

```lean
theorem pesoRefletido_e_o_peso_da_sonda {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    ((pesoRefletido β : ℝ) : ℂ) = (sonda (thetaMiguel β)).trace := …
```

**theorem** `TGLExt.OEcoEOPisoDosVazios.a_sonda_lida_muitas_vezes` (proof elided · prova elidida)

> [REAL] ★★ A SONDA LIDA MUITAS VEZES É A MESMA SONDA: um envio e `n + 1` leituras do
>     retorno devolvem sempre o peso `β`. Compare com `a_parede_do_ricochete`: reenviar o
>     retorno `n` vezes devolve `βⁿ`. O ricochete é reenvio, não releitura.

```lean
theorem a_sonda_lida_muitas_vezes {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (n : ℕ) :
    (ler^[n + 1] (rhoOut (thetaMiguel β))).trace = (β : ℂ) := …
```

### `TGLExt.OEsqueletoDasDuasProjecoes` · v418 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OEsqueletoDasDuasProjecoes.lean)

> # O esqueleto algébrico das duas projeções
>
> Terceira pedra da rota de Rieffel e van Daele. Dadas duas projeções `P` e `Q` (no uso: as
> projeções reais sobre `K` e `iK`), com `R = P + Q` e `D = P - Q`, valem num anel qualquer:
>
> * `D_quadrado`: `D² = R (2 - R)`;
> * `D_troca`: `D R = (2 - R) D`;
> * `D_quadrado_comuta_P`: `D²` comuta com `P`;
> * `★ J_troca_R`: se `D = J T = T J` com `T` comutando com `P` e `Q` e cancelável à esquerda
>   (a decomposição polar de `D`), então `J P = (1 - Q) J`, `J Q = (1 - P) J` e
>   `J R = (2 - R) J`.
>
> A última linha é a que dá `J Δ^{it} = Δ^{it} J`, porque `Δ^{it} = (2 - R)^{it} R^{-it}`.
> O que isto NÃO é: não constrói `P`, `Q`, `T` nem `J` (isso pede a raiz quadrada de `D²`
> num espaço de Hilbert real); só prova o que se segue deles. Não conta passos de máquina;
> `AFronteira` segue aberta.

**theorem** `TGLExt.OEsqueletoDasDuasProjecoes.D_quadrado` (proof elided · prova elidida)

```lean
theorem D_quadrado (P Q : A) (hP : P * P = P) (hQ : Q * Q = Q) :
    (P - Q) * (P - Q) = (P + Q) * (2 - (P + Q)) := …
```

**theorem** `TGLExt.OEsqueletoDasDuasProjecoes.D_troca` (proof elided · prova elidida)

```lean
theorem D_troca (P Q : A) (hP : P * P = P) (hQ : Q * Q = Q) :
    (P - Q) * (P + Q) = (2 - (P + Q)) * (P - Q) := …
```

**theorem** `TGLExt.OEsqueletoDasDuasProjecoes.D_quadrado_comuta_P` (proof elided · prova elidida)

```lean
theorem D_quadrado_comuta_P (P Q : A) (hP : P * P = P) (hQ : Q * Q = Q) :
    (P - Q) * (P - Q) * P = P * ((P - Q) * (P - Q)) := …
```

**theorem** `TGLExt.OEsqueletoDasDuasProjecoes.J_troca_P` (proof elided · prova elidida)

> ★ A conjugação da decomposição polar de `P - Q` troca `P` por `1 - Q`.

```lean
theorem J_troca_P (P Q T J : A) (hP : P * P = P)
    (hTJ : T * J = P - Q) (hTQ : T * Q = Q * T) (hQ : Q * Q = Q)
    (hcanc : ∀ x : A, T * x = 0 → x = 0) : J * P = (1 - Q) * J := …
```

**theorem** `TGLExt.OEsqueletoDasDuasProjecoes.J_troca_Q` (proof elided · prova elidida)

```lean
theorem J_troca_Q (P Q T J : A) (hQ : Q * Q = Q)
    (hTJ : T * J = P - Q) (hTP : T * P = P * T) (hP : P * P = P)
    (hcanc : ∀ x : A, T * x = 0 → x = 0) : J * Q = (1 - P) * J := …
```

**theorem** `TGLExt.OEsqueletoDasDuasProjecoes.J_troca_R` (proof elided · prova elidida)

> ★ `J R = (2 - R) J`.

```lean
theorem J_troca_R (P Q T J : A) (hP : P * P = P) (hQ : Q * Q = Q)
    (hTJ : T * J = P - Q) (hTP : T * P = P * T) (hTQ : T * Q = Q * T)
    (hcanc : ∀ x : A, T * x = 0 → x = 0) :
    J * (P + Q) = (2 - (P + Q)) * J := …
```

### `TGLExt.OFechoComoProjecao` · v418 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFechoComoProjecao.lean)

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

**def** `TGLExt.OFechoComoProjecao.cumpre`

> A leitura `w` cumpre a cláusula `C`.

```lean
def cumpre (w : List Bool) (C : Cl) : Bool := C.any fun p => (w[p.1]? == some p.2)
```

**def** `TGLExt.OFechoComoProjecao.modelo`

> A leitura `w` cumpre todas as cláusulas de `S`.

```lean
def modelo (S : Set Cl) (w : List Bool) : Prop := ∀ C, C ∈ S → cumpre w C = true
```

**def** `TGLExt.OFechoComoProjecao.fecho`

> O fecho: o que toda leitura que cumpre `S` também cumpre.

```lean
def fecho (S : Set Cl) : Set Cl := {C | ∀ w, modelo S w → cumpre w C = true}
```

**theorem** `TGLExt.OFechoComoProjecao.o_fecho_e_extensivo` (proof elided · prova elidida)

```lean
theorem o_fecho_e_extensivo (S : Set Cl) : S ⊆ fecho S := …
```

**theorem** `TGLExt.OFechoComoProjecao.o_fecho_e_monotono` (proof elided · prova elidida)

```lean
theorem o_fecho_e_monotono {S T : Set Cl} (h : S ⊆ T) : fecho S ⊆ fecho T := …
```

**theorem** `TGLExt.OFechoComoProjecao.o_fecho_guarda_os_modelos` (proof elided · prova elidida)

```lean
theorem o_fecho_guarda_os_modelos (S : Set Cl) (w : List Bool) :
    modelo (fecho S) w ↔ modelo S w := …
```

**theorem** `TGLExt.OFechoComoProjecao.o_fecho_e_projecao` (proof elided · prova elidida)

> ★ O fecho é projeção: aplicado de novo, não muda.

```lean
theorem o_fecho_e_projecao (S : Set Cl) : fecho (fecho S) = fecho S := …
```

**def** `TGLExt.OFechoComoProjecao.inscrita`

> A fórmula inscrita, como conjunto de cláusulas.

```lean
def inscrita (f : Fm) : Set Cl := {C | C ∈ f}
```

**theorem** `TGLExt.OFechoComoProjecao.modelo_inscrita` (proof elided · prova elidida)

```lean
theorem modelo_inscrita (f : Fm) (w : List Bool) :
    modelo (inscrita f) w ↔ verificaNaFita f w = true := …
```

**theorem** `TGLExt.OFechoComoProjecao.a_resposta_esta_no_ponto_fixo` (proof elided · prova elidida)

> ★ A resposta está no ponto fixo: a cláusula vazia está no fecho se e somente se a
> fórmula não tem Nome.

```lean
theorem a_resposta_esta_no_ponto_fixo (f : Fm) :
    ([] : Cl) ∈ fecho (inscrita f) ↔ ¬ satisfazivel f := …
```

**theorem** `TGLExt.OFechoComoProjecao.o_fecho_do_zero_absoluto_e_tudo` (proof elided · prova elidida)

> Sem Nome, o fecho é o todo.

```lean
theorem o_fecho_do_zero_absoluto_e_tudo (f : Fm) (h : ¬ satisfazivel f) :
    fecho (inscrita f) = Set.univ := …
```

**def** `TGLExt.OFechoComoProjecao.suc`

> O operador aplicado `k` vezes em sucessão.

```lean
def suc (T : Finset α → Finset α) : ℕ → Finset α → Finset α
  | 0, s => s
  | k + 1, s => T (suc T k s)
```

**theorem** `TGLExt.OFechoComoProjecao.ponto_fixo_fica`

```lean
theorem ponto_fixo_fica (T : Finset α → Finset α) (s : Finset α) (j : ℕ)
    (hj : T (suc T j s) = suc T j s) : ∀ d : ℕ, suc T (j + d) s = suc T j s
  | 0 => rfl
  | d + 1 => by
      show T (suc T (j + d) s) = suc T j s
      rw [ponto_fixo_fica T s j hj d, hj]
```

**theorem** `TGLExt.OFechoComoProjecao.para_ou_cresce` (proof elided · prova elidida)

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

**theorem** `TGLExt.OFechoComoProjecao.a_sucessao_para` (proof elided · prova elidida)

> ★ A sucessão para: depois de `N + 1` sucessões o operador é sucessor de si mesmo.

```lean
theorem a_sucessao_para [Fintype α] (T : Finset α → Finset α) (hT : ∀ s, s ⊆ T s)
    (s : Finset α) :
    T (suc T (Fintype.card α + 1) s) = suc T (Fintype.card α + 1) s := …
```

**theorem** `TGLExt.OFechoComoProjecao.a_sucessao_sa_guarda_os_modelos`

> A sucessão que só acrescenta consequências guarda os modelos.

```lean
theorem a_sucessao_sa_guarda_os_modelos {W : Type} (sat : W → α → Prop)
    (T : Finset α → Finset α)
    (hs : ∀ (s : Finset α) (w : W), (∀ c ∈ s, sat w c) → ∀ c ∈ T s, sat w c)
    (s : Finset α) (w : W) (hw : ∀ c ∈ s, sat w c) : ∀ k : ℕ, ∀ c ∈ suc T k s, sat w c
  | 0 => hw
  | k + 1 => hs _ w (a_sucessao_sa_guarda_os_modelos sat T hs s w hw k)
```

**theorem** `TGLExt.OFechoComoProjecao.a_resposta_lida_na_sucessao` (proof elided · prova elidida)

> ★ A resposta lida na sucessão: a cláusula sem leitura em qualquer sucessão prova que
> não há leitura que cumpra o ponto de partida.

```lean
theorem a_resposta_lida_na_sucessao {W : Type} (sat : W → α → Prop)
    (T : Finset α → Finset α)
    (hs : ∀ (s : Finset α) (w : W), (∀ c ∈ s, sat w c) → ∀ c ∈ T s, sat w c)
    (s : Finset α) (z : α) (hz : ∀ w, ¬ sat w z) (k : ℕ) (h : z ∈ suc T k s) :
    ¬ ∃ w, ∀ c ∈ s, sat w c := …
```

**theorem** `TGLExt.OFechoComoProjecao.as_clausulas_de_largura_k_sao_poucas` (proof elided · prova elidida)

> As cláusulas de largura até `k` sobre `n` letras são `(2n + 1)^k`.

```lean
theorem as_clausulas_de_largura_k_sao_poucas (n k : ℕ) :
    Fintype.card (Fin k → Option (Fin n × Bool)) = (n * 2 + 1) ^ k := …
```

**theorem** `TGLExt.OFechoComoProjecao.a_sucessao_de_largura_k_para` (proof elided · prova elidida)

> ★ Todo fecho truncado em largura `k` para em `(2n + 1)^k + 1` sucessões.

```lean
theorem a_sucessao_de_largura_k_para (n k : ℕ)
    (T : Finset (Fin k → Option (Fin n × Bool)) → Finset (Fin k → Option (Fin n × Bool)))
    (hT : ∀ s, s ⊆ T s) (s : Finset (Fin k → Option (Fin n × Bool))) :
    T (suc T ((n * 2 + 1) ^ k + 1) s) = suc T ((n * 2 + 1) ^ k + 1) s := …
```

### `TGLExt.OFechoCompleto` · v418 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFechoCompleto.lean)

> # O fecho é completo onde o truncamento não corta
>
> Resposta em teorema: onde o fecho truncado é completo.
>
> * `saturado n S`: `S` é sucessor de si mesmo, isto é, já contém a seta entre duas cláusulas
>   suas em toda letra abaixo de `n`.
> * `★ o_saturado_sem_vazia_tem_leitura`: um conjunto saturado que não contém a cláusula
>   vazia tem uma leitura de `n` letras que cumpre todas as suas cláusulas sobre as `n`
>   primeiras letras. A leitura é construída letra por letra (`um_passo`).
> * `★ o_fecho_e_completo_onde_nao_corta`: se o truncamento em largura `k` não corta nenhuma
>   seta ao longo da sucessão, e a fórmula não tem Nome, a cláusula vazia aparece em alguma
>   sucessão.
> * `★ a_resposta_esta_na_sucessao`: nessa condição, a cláusula vazia aparece na sucessão se e
>   somente se a fórmula não tem Nome.
>
> O que NÃO está aqui: que o truncamento em largura pequena não corte. A hipótese `hnc` é
> exatamente a parede: ela vale quando `k` é grande o bastante para toda seta que aparece, e o
> número de cláusulas de largura até `k` é `(2n + 1)^k` (`OFechoComoProjecao`). Não há aqui
> cota do número de sucessões nem do custo de cada uma. `AFronteira` segue `[OPEN]`; sem
> sorry, sem axiom.

**theorem** `TGLExt.OFechoCompleto.cumpre_de_letra` (proof elided · prova elidida)

```lean
theorem cumpre_de_letra (w : List Bool) (C : Cl) (p : ℕ × Bool) (hp : p ∈ C)
    (h : w[p.1]? = some p.2) : cumpre w C = true := …
```

**theorem** `TGLExt.OFechoCompleto.letra_de_cumpre` (proof elided · prova elidida)

```lean
theorem letra_de_cumpre (w : List Bool) (C : Cl) (h : cumpre w C = true) :
    ∃ p, p ∈ C ∧ w[p.1]? = some p.2 := …
```

**theorem** `TGLExt.OFechoCompleto.ultima` (proof elided · prova elidida)

```lean
theorem ultima (w : List Bool) (b : Bool) (m : ℕ) (hm : w.length = m) :
    (w ++ [b])[m]? = some b := …
```

**theorem** `TGLExt.OFechoCompleto.antes` (proof elided · prova elidida)

```lean
theorem antes (w : List Bool) (b : Bool) (i : ℕ) (hi : i < w.length) :
    (w ++ [b])[i]? = w[i]? := …
```

**theorem** `TGLExt.OFechoCompleto.mem_tira` (proof elided · prova elidida)

```lean
theorem mem_tira (i : ℕ) (b : Bool) (C : Cl) (p : ℕ × Bool) (h : p ∈ tira i b C) :
    p ∈ C ∧ ¬ (p.1 = i ∧ p.2 = b) := …
```

**def** `TGLExt.OFechoCompleto.saturado`

> `S` é sucessor de si mesmo nas letras abaixo de `n`.

```lean
def saturado (n : ℕ) (S : Set Cl) : Prop :=
  ∀ i, i < n → ∀ C, C ∈ S → ∀ D, D ∈ S → (i, true) ∈ C → (i, false) ∈ D →
    (∀ p ∈ C, p.1 ≤ i) → (∀ p ∈ D, p.1 ≤ i) → resolvente i C D ∈ S
```

**theorem** `TGLExt.OFechoCompleto.um_passo` (proof elided · prova elidida)

> A leitura ganha uma letra.

```lean
theorem um_passo (n : ℕ) (S : Set Cl) (hsat : saturado n S) (m : ℕ) (hm : m < n)
    (w : List Bool) (hw : w.length = m)
    (ih : ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m) → cumpre w C = true) :
    ∃ b : Bool, ∀ C, C ∈ S → (∀ p ∈ C, p.1 < m + 1) → cumpre (w ++ [b]) C = true := …
```

**theorem** `TGLExt.OFechoCompleto.ate_m` (proof elided · prova elidida)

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

**theorem** `TGLExt.OFechoCompleto.o_saturado_sem_vazia_tem_leitura` (proof elided · prova elidida)

> ★ O saturado sem a cláusula vazia tem leitura.

```lean
theorem o_saturado_sem_vazia_tem_leitura (n : ℕ) (S : Set Cl) (hsat : saturado n S)
    (hv : ([] : Cl) ∉ S) :
    ∃ w : List Bool, w.length = n ∧ ∀ C, C ∈ S → (∀ p ∈ C, p.1 < n) → cumpre w C = true := …
```

**theorem** `TGLExt.OFechoCompleto.sucK_cresce` (proof elided · prova elidida)

```lean
theorem sucK_cresce (k n : ℕ) (f : Fm) (C : Cl) :
    ∀ (t d : ℕ), C ∈ sucK k n t f → C ∈ sucK k n (t + d) f
  | _, 0, h => h
  | t, d + 1, h => by
      have ih := …
```

**theorem** `TGLExt.OFechoCompleto.mem_resolventes_intro` (proof elided · prova elidida)

```lean
theorem mem_resolventes_intro (n : ℕ) (g : Fm) (i : ℕ) (hi : i < n) (C D : Cl)
    (hC : C ∈ g) (hD : D ∈ g) (hCi : (i, true) ∈ C) (hDi : (i, false) ∈ D)
    (hCl : ∀ p ∈ C, p.1 ≤ i) (hDl : ∀ p ∈ D, p.1 ≤ i) :
    resolvente i C D ∈ resolventes n g := …
```

**theorem** `TGLExt.OFechoCompleto.o_fecho_e_completo_onde_nao_corta` (proof elided · prova elidida)

> ★ O fecho é completo onde o truncamento não corta.

```lean
theorem o_fecho_e_completo_onde_nao_corta (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k)
    (hns : ¬ satisfazivel f) : ∃ t : ℕ, ([] : Cl) ∈ sucK k n t f := …
```

**theorem** `TGLExt.OFechoCompleto.a_resposta_esta_na_sucessao` (proof elided · prova elidida)

> ★ Onde o truncamento não corta, a resposta está na sucessão.

```lean
theorem a_resposta_esta_na_sucessao (k n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hnc : ∀ t : ℕ, ∀ E ∈ resolventes n (sucK k n t f), E.length ≤ k) :
    (∃ t : ℕ, ([] : Cl) ∈ sucK k n t f) ↔ ¬ satisfazivel f := …
```

### `TGLExt.OFechoDaJanela` · v418 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFechoDaJanela.lean)

> # O fecho da janela e o terceiro lado
>
> Duas respostas em teorema sobre a hipótese «o truncamento não corta» de `OPrazoDoFecho`.
>
> ## 1. Uma classe em que ela vale: a janela
>
> `janelaC w C`: dois postos quaisquer da cláusula distam menos que `w`.
>
> * `a_seta_guarda_a_janela`: a seta entre duas cláusulas de janela `w`, feita no último posto
>   das duas, é de janela `w`.
> * `a_clausula_de_janela_e_curta`: cláusula de janela `w` sem letra repetida tem largura no
>   máximo `4w`.
> * `na_janela_o_truncamento_nao_corta`.
> * `★ a_janela_em_prazo_contado`: para toda fórmula de janela `w` sobre `n` postos, a
>   cláusula vazia está na sucessão de número `|f| + (2n + 1)^(4w) + 1` do fecho de largura
>   `4w` se e somente se a fórmula não tem Nome. Sem outra hipótese.
>
> ## 2. Onde ela falha: o terceiro lado
>
> * `tres`: duas cláusulas de três lados. `★ no_terceiro_lado_a_seta_tem_quatro`: a seta entre
>   elas tem quatro lados. `no_terceiro_lado_o_truncamento_corta`: para `tres`, a hipótese de
>   não cortar na largura 3 é falsa.
>
> O que NÃO está aqui: que o fecho de largura 3 seja incompleto (a hipótese falhar não prova
> que a cláusula vazia deixa de aparecer); cota para fórmulas sem janela. O prazo conta
> sucessões. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OFechoDaJanela.janelaC`

> Dois postos quaisquer da cláusula distam menos que `w`.

```lean
def janelaC (w : ℕ) (C : Cl) : Prop := ∀ p ∈ C, ∀ q ∈ C, q.1 < p.1 + w
```

**theorem** `TGLExt.OFechoDaJanela.a_seta_guarda_a_janela` (proof elided · prova elidida)

```lean
theorem a_seta_guarda_a_janela (w i : ℕ) (C D : Cl) (hC : janelaC w C) (hD : janelaC w D)
    (hCi : (i, true) ∈ C) (hDi : (i, false) ∈ D) (hCl : ∀ p ∈ C, p.1 ≤ i)
    (hDl : ∀ p ∈ D, p.1 ≤ i) : janelaC w (resolvente i C D) := …
```

**theorem** `TGLExt.OFechoDaJanela.a_clausula_de_janela_e_curta` (proof elided · prova elidida)

```lean
theorem a_clausula_de_janela_e_curta (w : ℕ) :
    ∀ E : Cl, E.Nodup → janelaC w E → E.length ≤ 4 * w
  | [], _, _ => Nat.zero_le _
  | p0 :: T, hnd, hj => by
      have hmem0 : p0 ∈ p0 :: T := …
```

**theorem** `TGLExt.OFechoDaJanela.janela_na_sucessao` (proof elided · prova elidida)

```lean
theorem janela_na_sucessao (w k n : ℕ) (f : Fm) (hj : ∀ C ∈ f, janelaC w C) :
    ∀ t : ℕ, ∀ C ∈ sucK k n t f, janelaC w C
  | 0 => hj
  | t + 1 => by
      intro E hE
      have ih := …
```

**theorem** `TGLExt.OFechoDaJanela.na_janela_o_truncamento_nao_corta` (proof elided · prova elidida)

```lean
theorem na_janela_o_truncamento_nao_corta (w n : ℕ) (f : Fm)
    (hj : ∀ C ∈ f, janelaC w C) :
    ∀ t : ℕ, ∀ E ∈ resolventes n (sucK (4 * w) n t f), E.length ≤ 4 * w := …
```

**theorem** `TGLExt.OFechoDaJanela.a_janela_em_prazo_contado` (proof elided · prova elidida)

> ★ A janela em prazo contado.

```lean
theorem a_janela_em_prazo_contado (w n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hj : ∀ C ∈ f, janelaC w C) :
    ([] : Cl) ∈ sucK (4 * w) n (f.length + (2 * n + 1) ^ (4 * w) + 1) f ↔
      ¬ satisfazivel f := …
```

**def** `TGLExt.OFechoDaJanela.tres`

> Duas cláusulas de três lados.

```lean
def tres : Fm := [[(0, true), (1, true), (4, true)], [(2, true), (3, true), (4, false)]]
```

**theorem** `TGLExt.OFechoDaJanela.no_terceiro_lado_a_seta_tem_quatro` (proof elided · prova elidida)

> ★ No terceiro lado a seta tem quatro.

```lean
theorem no_terceiro_lado_a_seta_tem_quatro :
    resolvente 4 [(0, true), (1, true), (4, true)] [(2, true), (3, true), (4, false)] ∈
        resolventes 5 tres ∧
      (resolvente 4 [(0, true), (1, true), (4, true)]
        [(2, true), (3, true), (4, false)]).length = 4 := …
```

**theorem** `TGLExt.OFechoDaJanela.no_terceiro_lado_o_truncamento_corta` (proof elided · prova elidida)

```lean
theorem no_terceiro_lado_o_truncamento_corta :
    ¬ ∀ t : ℕ, ∀ E ∈ resolventes 5 (sucK 3 5 t tres), E.length ≤ 3 := …
```

### `TGLExt.OFechoInteiro` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFechoInteiro.lean)

> # O fecho inteiro
>
> `OFechoCompleto` deixou uma hipótese: o truncamento não corta. Aqui ela é provada para a
> largura `2n`: sobre `n` letras, uma cláusula sem letra repetida tem no máximo `2n` letras.
>
> * `lits n`: as `2n` letras com sinal sobre `n` postos (`lits_length`, `mem_lits`).
> * `a_clausula_sem_repeticao_e_curta`: cláusula sem repetição sobre `n` postos tem largura
>   no máximo `2n`.
> * `lim_sucK`: a sucessão não cria posto novo.
> * `a_largura_dois_n_nao_corta`: na largura `2n` o truncamento não corta nenhuma seta.
> * `★ a_resposta_esta_na_sucessao_inteira`: para toda fórmula sobre `n` postos, a cláusula
>   vazia aparece na sucessão de largura `2n` se e somente se a fórmula não tem Nome. Sem
>   hipótese além de a fórmula caber em `n` postos.
>
> O que NÃO está aqui: cota polinomial. Na largura `2n` o universo das cláusulas é exponencial
> em `n`; a cota de sucessões de `OFechoComoProjecao` com `k = 2n` é `(2n + 1)^(2n) + 1`.
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OFechoInteiro.lits`

> As letras com sinal sobre `n` postos.

```lean
def lits : ℕ → Cl
  | 0 => []
  | n + 1 => (n, true) :: (n, false) :: lits n
```

**theorem** `TGLExt.OFechoInteiro.lits_length`

```lean
theorem lits_length : ∀ n : ℕ, (lits n).length = 2 * n
  | 0 => rfl
  | n + 1 => by
      show ((n, true) :: (n, false) :: lits n).length = 2 * (n + 1)
      rw [List.length_cons, List.length_cons, lits_length n]
      omega
```

**theorem** `TGLExt.OFechoInteiro.mem_lits` (proof elided · prova elidida)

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

**theorem** `TGLExt.OFechoInteiro.a_clausula_sem_repeticao_e_curta` (proof elided · prova elidida)

```lean
theorem a_clausula_sem_repeticao_e_curta (n : ℕ) (C : Cl) (hnd : C.Nodup)
    (hlim : ∀ p ∈ C, p.1 < n) : C.length ≤ 2 * n := …
```

**theorem** `TGLExt.OFechoInteiro.lim_sucK` (proof elided · prova elidida)

> A sucessão não cria posto novo.

```lean
theorem lim_sucK (k n : ℕ) (f : Fm) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    ∀ t : ℕ, ∀ C ∈ sucK k n t f, ∀ p ∈ C, p.1 < n
  | 0 => hlim
  | t + 1 => by
      intro E hE p hp
      have ih := …
```

**theorem** `TGLExt.OFechoInteiro.a_largura_dois_n_nao_corta` (proof elided · prova elidida)

> Na largura `2n` o truncamento não corta.

```lean
theorem a_largura_dois_n_nao_corta (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    ∀ t : ℕ, ∀ E ∈ resolventes n (sucK (2 * n) n t f), E.length ≤ 2 * n := …
```

**theorem** `TGLExt.OFechoInteiro.a_resposta_esta_na_sucessao_inteira` (proof elided · prova elidida)

> ★ A resposta está na sucessão inteira: para toda fórmula sobre `n` postos.

```lean
theorem a_resposta_esta_na_sucessao_inteira (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    (∃ t : ℕ, ([] : Cl) ∈ sucK (2 * n) n t f) ↔ ¬ satisfazivel f := …
```

### `TGLExt.OFechoTruncado` · v418 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFechoTruncado.lean)

> # O fecho truncado
>
> O operador concreto da sucessão de `OFechoComoProjecao`: a seta entre duas cláusulas (o
> resolvente), aplicada a todos os pares, guardando só o que tem largura até `k`.
>
> * `★ o_resolvente_e_consequencia`: a leitura que cumpre duas cláusulas cumpre o resolvente
>   delas em qualquer letra.
> * `a_largura_do_resolvente`: o resolvente não é mais largo que as duas juntas.
> * `o_passo_guarda_as_leituras`: uma sucessão do fecho truncado não ganha nem perde leitura.
> * `a_sucessao_guarda_o_sentido`: depois de `t` sucessões o sentido é o mesmo.
> * `★ o_fecho_truncado_e_correto`: se a cláusula vazia aparece em alguma sucessão, a fórmula
>   não tem Nome. Vale para toda fórmula, toda largura `k` e todo número de sucessões.
>
> O que NÃO está aqui: a completude. Que a cláusula vazia apareça no fecho truncado em largura
> `k` sempre que a fórmula não tem Nome não está provado nem é afirmado. `AFronteira` segue
> `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OFechoTruncado.tira`

> A cláusula sem a letra `i` no sinal `b`.

```lean
def tira (i : ℕ) (b : Bool) (C : Cl) : Cl := C.filter fun p => !(p.1 == i && p.2 == b)
```

**def** `TGLExt.OFechoTruncado.resolvente`

> O resolvente de `C` e `D` na letra `i`, sem letra repetida.

```lean
def resolvente (i : ℕ) (C D : Cl) : Cl := (tira i true C ++ tira i false D).dedup
```

**theorem** `TGLExt.OFechoTruncado.o_resolvente_e_consequencia` (proof elided · prova elidida)

> ★ O resolvente é consequência.

```lean
theorem o_resolvente_e_consequencia (w : List Bool) (i : ℕ) (C D : Cl)
    (hC : cumpre w C = true) (hD : cumpre w D = true) :
    cumpre w (resolvente i C D) = true := …
```

**theorem** `TGLExt.OFechoTruncado.a_largura_do_resolvente` (proof elided · prova elidida)

```lean
theorem a_largura_do_resolvente (i : ℕ) (C D : Cl) :
    (resolvente i C D).length ≤ C.length + D.length := …
```

**def** `TGLExt.OFechoTruncado.resolventes`

> Todos os resolventes, nas letras de `0` a `n − 1`: a seta só se faz entre uma cláusula
> que traz a letra `i` afirmada e outra que a traz negada, e só quando `i` é o último posto
> das duas (a sucessão segue a ordem dos postos).

```lean
def resolventes (n : ℕ) (f : Fm) : Fm :=
  (List.range n).flatMap fun i =>
    (f.filter fun C => decide ((i, true) ∈ C ∧ ∀ p ∈ C, p.1 ≤ i)).flatMap fun C =>
      (f.filter fun D => decide ((i, false) ∈ D ∧ ∀ p ∈ D, p.1 ≤ i)).map fun D =>
        resolvente i C D
```

**def** `TGLExt.OFechoTruncado.passoK`

> Uma sucessão do fecho truncado em largura `k`.

```lean
def passoK (k n : ℕ) (f : Fm) : Fm :=
  f ++ (resolventes n f).filter fun C => decide (C.length ≤ k)
```

**theorem** `TGLExt.OFechoTruncado.ver_sse` (proof elided · prova elidida)

```lean
theorem ver_sse (f : Fm) (w : List Bool) :
    verificaNaFita f w = true ↔ ∀ C ∈ f, cumpre w C = true := …
```

**theorem** `TGLExt.OFechoTruncado.mem_resolventes` (proof elided · prova elidida)

```lean
theorem mem_resolventes (n : ℕ) (f : Fm) (E : Cl) (h : E ∈ resolventes n f) :
    ∃ i C D, C ∈ f ∧ D ∈ f ∧ E = resolvente i C D := …
```

**theorem** `TGLExt.OFechoTruncado.o_passo_guarda_as_leituras` (proof elided · prova elidida)

> Uma sucessão não ganha nem perde leitura.

```lean
theorem o_passo_guarda_as_leituras (k n : ℕ) (f : Fm) (w : List Bool) :
    verificaNaFita (passoK k n f) w = true ↔ verificaNaFita f w = true := …
```

**def** `TGLExt.OFechoTruncado.sucK`

> O fecho truncado em `t` sucessões.

```lean
def sucK (k n : ℕ) : ℕ → Fm → Fm
  | 0, f => f
  | t + 1, f => passoK k n (sucK k n t f)
```

**theorem** `TGLExt.OFechoTruncado.a_sucessao_guarda_o_sentido` (proof elided · prova elidida)

> Depois de `t` sucessões o sentido é o mesmo.

```lean
theorem a_sucessao_guarda_o_sentido (k n : ℕ) :
    ∀ (t : ℕ) (f : Fm), satisfazivel (sucK k n t f) ↔ satisfazivel f
  | 0, _ => Iff.rfl
  | t + 1, f => by
      have h1 : satisfazivel (passoK k n (sucK k n t f)) ↔ satisfazivel (sucK k n t f) := …
```

**theorem** `TGLExt.OFechoTruncado.o_fecho_truncado_e_correto` (proof elided · prova elidida)

> ★ O fecho truncado é correto: a cláusula vazia em alguma sucessão prova que a fórmula
> não tem Nome.

```lean
theorem o_fecho_truncado_e_correto (k n t : ℕ) (f : Fm)
    (h : ([] : Cl) ∈ sucK k n t f) : ¬ satisfazivel f := …
```

### `TGLExt.OFluxoDaCunhaEOModular` · v418 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OFluxoDaCunhaEOModular.lean)

> # O fluxo da cunha transformada é o fluxo de Tomita dela
>
> `CunhasCovariantes` declara na sua régua: o KMS da cunha transformada «não é a identificação
> do fluxo com o grupo modular da cunha transformada». O kernel já tem essa identificação para
> as cartas de observador (`K07.Horizon.TransportCenter.observer_vacuum_pair_tomita`), noutra
> parametrização da família. Este módulo faz a fiação para as cunhas `g.region` de
> `CunhasCovariantes`, com as peças seladas, sem matemática nova.
>
> * `fluxo_conjugado_eq`: o fluxo de Fock conjugado por `Γ(g.unitary)` é `t ↦ fluxoDaCunha g (-t)`.
> * `★ o_fluxo_da_cunha_e_o_de_tomita`: para todo `g`, o par (conjugação `Γ J Γ⁻¹`, fluxo
>   `t ↦ fluxoDaCunha g (-t)`) é a realização analítica de Tomita, no predicado do kernel
>   `PairTomitaAnalyticRealizationMeasured`, da álgebra da cunha `g.region physicalRightWedge`
>   com o vácuo. Vem de `pair_tomita` (cunha padrão) por `measured_pair_transport`.
> * `o_fluxo_da_cunha_nao_tem_escolha`: qualquer outra realização para a mesma álgebra e o mesmo
>   vácuo tem esse mesmo fluxo e essa mesma conjugação. Em particular o fluxo depende só da
>   álgebra da cunha e do vácuo, não do `g` que a descreve.
>
> O que NÃO está aqui: que o fluxo seja o fluxo geométrico da região no espaço-tempo; a forma de
> área (H3), Clausius, e as cunhas de direções nulas de um atlas curvo; solução global da lei de
> campo. «Tomita» aqui é o predicado do kernel (grafo fechado, polar e resolvente), não uma
> teoria modular geral de biblioteca. O sinal de `t` é o da convenção do kernel
> (`fockFlow.U t = Γ(B0(-(2πt)))`). `β_TGL` não aparece. O gate não se move; sem sorry, sem axiom.

**theorem** `TGLExt.OFluxoDaCunhaEOModular.fluxo_conjugado_eq` (proof elided · prova elidida)

> O fluxo de Fock conjugado pelo unitário de `g` é o fluxo da cunha, com o sinal do kernel.

```lean
theorem fluxo_conjugado_eq (g : PoincareEl) (t : ℝ) :
    (K07.Horizon.TransportCenter.conjugateFlow (F1Rede.BosonicFock.gamma g.unitary)
      F1Fecho.CanonicalFockRegular.fockFlow).U t = fluxoDaCunha g (-t) := …
```

**theorem** `TGLExt.OFluxoDaCunhaEOModular.o_fluxo_da_cunha_e_o_de_tomita` (proof elided · prova elidida)

> ★ O fluxo da cunha transformada é o fluxo de Tomita dela, e a conjugação é `Γ J Γ⁻¹`.

```lean
theorem o_fluxo_da_cunha_e_o_de_tomita (g : PoincareEl) :
    ORDEM016.D6.PairTomitaAnalyticRealizationMeasured
      (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge))).toStarSubalgebra
      F1Rede.BosonicFock.vacuum
      (((F1Rede.BosonicFock.gamma g.unitary).symm.trans F1Fecho.Antilinear.canonicalFockJ).trans
        (F1Rede.BosonicFock.gamma g.unitary))
      (fun t => fluxoDaCunha g (-t)) := …
```

**theorem** `TGLExt.OFluxoDaCunhaEOModular.o_fluxo_da_cunha_nao_tem_escolha` (proof elided · prova elidida)

> O fluxo e a conjugação da cunha não têm escolha: toda realização de Tomita da álgebra da
>     cunha com o vácuo tem o fluxo `t ↦ fluxoDaCunha g (-t)` e a conjugação `Γ J Γ⁻¹`.

```lean
theorem o_fluxo_da_cunha_nao_tem_escolha (g : PoincareEl)
    (J' : F1Rede.BosonicFock.F ≃ₛₗᵢ[starRingEnd ℂ] F1Rede.BosonicFock.F)
    (f' : ℝ → F1Rede.BosonicFock.F ≃ₗᵢ[ℂ] F1Rede.BosonicFock.F)
    (h : ORDEM016.D6.PairTomitaAnalyticRealizationMeasured
      (F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge))).toStarSubalgebra
      F1Rede.BosonicFock.vacuum J' f') :
    f' = (fun t => fluxoDaCunha g (-t)) ∧
    J' = (((F1Rede.BosonicFock.gamma g.unitary).symm.trans F1Fecho.Antilinear.canonicalFockJ).trans
        (F1Rede.BosonicFock.gamma g.unitary)) := …
```

**theorem** `TGLExt.OFluxoDaCunhaEOModular.o_fluxo_depende_so_da_algebra` (proof elided · prova elidida)

> Dois elementos que descrevem a mesma álgebra de cunha dão o mesmo fluxo.

```lean
theorem o_fluxo_depende_so_da_algebra (g g' : PoincareEl)
    (hR : F1Fecho.FieldWeyl.R (compactLocalized (g.region physicalRightWedge)) =
      F1Fecho.FieldWeyl.R (compactLocalized (g'.region physicalRightWedge))) :
    (fun t => fluxoDaCunha g (-t)) = (fun t => fluxoDaCunha g' (-t)) := …
```

