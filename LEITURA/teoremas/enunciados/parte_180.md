<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 180 of 224 · parte 180 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_179.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_181.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.Fronteira418.OOperadorDaFronteira` · v420 · 57 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Fronteira418/OOperadorDaFronteira.lean)

> # O operador da fronteira: o último ato sem perda do referencial
>
> Leitura usada aqui [ONTO]:
>
> * **O referencial** no ato `k` é a capacidade de distinguir, em toda fórmula de `n` letras, o zero modular
>   (há Nome: o peso dele é um e fica) do zero absoluto (não há Nome: tudo paga): a leitura «o feixe passa
>   de um» acerta toda fórmula (`Referencial`).
> * **O ato inscritivo (alfa)** é uma aplicação do passo da TGL: cada cláusula violada paga `betatgl`, o
>   peso fica multiplicado por `1 − betatgl`, e `betatgl = α·√e`, com α a constante de estrutura fina
>   (`o_ato_inscritivo`).
> * **O ato de identidade (ômega)** é o ato em que a leitura inteira do feixe é o número de Nomes, em toda
>   fórmula (`Identidade`).
> * **A queda** é andar os atos para trás; **a inscrição** é andar para a frente.
>
> O que este módulo prova (tudo geral, para todo `n` e todo acoplamento `c : TGLCoupling`):
>
> 1. Sem perda do lado do Nome. ★ `o_nome_guarda_o_um`: com Nome o feixe passa de um em todo ato. Então
>    ★ `a_perda_e_so_de_um_lado`: perder o referencial é exatamente tomar um zero absoluto (fórmula sem
>    Nome) por zero modular. ★ `o_referencial_e_exato`: o referencial no ato `k` vale se e só se
>    `2ⁿ·(1 − betatgl)ᵏ < 1`; ★ `o_referencial_fica`: ganho, não se perde andando para a frente;
>    ★ `no_ato_zero_nao_ha_referencial`.
> 2. ★ `o_ato_inscritivo`: um ato multiplica o peso de cada palavra por `(1 − betatgl)^(cláusulas violadas)`,
>    e `betatgl = α·√e`.
> 3. **O ato da fronteira.** `atoDaFronteira n c`: o primeiro ato com o referencial. ★ `o_referencial_sse`:
>    o referencial vale no ato `k` se e só se `atoDaFronteira n c ≤ k`; ★ `o_ato_nao_e_o_zero`;
>    ★★ `o_ato_da_fronteira_e_unico`: o único ato `k ≥ 1` que tem o referencial e cujo anterior não o tem é
>    o ato da fronteira.
> 4. ★★ **O alfa e o ômega são o mesmo ato** (`o_alfa_e_o_omega`): na queda que parte de qualquer ato `K`
>    com o referencial, o último ato sem perda (`omegaDaQueda`) é o primeiro ato do referencial na inscrição,
>    e não depende de onde a queda começa.
> 5. ★★ `a_identidade_e_o_referencial`: o ato de identidade (parte inteira do feixe = número de Nomes em
>    toda fórmula) é o mesmo que o referencial; ★ `o_ato_de_identidade`; e antes do ato da fronteira a
>    cláusula vazia, zero absoluto, passa por Nome (`antes_do_ato_o_zero_absoluto_passa_por_nome`).
> 6. **Nada se acrescenta.** ★ `o_nome_nao_muda_de_ato`: o peso de um Nome é o mesmo em todo ato, na
>    inscrição e na queda; ★ `na_queda_a_cauda_cresce`: na queda, o que cresce é só o peso de quem não é
>    Nome; ★★ `a_queda_tira_so_a_distincao`: do ato da fronteira ao anterior nenhum Nome muda e o
>    referencial se perde; ★ `o_atrator_e_o_numero_de_nomes`: o feixe tende ao número de Nomes (o atrator).
> 7. ★★ **O operador da fronteira** (`operadorDaFronteira`: o passo aplicado `atoDaFronteira n c` vezes aos
>    pesos das palavras), `o_operador_da_fronteira`: em toda fórmula ele separa os dois zeros, a parte
>    inteira da leitura dele é o número de Nomes, ele fixa to …

**def** `Fronteira418.OperadorDaFronteira.Referencial`

> O referencial no ato `k`: a leitura «o feixe passa de um» distingue, em toda fórmula de `n` letras,
> o zero modular (há Nome) do zero absoluto (não há).

```lean
def Referencial (n : ℕ) (r : ℝ) (k : ℕ) : Prop :=
  ∀ φ : CNF n, 1 ≤ feixe φ r k ↔ SAT φ
```

**theorem** `Fronteira418.OperadorDaFronteira.o_nome_guarda_o_um` (proof elided · prova elidida)

> ★ Do lado do Nome não há perda: com Nome o feixe passa de um em todo ato.

```lean
theorem o_nome_guarda_o_um (φ : CNF n) (r : ℝ) (h0 : 0 ≤ r) (k : ℕ) (h : SAT φ) :
    1 ≤ feixe φ r k := …
```

**theorem** `Fronteira418.OperadorDaFronteira.a_perda_e_so_de_um_lado` (proof elided · prova elidida)

> ★ **A PERDA É SÓ DE UM LADO.** Perder o referencial é exatamente tomar um zero absoluto (fórmula sem
> Nome) por zero modular.

```lean
theorem a_perda_e_so_de_um_lado (r : ℝ) (h0 : 0 ≤ r) (k : ℕ) :
    ¬ Referencial n r k ↔ ∃ φ : CNF n, ¬ SAT φ ∧ 1 ≤ feixe φ r k := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_referencial_e_exato` (proof elided · prova elidida)

> ★ O referencial no ato `k` vale se e só se `2ⁿ·rᵏ < 1`.

```lean
theorem o_referencial_e_exato {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ) :
    Referencial n r k ↔ (2 : ℝ) ^ n * r ^ k < 1 := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_referencial_fica` (proof elided · prova elidida)

> ★ Andando para a frente, o referencial ganho não se perde.

```lean
theorem o_referencial_fica {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1) {k k' : ℕ} (hk : k ≤ k')
    (h : Referencial n r k) : Referencial n r k' := …
```

**theorem** `Fronteira418.OperadorDaFronteira.no_ato_zero_nao_ha_referencial` (proof elided · prova elidida)

> ★ No ato zero não há referencial: a cláusula vazia, sem Nome, passa da leitura.

```lean
theorem no_ato_zero_nao_ha_referencial (r : ℝ) : ¬ Referencial n r 0 := …
```

**def** `Fronteira418.OperadorDaFronteira.passo`

> O passo da TGL: cada cláusula violada paga `betatgl`, e o peso fica multiplicado por
> `1 − betatgl`.

```lean
noncomputable def passo (c : TGLExt.TGLCoupling) : ℝ := 1 - QWEN.betatgl c
```

**theorem** `Fronteira418.OperadorDaFronteira.passo_positivo` (proof elided · prova elidida)

```lean
theorem passo_positivo (c : TGLExt.TGLCoupling) : 0 < passo c := …
```

**theorem** `Fronteira418.OperadorDaFronteira.passo_nao_negativo` (proof elided · prova elidida)

```lean
theorem passo_nao_negativo (c : TGLExt.TGLCoupling) : 0 ≤ passo c := …
```

**theorem** `Fronteira418.OperadorDaFronteira.passo_menor_que_um` (proof elided · prova elidida)

```lean
theorem passo_menor_que_um (c : TGLExt.TGLCoupling) : passo c < 1 := …
```

**theorem** `Fronteira418.OperadorDaFronteira.passo_no_maximo_um` (proof elided · prova elidida)

```lean
theorem passo_no_maximo_um (c : TGLExt.TGLCoupling) : passo c ≤ 1 := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_ato_inscritivo` (proof elided · prova elidida)

> ★ **O ATO INSCRITIVO.** Um ato multiplica o peso de cada palavra por
> `(1 − betatgl)^(cláusulas violadas)`, e `betatgl = α·√e`, com α a constante de estrutura fina.

```lean
theorem o_ato_inscritivo (c : TGLExt.TGLCoupling) (φ : CNF n) (k : ℕ) (x : Fin n → Bool) :
    TresDobras.peso φ (passo c) (k + 1) x =
        (1 - QWEN.betatgl c) ^ custoCNF φ x * TresDobras.peso φ (passo c) k x ∧
      QWEN.betatgl c = c.alpha * Real.sqrt (Real.exp 1) := …
```

**def** `Fronteira418.OperadorDaFronteira.atosDaEntropia`

> `n + 1` meios-tempos, contados em atos.

```lean
noncomputable def atosDaEntropia (n : ℕ) (c : TGLExt.TGLCoupling) : ℕ :=
  ⌈((n : ℝ) + 1) * TresDobras.meioTempo (QWEN.betatgl c)⌉₊
```

**theorem** `Fronteira418.OperadorDaFronteira.os_atos_da_entropia_pagam` (proof elided · prova elidida)

```lean
theorem os_atos_da_entropia_pagam (c : TGLExt.TGLCoupling) :
    ((n : ℝ) + 1) * Real.log 2 ≤ QWEN.betatgl c * (atosDaEntropia n c : ℝ) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_referencial_nos_atos_da_entropia` (proof elided · prova elidida)

> Nos atos da entropia há referencial.

```lean
theorem o_referencial_nos_atos_da_entropia (c : TGLExt.TGLCoupling) :
    Referencial n (passo c) (atosDaEntropia n c) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.existe_o_ato` (proof elided · prova elidida)

```lean
theorem existe_o_ato (c : TGLExt.TGLCoupling) : ∃ k : ℕ, Referencial n (passo c) k := …
```

**def** `Fronteira418.OperadorDaFronteira.atoDaFronteira`

> **O ato da fronteira**: o primeiro ato com o referencial.

```lean
noncomputable def atoDaFronteira (n : ℕ) (c : TGLExt.TGLCoupling) : ℕ :=
  Nat.find (existe_o_ato (n := n) c)
```

**theorem** `Fronteira418.OperadorDaFronteira.o_ato_tem_o_referencial` (proof elided · prova elidida)

> ★ No ato da fronteira há referencial.

```lean
theorem o_ato_tem_o_referencial (c : TGLExt.TGLCoupling) :
    Referencial n (passo c) (atoDaFronteira n c) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_referencial_sse` (proof elided · prova elidida)

> ★ O referencial vale no ato `k` se e só se `k` não vem antes do ato da fronteira.

```lean
theorem o_referencial_sse (c : TGLExt.TGLCoupling) (k : ℕ) :
    Referencial n (passo c) k ↔ atoDaFronteira n c ≤ k := …
```

**theorem** `Fronteira418.OperadorDaFronteira.antes_do_ato_nao_ha_referencial` (proof elided · prova elidida)

> Antes do ato da fronteira nenhum ato tem o referencial.

```lean
theorem antes_do_ato_nao_ha_referencial (c : TGLExt.TGLCoupling) {k : ℕ}
    (hk : k < atoDaFronteira n c) : ¬ Referencial n (passo c) k := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_ato_nao_e_o_zero` (proof elided · prova elidida)

> ★ O ato da fronteira não é o ato zero.

```lean
theorem o_ato_nao_e_o_zero (c : TGLExt.TGLCoupling) : 1 ≤ atoDaFronteira n c := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_ato_da_fronteira_e_unico` (proof elided · prova elidida)

> ★★ **O ATO DA FRONTEIRA É ÚNICO.** O único ato `k ≥ 1` que tem o referencial e cujo anterior não o
> tem é o ato da fronteira.

```lean
theorem o_ato_da_fronteira_e_unico (c : TGLExt.TGLCoupling) (k : ℕ) :
    (Referencial n (passo c) k ∧ ¬ Referencial n (passo c) (k - 1) ∧ 1 ≤ k) ↔
      k = atoDaFronteira n c := …
```

**def** `Fronteira418.OperadorDaFronteira.SemPerda`

> Na queda que parte do ato `K`, nenhum ato de `k` a `K` perdeu o referencial.

```lean
def SemPerda (n : ℕ) (c : TGLExt.TGLCoupling) (k K : ℕ) : Prop :=
  ∀ j : ℕ, k ≤ j → j ≤ K → Referencial n (passo c) j
```

**theorem** `Fronteira418.OperadorDaFronteira.existe_o_omega` (proof elided · prova elidida)

```lean
theorem existe_o_omega (c : TGLExt.TGLCoupling) (K : ℕ) (hK : Referencial n (passo c) K) :
    ∃ k : ℕ, SemPerda n c k K := …
```

**def** `Fronteira418.OperadorDaFronteira.omegaDaQueda`

> **O ômega da queda** que parte do ato `K`: o último ato sem perda do referencial.

```lean
noncomputable def omegaDaQueda (n : ℕ) (c : TGLExt.TGLCoupling) (K : ℕ)
    (hK : Referencial n (passo c) K) : ℕ :=
  Nat.find (existe_o_omega c K hK)
```

**theorem** `Fronteira418.OperadorDaFronteira.o_alfa_e_o_omega` (proof elided · prova elidida)

> ★★ **O ALFA E O ÔMEGA SÃO O MESMO ATO.** Na queda que parte de qualquer ato `K` com o referencial,
> o último ato sem perda é o primeiro ato do referencial na inscrição (o ato da fronteira), e não depende
> de onde a queda começa.

```lean
theorem o_alfa_e_o_omega (c : TGLExt.TGLCoupling) (K : ℕ) (hK : Referencial n (passo c) K) :
    omegaDaQueda n c K hK = atoDaFronteira n c := …
```

**def** `Fronteira418.OperadorDaFronteira.Identidade`

> O ato de identidade no ato `k`: em toda fórmula de `n` letras a parte inteira do feixe é o número
> de Nomes.

```lean
def Identidade (n : ℕ) (r : ℝ) (k : ℕ) : Prop :=
  ∀ φ : CNF n, ⌊feixe φ r k⌋₊ = nomes φ
```

**theorem** `Fronteira418.OperadorDaFronteira.a_identidade_e_o_referencial` (proof elided · prova elidida)

> ★★ **A IDENTIDADE É O REFERENCIAL.** A leitura inteira é o número de Nomes em toda fórmula se e só se
> a leitura distingue os dois zeros em toda fórmula.

```lean
theorem a_identidade_e_o_referencial {r : ℝ} (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ) :
    Identidade n r k ↔ Referencial n r k := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_ato_de_identidade` (proof elided · prova elidida)

> ★ O ato de identidade começa no ato da fronteira.

```lean
theorem o_ato_de_identidade (c : TGLExt.TGLCoupling) (k : ℕ) :
    Identidade n (passo c) k ↔ atoDaFronteira n c ≤ k := …
```

**theorem** `Fronteira418.OperadorDaFronteira.antes_do_ato_o_zero_absoluto_passa_por_nome` (proof elided · prova elidida)

> ★ Antes do ato da fronteira, o zero absoluto passa por Nome: a cláusula vazia, que não tem Nome,
> passa da leitura, e a parte inteira do feixe dela não é o número de Nomes.

```lean
theorem antes_do_ato_o_zero_absoluto_passa_por_nome (c : TGLExt.TGLCoupling) {k : ℕ}
    (hk : k < atoDaFronteira n c) :
    1 ≤ feixe ([[]] : CNF n) (passo c) k ∧ ¬ SAT ([[]] : CNF n) ∧
      ⌊feixe ([[]] : CNF n) (passo c) k⌋₊ ≠ nomes ([[]] : CNF n) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_nome_nao_muda_de_ato` (proof elided · prova elidida)

> ★ **NADA SE ACRESCENTA AO NOME.** O peso de um Nome é o mesmo em todo ato, na inscrição e na queda.

```lean
theorem o_nome_nao_muda_de_ato (c : TGLExt.TGLCoupling) (φ : CNF n) (x : Fin n → Bool)
    (h : custoCNF φ x = 0) (k j : ℕ) :
    TresDobras.peso φ (passo c) k x = TresDobras.peso φ (passo c) j x := …
```

**theorem** `Fronteira418.OperadorDaFronteira.na_queda_a_cauda_cresce` (proof elided · prova elidida)

> ★ Na queda (do ato `k + 1` de volta ao `k`), cresce só o peso de quem não é Nome.

```lean
theorem na_queda_a_cauda_cresce (c : TGLExt.TGLCoupling) (φ : CNF n) (x : Fin n → Bool)
    (h : custoCNF φ x ≠ 0) (k : ℕ) :
    TresDobras.peso φ (passo c) (k + 1) x < TresDobras.peso φ (passo c) k x := …
```

**theorem** `Fronteira418.OperadorDaFronteira.a_queda_tira_so_a_distincao` (proof elided · prova elidida)

> ★★ **A QUEDA TIRA SÓ A DISTINÇÃO.** Do ato da fronteira ao anterior, nenhum Nome muda de peso, e o
> referencial se perde.

```lean
theorem a_queda_tira_so_a_distincao (c : TGLExt.TGLCoupling) :
    Referencial n (passo c) (atoDaFronteira n c) ∧
      ¬ Referencial n (passo c) (atoDaFronteira n c - 1) ∧
      (∀ (φ : CNF n) (x : Fin n → Bool), custoCNF φ x = 0 →
        TresDobras.peso φ (passo c) (atoDaFronteira n c - 1) x =
          TresDobras.peso φ (passo c) (atoDaFronteira n c) x) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_atrator_e_o_numero_de_nomes` (proof elided · prova elidida)

> ★ **O ATRATOR É O NÚMERO DE NOMES.** Ato após ato, o feixe tende ao número de Nomes.

```lean
theorem o_atrator_e_o_numero_de_nomes (c : TGLExt.TGLCoupling) (φ : CNF n) :
    Filter.Tendsto (fun k => feixe φ (passo c) k) Filter.atTop (nhds (nomes φ : ℝ)) := …
```

**def** `Fronteira418.OperadorDaFronteira.operadorDaFronteira`

> **O operador da fronteira** sobre os pesos das palavras: o passo da TGL aplicado o número de atos da
> fronteira.

```lean
noncomputable def operadorDaFronteira (c : TGLExt.TGLCoupling) (φ : CNF n)
    (v : (Fin n → Bool) → ℝ) : (Fin n → Bool) → ℝ :=
  fun x => TresDobras.peso φ (passo c) (atoDaFronteira n c) x * v x
```

**theorem** `Fronteira418.OperadorDaFronteira.o_operador_fixa_os_nomes` (proof elided · prova elidida)

> O operador da fronteira fixa todo Nome.

```lean
theorem o_operador_fixa_os_nomes (c : TGLExt.TGLCoupling) (φ : CNF n) (v : (Fin n → Bool) → ℝ)
    (x : Fin n → Bool) (h : custoCNF φ x = 0) : operadorDaFronteira c φ v x = v x := …
```

**theorem** `Fronteira418.OperadorDaFronteira.a_leitura_do_operador` (proof elided · prova elidida)

> A leitura do operador da fronteira (a soma dos pesos que ele deixa) é o feixe no ato da fronteira.

```lean
theorem a_leitura_do_operador (c : TGLExt.TGLCoupling) (φ : CNF n) :
    ∑ x, operadorDaFronteira c φ (fun _ => 1) x = feixe φ (passo c) (atoDaFronteira n c) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_operador_da_fronteira` (proof elided · prova elidida)

> ★★ **O OPERADOR DA FRONTEIRA.** Em toda fórmula ele separa os dois zeros, a parte inteira da leitura
> dele é o número de Nomes, e ele fixa todo Nome; antes dele nenhum ato tem o referencial; e ele é o
> ômega de toda queda que parte de um ato com o referencial.

```lean
theorem o_operador_da_fronteira (c : TGLExt.TGLCoupling) :
    (∀ φ : CNF n,
        (1 ≤ ∑ x, operadorDaFronteira c φ (fun _ => 1) x ↔ SAT φ) ∧
        ⌊∑ x, operadorDaFronteira c φ (fun _ => 1) x⌋₊ = nomes φ ∧
        (∀ (v : (Fin n → Bool) → ℝ) (x : Fin n → Bool), custoCNF φ x = 0 →
          operadorDaFronteira c φ v x = v x)) ∧
      (∀ k < atoDaFronteira n c, ¬ Referencial n (passo c) k) ∧
      (∀ (K : ℕ) (hK : Referencial n (passo c) K), omegaDaQueda n c K hK = atoDaFronteira n c) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_ato_da_fronteira_e_linear` (proof elided · prova elidida)

> ★ O ato da fronteira vem no máximo em `⌈(n + 1)·ln 2 / betatgl⌉` atos.

```lean
theorem o_ato_da_fronteira_e_linear (c : TGLExt.TGLCoupling) :
    atoDaFronteira n c ≤ atosDaEntropia n c := …
```

**theorem** `Fronteira418.OperadorDaFronteira.a_entropia_nao_se_dispensa` (proof elided · prova elidida)

> ★ A entropia não se dispensa: `n·ln 2 < atoDaFronteira·(−ln(1 − betatgl))`.

```lean
theorem a_entropia_nao_se_dispensa (c : TGLExt.TGLCoupling) :
    (n : ℝ) * Real.log 2 < (atoDaFronteira n c : ℝ) * (-Real.log (passo c)) := …
```

**def** `Fronteira418.OperadorDaFronteira.legendre`

> A transformada de Legendre (Fenchel) de `L` no momento `p`: o supremo de `p·v − L v`.

```lean
noncomputable def legendre (L : ℝ → ℝ) (p : ℝ) : EReal :=
  ⨆ v : ℝ, ((p * v - L v : ℝ) : EReal)
```

**def** `Fronteira418.OperadorDaFronteira.duplaLegendre`

> A dupla transformada, de volta à velocidade `v`.

```lean
noncomputable def duplaLegendre (L : ℝ → ℝ) (v : ℝ) : EReal :=
  ⨆ p : ℝ, ((p * v : ℝ) : EReal) - legendre L p
```

**def** `Fronteira418.OperadorDaFronteira.Eixo`

> O eixo em `v`: um momento `p` cuja reta apoia `L` em `v` (o conjugado).

```lean
def Eixo (L : ℝ → ℝ) (v p : ℝ) : Prop :=
  ∀ w : ℝ, L v + p * (w - v) ≤ L w
```

**theorem** `Fronteira418.OperadorDaFronteira.a_dupla_legendre_nada_acrescenta` (proof elided · prova elidida)

> ★ **A DUPLA LEGENDRE NADA ACRESCENTA.** Para toda `L`, `L** ≤ L`.

```lean
theorem a_dupla_legendre_nada_acrescenta (L : ℝ → ℝ) (v : ℝ) : duplaLegendre L v ≤ L v := …
```

**theorem** `Fronteira418.OperadorDaFronteira.com_o_eixo_nada_se_perde` (proof elided · prova elidida)

> ★ **COM O EIXO NADA SE PERDE.** Onde há eixo, `L** = L`.

```lean
theorem com_o_eixo_nada_se_perde (L : ℝ → ℝ) (v p : ℝ) (h : Eixo L v p) :
    duplaLegendre L v = L v := …
```

**theorem** `Fronteira418.OperadorDaFronteira.se_a_dupla_subtrai_nao_ha_eixo` (proof elided · prova elidida)

> ★ Se a dupla Legendre subtrai em `v`, ali não há eixo.

```lean
theorem se_a_dupla_subtrai_nao_ha_eixo (L : ℝ → ℝ) (v : ℝ) (h : duplaLegendre L v < L v) (p : ℝ) :
    ¬ Eixo L v p := …
```

**def** `Fronteira418.OperadorDaFronteira.pocoDuplo`

> O poço de dois zeros: `L(v) = (v² − 1)²`, zeros em `v = 1` e `v = −1`, barreira `L 0 = 1`.

```lean
def pocoDuplo (v : ℝ) : ℝ := (v ^ 2 - 1) ^ 2
```

**theorem** `Fronteira418.OperadorDaFronteira.os_dois_zeros_e_a_barreira` (proof elided · prova elidida)

```lean
theorem os_dois_zeros_e_a_barreira : pocoDuplo 1 = 0 ∧ pocoDuplo (-1) = 0 ∧ pocoDuplo 0 = 1 := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_poco_nao_e_negativo` (proof elided · prova elidida)

```lean
theorem o_poco_nao_e_negativo (v : ℝ) : 0 ≤ pocoDuplo v := …
```

**theorem** `Fronteira418.OperadorDaFronteira.nos_dois_zeros_ha_eixo` (proof elided · prova elidida)

> ★ Nos dois zeros há eixo (o momento zero).

```lean
theorem nos_dois_zeros_ha_eixo : Eixo pocoDuplo 1 0 ∧ Eixo pocoDuplo (-1) 0 := …
```

**theorem** `Fronteira418.OperadorDaFronteira.a_transformada_do_poco_no_zero` (proof elided · prova elidida)

> A transformada do poço no momento zero não passa de zero.

```lean
theorem a_transformada_do_poco_no_zero : legendre pocoDuplo 0 ≤ ((0 : ℝ) : EReal) := …
```

**theorem** `Fronteira418.OperadorDaFronteira.a_dupla_do_poco_nao_e_negativa` (proof elided · prova elidida)

> A dupla do poço não é negativa.

```lean
theorem a_dupla_do_poco_nao_e_negativa (w : ℝ) : (0 : EReal) ≤ duplaLegendre pocoDuplo w := …
```

**theorem** `Fronteira418.OperadorDaFronteira.a_dupla_legendre_funde_os_dois_zeros` (proof elided · prova elidida)

> ★★ **A DUPLA LEGENDRE FUNDE OS DOIS ZEROS.** Em todo `[−1, 1]`, barreira inclusa, `L** = 0`:
> os dois zeros viram um só chão.

```lean
theorem a_dupla_legendre_funde_os_dois_zeros (v : ℝ) (h1 : -1 ≤ v) (h2 : v ≤ 1) :
    duplaLegendre pocoDuplo v = 0 := …
```

**theorem** `Fronteira418.OperadorDaFronteira.no_chao_fundido_todo_ponto_e_minimo` (proof elided · prova elidida)

> ★ No chão fundido todo ponto é mínimo da dupla: sem o eixo, o estado flutua.

```lean
theorem no_chao_fundido_todo_ponto_e_minimo (v : ℝ) (h1 : -1 ≤ v) (h2 : v ≤ 1) (w : ℝ) :
    duplaLegendre pocoDuplo v ≤ duplaLegendre pocoDuplo w := …
```

**theorem** `Fronteira418.OperadorDaFronteira.na_barreira_nao_ha_eixo` (proof elided · prova elidida)

> ★ Na barreira entre os dois zeros não há eixo.

```lean
theorem na_barreira_nao_ha_eixo (p : ℝ) : ¬ Eixo pocoDuplo 0 p := …
```

**theorem** `Fronteira418.OperadorDaFronteira.ler_a_lagrangiana_e_a_dupla_devolve_a_barreira` (proof elided · prova elidida)

> ★ **LER A LAGRANGIANA E A DUPLA DEVOLVE A BARREIRA.** `L(0) − L**(0) = 1`: a diferença entre a
> Lagrangiana e a dupla transformada é a barreira inteira, que distingue os dois zeros.

```lean
theorem ler_a_lagrangiana_e_a_dupla_devolve_a_barreira :
    ((pocoDuplo 0 : ℝ) : EReal) - duplaLegendre pocoDuplo 0 = 1 := …
```

**theorem** `Fronteira418.OperadorDaFronteira.o_operador_da_fronteira_na_fita_e_a_fronteira` (proof elided · prova elidida)

> ★★ **O OPERADOR DA FRONTEIRA NA FITA É A FRONTEIRA.** Aplicar o operador da fronteira na máquina de
> fita, com relógio polinomial e recebendo só a fórmula, é exatamente `AFronteira`.

```lean
theorem o_operador_da_fronteira_na_fita_e_a_fronteira :
    (∃ σ : List (List (ℕ × Bool)) → Bool, (∀ f, σ f = true ↔ satisfazivel f) ∧
      ∃ h : Turing.TM2ComputableInTime codificaSoFormula codificaSaida σ,
        RelogioPolinomial h.time) ↔ AFronteira := …
```

### `TGLExt.ABaseDaConvergencia` · v421 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ABaseDaConvergencia.lean)

> # A base da convergência sem esconderijo
>
> Sobre `OAtratorSemEsconderijo` (`lind`, `NoComutante`), em matrizes de índice finito.
>
> * `normaHS X = ∑ p q, |X p q|²`, o quadrado da norma de Hilbert–Schmidt:
>   `normaHS X = tr(X · Xᴴ) = tr(Xᴴ · X)`, `normaHS X = 0 ↔ X = 0` e `|X p q|² ≤ normaHS X`.
> * `comutadorL H`: o mapa linear `X ↦ H * X − X * H`.
> * `SemEsconderijo H L`: toda matriz que comuta com `H`, com os saltos e com os adjuntos dos
>   saltos é múltipla de `1`.
> * `Solucao H L σ`: `σ' = lind H L σ` em `[0, ∞)`, entrada a entrada.
> * ★ `a_imagem_linear_deriva`: se `σ` tem derivada `D` em `s`, entrada a entrada, então `A ∘ σ`
>   tem derivada `A D`, para todo mapa linear `A` das matrizes nas matrizes.
> * ★ `a_norma_acompanha_as_entradas`, `o_traco_acompanha_as_entradas`: `normaHS` e o traço são
>   contínuos para a convergência entrada a entrada.
> * ★★ `as_solucoes_acompanham_os_inicios`: se os valores iniciais de uma família de soluções de
>   `σ' = G σ` em `[0, ∞)` tendem ao valor inicial de uma solução `z`, então em cada tempo `s ≥ 0`
>   a família tende a `z s`: `dist (x s) (z s) ≤ dist (x 0) (z 0) · e^{‖G‖ s}`
>   [KNOWN: Grönwall 1919].
>
> Sem sorry, sem axiom.

**def** `TGLExt.ABaseDaConvergencia.normaHS`

> O quadrado da norma de Hilbert–Schmidt: `∑ p q, |X p q|²`.

```lean
noncomputable def normaHS (X : Matrix ι ι ℂ) : ℝ := ∑ p, ∑ q, Complex.normSq (X p q)
```

**theorem** `TGLExt.ABaseDaConvergencia.normaHS_nonneg` (proof elided · prova elidida)

```lean
theorem normaHS_nonneg (X : Matrix ι ι ℂ) : 0 ≤ normaHS X := …
```

**theorem** `TGLExt.ABaseDaConvergencia.a_entrada_e_menor_que_a_norma` (proof elided · prova elidida)

> Cada entrada é dominada pela norma: `|X p q|² ≤ normaHS X`.

```lean
theorem a_entrada_e_menor_que_a_norma (X : Matrix ι ι ℂ) (p q : ι) :
    Complex.normSq (X p q) ≤ normaHS X := …
```

**theorem** `TGLExt.ABaseDaConvergencia.normaHS_eq_zero` (proof elided · prova elidida)

> `normaHS X = 0` exatamente quando `X = 0`.

```lean
theorem normaHS_eq_zero (X : Matrix ι ι ℂ) : normaHS X = 0 ↔ X = 0 := …
```

**theorem** `TGLExt.ABaseDaConvergencia.normaHS_eq_traco` (proof elided · prova elidida)

> `normaHS X = tr(X · Xᴴ)`.

```lean
theorem normaHS_eq_traco (X : Matrix ι ι ℂ) : ((normaHS X : ℝ) : ℂ) = trace (X * Xᴴ) := …
```

**theorem** `TGLExt.ABaseDaConvergencia.normaHS_eq_traco_adjunto` (proof elided · prova elidida)

> `normaHS X = tr(Xᴴ · X)`.

```lean
theorem normaHS_eq_traco_adjunto (X : Matrix ι ι ℂ) :
    ((normaHS X : ℝ) : ℂ) = trace (Xᴴ * X) := …
```

**def** `TGLExt.ABaseDaConvergencia.comutadorL`

> O comutador com `H` como mapa linear: `X ↦ H * X − X * H`.

```lean
noncomputable def comutadorL (H : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun X := H * X - X * H
  map_add' X Y := by
    simp only [Matrix.mul_add, Matrix.add_mul]
    abel
  map_smul' c X := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply, smul_sub]
```

**theorem** `TGLExt.ABaseDaConvergencia.comutadorL_apply` (proof elided · prova elidida)

```lean
theorem comutadorL_apply (H X : Matrix ι ι ℂ) : comutadorL H X = H * X - X * H := …
```

**theorem** `TGLExt.ABaseDaConvergencia.a_norma_acompanha_as_entradas` (proof elided · prova elidida)

> `normaHS` é contínua para a convergência entrada a entrada.

```lean
theorem a_norma_acompanha_as_entradas {α : Type*} (l : Filter α) (x : α → Matrix ι ι ℂ)
    (Z : Matrix ι ι ℂ) (h : ∀ p q, Tendsto (fun a => x a p q) l (𝓝 (Z p q))) :
    Tendsto (fun a => normaHS (x a)) l (𝓝 (normaHS Z)) := …
```

**theorem** `TGLExt.ABaseDaConvergencia.o_traco_acompanha_as_entradas` (proof elided · prova elidida)

> O traço é contínuo para a convergência entrada a entrada.

```lean
theorem o_traco_acompanha_as_entradas {α : Type*} (l : Filter α) (x : α → Matrix ι ι ℂ)
    (Z : Matrix ι ι ℂ) (h : ∀ p q, Tendsto (fun a => x a p q) l (𝓝 (Z p q))) :
    Tendsto (fun a => trace (x a)) l (𝓝 (trace Z)) := …
```

**def** `TGLExt.ABaseDaConvergencia.continuoDe`

> Um mapa linear das matrizes nas matrizes, visto como linear contínuo sobre `ℝ` em
>     `ι → ι → ℂ` (norma do máximo das entradas).

```lean
noncomputable def continuoDe (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) :
    (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ) :=
  (LinearMap.toContinuousLinearMap (G : (ι → ι → ℂ) →ₗ[ℂ] (ι → ι → ℂ))).restrictScalars ℝ
```

**theorem** `TGLExt.ABaseDaConvergencia.continuoDe_apply` (proof elided · prova elidida)

```lean
theorem continuoDe_apply (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) (X : ι → ι → ℂ) :
    continuoDe G X = G X := …
```

**theorem** `TGLExt.ABaseDaConvergencia.a_derivada_e_entrada_a_entrada` (proof elided · prova elidida)

> A derivada de uma função com valores em `ι → ι → ℂ` é a derivada entrada a entrada.

```lean
theorem a_derivada_e_entrada_a_entrada (x : ℝ → ι → ι → ℂ) (D : ι → ι → ℂ) (s : ℝ) :
    HasDerivAt x D s ↔ ∀ p q, HasDerivAt (fun r => x r p q) (D p q) s := …
```

**theorem** `TGLExt.ABaseDaConvergencia.o_limite_e_entrada_a_entrada` (proof elided · prova elidida)

> A convergência em `ι → ι → ℂ` é a convergência entrada a entrada.

```lean
theorem o_limite_e_entrada_a_entrada {α : Type*} (l : Filter α) (x : α → ι → ι → ℂ)
    (Z : ι → ι → ℂ) :
    Tendsto x l (𝓝 Z) ↔ ∀ p q, Tendsto (fun a => x a p q) l (𝓝 (Z p q)) := …
```

**theorem** `TGLExt.ABaseDaConvergencia.a_imagem_linear_deriva` (proof elided · prova elidida)

> ★ A IMAGEM LINEAR DERIVA: se `x` tem derivada `D` em `s`, entrada a entrada, então
>     `r ↦ A (x r)` tem derivada `A D` em `s`, entrada a entrada.

```lean
theorem a_imagem_linear_deriva (A : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (x : ℝ → Matrix ι ι ℂ) (D : Matrix ι ι ℂ) (s : ℝ)
    (hx : ∀ p q, HasDerivAt (fun r => x r p q) (D p q) s) (p q : ι) :
    HasDerivAt (fun r => A (x r) p q) (A D p q) s := …
```

**theorem** `TGLExt.ABaseDaConvergencia.distancia_no_espaco_normado` (proof elided · prova elidida)

> A distância entre duas soluções de `x' = A x` é controlada pela distância inicial.

```lean
private theorem distancia_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (A : E →L[ℝ] E) (x y : ℝ → E)
    (hx : ∀ s, 0 ≤ s → HasDerivAt x (A (x s)) s)
    (hy : ∀ s, 0 ≤ s → HasDerivAt y (A (y s)) s) (t : ℝ) (ht : 0 ≤ t) :
    dist (x t) (y t) ≤ dist (x 0) (y 0) * Real.exp (‖A‖₊ * t) := …
```

**theorem** `TGLExt.ABaseDaConvergencia.acompanham_no_espaco_normado` (proof elided · prova elidida)

> Num espaço normado: se os valores iniciais tendem ao de `z`, os valores em `s` tendem a
>     `z s`.

```lean
private theorem acompanham_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {α : Type*} (l : Filter α) (A : E →L[ℝ] E) (x : α → ℝ → E) (z : ℝ → E)
    (hx : ∀ a s, 0 ≤ s → HasDerivAt (x a) (A (x a s)) s)
    (hz : ∀ s, 0 ≤ s → HasDerivAt z (A (z s)) s)
    (h0 : Tendsto (fun a => x a 0) l (𝓝 (z 0))) (s : ℝ) (hs : 0 ≤ s) :
    Tendsto (fun a => x a s) l (𝓝 (z s)) := …
```

**theorem** `TGLExt.ABaseDaConvergencia.as_solucoes_acompanham_os_inicios` (proof elided · prova elidida)

> ★★ AS SOLUÇÕES ACOMPANHAM OS INÍCIOS: se os valores iniciais de uma família de soluções
>     de `σ' = G σ` em `[0, ∞)` tendem, entrada a entrada, ao valor inicial da solução `z`,
>     então em cada tempo `s ≥ 0` a família tende a `z s`, entrada a entrada.

```lean
theorem as_solucoes_acompanham_os_inicios {α : Type*} (l : Filter α)
    (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) (x : α → ℝ → Matrix ι ι ℂ) (z : ℝ → Matrix ι ι ℂ)
    (hx : ∀ a s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => x a r p q) (G (x a s) p q) s)
    (hz : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => z r p q) (G (z s) p q) s)
    (h0 : ∀ p q, Tendsto (fun a => x a 0 p q) l (𝓝 (z 0 p q)))
    (s : ℝ) (hs : 0 ≤ s) (p q : ι) :
    Tendsto (fun a => x a s p q) l (𝓝 (z s p q)) := …
```

**def** `TGLExt.ABaseDaConvergencia.SemEsconderijo`

> Sem esconderijo: o comutante de `H`, dos saltos e dos adjuntos dos saltos é `ℂ · 1`.

```lean
def SemEsconderijo (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) : Prop :=
  ∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • (1 : Matrix ι ι ℂ)
```

**def** `TGLExt.ABaseDaConvergencia.Solucao`

> `σ` resolve a equação mestra `σ' = lind H L σ` em `[0, ∞)`, entrada a entrada.

```lean
def Solucao (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (σ : ℝ → Matrix ι ι ℂ) : Prop :=
  ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s
```

### `TGLExt.ABaseDeHorn` · v421 · 38 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ABaseDeHorn.lean)

> # A propagação da unidade decide Horn na fórmula crua
>
> Na fórmula crua da fita (`FormulaCrua`, `SATcru`, `decideSAT`, `codificaSoFormula`):
>
> * `EHorn f`: toda cláusula tem no máximo um lado positivo, contado com repetição.
> * `fixa i f`: saem as cláusulas que têm o lado `(i, true)`; das outras sai o lado `(i, false)`.
> * `propaga f`: fixa a primeira unidade positiva `[(i, true)]`, se houver.
> * `decideHornCom n f = !(temVazia (propaga^[n] f))` e `decideHorn f = decideHornCom |f| f`.
>
> Prova-se:
>
> * `satcru_fixa`: com `[(i, true)] ∈ f`, `SATcru (fixa i f) ↔ SATcru f`.
> * `fixa_length_lt`: com `[(i, true)] ∈ f`, `|fixa i f| < |f|`.
> * `sem_unidade_depois_dos_passos`: `unidade (propaga^[n] f) = none` para todo `n ≥ |f|`.
> * `horn_sem_unidade_e_sem_vazia_tem_nome`: em Horn, sem unidade positiva e sem cláusula vazia, a
>   leitura que põe todas as letras em falso satisfaz a fórmula.
> * ★ `a_propagacao_decide_horn`: `EHorn f → |f| ≤ n → decideHornCom n f = decideSAT f`.
> * `o_passo_nao_alonga_a_fita`: `|codificaSoFormula (propaga f)| ≤ |codificaSoFormula f|`.
> * `eHornBit f = true ↔ EHorn f`.
>
> A propagação da unidade decide as fórmulas de Horn [KNOWN: Dowling e Gallier, 1984]. Este módulo é
> da função: não constrói máquina de fita. `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.ABaseDeHorn.positivos`

> [DEF] Os lados positivos de uma cláusula, com repetição.

```lean
def positivos (C : List (ℕ × Bool)) : List (ℕ × Bool) := C.filter (fun p => p.2)
```

**def** `TGLExt.ABaseDeHorn.EHorn`

> [DEF] A classe de Horn: toda cláusula tem no máximo um lado positivo.

```lean
def EHorn (f : FormulaCrua) : Prop := ∀ C ∈ f, (positivos C).length ≤ 1
```

**def** `TGLExt.ABaseDeHorn.eHornBit`

> [DEF] O bit da classe de Horn.

```lean
def eHornBit (f : FormulaCrua) : Bool := f.all (fun C => decide ((positivos C).length ≤ 1))
```

**theorem** `TGLExt.ABaseDeHorn.eHornBit_eq_true` (proof elided · prova elidida)

> `eHornBit f = true` exatamente quando `EHorn f`.

```lean
theorem eHornBit_eq_true (f : FormulaCrua) : eHornBit f = true ↔ EHorn f := …
```

**def** `TGLExt.ABaseDeHorn.unidadeDe`

> [DEF] A letra de uma unidade positiva: `[(i, true)] ↦ some i`; toda outra cláusula `↦ none`.

```lean
def unidadeDe : List (ℕ × Bool) → Option ℕ
  | [(i, true)] => some i
  | _ => none
```

**theorem** `TGLExt.ABaseDeHorn.unidadeDe_eq_some` (proof elided · prova elidida)

> `unidadeDe C = some i` exatamente quando `C = [(i, true)]`.

```lean
theorem unidadeDe_eq_some {C : List (ℕ × Bool)} {i : ℕ} :
    unidadeDe C = some i ↔ C = [(i, true)] := …
```

**def** `TGLExt.ABaseDeHorn.unidade`

> [DEF] A letra da primeira unidade positiva da fórmula.

```lean
def unidade (f : FormulaCrua) : Option ℕ := f.findSome? unidadeDe
```

**def** `TGLExt.ABaseDeHorn.fixa`

> [DEF] Fixa a letra `i` em verdadeiro: saem as cláusulas que têm `(i, true)`; das outras sai o
>     lado `(i, false)`.

```lean
def fixa (i : ℕ) (f : FormulaCrua) : FormulaCrua :=
  (f.filter (fun C => decide ((i, true) ∉ C))).map
    (fun C => C.filter (fun p => decide (p ≠ (i, false))))
```

**def** `TGLExt.ABaseDeHorn.propaga`

> [DEF] Um passo da propagação: fixa a primeira unidade positiva, se houver.

```lean
def propaga (f : FormulaCrua) : FormulaCrua :=
  match unidade f with
  | none => f
  | some i => fixa i f
```

**def** `TGLExt.ABaseDeHorn.temVazia`

> [DEF] A fórmula tem cláusula vazia.

```lean
def temVazia (f : FormulaCrua) : Bool := f.any (fun C => C.isEmpty)
```

**def** `TGLExt.ABaseDeHorn.decideHornCom`

> [DEF] O decisor de Horn com `n` passos.

```lean
def decideHornCom (n : ℕ) (f : FormulaCrua) : Bool := !(temVazia (propaga^[n] f))
```

**def** `TGLExt.ABaseDeHorn.decideHorn`

> [DEF] O decisor de Horn: um passo por cláusula.

```lean
def decideHorn (f : FormulaCrua) : Bool := decideHornCom f.length f
```

**theorem** `TGLExt.ABaseDeHorn.unidade_esta_na_formula` (proof elided · prova elidida)

> A unidade lida está na fórmula.

```lean
theorem unidade_esta_na_formula {f : FormulaCrua} {i : ℕ} (h : unidade f = some i) :
    [(i, true)] ∈ f := …
```

**theorem** `TGLExt.ABaseDeHorn.sem_unidade` (proof elided · prova elidida)

> Sem unidade lida, nenhuma cláusula é unidade positiva.

```lean
theorem sem_unidade {f : FormulaCrua} (h : unidade f = none) (C : List (ℕ × Bool)) (hC : C ∈ f)
    (i : ℕ) : C ≠ [(i, true)] := …
```

**theorem** `TGLExt.ABaseDeHorn.satcru_fixa` (proof elided · prova elidida)

> Com a unidade `[(i, true)]` na fórmula, fixar `i` não muda a satisfatibilidade crua.

```lean
theorem satcru_fixa {f : FormulaCrua} {i : ℕ} (h : [(i, true)] ∈ f) :
    SATcru (fixa i f) ↔ SATcru f := …
```

**theorem** `TGLExt.ABaseDeHorn.fixa_length_lt` (proof elided · prova elidida)

> Com a unidade `[(i, true)]` na fórmula, fixar `i` tira pelo menos uma cláusula.

```lean
theorem fixa_length_lt {f : FormulaCrua} {i : ℕ} (h : [(i, true)] ∈ f) :
    (fixa i f).length < f.length := …
```

**theorem** `TGLExt.ABaseDeHorn.fixa_length_le` (proof elided · prova elidida)

> Fixar nunca aumenta o número de cláusulas.

```lean
theorem fixa_length_le (i : ℕ) (f : FormulaCrua) : (fixa i f).length ≤ f.length := …
```

**theorem** `TGLExt.ABaseDeHorn.eHorn_fixa` (proof elided · prova elidida)

> Fixar preserva a classe de Horn.

```lean
theorem eHorn_fixa {f : FormulaCrua} (h : EHorn f) (i : ℕ) : EHorn (fixa i f) := …
```

**theorem** `TGLExt.ABaseDeHorn.temVazia_fixa` (proof elided · prova elidida)

> Fixar preserva a cláusula vazia: `temVazia (fixa i f) = true` se `temVazia f = true`.

```lean
theorem temVazia_fixa {f : FormulaCrua} (i : ℕ) (h : temVazia f = true) :
    temVazia (fixa i f) = true := …
```

**theorem** `TGLExt.ABaseDeHorn.satcru_propaga` (proof elided · prova elidida)

> O passo não muda a satisfatibilidade crua.

```lean
theorem satcru_propaga (f : FormulaCrua) : SATcru (propaga f) ↔ SATcru f := …
```

**theorem** `TGLExt.ABaseDeHorn.eHorn_propaga` (proof elided · prova elidida)

> O passo preserva a classe de Horn.

```lean
theorem eHorn_propaga {f : FormulaCrua} (h : EHorn f) : EHorn (propaga f) := …
```

**theorem** `TGLExt.ABaseDeHorn.propaga_sem_unidade` (proof elided · prova elidida)

> Sem unidade, o passo é a identidade.

```lean
theorem propaga_sem_unidade {f : FormulaCrua} (h : unidade f = none) : propaga f = f := …
```

**theorem** `TGLExt.ABaseDeHorn.propaga_length_lt` (proof elided · prova elidida)

> Com unidade, o passo tira pelo menos uma cláusula.

```lean
theorem propaga_length_lt {f : FormulaCrua} (h : unidade f ≠ none) :
    (propaga f).length < f.length := …
```

**theorem** `TGLExt.ABaseDeHorn.propaga_length_le` (proof elided · prova elidida)

> O passo nunca aumenta o número de cláusulas.

```lean
theorem propaga_length_le (f : FormulaCrua) : (propaga f).length ≤ f.length := …
```

**theorem** `TGLExt.ABaseDeHorn.satcru_passos` (proof elided · prova elidida)

> Os passos não mudam a satisfatibilidade crua.

```lean
theorem satcru_passos (n : ℕ) (f : FormulaCrua) : SATcru (propaga^[n] f) ↔ SATcru f := …
```

**theorem** `TGLExt.ABaseDeHorn.eHorn_passos` (proof elided · prova elidida)

> Os passos preservam a classe de Horn.

```lean
theorem eHorn_passos (n : ℕ) {f : FormulaCrua} (h : EHorn f) : EHorn (propaga^[n] f) := …
```

**theorem** `TGLExt.ABaseDeHorn.sem_unidade_depois_dos_passos` (proof elided · prova elidida)

> ★ Depois de `n ≥ |f|` passos não há unidade positiva.

```lean
theorem sem_unidade_depois_dos_passos (n : ℕ) (f : FormulaCrua) (hn : f.length ≤ n) :
    unidade (propaga^[n] f) = none := …
```

**theorem** `TGLExt.ABaseDeHorn.com_vazia_nao_tem_nome` (proof elided · prova elidida)

> Com cláusula vazia, a fórmula não é satisfazível.

```lean
theorem com_vazia_nao_tem_nome {f : FormulaCrua} (h : temVazia f = true) : ¬ SATcru f := …
```

**theorem** `TGLExt.ABaseDeHorn.horn_sem_unidade_e_sem_vazia_tem_nome` (proof elided · prova elidida)

> ★ Em Horn, sem unidade positiva e sem cláusula vazia, a leitura de todas as letras em falso
>     satisfaz a fórmula.

```lean
theorem horn_sem_unidade_e_sem_vazia_tem_nome {f : FormulaCrua} (hH : EHorn f)
    (hu : unidade f = none) (hv : temVazia f = false) : SATcru f := …
```

**theorem** `TGLExt.ABaseDeHorn.decideSAT_eq_true_iff` (proof elided · prova elidida)

> O bit SAT é verdadeiro exatamente quando a fórmula é cruamente satisfazível.

```lean
theorem decideSAT_eq_true_iff (f : FormulaCrua) : decideSAT f = true ↔ SATcru f := …
```

**theorem** `TGLExt.ABaseDeHorn.a_propagacao_decide_horn` (proof elided · prova elidida)

> ★★ A PROPAGAÇÃO DECIDE HORN: em toda fórmula de Horn, com `n ≥ |f|` passos, o decisor escreve
>     o bit SAT.

```lean
theorem a_propagacao_decide_horn {f : FormulaCrua} (hH : EHorn f) {n : ℕ} (hn : f.length ≤ n) :
    decideHornCom n f = decideSAT f := …
```

**theorem** `TGLExt.ABaseDeHorn.decideHorn_eq_decideSAT` (proof elided · prova elidida)

> Em toda fórmula de Horn, `decideHorn f = decideSAT f`.

```lean
theorem decideHorn_eq_decideSAT {f : FormulaCrua} (hH : EHorn f) : decideHorn f = decideSAT f := …
```

**theorem** `TGLExt.ABaseDeHorn.fixa_flatten_sublist` (proof elided · prova elidida)

> Os lados de `fixa i f`, em ordem, são sublista dos lados de `f`.

```lean
theorem fixa_flatten_sublist (i : ℕ) (f : FormulaCrua) :
    (fixa i f).flatten.Sublist f.flatten := …
```

**theorem** `TGLExt.ABaseDeHorn.comprimento_da_fita` (proof elided · prova elidida)

> O comprimento da fita da fórmula.

```lean
theorem comprimento_da_fita (f : FormulaCrua) :
    (codificaSoFormula f).length =
      (f.flatten.map Prod.fst).sum + f.flatten.length + f.length + 2 := …
```

**theorem** `TGLExt.ABaseDeHorn.fita_da_formula` (proof elided · prova elidida)

> A fita da fórmula: as cláusulas, `fimF` e `sep`.

```lean
theorem fita_da_formula (f : FormulaCrua) :
    codificaSoFormula f = f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep] := …
```

**theorem** `TGLExt.ABaseDeHorn.clausulas_cabem_na_fita` (proof elided · prova elidida)

> As cláusulas cabem na fita: `|f| ≤ |codificaSoFormula f|`.

```lean
theorem clausulas_cabem_na_fita (f : FormulaCrua) : f.length ≤ (codificaSoFormula f).length := …
```

**theorem** `TGLExt.ABaseDeHorn.fixa_nao_alonga_a_fita` (proof elided · prova elidida)

> Fixar não alonga a fita.

```lean
theorem fixa_nao_alonga_a_fita (i : ℕ) (f : FormulaCrua) :
    (codificaSoFormula (fixa i f)).length ≤ (codificaSoFormula f).length := …
```

**theorem** `TGLExt.ABaseDeHorn.o_passo_nao_alonga_a_fita` (proof elided · prova elidida)

> ★ O passo não alonga a fita: `|codificaSoFormula (propaga f)| ≤ |codificaSoFormula f|`.

```lean
theorem o_passo_nao_alonga_a_fita (f : FormulaCrua) :
    (codificaSoFormula (propaga f)).length ≤ (codificaSoFormula f).length := …
```

### `TGLExt.ABettiDoToro` · v421 · 33 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ABettiDoToro.lean)

> # O segundo número de Betti do toro: β₂ = 1
>
> A Mathlib tem a homologia singular definida, mas não a calcula para o toro. Aqui se monta o
> complexo de cadeias cúbico do toro discreto `ℤ/n × ℤ/n` (n² vértices, 2n² arestas, n² quadrados),
> com coeficientes em ℚ, e se calcula.
>
> * 2-cadeias: um coeficiente por quadrado `(i, j)` (cantos `(i,j)`, `(i+1,j)`, `(i+1,j+1)`, `(i,j+1)`).
> * 1-cadeias: arestas horizontais `h(i,j)` de `(i,j)` a `(i+1,j)` e verticais `v(i,j)` de `(i,j)` a
>   `(i,j+1)`.
> * `∂₂(quadrado) = h(i,j) + v(i+1,j) − h(i,j+1) − v(i,j)`; `∂₁(aresta) = fim − início`.
>
> ## O que se prova
>
> * `o_bordo_do_bordo_e_zero`: `∂₁ ∘ ∂₂ = 0` (é um complexo).
> * ★★★ `os_ciclos_de_dimensao_dois`: `∂₂ c = 0 ⇔ c é constante`.
> * ★★★★ `betti_dois_do_toro`: `dim ker ∂₂ = 1`. Como não há 3-células, `H₂ = ker ∂₂`, e β₂ = 1.
> * ★★★ `os_dois_lacos_sao_independentes`: os dois laços (a volta horizontal e a vertical) são ciclos,
>   e nenhuma combinação não nula deles é bordo: β₁ ≥ 2.
>
> * ★★★ `a_imagem_do_bordo_um`: a imagem de ∂₁ são as 0-cadeias de soma zero (o toro é conexo).
> * ★★★★ `os_numeros_de_betti_do_toro`: β₀ = 1, β₁ = 2 e β₂ = 1 exatos, pelos postos de ∂₁ e ∂₂
>   (n² − 1 cada) e pelo teorema do posto; a característica de Euler é 1 − 2 + 1 = 0 = V − A + F.
>
> ## Parede
>
> A invariância por subdivisão (que os números não dependem de n nem da triangulação) não está
> tipada: é o teorema de invariância da homologia, fora da Mathlib para este caso. Aqui os números
> valem para todo n ≥ 1, o que é a forma discreta dessa invariância.

**abbrev** `TGLExt.ABettiDoToro.Vert`

> Os vértices (e os quadrados, pelo canto inferior esquerdo) do toro discreto.

```lean
abbrev Vert : Type := ZMod n × ZMod n
```

**def** `TGLExt.ABettiDoToro.bordo2`

> O bordo das 2-cadeias: `(coeficiente das horizontais, coeficiente das verticais)`.

```lean
def bordo2 : (Vert n → ℚ) →ₗ[ℚ] (Vert n → ℚ) × (Vert n → ℚ) where
  toFun c := (fun p => c p - c (p.1, p.2 - 1), fun p => c (p.1 - 1, p.2) - c p)
  map_add' c d := by
    refine Prod.ext (funext fun p => ?_) (funext fun p => ?_)
    · simp only [Prod.fst_add, Pi.add_apply]
      ring
    · simp only [Prod.snd_add, Pi.add_apply]
      ring
  map_smul' r c := by
    refine Prod.ext (funext fun p => ?_) (funext fun p => ?_)
    · simp only [Prod.smul_fst, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
      ring
    · simp only [Prod.smul_snd, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
      ring
```

**theorem** `TGLExt.ABettiDoToro.bordo2_fst` (proof elided · prova elidida)

```lean
theorem bordo2_fst (c : Vert n → ℚ) (p : Vert n) :
    (bordo2 n c).1 p = c p - c (p.1, p.2 - 1) := …
```

**theorem** `TGLExt.ABettiDoToro.bordo2_snd` (proof elided · prova elidida)

```lean
theorem bordo2_snd (c : Vert n → ℚ) (p : Vert n) :
    (bordo2 n c).2 p = c (p.1 - 1, p.2) - c p := …
```

**def** `TGLExt.ABettiDoToro.bordo1`

> O bordo das 1-cadeias: fim menos início.

```lean
def bordo1 (e : (Vert n → ℚ) × (Vert n → ℚ)) : Vert n → ℚ :=
  fun p => e.1 (p.1 - 1, p.2) - e.1 p + e.2 (p.1, p.2 - 1) - e.2 p
```

**theorem** `TGLExt.ABettiDoToro.o_bordo_do_bordo_e_zero` (proof elided · prova elidida)

> ★★ O BORDO DO BORDO É ZERO.

```lean
theorem o_bordo_do_bordo_e_zero (c : Vert n → ℚ) : bordo1 n (bordo2 n c) = 0 := …
```

**theorem** `TGLExt.ABettiDoToro.os_ciclos_de_dimensao_dois` (proof elided · prova elidida)

> ★★★ OS CICLOS DE DIMENSÃO DOIS são as cadeias constantes.

```lean
theorem os_ciclos_de_dimensao_dois (c : Vert n → ℚ) : bordo2 n c = 0 ↔ ∀ p, c p = c 0 := …
```

**def** `TGLExt.ABettiDoToro.fundamental`

> A 2-cadeia fundamental: todos os quadrados com coeficiente 1.

```lean
def fundamental : Vert n → ℚ := fun _ => 1
```

**theorem** `TGLExt.ABettiDoToro.o_nucleo_e_a_reta_fundamental` (proof elided · prova elidida)

```lean
theorem o_nucleo_e_a_reta_fundamental :
    LinearMap.ker (bordo2 n) = Submodule.span ℚ {fundamental n} := …
```

**theorem** `TGLExt.ABettiDoToro.betti_dois_do_toro` (proof elided · prova elidida)

> ★★★★ β₂ DO TORO É 1: o núcleo de `∂₂` (= `H₂`, sem 3-células) tem dimensão 1.

```lean
theorem betti_dois_do_toro : Module.finrank ℚ (LinearMap.ker (bordo2 n)) = 1 := …
```

**def** `TGLExt.ABettiDoToro.lacoA`

> A volta horizontal: as arestas horizontais da linha 0.

```lean
def lacoA : (Vert n → ℚ) × (Vert n → ℚ) := (fun p => if p.2 = 0 then 1 else 0, 0)
```

**def** `TGLExt.ABettiDoToro.lacoB`

> A volta vertical: as arestas verticais da coluna 0.

```lean
def lacoB : (Vert n → ℚ) × (Vert n → ℚ) := (0, fun p => if p.1 = 0 then 1 else 0)
```

**theorem** `TGLExt.ABettiDoToro.lacoA_e_ciclo` (proof elided · prova elidida)

```lean
theorem lacoA_e_ciclo : bordo1 n (lacoA n) = 0 := …
```

**theorem** `TGLExt.ABettiDoToro.lacoB_e_ciclo` (proof elided · prova elidida)

```lean
theorem lacoB_e_ciclo : bordo1 n (lacoB n) = 0 := …
```

**def** `TGLExt.ABettiDoToro.fluxoA`

> O fluxo pela coluna 0 (cociclo que lê a volta horizontal).

```lean
def fluxoA (e : (Vert n → ℚ) × (Vert n → ℚ)) : ℚ := ∑ j : ZMod n, e.1 (0, j)
```

**def** `TGLExt.ABettiDoToro.fluxoB`

> O fluxo pela linha 0 (cociclo que lê a volta vertical).

```lean
def fluxoB (e : (Vert n → ℚ) × (Vert n → ℚ)) : ℚ := ∑ i : ZMod n, e.2 (i, 0)
```

**theorem** `TGLExt.ABettiDoToro.fluxoA_do_bordo` (proof elided · prova elidida)

```lean
theorem fluxoA_do_bordo (c : Vert n → ℚ) : fluxoA n (bordo2 n c) = 0 := …
```

**theorem** `TGLExt.ABettiDoToro.fluxoB_do_bordo` (proof elided · prova elidida)

```lean
theorem fluxoB_do_bordo (c : Vert n → ℚ) : fluxoB n (bordo2 n c) = 0 := …
```

**theorem** `TGLExt.ABettiDoToro.os_dois_lacos_sao_independentes` (proof elided · prova elidida)

> ★★★ OS DOS LAÇOS SÃO INDEPENDENTES: `x·A + y·B` só é bordo se `x = y = 0`.

```lean
theorem os_dois_lacos_sao_independentes (x y : ℚ) (c : Vert n → ℚ)
    (h : bordo2 n c = x • lacoA n + y • lacoB n) : x = 0 ∧ y = 0 := …
```

**theorem** `TGLExt.ABettiDoToro.o_toro_discreto` (proof elided · prova elidida)

> ★★★★ O TORO TEM β₂ = 1 E DUAS VOLTAS INDEPENDENTES.
>     (i) `∂₁ ∘ ∂₂ = 0`; (ii) os 2-ciclos são as constantes, e `dim H₂ = 1`;
>     (iii) as duas voltas são ciclos, e nenhuma combinação não nula delas é bordo.

```lean
theorem o_toro_discreto :
    (∀ c, bordo1 n (bordo2 n c) = 0) ∧
    (∀ c, bordo2 n c = 0 ↔ ∀ p, c p = c 0) ∧
    Module.finrank ℚ (LinearMap.ker (bordo2 n)) = 1 ∧
    bordo1 n (lacoA n) = 0 ∧ bordo1 n (lacoB n) = 0 ∧
    (∀ (x y : ℚ) (c : Vert n → ℚ), bordo2 n c = x • lacoA n + y • lacoB n → x = 0 ∧ y = 0) := …
```

**def** `TGLExt.ABettiDoToro.bordo1L`

> `∂₁` como mapa linear.

```lean
def bordo1L : (Vert n → ℚ) × (Vert n → ℚ) →ₗ[ℚ] (Vert n → ℚ) where
  toFun := bordo1 n
  map_add' e f := by
    funext p
    simp only [bordo1, Prod.fst_add, Prod.snd_add, Pi.add_apply]
    ring
  map_smul' r e := by
    funext p
    simp only [bordo1, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring
```

**theorem** `TGLExt.ABettiDoToro.bordo1L_apply` (proof elided · prova elidida)

```lean
theorem bordo1L_apply (e : (Vert n → ℚ) × (Vert n → ℚ)) : bordo1L n e = bordo1 n e := …
```

**def** `TGLExt.ABettiDoToro.somaL`

> A soma dos coeficientes de uma 0-cadeia.

```lean
def somaL : (Vert n → ℚ) →ₗ[ℚ] ℚ where
  toFun f := ∑ p, f p
  map_add' f g := by simp only [Pi.add_apply, Finset.sum_add_distrib]
  map_smul' r f := by simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
```

**def** `TGLExt.ABettiDoToro.delta`

> A 0-cadeia de um vértice.

```lean
def delta (p : Vert n) : Vert n → ℚ := Pi.single p 1
```

**theorem** `TGLExt.ABettiDoToro.delta_apply` (proof elided · prova elidida)

```lean
theorem delta_apply (p q : Vert n) : delta n p q = if q = p then 1 else 0 := …
```

**theorem** `TGLExt.ABettiDoToro.bordo_da_horizontal` (proof elided · prova elidida)

```lean
theorem bordo_da_horizontal (i j : ZMod n) :
    bordo1L n (delta n (i, j), 0) = delta n (i + 1, j) - delta n (i, j) := …
```

**theorem** `TGLExt.ABettiDoToro.bordo_da_vertical` (proof elided · prova elidida)

```lean
theorem bordo_da_vertical (i j : ZMod n) :
    bordo1L n (0, delta n (i, j)) = delta n (i, j + 1) - delta n (i, j) := …
```

**theorem** `TGLExt.ABettiDoToro.os_vertices_se_ligam` (proof elided · prova elidida)

> Todo vértice se liga ao vértice 0 por um caminho: `δ_p − δ_0` é bordo.

```lean
theorem os_vertices_se_ligam (p : Vert n) :
    delta n p - delta n 0 ∈ LinearMap.range (bordo1L n) := …
```

**theorem** `TGLExt.ABettiDoToro.a_imagem_do_bordo_um` (proof elided · prova elidida)

> ★★★ A IMAGEM DO BORDO UM são as 0-cadeias de soma zero.

```lean
theorem a_imagem_do_bordo_um : LinearMap.range (bordo1L n) = LinearMap.ker (somaL n) := …
```

**theorem** `TGLExt.ABettiDoToro.a_imagem_de_bordo2_e_ciclo` (proof elided · prova elidida)

```lean
theorem a_imagem_de_bordo2_e_ciclo :
    LinearMap.range (bordo2 n) ≤ LinearMap.ker (bordo1L n) := …
```

**theorem** `TGLExt.ABettiDoToro.finrank_das_cadeias` (proof elided · prova elidida)

```lean
theorem finrank_das_cadeias : Module.finrank ℚ (Vert n → ℚ) = n * n := …
```

**theorem** `TGLExt.ABettiDoToro.os_numeros_de_betti_do_toro` (proof elided · prova elidida)

> ★★★★ OS NÚMEROS DE BETTI DO TORO: β₀ = 1, β₁ = 2, β₂ = 1.

```lean
theorem os_numeros_de_betti_do_toro :
    Module.finrank ℚ ((Vert n → ℚ) ⧸ LinearMap.range (bordo1L n)) = 1 ∧
    Module.finrank ℚ (LinearMap.ker (bordo1L n) ⧸
      (LinearMap.range (bordo2 n)).comap (LinearMap.ker (bordo1L n)).subtype) = 2 ∧
    Module.finrank ℚ (LinearMap.ker (bordo2 n)) = 1 := …
```

**theorem** `TGLExt.ABettiDoToro.a_caracteristica_de_euler` (proof elided · prova elidida)

> ★★★ A CARACTERÍSTICA DE EULER: β₀ − β₁ + β₂ = V − A + F (= 0).

```lean
theorem a_caracteristica_de_euler :
    (Module.finrank ℚ ((Vert n → ℚ) ⧸ LinearMap.range (bordo1L n)) : ℤ)
      - Module.finrank ℚ (LinearMap.ker (bordo1L n) ⧸
          (LinearMap.range (bordo2 n)).comap (LinearMap.ker (bordo1L n)).subtype)
      + Module.finrank ℚ (LinearMap.ker (bordo2 n))
    = (Module.finrank ℚ (Vert n → ℚ) : ℤ) - Module.finrank ℚ ((Vert n → ℚ) × (Vert n → ℚ))
      + Module.finrank ℚ (Vert n → ℚ) := …
```

### `TGLExt.ABirefringenciaDoVacuo` · v421 · 28 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ABirefringenciaDoVacuo.lean)

> # A birefringência do vácuo na TGL: o número é zero, por teorema
>
> Leitura [ONTO]: o cone é absoluto. A birefringência do vácuo (o cone característico dependente
> da helicidade, mensurável na polarimetria de surtos de raios gama), para a torção da Ponte
> Einstein–Cartan–Miguel.
>
> 1. A CALIBRE OBRIGA O ROTACIONAL SEM TORÇÃO.
>    ★★ `a_calibre_obriga_o_rotacional_sem_torcao`: o rotacional com torção
>    `∂_μA_ν − ∂_νA_μ − T^λ_{μν}A_λ` só é invariante sob toda fase (`A ↦ A + dα`, `∂A ↦ ∂A + d²α`
>    com `d²α` simétrica) se `T = 0`. ★ `para_a_torcao_da_ponte_so_com_V_nulo`: para a torção
>    tracial do kernel, só com o vetor `V = 0`. Logo o campo de Maxwell é `F = dA`, sem torção, e o
>    seu símbolo principal só vê a métrica.
>
> 2. O ÚNICO TERMO QUE SEPARA AS HELICIDADES PEDE UM EIXO AXIAL.
>    `eps`: o símbolo de Levi-Civita em quatro dimensões (★ `eps_e_o_simbolo`: totalmente
>    antissimétrico, `eps 0 1 2 3 = 1`). `cfj b k ε` = `ε^{μνρσ} b_μ k_ρ ε_σ` (Carroll–Field–Jackiw).
>    ★★ `o_simbolo_transverso_e_o_de_cfj`: com `b = (b₀,0,0,0)`, `k = (ω,0,0,κ)` e `ε` transverso,
>    o símbolo `k²ε − k(k·ε) + i·cfj` é, no plano transverso, `simbolo ω κ b₀ =
>    (κ² − ω²)·1 − i b₀ κ·genK`, com o `genK` do kernel (`TheAngleIsTheProjection`).
>    ★★★ `as_helicidades_sao_a_luz_do_kernel`: `simbolo ·(1, ±i) = (κ² − ω² ± b₀κ)·(1, ±i)`: os
>    autovetores são `lightPlus`, `lightMinus` (`TheLightInterface`).
>    ★★ `a_dispersao_de_cada_helicidade`: `(1, ±i)` propaga ⇔ `ω² = κ² ± b₀κ`.
>    ★★ `com_eixo_axial_ha_birefringencia`: `b₀κ ≠ 0` ⇒ as duas helicidades não propagam com o
>    mesmo `(ω, κ)`. ★★ `sem_eixo_axial_nao_ha_birefringencia`: `b₀ = 0` ⇒ as duas propagam
>    exatamente em `ω² = κ²`.
>
> 3. A TORÇÃO DA PONTE NÃO TEM EIXO AXIAL.
>    ★★★ `o_eixo_axial_da_ponte_e_zero`: `S_μ = ε_{μνρσ} T^{νρσ}` é zero para a torção tracial
>    `T_{νρσ} = g_{νρ}A_σ − g_{νσ}A_ρ`, para toda métrica simétrica e todo `A` (logo para todo
>    `betatgl` e todo `ℓ` na amplitude `θ_M/((n−1)ℓ)`).
>
> 4. ★★★ `a_birefringencia_do_vacuo_na_tgl`: com qualquer acoplamento `λ` ao eixo axial da torção
>    da Ponte, as duas helicidades da luz têm a MESMA dispersão `ω² = κ²`: a birefringência do
>    vácuo prevista é ZERO, em toda ordem de `betatgl`.
>
> 5. O CONE DO GRÁVITON É O CONE DA LUZ.
>    ★★★ `o_quadrado_da_luz_anda_no_cone_sse_as_pernas_andam_juntas`: a soma de dois momentos
>    nulos futuros `(‖p‖, p) + (‖q‖, q)` é nula ⇔ `‖q‖·p = ‖p‖·q`. ★★ `o_graviton_anda_na_luz`:
>    o gráviton como quadrado da luz (`the_light_squares_to_the_graviton`), com as duas pernas no
>    mesmo momento, anda no cone: `c_gráviton = c`.
>
> O que é a previsão. Um número nu: diferença de velocidade entre as helicidades = 0, e
> `c_gráviton − c = 0`, para toda escala `ℓ` e todo `betatgl`. Esse zero é o resgate da
> relatividade geral, que a TGL tem como o seu limite clássico (na luz, exato; fora da
> luz, no limite assintótico: `ARelatividadeGeralNoLimite.a_tgl_resgata_a_relatividade_geral`).
> Uma medida de birefringência do vácuo (ou de `c_gráviton ≠ c`) ref …

**def** `TGLExt.ABirefringenciaDoVacuo.rotacional`

> O rotacional com torção: `∂_μA_ν − ∂_νA_μ − T^λ_{μν} A_λ` (`dA μ ν = ∂_μ A_ν`).

```lean
def rotacional (T : ι → ι → ι → ℝ) (dA : ι → ι → ℝ) (A : ι → ℝ) (μ ν : ι) : ℝ :=
  dA μ ν - dA ν μ - ∑ l, T l μ ν * A l
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.a_calibre_obriga_o_rotacional_sem_torcao` (proof elided · prova elidida)

> ★★ A calibre obriga o rotacional sem torção: invariância sob toda fase ⇔ `T = 0`.

```lean
theorem a_calibre_obriga_o_rotacional_sem_torcao (T : ι → ι → ι → ℝ) (dA : ι → ι → ℝ)
    (A : ι → ℝ) :
    (∀ (w : ι → ℝ) (H : ι → ι → ℝ), (∀ i j, H i j = H j i) →
        ∀ μ ν, rotacional T (fun i j => dA i j + H i j) (fun i => A i + w i) μ ν
          = rotacional T dA A μ ν) ↔
      ∀ l μ ν, T l μ ν = 0 := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.para_a_torcao_da_ponte_so_com_V_nulo` (proof elided · prova elidida)

> ★ Para a torção tracial da Ponte (em quatro dimensões), o rotacional só é invariante com o
>     vetor `V = 0`.

```lean
theorem para_a_torcao_da_ponte_so_com_V_nulo (V : Fin 4 → ℝ) :
    (∀ l μ ν, torsion V l μ ν = 0) ↔ V = 0 := …
```

**def** `TGLExt.ABirefringenciaDoVacuo.rot4`

> Os rótulos `0, 1, 2, 3` como números reais.

```lean
def rot4 : Fin 4 → ℝ := ![0, 1, 2, 3]
```

**def** `TGLExt.ABirefringenciaDoVacuo.eps`

> O símbolo de Levi-Civita: o produto de Vandermonde dividido por `1!·2!·3! = 12`.

```lean
noncomputable def eps (a b c d : Fin 4) : ℝ :=
  (rot4 b - rot4 a) * (rot4 c - rot4 a) * (rot4 d - rot4 a) * (rot4 c - rot4 b)
    * (rot4 d - rot4 b) * (rot4 d - rot4 c) / 12
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.eps_troca_12` (proof elided · prova elidida)

```lean
theorem eps_troca_12 (a b c d : Fin 4) : eps a b c d = - eps b a c d := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.eps_troca_23` (proof elided · prova elidida)

```lean
theorem eps_troca_23 (a b c d : Fin 4) : eps a b c d = - eps a c b d := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.eps_troca_34` (proof elided · prova elidida)

```lean
theorem eps_troca_34 (a b c d : Fin 4) : eps a b c d = - eps a b d c := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.eps_troca_24` (proof elided · prova elidida)

```lean
theorem eps_troca_24 (a b c d : Fin 4) : eps a b c d = - eps a d c b := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.eps_e_o_simbolo` (proof elided · prova elidida)

> ★ É o símbolo de Levi-Civita: `eps 0 1 2 3 = 1`, totalmente antissimétrico (logo nulo com
>     índice repetido).

```lean
theorem eps_e_o_simbolo :
    eps 0 1 2 3 = 1 ∧ (∀ a b c d, eps a b c d = - eps b a c d) ∧
      (∀ a b c d, eps a b c d = - eps a c b d) ∧ (∀ a b c d, eps a b c d = - eps a b d c) ∧
      (∀ a c d, eps a a c d = 0) := …
```

**def** `TGLExt.ABirefringenciaDoVacuo.cfj`

> O termo de Carroll–Field–Jackiw: `cfj b k ε ν = Σ ε^{μνρσ} b_μ k_ρ ε_σ`.

```lean
noncomputable def cfj (b k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4) : ℂ :=
  ∑ μ, ∑ ρ, ∑ σ, ((eps μ ν ρ σ * b μ * k ρ : ℝ) : ℂ) * ε σ
```

**def** `TGLExt.ABirefringenciaDoVacuo.pareiaM`

> A forma de Minkowski `−x₀y₀ + x₁y₁ + x₂y₂ + x₃y₃` (momento real contra polarização).

```lean
noncomputable def pareiaM (k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) : ℂ :=
  -(k 0 : ℂ) * ε 0 + (k 1 : ℂ) * ε 1 + (k 2 : ℂ) * ε 2 + (k 3 : ℂ) * ε 3
```

**def** `TGLExt.ABirefringenciaDoVacuo.quadM`

> `k² = −k₀² + k₁² + k₂² + k₃²`.

```lean
def quadM (k : Fin 4 → ℝ) : ℝ := -(k 0) ^ 2 + (k 1) ^ 2 + (k 2) ^ 2 + (k 3) ^ 2
```

**def** `TGLExt.ABirefringenciaDoVacuo.maxwellCFJ`

> O símbolo de Maxwell com o termo de CFJ: `k² ε_ν − k_ν (k·ε) + i·cfj`.

```lean
noncomputable def maxwellCFJ (b k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4) : ℂ :=
  (quadM k : ℂ) * ε ν - (k ν : ℂ) * pareiaM k ε + Complex.I * cfj b k ε ν
```

**def** `TGLExt.ABirefringenciaDoVacuo.simbolo`

> O símbolo no plano transverso: `(κ² − ω²)·1 − i b κ·genK`.

```lean
noncomputable def simbolo (ω κ b : ℝ) : Matrix (Fin 2) (Fin 2) ℂ :=
  ((κ ^ 2 - ω ^ 2 : ℝ) : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ) - (Complex.I * (b * κ : ℝ)) • genK
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.o_simbolo_transverso_e_o_de_cfj` (proof elided · prova elidida)

> ★★ O símbolo transverso é o de CFJ: com `b = (b₀,0,0,0)`, `k = (ω,0,0,κ)` e
>     `ε = (0, e₁, e₂, 0)`, as componentes `1, 2` de `maxwellCFJ` são `simbolo ω κ b₀ (e₁, e₂)` e as
>     componentes `0, 3` são nulas.

```lean
theorem o_simbolo_transverso_e_o_de_cfj (ω κ b₀ : ℝ) (e₁ e₂ : ℂ) :
    maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 1 = (simbolo ω κ b₀ *ᵥ ![e₁, e₂]) 0 ∧
      maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 2
        = (simbolo ω κ b₀ *ᵥ ![e₁, e₂]) 1 ∧
      maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 0 = 0 ∧
      maxwellCFJ ![b₀, 0, 0, 0] ![ω, 0, 0, κ] ![0, e₁, e₂, 0] 3 = 0 := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.lightPlus_ne_zero` (proof elided · prova elidida)

> `lightPlus` não é nulo.

```lean
theorem lightPlus_ne_zero : lightPlus ≠ 0 := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.lightMinus_ne_zero` (proof elided · prova elidida)

```lean
theorem lightMinus_ne_zero : lightMinus ≠ 0 := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.as_helicidades_sao_a_luz_do_kernel` (proof elided · prova elidida)

> ★★★ As helicidades são a luz do kernel: `simbolo · (1, ±i) = (κ² − ω² ± bκ)·(1, ±i)`.

```lean
theorem as_helicidades_sao_a_luz_do_kernel (ω κ b : ℝ) :
    simbolo ω κ b *ᵥ lightPlus = ((κ ^ 2 - ω ^ 2 + b * κ : ℝ) : ℂ) • lightPlus ∧
      simbolo ω κ b *ᵥ lightMinus = ((κ ^ 2 - ω ^ 2 - b * κ : ℝ) : ℂ) • lightMinus := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.smul_luz_zero_sse` (proof elided · prova elidida)

```lean
theorem smul_luz_zero_sse (r : ℝ) (v : Fin 2 → ℂ) (hv : v ≠ 0) : (r : ℂ) • v = 0 ↔ r = 0 := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.a_dispersao_de_cada_helicidade` (proof elided · prova elidida)

> ★★ A dispersão de cada helicidade: `(1, ±i)` propaga ⇔ `ω² = κ² ± bκ`.

```lean
theorem a_dispersao_de_cada_helicidade (ω κ b : ℝ) :
    (simbolo ω κ b *ᵥ lightPlus = 0 ↔ ω ^ 2 = κ ^ 2 + b * κ) ∧
      (simbolo ω κ b *ᵥ lightMinus = 0 ↔ ω ^ 2 = κ ^ 2 - b * κ) := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.com_eixo_axial_ha_birefringencia` (proof elided · prova elidida)

> ★★ Com eixo axial há birefringência: `bκ ≠ 0` ⇒ as duas helicidades não propagam com o
>     mesmo `(ω, κ)`.

```lean
theorem com_eixo_axial_ha_birefringencia (ω κ b : ℝ) (hb : b ≠ 0) (hκ : κ ≠ 0) :
    ¬ (simbolo ω κ b *ᵥ lightPlus = 0 ∧ simbolo ω κ b *ᵥ lightMinus = 0) := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.sem_eixo_axial_nao_ha_birefringencia` (proof elided · prova elidida)

> ★★ Sem eixo axial não há birefringência: as duas helicidades propagam em `ω² = κ²`.

```lean
theorem sem_eixo_axial_nao_ha_birefringencia (ω κ : ℝ) :
    (simbolo ω κ 0 *ᵥ lightPlus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (simbolo ω κ 0 *ᵥ lightMinus = 0 ↔ ω ^ 2 = κ ^ 2) := …
```

**def** `TGLExt.ABirefringenciaDoVacuo.eixoAxial`

> O eixo axial da torção tracial `T_{νρσ} = g_{νρ}A_σ − g_{νσ}A_ρ`: `S_μ = ε_{μνρσ} T^{νρσ}`.

```lean
noncomputable def eixoAxial (g : Fin 4 → Fin 4 → ℝ) (A : Fin 4 → ℝ) (μ : Fin 4) : ℝ :=
  ∑ ν, ∑ ρ, ∑ σ, eps μ ν ρ σ * (g ν ρ * A σ - g ν σ * A ρ)
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.o_eixo_axial_da_ponte_e_zero` (proof elided · prova elidida)

> ★★★ O eixo axial da torção da Ponte é zero, para toda métrica simétrica e todo `A`.

```lean
theorem o_eixo_axial_da_ponte_e_zero (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ i j, g i j = g j i)
    (A : Fin 4 → ℝ) (μ : Fin 4) : eixoAxial g A μ = 0 := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.a_birefringencia_do_vacuo_na_tgl` (proof elided · prova elidida)

> ★★★ A BIREFRINGÊNCIA DO VÁCUO NA TGL É ZERO: com qualquer acoplamento `λ` ao eixo axial da
>     torção da Ponte (`b₀ = λ·S₀`), as duas helicidades da luz têm a mesma dispersão `ω² = κ²`;
>     e o símbolo 4D com `b = λ·S` é o de Maxwell sem CFJ.

```lean
theorem a_birefringencia_do_vacuo_na_tgl (g : Fin 4 → Fin 4 → ℝ) (hg : ∀ i j, g i j = g j i)
    (A : Fin 4 → ℝ) (lam ω κ : ℝ) :
    (simbolo ω κ (lam * eixoAxial g A 0) *ᵥ lightPlus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (simbolo ω κ (lam * eixoAxial g A 0) *ᵥ lightMinus = 0 ↔ ω ^ 2 = κ ^ 2) ∧
      (∀ (k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4),
        maxwellCFJ (fun μ => lam * eixoAxial g A μ) k ε ν = maxwellCFJ 0 k ε ν) := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.o_quadrado_da_luz_anda_no_cone_sse_as_pernas_andam_juntas` (proof elided · prova elidida)

> ★★★ A soma de dois momentos nulos futuros `(‖p‖, p) + (‖q‖, q)` é nula ⇔ as pernas andam
>     juntas (`‖q‖·p = ‖p‖·q`).

```lean
theorem o_quadrado_da_luz_anda_no_cone_sse_as_pernas_andam_juntas
    (p q : EuclideanSpace ℝ (Fin 3)) :
    (-(‖p‖ + ‖q‖) ^ 2 + ‖p + q‖ ^ 2 = 0) ↔ ‖q‖ • p = ‖p‖ • q := …
```

**theorem** `TGLExt.ABirefringenciaDoVacuo.o_graviton_anda_na_luz` (proof elided · prova elidida)

> ★★ O GRÁVITON ANDA NA LUZ: o quadrado da luz (`the_light_squares_to_the_graviton`), com as
>     duas pernas no mesmo momento, tem momento nulo: `c_gráviton = c`.

```lean
theorem o_graviton_anda_na_luz (p : EuclideanSpace ℝ (Fin 3)) :
    (Matrix.vecMulVec lightPlus lightPlus = rootPlus ∧
        Matrix.vecMulVec lightMinus lightMinus = rootMinus) ∧
      -(‖p‖ + ‖p‖) ^ 2 + ‖p + p‖ ^ 2 = 0 := …
```

### `TGLExt.AClassificacaoKMSDeBostConnes` · v421 · 21 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AClassificacaoKMSDeBostConnes.lean)

> ## 1. O produto é a composição das ações

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.mul_dvd_mul_esq` (proof elided · prova elidida)

> Cancelamento à esquerda na divisibilidade.

```lean
theorem mul_dvd_mul_esq {a b c : ℕ} (ha : 0 < a) : a * b ∣ a * c ↔ b ∣ c := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.o_produto_e_a_composicao` (proof elided · prova elidida)

> ★★★★ O PRODUTO É A COMPOSIÇÃO: nos índices da base (`age`), `(μ_m μ_n*)(μ_a μ_b*)` age como
>     `μ_a μ_b*` seguido de `μ_m μ_n*` [REAL].

```lean
theorem o_produto_e_a_composicao {x y : Mono} (hx2 : 0 < x.2) (hy2 : 0 < y.2) (k : ℕ) :
    age (produto x y) k = (age y k).bind (fun v => age x v) := …
```

**def** `TGLExt.AClassificacaoKMSDeBostConnes.fase`

> A fase no monômio, por definição: `fase (m, n) t = (m/n)^{it}`. Leitura [KNOWN]: a dinâmica de
>     Bost–Connes, `σ_t(μ_m μ_n*) = (m/n)^{it} μ_m μ_n*`.

```lean
def fase (x : Mono) (t : ℝ) : ℂ :=
  Complex.exp (Complex.I * ((t * Real.log ((x.1 : ℝ) / (x.2 : ℝ)) : ℝ) : ℂ))
```

**def** `TGLExt.AClassificacaoKMSDeBostConnes.Invariante`

> Predicado: a fase não muda o valor de `φ`.

```lean
def Invariante (φ : Mono → ℂ) : Prop := ∀ (x : Mono) (t : ℝ), fase x t * φ x = φ x
```

**def** `TGLExt.AClassificacaoKMSDeBostConnes.KMS`

> Predicado: a relação KMS nos pares de geradores, escrita com o produto dos monômios: a troca de
>     `μ_n` com `μ_n*` paga `n^{-β}`. A condição KMS completa não é este predicado.

```lean
def KMS (β : ℝ) (φ : Mono → ℂ) : Prop :=
  ∀ n : ℕ, 0 < n →
    φ (produto ((n, 1) : Mono) ((1, n) : Mono))
      = ((peso β n : ℝ) : ℂ) * φ (produto ((1, n) : Mono) ((n, 1) : Mono))
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.o_produto_do_gerador` (proof elided · prova elidida)

> Os dois produtos do gerador: `μ_n μ_n*` é o monômio diagonal `(n, n)`, e `μ_n* μ_n` é a
>     unidade — a isometria da escala.

```lean
theorem o_produto_do_gerador {n : ℕ} (hn : 0 < n) :
    produto ((n, 1) : Mono) ((1, n) : Mono) = (n, n)
      ∧ produto ((1, n) : Mono) ((n, 1) : Mono) = (1, 1) := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_fase_nao_e_um` (proof elided · prova elidida)

> Fora da diagonal a fase não é 1: há sempre um tempo que move o monômio.

```lean
theorem a_fase_nao_e_um {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) (hne : x.1 ≠ x.2) :
    ∃ t : ℝ, fase x t ≠ 1 := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.o_fora_da_diagonal_e_zero` (proof elided · prova elidida)

> A invariância mata tudo que está fora da diagonal.

```lean
theorem o_fora_da_diagonal_e_zero {φ : Mono → ℂ} (hinv : Invariante φ) {x : Mono}
    (hx1 : 0 < x.1) (hx2 : 0 < x.2) (hne : x.1 ≠ x.2) : φ x = 0 := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_diagonal_e_o_peso` (proof elided · prova elidida)

> A KMS no gerador fixa a diagonal: `ω(μ_n μ_n*) = n^{-β}`.

```lean
theorem a_diagonal_e_o_peso {β : ℝ} {φ : Mono → ℂ} (hkms : KMS β φ) (h1 : φ (1, 1) = 1)
    {n : ℕ} (hn : 0 < n) : φ (n, n) = ((peso β n : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.o_estado_kms_e_unico_na_escala` (proof elided · prova elidida)

> ★★★★ UNICIDADE NA ESCALA: para todo β, as hipóteses `Invariante φ`, `KMS β φ` e `φ(1, 1) = 1`
>     dão `φ(μ_m μ_n*) = [m = n]·n^{-β}` em todo monômio de índices positivos [REAL]; `φ` é uma função
>     nos monômios, e a positividade não é hipótese.

```lean
theorem o_estado_kms_e_unico_na_escala {β : ℝ} {φ : Mono → ℂ} (hinv : Invariante φ)
    (hkms : KMS β φ) (h1 : φ (1, 1) = 1) {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    φ x = ((estado β x : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_quebra_nao_se_ve_na_escala` (proof elided · prova elidida)

> ★★★★ A QUEBRA NÃO SE VÊ NA ESCALA: duas funções com as hipóteses `Invariante`, `KMS β` e valor
>     1 em `(1, 1)`, no mesmo β, coincidem em todo monômio de índices positivos [REAL]. Leitura [KNOWN:
>     Bost e Connes, 1995]: para `β > 1` os estados KMS_β extremos formam um espaço homogêneo principal
>     sobre `Ẑ*`; pelo teorema, só podem diferir em elementos que envolvem os caracteres `e(r)`,
>     `r ∈ ℚ/ℤ`, que aqui não entram; em `AQuebraDeSimetriaDeBostConnes`, para `β > 1`, imersões
>     diferentes de ℚ/ℤ nas raízes da unidade dão estados de Gibbs KMS_β diferentes.

```lean
theorem a_quebra_nao_se_ve_na_escala {β : ℝ} {φ ψ : Mono → ℂ} (hiφ : Invariante φ)
    (hkφ : KMS β φ) (h1φ : φ (1, 1) = 1) (hiψ : Invariante ψ) (hkψ : KMS β ψ)
    (h1ψ : ψ (1, 1) = 1) : ∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ψ x := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.o_unico_e_o_positivo` (proof elided · prova elidida)

> A função determinada acima é `estado β` de `OPositividadeDeBostConnes`, cuja positividade nos
>     monômios é teorema lá para `β > 1`.

```lean
theorem o_unico_e_o_positivo {β : ℝ} {φ : Mono → ℂ} (hinv : Invariante φ) (hkms : KMS β φ)
    (h1 : φ (1, 1) = 1) {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    φ x = ((estado β x : ℝ) : ℂ) ∧ (x.1 = x.2 → φ x = ((peso β x.1 : ℝ) : ℂ)) := …
```

**def** `TGLExt.AClassificacaoKMSDeBostConnes.carater`

> O caráter `e(a/n)` do nível `n`.

```lean
def carater (n a : ℕ) : ℂ := Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((a : ℂ) / (n : ℂ)))
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.o_carater_sobe_na_potencia` (proof elided · prova elidida)

> Subir o caráter `e(a/n)` à potência `k` é multiplicar o índice por `k` [REAL]. Leitura [KNOWN]:
>     a ação de Galois `ζ ↦ ζ^k` escrita nos índices.

```lean
theorem o_carater_sobe_na_potencia (n a k : ℕ) : carater n (k * a) = (carater n a) ^ k := …
```

**def** `TGLExt.AClassificacaoKMSDeBostConnes.acao`

> A ação das unidades de `ZMod n` nos índices dos caracteres.

```lean
def acao (n : ℕ) (k : (ZMod n)ˣ) (a : ZMod n) : ZMod n := (k : ZMod n) * a
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_acao_compoe` (proof elided · prova elidida)

```lean
theorem a_acao_compoe (n : ℕ) (k l : (ZMod n)ˣ) (a : ZMod n) :
    acao n (k * l) a = acao n k (acao n l a) := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_acao_da_unidade` (proof elided · prova elidida)

```lean
theorem a_acao_da_unidade (n : ℕ) (a : ZMod n) : acao n 1 a = a := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_acao_e_fiel` (proof elided · prova elidida)

> A ação é fiel: a única simetria que fixa todos os caracteres é a identidade.

```lean
theorem a_acao_e_fiel (n : ℕ) {k : (ZMod n)ˣ} (h : ∀ a, acao n k a = a) : k = 1 := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_acao_e_transitiva` (proof elided · prova elidida)

> A ação é transitiva nas unidades: qualquer índice inversível vai em qualquer outro [REAL].
>     Leitura [KNOWN]: na torre inteira (`Ẑ*`, não tipada), é a órbita que permuta os estados extremos.

```lean
theorem a_acao_e_transitiva (n : ℕ) (a b : (ZMod n)ˣ) :
    ∃ k : (ZMod n)ˣ, acao n k (a : ZMod n) = (b : ZMod n) := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_simetria_do_nivel_n_e_galois` (proof elided · prova elidida)

> ★★★ A SIMETRIA DO NÍVEL n É GALOIS: para toda extensão ciclotômica `L` de nível `n`
>     sobre `ℚ`, `Gal(L/ℚ) ≃* (ZMod n)ˣ` (Mathlib) [REAL]; `ℚ(ζ_n)` é uma delas [KNOWN]. Leitura [KNOWN]: é o grupo que age nos caracteres `e(a/n)`; a ligação com `acao` não é enunciada. O limite
>     inverso `Ẑ* = Gal(ℚ^ab/ℚ)` não está tipado [OPEN]: cada nível está, a torre não.

```lean
theorem a_simetria_do_nivel_n_e_galois (n : ℕ) [NeZero n] (L : Type) [Field L] [Algebra ℚ L]
    [IsCyclotomicExtension {n} ℚ L] : Nonempty ((L ≃ₐ[ℚ] L) ≃* (ZMod n)ˣ) := …
```

**theorem** `TGLExt.AClassificacaoKMSDeBostConnes.a_classificacao_kms_de_bost_connes` (proof elided · prova elidida)

> ★★★★ Reunião, na escala [REAL]: o produto é a composição das ações nos índices; sob `Invariante`,
>     `KMS β` e valor 1 em `(1, 1)`, a função é `estado β` em todo monômio de índices positivos, e duas
>     delas coincidem. A simetria de cada nível ciclotômico está em `a_simetria_do_nivel_n_e_galois`. A
>     classificação KMS de Bost–Connes na álgebra inteira [KNOWN: Bost e Connes, 1995] não é tipada aqui
>     [OPEN].

```lean
theorem a_classificacao_kms_de_bost_connes {β : ℝ} {φ ψ : Mono → ℂ} (hiφ : Invariante φ)
    (hkφ : KMS β φ) (h1φ : φ (1, 1) = 1) (hiψ : Invariante ψ) (hkψ : KMS β ψ)
    (h1ψ : ψ (1, 1) = 1) :
    (∀ x y : Mono, 0 < x.2 → 0 < y.2 → ∀ k : ℕ,
        age (produto x y) k = (age y k).bind (fun v => age x v))
    ∧ (∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ((estado β x : ℝ) : ℂ))
    ∧ (∀ x : Mono, 0 < x.1 → 0 < x.2 → φ x = ψ x) := …
```

