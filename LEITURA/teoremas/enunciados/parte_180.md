<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 180 of 180 · parte 180 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_179.md · next · seguinte: — · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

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

