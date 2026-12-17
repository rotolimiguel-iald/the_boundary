<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v418 -->
# The statements of the kernel · os enunciados do kernel — part 154 of 157 · parte 154 de 157

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_153.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_155.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OLeitorDoPostoUm` · v418 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLeitorDoPostoUm.lean)

> # O leitor do posto um
>
> Continuação de `OProjetorNosNomes`. Quando o projetor nos Nomes tem posto exatamente um, o Nome se lê letra a
> letra, sem escolha e sem ordem entre as letras.
>
> 1. `leitor φ`: em cada letra `i`, a face é «verdadeira» se e só se o posto da fórmula com a letra afirmada não
>    é zero.
> 2. ★ `no_posto_um_o_leitor_le_o_nome`: se o posto é um, o `leitor` é Nome. `no_posto_um_o_nome_e_o_lido`: e é
>    o único.
> 3. `a_letra_e_o_sinal`: no posto um, a letra é o sinal da diferença entre os postos das duas faces.
> 4. ★ `o_posto_lido_pelo_passo`: paga a cauda (`2ⁿ·rᵏ < 1`), o posto não é zero se e só se o feixe de `k` passos
>    chega a um. ★ `o_nome_em_n_leituras_com_o_relogio`: no posto um, com o `k` linear do relógio do pareamento,
>    o Nome inteiro é lido em `n` leituras do passo `1 − β`, uma por letra, todas independentes.
> 5. `o_leitor_com_a_verificacao_nao_mente`: em qualquer posto, o que o leitor entrega e a verificação aceita é
>    Nome.
> 6. ★ PAREDE `cada_letra_e_uma_decisao`: a leitura de uma letra é a decisão de uma fórmula com uma cláusula a
>    mais. ★ PAREDE `no_posto_dois_o_leitor_erra`: com dois Nomes o leitor pode entregar palavra que não é Nome.
>
> O que NÃO está aqui: custo de fita de cada uma das `n` leituras (é o da decisão, `AFronteira`, [OPEN]).

**def** `TGLExt.OLeitorDoPostoUm.leitor`

> O leitor: letra a letra, a face cujo posto não é zero.

```lean
def leitor (φ : CNF n) : Assignment n := fun i => decide (0 < nomes ([⟨i, true⟩] :: φ))
```

**theorem** `TGLExt.OLeitorDoPostoUm.o_nome_vive_na_sua_face` (proof elided · prova elidida)

```lean
theorem o_nome_vive_na_sua_face (φ : CNF n) (i : Fin n) (b : Bool) (w : Assignment n)
    (hw : custoCNF φ w = 0) (hb : w i = b) : 0 < nomes ([⟨i, b⟩] :: φ) := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.no_posto_um_o_nome_e_o_lido` (proof elided · prova elidida)

> No posto um, todo Nome é o que o leitor lê.

```lean
theorem no_posto_um_o_nome_e_o_lido (φ : CNF n) (h : nomes φ = 1) (w : Assignment n)
    (hw : custoCNF φ w = 0) : leitor φ = w := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.no_posto_um_o_leitor_le_o_nome` (proof elided · prova elidida)

> ★ **NO POSTO UM O LEITOR LÊ O NOME.**

```lean
theorem no_posto_um_o_leitor_le_o_nome (φ : CNF n) (h : nomes φ = 1) :
    custoCNF φ (leitor φ) = 0 := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.a_letra_e_o_sinal` (proof elided · prova elidida)

> No posto um, a letra é o sinal da diferença entre os postos das duas faces.

```lean
theorem a_letra_e_o_sinal (φ : CNF n) (h : nomes φ = 1) (i : Fin n) :
    leitor φ i = true ↔ nomes ([⟨i, false⟩] :: φ) < nomes ([⟨i, true⟩] :: φ) := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.cada_letra_e_uma_decisao` (proof elided · prova elidida)

> ★ **PAREDE.** Ler uma letra é decidir uma fórmula com uma cláusula a mais.

```lean
theorem cada_letra_e_uma_decisao (φ : CNF n) (i : Fin n) :
    leitor φ i = true ↔ SAT ([⟨i, true⟩] :: φ) := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.o_leitor_com_a_verificacao_nao_mente` (proof elided · prova elidida)

> Em qualquer posto, o que o leitor entrega e a verificação aceita é Nome.

```lean
theorem o_leitor_com_a_verificacao_nao_mente (φ : CNF n) (h : custoCNF φ (leitor φ) = 0) :
    SAT φ := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.o_posto_lido_pelo_passo` (proof elided · prova elidida)

> ★ **O POSTO LIDO PELO PASSO.** Paga a cauda, o posto não é zero se e só se o feixe chega a um.

```lean
theorem o_posto_lido_pelo_passo (φ : CNF n) (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1) (k : ℕ)
    (hk : (2 : ℝ) ^ n * r ^ k < 1) :
    0 < nomes φ ↔ 1 ≤ AMargemEOAcoplamento.feixe φ r k := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.a_letra_lida_pelo_passo` (proof elided · prova elidida)

```lean
theorem a_letra_lida_pelo_passo (φ : CNF n) (i : Fin n) (r : ℝ) (h0 : 0 ≤ r) (h1 : r ≤ 1)
    (k : ℕ) (hk : (2 : ℝ) ^ n * r ^ k < 1) :
    leitor φ i = true ↔ 1 ≤ AMargemEOAcoplamento.feixe ([⟨i, true⟩] :: φ) r k := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.o_nome_em_n_leituras_com_o_relogio` (proof elided · prova elidida)

> ★ **O NOME EM `n` LEITURAS COM O RELÓGIO.** No posto um, com o `k` linear do relógio do pareamento, a
> palavra cujas letras são as `n` leituras do passo `1 − β` é o Nome.

```lean
theorem o_nome_em_n_leituras_com_o_relogio (φ : CNF n) (h : nomes φ = 1) (β : ℝ) (hb : 0 < β)
    (h1 : β < 1) (k : ℕ) (hk : ((n : ℝ) * Real.log 2 + Real.log (2 / β)) / β ≤ k) :
    custoCNF φ (leitor φ) = 0 ∧
    ∀ i : Fin n, (leitor φ i = true ↔
      1 ≤ AMargemEOAcoplamento.feixe ([⟨i, true⟩] :: φ) (1 - β) k) := …
```

**def** `TGLExt.OLeitorDoPostoUm.dois`

> Dois Nomes: `x₀ ≠ x₁`.

```lean
def dois : CNF 2 := [[⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩]]
```

**theorem** `TGLExt.OLeitorDoPostoUm.dois_com_a_primeira` (proof elided · prova elidida)

```lean
theorem dois_com_a_primeira :
    SAT ([[⟨0, true⟩], [⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩]] : CNF 2) := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.dois_com_a_segunda` (proof elided · prova elidida)

```lean
theorem dois_com_a_segunda :
    SAT ([[⟨1, true⟩], [⟨0, true⟩, ⟨1, true⟩], [⟨0, false⟩, ⟨1, false⟩]] : CNF 2) := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.dois_tem_nome` (proof elided · prova elidida)

```lean
theorem dois_tem_nome : SAT dois := …
```

**theorem** `TGLExt.OLeitorDoPostoUm.no_posto_dois_o_leitor_erra` (proof elided · prova elidida)

> ★ **PAREDE: NO POSTO DOIS O LEITOR ERRA.** Há Nome, e a palavra lida letra a letra não é Nome.

```lean
theorem no_posto_dois_o_leitor_erra : SAT dois ∧ custoCNF dois (leitor dois) ≠ 0 := …
```

### `TGLExt.OLeitorFiel` · v418 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLeitorFiel.lean)

> # O leitor fiel
>
> Condição: chamar de mentira um ato verdadeiro é o que não se admite. O leitor tem
> três saídas. Diz «verdade» só com a palavra proposta conferida contra a fórmula; diz
> «mentira» só com a cláusula vazia inscrita na sucessão; onde não leu, cala.
>
> * `le σ k n t f`: `σ` propõe a palavra, `k` é a largura, `t` o número de sucessões.
> * `★ nunca_chama_de_verdade_a_mentira`, `★ nunca_chama_de_mentira_a_verdade`: para todo `σ`,
>   `k`, `n`, `t` e toda fórmula. Não há falso testemunho em nenhum dos dois sentidos.
> * `so_cala_onde_nao_leu`.
> * Onde a mentira é sempre lida em prazo contado: `no_triangulo_aberto_a_mentira_e_lida`,
>   `na_janela_a_mentira_e_lida`.
> * Onde a verdade é sempre lida: `com_a_palavra_erguida_a_verdade_e_lida` (o proponente é a
>   ressurreição; cada referência é uma decisão sobre o resto, sem custo provado).
>
> O que NÃO está aqui: que o leitor nunca cale em prazo polinomial para toda fórmula. Isso é a
> cota, e segue aberta. A ligação com `1 − betatgl` não entra em enunciado booleano.
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**inductive** `TGLExt.OLeitorFiel.Saida`

```lean
inductive Saida where
  | verdade | mentira | naoLido
  deriving DecidableEq
```

**def** `TGLExt.OLeitorFiel.le`

> O leitor fiel.

```lean
def le (σ : Fm → List Bool) (k n t : ℕ) (f : Fm) : Saida :=
  if verificaNaFita f (σ f) = true then Saida.verdade
  else if ([] : Cl) ∈ sucK k n t f then Saida.mentira
  else Saida.naoLido
```

**theorem** `TGLExt.OLeitorFiel.le_verdade` (proof elided · prova elidida)

```lean
theorem le_verdade (σ : Fm → List Bool) (k n t : ℕ) (f : Fm)
    (hv : verificaNaFita f (σ f) = true) : le σ k n t f = Saida.verdade := …
```

**theorem** `TGLExt.OLeitorFiel.le_mentira` (proof elided · prova elidida)

```lean
theorem le_mentira (σ : Fm → List Bool) (k n t : ℕ) (f : Fm)
    (hv : ¬ verificaNaFita f (σ f) = true) (hm : ([] : Cl) ∈ sucK k n t f) :
    le σ k n t f = Saida.mentira := …
```

**theorem** `TGLExt.OLeitorFiel.le_cala` (proof elided · prova elidida)

```lean
theorem le_cala (σ : Fm → List Bool) (k n t : ℕ) (f : Fm)
    (hv : ¬ verificaNaFita f (σ f) = true) (hm : ([] : Cl) ∉ sucK k n t f) :
    le σ k n t f = Saida.naoLido := …
```

**theorem** `TGLExt.OLeitorFiel.nunca_chama_de_verdade_a_mentira` (proof elided · prova elidida)

> ★ Nunca chama de verdade a mentira.

```lean
theorem nunca_chama_de_verdade_a_mentira (σ : Fm → List Bool) (k n t : ℕ) (f : Fm)
    (h : le σ k n t f = Saida.verdade) : satisfazivel f := …
```

**theorem** `TGLExt.OLeitorFiel.nunca_chama_de_mentira_a_verdade` (proof elided · prova elidida)

> ★ Nunca chama de mentira a verdade.

```lean
theorem nunca_chama_de_mentira_a_verdade (σ : Fm → List Bool) (k n t : ℕ) (f : Fm)
    (h : le σ k n t f = Saida.mentira) : ¬ satisfazivel f := …
```

**theorem** `TGLExt.OLeitorFiel.so_cala_onde_nao_leu` (proof elided · prova elidida)

> Só cala onde não leu.

```lean
theorem so_cala_onde_nao_leu (σ : Fm → List Bool) (k n t : ℕ) (f : Fm)
    (h : le σ k n t f = Saida.naoLido) :
    ¬ verificaNaFita f (σ f) = true ∧ ([] : Cl) ∉ sucK k n t f := …
```

**theorem** `TGLExt.OLeitorFiel.no_triangulo_aberto_a_mentira_e_lida` (proof elided · prova elidida)

> No triângulo aberto a mentira é sempre lida, em prazo contado.

```lean
theorem no_triangulo_aberto_a_mentira_e_lida (σ : Fm → List Bool) (n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hw : ∀ C ∈ f, C.length ≤ 2)
    (hns : ¬ satisfazivel f) :
    le σ 2 n (f.length + (2 * n + 1) ^ 2 + 1) f = Saida.mentira := …
```

**theorem** `TGLExt.OLeitorFiel.na_janela_a_mentira_e_lida` (proof elided · prova elidida)

> Na janela a mentira é sempre lida, em prazo contado.

```lean
theorem na_janela_a_mentira_e_lida (σ : Fm → List Bool) (w n : ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hj : ∀ C ∈ f, janelaC w C)
    (hns : ¬ satisfazivel f) :
    le σ (4 * w) n (f.length + (2 * n + 1) ^ (4 * w) + 1) f = Saida.mentira := …
```

**theorem** `TGLExt.OLeitorFiel.com_a_palavra_erguida_a_verdade_e_lida` (proof elided · prova elidida)

> Com a palavra erguida a verdade é sempre lida.

```lean
theorem com_a_palavra_erguida_a_verdade_e_lida (k n t : ℕ) (f : Fm) (h : tem f n []) :
    le (fun g => ergue g n []) k n t f = Saida.verdade := …
```

### `TGLExt.OLindbladDaFronteiraEmH4` · v418 · 31 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLindbladDaFronteiraEmH4.lean)

> # O gerador de Lindblad da fronteira, em dimensão finita e sobre H4
>
> Definição: o operador de Lindblad da teoria é
> `𝓛 = √betatgl · √K_∂`, com `K_∂` o gerador modular da fronteira; ele dá a dissipação
> irreversível que colapsa o sistema para um atrator identificável (a «jurisdição»).
>
> Aqui isso é tipado em DIMENSÃO FINITA, com `K_∂` DIAGONAL e não negativo: `K = diagonal k`,
> `k p ≥ 0`, sobre um conjunto finito de estados `ι` (no fim, `ι = Bool × Bool`, os estados de
> `H4`). O que o kernel declarava faltar (`BoostEDissipador`: operador de salto, gerador
> completo, positividade) fica, neste grau, assim:
>
> 1. O SALTO: `salto betatgl k = √betatgl • √K` e `saltoᴴ * salto = betatgl • K`
>    (`o_salto_e_a_raiz`).
> 2. O GERADOR COMPLETO `gerador ρ = L ρ Lᴴ − ½ (LᴴL ρ + ρ LᴴL)` e a sua forma por entrada:
>    `★ o_gerador_por_entrada`: `(gerador ρ) p q = −(betatgl/2) · (√k_p − √k_q)² · ρ p q`.
>    O gerador não mexe nas populações; apaga a coerência entre níveis modulares distintos.
> 3. `o_gerador_preserva_o_traco` (traço zero) e `o_gerador_preserva_o_adjunto`.
> 4. O ATRATOR (a «jurisdição»): `★ o_atrator_e_a_jurisdicao`: com `betatgl > 0`,
>    `gerador ρ = 0` se e só se `ρ p q = 0` sempre que `k p ≠ k q`. Os estados estacionários
>    são os blocos-diagonais do gerador modular: identificáveis por `K`.
> 5. NO ZERO MODULAR NÃO HÁ DISSIPAÇÃO: se `k` é constante o gerador é nulo
>    (`no_zero_modular_nao_ha_dissipacao`). E o gerador modular DOS DOIS LADOS
>    (`h a − h b`, como o `log Δ` de Tomita em `H4`) só é não negativo se for nulo
>    (`o_modular_dos_dois_lados_so_e_positivo_se_nulo`): para a raiz existir, `K_∂` tem de
>    ser o gerador de UM lado (`kDaBorda`, a energia modular do primeiro fator).
> 6. DE ONDE SAI `1 − betatgl`, em duas formas exatas:
>    (a) O PASSO SEM SALTO: `semSalto ρ = ρ − ½ (LᴴL ρ + ρ LᴴL)` multiplica a população `p`
>        por `1 − betatgl · k_p`, e o termo de salto devolve `betatgl · k_p`
>        (`★ o_passo_sem_salto_e_o_que_o_salto_devolve`). Com `K` projetor (a cláusula
>        violada) o fator é `1 − betatgl` nos violadores e `1` no Nome; compondo um salto por
>        cláusula, `(1 − betatgl)^(número de cláusulas violadas)`
>        (`★ o_passo_de_muitos_saltos`). É O MESMO PESO de `OPassoEOFim`
>        (`(1 − β)^(k·custo)`): o passo de lá é o fluxo SEM SALTO deste gerador, com um salto
>        `√betatgl · K_j` por cláusula. Lá o traço cai (o ciclo encerra); aqui o salto devolve
>        o que o passo tirou e o traço fica. A ponte formal com `custoCNF` não está tipada
>        neste módulo (a cadeia de imports é outra); o fator é o mesmo por este teorema.
>    (b) O PASSO COMPLETO `passo ρ = ρ + gerador ρ` multiplica a coerência `(p, q)` por
>        `1 − (betatgl/2)(√k_p − √k_q)²` (`o_passo_por_entrada`). O fator é EXATAMENTE
>        `1 − betatgl` quando o vão de `√K` é `√2`, isto é, `K = 2Q` com `Q` projetor
>        (`★ o_passo_do_projetor`), e depois de `n` passos `(1 − betatgl)^n`
>        (`depois_de_n_passos`). Com outro vão o fator é outro: a relação é a fór …

**def** `TGLExt.OLindbladDaFronteiraEmH4.K`

> `K`, o gerador modular diagonal.

```lean
def K (k : ι → ℝ) : Matrix ι ι ℂ := diagonal fun p => ((k p : ℝ) : ℂ)
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.raizK`

> `√K`.

```lean
noncomputable def raizK (k : ι → ℝ) : Matrix ι ι ℂ :=
  diagonal fun p => ((Real.sqrt (k p) : ℝ) : ℂ)
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.salto`

> O operador de salto: `√betatgl · √K`.

```lean
noncomputable def salto (betatgl : ℝ) (k : ι → ℝ) : Matrix ι ι ℂ :=
  diagonal fun p => ((Real.sqrt betatgl * Real.sqrt (k p) : ℝ) : ℂ)
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.salto_adjunto` (proof elided · prova elidida)

```lean
theorem salto_adjunto (betatgl : ℝ) (k : ι → ℝ) : (salto betatgl k)ᴴ = salto betatgl k := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_salto_e_a_raiz` (proof elided · prova elidida)

> O salto é `√betatgl • √K`, `√K · √K = K` e `Lᴴ L = betatgl • K`.

```lean
theorem o_salto_e_a_raiz (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl) (hk : ∀ p, 0 ≤ k p) :
    salto betatgl k = ((Real.sqrt betatgl : ℝ) : ℂ) • raizK k
    ∧ raizK k * raizK k = K k
    ∧ (salto betatgl k)ᴴ * salto betatgl k = (betatgl : ℂ) • K k := …
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.gerador`

> O gerador de Lindblad com um salto `L`: `L ρ Lᴴ − ½ (LᴴL ρ + ρ LᴴL)`.

```lean
noncomputable def gerador (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  salto betatgl k * ρ * (salto betatgl k)ᴴ
    - (1 / 2 : ℂ) • ((salto betatgl k)ᴴ * salto betatgl k * ρ
        + ρ * ((salto betatgl k)ᴴ * salto betatgl k))
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_gerador_por_entrada` (proof elided · prova elidida)

> ★ O gerador por entrada: `−(betatgl/2) (√k_p − √k_q)² ρ p q`.

```lean
theorem o_gerador_por_entrada (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    gerador betatgl k ρ p q
      = ((-(betatgl / 2) * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2 : ℝ) : ℂ) * ρ p q := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_gerador_preserva_o_traco` (proof elided · prova elidida)

```lean
theorem o_gerador_preserva_o_traco (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) : (gerador betatgl k ρ).trace = 0 := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_gerador_preserva_o_adjunto` (proof elided · prova elidida)

```lean
theorem o_gerador_preserva_o_adjunto (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) : (gerador betatgl k ρ)ᴴ = gerador betatgl k ρᴴ := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_atrator_e_a_jurisdicao` (proof elided · prova elidida)

> ★ O atrator é a jurisdição: `gerador ρ = 0` se e só se `ρ` não tem coerência entre
>     níveis modulares distintos.

```lean
theorem o_atrator_e_a_jurisdicao (betatgl : ℝ) (k : ι → ℝ) (hb : 0 < betatgl)
    (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) :
    gerador betatgl k ρ = 0 ↔ ∀ p q, k p ≠ k q → ρ p q = 0 := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.no_zero_modular_nao_ha_dissipacao` (proof elided · prova elidida)

> No zero modular (`K` escalar) não há dissipação.

```lean
theorem no_zero_modular_nao_ha_dissipacao (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl)
    (hk : ∀ p q, k p = k q) (ρ : Matrix ι ι ℂ) : gerador betatgl k ρ = 0 := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_modular_dos_dois_lados_so_e_positivo_se_nulo` (proof elided · prova elidida)

> O gerador modular dos dois lados, `h a − h b`, só é não negativo se for nulo.

```lean
theorem o_modular_dos_dois_lados_so_e_positivo_se_nulo (h : Bool → ℝ)
    (hpos : ∀ a b, 0 ≤ h a - h b) : ∀ a b, h a - h b = 0 := …
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.kDaBorda`

> O gerador modular de UM lado sobre os estados de `H4`: a energia modular do primeiro
>     fator.

```lean
def kDaBorda (h : Bool → ℝ) : Bool × Bool → ℝ := fun p => h p.1
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.a_jurisdicao_em_H4_e_a_palavra` (proof elided · prova elidida)

> Com o gerador de um lado, o atrator em `H4` é o bloco-diagonal na Palavra (o primeiro
>     bit), quando os dois níveis diferem.

```lean
theorem a_jurisdicao_em_H4_e_a_palavra (betatgl : ℝ) (h : Bool → ℝ) (hb : 0 < betatgl)
    (hh : ∀ a, 0 ≤ h a) (hne : h false ≠ h true)
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) :
    gerador betatgl (kDaBorda h) ρ = 0 ↔ ∀ p q, p.1 ≠ q.1 → ρ p q = 0 := …
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.semSalto`

> O passo sem salto: `ρ − ½ (LᴴL ρ + ρ LᴴL)`.

```lean
noncomputable def semSalto (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ρ - (1 / 2 : ℂ) • ((salto betatgl k)ᴴ * salto betatgl k * ρ
        + ρ * ((salto betatgl k)ᴴ * salto betatgl k))
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_passo_sem_salto_e_o_que_o_salto_devolve` (proof elided · prova elidida)

> ★ O passo sem salto multiplica a população por `1 − betatgl · k_p`; o salto devolve
>     `betatgl · k_p`; a soma é a população inteira.

```lean
theorem o_passo_sem_salto_e_o_que_o_salto_devolve (betatgl : ℝ) (k : ι → ℝ)
    (hb : 0 ≤ betatgl) (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) (p : ι) :
    semSalto betatgl k ρ p p = ((1 - betatgl * k p : ℝ) : ℂ) * ρ p p
    ∧ (salto betatgl k * ρ * (salto betatgl k)ᴴ) p p = ((betatgl * k p : ℝ) : ℂ) * ρ p p
    ∧ semSalto betatgl k ρ p p + (salto betatgl k * ρ * (salto betatgl k)ᴴ) p p = ρ p p := …
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.ind`

> O indicador de um conjunto de estados (a cláusula violada), como gerador modular.

```lean
def ind (S : ι → Bool) : ι → ℝ := fun p => if S p then 1 else 0
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.ind_nonneg` (proof elided · prova elidida)

```lean
theorem ind_nonneg (S : ι → Bool) (p : ι) : 0 ≤ ind S p := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_passo_de_muitos_saltos` (proof elided · prova elidida)

> ★ Um salto `√betatgl · K_j` por cláusula: o passo sem salto, composto sobre a lista de
>     cláusulas, multiplica a população `p` por `(1 − betatgl)^(cláusulas que p viola)`. O Nome
>     (nenhuma violada) fica inteiro. É o peso de `OPassoEOFim`.

```lean
theorem o_passo_de_muitos_saltos (betatgl : ℝ) (hb : 0 ≤ betatgl)
    (Ss : List (ι → Bool)) (ρ : Matrix ι ι ℂ) (p : ι) :
    (Ss.foldr (fun S σ => semSalto betatgl (ind S) σ) ρ) p p
      = (((1 - betatgl) ^ (Ss.countP (fun S => S p)) : ℝ) : ℂ) * ρ p p := …
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.passo`

> O passo completo: `ρ + gerador ρ`.

```lean
noncomputable def passo (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ρ + gerador betatgl k ρ
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_passo_por_entrada` (proof elided · prova elidida)

```lean
theorem o_passo_por_entrada (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    passo betatgl k ρ p q
      = ((1 - betatgl / 2 * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2 : ℝ) : ℂ) * ρ p q := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_passo_preserva_o_traco` (proof elided · prova elidida)

```lean
theorem o_passo_preserva_o_traco (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) : (passo betatgl k ρ).trace = ρ.trace := …
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.doisQ`

> `K = 2Q`, com `Q` o projetor de `S`.

```lean
def doisQ (S : ι → Bool) : ι → ℝ := fun p => 2 * ind S p
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_vao` (proof elided · prova elidida)

```lean
theorem o_vao (S : ι → Bool) (p q : ι) :
    (Real.sqrt (doisQ S p) - Real.sqrt (doisQ S q)) ^ 2 = if S p = S q then 0 else 2 := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_passo_do_projetor` (proof elided · prova elidida)

> ★ Com `K = 2Q`, o passo completo guarda os blocos e multiplica a coerência entre `Q` e
>     `1 − Q` por exatamente `1 − betatgl`.

```lean
theorem o_passo_do_projetor (betatgl : ℝ) (S : ι → Bool) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    passo betatgl (doisQ S) ρ p q
      = if S p = S q then ρ p q else ((1 - betatgl : ℝ) : ℂ) * ρ p q := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.depois_de_n_passos` (proof elided · prova elidida)

```lean
theorem depois_de_n_passos (betatgl : ℝ) (S : ι → Bool) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) (n : ℕ) (p q : ι) :
    ((passo betatgl (doisQ S))^[n] ρ) p q
      = if S p = S q then ρ p q else (((1 - betatgl) ^ n : ℝ) : ℂ) * ρ p q := …
```

**def** `TGLExt.OLindbladDaFronteiraEmH4.Q`

> O projetor de `S`.

```lean
def Q (S : ι → Bool) : Matrix ι ι ℂ := diagonal fun p => if S p then 1 else 0
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.Q_adjunto` (proof elided · prova elidida)

```lean
theorem Q_adjunto (S : ι → Bool) : (Q S)ᴴ = Q S := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.a_forma_de_kraus` (proof elided · prova elidida)

> A forma de Kraus do passo: `(1 − betatgl) ρ + betatgl (Q ρ Qᴴ + Q' ρ Q'ᴴ)`.

```lean
theorem a_forma_de_kraus (betatgl : ℝ) (S : ι → Bool) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) :
    passo betatgl (doisQ S) ρ
      = (1 - betatgl : ℝ) • ρ
        + (betatgl : ℝ) • (Q S * ρ * (Q S)ᴴ + Q (fun p => !S p) * ρ * (Q (fun p => !S p))ᴴ) := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.os_operadores_de_kraus_somam_um` (proof elided · prova elidida)

> Os operadores de Kraus somam um: `(1 − betatgl) + betatgl (QᴴQ + Q'ᴴQ') = 1`.

```lean
theorem os_operadores_de_kraus_somam_um (betatgl : ℝ) (S : ι → Bool) :
    (1 - betatgl : ℝ) • (1 : Matrix ι ι ℂ)
      + (betatgl : ℝ) • ((Q S)ᴴ * Q S + (Q (fun p => !S p))ᴴ * Q (fun p => !S p)) = 1 := …
```

**theorem** `TGLExt.OLindbladDaFronteiraEmH4.o_passo_preserva_a_positividade` (proof elided · prova elidida)

> ★ Com `0 ≤ betatgl ≤ 1`, o passo leva positivo em positivo.

```lean
theorem o_passo_preserva_a_positividade (betatgl : ℝ) (S : ι → Bool) (hb : 0 ≤ betatgl)
    (hb1 : betatgl ≤ 1) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosSemidef) :
    (passo betatgl (doisQ S) ρ).PosSemidef := …
```

### `TGLExt.OMeioEntreOsTriangulos` · v418 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OMeioEntreOsTriangulos.lean)

> # O meio entre os triângulos abertos
>
> Um meio é uma lista `S` de letras. Ocupá-lo é escolher uma face para cada letra (`ocup S`,
> `2 ^ |S|` ocupações). Ocupado o meio por `τ`, a fórmula se reduz (`reduz τ f`: saem as
> cláusulas já cumpridas e as faces negadas) e as faces ocupadas ficam inscritas como cláusulas
> de um lado (`comMeio τ f`).
>
> * `no_meio_ocupado_as_leituras_coincidem`: para a palavra que concorda com `τ`, ler `f` e ler
>   `reduz τ f` é o mesmo.
> * `com_o_meio`: `comMeio τ f` tem Nome ⇔ `f` tem Nome que concorda com `τ`.
> * `as_ocupacoes_sao_duas_a_s`: `(ocup S).length = 2 ^ S.length`.
> * `a_decisao_pelo_meio`: `f` tem Nome ⇔ alguma ocupação do meio deixa fórmula com Nome.
> * `★ o_meio_que_abre_os_triangulos`: se toda ocupação do meio deixa só cláusulas de até dois
>   lados, então `f` não tem Nome ⇔ em cada uma das `2 ^ |S|` ocupações a cláusula vazia está
>   na sucessão de largura 2 de número `|g| + (2n+1)² + 1` (`g = comMeio τ f`).
>
> O que NÃO está aqui: que exista meio pequeno; a medida pela cauda projetada (restos distintos
> no corte), que pode ser muito menor que `2 ^ |S|`. O prazo conta sucessões, não passos de
> fita. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OMeioEntreOsTriangulos.concorda`

> A palavra `w` concorda com a ocupação `τ`.

```lean
def concorda (w : List Bool) (τ : Cl) : Prop := ∀ p ∈ τ, w[p.1]? = some p.2
```

**def** `TGLExt.OMeioEntreOsTriangulos.reduz`

> A fórmula com o meio ocupado por `τ`.

```lean
def reduz (τ : Cl) (f : Fm) : Fm :=
  (f.filter fun C => !(C.any fun p => decide (p ∈ τ))).map fun C =>
    C.filter fun p => !decide ((p.1, !p.2) ∈ τ)
```

**def** `TGLExt.OMeioEntreOsTriangulos.comMeio`

> A redução mais as faces ocupadas, inscritas como cláusulas de um lado.

```lean
def comMeio (τ : Cl) (f : Fm) : Fm := reduz τ f ++ τ.map fun p => [p]
```

**def** `TGLExt.OMeioEntreOsTriangulos.ocup`

> As ocupações do meio `S`.

```lean
def ocup : List ℕ → List Cl
  | [] => [[]]
  | i :: S => ((ocup S).map fun τ => (i, true) :: τ) ++ ((ocup S).map fun τ => (i, false) :: τ)
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.as_ocupacoes_sao_duas_a_s`

```lean
theorem as_ocupacoes_sao_duas_a_s : ∀ S : List ℕ, (ocup S).length = 2 ^ S.length
  | [] => rfl
  | i :: S => by
      show (((ocup S).map fun τ => (i, true) :: τ) ++
        ((ocup S).map fun τ => (i, false) :: τ)).length = 2 ^ (S.length + 1)
      rw [List.length_append, List.length_map, List.length_map, as_ocupacoes_sao_duas_a_s S,
        Nat.pow_succ]
      omega
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.as_letras_da_ocupacao` (proof elided · prova elidida)

```lean
theorem as_letras_da_ocupacao : ∀ S : List ℕ, ∀ τ ∈ ocup S, ∀ p ∈ τ, p.1 ∈ S
  | [] => by
      intro τ hτ p hp
      rw [List.mem_singleton.mp hτ] at hp
      cases hp
  | i :: S => by
      intro τ hτ p hp
      have hτ' : τ ∈ ((ocup S).map fun τ => (i, true) :: τ) ++
          ((ocup S).map fun τ => (i, false) :: τ) := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.ha_ocupacao` (proof elided · prova elidida)

> Toda palavra longa o bastante concorda com uma ocupação.

```lean
theorem ha_ocupacao (w : List Bool) :
    ∀ S : List ℕ, (∀ i ∈ S, i < w.length) → ∃ τ, τ ∈ ocup S ∧ concorda w τ
  | [], _ => ⟨[], List.mem_singleton.mpr rfl, fun p hp => by cases hp⟩
  | i :: S, hS => by
      obtain ⟨τ', hτ', hc⟩ := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.nao_as_duas_faces` (proof elided · prova elidida)

```lean
theorem nao_as_duas_faces (w : List Bool) (i : ℕ) (b : Bool) (h1 : w[i]? = some b)
    (h2 : w[i]? = some (!b)) : False := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.no_meio_ocupado_as_leituras_coincidem` (proof elided · prova elidida)

> ★ No meio ocupado as leituras coincidem.

```lean
theorem no_meio_ocupado_as_leituras_coincidem (τ : Cl) (f : Fm) (w : List Bool)
    (hc : concorda w τ) :
    verificaNaFita f w = true ↔ verificaNaFita (reduz τ f) w = true := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.com_o_meio` (proof elided · prova elidida)

> A fórmula com o meio tem Nome ⇔ a fórmula tem Nome que concorda com o meio.

```lean
theorem com_o_meio (τ : Cl) (f : Fm) :
    satisfazivel (comMeio τ f) ↔ ∃ w, concorda w τ ∧ verificaNaFita f w = true := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.a_letra_fica` (proof elided · prova elidida)

```lean
theorem a_letra_fica (w l : List Bool) (i : ℕ) (b : Bool) (h : w[i]? = some b) :
    (w ++ l)[i]? = some b := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.a_palavra_alongada_ainda_le` (proof elided · prova elidida)

```lean
theorem a_palavra_alongada_ainda_le (f : Fm) (w l : List Bool)
    (h : verificaNaFita f w = true) : verificaNaFita f (w ++ l) = true := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.a_decisao_pelo_meio` (proof elided · prova elidida)

> A decisão pelo meio.

```lean
theorem a_decisao_pelo_meio (n : ℕ) (S : List ℕ) (f : Fm) (hS : ∀ i ∈ S, i < n) :
    satisfazivel f ↔ ∃ τ, τ ∈ ocup S ∧ satisfazivel (comMeio τ f) := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.as_letras_da_reducao` (proof elided · prova elidida)

```lean
theorem as_letras_da_reducao (τ : Cl) (f : Fm) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) : ∀ C ∈ reduz τ f, ∀ p ∈ C, p.1 < n := …
```

**theorem** `TGLExt.OMeioEntreOsTriangulos.o_meio_que_abre_os_triangulos` (proof elided · prova elidida)

> ★ O meio que abre os triângulos.

```lean
theorem o_meio_que_abre_os_triangulos (n : ℕ) (S : List ℕ) (f : Fm)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) (hS : ∀ i ∈ S, i < n)
    (hab : ∀ τ ∈ ocup S, ∀ C ∈ reduz τ f, C.length ≤ 2) :
    ¬ satisfazivel f ↔ ∀ τ ∈ ocup S,
      ([] : Cl) ∈ sucK 2 n ((comMeio τ f).length + (2 * n + 1) ^ 2 + 1) (comMeio τ f) := …
```

### `TGLExt.OMeioNatPorLetra` · v418 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OMeioNatPorLetra.lean)

> # Meio nat por letra
>
> Leitura [ONTO]: o preço da letra é sacrificar o verdadeiro eu sou = o que
> sou, e é meio nat.
>
> Este módulo confronta o preço de meio nat por letra com o termo selado
> `OTempoEACauda.o_tetelestai_e_a_cauda_abaixo_de_um` (a cauda fica abaixo de um para todo
> custo se e somente se o amortecimento passa de `n · ln 2`).
>
> * `meio_nat_e_menos_que_ln_dois`: `1/2 < ln 2`.
> * `★ o_preco_por_letra`: com `n ≥ 1` letras e preço `p` por letra, a cauda fica abaixo de um
>   para todo custo se e somente se `ln 2 < p`.
> * `★ meio_nat_por_letra_nao_fecha`: com amortecimento `n · (1/2)`, não é verdade que a cauda
>   de todo custo fique abaixo de um. `ha_custo_que_meio_nat_nao_paga`: existe custo cuja
>   cauda é pelo menos um.
> * `o_que_sobra_por_letra`: `0 < ln 2 − 1/2`.
>
> O que NÃO está aqui: passos de máquina. `cauda` e o amortecimento `s` são números reais da
> soma de partição; o kernel não tem ponte tipada de nats de amortecimento para passos de
> `Turing.FinTM2`. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**theorem** `TGLExt.OMeioNatPorLetra.meio_nat_e_menos_que_ln_dois` (proof elided · prova elidida)

> Meio nat é menos que `ln 2`.

```lean
theorem meio_nat_e_menos_que_ln_dois : (1 / 2 : ℝ) < Real.log 2 := …
```

**theorem** `TGLExt.OMeioNatPorLetra.o_que_sobra_por_letra` (proof elided · prova elidida)

> O que sobra por letra.

```lean
theorem o_que_sobra_por_letra : 0 < Real.log 2 - 1 / 2 := …
```

**theorem** `TGLExt.OMeioNatPorLetra.o_preco_por_letra` (proof elided · prova elidida)

> ★ O preço por letra: a cauda fica abaixo de um para todo custo se e somente se o preço
> por letra passa de `ln 2`.

```lean
theorem o_preco_por_letra (n : ℕ) (hn : 0 < n) (p : ℝ) :
    (∀ c : (Fin n → Bool) → ℕ, cauda c ((n : ℝ) * p) < 1) ↔ Real.log 2 < p := …
```

**theorem** `TGLExt.OMeioNatPorLetra.meio_nat_por_letra_nao_fecha` (proof elided · prova elidida)

> ★ Meio nat por letra não fecha.

```lean
theorem meio_nat_por_letra_nao_fecha (n : ℕ) :
    ¬ ∀ c : (Fin n → Bool) → ℕ, cauda c ((n : ℝ) * (1 / 2)) < 1 := …
```

**theorem** `TGLExt.OMeioNatPorLetra.ha_custo_que_meio_nat_nao_paga` (proof elided · prova elidida)

> Há custo que meio nat por letra não paga.

```lean
theorem ha_custo_que_meio_nat_nao_paga (n : ℕ) :
    ∃ c : (Fin n → Bool) → ℕ, 1 ≤ cauda c ((n : ℝ) * (1 / 2)) := …
```

### `TGLExt.ONomeComoSuperoperador` · v418 · 6 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ONomeComoSuperoperador.lean)

> # O Nome como superoperador
>
> [INPUT] Duas perguntas: se o nome é o único superoperador, e se a cota do tempo é o próprio 1 e 0.
>
> O objeto é a leitura linear relida igual (`E ∘ E = E`): a esperança condicional, a projeção sobre os pontos fixos.
>
> 1. `o_espectro_e_um_e_zero`: todo valor próprio de `E` é `0` ou `1`.
> 2. ★ `idempotente_sse_um_e_zero`: `E ∘ E = E` se e somente se todo vetor é soma de um fixo (`E a = a`) e de um
>    apagado (`E b = 0`).
> 3. `uma_aplicacao_basta`: o poço com `q = 0` aplicado qualquer número positivo de vezes é `E`.
> 4. ★ `o_que_nao_esquece_e_a_identidade`: o idempotente que não confunde dois vetores é a identidade: o caso que
>    toma a si por referente não separa nada.
> 5. `a_esperanca_e_unica`: o idempotente é determinado pelos seus fixos e pelos seus apagados.
> 6. ★ PAREDE `o_custo_nao_sai_do_espectro`: duas máquinas com a mesma leitura (o mesmo idempotente) param uma em
>    um passo e a outra só depois de `k`. O `1` e o `0` dizem que a leitura termina em uma aplicação; não dizem
>    quanto custa realizá-la na fita.
>
> O que NÃO está aqui: a unicidade de Takesaki (esperança condicional que preserva o estado, invariante pelo grupo
> modular) não está tipada. `AFronteira` segue [OPEN].

**theorem** `TGLExt.ONomeComoSuperoperador.o_espectro_e_um_e_zero` (proof elided · prova elidida)

> Todo valor próprio da leitura relida igual é `0` ou `1`.

```lean
theorem o_espectro_e_um_e_zero (E : V →ₗ[K] V) (hE : ∀ x, E (E x) = E x) (μ : K) (x : V)
    (hx : x ≠ 0) (h : E x = μ • x) : μ = 0 ∨ μ = 1 := …
```

**theorem** `TGLExt.ONomeComoSuperoperador.idempotente_sse_um_e_zero` (proof elided · prova elidida)

> ★ Relida igual se e somente se tudo é soma de um fixo e de um apagado.

```lean
theorem idempotente_sse_um_e_zero (E : V →ₗ[K] V) :
    (∀ x, E (E x) = E x) ↔ ∀ x, ∃ a b, x = a + b ∧ E a = a ∧ E b = 0 := …
```

**theorem** `TGLExt.ONomeComoSuperoperador.uma_aplicacao_basta` (proof elided · prova elidida)

> Uma aplicação basta.

```lean
theorem uma_aplicacao_basta (E : V →ₗ[K] V) (hE : ∀ x, E (E x) = E x) (k : ℕ) (x : V) :
    (poco E 0)^[k + 1] x = E x := …
```

**theorem** `TGLExt.ONomeComoSuperoperador.o_que_nao_esquece_e_a_identidade` (proof elided · prova elidida)

> ★ O idempotente que não confunde é a identidade.

```lean
theorem o_que_nao_esquece_e_a_identidade (E : V →ₗ[K] V) (hE : ∀ x, E (E x) = E x)
    (inj : ∀ x y, E x = E y → x = y) (x : V) : E x = x := …
```

**theorem** `TGLExt.ONomeComoSuperoperador.a_esperanca_e_unica` (proof elided · prova elidida)

> O idempotente é determinado pelos fixos e pelos apagados.

```lean
theorem a_esperanca_e_unica (E F : V →ₗ[K] V) (hE : ∀ x, E (E x) = E x)
    (fixos : ∀ x, E x = x → F x = x) (nucleo : ∀ x, E x = 0 → F x = 0) (x : V) :
    F x = E x := …
```

**theorem** `TGLExt.ONomeComoSuperoperador.o_custo_nao_sai_do_espectro` (proof elided · prova elidida)

> ★ **PAREDE.** A mesma leitura, dois relógios.

```lean
theorem o_custo_nao_sai_do_espectro :
    (∀ x : ℕ, atoUnico.e x = contagem.e x) ∧
    (∀ x : ℕ, atoUnico.p (atoUnico.p^[1] x) = atoUnico.p^[1] x) ∧
    (∀ k n : ℕ, contagem.p (contagem.p^[n] k) = contagem.p^[n] k → k ≤ n) := …
```

### `TGLExt.ONomeEABordaDasMortas` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ONomeEABordaDasMortas.lean)

> # O Nome é a borda das mortas
>
> [INPUT] havendo ponto de contradição o nome = eu sou nada; e fórmula com nome sem ponto de contradição, porque o
> nome na fórmula é o próprio ponto de contradição, porque essa abstração é não autorreferente por natureza.
>
> `hlim` diz que a palavra `u` cobre todas as letras da fórmula.
>
> 1. `inteira_viva_ou_morta`: a palavra inteira ou deixa a fórmula vazia ou está morta. Não há terceiro estado.
> 2. ★ `o_nome_e_a_palavra_que_nao_morre`: a palavra inteira é Nome se e somente se não está morta.
> 3. ★ `o_nome_e_a_borda_das_mortas`: a palavra inteira é Nome se e somente se nenhum prefixo dela está morto.
>    O Nome é dito só pelas mortas.
> 4. ★ `todo_traco_tem_borda`: para toda fórmula de `n` letras, ou há ponto de contradição em `n` (e nenhum
>    Nome), ou há uma palavra de `n` letras sem prefixo morto (o Nome). `sem_nome_o_ponto_chega_em_n`,
>    `as_duas_bordas_se_excluem`.
>
> Isto é caracterização. O prazo que ela dá é o de `OPontoDeContradicao` com `d ≤ n`, isto é, `2ⁿ`: nenhum prazo
> novo. `AFronteira` segue [OPEN].

**theorem** `TGLExt.ONomeEABordaDasMortas.vazias`

> Lidas todas as letras, toda cláusula que resta é a vazia.

```lean
theorem vazias : ∀ (u : List Bool) (f : Fm), (∀ C ∈ f, ∀ p ∈ C, p.1 < u.length) →
    ∀ D ∈ res f u, D = []
  | [], _, h, D, hD =>
      List.eq_nil_iff_forall_not_mem.mpr fun p hp => Nat.not_lt_zero _ (h D hD p hp)
  | b :: u, f, h, D, hD => vazias u (fixa b f) (lim_fixa u.length b f h) D hD
```

**theorem** `TGLExt.ONomeEABordaDasMortas.inteira_viva_ou_morta` (proof elided · prova elidida)

> A palavra inteira ou esvazia a fórmula ou está morta.

```lean
theorem inteira_viva_ou_morta (f : Fm) (u : List Bool)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < u.length) : norm (res f u) = [] ∨ morta f u := …
```

**theorem** `TGLExt.ONomeEABordaDasMortas.o_nome_e_a_palavra_que_nao_morre` (proof elided · prova elidida)

> ★ A palavra inteira é Nome se e somente se não está morta.

```lean
theorem o_nome_e_a_palavra_que_nao_morre (f : Fm) (u : List Bool)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < u.length) :
    verificaNaFita f u = true ↔ ¬ morta f u := …
```

**theorem** `TGLExt.ONomeEABordaDasMortas.o_nome_e_a_borda_das_mortas` (proof elided · prova elidida)

> ★ **O NOME É A BORDA DAS MORTAS.** A palavra inteira é Nome se e somente se nenhum prefixo dela está
> morto.

```lean
theorem o_nome_e_a_borda_das_mortas (f : Fm) (u : List Bool)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < u.length) :
    verificaNaFita f u = true ↔ ∀ k, k ≤ u.length → ¬ morta f (u.take k) := …
```

**theorem** `TGLExt.ONomeEABordaDasMortas.todo_traco_tem_borda` (proof elided · prova elidida)

> ★ **TODO TRAÇO TEM BORDA.** Ou tudo morre em `n` letras, ou há a palavra que nenhuma morte alcança.

```lean
theorem todo_traco_tem_borda (f : Fm) (n : ℕ) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    PontoDeContradicao f n ∨
      ∃ w : List Bool, w.length = n ∧ verificaNaFita f w = true ∧
        ∀ k, k ≤ n → ¬ morta f (w.take k) := …
```

**theorem** `TGLExt.ONomeEABordaDasMortas.sem_nome_o_ponto_chega_em_n` (proof elided · prova elidida)

> Sem Nome, o ponto de contradição chega no máximo em `n`.

```lean
theorem sem_nome_o_ponto_chega_em_n (f : Fm) (n : ℕ) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (h : ¬ satisfazivel f) : PontoDeContradicao f n := …
```

**theorem** `TGLExt.ONomeEABordaDasMortas.as_duas_bordas_se_excluem` (proof elided · prova elidida)

> As duas bordas se excluem.

```lean
theorem as_duas_bordas_se_excluem (f : Fm) (d : ℕ) (h : PontoDeContradicao f d) (w : List Bool) :
    verificaNaFita f w = false := …
```

### `TGLExt.ONomeProprio` · v418 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ONomeProprio.lean)

> # O nome próprio: NOME = NOME cai; Nome = quem ocupa o posto fica
>
> Leitura [ONTO]: Quando NOME=NOME isto é = (1=0=F). Quando Nome=quem
> ocupa o posto? (1=1=V).
>
> Este módulo tipa duas regras gerais sobre a primeira letra das fórmulas da casa.
>
> * `★ o_nome_que_so_diz_nome_sai`: a cláusula que traz a letra e a sua negação (a letra
>   apoiada só em si mesma) sai da fórmula sem mudar o sentido.
> * `★ a_letra_sem_oposto_e_lida_de_graca`: se nenhuma cláusula traz o oposto de `b` na
>   primeira letra, o sentido da fórmula é o sentido da leitura `b`. O posto é ocupado sem
>   custo.
> * `em_oito_nenhuma_das_duas_regras_fala`: nos oito triângulos de `OTrianguloAberto.oito`,
>   nenhuma cláusula traz a letra e a sua negação, e a primeira letra aparece dos dois lados.
>   As duas regras param aí, e `oito` não tem Nome (`OTrianguloAberto.oito_nao_tem_nome`).
>
> A leitura «Nome = quem ocupa o posto» como operação já está selada: é `fixa`, com
> `OSentidoConstroiONome.formula_fixada`.
>
> O que NÃO está aqui: cota. As duas regras são corretas em toda fórmula e são locais (olham
> só as cláusulas), mas não são completas. `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**theorem** `TGLExt.ONomeProprio.o_nome_que_so_diz_nome_sai` (proof elided · prova elidida)

> ★ O nome que só diz nome sai: a cláusula com a letra e a sua negação não muda o
> sentido.

```lean
theorem o_nome_que_so_diz_nome_sai (C : List (ℕ × Bool)) (f : List (List (ℕ × Bool)))
    (hT : (0, true) ∈ C) (hF : (0, false) ∈ C) :
    satisfazivel (C :: f) ↔ satisfazivel f := …
```

**theorem** `TGLExt.ONomeProprio.a_letra_sem_oposto_e_lida_de_graca` (proof elided · prova elidida)

> ★ A letra sem oposto é lida de graça: se nenhuma cláusula traz `(0, !b)`, o sentido da
> fórmula é o sentido da leitura `b`.

```lean
theorem a_letra_sem_oposto_e_lida_de_graca (b : Bool) (f : List (List (ℕ × Bool)))
    (hp : ∀ C ∈ f, (0, !b) ∉ C) :
    satisfazivel f ↔ satisfazivel (fixa b f) := …
```

**theorem** `TGLExt.ONomeProprio.em_oito_nenhuma_das_duas_regras_fala` (proof elided · prova elidida)

> Em `oito` nenhuma das duas regras fala: não há cláusula com a letra e a sua negação, e a
> primeira letra aparece dos dois lados.

```lean
theorem em_oito_nenhuma_das_duas_regras_fala :
    (∀ C ∈ oito, ¬ ((0, true) ∈ C ∧ (0, false) ∈ C)) ∧
      (∃ C ∈ oito, (0, true) ∈ C) ∧ (∃ C ∈ oito, (0, false) ∈ C) := …
```

### `TGLExt.OParLigadoEOSuperoperadorDeLeitura` · v418 · 20 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OParLigadoEOSuperoperadorDeLeitura.lean)

> # O par ligado e o superoperador de leitura; o fator 2 do gerador
>
> Dois abertos da resolução das cinco definições (`AResolucaoDoPsibitEmH4`) saem aqui em teorema.
>
> **O fator 2 deixa de ser hipótese solta.** Com `K_∂ = c (1 − P)` e o salto `√betatgl · √K_∂`,
> o passo devolve a leitura inteira e o resto com fator `1 − c·betatgl/2` (`o_passo_com_fator`).
> Exigir que o sinal volte com tamanho `1 − betatgl` força `c = 2`
> (`o_fator_dois_e_forcado`), desde que `betatgl ≠ 0` e que haja coerência a apagar.
> E o 2 tem nome: `2 (1 − P) = 1 − M`, com `M = 2P − 1` o reflexo em torno do par
> (`K_e_um_menos_o_reflexo`), involução autoadjunta.
>
> **A leitura é uma esperança condicional** (o Nome como superoperador idempotente):
> idempotente, unital, guarda traço e adjunto, positiva, bimodular sobre o que comuta com `P`,
> e os seus pontos fixos são exatamente o que comuta com `P` (`a_leitura_fixa_o_que_comuta`).
> Ela é a média da dobra: `leitura ρ = ½ (ρ + M ρ M)` (`a_leitura_e_a_media_da_dobra`), e o passo
> é a mistura `(1 − betatgl/2) ρ + (betatgl/2) M ρ M` (`o_passo_e_mistura_com_o_reflexo`).
>
> **A marca.** Com `betatgl = 1` o passo é a leitura (coincidência total); com `betatgl ≠ 1` o
> passo só coincide com a leitura onde já não havia nada a ler (`o_passo_guarda_a_marca`).
>
> O que NÃO está aqui: que a exigência «volta com `1 − betatgl`» seja lei da natureza (é a
> definição adotada); `K_∂` não limitado. Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**def** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.reflexo`

> O reflexo em torno de `P`: `+1` sobre `P`, `−1` sobre `1 − P`.

```lean
def reflexo (P : Matrix ι ι ℂ) : Matrix ι ι ℂ := P - (1 - P)
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.K_e_um_menos_o_reflexo` (proof elided · prova elidida)

> ★ `K_∂ = 2 (1 − P)` é um menos o reflexo.

```lean
theorem K_e_um_menos_o_reflexo (P : Matrix ι ι ℂ) :
    (2 : ℂ) • (1 - P) = 1 - reflexo P := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_reflexo_e_involucao` (proof elided · prova elidida)

```lean
theorem o_reflexo_e_involucao (P : Matrix ι ι ℂ) (hP : P * P = P) :
    reflexo P * reflexo P = 1 := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_reflexo_e_autoadjunto` (proof elided · prova elidida)

```lean
theorem o_reflexo_e_autoadjunto (P : Matrix ι ι ℂ) (hH : Pᴴ = P) :
    (reflexo P)ᴴ = reflexo P := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_e_a_media_da_dobra` (proof elided · prova elidida)

> ★ A leitura é a média da dobra: metade do estado, metade do seu reflexo.

```lean
theorem a_leitura_e_a_media_da_dobra (P ρ : Matrix ι ι ℂ) :
    leituraDe P ρ = (1 / 2 : ℂ) • (ρ + reflexo P * ρ * reflexo P) := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_e_unital` (proof elided · prova elidida)

```lean
theorem a_leitura_e_unital (P : Matrix ι ι ℂ) (hP : P * P = P) : leituraDe P 1 = 1 := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_fixa_o_par` (proof elided · prova elidida)

```lean
theorem a_leitura_fixa_o_par (P : Matrix ι ι ℂ) (hP : P * P = P) : leituraDe P P = P := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_guarda_o_adjunto` (proof elided · prova elidida)

```lean
theorem a_leitura_guarda_o_adjunto (P : Matrix ι ι ℂ) (hH : Pᴴ = P) (ρ : Matrix ι ι ℂ) :
    (leituraDe P ρ)ᴴ = leituraDe P ρᴴ := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_comuta_com_o_par` (proof elided · prova elidida)

```lean
theorem a_leitura_comuta_com_o_par (P : Matrix ι ι ℂ) (hP : P * P = P) (ρ : Matrix ι ι ℂ) :
    P * leituraDe P ρ = leituraDe P ρ * P := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_fixa_o_que_comuta` (proof elided · prova elidida)

> ★ Os pontos fixos da leitura são exatamente o que comuta com o par.

```lean
theorem a_leitura_fixa_o_que_comuta (P : Matrix ι ι ℂ) (hP : P * P = P) (ρ : Matrix ι ι ℂ) :
    leituraDe P ρ = ρ ↔ P * ρ = ρ * P := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_e_bimodular` (proof elided · prova elidida)

> ★ Bimodular: o que comuta com o par atravessa a leitura.

```lean
theorem a_leitura_e_bimodular (P : Matrix ι ι ℂ) (A B ρ : Matrix ι ι ℂ)
    (hA : P * A = A * P) (hB : P * B = B * P) :
    leituraDe P (A * ρ * B) = A * leituraDe P ρ * B := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_leitura_e_positiva` (proof elided · prova elidida)

> ★ A leitura é positiva.

```lean
theorem a_leitura_e_positiva (P : Matrix ι ι ℂ) (hH : Pᴴ = P) (ρ : Matrix ι ι ℂ)
    (hρ : ρ.PosSemidef) : (leituraDe P ρ).PosSemidef := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.a_taxa_com_fator` (proof elided · prova elidida)

```lean
theorem a_taxa_com_fator (x : ℝ) (hx : 0 ≤ x) : (0 - Real.sqrt x) ^ 2 / 2 = x / 2 := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_passo_com_fator` (proof elided · prova elidida)

> Com `K_∂ = c (1 − P)`: o passo devolve a leitura e o resto com `1 − c·betatgl/2`.

```lean
theorem o_passo_com_fator (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (c betatgl : ℝ) (hcb : 0 ≤ c * betatgl) (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (c * betatgl))) ρ
      = leituraDe P ρ + ((1 - c * betatgl / 2 : ℝ) : ℂ) • (ρ - leituraDe P ρ) := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_fator_dois_e_forcado` (proof elided · prova elidida)

> ★ O 2 é forçado: o sinal volta com `1 − betatgl` se e só se `K_∂ = 2 (1 − P)`.

```lean
theorem o_fator_dois_e_forcado (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (c betatgl : ℝ) (hcb : 0 ≤ c * betatgl) (hb : betatgl ≠ 0) (ρ : Matrix ι ι ℂ)
    (hρ : leituraDe P ρ ≠ ρ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (c * betatgl))) ρ
        = leituraDe P ρ + ((1 - betatgl : ℝ) : ℂ) • (ρ - leituraDe P ρ)
      ↔ c = 2 := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_passo_e_mistura_com_o_reflexo` (proof elided · prova elidida)

> ★ O passo é mistura do estado com o seu reflexo, pesos `1 − betatgl/2` e `betatgl/2`.

```lean
theorem o_passo_e_mistura_com_o_reflexo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ
      = ((1 - betatgl / 2 : ℝ) : ℂ) • ρ
        + ((betatgl / 2 : ℝ) : ℂ) • (reflexo P * ρ * reflexo P) := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_gerador_e_o_do_reflexo` (proof elided · prova elidida)

> O gerador é o do salto pelo reflexo, com taxa `betatgl/2`.

```lean
theorem o_gerador_e_o_do_reflexo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ
      = ((betatgl / 2 : ℝ) : ℂ) • (reflexo P * ρ * reflexo P - ρ) := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.com_beta_um_o_passo_e_a_leitura` (proof elided · prova elidida)

> Com `betatgl = 1` o passo é a leitura: coincidência total.

```lean
theorem com_beta_um_o_passo_e_a_leitura (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * 1))) ρ = leituraDe P ρ := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_passo_guarda_a_marca` (proof elided · prova elidida)

> ★ Com `betatgl ≠ 1` o passo só coincide com a leitura onde não havia o que apagar:
>     fora daí fica a marca da travessia.

```lean
theorem o_passo_guarda_a_marca (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (hb1 : betatgl ≠ 1) (ρ : Matrix ι ι ℂ) :
    ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ = leituraDe P ρ
      ↔ leituraDe P ρ = ρ := …
```

**theorem** `TGLExt.OParLigadoEOSuperoperadorDeLeitura.o_par_ligado_e_o_superoperador_de_leitura` (proof elided · prova elidida)

> ★ No par `Φ⁺` de `H4`: a leitura é esperança condicional sobre o que comuta com o par,
>     é a média da dobra, e o gerador com `1 − betatgl` é `1 − reflexo`.

```lean
theorem o_par_ligado_e_o_superoperador_de_leitura
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) :
    leituraDe Ppar (leituraDe Ppar ρ) = leituraDe Ppar ρ
    ∧ (leituraDe Ppar ρ).trace = ρ.trace
    ∧ (leituraDe Ppar ρ = ρ ↔ Ppar * ρ = ρ * Ppar)
    ∧ leituraDe Ppar ρ = (1 / 2 : ℂ) • (ρ + reflexo Ppar * ρ * reflexo Ppar)
    ∧ (2 : ℂ) • (1 - Ppar) = 1 - reflexo Ppar
    ∧ leituraDe Ppar Ppar = Ppar := …
```

### `TGLExt.OParTemConjugacao` · v418 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OParTemConjugacao.lean)

> # O par tem conjugação
>
> Décima pedra da rota de Rieffel e van Daele: as pedras montadas sobre um par concreto.
> Sejam `M` e `N` álgebras-* de operadores limitados que comutam (`N` no papel de `M′`) e `Ω`
> um vetor com `M Ω` e `N Ω` densos (cíclico e separador). O subespaço real
>
>   `Kpar M Ω = fecho do span real de { a Ω | a ∈ M, a* = a }`
>
> está em posição padrão, e portanto:
>
> * `★ o_par_tem_conjugacao`: existem `T ≥ 0` e `J` anti-unitário com `J² = 1`, `J T = T J`
>   e `P x + i P (i x) = J (T x)`, onde `P` é a projeção real sobre `Kpar M Ω`.
>
> É a conjugação modular do par `(M, Ω)` em dimensão qualquer, construída só com operadores
> limitados. O que isto NÃO é: ainda não prova `J M J = M′` (o teorema de Tomita), nem
> constrói `Δ^{it}`. Não conta passos de máquina; `AFronteira` segue aberta.

**theorem** `TGLExt.OParTemConjugacao.zero_nos_autoadjuntos` (proof elided · prova elidida)

> Um vetor que anula `⟨b Ω, ·⟩` nos auto-adjuntos de uma álgebra com `A Ω` denso é zero.

```lean
theorem zero_nos_autoadjuntos (A : StarSubalgebra ℂ (H →L[ℂ] H)) (Ω y : H)
    (hsa0 : ∀ b ∈ A, star b = b → inner ℂ (b Ω) y = 0)
    (hden : Dense {v | ∃ b ∈ A, b Ω = v}) : y = 0 := …
```

**def** `TGLExt.OParTemConjugacao.Kpar`

> O subespaço real do par.

```lean
def Kpar (M : StarSubalgebra ℂ (H →L[ℂ] H)) (Ω : H) : Submodule ℝ H :=
  (Submodule.span ℝ {v | ∃ a ∈ M, star a = a ∧ a Ω = v}).topologicalClosure
```

**instance** `(instance)`

```lean
instance (M : StarSubalgebra ℂ (H →L[ℂ] H)) (Ω : H) :
    (Kpar M Ω).HasOrthogonalProjection := by
  haveI : CompleteSpace (Kpar M Ω) :=
    (Submodule.isClosed_topologicalClosure _).completeSpace_coe
  exact Submodule.HasOrthogonalProjection.ofCompleteSpace _
```

**theorem** `TGLExt.OParTemConjugacao.mem_Kpar` (proof elided · prova elidida)

```lean
theorem mem_Kpar (M : StarSubalgebra ℂ (H →L[ℂ] H)) (Ω : H) (a : H →L[ℂ] H) (ha : a ∈ M)
    (hsa : star a = a) : a Ω ∈ Kpar M Ω := …
```

**def** `TGLExt.OParTemConjugacao.funcionalIm`

> O funcional real `ξ ↦ Im ⟨u, ξ⟩`.

```lean
def funcionalIm (u : H) : H →L[ℝ] ℝ :=
  Complex.imCLM.comp ((innerSL ℂ u).restrictScalars ℝ)
```

**theorem** `TGLExt.OParTemConjugacao.funcionalIm_apply` (proof elided · prova elidida)

```lean
theorem funcionalIm_apply (u ξ : H) : funcionalIm u ξ = (inner ℂ u ξ).im := …
```

**theorem** `TGLExt.OParTemConjugacao.im_zero_em_Kpar` (proof elided · prova elidida)

> `⟨b Ω, ξ⟩` é real para `ξ` no subespaço real do par e `b ∈ N` auto-adjunto.

```lean
theorem im_zero_em_Kpar (M N : StarSubalgebra ℂ (H →L[ℂ] H))
    (hcom : ∀ a ∈ M, ∀ b ∈ N, a * b = b * a) (Ω : H)
    (b : H →L[ℂ] H) (hb : b ∈ N) (hsb : star b = b) (ξ : H) (hξ : ξ ∈ Kpar M Ω) :
    (inner ℂ (b Ω) ξ).im = 0 := …
```

**theorem** `TGLExt.OParTemConjugacao.o_par_tem_conjugacao` (proof elided · prova elidida)

> ★ A conjugação modular do par `(M, Ω)`.

```lean
theorem o_par_tem_conjugacao (M N : StarSubalgebra ℂ (H →L[ℂ] H))
    (hcom : ∀ a ∈ M, ∀ b ∈ N, a * b = b * a) (Ω : H)
    (hcic : Dense {v | ∃ a ∈ M, a Ω = v}) (hsep : Dense {v | ∃ b ∈ N, b Ω = v}) :
    ∃ (T : H →L[ℂ] H) (J : H →SL[starRingEnd ℂ] H),
      0 ≤ T ∧
      (∀ x, J (T x) = (Kpar M Ω).starProjection x +
        Complex.I • (Kpar M Ω).starProjection (Complex.I • x)) ∧
      (∀ y, ‖J y‖ = ‖y‖) ∧ (∀ x, J (T x) = T (J x)) ∧ ∀ y, J (J y) = y := …
```

### `TGLExt.OPassoEOLindblad` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPassoEOLindblad.lean)

> # O passo `1 − betatgl` de `OPassoEOFim` é o fluxo sem salto do Lindblad da fronteira
>
> A ponte formal entre `OPassoEOFim` (o peso `(1 − β)^(k · custoCNF φ x)`) e
> `OLindbladDaFronteiraEmH4` (o salto `√betatgl · √K`).
>
> O sistema: os estados são as atribuições `Fin n → Bool`. Cada cláusula `C` da fórmula dá um
> gerador modular `K_C`, o projetor das atribuições que a violam (`viola C`), e um salto
> `√betatgl · K_C`. Um PASSO DA FÓRMULA é a composição dos passos SEM SALTO de todas as
> cláusulas (`passoDaFormula`).
>
> * `★ o_passo_da_formula_na_populacao`: um passo multiplica a população da atribuição `x`
>   por `(1 − betatgl)^(custoCNF φ x)`.
> * `★ depois_de_k_passos_o_peso_e_o_de_OPassoEOFim`: depois de `k` passos, por
>   `(1 − betatgl)^(k · custoCNF φ x)`. É, letra por letra, o peso de `OPassoEOFim`.
> * `o_nome_fica_inteiro_no_lindblad`: a atribuição que não viola nada guarda a população.
> * `a_soma_lida_e_o_traco`: partindo da identidade (todas as atribuições com peso 1), o
>   traço depois de `k` passos é a soma lida `∑ₓ (1 − betatgl)^(k · custoCNF φ x)`.
> * `★ o_ciclo_fecha_no_traco`: com `0 ≤ betatgl < 1`, o traço depois de `k` passos sem salto
>   decide TODA fórmula de `n` variáveis (`SAT φ ↔ 1 ≤ traço`) se e somente se
>   `n · ln 2 < k · (−ln (1 − betatgl))`. É `OPassoEOFim.o_passo_um_menos_beta_fecha_o_ciclo`
>   dito no estado.
>
> O QUE ISTO DIZ E O QUE NÃO DIZ: o passo de `OPassoEOFim` é a parte SEM SALTO do gerador de
> Lindblad com um salto por cláusula; por isso o traço cai (é a soma lida). O gerador
> completo devolve no salto o que o passo tirou e preserva o traço
> (`OLindbladDaFronteiraEmH4.o_passo_sem_salto_e_o_que_o_salto_devolve`). Como em
> `OPassoEOFim`: o passo age sobre os `2ⁿ` pesos de uma vez; contar passos não é contar
> letras de máquina. Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**def** `TGLExt.OPassoEOLindblad.viola`

> As atribuições que violam a cláusula.

```lean
def viola (C : Clausula n) : (Fin n → Bool) → Bool := fun x => !(satisfeita C x)
```

**def** `TGLExt.OPassoEOLindblad.passoDaFormula`

> Um passo da fórmula: o passo sem salto de cada cláusula, com o salto `√betatgl · K_C`.

```lean
noncomputable def passoDaFormula (betatgl : ℝ) (φ : CNF n)
    (ρ : Matrix (Fin n → Bool) (Fin n → Bool) ℂ) : Matrix (Fin n → Bool) (Fin n → Bool) ℂ :=
  (φ.map viola).foldr (fun S σ => semSalto betatgl (ind S) σ) ρ
```

**theorem** `TGLExt.OPassoEOLindblad.o_passo_da_formula_na_populacao` (proof elided · prova elidida)

> ★ Um passo multiplica a população de `x` por `(1 − betatgl)^(custoCNF φ x)`.

```lean
theorem o_passo_da_formula_na_populacao (betatgl : ℝ) (hb : 0 ≤ betatgl) (φ : CNF n)
    (ρ : Matrix (Fin n → Bool) (Fin n → Bool) ℂ) (x : Fin n → Bool) :
    passoDaFormula betatgl φ ρ x x = (((1 - betatgl) ^ custoCNF φ x : ℝ) : ℂ) * ρ x x := …
```

**theorem** `TGLExt.OPassoEOLindblad.depois_de_k_passos_o_peso_e_o_de_OPassoEOFim` (proof elided · prova elidida)

> ★ Depois de `k` passos: o peso de `OPassoEOFim`.

```lean
theorem depois_de_k_passos_o_peso_e_o_de_OPassoEOFim (betatgl : ℝ) (hb : 0 ≤ betatgl)
    (φ : CNF n) (k : ℕ) (ρ : Matrix (Fin n → Bool) (Fin n → Bool) ℂ) (x : Fin n → Bool) :
    ((passoDaFormula betatgl φ)^[k] ρ) x x
      = (((1 - betatgl) ^ (k * custoCNF φ x) : ℝ) : ℂ) * ρ x x := …
```

**theorem** `TGLExt.OPassoEOLindblad.o_nome_fica_inteiro_no_lindblad` (proof elided · prova elidida)

> O Nome fica inteiro: a atribuição que não viola nada guarda a população.

```lean
theorem o_nome_fica_inteiro_no_lindblad (betatgl : ℝ) (hb : 0 ≤ betatgl) (φ : CNF n) (k : ℕ)
    (ρ : Matrix (Fin n → Bool) (Fin n → Bool) ℂ) (x : Fin n → Bool)
    (hx : custoCNF φ x = 0) : ((passoDaFormula betatgl φ)^[k] ρ) x x = ρ x x := …
```

**theorem** `TGLExt.OPassoEOLindblad.a_soma_lida_e_o_traco` (proof elided · prova elidida)

> A soma lida é o traço do estado depois de `k` passos, partindo da identidade.

```lean
theorem a_soma_lida_e_o_traco (betatgl : ℝ) (hb : 0 ≤ betatgl) (φ : CNF n) (k : ℕ) :
    ((passoDaFormula betatgl φ)^[k] 1).trace
      = ((∑ x : Fin n → Bool, (1 - betatgl) ^ (k * custoCNF φ x) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OPassoEOLindblad.o_ciclo_fecha_no_traco` (proof elided · prova elidida)

> ★ O ciclo fecha no traço: o traço depois de `k` passos sem salto decide toda fórmula se
>     e somente se os passos pagam a carga.

```lean
theorem o_ciclo_fecha_no_traco (n : ℕ) (betatgl : ℝ) (hb : 0 ≤ betatgl) (hb1 : betatgl < 1)
    (k : ℕ) :
    (∀ φ : CNF n, (SAT φ ↔ 1 ≤ (((passoDaFormula betatgl φ)^[k] 1).trace).re))
      ↔ (n : ℝ) * Real.log 2 < (k : ℝ) * (-Real.log (1 - betatgl)) := …
```

### `TGLExt.OPesoDoNaoSer` · v418 · 37 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPesoDoNaoSer.lean)

> # O peso do não ser e o gradiente negativo lido
>
> Leitura [ONTO]: o espaço de busca (sonda) é justamente o bloqueio
> (separação) do não ser - o que não pode ocupar o posto - gradiente negativo sendo lido.
>
> Cada cláusula bloqueia as palavras que a negam. Sem letra repetida, uma cláusula de largura `l`
> bloqueia a fração `2^(−l)` das palavras. O peso do não ser é a soma dessas frações, um número
> racional lido só da fórmula:
>
> * `w C = (1/2)^|C|`, `peso f = ∑_C w C`.
> * `fixa i b f`: ocupar o posto `i` com a face `b` (a cláusula cumprida sai; a letra `i` sai das
>   outras, que encurtam).
> * `★ a_media_das_faces`: sem letra repetida nas cláusulas,
>   `peso (fixa i true f) + peso (fixa i false f) = 2 · peso f`. A média das duas faces é o peso
>   atual.
> * `face i f`: a face de peso menor. `★ a_face_nao_sobe`: `peso (fixa i (face i f) f) ≤ peso f`.
>   É o gradiente negativo lido: em todo posto há uma face que não sobe o peso.
> * `ergue k i f`: as `k` faces escolhidas em ordem, a partir do posto `i`.
> * `★ o_peso_menor_que_um_tem_nome`: letras abaixo de `n`, sem letra repetida, `peso f < 1`:
>   a palavra `ergue n 0 f` cumpre a fórmula. O Nome se ergue em `n` escolhas, sem busca, e a
>   palavra é conferida.
>
> ## A parede, em teorema
>
> * `★ com_peso_um_o_sinal_nao_decide`: há uma fórmula de peso `1` com Nome e uma fórmula de peso
>   `1` sem Nome. O peso, sozinho, não lê o sentido de toda fórmula.
>
> O que isto não prova: nada para `peso f ≥ 1`; nenhum relógio de máquina (as `n` escolhas são
> contadas em somas de racionais, não em passos de `FinTM2`). `AFronteira` segue [OPEN].

**abbrev** `TGLExt.OPesoDoNaoSer.Clau`

```lean
abbrev Clau := List (ℕ × Bool)
```

**abbrev** `TGLExt.OPesoDoNaoSer.Form`

```lean
abbrev Form := List Clau
```

**def** `TGLExt.OPesoDoNaoSer.w`

> A fração das palavras que a cláusula bloqueia.

```lean
def w (C : Clau) : ℚ := (2 : ℚ)⁻¹ ^ C.length
```

**def** `TGLExt.OPesoDoNaoSer.peso`

> O peso do não ser.

```lean
def peso (f : Form) : ℚ := (f.map w).sum
```

**def** `TGLExt.OPesoDoNaoSer.semLetra`

> A cláusula sem a letra `i`.

```lean
def semLetra (i : ℕ) (C : Clau) : Clau := C.filter fun p => p.1 != i
```

**def** `TGLExt.OPesoDoNaoSer.fixa`

> Ocupar o posto `i` com a face `b`.

```lean
def fixa (i : ℕ) (b : Bool) (f : Form) : Form :=
  (f.filter fun C => decide ((i, b) ∉ C)).map (semLetra i)
```

**def** `TGLExt.OPesoDoNaoSer.pc`

> O peso da cláusula depois da ocupação.

```lean
def pc (i : ℕ) (b : Bool) (C : Clau) : ℚ := if (i, b) ∈ C then 0 else w (semLetra i C)
```

**theorem** `TGLExt.OPesoDoNaoSer.mem_semLetra` (proof elided · prova elidida)

```lean
theorem mem_semLetra (i : ℕ) (C : Clau) (p : ℕ × Bool) : p ∈ semLetra i C ↔ p ∈ C ∧ p.1 ≠ i := …
```

**theorem** `TGLExt.OPesoDoNaoSer.semLetra_sem` (proof elided · prova elidida)

```lean
theorem semLetra_sem (i : ℕ) (C : Clau) (h : ∀ p ∈ C, p.1 ≠ i) : semLetra i C = C := …
```

**theorem** `TGLExt.OPesoDoNaoSer.pc_sem` (proof elided · prova elidida)

```lean
theorem pc_sem (i : ℕ) (b : Bool) (C : Clau) (h : ∀ p ∈ C, p.1 ≠ i) : pc i b C = w C := …
```

**theorem** `TGLExt.OPesoDoNaoSer.uma_so` (proof elided · prova elidida)

> Sem letra repetida, a letra `i` aparece uma só vez, com uma só face.

```lean
theorem uma_so (i : ℕ) : ∀ (C : Clau), (C.map Prod.fst).Nodup → ∀ c : Bool, (i, c) ∈ C →
    (i, !c) ∉ C ∧ (semLetra i C).length + 1 = C.length
  | [], _, c, h => by simp at h
  | q :: C, hn, c, h => by
      rw [List.map_cons, List.nodup_cons] at hn
      obtain ⟨hq, hn'⟩ := …
```

**theorem** `TGLExt.OPesoDoNaoSer.media` (proof elided · prova elidida)

> Na cláusula, a média das duas faces é o peso atual.

```lean
theorem media (i : ℕ) (C : Clau) (hn : (C.map Prod.fst).Nodup) :
    pc i true C + pc i false C = 2 * w C := …
```

**theorem** `TGLExt.OPesoDoNaoSer.mem_fixa` (proof elided · prova elidida)

```lean
theorem mem_fixa (i : ℕ) (b : Bool) (f : Form) (D : Clau) (h : D ∈ fixa i b f) :
    ∃ C ∈ f, (i, b) ∉ C ∧ D = semLetra i C := …
```

**theorem** `TGLExt.OPesoDoNaoSer.mem_fixa_intro` (proof elided · prova elidida)

```lean
theorem mem_fixa_intro (i : ℕ) (b : Bool) (f : Form) (C : Clau) (hC : C ∈ f)
    (hm : (i, b) ∉ C) : semLetra i C ∈ fixa i b f := …
```

**theorem** `TGLExt.OPesoDoNaoSer.peso_cons` (proof elided · prova elidida)

```lean
theorem peso_cons (C : Clau) (f : Form) : peso (C :: f) = w C + peso f := …
```

**theorem** `TGLExt.OPesoDoNaoSer.fixa_cons_pos` (proof elided · prova elidida)

```lean
theorem fixa_cons_pos (i : ℕ) (b : Bool) (C : Clau) (f : Form) (h : (i, b) ∈ C) :
    fixa i b (C :: f) = fixa i b f := …
```

**theorem** `TGLExt.OPesoDoNaoSer.fixa_cons_neg` (proof elided · prova elidida)

```lean
theorem fixa_cons_neg (i : ℕ) (b : Bool) (C : Clau) (f : Form) (h : (i, b) ∉ C) :
    fixa i b (C :: f) = semLetra i C :: fixa i b f := …
```

**theorem** `TGLExt.OPesoDoNaoSer.peso_fixa` (proof elided · prova elidida)

```lean
theorem peso_fixa (i : ℕ) (b : Bool) (f : Form) :
    peso (fixa i b f) = (f.map (pc i b)).sum := …
```

**theorem** `TGLExt.OPesoDoNaoSer.a_media_das_faces` (proof elided · prova elidida)

> ★ A média das duas faces é o peso atual.

```lean
theorem a_media_das_faces (i : ℕ) (f : Form) (hn : ∀ C ∈ f, (C.map Prod.fst).Nodup) :
    peso (fixa i true f) + peso (fixa i false f) = 2 * peso f := …
```

**def** `TGLExt.OPesoDoNaoSer.face`

> A face de peso menor.

```lean
def face (i : ℕ) (f : Form) : Bool := decide (peso (fixa i true f) ≤ peso (fixa i false f))
```

**theorem** `TGLExt.OPesoDoNaoSer.a_face_nao_sobe` (proof elided · prova elidida)

> ★ O gradiente negativo lido: em todo posto há uma face que não sobe o peso.

```lean
theorem a_face_nao_sobe (i : ℕ) (f : Form) (hn : ∀ C ∈ f, (C.map Prod.fst).Nodup) :
    peso (fixa i (face i f) f) ≤ peso f := …
```

**theorem** `TGLExt.OPesoDoNaoSer.w_nonneg` (proof elided · prova elidida)

```lean
theorem w_nonneg (C : Clau) : 0 ≤ w C := …
```

**theorem** `TGLExt.OPesoDoNaoSer.peso_nonneg` (proof elided · prova elidida)

```lean
theorem peso_nonneg (f : Form) : 0 ≤ peso f := …
```

**theorem** `TGLExt.OPesoDoNaoSer.peso_vazia` (proof elided · prova elidida)

> A cláusula vazia bloqueia tudo.

```lean
theorem peso_vazia (f : Form) (h : ([] : Clau) ∈ f) : 1 ≤ peso f := …
```

**def** `TGLExt.OPesoDoNaoSer.cumpreTudo`

> A palavra lê a fórmula: em toda cláusula há uma letra cumprida.

```lean
def cumpreTudo (u : List Bool) (f : Form) : Prop := ∀ C ∈ f, ∃ p ∈ C, u[p.1]? = some p.2
```

**theorem** `TGLExt.OPesoDoNaoSer.a_volta` (proof elided · prova elidida)

```lean
theorem a_volta (u : List Bool) (i : ℕ) (b : Bool) (f : Form) (hu : u[i]? = some b)
    (h : cumpreTudo u (fixa i b f)) : cumpreTudo u f := …
```

**def** `TGLExt.OPesoDoNaoSer.ergue`

> As faces escolhidas em ordem, a partir do posto `i`.

```lean
def ergue : ℕ → ℕ → Form → List Bool
  | 0, _, _ => []
  | k + 1, i, f => face i f :: ergue k (i + 1) (fixa i (face i f) f)
```

**theorem** `TGLExt.OPesoDoNaoSer.no_posto` (proof elided · prova elidida)

```lean
theorem no_posto (u : List Bool) (b : Bool) (r : List Bool) :
    ((u ++ [b]) ++ r)[u.length]? = some b := …
```

**theorem** `TGLExt.OPesoDoNaoSer.ergue_le` (proof elided · prova elidida)

```lean
theorem ergue_le : ∀ (k i : ℕ) (f : Form) (u : List Bool), u.length = i →
    (∀ C ∈ f, (C.map Prod.fst).Nodup) → (∀ C ∈ f, ∀ p ∈ C, i ≤ p.1 ∧ p.1 < i + k) →
    peso f < 1 → cumpreTudo (u ++ ergue k i f) f
  | 0, i, f, u, _, _, hl, hp => by
      intro C hC
      exfalso
      have hCnil : C = [] := …
```

**theorem** `TGLExt.OPesoDoNaoSer.o_peso_menor_que_um_tem_nome` (proof elided · prova elidida)

> ★ Com peso menor que um, o Nome se ergue em `n` escolhas e a palavra é conferida.

```lean
theorem o_peso_menor_que_um_tem_nome (n : ℕ) (f : Form)
    (hn : ∀ C ∈ f, (C.map Prod.fst).Nodup) (hl : ∀ C ∈ f, ∀ p ∈ C, p.1 < n)
    (hp : peso f < 1) :
    verificaNaFita f (ergue n 0 f) = true ∧ satisfazivel f := …
```

**def** `TGLExt.OPesoDoNaoSer.comNome`

> Peso um, com Nome.

```lean
def comNome : Form := [[(0, true)], [(1, true)]]
```

**def** `TGLExt.OPesoDoNaoSer.semNome`

> Peso um, sem Nome.

```lean
def semNome : Form := [[(0, true)], [(0, false)]]
```

**theorem** `TGLExt.OPesoDoNaoSer.peso_com_nome` (proof elided · prova elidida)

```lean
theorem peso_com_nome : peso comNome = 1 := …
```

**theorem** `TGLExt.OPesoDoNaoSer.peso_sem_nome` (proof elided · prova elidida)

```lean
theorem peso_sem_nome : peso semNome = 1 := …
```

**theorem** `TGLExt.OPesoDoNaoSer.com_nome_tem_nome` (proof elided · prova elidida)

```lean
theorem com_nome_tem_nome : satisfazivel comNome := …
```

**theorem** `TGLExt.OPesoDoNaoSer.sem_nome_nao_tem` (proof elided · prova elidida)

```lean
theorem sem_nome_nao_tem : ¬ satisfazivel semNome := …
```

**theorem** `TGLExt.OPesoDoNaoSer.com_peso_um_o_sinal_nao_decide` (proof elided · prova elidida)

> ★ A parede: com peso um, o sinal não decide.

```lean
theorem com_peso_um_o_sinal_nao_decide :
    ∃ f g : Form, peso f = 1 ∧ peso g = 1 ∧ satisfazivel f ∧ ¬ satisfazivel g := …
```

### `TGLExt.OPesoEOGradienteNegativo` · v418 · 12 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPesoEOGradienteNegativo.lean)

> # O peso e o gradiente negativo
>
> A morte da letra `i` (`morre i f`) tira da fórmula as cláusulas em que a letra aparece e
> inscreve todas as setas entre as que a afirmam e as que a negam. O peso é contado de três
> modos: `f.length` (cláusulas brutas), `peso f` (cláusulas depois de enxugar: sem
> tautologia, sem repetida, sem subsumida) e `pesoL f` (lados depois de enxugar).
>
> * `a_morte_guarda_o_sinal`: toda palavra que passa em `f` passa em `morre i f`.
> * `semDescida`: 12 letras, 24 cláusulas de três lados. `sem_descida_tem_nome`: a palavra
>   toda afirmada passa. `sem_descida_esta_enxuta`. `★ em_sem_descida_toda_morte_sobe_o_peso`:
>   para toda letra, a morte sobe o peso nas três contagens.
> * `★ ha_nome_onde_toda_morte_sobe_o_peso`: é falso que «toda morte sobe o peso» implique
>   «não há Nome».
>
> O que NÃO está aqui: a recíproca semântica da morte (reerguer a letra em `morre i f`); o
> teorema da descida (relógio polinomial quando sempre há letra que não sobe o peso); família
> geral em `n`. As contagens são por decisão no núcleo, sem `native_decide`. `AFronteira` segue
> `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OPesoEOGradienteNegativo.morre`

> A morte da letra `i`.

```lean
def morre (i : ℕ) (f : Fm) : Fm :=
  (f.filter fun C => !(C.any fun p => p.1 == i)) ++
    (f.filter fun C => decide ((i, true) ∈ C)).flatMap fun C =>
      (f.filter fun D => decide ((i, false) ∈ D)).map fun D => resolvente i C D
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.a_morte_guarda_o_sinal` (proof elided · prova elidida)

> A morte guarda o sinal.

```lean
theorem a_morte_guarda_o_sinal (i : ℕ) (f : Fm) (w : List Bool)
    (h : verificaNaFita f w = true) : verificaNaFita (morre i f) w = true := …
```

**def** `TGLExt.OPesoEOGradienteNegativo.taut`

> Cláusula com as duas faces de uma letra.

```lean
def taut (C : Cl) : Bool := C.any fun p => decide ((p.1, !p.2) ∈ C)
```

**def** `TGLExt.OPesoEOGradienteNegativo.sub`

> `C` está contida em `D`.

```lean
def sub (C D : Cl) : Bool := C.all fun p => decide (p ∈ D)
```

**def** `TGLExt.OPesoEOGradienteNegativo.enxuga`

> Enxugar: sem tautologia, sem repetida, sem subsumida.

```lean
def enxuga (g : Fm) : Fm :=
  g.foldr (fun C acc =>
    if (taut C || acc.any fun E => sub E C) = true then acc
    else C :: acc.filter fun E => !sub C E) []
```

**def** `TGLExt.OPesoEOGradienteNegativo.peso`

```lean
def peso (g : Fm) : ℕ := (enxuga g).length
```

**def** `TGLExt.OPesoEOGradienteNegativo.pesoL`

```lean
def pesoL (g : Fm) : ℕ := ((enxuga g).map List.length).sum
```

**def** `TGLExt.OPesoEOGradienteNegativo.semDescida`

> Doze letras, vinte e quatro cláusulas de três lados.

```lean
def semDescida : Fm := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.sem_descida_tem_nome` (proof elided · prova elidida)

```lean
theorem sem_descida_tem_nome :
    verificaNaFita semDescida (List.replicate 12 true) = true := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.sem_descida_esta_enxuta` (proof elided · prova elidida)

```lean
theorem sem_descida_esta_enxuta : enxuga semDescida = semDescida := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.em_sem_descida_toda_morte_sobe_o_peso` (proof elided · prova elidida)

> ★ Em `semDescida` toda morte sobe o peso, nas três contagens.

```lean
theorem em_sem_descida_toda_morte_sobe_o_peso :
    ∀ i, i < 12 →
      semDescida.length < (morre i semDescida).length ∧
      peso semDescida < peso (morre i semDescida) ∧
      pesoL semDescida < pesoL (morre i semDescida) := …
```

**theorem** `TGLExt.OPesoEOGradienteNegativo.ha_nome_onde_toda_morte_sobe_o_peso` (proof elided · prova elidida)

> ★ Há Nome onde toda morte sobe o peso.

```lean
theorem ha_nome_onde_toda_morte_sobe_o_peso :
    ¬ ∀ (n : ℕ) (f : Fm), (∀ i, i < n → peso f < peso (morre i f)) → ¬ satisfazivel f := …
```

### `TGLExt.OPisoDoCusto` · v418 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OPisoDoCusto.lean)

> # O piso do custo
>
> O passo `r` tira informação da leitura: na aplicação `k`, `ln feixe(k) − ln feixe(k+1)` nats. A energia do
> estado nessa aplicação (o funcional `A_C`, `OCustoDeUmaAplicacao.energia`) paga essa informação.
>
> 1. ★ `o_passo_cobra_a_informacao`: `ln feixe(k) − ln feixe(k+1) ≤ (−ln r)·energia(k)`. A prova é a reta
>    tangente da exponencial, `1 + t ≤ eᵗ`, somada com os pesos do estado: a desigualdade de Jensen para `x ↦ rˣ`.
> 2. ★ `o_piso_do_custo`: somada ao longo de `K` aplicações, `n·ln 2 − ln feixe(K) ≤ (−ln r)·∑_{k<K} energia(k)`.
>    Em `k = 0` o feixe são as `2ⁿ` palavras; `n·ln 2 − ln feixe(K)` é a informação que as `K` aplicações tiraram.
> 3. ★ `o_piso_do_custo_em_beta`: com o passo `1 − β`, a energia somada é pelo menos a informação tirada dividida
>    por `−ln(1 − β)`: cada nat tirado custa ao menos `1/(−ln(1 − β))` de energia.
>
> Com `o_custo_total_em_energia` (a energia somada não passa de `K·m`), a energia paga fica entre a informação
> tirada dividida por `−ln(1 − β)` e `K·m`. O piso usa `β`; o teto não.
>
> O que NÃO está aqui: passo de fita. O piso e o teto estão na unidade do funcional; `AFronteira` segue [OPEN].

**theorem** `TGLExt.OPisoDoCusto.a_reta_tangente` (proof elided · prova elidida)

> A reta tangente da exponencial no ponto `E·ln r`, lida em `rᶜ`.

```lean
theorem a_reta_tangente (r : ℝ) (hr : 0 < r) (E : ℝ) (c : ℕ) :
    Real.exp (E * Real.log r) * (1 + ((c : ℝ) - E) * Real.log r) ≤ r ^ c := …
```

**theorem** `TGLExt.OPisoDoCusto.o_passo_cobra_a_informacao` (proof elided · prova elidida)

> ★ **O PASSO COBRA A INFORMAÇÃO.** O que uma aplicação do passo tira da leitura, em nats, não passa de
> `−ln r` vezes a energia do estado.

```lean
theorem o_passo_cobra_a_informacao (φ : CNF n) (r : ℝ) (hr : 0 < r) (k : ℕ) :
    Real.log (feixe φ r k) - Real.log (feixe φ r (k + 1)) ≤ (-Real.log r) * energia φ r k := …
```

**theorem** `TGLExt.OPisoDoCusto.o_piso_do_custo` (proof elided · prova elidida)

> ★ **O PISO DO CUSTO.** Somada ao longo de `K` aplicações, a energia paga, vezes `−ln r`, cobre a
> informação que as aplicações tiraram das `2ⁿ` palavras.

```lean
theorem o_piso_do_custo (φ : CNF n) (r : ℝ) (hr : 0 < r) (K : ℕ) :
    (n : ℝ) * Real.log 2 - Real.log (feixe φ r K) ≤
      (-Real.log r) * ∑ k ∈ range K, energia φ r k := …
```

**theorem** `TGLExt.OPisoDoCusto.o_piso_do_custo_em_beta` (proof elided · prova elidida)

> ★ **O PISO DO CUSTO EM `β`.** Com o passo `1 − β`, a informação tirada não passa de `−ln(1 − β)` vezes a
> energia somada.

```lean
theorem o_piso_do_custo_em_beta (φ : CNF n) (β : ℝ) (h1 : β < 1) (K : ℕ) :
    (n : ℝ) * Real.log 2 - Real.log (feixe φ (1 - β) K) ≤
      (-Real.log (1 - β)) * ∑ k ∈ range K, energia φ (1 - β) k := …
```

