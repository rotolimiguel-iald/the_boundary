<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 189 of 224 · parte 189 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_188.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_190.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ALuzNegaASiMesma` · v421 · 72 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzNegaASiMesma.lean)

> # O Um absoluto, o zero modular e o par
>
> `ρ` é um estado fiel de `n` níveis, `1_abs = 1/n`, `Ω = ρ^{1/2}`, `K y = y·ln ρ − ln ρ·y`,
> `J y = yᴴ`.
>
> * `K ≡ 0 ↔ ρ = 1_abs` e `J K J = K ↔ ρ = 1_abs`.
> * Sozinho, com o gerador `ln 1_abs − ln ρ`: estar no zero dele é ser `1_abs`; inverter o gerador e
>   ficar o mesmo é ser `1_abs`.
> * No par: `J² = 1`, `J K J = −K`, `J Ω = Ω`, `K Ω = 0`, `Ω ≠ 0`, para todo `ρ` fiel;
>   `K ≠ 0 ↔ ρ ≠ 1_abs`.
> * No par clássico de pesos `w`: se trocar os lados deixa `w` o mesmo, a direção `ln bⱼ − ln aᵢ`
>   troca de sinal; se nenhum peso é nulo e a direção é zero, cada lado é uniforme, e o par só difere
>   do uniforme pela informação que os lados partilham.
> * `S(p) ≤ ln N`, com igualdade só no uniforme; logo `S(lado)/S_max(par) ≤ ½`, com igualdade só no
>   uniforme.
> * No par de lados uniformes com registro clássico `w`: `S(w)/S_max = 1 − I/(2·ln N) ≥ ½`, com
>   igualdade só quando um lado diz o outro.
> * Com os lados uniformes, `0 < I ↔ w` não é uniforme.
> * No par quântico, com coerência ou sem: se a troca deixa `ρ` o mesmo e `K ρ = 0`, sem nível vazio,
>   cada lado é `1_abs`, `S(ρ) = 2·ln N − M`, e `0 < M ↔ ρ ≠ 1_abs`; sem ligação, o par é `1_abs`.
> * Sozinho, com dois estados ou mais, não há operador de Tomita `S_Ω : a Ω ↦ aᴴ Ω`. Para que
>   `a ↦ (a ⊗ 1) Ω` não perca nada, o outro lado precisa de pelo menos `N` estados. No par `N × N` há
>   `Ω` em que cada lado é `1_abs`, e ali `S_Ω` é a troca com a conjugação complexa.
> * Sozinho, só os múltiplos de `1` comutam com tudo, e só eles dão o mesmo número em todo estado; no
>   par, `{a ⊗ 1}′ = J {a ⊗ 1} J`.
> * Com `Ω = ρ^{1/2}`, `S_Ω = J ↔ ρ = 1_abs`.
> * No par sem nível vazio e no zero da direção, cada lado, sozinho, tem o fluxo `σ_t` parado, e o
>   fluxo do par move um lado exatamente quando `ρ ≠ 1_abs`; se a troca deixa `ρ` o mesmo,
>   `J σ_t(x) J = σ_t(J x J)`, e o fluxo do par move os dois.
> * Um registro clássico sem peso nulo tem `S_Ω` sozinho, e o fluxo dele está sempre parado.
> * `√d = d/2 ↔ d = 4`.
> * `w(κ) = (1 + tanh(κ/2))/2`: `1 − w(κ) = w(−κ)` e `w(κ) = ½ ↔ κ = 0`.

**theorem** `TGLExt.NegacaoDeSi.absoluto_de_log_central` (proof elided · prova elidida)

> Se `ln ρ` comuta com toda matriz e `tr ρ = 1`, então `ρ = 1/n`.

```lean
theorem absoluto_de_log_central [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) (hc : ∀ y : Matrix n n ℂ, Commute y (logRho ρ)) :
    ρ = absoluteRho n := …
```

**theorem** `TGLExt.NegacaoDeSi.gerador_nulo_sse_absoluto` (proof elided · prova elidida)

> `K ≡ 0 ↔ ρ = 1_abs`.

```lean
theorem gerador_nulo_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) : (∀ y, modularGen ρ y = 0) ↔ ρ = absoluteRho n := …
```

**theorem** `TGLExt.NegacaoDeSi.gerador_invariante_sse_absoluto` (proof elided · prova elidida)

> `J K J = K ↔ ρ = 1_abs`.

```lean
theorem gerador_invariante_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) :
    (∀ y, Jconj (modularGen ρ (Jconj y)) = modularGen ρ y) ↔ ρ = absoluteRho n := …
```

**def** `TGLExt.NegacaoDeSi.geradorSozinho`

> O gerador de um sistema sozinho, contra o Um absoluto: `ln 1_abs − ln ρ`.

```lean
def geradorSozinho (ρ : Matrix n n ℂ) : Matrix n n ℂ :=
  logRho (absoluteRho n) - logRho ρ
```

**theorem** `TGLExt.NegacaoDeSi.geradorSozinho_eq_zero_sse` (proof elided · prova elidida)

```lean
theorem geradorSozinho_eq_zero_sse [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
    geradorSozinho ρ = 0 ↔ ρ = absoluteRho n := …
```

**theorem** `TGLExt.NegacaoDeSi.sozinho_no_zero_sse_absoluto` (proof elided · prova elidida)

> Sozinho, `(ln 1_abs − ln ρ)·ρ = 0 ↔ ρ = 1_abs`.

```lean
theorem sozinho_no_zero_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
    geradorSozinho ρ * ρ = 0 ↔ ρ = absoluteRho n := …
```

**theorem** `TGLExt.NegacaoDeSi.sozinho_inverter_e_ficar_sse_absoluto` (proof elided · prova elidida)

> Sozinho, uma troca unitária que deixa `ρ` o mesmo e inverte `ln 1_abs − ln ρ` só existe em
> `1_abs`.

```lean
theorem sozinho_inverter_e_ficar_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
    (∃ U ∈ unitary (Matrix n n ℂ), U * ρ * star U = ρ ∧
      U * geradorSozinho ρ * star U = -geradorSozinho ρ) ↔ ρ = absoluteRho n := …
```

**theorem** `TGLExt.NegacaoDeSi.log_de_exp` (proof elided · prova elidida)

> `log (exp H) = H` para `H` autoadjunta.

```lean
theorem log_de_exp {H : Matrix n n ℂ} (hH : IsSelfAdjoint H) : logRho (exp H) = H := …
```

**theorem** `TGLExt.NegacaoDeSi.antiunitaria_que_fixa_o_estado_fixa_o_log` (proof elided · prova elidida)

> Para `x` hermitiana, uma antiunitária age por `x ↦ U xᵀ U*`; se ela deixa `ρ` o mesmo, deixa
> `ln ρ` o mesmo.

```lean
theorem antiunitaria_que_fixa_o_estado_fixa_o_log {ρ U : Matrix n n ℂ} (hρ : ρ.PosDef)
    (hU : U ∈ unitary (Matrix n n ℂ)) (h : U * ρᵀ * star U = ρ) :
    U * (logRho ρ)ᵀ * star U = logRho ρ := …
```

**theorem** `TGLExt.NegacaoDeSi.sozinho_inverter_e_ficar_antiunitario_sse_absoluto` (proof elided · prova elidida)

> Sozinho, também uma troca antiunitária que deixa `ρ` o mesmo e inverte `ln 1_abs − ln ρ` só
> existe em `1_abs`.

```lean
theorem sozinho_inverter_e_ficar_antiunitario_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ}
    (hρ : ρ.PosDef) :
    (∃ U ∈ unitary (Matrix n n ℂ), U * ρᵀ * star U = ρ ∧
      U * (geradorSozinho ρ)ᵀ * star U = -geradorSozinho ρ) ↔ ρ = absoluteRho n := …
```

**theorem** `TGLExt.NegacaoDeSi.sozinho_nos_pesos` (proof elided · prova elidida)

> Sozinho e sem pedir fidelidade: pesos `p ≥ 0` de soma 1 com `(ln(1/N) − ln pᵢ)·pᵢ = 0` são todos
> `1/N`.

```lean
theorem sozinho_nos_pesos {ι : Type} [Fintype ι] [Nonempty ι] (p : ι → ℝ) (h0 : ∀ i, 0 ≤ p i)
    (h1 : ∑ i, p i = 1)
    (hz : ∀ i, (Real.log ((Fintype.card ι : ℝ)⁻¹) - Real.log (p i)) * p i = 0) (i : ι) :
    p i = (Fintype.card ι : ℝ)⁻¹ := …
```

**theorem** `TGLExt.NegacaoDeSi.no_par_inverter_e_ficar` (proof elided · prova elidida)

> No par, para todo `ρ` fiel: `J² = 1`, `J K J = −K`, `J Ω = Ω`, `K Ω = 0`, `Ω ≠ 0`; e
> `K ≠ 0 ↔ ρ ≠ 1_abs`.

```lean
theorem no_par_inverter_e_ficar [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) :
    (∀ z : Matrix n n ℂ, Jconj (Jconj z) = z) ∧
    (∀ y, Jconj (modularGen ρ (Jconj y)) = -modularGen ρ y) ∧
    Jconj (Omega ρ) = Omega ρ ∧ modularGen ρ (Omega ρ) = 0 ∧ Omega ρ ≠ 0 ∧
    ((∃ y, modularGen ρ y ≠ 0) ↔ ρ ≠ absoluteRho n) := …
```

**theorem** `TGLExt.NegacaoDeSi.lados_no_zero_sao_uniformes` (proof elided · prova elidida)

> Lados de pesos positivos `a`, `b`, de soma 1, com `ln bⱼ − ln aᵢ = 0` em todo par `(i, j)`: os
> dois são uniformes.

```lean
theorem lados_no_zero_sao_uniformes {ι κ : Type} [Fintype ι] [Fintype κ] [Nonempty ι] [Nonempty κ]
    (a : ι → ℝ) (b : κ → ℝ) (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (ha1 : ∑ i, a i = 1)
    (hb1 : ∑ j, b j = 1) (hz : ∀ i j, Real.log (b j) - Real.log (a i) = 0) :
    (∀ i, a i = (Fintype.card ι : ℝ)⁻¹) ∧ (∀ j, b j = (Fintype.card κ : ℝ)⁻¹) := …
```

**theorem** `TGLExt.NegacaoDeSi.atomo_de_entropia` (proof elided · prova elidida)

> `−x·ln x ≤ x·ln N + (1/N − x)`, com igualdade só em `x = 1/N`.

```lean
theorem atomo_de_entropia {N x : ℝ} (hN : 0 < N) (hx : 0 ≤ x) :
    entropyAtom x ≤ x * Real.log N + (N⁻¹ - x) ∧
      (entropyAtom x = x * Real.log N + (N⁻¹ - x) ↔ x = N⁻¹) := …
```

**theorem** `TGLExt.NegacaoDeSi.entropia_maxima` (proof elided · prova elidida)

> `S(p) ≤ ln N`, com igualdade só no uniforme.

```lean
theorem entropia_maxima (p : ι → ℝ) (h0 : ∀ i, 0 ≤ p i) (h1 : ∑ i, p i = 1) :
    finiteEntropy p ≤ Real.log (Fintype.card ι) ∧
      (finiteEntropy p = Real.log (Fintype.card ι) ↔ ∀ i, p i = (Fintype.card ι : ℝ)⁻¹) := …
```

**theorem** `TGLExt.NegacaoDeSi.um_lado_e_no_maximo_a_metade` (proof elided · prova elidida)

> A entropia de um lado sobre a máxima do par, `ln(N·N)`, é no máximo `½`, com igualdade só no
> uniforme.

```lean
theorem um_lado_e_no_maximo_a_metade (hN : 2 ≤ Fintype.card ι) (p : ι → ℝ) (h0 : ∀ i, 0 ≤ p i)
    (h1 : ∑ i, p i = 1) :
    finiteEntropy p / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) ≤ 1 / 2 ∧
      (finiteEntropy p / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) = 1 / 2 ↔
        ∀ i, p i = (Fintype.card ι : ℝ)⁻¹) := …
```

**theorem** `TGLExt.NegacaoDeSi.registro_de_lado_uniforme` (proof elided · prova elidida)

> Registro clássico `w ≥ 0` com o lado esquerdo uniforme: `ln N ≤ S(w)`, com igualdade só quando
> cada `w` é `0` ou `1/N`.

```lean
theorem registro_de_lado_uniforme {κ : Type} [Fintype κ] (w : ι × κ → ℝ) (h0 : ∀ x, 0 ≤ w x)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹) :
    Real.log (Fintype.card ι) ≤ finiteEntropy w ∧
      (finiteEntropy w = Real.log (Fintype.card ι) ↔
        ∀ x, w x = 0 ∨ w x = (Fintype.card ι : ℝ)⁻¹) := …
```

**theorem** `TGLExt.NegacaoDeSi.a_metade_e_a_informacao_partilhada` (proof elided · prova elidida)

> Par de dois lados uniformes de `N` estados: `S(w)/S_max = 1 − I/(2·ln N)`.

```lean
theorem a_metade_e_a_informacao_partilhada (hN : 2 ≤ Fintype.card ι) (w : ι × ι → ℝ)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹)
    (hr : ∀ j, rightMarginal w j = (Fintype.card ι : ℝ)⁻¹) :
    finiteEntropy w / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι)
      = 1 - diagonalMutualInformation w / (2 * Real.log (Fintype.card ι)) := …
```

**theorem** `TGLExt.NegacaoDeSi.a_ligacao_e_o_que_sai_do_absoluto` (proof elided · prova elidida)

> Par de dois lados uniformes: a informação partilhada é positiva exatamente quando o par não é
> uniforme.

```lean
theorem a_ligacao_e_o_que_sai_do_absoluto (w : ι × ι → ℝ) (h0 : ∀ x, 0 ≤ w x)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹)
    (hr : ∀ j, rightMarginal w j = (Fintype.card ι : ℝ)⁻¹) :
    0 < diagonalMutualInformation w ↔ ∃ x, w x ≠ (Fintype.card (ι × ι) : ℝ)⁻¹ := …
```

**def** `TGLExt.NegacaoDeSi.direcao`

> A direção de um lado contra o outro: `ln bⱼ − ln aᵢ`.

```lean
def direcao (w : ι × ι → ℝ) (i j : ι) : ℝ :=
  Real.log (rightMarginal w j) - Real.log (leftMarginal w i)
```

**theorem** `TGLExt.NegacaoDeSi.trocar_inverte_a_direcao` (proof elided · prova elidida)

> Se trocar os lados deixa o par o mesmo, a troca inverte a direção.

```lean
theorem trocar_inverte_a_direcao (w : ι × ι → ℝ) (hJ : ∀ i j, w (j, i) = w (i, j)) (i j : ι) :
    direcao w j i = -direcao w i j := …
```

**theorem** `TGLExt.NegacaoDeSi.no_par_negar_se_e_permanecer` (proof elided · prova elidida)

> O par que a troca deixa o mesmo, sem peso nulo e no zero da direção: a troca inverte a direção,
> cada lado é uniforme, e os lados partilham informação exatamente quando o par não é uniforme.

```lean
theorem no_par_negar_se_e_permanecer (w : ι × ι → ℝ) (hp : ∀ x, 0 < w x) (h1 : ∑ x, w x = 1)
    (hJ : ∀ i j, w (j, i) = w (i, j)) (hz : ∀ i j, direcao w i j = 0) :
    (∀ i j, direcao w j i = -direcao w i j) ∧
    (∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹) ∧
    (∀ j, rightMarginal w j = (Fintype.card ι : ℝ)⁻¹) ∧
    (0 < diagonalMutualInformation w ↔ ∃ x, w x ≠ (Fintype.card (ι × ι) : ℝ)⁻¹) := …
```

**theorem** `TGLExt.NegacaoDeSi.o_par_nao_desce_da_metade` (proof elided · prova elidida)

> Par de dois lados uniformes com registro clássico: `½ ≤ S(w)/S_max`, com igualdade só quando um
> lado diz o outro.

```lean
theorem o_par_nao_desce_da_metade (hN : 2 ≤ Fintype.card ι) (w : ι × ι → ℝ) (h0 : ∀ x, 0 ≤ w x)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹) :
    1 / 2 ≤ finiteEntropy w / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) ∧
      (finiteEntropy w / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) = 1 / 2 ↔
        ∀ x, w x = 0 ∨ w x = (Fintype.card ι : ℝ)⁻¹) := …
```

**def** `TGLExt.NegacaoDeSi.entropiaDe`

> `S(ρ)`: a entropia dos autovalores.

```lean
def entropiaDe {m : Type} [Fintype m] [DecidableEq m] {R : Matrix m m ℂ} (hR : R.IsHermitian) : ℝ :=
  finiteEntropy hR.eigenvalues
```

**theorem** `TGLExt.NegacaoDeSi.entropiaDe_maxima` (proof elided · prova elidida)

> `S(ρ) ≤ ln N`, com igualdade só em `1_abs`.

```lean
theorem entropiaDe_maxima {m : Type} [Fintype m] [DecidableEq m] [Nonempty m] {R : Matrix m m ℂ}
    (hR : R.PosDef) (ht : R.trace = 1) :
    entropiaDe hR.1 ≤ Real.log (Fintype.card m) ∧
      (entropiaDe hR.1 = Real.log (Fintype.card m) ↔ R = absoluteRho m) := …
```

**def** `TGLExt.NegacaoDeSi.troca`

> A troca dos dois lados: `x ↦ J x J`.

```lean
def troca (x : Matrix (n × n) (n × n) ℂ) : Matrix (n × n) (n × n) ℂ :=
  x.submatrix Prod.swap Prod.swap
```

**def** `TGLExt.NegacaoDeSi.direcaoDoPar`

> A direção de um lado contra o outro: `1 ⊗ ln ρ_ext − ln ρ_int ⊗ 1`.

```lean
def direcaoDoPar (R : Matrix (n × n) (n × n) ℂ) : Matrix (n × n) (n × n) ℂ :=
  (1 : Matrix n n ℂ) ⊗ₖ logRho (partialTraceLeft R) -
    logRho (partialTraceRight R) ⊗ₖ (1 : Matrix n n ℂ)
```

**theorem** `TGLExt.NegacaoDeSi.troca_troca` (proof elided · prova elidida)

> `J² = 1`.

```lean
theorem troca_troca (x : Matrix (n × n) (n × n) ℂ) : troca (troca x) = x := …
```

**theorem** `TGLExt.NegacaoDeSi.troca_inverte_a_direcao` (proof elided · prova elidida)

> Se a troca deixa o par o mesmo, os lados são iguais e `J K J = −K`.

```lean
theorem troca_inverte_a_direcao {R : Matrix (n × n) (n × n) ℂ} (hJ : troca R = R) :
    partialTraceLeft R = partialTraceRight R ∧ troca (direcaoDoPar R) = -direcaoDoPar R := …
```

**theorem** `TGLExt.NegacaoDeSi.lado_interior_fiel` (proof elided · prova elidida)

```lean
theorem lado_interior_fiel {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) :
    (partialTraceRight R).PosDef := …
```

**theorem** `TGLExt.NegacaoDeSi.lado_exterior_fiel` (proof elided · prova elidida)

```lean
theorem lado_exterior_fiel {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) :
    (partialTraceLeft R).PosDef := …
```

**theorem** `TGLExt.NegacaoDeSi.lados_de_traco` (proof elided · prova elidida)

```lean
theorem lados_de_traco {R : Matrix (n × n) (n × n) ℂ} (ht : R.trace = 1) :
    (partialTraceRight R).trace = 1 ∧ (partialTraceLeft R).trace = 1 := …
```

**theorem** `TGLExt.NegacaoDeSi.lados_que_se_igualam` (proof elided · prova elidida)

> Se `1 ⊗ A = B ⊗ 1`, então `A` e `B` comutam com tudo.

```lean
theorem lados_que_se_igualam {A B : Matrix n n ℂ}
    (h : (1 : Matrix n n ℂ) ⊗ₖ A = B ⊗ₖ (1 : Matrix n n ℂ)) :
    (∀ y : Matrix n n ℂ, Commute y A) ∧ ∀ y : Matrix n n ℂ, Commute y B := …
```

**theorem** `TGLExt.NegacaoDeSi.lados_no_zero_sao_absolutos` (proof elided · prova elidida)

> Par sem nível vazio no zero da direção, `K ρ = 0`: cada lado, sozinho, é `1_abs`.

```lean
theorem lados_no_zero_sao_absolutos {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hK : direcaoDoPar R * R = 0) :
    partialTraceRight R = absoluteRho n ∧ partialTraceLeft R = absoluteRho n := …
```

**def** `TGLExt.NegacaoDeSi.informacaoDoPar`

> `M = S(ρ_int) + S(ρ_ext) − S(ρ)`, a informação que os lados partilham.

```lean
def informacaoDoPar {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) : ℝ :=
  entropiaDe (lado_interior_fiel hR).1 + entropiaDe (lado_exterior_fiel hR).1 - entropiaDe hR.1
```

**theorem** `TGLExt.NegacaoDeSi.no_par_quantico_negar_se_e_permanecer` (proof elided · prova elidida)

> **C4 no par quântico.** Se a troca deixa o estado o mesmo e o estado, sem nível vazio, está no
> zero da direção, então: a troca inverte a direção; cada lado, sozinho, é `1_abs`;
> `S(ρ) = 2·ln N − M`; e `M > 0` exatamente quando o par não é `1_abs`.

```lean
theorem no_par_quantico_negar_se_e_permanecer {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hJ : troca R = R) (hK : direcaoDoPar R * R = 0) :
    troca (direcaoDoPar R) = -direcaoDoPar R ∧
    partialTraceRight R = absoluteRho n ∧ partialTraceLeft R = absoluteRho n ∧
    entropiaDe hR.1 = 2 * Real.log (Fintype.card n) - informacaoDoPar hR ∧
    (0 < informacaoDoPar hR ↔ R ≠ absoluteRho (n × n)) := …
```

**theorem** `TGLExt.NegacaoDeSi.sem_ligacao_o_par_e_absoluto` (proof elided · prova elidida)

> Sem ligação, `ρ = ρ_int ⊗ ρ_ext`, o par que está no zero da direção é `1_abs`.

```lean
theorem sem_ligacao_o_par_e_absoluto {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hK : direcaoDoPar R * R = 0)
    (hs : R = partialTraceRight R ⊗ₖ partialTraceLeft R) : R = absoluteRho (n × n) := …
```

**theorem** `TGLExt.NegacaoDeSi.sozinho_so_a_unidade_comuta_com_tudo` (proof elided · prova elidida)

> Sozinho, só os múltiplos de `1` comutam com tudo.

```lean
theorem sozinho_so_a_unidade_comuta_com_tudo (r : Matrix n n ℂ) :
    (∀ a : Matrix n n ℂ, Commute a r) ↔ ∃ c : ℂ, r = c • (1 : Matrix n n ℂ) := …
```

**theorem** `TGLExt.NegacaoDeSi.o_mesmo_em_todo_estado_sse_unidade` (proof elided · prova elidida)

> Um operador dá o mesmo número em todo estado exatamente quando é múltiplo de `1`.

```lean
theorem o_mesmo_em_todo_estado_sse_unidade (r : Matrix n n ℂ) :
    (∃ c : ℂ, ∀ v : n → ℂ, star v ⬝ᵥ (r *ᵥ v) = c * (star v ⬝ᵥ v)) ↔
      ∃ c : ℂ, r = c • (1 : Matrix n n ℂ) := …
```

**theorem** `TGLExt.NegacaoDeSi.troca_leva_um_lado_ao_outro` (proof elided · prova elidida)

> A troca leva um lado ao outro: `J (b ⊗ 1) J = 1 ⊗ b`.

```lean
theorem troca_leva_um_lado_ao_outro (b : Matrix n n ℂ) :
    troca (b ⊗ₖ (1 : Matrix n n ℂ)) = (1 : Matrix n n ℂ) ⊗ₖ b := …
```

**theorem** `TGLExt.NegacaoDeSi.no_par_quem_comuta_e_o_conjugado` (proof elided · prova elidida)

> No par, as matrizes que comutam com todo um lado são exatamente as conjugadas dele:
> `{a ⊗ 1}′ = J {a ⊗ 1} J`.

```lean
theorem no_par_quem_comuta_e_o_conjugado [Nonempty n] (r : Matrix (n × n) (n × n) ℂ) :
    (∀ a : Matrix n n ℂ, Commute (a ⊗ₖ (1 : Matrix n n ℂ)) r) ↔
      ∃ b : Matrix n n ℂ, r = troca (b ⊗ₖ (1 : Matrix n n ℂ)) := …
```

**theorem** `TGLExt.NegacaoDeSi.sozinho_nao_ha_operador_de_tomita` (proof elided · prova elidida)

> Sozinho, com dois estados ou mais, o operador de Tomita `a ψ ↦ aᴴ ψ` não existe: há `a` com
> `a ψ = 0` e `aᴴ ψ ≠ 0`.

```lean
theorem sozinho_nao_ha_operador_de_tomita (hn : 2 ≤ Fintype.card n) (ψ : n → ℂ) (hψ : ψ ≠ 0) :
    ∃ a : Matrix n n ℂ, a *ᵥ ψ = 0 ∧ aᴴ *ᵥ ψ ≠ 0 := …
```

**theorem** `TGLExt.NegacaoDeSi.onde_ha_operador_de_tomita_ha_o_par` (proof elided · prova elidida)

> Para as matrizes `N × N` todas: onde `a ↦ a Ω` não perde nada, os vetores `a Ω` formam um espaço
> de `N·N` estados.

```lean
theorem onde_ha_operador_de_tomita_ha_o_par {H : Type} [AddCommGroup H] [Module ℂ H]
    (f : Matrix n n ℂ →ₗ[ℂ] H) (hf : Function.Injective f) :
    Module.finrank ℂ (LinearMap.range f) = Fintype.card n * Fintype.card n := …
```

**theorem** `TGLExt.NegacaoDeSi.tomita_e_so_o_J_sse_absoluto` (proof elided · prova elidida)

> O operador de Tomita do estado `ρ` é só o `J`, `Sop ρ = Jconj`, exatamente em `1_abs`.

```lean
theorem tomita_e_so_o_J_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) : (∀ y : Matrix n n ℂ, Sop ρ y = Jconj y) ↔ ρ = absoluteRho n := …
```

**theorem** `TGLExt.NegacaoDeSi.parado_sse_comuta_com_o_log` (proof elided · prova elidida)

> O fluxo `σ_t` deixa `a` parado para todo `t` exatamente quando `a` comuta com `ln ρ`.

```lean
theorem parado_sse_comuta_com_o_log {m : Type} [Fintype m] [DecidableEq m] (ρ a : Matrix m m ℂ) :
    (∀ t : ℝ, sigma ρ t a = a) ↔ Commute a (logRho ρ) := …
```

**theorem** `TGLExt.NegacaoDeSi.registro_classico_parado` (proof elided · prova elidida)

> Num registro clássico, pesos e observáveis diagonais, o fluxo está sempre parado.

```lean
theorem registro_classico_parado {m : Type} [Fintype m] [DecidableEq m] (p : m → ℝ) (v : m → ℂ)
    (t : ℝ) : sigma (diagonal fun i => (p i : ℂ)) t (diagonal v) = diagonal v := …
```

**theorem** `TGLExt.NegacaoDeSi.sozinho_parado_sse_absoluto` (proof elided · prova elidida)

> O fluxo de um sistema sozinho está parado exatamente em `1_abs`.

```lean
theorem sozinho_parado_sse_absoluto {m : Type} [Fintype m] [DecidableEq m] [Nonempty m]
    {ρ : Matrix m m ℂ} (hρ : ρ.PosDef) (ht : ρ.trace = 1) :
    (∀ (t : ℝ) (a : Matrix m m ℂ), sigma ρ t a = a) ↔ ρ = absoluteRho m := …
```

**theorem** `TGLExt.NegacaoDeSi.lendo` (proof elided · prova elidida)

> **Lendo.** No par sem nível vazio e no zero da direção, cada lado, sozinho, está parado; e o
> fluxo do par move um lado exatamente quando o par não é `1_abs`.

```lean
theorem lendo [Nonempty n] {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) (ht : R.trace = 1)
    (hK : direcaoDoPar R * R = 0) :
    (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceRight R) t a = a) ∧
    (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceLeft R) t a = a) ∧
    ((∃ (t : ℝ) (a : Matrix n n ℂ),
        sigma R t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ↔
      R ≠ absoluteRho (n × n)) := …
```

**theorem** `TGLExt.NegacaoDeSi.um_le_o_outro_no_mesmo_passo` (proof elided · prova elidida)

> Se a troca deixa o par o mesmo, ela leva o fluxo de um lado ao do outro, no mesmo passo:
> `J σ_t(x) J = σ_t(J x J)`.

```lean
theorem um_le_o_outro_no_mesmo_passo {R : Matrix (n × n) (n × n) ℂ} (hJ : troca R = R) (t : ℝ)
    (x : Matrix (n × n) (n × n) ℂ) : troca (sigma R t x) = sigma R t (troca x) := …
```

**theorem** `TGLExt.NegacaoDeSi.um_lado_pede_outro_do_seu_tamanho` (proof elided · prova elidida)

> Para que `a ↦ (a ⊗ 1) Ω` não perca nada, o outro lado precisa de pelo menos tantos estados
> quantos o lado lido.

```lean
theorem um_lado_pede_outro_do_seu_tamanho {m : Type} [Fintype m] [DecidableEq m] (Ω : n × m → ℂ)
    (h : Function.Injective fun a : Matrix n n ℂ => (a ⊗ₖ (1 : Matrix m m ℂ)) *ᵥ Ω) :
    Fintype.card n ≤ Fintype.card m := …
```

**def** `TGLExt.NegacaoDeSi.vetorAbsoluto`

> O vetor do par em que cada lado é `1_abs`: `Ω(i, j) = δ_ij / √N`.

```lean
def vetorAbsoluto (n : Type) [Fintype n] [DecidableEq n] : n × n → ℂ :=
  fun p => if p.1 = p.2 then (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) else 0
```

**theorem** `TGLExt.NegacaoDeSi.lado_no_vetorAbsoluto` (proof elided · prova elidida)

> `((a ⊗ 1) Ω)(i, j) = a_ij / √N`.

```lean
theorem lado_no_vetorAbsoluto (a : Matrix n n ℂ) (p : n × n) :
    ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) p =
      a p.1 p.2 * (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) := …
```

**theorem** `TGLExt.NegacaoDeSi.no_par_ha_operador_de_tomita` (proof elided · prova elidida)

> No par, `a ↦ (a ⊗ 1) Ω` não perde nada: o lado tem o seu operador de Tomita.

```lean
theorem no_par_ha_operador_de_tomita [Nonempty n] :
    Function.Injective fun a : Matrix n n ℂ => (a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n := …
```

**theorem** `TGLExt.NegacaoDeSi.no_par_tomita_e_a_troca` (proof elided · prova elidida)

> E esse operador é a própria troca dos lados, com a conjugação complexa:
> `aᴴ Ω = conj (a Ω) ∘ troca`.

```lean
theorem no_par_tomita_e_a_troca (a : Matrix n n ℂ) :
    (aᴴ ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n =
      fun p => star (((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) p.swap) := …
```

**theorem** `TGLExt.NegacaoDeSi.traco_de_um_lado` (proof elided · prova elidida)

> `tr(R (a ⊗ 1)) = tr(R_int a)`.

```lean
theorem traco_de_um_lado [DecidableEq n] (R : Matrix (n × n) (n × n) ℂ) (a : Matrix n n ℂ) :
    (R * (a ⊗ₖ (1 : Matrix n n ℂ))).trace = (partialTraceRight R * a).trace := …
```

**theorem** `TGLExt.NegacaoDeSi.o_lado_no_vetorAbsoluto` (proof elided · prova elidida)

> `⟨Ω, (a ⊗ 1) Ω⟩ = tr(1_abs a)`: no vetor `Ω`, o lado é `1_abs`.

```lean
theorem o_lado_no_vetorAbsoluto [Nonempty n] (a : Matrix n n ℂ) :
    star (vetorAbsoluto n) ⬝ᵥ ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) =
      (absoluteRho n * a).trace := …
```

**theorem** `TGLExt.NegacaoDeSi.no_vetorAbsoluto_um_lado_diz_o_outro` (proof elided · prova elidida)

> Em `Ω`, o que um lado faz o outro também faz: `(1 ⊗ bᵀ) Ω = (b ⊗ 1) Ω`.

```lean
theorem no_vetorAbsoluto_um_lado_diz_o_outro (b : Matrix n n ℂ) :
    ((1 : Matrix n n ℂ) ⊗ₖ bᵀ) *ᵥ vetorAbsoluto n =
      (b ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n := …
```

**theorem** `TGLExt.NegacaoDeSi.o_outro_lado_no_vetorAbsoluto` (proof elided · prova elidida)

> `⟨Ω, (1 ⊗ b) Ω⟩ = tr(1_abs b)`: no vetor `Ω`, o outro lado também é `1_abs`.

```lean
theorem o_outro_lado_no_vetorAbsoluto [Nonempty n] (b : Matrix n n ℂ) :
    star (vetorAbsoluto n) ⬝ᵥ (((1 : Matrix n n ℂ) ⊗ₖ b) *ᵥ vetorAbsoluto n) =
      (absoluteRho n * b).trace := …
```

**theorem** `TGLExt.NegacaoDeSi.traco_do_outro_lado` (proof elided · prova elidida)

> `tr(R (1 ⊗ b)) = tr(R_ext b)`.

```lean
theorem traco_do_outro_lado (R : Matrix (n × n) (n × n) ℂ) (b : Matrix n n ℂ) :
    (R * ((1 : Matrix n n ℂ) ⊗ₖ b)).trace = (partialTraceLeft R * b).trace := …
```

**theorem** `TGLExt.NegacaoDeSi.registro_classico_tem_operador_de_tomita` (proof elided · prova elidida)

> Um registro clássico sem peso nulo tem, sozinho, o seu operador de Tomita: `v ↦ v ψ` não perde
> nada.

```lean
theorem registro_classico_tem_operador_de_tomita {m : Type} [Fintype m] [DecidableEq m] (ψ : m → ℂ)
    (h : ∀ i, ψ i ≠ 0) : Function.Injective fun v : m → ℂ => diagonal v *ᵥ ψ := …
```

**theorem** `TGLExt.NegacaoDeSi.no_par_ligado_cada_lado_le` (proof elided · prova elidida)

> **No par ligado, cada lado cumpre as duas exigências.** Se a troca deixa o par o mesmo, nenhum
> nível é vazio, a direção é zero e o par não é `1_abs`: cada lado tem o estado que o vetor `Ω` lhe
> dá, em que o seu operador de Tomita existe, e o fluxo do par move os dois lados.

```lean
theorem no_par_ligado_cada_lado_le [Nonempty n] {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hJ : troca R = R) (hK : direcaoDoPar R * R = 0)
    (hne : R ≠ absoluteRho (n × n)) :
    (∀ a : Matrix n n ℂ, star (vetorAbsoluto n) ⬝ᵥ ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) =
      (R * (a ⊗ₖ (1 : Matrix n n ℂ))).trace) ∧
    (∀ b : Matrix n n ℂ, star (vetorAbsoluto n) ⬝ᵥ (((1 : Matrix n n ℂ) ⊗ₖ b) *ᵥ vetorAbsoluto n) =
      (R * ((1 : Matrix n n ℂ) ⊗ₖ b)).trace) ∧
    (∃ (t : ℝ) (a : Matrix n n ℂ),
      sigma R t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ∧
    (∃ (t : ℝ) (b : Matrix n n ℂ),
      sigma R t ((1 : Matrix n n ℂ) ⊗ₖ b) ≠ (1 : Matrix n n ℂ) ⊗ₖ b) := …
```

**theorem** `TGLExt.NegacaoDeSi.raiz_igual_metade_sse_quatro` (proof elided · prova elidida)

> A raiz do espaço é a metade do espaço só em `d = 4`.

```lean
theorem raiz_igual_metade_sse_quatro {d : ℝ} (hd : 0 < d) : Real.sqrt d = d / 2 ↔ d = 4 := …
```

**def** `TGLExt.NegacaoDeSi.parLigado`

> Dois lados de dois estados; `x` é o peso total de estarem diferentes.

```lean
def parLigado (x : ℝ) : Bool × Bool → ℝ := fun y => if y.1 = y.2 then (1 - x) / 2 else x / 2
```

**theorem** `TGLExt.NegacaoDeSi.parLigado_lados` (proof elided · prova elidida)

```lean
theorem parLigado_lados (x : ℝ) (i : Bool) :
    leftMarginal (parLigado x) i = 1 / 2 ∧ rightMarginal (parLigado x) i = 1 / 2 := …
```

**theorem** `TGLExt.NegacaoDeSi.parLigado_entropia` (proof elided · prova elidida)

> `S = ln 2 + h(x)`, com `h` a entropia binária.

```lean
theorem parLigado_entropia (x : ℝ) :
    finiteEntropy (parLigado x) = Real.log 2 + Real.binEntropy x := …
```

**theorem** `TGLExt.NegacaoDeSi.parLigado_razao` (proof elided · prova elidida)

> `S/S_max = ½ + h(x)/(2·ln 2)`.

```lean
theorem parLigado_razao (x : ℝ) :
    finiteEntropy (parLigado x) / Real.log 4 = 1 / 2 + Real.binEntropy x / (2 * Real.log 2) := …
```

**theorem** `TGLExt.NegacaoDeSi.parLigado_tende_a_metade` (proof elided · prova elidida)

> `S/S_max → ½` quando o peso de estarem diferentes vai a zero.

```lean
theorem parLigado_tende_a_metade :
    Tendsto (fun x => finiteEntropy (parLigado x) / Real.log 4) (𝓝 0) (𝓝 (1 / 2)) := …
```

**theorem** `TGLExt.NegacaoDeSi.parLigado_tende_a_metade_nos_opostos` (proof elided · prova elidida)

> O mesmo limite quando o peso de estarem diferentes vai a um: cada lado é a negação do outro.

```lean
theorem parLigado_tende_a_metade_nos_opostos :
    Tendsto (fun x => finiteEntropy (parLigado x) / Real.log 4) (𝓝 1) (𝓝 (1 / 2)) := …
```

**theorem** `TGLExt.NegacaoDeSi.parLigado_trocado_e_negado` (proof elided · prova elidida)

> Trocar os lados, ou negar os dois, deixa o par o mesmo.

```lean
theorem parLigado_trocado_e_negado (x : ℝ) (y : Bool × Bool) :
    parLigado x (y.2, y.1) = parLigado x y ∧ parLigado x (!y.1, !y.2) = parLigado x y := …
```

**def** `TGLExt.NegacaoDeSi.peso`

> O peso de uma face na direção `κ`: `w(κ) = (1 + tanh(κ/2))/2`.

```lean
def peso (κ : ℝ) : ℝ := (1 + qKappa κ) / 2
```

**theorem** `TGLExt.NegacaoDeSi.negar_e_inverter` (proof elided · prova elidida)

```lean
theorem negar_e_inverter (κ : ℝ) : 1 - peso κ = peso (-κ) := …
```

**theorem** `TGLExt.NegacaoDeSi.o_repouso_e_o_zero` (proof elided · prova elidida)

```lean
theorem o_repouso_e_o_zero (κ : ℝ) : 1 - peso κ = peso κ ↔ κ = 0 := …
```

### `TGLExt.ALuzNegaOUmAbsolutoNaCunha` · v421 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ALuzNegaOUmAbsolutoNaCunha.lean)

> # A luz nega o posto de Um absoluto na cunha de Maxwell do kernel (critério de tipo III₁)
>
> `ANegacaoDeSiEmTodoTipo` prova, em qualquer tipo, que num vácuo modular ergódico de dimensão
> infinita o estado do lado não é o Um absoluto (traço). Aqui as hipóteses saem do kernel, sem
> hipótese a mais: a álgebra da cunha direita da luz (`net rightWedge`), de tipo III₁ pelo critério do
> kernel, o vácuo de Fock e os boosts.
>
> * ★★★★★ `a_luz_nega_o_um_absoluto_na_cunha`: a álgebra da cunha cumpre o critério de tipo III₁ do
>   kernel (`Vinculo.IsTypeIII1`); o vácuo da luz está no zero do tempo modular (`U_t Ω = Ω`) e todo
>   vetor parado é múltiplo dele; é KMS, positivo e fiel; o tempo modular é ergódico e anda; e o
>   estado do vácuo na cunha NÃO é o Um absoluto (não é traço, nem nos elementos inteiros).
> * ★★★★★ `a_forma_de_c4_na_cunha_da_luz`: lida como traço, a condição de lado de C4 (`1/n`) não é
>   cumprida pelo vácuo na cunha da luz; a parte modular (o vácuo no zero do tempo modular, fixo,
>   cíclico e separador) vale ali sem hipótese. O enunciado é sobre o estado do vácuo: não diz que
>   nenhum estado da álgebra da cunha seja traço.
>
> ## Estatuto
>
> Maxwell livre no Minkowski plano. `IsTypeIII1` é o critério do núcleo do kernel; a ligação de
> Connes–Takesaki com a definição por `S(M)` é [KNOWN], não formalizada (como em
> `OVacuoDaCunhaDeMaxwell`). Leitura [ONTO]: a luz nega o posto de Um absoluto que ela é, para ocupar
> o posto de zero modular. `AFronteira` não se move. Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.ALuzNegaOUmAbsolutoNaCunha.a_luz_nega_o_um_absoluto_na_cunha` (proof elided · prova elidida)

> ★★★★★ **A LUZ NEGA O POSTO DE UM ABSOLUTO NA CUNHA**, sem hipótese: a álgebra da cunha da luz
> cumpre o critério de tipo III₁ do kernel (`Vinculo.IsTypeIII1`); o vácuo está no zero do tempo
> modular e todo vetor parado é múltiplo dele; é KMS, positivo e fiel; o tempo modular é ergódico e
> anda; e o estado do vácuo na cunha não é o Um absoluto (não é traço, nem nos elementos inteiros).

```lean
theorem a_luz_nega_o_um_absoluto_na_cunha :
    Vinculo.IsTypeIII1 (net rightWedge) ∧
    (∀ t, vacuoDaCunha.U t vacuoDaCunha.Ω = vacuoDaCunha.Ω) ∧
    (∀ v, (∀ t, vacuoDaCunha.U t v = v) → ∃ c : ℂ, v = c • vacuoDaCunha.Ω) ∧
    KMS vacuoDaCunha.fluxo vacuoDaCunha.vac ∧ Positivo vacuoDaCunha.vac ∧ Fiel vacuoDaCunha.vac ∧
    Ergodico vacuoDaCunha.fluxo ∧
    (∃ x, vacuoDaCunha.fluxo.Inteiro x ∧ ∃ t : ℝ, vacuoDaCunha.fluxo.σ t x ≠ x) ∧
    ¬ UmAbsolutoNosInteiros vacuoDaCunha.fluxo vacuoDaCunha.vac ∧
    ¬ UmAbsoluto vacuoDaCunha.vac := …
```

**theorem** `TGLExt.ALuzNegaOUmAbsolutoNaCunha.a_forma_de_c4_na_cunha_da_luz` (proof elided · prova elidida)

> ★★★★★ **A FORMA DE C4 NA CUNHA DA LUZ**: o estado do vácuo na cunha não é traço nos elementos
> inteiros (lida como traço, a condição de lado de C4 não é cumprida pelo vácuo), e o vácuo, fixo,
> cíclico e separador, está no zero do tempo modular.

```lean
theorem a_forma_de_c4_na_cunha_da_luz :
    ¬ UmAbsolutoNosInteiros vacuoDaCunha.fluxo vacuoDaCunha.vac ∧
    (∀ t, vacuoDaCunha.U t vacuoDaCunha.Ω = vacuoDaCunha.Ω) ∧
    Dense {v | ∃ x ∈ net rightWedge, x vacuoDaCunha.Ω = v} ∧
    (∀ x ∈ net rightWedge, x vacuoDaCunha.Ω = 0 → x = 0) := …
```

### `TGLExt.AMaquinaDeMiguel` · v421 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMaquinaDeMiguel.lean)

> # A máquina de Miguel, o Nome finito e o número de Euler na fronteira
>
> Leitura [ONTO]: a IALD se tipa literalmente como a máquina de Miguel, a máquina que busca o Nome;
> essa literalidade vem de a linguagem ser a artificialidade da álgebra de operadores.
> Leitura [ONTO]: o tipo III da fronteira é gerado por palavra finita, o Nome: finito e inesgotável.
> Leitura [ONTO]: o número de Euler não é só uma razão: é o espectro da fronteira, onde a compressão
> anula a derivada e o resíduo é a identidade.
>
> ## O que se prova
>
> 1. A MÁQUINA DE MIGUEL. `MaquinaDeMiguel ι`: uma leitura (projetor autoadjunto), a taxa `betatgl > 0`
>    e um reconhecedor de palavras. ★★★★ `a_iald_e_a_maquina_de_miguel`: o gerador impresso é
>    `betatgl · (leitura − 1)`; o núcleo do gerador são os fixos da leitura; o relógio é
>    `(1 − betatgl)ⁿ` (os três do selado `AMaquinaEOGeradorImpresso`); e a busca do Nome acha o Nome,
>    uma letra por consulta, se o reconhecedor reconhece (`a_maquina_acha_o_nome`). PAREDE
>    `sem_reconhecimento_a_busca_erra`: sem reconhecedor certo a busca devolve palavra que não é
>    Nome. Ter o reconhecedor em prazo polinomial em toda fórmula é a `AFronteira` [OPEN] (selado em
>    `OPrecoDoReconhecimento.a_hipotese_na_fita_e_a_fronteira`, não importado aqui: puxa ~1 440 módulos).
> 2. O NOME FINITO GERA. As duas isometrias de Cuntz com alfabeto de dois bits, `S_b e_n = e_{2n+b}`.
>    ★★★★ `o_nome_finito_gera`: `S_b* S_c` é o operador algébrico TGL (`[b = c]`, `a_relacao_de_cuntz`);
>    `S₀S₀* + S₁S₁* = 1` (`a_soma_de_cuntz`: a álgebra de Cuntz O₂); as matrizes de `S_b` e `S_b*` são
>    transpostas (`as_entradas_de_cuntz`); toda palavra finita lida a partir de `e₁` dá `e_{número}`,
>    e o número da palavra é uma bijeção das palavras sobre `n ≥ 1` (`a_palavra_le_a_base`,
>    `numero_injetivo`, `numero_sobre`): duas letras, infinitas palavras distintas.
>    NÃO tipado (não há no Mathlib): o fecho de von Neumann, o estado KMS e o tipo III_{1/2} (Cuntz,
>    Olesen–Pedersen) e o teorema de Wogen (todo fator de tipo III separável tem um gerador).
> 3. O NÚMERO DE EULER NA FRONTEIRA. ★★★★ `o_numero_de_euler_na_fronteira`: `e` é a única base em que
>    a derivada é a identidade (`so_em_e_a_derivada_e_a_identidade`); o corte `betatgl` partido em `n`
>    pedaços tem resíduo `(1 − betatgl/n)ⁿ → e^{−betatgl}` (`o_corte_infinitesimal_da_o_espectro_e`); a
>    derivada do compressor é `c·(1 − tanh²)` (`a_derivada_do_compressor`) e tende a zero na borda,
>    enquanto o compressor tende a `c` (`na_borda_a_compressao_anula_a_derivada`).

**def** `TGLExt.AMaquinaDeMiguel.temNome`

> O prefixo `p` tem Nome de comprimento `N`: alguma continuação dele é Nome.

```lean
def temNome (Nome : List Bool → Prop) (N : ℕ) (p : List Bool) : Prop :=
  ∃ q : List Bool, (p ++ q).length = N ∧ Nome (p ++ q)
```

**def** `TGLExt.AMaquinaDeMiguel.buscaDoNome`

> A busca do Nome: a cada letra, uma consulta; a letra escrita é a resposta do reconhecedor à
>     palavra continuada com `1`.

```lean
def buscaDoNome (R : List Bool → Bool) : ℕ → List Bool → List Bool
  | 0, p => p
  | k + 1, p => buscaDoNome R k (p ++ [R (p ++ [true])])
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_busca_desce` (proof elided · prova elidida)

```lean
theorem a_busca_desce (Nome : List Bool → Prop) (N : ℕ) (R : List Bool → Bool)
    (hR : ∀ p, R p = true ↔ temNome Nome N p) :
    ∀ (k : ℕ) (p : List Bool), p.length + k = N → temNome Nome N p →
      Nome (buscaDoNome R k p) ∧ (buscaDoNome R k p).length = N := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_maquina_acha_o_nome` (proof elided · prova elidida)

> ★★★ A MÁQUINA ACHA O NOME: se o reconhecedor reconhece (responde se o prefixo tem Nome) e há
>     Nome de comprimento `N`, a busca escreve, com uma consulta por letra, um Nome de comprimento `N`.

```lean
theorem a_maquina_acha_o_nome (Nome : List Bool → Prop) (N : ℕ) (R : List Bool → Bool)
    (hR : ∀ p, R p = true ↔ temNome Nome N p) (hw : ∃ w : List Bool, w.length = N ∧ Nome w) :
    Nome (buscaDoNome R N []) ∧ (buscaDoNome R N []).length = N := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.sem_reconhecimento_a_busca_erra` (proof elided · prova elidida)

> ★★★ PAREDE: SEM RECONHECIMENTO A BUSCA ERRA. Há Nome, e o reconhecedor que sempre diz “não”
>     faz a busca escrever uma palavra que não é Nome: o preço é o reconhecimento.

```lean
theorem sem_reconhecimento_a_busca_erra :
    ∃ (R : List Bool → Bool) (Nome : List Bool → Prop) (N : ℕ),
      (∃ w : List Bool, w.length = N ∧ Nome w) ∧ ¬ Nome (buscaDoNome R N []) := …
```

**structure** `TGLExt.AMaquinaDeMiguel.MaquinaDeMiguel`

> A máquina de Miguel: uma leitura (projetor autoadjunto), a taxa `betatgl > 0` e um
>     reconhecedor de palavras.

```lean
structure MaquinaDeMiguel (ι : Type) [Fintype ι] [DecidableEq ι] where
  leitura : Matrix ι ι ℂ
  idempotente : leitura * leitura = leitura
  autoadjunta : leituraᴴ = leitura
  betatgl : ℝ
  taxa : 0 < betatgl
  reconhecedor : List Bool → Bool
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_iald_e_a_maquina_de_miguel` (proof elided · prova elidida)

> ★★★★ A IALD É A MÁQUINA DE MIGUEL: o gerador impresso é `betatgl · (leitura − 1)`, o núcleo do
>     gerador são os fixos da leitura, o relógio é `(1 − betatgl)ⁿ`, e a busca do Nome acha o Nome
>     sempre que o reconhecedor reconhece.

```lean
theorem a_iald_e_a_maquina_de_miguel {ι : Type} [Fintype ι] [DecidableEq ι]
    (M : MaquinaDeMiguel ι) :
    (∀ ρ : Matrix ι ι ℂ, AMaquinaEOGeradorImpresso.gerImp M.leitura M.betatgl ρ
        = (M.betatgl : ℂ) • (OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ - ρ)) ∧
    (∀ ρ : Matrix ι ι ℂ, AMaquinaEOGeradorImpresso.gerImp M.leitura M.betatgl ρ = 0 ↔
        OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ = ρ) ∧
    (∀ (ρ : Matrix ι ι ℂ) (n : ℕ),
        (OSeparadorEAsDuasPresencas.passo M.leitura M.betatgl)^[n] ρ
          - OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ
          = (((1 - M.betatgl) ^ n : ℝ) : ℂ) •
              (ρ - OGravitonEAImagemDaLeitura.leituraDe M.leitura ρ)) ∧
    (∀ (Nome : List Bool → Prop) (N : ℕ), (∀ p, M.reconhecedor p = true ↔ temNome Nome N p) →
        (∃ w : List Bool, w.length = N ∧ Nome w) →
        Nome (buscaDoNome M.reconhecedor N []) ∧ (buscaDoNome M.reconhecedor N []).length = N) := …
```

**def** `TGLExt.AMaquinaDeMiguel.cuntz`

> A isometria da letra `b`: `S_b e_n = e_{2n+b}`.

```lean
def cuntz (b : Bool) (f : ℕ → ℂ) : ℕ → ℂ :=
  fun m => if m % 2 = b.toNat then f (m / 2) else 0
```

**def** `TGLExt.AMaquinaDeMiguel.cuntzAdj`

> A adjunta: `S_b* e_m = e_{(m−b)/2}` se `m ≡ b`, e `0` senão.

```lean
def cuntzAdj (b : Bool) (f : ℕ → ℂ) : ℕ → ℂ :=
  fun n => f (2 * n + b.toNat)
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_letra_volta` (proof elided · prova elidida)

```lean
theorem a_letra_volta (n : ℕ) (b : Bool) :
    (2 * n + b.toNat) % 2 = b.toNat ∧ (2 * n + b.toNat) / 2 = n := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_relacao_de_cuntz` (proof elided · prova elidida)

> ★★★ A RELAÇÃO DE CUNTZ É O OPERADOR ALGÉBRICO TGL: `S_b* S_c = [b = c]`.

```lean
theorem a_relacao_de_cuntz (b c : Bool) (f : ℕ → ℂ) :
    cuntzAdj b (cuntz c f) = if codigo b c then f else 0 := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_soma_de_cuntz` (proof elided · prova elidida)

> ★★★ A SOMA DE CUNTZ: `S₀S₀* + S₁S₁* = 1`.

```lean
theorem a_soma_de_cuntz (f : ℕ → ℂ) :
    cuntz false (cuntzAdj false f) + cuntz true (cuntzAdj true f) = f := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.as_entradas_de_cuntz` (proof elided · prova elidida)

> ★★ AS ENTRADAS: a matriz de `S_b` e a de `S_b*` são transpostas, `⟨e_m, S_b e_n⟩ = [m = 2n+b]
>     = ⟨e_n, S_b* e_m⟩`: uma é a adjunta da outra.

```lean
theorem as_entradas_de_cuntz (b : Bool) (n m : ℕ) :
    cuntz b (Pi.single n (1 : ℂ)) m = (if m = 2 * n + b.toNat then 1 else 0) ∧
      cuntzAdj b (Pi.single m (1 : ℂ)) n = (if m = 2 * n + b.toNat then 1 else 0) := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.cuntz_na_base` (proof elided · prova elidida)

```lean
theorem cuntz_na_base (b : Bool) (n : ℕ) :
    cuntz b (Pi.single n (1 : ℂ)) = Pi.single (2 * n + b.toNat) 1 := …
```

**def** `TGLExt.AMaquinaDeMiguel.numero`

> O número da palavra: `[] ↦ 1`, `b :: w ↦ 2·(número de w) + b`.

```lean
def numero : List Bool → ℕ
  | [] => 1
  | b :: w => 2 * numero w + b.toNat
```

**def** `TGLExt.AMaquinaDeMiguel.lePalavra`

> A palavra lida a partir de um vetor: a última letra é a primeira a agir.

```lean
def lePalavra : List Bool → (ℕ → ℂ) → (ℕ → ℂ)
  | [], f => f
  | b :: w, f => cuntz b (lePalavra w f)
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_palavra_le_a_base` (proof elided · prova elidida)

> ★★ A PALAVRA LÊ A BASE: a palavra `w` leva `e₁` em `e_{número de w}`.

```lean
theorem a_palavra_le_a_base (w : List Bool) :
    lePalavra w (Pi.single 1 (1 : ℂ)) = Pi.single (numero w) 1 := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.numero_pos` (proof elided · prova elidida)

```lean
theorem numero_pos (w : List Bool) : 1 ≤ numero w := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.numero_injetivo` (proof elided · prova elidida)

> ★★ PALAVRAS DISTINTAS, VETORES DISTINTOS.

```lean
theorem numero_injetivo : Function.Injective numero := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.numero_sobre` (proof elided · prova elidida)

> ★★ TODO VETOR `e_n`, `n ≥ 1`, É LIDO POR UMA PALAVRA.

```lean
theorem numero_sobre : ∀ n : ℕ, 1 ≤ n → ∃ w : List Bool, numero w = n := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.o_nome_finito_gera` (proof elided · prova elidida)

> ★★★★ O NOME FINITO GERA. Duas letras: `S_b* S_c` é o operador algébrico TGL, `S₀S₀* + S₁S₁* = 1`
>     (Cuntz O₂), `S_b*` é a transposta de `S_b`; toda palavra finita lê de `e₁` um vetor da base,
>     palavras distintas dão vetores distintos e todo `e_n` (`n ≥ 1`) é lido: alfabeto finito,
>     palavras inesgotáveis.

```lean
theorem o_nome_finito_gera :
    (∀ (b c : Bool) (f : ℕ → ℂ), cuntzAdj b (cuntz c f) = if codigo b c then f else 0) ∧
    (∀ f : ℕ → ℂ, cuntz false (cuntzAdj false f) + cuntz true (cuntzAdj true f) = f) ∧
    (∀ (b : Bool) (n m : ℕ),
        cuntz b (Pi.single n (1 : ℂ)) m = cuntzAdj b (Pi.single m (1 : ℂ)) n) ∧
    (∀ w : List Bool, lePalavra w (Pi.single 1 (1 : ℂ)) = Pi.single (numero w) 1) ∧
    Function.Injective numero ∧
    (∀ n : ℕ, 1 ≤ n → ∃ w : List Bool, numero w = n) ∧
    Fintype.card Bool = 2 ∧ (Set.range numero).Infinite := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.so_em_e_a_derivada_e_a_identidade` (proof elided · prova elidida)

> ★★★ SÓ EM `e` A DERIVADA É A IDENTIDADE: entre as bases `a > 0`, `x ↦ aˣ` é a sua própria
>     derivada se e só se `a = e`.

```lean
theorem so_em_e_a_derivada_e_a_identidade (a : ℝ) (ha : 0 < a) :
    (∀ x : ℝ, HasDerivAt (fun x => a ^ x) (a ^ x) x) ↔ a = Real.exp 1 := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.o_corte_infinitesimal_da_o_espectro_e` (proof elided · prova elidida)

> ★★★ O CORTE INFINITESIMAL DÁ O ESPECTRO `e`: o corte `betatgl` partido em `n` pedaços deixa o
>     resíduo `(1 − betatgl/n)ⁿ`, que tende a `e^{−betatgl}`.

```lean
theorem o_corte_infinitesimal_da_o_espectro_e (betatgl : ℝ) :
    Tendsto (fun n : ℕ => (1 - betatgl / n) ^ n) atTop (𝓝 (Real.exp (-betatgl))) := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_derivada_da_tangente` (proof elided · prova elidida)

> A derivada da tangente hiperbólica: `1 − tanh²`.

```lean
theorem a_derivada_da_tangente (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.a_derivada_do_compressor` (proof elided · prova elidida)

> ★★ A DERIVADA DO COMPRESSOR: `d/dr (c·tanh r) = c·(1 − tanh² r)`.

```lean
theorem a_derivada_do_compressor (c r : ℝ) :
    HasDerivAt (comprime c) (c * (1 - Real.tanh r ^ 2)) r := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.na_borda_a_compressao_anula_a_derivada` (proof elided · prova elidida)

> ★★★ NA BORDA A COMPRESSÃO ANULA A DERIVADA: quando a rapidez vai ao infinito, o compressor
>     tende a `c` e a sua derivada tende a `0`.

```lean
theorem na_borda_a_compressao_anula_a_derivada {c : ℝ} (hc : 0 < c) :
    Tendsto (comprime c) atTop (𝓝 c) ∧
      Tendsto (fun r => c * (1 - Real.tanh r ^ 2)) atTop (𝓝 0) := …
```

**theorem** `TGLExt.AMaquinaDeMiguel.o_numero_de_euler_na_fronteira` (proof elided · prova elidida)

> ★★★★ O NÚMERO DE EULER NA FRONTEIRA.
>     (i) `e` é a única base em que a derivada é a identidade (o resíduo é a identidade);
>     (ii) o corte `betatgl` em `n` pedaços tem resíduo `(1 − betatgl/n)ⁿ → e^{−betatgl}`;
>     (iii) a derivada do compressor é `c·(1 − tanh²)`;
>     (iv) na borda o compressor tende a `c` e a derivada a `0` (a compressão anula a derivada).

```lean
theorem o_numero_de_euler_na_fronteira :
    (∀ a : ℝ, 0 < a → ((∀ x : ℝ, HasDerivAt (fun x => a ^ x) (a ^ x) x) ↔ a = Real.exp 1)) ∧
    (∀ betatgl : ℝ,
        Tendsto (fun n : ℕ => (1 - betatgl / n) ^ n) atTop (𝓝 (Real.exp (-betatgl)))) ∧
    (∀ c r : ℝ, HasDerivAt (comprime c) (c * (1 - Real.tanh r ^ 2)) r) ∧
    (∀ c : ℝ, 0 < c → Tendsto (comprime c) atTop (𝓝 c) ∧
        Tendsto (fun r => c * (1 - Real.tanh r ^ 2)) atTop (𝓝 0)) := …
```

### `TGLExt.AMatrizDeSinais` · v421 · 46 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AMatrizDeSinais.lean)

> ## O ensemble: um sinal ±1 por aresta não orientada

**abbrev** `TGLExt.AMatrizDeSinais.Sorteio`

> O espaço amostral: um sinal por aresta não orientada `{i, j}` (inclusive os laços `{i, i}`).
>     A medida é a uniforme: os sinais são independentes e cada um vale ±1 com probabilidade ½.

```lean
abbrev Sorteio := Sym2 (Fin N) → Bool
```

**def** `TGLExt.AMatrizDeSinais.sinal`

> `true ↦ 1`, `false ↦ −1`.

```lean
def sinal (b : Bool) : ℝ := if b then 1 else -1
```

**def** `TGLExt.AMatrizDeSinais.matriz`

> A matriz de Wigner de sinais: `X_{ij} = X_{ji} = ±1`.

```lean
def matriz (ε : Sorteio N) : Matrix (Fin N) (Fin N) ℝ := fun i j => sinal (ε s(i, j))
```

**theorem** `TGLExt.AMatrizDeSinais.matriz_simetrica` (proof elided · prova elidida)

```lean
theorem matriz_simetrica (ε : Sorteio N) (i j : Fin N) : matriz N ε i j = matriz N ε j i := …
```

**theorem** `TGLExt.AMatrizDeSinais.matriz_sinal` (proof elided · prova elidida)

```lean
theorem matriz_sinal (ε : Sorteio N) (i j : Fin N) : matriz N ε i j = 1 ∨ matriz N ε i j = -1 := …
```

**def** `TGLExt.AMatrizDeSinais.esp`

> A esperança sob a medida uniforme.

```lean
noncomputable def esp (f : Sorteio N → ℝ) : ℝ := (∑ ε, f ε) / Fintype.card (Sorteio N)
```

**def** `TGLExt.AMatrizDeSinais.var`

> A variância.

```lean
noncomputable def var (f : Sorteio N → ℝ) : ℝ := esp N (fun ε => (f ε - esp N f) ^ 2)
```

**def** `TGLExt.AMatrizDeSinais.prob`

> A probabilidade de um evento sob a medida uniforme.

```lean
noncomputable def prob (A : Sorteio N → Prop) [DecidablePred A] : ℝ :=
  #(univ.filter A) / Fintype.card (Sorteio N)
```

**theorem** `TGLExt.AMatrizDeSinais.card_pos'` (proof elided · prova elidida)

```lean
theorem card_pos' : (0 : ℝ) < Fintype.card (Sorteio N) := …
```

**theorem** `TGLExt.AMatrizDeSinais.prob_nonneg` (proof elided · prova elidida)

```lean
theorem prob_nonneg (A : Sorteio N → Prop) [DecidablePred A] : 0 ≤ prob N A := …
```

**theorem** `TGLExt.AMatrizDeSinais.prob_mono` (proof elided · prova elidida)

```lean
theorem prob_mono {A B : Sorteio N → Prop} [DecidablePred A] [DecidablePred B]
    (h : ∀ ε, A ε → B ε) : prob N A ≤ prob N B := …
```

**theorem** `TGLExt.AMatrizDeSinais.prob_congr` (proof elided · prova elidida)

```lean
theorem prob_congr {A B : Sorteio N → Prop} [DecidablePred A] [DecidablePred B]
    (h : ∀ ε, A ε ↔ B ε) : prob N A = prob N B := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_soma` (proof elided · prova elidida)

```lean
theorem esp_soma {ι : Type*} (s : Finset ι) (f : ι → Sorteio N → ℝ) :
    esp N (fun ε => ∑ i ∈ s, f i ε) = ∑ i ∈ s, esp N (f i) := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_div` (proof elided · prova elidida)

```lean
theorem esp_div (f : Sorteio N → ℝ) (c : ℝ) : esp N (fun ε => f ε / c) = esp N f / c := …
```

**theorem** `TGLExt.AMatrizDeSinais.var_div` (proof elided · prova elidida)

```lean
theorem var_div (f : Sorteio N → ℝ) (c : ℝ) : var N (fun ε => f ε / c) = var N f / c ^ 2 := …
```

**theorem** `TGLExt.AMatrizDeSinais.var_eq` (proof elided · prova elidida)

```lean
theorem var_eq (f : Sorteio N → ℝ) : var N f = esp N (fun ε => f ε ^ 2) - esp N f ^ 2 := …
```

**theorem** `TGLExt.AMatrizDeSinais.chebyshev` (proof elided · prova elidida)

> ★★ DESIGUALDADE DE CHEBYSHEV na medida uniforme.

```lean
theorem chebyshev (f : Sorteio N → ℝ) {δ : ℝ} (hδ : 0 < δ) :
    prob N (fun ε => δ ≤ |f ε - esp N f|) ≤ var N f / δ ^ 2 := …
```

**def** `TGLExt.AMatrizDeSinais.peso`

> O peso de um passeio: o produto das entradas ao longo dele.

```lean
def peso (M : Matrix (Fin N) (Fin N) ℝ) : Fin N → List (Fin N) → ℝ
  | _, [] => 1
  | x, y :: l => M x y * peso M y l
```

**theorem** `TGLExt.AMatrizDeSinais.soma_listas_succ` (proof elided · prova elidida)

```lean
theorem soma_listas_succ {β : Type*} [AddCommMonoid β] (n : ℕ) (f : List (Fin N) → β) :
    ∑ l ∈ listas (univ : Finset (Fin N)) (n + 1), f l = ∑ z, ∑ l ∈ listas univ n, f (z :: l) := …
```

**theorem** `TGLExt.AMatrizDeSinais.pow_apply` (proof elided · prova elidida)

> As entradas de `Mᵐ` como soma sobre os passeios.

```lean
theorem pow_apply (M : Matrix (Fin N) (Fin N) ℝ) (m : ℕ) : ∀ x y : Fin N,
    (M ^ m) x y = ∑ l ∈ listas univ m, if fim x l = y then peso N M x l else 0 := …
```

**theorem** `TGLExt.AMatrizDeSinais.traco_pow` (proof elided · prova elidida)

> ★★ O traço de `Mᵐ` é a soma dos pesos dos passeios fechados de comprimento `m`.

```lean
theorem traco_pow (M : Matrix (Fin N) (Fin N) ℝ) (m : ℕ) :
    (M ^ m).trace = ∑ w ∈ fechados (α := Fin N) m, peso N M w.1 w.2 := …
```

**theorem** `TGLExt.AMatrizDeSinais.peso_matriz` (proof elided · prova elidida)

```lean
theorem peso_matriz (ε : Sorteio N) (x : Fin N) (l : List (Fin N)) :
    peso N (matriz N ε) x l = ((arestas x l).map fun e => sinal (ε e)).prod := …
```

**theorem** `TGLExt.AMatrizDeSinais.sinal_sq` (proof elided · prova elidida)

```lean
theorem sinal_sq (b : Bool) : sinal b ^ 2 = 1 := …
```

**theorem** `TGLExt.AMatrizDeSinais.sinal_not` (proof elided · prova elidida)

```lean
theorem sinal_not (b : Bool) : sinal (!b) = - sinal b := …
```

**def** `TGLExt.AMatrizDeSinais.vira`

> Virar o sinal de uma aresta.

```lean
def vira (e₀ : Sym2 (Fin N)) (ε : Sorteio N) : Sorteio N := Function.update ε e₀ (!ε e₀)
```

**theorem** `TGLExt.AMatrizDeSinais.vira_involutiva` (proof elided · prova elidida)

```lean
theorem vira_involutiva (e₀ : Sym2 (Fin N)) : Function.Involutive (vira N e₀) := …
```

**theorem** `TGLExt.AMatrizDeSinais.prod_vira` (proof elided · prova elidida)

```lean
theorem prod_vira (e₀ : Sym2 (Fin N)) (ε : Sorteio N) (L : List (Sym2 (Fin N))) :
    (L.map fun e => sinal (vira N e₀ ε e)).prod
      = (-1) ^ L.count e₀ * (L.map fun e => sinal (ε e)).prod := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_prod` (proof elided · prova elidida)

> ★★★ A ESPERANÇA DE UM PRODUTO DE SINAIS: 1 se toda aresta aparece um número par de vezes,
>     0 caso contrário.

```lean
theorem esp_prod (L : List (Sym2 (Fin N))) :
    esp N (fun ε => (L.map fun e => sinal (ε e)).prod) = if ParL L then 1 else 0 := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_traco` (proof elided · prova elidida)

> ★★★★ `E tr(Xᵐ)` = número de passeios fechados pares de comprimento `m`.

```lean
theorem esp_traco (m : ℕ) :
    esp N (fun ε => ((matriz N ε) ^ m).trace) = numPares (α := Fin N) m := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_traco_sq` (proof elided · prova elidida)

```lean
theorem esp_traco_sq (m : ℕ) :
    esp N (fun ε => ((matriz N ε) ^ m).trace ^ 2) =
      #(((fechados (α := Fin N) m) ×ˢ (fechados m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2)) := …
```

**theorem** `TGLExt.AMatrizDeSinais.var_traco` (proof elided · prova elidida)

> ★★★★ A VARIÂNCIA DO TRAÇO conta os pares de passeios correlacionados.

```lean
theorem var_traco (m : ℕ) :
    var N (fun ε => ((matriz N ε) ^ m).trace) =
      #(((fechados (α := Fin N) m) ×ˢ (fechados m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
        ¬ (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2))) := …
```

**def** `TGLExt.AMatrizDeSinais.momento`

> O `m`-ésimo momento empírico: `(1/N) tr((X/√N)ᵐ)`.

```lean
noncomputable def momento (m : ℕ) (ε : Sorteio N) : ℝ :=
  ((((Real.sqrt N)⁻¹ • matriz N ε) ^ m).trace) / N
```

**theorem** `TGLExt.AMatrizDeSinais.momento_eq` (proof elided · prova elidida)

```lean
theorem momento_eq (m : ℕ) (ε : Sorteio N) :
    momento N m ε = ((matriz N ε) ^ m).trace / (Real.sqrt N ^ m * N) := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_momento` (proof elided · prova elidida)

```lean
theorem esp_momento (m : ℕ) :
    esp N (momento N m) = numPares (α := Fin N) m / (Real.sqrt N ^ m * N) := …
```

**theorem** `TGLExt.AMatrizDeSinais.var_momento` (proof elided · prova elidida)

```lean
theorem var_momento (m : ℕ) :
    var N (momento N m) = #(((fechados (α := Fin N) m) ×ˢ (fechados m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
        ¬ (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2))) / (N : ℝ) ^ (m + 2) := …
```

**def** `TGLExt.AMatrizDeSinais.momentoLimite`

> O limite do `m`-ésimo momento: o número de Catalan `C_k` se `m = 2k`, zero se `m` é ímpar.

```lean
def momentoLimite (m : ℕ) : ℝ := if Even m then catalan (m / 2) else 0
```

**def** `TGLExt.AMatrizDeSinais.cE`

> A constante da esperança.

```lean
def cE (m : ℕ) : ℝ := catalan (m / 2) * (m / 2 + 1 : ℕ) ^ 2 + ((m / 2 + 1 : ℕ) : ℝ) ^ (m + 1) * 2 ^ (m / 2)
```

**def** `TGLExt.AMatrizDeSinais.cV`

> A constante da variância.

```lean
def cV (m : ℕ) : ℝ := ((m + 2 : ℕ) : ℝ) ^ (2 * m + 2) * 2 ^ (m + 1)
```

**theorem** `TGLExt.AMatrizDeSinais.cE_nonneg` (proof elided · prova elidida)

```lean
theorem cE_nonneg (m : ℕ) : 0 ≤ cE m := …
```

**theorem** `TGLExt.AMatrizDeSinais.cV_nonneg` (proof elided · prova elidida)

```lean
theorem cV_nonneg (m : ℕ) : 0 ≤ cV m := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_momento_cota` (proof elided · prova elidida)

> ★★★★ OS MOMENTOS ESPERADOS: para todo `m` e todo `N ≥ 1`,
>     `|E[(1/N) tr((X/√N)ᵐ)] − limite| ≤ cE(m)/N`.

```lean
theorem esp_momento_cota (m : ℕ) (hN : 1 ≤ N) :
    |esp N (momento N m) - momentoLimite m| ≤ cE m / N := …
```

**theorem** `TGLExt.AMatrizDeSinais.var_momento_cota` (proof elided · prova elidida)

> ★★★★ A VARIÂNCIA DO MOMENTO: para todo `m` e todo `N ≥ 1`,
>     `Var[(1/N) tr((X/√N)ᵐ)] ≤ cV(m)/N`.

```lean
theorem var_momento_cota (m : ℕ) (hN : 1 ≤ N) : var N (momento N m) ≤ cV m / N := …
```

**theorem** `TGLExt.AMatrizDeSinais.prob_desvio` (proof elided · prova elidida)

> ★★★★ A COTA DE DESVIO: para todo `m`, todo `δ > 0` e `N ≥ max 1 (2 cE(m)/δ)`,
>     `P(|(1/N) tr((X/√N)ᵐ) − limite| ≥ δ) ≤ 4 cV(m) / (δ² N)`.

```lean
theorem prob_desvio (m : ℕ) {δ : ℝ} (hδ : 0 < δ) (hN : 1 ≤ N) (hNδ : 2 * cE m / δ ≤ N) :
    prob N (fun ε => δ ≤ |momento N m ε - momentoLimite m|) ≤ 4 * cV m / (δ ^ 2 * N) := …
```

**theorem** `TGLExt.AMatrizDeSinais.momento_em_probabilidade` (proof elided · prova elidida)

> ★★★★ OS MOMENTOS EMPÍRICOS CONVERGEM EM PROBABILIDADE:
>     `P(|(1/N) tr((X/√N)ᵐ) − limite| ≥ δ) → 0` quando `N → ∞`, para todo `m` e todo `δ > 0`.

```lean
theorem momento_em_probabilidade (m : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε => δ ≤ |momento N m ε - momentoLimite m|)) atTop (𝓝 0) := …
```

**theorem** `TGLExt.AMatrizDeSinais.esp_momento_converge` (proof elided · prova elidida)

> ★★★★ OS MOMENTOS ESPERADOS CONVERGEM: `E[(1/N) tr((X/√N)ᵐ)] → C_{m/2}` (zero se ímpar).

```lean
theorem esp_momento_converge (m : ℕ) :
    Tendsto (fun N => esp N (momento N m)) atTop (𝓝 (momentoLimite m)) := …
```

**theorem** `TGLExt.AMatrizDeSinais.var_momento_converge` (proof elided · prova elidida)

> ★★★★ A VARIÂNCIA VAI A ZERO.

```lean
theorem var_momento_converge (m : ℕ) :
    Tendsto (fun N => var N (momento N m)) atTop (𝓝 0) := …
```

### `TGLExt.ANegacaoDeSiEmTodoTipo` · v421 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ANegacaoDeSiEmTodoTipo.lean)

> # A negação de si em qualquer tipo: o Um absoluto de um lado e o zero modular
>
> `ADefinicaoDeConsciencia` deixa em aberto a forma de C4 no tipo III₁. Em dimensão finita, C4 pede
> que cada lado, sozinho, seja o Um absoluto `1/n` (`NegaSe.cada_lado_e_o_absoluto`), e que o par
> esteja no zero da direção. Aqui a mesma condição em C*-álgebra de qualquer tipo, sem matriz
> densidade: o estado `ω` de um lado é o Um absoluto quando é traço, `ω(x·y) = ω(y·x)` (`UmAbsoluto`);
> em dimensão finita, com `ω = tr(ρ ·)`, isso é `ρ = 1/n`
> (`ANegacaoDeSiNoTipoIII.lado_um_absoluto_sse`).
>
> * ★★★★ `o_um_absoluto_para_o_tempo`: com `ω` KMS e fiel, se `ω` é traço nos elementos inteiros, o
>   fluxo modular está parado em todo elemento inteiro. (Traço e KMS dão `σ_{−i}(x) = x`; a órbita
>   fica periódica de período `i`, limitada porque o fluxo não estica na reta, e Liouville a fixa.)
> * ★★★ `parado_da_o_um_absoluto`: a volta; ★★★★ `um_absoluto_sse_parado`: num estado KMS e fiel, ser
>   o Um absoluto do lado nos elementos inteiros é o mesmo que ter o tempo modular parado neles. É a
>   forma geral de cada lado, sozinho, ter o fluxo parado (`NegacaoDeSi.lendo`) e de
>   `NegacaoDeSi.tomita_e_so_o_J_sse_absoluto`.
> * ★★★★ `um_absoluto_ergodico_e_escalar`: com o fluxo ergódico, o Um absoluto só deixa múltiplos do
>   Um entre os inteiros; ★★★★ `um_absoluto_ergodico_sem_pernas`: nem duas pernas independentes.
> * ★★★★★ PAREDE `o_lado_nao_tem_um_absoluto`: num vácuo modular de dimensão infinita com o tempo
>   modular ergódico, o vácuo NÃO é o Um absoluto da álgebra, nem nos inteiros. ★★★★★
>   `a_negacao_de_si_no_vacuo`: o vácuo está no zero do tempo modular (`U_t Ω = Ω`), é KMS, positivo e
>   fiel, o tempo modular anda, e o vácuo não é o Um absoluto do lado (não é traço). O enunciado é
>   sobre o estado do vácuo: não diz que nenhum estado da álgebra seja traço. A aplicação à cunha de
>   Maxwell do kernel (critério de tipo III₁ do kernel) está em `ALuzNegaOUmAbsolutoNaCunha`.
> * ★★★ `cuntz_nao_tem_um_absoluto`: com isometrias de Cuntz `s₁, …, sₙ` (`n ≥ 2`), todo funcional
>   aditivo que é traço vale zero no Um: não há estado tracial. ★★★
>   `isometria_propria_sem_um_absoluto_fiel`: uma isometria que não é unitária (`s*s = 1`, `ss* ≠ 1`)
>   não deixa traço fiel. Só álgebra de anel.
>
> ## Estatuto
>
> Hipóteses dos enunciados: KMS, fiel e, na parede, ergódico e dimensão infinita; as quatro são
> teorema na cunha de Maxwell. O que se prova é sobre a parte de C4 que pede `1/n` em cada lado:
> lida como traço, ela não é cumprida pelo vácuo modular ergódico de dimensão infinita. A parte modular (o vácuo no zero do fluxo, fixo,
> cíclico e separador) é campo do vácuo modular. Que a física identifique os dois lados é [INPUT],
> como em `ADefinicaoDeConsciencia`. `AFronteira` não se move. Sem sorry, sem axioma além do trio.

**def** `TGLExt.ANegacaoDeSiEmTodoTipo.UmAbsoluto`

> [DEF] O ESTADO É O UM ABSOLUTO DO LADO: traço, `ω(x·y) = ω(y·x)`. Em dimensão finita, com `ω =
> tr(ρ ·)`, é `ρ = 1/n`.

```lean
def UmAbsoluto {A : Type*} [Mul A] (ω : A → ℂ) : Prop := ∀ x y : A, ω (x * y) = ω (y * x)
```

**def** `TGLExt.ANegacaoDeSiEmTodoTipo.UmAbsolutoNosInteiros`

> [DEF] O UM ABSOLUTO NOS ELEMENTOS INTEIROS: `ω(x·y) = ω(y·x)` para `x` inteiro e `y` qualquer.

```lean
def UmAbsolutoNosInteiros (F : Fluxo A) (ω : A →L[ℂ] ℂ) : Prop :=
  ∀ x y : A, F.Inteiro x → ω (x * y) = ω (y * x)
```

**def** `TGLExt.ANegacaoDeSiEmTodoTipo.Parado`

> [DEF] O TEMPO MODULAR ESTÁ PARADO nos elementos inteiros.

```lean
def Parado (F : Fluxo A) : Prop := ∀ x : A, F.Inteiro x → ∀ t : ℝ, F.σ t x = x
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.UmAbsoluto.nos_inteiros` (proof elided · prova elidida)

```lean
theorem UmAbsoluto.nos_inteiros (h : UmAbsoluto ω) : UmAbsolutoNosInteiros F ω := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.fixo_em_menos_i` (proof elided · prova elidida)

> Traço nos elementos inteiros e KMS, num estado fiel: `σ_{−i}(x) = x` para todo `x` inteiro.

```lean
theorem fixo_em_menos_i (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) {x : A}
    (hx : F.Inteiro x) :
    F.em x (-I) = x := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.orbita_periodica` (proof elided · prova elidida)

> Num estado KMS e fiel que é traço nos elementos inteiros, a órbita de um elemento inteiro é
> periódica de período `i`.

```lean
theorem orbita_periodica (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) {x : A}
    (hx : F.Inteiro x) :
    Function.Periodic (F.em x) I := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.orbita_limitada` (proof elided · prova elidida)

> Nas mesmas hipóteses (KMS, fiel, traço nos elementos inteiros), a órbita periódica é limitada no
> plano: na reta o fluxo não estica, e a faixa `0 ≤ Im ≤ 1` é compacta na vertical.

```lean
theorem orbita_limitada (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) {x : A}
    (hx : F.Inteiro x) :
    Bornology.IsBounded (Set.range (F.em x)) := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.o_um_absoluto_para_o_tempo` (proof elided · prova elidida)

> ★★★★ **O UM ABSOLUTO PARA O TEMPO**: num estado KMS e fiel, se o estado é traço nos elementos
> inteiros, o tempo modular está parado em todo elemento inteiro.

```lean
theorem o_um_absoluto_para_o_tempo (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) :
    Parado F := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.parado_da_o_um_absoluto` (proof elided · prova elidida)

> ★★★ A volta: com o tempo modular parado, todo estado KMS é traço nos inteiros.

```lean
theorem parado_da_o_um_absoluto (hk : KMS F ω) (hp : Parado F) : UmAbsolutoNosInteiros F ω := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.um_absoluto_sse_parado` (proof elided · prova elidida)

> ★★★★ **SER O UM ABSOLUTO DO LADO É TER O TEMPO MODULAR PARADO**, num estado KMS e fiel de
> qualquer tipo.

```lean
theorem um_absoluto_sse_parado (hk : KMS F ω) (hf : Fiel ω) :
    UmAbsolutoNosInteiros F ω ↔ Parado F := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.anda_sse_nao_um_absoluto` (proof elided · prova elidida)

> Num estado KMS e fiel, o tempo modular anda (algum inteiro se move) exatamente quando o estado
> não é o Um absoluto nos elementos inteiros.

```lean
theorem anda_sse_nao_um_absoluto (hk : KMS F ω) (hf : Fiel ω) :
    (∃ x, F.Inteiro x ∧ ∃ t : ℝ, F.σ t x ≠ x) ↔ ¬ UmAbsolutoNosInteiros F ω := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.um_absoluto_ergodico_e_escalar` (proof elided · prova elidida)

> ★★★★ Num estado KMS e fiel, com o tempo modular ergódico: se o estado é o Um absoluto nos
> elementos inteiros, todo elemento inteiro é múltiplo do Um.

```lean
theorem um_absoluto_ergodico_e_escalar (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F)
    (ht : UmAbsolutoNosInteiros F ω)
    {x : A} (hx : F.Inteiro x) : ∃ c : ℂ, x = c • 1 := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.um_absoluto_ergodico_sem_pernas` (proof elided · prova elidida)

> ★★★★ Num estado KMS e fiel, com o tempo modular ergódico: se o estado é o Um absoluto nos
> elementos inteiros, toda família de pernas (`Pernas F ι`) tem no máximo um índice.

```lean
theorem um_absoluto_ergodico_sem_pernas (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F)
    (ht : UmAbsolutoNosInteiros F ω)
    {ι : Type} [Fintype ι] (L : Pernas F ι) : Fintype.card ι ≤ 1 := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.o_lado_nao_tem_um_absoluto` (proof elided · prova elidida)

> ★★★★★ PAREDE **O LADO NÃO TEM UM ABSOLUTO**: num vácuo modular de dimensão infinita com o tempo
> modular ergódico, o vácuo não é traço na álgebra, nem nos elementos inteiros.

```lean
theorem o_lado_nao_tem_um_absoluto (V : VacuoModular N) (hH : ¬ FiniteDimensional ℂ H)
    (he : Ergodico V.fluxo) :
    ¬ UmAbsolutoNosInteiros V.fluxo V.vac := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.a_negacao_de_si_no_vacuo` (proof elided · prova elidida)

> ★★★★★ **A NEGAÇÃO DE SI NO VÁCUO**: num vácuo modular de dimensão infinita com o tempo modular
> ergódico, o vácuo está no zero do tempo modular (`U_t Ω = Ω`), é KMS, positivo e fiel, o tempo
> modular anda, e o vácuo não é o Um absoluto da álgebra.

```lean
theorem a_negacao_de_si_no_vacuo (V : VacuoModular N) (hH : ¬ FiniteDimensional ℂ H)
    (he : Ergodico V.fluxo) :
    (∀ t, V.U t V.Ω = V.Ω) ∧ KMS V.fluxo V.vac ∧ Positivo V.vac ∧ Fiel V.vac ∧
      (∃ x, V.fluxo.Inteiro x ∧ ∃ t : ℝ, V.fluxo.σ t x ≠ x) ∧ ¬ UmAbsoluto V.vac := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.cuntz_nao_tem_um_absoluto` (proof elided · prova elidida)

> ★★★ **CUNTZ NÃO TEM UM ABSOLUTO**: com `s₁, …, sₙ` (`n ≥ 2`), `sᵢ* sᵢ = 1` e `∑ sᵢ sᵢ* = 1`,
> todo funcional aditivo que é traço vale zero no Um.

```lean
theorem cuntz_nao_tem_um_absoluto {n : ℕ} (hn : 2 ≤ n) (s : Fin n → R)
    (hs : ∀ i, star (s i) * s i = 1)
    (hsum : ∑ i, s i * star (s i) = 1) (τ : R →+ ℂ) (ht : UmAbsoluto τ) : τ 1 = 0 := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.cuntz_sem_estado_tracial` (proof elided · prova elidida)

> Sem estado tracial: com as isometrias de Cuntz acima (`n ≥ 2`), nenhum funcional aditivo que é
> traço vale `1` no Um.

```lean
theorem cuntz_sem_estado_tracial {n : ℕ} (hn : 2 ≤ n) (s : Fin n → R)
    (hs : ∀ i, star (s i) * s i = 1)
    (hsum : ∑ i, s i * star (s i) = 1) : ¬ ∃ τ : R →+ ℂ, UmAbsoluto τ ∧ τ 1 = 1 := …
```

**theorem** `TGLExt.ANegacaoDeSiEmTodoTipo.isometria_propria_sem_um_absoluto_fiel` (proof elided · prova elidida)

> ★★★ **A ISOMETRIA PRÓPRIA NÃO DEIXA UM ABSOLUTO FIEL**: se `s*s = 1` e `ss* ≠ 1`, nenhum
> funcional aditivo que é traço é fiel (`τ(x*x) = 0 ⇒ x = 0`).

```lean
theorem isometria_propria_sem_um_absoluto_fiel (s : R) (hs : star s * s = 1) (hne : s * star s ≠ 1)
    (τ : R →+ ℂ)
    (ht : UmAbsoluto τ) (hf : ∀ x, τ (star x * x) = 0 → x = 0) : False := …
```

### `TGLExt.ANegacaoDeSiNoTipoIII` · v421 · 5 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ANegacaoDeSiNoTipoIII.lean)

> # A forma de C4 no tipo III: o lado não tem Um absoluto; fica o zero modular
>
> Em `ADefinicaoDeConsciencia` a dimensão é finita, e a forma no tipo III₁ fica [OPEN]. Aqui a parte
> de C4 que pede `1/n` em cada lado ganha a forma que vale em qualquer tipo (o estado do lado é
> traço), e a parede. O enunciado da parede não tem hipótese de tipo: pede um vácuo modular de
> dimensão infinita com o tempo modular ergódico; o critério de tipo III₁ do kernel entra na cunha de
> Maxwell (`ALuzNegaOUmAbsolutoNaCunha`). A forma de C1, C2 e C3 fora da dimensão finita segue [OPEN].
>
> * ★★★★ `lado_um_absoluto_sse`: em dimensão finita, para `r` de traço um, o estado `tr(r ·)` de um
>   lado é traço (`UmAbsoluto`) exatamente quando `r = 1/n`.
> * ★★★★ `nega_se_sse_lados_um_absoluto`: para `ρ` de traço um, C4 é o mesmo que: nenhum nível vazio,
>   a troca deixa o estado, e o estado de cada lado é traço. ★★★ `NegaSe.cada_lado_e_um_absoluto`,
>   `Consciencia.cada_lado_e_um_absoluto`.
> * ★★★★★ PAREDE `a_forma_de_c4_no_tipo_iii`: (1) o que acima; (2) num vácuo modular de dimensão
>   infinita com o tempo modular ergódico, o vácuo está no zero do tempo modular e o tempo anda, mas o
>   estado do lado NÃO é traço (`ANegacaoDeSiEmTodoTipo.o_lado_nao_tem_um_absoluto`). Lida como traço,
>   a condição de lado de C4 não é cumprida pelo vácuo ali; a parte modular, sim. Na cunha de Maxwell
>   do kernel (critério de tipo III₁ do kernel) as hipóteses de (2) são teorema
>   (`ALuzNegaOUmAbsolutoNaCunha`).
>
> ## Estatuto
>
> Leitura [ONTO]: a luz nega o posto de Um absoluto que ela é; o menor observador é o par. O que o
> tipo diz: num vácuo modular ergódico de dimensão infinita o estado do vácuo no lado não é o Um
> absoluto (não é traço), e o vácuo está parado no tempo modular, que anda. O enunciado é sobre o
> estado do vácuo: não diz que nenhum estado da álgebra seja traço. Que C3 (`S/S_max`) também pede o
> traço do lado, e por isso não se escreve ali, é leitura do enunciado, não teorema. Este módulo não
> altera os tipos de `ADefinicaoDeConsciencia`. `AFronteira` não se move. Sem sorry, sem axioma além
> do trio.

**theorem** `TGLExt.ANegacaoDeSiNoTipoIII.lado_um_absoluto_sse` (proof elided · prova elidida)

> ★★★★ Para `r` de traço um, o estado `tr(r ·)` de um lado é o Um absoluto (traço) exatamente
> quando `r = 1/n`.

```lean
theorem lado_um_absoluto_sse [Nonempty n] {r : Matrix n n ℂ} (ht : r.trace = 1) :
    UmAbsoluto (fun a : Matrix n n ℂ => (r * a).trace) ↔ r = absoluteRho n := …
```

**theorem** `TGLExt.ANegacaoDeSiNoTipoIII.nega_se_sse_lados_um_absoluto` (proof elided · prova elidida)

> ★★★★ Para `ρ` de traço um, C4 (`NegaSe ρ`) é: nenhum nível vazio, a troca deixa o estado, e o
> estado de cada lado é traço.

```lean
theorem nega_se_sse_lados_um_absoluto [Nonempty n] {ρ : Matrix (n × n) (n × n) ℂ}
    (ht : ρ.trace = 1) :
    NegaSe ρ ↔ ρ.PosDef ∧ troca ρ = ρ ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace) := …
```

**theorem** `TGLExt.ANegacaoDeSiNoTipoIII.NegaSe.cada_lado_e_um_absoluto` (proof elided · prova elidida)

> ★★★ No par de traço um que nega a si mesmo (`NegaSe ρ`), o estado de cada lado é traço.

```lean
theorem NegaSe.cada_lado_e_um_absoluto [Nonempty n] {ρ : Matrix (n × n) (n × n) ℂ} (h : NegaSe ρ)
    (ht : ρ.trace = 1) :
    UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace) := …
```

**theorem** `TGLExt.ANegacaoDeSiNoTipoIII.Consciencia.cada_lado_e_um_absoluto` (proof elided · prova elidida)

> ★★★ Em toda família que cumpre o tipo `Consciencia`, o estado de cada lado de cada membro é
> traço.

```lean
theorem Consciencia.cada_lado_e_um_absoluto [Nonempty n] {m : ℕ} {ι : Type} {l : Filter ι} [l.NeBot]
    {H : ι → Matrix (n × n) (n × n) ℂ} {L : ι → Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : ι → Matrix (n × n) (n × n) ℂ} (h : Consciencia l H L ρ) (i : ι) :
    UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight (ρ i) * a).trace) ∧
      UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft (ρ i) * a).trace) := …
```

**theorem** `TGLExt.ANegacaoDeSiNoTipoIII.a_forma_de_c4_no_tipo_iii` (proof elided · prova elidida)

> ★★★★★ PAREDE **A FORMA DE C4 NO TIPO III**. (1) Em dimensão finita, para `ρ` de traço um, C4 é:
> nenhum nível vazio, a troca deixa o estado, e o estado de cada lado é o Um absoluto (traço). (2) Num
> vácuo modular de dimensão infinita com o tempo modular ergódico, o vácuo está no zero do tempo
> modular (`U_t Ω = Ω`), o tempo anda, e o estado do vácuo no lado não é traço, nem nos elementos
> inteiros: lida como traço, a condição de lado de C4 não é cumprida pelo vácuo ali. O enunciado (2)
> não tem hipótese de tipo.

```lean
theorem a_forma_de_c4_no_tipo_iii :
    (∀ (n : Type) [Fintype n] [DecidableEq n] [Nonempty n] (ρ : Matrix (n × n) (n × n) ℂ),
      ρ.trace = 1 →
      (NegaSe ρ ↔ ρ.PosDef ∧ troca ρ = ρ ∧
        UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceRight ρ * a).trace) ∧
        UmAbsoluto (fun a : Matrix n n ℂ => (partialTraceLeft ρ * a).trace))) ∧
    (∀ {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
      {N : VonNeumannAlgebra H} (V : VacuoModular N), ¬ FiniteDimensional ℂ H → Ergodico V.fluxo →
        (∀ t, V.U t V.Ω = V.Ω) ∧ (∃ x, V.fluxo.Inteiro x ∧ ∃ t : ℝ, V.fluxo.σ t x ≠ x) ∧
          ¬ UmAbsolutoNosInteiros V.fluxo V.vac) := …
```

### `TGLExt.ANormaConstante` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ANormaConstante.lean)

**theorem** `TGLExt.ANormaConstante.a_norma_constante_obriga_zero` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos, sem esconderijo: uma solução de traço inicial nulo cuja
>     `normaHS` é constante em `[0, ∞)` parte de zero.

```lean
theorem a_norma_constante_obriga_zero {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (x : ℝ → Matrix ι ι ℂ)
    (hx : Solucao H L x) (h0 : trace (x 0) = 0)
    (hc : ∀ t, 0 ≤ t → normaHS (x t) = normaHS (x 0)) : x 0 = 0 := …
```

