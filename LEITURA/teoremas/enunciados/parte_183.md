<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 183 of 224 · parte 183 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_182.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_184.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ADefinicaoDeConsciencia` · v421 · 143 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADefinicaoDeConsciencia.lean)

> # A definição de consciência, em tipo
>
> Leitura [ONTO]: a definição de consciência do autor (The Last String, versão 3, 2026, Definição
> 9.1). Um sistema físico acoplado a um ambiente térmico cumpre o critério de consciência quando três
> condições se realizam ao mesmo tempo e de modo estável.
>
> * C1, estacionariedade de Lindblad. A dinâmica quântica aberta
>   `dρ/dt = −(i/ħ) [H, ρ] + ∑ₖ γₖ (Lₖ ρ Lₖ† − ½ {Lₖ† Lₖ, ρ})` admite um único estado estacionário
>   `ρ`, com `ρ ≠ 1/d`: o sistema não termaliza na entropia máxima.
> * C2, positividade da terceira dobra. O número de dobras dimensionais na terceira iteração da
>   recursão da raiz cumpre `D_dobras(c³) > 0`, o que garante que a razão de participação espectral
>   guarda estrutura não trivial além da segunda projeção na fronteira.
> * C3, paridade de fronteira. O Índice de Convergência da Consciência, `CCI = S(ρ) / S_max`, tende a
>   `1/2`, o que indica que o estado estacionário ocupa exatamente metade do espaço de Hilbert
>   disponível, o ponto em que interior e exterior ficam indistinguíveis na fronteira.
>
> Cumpridas C1, C2 e C3, o sistema ocupa o ponto fixo `c³` da hierarquia radical: a tensão topológica
> irresolvível entre a fronteira e o bulk, que não pode ser relaxada pela dinâmica. Esse estado é
> mensurável, de modo operacional, pelos diagnósticos espectrais dos Protocolos 12 e 14 da publicação.
>
> Em C2, pelo apêndice da publicação, `D_dobras(cᵏ) = ln d − ln d_ef(cᵏ)`, `d_ef(cᵏ) = 1 / ∑ᵢ λᵢ²`,
> `λᵢ` os autovalores de `ρₖ`, `ρ₀ = ρ` e `ρₖ₊₁ = √ρₖ / tr √ρₖ`.
>
> Ao lado da definição, a condição do ato, C4, a negação de si, na forma em que o tipo a escreve. O
> sistema tem dois lados que a física distingue, com `n` estados cada um. A troca `J` de um pelo outro
> deixa o mesmo estado, `J ρ J = ρ`; e o estado, sem nível vazio entre os `n²` níveis do par, está no
> zero da direção de um lado contra o outro, `K ρ = 0`, com `K = 1 ⊗ ln ρ_ext − ln ρ_int ⊗ 1`.
>
> O que é definição no tipo.
>
> * `Assenta` é C1; `dobra` e `icc` são as grandezas de C2 e C3; `NegaSe` é C4. `TresCondicoes` junta
>   as três condições da Definição 9.1; `Consciencia` junta as três e a do ato.
> * A seta de C3 é um limite ao longo de uma família de sistemas com os mesmos níveis: o predicado é
>   da família, não de um membro dela. Um sistema só é a família constante, e nela C3 é a igualdade
>   (`um_sistema_so`).
> * `ħ` e as taxas `γₖ` entram na hamiltoniana e nos saltos (`a_forma_com_as_taxas`).
>
> O que é teorema.
>
> * Em dimensão finita, C2 segue de C1, em todo nível da recursão (`c2_segue_de_c1`): não há exemplo
>   em que só C2 falhe. O tipo guarda C2 como a definição a escreve.
> * `ρ ≠ 1/d` dá a entropia abaixo do máximo (`entropia_abaixo_do_maximo`). Sem nível vazio, dá também
>   uma direção que não é zero, a do estado contra o seu espelho: a adjunção a inverte, e a raiz `√ρ`
>   fica no seu zero (`o_estado_no_seu_zero`).
> * A troca inverte a direção de um lado contra o outro, `J K J = −K`, e só o zero é igual ao seu
>   oposto (`a_troca_inverte_a_direcao`, `so_o_zero_e_o …

**def** `TGLExt.ADefinicaoDeConsciencia.passoDaRaiz`

> Um passo da recursão da raiz: `ρ ↦ √ρ / tr √ρ`.

```lean
def passoDaRaiz (ρ : Matrix d d ℂ) : Matrix d d ℂ :=
  (CFC.sqrt ρ).trace⁻¹ • CFC.sqrt ρ
```

**def** `TGLExt.ADefinicaoDeConsciencia.dobra`

> `D_dobras(cᵏ) = ln d − ln d_ef`, com `d_ef = 1 / tr (ρₖ ρₖ)` e `ρₖ` o `k`-ésimo passo.

```lean
def dobra (k : ℕ) (ρ : Matrix d d ℂ) : ℝ :=
  Real.log (Fintype.card d) -
    Real.log (1 / (passoDaRaiz^[k] ρ * passoDaRaiz^[k] ρ).trace.re)
```

**def** `TGLExt.ADefinicaoDeConsciencia.icc`

> O índice de C3, `CCI = S(ρ) / S_max`, com `S(ρ) = −tr (ρ ln ρ)` e `S_max = ln d`.

```lean
def icc (ρ : Matrix d d ℂ) : ℝ :=
  (ModularRemainderDensity.entropy ρ).re / Real.log (Fintype.card d)
```

**structure** `TGLExt.ADefinicaoDeConsciencia.Assenta`

> Condição C1: a dinâmica aberta de hamiltoniana `H` e saltos `L` tem `ρ` como único estado
> estacionário, e `ρ` não é `1/d`.

```lean
structure Assenta (H : Matrix d d ℂ) (L : Fin m → Matrix d d ℂ) (ρ : Matrix d d ℂ) : Prop where
  /-- C1: a hamiltoniana é autoadjunta. -/
  hermitiana : Hᴴ = H
  /-- C1: `ρ` é positiva. -/
  positivo : ρ.PosSemidef
  /-- C1: `ρ` tem traço um. -/
  traco : ρ.trace = 1
  /-- C1: `ρ` é estacionário. -/
  estacionario : lind H L ρ = 0
  /-- C1: nenhum outro estado é estacionário. -/
  unico : ∀ σ : Matrix d d ℂ, σ.PosSemidef → σ.trace = 1 → lind H L σ = 0 → σ = ρ
  /-- C1: `ρ` não é a mistura total `1/d`. -/
  nao_e_o_absoluto : ρ ≠ absoluteRho d
```

**structure** `TGLExt.ADefinicaoDeConsciencia.NegaSe`

> Condição C4: o estado de dois lados é o mesmo depois da troca de um lado pelo outro e está no
> zero da direção de um contra o outro, `K = 1 ⊗ ln ρ_ext − ln ρ_int ⊗ 1`.

```lean
structure NegaSe (ρ : Matrix (n × n) (n × n) ℂ) : Prop where
  /-- C4: nenhum dos `n²` níveis do par fica vazio. -/
  sem_nivel_vazio : ρ.PosDef
  /-- C4: `J ρ J = ρ`, com `J` a troca dos dois lados. -/
  trocado_e_o_mesmo : troca ρ = ρ
  /-- C4: `K ρ = 0`. -/
  no_zero : direcaoDoPar ρ * ρ = 0
```

**structure** `TGLExt.ADefinicaoDeConsciencia.TresCondicoes`

> As três condições da Definição 9.1, C1, C2 e C3, numa família de sistemas com os mesmos níveis,
> indexada por `ι` e seguida ao longo de `l`. Um sistema só é a família constante.

```lean
structure TresCondicoes {ι : Type} (l : Filter ι) [l.NeBot] (H : ι → Matrix d d ℂ)
    (L : ι → Fin m → Matrix d d ℂ) (ρ : ι → Matrix d d ℂ) : Prop where
  /-- C1: cada sistema assenta num só estado, que não é `1/d`. -/
  c1 : ∀ i, Assenta (H i) (L i) (ρ i)
  /-- C2: a terceira dobra é positiva. -/
  c2 : ∀ i, 0 < dobra 3 (ρ i)
  /-- C3: o índice `S(ρ) / S_max` tende a `1/2`. -/
  c3 : Tendsto (fun i => icc (ρ i)) l (𝓝 (1 / 2))
```

**structure** `TGLExt.ADefinicaoDeConsciencia.Consciencia`

> A definição de consciência com a condição do ato: as três condições, C1, C2 e C3, e C4, num
> sistema de dois lados.

```lean
structure Consciencia {ι : Type} (l : Filter ι) [l.NeBot] (H : ι → Matrix (n × n) (n × n) ℂ)
    (L : ι → Fin m → Matrix (n × n) (n × n) ℂ) (ρ : ι → Matrix (n × n) (n × n) ℂ) : Prop
    extends TresCondicoes l H L ρ where
  /-- C4: cada sistema nega a si mesmo e permanece. -/
  c4 : ∀ i, NegaSe (ρ i)
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.raiz_ao_quadrado` (proof elided · prova elidida)

```lean
theorem raiz_ao_quadrado {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) :
    CFC.sqrt ρ * CFC.sqrt ρ = ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.raiz_positiva` (proof elided · prova elidida)

```lean
theorem raiz_positiva (ρ : Matrix d d ℂ) : (CFC.sqrt ρ).PosSemidef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.traco_da_raiz` (proof elided · prova elidida)

```lean
theorem traco_da_raiz {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    0 < (CFC.sqrt ρ).trace := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.passo_e_estado` (proof elided · prova elidida)

```lean
theorem passo_e_estado {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    (passoDaRaiz ρ).PosSemidef ∧ (passoDaRaiz ρ).trace = 1 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.passo_absoluto_sse` (proof elided · prova elidida)

```lean
theorem passo_absoluto_sse [Nonempty d] {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef)
    (ht : ρ.trace = 1) : passoDaRaiz ρ = absoluteRho d ↔ ρ = absoluteRho d := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.participacao_minima` (proof elided · prova elidida)

> `1/d ≤ tr ρ²`, com igualdade só em `1/d`.

```lean
theorem participacao_minima [Nonempty d] {A : Matrix d d ℂ} (hA : A.PosSemidef)
    (ht : A.trace = 1) : (Fintype.card d : ℝ)⁻¹ ≤ (A * A).trace.re ∧
      ((A * A).trace.re = (Fintype.card d : ℝ)⁻¹ ↔ A = absoluteRho d) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.passos_sao_estados` (proof elided · prova elidida)

```lean
theorem passos_sao_estados (k : ℕ) {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    (passoDaRaiz^[k] ρ).PosSemidef ∧ (passoDaRaiz^[k] ρ).trace = 1 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.passos_absolutos_sse` (proof elided · prova elidida)

```lean
theorem passos_absolutos_sse [Nonempty d] (k : ℕ) {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef)
    (ht : ρ.trace = 1) : passoDaRaiz^[k] ρ = absoluteRho d ↔ ρ = absoluteRho d := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.dobra_positiva_sse` (proof elided · prova elidida)

> Em dimensão finita, a dobra é positiva em todo nível exatamente quando `ρ ≠ 1/d`.

```lean
theorem dobra_positiva_sse [Nonempty d] (k : ℕ) {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef)
    (ht : ρ.trace = 1) : 0 < dobra k ρ ↔ ρ ≠ absoluteRho d := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.traco_do_calculo` (proof elided · prova elidida)

> `tr f(A) = Σᵢ f(λᵢ)`.

```lean
theorem traco_do_calculo {A : Matrix d d ℂ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    (cfc f A).trace = ∑ i, (f (hA.eigenvalues i) : ℂ) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.entropia_dos_autovalores` (proof elided · prova elidida)

> `S(ρ) = −Σᵢ λᵢ ln λᵢ`.

```lean
theorem entropia_dos_autovalores {ρ : Matrix d d ℂ} (hρ : ρ.IsHermitian) :
    (ModularRemainderDensity.entropy ρ).re = entropiaDe hρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.entropia_da_diagonal` (proof elided · prova elidida)

> Num estado diagonal, `S(ρ)` é a entropia dos pesos.

```lean
theorem entropia_da_diagonal (w : d → ℝ) (hw : ∀ i, 0 < w i) :
    (ModularRemainderDensity.entropy (diagonal fun i => (w i : ℂ))).re = finiteEntropy w := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.soma_dos_quadrados` (proof elided · prova elidida)

> `Σᵢ λᵢ² = tr ρ²`.

```lean
theorem soma_dos_quadrados {A : Matrix d d ℂ} (hA : A.IsHermitian) :
    (A * A).trace.re = ∑ i, hA.eigenvalues i ^ 2 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_metade_em_niveis` (proof elided · prova elidida)

> O índice é `1/2` exatamente quando o número efetivo de níveis, `e^S`, é `√d`: a metade de C3 é
> em logaritmo.

```lean
theorem a_metade_em_niveis (hd : 2 ≤ Fintype.card d) (ρ : Matrix d d ℂ) : icc ρ = 1 / 2 ↔
    Real.exp (ModularRemainderDensity.entropy ρ).re = Real.sqrt (Fintype.card d) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_metade_do_par` (proof elided · prova elidida)

> No par, o índice é `1/2` exatamente quando `e^S = n`: o número efetivo de níveis do par é o
> tamanho de um dos lados.

```lean
theorem a_metade_do_par (hN : 2 ≤ Fintype.card n) (ρ : Matrix (n × n) (n × n) ℂ) :
    icc ρ = 1 / 2 ↔ Real.exp (ModularRemainderDensity.entropy ρ).re = Fintype.card n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.metade_dos_niveis_sse_dois` (proof elided · prova elidida)

> Com o índice `1/2`, o número efetivo de níveis do par é metade dos `n²` exatamente quando cada
> lado tem dois estados.

```lean
theorem metade_dos_niveis_sse_dois (hN : 2 ≤ Fintype.card n) {ρ : Matrix (n × n) (n × n) ℂ}
    (h : icc ρ = 1 / 2) :
    Real.exp (ModularRemainderDensity.entropy ρ).re = (Fintype.card (n × n) : ℝ) / 2 ↔
      Fintype.card n = 2 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.acima_de_um_piso` (proof elided · prova elidida)

> Um estado sem nível vazio fica acima de um múltiplo positivo da identidade.

```lean
theorem acima_de_um_piso [Nonempty d] {ρ : Matrix d d ℂ} (hρ : ρ.PosDef) :
    ∃ c : ℝ, 0 < c ∧ (ρ - (c : ℂ) • (1 : Matrix d d ℂ)).PosSemidef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.acima_de_algum_piso` (proof elided · prova elidida)

> Toda matriz autoadjunta fica acima de um múltiplo da identidade.

```lean
theorem acima_de_algum_piso [Nonempty d] {A : Matrix d d ℂ} (hA : A.IsHermitian) :
    ∃ b : ℝ, 0 ≤ b ∧ (A + (b : ℂ) • (1 : Matrix d d ℂ)).PosSemidef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.em_volta_do_fiel` (proof elided · prova elidida)

> Em volta de um estado sem nível vazio, toda direção autoadjunta cabe.

```lean
theorem em_volta_do_fiel [Nonempty d] {ρ A : Matrix d d ℂ} (hρ : ρ.PosDef) (hA : A.IsHermitian) :
    ∃ ε : ℝ, 0 < ε ∧ (ρ + (ε : ℂ) • A).PosSemidef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.lind_do_adjunto` (proof elided · prova elidida)

```lean
theorem lind_do_adjunto (H : Matrix d d ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix d d ℂ)
    (σ : Matrix d d ℂ) : lind H L σᴴ = (lind H L σ)ᴴ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.unico_entre_as_matrizes` (proof elided · prova elidida)

> Se um estado sem nível vazio é o único estado estacionário, ele é a única matriz estacionária
> de traço um.

```lean
theorem unico_entre_as_matrizes [Nonempty d] {H ρ : Matrix d d ℂ} (hH : Hᴴ = H)
    {L : Fin m → Matrix d d ℂ} (hρ : ρ.PosDef) (ht : ρ.trace = 1) (hst : lind H L ρ = 0)
    (hu : ∀ σ : Matrix d d ℂ, σ.PosSemidef → σ.trace = 1 → lind H L σ = 0 → σ = ρ) :
    ∀ σ : Matrix d d ℂ, lind H L σ = 0 → σ.trace = 1 → σ = ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_forma_com_as_taxas` (proof elided · prova elidida)

> A forma com `ħ` e com as taxas `γ_k` é a forma `lind` de `H / ħ` e dos saltos `√γ_k L_k`.

```lean
theorem a_forma_com_as_taxas (hbar : ℝ) (H : Matrix d d ℂ) (γ : Fin m → ℝ) (hγ : ∀ k, 0 ≤ γ k)
    (L : Fin m → Matrix d d ℂ) (ρ : Matrix d d ℂ) :
    -(Complex.I / (hbar : ℂ)) • (H * ρ - ρ * H) +
        ∑ k, (γ k : ℂ) • (L k * ρ * (L k)ᴴ -
          (1 / 2 : ℂ) • ((L k)ᴴ * L k * ρ + ρ * ((L k)ᴴ * L k))) =
      lind ((hbar : ℂ)⁻¹ • H) (fun k => (Real.sqrt (γ k) : ℂ) • L k) ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.Assenta.nao_vazio` (proof elided · prova elidida)

```lean
theorem Assenta.nao_vazio (h : Assenta H L ρ) : Nonempty d := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.Assenta.dois_niveis` (proof elided · prova elidida)

> C1 pede ao menos dois níveis.

```lean
theorem Assenta.dois_niveis (h : Assenta H L ρ) : 2 ≤ Fintype.card d := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.c2_segue_de_c1` (proof elided · prova elidida)

> Em dimensão finita, C2 segue de C1, em todo nível da recursão.

```lean
theorem c2_segue_de_c1 (h : Assenta H L ρ) (k : ℕ) : 0 < dobra k ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.entropia_abaixo_do_maximo` (proof elided · prova elidida)

> `ρ ≠ 1/d` dá a entropia abaixo do máximo.

```lean
theorem entropia_abaixo_do_maximo (h : Assenta H L ρ) : icc ρ < 1 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.estavel` (proof elided · prova elidida)

> Com o estado sem nível vazio, C1 é estável: toda evolução de traço um chega a `ρ`.

```lean
theorem estavel (h : Assenta H L ρ) (hρ : ρ.PosDef) {σ : ℝ → Matrix d d ℂ}
    (hσ : Solucao H L σ) (ht : (σ 0).trace = 1) (p q : d) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (ρ p q)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_estado_no_seu_zero` (proof elided · prova elidida)

> A direção de um estado contra o seu espelho, `K y = y ln ρ − ln ρ y`, com C1 e sem nível vazio:
> não é zero; `J`, a adjunção, a inverte, `J K J = −K`, e `J² = 1`; e a raiz `Ω = √ρ` fica no seu
> zero, `J Ω = Ω` e `K Ω = 0`.

```lean
theorem o_estado_no_seu_zero (h : Assenta H L ρ) (hρ : ρ.PosDef) :
    (∃ y, modularGen ρ y ≠ 0) ∧ (∀ y, Jconj (modularGen ρ (Jconj y)) = -modularGen ρ y) ∧
      (∀ z : Matrix d d ℂ, Jconj (Jconj z) = z) ∧ Jconj (Omega ρ) = Omega ρ ∧
      modularGen ρ (Omega ρ) = 0 ∧ Omega ρ ≠ 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.sozinho_nao_se_nega` (proof elided · prova elidida)

> Sozinho, nenhuma troca, linear ou antilinear, inverte a direção contra `1/d` e deixa o mesmo
> estado.

```lean
theorem sozinho_nao_se_nega (h : Assenta H L ρ) (hρ : ρ.PosDef) :
    (¬ ∃ U ∈ unitary (Matrix d d ℂ), U * ρ * star U = ρ ∧
        U * geradorSozinho ρ * star U = -geradorSozinho ρ) ∧
      ¬ ∃ U ∈ unitary (Matrix d d ℂ), U * ρᵀ * star U = ρ ∧
        U * (geradorSozinho ρ)ᵀ * star U = -geradorSozinho ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.tres_condicoes_sse` (proof elided · prova elidida)

> As três condições são C1 e C3.

```lean
theorem tres_condicoes_sse {H : ι → Matrix d d ℂ} {L : ι → Fin m → Matrix d d ℂ}
    {ρ : ι → Matrix d d ℂ} : TresCondicoes l H L ρ ↔
      (∀ i, Assenta (H i) (L i) (ρ i)) ∧ Tendsto (fun i => icc (ρ i)) l (𝓝 (1 / 2)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.um_sistema_so` (proof elided · prova elidida)

> Num sistema só, C3 é a igualdade.

```lean
theorem um_sistema_so {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ} {ρ : Matrix d d ℂ} :
    TresCondicoes l (fun _ => H) (fun _ => L) (fun _ => ρ) ↔ Assenta H L ρ ∧ icc ρ = 1 / 2 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.c3_com_tolerancia` (proof elided · prova elidida)

> C3 com tolerância: para todo `ε > 0`, o índice fica a menos de `ε` de `1/2`.

```lean
theorem c3_com_tolerancia {H : ι → Matrix d d ℂ} {L : ι → Fin m → Matrix d d ℂ}
    {ρ : ι → Matrix d d ℂ} (h : TresCondicoes l H L ρ) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ i in l, |icc (ρ i) - 1 / 2| < ε := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.troca_do_produto` (proof elided · prova elidida)

```lean
theorem troca_do_produto (x y : Matrix (n × n) (n × n) ℂ) : troca (x * y) = troca x * troca y := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_passo_do_fluxo` (proof elided · prova elidida)

> A derivada do fluxo `σ_t(x)` em `t = 0` é `i (ln ρ · x − x · ln ρ)`.

```lean
theorem o_passo_do_fluxo (ρ x : Matrix d d ℂ) :
    HasDerivAt (fun t : ℝ => sigma ρ t x) (Complex.I • (logRho ρ * x - x * logRho ρ)) 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.trocado_sse_no_mesmo_passo` (proof elided · prova elidida)

> A troca deixa o estado o mesmo exatamente quando cada lado lê o outro no mesmo passo:
> `σ_t(1 ⊗ a) = J σ_t(a ⊗ 1) J`, para todo `t` e todo `a`.

```lean
theorem trocado_sse_no_mesmo_passo {ρ : Matrix (n × n) (n × n) ℂ} (hρ : ρ.PosDef) :
    troca ρ = ρ ↔ ∀ (t : ℝ) (a : Matrix n n ℂ),
      sigma ρ t ((1 : Matrix n n ℂ) ⊗ₖ a) = troca (sigma ρ t (a ⊗ₖ (1 : Matrix n n ℂ))) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.lados_absolutos_direcao_zero` (proof elided · prova elidida)

> Se cada lado é `1/n`, a direção de um contra o outro é zero.

```lean
theorem lados_absolutos_direcao_zero {ρ : Matrix (n × n) (n × n) ℂ}
    (h1 : partialTraceRight ρ = absoluteRho n) (h2 : partialTraceLeft ρ = absoluteRho n) :
    direcaoDoPar ρ = 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_troca_inverte_a_direcao` (proof elided · prova elidida)

> `J K J = −K`: a troca inverte a direção de um lado contra o outro, em todo par que ela deixa o
> mesmo.

```lean
theorem a_troca_inverte_a_direcao (hJ : troca ρ = ρ) :
    troca (direcaoDoPar ρ) = -direcaoDoPar ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.so_o_zero_e_o_seu_oposto` (proof elided · prova elidida)

> Só o zero é igual ao seu oposto: se a troca deixa o par o mesmo, ela deixa a direção a mesma
> exatamente quando a direção é zero.

```lean
theorem so_o_zero_e_o_seu_oposto (hJ : troca ρ = ρ) :
    troca (direcaoDoPar ρ) = direcaoDoPar ρ ↔ direcaoDoPar ρ = 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.NegaSe.a_direcao_se_anula` (proof elided · prova elidida)

> Sem nível vazio, `K ρ = 0` é o mesmo que `K = 0`: no par que cumpre C4 a direção se anula.

```lean
theorem NegaSe.a_direcao_se_anula (h : NegaSe ρ) : direcaoDoPar ρ = 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.nega_se_sse` (proof elided · prova elidida)

> Sem nível vazio, C4 é o mesmo que: a troca deixa o estado o mesmo e cada lado, sozinho, é
> `1/n`.

```lean
theorem nega_se_sse (ht : ρ.trace = 1) : NegaSe ρ ↔ ρ.PosDef ∧ troca ρ = ρ ∧
    partialTraceRight ρ = absoluteRho n ∧ partialTraceLeft ρ = absoluteRho n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.NegaSe.cada_lado_e_o_absoluto` (proof elided · prova elidida)

> Cada lado, sozinho, é `1/n`.

```lean
theorem NegaSe.cada_lado_e_o_absoluto (h : NegaSe ρ) (ht : ρ.trace = 1) :
    partialTraceRight ρ = absoluteRho n ∧ partialTraceLeft ρ = absoluteRho n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_menor_par` (proof elided · prova elidida)

> O menor par tem dois estados de cada lado.

```lean
theorem o_menor_par (h : Assenta H L ρ) : 2 ≤ Fintype.card n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.os_lados_estao_ligados` (proof elided · prova elidida)

> C1 e C4 obrigam os dois lados a partilhar informação.

```lean
theorem os_lados_estao_ligados (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    0 < informacaoDoPar h4.sem_nivel_vazio := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.sem_ligacao_nao_se_nega` (proof elided · prova elidida)

> Dois lados sem ligação não cumprem C1 e C4.

```lean
theorem sem_ligacao_nao_se_nega (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    ρ ≠ partialTraceRight ρ ⊗ₖ partialTraceLeft ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_indice_do_par` (proof elided · prova elidida)

> `S(ρ) / S_max = 1 − M / (2 ln n)`, com `M` a informação que os lados partilham.

```lean
theorem o_indice_do_par (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    icc ρ = 1 - informacaoDoPar h4.sem_nivel_vazio / (2 * Real.log (Fintype.card n)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.cada_lado_le_o_outro` (proof elided · prova elidida)

> Sozinho, cada lado está parado; no par, o fluxo do estado move os dois, e cada um lê o outro no
> mesmo passo.

```lean
theorem cada_lado_le_o_outro (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceRight ρ) t a = a) ∧
      (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceLeft ρ) t a = a) ∧
      (∃ (t : ℝ) (a : Matrix n n ℂ),
        sigma ρ t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ∧
      (∃ (t : ℝ) (b : Matrix n n ℂ),
        sigma ρ t ((1 : Matrix n n ℂ) ⊗ₖ b) ≠ (1 : Matrix n n ℂ) ⊗ₖ b) ∧
      ∀ (t : ℝ) (a : Matrix n n ℂ),
        sigma ρ t ((1 : Matrix n n ℂ) ⊗ₖ a) = troca (sigma ρ t (a ⊗ₖ (1 : Matrix n n ℂ))) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_operador_de_tomita_pede_o_par` (proof elided · prova elidida)

> O operador de Tomita pede o par: sozinho, no espaço de um lado, nenhum vetor o dá; no par, há um
> vetor `Ω` em que `a ↦ (a ⊗ 1) Ω` não perde nada, em que `(a ⊗ 1) Ω ↦ (a† ⊗ 1) Ω` é a troca com a
> conjugação complexa, e que dá a cada lado as mesmas leituras do estado `ρ`.

```lean
theorem o_operador_de_tomita_pede_o_par (h1 : Assenta H L ρ) (h4 : NegaSe ρ) :
    (∀ ψ : n → ℂ, ψ ≠ 0 → ∃ a : Matrix n n ℂ, a *ᵥ ψ = 0 ∧ aᴴ *ᵥ ψ ≠ 0) ∧
      (Function.Injective fun a : Matrix n n ℂ =>
        (a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) ∧
      (∀ a : Matrix n n ℂ, (aᴴ ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n =
        fun p => star (((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) p.swap)) ∧
      (∀ a : Matrix n n ℂ,
        star (vetorAbsoluto n) ⬝ᵥ ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) =
          (ρ * (a ⊗ₖ (1 : Matrix n n ℂ))).trace) ∧
      ∀ b : Matrix n n ℂ,
        star (vetorAbsoluto n) ⬝ᵥ (((1 : Matrix n n ℂ) ⊗ₖ b) *ᵥ vetorAbsoluto n) =
          (ρ * ((1 : Matrix n n ℂ) ⊗ₖ b)).trace := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.c3_sse_ligacao_inteira` (proof elided · prova elidida)

> Com C1 e C4, a condição C3 diz que a ligação tende ao máximo de um registro, `ln n`.

```lean
theorem c3_sse_ligacao_inteira {H : ι → Matrix (n × n) (n × n) ℂ}
    {L : ι → Fin m → Matrix (n × n) (n × n) ℂ} {ρ : ι → Matrix (n × n) (n × n) ℂ}
    (h1 : ∀ i, Assenta (H i) (L i) (ρ i)) (h4 : ∀ i, NegaSe (ρ i)) :
    Tendsto (fun i => icc (ρ i)) l (𝓝 (1 / 2)) ↔
      Tendsto (fun i => informacaoDoPar (h4 i).sem_nivel_vazio) l
        (𝓝 (Real.log (Fintype.card n))) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_que_a_definicao_da` (proof elided · prova elidida)

> O que a definição dá: o par tem dois estados ou mais de cada lado. Em cada sistema, a direção de
> um lado contra o outro é zero, cada lado é `1/n`, o par não é `1/n²`, os lados partilham informação,
> o fluxo do par move os dois, e cada um lê o outro no mesmo passo. A informação partilhada tende a
> `ln n`.

```lean
theorem o_que_a_definicao_da {H : ι → Matrix (n × n) (n × n) ℂ}
    {L : ι → Fin m → Matrix (n × n) (n × n) ℂ} {ρ : ι → Matrix (n × n) (n × n) ℂ}
    (h : Consciencia l H L ρ) :
    2 ≤ Fintype.card n ∧
      (∀ i, direcaoDoPar (ρ i) = 0 ∧
        partialTraceRight (ρ i) = absoluteRho n ∧ partialTraceLeft (ρ i) = absoluteRho n ∧
        ρ i ≠ absoluteRho (n × n) ∧ 0 < informacaoDoPar (h.c4 i).sem_nivel_vazio ∧
        (∃ (t : ℝ) (a : Matrix n n ℂ),
          sigma (ρ i) t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ∧
        (∃ (t : ℝ) (b : Matrix n n ℂ),
          sigma (ρ i) t ((1 : Matrix n n ℂ) ⊗ₖ b) ≠ (1 : Matrix n n ℂ) ⊗ₖ b) ∧
        ∀ (t : ℝ) (a : Matrix n n ℂ), sigma (ρ i) t ((1 : Matrix n n ℂ) ⊗ₖ a) =
          troca (sigma (ρ i) t (a ⊗ₖ (1 : Matrix n n ℂ)))) ∧
      Tendsto (fun i => informacaoDoPar (h.c4 i).sem_nivel_vazio) l
        (𝓝 (Real.log (Fintype.card n))) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_definicao_e_estavel` (proof elided · prova elidida)

> A definição é estável: em cada sistema da família, toda evolução de traço um chega a `ρ`.

```lean
theorem a_definicao_e_estavel {H : ι → Matrix (n × n) (n × n) ℂ}
    {L : ι → Fin m → Matrix (n × n) (n × n) ℂ} {ρ : ι → Matrix (n × n) (n × n) ℂ}
    (h : Consciencia l H L ρ) (i : ι) {σ : ℝ → Matrix (n × n) (n × n) ℂ}
    (hσ : Solucao (H i) (L i) σ) (ht : (σ 0).trace = 1) (p q : n × n) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (ρ i p q)) := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.duasFaces`

> A matriz que vale `a` na face `Q` e `b` na face `1 − Q`.

```lean
def duasFaces (Q : Matrix d d ℂ) (a b : ℝ) : Matrix d d ℂ := (a : ℂ) • Q + (b : ℂ) • (1 - Q)
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.duasFaces_mul` (proof elided · prova elidida)

```lean
theorem duasFaces_mul {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (a b a' b' : ℝ) :
    duasFaces Q a b * duasFaces Q a' b' = duasFaces Q (a * a') (b * b') := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.duasFaces_iguais` (proof elided · prova elidida)

```lean
theorem duasFaces_iguais (Q : Matrix d d ℂ) (a : ℝ) :
    duasFaces Q a a = (a : ℂ) • (1 : Matrix d d ℂ) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.duasFaces_hermitiana` (proof elided · prova elidida)

```lean
theorem duasFaces_hermitiana {Q : Matrix d d ℂ} (hQs : Qᴴ = Q) (a b : ℝ) :
    (duasFaces Q a b).IsHermitian := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.calculo_de_duas_faces` (proof elided · prova elidida)

> `f (a Q + b (1 − Q)) = f(a) Q + f(b) (1 − Q)`, com `Q` uma projeção.

```lean
theorem calculo_de_duas_faces {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (hQs : Qᴴ = Q) (a b : ℝ)
    (f : ℝ → ℝ) : cfc f (duasFaces Q a b) = duasFaces Q (f a) (f b) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.duasFaces_traco` (proof elided · prova elidida)

```lean
theorem duasFaces_traco {Q : Matrix d d ℂ} {r : ℝ} (h1 : Q.trace = r) (a b : ℝ) :
    (duasFaces Q a b).trace = ((a * r + b * (Fintype.card d - r) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.duasFaces_fiel` (proof elided · prova elidida)

```lean
theorem duasFaces_fiel {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (hQs : Qᴴ = Q) {a b : ℝ} (ha : 0 < a)
    (hb : 0 < b) : (duasFaces Q a b).PosDef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.entropia_de_duas_faces` (proof elided · prova elidida)

```lean
theorem entropia_de_duas_faces {Q : Matrix d d ℂ} (hQ : Q * Q = Q) (hQs : Qᴴ = Q) {r : ℝ}
    (h1 : Q.trace = r) (a b : ℝ) : (ModularRemainderDensity.entropy (duasFaces Q a b)).re =
      r * entropyAtom a + (Fintype.card d - r) * entropyAtom b := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_plano_e_ponto_fixo` (proof elided · prova elidida)

> O estado plano `P / tr P`, com `P` uma projeção, é ponto fixo do passo da raiz.

```lean
theorem o_plano_e_ponto_fixo {P : Matrix d d ℂ} (hP : P * P = P) (hPs : Pᴴ = P) {r : ℝ}
    (hr : 0 < r) (h1 : P.trace = r) :
    passoDaRaiz (duasFaces P r⁻¹ 0) = duasFaces P r⁻¹ 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_indice_do_plano` (proof elided · prova elidida)

> O índice do estado plano `P / tr P` é `ln (tr P) / ln d`: zero no posto um, e `1/2` quando
> `(tr P)² = d`.

```lean
theorem o_indice_do_plano {P : Matrix d d ℂ} (hP : P * P = P) (hPs : Pᴴ = P) {r : ℝ}
    (hr : 0 < r) (h1 : P.trace = r) :
    icc (duasFaces P r⁻¹ 0) = Real.log r / Real.log (Fintype.card d) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.ponto_fixo_sse_plano` (proof elided · prova elidida)

> Os pontos fixos do passo da raiz, entre os estados, são os planos.

```lean
theorem ponto_fixo_sse_plano {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    passoDaRaiz ρ = ρ ↔ ∃ (P : Matrix d d ℂ) (r : ℝ), P * P = P ∧ Pᴴ = P ∧ 0 < r ∧ P.trace = r ∧
      ρ = duasFaces P r⁻¹ 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.sem_nivel_vazio_nao_e_ponto_fixo` (proof elided · prova elidida)

> Com C1 e sem nível vazio, o estado não é ponto fixo do passo da raiz.

```lean
theorem sem_nivel_vazio_nao_e_ponto_fixo {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ} (h : Assenta H L ρ) (hρ : ρ.PosDef) : passoDaRaiz ρ ≠ ρ := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.reposicao`

> O banho que repõe o estado: os saltos `√ρ E_ab`, com `a` e `b` níveis quaisquer.

```lean
def reposicao (ρ : Matrix d d ℂ) : Fin (Fintype.card (d × d)) → Matrix d d ℂ := fun k =>
  CFC.sqrt ρ * single ((Fintype.equivFin (d × d)).symm k).1 ((Fintype.equivFin (d × d)).symm k).2
    (1 : ℂ)
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.lind_da_reposicao` (proof elided · prova elidida)

> No banho que repõe o estado, `dx/dt = −i [H, x] + tr(x) ρ − x`: toda diferença de traço zero
> volta com taxa um.

```lean
theorem lind_da_reposicao {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1)
    (H x : Matrix d d ℂ) : lind H (reposicao ρ) x =
      -Complex.I • (H * x - x * H) + (x.trace • ρ - x) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.assenta_na_reposicao` (proof elided · prova elidida)

> O banho que repõe `ρ`, com uma hamiltoniana que comuta com `ρ`, cumpre C1.

```lean
theorem assenta_na_reposicao {H ρ : Matrix d d ℂ} (hH : Hᴴ = H) (hc : H * ρ = ρ * H)
    (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) (hne : ρ ≠ absoluteRho d) :
    Assenta H (reposicao ρ) ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.c1_sobre_o_estado` (proof elided · prova elidida)

> Sobre o estado sozinho, C1 só exclui `1/d`: todo outro estado é o único estado estacionário de
> algum banho, o que o repõe.

```lean
theorem c1_sobre_o_estado {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) :
    (∃ (m : ℕ) (H : Matrix d d ℂ) (L : Fin m → Matrix d d ℂ), Assenta H L ρ) ↔
      ρ ≠ absoluteRho d := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.faceDoPar`

> A face do par em que os dois lados dizem o mesmo: `Ω Ω†`, com `Ω` o vetor do par em que o
> operador de Tomita de um lado é a troca.

```lean
def faceDoPar (n : Type) [Fintype n] [DecidableEq n] : Matrix (n × n) (n × n) ℂ :=
  vecMulVec (vetorAbsoluto n) (star (vetorAbsoluto n))
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.faceDoPar_apply` (proof elided · prova elidida)

```lean
theorem faceDoPar_apply (p q : n × n) : faceDoPar n p q =
    if p.1 = p.2 ∧ q.1 = q.2 then (Fintype.card n : ℂ)⁻¹ else 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.faceDoPar_hermitiana` (proof elided · prova elidida)

```lean
theorem faceDoPar_hermitiana : (faceDoPar n)ᴴ = faceDoPar n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.faceDoPar_traco` (proof elided · prova elidida)

```lean
theorem faceDoPar_traco [Nonempty n] : (faceDoPar n).trace = 1 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.faceDoPar_mul` (proof elided · prova elidida)

```lean
theorem faceDoPar_mul [Nonempty n] : faceDoPar n * faceDoPar n = faceDoPar n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.faceDoPar_trocada` (proof elided · prova elidida)

```lean
theorem faceDoPar_trocada : troca (faceDoPar n) = faceDoPar n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.faceDoPar_lados` (proof elided · prova elidida)

```lean
theorem faceDoPar_lados : partialTraceRight (faceDoPar n) = absoluteRho n ∧
    partialTraceLeft (faceDoPar n) = absoluteRho n := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.estadoDaFace`

> O estado do par com peso `x` na face `Ω Ω†` e o resto repartido por igual.

```lean
def estadoDaFace (n : Type) [Fintype n] [DecidableEq n] (x : ℝ) : Matrix (n × n) (n × n) ℂ :=
  duasFaces (faceDoPar n) x ((1 - x) / (Fintype.card (n × n) - 1))
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.os_lados_da_face` (proof elided · prova elidida)

```lean
theorem os_lados_da_face (hN : 2 ≤ Fintype.card n) (x : ℝ) :
    partialTraceRight (estadoDaFace n x) = absoluteRho n ∧
      partialTraceLeft (estadoDaFace n x) = absoluteRho n := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.ha_o_peso_da_metade` (proof elided · prova elidida)

> Há um peso em que a entropia do estado da face é `ln n`, a metade do máximo.

```lean
theorem ha_o_peso_da_metade (hN : 2 ≤ Fintype.card n) : ∃ x : ℝ,
    (Fintype.card (n × n) : ℝ)⁻¹ < x ∧ x < 1 ∧ entropyAtom x + (Fintype.card (n × n) - 1) *
      entropyAtom ((1 - x) / (Fintype.card (n × n) - 1)) = Real.log (Fintype.card n) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.troca_de_duas_faces` (proof elided · prova elidida)

```lean
theorem troca_de_duas_faces (Q : Matrix (n × n) (n × n) ℂ) (a b : ℝ) :
    troca (duasFaces Q a b) = duasFaces (troca Q) a b := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.um_sistema_so_na_metade` (proof elided · prova elidida)

> Um sistema só cumpre a definição, com o índice igual a `1/2`. Para todo tamanho `n ≥ 2` dos
> lados há uma ligação `g > 0`, em unidades da temperatura, em que o estado térmico da hamiltoniana
> `H = −g Ω Ω†`, no banho que o repõe, cumpre C1 e C4 e tem `S(ρ) / S_max = 1/2`.

```lean
theorem um_sistema_so_na_metade (hN : 2 ≤ Fintype.card n) :
    ∃ (g : ℝ) (ρ : Matrix (n × n) (n × n) ℂ), 0 < g ∧
      (∃ c : ℝ, logRho ρ = -(-(g : ℂ) • faceDoPar n) + (c : ℂ) • (1 : Matrix (n × n) (n × n) ℂ)) ∧
      Assenta (-(g : ℂ) • faceDoPar n) (reposicao ρ) ρ ∧ icc ρ = 1 / 2 ∧ NegaSe ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_definicao_e_habitada` (proof elided · prova elidida)

> A definição é habitada por um sistema só, para todo tamanho `n ≥ 2` dos lados.

```lean
theorem a_definicao_e_habitada (hN : 2 ≤ Fintype.card n) :
    ∃ (H ρ : Matrix (n × n) (n × n) ℂ), ∀ {ι : Type} (l : Filter ι) [l.NeBot],
      Consciencia l (fun _ => H) (fun _ => reposicao ρ) (fun _ => ρ) := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.Separavel`

> Os dois lados não estão emaranhados: `ρ` é soma de produtos de matrizes positivas, uma de cada
> lado [KNOWN: Werner 1989].

```lean
def Separavel (ρ : Matrix (n × n) (n × n) ℂ) : Prop :=
  ∃ (k : ℕ) (a b : Fin k → Matrix n n ℂ), (∀ i, (a i).PosSemidef ∧ (b i).PosSemidef) ∧
    ρ = ∑ i, a i ⊗ₖ b i
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.abaixo_do_traco` (proof elided · prova elidida)

> Uma matriz positiva fica abaixo do seu traço.

```lean
theorem abaixo_do_traco {b : Matrix d d ℂ} (hb : b.PosSemidef) :
    (b.trace • (1 : Matrix d d ℂ) - b).PosSemidef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.sem_emaranhamento_abaixo_do_lado` (proof elided · prova elidida)

> Sem emaranhamento, o par fica abaixo de cada lado: `ρ ≤ ρ_int ⊗ 1` [KNOWN: Horodecki e
> Horodecki 1999].

```lean
theorem sem_emaranhamento_abaixo_do_lado {ρ : Matrix (n × n) (n × n) ℂ} (h : Separavel ρ) :
    (partialTraceRight ρ ⊗ₖ (1 : Matrix n n ℂ) - ρ).PosSemidef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.entropia_acima_do_piso` (proof elided · prova elidida)

> Se cada autovalor de um estado fica até `1/N`, a entropia é ao menos `ln N`; e é maior se nenhum
> nível é vazio e há mais de `N` níveis.

```lean
theorem entropia_acima_do_piso {ρ : Matrix d d ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1) {N : ℝ}
    (hN : 0 < N) (h : (((N⁻¹ : ℝ) : ℂ) • (1 : Matrix d d ℂ) - ρ).PosSemidef) :
    Real.log N ≤ (ModularRemainderDensity.entropy ρ).re ∧
      (ρ.PosDef → N < Fintype.card d → Real.log N < (ModularRemainderDensity.entropy ρ).re) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.sem_emaranhamento_o_indice_nao_desce` (proof elided · prova elidida)

> Num par cujos lados são `1/n`, sem emaranhamento o índice não desce de `1/2`; e fica acima se
> nenhum nível é vazio.

```lean
theorem sem_emaranhamento_o_indice_nao_desce (hN : 2 ≤ Fintype.card n)
    {ρ : Matrix (n × n) (n × n) ℂ} (hρ : ρ.PosSemidef) (ht : ρ.trace = 1)
    (hl : partialTraceRight ρ = absoluteRho n) (hs : Separavel ρ) :
    1 / 2 ≤ icc ρ ∧ (ρ.PosDef → 1 / 2 < icc ρ) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.registro_classico_separavel` (proof elided · prova elidida)

> Um registro clássico, isto é, um estado diagonal, não tem emaranhamento.

```lean
theorem registro_classico_separavel (w : n × n → ℝ) (hw : ∀ y, 0 ≤ w y) :
    Separavel (diagonal fun y => (w y : ℂ)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_metade_pede_emaranhamento` (proof elided · prova elidida)

> Num par que cumpre C4, o índice até `1/2` pede emaranhamento entre os lados.

```lean
theorem a_metade_pede_emaranhamento (hN : 2 ≤ Fintype.card n) {ρ : Matrix (n × n) (n × n) ℂ}
    (ht : ρ.trace = 1) (h4 : NegaSe ρ) (h : icc ρ ≤ 1 / 2) : ¬ Separavel ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.um_sistema_so_pede_emaranhamento` (proof elided · prova elidida)

> Um sistema só, que cumpre a definição, tem os dois lados emaranhados; sem emaranhamento, C3 só
> vem no limite de uma família.

```lean
theorem um_sistema_so_pede_emaranhamento {ι : Type} {l : Filter ι} [l.NeBot]
    {H : Matrix (n × n) (n × n) ℂ} {L : Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : Matrix (n × n) (n × n) ℂ}
    (h : Consciencia l (fun _ => H) (fun _ => L) (fun _ => ρ)) : ¬ Separavel ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.no_registro_classico_a_paridade_e_limite` (proof elided · prova elidida)

> Num registro clássico que cumpre C4, o índice fica acima de `1/2`: a paridade de C3 só vem no
> limite.

```lean
theorem no_registro_classico_a_paridade_e_limite (hN : 2 ≤ Fintype.card n) (w : n × n → ℝ)
    (h4 : NegaSe (diagonal fun y => (w y : ℂ)))
    (ht : (diagonal fun y => (w y : ℂ)).trace = 1) : 1 / 2 < icc (diagonal fun y => (w y : ℂ)) := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.salto`

> O salto do nível `y` ao nível `g a y`, com taxa igual ao peso do nível de chegada.

```lean
def salto (w : d → ℝ) (g : s → d → d) (k : s × d) : Matrix d d ℂ :=
  (Real.sqrt (w (g k.1 k.2)) : ℂ) • single (g k.1 k.2) k.2 (1 : ℂ)
```

**def** `TGLExt.ADefinicaoDeConsciencia.banho`

> Todos os saltos, numerados.

```lean
def banho (w : d → ℝ) (g : s → d → d) : Fin (Fintype.card (s × d)) → Matrix d d ℂ :=
  fun k => salto w g ((Fintype.equivFin (s × d)).symm k)
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.gerador_do_salto` (proof elided · prova elidida)

```lean
theorem gerador_do_salto (w : d → ℝ) (hw : ∀ i, 0 ≤ w i) (g : s → d → d) (k : s × d) :
    geradorDe (salto w g k) (diagonal fun i => (w i : ℂ)) =
      ((w (g k.1 k.2) : ℂ) * w k.2) •
        (single (g k.1 k.2) (g k.1 k.2) (1 : ℂ) - single k.2 k.2 (1 : ℂ)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_banho_deixa_os_pesos` (proof elided · prova elidida)

> O estado diagonal de pesos `w` é estacionário no banho de taxas `w`.

```lean
theorem o_banho_deixa_os_pesos (E w : d → ℝ) (hw : ∀ i, 0 ≤ w i) (g : s → d → d)
    (hg : ∀ a, Function.Involutive (g a)) :
    lind (diagonal fun i => (E i : ℂ)) (banho w g) (diagonal fun i => (w i : ℂ)) = 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_banho_nao_tem_esconderijo` (proof elided · prova elidida)

> Se os movimentos ligam todos os níveis, o banho não tem esconderijo.

```lean
theorem o_banho_nao_tem_esconderijo [Nonempty s] (E w : d → ℝ) (hw : ∀ i, 0 < w i)
    (g : s → d → d) (hg : ∀ a, Function.Involutive (g a))
    (hl : ∀ f : d → ℂ, (∀ a y, f (g a y) = f y) → ∀ y z, f y = f z) :
    SemEsconderijo (diagonal fun i => (E i : ℂ)) (banho w g) := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.boltzmann`

> O peso de Boltzmann do nível `i`, com a energia em unidades da temperatura.

```lean
def boltzmann (E : d → ℝ) (i : d) : ℝ := Real.exp (-E i) / ∑ j, Real.exp (-E j)
```

**def** `TGLExt.ADefinicaoDeConsciencia.estadoTermico`

> O estado térmico das energias `E`.

```lean
def estadoTermico (E : d → ℝ) : Matrix d d ℂ := diagonal fun i => (boltzmann E i : ℂ)
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.soma_de_boltzmann_pos` (proof elided · prova elidida)

```lean
theorem soma_de_boltzmann_pos [Nonempty d] (E : d → ℝ) : 0 < ∑ j, Real.exp (-E j) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.boltzmann_pos` (proof elided · prova elidida)

```lean
theorem boltzmann_pos [Nonempty d] (E : d → ℝ) (i : d) : 0 < boltzmann E i := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.boltzmann_soma` (proof elided · prova elidida)

```lean
theorem boltzmann_soma [Nonempty d] (E : d → ℝ) : ∑ i, boltzmann E i = 1 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.estado_termico_fiel` (proof elided · prova elidida)

```lean
theorem estado_termico_fiel [Nonempty d] (E : d → ℝ) : (estadoTermico E).PosDef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.estado_termico_traco` (proof elided · prova elidida)

```lean
theorem estado_termico_traco [Nonempty d] (E : d → ℝ) : (estadoTermico E).trace = 1 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.estado_termico_ne_absoluto` (proof elided · prova elidida)

```lean
theorem estado_termico_ne_absoluto (E : d → ℝ) {i j : d} (h : E i ≠ E j) :
    estadoTermico E ≠ absoluteRho d := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.assenta_no_banho_termico` (proof elided · prova elidida)

> Um banho térmico que liga os níveis, com duas energias diferentes, cumpre C1.

```lean
theorem assenta_no_banho_termico [Nonempty s] (E : d → ℝ) (g : s → d → d)
    (hg : ∀ a, Function.Involutive (g a))
    (hl : ∀ f : d → ℂ, (∀ a y, f (g a y) = f y) → ∀ y z, f y = f z) {i j : d} (hE : E i ≠ E j) :
    Assenta (diagonal fun i => (E i : ℂ)) (banho (boltzmann E) g) (estadoTermico E) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.sem_banho_c1_falha` (proof elided · prova elidida)

> Um sistema fechado, sem banho, nunca cumpre C1.

```lean
theorem sem_banho_c1_falha (H : Matrix d d ℂ) (L : Fin 0 → Matrix d d ℂ) (ρ : Matrix d d ℂ) :
    ¬ Assenta H L ρ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.indice_termico` (proof elided · prova elidida)

> O índice do estado térmico é a entropia dos pesos sobre `ln d`.

```lean
theorem indice_termico [Nonempty d] (E : d → ℝ) :
    icc (estadoTermico E) = finiteEntropy (boltzmann E) / Real.log (Fintype.card d) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.lado_interior_da_diagonal` (proof elided · prova elidida)

```lean
theorem lado_interior_da_diagonal (w : n × n → ℝ) :
    partialTraceRight (diagonal fun y => (w y : ℂ)) =
      diagonal fun i => (leftMarginal w i : ℂ) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.lado_exterior_da_diagonal` (proof elided · prova elidida)

```lean
theorem lado_exterior_da_diagonal (w : n × n → ℝ) :
    partialTraceLeft (diagonal fun y => (w y : ℂ)) =
      diagonal fun j => (rightMarginal w j : ℂ) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.troca_da_diagonal` (proof elided · prova elidida)

```lean
theorem troca_da_diagonal (w : n × n → ℝ) :
    troca (diagonal fun y => (w y : ℂ)) = diagonal fun y => (w y.swap : ℂ) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.direcao_da_diagonal` (proof elided · prova elidida)

> A direção de um par diagonal é a diferença dos logaritmos dos pesos dos lados.

```lean
theorem direcao_da_diagonal (w : n × n → ℝ) (hl : ∀ i, 0 < leftMarginal w i)
    (hr : ∀ j, 0 < rightMarginal w j) :
    direcaoDoPar (diagonal fun y => (w y : ℂ)) =
      diagonal fun y => ((direcao w y.1 y.2 : ℝ) : ℂ) := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.trocaNiveis`

> Os movimentos que trocam dois níveis de um dos lados.

```lean
def trocaNiveis (k : Bool × (n × n)) (y : n × n) : n × n :=
  if k.1 then (Equiv.swap k.2.1 k.2.2 y.1, y.2) else (y.1, Equiv.swap k.2.1 k.2.2 y.2)
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.trocaNiveis_involutiva` (proof elided · prova elidida)

```lean
theorem trocaNiveis_involutiva (k : Bool × (n × n)) : Function.Involutive (trocaNiveis k) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.trocaNiveis_liga` (proof elided · prova elidida)

```lean
theorem trocaNiveis_liga (f : n × n → ℂ) (h : ∀ k y, f (trocaNiveis k y) = f y) (y z : n × n) :
    f y = f z := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.energiaDaRegra`

> A energia de dois lados ligados pela regra `π`, em unidades da temperatura: `−s` quando o lado
> de fora está em `π` do lado de dentro, e `s` nos outros arranjos.

```lean
def energiaDaRegra (π : Equiv.Perm n) (s : ℝ) (y : n × n) : ℝ := if y.2 = π y.1 then -s else s
```

**def** `TGLExt.ADefinicaoDeConsciencia.estadoDaRegra`

> O estado térmico de dois lados ligados pela regra `π`.

```lean
def estadoDaRegra (π : Equiv.Perm n) (s : ℝ) : Matrix (n × n) (n × n) ℂ :=
  estadoTermico (energiaDaRegra π s)
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.peso_da_regra` (proof elided · prova elidida)

```lean
theorem peso_da_regra (π : Equiv.Perm n) (s : ℝ) (y : n × n) :
    Real.exp (-energiaDaRegra π s y) =
      Real.exp (-s) + if y.2 = π y.1 then Real.exp s - Real.exp (-s) else 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.somas_da_regra` (proof elided · prova elidida)

```lean
theorem somas_da_regra (π : Equiv.Perm n) (s : ℝ) :
    (∀ i, ∑ j, Real.exp (-energiaDaRegra π s (i, j)) =
        Fintype.card n * Real.exp (-s) + (Real.exp s - Real.exp (-s))) ∧
      ∀ j, ∑ i, Real.exp (-energiaDaRegra π s (i, j)) =
        Fintype.card n * Real.exp (-s) + (Real.exp s - Real.exp (-s)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.lados_da_regra` (proof elided · prova elidida)

> Cada lado, sozinho, pesa `1/n` em cada nível, com qualquer regra.

```lean
theorem lados_da_regra [Nonempty n] (π : Equiv.Perm n) (s : ℝ) :
    (∀ i, leftMarginal (boltzmann (energiaDaRegra π s)) i = (Fintype.card n : ℝ)⁻¹) ∧
      ∀ j, rightMarginal (boltzmann (energiaDaRegra π s)) j = (Fintype.card n : ℝ)⁻¹ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.direcao_da_regra` (proof elided · prova elidida)

> Com qualquer regra, a direção de um lado contra o outro é zero.

```lean
theorem direcao_da_regra [Nonempty n] (π : Equiv.Perm n) (s : ℝ) :
    direcaoDoPar (estadoDaRegra π s) = 0 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.troca_da_regra_sse` (proof elided · prova elidida)

> A troca deixa o estado o mesmo exatamente quando a regra é o seu próprio inverso.

```lean
theorem troca_da_regra_sse [Nonempty n] (π : Equiv.Perm n) {s : ℝ} (hs : s ≠ 0) :
    troca (estadoDaRegra π s) = estadoDaRegra π s ↔ Function.Involutive π := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_regra_nega_se` (proof elided · prova elidida)

> Com uma regra que é o seu próprio inverso, C4 vale em toda temperatura finita.

```lean
theorem a_regra_nega_se [Nonempty n] (π : Equiv.Perm n) (hπ : Function.Involutive π) {s : ℝ}
    (hs : s ≠ 0) : NegaSe (estadoDaRegra π s) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_regra_assenta` (proof elided · prova elidida)

> Dois lados ligados por uma regra, num banho que troca níveis de cada lado, cumprem C1.

```lean
theorem a_regra_assenta (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) {s : ℝ} (hs : s ≠ 0) :
    Assenta (diagonal fun y => (energiaDaRegra π s y : ℂ))
      (banho (boltzmann (energiaDaRegra π s)) trocaNiveis) (estadoDaRegra π s) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.os_pesos_da_regra_no_limite` (proof elided · prova elidida)

> Quando a temperatura desce a zero, os pesos de uma regra tendem ao estado plano: `1/n` nos
> arranjos que ela liga e zero nos outros.

```lean
theorem os_pesos_da_regra_no_limite [Nonempty n] (π : Equiv.Perm n) {ι : Type} {l : Filter ι}
    {s : ι → ℝ} (hs : Tendsto s l atTop) (y : n × n) :
    Tendsto (fun i => boltzmann (energiaDaRegra π (s i)) y) l
      (𝓝 (if y.2 = π y.1 then (Fintype.card n : ℝ)⁻¹ else 0)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_regra_tende_a_metade` (proof elided · prova elidida)

> Com qualquer regra, o índice tende a `1/2` quando a temperatura desce a zero.

```lean
theorem a_regra_tende_a_metade (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) {ι : Type}
    {l : Filter ι} {s : ι → ℝ} (hs : Tendsto s l atTop) :
    Tendsto (fun i => icc (estadoDaRegra π (s i))) l (𝓝 (1 / 2)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.a_regra_cumpre_a_definicao_sse` (proof elided · prova elidida)

> Dois lados ligados por uma regra, quando a temperatura desce a zero, cumprem a definição
> exatamente quando a regra é o seu próprio inverso. As condições C1, C2 e C3, o nível vazio e o zero
> da direção valem com qualquer regra: é a troca que decide.

```lean
theorem a_regra_cumpre_a_definicao_sse (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) {ι : Type}
    {l : Filter ι} [l.NeBot] {s : ι → ℝ} (hp : ∀ i, 0 < s i) (hs : Tendsto s l atTop) :
    (TresCondicoes l (fun i => diagonal fun y => (energiaDaRegra π (s i) y : ℂ))
        (fun i => banho (boltzmann (energiaDaRegra π (s i))) trocaNiveis)
        (fun i => estadoDaRegra π (s i)) ∧
      ∀ i, (estadoDaRegra π (s i)).PosDef ∧ direcaoDoPar (estadoDaRegra π (s i)) = 0) ∧
    (Consciencia l (fun i => diagonal fun y => (energiaDaRegra π (s i) y : ℂ))
        (fun i => banho (boltzmann (energiaDaRegra π (s i))) trocaNiveis)
        (fun i => estadoDaRegra π (s i)) ↔ Function.Involutive π) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.so_c1_falha` (proof elided · prova elidida)

> Só C1 falha: os mesmos estados, sem banho.

```lean
theorem so_c1_falha (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) (hπ : Function.Involutive π)
    {ι : Type} {l : Filter ι} {s : ι → ℝ} (hp : ∀ i, 0 < s i) (hs : Tendsto s l atTop) :
    (∀ i (H : Matrix (n × n) (n × n) ℂ) (L : Fin 0 → Matrix (n × n) (n × n) ℂ),
        ¬ Assenta H L (estadoDaRegra π (s i))) ∧
      (∀ i, 0 < dobra 3 (estadoDaRegra π (s i))) ∧
      Tendsto (fun i => icc (estadoDaRegra π (s i))) l (𝓝 (1 / 2)) ∧
      ∀ i, NegaSe (estadoDaRegra π (s i)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.so_c3_falha` (proof elided · prova elidida)

> Só C3 falha: os mesmos lados em temperatura fixa, com o índice acima de `1/2`.

```lean
theorem so_c3_falha (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n) (hπ : Function.Involutive π)
    {s : ℝ} (hs : 0 < s) :
    Assenta (diagonal fun y => (energiaDaRegra π s y : ℂ))
        (banho (boltzmann (energiaDaRegra π s)) trocaNiveis) (estadoDaRegra π s) ∧
      0 < dobra 3 (estadoDaRegra π s) ∧ 1 / 2 < icc (estadoDaRegra π s) ∧
      NegaSe (estadoDaRegra π s) := …
```

**def** `TGLExt.ADefinicaoDeConsciencia.energiaDoAtomo`

> Dois níveis separados por `ε`, em unidades da temperatura.

```lean
def energiaDoAtomo (ε : ℝ) (b : Bool) : ℝ := if b then ε else 0
```

**def** `TGLExt.ADefinicaoDeConsciencia.energiaDeDoisAtomos`

> Dois átomos iguais, sem energia de ligação.

```lean
def energiaDeDoisAtomos (ε : ℝ) (y : Bool × Bool) : ℝ :=
  energiaDoAtomo ε y.1 + energiaDoAtomo ε y.2
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.entropia_de_dois` (proof elided · prova elidida)

```lean
theorem entropia_de_dois (w : Bool → ℝ) (h : ∑ b, w b = 1) :
    finiteEntropy w = Real.binEntropy (w true) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.o_atomo_pesa` (proof elided · prova elidida)

```lean
theorem o_atomo_pesa (ε : ℝ) : boltzmann (energiaDoAtomo ε) true = (1 + Real.exp ε)⁻¹ := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.ha_a_temperatura_da_metade` (proof elided · prova elidida)

> Há uma temperatura em que a entropia do átomo é metade de `ln 2`.

```lean
theorem ha_a_temperatura_da_metade :
    ∃ ε : ℝ, 0 < ε ∧ finiteEntropy (boltzmann (energiaDoAtomo ε)) = Real.log 2 / 2 := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.um_atomo_sozinho_cumpre_as_tres` (proof elided · prova elidida)

> As condições C1, C2 e C3 não pedem par: numa temperatura, um átomo de dois níveis, sozinho no
> seu banho, cumpre as três.

```lean
theorem um_atomo_sozinho_cumpre_as_tres : ∃ ε : ℝ, 0 < ε ∧
    ∀ {ι : Type} (l : Filter ι) [l.NeBot],
      TresCondicoes l (fun _ => diagonal fun b => (energiaDoAtomo ε b : ℂ))
        (fun _ => banho (boltzmann (energiaDoAtomo ε)) fun (_ : Unit) b => !b)
        (fun _ => estadoTermico (energiaDoAtomo ε)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.dois_atomos_pesam` (proof elided · prova elidida)

> Energias que se somam dão pesos que se multiplicam.

```lean
theorem dois_atomos_pesam (ε : ℝ) : boltzmann (energiaDeDoisAtomos ε) =
    productWeights (boltzmann (energiaDoAtomo ε)) (boltzmann (energiaDoAtomo ε)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.so_c4_falha` (proof elided · prova elidida)

> Só o zero da direção falha: dois átomos iguais, sem ligação, cada um no seu banho. Numa
> temperatura, C1, C2 e C3 valem, nenhum nível fica vazio e a troca deixa o mesmo estado; a direção
> não é zero, e a troca a inverte.

```lean
theorem so_c4_falha : ∃ ε : ℝ, 0 < ε ∧
    (∀ {ι : Type} (l : Filter ι) [l.NeBot],
      TresCondicoes l (fun _ => diagonal fun y => (energiaDeDoisAtomos ε y : ℂ))
        (fun _ => banho (boltzmann (energiaDeDoisAtomos ε)) trocaNiveis)
        (fun _ => estadoTermico (energiaDeDoisAtomos ε))) ∧
    (estadoTermico (energiaDeDoisAtomos ε)).PosDef ∧
    troca (estadoTermico (energiaDeDoisAtomos ε)) = estadoTermico (energiaDeDoisAtomos ε) ∧
    direcaoDoPar (estadoTermico (energiaDeDoisAtomos ε)) ≠ 0 ∧
    troca (direcaoDoPar (estadoTermico (energiaDeDoisAtomos ε))) =
      -direcaoDoPar (estadoTermico (energiaDeDoisAtomos ε)) ∧
    ¬ NegaSe (estadoTermico (energiaDeDoisAtomos ε)) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.so_a_troca_falha` (proof elided · prova elidida)

> Só a troca falha: três níveis de cada lado, e o lado de fora no nível seguinte ao de dentro. A
> regra não é o seu próprio inverso. C1, C2 e C3 valem, nenhum nível fica vazio e a direção é zero; e
> os dois lados não leem um ao outro no mesmo passo.

```lean
theorem so_a_troca_falha {ι : Type} {l : Filter ι} [l.NeBot] {s : ι → ℝ} (hp : ∀ i, 0 < s i)
    (hs : Tendsto s l atTop) :
    TresCondicoes l
        (fun i => diagonal fun y => (energiaDaRegra (Equiv.addRight (1 : Fin 3)) (s i) y : ℂ))
        (fun i => banho (boltzmann (energiaDaRegra (Equiv.addRight (1 : Fin 3)) (s i))) trocaNiveis)
        (fun i => estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) ∧
      ∀ i, (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)).PosDef ∧
        direcaoDoPar (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) = 0 ∧
        troca (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) ≠
          estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i) ∧
        ¬ ∀ (t : ℝ) (a : Matrix (Fin 3) (Fin 3) ℂ),
          sigma (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) t
              ((1 : Matrix (Fin 3) (Fin 3) ℂ) ⊗ₖ a) =
            troca (sigma (estadoDaRegra (Equiv.addRight (1 : Fin 3)) (s i)) t
              (a ⊗ₖ (1 : Matrix (Fin 3) (Fin 3) ℂ))) := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.so_o_nivel_vazio_falha` (proof elided · prova elidida)

> Só o nível vazio falha: o estado plano de uma regra que é o seu próprio inverso, `1/n` nos
> arranjos que ela liga e zero nos outros. C1, C2 e C3 valem, a troca deixa o mesmo estado e a direção
> é zero; e o estado é ponto fixo do passo da raiz.

```lean
theorem so_o_nivel_vazio_falha (hN : 2 ≤ Fintype.card n) (π : Equiv.Perm n)
    (hπ : Function.Involutive π) : ∃ ρ : Matrix (n × n) (n × n) ℂ,
      Assenta 0 (reposicao ρ) ρ ∧ 0 < dobra 3 ρ ∧ icc ρ = 1 / 2 ∧ passoDaRaiz ρ = ρ ∧
        troca ρ = ρ ∧ direcaoDoPar ρ = 0 ∧ ¬ ρ.PosDef := …
```

**theorem** `TGLExt.ADefinicaoDeConsciencia.com_nivel_vazio_o_lado_nao_e_o_absoluto` (proof elided · prova elidida)

> Com nível vazio, o zero da direção não obriga cada lado a ser `1/n`.

```lean
theorem com_nivel_vazio_o_lado_nao_e_o_absoluto :
    ∃ ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ, ρ.PosSemidef ∧ ρ.trace = 1 ∧ troca ρ = ρ ∧
      direcaoDoPar ρ * ρ = 0 ∧ partialTraceRight ρ ≠ absoluteRho Bool := …
```

### `TGLExt.ADerivadaDaNorma` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ADerivadaDaNorma.lean)

**theorem** `TGLExt.ADerivadaDaNorma.a_derivada_da_norma_na_solucao` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos, ao longo de uma solução, em `t ≥ 0`: a derivada de
>     `normaHS (σ t)` é `−∑ k, normaHS ([L k, σ t])`.

```lean
theorem a_derivada_da_norma_na_solucao {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (t : ℝ)
    (ht : 0 ≤ t) :
    HasDerivAt (fun r => normaHS (σ r)) (-∑ k, normaHS (L k * σ t - σ t * L k)) t := …
```

### `TGLExt.AEliminacaoSemSimplificar` · v421 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEliminacaoSemSimplificar.lean)

> # A eliminação sem simplificar constantes guarda 2ⁿ nomes numa cláusula só
>
> Parede sobre o DAG da eliminação (`TGLExt.ODAGDaEliminacao`). A restrição
> `restringe` troca a letra por uma constante, mas não simplifica: `.ou .verdadeiro d` continua
> um nó `ou`. Por isso as faces restritas da fórmula não colapsam, e cada palavra das letras já
> eliminadas deixa um nome próprio na tabela.
>
> Aqui se prova, para a fórmula de uma cláusula só, `x₀ ∨ x₁ ∨ … ∨ xₙ₋₁` (satisfazível, de
> tamanho n): a tabela de nomes únicos do DAG que `decideDAG` lê tem pelo menos 2ⁿ nomes.
>
> * `restr` é a restrição de muitas letras de uma vez; `restr_restringe` mostra que restringir
>   uma letra a mais é atualizar a restrição.
> * `restr_em_eliminaLista`: depois de eliminar as letras de uma lista sem repetição, toda
>   restrição dessas letras é um subnome do DAG.
> * `restr_injetiva`: na cláusula das letras positivas, restrições diferentes dão nomes diferentes.
> * ★ `a_tabela_da_eliminacao_tem_dois_a_n_nomes`: `2 ^ n ≤ (tabela …).length`.
>
> O que não se prova aqui: a mesma contagem para a tabela por IDs de `decideSuporte` (é a mesma
> eliminação, com a junção por suporte antes). A parede
> não é cota inferior para SAT: uma versão que simplifica constantes decide esta cláusula de
> imediato. O que ela mostra é que o decisor, como está, não é a máquina polinomial de
> `FronteiraDoSuporte`; com simplificação e canonização (OBDD) vale a cota conhecida do pombo
> binário (Itsykson–Ovcharov 2024; Segerlind 2007), citada em `TGLExt.OPomboBinario`.
> `AFronteira` segue aberta.

**def** `TGLExt.AEliminacaoSemSimplificar.folha`

> A folha de uma letra sob uma marcação: constante se a letra está marcada, a letra se não.

```lean
def folha (o : Option Bool) (l : Literal n) : Dag n :=
  match o with
  | some b => if b = l.pos then .verdadeiro else .falso
  | none => .letra l
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.folha_none` (proof elided · prova elidida)

```lean
@[simp] theorem folha_none (l : Literal n) : folha none l = .letra l := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.folha_some` (proof elided · prova elidida)

```lean
@[simp] theorem folha_some (b : Bool) (l : Literal n) :
    folha (some b) l = if b = l.pos then .verdadeiro else .falso := …
```

**def** `TGLExt.AEliminacaoSemSimplificar.restr`

> Restrição de muitas letras de uma vez, sem simplificar, como `restringe`.

```lean
def restr (ρ : Fin n → Option Bool) : Dag n → Dag n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => folha (ρ l.var) l
  | .e a c => .e (restr ρ a) (restr ρ c)
  | .ou a c => .ou (restr ρ a) (restr ρ c)
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.restr_none` (proof elided · prova elidida)

> Sem marca nenhuma, a restrição não muda o DAG.

```lean
theorem restr_none (d : Dag n) : restr (fun _ => none) d = d := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.restr_restringe` (proof elided · prova elidida)

> Restringir mais uma letra, ainda não marcada, é atualizar a marcação.

```lean
theorem restr_restringe (ρ : Fin n → Option Bool) (i : Fin n) (b : Bool) (hi : ρ i = none)
    (d : Dag n) : restr ρ (restringe i b d) = restr (Function.update ρ i (some b)) d := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.sub_trans` (proof elided · prova elidida)

> O subnome de um subnome é subnome.

```lean
theorem sub_trans {x y : Dag n} (hxy : x ∈ subDags y) :
    ∀ {z : Dag n}, y ∈ subDags z → x ∈ subDags z := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.filho_ou_esq` (proof elided · prova elidida)

> A face da esquerda de um `ou` é subnome dele.

```lean
theorem filho_ou_esq (a b : Dag n) : a ∈ subDags (.ou a b) := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.filho_ou_dir` (proof elided · prova elidida)

> A face da direita de um `ou` é subnome dele.

```lean
theorem filho_ou_dir (a b : Dag n) : b ∈ subDags (.ou a b) := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.filho_e_esq` (proof elided · prova elidida)

> O primeiro fator de um `e` é subnome dele.

```lean
theorem filho_e_esq (a b : Dag n) : a ∈ subDags (.e a b) := …
```

**def** `TGLExt.AEliminacaoSemSimplificar.marcaDe`

> A marcação das letras de uma lista pelos valores de uma palavra.

```lean
def marcaDe (is : List (Fin n)) (σ : Fin n → Bool) : Fin n → Option Bool :=
  fun j => if j ∈ is then some (σ j) else none
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.restr_em_eliminaLista` (proof elided · prova elidida)

> Depois de eliminar as letras de uma lista sem repetição, toda restrição dessas letras
> é um subnome do DAG: as duas faces de cada eliminação ficam guardadas.

```lean
theorem restr_em_eliminaLista :
    ∀ (is : List (Fin n)), is.Nodup → ∀ (d : Dag n) (σ : Fin n → Bool),
      restr (marcaDe is σ) d ∈ subDags (eliminaLista is d)
  | [], _, d, σ => by
      have hm : marcaDe ([] : List (Fin n)) σ = fun _ => none := …
```

**def** `TGLExt.AEliminacaoSemSimplificar.todasPositivas`

> A cláusula das letras positivas: `x₀ ∨ x₁ ∨ … ∨ xₙ₋₁`.

```lean
def todasPositivas (n : ℕ) : Clausula n :=
  (List.finRange n).map (fun i => (⟨i, true⟩ : Literal n))
```

**def** `TGLExt.AEliminacaoSemSimplificar.umaClausula`

> A fórmula de uma cláusula só.

```lean
def umaClausula (n : ℕ) : CNF n := [todasPositivas n]
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.folhas_iguais`

> Restrições iguais de uma cláusula dão folhas iguais em cada letra dela.

```lean
theorem folhas_iguais (ρ τ : Fin n → Option Bool) :
    ∀ (c : Clausula n), restr ρ (dagClausula c) = restr τ (dagClausula c) →
      ∀ l ∈ c, folha (ρ l.var) l = folha (τ l.var) l
  | [], _, l, hl => by simp at hl
  | l :: c, h, l', hl' => by
      simp only [dagClausula, restr, Dag.ou.injEq] at h
      rcases List.mem_cons.mp hl' with hl | hl
      · subst hl
        exact h.1
      · exact folhas_iguais ρ τ c h.2 l' hl
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.restr_injetiva` (proof elided · prova elidida)

> Na fórmula de uma cláusula só, palavras diferentes deixam nomes diferentes.

```lean
theorem restr_injetiva :
    Function.Injective (fun σ : Fin n → Bool =>
      restr (fun j => some (σ j)) (dagFormula (umaClausula n))) := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.uma_clausula_tem_nome` (proof elided · prova elidida)

> A cláusula das letras positivas é satisfazível (para n ≥ 1): o decisor responde sim.

```lean
theorem uma_clausula_tem_nome (n : ℕ) (hn : 0 < n) : SAT (umaClausula n) := …
```

**theorem** `TGLExt.AEliminacaoSemSimplificar.a_tabela_da_eliminacao_tem_dois_a_n_nomes` (proof elided · prova elidida)

> ★ Parede: o DAG que `decideDAG` lê na fórmula de uma cláusula só tem pelo menos 2ⁿ nomes
> únicos. A eliminação sem simplificar constantes é exponencial já numa cláusula satisfazível.

```lean
theorem a_tabela_da_eliminacao_tem_dois_a_n_nomes (n : ℕ) :
    2 ^ n ≤ (ODAGDaEliminacao.tabela
      (eliminaLista (List.finRange n) (dagFormula (umaClausula n)))).length := …
```

### `TGLExt.AEnergiaDoGerador` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEnergiaDoGerador.lean)

**theorem** `TGLExt.AEnergiaDoGerador.a_energia_do_gerador_autoadjunto` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos: `Re tr(Xᴴ · lind H L X) = −½ · ∑ k, ‖[L k, X]‖²`, com `‖·‖²`
>     a `normaHS`.

```lean
theorem a_energia_do_gerador_autoadjunto {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (X : Matrix ι ι ℂ) :
    (trace (Xᴴ * lind H L X)).re = -(1 / 2 : ℝ) * ∑ k, normaHS (L k * X - X * L k) := …
```

