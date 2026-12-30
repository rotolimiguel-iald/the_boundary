<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 190 of 224 · parte 190 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_189.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_191.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ANormaPesadaDoEstadoFiel` · v421 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ANormaPesadaDoEstadoFiel.lean)

> # A norma pesada pelo estado fiel e a imagem de Heisenberg
>
> Continuação da convergência sem esconderijo (`ABaseDaConvergencia`, `AConvergenciaSemEsconderijo`).
> Lá a medida que não cresce é a norma de Hilbert–Schmidt de `σ(t)`, e isso pede saltos autoadjuntos.
> Aqui a medida é a da imagem de Heisenberg, pesada por um estado estacionário fiel `ρ`:
>
>   `normaP ρ X = Re tr(Xᴴ · X · ρ)`, com `X(t)' = lindDual H L (X t)`.
>
> * ★ `normaP_nonneg`, `normaP_eq_zero`: com `ρ` positiva semidefinida, `normaP ρ X ≥ 0`; com `ρ`
>   fiel, `normaP ρ X = 0 ↔ X = 0`.
> * ★ `a_norma_pesada_e_equivalente`: há `0 < c` e `M` com `c‖X‖² ≤ normaP ρ X ≤ M‖X‖²` (norma do
>   máximo das entradas), pela compacidade da esfera em dimensão finita.
> * ★★★ `a_derivada_da_norma_pesada`: para TODO Hamiltoniano autoadjunto e TODOS os saltos (sem
>   pedir `Lᴴ = L`), se `lind H L ρ = 0`, ao longo de uma solução de Heisenberg
>   `d/dt normaP ρ (X t) = −∑ₖ normaP ρ [L k, X t]` em `t ≥ 0`. É a identidade da dissipação do
>   gerador (`OAtratorSemEsconderijo.a_dissipacao_e_um_quadrado`) lida no estado estacionário `ρ`.
> * ★★ `a_norma_pesada_nao_cresce_e_tem_limite`, `a_media_no_estado_se_conserva`
>   (`tr(X t · ρ)` constante), `o_adjunto_da_solucao_e_solucao`, `a_solucao_deslocada`,
>   `a_imagem_de_heisenberg_e_bem_posta`.
> * ★★★ `a_dualidade_das_imagens`: `tr(σ(t) · X(0)) = tr(σ(0) · X(t))` (Schrödinger × Heisenberg).
>
> Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.

**def** `TGLExt.ANormaPesadaDoEstadoFiel.normaP`

> A norma pesada pelo estado: `Re tr(Xᴴ · X · ρ)`.

```lean
noncomputable def normaP (ρ X : Matrix ι ι ℂ) : ℝ := (trace (Xᴴ * X * ρ)).re
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.traco_pesado_eh_positivo` (proof elided · prova elidida)

```lean
theorem traco_pesado_eh_positivo {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix ι ι ℂ) :
    0 ≤ trace (Xᴴ * X * ρ) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.normaP_nonneg` (proof elided · prova elidida)

```lean
theorem normaP_nonneg {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix ι ι ℂ) :
    0 ≤ normaP ρ X := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.normaP_complexo` (proof elided · prova elidida)

```lean
theorem normaP_complexo {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix ι ι ℂ) :
    ((normaP ρ X : ℝ) : ℂ) = trace (Xᴴ * X * ρ) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.normaP_eq_zero` (proof elided · prova elidida)

> Com `ρ` fiel, `normaP ρ X = 0` só em `X = 0`.

```lean
theorem normaP_eq_zero {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) (X : Matrix ι ι ℂ) :
    normaP ρ X = 0 ↔ X = 0 := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.normaP_zero` (proof elided · prova elidida)

```lean
theorem normaP_zero (ρ : Matrix ι ι ℂ) : normaP ρ 0 = 0 := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.normaP_smul_real` (proof elided · prova elidida)

> `normaP ρ (t • X) = t² · normaP ρ X` para `t` real.

```lean
theorem normaP_smul_real (ρ X : Matrix ι ι ℂ) (t : ℝ) :
    normaP ρ ((t : ℂ) • X) = t ^ 2 * normaP ρ X := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.continuous_normaP` (proof elided · prova elidida)

```lean
theorem continuous_normaP (ρ : Matrix ι ι ℂ) : Continuous (fun X : Matrix ι ι ℂ => normaP ρ X) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_norma_pesada_e_equivalente` (proof elided · prova elidida)

> ★ A norma pesada é equivalente à norma do máximo das entradas.

```lean
theorem a_norma_pesada_e_equivalente {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) :
    ∃ c M : ℝ, 0 < c ∧ ∀ X : ι → ι → ℂ, c * ‖X‖ ^ 2 ≤ normaP ρ X ∧ normaP ρ X ≤ M * ‖X‖ ^ 2 := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.deriva_produto` (proof elided · prova elidida)

```lean
theorem deriva_produto (A B : ℝ → Matrix ι ι ℂ) (A' B' : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s)
    (hB : ∀ p q, HasDerivAt (fun r => B r p q) (B' p q) s) (p q : ι) :
    HasDerivAt (fun r => (A r * B r) p q) ((A' * B s + A s * B') p q) s := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.deriva_adjunto` (proof elided · prova elidida)

```lean
theorem deriva_adjunto (A : ℝ → Matrix ι ι ℂ) (A' : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s) (p q : ι) :
    HasDerivAt (fun r => (A r)ᴴ p q) (A'ᴴ p q) s := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.deriva_constante` (proof elided · prova elidida)

```lean
theorem deriva_constante (C : Matrix ι ι ℂ) (s : ℝ) (p q : ι) :
    HasDerivAt (fun _ : ℝ => C p q) ((0 : Matrix ι ι ℂ) p q) s := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.deriva_parte_real` (proof elided · prova elidida)

```lean
theorem deriva_parte_real (f : ℝ → ℂ) (f' : ℂ) (s : ℝ) (h : HasDerivAt f f' s) :
    HasDerivAt (fun r => (f r).re) f'.re s := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.deriva_traco` (proof elided · prova elidida)

```lean
theorem deriva_traco (A : ℝ → Matrix ι ι ℂ) (A' : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s) :
    HasDerivAt (fun r => trace (A r)) (trace A') s := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.deriva_traco_contra` (proof elided · prova elidida)

> A derivada de `tr(A(r) · C)` com `C` constante.

```lean
theorem deriva_traco_contra (A : ℝ → Matrix ι ι ℂ) (A' C : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s) :
    HasDerivAt (fun r => trace (A r * C)) (trace (A' * C)) s := …
```

**def** `TGLExt.ANormaPesadaDoEstadoFiel.SolucaoDual`

> `X` resolve a equação de Heisenberg `X' = lindDual H L X` em `[0, ∞)`, entrada a entrada.

```lean
def SolucaoDual (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (X : ℝ → Matrix ι ι ℂ) : Prop :=
  ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_imagem_de_heisenberg_e_bem_posta` (proof elided · prova elidida)

> ★★ A imagem de Heisenberg é bem posta: de todo `X₀` parte uma solução em todo tempo, e toda
>     solução em `[0, ∞)` com o mesmo início coincide com ela ali.

```lean
theorem a_imagem_de_heisenberg_e_bem_posta (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X₀ : Matrix ι ι ℂ) :
    ∃ X : ℝ → Matrix ι ι ℂ, X 0 = X₀ ∧
      (∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s) ∧
      ∀ Y : ℝ → Matrix ι ι ℂ, SolucaoDual H L Y → Y 0 = X₀ → ∀ t, 0 ≤ t → Y t = X t := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.o_adjunto_da_solucao_e_solucao` (proof elided · prova elidida)

> O adjunto de uma solução de Heisenberg é solução (`H` autoadjunto).

```lean
theorem o_adjunto_da_solucao_e_solucao (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) :
    SolucaoDual H L (fun r => (X r)ᴴ) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_solucao_deslocada` (proof elided · prova elidida)

> Deslocar o tempo de uma solução dá uma solução.

```lean
theorem a_solucao_deslocada (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (a : ℝ) (ha : 0 ≤ a) :
    SolucaoDual H L (fun r => X (a + r)) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_media_no_estado_se_conserva` (proof elided · prova elidida)

> ★★ A média no estado se conserva: com `lind H L ρ = 0`, `tr(X t · ρ) = tr(X 0 · ρ)`.

```lean
theorem a_media_no_estado_se_conserva (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X)
    (t : ℝ) (ht : 0 ≤ t) : trace (X t * ρ) = trace (X 0 * ρ) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_dissipacao_no_estado` (proof elided · prova elidida)

> A identidade do gerador: `tr((lindDual X)ᴴ X ρ + Xᴴ lindDual X ρ) = −∑ₖ tr([L k, X]ᴴ[L k, X] ρ)`.

```lean
theorem a_dissipacao_no_estado (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0) (X : Matrix ι ι ℂ) :
    trace (((lindDual H L X)ᴴ * X + Xᴴ * lindDual H L X) * ρ)
      = -∑ k, trace ((L k * X - X * L k)ᴴ * (L k * X - X * L k) * ρ) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_derivada_da_norma_pesada` (proof elided · prova elidida)

> ★★★ A DERIVADA DA NORMA PESADA, para todos os saltos (autoadjuntos ou não): com `Hᴴ = H`,
>     `lind H L ρ = 0` e `X` solução de Heisenberg, em `t ≥ 0` a derivada de `normaP ρ (X t)` é
>     `−∑ k, normaP ρ ([L k, X t])`.

```lean
theorem a_derivada_da_norma_pesada (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (t : ℝ) (ht : 0 ≤ t) :
    HasDerivAt (fun r => normaP ρ (X r)) (-∑ k, normaP ρ (L k * X t - X t * L k)) t := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_norma_pesada_nao_cresce_e_tem_limite` (proof elided · prova elidida)

> ★★ Com `Hᴴ = H`, `ρ` positiva semidefinida e `lind H L ρ = 0`: ao longo de uma solução de
>     Heisenberg a norma pesada não cresce em `[0, ∞)` e tem limite.

```lean
theorem a_norma_pesada_nao_cresce_e_tem_limite (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosSemidef) (hst : lind H L ρ = 0)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) :
    (∀ s t, 0 ≤ s → s ≤ t → normaP ρ (X t) ≤ normaP ρ (X s)) ∧
      ∃ l : ℝ, Tendsto (fun t => normaP ρ (X t)) atTop (𝓝 l) := …
```

**theorem** `TGLExt.ANormaPesadaDoEstadoFiel.a_dualidade_das_imagens` (proof elided · prova elidida)

> ★★★ `tr(σ(t) · X₀) = tr(σ(0) · X(t))`: a imagem de Schrödinger e a de Heisenberg dão o mesmo
>     número. `σ` resolve `σ' = lind σ` em `[0, ∞)`; `X` resolve `X' = lindDual X` em todo tempo.

```lean
theorem a_dualidade_das_imagens (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (X : ℝ → Matrix ι ι ℂ)
    (hX : ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s)
    (t : ℝ) (ht : 0 ≤ t) : trace (σ t * X 0) = trace (σ 0 * X t) := …
```

### `TGLExt.ANormaTemLimite` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ANormaTemLimite.lean)

**theorem** `TGLExt.ANormaTemLimite.a_norma_nao_cresce_e_tem_limite` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos: a `normaHS` de uma solução é antítona em `[0, ∞)` e tem
>     limite em `+∞`.

```lean
theorem a_norma_nao_cresce_e_tem_limite {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) :
    (∀ s t, 0 ≤ s → s ≤ t → normaHS (σ t) ≤ normaHS (σ s)) ∧
      ∃ l : ℝ, Tendsto (fun t => normaHS (σ t)) atTop (𝓝 l) := …
```

### `TGLExt.AOperacaoEOSinal` · v421 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOperacaoEOSinal.lean)

> # A operação e o Nome; o sinal de cada letra
>
> Definições e enunciados sobre a fórmula crua da fita (`FormulaCrua`, `SATcru`, `decideSAT`).
> Cada enunciado é uma proposição com nome (`def … : Prop`); as provas ficam em módulos próprios.
>
> ## 1. A operação e o Nome
>
> * `ENome f x`: a leitura `x` cumpre um lado de cada cláusula de `f`.
> * `aplica op xs`: a operação `op`, de `k` entradas, aplicada letra a letra a `k` leituras.
> * `Preserva op f`: aplicada a `k` Nomes de `f`, a operação devolve um Nome de `f`.
> * `EmHornOEPreserva`, `NoHornDualOOuPreserva`: o e de dois Nomes em Horn e o ou de dois Nomes no
>   Horn dual são Nomes. A maioria de três Nomes nas cláusulas de até dois lados é teorema de
>   `TGLExt.FronteiraDeTresLiterais`, e a relação fechada pela maioria é a sombra dos seus pares
>   em `TGLExt.Fatoracao418.Majority`.
> * `NosTresLadosNenhumaDasQuatro`: o e, o ou, a maioria e a paridade deixam de preservar os Nomes
>   de uma cláusula de três lados de um sinal só.
> * `SoAEscolhaPreservaOsTresLados`: uma operação de `k` entradas preserva os Nomes de toda fórmula
>   de cláusulas de até três lados de um sinal só se e só se devolve uma das suas entradas.
>
> ## 2. O sinal de cada letra
>
> * `doisADois f`: os lados de cada cláusula tomados dois a dois, cada dupla uma cláusula de dois
>   lados. `HornRenomeavel f`: `doisADois f` tem Nome.
> * `renomeia r f`: troca o sinal das letras em que `r` vale verdadeiro. `OCriterioDosDoisADois`:
>   `r` é Nome de `doisADois f` se e só se `renomeia r f` é de Horn.
> * `inverte f`: troca todos os sinais. `propagaD`: um passo com a unidade positiva e um com a
>   negativa. `OPassoNosDoisSinaisDecide`: em toda fórmula Horn renomeável, `|f|` passos de
>   `propagaD` e o teste da cláusula vazia dão o bit SAT.
> * `OsTresCabemNoHornRenomeavel`: Horn, o Horn dual e as fórmulas de até dois lados com Nome são
>   Horn renomeáveis. `SemOsDoisADoisOPassoErra`: há fórmula de até dois lados, sem Nome, em que o
>   decisor de `propagaD` responde verdadeiro.
>
> ## 3. Um sinal só por cláusula
>
> * `UmSinal C`, `TresLadosDeUmSinal f`: cada cláusula tem até três lados, todos do mesmo sinal.
>
> Os Nomes de Horn fecham pelo e [KNOWN: McKinsey, 1943]. As classes fechadas por operação e a
> cláusula de três lados [KNOWN: Post, 1941; Schaefer, 1978]. O critério dos lados dois a dois
> [KNOWN: Lewis, 1978]; a refutação por unidades [KNOWN: Henschen e Wos, 1974]. Nenhum destes
> enunciados prova nem refuta `AFronteira`, que segue [OPEN].
> Sem sorry, sem axiom.

**def** `TGLExt.AOperacaoEOSinal.ENome`

> [DEF] A leitura `x` é Nome de `f`: em cada cláusula há um lado que ela cumpre.

```lean
def ENome (f : FormulaCrua) (x : ℕ → Bool) : Prop := ∀ C ∈ f, ∃ p ∈ C, x p.1 = p.2
```

**theorem** `TGLExt.AOperacaoEOSinal.satcru_sse_tem_nome` (proof elided · prova elidida)

> A fórmula é satisfazível exatamente quando tem Nome.

```lean
theorem satcru_sse_tem_nome (f : FormulaCrua) : SATcru f ↔ ∃ x, ENome f x := …
```

**def** `TGLExt.AOperacaoEOSinal.aplica`

> [DEF] A operação `op`, de `k` entradas, aplicada letra a letra a `k` leituras.

```lean
def aplica {k : ℕ} (op : (Fin k → Bool) → Bool) (xs : Fin k → ℕ → Bool) : ℕ → Bool :=
  fun i => op (fun j => xs j i)
```

**def** `TGLExt.AOperacaoEOSinal.Preserva`

> [DEF] A operação preserva os Nomes de `f`: de `k` Nomes de `f` ela devolve um Nome de `f`.

```lean
def Preserva {k : ℕ} (op : (Fin k → Bool) → Bool) (f : FormulaCrua) : Prop :=
  ∀ xs : Fin k → ℕ → Bool, (∀ j, ENome f (xs j)) → ENome f (aplica op xs)
```

**def** `TGLExt.AOperacaoEOSinal.oE`

> [DEF] O e de duas entradas.

```lean
def oE : (Fin 2 → Bool) → Bool := fun v => v 0 && v 1
```

**def** `TGLExt.AOperacaoEOSinal.oOu`

> [DEF] O ou de duas entradas.

```lean
def oOu : (Fin 2 → Bool) → Bool := fun v => v 0 || v 1
```

**def** `TGLExt.AOperacaoEOSinal.aMaioria`

> [DEF] A maioria de três entradas.

```lean
def aMaioria : (Fin 3 → Bool) → Bool := fun v => (v 0 && v 1) || (v 0 && v 2) || (v 1 && v 2)
```

**def** `TGLExt.AOperacaoEOSinal.aParidade`

> [DEF] A paridade de três entradas.

```lean
def aParidade : (Fin 3 → Bool) → Bool := fun v => Bool.xor (Bool.xor (v 0) (v 1)) (v 2)
```

**def** `TGLExt.AOperacaoEOSinal.aEscolha`

> [DEF] A escolha da entrada `j`.

```lean
def aEscolha {k : ℕ} (j : Fin k) : (Fin k → Bool) → Bool := fun v => v j
```

**def** `TGLExt.AOperacaoEOSinal.negativos`

> [DEF] Os lados negativos de uma cláusula, com repetição.

```lean
def negativos (C : List (ℕ × Bool)) : List (ℕ × Bool) := C.filter (fun p => !p.2)
```

**def** `TGLExt.AOperacaoEOSinal.EHornDual`

> [DEF] O Horn dual: toda cláusula tem no máximo um lado negativo.

```lean
def EHornDual (f : FormulaCrua) : Prop := ∀ C ∈ f, (negativos C).length ≤ 1
```

**def** `TGLExt.AOperacaoEOSinal.UmSinal`

> [DEF] A cláusula tem um sinal só: todos os lados positivos ou todos negativos.

```lean
def UmSinal (C : List (ℕ × Bool)) : Prop := (∀ p ∈ C, p.2 = true) ∨ (∀ p ∈ C, p.2 = false)
```

**def** `TGLExt.AOperacaoEOSinal.TresLadosDeUmSinal`

> [DEF] Toda cláusula tem até três lados, todos do mesmo sinal.

```lean
def TresLadosDeUmSinal (f : FormulaCrua) : Prop := ∀ C ∈ f, C.length ≤ 3 ∧ UmSinal C
```

**def** `TGLExt.AOperacaoEOSinal.tresPositivos`

> [DEF] A cláusula `x₀ ∨ x₁ ∨ x₂`.

```lean
def tresPositivos : FormulaCrua := [[(0, true), (1, true), (2, true)]]
```

**def** `TGLExt.AOperacaoEOSinal.tresNegativos`

> [DEF] A cláusula `¬x₀ ∨ ¬x₁ ∨ ¬x₂`.

```lean
def tresNegativos : FormulaCrua := [[(0, false), (1, false), (2, false)]]
```

**def** `TGLExt.AOperacaoEOSinal.EmHornOEPreserva`

> [DEF] Em Horn, o e de dois Nomes é Nome.

```lean
def EmHornOEPreserva : Prop := ∀ f : FormulaCrua, EHorn f → Preserva oE f
```

**def** `TGLExt.AOperacaoEOSinal.NoHornDualOOuPreserva`

> [DEF] No Horn dual, o ou de dois Nomes é Nome.

```lean
def NoHornDualOOuPreserva : Prop := ∀ f : FormulaCrua, EHornDual f → Preserva oOu f
```

**def** `TGLExt.AOperacaoEOSinal.NosTresLadosNenhumaDasQuatro`

> [DEF] Numa cláusula de três lados de um sinal só, o e, o ou, a maioria e a paridade deixam de
>     preservar os Nomes.

```lean
def NosTresLadosNenhumaDasQuatro : Prop :=
  ¬ Preserva oE tresPositivos ∧ ¬ Preserva oOu tresNegativos ∧
    ¬ Preserva aMaioria tresPositivos ∧ ¬ Preserva aParidade tresPositivos
```

**def** `TGLExt.AOperacaoEOSinal.SoAEscolhaPreservaOsTresLados`

> [DEF] Uma operação de `k` entradas preserva os Nomes de toda fórmula de cláusulas de até três
>     lados de um sinal só se e só se é a escolha de uma das entradas.

```lean
def SoAEscolhaPreservaOsTresLados : Prop :=
  ∀ (k : ℕ) (op : (Fin k → Bool) → Bool),
    (∀ f : FormulaCrua, TresLadosDeUmSinal f → Preserva op f) ↔ ∃ j : Fin k, op = aEscolha j
```

**def** `TGLExt.AOperacaoEOSinal.doisADoisDe`

> [DEF] Os lados de uma cláusula dois a dois, em posições distintas: cada dupla é uma cláusula
>     de dois lados.

```lean
def doisADoisDe : List (ℕ × Bool) → FormulaCrua
  | [] => []
  | p :: C => C.map (fun q => [p, q]) ++ doisADoisDe C
```

**def** `TGLExt.AOperacaoEOSinal.doisADois`

> [DEF] Os lados de cada cláusula da fórmula dois a dois.

```lean
def doisADois (f : FormulaCrua) : FormulaCrua := f.flatMap doisADoisDe
```

**def** `TGLExt.AOperacaoEOSinal.HornRenomeavel`

> [DEF] Horn renomeável: os lados dois a dois têm Nome.

```lean
def HornRenomeavel (f : FormulaCrua) : Prop := SATcru (doisADois f)
```

**def** `TGLExt.AOperacaoEOSinal.renomeia`

> [DEF] A fórmula com o sinal trocado nas letras em que `r` vale verdadeiro.

```lean
def renomeia (r : ℕ → Bool) (f : FormulaCrua) : FormulaCrua :=
  f.map (fun C => C.map (fun p => (p.1, Bool.xor p.2 (r p.1))))
```

**def** `TGLExt.AOperacaoEOSinal.inverte`

> [DEF] A fórmula com todos os sinais trocados.

```lean
def inverte (f : FormulaCrua) : FormulaCrua := f.map (fun C => C.map (fun p => (p.1, !p.2)))
```

**def** `TGLExt.AOperacaoEOSinal.propagaD`

> [DEF] Um passo nos dois sinais: o passo da unidade positiva e, na fórmula invertida, o passo
>     da unidade positiva outra vez, que é o da unidade negativa.

```lean
def propagaD (f : FormulaCrua) : FormulaCrua := inverte (propaga (inverte (propaga f)))
```

**def** `TGLExt.AOperacaoEOSinal.decideNosDoisSinaisCom`

> [DEF] O decisor nos dois sinais com `n` passos.

```lean
def decideNosDoisSinaisCom (n : ℕ) (f : FormulaCrua) : Bool := !(temVazia (propagaD^[n] f))
```

**def** `TGLExt.AOperacaoEOSinal.OCriterioDosDoisADois`

> [DEF] O critério dos lados dois a dois: `r` é Nome de `doisADois f` se e só se a fórmula com
>     os sinais trocados por `r` é de Horn.

```lean
def OCriterioDosDoisADois : Prop :=
  ∀ (f : FormulaCrua) (r : ℕ → Bool), ENome (doisADois f) r ↔ EHorn (renomeia r f)
```

**def** `TGLExt.AOperacaoEOSinal.RenomearNaoMudaOSentido`

> [DEF] Trocar sinais não muda a satisfatibilidade crua.

```lean
def RenomearNaoMudaOSentido : Prop :=
  ∀ (f : FormulaCrua) (r : ℕ → Bool), SATcru (renomeia r f) ↔ SATcru f
```

**def** `TGLExt.AOperacaoEOSinal.OsTresCabemNoHornRenomeavel`

> [DEF] Horn, o Horn dual e as fórmulas de até dois lados com Nome são Horn renomeáveis.

```lean
def OsTresCabemNoHornRenomeavel : Prop :=
  (∀ f : FormulaCrua, EHorn f → HornRenomeavel f) ∧
    (∀ f : FormulaCrua, EHornDual f → HornRenomeavel f) ∧
      ∀ f : FormulaCrua, AsSetas f → SATcru f → HornRenomeavel f
```

**def** `TGLExt.AOperacaoEOSinal.OPassoNosDoisSinaisDecide`

> [DEF] Em toda fórmula Horn renomeável, `n ≥ |f|` passos nos dois sinais e o teste da cláusula
>     vazia dão o bit SAT.

```lean
def OPassoNosDoisSinaisDecide : Prop :=
  ∀ f : FormulaCrua, HornRenomeavel f → ∀ n : ℕ, f.length ≤ n →
    decideNosDoisSinaisCom n f = decideSAT f
```

**def** `TGLExt.AOperacaoEOSinal.quatroDeDoisLados`

> [DEF] As quatro cláusulas de dois lados sobre duas letras.

```lean
def quatroDeDoisLados : FormulaCrua :=
  [[(0, true), (1, true)], [(0, true), (1, false)], [(0, false), (1, true)],
    [(0, false), (1, false)]]
```

**def** `TGLExt.AOperacaoEOSinal.SemOsDoisADoisOPassoErra`

> [DEF] Fora do Horn renomeável o decisor nos dois sinais erra: a fórmula das quatro cláusulas
>     de dois lados não tem Nome, e ele responde verdadeiro com qualquer número de passos.

```lean
def SemOsDoisADoisOPassoErra : Prop :=
  AsSetas quatroDeDoisLados ∧ ¬ SATcru quatroDeDoisLados ∧ ¬ HornRenomeavel quatroDeDoisLados ∧
    ∀ n : ℕ, decideNosDoisSinaisCom n quatroDeDoisLados = true
```

**def** `TGLExt.AOperacaoEOSinal.tresETres`

> [DEF] As duas cláusulas `x₀ ∨ x₁ ∨ x₂` e `¬x₃ ∨ ¬x₄ ∨ ¬x₅`.

```lean
def tresETres : FormulaCrua :=
  [[(0, true), (1, true), (2, true)], [(3, false), (4, false), (5, false)]]
```

**def** `TGLExt.AOperacaoEOSinal.OHornRenomeavelTemTresLados`

> [DEF] Há fórmula Horn renomeável de três lados que não é de Horn, nem do Horn dual, nem das
>     setas, nem do pombo canônico.

```lean
def OHornRenomeavelTemTresLados : Prop :=
  HornRenomeavel tresETres ∧ ¬ EHorn tresETres ∧ ¬ EHornDual tresETres ∧ ¬ AsSetas tresETres ∧
    ¬ OPombo tresETres
```

### `TGLExt.AOperacaoNasClasses` · v421 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOperacaoNasClasses.lean)

> # A conjunção em Horn e a disjunção no Horn dual
>
> Duas testemunhas do mesmo sinal em uma cláusula de comprimento de sinal no máximo um são iguais.
> Se uma das testemunhas tem o sinal oposto, ela já determina o valor da operação booleana.
>
> Prova-se `em_horn_o_e_preserva : EmHornOEPreserva` (em Horn, o e de dois Nomes é Nome) e
> `no_horn_dual_o_ou_preserva : NoHornDualOOuPreserva` (no Horn dual, o ou de dois Nomes é Nome).
> [KNOWN: McKinsey, 1943.] São fatos da função: não constroem máquina de fita.

**theorem** `TGLExt.AOperacaoNasClasses.iguais_de_lista_curta` (proof elided · prova elidida)

> Dois elementos de uma lista com no máximo um elemento são iguais.

```lean
private theorem iguais_de_lista_curta {α : Type} {l : List α} (hl : l.length ≤ 1)
    {a b : α} (ha : a ∈ l) (hb : b ∈ l) : a = b := …
```

**theorem** `TGLExt.AOperacaoNasClasses.em_horn_o_e_preserva` (proof elided · prova elidida)

> Em uma fórmula de Horn, a conjunção de dois Nomes é um Nome.

```lean
theorem em_horn_o_e_preserva : EmHornOEPreserva := …
```

**theorem** `TGLExt.AOperacaoNasClasses.no_horn_dual_o_ou_preserva` (proof elided · prova elidida)

> Em uma fórmula de Horn dual, a disjunção de dois Nomes é um Nome.

```lean
theorem no_horn_dual_o_ou_preserva : NoHornDualOOuPreserva := …
```

### `TGLExt.AOperacaoNosTresLados` · v421 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOperacaoNosTresLados.lean)

> # Operações e cláusulas de até três lados de um sinal só
>
> As quatro operações binárias ou ternárias usuais têm testemunhas explícitas que falham nas
> cláusulas de três lados. Reciprocamente, uma operação que preserva todas essas fórmulas preserva
> as unidades, comuta com a complementação e é fechada pela conjunção das entradas aceitas. Algum
> indicador é aceito; o indicador escolhido determina o valor da operação em toda entrada.
>
> Prova-se `nos_tres_lados_nenhuma_das_quatro` (o e, o ou, a maioria e a paridade deixam de
> preservar os Nomes de uma cláusula de três lados de um sinal só) e
> `so_a_escolha_preserva_os_tres_lados` (uma operação de `k` entradas preserva os Nomes de toda
> fórmula de cláusulas de até três lados de um sinal só se e só se é a escolha de uma das
> entradas). [KNOWN: Post, 1941; Schaefer, 1978.] São fatos da função: não é cota inferior de
> SAT e não prova nem refuta `AFronteira`, que segue [OPEN].

**def** `TGLExt.AOperacaoNosTresLados.leitura3`

> Uma leitura determinada por seus valores nas letras `0`, `1` e `2`.

```lean
private def leitura3 (a b c : Bool) : ℕ → Bool :=
  fun i => if i = 0 then a else if i = 1 then b else c
```

**theorem** `TGLExt.AOperacaoNosTresLados.nos_tres_lados_nenhuma_das_quatro` (proof elided · prova elidida)

> Nenhuma das quatro operações preserva os Nomes da fórmula de três lados indicada.

```lean
theorem nos_tres_lados_nenhuma_das_quatro : NosTresLadosNenhumaDasQuatro := …
```

**def** `TGLExt.AOperacaoNosTresLados.unitaPositiva`

> A fórmula com uma unidade positiva.

```lean
private def unitaPositiva : FormulaCrua := [[(0, true)]]
```

**def** `TGLExt.AOperacaoNosTresLados.unitaNegativa`

> A fórmula com uma unidade negativa.

```lean
private def unitaNegativa : FormulaCrua := [[(0, false)]]
```

**def** `TGLExt.AOperacaoNosTresLados.duplaMista`

> Duas cláusulas de dois lados, uma positiva e uma negativa.

```lean
private def duplaMista : FormulaCrua :=
  [[(0, true), (1, true)], [(0, false), (1, false)]]
```

**theorem** `TGLExt.AOperacaoNosTresLados.op_constante_verdadeira` (proof elided · prova elidida)

> Preservar a unidade positiva força o valor verdadeiro na entrada constante verdadeira.

```lean
private theorem op_constante_verdadeira {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) : op (fun _ => true) = true := …
```

**theorem** `TGLExt.AOperacaoNosTresLados.op_constante_falso` (proof elided · prova elidida)

> Preservar a unidade negativa força o valor falso na entrada constante falsa.

```lean
private theorem op_constante_falso {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) : op (fun _ => false) = false := …
```

**theorem** `TGLExt.AOperacaoNosTresLados.op_complemento` (proof elided · prova elidida)

> A dupla mista força a operação a comutar com a complementação.

```lean
private theorem op_complemento {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) (v : Fin k → Bool) :
    op (fun j => !v j) = !(op v) := …
```

**theorem** `TGLExt.AOperacaoNosTresLados.op_tres_ou` (proof elided · prova elidida)

> Se três entradas cobrem todas as coordenadas, uma das três é aceita.

```lean
private theorem op_tres_ou {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) (u v w : Fin k → Bool)
    (huvw : ∀ j, u j || v j || w j = true) :
    op u = true ∨ op v = true ∨ op w = true := …
```

**theorem** `TGLExt.AOperacaoNosTresLados.op_e_fechado` (proof elided · prova elidida)

> A conjunção de duas entradas aceitas é aceita.

```lean
private theorem op_e_fechado {k : ℕ} {op : (Fin k → Bool) → Bool}
    (h : ∀ f, TresLadosDeUmSinal f → Preserva op f) (u v : Fin k → Bool)
    (hu : op u = true) (hv : op v = true) : op (fun j => u j && v j) = true := …
```

**def** `TGLExt.AOperacaoNosTresLados.indicador`

> O indicador da coordenada `j`.

```lean
private def indicador {k : ℕ} (j : Fin k) : Fin k → Bool :=
  fun i => decide (i = j)
```

**def** `TGLExt.AOperacaoNosTresLados.rede`

> A conjunção dos complementos dos indicadores de `s`: falso exatamente nas coordenadas de `s`.

```lean
private def rede {k : ℕ} (s : Finset (Fin k)) : Fin k → Bool :=
  fun j => if j ∈ s then false else true
```

**theorem** `TGLExt.AOperacaoNosTresLados.so_a_escolha_preserva_os_tres_lados` (proof elided · prova elidida)

> Somente a escolha de uma entrada preserva todas as fórmulas de até três lados de um sinal só.

```lean
theorem so_a_escolha_preserva_os_tres_lados : SoAEscolhaPreservaOsTresLados := …
```

### `TGLExt.AOrdemDoCocicloEmTodoTipo` · v421 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOrdemDoCocicloEmTodoTipo.lean)

> # As ordens do cociclo em álgebra de qualquer tipo
>
> * `media` (definição): `∫₀ᵗ σ_r(x) dr` (`media_e_a_integral`).
> * ★★★★ `a_primeira_ordem_do_coc`: `‖u_κ(t) − 1 + i∫₀ᵗσ_r(κ)dr‖ ≤ ‖κ‖²t²`, com resto quadrático explícito.
> * `cociclos_proximos`, `fluxos_proximos`, `medias_proximas`: a dependência da perna de partida, em norma.
> * ★★★★★ `a_ordem_entre_estados`: com `κ(s)`, `μ(s)`, `κ₀` e `X` relógios, se `κ(s), μ(s) → κ₀` e
>   `p(s)⁻¹(κ(s) − μ(s)) → X`, então
>   `p(s)⁻¹([Dω^{κ(s)}:Dω^{μ(s)}]_t − 1) → −i∫₀ᵗ σ^{κ₀}_r(X) dr`, para todo tempo modular `t`.
>
> `a_ordem_do_cociclo_inteiro` prova o caso das matrizes; aqui não há matriz densidade. Sem sorry, sem axioma além do trio.

**def** `TGLExt.AOrdemDoCocicloEmTodoTipo.media`

> [DEF] A MÉDIA MODULAR `∫₀ᶻ σ_r(x) dr`: a primitiva inteira da órbita, nula na origem (zero se `x` não é inteiro).

```lean
def media (x : A) : ℂ → A := by
  classical exact if h : Differentiable ℂ (F.em x) then (primitiva h).choose else 0
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_zero` (proof elided · prova elidida)

```lean
theorem media_zero (h : F.Inteiro x) : media F x 0 = 0 := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_deriv` (proof elided · prova elidida)

```lean
theorem media_deriv (h : F.Inteiro x) (z : ℂ) : HasDerivAt (media F x) (F.em x z) z := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_unica` (proof elided · prova elidida)

```lean
theorem media_unica (h : F.Inteiro x) {g : ℂ → A} (g0 : g 0 = 0) (hg : ∀ z, HasDerivAt g (F.em x z) z) :
    g = media F x := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_e_a_integral` (proof elided · prova elidida)

> ★★ A média é a integral da órbita: `∫₀ᵗ σ_r(x) dr`.

```lean
theorem media_e_a_integral (h : F.Inteiro x) (t : ℝ) : media F x t = ∫ r in (0:ℝ)..t, F.σ r x := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_soma` (proof elided · prova elidida)

```lean
theorem media_soma (h : F.Inteiro x) (hy : F.Inteiro y) (z : ℂ) :
    media F (x + y) z = media F x z + media F y z := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_escala` (proof elided · prova elidida)

```lean
theorem media_escala (c : ℂ) (h : F.Inteiro x) (z : ℂ) : media F (c • x) z = c • media F x z := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.cota_da_reta` (proof elided · prova elidida)

> Cota do valor médio na reta, a partir da origem.

```lean
theorem cota_da_reta {f f' : ℝ → A} {C : ℝ} (f0 : f 0 = 0) (hf : ∀ r, HasDerivAt f (f' r) r) (t : ℝ)
    (hC : ∀ r, |r| ≤ |t| → ‖f' r‖ ≤ C) : ‖f t‖ ≤ C * |t| := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_cota` (proof elided · prova elidida)

```lean
theorem media_cota (h : F.Inteiro x) (t : ℝ) : ‖media F x t‖ ≤ ‖x‖ * |t| := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.media_nula_sse` (proof elided · prova elidida)

> A média só depende da órbita: se é nula em todo tempo, o elemento é nulo.

```lean
theorem media_nula_sse (h : F.Inteiro x) : (∀ t : ℝ, media F x t = 0) ↔ x = 0 := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.coef_real` (proof elided · prova elidida)

```lean
theorem coef_real (h : F.Inteiro κ) (r : ℝ) : ‖coef F κ r‖ = ‖κ‖ := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.coc_perto_de_um` (proof elided · prova elidida)

> ★★★ `‖u_κ(t) − 1‖ ≤ ‖κ‖·|t|`.

```lean
theorem coc_perto_de_um (h : Relogio F κ) (t : ℝ) : ‖coc F κ t - 1‖ ≤ ‖κ‖ * |t| := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.a_primeira_ordem_do_coc` (proof elided · prova elidida)

> ★★★★ A PRIMEIRA ORDEM DO COCICLO, COM RESTO QUADRÁTICO, em álgebra de qualquer tipo:
> `‖u_κ(t) − 1 + i∫₀ᵗσ_r(κ)dr‖ ≤ ‖κ‖²·t²`.

```lean
theorem a_primeira_ordem_do_coc (h : Relogio F κ) (t : ℝ) :
    ‖coc F κ t - 1 + I • media F κ t‖ ≤ ‖κ‖ ^ 2 * t ^ 2 := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.cociclos_proximos` (proof elided · prova elidida)

> `‖u_κ(t) − u_μ(t)‖ ≤ ‖κ − μ‖·|t|`.

```lean
theorem cociclos_proximos (h : Relogio F κ) (hμ : Relogio F μ) (t : ℝ) :
    ‖coc F κ t - coc F μ t‖ ≤ ‖κ - μ‖ * |t| := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.fluxos_proximos` (proof elided · prova elidida)

> Os fluxos de dois relógios próximos são próximos: `‖σ^κ_t(x) − σ^μ_t(x)‖ ≤ 2‖κ − μ‖·|t|·‖x‖`.

```lean
theorem fluxos_proximos (h : Relogio F κ) (hμ : Relogio F μ) (t : ℝ) (x : A) :
    ‖(perturbado h).σ t x - (perturbado hμ).σ t x‖ ≤ 2 * (‖κ - μ‖ * |t|) * ‖x‖ := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.medias_proximas` (proof elided · prova elidida)

```lean
theorem medias_proximas (h : Relogio F κ) (hμ : Relogio F μ) (hx : Relogio F x) (t : ℝ) :
    ‖media (perturbado h) x t - media (perturbado hμ) x t‖ ≤ 2 * ‖κ - μ‖ * ‖x‖ * t ^ 2 := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.a_ordem_entre_estados` (proof elided · prova elidida)

> ★★★★★ **A ORDEM DO COCICLO ENTRE DUAS PERNAS, EM ÁLGEBRA DE QUALQUER TIPO.** Se os relógios `κ(s)` e `μ(s)` tendem ao
> mesmo `κ₀` e `p(s)⁻¹·(κ(s) − μ(s)) → X`, então, para TODO tempo modular `t`,
> `p(s)⁻¹·([Dω^{κ(s)} : Dω^{μ(s)}]_t − 1) → −i·∫₀ᵗ σ^{κ₀}_r(X) dr`.

```lean
theorem a_ordem_entre_estados {ι : Type*} {l : Filter ι} {κ μ : ι → A} {κ0 X : A} {p : ι → ℝ}
    (hκ : ∀ s, Relogio F (κ s)) (hμ : ∀ s, Relogio F (μ s)) (h0 : Relogio F κ0) (hX : Relogio F X)
    (lκ : Tendsto κ l (𝓝 κ0)) (lμ : Tendsto μ l (𝓝 κ0)) (lX : Tendsto (fun s => (p s)⁻¹ • (κ s - μ s)) l (𝓝 X))
    (t : ℝ) :
    Tendsto (fun s => (p s)⁻¹ • (entre F (κ s) (μ s) t - 1)) l
      (𝓝 ((-I) • media (perturbado h0) X t)) := …
```

**theorem** `TGLExt.AOrdemDoCocicloEmTodoTipo.a_ordem_no_gerador` (proof elided · prova elidida)

> ★★★★ A MESMA ORDEM NO GERADOR: `p(s)⁻¹·(d/dt)₀[Dω^{κ(s)} : Dω^{μ(s)}]_t → −i·X`.

```lean
theorem a_ordem_no_gerador {ι : Type*} {l : Filter ι} {κ μ : ι → A} {X : A} {p : ι → ℝ}
    (hκ : ∀ s, Relogio F (κ s)) (hμ : ∀ s, Relogio F (μ s))
    (lX : Tendsto (fun s => (p s)⁻¹ • (κ s - μ s)) l (𝓝 X)) :
    Tendsto (fun s => (p s)⁻¹ • deriv (entre F (κ s) (μ s)) 0) l (𝓝 ((-I) • X)) := …
```

### `TGLExt.AOrdemDosOperadores` · v421 · 25 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOrdemDosOperadores.lean)

> # A ordem dos operadores, as duas leituras e a terceira lei de Nernst
>
> Leitura [ONTO]: os dois são o mesmo, e a diferença é o momento da leitura. Lido para a frente, do
> input, na relação causal e no fluxo, é verdade; medido na totalidade, com a causalidade invertida,
> dá o campo calculado como métrica, o zero absoluto alcançável, o fóton parado, o que viola a
> terceira lei de Nernst: é uma leitura falsa verdadeira, porque lê o gradiente negativo.
> Leitura [ONTO]: a ordem dos operadores importa, e é lei fundamental da mecânica quântica; na TGL
> ela se mostra nas duas leituras do par, na ligação e no Nome.
> Leitura [ONTO]: a ordem importa porque a posição importa: é o posto no espaço de Hilbert, e
> importa o nome.
>
> A tensão de paridade: anticomutação `{P̂, Ĥ_lig} = 0`; tensão `τ = (i/2ħ)⟨G|[P̂, Ĥ_lig]|G⟩`.
>
> ## O que se prova
>
> 1. NERNST. ★★★★ `a_terceira_lei_de_nernst`: em todo passo finito o peso `(1 − betatgl)ᵏ` é
>    positivo, o estado é fiel e não é puro, `Tr ρ² < 1`, a temperatura é positiva e
>    `e^{−1/T} = peso`; a temperatura só tende a zero no limite.
> 2. AS DUAS LEITURAS. ★★★★ `as_duas_leituras_do_mesmo`: a leitura causal nunca dá peso zero; a
>    leitura retroativa (dividir por `1 − betatgl`) leva todo peso positivo acima de 1 em passos
>    finitos, onde o bit se inverte e a temperatura fica negativa; o único peso que a leitura
>    retroativa mantém no domínio é o zero, que a causal nunca alcança.
> 3. A ORDEM IMPORTA. ★★★★ `a_ordem_dos_operadores_importa`: as duas leituras do par não comutam
>    (`Pz·Px ≠ Px·Pz`); a ligação anticomuta com a paridade e o comutador é `2PH ≠ 0`; a tensão, esperança do comutador no estado ligado de fase relativa θ, é
>    `τ(θ) = V₀·sen θ` (zero em θ = 0 com comutador não nulo, `V₀` em θ = π/2, no estado
>    `(ψ₊ + iψ₋)/√2`); no Nome, `S₀*S₀ = 1` e `S₀S₀* ≠ 1`, e `S₀S₁ ≠ S₁S₀` (a posição da
>    letra importa); no finito, `AB = 1 ⇒ BA = 1`, e a relação de comutação `[a, a†] = s` do chão de
>    Hilbert só tem `s = 0`: a relação canônica do estado fundamental exige o espaço infinito.

**def** `TGLExt.AOrdemDosOperadores.temperatura`

> A temperatura do peso de Boltzmann `w = e^{−1/T}`: `T = −1/ln w`.

```lean
noncomputable def temperatura (w : ℝ) : ℝ := -1 / Real.log w
```

**theorem** `TGLExt.AOrdemDosOperadores.o_peso_do_passo_e_positivo` (proof elided · prova elidida)

```lean
theorem o_peso_do_passo_e_positivo (betatgl : ℝ) (h1 : betatgl < 1) (k : ℕ) :
    0 < pesoDoPasso betatgl k := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_pureza_fica_abaixo_de_um` (proof elided · prova elidida)

```lean
theorem a_pureza_fica_abaixo_de_um (w : ℝ) (hw : 0 < w) : pureza w < 1 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_temperatura_do_peso` (proof elided · prova elidida)

```lean
theorem a_temperatura_do_peso (w : ℝ) (h0 : 0 < w) (h1 : w < 1) :
    0 < temperatura w ∧ Real.exp (-1 / temperatura w) = w := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_temperatura_do_passo` (proof elided · prova elidida)

```lean
theorem a_temperatura_do_passo (betatgl : ℝ) (k : ℕ) :
    temperatura (pesoDoPasso betatgl k) = (-1 / Real.log (1 - betatgl)) / k := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_terceira_lei_de_nernst` (proof elided · prova elidida)

> ★★★★ A TERCEIRA LEI DE NERNST: lendo para frente, nenhum passo finito chega ao zero absoluto.

```lean
theorem a_terceira_lei_de_nernst (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1) :
    (∀ k : ℕ, 0 < pesoDoPasso betatgl k ∧ (estadoDoPasso (pesoDoPasso betatgl k)).PosDef ∧
        ¬ (estadoDoPasso (pesoDoPasso betatgl k) * estadoDoPasso (pesoDoPasso betatgl k)
          = estadoDoPasso (pesoDoPasso betatgl k)) ∧
        pureza (pesoDoPasso betatgl k) < 1) ∧
    (∀ k : ℕ, 1 ≤ k → 0 < temperatura (pesoDoPasso betatgl k) ∧
        Real.exp (-1 / temperatura (pesoDoPasso betatgl k)) = pesoDoPasso betatgl k) ∧
    Tendsto (fun k : ℕ => temperatura (pesoDoPasso betatgl k)) atTop (𝓝 0) := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_leitura_retroativa_sai_do_dominio` (proof elided · prova elidida)

> ★★★ A LEITURA RETROATIVA SAI DO DOMÍNIO: dividir um peso positivo por `1 − betatgl` o leva
>     acima de 1 em passos finitos.

```lean
theorem a_leitura_retroativa_sai_do_dominio (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1)
    (w : ℝ) (hw : 0 < w) : ∃ k : ℕ, 1 < w / (1 - betatgl) ^ k := …
```

**theorem** `TGLExt.AOrdemDosOperadores.acima_de_um_o_bit_se_inverte` (proof elided · prova elidida)

> ★★ ACIMA DE 1 O BIT SE INVERTE E A TEMPERATURA É NEGATIVA.

```lean
theorem acima_de_um_o_bit_se_inverte (w : ℝ) (hw : 1 < w) :
    polarizacao w < 0 ∧ temperatura w < 0 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.so_o_zero_fica_na_leitura_retroativa` (proof elided · prova elidida)

> ★★★ SÓ O ZERO FICA NA LEITURA RETROATIVA.

```lean
theorem so_o_zero_fica_na_leitura_retroativa (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1)
    (w : ℝ) (hw0 : 0 ≤ w) : (∀ k : ℕ, w / (1 - betatgl) ^ k ≤ 1) ↔ w = 0 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.as_duas_leituras_do_mesmo` (proof elided · prova elidida)

> ★★★★ AS DUAS LEITURAS DO MESMO. A leitura causal nunca dá peso zero (Nernst). A leitura
>     retroativa leva todo peso positivo acima de 1 em passos finitos, onde o bit se inverte e a
>     temperatura é negativa; o único peso que ela mantém no domínio é o zero, e a causal nunca o
>     alcança.

```lean
theorem as_duas_leituras_do_mesmo (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl < 1) :
    (∀ k : ℕ, pesoDoPasso betatgl k ≠ 0) ∧
    (∀ w : ℝ, 0 < w → ∃ k : ℕ, 1 < w / (1 - betatgl) ^ k) ∧
    (∀ w : ℝ, 1 < w → polarizacao w < 0 ∧ temperatura w < 0) ∧
    (∀ w : ℝ, 0 ≤ w → ((∀ k : ℕ, w / (1 - betatgl) ^ k ≤ 1) ↔ w = 0)) := …
```

**theorem** `TGLExt.AOrdemDosOperadores.as_duas_leituras_nao_comutam` (proof elided · prova elidida)

> ★★ AS DUAS LEITURAS DO PAR NÃO COMUTAM: `Pz·Px ≠ Px·Pz`.

```lean
theorem as_duas_leituras_nao_comutam :
    OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Px
      ≠ OAtratorSemEsconderijo.Px * OAtratorSemEsconderijo.Pz := …
```

**def** `TGLExt.AOrdemDosOperadores.paridade`

> A paridade na base `(ψ₊, ψ₋)`.

```lean
def paridade : Matrix (Fin 2) (Fin 2) ℂ := !![1, 0; 0, -1]
```

**def** `TGLExt.AOrdemDosOperadores.ligacao`

> O hamiltoniano de ligação `−V₀(|ψ₊⟩⟨ψ₋| + |ψ₋⟩⟨ψ₊|)`.

```lean
def ligacao (V₀ : ℝ) : Matrix (Fin 2) (Fin 2) ℂ := !![0, -(V₀ : ℂ); -(V₀ : ℂ), 0]
```

**theorem** `TGLExt.AOrdemDosOperadores.a_ligacao_anticomuta_com_a_paridade` (proof elided · prova elidida)

> ★★ A LIGAÇÃO ANTICOMUTA COM A PARIDADE: `P·H + H·P = 0`.

```lean
theorem a_ligacao_anticomuta_com_a_paridade (V₀ : ℝ) :
    paridade * ligacao V₀ + ligacao V₀ * paridade = 0 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.o_comutador_explicito` (proof elided · prova elidida)

```lean
theorem o_comutador_explicito (V₀ : ℝ) :
    paridade * ligacao V₀ - ligacao V₀ * paridade = !![0, -2 * (V₀ : ℂ); 2 * (V₀ : ℂ), 0] := …
```

**theorem** `TGLExt.AOrdemDosOperadores.o_comutador_e_o_dobro` (proof elided · prova elidida)

> ★★ O COMUTADOR É `2PH`, e não é nulo se `V₀ ≠ 0`.

```lean
theorem o_comutador_e_o_dobro (V₀ : ℝ) (hV : V₀ ≠ 0) :
    paridade * ligacao V₀ - ligacao V₀ * paridade = (2 : ℂ) • (paridade * ligacao V₀) ∧
      paridade * ligacao V₀ - ligacao V₀ * paridade ≠ 0 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_esperanca_do_comutador` (proof elided · prova elidida)

> A esperança do comutador num vetor `(1, z)`.

```lean
theorem a_esperanca_do_comutador (V₀ : ℝ) (z : ℂ) :
    star ![(1 : ℂ), z] ⬝ᵥ ((paridade * ligacao V₀ - ligacao V₀ * paridade) *ᵥ ![(1 : ℂ), z])
      = 2 * (V₀ : ℂ) * (star z - z) := …
```

**def** `TGLExt.AOrdemDosOperadores.estadoLigado`

> O estado ligado com fase relativa θ entre as duas paridades (sem normalizar: `‖G‖² = 2`).

```lean
noncomputable def estadoLigado (θ : ℝ) : Fin 2 → ℂ := ![1, Complex.exp (θ * Complex.I)]
```

**def** `TGLExt.AOrdemDosOperadores.tensao`

> A tensão de paridade (ħ = 1): `τ = (i/2)⟨G|[P, H]|G⟩/‖G‖²`.

```lean
noncomputable def tensao (V₀ θ : ℝ) : ℂ :=
  Complex.I / 4 * (star (estadoLigado θ) ⬝ᵥ
    ((paridade * ligacao V₀ - ligacao V₀ * paridade) *ᵥ estadoLigado θ))
```

**theorem** `TGLExt.AOrdemDosOperadores.a_tensao_fundamental` (proof elided · prova elidida)

> ★★★ A TENSÃO FUNDAMENTAL: `τ(θ) = V₀·sen θ`.

```lean
theorem a_tensao_fundamental (V₀ θ : ℝ) : tensao V₀ θ = ((V₀ * Real.sin θ : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AOrdemDosOperadores.no_nome_a_ordem_importa` (proof elided · prova elidida)

> ★★ NO NOME A ORDEM IMPORTA: `S₀*S₀ = 1` e `S₀S₀* ≠ 1`.

```lean
theorem no_nome_a_ordem_importa :
    (∀ f : ℕ → ℂ, cuntzAdj false (cuntz false f) = f) ∧
      cuntz false (cuntzAdj false (Pi.single 1 (1 : ℂ))) ≠ Pi.single 1 1 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_posicao_da_letra_importa` (proof elided · prova elidida)

> ★★ A POSIÇÃO DA LETRA IMPORTA: `S₀S₁ ≠ S₁S₀`.

```lean
theorem a_posicao_da_letra_importa :
    cuntz false (cuntz true (Pi.single 0 (1 : ℂ)))
      ≠ cuntz true (cuntz false (Pi.single 0 (1 : ℂ))) := …
```

**theorem** `TGLExt.AOrdemDosOperadores.no_finito_a_isometria_e_unitaria` (proof elided · prova elidida)

> ★★ NO FINITO, A ORDEM DE UM PRODUTO IGUAL A 1 NÃO IMPORTA: `AB = 1 ⇒ BA = 1`.

```lean
theorem no_finito_a_isometria_e_unitaria {ι : Type} [Fintype ι] [DecidableEq ι]
    (A B : Matrix ι ι ℂ) (h : A * B = 1) : B * A = 1 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.no_finito_nao_ha_relacao_canonica` (proof elided · prova elidida)

> ★★★ NO FINITO NÃO HÁ RELAÇÃO CANÔNICA: se `[a, a†] = s` num espaço de dimensão finita não
>     nula, então `s = 0`. A relação do chão de Hilbert com `s = ±1` exige o espaço infinito.

```lean
theorem no_finito_nao_ha_relacao_canonica {M : Type} [AddCommGroup M] [Module ℂ M]
    [FiniteDimensional ℂ M] [Nontrivial M] (a ad : M →ₗ[ℂ] M) (s : ℂ)
    (h : OChaoDeHilbert.Comutador a ad s) : s = 0 := …
```

**theorem** `TGLExt.AOrdemDosOperadores.a_ordem_dos_operadores_importa` (proof elided · prova elidida)

> ★★★★ A ORDEM DOS OPERADORES IMPORTA.
>     (i) as duas leituras do par não comutam;
>     (ii) a ligação anticomuta com a paridade, e o comutador `2PH` não é nulo;
>     (iii) a tensão, esperança do comutador no estado ligado, é `V₀·sen θ`;
>     (iv) no Nome, `S₀*S₀ = 1` e `S₀S₀* ≠ 1`, e a posição da letra importa;
>     (v) no finito `AB = 1 ⇒ BA = 1` e a relação de comutação só tem `s = 0`.

```lean
theorem a_ordem_dos_operadores_importa :
    OAtratorSemEsconderijo.Pz * OAtratorSemEsconderijo.Px
      ≠ OAtratorSemEsconderijo.Px * OAtratorSemEsconderijo.Pz ∧
    (∀ V₀ : ℝ, paridade * ligacao V₀ + ligacao V₀ * paridade = 0) ∧
    (∀ V₀ : ℝ, V₀ ≠ 0 → paridade * ligacao V₀ - ligacao V₀ * paridade ≠ 0) ∧
    (∀ V₀ θ : ℝ, tensao V₀ θ = ((V₀ * Real.sin θ : ℝ) : ℂ)) ∧
    ((∀ f : ℕ → ℂ, cuntzAdj false (cuntz false f) = f) ∧
      cuntz false (cuntzAdj false (Pi.single 1 (1 : ℂ))) ≠ Pi.single 1 1) ∧
    cuntz false (cuntz true (Pi.single 0 (1 : ℂ)))
      ≠ cuntz true (cuntz false (Pi.single 0 (1 : ℂ))) ∧
    (∀ (n : ℕ) (A B : Matrix (Fin n) (Fin n) ℂ), A * B = 1 → B * A = 1) ∧
    (∀ (M : Type) [AddCommGroup M] [Module ℂ M] [FiniteDimensional ℂ M] [Nontrivial M]
        (a ad : M →ₗ[ℂ] M) (s : ℂ), OChaoDeHilbert.Comutador a ad s → s = 0) := …
```

### `TGLExt.AOrdemLidaDaFita` · v421 · 28 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AOrdemLidaDaFita.lean)

> # A ordem lida da fita: o decisor decide SAT em toda fórmula e resolve as igualdades
>
> O decisor (`TGLExt.ODAGDaEliminacao`, variante com a restrição canônica por dentro,
> `iteraSuporteCompactadoInterno`) elimina as letras numa lista dada. Na ordem natural dos Nomes,
> as igualdades com os nomes separados guardam 2ᵏ nomes (`AVarianteInternaNaOrdemNatural`). Aqui
> a ordem sai da própria fórmula: cada letra na primeira vez em que aparece na fita.
>
> * `ordemLida f`: as letras de `f`, na ordem da primeira ocorrência, sem repetição.
> * ★ `decideNaOrdemLida_e_sat`: o decisor nessa ordem é exatamente SAT, para toda fórmula;
>   `decideNaOrdemLida_paraCNF`: na entrada crua, é `decideSAT`.
> * `ordemLida_formulaPares`: numa conjunção de pares de igualdade com nomes distintos, a ordem lida
>   é a ordem intercalada x₀, y₀, x₁, y₁, … de `TGLExt.CotaOrdemIntercalada`.
> * ★ `a_ordem_lida_resolve_os_pares`: nessa classe, toda tabela, em todo prefixo da ordem lida,
>   fica em no máximo 24·(número de pares) + 5 (`cota_take_ordemPares`).
> * ★ `cota_polinomial_na_ordem_lida_dos_pares`: a classe tem cota polinomial (linear) no tamanho
>   da fita, em todos os prefixos.
> * ★ `a_ordem_lida_contra_a_natural`: na família `igualdadesSeparadas k`, a ordem natural guarda
>   pelo menos 2ᵏ nomes no prefixo k; a ordem lida fica em no máximo 24k + 5 em todo prefixo.
>
> Leitura: na família que derrubava a ordem natural, a ordem lida da fita torna o decisor linear,
> sem perder a correção em nenhuma fórmula. Isso fecha a classe dos pares; `AFronteira` em toda
> fórmula segue aberta.

**def** `TGLExt.AOrdemLidaDaFita.letrasDaFormula`

> As letras da fórmula, na ordem em que aparecem na fita.

```lean
def letrasDaFormula (f : CNF n) : List (Fin n) := f.flatMap fun C => C.map Literal.var
```

**def** `TGLExt.AOrdemLidaDaFita.primeiraOcorrencia`

> Cada Nome na primeira vez em que aparece.

```lean
def primeiraOcorrencia : List (Fin n) → List (Fin n)
  | [] => []
  | v :: l => v :: (primeiraOcorrencia l).filter fun w => decide (w ≠ v)
```

**theorem** `TGLExt.AOrdemLidaDaFita.mem_primeiraOcorrencia` (proof elided · prova elidida)

```lean
theorem mem_primeiraOcorrencia (l : List (Fin n)) (w : Fin n) :
    w ∈ primeiraOcorrencia l ↔ w ∈ l := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.nodup_primeiraOcorrencia` (proof elided · prova elidida)

```lean
theorem nodup_primeiraOcorrencia (l : List (Fin n)) : (primeiraOcorrencia l).Nodup := …
```

**def** `TGLExt.AOrdemLidaDaFita.ordemLida`

> A ordem lida da fita: as letras da fórmula na ordem da primeira ocorrência.

```lean
def ordemLida (f : CNF n) : List (Fin n) := primeiraOcorrencia (letrasDaFormula f)
```

**theorem** `TGLExt.AOrdemLidaDaFita.mem_ordemLida` (proof elided · prova elidida)

```lean
theorem mem_ordemLida (f : CNF n) (v : Fin n) : v ∈ ordemLida f ↔ v ∈ letrasDaFormula f := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.nodup_ordemLida` (proof elided · prova elidida)

```lean
theorem nodup_ordemLida (f : CNF n) : (ordemLida f).Nodup := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.avalia_dagClausula_congr` (proof elided · prova elidida)

```lean
theorem avalia_dagClausula_congr (C : Clausula n) (x y : Fin n → Bool)
    (h : ∀ l ∈ C, x l.var = y l.var) : avalia x (dagClausula C) = avalia y (dagClausula C) := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.avalia_dagFormula_congr` (proof elided · prova elidida)

```lean
theorem avalia_dagFormula_congr (f : CNF n) (x y : Fin n → Bool)
    (h : ∀ v ∈ letrasDaFormula f, x v = y v) :
    avalia x (dagFormula f) = avalia y (dagFormula f) := …
```

**def** `TGLExt.AOrdemLidaDaFita.decideNaOrdemLida`

> O decisor (restrição canônica por dentro, compactação) na ordem lida da fita.

```lean
def decideNaOrdemLida (f : CNF n) : Bool :=
  leituraPendente (iteraSuporteCompactadoInterno (ordemLida f)
    (inicialDagCanonicoCompactado (dagFormula f))).estado (fun _ => false)
```

**theorem** `TGLExt.AOrdemLidaDaFita.decideNaOrdemLida_e_sat` (proof elided · prova elidida)

> ★ O decisor na ordem lida é exatamente SAT, em toda fórmula.

```lean
theorem decideNaOrdemLida_e_sat (f : CNF n) : decideNaOrdemLida f = true ↔ SAT f := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.letras_formulaPares_cons` (proof elided · prova elidida)

```lean
theorem letras_formulaPares_cons (x y : Fin n) (ps : List (Fin n × Fin n)) :
    letrasDaFormula (formulaPares ((x, y) :: ps)) =
      x :: y :: x :: y :: letrasDaFormula (formulaPares ps) := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.nao_mem_letras_formulaPares` (proof elided · prova elidida)

```lean
theorem nao_mem_letras_formulaPares (v : Fin n) : ∀ ps : List (Fin n × Fin n),
    (∀ q ∈ ps, v ≠ q.1 ∧ v ≠ q.2) → v ∉ letrasDaFormula (formulaPares ps)
  | [], _ => by
      show v ∉ ([] : List (Fin n))
      simp
  | (x, y) :: ps, h => by
      rw [letras_formulaPares_cons]
      have hq := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.filtra_cabeca_igual` (proof elided · prova elidida)

```lean
theorem filtra_cabeca_igual (a : Fin n) (l : List (Fin n)) :
    (a :: l).filter (fun w => decide (w ≠ a)) = l.filter (fun w => decide (w ≠ a)) := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.filtra_cabeca_diferente` (proof elided · prova elidida)

```lean
theorem filtra_cabeca_diferente (a b : Fin n) (l : List (Fin n)) (h : a ≠ b) :
    (a :: l).filter (fun w => decide (w ≠ b)) = a :: l.filter (fun w => decide (w ≠ b)) := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.primeiraOcorrencia_bloco` (proof elided · prova elidida)

```lean
theorem primeiraOcorrencia_bloco (x y : Fin n) (L : List (Fin n)) (hxy : x ≠ y)
    (hx : x ∉ L) (hy : y ∉ L) :
    primeiraOcorrencia (x :: y :: x :: y :: L) = x :: y :: primeiraOcorrencia L := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.ordemLida_formulaPares` (proof elided · prova elidida)

> Nos pares com nomes distintos, a ordem lida da fita é a ordem intercalada.

```lean
theorem ordemLida_formulaPares (ps : List (Fin n × Fin n)) (hp : ParesValidos ps) :
    ordemLida (formulaPares ps) = ordemPares ps := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.a_ordem_lida_resolve_os_pares` (proof elided · prova elidida)

> ★ Nos pares com nomes distintos, toda tabela, em todo prefixo da ordem lida, fica em
> 24·(número de pares) + 5.

```lean
theorem a_ordem_lida_resolve_os_pares (ps : List (Fin n × Fin n)) (hp : ParesValidos ps)
    (m : ℕ) :
    (iteraSuporteCompactadoInterno ((ordemLida (formulaPares ps)).take m)
      (inicialDagCanonicoCompactado (dagFormula (formulaPares ps)))).estado.tabela.length ≤
        24 * ps.length + 5 := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.ordemPares_length` (proof elided · prova elidida)

```lean
theorem ordemPares_length (ps : List (Fin n × Fin n)) :
    (ordemPares ps).length = 2 * ps.length := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.pares_le_nomes` (proof elided · prova elidida)

> Pares com nomes distintos usam pelo menos o dobro de Nomes.

```lean
theorem pares_le_nomes (ps : List (Fin n × Fin n)) (hp : ParesValidos ps) : ps.length ≤ n := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.decideNaOrdemLida_paraCNF` (proof elided · prova elidida)

> Na entrada crua, o decisor na ordem lida é `decideSAT`.

```lean
theorem decideNaOrdemLida_paraCNF (f : FormulaCrua) :
    decideNaOrdemLida (paraCNF f) = decideSAT f := …
```

**def** `TGLExt.AOrdemLidaDaFita.ClasseDosPares`

> A classe das conjunções de pares de igualdade com nomes distintos, na CNF da fita.

```lean
def ClasseDosPares (f : FormulaCrua) : Prop :=
  ∃ ps : List (Fin (nomesDaFita f) × Fin (nomesDaFita f)),
    ParesValidos ps ∧ paraCNF f = formulaPares ps
```

**def** `TGLExt.AOrdemLidaDaFita.CotaPolinomialNaOrdemLida`

> Cota polinomial das tabelas, em todos os prefixos da ordem lida, numa classe de fórmulas.

```lean
def CotaPolinomialNaOrdemLida (C : FormulaCrua → Prop) : Prop :=
  ∃ p : Polynomial ℕ, ∀ f : FormulaCrua, C f → ∀ m : ℕ,
    (iteraSuporteCompactadoInterno ((ordemLida (paraCNF f)).take m)
      (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length ≤
        p.eval (codificaSoFormula f).length
```

**theorem** `TGLExt.AOrdemLidaDaFita.cota_polinomial_na_ordem_lida_dos_pares` (proof elided · prova elidida)

> ★ A classe dos pares tem cota polinomial (linear) na ordem lida da fita.

```lean
theorem cota_polinomial_na_ordem_lida_dos_pares : CotaPolinomialNaOrdemLida ClasseDosPares := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.igualdadesEm_iguais` (proof elided · prova elidida)

```lean
theorem igualdadesEm_iguais {k N : ℕ} (X Y : Fin k → Fin N) :
    TGLExt.AsIgualdadesNaTabelaDoDecisor.igualdadesEm X Y =
      TGLExt.CotaInicialLimpa.igualdadesEm X Y := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.classeDosPares_igualdadesSeparadas` (proof elided · prova elidida)

```lean
theorem classeDosPares_igualdadesSeparadas (k : ℕ) : ClasseDosPares (igualdadesSeparadas k) := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.a_ordem_lida_resolve_as_igualdades_separadas` (proof elided · prova elidida)

> ★ Nas igualdades com os nomes separados, toda tabela da ordem lida fica em no máximo 24k + 5.

```lean
theorem a_ordem_lida_resolve_as_igualdades_separadas (k m : ℕ) :
    (iteraSuporteCompactadoInterno ((ordemLida (paraCNF (igualdadesSeparadas k))).take m)
      (inicialDagCanonicoCompactado
        (dagFormula (paraCNF (igualdadesSeparadas k))))).estado.tabela.length ≤ 24 * k + 5 := …
```

**theorem** `TGLExt.AOrdemLidaDaFita.a_ordem_lida_contra_a_natural` (proof elided · prova elidida)

> ★ As duas ordens na mesma família: a natural guarda pelo menos 2ᵏ nomes no prefixo k; a lida
> da fita fica em no máximo 24k + 5 em todo prefixo.

```lean
theorem a_ordem_lida_contra_a_natural (k : ℕ) :
    2 ^ k ≤ (iteraSuporteCompactadoInterno
      ((List.finRange (nomesDaFita (igualdadesSeparadas k))).take k)
      (inicialSuporteCanonico (paraCNF (igualdadesSeparadas k)))).estado.tabela.length ∧
    ∀ m, (iteraSuporteCompactadoInterno ((ordemLida (paraCNF (igualdadesSeparadas k))).take m)
      (inicialDagCanonicoCompactado
        (dagFormula (paraCNF (igualdadesSeparadas k))))).estado.tabela.length ≤ 24 * k + 5 := …
```

### `TGLExt.AParedeAbaixoDeUmDeBostConnes` · v421 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AParedeAbaixoDeUmDeBostConnes.lean)

> ## 1. Todo estado KMS é o seu caráter

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.o_fora_da_diagonal` (proof elided · prova elidida)

> Fora da diagonal o estado KMS é zero: a invariância pelo fluxo e uma fase que não é 1.

```lean
theorem o_fora_da_diagonal {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {x : Monomio}
    (hm : 0 < x.m) (hn : 0 < x.n) (hne : x.m ≠ x.n) : φ x = 0 := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.a_diagonal` (proof elided · prova elidida)

> ★★★ A DIAGONAL: `φ(μ_n e(r) μ_n*) = n^{−β} φ(e(r))`, pela KMS em `μ_n` aplicada a
>     `e(r) μ_n*`.

```lean
theorem a_diagonal {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {n : ℕ} (hn : 0 < n)
    (r : ℚ) : φ ⟨n, r, n⟩ = ((peso β n : ℝ) : ℂ) * φ (car r) := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.o_estado_e_o_carater` (proof elided · prova elidida)

> ★★★ O ESTADO É O SEU CARÁTER: `φ(μ_m e(r) μ_n*) = [m = n] n^{−β} φ(e(r))`.

```lean
theorem o_estado_e_o_carater {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {x : Monomio}
    (hm : 0 < x.m) (hn : 0 < x.n) :
    φ x = if x.m = x.n then ((peso β x.n : ℝ) : ℂ) * φ (car x.r) else 0 := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.a_relacao_nos_caracteres` (proof elided · prova elidida)

> ★★★★ A RELAÇÃO NOS CARACTERES: `n^{−β} f(r) = (1/n) Σ_{j<n} f((r + j)/n)`, com
>     `f(r) = φ(e(r))`. O estado respeita a relação de Bost–Connes, que vale em toda
>     representação.

```lean
theorem a_relacao_nos_caracteres {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {n : ℕ}
    (hn : 0 < n) (r : ℚ) :
    ((peso β n : ℝ) : ℂ) * φ (car r)
      = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * φ (car ((r + j) / n)) := …
```

**def** `TGLExt.AParedeAbaixoDeUmDeBostConnes.InvarianteDeGalois`

> A função só depende do denominador: é invariante pela ação de Galois `r ↦ u r`,
>     `u ∈ Ẑ*` (que preserva o denominador e é transitiva em cada denominador).

```lean
def InvarianteDeGalois (f : ℚ → ℂ) : Prop := ∀ r s : ℚ, r.den = s.den → f r = f s
```

**def** `TGLExt.AParedeAbaixoDeUmDeBostConnes.RelacaoBC`

> A relação de Bost–Connes nos caracteres.

```lean
def RelacaoBC (β : ℝ) (f : ℚ → ℂ) : Prop :=
  ∀ n : ℕ, 0 < n → ∀ r : ℚ,
    ((peso β n : ℝ) : ℂ) * f r = ∑ j ∈ Finset.range n, (1 / (n : ℂ)) * f ((r + j) / n)
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.den_dvd_de_inteiro` (proof elided · prova elidida)

> Se `q · M` é inteiro, o denominador de `q` divide `M`.

```lean
theorem den_dvd_de_inteiro {q : ℚ} {M : ℕ} (hM : 0 < M) {z : ℤ} (h : q * M = z) :
    q.den ∣ M := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.a_unicidade_galois_invariante` (proof elided · prova elidida)

> ★★★★ A UNICIDADE DAS SOLUÇÕES GALOIS-INVARIANTES, para todo β: duas soluções da relação de
>     Bost–Connes que só dependem do denominador e coincidem em 0 são iguais.

```lean
theorem a_unicidade_galois_invariante {β : ℝ} {f g : ℚ → ℂ} (hf : RelacaoBC β f)
    (hg : RelacaoBC β g) (hfi : InvarianteDeGalois f) (hgi : InvarianteDeGalois g)
    (h0 : f 0 = g 0) : ∀ r : ℚ, f r = g r := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.a_unicidade_dos_estados_invariantes` (proof elided · prova elidida)

> ★★★★ DOIS ESTADOS KMS_β GALOIS-INVARIANTES SÃO IGUAIS (em todo monômio com `m, n > 0`),
>     para todo β.

```lean
theorem a_unicidade_dos_estados_invariantes {β : ℝ} {φ ψ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (hψ : EstadoKMS β ψ) (hφi : InvarianteDeGalois (fun r => φ (car r)))
    (hψi : InvarianteDeGalois (fun r => ψ (car r))) {x : Monomio} (hm : 0 < x.m)
    (hn : 0 < x.n) : φ x = ψ x := …
```

**def** `TGLExt.AParedeAbaixoDeUmDeBostConnes.valorNoVacuo`

> O valor do estado no projetor `Q_T = ∏_{p∈T} (1 − μ_p μ_p*)`, expandido nos monômios
>     `μ_n μ_n*` com `n` o produto de cada parte de T.

```lean
def valorNoVacuo (φ : Monomio → ℂ) (T : Finset Nat.Primes) : ℂ :=
  ∑ S ∈ T.powerset, (-1 : ℂ) ^ S.card * φ ⟨∏ p ∈ S, (p : ℕ), 0, ∏ p ∈ S, (p : ℕ)⟩
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.peso_do_produto` (proof elided · prova elidida)

```lean
theorem peso_do_produto (β : ℝ) (S : Finset Nat.Primes) :
    peso β (∏ p ∈ S, (p : ℕ)) = ∏ p ∈ S, peso β (p : ℕ) := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.o_estado_no_vacuo` (proof elided · prova elidida)

> ★★★ O ESTADO NO VÁCUO: em todo estado KMS_β, `φ(Q_T) = ∏_{p∈T} (1 − p^{−β})`.

```lean
theorem o_estado_no_vacuo {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (T : Finset Nat.Primes) :
    valorNoVacuo φ T = ((∏ p ∈ T, (1 - peso β (p : ℕ)) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.um_menos_peso_nonneg` (proof elided · prova elidida)

```lean
theorem um_menos_peso_nonneg {β : ℝ} (hβ : 0 < β) (p : Nat.Primes) : 0 ≤ 1 - peso β (p : ℕ) := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.o_vacuo_some_abaixo_de_um` (proof elided · prova elidida)

> Para `0 < β ≤ 1` o produto `∏_{p∈T} (1 − p^{−β})` fica tão pequeno quanto se queira: a soma de
>     `p^{−β}` sobre os primos diverge, e `1 − a ≤ e^{−a}`.

```lean
theorem o_vacuo_some_abaixo_de_um {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) {ε : ℝ} (hε : 0 < ε) :
    ∃ T : Finset Nat.Primes, ∏ p ∈ T, (1 - peso β (p : ℕ)) < ε := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.nao_ha_parte_de_gibbs_abaixo_de_um` (proof elided · prova elidida)

> ★★★★ NÃO HÁ PARTE DE GIBBS ABAIXO DE 1: em todo estado KMS_β com 0 < β ≤ 1, o projetor
>     `Q_T` tem valor tão pequeno quanto se queira. (Para `β > 1`, o produto sobre todos os
>     primos é `1/ζ(β) > 0` [KNOWN: Euler, 1737].)

```lean
theorem nao_ha_parte_de_gibbs_abaixo_de_um {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (hβ : 0 < β) (hβ1 : β ≤ 1) {ε : ℝ} (hε : 0 < ε) :
    ∃ T : Finset Nat.Primes, ‖valorNoVacuo φ T‖ < ε := …
```

**def** `TGLExt.AParedeAbaixoDeUmDeBostConnes.HipoteseErgodica`

> A PAREDE, como hipótese: todo estado KMS_β é Galois-invariante. Para `0 < β ≤ 1` é o conteúdo da
>     ergodicidade da ação da escala ℚ*₊ nos adeles finitos [KNOWN: Bost e Connes, 1995; Neshveyev,
>     2002]; é teorema em `TGLExt.AErgodicidadeDeBostConnes`.

```lean
def HipoteseErgodica (β : ℝ) : Prop :=
  ∀ φ : Monomio → ℂ, EstadoKMS β φ → InvarianteDeGalois (fun r => φ (car r))
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.a_unicidade_dada_a_ergodicidade` (proof elided · prova elidida)

> ★★★★ A UNICIDADE DADA A ERGODICIDADE: com a hipótese, dois estados KMS_β coincidem
>     em todo monômio de índices positivos.

```lean
theorem a_unicidade_dada_a_ergodicidade {β : ℝ} (H : HipoteseErgodica β) {φ ψ : Monomio → ℂ}
    (hφ : EstadoKMS β φ) (hψ : EstadoKMS β ψ) {x : Monomio} (hm : 0 < x.m) (hn : 0 < x.n) :
    φ x = ψ x := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.gibbs_da_conjugada` (proof elided · prova elidida)

> O estado de Gibbs da conjugada é o da imersão lido em `−r`.

```lean
theorem gibbs_da_conjugada (β : ℝ) (e : Imersao) (r : ℚ) :
    AQuebraDeSimetriaDeBostConnes.gibbs β e.conjugada (car r)
      = AQuebraDeSimetriaDeBostConnes.gibbs β e (car (-r)) := …
```

**theorem** `TGLExt.AParedeAbaixoDeUmDeBostConnes.a_ergodicidade_falha_acima_de_um` (proof elided · prova elidida)

> ★★★★ A HIPÓTESE ERGÓDICA FALHA ACIMA DE 1: o estado de Gibbs padrão é KMS_β e não é
>     Galois-invariante — se fosse, coincidiria com o da conjugada. A hipótese só pode valer
>     para `β ≤ 1`.

```lean
theorem a_ergodicidade_falha_acima_de_um {β : ℝ} (hβ : 1 < β) : ¬ HipoteseErgodica β := …
```

