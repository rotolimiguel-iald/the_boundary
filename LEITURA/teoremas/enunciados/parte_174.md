<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v420 -->
# The statements of the kernel · os enunciados do kernel — part 174 of 180 · parte 174 de 180

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_173.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_175.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OTriploEspectralDoPar` · v419 · 99 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTriploEspectralDoPar.lean)

> # O TRIPLO ESPECTRAL DO PAR: (A, H, D, J, γ) em H4, com a KO-dimensão
>   [TGLExt; só Mathlib.]
>
> ## A pergunta
>
> Leitura [ONTO]: Matemática = módulo do dígito, lida como as três leituras ao mesmo tempo — |1| = 1 (o invariante),
> 1 gera o módulo (o dígito como gerador), o módulo como operação — e é a leitura dos três ao mesmo tempo: o triplo
> espectral. As perguntas: qual é o H, qual a KO-dimensão, se o módulo força o √e de betatgl = α·√e, e se betatgl é a
> identidade dos números imaginários, a inversão do sinal que, no acoplamento da Lagrangiana, gera a projeção.
>
> O kernel tem os NOMES do triplo (Leitura [ONTO]: é o triplo espectral do contorno verdadeiro):
> `Caminho` (o espaço com o seu fluxo), `VerdadeAdendo` (a álgebra lida pela esperança condicional), `Vida` (o operador que mede
> sem pontos). Nenhum dos três é um triplo de Connes, e `MontagemDasGamas` não tem o tipo do triplo espectral. Este módulo dá o tipo finito e dois habitantes em H4.
>
> ## O que fica tipado (o dígito é a matriz 1, que em H4 é o par ligado Φ⁺)
>
> H4 = ℂ² ⊗ ℂ² é escrito como as matrizes 2×2 pela leitura do par, ξ ↦ (ξ ⊗ 1)Φ⁺; o produto de H4 vira ⟨ξ, η⟩ = tr(ξᴴη)/2;
> a ação de a ⊗ 1 vira ξ ↦ aξ; o espelho (troca das metades com conjugação) vira J ξ = ξᴴ; o par Φ⁺ vira a matriz 1.
>
> * AS TRÊS LEITURAS SÃO UMA (`as_tres_leituras_sao_uma`): para todo estado fiel diagonal ρ = e^{−h}, com
>   h = diag(h₀, h₁) real e sem condição sobre o traço (Ω = ρ^{1/2} = `digito h`; para ρ positivo-definido qualquer em Mₙ(ℂ), não necessariamente diagonal, Ω = √ρ cíclico e separador, S(xΩ) = xᴴΩ, S = J ∘ Δ^{1/2} e Δ^{1/2} ∘ Δ^{1/2} = Δ já são termos do kernel em `FiniteTomita` (`omega_cyclic`, `omega_separating`, `Sop_tomita`, `J_deltaHalf`, `deltaHalf_deltaHalf`), sem ponte tipada a este módulo [REAL]; a forma por entrada, |S| = exp(−D/2), só está tipada na diagonal, e no caso não diagonal vem por conjugação unitária [KNOWN]):
>   (1) |1| = 1: o dígito é ponto fixo do módulo e do espelho (|S|Ω = Ω, JΩ = Ω); no par exato o dígito é 1 e ‖1‖ = 1;
>   (2) o dígito gera o módulo: AΩ = H (cíclico) e aΩ = 0 ⇒ a = 0 (separador);
>   (3) o módulo como operação: S(aΩ) = a*Ω, S = J ∘ |S| (decomposição polar), |S|² = Δ e, entrada por entrada, |S| = exp(−D/2), com D o
>       hamiltoniano modular (D ξ = hξ − ξh). «Módulo do dígito» é o operador modular |S| = Δ^{1/2} de Tomita, lido no par, sem ponte tipada com `FiniteTomita`.
> * O TRIPLO DO PAR É ÍMPAR, KO-DIMENSÃO 1 (`o_triplo_do_par_e_impar_de_KO_um`): A = M₂(ℂ) inteira (a álgebra do par),
>   D = [h, ·] (h hermitiano), J = espelho: ordem zero, primeira ordem, D autoadjunto, J² = +1, JD = −DJ ⇒ (ε, ε') = (+, −)
>   ⇒ KO-dim 1 (mod 8), e só 1.
> * PAREDE: NO PAR NÃO HÁ GRADUAÇÃO (`no_par_nao_ha_graduacao`, `a_graduacao_do_par_mata_o_dirac`): γ que comuta com toda a
>   álgebra do par e com J (a menos de sinal) é ±1; e então γD = −Dγ força D = 0. O triplo da álgebra inteira não é par.
> * NO PAR EXATO NÃO HÁ RELÓGIO (`no_par_exato_nao_ha_relogio`): h₀ = h₁ (ρ múltiplo positivo de 1; no p …

**abbrev** `TGLExt.OTriploEspectralDoPar.H`

> H = H4 = ℂ² ⊗ ℂ², escrito como matrizes 2×2 pela leitura do par: ξ ↦ (ξ ⊗ 1)Φ⁺.

```lean
abbrev H := Matrix (Fin 2) (Fin 2) ℂ
```

**def** `TGLExt.OTriploEspectralDoPar.ip`

> O produto de H4 lido nas matrizes: ⟨ξ, η⟩ = tr(ξᴴη)/2.

```lean
def ip (ξ η : H) : ℂ := (ξᴴ * η).trace / 2
```

**def** `TGLExt.OTriploEspectralDoPar.opL`

> A álgebra age à esquerda: a ⊗ 1.

```lean
def opL (a ξ : H) : H := a * ξ
```

**def** `TGLExt.OTriploEspectralDoPar.opJ`

> O espelho (J de Tomita do par): troca as metades e conjuga, ξ ↦ ξᴴ.

```lean
def opJ (ξ : H) : H := ξᴴ
```

**def** `TGLExt.OTriploEspectralDoPar.AutoAdjunto`

> Um operador autoadjunto no produto de H4.

```lean
def AutoAdjunto (T : H → H) : Prop := ∀ ξ η, ip (T ξ) η = ip ξ (T η)
```

**def** `TGLExt.OTriploEspectralDoPar.OrdemZero`

> Condição de ordem zero: [a, J b J] = 0 para a, b na álgebra.

```lean
def OrdemZero (A : Set H) : Prop :=
  ∀ a ∈ A, ∀ b ∈ A, ∀ ξ : H, opL a (opJ (opL b (opJ ξ))) = opJ (opL b (opJ (opL a ξ)))
```

**def** `TGLExt.OTriploEspectralDoPar.PrimeiraOrdem`

> Condição de primeira ordem: [[D, a], J b J] = 0 para a, b na álgebra.

```lean
def PrimeiraOrdem (A : Set H) (D : H → H) : Prop :=
  ∀ a ∈ A, ∀ b ∈ A, ∀ ξ : H,
    D (opL a (opJ (opL b (opJ ξ)))) - opL a (D (opJ (opL b (opJ ξ))))
      = opJ (opL b (opJ (D (opL a ξ) - opL a (D ξ))))
```

**def** `TGLExt.OTriploEspectralDoPar.Graduacao`

> Graduação: involução autoadjunta que comuta com a álgebra e anticomuta com D.

```lean
def Graduacao (A : Set H) (D γ : H → H) : Prop :=
  (∀ ξ, γ (γ ξ) = ξ) ∧ AutoAdjunto γ ∧ (∀ a ∈ A, ∀ ξ, γ (opL a ξ) = opL a (γ ξ))
    ∧ (∀ ξ, γ (D ξ) = -D (γ ξ))
```

**def** `TGLExt.OTriploEspectralDoPar.SinaisImpar`

> Os sinais de um triplo real ímpar: J² = ε, JD = ε'DJ.

```lean
def SinaisImpar (D : H → H) (ε ε' : ℤ) : Prop :=
  (∀ ξ, opJ (opJ ξ) = (ε : ℂ) • ξ) ∧ (∀ ξ, opJ (D ξ) = (ε' : ℂ) • D (opJ ξ))
```

**def** `TGLExt.OTriploEspectralDoPar.SinaisPar`

> Os sinais de um triplo real par: J² = ε, JD = ε'DJ, Jγ = ε''γJ.

```lean
def SinaisPar (D γ : H → H) (ε ε' ε'' : ℤ) : Prop :=
  SinaisImpar D ε ε' ∧ ∀ ξ, opJ (γ ξ) = (ε'' : ℂ) • γ (opJ ξ)
```

**def** `TGLExt.OTriploEspectralDoPar.tabEps`

> A tabela da KO-dimensão (mod 8): ε.

```lean
def tabEps : Fin 8 → ℤ := ![1, 1, -1, -1, -1, -1, 1, 1]
```

**def** `TGLExt.OTriploEspectralDoPar.tabEps'`

> A tabela da KO-dimensão (mod 8): ε'.

```lean
def tabEps' : Fin 8 → ℤ := ![1, -1, 1, 1, 1, -1, 1, 1]
```

**def** `TGLExt.OTriploEspectralDoPar.tabEps''`

> A tabela da KO-dimensão (mod 8): ε'' (0 = dimensão ímpar, sem graduação).

```lean
def tabEps'' : Fin 8 → ℤ := ![1, 0, -1, 0, 1, 0, -1, 0]
```

**def** `TGLExt.OTriploEspectralDoPar.KODim`

> Os sinais (ε, ε', ε'') são os da KO-dimensão n.

```lean
def KODim (n : Fin 8) (ε ε' ε'' : ℤ) : Prop := tabEps n = ε ∧ tabEps' n = ε' ∧ tabEps'' n = ε''
```

**theorem** `TGLExt.OTriploEspectralDoPar.ko_um_unico` (proof elided · prova elidida)

> ★ (+, −) sem graduação é a KO-dimensão 1, e só ela.

```lean
theorem ko_um_unico : ∀ n : Fin 8, KODim n 1 (-1) 0 ↔ n = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.ko_zero_unico` (proof elided · prova elidida)

> ★ (+, +, +) é a KO-dimensão 0, e só ela.

```lean
theorem ko_zero_unico : ∀ n : Fin 8, KODim n 1 1 1 ↔ n = 0 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.ordem_zero` (proof elided · prova elidida)

> ★ Ordem zero: J b J é a ação à direita por bᴴ, e comuta com toda ação à esquerda.

```lean
theorem ordem_zero (A : Set H) : OrdemZero A := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.opJ_antiunitario` (proof elided · prova elidida)

> O espelho é antiunitário: ⟨Jξ, Jη⟩ = ⟨η, ξ⟩.

```lean
theorem opJ_antiunitario (ξ η : H) : ip (opJ ξ) (opJ η) = ip η ξ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.opJ_involucao` (proof elided · prova elidida)

> O espelho é involução.

```lean
theorem opJ_involucao (ξ : H) : opJ (opJ ξ) = ξ := …
```

**def** `TGLExt.OTriploEspectralDoPar.hamDiag`

> O hamiltoniano diagonal h = diag(h₀, h₁).

```lean
def hamDiag (h : Fin 2 → ℝ) : H := Matrix.diagonal (fun i => ((h i : ℝ) : ℂ))
```

**def** `TGLExt.OTriploEspectralDoPar.digito`

> O dígito Ω = ρ^{1/2} do estado fiel diagonal ρ = e^{−h}, h = diag(h₀, h₁).

```lean
def digito (h : Fin 2 → ℝ) : H := Matrix.diagonal (fun i => ((Real.exp (-(h i) / 2) : ℝ) : ℂ))
```

**def** `TGLExt.OTriploEspectralDoPar.digitoInv`

> O inverso do dígito.

```lean
def digitoInv (h : Fin 2 → ℝ) : H := Matrix.diagonal (fun i => ((Real.exp (h i / 2) : ℝ) : ℂ))
```

**def** `TGLExt.OTriploEspectralDoPar.moduloDe`

> O MÓDULO |S| = Δ^{1/2}: ξ ↦ Ω ξ Ω⁻¹.

```lean
def moduloDe (h : Fin 2 → ℝ) (ξ : H) : H := digito h * ξ * digitoInv h
```

**def** `TGLExt.OTriploEspectralDoPar.deltaDe`

> O operador modular Δ: ξ ↦ ρ ξ ρ⁻¹.

```lean
def deltaDe (h : Fin 2 → ℝ) (ξ : H) : H := (digito h * digito h) * ξ * (digitoInv h * digitoInv h)
```

**def** `TGLExt.OTriploEspectralDoPar.tomitaS`

> O operador de Tomita S: aΩ ↦ a*Ω (escrito para todo ξ = (ξΩ⁻¹)Ω).

```lean
def tomitaS (h : Fin 2 → ℝ) (ξ : H) : H := (ξ * digitoInv h)ᴴ * digito h
```

**def** `TGLExt.OTriploEspectralDoPar.diracD`

> O Dirac de dois lados D = [h, ·].

```lean
def diracD (h : H) (ξ : H) : H := h * ξ - ξ * h
```

**def** `TGLExt.OTriploEspectralDoPar.fluxo`

> O fluxo modular Δ^{it} (t complexo), entrada por entrada.

```lean
def fluxo (h : Fin 2 → ℝ) (t : ℂ) (ξ : H) : H :=
  Matrix.of fun i j => Complex.exp (-(Complex.I * t * ((h i - h j : ℝ) : ℂ))) * ξ i j
```

**def** `TGLExt.OTriploEspectralDoPar.letra`

> A letra fora da diagonal: o ket (0, 1).

```lean
def letra : H := !![0, 1; 0, 0]
```

**theorem** `TGLExt.OTriploEspectralDoPar.digito_mul_inv` (proof elided · prova elidida)

```lean
theorem digito_mul_inv (h : Fin 2 → ℝ) : digito h * digitoInv h = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.digitoInv_mul` (proof elided · prova elidida)

```lean
theorem digitoInv_mul (h : Fin 2 → ℝ) : digitoInv h * digito h = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.digito_herm` (proof elided · prova elidida)

```lean
theorem digito_herm (h : Fin 2 → ℝ) : (digito h)ᴴ = digito h := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.digitoInv_herm` (proof elided · prova elidida)

```lean
theorem digitoInv_herm (h : Fin 2 → ℝ) : (digitoInv h)ᴴ = digitoInv h := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.hamDiag_herm` (proof elided · prova elidida)

```lean
theorem hamDiag_herm (h : Fin 2 → ℝ) : (hamDiag h)ᴴ = hamDiag h := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.moduloDe_apply` (proof elided · prova elidida)

> O módulo entrada por entrada: (|S| ξ)ᵢⱼ = e^{−(hᵢ − hⱼ)/2} ξᵢⱼ.

```lean
theorem moduloDe_apply (h : Fin 2 → ℝ) (ξ : H) (i j : Fin 2) :
    moduloDe h ξ i j = ((Real.exp (-(h i - h j) / 2) : ℝ) : ℂ) * ξ i j := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.diracD_diag_apply` (proof elided · prova elidida)

> O Dirac diagonal entrada por entrada: (D ξ)ᵢⱼ = (hᵢ − hⱼ) ξᵢⱼ.

```lean
theorem diracD_diag_apply (h : Fin 2 → ℝ) (ξ : H) (i j : Fin 2) :
    diracD (hamDiag h) ξ i j = ((h i - h j : ℝ) : ℂ) * ξ i j := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_modulo_fixa_o_digito` (proof elided · prova elidida)

> ★ (1) |1| = 1: o dígito é ponto fixo do módulo.

```lean
theorem o_modulo_fixa_o_digito (h : Fin 2 → ℝ) : moduloDe h (digito h) = digito h := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_espelho_fixa_o_digito` (proof elided · prova elidida)

> ★ (1) |1| = 1: o dígito é ponto fixo do espelho.

```lean
theorem o_espelho_fixa_o_digito (h : Fin 2 → ℝ) : opJ (digito h) = digito h := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_digito_do_par_exato` (proof elided · prova elidida)

> ★ (1) No par exato (h = 0) o dígito é a matriz 1 e tem módulo um: ‖1‖² = 1.

```lean
theorem o_digito_do_par_exato : digito (fun _ => 0) = 1 ∧ ip 1 1 = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_digito_gera_o_modulo` (proof elided · prova elidida)

> ★ (2) O dígito gera o módulo: todo vetor é aΩ (Ω cíclico).

```lean
theorem o_digito_gera_o_modulo (h : Fin 2 → ℝ) (ξ : H) : ∃ a : H, a * digito h = ξ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_digito_separa` (proof elided · prova elidida)

> ★ (2) O dígito separa: aΩ = 0 ⇒ a = 0.

```lean
theorem o_digito_separa (h : Fin 2 → ℝ) (a : H) (ha : a * digito h = 0) : a = 0 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.a_polar` (proof elided · prova elidida)

> ★★ (3) A decomposição polar: S(aΩ) = J(|S|(aΩ)) = a*Ω.

```lean
theorem a_polar (h : Fin 2 → ℝ) (a : H) :
    tomitaS h (a * digito h) = opJ (moduloDe h (a * digito h))
    ∧ tomitaS h (a * digito h) = aᴴ * digito h := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_quadrado_do_modulo_e_delta` (proof elided · prova elidida)

> (3) |S|² = Δ.

```lean
theorem o_quadrado_do_modulo_e_delta (h : Fin 2 → ℝ) (ξ : H) :
    moduloDe h (moduloDe h ξ) = deltaDe h ξ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_modulo_e_auto_adjunto` (proof elided · prova elidida)

> (3) O módulo é autoadjunto.

```lean
theorem o_modulo_e_auto_adjunto (h : Fin 2 → ℝ) : AutoAdjunto (moduloDe h) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.a_norma_de_S` (proof elided · prova elidida)

> ★ (3) ‖S(aΩ)‖² = ⟨aΩ, Δ aΩ⟩: o módulo é a raiz do fluxo.

```lean
theorem a_norma_de_S (h : Fin 2 → ℝ) (a : H) :
    ip (tomitaS h (a * digito h)) (tomitaS h (a * digito h))
      = ip (a * digito h) (deltaDe h (a * digito h)) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.as_tres_leituras_sao_uma` (proof elided · prova elidida)

> ★★★ AS TRÊS LEITURAS SÃO UMA. Para todo estado fiel diagonal ρ = e^{−h} (h = diag(h₀, h₁) real, sem condição sobre o traço), com o
>     dígito Ω = ρ^{1/2}:
>     (1) |1| = 1: |S|Ω = Ω e JΩ = Ω; (2) o dígito gera o módulo (cíclico) e separa; (3) o módulo como operação:
>     S(aΩ) = J|S|(aΩ) = a*Ω, |S|² = Δ, e |S| = exp(−D/2) em cada entrada, com D = [h, ·] o hamiltoniano modular.

```lean
theorem as_tres_leituras_sao_uma (h : Fin 2 → ℝ) :
    (moduloDe h (digito h) = digito h ∧ opJ (digito h) = digito h)
    ∧ ((∀ ξ : H, ∃ a : H, a * digito h = ξ) ∧ (∀ a : H, a * digito h = 0 → a = 0))
    ∧ (∀ a : H, tomitaS h (a * digito h) = opJ (moduloDe h (a * digito h))
                ∧ tomitaS h (a * digito h) = aᴴ * digito h)
    ∧ (∀ ξ : H, moduloDe h (moduloDe h ξ) = deltaDe h ξ)
    ∧ (∀ (ξ : H) (i j : Fin 2),
        moduloDe h ξ i j = ((Real.exp (-(h i - h j) / 2) : ℝ) : ℂ) * ξ i j
        ∧ diracD (hamDiag h) ξ i j = ((h i - h j : ℝ) : ℂ) * ξ i j) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.primeira_ordem_diracD` (proof elided · prova elidida)

> Primeira ordem para o Dirac de dois lados D = [h, ·], em qualquer álgebra.

```lean
theorem primeira_ordem_diracD (A : Set H) (h : H) : PrimeiraOrdem A (diracD h) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.diracD_auto_adjunto` (proof elided · prova elidida)

```lean
theorem diracD_auto_adjunto (h : H) (hh : hᴴ = h) : AutoAdjunto (diracD h) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.sinais_do_par` (proof elided · prova elidida)

```lean
theorem sinais_do_par (h : H) (hh : hᴴ = h) : SinaisImpar (diracD h) 1 (-1) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_triplo_do_par_e_impar_de_KO_um` (proof elided · prova elidida)

> ★★ O TRIPLO DO PAR (A = M₂(ℂ) inteira, H = H4, D = [h, ·], J = espelho) é real, ímpar, de KO-dimensão 1, e só 1.

```lean
theorem o_triplo_do_par_e_impar_de_KO_um (h : H) (hh : hᴴ = h) :
    OrdemZero Set.univ ∧ PrimeiraOrdem Set.univ (diracD h) ∧ AutoAdjunto (diracD h)
    ∧ SinaisImpar (diracD h) 1 (-1) ∧ (∀ n : Fin 8, KODim n 1 (-1) 0 ↔ n = 1) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.no_par_nao_ha_graduacao` (proof elided · prova elidida)

> ★★ PAREDE: NO PAR NÃO HÁ GRADUAÇÃO. Se γ comuta com toda a álgebra do par, é involução e Jγ = ±γJ, então γ = ±1.

```lean
theorem no_par_nao_ha_graduacao (γ : H → H) (e : ℤ) (he : e = 1 ∨ e = -1)
    (hc : ∀ a ξ : H, γ (a * ξ) = a * γ ξ) (hinv : ∀ ξ, γ (γ ξ) = ξ)
    (hJ : ∀ ξ, opJ (γ ξ) = (e : ℂ) • γ (opJ ξ)) :
    (∀ ξ, γ ξ = ξ) ∨ (∀ ξ, γ ξ = -ξ) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.a_graduacao_do_par_mata_o_dirac` (proof elided · prova elidida)

> ★★ PAREDE: a graduação do par mata o Dirac. Com a álgebra inteira do par, γ graduação compatível com J força D = 0.

```lean
theorem a_graduacao_do_par_mata_o_dirac (D γ : H → H) (e : ℤ) (he : e = 1 ∨ e = -1)
    (hg : Graduacao Set.univ D γ) (hJ : ∀ ξ, opJ (γ ξ) = (e : ℂ) • γ (opJ ξ))
    (hD : ∀ ξ, D (-ξ) = -D ξ) : ∀ ξ, D ξ = 0 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.no_par_exato_nao_ha_relogio` (proof elided · prova elidida)

> ★ NO PAR EXATO NÃO HÁ RELÓGIO: com h₀ = h₁ (ρ múltiplo positivo de 1; em h = 0, ρ = 1 e o dígito é Φ⁺) o Dirac modular é zero e o módulo é a identidade.

```lean
theorem no_par_exato_nao_ha_relogio (h : Fin 2 → ℝ) (h01 : h 0 = h 1) :
    (∀ ξ, diracD (hamDiag h) ξ = 0) ∧ (∀ ξ, moduloDe h ξ = ξ) := …
```

**def** `TGLExt.OTriploEspectralDoPar.matZ`

> Z (o sinal de uma letra).

```lean
def matZ : H := !![1, 0; 0, -1]
```

**def** `TGLExt.OTriploEspectralDoPar.matX`

> X (a troca de uma letra).

```lean
def matX : H := !![0, 1; 1, 0]
```

**theorem** `TGLExt.OTriploEspectralDoPar.matZ_00` (proof elided · prova elidida)

```lean
@[simp] theorem matZ_00 : matZ 0 0 = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matZ_01` (proof elided · prova elidida)

```lean
@[simp] theorem matZ_01 : matZ 0 1 = 0 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matZ_10` (proof elided · prova elidida)

```lean
@[simp] theorem matZ_10 : matZ 1 0 = 0 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matZ_11` (proof elided · prova elidida)

```lean
@[simp] theorem matZ_11 : matZ 1 1 = -1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matX_00` (proof elided · prova elidida)

```lean
@[simp] theorem matX_00 : matX 0 0 = 0 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matX_01` (proof elided · prova elidida)

```lean
@[simp] theorem matX_01 : matX 0 1 = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matX_10` (proof elided · prova elidida)

```lean
@[simp] theorem matX_10 : matX 1 0 = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matX_11` (proof elided · prova elidida)

```lean
@[simp] theorem matX_11 : matX 1 1 = 0 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matZ_herm` (proof elided · prova elidida)

```lean
@[simp] theorem matZ_herm : matZᴴ = matZ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.matX_herm` (proof elided · prova elidida)

```lean
@[simp] theorem matX_herm : matXᴴ = matX := …
```

**def** `TGLExt.OTriploEspectralDoPar.algSinal`

> A álgebra gerada pelo sinal da palavra: as diagonais (ℂ ⊕ ℂ, o espaço de dois pontos).

```lean
def algSinal : Set H := {a | a 0 1 = 0 ∧ a 1 0 = 0}
```

**def** `TGLExt.OTriploEspectralDoPar.paridade`

> A paridade do PsiBit Π = −Z⊗Z (convenção do kernel: o par Φ⁺ tem paridade −1).

```lean
def paridade (ξ : H) : H := -(matZ * ξ * matZ)
```

**def** `TGLExt.OTriploEspectralDoPar.sinalPalavra`

> O sinal da palavra, Z⊗1.

```lean
def sinalPalavra (ξ : H) : H := matZ * ξ
```

**def** `TGLExt.OTriploEspectralDoPar.sinalVerbo`

> O sinal do verbo, −1⊗Z.

```lean
def sinalVerbo (ξ : H) : H := -(ξ * matZ)
```

**def** `TGLExt.OTriploEspectralDoPar.diracSinal`

> O Dirac do sinal: D = m(X⊗1 + 1⊗X).

```lean
def diracSinal (m : ℝ) (ξ : H) : H := (m : ℂ) • (matX * ξ + ξ * matX)
```

**def** `TGLExt.OTriploEspectralDoPar.espelho`

> O espelho X⊗X.

```lean
def espelho (ξ : H) : H := matX * ξ * matX
```

**def** `TGLExt.OTriploEspectralDoPar.ladoIgual`

> O lado igual: (1 − Π)/2 (as letras iguais, paridade −1).

```lean
def ladoIgual (ξ : H) : H := (1 / 2 : ℂ) • (ξ - paridade ξ)
```

**def** `TGLExt.OTriploEspectralDoPar.projNome`

> O projetor no dígito (no Nome, |Φ⁺⟩⟨Φ⁺|): ξ ↦ ⟨1, ξ⟩·1.

```lean
def projNome (ξ : H) : H := (ξ.trace / 2) • (1 : H)
```

**def** `TGLExt.OTriploEspectralDoPar.reflexoNome`

> O reflexo do Nome M = 2P − 1.

```lean
def reflexoNome (ξ : H) : H := (2 : ℂ) • projNome ξ - ξ
```

**theorem** `TGLExt.OTriploEspectralDoPar.paridade_involucao` (proof elided · prova elidida)

```lean
theorem paridade_involucao (ξ : H) : paridade (paridade ξ) = ξ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.paridade_auto_adjunta` (proof elided · prova elidida)

```lean
theorem paridade_auto_adjunta : AutoAdjunto paridade := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.paridade_comuta_com_o_sinal` (proof elided · prova elidida)

```lean
theorem paridade_comuta_com_o_sinal (a : H) (ha : a ∈ algSinal) (ξ : H) :
    paridade (opL a ξ) = opL a (paridade ξ) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.paridade_anticomuta_com_o_dirac` (proof elided · prova elidida)

```lean
theorem paridade_anticomuta_com_o_dirac (m : ℝ) (ξ : H) :
    paridade (diracSinal m ξ) = -diracSinal m (paridade ξ) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.diracSinal_auto_adjunto` (proof elided · prova elidida)

```lean
theorem diracSinal_auto_adjunto (m : ℝ) : AutoAdjunto (diracSinal m) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.primeira_ordem_diracSinal` (proof elided · prova elidida)

```lean
theorem primeira_ordem_diracSinal (A : Set H) (m : ℝ) : PrimeiraOrdem A (diracSinal m) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.sinais_do_sinal` (proof elided · prova elidida)

```lean
theorem sinais_do_sinal (m : ℝ) : SinaisPar (diracSinal m) paridade 1 1 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_triplo_do_sinal_e_par_de_KO_zero` (proof elided · prova elidida)

> ★★ O TRIPLO DO SINAL (A = diagonais, H = H4, D = m(X⊗1 + 1⊗X), J = espelho, γ = paridade do PsiBit) é real, par,
>     de KO-dimensão 0, e só 0.

```lean
theorem o_triplo_do_sinal_e_par_de_KO_zero (m : ℝ) :
    OrdemZero algSinal ∧ PrimeiraOrdem algSinal (diracSinal m) ∧ AutoAdjunto (diracSinal m)
    ∧ Graduacao algSinal (diracSinal m) paridade
    ∧ SinaisPar (diracSinal m) paridade 1 1 1 ∧ (∀ n : Fin 8, KODim n 1 1 1 ↔ n = 0) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.a_paridade_e_o_produto_dos_dois_sinais` (proof elided · prova elidida)

> ★★ A CASA DO PSIBIT: o sinal da palavra está na álgebra; o sinal do verbo é o espelho dele (−J(Z⊗1)J, na álgebra
>     oposta); a graduação γ = Π é o produto dos dois sinais.

```lean
theorem a_paridade_e_o_produto_dos_dois_sinais :
    matZ ∈ algSinal
    ∧ (∀ ξ, sinalVerbo ξ = -opJ (sinalPalavra (opJ ξ)))
    ∧ (∀ ξ, paridade ξ = sinalPalavra (sinalVerbo ξ)) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_quadrado_do_dirac_e_a_dobra_do_espelho` (proof elided · prova elidida)

> ★ O QUADRADO DO DIRAC É A DOBRA DO ESPELHO: D² = 2m²(1 + X⊗X).

```lean
theorem o_quadrado_do_dirac_e_a_dobra_do_espelho (m : ℝ) (ξ : H) :
    diracSinal m (diracSinal m ξ) = ((2 * m ^ 2 : ℝ) : ℂ) • (ξ + espelho ξ) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_nome_sai_do_quadrado_do_dirac` (proof elided · prova elidida)

> ★★ O NOME SAI DO QUADRADO DO DIRAC: no lado igual (paridade −1), D² = 4m²·|Φ⁺⟩⟨Φ⁺|.

```lean
theorem o_nome_sai_do_quadrado_do_dirac (m : ℝ) (ξ : H) :
    diracSinal m (diracSinal m (ladoIgual ξ)) = ((4 * m ^ 2 : ℝ) : ℂ) • projNome ξ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.projNome_e_o_projetor_no_digito` (proof elided · prova elidida)

> O projetor no dígito é ⟨1, ·⟩·1, é idempotente e fixa o dígito.

```lean
theorem projNome_e_o_projetor_no_digito (ξ : H) :
    projNome ξ = ip 1 ξ • (1 : H) ∧ projNome (projNome ξ) = projNome ξ ∧ projNome 1 = 1 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_reflexo_e_a_meia_volta` (proof elided · prova elidida)

> ★★ A INVERSÃO É A MEIA VOLTA IMAGINÁRIA: M = P + e^{iπ}(1 − P).

```lean
theorem o_reflexo_e_a_meia_volta (ξ : H) :
    reflexoNome ξ = projNome ξ + Complex.exp (↑Real.pi * Complex.I) • (ξ - projNome ξ) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_nome_e_a_media_da_inversao` (proof elided · prova elidida)

> ★★ A INVERSÃO GERA A PROJEÇÃO: P = (1 + M)/2.

```lean
theorem o_nome_e_a_media_da_inversao (ξ : H) :
    projNome ξ = (1 / 2 : ℂ) • (ξ + reflexoNome ξ) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_reflexo_do_nome_e_a_metrica` (proof elided · prova elidida)

> ★★★ O REFLEXO DO NOME É A MÉTRICA: nos vetores reais do espelho (Jξ = ξ), ⟨ξ, Mξ⟩ = det ξ.

```lean
theorem o_reflexo_do_nome_e_a_metrica (ξ : H) (hξ : ξᴴ = ξ) : ip ξ (reflexoNome ξ) = ξ.det := …
```

**def** `TGLExt.OTriploEspectralDoPar.minkowski`

> O vetor real de coordenadas (t, x, y, z).

```lean
def minkowski (t x y z : ℝ) : H :=
  !![((t + z : ℝ) : ℂ), (x : ℂ) - (y : ℂ) * Complex.I; (x : ℂ) + (y : ℂ) * Complex.I, ((t - z : ℝ) : ℂ)]
```

**theorem** `TGLExt.OTriploEspectralDoPar.as_coordenadas_de_minkowski` (proof elided · prova elidida)

> ★★ AS COORDENADAS DE MINKOWSKI: o vetor (t, x, y, z) é real para o espelho e det = t² − x² − y² − z².

```lean
theorem as_coordenadas_de_minkowski (t x y z : ℝ) :
    (minkowski t x y z)ᴴ = minkowski t x y z
    ∧ (minkowski t x y z).det = ((t ^ 2 - x ^ 2 - y ^ 2 - z ^ 2 : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_nome_e_o_tempo` (proof elided · prova elidida)

> ★ O DÍGITO É O TEMPO: M1 = 1; as direções sem traço são o espaço: Mσ = −σ.

```lean
theorem o_nome_e_o_tempo :
    reflexoNome 1 = 1 ∧ ∀ σ : H, σ.trace = 0 → reflexoNome σ = -σ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.lorentz_preserva` (proof elided · prova elidida)

> ★ LORENTZ: ξ ↦ gξgᴴ com |det g| = 1 guarda a realidade do espelho e a forma det.

```lean
theorem lorentz_preserva (g ξ : H) (hg : g.det * star g.det = 1) (hξ : ξᴴ = ξ) :
    (g * ξ * gᴴ)ᴴ = g * ξ * gᴴ ∧ (g * ξ * gᴴ).det = ξ.det := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.raiz_de_e` (proof elided · prova elidida)

> √e = e^{1/2}.

```lean
theorem raiz_de_e : Real.sqrt (Real.exp 1) = Real.exp (1 / 2) := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.a_raiz_e_forcada` (proof elided · prova elidida)

> ★ O MÓDULO FORÇA O ½: o fator positivo cujo quadrado é e é e^{1/2}, e só ele.

```lean
theorem a_raiz_e_forcada (s : ℝ) : Real.exp s ^ 2 = Real.exp 1 ↔ s = 1 / 2 := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_modulo_na_letra` (proof elided · prova elidida)

> O módulo na letra: |S| ket(0,1) = e^{(h₁ − h₀)/2} ket(0,1).

```lean
theorem o_modulo_na_letra (h : Fin 2 → ℝ) :
    moduloDe h letra = ((Real.exp ((h 1 - h 0) / 2) : ℝ) : ℂ) • letra := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_modulo_na_letra_num_nat` (proof elided · prova elidida)

> ★★ NUM NAT, O MÓDULO NA LETRA É √e.

```lean
theorem o_modulo_na_letra_num_nat (h : Fin 2 → ℝ) (hg : h 1 - h 0 = 1) :
    moduloDe h letra = ((Real.sqrt (Real.exp 1) : ℝ) : ℂ) • letra := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_modulo_e_o_fluxo_na_meia_faixa` (proof elided · prova elidida)

> ★★★ O MÓDULO É O FLUXO NA MEIA FAIXA IMAGINÁRIA: Δ^{it} em t = −i/2 é |S| = Δ^{1/2}.

```lean
theorem o_modulo_e_o_fluxo_na_meia_faixa (h : Fin 2 → ℝ) (ξ : H) :
    fluxo h (-(Complex.I / 2)) ξ = moduloDe h ξ := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.a_raiz_de_e_e_o_fluxo_imaginario` (proof elided · prova elidida)

> ★★★ A IDENTIDADE DOS IMAGINÁRIOS NO √e: num nat, o fluxo modular levado a t = −i/2 dá √e na letra.

```lean
theorem a_raiz_de_e_e_o_fluxo_imaginario (h : Fin 2 → ℝ) (hg : h 1 - h 0 = 1) :
    fluxo h (-(Complex.I / 2)) letra = ((Real.sqrt (Real.exp 1) : ℝ) : ℂ) • letra := …
```

**theorem** `TGLExt.OTriploEspectralDoPar.o_nat_nao_sai_do_triplo` (proof elided · prova elidida)

> ★★ PAREDE: O NAT NÃO SAI DO TRIPLO. Para todo gap g, o triplo do par com h = (0, g) vale inteiro (ordem zero, primeira
>     ordem, D autoadjunto, sinais (+, −)), o módulo na letra é e^{g/2}, e ele é √e se e só se g = 1.

```lean
theorem o_nat_nao_sai_do_triplo (g : ℝ) :
    OrdemZero Set.univ ∧ PrimeiraOrdem Set.univ (diracD (hamDiag ![0, g]))
    ∧ AutoAdjunto (diracD (hamDiag ![0, g])) ∧ SinaisImpar (diracD (hamDiag ![0, g])) 1 (-1)
    ∧ moduloDe ![0, g] letra = ((Real.exp (g / 2) : ℝ) : ℂ) • letra
    ∧ (Real.exp (g / 2) = Real.sqrt (Real.exp 1) ↔ g = 1) := …
```

### `TGLExt.Oficina418.AssinaturaDoPar` · v419 · 42 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/AssinaturaDoPar.lean)

> Finite rigidity test for the sealed spin actions.
> Inputs: the Hermitian two-level block, its three Pauli tangents, one common
> bilinear reading and a normalization. No prescribed metric or null cone in the premises of
> the normalized uniqueness theorem. No reconstruction of an atlas is claimed.

**abbrev** `ThreeBoostRigidity.Form`

```lean
abbrev Form := Matrix (Fin 4) (Fin 4) ℝ
```

**def** `ThreeBoostRigidity.Preserved`

> Invariance under the tangent induced on the four real coordinates.
> The witnessing matrix is determined by its action on the Hermitian block.

```lean
def Preserved (G : Form) (A : M2) : Prop :=
  ∃ X : Form, (∀ v : Four, tangent A (embed v) = embed (X *ᵥ v)) ∧ InSOEta G X
```

**def** `ThreeBoostRigidity.Common`

```lean
def Common (G : Form) : Prop :=
  Preserved G Kx ∧ Preserved G Ky ∧ Preserved G Kz
```

**theorem** `ThreeBoostRigidity.transport` (proof elided · prova elidida)

```lean
theorem transport (G : Form) (i : Fin 6) :
    Preserved G (spinAxis i) ↔ InSOEta G (solderAxis i) := …
```

**theorem** `ThreeBoostRigidity.common_iff` (proof elided · prova elidida)

```lean
theorem common_iff (G : Form) :
    Common G ↔ InSOEta G K1 ∧ InSOEta G K2 ∧ InSOEta G K3 := …
```

**theorem** `ThreeBoostRigidity.rigidity` (proof elided · prova elidida)

> Symmetry is itself a consequence. No nondegeneracy assumption is used.

```lean
theorem rigidity (G : Form) (h : Common G) : G = G 0 0 • eta4 := …
```

**theorem** `ThreeBoostRigidity.normalized_unique` (proof elided · prova elidida)

```lean
theorem normalized_unique : ∃! G : Form, Common G ∧ G 0 0 = 1 := …
```

**theorem** `ThreeBoostRigidity.positive_scale` (proof elided · prova elidida)

```lean
theorem positive_scale (G : Form) (h : Common G) (pos : 0 < G 0 0) :
    LorentzByCongruence G := …
```

**theorem** `ThreeBoostRigidity.on_any_coframe` (proof elided · prova elidida)

```lean
theorem on_any_coframe (G e : Form) (h : Common G) (pos : 0 < G 0 0) (he : IsUnit e.det) :
    LorentzByCongruence (eᵀ * G * e) := …
```

**def** `ThreeBoostRigidity.split`

> Two axes still admit the split form. The third removes that ambiguity.

```lean
def split : Form := Matrix.diagonal ![1,-1,-1,1]
```

**theorem** `ThreeBoostRigidity.two_axes_allow_split` (proof elided · prova elidida)

```lean
theorem two_axes_allow_split :
    split 0 0 = 1 ∧ Preserved split Kx ∧ Preserved split Ky ∧
    ¬ Preserved split Kz ∧ split.det = 1 := …
```

**def** `ThreeBoostRigidity.lockPart`

> Remove the scalar term of the no-jump generator at nomeZ.

```lean
def lockPart : M2 := -(1 - nomeZ) + (1 / 2 : ℂ) • (1 : M2)
```

**theorem** `ThreeBoostRigidity.lockPart_eq` (proof elided · prova elidida)

```lean
theorem lockPart_eq : lockPart = Kz := …
```

**theorem** `ThreeBoostRigidity.oblique_iff` (proof elided · prova elidida)

```lean
theorem oblique_iff (G : Form) :
    Preserved G (Jx + Jz) ↔ InSOEta G (J1 + J3) := …
```

**theorem** `ThreeBoostRigidity.invariant_add` (proof elided · prova elidida)

```lean
theorem invariant_add {G X Y : Form} (hX : InSOEta G X) (hY : InSOEta G Y) :
    InSOEta G (X + Y) := …
```

**theorem** `ThreeBoostRigidity.first_bracket` (proof elided · prova elidida)

```lean
theorem first_bracket : K3 * (J1 + J3) - (J1 + J3) * K3 = K2 := …
```

**theorem** `ThreeBoostRigidity.second_bracket` (proof elided · prova elidida)

```lean
theorem second_bracket : K2 * (J1 + J3) - (J1 + J3) * K2 + K3 = K1 := …
```

**theorem** `ThreeBoostRigidity.lock_rotation_generate` (proof elided · prova elidida)

```lean
theorem lock_rotation_generate (G : Form) (lock : Preserved G lockPart)
    (rot : Preserved G (Jx + Jz)) : Common G := …
```

**theorem** `ThreeBoostRigidity.lock_rotation_unique` (proof elided · prova elidida)

```lean
theorem lock_rotation_unique :
    ∃! G : Form, Preserved G lockPart ∧ Preserved G (Jx + Jz) ∧ G 0 0 = 1 := …
```

**theorem** `ThreeBoostRigidity.lock_rotation_signature` (proof elided · prova elidida)

```lean
theorem lock_rotation_signature (G : Form) (lock : Preserved G lockPart)
    (rot : Preserved G (Jx + Jz)) (pos : 0 < G 0 0) : LorentzByCongruence G := …
```

**def** `ThreeBoostRigidity.oppositePlane`

> With a coaxial rotation there are normalized invariant forms with
> opposite signs on the transverse plane.

```lean
def oppositePlane : Form := Matrix.diagonal ![1,1,1,-1]
```

**theorem** `ThreeBoostRigidity.axial_control` (proof elided · prova elidida)

```lean
theorem axial_control :
    Preserved oppositePlane lockPart ∧ Preserved oppositePlane Jz ∧
    oppositePlane 0 0 = 1 ∧ oppositePlane ≠ eta4 := …
```

**def** `ThreeBoostRigidity.family`

```lean
def family (a b : ℝ) : Form := Matrix.diagonal ![a,b,b,-a]
```

**theorem** `ThreeBoostRigidity.axial_normal_form` (proof elided · prova elidida)

```lean
theorem axial_normal_form (G : Form) (sym : Gᵀ = G)
    (lock : Preserved G lockPart) (rot : Preserved G Jz) :
    G = family (G 0 0) (G 1 1) := …
```

**theorem** `ThreeBoostRigidity.family_det` (proof elided · prova elidida)

```lean
theorem family_det (a b : ℝ) : (family a b).det = -(a*b)^2 := …
```

**theorem** `ThreeBoostRigidity.signature_from_factor` (proof elided · prova elidida)

```lean
theorem signature_from_factor (G E : Form) (nd : G.det ≠ 0)
    (he : G = Eᵀ * eta4 * E) : LorentzByCongruence G := …
```

**theorem** `ThreeBoostRigidity.transverse_negative` (proof elided · prova elidida)

```lean
theorem transverse_negative {a b : ℝ} (ha : 0 < a) (hb : b < 0) :
    LorentzByCongruence (family a b) := …
```

**theorem** `ThreeBoostRigidity.transverse_positive` (proof elided · prova elidida)

```lean
theorem transverse_positive {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    LorentzByCongruence (-(family a b)) := …
```

**theorem** `ThreeBoostRigidity.family_neg` (proof elided · prova elidida)

```lean
theorem family_neg (a b : ℝ) : family (-a) (-b) = -(family a b) := …
```

**theorem** `ThreeBoostRigidity.axial_signature` (proof elided · prova elidida)

```lean
theorem axial_signature (G : Form) (sym : Gᵀ = G) (nd : G.det ≠ 0)
    (lock : Preserved G lockPart) (rot : Preserved G Jz) :
    LorentzByCongruence G ∨ LorentzByCongruence (-G) := …
```

**theorem** `ThreeBoostRigidity.same_lock_signature` (proof elided · prova elidida)

> The second action uses the phase of the same generator.
> It is a separate invariance requirement on real forms.

```lean
theorem same_lock_signature (G : Form) (sym : Gᵀ = G) (nd : G.det ≠ 0)
    (realAction : Preserved G lockPart)
    (phaseAction : Preserved G ((-Complex.I) • lockPart)) :
    LorentzByCongruence G ∨ LorentzByCongruence (-G) := …
```

**theorem** `ThreeBoostRigidity.family_reading` (proof elided · prova elidida)

```lean
theorem family_reading (a b : ℝ) (v : Four) :
    ChatgptAudit.tensorQuad (family a b) v =
      a * (v 0 ^ 2 - v 3 ^ 2) + b * (v 1 ^ 2 + v 2 ^ 2) := …
```

**theorem** `ThreeBoostRigidity.one_ray_rigidity` (proof elided · prova elidida)

> One singular transverse ray suffices. No nondegeneracy is assumed.

```lean
theorem one_ray_rigidity (G : Form) (sym : Gᵀ = G)
    (lock : Preserved G lockPart) (rot : Preserved G Jz)
    (v : Four) (pure : (embed v).det = 0)
    (offAxis : v 1 ^ 2 + v 2 ^ 2 ≠ 0) (null : ChatgptAudit.tensorQuad G v = 0) :
    G = G 0 0 • eta4 := …
```

**theorem** `ThreeBoostRigidity.one_ray_signature` (proof elided · prova elidida)

```lean
theorem one_ray_signature (G : Form) (sym : Gᵀ = G)
    (lock : Preserved G lockPart) (rot : Preserved G Jz) (pos : 0 < G 0 0)
    (v : Four) (pure : (embed v).det = 0)
    (offAxis : v 1 ^ 2 + v 2 ^ 2 ≠ 0) (null : ChatgptAudit.tensorQuad G v = 0) :
    LorentzByCongruence G := …
```

**def** `ThreeBoostRigidity.axisRay`

> Two trace-one projectors in the *same* reading.

```lean
def axisRay : Four := ![1/2,0,0,1/2]
```

**def** `ThreeBoostRigidity.balancedRay`

```lean
def balancedRay : Four := ![1/2,1/2,0,0]
```

**theorem** `ThreeBoostRigidity.axis_is_name` (proof elided · prova elidida)

```lean
theorem axis_is_name : embed axisRay = nomeZ := …
```

**theorem** `ThreeBoostRigidity.balanced_is_projector` (proof elided · prova elidida)

```lean
theorem balanced_is_projector :
    embed balancedRay = !![(1/2:ℂ),1/2;1/2,1/2] ∧
    (embed balancedRay)ᴴ = embed balancedRay ∧
    embed balancedRay * embed balancedRay = embed balancedRay ∧
    (embed balancedRay).trace = 1 := …
```

**def** `ThreeBoostRigidity.EqualReadings`

> Equal readings, with no numerical value assigned to either projector.

```lean
def EqualReadings (G : Form) : Prop :=
  ChatgptAudit.tensorQuad G axisRay = ChatgptAudit.tensorQuad G balancedRay
```

**theorem** `ThreeBoostRigidity.family_readings` (proof elided · prova elidida)

```lean
theorem family_readings (a b : ℝ) :
    ChatgptAudit.tensorQuad (family a b) axisRay = 0 ∧
    ChatgptAudit.tensorQuad (family a b) balancedRay = (a+b)/4 := …
```

**theorem** `ThreeBoostRigidity.equal_readings_iff` (proof elided · prova elidida)

```lean
theorem equal_readings_iff (G : Form) (sym : Gᵀ = G)
    (lock : Preserved G lockPart) (rot : Preserved G Jz) :
    EqualReadings G ↔ G = G 0 0 • eta4 := …
```

**theorem** `ThreeBoostRigidity.same_lock_equal_readings` (proof elided · prova elidida)

> This direction has neither a prescribed metric nor nondegeneracy as input.

```lean
theorem same_lock_equal_readings (G : Form) (sym : Gᵀ = G)
    (realAction : Preserved G lockPart)
    (phaseAction : Preserved G ((-Complex.I) • lockPart))
    (eq : EqualReadings G) (pos : 0 < G 0 0) :
    LorentzByCongruence G ∧ G = G 0 0 • eta4 := …
```

### `TGLExt.Oficina418.ControlePar` · v419 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/ControlePar.lean)

> Compare agreement on the preferred axis with agreement on every binary context.
> One fixed truth table does not determine a quadratic extension to the other
> directions, even with a normalized, symmetric and nondegenerate form.

**theorem** `Controls418.joint_one_has_no_forced_letter` (proof elided · prova elidida)

> A reading of one identifies two admissible sides; neither is forced.

```lean
theorem joint_one_has_no_forced_letter (G : Form) (P : M2) (h : Across G P)
    (f : StarLift418.Formula) (w : List Bool)
    (one : tensorQuad G (matrixCoordinates (test P f w)) = 1) (b : Bool) :
    ¬ forcada b (estrela f) := …
```

**theorem** `Controls418.redundant_clause` (proof elided · prova elidida)

> A redundant disjunctive clause before a joint test leaves existence intact.

```lean
theorem redundant_clause (f : StarLift418.Formula) :
    satisfazivel ([(0,true),(0,false)] :: estrela f) ↔ satisfazivel (estrela f) := …
```

**theorem** `Controls418.selected_and_joint_differ` (proof elided · prova elidida)

> A single selected literal is not the conjunction with its opposite.

```lean
theorem selected_and_joint_differ :
    verificaNaFita [[(0,true)]] [true] = true ∧
    verificaNaFita (estrela [[(0,true)]]) [true] = false := …
```

**def** `Controls418.counter`

```lean
def counter : Form := !![1,0,0,0; 0,1,0,1; 0,0,2,0; 0,1,0,-1]
```

**theorem** `Controls418.counter_symmetric` (proof elided · prova elidida)

```lean
theorem counter_symmetric : counterᵀ = counter := …
```

**theorem** `Controls418.counter_value` (proof elided · prova elidida)

```lean
theorem counter_value (v : Four) : tensorQuad counter v =
    v 0 ^ 2 + v 1 ^ 2 + 2 * v 2 ^ 2 - v 3 ^ 2 + 2 * v 1 * v 3 := …
```

**theorem** `Controls418.counter_inverts` (proof elided · prova elidida)

```lean
theorem counter_inverts (v : Four) :
    tensorQuad counter ![v 0,-v 1,-v 2,-v 3] = tensorQuad counter v := …
```

**theorem** `Controls418.counter_table` (proof elided · prova elidida)

```lean
theorem counter_table (a b : Bool) :
    tensorQuad counter (matrixCoordinates (event nomeZ a b)) = StarLift418.bit (a && b) := …
```

**theorem** `Controls418.counter_exact_on_axis` (proof elided · prova elidida)

```lean
theorem counter_exact_on_axis : Across counter nomeZ := …
```

**theorem** `Controls418.counter_fails_equal` (proof elided · prova elidida)

```lean
theorem counter_fails_equal : ¬ EqualReadings counter := …
```

**theorem** `Controls418.counter_fails_weight` (proof elided · prova elidida)

```lean
theorem counter_fails_weight : ¬ Preserved counter lockPart := …
```

**theorem** `Controls418.counter_fails_phase` (proof elided · prova elidida)

```lean
theorem counter_fails_phase : ¬ Preserved counter ((-Complex.I) • lockPart) := …
```

**theorem** `Controls418.counter_nondegenerate` (proof elided · prova elidida)

```lean
theorem counter_nondegenerate : IsUnit counter.det := …
```

**theorem** `Controls418.one_context_insufficient` (proof elided · prova elidida)

```lean
theorem one_context_insufficient :
    ∃ G : Form, Gᵀ = G ∧ IsUnit G.det ∧ G 0 0 = 1 ∧ Across G nomeZ ∧
      ¬ Preserved G lockPart ∧ ¬ Preserved G ((-Complex.I) • lockPart) ∧ ¬ EqualReadings G := …
```

### `TGLExt.Oficina418.LeiDoPar` · v419 · 19 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/LeiDoPar.lean)

> A finite construction on Herm(2). The extra operation being tested is the
> joint reading of an observable and its *spectral opposite*. This opposite
> is built from the two signed polarizations, independently of a spacetime
> metric. It is distinct from modular conjugation on Hilbert space.

**def** `PairLaw418.turn`

```lean
def turn : M2 := matD * matS
```

**theorem** `PairLaw418.turn_square` (proof elided · prova elidida)

```lean
theorem turn_square : turn * turn = -(1 : M2) := …
```

**def** `PairLaw418.opposite`

```lean
def opposite (X : M2) : M2 := turn * Xᵀ * (matS * matD)
```

**theorem** `PairLaw418.opposite_eq` (proof elided · prova elidida)

```lean
theorem opposite_eq (X : M2) : opposite X = X.trace • (1 : M2) - X := …
```

**theorem** `PairLaw418.opposite_twice` (proof elided · prova elidida)

```lean
theorem opposite_twice (X : M2) : opposite (opposite X) = X := …
```

**theorem** `PairLaw418.opposite_of_atom` (proof elided · prova elidida)

```lean
theorem opposite_of_atom (P : M2) (tr : P.trace = 1) : opposite P = 1-P := …
```

**theorem** `PairLaw418.mirror_is_not_tomita` (proof elided · prova elidida)

```lean
theorem mirror_is_not_tomita (N : Identidade.Nome (Fin 2)) (tr : N.P.trace = 1) :
    opposite N.P ≠ Jconj N.P := …
```

**def** `PairLaw418.reading`

> A joint operation in the algebra, followed by the given state.

```lean
def reading (ρ X : M2) : ℝ := (gibbs ρ (X * opposite X)).re
```

**theorem** `PairLaw418.opposite_kills_atom` (proof elided · prova elidida)

```lean
theorem opposite_kills_atom (P : M2) (tr : P.trace = 1) (p : P * P = P) :
    P * opposite P = 0 := …
```

**theorem** `PairLaw418.atom_reading` (proof elided · prova elidida)

```lean
theorem atom_reading (ρ P : M2) (tr : P.trace = 1) (p : P * P = P) :
    reading ρ P = 0 := …
```

**theorem** `PairLaw418.joint_is_scalar` (proof elided · prova elidida)

```lean
theorem joint_is_scalar (X : M2) : X * opposite X = X.det • (1 : M2) := …
```

**theorem** `PairLaw418.reading_forced` (proof elided · prova elidida)

```lean
theorem reading_forced (ρ : M2) (unit : ρ.trace = 1) (X : M2) :
    reading ρ X = X.det.re := …
```

**theorem** `PairLaw418.weight_invariance` (proof elided · prova elidida)

```lean
theorem weight_invariance (ρ : M2) (unit : ρ.trace = 1) (u v : ℝ) (X : M2) :
    reading ρ (normalizedLocalFilter u v * X * (normalizedLocalFilter u v)ᴴ) =
    reading ρ X := …
```

**theorem** `PairLaw418.phase_invariance` (proof elided · prova elidida)

```lean
theorem phase_invariance (ρ : M2) (unit : ρ.trace = 1) (u v θ : ℝ) (X : M2) :
    reading ρ (localPhase u v θ * X * (localPhase u v θ)ᴴ) = reading ρ X := …
```

**theorem** `PairLaw418.scalar_pair` (proof elided · prova elidida)

> Reciprocal weights in the notation of TheFiveHalves.

```lean
theorem scalar_pair (l : ℝ) (hl : l ≠ 0) (p : ℝ × ℝ) :
    (modFlow l p).1 * (modFlow l p).2 = p.1 * p.2 := …
```

**def** `PairLaw418.fromReading`

> Polarization recovers all coefficients from the reading.

```lean
def fromReading (ρ : M2) : Tensor4 := fun i j =>
  (reading ρ (embed (Pi.single i 1 + Pi.single j 1)) -
   reading ρ (embed (Pi.single i 1)) - reading ρ (embed (Pi.single j 1))) / 2
```

**theorem** `PairLaw418.reading_in_coordinates` (proof elided · prova elidida)

```lean
theorem reading_in_coordinates (ρ : M2) (unit : ρ.trace = 1) (v : Four) :
    reading ρ (embed v) = tensorQuad eta4 v := …
```

**theorem** `PairLaw418.polarization_result` (proof elided · prova elidida)

```lean
theorem polarization_result (ρ : M2) (unit : ρ.trace = 1) : fromReading ρ = eta4 := …
```

**theorem** `PairLaw418.reconstruct` (proof elided · prova elidida)

```lean
theorem reconstruct (ρ : M2) (unit : ρ.trace = 1) (v : Four) :
    tensorQuad (fromReading ρ) v = reading ρ (embed v) := …
```

### `TGLExt.Oficina418.OraculoPalavra` · v419 · 8 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/OraculoPalavra.lean)

> A name built from the two evaluations before the conjunction is read.
> Any proper, nonempty projection may be used as the reference.

**def** `Palavra418.pairName`

```lean
def pairName (N : Nome (Fin 2)) (a b : Bool) : Nome (Fin 2) where
  P := event N.P a b
  reflexo := event_hermitian N a b
  releitura := by
    have hp : (1 - N.P) * (1 - N.P) = 1 - N.P := by
      rw [sub_mul, one_mul, mul_sub, mul_one, N.releitura, sub_self, sub_zero]
    cases a <;> cases b <;> simp [event, hp, N.releitura]
```

**theorem** `Palavra418.oracle_pair` (proof elided · prova elidida)

```lean
theorem oracle_pair (N : Nome (Fin 2)) (ne : N.P ≠ 0) (proper : N.P ≠ 1)
    (a b : Bool) : palavra (pairName N a b) ↔ (a && b) = true := …
```

**def** `Palavra418.wordName`

```lean
def wordName (N : Nome (Fin 2)) (f : Formula) (w : List Bool) : Nome (Fin 2) :=
  pairName N (verificaNaFita f w) (verificaNaFita f (w.map not))
```

**theorem** `Palavra418.oracle_word` (proof elided · prova elidida)

```lean
theorem oracle_word (N : Nome (Fin 2)) (ne : N.P ≠ 0) (proper : N.P ≠ 1)
    (f : Formula) (w : List Bool) :
    palavra (wordName N f w) ↔ verificaNaFita (estrela f) w = true := …
```

**theorem** `Palavra418.oracle_psibit` (proof elided · prova elidida)

```lean
theorem oracle_psibit (N : Nome (Fin 2)) (ne : N.P ≠ 0) (proper : N.P ≠ 1)
    (f : Formula) (w : List Bool) :
    palavra (wordName N f w) ↔
      readVerb (codeAmp (andAngle (verificaNaFita f w)
        (verificaNaFita f (w.map not)))) = true := …
```

**theorem** `Palavra418.oracle_independent` (proof elided · prova elidida)

```lean
theorem oracle_independent (N M : Nome (Fin 2)) (ne : N.P ≠ 0) (proper : N.P ≠ 1)
    (me : M.P ≠ 0) (mp : M.P ≠ 1) (f : Formula) (w : List Bool) :
    palavra (wordName N f w) ↔ palavra (wordName M f w) := …
```

**theorem** `Palavra418.same_name_iff` (proof elided · prova elidida)

```lean
theorem same_name_iff (N : Nome (Fin 2)) (ne : N.P ≠ 0) (proper : N.P ≠ 1)
    (f : Formula) (w : List Bool) :
    euSou (Fin 2) = oQueSou (wordName N f w) ↔ record f w = .both := …
```

**theorem** `Palavra418.paired_words` (proof elided · prova elidida)

```lean
theorem paired_words (N : Nome (Fin 2)) (ne : N.P ≠ 0) (proper : N.P ≠ 1)
    (f : Formula) (w : List Bool) (hw : w ≠ []) (h : palavra (wordName N f w)) :
    w.map not ≠ w ∧ palavra (wordName N f (w.map not)) := …
```

### `TGLExt.Oficina418.PonteEstrela` · v419 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/PonteEstrela.lean)

> On any binary resolution, evaluate a formula on a word and its opposite.
> The choice to extend that reading across all binary resolutions is stated
> explicitly. No trace norm, signature, cone or generator occurs in the
> specification of a quadratic extension.

**abbrev** `StarLift418.Formula`

```lean
abbrev Formula := List (List (ℕ × Bool))
```

**def** `StarLift418.bit`

```lean
def bit (b : Bool) : ℝ := if b then 1 else 0
```

**def** `StarLift418.event`

```lean
def event (P : M2) (a b : Bool) : M2 :=
  (if a then P else 0) + (if b then 1-P else 0)
```

**def** `StarLift418.test`

```lean
def test (P : M2) (f : Formula) (w : List Bool) : M2 :=
  event P (verificaNaFita f w) (verificaNaFita f (w.map not))
```

**def** `StarLift418.Across`

```lean
def Across (G : Form) (P : M2) : Prop :=
  ∀ (f : Formula) (w : List Bool),
    tensorQuad G (matrixCoordinates (test P f w)) =
      bit (verificaNaFita (estrela f) w)
```

**def** `StarLift418.SpectralStar`

```lean
def SpectralStar (G : Form) : Prop :=
  ∀ N : Identidade.Nome (Fin 2), N.P.trace = 1 → Across G N.P
```

**theorem** `StarLift418.event_reading` (proof elided · prova elidida)

```lean
theorem event_reading (ρ P : M2) (unit : ρ.trace = 1) (tr : P.trace = 1)
    (pr : P * P = P) (a b : Bool) :
    reading ρ (event P a b) = bit (a && b) := …
```

**theorem** `StarLift418.read_star` (proof elided · prova elidida)

```lean
theorem read_star (ρ : M2) (unit : ρ.trace = 1) (N : Identidade.Nome (Fin 2))
    (tr : N.P.trace = 1) (f : Formula) (w : List Bool) :
    reading ρ (test N.P f w) = bit (verificaNaFita (estrela f) w) := …
```

**theorem** `StarLift418.event_hermitian` (proof elided · prova elidida)

```lean
theorem event_hermitian (N : Identidade.Nome (Fin 2)) (a b : Bool) :
    (event N.P a b).IsHermitian := …
```

**theorem** `StarLift418.realizes_star` (proof elided · prova elidida)

```lean
theorem realizes_star (ρ : M2) (unit : ρ.trace = 1) : SpectralStar (fromReading ρ) := …
```

**theorem** `StarLift418.only_one_side` (proof elided · prova elidida)

> One literal reads one face. The opposite assignment fails.

```lean
theorem only_one_side (G : Form) (P : M2) (a : Across G P) :
    tensorQuad G (matrixCoordinates P) = 0 := …
```

**theorem** `StarLift418.both_sides` (proof elided · prova elidida)

```lean
theorem both_sides (G : Form) (P : M2) (a : Across G P) :
    tensorQuad G (matrixCoordinates 1) = 1 := …
```

**theorem** `StarLift418.embed_is_hermitian` (proof elided · prova elidida)

```lean
theorem embed_is_hermitian (v : Four) : (embed v).IsHermitian := …
```

**theorem** `StarLift418.normalized_singular_is_atom` (proof elided · prova elidida)

```lean
theorem normalized_singular_is_atom (G : Form) (h : SpectralStar G)
    (v : Four) (tr : (embed v).trace = 1) (sing : (embed v).det = 0) :
    tensorQuad G v = 0 := …
```

**theorem** `StarLift418.quad_scale` (proof elided · prova elidida)

```lean
theorem quad_scale (G : Form) (v : Four) (r : ℝ) :
    tensorQuad G (r • v) = r ^ 2 * tensorQuad G v := …
```

**theorem** `StarLift418.singular_zero` (proof elided · prova elidida)

```lean
theorem singular_zero (G : Form) (h : SpectralStar G)
    (v : Four) (sing : (embed v).det = 0) : tensorQuad G v = 0 := …
```

**theorem** `StarLift418.axis_trace` (proof elided · prova elidida)

```lean
theorem axis_trace : (embed axisRay).trace = 1 := …
```

**theorem** `StarLift418.axis_repeat` (proof elided · prova elidida)

```lean
theorem axis_repeat : embed axisRay * embed axisRay = embed axisRay := …
```

**def** `StarLift418.axisName`

```lean
def axisName : Identidade.Nome (Fin 2) :=
  ⟨embed axisRay, embed_is_hermitian axisRay, axis_repeat⟩
```

**theorem** `StarLift418.unit_reading` (proof elided · prova elidida)

```lean
theorem unit_reading (G : Form) (h : SpectralStar G) : G 0 0 = 1 := …
```

**theorem** `StarLift418.unique_extension` (proof elided · prova elidida)

> The metric is the conclusion of a uniqueness theorem, not an input.

```lean
theorem unique_extension (G : Form) (sym : Gᵀ = G) (h : SpectralStar G) :
    G = eta4 := …
```

**theorem** `StarLift418.only_extension` (proof elided · prova elidida)

```lean
theorem only_extension (ρ : M2) (hρ : ρ.trace = 1) :
    ∃! G : Form, Gᵀ = G ∧ SpectralStar G := …
```

**theorem** `StarLift418.both_atoms_zero` (proof elided · prova elidida)

```lean
theorem both_atoms_zero (G : Form) (h : SpectralStar G) :
    tensorQuad G axisRay = 0 ∧ tensorQuad G balancedRay = 0 := …
```

**theorem** `StarLift418.same_reading` (proof elided · prova elidida)

```lean
theorem same_reading (G : Form) (h : SpectralStar G) : EqualReadings G := …
```

**theorem** `StarLift418.both_actions` (proof elided · prova elidida)

```lean
theorem both_actions (G : Form) (sym : Gᵀ = G) (h : SpectralStar G) :
    Preserved G lockPart ∧ Preserved G ((-Complex.I) • lockPart) := …
```

**theorem** `StarLift418.signature_from_star` (proof elided · prova elidida)

```lean
theorem signature_from_star (G : Form) (sym : Gᵀ = G) (h : SpectralStar G) :
    LorentzByCongruence G := …
```

**theorem** `StarLift418.finite_pair_result` (proof elided · prova elidida)

> No assumed invariance, choice of metric, equality or cone. This conclusion
> is specific to the indicated observable, on the given two-level block.

```lean
theorem finite_pair_result (ρ : M2) (unit : ρ.trace = 1) :
    Preserved (fromReading ρ) lockPart ∧
    Preserved (fromReading ρ) ((-Complex.I) • lockPart) ∧
    EqualReadings (fromReading ρ) ∧ LorentzByCongruence (fromReading ρ) := …
```

### `TGLExt.Oficina418.ProjetorEstrela` · v419 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/ProjetorEstrela.lean)

> The conjunction of the even sectors of two conjugations.
> Neither the scalar trace formula nor a metric enters the filter.

**def** `StarProjector418.keep`

```lean
def keep (A X : M2) : M2 := (2 : ℂ)⁻¹ • (X + A * X * A)
```

**def** `StarProjector418.mark`

```lean
def mark (X : M2) : M2 := keep matS (keep matD X)
```

**theorem** `StarProjector418.mark_formula` (proof elided · prova elidida)

```lean
theorem mark_formula (X : M2) : mark X = (X.trace / 2) • (1 : M2) := …
```

**theorem** `StarProjector418.order_independent` (proof elided · prova elidida)

```lean
theorem order_independent (X : M2) : mark X = keep matD (keep matS X) := …
```

**theorem** `StarProjector418.keeps_fixed` (proof elided · prova elidida)

```lean
theorem keeps_fixed (A X : M2) (h : A * X * A = X) : keep A X = X := …
```

**theorem** `StarProjector418.both_fixed_iff` (proof elided · prova elidida)

```lean
theorem both_fixed_iff (X : M2) :
    (matD * X * matD = X ∧ matS * X * matS = X) ↔ ∃ c : ℂ, X = c • (1 : M2) := …
```

**theorem** `StarProjector418.unique_fixed_unit` (proof elided · prova elidida)

```lean
theorem unique_fixed_unit (X : M2) (hd : matD * X * matD = X)
    (hs : matS * X * matS = X) (unit : X.trace = 2) : X = 1 := …
```

**theorem** `StarProjector418.idempotent` (proof elided · prova elidida)

```lean
theorem idempotent (X : M2) : mark (mark X) = mark X := …
```

**theorem** `StarProjector418.mark_is_joint` (proof elided · prova elidida)

```lean
theorem mark_is_joint (l : Letter) :
    mark (mode l) = if joint l then mode l else 0 := …
```

**theorem** `StarProjector418.mark_is_weight` (proof elided · prova elidida)

```lean
theorem mark_is_weight (X : M2) :
    mark X = gibbs (absoluteRho (Fin 2)) X • (1 : M2) := …
```

**theorem** `StarProjector418.reads_reference` (proof elided · prova elidida)

```lean
theorem reads_reference (r l : Letter) :
    mark (mode r * mode l) = if atPost r l then 1 else 0 := …
```

**def** `StarProjector418.reflectMark`

> Reflection in the retained subspace.

```lean
def reflectMark (X : M2) : M2 := mark X + mark X - X
```

**theorem** `StarProjector418.mirror_from_mark` (proof elided · prova elidida)

```lean
theorem mirror_from_mark (X : M2) : reflectMark X = opposite X := …
```

**theorem** `StarProjector418.flip_dropped` (proof elided · prova elidida)

```lean
theorem flip_dropped (l : Letter) :
    reflectMark (mode l) = if joint l then mode l else -(mode l) := …
```

**def** `StarProjector418.form`

```lean
def form (ρ X : M2) : ℝ := (gibbs ρ (X * reflectMark X)).re
```

**theorem** `StarProjector418.form_eq` (proof elided · prova elidida)

```lean
theorem form_eq (ρ X : M2) : form ρ X = reading ρ X := …
```

**theorem** `StarProjector418.any_atom` (proof elided · prova elidida)

```lean
theorem any_atom (ρ P : M2) (t : P.trace = 1) (p : P * P = P) : form ρ P = 0 := …
```

**theorem** `StarProjector418.any_resolution` (proof elided · prova elidida)

```lean
theorem any_resolution (ρ P : M2) (unit : ρ.trace = 1) (t : P.trace = 1)
    (p : P * P = P) (a b : Bool) :
    form ρ (StarLift418.event P a b) = StarLift418.bit (a && b) := …
```

**theorem** `StarProjector418.signature` (proof elided · prova elidida)

```lean
theorem signature (ρ : M2) (unit : ρ.trace = 1) (v : Four) :
    form ρ (embed v) = tensorQuad eta4 v := …
```

**def** `StarProjector418.palavra`

> A test for a presented name.

```lean
def palavra (N : Nome (Fin 2)) : Prop := mark N.P = 1
```

**theorem** `StarProjector418.palavra_iff_coincidence` (proof elided · prova elidida)

```lean
theorem palavra_iff_coincidence (N : Nome (Fin 2)) :
    palavra N ↔ euSou (Fin 2) = oQueSou N := …
```

**theorem** `StarProjector418.palavra_iff_faithful` (proof elided · prova elidida)

```lean
theorem palavra_iff_faithful (N : Nome (Fin 2)) :
    palavra N ↔ N.P = 1 := …
```

**theorem** `StarProjector418.palavra_iff_fixed_nonempty` (proof elided · prova elidida)

```lean
theorem palavra_iff_fixed_nonempty (N : Nome (Fin 2)) :
    palavra N ↔ (mark N.P = N.P ∧ N.P ≠ 0) := …
```

**theorem** `StarProjector418.palavra_rejects_empty` (proof elided · prova elidida)

```lean
theorem palavra_rejects_empty : ¬ palavra (vazio (Fin 2)) := …
```

**theorem** `StarProjector418.mark_of_record` (proof elided · prova elidida)

```lean
theorem mark_of_record (f : StarLift418.Formula) (w : List Bool) :
    mark (mode (record f w)) = 1 ↔ verificaNaFita (estrela f) w = true := …
```

**theorem** `StarProjector418.word_and_name` (proof elided · prova elidida)

```lean
theorem word_and_name (N : Nome (Fin 2)) (f : StarLift418.Formula) (w : List Bool)
    (bridge : N.P = mark (mode (record f w))) :
    palavra N ↔ verificaNaFita (estrela f) w = true := …
```

### `TGLExt.Oficina418.SeisBases` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/SeisBases.lean)

> Six binary measurements: use both outcomes on three axes and one
> outcome on three mixed axes. Together with I these ten scalar tests
> already determine all coefficients of a symmetric real quadratic.

**def** `SixBases418.ray`

```lean
def ray (x y z : ℝ) : Four := ![1/2,x/2,y/2,z/2]
```

**def** `SixBases418.Ten`

```lean
def Ten (G : Form) : Prop :=
  tensorQuad G (Pi.single 0 1) = 1 ∧
  tensorQuad G (ray 1 0 0) = 0 ∧
  tensorQuad G (ray (-1) 0 0) = 0 ∧
  tensorQuad G (ray 0 1 0) = 0 ∧
  tensorQuad G (ray 0 (-1) 0) = 0 ∧
  tensorQuad G (ray 0 0 1) = 0 ∧
  tensorQuad G (ray 0 0 (-1)) = 0 ∧
  tensorQuad G (ray (3/5) (4/5) 0) = 0 ∧
  tensorQuad G (ray (3/5) 0 (4/5)) = 0 ∧
  tensorQuad G (ray 0 (3/5) (4/5)) = 0
```

**theorem** `SixBases418.outputs_opposite` (proof elided · prova elidida)

```lean
theorem outputs_opposite (x y z : ℝ) : embed (ray (-x) (-y) (-z)) = 1 - embed (ray x y z) := …
```

**theorem** `SixBases418.six_projectors` (proof elided · prova elidida)

```lean
theorem six_projectors : ∀ v ∈ [ray 1 0 0, ray 0 1 0, ray 0 0 1, ray (3/5) (4/5) 0, ray (3/5) 0 (4/5), ray 0 (3/5) (4/5)],
    (embed v)ᴴ = embed v ∧ (embed v).trace = 1 ∧ embed v * embed v = embed v := …
```

**theorem** `SixBases418.star_implies_ten` (proof elided · prova elidida)

```lean
theorem star_implies_ten (G : Form) (h : SpectralStar G) : Ten G := …
```

**theorem** `SixBases418.ten_force_tensor` (proof elided · prova elidida)

> No null cone theorem is needed for the finite criterion.

```lean
theorem ten_force_tensor (G : Form) (sym : Gᵀ = G) (tests : Ten G) : G = eta4 := …
```

**theorem** `SixBases418.finite_criterion` (proof elided · prova elidida)

```lean
theorem finite_criterion (G : Form) (sym : Gᵀ = G) : SpectralStar G ↔ Ten G := …
```

### `TGLExt.Oficina418.TresZeros` · v419 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Oficina418/TresZeros.lean)

> The joint bit and the four slots. The two Boolean coordinates are retained.
> A separate realization labels Pauli operators by their signs under
> conjugation by D and S. This is a choice of representation, not a claim
> that the four events in one fixed binary basis are independent vectors.

**def** `ThreeZeros418.joint`

```lean
def joint (l : Letter) : Bool := (bits l).1 && (bits l).2
```

**theorem** `ThreeZeros418.full_table` (proof elided · prova elidida)

```lean
theorem full_table :
    [joint .neither, joint .left, joint .right, joint .both] =
      [false,false,false,true] := …
```

**theorem** `ThreeZeros418.unique_mark` (proof elided · prova elidida)

```lean
theorem unique_mark (l : Letter) : joint l = true ↔ l = .both := …
```

**theorem** `ThreeZeros418.compare_to_one` (proof elided · prova elidida)

```lean
theorem compare_to_one (a b : Bool) :
    joint (encode a b) = ((a == true) && (b == true)) := …
```

**theorem** `ThreeZeros418.psibit_reads_joint` (proof elided · prova elidida)

```lean
theorem psibit_reads_joint (a b : Bool) :
    readVerb (codeAmp (andAngle a b)) = joint (encode a b) := …
```

**def** `ThreeZeros418.record`

```lean
def record (f : StarLift418.Formula) (w : List Bool) : Letter :=
  encode (verificaNaFita f w) (verificaNaFita f (w.map not))
```

**theorem** `ThreeZeros418.psibit_reads_star` (proof elided · prova elidida)

```lean
theorem psibit_reads_star (f : StarLift418.Formula) (w : List Bool) :
    readVerb (codeAmp (andAngle (verificaNaFita f w) (verificaNaFita f (w.map not)))) =
      verificaNaFita (estrela f) w := …
```

**theorem** `ThreeZeros418.star_marks_both` (proof elided · prova elidida)

```lean
theorem star_marks_both (f : StarLift418.Formula) (w : List Bool) :
    verificaNaFita (estrela f) w = true ↔ record f w = .both := …
```

**theorem** `ThreeZeros418.all_slots_realized` (proof elided · prova elidida)

```lean
theorem all_slots_realized (l : Letter) : ∃ f : StarLift418.Formula, record f [true] = l := …
```

**def** `ThreeZeros418.atPost`

> A relative reading. Changing the reference changes which letter is marked.

```lean
def atPost (r l : Letter) : Bool :=
  joint (encode ((bits l).1 == (bits r).1) ((bits l).2 == (bits r).2))
```

**theorem** `ThreeZeros418.reference_is_unique` (proof elided · prova elidida)

```lean
theorem reference_is_unique (r l : Letter) : atPost r l = true ↔ l = r := …
```

**theorem** `ThreeZeros418.fixed_reference` (proof elided · prova elidida)

```lean
theorem fixed_reference (l : Letter) : atPost .both l = joint l := …
```

**theorem** `ThreeZeros418.every_slot_can_be_marked` (proof elided · prova elidida)

```lean
theorem every_slot_can_be_marked (l : Letter) : ∃! r, atPost r l = true := …
```

**theorem** `ThreeZeros418.the_output_loses_the_slot` (proof elided · prova elidida)

```lean
theorem the_output_loses_the_slot :
    ¬ ∃ restore : Bool → Letter, ∀ l, restore (joint l) = l := …
```

**def** `ThreeZeros418.mode`

> Joint sign sectors of the two conjugations.

```lean
def mode : Letter → M2
  | .neither => pauliYMatrix
  | .left => matD
  | .right => matS
  | .both => 1
```

**theorem** `ThreeZeros418.sign_D` (proof elided · prova elidida)

```lean
theorem sign_D (l : Letter) :
    matD * mode l * matD = if (bits l).1 then mode l else -(mode l) := …
```

**theorem** `ThreeZeros418.sign_S` (proof elided · prova elidida)

```lean
theorem sign_S (l : Letter) :
    matS * mode l * matS = if (bits l).2 then mode l else -(mode l) := …
```

**theorem** `ThreeZeros418.mode_squared` (proof elided · prova elidida)

```lean
theorem mode_squared (l : Letter) : mode l * mode l = 1 := …
```

**theorem** `ThreeZeros418.mode_nonzero` (proof elided · prova elidida)

```lean
theorem mode_nonzero (l : Letter) : mode l ≠ 0 := …
```

**theorem** `ThreeZeros418.mode_trace` (proof elided · prova elidida)

```lean
theorem mode_trace (l : Letter) :
    (mode l).trace = if joint l then 2 else 0 := …
```

**theorem** `ThreeZeros418.absolute_reading` (proof elided · prova elidida)

```lean
theorem absolute_reading (l : Letter) :
    gibbs (absoluteRho (Fin 2)) (mode l) = if joint l then 1 else 0 := …
```

**theorem** `ThreeZeros418.zero_contrast` (proof elided · prova elidida)

```lean
theorem zero_contrast (l : Letter) (z : joint l = false) :
    gibbs (absoluteRho (Fin 2)) ((2 : ℂ)⁻¹ • (1 - mode l)) -
    gibbs (absoluteRho (Fin 2)) ((2 : ℂ)⁻¹ • (1 + mode l)) = 0 := …
```

**theorem** `ThreeZeros418.whole_alphabet_modular_fixed` (proof elided · prova elidida)

> This condition alone does not select the three, since it also holds for I.

```lean
theorem whole_alphabet_modular_fixed (l : Letter) :
    modularGen (absoluteRho (Fin 2)) (mode l) = 0 := …
```

**theorem** `ThreeZeros418.opposite_sign` (proof elided · prova elidida)

```lean
theorem opposite_sign (l : Letter) :
    opposite (mode l) = if joint l then mode l else -(mode l) := …
```

**theorem** `ThreeZeros418.signed_pair` (proof elided · prova elidida)

```lean
theorem signed_pair (l : Letter) :
    mode l * opposite (mode l) = if joint l then 1 else -(1 : M2) := …
```

**theorem** `ThreeZeros418.quadratic_sign` (proof elided · prova elidida)

```lean
theorem quadratic_sign (ρ : M2) (tr : ρ.trace = 1) (l : Letter) :
    reading ρ (mode l) = if joint l then 1 else -1 := …
```

**theorem** `ThreeZeros418.reference_overlap` (proof elided · prova elidida)

```lean
theorem reference_overlap (r l : Letter) :
    gibbs (absoluteRho (Fin 2)) (mode r * mode l) =
      if atPost r l then 1 else 0 := …
```

**theorem** `ThreeZeros418.event_equals_sector` (proof elided · prova elidida)

```lean
theorem event_equals_sector (ρ P : M2) (hρ : ρ.trace = 1) (ht : P.trace = 1)
    (hp : P * P = P) (a b : Bool) :
    reading ρ (StarLift418.event P a b) =
      (gibbs (absoluteRho (Fin 2)) (mode (encode a b))).re := …
```

**theorem** `ThreeZeros418.signed_from_star` (proof elided · prova elidida)

```lean
theorem signed_from_star (ρ P : M2) (hρ : ρ.trace = 1) (ht : P.trace = 1)
    (hp : P * P = P) (a b : Bool) :
    reading ρ (mode (encode a b)) = 2 * reading ρ (StarLift418.event P a b) - 1 := …
```

### `TGLExt.Omega418.Absolute` · v419 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Omega418/Absolute.lean)

**def** `Omega418.tilt`

```lean
def tilt (P : SiteProfile) (k : ℕ) (t : ℝ) (ha : 0 < t) (hb : t < 1) : SiteProfile where
  w := fun i => if i = k then t else P.w i
  pos := by intro i; split; exact ha; exact P.pos i
  lt_one := by intro i; split; exact hb; exact P.lt_one i
```

**theorem** `Omega418.lower_unchanged` (proof elided · prova elidida)

```lean
theorem lower_unchanged (P : SiteProfile) (k : ℕ) (t : ℝ) (ha : 0 < t) (hb : t < 1)
    {m : ℕ} (h : m < k) (i : chainIdx m) :
    towerW (tilt P k t ha hb) m i = towerW P m i := …
```

**def** `Omega418.average`

```lean
def average (P : SiteProfile) (m : ℕ) (f : chainIdx m → ℝ) : ℝ :=
  ∑ i, towerW P m i * f i
```

**theorem** `Omega418.last_split` (proof elided · prova elidida)

```lean
theorem last_split (P : SiteProfile) (m : ℕ) (f : chainIdx (m+1) → ℝ)
    (t : ℝ) (ha : 0 < t) (hb : t < 1) :
    average (tilt P (m+1) t ha hb) (m+1) f =
      t * average P m (fun i => f (i,0)) + (1-t) * average P m (fun i => f (i,1)) := …
```

**theorem** `Omega418.separate` (proof elided · prova elidida)

```lean
theorem separate (a b : ℝ) (h : ∀ t : ℝ, 0 < t → t < 1 → t*a + (1-t)*b = 1) :
    a = 1 ∧ b = 1 := …
```

**theorem** `Omega418.all_profiles` (proof elided · prova elidida)

```lean
theorem all_profiles (m : ℕ) (f : chainIdx m → ℝ) :
    (∀ P : SiteProfile, average P m f = 1) ↔ ∀ i, f i = 1 := …
```

**theorem** `Omega418.absolute_reading` (proof elided · prova elidida)

```lean
theorem absolute_reading (m : ℕ) (f : chainIdx m → ℝ) :
    (∀ P : SiteProfile, omegaState P (towerPi P (Matrix.diagonal fun i => (f i:ℂ))) =
      omegaState P 1) ↔ ∀ i, f i = 1 := …
```

### `TGLExt.Omega418.Focus` · v419 · 4 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Omega418/Focus.lean)

**theorem** `Omega418.below_left` (proof elided · prova elidida)

```lean
theorem below_left (a b : ℝ) (ha : a < 1) :
    ∃ t : ℝ, 0 < t ∧ t < 1 ∧ t*a + (1-t)*b < 1 := …
```

**theorem** `Omega418.below_bit` (proof elided · prova elidida)

```lean
theorem below_bit (a b : ℝ) (j : Fin 2)
    (h : (if j = 0 then a else b) < 1) :
    ∃ t : ℝ, 0 < t ∧ t < 1 ∧ t*a + (1-t)*b < 1 := …
```

**theorem** `Omega418.profile_below` (proof elided · prova elidida)

```lean
theorem profile_below (m : ℕ) (f : chainIdx m → ℝ) :
    (∃ P : SiteProfile, average P m f < 1) ↔ ∃ i, f i < 1 := …
```

**theorem** `Omega418.name_iff_below` (proof elided · prova elidida)

```lean
theorem name_iff_below {m : ℕ} (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    SAT φ ↔ ∃ P : SiteProfile, (readCost P e φ).re < (omegaState P 1).re := …
```

### `TGLExt.Omega418.OmegaBridge` · v419 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Omega418/OmegaBridge.lean)

**def** `Omega418.defect`

```lean
def defect (φ : CNF n) : ℝ :=
  deriv (deriv (normalized φ)) 0 + deriv (normalized φ) 0 + 1
```

**theorem** `Omega418.mean_square` (proof elided · prova elidida)

```lean
theorem mean_square (φ : CNF n) :
    defect φ = (∑ x : Assignment n, ((custoCNF φ x:ℝ)-1)^2) / (2:ℝ)^n := …
```

**theorem** `Omega418.defect_zero` (proof elided · prova elidida)

```lean
theorem defect_zero (φ : CNF n) :
    defect φ = 0 ↔ opDaInstancia (custoCNF φ) = 1 := …
```

**theorem** `Omega418.gradient_is_omega` (proof elided · prova elidida)

```lean
theorem gradient_is_omega (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    ((-deriv (normalized φ) 0 : ℝ):ℂ) = readCost balanced e φ := …
```

**theorem** `Omega418.every_reading` (proof elided · prova elidida)

```lean
theorem every_reading (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    (∀ P : SiteProfile, readCost P e φ = omegaState P 1) ↔
      opDaInstancia (custoCNF φ) = 1 := …
```

**theorem** `Omega418.absolute_test` (proof elided · prova elidida)

```lean
theorem absolute_test (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    (∀ P : SiteProfile, readCost P e φ = omegaState P 1) ↔ defect φ = 0 := …
```

**theorem** `Omega418.absolute_at_one` (proof elided · prova elidida)

```lean
theorem absolute_at_one (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1))
    (h : readCost balanced e φ = omegaState balanced 1) :
    (∀ P : SiteProfile, readCost P e φ = omegaState P 1) ↔ ¬ SAT φ := …
```

**theorem** `Omega418.curvature_pair` (proof elided · prova elidida)

```lean
theorem curvature_pair (φ : CNF n) (h : -deriv (normalized φ) 0 = 1) :
    0 < deriv (deriv (normalized φ)) 0 ↔ ¬ (blocks φ).Pairwise Disjoint := …
```

**theorem** `Omega418.curvature_witness` (proof elided · prova elidida)

```lean
theorem curvature_witness (φ : CNF n) (h : -deriv (normalized φ) 0 = 1)
    (hd : 0 < deriv (deriv (normalized φ)) 0) :
    ∃ U x, Forest (blocks φ) U ∧ weight U < 2^n ∧ walk U (coordinates n) univ = {x} ∧
      ∀ C ∈ φ, satisfeita C x = true := …
```

### `TGLExt.Omega418.Tower` · v419 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/Omega418/Tower.lean)

**def** `Omega418.balanced`

```lean
def balanced : SiteProfile where
  w := fun _ => 1/2
  pos := by intro i; norm_num
  lt_one := by intro i; norm_num
```

**theorem** `Omega418.fair_bit` (proof elided · prova elidida)

```lean
theorem fair_bit (m : ℕ) (b : Fin 2) : siteW (balanced.w m) b = (1/2:ℝ) := …
```

**theorem** `Omega418.fair_word` (proof elided · prova elidida)

```lean
theorem fair_word (m : ℕ) (i : chainIdx m) :
    towerW balanced m i = 1 / (2:ℝ)^(m+1) := …
```

**theorem** `Omega418.level_size` (proof elided · prova elidida)

```lean
theorem level_size (m : ℕ) : Fintype.card (chainIdx m) = 2^(m+1) := …
```

**def** `Omega418.coding`

```lean
def coding (m : ℕ) : chainIdx m ≃ Assignment (m+1) :=
  Fintype.equivOfCardEq (by rw [level_size]; simp [Assignment])
```

**def** `Omega418.localCost`

```lean
def localCost (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    Matrix (chainIdx m) (chainIdx m) ℂ :=
  Matrix.diagonal fun i => (custoCNF φ (e i):ℂ)
```

**def** `Omega418.readCost`

```lean
def readCost (P : SiteProfile) (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) : ℂ :=
  omegaState P (towerPi P (localCost e φ))
```

**theorem** `Omega418.read_sum` (proof elided · prova elidida)

```lean
theorem read_sum (P : SiteProfile) (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    readCost P e φ = ∑ i, (towerW P m i:ℂ) * (custoCNF φ (e i):ℂ) := …
```

**theorem** `Omega418.read_uniform` (proof elided · prova elidida)

```lean
theorem read_uniform (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    readCost balanced e φ = (total φ : ℂ) / (2:ℂ)^(m+1) := …
```

**theorem** `Omega418.same_reading` (proof elided · prova elidida)

```lean
theorem same_reading (e : chainIdx m ≃ Assignment (m+1)) (φ : CNF (m+1)) :
    readCost balanced e φ = omegaState balanced 1 ↔ total φ = 2^(m+1) := …
```

