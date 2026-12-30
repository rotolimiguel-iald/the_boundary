<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 195 of 224 · parte 195 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_194.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_196.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ATorcaoEACurvaturaEmTodoTipo` · v421 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATorcaoEACurvaturaEmTodoTipo.lean)

> # Torção na 1ª ordem e curvatura na 2ª, em álgebra de qualquer tipo
>
> `ATorcaoEACurvaturaPeloCociclo` prova o enunciado com estados em matrizes (tipo I finito). Aqui o
> dado é um fluxo numa C*-álgebra e relógios autoadjuntos inteiros independentes (`Pernas`). Leitura
> [INPUT]: o fluxo é lido como o do vácuo, e o cociclo entre as pernas como o cociclo de Connes entre
> os estados perturbados; o estado perturbado, quando há um vácuo KMS, está em
> `OEstadoPerturbadoPeloRelogio`.
>
> * ★★★★★ `a_primeira_ordem_e_a_torcao`: 1ª ordem do cociclo do paralelogramo `= −i∫₀ᵗ σ_r(Σ_a T^a(u,w) P_a) dr`.
> * ★★★★★ `a_segunda_ordem_e_a_curvatura`: 1ª ordem da volta nula, 2ª ordem `= −i∫₀ᵗ σ_r(Σ_a (R(u,w)e_v)^a P_a) dr`.
> * ★★★★ `a_primeira_ordem_nula_sse`, `a_segunda_ordem_nula_sse`, `as_ordens_determinam`: o cociclo lê `T` e `R` sem perda.
> * ★★★★ `o_cociclo_le_o_tangente`, `a_familia_nao_tem_torcao`; ★★★★★ `a_segunda_ordem_da_familia`: para uma só família de
>   estados, a torção é zero e a 2ª ordem é a curvatura da conexão que a própria família define.
> * ★★★★★ `o_vacuo_escreve_toda_geometria`: com `Pernas F Indice`, toda métrica suave, simétrica e
>   invertível sai de uma família de estados do vácuo. O teorema vale para toda métrica e não escolhe
>   nenhuma.
>
> ## Estatuto
>
> A existência das pernas num vácuo concreto está em `OsRelogiosInteirosDoVacuo`. Qual família é a do mundo segue [OPEN].
> `AFronteira` não se move. Sem sorry, sem axioma além do trio.

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.relogio_somatorio` (proof elided · prova elidida)

```lean
theorem relogio_somatorio {κ : Type*} (S : Finset κ) (f : κ → A) (h : ∀ a, Relogio F (f a)) :
    Relogio F (∑ a ∈ S, f a) := …
```

**structure** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas`

> [DEF] AS PERNAS: relógios independentes (autoadjuntos e inteiros para o fluxo do vácuo).

```lean
structure Pernas (F : Fluxo A) (ι : Type) [Fintype ι] where
  P : ι → A
  rel : ∀ a, Relogio F (P a)
  indep : LinearIndependent ℝ P
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.relogio`

> [DEF] O RELÓGIO de componentes `c`: `K(c) = Σ c_a P_a`.

```lean
def relogio : (ι → ℝ) →ₗ[ℝ] A := Fintype.linearCombination ℝ L.P
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.relogio_apply` (proof elided · prova elidida)

```lean
theorem relogio_apply (c : ι → ℝ) : L.relogio c = ∑ a, c a • L.P a := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.e_relogio` (proof elided · prova elidida)

```lean
theorem e_relogio (c : ι → ℝ) : Relogio F (L.relogio c) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.relogio_injetivo` (proof elided · prova elidida)

```lean
theorem relogio_injetivo : Function.Injective L.relogio := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.relogio_eq_zero` (proof elided · prova elidida)

```lean
theorem relogio_eq_zero {c : ι → ℝ} : L.relogio c = 0 ↔ c = 0 := …
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.cociclo`

> [DEF] O COCICLO DE CONNES entre as pernas `c` e `d`: `[Dω^{K(c)} : Dω^{K(d)}]_t`.

```lean
def cociclo (c d : ι → ℝ) : ℝ → A := entre F (L.relogio c) (L.relogio d)
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.leitura`

> [DEF] A LEITURA de um relógio `c` ao longo do fluxo da perna `d`: `−i·∫₀ᵗ σ^{K(d)}_r(K(c)) dr`.

```lean
def leitura (d c : ι → ℝ) (t : ℝ) : A :=
  (-Complex.I) • ∫ r in (0:ℝ)..t, (perturbado (L.e_relogio d)).σ r (L.relogio c)
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.leitura_media` (proof elided · prova elidida)

```lean
theorem leitura_media (d c : ι → ℝ) (t : ℝ) :
    L.leitura d c t = (-Complex.I) • media (perturbado (L.e_relogio d)) (L.relogio c) t := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.leitura_zero` (proof elided · prova elidida)

```lean
@[simp] theorem leitura_zero (d : ι → ℝ) (t : ℝ) : L.leitura d 0 t = 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.leitura_nula_sse` (proof elided · prova elidida)

> ★★★ A LEITURA NÃO PERDE NADA: ela é nula em todo tempo só quando o relógio lido é zero.

```lean
theorem leitura_nula_sse (d c : ι → ℝ) : (∀ t, L.leitura d c t = 0) ↔ c = 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.leitura_sub` (proof elided · prova elidida)

```lean
theorem leitura_sub (d c c' : ι → ℝ) (t : ℝ) : L.leitura d (c - c') t = L.leitura d c t - L.leitura d c' t := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.cociclo_trivial` (proof elided · prova elidida)

```lean
theorem cociclo_trivial (c : ι → ℝ) (t : ℝ) : L.cociclo c c t = 1 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.cociclo_trivial_sse` (proof elided · prova elidida)

> ★★★ O cociclo entre duas pernas é trivial só quando elas coincidem.

```lean
theorem cociclo_trivial_sse (c d : ι → ℝ) : (∀ t, L.cociclo c d t = 1) ↔ c = d := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.Pernas.a_ordem_entre_pernas` (proof elided · prova elidida)

> ★★★★ A ORDEM ENTRE DUAS PERNAS, em qualquer tipo.

```lean
theorem a_ordem_entre_pernas {c d : ℝ → ι → ℝ} {c0 X : ι → ℝ} {p : ℝ → ℝ} {l : Filter ℝ}
    (hc : Tendsto c l (𝓝 c0)) (hd : Tendsto d l (𝓝 c0)) (hX : Tendsto (fun s => (p s)⁻¹ • (c s - d s)) l (𝓝 X))
    (t : ℝ) : Tendsto (fun s => (p s)⁻¹ • (L.cociclo (c s) (d s) t - 1)) l (𝓝 (L.leitura c0 X t)) := …
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.cocicloDoParalelogramo`

> [DEF] O cociclo do paralelogramo: `u` depois `w` contra `w` depois `u`, lidos em `x`.

```lean
def cocicloDoParalelogramo (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) : ℝ → A :=
  L.cociclo (caminho E ω x u w s) (caminho E ω x w u s)
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.cocicloDaVolta`

> [DEF] O cociclo da volta: a perna `v` depois de uma volta fechada de lado `s`, contra ela mesma.

```lean
def cocicloDaVolta (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4) (s : ℝ) : ℝ → A :=
  L.cociclo (volta ω x u w s *ᵥ (E x *ᵥ v)) (E x *ᵥ v)
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.a_primeira_ordem_e_a_torcao` (proof elided · prova elidida)

> ★★★★★ **A PRIMEIRA ORDEM DO COCICLO É A TORÇÃO DE CARTAN, EM ÁLGEBRA DE QUALQUER TIPO.** Para todo tempo modular,
> `s⁻¹([Dω(u,w):Dω(w,u)]_t − 1) → −i∫₀ᵗ σ_r(Σ_a T^a(u,w) P_a) dr`, com o fluxo do vácuo perturbado pela perna `E(u+w)`.

```lean
theorem a_primeira_ordem_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (t : ℝ) :
    cocicloDoParalelogramo L E ω x u w 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ (u + w)) (torcao E ω x u w) t)) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.a_segunda_ordem_e_a_curvatura` (proof elided · prova elidida)

> ★★★★★ **A SEGUNDA ORDEM DO COCICLO É A CURVATURA, EM ÁLGEBRA DE QUALQUER TIPO.** A ordem zero é `1`, a primeira é
> nula, e a segunda é `−i∫₀ᵗ σ_r(Σ_a (R(u,w)e_v)^a P_a) dr`, para todo tempo modular.

```lean
theorem a_segunda_ordem_e_a_curvatura (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (t : ℝ) :
    cocicloDaVolta L E ω x u w v 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0) ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ v) (curvatura ω x u w *ᵥ (E x *ᵥ v)) t)) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.a_primeira_ordem_nula_sse` (proof elided · prova elidida)

> ★★★★ A PRIMEIRA ORDEM É NULA se e só se a torção é nula.

```lean
theorem a_primeira_ordem_nula_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    (∀ t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)) ↔
      torcao E ω x u w = 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.a_segunda_ordem_nula_sse` (proof elided · prova elidida)

> ★★★★ A SEGUNDA ORDEM É NULA em todas as pernas se e só se a curvatura é nula.

```lean
theorem a_segunda_ordem_nula_sse (E D : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hED : E x * D x = 1) (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    (∀ v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0)) ↔
      curvatura ω x u w = 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.as_ordens_determinam` (proof elided · prova elidida)

> ★★★★ AS DUAS ORDENS DETERMINAM AS DUAS FORMAS: o que o cociclo lê é exatamente `T` e exatamente `R(u,w)e_v`.

```lean
theorem as_ordens_determinam (E : TensorField4) (ω : ConnectionField4) (x u w v Θ Q : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x)
    (h1 : ∀ t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ (u + w)) Θ t)))
    (h2 : ∀ t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ v) Q t))) :
    Θ = torcao E ω x u w ∧ Q = curvatura ω x u w *ᵥ (E x *ᵥ v) := …
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.cocicloEntrePontos`

> [DEF] O cociclo entre os estados da família em dois pontos vizinhos: `[Dφ_{x+su} : Dφ_x]_t`, com `φ_x = φ^{K(X(x))}`.

```lean
def cocicloEntrePontos (X : Coordinate4 → ι → ℝ) (x u : Coordinate4) (s : ℝ) : ℝ → A := L.cociclo (X (x + s • u)) (X x)
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.cocicloDaVoltaDaFamilia`

> [DEF] O cociclo da volta na família: o relógio tangente `J(x)v` transportado por uma volta fechada pela conexão dos
> próprios estados, contra ele mesmo.

```lean
def cocicloDaVoltaDaFamilia (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) (x u w v : Coordinate4)
    (s : ℝ) : ℝ → A :=
  L.cociclo (tangente X x *ᵥ (volta (conexaoDosEstados B X G) x u w s *ᵥ v)) (tangente X x *ᵥ v)
```

**def** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.cocicloDoParalelogramoDaFamilia`

> [DEF] O cociclo do paralelogramo na família: `J(x)u + J(x+su)w` contra `J(x)w + J(x+sw)u`.

```lean
def cocicloDoParalelogramoDaFamilia (X : Coordinate4 → ι → ℝ) (x u w : Coordinate4) (s : ℝ) : ℝ → A :=
  L.cociclo (tangente X x *ᵥ u + tangente X (x + s • u) *ᵥ w) (tangente X x *ᵥ w + tangente X (x + s • w) *ᵥ u)
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.derivada_na_direcao` (proof elided · prova elidida)

```lean
theorem derivada_na_direcao {f : Coordinate4 → ℝ} {x : Coordinate4} (hf : DifferentiableAt ℝ f x) (u : Coordinate4) :
    HasDerivAt (fun s : ℝ => f (x + s • u)) (∑ i, u i * coordinatePartial f x i) 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.o_cociclo_le_o_tangente` (proof elided · prova elidida)

> ★★★★ A PRIMEIRA ORDEM ENTRE PONTOS VIZINHOS É O RELÓGIO TANGENTE: `[Dφ_{x+su}:Dφ_x]_t = 1 + s·leitura(J(x)u) + o(s)`.

```lean
theorem o_cociclo_le_o_tangente {X : Coordinate4 → ι → ℝ} {x : Coordinate4}
    (hX : ∀ a, DifferentiableAt ℝ (fun y => X y a) x) (u : Coordinate4) (t : ℝ) :
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloEntrePontos L X x u s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (X x) (tangente X x *ᵥ u) t)) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.derivada_do_tangente` (proof elided · prova elidida)

```lean
theorem derivada_do_tangente {x : Coordinate4} (hx : x ∈ U) (u w : Coordinate4) :
    HasDerivAt (fun s : ℝ => tangente X (x + s • u) *ᵥ w) (∑ i, u i • (parcial (tangente X) x i *ᵥ w)) 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.a_familia_nao_tem_torcao` (proof elided · prova elidida)

> ★★★★ UMA FAMÍLIA DE ESTADOS NÃO TEM TORÇÃO: a primeira ordem do seu paralelogramo é nula, em qualquer tipo.

```lean
theorem a_familia_nao_tem_torcao {x : Coordinate4} (hx : x ∈ U) (u w : Coordinate4) (t : ℝ) :
    cocicloDoParalelogramoDaFamilia L X x u w 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L X x u w s t - 1)) (𝓝[≠] 0) (𝓝 0) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.a_segunda_ordem_da_familia` (proof elided · prova elidida)

> ★★★★★ **A SEGUNDA ORDEM DA FAMÍLIA É A CURVATURA DA CONEXÃO QUE ELA MESMA DEFINE**, em qualquer tipo.

```lean
theorem a_segunda_ordem_da_familia (B : Matrix ι ι ℝ) {G : TensorField4} (hG : SmoothMatrixOn U G) {x : Coordinate4}
    (hx : x ∈ U) (u w v : Coordinate4) (t : ℝ) :
    cocicloDaVoltaDaFamilia L B X G x u w v 0 t = 1 ∧
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDaVoltaDaFamilia L B X G x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0) ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVoltaDaFamilia L B X G x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (tangente X x *ᵥ v) (tangente X x *ᵥ (curvatura (conexaoDosEstados B X G) x u w *ᵥ v)) t)) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaEmTodoTipo.o_vacuo_escreve_toda_geometria` (proof elided · prova elidida)

> ★★★★★ **O VÁCUO ESCREVE TODA GEOMETRIA.** Dado um vácuo com pernas suficientes (numa álgebra de qualquer tipo), toda
> métrica suave `g` do aberto `U` (de qualquer assinatura) é a de uma família de estados `x ↦ φ^{K(X(x))}`, e os cociclos
> de Connes entre os estados dessa família leem: na 1ª ordem, torção zero; na 2ª, a curvatura de Riemann de `g`. A regra de
> transporte não é dada: é a conexão dos estados, que é a de Levi-Civita.

```lean
theorem o_vacuo_escreve_toda_geometria (L : Pernas F Indice) (U : Set Coordinate4) (hU : IsOpen U)
    (g G : TensorField4) (hg : SmoothMatrixOn U g) (hG : SmoothMatrixOn U G) (hs : ∀ x ∈ U, (g x)ᵀ = g x)
    (hGg : ∀ x ∈ U, G x * g x = 1) (x : Coordinate4) (hx : x ∈ U) :
    metrica forma (relogiosDe g) x = g x ∧
    conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
    (∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L (relogiosDe g) x u w s t - 1))
      (𝓝[≠] 0) (𝓝 0)) ∧
    ∀ i j v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ •
        (cocicloDaVoltaDaFamilia L forma (relogiosDe g) G x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (tangente (relogiosDe g) x *ᵥ v)
        (tangente (relogiosDe g) x *ᵥ (coordinateCurvature (leviCivitaField g G) x i j *ᵥ v)) t)) := …
```

### `TGLExt.ATorcaoEACurvaturaPeloCociclo` · v421 · 39 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATorcaoEACurvaturaPeloCociclo.lean)

> # A torção na 1ª ordem e a curvatura na 2ª, pelo cociclo de Connes
>
> Para os estados construídos da tétrada e da conexão pela leitura linear `K` (as definições
> abaixo), a torção é a 1ª ordem do gerador do cociclo do paralelogramo, e a curvatura é a 2ª ordem
> do gerador do cociclo da volta.
>
> ## Definições
>
> * `Leitura`: quatro relógios hermitianos `P_a` independentes numa álgebra de matrizes. A perna de componentes `c` tem o
>   relógio `K(c) = Σ_a c^a P_a` e o estado fiel `ρ(c) = e^{−K(c)}`. A direção `v` no ponto `x` tem o estado da perna `E(x)v`.
> * O transporte entre pontos vizinhos é o elo `e^{s·ω_u}` da conexão.
> * `cocicloDoParalelogramo`: `[Dρ : Dρ']_t` entre os dois caminhos, `u` depois `w` e `w` depois
>   `u`, lidos em `x`.
> * `cocicloDaVolta`: `[Dρ : Dρ']_t` entre a perna `v` levada por uma volta fechada de lado `s` e a própria perna `v`.
>
> O parâmetro das ordens é o lado `s` do deslocamento; o gerador é em `t`. No paralelogramo as pernas são lidas por unidade de
> lado: a ordem `s·T` delas é o hiato `s²·T` do deslocamento, a conta usual de Cartan. (As ordens em `t`: `AsDuasOrdensNoTempoModular`.)
>
> ## Teoremas (toda tétrada e toda conexão deriváveis no ponto, sem outra hipótese)
>
> * ★★★★★ `a_primeira_ordem_e_a_torcao`: em `s = 0` o cociclo é `1`, e a 1ª ordem é o relógio de `−T(u,w)`.
> * ★★★★★ `a_segunda_ordem_e_a_curvatura`: em `s = 0` o cociclo é `1`, a 1ª ordem é zero, e a 2ª é o relógio de
>   `−R(u,w)e_v`.
> * ★★★★ `a_torcao_no_cociclo_inteiro`, `a_curvatura_no_cociclo_inteiro`: o mesmo para o cociclo em todo `t`.
> * ★★★ `a_primeira_ordem_nula_sse`, `a_segunda_ordem_nula_sse`, `a_primeira_ordem_determina`,
>   `a_segunda_ordem_determina`: as ordens determinam `T` e `R`, sem perda.
>
> ## Estatuto
>
> Estados em álgebras de matrizes (tipo I finito). O mesmo em álgebra de qualquer tipo, com o vácuo KMS perturbado, está em
> `ATorcaoEACurvaturaEmTodoTipo`, e na cunha de Maxwell do kernel em `OVacuoDaCunhaDeMaxwell`. `AFronteira` não se move. Sem
> sorry, sem axioma além do trio.

**structure** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura`

> [DEF] Uma LEITURA: quatro matrizes hermitianas `P_a` linearmente independentes sobre `ℝ` (as pernas da moldura).

```lean
structure Leitura (n : Type) [Fintype n] [DecidableEq n] where
  P : Fin 4 → Matrix n n ℂ
  herm : ∀ a, (P a).IsHermitian
  indep : LinearIndependent ℝ P
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.relogio`

> [DEF] O RELÓGIO da perna de componentes `c`: `K(c) = Σ_a c^a P_a`.

```lean
def relogio : Coordinate4 →ₗ[ℝ] Matrix n n ℂ := Fintype.linearCombination ℝ L.P
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.relogio_apply` (proof elided · prova elidida)

```lean
theorem relogio_apply (c : Coordinate4) : L.relogio c = ∑ a, c a • L.P a := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.relogio_herm` (proof elided · prova elidida)

```lean
theorem relogio_herm (c : Coordinate4) : (L.relogio c).IsHermitian := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.relogio_injetivo` (proof elided · prova elidida)

```lean
theorem relogio_injetivo : Function.Injective L.relogio := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.relogio_eq_zero` (proof elided · prova elidida)

```lean
theorem relogio_eq_zero {c : Coordinate4} : L.relogio c = 0 ↔ c = 0 := …
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.estado`

> [DEF] O ESTADO da perna: o funcional fiel positivo de densidade `ρ(c) = e^{−K(c)}`.

```lean
def estado (c : Coordinate4) : Matrix n n ℂ := NormedSpace.exp (-(L.relogio c))
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.estado_fiel` (proof elided · prova elidida)

> O estado de cada perna é fiel (densidade positiva definida).

```lean
theorem estado_fiel (c : Coordinate4) : (L.estado c).PosDef := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.relogioDe_estado` (proof elided · prova elidida)

> ★ O relógio modular `−log ρ` do estado da perna é o relógio da perna.

```lean
theorem relogioDe_estado (c : Coordinate4) : relogioDe (L.estado c) = L.relogio c := …
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.cociclo`

> [DEF] O COCICLO DE CONNES entre duas pernas: `[Dρ(c) : Dρ(d)]_t = ρ(c)^{it} ρ(d)^{−it}` (o `cocycle` do kernel).

```lean
def cociclo (c d : Coordinate4) : ℝ → Matrix n n ℂ := cocycle (L.estado c) (L.estado d)
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.gerador_do_cociclo` (proof elided · prova elidida)

> ★★ O gerador do cociclo entre duas pernas é o relógio da diferença.

```lean
theorem gerador_do_cociclo (c d : Coordinate4) : gerador (L.cociclo c d) = L.relogio (d - c) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.Leitura.cociclo_trivial_sse` (proof elided · prova elidida)

> O cociclo é trivial (para todo `t`) se e só se as pernas coincidem.

```lean
theorem cociclo_trivial_sse (c d : Coordinate4) : (∀ t, L.cociclo c d t = 1) ↔ c = d := …
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.elo`

> [DEF] O ELO: transporte de moldura de `x + s·u` até `x` pela conexão `ω`, `e^{s·ω_u(x)}`.

```lean
def elo (ω : ConnectionField4) (x u : Coordinate4) (s : ℝ) : Tensor4 := NormedSpace.exp (s • conexaoEm ω u x)
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.caminho`

> [DEF] O CAMINHO QUEBRADO `u` depois `w`: a perna `u` em `x` mais a perna `w` em `x + s·u`, trazida a `x`.

```lean
def caminho (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) : Coordinate4 :=
  E x *ᵥ u + (elo ω x u s * E (x + s • u)) *ᵥ w
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.volta`

> [DEF] A VOLTA FECHADA de lado `s` no plano `(u, w)`: o produto dos quatro elos do paralelogramo.

```lean
def volta (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) : Tensor4 :=
  NormedSpace.exp (s • conexaoEm ω u x) * NormedSpace.exp (s • conexaoEm ω w (x + s • u)) *
    NormedSpace.exp (-(s • conexaoEm ω u (x + s • w))) * NormedSpace.exp (-(s • conexaoEm ω w x))
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.derivada_ao_longo` (proof elided · prova elidida)

```lean
theorem derivada_ao_longo (A : TensorField4) (x u : Coordinate4)
    (hA : ∀ i j, DifferentiableAt ℝ (fun y => A y i j) x) :
    HasDerivAt (fun s : ℝ => A (x + s • u)) (aoLongo A x u) 0 := …
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.aplica`

> A aplicação linear contínua `M ↦ M w`.

```lean
def aplica (w : Coordinate4) : Tensor4 →L[ℝ] Coordinate4 :=
  LinearMap.toContinuousLinearMap
    { toFun := fun M => M *ᵥ w
      map_add' := fun M N => Matrix.add_mulVec M N w
      map_smul' := fun r M => Matrix.smul_mulVec r M w }
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.aplica_apply` (proof elided · prova elidida)

```lean
@[simp] theorem aplica_apply (w : Coordinate4) (M : Tensor4) : aplica w M = M *ᵥ w := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.conexaoEm_derivavel` (proof elided · prova elidida)

```lean
theorem conexaoEm_derivavel (ω : ConnectionField4) (x w : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (i j : Fin 4) :
    DifferentiableAt ℝ (fun y => conexaoEm ω w y i j) x := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.derivada_do_caminho` (proof elided · prova elidida)

```lean
theorem derivada_do_caminho (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    HasDerivAt (caminho E ω x u w) ((aoLongo E x u + conexaoEm ω u x * E x) *ᵥ w) 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.caminho_na_origem` (proof elided · prova elidida)

```lean
theorem caminho_na_origem (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    caminho E ω x u w 0 = E x *ᵥ (u + w) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.o_hiato_e_a_torcao` (proof elided · prova elidida)

> ★★★ O HIATO DO PARALELOGRAMO: na origem os dois caminhos coincidem, e a primeira ordem da diferença é a torção
> de Cartan.

```lean
theorem o_hiato_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    caminho E ω x u w 0 = caminho E ω x w u 0 ∧
    HasDerivAt (fun s => caminho E ω x u w s - caminho E ω x w u s) (torcao E ω x u w) 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_volta_e_a_curvatura` (proof elided · prova elidida)

> ★★★ A VOLTA FECHADA ATÉ A SEGUNDA ORDEM: `1 + s²·R(u,w) + o(s²)`; a primeira ordem é zero.

```lean
theorem a_volta_e_a_curvatura (ω : ConnectionField4) (x u w : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    Jato (volta ω x u w) 1 0 (curvatura ω x u w) := …
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.relogioC`

> O relógio como aplicação contínua.

```lean
def relogioC : Coordinate4 →L[ℝ] Matrix n n ℂ := LinearMap.toContinuousLinearMap L.relogio
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.relogioC_apply` (proof elided · prova elidida)

```lean
@[simp] theorem relogioC_apply (c : Coordinate4) : relogioC L c = L.relogio c := …
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.cocicloDoParalelogramo`

> [DEF] O COCICLO DO PARALELOGRAMO: `[Dρ(u depois w) : Dρ(w depois u)]_t`, os dois caminhos lidos em `x`.

```lean
def cocicloDoParalelogramo (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) (s : ℝ) :
    ℝ → Matrix n n ℂ := L.cociclo (caminho E ω x u w s) (caminho E ω x w u s)
```

**def** `TGLExt.ATorcaoEACurvaturaPeloCociclo.cocicloDaVolta`

> [DEF] O COCICLO DA VOLTA: `[Dρ_v(depois da volta) : Dρ_v]_t`, a perna `v` comparada consigo mesma depois de uma
> volta fechada de lado `s`.

```lean
def cocicloDaVolta (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4) (s : ℝ) :
    ℝ → Matrix n n ℂ := L.cociclo (volta ω x u w s *ᵥ (E x *ᵥ v)) (E x *ᵥ v)
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_primeira_ordem_e_a_torcao` (proof elided · prova elidida)

> ★★★★★ **A PRIMEIRA ORDEM DO COCICLO É A TORÇÃO DE CARTAN.** Em `s = 0` o cociclo do paralelogramo é trivial; a
> primeira ordem do seu gerador é `−Σ_a T^a(u,w) P_a`.

```lean
theorem a_primeira_ordem_e_a_torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    (∀ t, cocicloDoParalelogramo L E ω x u w 0 t = 1) ∧
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) (-(L.relogio (torcao E ω x u w))) 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_segunda_ordem_e_a_curvatura` (proof elided · prova elidida)

> ★★★★★ **A SEGUNDA ORDEM DO COCICLO É A CURVATURA.** Em `s = 0` o cociclo da volta é trivial, a primeira ordem do
> gerador é zero, e a segunda é `−Σ_a (R(u,w) e_v)^a P_a`.

```lean
theorem a_segunda_ordem_e_a_curvatura (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    (∀ t, cocicloDaVolta L E ω x u w v 0 t = 1) ∧
    HasDerivAt (fun s => gerador (cocicloDaVolta L E ω x u w v s)) 0 0 ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0)
      (𝓝 (-(L.relogio (curvatura ω x u w *ᵥ (E x *ᵥ v))))) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_torcao_na_primeira_e_a_curvatura_na_segunda` (proof elided · prova elidida)

> ★★★★★ **A TORÇÃO NA 1ª ORDEM E A CURVATURA NA 2ª**, num só enunciado: os dois geradores, em todo ponto onde a tétrada e a
> conexão são deriváveis, em todo plano `(u, w)` e em toda perna `v`.

```lean
theorem a_torcao_na_primeira_e_a_curvatura_na_segunda (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (u w v : Coordinate4) :
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) (-(L.relogio (torcao E ω x u w))) 0 ∧
    HasDerivAt (fun s => gerador (cocicloDaVolta L E ω x u w v s)) 0 0 ∧
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0)
      (𝓝 (-(L.relogio (curvatura ω x u w *ᵥ (E x *ᵥ v))))) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.relogio_contrario` (proof elided · prova elidida)

```lean
theorem relogio_contrario (c d : Coordinate4) :
    relogioDe (L.estado c) - relogioDe (L.estado d) = L.relogio (c - d) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.logRho_estado` (proof elided · prova elidida)

```lean
theorem logRho_estado (c : Coordinate4) : logRho (L.estado c) = -(relogioC L c) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_ordem_entre_pernas` (proof elided · prova elidida)

> Ordem `p(s)` do cociclo entre duas pernas que tendem à mesma perna `c₀`, para todo `t`.

```lean
theorem a_ordem_entre_pernas {c d : ℝ → Coordinate4} {c0 X : Coordinate4} {p : ℝ → ℝ} {l : Filter ℝ}
    (hc : Tendsto c l (𝓝 c0)) (hd : Tendsto d l (𝓝 c0)) (hX : Tendsto (fun s => (p s)⁻¹ • (c s - d s)) l (𝓝 X))
    (t : ℝ) :
    Tendsto (fun s => (p s)⁻¹ • (L.cociclo (c s) (d s) t - 1)) l
      (𝓝 ((-Complex.I) • mediaModular (L.estado c0) (L.relogio X) t)) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_torcao_no_cociclo_inteiro` (proof elided · prova elidida)

> ★★★★ A TORÇÃO NO COCICLO INTEIRO: para todo `t`, `(u_s(t) − 1)/s → −i ∫₀ᵗ σ_r(Σ_a T^a(u,w) P_a) dr`, com `σ` o fluxo
> modular do estado da perna `u + w` em `x`.

```lean
theorem a_torcao_no_cociclo_inteiro (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (t : ℝ) :
    Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
      (𝓝 ((-Complex.I) • mediaModular (L.estado (E x *ᵥ (u + w))) (L.relogio (torcao E ω x u w)) t)) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_curvatura_no_cociclo_inteiro` (proof elided · prova elidida)

> ★★★★ A CURVATURA NO COCICLO INTEIRO: para todo `t`, `(u_s(t) − 1)/s² → −i ∫₀ᵗ σ_r(Σ_a (R(u,w)e_v)^a P_a) dr`.

```lean
theorem a_curvatura_no_cociclo_inteiro (E : TensorField4) (ω : ConnectionField4) (x u w v : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) (t : ℝ) :
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
      (𝓝 ((-Complex.I) • mediaModular (L.estado (E x *ᵥ v)) (L.relogio (curvatura ω x u w *ᵥ (E x *ᵥ v))) t)) := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_primeira_ordem_nula_sse` (proof elided · prova elidida)

> ★★★ A PRIMEIRA ORDEM É NULA se e só se a torção é nula.

```lean
theorem a_primeira_ordem_nula_sse (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) :
    HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) 0 0 ↔ torcao E ω x u w = 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_segunda_ordem_nula_sse` (proof elided · prova elidida)

> ★★★ A SEGUNDA ORDEM É NULA em todas as pernas se e só se a curvatura é nula.

```lean
theorem a_segunda_ordem_nula_sse (E D : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4)
    (hED : E x * D x = 1) (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x) :
    (∀ v, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0) (𝓝 0)) ↔
      curvatura ω x u w = 0 := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_primeira_ordem_determina` (proof elided · prova elidida)

> ★★★ A TORÇÃO É LIDA DE VOLTA: se a primeira ordem é o relógio de `−Θ`, então `Θ` é a torção.

```lean
theorem a_primeira_ordem_determina (E : TensorField4) (ω : ConnectionField4) (x u w Θ : Coordinate4)
    (hE : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x)
    (h : HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) (-(L.relogio Θ)) 0) :
    Θ = torcao E ω x u w := …
```

**theorem** `TGLExt.ATorcaoEACurvaturaPeloCociclo.a_segunda_ordem_determina` (proof elided · prova elidida)

> ★★★ A CURVATURA É LIDA DE VOLTA: se a segunda ordem é o relógio de `−Q`, então `Q = R(u,w)e_v`.

```lean
theorem a_segunda_ordem_determina (E : TensorField4) (ω : ConnectionField4) (x u w v Q : Coordinate4)
    (hω : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x)
    (h : Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x u w v s)) (𝓝[≠] 0)
      (𝓝 (-(L.relogio Q)))) :
    Q = curvatura ω x u w *ᵥ (E x *ᵥ v) := …
```

### `TGLExt.ATorcaoNaLuz` · v421 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATorcaoNaLuz.lean)

> # A torção na luz: o que a antissimetria mata e o que a torção da Ponte ainda faz
>
> Leitura [ONTO]: o cone é absoluto. `T^λ_{μν} ẋ^μ ẋ^ν = 0`, porque `T` é antissimétrica em
> `(μν)` e `ẋ^μ ẋ^ν` é simétrico. Que a torção não desvie autoparalelos só vale quando a parte
> simétrica da conexão é o símbolo de Christoffel, isto é, quando a contorção não tem parte simétrica (torção
> totalmente antissimétrica, a axial). A torção da Ponte Einstein–Cartan–Miguel é o caso oposto:
> é tracial, a sua parte axial é nula (`TracialTorsion.torsion_axial_zero`), e a contorção
> `K^a_{bc} = δ^a_b A_c − g_{bc} A^a` (`TracialTorsion.Kmix`) TEM parte simétrica.
>
> * ★★ `a_antissimetria_mata_o_simetrico`: `Σ_{ab} T_{ab} S_{ab} = 0` para `T` antissimétrico e
>   `S` simétrico.
> * ★ `a_torcao_nao_entra_na_trajetoria`: `Σ_{bc} T^a_{bc} v^b v^c = 0` para a torção tracial do
>   kernel, e para toda torção antissimétrica.
> * ★★ `a_contorcao_tracial_na_trajetoria`: `Σ_{bc} K^a_{bc} v^b v^c = v^a (A·v) − g(v,v) A^a`.
> * ★★★ `na_luz_a_torcao_da_ponte_so_reparametriza`: se `g(v,v) = 0` (vetor nulo), o desvio é
>   `(A·v) v`, paralelo a `v`: o autoparalelo nulo é a mesma curva que a geodésica nula, com
>   outro parâmetro, com `κ(λ) = −A·ẋ`. A luz não é desviada pela torção da Ponte.
> * ★★★ `fora_da_luz_so_nao_desvia_ao_longo_de_A`: se `g(v,v) ≠ 0` e o desvio é paralelo a `v`,
>   então `A^a` é paralelo a `v`.
> * ★★ `a_torcao_da_ponte_desvia_o_massivo`: em Minkowski, com `A = (0,1,0,0)` e `v = (1,0,0,0)`,
>   o desvio não é paralelo a `v`: fora do cone, a torção da Ponte desvia.
> * ★ `a_parte_axial_nao_desvia`: se a contorção é antissimétrica nos dois índices de baixo, o
>   desvio é zero; não é o caso da Ponte.
> * `no_spin_a_torcao_entra`: no transporte de um vetor de spin `S`,
>   `Σ_{bc} T^a_{bc} x^b S^c = x^a (A·S) − S^a (A·x)`: a torção morde o spin.
>
> O que NÃO está aqui. A equação dos autoparalelos é escrita no nível da aceleração (o termo de
> conexão contraído com a velocidade); que uma curva com `ẍ + Γ̊ ẋ ẋ = κ ẋ` seja uma geodésica
> reparametrizada é fato clássico de EDO, não tipado aqui. Em Einstein–Cartan, partícula de teste
> sem spin segue a geodésica da métrica (pela conservação), não necessariamente o autoparalelo:
> isso também não é tipado. A escala `ℓ` da amplitude segue [INPUT]. `AFronteira` segue [OPEN].
> Sem sorry, sem axiom.

**theorem** `TGLExt.ATorcaoNaLuz.a_antissimetria_mata_o_simetrico` (proof elided · prova elidida)

> ★★ A antissimetria mata o simétrico.

```lean
theorem a_antissimetria_mata_o_simetrico (T S : ι → ι → ℝ) (hT : ∀ a b, T a b = - T b a)
    (hS : ∀ a b, S a b = S b a) : ∑ a, ∑ b, T a b * S a b = 0 := …
```

**theorem** `TGLExt.ATorcaoNaLuz.a_torcao_antissimetrica_nao_entra` (proof elided · prova elidida)

> ★ A torção (antissimétrica nos índices de baixo) não entra na trajetória.

```lean
theorem a_torcao_antissimetrica_nao_entra (T : ι → ι → ι → ℝ) (hT : ∀ a b c, T a b c = - T a c b)
    (v : ι → ℝ) (a : ι) : ∑ b, ∑ c, T a b c * (v b * v c) = 0 := …
```

**theorem** `TGLExt.ATorcaoNaLuz.a_torcao_nao_entra_na_trajetoria` (proof elided · prova elidida)

> ★ A torção tracial do kernel não entra na trajetória.

```lean
theorem a_torcao_nao_entra_na_trajetoria (A v : ι → ℝ) (a : ι) :
    ∑ b, ∑ c, torsion A a b c * (v b * v c) = 0 := …
```

**def** `TGLExt.ATorcaoNaLuz.pareia`

> O produto `A·v` (covetor contra vetor).

```lean
def pareia (A v : ι → ℝ) : ℝ := ∑ c, A c * v c
```

**def** `TGLExt.ATorcaoNaLuz.quadrado`

> A norma de Lorentz `g(v, v)`.

```lean
def quadrado (g : ι → ι → ℝ) (v : ι → ℝ) : ℝ := ∑ b, ∑ c, g b c * (v b * v c)
```

**def** `TGLExt.ATorcaoNaLuz.desvio`

> O desvio da trajetória pela contorção: `Σ_{bc} K^a_{bc} v^b v^c`.

```lean
def desvio (g gi : ι → ι → ℝ) (A v : ι → ℝ) (a : ι) : ℝ :=
  ∑ b, ∑ c, Kmix g gi A a b c * (v b * v c)
```

**theorem** `TGLExt.ATorcaoNaLuz.a_contorcao_tracial_na_trajetoria` (proof elided · prova elidida)

> ★★ A contorção tracial na trajetória: `v^a (A·v) − g(v,v) A^a`.

```lean
theorem a_contorcao_tracial_na_trajetoria (g gi : ι → ι → ℝ) (A v : ι → ℝ) (a : ι) :
    desvio g gi A v a = v a * pareia A v - quadrado g v * raise gi A a := …
```

**theorem** `TGLExt.ATorcaoNaLuz.na_luz_a_torcao_da_ponte_so_reparametriza` (proof elided · prova elidida)

> ★★★ NA LUZ A TORÇÃO DA PONTE SÓ REPARAMETRIZA: para `v` nulo, o desvio é `(A·v) v`.

```lean
theorem na_luz_a_torcao_da_ponte_so_reparametriza (g gi : ι → ι → ℝ) (A v : ι → ℝ)
    (hnulo : quadrado g v = 0) : ∀ a, desvio g gi A v a = pareia A v * v a := …
```

**theorem** `TGLExt.ATorcaoNaLuz.fora_da_luz_so_nao_desvia_ao_longo_de_A` (proof elided · prova elidida)

> ★★★ Fora da luz, só não desvia quem anda ao longo de `A`.

```lean
theorem fora_da_luz_so_nao_desvia_ao_longo_de_A (g gi : ι → ι → ℝ) (A v : ι → ℝ)
    (hq : quadrado g v ≠ 0) (κ : ℝ) (hpar : ∀ a, desvio g gi A v a = κ * v a) :
    ∀ a, raise gi A a = ((pareia A v - κ) / quadrado g v) * v a := …
```

**def** `TGLExt.ATorcaoNaLuz.etaM`

> A métrica de Minkowski em `Fin 4`: `diag(−1, 1, 1, 1)`.

```lean
def etaM (i j : Fin 4) : ℝ := if i = j then (if i = 0 then -1 else 1) else 0
```

**theorem** `TGLExt.ATorcaoNaLuz.a_torcao_da_ponte_desvia_o_massivo` (proof elided · prova elidida)

> ★★ A TORÇÃO DA PONTE DESVIA O MASSIVO: em Minkowski, `A = (0,1,0,0)`, `v = (1,0,0,0)`
>     (tipo tempo): o desvio não é paralelo a `v`.

```lean
theorem a_torcao_da_ponte_desvia_o_massivo :
    ¬ ∃ κ : ℝ, ∀ a, desvio etaM etaM ![0, 1, 0, 0] ![1, 0, 0, 0] a = κ * (![1, 0, 0, 0] : Fin 4 → ℝ) a := …
```

**theorem** `TGLExt.ATorcaoNaLuz.a_parte_axial_nao_desvia` (proof elided · prova elidida)

> ★ A parte axial não desvia: se a contorção é antissimétrica nos dois índices de baixo, o
>     desvio é zero.

```lean
theorem a_parte_axial_nao_desvia (K : ι → ι → ι → ℝ) (hK : ∀ a b c, K a b c = - K a c b)
    (v : ι → ℝ) (a : ι) : ∑ b, ∑ c, K a b c * (v b * v c) = 0 := …
```

**theorem** `TGLExt.ATorcaoNaLuz.a_ponte_e_o_caso_oposto_ao_do_texto` (proof elided · prova elidida)

> A torção da Ponte não tem parte axial (kernel) E desvia o massivo.

```lean
theorem a_ponte_e_o_caso_oposto_ao_do_texto (g : ι → ι → ℝ) (hg : ∀ i j, g i j = g j i)
    (A : ι → ℝ) :
    (∀ a b c, (g a b * A c - g a c * A b) + (g b c * A a - g b a * A c)
        + (g c a * A b - g c b * A a) = 0) ∧
      ¬ ∃ κ : ℝ, ∀ a, desvio etaM etaM ![0, 1, 0, 0] ![1, 0, 0, 0] a
        = κ * (![1, 0, 0, 0] : Fin 4 → ℝ) a := …
```

**theorem** `TGLExt.ATorcaoNaLuz.no_spin_a_torcao_entra` (proof elided · prova elidida)

> No transporte de um vetor de spin, a torção entra: `x^a (A·S) − S^a (A·x)`.

```lean
theorem no_spin_a_torcao_entra (A x S : ι → ℝ) (a : ι) :
    ∑ b, ∑ c, torsion A a b c * (x b * S c) = x a * pareia A S - S a * pareia A x := …
```

**theorem** `TGLExt.ATorcaoNaLuz.a_torcao_some_na_trajetoria_e_morde_no_spin` (proof elided · prova elidida)

> A trajetória e o spin no mesmo enunciado: na trajetória a torção some, no spin não.

```lean
theorem a_torcao_some_na_trajetoria_e_morde_no_spin :
    (∀ (A v : Fin 4 → ℝ) (a : Fin 4), ∑ b, ∑ c, torsion A a b c * (v b * v c) = 0) ∧
      ∑ b, ∑ c, torsion (![1, 0, 0, 0] : Fin 4 → ℝ) 1 b c *
        ((![1, 0, 0, 0] : Fin 4 → ℝ) b * (![0, 1, 0, 0] : Fin 4 → ℝ) c) ≠ 0 := …
```

### `TGLExt.AVariacaoDeRicciEDoVolume` · v421 · 48 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AVariacaoDeRicciEDoVolume.lean)

> ## 1. As identidades nos jatos (álgebra pura, em qualquer dimensão)

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.troca4` (proof elided · prova elidida)

> Troca de índices numa soma quádrupla.

```lean
theorem troca4 (f : ι → ι → ι → ι → ℝ) (σ : ι × ι × ι × ι ≃ ι × ι × ι × ι) (g : ι → ι → ι → ι → ℝ)
    (h : ∀ x, f x.1 x.2.1 x.2.2.1 x.2.2.2 = g (σ x).1 (σ x).2.1 (σ x).2.2.1 (σ x).2.2.2) :
    ∑ a, ∑ b, ∑ c, ∑ d, f a b c d = ∑ a, ∑ b, ∑ c, ∑ d, g a b c d := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.troca3` (proof elided · prova elidida)

> Troca de índices numa soma tripla.

```lean
theorem troca3 (f : ι → ι → ι → ℝ) (σ : ι × ι × ι ≃ ι × ι × ι) (g : ι → ι → ι → ℝ)
    (h : ∀ x, f x.1 x.2.1 x.2.2 = g (σ x).1 (σ x).2.1 (σ x).2.2) :
    ∑ a, ∑ b, ∑ c, f a b c = ∑ a, ∑ b, ∑ c, g a b c := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.palatini_jato` (proof elided · prova elidida)

> ★★★ A IDENTIDADE DE PALATINI NOS JATOS: a contração da variação de Ricci é a divergência do
>     vetor `V^k = g^{bj}C^k_{jb} − g^{bk}C^a_{ab}`, para qualquer variação `C` de uma conexão `Γ`
>     sem torção.

```lean
theorem palatini_jato (G : Matrix ι ι ℝ) (Γ C : ι → Matrix ι ι ℝ) (dC : ι → ι → Matrix ι ι ℝ)
    (ht : ∀ i l j, Γ i l j = Γ j l i) :
    ∑ b, ∑ j, G b j * ∑ a, (dC a j - dC j a + Γ a * C j + C a * Γ j - Γ j * C a - C j * Γ a) a b
      = ∑ k, (∑ b, ∑ j, ((-(Γ k) * G - G * (Γ k)ᵀ) b j * C j k b + G b j * dC k j k b)
          - ∑ b, ((-(Γ k) * G - G * (Γ k)ᵀ) b k * ∑ a, C a a b + G b k * ∑ a, dC k a a b))
        + ∑ k, (∑ a, Γ k a a) * (∑ b, ∑ j, G b j * C j k b - ∑ b, G b k * ∑ a, C a a b) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.divergencia_do_gradiente` (proof elided · prova elidida)

> ★★ A divergência de `H^{kj}∂_jF`: a derivada covariante de `H` e a Hessiana covariante de `F`.

```lean
theorem divergencia_do_gradiente (H : Matrix ι ι ℝ) (Γ X : ι → Matrix ι ι ℝ) (dF : ι → ℝ)
    (ddF : ι → ι → ℝ) (ht : ∀ i l j, Γ i l j = Γ j l i) :
    ∑ k, (∑ j, ((-(Γ k) * H - H * (Γ k)ᵀ + X k) k j * dF j + H k j * ddF k j)
        + (∑ a, Γ k a a) * ∑ j, H k j * dF j)
      = ∑ k, ∑ j, X k k j * dF j + ∑ k, ∑ j, H k j * (ddF k j - ∑ m, Γ k m j * dF m) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.o_vetor_de_palatini` (proof elided · prova elidida)

> ★★ O vetor de Palatini lido na métrica: com `C` = variação de Levi-Civita e `D_i = ∇_i h`,
>     `V^k = ∇_j h^{jk} − g^{kl}∂_l tr h`.

```lean
theorem o_vetor_de_palatini (G : Matrix ι ι ℝ) (D : ι → Matrix ι ι ℝ) (hG : Gᵀ = G)
    (hD : ∀ i, (D i)ᵀ = D i) (C : ι → Matrix ι ι ℝ)
    (hC : ∀ i a b, C i a b = ∑ l, G a l * ((D i l b + D b i l - D l b i) / 2)) (k : ι) :
    ∑ b, ∑ j, G b j * C j k b - ∑ b, G b k * ∑ a, C a a b
      = ∑ j, (G * D j * G - trace (G * D j) • G) k j := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.det_em_linha` (proof elided · prova elidida)

> A derivada do determinante ao longo de uma reta.

```lean
theorem det_em_linha (A B : Matrix ι ι ℝ) (hA : A.det ≠ 0) :
    HasDerivAt (fun t : ℝ => (A + t • B).det) (A.det * trace (A⁻¹ * B)) 0 := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.jacobi` (proof elided · prova elidida)

> ★ JACOBI AO LONGO DE UM CAMINHO: `(det A)′ = det A · tr(A⁻¹A′)`.

```lean
theorem jacobi {A : ℝ → Matrix ι ι ℝ} {A' : Matrix ι ι ℝ} {t : ℝ}
    (h : ∀ i j, HasDerivAt (fun s => A s i j) (A' i j) t) (hA : (A t).det ≠ 0) :
    HasDerivAt (fun s => (A s).det) ((A t).det * trace ((A t)⁻¹ * A')) t := …
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.raiz`

> `√|det g|`.

```lean
noncomputable def raiz (g : TensorField4) (x : Coordinate4) : ℝ := √|(g x).det|
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.inversa`

> A métrica inversa.

```lean
noncomputable def inversa (g : TensorField4) : TensorField4 := fun y => (g y)⁻¹
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.lc`

> A conexão de Levi-Civita da métrica.

```lean
noncomputable def lc (g : TensorField4) : ConnectionField4 := leviCivitaField g (inversa g)
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.det_liso` (proof elided · prova elidida)

```lean
theorem det_liso {A : TensorField4} (hA : SmoothMatrixOn univ A) :
    ContDiffOn ℝ ∞ (fun x => (A x).det) univ := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.adj_lisa` (proof elided · prova elidida)

```lean
theorem adj_lisa {A : TensorField4} (hA : SmoothMatrixOn univ A) :
    SmoothMatrixOn univ (fun x => (A x).adjugate) := …
```

**structure** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica`

> Métrica lisa, simétrica e não degenerada em todo o domínio (uma carta inteira).

```lean
structure Metrica (g : TensorField4) : Prop where
  lisa : SmoothMatrixOn univ g
  sim : ∀ x, (g x)ᵀ = g x
  reg : ∀ x, (g x).det ≠ 0
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.un` (proof elided · prova elidida)

```lean
theorem un (hg : Metrica g) (x : Coordinate4) : IsUnit (g x) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.esq` (proof elided · prova elidida)

```lean
theorem esq (hg : Metrica g) (x : Coordinate4) : (g x)⁻¹ * g x = 1 := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.dir` (proof elided · prova elidida)

```lean
theorem dir (hg : Metrica g) (x : Coordinate4) : g x * (g x)⁻¹ = 1 := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.inv_sim` (proof elided · prova elidida)

```lean
theorem inv_sim (hg : Metrica g) (x : Coordinate4) : ((g x)⁻¹)ᵀ = (g x)⁻¹ := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.inv_lisa` (proof elided · prova elidida)

```lean
theorem inv_lisa (hg : Metrica g) : SmoothMatrixOn univ (inversa g) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.lc_lisa` (proof elided · prova elidida)

```lean
theorem lc_lisa (hg : Metrica g) : SmoothConnectionOn univ (lc g) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.lc_torcao` (proof elided · prova elidida)

```lean
theorem lc_torcao (hg : Metrica g) (x : Coordinate4) (i l j : Fin 4) :
    lc g x i l j = lc g x j l i := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.lc_compativel` (proof elided · prova elidida)

```lean
theorem lc_compativel (hg : Metrica g) : MetricCompatibleOn univ g (lc g) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.jato` (proof elided · prova elidida)

> `∂_k g = Γ_kᵀ g + g Γ_k`.

```lean
theorem jato (hg : Metrica g) (x : Coordinate4) (k : Fin 4) :
    tensorFieldJet g x k = (lc g x k)ᵀ * g x + g x * lc g x k := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.jato_inv` (proof elided · prova elidida)

> `∂_k g⁻¹ = −Γ_k g⁻¹ − g⁻¹Γ_kᵀ`.

```lean
theorem jato_inv (hg : Metrica g) (x : Coordinate4) (k : Fin 4) :
    tensorFieldJet (inversa g) x k = -lc g x k * inversa g x - inversa g x * (lc g x k)ᵀ := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.parcial` (proof elided · prova elidida)

> A derivada parcial como derivada ao longo da reta coordenada.

```lean
theorem parcial {f : Coordinate4 → ℝ} {x : Coordinate4} (hf : DifferentiableAt ℝ f x) (k : Fin 4) :
    HasDerivAt (fun s : ℝ => f (x + s • Pi.single k 1)) (coordinatePartial f x k) 0 := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.parcial_eq` (proof elided · prova elidida)

> E a volta: a derivada na reta é a derivada parcial.

```lean
theorem parcial_eq {f : Coordinate4 → ℝ} {x : Coordinate4} (hf : DifferentiableAt ℝ f x) {k : Fin 4}
    {c : ℝ} (h : HasDerivAt (fun s : ℝ => f (x + s • Pi.single k 1)) c 0) :
    coordinatePartial f x k = c := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.raiz_do_modulo` (proof elided · prova elidida)

> `(√|d|)′ = ½√|d|·(d′/d)`.

```lean
theorem raiz_do_modulo {d : ℝ → ℝ} {T t : ℝ} (h : HasDerivAt d (d t * T) t) (h0 : d t ≠ 0) :
    HasDerivAt (fun s => √|d s|) (1 / 2 * √|d t| * T) t := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.raiz_lisa` (proof elided · prova elidida)

```lean
theorem Metrica.raiz_lisa {g : TensorField4} (hg : Metrica g) : ContDiff ℝ ∞ (raiz g) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.Metrica.raiz_pos` (proof elided · prova elidida)

```lean
theorem Metrica.raiz_pos {g : TensorField4} (hg : Metrica g) (x : Coordinate4) : 0 < raiz g x := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.dif` (proof elided · prova elidida)

> Campos lisos: as entradas são diferenciáveis.

```lean
theorem dif {A : TensorField4} (hA : SmoothMatrixOn univ A) (x : Coordinate4) (a b : Fin 4) :
    DifferentiableAt ℝ (fun y => A y a b) x := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.a_derivada_do_volume` (proof elided · prova elidida)

> ★★ A DERIVADA DO VOLUME: `∂_k√|g| = √|g|·Γ^a_{ka}`.

```lean
theorem a_derivada_do_volume {g : TensorField4} (hg : Metrica g) (x : Coordinate4) (k : Fin 4) :
    coordinatePartial (raiz g) x k = raiz g x * ∑ a, lc g x k a a := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.a_variacao_do_volume` (proof elided · prova elidida)

> ★★ A VARIAÇÃO DO VOLUME: `δ√|g| = ½√|g|·tr(g⁻¹h)`.

```lean
theorem a_variacao_do_volume {g : TensorField4} (hg : Metrica g) (h : TensorField4)
    (x : Coordinate4) :
    HasDerivAt (fun t => raiz (metricPerturbation g h t) x)
      (1 / 2 * raiz g x * trace ((g x)⁻¹ * h x)) 0 := …
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.dlc`

> A variação da conexão.

```lean
noncomputable def dlc (g h : TensorField4) : ConnectionField4 := metricConnectionVariation g h
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.cov`

> `∇_k h`.

```lean
noncomputable def cov (g h : TensorField4) (x : Coordinate4) (k : Fin 4) : Tensor4 :=
  covariantTensorJet (h x) (tensorFieldJet h x) (lc g x) k
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.vetor`

> `V^k = g^{bj}δΓ^k_{jb} − g^{bk}δΓ^a_{ab}`.

```lean
noncomputable def vetor (g h : TensorField4) (x : Coordinate4) (k : Fin 4) : ℝ :=
  ∑ b, ∑ j, inversa g x b j * dlc g h x j k b - ∑ b, inversa g x b k * ∑ a, dlc g h x a a b
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.reverso`

> `h^{ij} − g^{ij} tr h`.

```lean
noncomputable def reverso (g h : TensorField4) (x : Coordinate4) : Tensor4 :=
  inversa g x * h x * inversa g x - trace (inversa g x * h x) • inversa g x
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.hess`

> A Hessiana covariante `∇_k∇_jF = ∂_k∂_jF − Γ^m_{kj}∂_mF`.

```lean
noncomputable def hess (g : TensorField4) (F : Coordinate4 → ℝ) (x : Coordinate4) : Tensor4 :=
  fun k j => coordinatePartial (fun y => coordinatePartial F y j) x k
    - ∑ m, lc g x k m j * coordinatePartial F x m
```

**def** `TGLExt.AVariacaoDeRicciEDoVolume.fluxo`

> O fluxo que a integração por partes joga na borda.

```lean
noncomputable def fluxo (g h : TensorField4) (F : Coordinate4 → ℝ) (x : Coordinate4) (k : Fin 4) : ℝ :=
  raiz g x * (F x * vetor g h x k - ∑ j, reverso g h x k j * coordinatePartial F x j)
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.a_variacao_da_conexao` (proof elided · prova elidida)

> A variação da conexão em derivadas covariantes: `δΓ^a_{ib} = ½g^{al}(∇_ih_{lb} + ∇_bh_{il} − ∇_lh_{bi})`.

```lean
theorem a_variacao_da_conexao {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hs : ∀ x, (h x)ᵀ = h x) (x : Coordinate4) (i a b : Fin 4) :
    dlc g h x i a b
      = ∑ l, inversa g x a l * ((cov g h x i l b + cov g h x b i l - cov g h x l b i) / 2) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.cov_sim` (proof elided · prova elidida)

```lean
theorem cov_sim {g h : TensorField4} (hs : ∀ x, (h x)ᵀ = h x) (x : Coordinate4) (k : Fin 4) :
    (cov g h x k)ᵀ = cov g h x k := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.o_vetor` (proof elided · prova elidida)

> ★★ O vetor de Palatini lido em `h`.

```lean
theorem o_vetor {g : TensorField4} (hg : Metrica g) {h : TensorField4} (hs : ∀ x, (h x)ᵀ = h x)
    (x : Coordinate4) (k : Fin 4) :
    vetor g h x k = ∑ j, (inversa g x * cov g h x j * inversa g x
      - trace (inversa g x * cov g h x j) • inversa g x) k j := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.dlc_lisa` (proof elided · prova elidida)

```lean
theorem dlc_lisa {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) : SmoothConnectionOn univ (dlc g h) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.traco_liso` (proof elided · prova elidida)

```lean
theorem traco_liso {A : TensorField4} (hA : SmoothMatrixOn univ A) :
    ContDiffOn ℝ ∞ (fun x => trace (A x)) univ := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.reverso_liso` (proof elided · prova elidida)

```lean
theorem reverso_liso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) : SmoothMatrixOn univ (reverso g h) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.a_derivada_do_reverso` (proof elided · prova elidida)

> `∂_k(h^{ij} − g^{ij}tr h)`: a parte da conexão e a derivada covariante.

```lean
theorem a_derivada_do_reverso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) (x : Coordinate4) (k : Fin 4) :
    tensorFieldJet (reverso g h) x k
      = -(lc g x k) * reverso g h x - reverso g h x * (lc g x k)ᵀ
        + (inversa g x * cov g h x k * inversa g x - trace (inversa g x * cov g h x k) • inversa g x) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.vetor_liso` (proof elided · prova elidida)

```lean
theorem vetor_liso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) (k : Fin 4) : ContDiffOn ℝ ∞ (fun x => vetor g h x k) univ := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.parcial_lisa` (proof elided · prova elidida)

```lean
theorem parcial_lisa {F : Coordinate4 → ℝ} (hF : ContDiff ℝ ∞ F) (j : Fin 4) :
    ContDiff ℝ ∞ (fun x => coordinatePartial F x j) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.fluxo_liso` (proof elided · prova elidida)

```lean
theorem fluxo_liso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) {F : Coordinate4 → ℝ} (hF : ContDiff ℝ ∞ F) (k : Fin 4) :
    ContDiff ℝ ∞ (fun x => fluxo g h F x k) := …
```

**theorem** `TGLExt.AVariacaoDeRicciEDoVolume.palatini_com_coeficiente` (proof elided · prova elidida)

> ★★★★ PALATINI COM COEFICIENTE VARIÁVEL: para qualquer `F` lisa,
>     `∂_k fluxo^k = √|g|·(F·g^{ij}δR_{ij} − (h^{kj} − g^{kj}tr h)∇_k∇_jF)`.

```lean
theorem palatini_com_coeficiente {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) (hs : ∀ x, (h x)ᵀ = h x) {F : Coordinate4 → ℝ}
    (hF : ContDiff ℝ ∞ F) (x : Coordinate4) :
    ∑ k, coordinatePartial (fun y => fluxo g h F y k) x k
      = raiz g x * (F x * ∑ b, ∑ j, inversa g x b j * ricciVariation (lc g) (dlc g h) x b j
          - ∑ k, ∑ j, reverso g h x k j * hess g F x k j) := …
```

### `TGLExt.AVariacaoNaMetrica` · v421 · 43 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AVariacaoNaMetrica.lean)

> ## 1. Análise: a borda some e a derivada entra na integral

**theorem** `TGLExt.AVariacaoNaMetrica.sem_borda` (proof elided · prova elidida)

> ★ SEM BORDA: a integral de uma derivada de suporte compacto é zero.

```lean
theorem sem_borda {f : (Fin 4 → ℝ) → ℝ} (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) (v : Fin 4 → ℝ) :
    ∫ x, fderiv ℝ f x v = 0 := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.derivada_sob_a_integral` (proof elided · prova elidida)

> ★★ A DERIVADA ENTRA NA INTEGRAL, para uma família lisa que só muda dentro de um compacto.

```lean
theorem derivada_sob_a_integral {D : ℝ × (Fin 4 → ℝ) → ℝ} {W : Set (ℝ × (Fin 4 → ℝ))} (hW : IsOpen W)
    (hD : ContDiffOn ℝ ∞ D W) {K : Set (Fin 4 → ℝ)} (hK : IsCompact K) (h0 : ∀ x, ((0 : ℝ), x) ∈ W)
    (hoff : ∀ t : ℝ, ∀ x ∉ K, (t, x) ∈ W ∧ D (t, x) = D (0, x)) {D' : (Fin 4 → ℝ) → ℝ}
    (hD' : ∀ x, HasDerivAt (fun t => D (t, x)) (D' x) 0) :
    HasDerivAt (fun t : ℝ => ∫ x, (D (t, x) - D (0, x))) (∫ x, D' x) 0 := …
```

**abbrev** `TGLExt.AVariacaoNaMetrica.Entradas`

> As dezesseis entradas da métrica inversa.

```lean
abbrev Entradas := Fin 4 → Fin 4 → ℝ
```

**def** `TGLExt.AVariacaoNaMetrica.contr`

> A contração `A^{ij}B_{ij}`.

```lean
def contr (A B : Tensor4) : ℝ := ∑ i, ∑ j, A i j * B i j
```

**theorem** `TGLExt.AVariacaoNaMetrica.contr_add` (proof elided · prova elidida)

```lean
theorem contr_add (A B C : Tensor4) : contr A (B + C) = contr A B + contr A C := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.contr_sub` (proof elided · prova elidida)

```lean
theorem contr_sub (A B C : Tensor4) : contr A (B - C) = contr A B - contr A C := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.contr_smul` (proof elided · prova elidida)

```lean
theorem contr_smul (c : ℝ) (A B : Tensor4) : contr A (c • B) = c * contr A B := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.smul_contr` (proof elided · prova elidida)

```lean
theorem smul_contr (c : ℝ) (A B : Tensor4) : contr (c • A) B = c * contr A B := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.contr_traco` (proof elided · prova elidida)

```lean
theorem contr_traco (A B : Tensor4) : contr A B = trace (A * Bᵀ) := …
```

**def** `TGLExt.AVariacaoNaMetrica.escalar`

> O escalar de Ricci da métrica.

```lean
noncomputable def escalar (g : TensorField4) (x : Coordinate4) : ℝ :=
  coordinateScalarCurvature (inversa g) (lc g) x
```

**def** `TGLExt.AVariacaoNaMetrica.einstein`

> O tensor de Einstein `G = Ric − ½R·g` da métrica.

```lean
noncomputable def einstein (g : TensorField4) (x : Coordinate4) : Tensor4 :=
  geometricEinsteinTensor g (inversa g) (lc g) x
```

**def** `TGLExt.AVariacaoNaMetrica.caixa`

> `□F = g^{ij}∇_i∇_jF`.

```lean
noncomputable def caixa (g : TensorField4) (F : Coordinate4 → ℝ) (x : Coordinate4) : ℝ :=
  contr (inversa g x) (hess g F x)
```

**def** `TGLExt.AVariacaoNaMetrica.dens`

> A densidade `√|g|·(F·R + ℓ(x, g⁻¹))`.

```lean
noncomputable def dens (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g : TensorField4)
    (x : Coordinate4) : ℝ := raiz g x * (F x * escalar g x + l x fun i j => inversa g x i j)
```

**def** `TGLExt.AVariacaoNaMetrica.acao`

> A ação relativa `S[g + t·h] − S[g]`.

```lean
noncomputable def acao (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g h : TensorField4)
    (t : ℝ) : ℝ := ∫ x, (dens F l (metricPerturbation g h t) x - dens F l g x)
```

**structure** `TGLExt.AVariacaoNaMetrica.Variacao`

> Variação admissível da métrica: lisa, simétrica, de suporte compacto.

```lean
structure Variacao (h : TensorField4) : Prop where
  lisa : SmoothMatrixOn univ h
  sim : ∀ x, (h x)ᵀ = h x
  sup : ∀ i j, HasCompactSupport fun x => h x i j
```

**def** `TGLExt.AVariacaoNaMetrica.Estacionaria`

> A métrica torna a ação estacionária.

```lean
def Estacionaria (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g : TensorField4) : Prop :=
  ∀ h, Variacao h → HasDerivAt (acao F l g h) 0 0
```

**structure** `TGLExt.AVariacaoNaMetrica.Gradiente`

> `P = ∂ℓ/∂g⁻¹` ao longo de `g`: simétrico, contínuo, e dá a derivada de `ℓ` nas direções
>     simétricas.

```lean
structure Gradiente (l : Coordinate4 → Entradas → ℝ) (g P : TensorField4) : Prop where
  lisa : ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => l p.1 p.2
  sim : ∀ x, (P x)ᵀ = P x
  cont : ∀ i j, Continuous fun x => P x i j
  der : ∀ x (M : Tensor4), Mᵀ = M →
    HasDerivAt (fun t : ℝ => l x fun i j => inversa g x i j + t * M i j) (contr M (P x)) 0
```

**def** `TGLExt.AVariacaoNaMetrica.energia`

> O tensor de energia `T_{ij} = ℓ·g_{ij} − 2·∂ℓ/∂g^{ij}`.

```lean
noncomputable def energia (l : Coordinate4 → Entradas → ℝ) (g P : TensorField4) (x : Coordinate4) :
    Tensor4 := (l x fun i j => inversa g x i j) • g x - (2 : ℝ) • P x
```

**def** `TGLExt.AVariacaoNaMetrica.geometrico`

> O lado geométrico `F·G + g·□F − ∇∇F`.

```lean
noncomputable def geometrico (F : Coordinate4 → ℝ) (g : TensorField4) (x : Coordinate4) : Tensor4 :=
  F x • einstein g x + caixa g F x • g x - hess g F x
```

**def** `TGLExt.AVariacaoNaMetrica.sobra`

> O que sobra na ação quando a métrica varia: `½T − (F·G + g□F − ∇∇F)`.

```lean
noncomputable def sobra (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g P : TensorField4)
    (x : Coordinate4) : Tensor4 := (1 / 2 : ℝ) • energia l g P x - geometrico F g x
```

**theorem** `TGLExt.AVariacaoNaMetrica.o_resto_varia` (proof elided · prova elidida)

> A regra da cadeia para `ℓ(x, (g + t·h)⁻¹)`.

```lean
theorem o_resto_varia (hg : Metrica g) (hl : Gradiente l g P) (hs : ∀ x, (h x)ᵀ = h x)
    (x : Coordinate4) :
    HasDerivAt (fun t : ℝ => l x fun i j => inversa (metricPerturbation g h t) x i j)
      (-contr (inversa g x * h x * inversa g x) (P x)) 0 := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.contr_da_metrica` (proof elided · prova elidida)

```lean
theorem contr_da_metrica (hg : Metrica g) (x : Coordinate4) :
    contr (inversa g x * h x * inversa g x) (g x) = trace (inversa g x * h x) := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.contr_do_reverso` (proof elided · prova elidida)

```lean
theorem contr_do_reverso (F : Coordinate4 → ℝ) (x : Coordinate4) :
    ∑ k, ∑ j, reverso g h x k j * hess g F x k j
      = contr (inversa g x * h x * inversa g x) (hess g F x) - trace (inversa g x * h x) * caixa g F x := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.a_variacao_no_ponto` (proof elided · prova elidida)

> ★★★ A VARIAÇÃO EM CADA PONTO: o que multiplica `h`, mais uma divergência.

```lean
theorem a_variacao_no_ponto (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hh : SmoothMatrixOn univ h) (hs : ∀ x, (h x)ᵀ = h x) (x : Coordinate4) :
    HasDerivAt (fun t => dens F l (metricPerturbation g h t) x)
      (raiz g x * contr (inversa g x * h x * inversa g x) (sobra F l g P x)
        + ∑ k, coordinatePartial (fun y => fluxo g h F y k) x k) 0 := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.ricci_conjunto` (proof elided · prova elidida)

> A curvatura de Ricci de uma família conjunta lisa é conjunta lisa.

```lean
theorem ricci_conjunto {W : Set ParameterSpace} (hW : IsOpen W) {G : ℝ → ConnectionField4}
    (hG : JointSmoothConnectionOn W G) (b j : Fin 4) :
    ContDiffOn ℝ ∞ (fun z : ParameterSpace => coordinateRicci (G z.1) z.2 b j) W := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.dens_conjunta` (proof elided · prova elidida)

```lean
theorem dens_conjunta (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hh : SmoothMatrixOn univ h) :
    ContDiffOn ℝ ∞ (fun z : ParameterSpace => dens F l (metricPerturbation g h z.1) z.2)
      (metricNonsingularDomain univ g h) := …
```

**def** `TGLExt.AVariacaoNaMetrica.suporte`

> O suporte compacto da variação.

```lean
def suporte (h : TensorField4) : Set Coordinate4 := ⋃ i, ⋃ j, tsupport fun x => h x i j
```

**theorem** `TGLExt.AVariacaoNaMetrica.Variacao.compacto` (proof elided · prova elidida)

```lean
theorem Variacao.compacto (hh : Variacao h) : IsCompact (suporte h) := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.fora` (proof elided · prova elidida)

```lean
theorem fora {x : Coordinate4} (hx : x ∉ suporte h) : h x = 0 := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.lc_congr` (proof elided · prova elidida)

```lean
theorem lc_congr {U : Set Coordinate4} (hU : IsOpen U) {g' : TensorField4} (he : EqOn g' g U) :
    EqOn (lc g') (lc g) U := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.escalar_congr` (proof elided · prova elidida)

```lean
theorem escalar_congr {U : Set Coordinate4} (hU : IsOpen U) {g' : TensorField4} (he : EqOn g' g U) :
    EqOn (escalar g') (escalar g) U := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.dens_fora` (proof elided · prova elidida)

```lean
theorem dens_fora (hh : Variacao h) (t : ℝ) {x : Coordinate4} (hx : x ∉ suporte h) :
    dens F l (metricPerturbation g h t) x = dens F l g x := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.fluxo_fora` (proof elided · prova elidida)

```lean
theorem fluxo_fora (hh : Variacao h) (F : Coordinate4 → ℝ) (k : Fin 4) {x : Coordinate4}
    (hx : x ∉ suporte h) : fluxo g h F x k = 0 := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.hess_lisa` (proof elided · prova elidida)

```lean
theorem hess_lisa (hg : Metrica g) (hF : ContDiff ℝ ∞ F) : SmoothMatrixOn univ (hess g F) := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.caixa_lisa` (proof elided · prova elidida)

```lean
theorem caixa_lisa (hg : Metrica g) (hF : ContDiff ℝ ∞ F) : ContDiffOn ℝ ∞ (caixa g F) univ := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.einstein_liso` (proof elided · prova elidida)

```lean
theorem einstein_liso (hg : Metrica g) : SmoothMatrixOn univ (einstein g) := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.sobra_continua` (proof elided · prova elidida)

```lean
theorem sobra_continua (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P) (i j : Fin 4) :
    Continuous fun x => sobra F l g P x i j := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.a_primeira_variacao` (proof elided · prova elidida)

> ★★★ A PRIMEIRA VARIAÇÃO DA AÇÃO NA MÉTRICA, com a derivada dentro da integral e sem borda.

```lean
theorem a_primeira_variacao (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hh : Variacao h) :
    HasDerivAt (acao F l g h)
      (∫ x, raiz g x * contr (inversa g x * h x * inversa g x) (sobra F l g P x)) 0 := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.hess_simetrica` (proof elided · prova elidida)

```lean
theorem hess_simetrica (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (x : Coordinate4) :
    (hess g F x)ᵀ = hess g F x := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.einstein_simetrico` (proof elided · prova elidida)

```lean
theorem einstein_simetrico (hg : Metrica g) (x : Coordinate4) : (einstein g x)ᵀ = einstein g x := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.sobra_simetrica` (proof elided · prova elidida)

```lean
theorem sobra_simetrica (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (x : Coordinate4) : (sobra F l g P x)ᵀ = sobra F l g P x := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.a_sobra_se_anula` (proof elided · prova elidida)

> O lema fundamental: se a primeira variação se anula para toda `h` simétrica, a sobra é zero.

```lean
theorem a_sobra_se_anula (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hz : ∀ h, Variacao h →
      ∫ x, raiz g x * contr (inversa g x * h x * inversa g x) (sobra F l g P x) = 0) (x : Coordinate4) :
    sobra F l g P x = 0 := …
```

**theorem** `TGLExt.AVariacaoNaMetrica.a_equacao_da_metrica` (proof elided · prova elidida)

> ★★★★ A EQUAÇÃO DA MÉTRICA: a métrica torna `∫√|g|·(F·R + ℓ)` estacionária se, e só se, em todo
>     ponto `F·G_{ij} + g_{ij}□F − ∇_i∇_jF = ½·T_{ij}`.

```lean
theorem a_equacao_da_metrica (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P) :
    Estacionaria F l g ↔ ∀ x, F x • einstein g x + caixa g F x • g x - hess g F x
      = (1 / 2 : ℝ) • energia l g P x := …
```

