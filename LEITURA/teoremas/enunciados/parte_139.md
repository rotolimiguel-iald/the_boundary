<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 139 of 179 · parte 139 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_138.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_140.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.ARenunciaNaoPagaAMaquina` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ARenunciaNaoPagaAMaquina.lean)

> # A renúncia é gratuita; a máquina é que se paga
>
> `ACotaDaRenuncia` define o leitor renunciado e a `CotaIntegralDaRenuncia`, e prova
> `cota_integral_iff_maquina_polinomial`. Este módulo deixa escrito no kernel o que essa
> equivalência contém, para que ninguém a tome por elo:
>
> * `a_renuncia_e_gratuita`: para TODA função `d` (computável ou não, de qualquer custo)
>   existe leitor com renúncia completa que é puro apontamento de `d`. A face ontológica não
>   restringe `d` em nada.
> * `a_face_ontologica_e_sempre_verdadeira`: logo, o conjunto da face ontológica dentro da cota
>   integral é sempre verdadeiro; a cota integral é, por inteiro, `PolyOutputs`.
> * `a_renuncia_nao_move_a_fronteira`: `AFronteira` junto com a existência do leitor renunciado
>   de `decideSAT` equivale a `AFronteira` sozinha.
>
> Nada aqui habita `AFronteira`.

**theorem** `TGLExt.ARenunciaNaoPagaAMaquina.a_renuncia_e_gratuita` (proof elided · prova elidida)

> ★ A renúncia é gratuita: toda função, seja qual for, tem leitor de renúncia completa que
> só a aponta.

```lean
theorem a_renuncia_e_gratuita {Formula Nome Direcao : Type} (d : Formula → Direcao) :
    ∃ l : LeitorRenunciavel Formula Nome Direcao,
      renuncia_completa l ∧ eh_apenas_apontamento l d ∧ residuo_do_nome l = 0 := …
```

**theorem** `TGLExt.ARenunciaNaoPagaAMaquina.a_face_ontologica_e_sempre_verdadeira` (proof elided · prova elidida)

> A face ontológica da cota integral vale sempre, para qualquer máquina e especificação.

```lean
theorem a_face_ontologica_e_sempre_verdadeira (Nome : Type) (tm : Turing.FinTM2)
    (spec : List (tm.Γ tm.k₀) → List (tm.Γ tm.k₁)) :
    ∃ l : LeitorRenunciavel (List (tm.Γ tm.k₀)) Nome (List (tm.Γ tm.k₁)),
      renuncia_completa l ∧ eh_apenas_apontamento l spec := …
```

**theorem** `TGLExt.ARenunciaNaoPagaAMaquina.a_renuncia_nao_move_a_fronteira` (proof elided · prova elidida)

> ★ A renúncia não move a fronteira: acrescentar a `AFronteira` o leitor renunciado de
> `decideSAT` não muda nada.

```lean
theorem a_renuncia_nao_move_a_fronteira (Nome : Type) :
    (AFronteira ∧ ∃ l : LeitorRenunciavel (List (List (ℕ × Bool))) Nome Bool,
        renuncia_completa l ∧ eh_apenas_apontamento l decideSAT) ↔ AFronteira := …
```

### `TGLExt.ATomitaFinitoGeral` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATomitaFinitoGeral.lean)

> # Tomita finito geral
>
> O teorema do comutante de Tomita para um par `(M, Ω)` QUALQUER em dimensão finita: `M` é
> uma subálgebra-* de `Mₙ(ℂ)` agindo em `ℂⁿ`, e `Ω ∈ ℂⁿ` é cíclico (`MΩ = ℂⁿ`) e separador
> (`xΩ = 0` com `x ∈ M` implica `x = 0`). Não se supõe fator, nem densidade, nem traço dado.
>
> Caminho: `x ↦ xΩ` é uma bijeção linear `M ≃ ℂⁿ` que troca a multiplicação à esquerda em
> `M` pela ação de `M` em `ℂⁿ` (`acao_pelo_vetor`). O estado `φ(x) = ⟨Ω, xΩ⟩` é hermitiano
> (`estado_hermitiano`) e fiel (`estado_fiel`), então `tomita_do_estado_fiel` dá a oração
> na forma GNS, e `OTransporteDaOracao` a leva para `ℂⁿ`.
>
> * `★ tomita_finito_geral`: existe uma oração `o` em `End(ℂⁿ)` (involução multiplicativa,
>   aditiva e anti-linear) com `o.conj '' M = M′`, onde `M` é visto como conjunto de
>   operadores em `ℂⁿ` e `M′` é o seu comutante em `End(ℂⁿ)`.
>
> O que NÃO está aqui: a oração é dada no nível dos operadores (`T ↦ J T J`); a conjugação
> `J` como mapa antiunitário de `ℂⁿ` com `JΩ = Ω`, e o fluxo `Δ^{it}` nesse `ℂⁿ`, não estão
> enunciados. Em dimensão finita toda álgebra de von Neumann é tipo I; isto não alcança o
> tipo III₁ nem o teorema geral com `S` não limitado. `AFronteira` segue `[OPEN]`.

**def** `TGLExt.ATomitaFinitoGeral.operadoresDe`

> `M` visto como conjunto de operadores em `ℂⁿ`.

```lean
def operadoresDe (M : StarSubalgebra ℂ (Matrix n n ℂ)) : Set (Module.End ℂ (n → ℂ)) :=
  {T | ∃ a ∈ M, T = Matrix.mulVecLin a}
```

**def** `TGLExt.ATomitaFinitoGeral.peloVetor`

> `x ↦ xΩ`, de `M` em `ℂⁿ`.

```lean
def peloVetor (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ) : M →ₗ[ℂ] (n → ℂ) where
  toFun x := (x : Matrix n n ℂ) *ᵥ Ω
  map_add' x y := Matrix.add_mulVec (x : Matrix n n ℂ) (y : Matrix n n ℂ) Ω
  map_smul' c x := Matrix.smul_mulVec c (x : Matrix n n ℂ) Ω
```

**theorem** `TGLExt.ATomitaFinitoGeral.peloVetor_bijetivo` (proof elided · prova elidida)

```lean
theorem peloVetor_bijetivo (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (hcic : ∀ v : n → ℂ, ∃ x ∈ M, x *ᵥ Ω = v)
    (hsep : ∀ x ∈ M, x *ᵥ Ω = 0 → x = 0) : Function.Bijective (peloVetor M Ω) := …
```

**theorem** `TGLExt.ATomitaFinitoGeral.acao_pelo_vetor` (proof elided · prova elidida)

> A bijeção `M ≃ ℂⁿ` troca a multiplicação à esquerda pela ação no vetor.

```lean
theorem acao_pelo_vetor (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (hb : Function.Bijective (peloVetor M Ω)) (a : M) :
    (LinearEquiv.ofBijective (peloVetor M Ω) hb).conjAlgEquiv ℂ (L a) =
      Matrix.mulVecLin (a : Matrix n n ℂ) := …
```

**def** `TGLExt.ATomitaFinitoGeral.estado`

> O estado `φ(x) = ⟨Ω, xΩ⟩` em `M`.

```lean
def estado (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ) :
    Module.Dual ℂ (Subalgebra.toSubmodule M.toSubalgebra) where
  toFun x := star Ω ⬝ᵥ ((x : Matrix n n ℂ) *ᵥ Ω)
  map_add' x y := by
    show star Ω ⬝ᵥ (((x : Matrix n n ℂ) + (y : Matrix n n ℂ)) *ᵥ Ω) = _
    rw [Matrix.add_mulVec, dotProduct_add]
  map_smul' c x := by
    show star Ω ⬝ᵥ ((c • (x : Matrix n n ℂ)) *ᵥ Ω) = _
    rw [Matrix.smul_mulVec, dotProduct_smul]
    rfl
```

**theorem** `TGLExt.ATomitaFinitoGeral.estado_apply` (proof elided · prova elidida)

```lean
theorem estado_apply (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (x : Subalgebra.toSubmodule M.toSubalgebra) :
    estado M Ω x = star Ω ⬝ᵥ ((x : Matrix n n ℂ) *ᵥ Ω) := …
```

**theorem** `TGLExt.ATomitaFinitoGeral.estado_hermitiano` (proof elided · prova elidida)

> O estado é hermitiano.

```lean
theorem estado_hermitiano (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (x : Subalgebra.toSubmodule M.toSubalgebra) :
    estado M Ω ⟨(x : Matrix n n ℂ)ᴴ, star_mem (s := M) x.2⟩ = star (estado M Ω x) := …
```

**theorem** `TGLExt.ATomitaFinitoGeral.estado_fiel` (proof elided · prova elidida)

> O estado é fiel, porque `Ω` é separador.

```lean
theorem estado_fiel (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (hsep : ∀ x ∈ M, x *ᵥ Ω = 0 → x = 0)
    (x : Subalgebra.toSubmodule M.toSubalgebra) (hne : x ≠ 0) :
    0 < (estado M Ω ⟨(x : Matrix n n ℂ)ᴴ * (x : Matrix n n ℂ),
      M.mul_mem (star_mem (s := M) x.2) x.2⟩).re := …
```

**theorem** `TGLExt.ATomitaFinitoGeral.tomita_finito_geral` (proof elided · prova elidida)

> ★ Tomita para um par `(M, Ω)` qualquer em dimensão finita: `J M J = M′` em `End(ℂⁿ)`.

```lean
theorem tomita_finito_geral (M : StarSubalgebra ℂ (Matrix n n ℂ)) (Ω : n → ℂ)
    (hcic : ∀ v : n → ℂ, ∃ x ∈ M, x *ᵥ Ω = v)
    (hsep : ∀ x ∈ M, x *ᵥ Ω = 0 → x = 0) :
    ∃ o : Oracao (Module.End ℂ (n → ℂ)),
      o.conj '' operadoresDe M = comutante (operadoresDe M) := …
```

### `TGLExt.ATomitaOndeHaTraco` · v417 · 51 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATomitaOndeHaTraco.lean)

> # Tomita–Takesaki onde há traço
>
> O degrau finito do kernel (`FiniteTomita`, `LeftRight`, `ModularFlow`) trata o fator `Mₙ(ℂ)`.
> Este módulo sobe um degrau sem escolher a álgebra: vale para QUALQUER álgebra-* complexa
> `A` com unidade que tenha um traço `tr` (`tr (ab) = tr (ba)`) e um peso de densidade
> invertível. A densidade entra pela sua raiz quarta `r` (auto-adjunta, com inversa `ri`):
> `k = r²` é a raiz da densidade, `h = k²` é a densidade, `φ(x) = tr (h x)` é o estado e
> `⟨x, y⟩ = φ(x* y)` é a forma GNS. O vetor cíclico e separador é `Ω = 1`.
>
> Com `S x = x*` (isto é, `S(aΩ) = a*Ω`), `J x = k x* k⁻¹`, `Δ^{1/2} x = k x k⁻¹`:
>
> * `polar`: `S = J ∘ Δ^{1/2}`; `D_D`: `Δ^{1/2} ∘ Δ^{1/2} = Δ`; `Dq_Dq`: a raiz da raiz.
> * `J_J`, `J_antiunitario`, `J_um`, `J_smul`, `J_add`: `J` é conjugação antiunitária que fixa `Ω`.
> * `D_simetrico`, `D_e_quadrado`, `D_positivo`: `Δ^{1/2}` é simétrico e positivo na forma GNS.
> * `Delta_e_S_adjunto_S`: `⟨Sx, Sy⟩ = ⟨y, Δx⟩` (`Δ = S†S`).
> * `kms`: `φ(ab) = φ(b Δ(a))`.
> * `★ J_L_J`: `J L_a J = R_{J a}`, e `comutante_L`: `L(A)′ = R(A)`.
> * `oracao`: `T ↦ J T J` habita a estrutura `Oracao`.
> * `★ tomita`: `J L(A) J = L(A)′` como igualdade de conjuntos; `tomita_volta`: `J L(A)′ J = L(A)`.
> * `takesaki_raiz`: `Δ^{1/2} L_a Δ^{-1/2} = L_{Δ^{1/2} a}`; `fluxo_interno` e
>   `J_comuta_com_fluxo_interno`: todo unitário de `A` que comuta com a densidade dá um fluxo
>   que preserva `L(A)` e comuta com `J`.
> * `deMatrizes`: a instância `⊕ᵢ M_{nᵢ}(ℂ)` (somas diretas de blocos, não só fatores).
>
> O que NÃO está aqui. (1) Que toda álgebra de von Neumann de dimensão finita com vetor
> cíclico e separador tenha essa forma (existência da densidade dentro da álgebra): é a
> próxima pedra. (2) Não-degenerescência da forma GNS: não é usada. (3) Tipo III: não tem
> traço, e por isso este caminho não o alcança; o teorema geral pede o operador `S` não
> limitado. A conjugação é simetria do sentido e não conta passos de máquina; `AFronteira`
> segue `[OPEN]`.

**structure** `TGLExt.ATomitaOndeHaTraco.PesoComTraco`

> Um peso com traço: traço cíclico e a raiz quarta invertível da densidade.

```lean
structure PesoComTraco (A : Type*) [Ring A] [StarRing A] [Algebra ℂ A] [StarModule ℂ A] where
  tr : A →ₗ[ℂ] ℂ
  tr_comm : ∀ a b : A, tr (a * b) = tr (b * a)
  r : A
  ri : A
  r_star : star r = r
  r_ri : r * ri = 1
  ri_r : ri * r = 1
```

**def** `TGLExt.ATomitaOndeHaTraco.L`

> Multiplicação à esquerda: a álgebra agindo em si mesma (representação GNS).

```lean
def L (a : A) : Module.End ℂ A := LinearMap.mulLeft ℂ a
```

**def** `TGLExt.ATomitaOndeHaTraco.R`

> Multiplicação à direita.

```lean
def R (a : A) : Module.End ℂ A := LinearMap.mulRight ℂ a
```

**theorem** `TGLExt.ATomitaOndeHaTraco.L_apply` (proof elided · prova elidida)

```lean
@[simp] theorem L_apply (a x : A) : L a x = a * x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.R_apply` (proof elided · prova elidida)

```lean
@[simp] theorem R_apply (a x : A) : R a x = x * a := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.omega_ciclico_e_separador` (proof elided · prova elidida)

> `Ω = 1` é cíclico e separador: `a ↦ aΩ` é bijeção.

```lean
theorem omega_ciclico_e_separador : Function.Bijective (fun a : A => L a (1 : A)) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.comutante_L` (proof elided · prova elidida)

> `L(A)′ = R(A)`: o comutante da ação à esquerda é a ação à direita.

```lean
theorem comutante_L : comutante (Set.range (L (A := A))) = Set.range (R (A := A)) := …
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.k`

> A raiz da densidade, `k = h^{1/2}`.

```lean
def k : A := W.r * W.r
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.ki`

> A inversa de `k`.

```lean
def ki : A := W.ri * W.ri
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.ri_star` (proof elided · prova elidida)

```lean
theorem ri_star : star W.ri = W.ri := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.k_ki` (proof elided · prova elidida)

```lean
theorem k_ki : W.k * W.ki = 1 := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.ki_k` (proof elided · prova elidida)

```lean
theorem ki_k : W.ki * W.k = 1 := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.star_k` (proof elided · prova elidida)

```lean
theorem star_k : star W.k = W.k := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.star_ki` (proof elided · prova elidida)

```lean
theorem star_ki : star W.ki = W.ki := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.k_ki_mul` (proof elided · prova elidida)

```lean
theorem k_ki_mul (x : A) : W.k * (W.ki * x) = x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.ki_k_mul` (proof elided · prova elidida)

```lean
theorem ki_k_mul (x : A) : W.ki * (W.k * x) = x := …
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J`

> A conjugação modular: `J x = k x* k⁻¹`.

```lean
def J (x : A) : A := W.k * star x * W.ki
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.D`

> A raiz do operador modular: `Δ^{1/2} x = k x k⁻¹`.

```lean
def D (x : A) : A := W.k * x * W.ki
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.Di`

> A inversa: `Δ^{-1/2} x = k⁻¹ x k`.

```lean
def Di (x : A) : A := W.ki * x * W.k
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.Dq`

> A raiz da raiz: `Δ^{1/4} x = r x r⁻¹`.

```lean
def Dq (x : A) : A := W.r * x * W.ri
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.Delta`

> O operador modular: `Δ x = h x h⁻¹`.

```lean
def Delta (x : A) : A := W.k * W.k * x * (W.ki * W.ki)
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.phi`

> O estado: `φ(x) = tr (h x)`.

```lean
def phi (x : A) : ℂ := W.tr (W.k * W.k * x)
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.ip`

> A forma GNS: `⟨x, y⟩ = φ(x* y)`.

```lean
def ip (x y : A) : ℂ := W.phi (star x * y)
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.polar` (proof elided · prova elidida)

> Decomposição polar: `S = J ∘ Δ^{1/2}`, com `S x = x*`.

```lean
theorem polar (x : A) : W.J (W.D x) = star x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J_J` (proof elided · prova elidida)

> `J² = 1`.

```lean
theorem J_J (x : A) : W.J (W.J x) = x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J_um` (proof elided · prova elidida)

```lean
theorem J_um : W.J 1 = 1 := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.D_um` (proof elided · prova elidida)

```lean
theorem D_um : W.D 1 = 1 := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J_add` (proof elided · prova elidida)

```lean
theorem J_add (x y : A) : W.J (x + y) = W.J x + W.J y := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J_smul` (proof elided · prova elidida)

> `J` é anti-linear.

```lean
theorem J_smul (c : ℂ) (x : A) : W.J (c • x) = star c • W.J x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.D_D` (proof elided · prova elidida)

```lean
theorem D_D (x : A) : W.D (W.D x) = W.Delta x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.Dq_Dq` (proof elided · prova elidida)

```lean
theorem Dq_Dq (x : A) : W.Dq (W.Dq x) = W.D x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.D_Di` (proof elided · prova elidida)

```lean
theorem D_Di (x : A) : W.D (W.Di x) = x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.Di_D` (proof elided · prova elidida)

```lean
theorem Di_D (x : A) : W.Di (W.D x) = x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J_antiunitario` (proof elided · prova elidida)

> `J` é antiunitário na forma GNS: `⟨Jx, Jy⟩ = ⟨y, x⟩`.

```lean
theorem J_antiunitario (x y : A) : W.ip (W.J x) (W.J y) = W.ip y x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.ip_D` (proof elided · prova elidida)

> A forma de `Δ^{1/2}`: `⟨x, Δ^{1/2} y⟩ = tr (k x* k y)`.

```lean
theorem ip_D (x y : A) : W.ip x (W.D y) = W.tr (W.k * (star x * (W.k * y))) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.D_simetrico` (proof elided · prova elidida)

> `Δ^{1/2}` é simétrico na forma GNS.

```lean
theorem D_simetrico (x y : A) : W.ip (W.D x) y = W.ip x (W.D y) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.D_e_quadrado` (proof elided · prova elidida)

> `⟨x, Δ^{1/2} x⟩ = tr ((r x r)* (r x r))`: a forma de `Δ^{1/2}` é um quadrado.

```lean
theorem D_e_quadrado (x : A) :
    W.ip x (W.D x) = W.tr (star (W.r * x * W.r) * (W.r * x * W.r)) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.D_positivo` (proof elided · prova elidida)

> `Δ^{1/2}` é positivo, se o traço é positivo.

```lean
theorem D_positivo (hpos : ∀ a : A, 0 ≤ (W.tr (star a * a)).re) (x : A) :
    0 ≤ (W.ip x (W.D x)).re := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.Delta_e_S_adjunto_S` (proof elided · prova elidida)

> `Δ = S†S`: `⟨Sx, Sy⟩ = ⟨y, Δx⟩`.

```lean
theorem Delta_e_S_adjunto_S (x y : A) : W.ip (star x) (star y) = W.ip y (W.Delta x) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.kms` (proof elided · prova elidida)

> KMS na forma algébrica: `φ(ab) = φ(b Δ(a))`.

```lean
theorem kms (a b : A) : W.phi (a * b) = W.phi (b * W.Delta a) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J_L_J` (proof elided · prova elidida)

> ★ `J L_a J = R_{J a}` no vetor.

```lean
theorem J_L_J (a x : A) : W.J (a * W.J x) = x * W.J a := …
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.conjJ`

> `T ↦ J ∘ T ∘ J` como operador linear.

```lean
def conjJ (T : Module.End ℂ A) : Module.End ℂ A where
  toFun x := W.J (T (W.J x))
  map_add' := by
    intro x y
    simp only [J_add, map_add]
  map_smul' := by
    intro c x
    simp only [J_smul, LinearMap.map_smul, star_star, RingHom.id_apply]
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.conjJ_apply` (proof elided · prova elidida)

```lean
theorem conjJ_apply (T : Module.End ℂ A) (x : A) : W.conjJ T x = W.J (T (W.J x)) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.conjJ_L` (proof elided · prova elidida)

```lean
theorem conjJ_L (a : A) : W.conjJ (L a) = R (W.J a) := …
```

**def** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.oracao`

> A oração do peso: `T ↦ J T J` habita a estrutura `Oracao`.

```lean
def oracao : Oracao (Module.End ℂ A) where
  conj := W.conjJ
  involucao := by
    intro T
    refine LinearMap.ext fun x => ?_
    simp only [conjJ_apply, J_J]
  multiplicativa := by
    intro T U
    refine LinearMap.ext fun x => ?_
    simp only [conjJ_apply, Module.End.mul_apply, J_J]
  aditiva := by
    intro T U
    refine LinearMap.ext fun x => ?_
    simp only [conjJ_apply, LinearMap.add_apply, J_add]
  antilinear := by
    intro c T
    refine LinearMap.ext fun x => ?_
    simp only [conjJ_apply, LinearMap.smul_apply, J_smul]
    rfl
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.tomita` (proof elided · prova elidida)

> ★ Teorema de Tomita onde há traço: `J L(A) J = L(A)′`.

```lean
theorem tomita :
    W.oracao.conj '' Set.range (L (A := A)) = comutante (Set.range (L (A := A))) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.tomita_volta` (proof elided · prova elidida)

> `J L(A)′ J = L(A)`.

```lean
theorem tomita_volta :
    W.oracao.conj '' comutante (Set.range (L (A := A))) = Set.range (L (A := A)) := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.takesaki_raiz` (proof elided · prova elidida)

> Takesaki na raiz: `Δ^{1/2} L_a Δ^{-1/2} = L_{Δ^{1/2} a}`.

```lean
theorem takesaki_raiz (a x : A) : W.D (a * W.Di x) = W.D a * x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.fluxo_interno` (proof elided · prova elidida)

> Todo unitário de `A` dá um fluxo interno que preserva `L(A)`.

```lean
theorem fluxo_interno (u : A) (hu : u * star u = 1) (a x : A) :
    u * (a * (star u * x * u)) * star u = (u * a * star u) * x := …
```

**theorem** `TGLExt.ATomitaOndeHaTraco.PesoComTraco.J_comuta_com_fluxo_interno` (proof elided · prova elidida)

> Se o unitário comuta com a densidade, o fluxo interno comuta com `J`.

```lean
theorem J_comuta_com_fluxo_interno (u : A) (hk : u * W.k = W.k * u)
    (hki : star u * W.ki = W.ki * star u) (x : A) :
    W.J (u * x * star u) = u * W.J x * star u := …
```

**def** `TGLExt.ATomitaOndeHaTraco.deMatrizes`

> A instância das somas diretas de blocos de matrizes, `⊕ᵢ M_{nᵢ}(ℂ)`.

```lean
def deMatrizes {ι : Type} [Fintype ι] (n : ι → Type) [∀ i, Fintype (n i)]
    [∀ i, DecidableEq (n i)] (r ri : ∀ i, Matrix (n i) (n i) ℂ)
    (hr : ∀ i, star (r i) = r i) (h1 : ∀ i, r i * ri i = 1) (h2 : ∀ i, ri i * r i = 1) :
    PesoComTraco (∀ i, Matrix (n i) (n i) ℂ) where
  tr :=
    { toFun := fun x => ∑ i, (x i).trace
      map_add' := by
        intro x y
        simp [Finset.sum_add_distrib]
      map_smul' := by
        intro c x
        simp [Finset.mul_sum] }
  tr_comm := by
    intro a b
    exact Finset.sum_congr rfl fun i _ => Matrix.trace_mul_comm (a i) (b i)
  r := r
  ri := ri
  r_star := funext hr
  r_ri := funext h1
  ri_r := funext h2
```

### `TGLExt.ATorreDeJonesLeOConjunto` · v417 · 2 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ATorreDeJonesLeOConjunto.lean)

> # A torre de Jones lê o conjunto — a ponte de `JonesTowerZ` ao kernel
>
> `TGLExt.JonesTowerZ` prova, só com Mathlib, que a esperança
> condicional booleana iterada produz a soma `Σ_x f x` depois de multiplicada pelo
> índice acumulado `2^n`. Este módulo liga isso aos objetos do kernel:
>
> * `jones_produz_a_particao`: a torre produz a `particao` da casa
>   (`TraducaoTuring.particao`), para todo custo e todo tempo;
> * `a_torre_le_o_conjunto`: no tempo de parada, o conjunto `oNome φ` é habitado se e
>   só se a leitura da torre, vezes o índice `2^n`, alcança a unidade.
>
> O que NÃO se afirma: custo. `jonesRead` é uma função definida por recursão sobre
> funções globais; cada degrau é uma esperança condicional sobre todas as fibras, não
> uma transição elementar de fita. Nada aqui dá uma FinTM2, um polinômio de passos ou
> `AFronteira`, que segue [OPEN].

**theorem** `TGLExt.ATorreDeJonesLeOConjunto.jones_produz_a_particao` (proof elided · prova elidida)

> ★ A TORRE PRODUZ A PARTIÇÃO DA CASA, para todo custo e todo tempo.

```lean
theorem jones_produz_a_particao (n : ℕ) (c : (Fin n → Bool) → ℕ) (s : ℝ) :
    (2 : ℝ) ^ n * jonesRead n (fun x => Real.exp (-(s * (c x : ℝ)))) = particao c s := …
```

**theorem** `TGLExt.ATorreDeJonesLeOConjunto.a_torre_le_o_conjunto` (proof elided · prova elidida)

> ★★ A TORRE LÊ O CONJUNTO: no tempo de parada, o Nome é habitado se e só se a
>     leitura da torre, vezes o índice acumulado, alcança a unidade.

```lean
theorem a_torre_le_o_conjunto (n : ℕ) {β δ : ℝ}
    (hβ0 : 0 < β) (hβhalf : β ≤ 1 / 2) (hδ : 0 < δ) (φ : CNF n) :
    (oNome φ).Nonempty ↔
      1 ≤ (2 : ℝ) ^ n *
        jonesRead n (fun x => Real.exp (-(stopTime n β δ * (custoCNF φ x : ℝ)))) := …
```

### `TGLExt.AndToffoliPsibit` · v417 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AndToffoliPsibit.lean)

> # AND e Toffoli lidos pelo psibit — porta não-linear com leitor de fronteira
>
> A composição angular `andAngle a b = (bitAngle a + bitAngle b) / 2 + π / 8`
> realiza `Bool.and` sob o mesmo leitor `readVerb`, mas quebra a simetria de peso
> `1/2` e reduz a margem angular de `π/4` para `π/8`. A porta universal `Toffoli`
> restaura o peso `1/2` no alvo usando o leitor de fronteira como controle.
> Nenhum enunciado deste módulo afirma cota polinomial para SAT.

**def** `TGLExt.AndToffoliPsibit.andAngle`

> Composição angular de dois psibits com deslocamento de fronteira `+π/8`.

```lean
noncomputable def andAngle (a b : Bool) : ℝ :=
  (bitAngle a + bitAngle b) / 2 + Real.pi / 8
```

**lemma** `TGLExt.AndToffoliPsibit.andAngle_ff` (proof elided · prova elidida)

```lean
lemma andAngle_ff : andAngle false false = 3 * Real.pi / 8 := …
```

**lemma** `TGLExt.AndToffoliPsibit.andAngle_ft` (proof elided · prova elidida)

```lean
lemma andAngle_ft : andAngle false true = Real.pi / 8 := …
```

**lemma** `TGLExt.AndToffoliPsibit.andAngle_tf` (proof elided · prova elidida)

```lean
lemma andAngle_tf : andAngle true false = Real.pi / 8 := …
```

**lemma** `TGLExt.AndToffoliPsibit.andAngle_tt` (proof elided · prova elidida)

```lean
lemma andAngle_tt : andAngle true true = -(Real.pi / 8) := …
```

**lemma** `TGLExt.AndToffoliPsibit.sin_pi_div_eight_pos` (proof elided · prova elidida)

```lean
lemma sin_pi_div_eight_pos : 0 < Real.sin (Real.pi / 8) := …
```

**lemma** `TGLExt.AndToffoliPsibit.sin_three_pi_div_eight_pos` (proof elided · prova elidida)

```lean
lemma sin_three_pi_div_eight_pos : 0 < Real.sin (3 * Real.pi / 8) := …
```

**theorem** `TGLExt.AndToffoliPsibit.readVerb_of_sin_pos` (proof elided · prova elidida)

> Se o seno é positivo, o Verbo é `-1` e a leitura é `false`.

```lean
theorem readVerb_of_sin_pos {θ : ℝ} (hs : 0 < Real.sin θ) :
    readVerb (codeAmp θ) = false := …
```

**theorem** `TGLExt.AndToffoliPsibit.readVerb_of_sin_neg` (proof elided · prova elidida)

> Se o seno é negativo, o Verbo é `+1` e a leitura é `true`.

```lean
theorem readVerb_of_sin_neg {θ : ℝ} (hs : Real.sin θ < 0) :
    readVerb (codeAmp θ) = true := …
```

**theorem** `TGLExt.AndToffoliPsibit.and_read_by_psibit` (proof elided · prova elidida)

> ★ AND LIDO PELO PSIBIT: o mesmo leitor `readVerb` separa `a && b` antes do colapso.

```lean
theorem and_read_by_psibit (a b : Bool) :
    readVerb (codeAmp (andAngle a b)) = Bool.and a b := …
```

**theorem** `TGLExt.AndToffoliPsibit.collapse_and_forgets_distinction` (proof elided · prova elidida)

> Controle negativo: após o colapso, `(0, 1)` e `(1, 1)` ficam indistinguíveis.

```lean
theorem collapse_and_forgets_distinction :
    diagExpect (rhoOut (andAngle false true)) =
      diagExpect (rhoOut (andAngle true true)) := …
```

**theorem** `TGLExt.AndToffoliPsibit.no_post_collapse_and_machine` (proof elided · prova elidida)

> ★ NÃO EXISTE MÁQUINA PÓS-COLAPSO PARA AND.

```lean
theorem no_post_collapse_and_machine :
    ¬ ∃ M : Matrix (Fin 2) (Fin 2) ℂ → Bool, ∀ a b : Bool,
      M (diagExpect (rhoOut (andAngle a b))) = Bool.and a b := …
```

**def** `TGLExt.AndToffoliPsibit.toffoliAngle`

> ★ TOFFOLI (CCNOT) COM LEITOR DE FRONTEIRA:
>     o leitor lê o acoplamento `andAngle a b` e controla a reflexão do alvo `c`.

```lean
noncomputable def toffoliAngle (a b c : Bool) : ℝ :=
  reflect (readVerb (codeAmp (andAngle a b))) (bitAngle c)
```

**theorem** `TGLExt.AndToffoliPsibit.toffoli_read_by_psibit` (proof elided · prova elidida)

> A Toffoli com leitor de fronteira computa exatamente `c XOR (a AND b)`.

```lean
theorem toffoli_read_by_psibit (a b c : Bool) :
    readVerb (codeAmp (toffoliAngle a b c)) = Bool.xor c (Bool.and a b) := …
```

**theorem** `TGLExt.AndToffoliPsibit.weight_toffoli` (proof elided · prova elidida)

> A reinscrição pelo leitor restaura o peso `1/2` no psibit alvo.

```lean
theorem weight_toffoli (a b c : Bool) :
    (codeAmp (toffoliAngle a b c)).weight = 1 / 2 := …
```

**theorem** `TGLExt.AndToffoliPsibit.toffoli_is_unit` (proof elided · prova elidida)

> A norma unitária é preservada no alvo da Toffoli.

```lean
theorem toffoli_is_unit (a b c : Bool) :
    (v (toffoliAngle a b c)).1 ^ 2 + (v (toffoliAngle a b c)).2 ^ 2 = 1 := …
```

### `TGLExt.AppendSeparatorTM2` · v417 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AppendSeparatorTM2.lean)

**def** `GoalPNP.AppendSeparator.machine`

> The input and output share the main stack. Each phase transfers one cell per step.

```lean
def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ := fun _ => Simbolo
  Λ := Bool
  main := false
  σ := Option Simbolo
  initialState := none
  m := fun restore =>
    pop restore (fun _ x => x)
      (branch Option.isSome
        (push (!restore) (fun x => x.getD Simbolo.sep)
          (load (fun _ => none) (goto fun _ => restore)))
        (if restore then halt else
          push false (fun _ => Simbolo.sep) (goto fun _ => true)))
```

**def** `GoalPNP.AppendSeparator.cfg`

```lean
private def cfg (label : Option Bool) (word scratch : List Simbolo) : machine.Cfg :=
  ⟨label, none, fun (k : Bool) => cond k scratch word⟩
```

**theorem** `GoalPNP.AppendSeparator.drain_cell` (proof elided · prova elidida)

```lean
private theorem drain_cell (x : Simbolo) (w a : List Simbolo) :
    machine.step (cfg (some false) (x :: w) a) = some (cfg (some false) w (x :: a)) := …
```

**theorem** `GoalPNP.AppendSeparator.drain_empty` (proof elided · prova elidida)

```lean
private theorem drain_empty (a : List Simbolo) :
    machine.step (cfg (some false) [] a) = some (cfg (some true) [.sep] a) := …
```

**theorem** `GoalPNP.AppendSeparator.restore_cell` (proof elided · prova elidida)

```lean
private theorem restore_cell (x : Simbolo) (w a : List Simbolo) :
    machine.step (cfg (some true) w (x :: a)) = some (cfg (some true) (x :: w) a) := …
```

**theorem** `GoalPNP.AppendSeparator.restore_empty` (proof elided · prova elidida)

```lean
private theorem restore_empty (w : List Simbolo) :
    machine.step (cfg (some true) w []) = some (cfg none w []) := …
```

**def** `GoalPNP.AppendSeparator.tick`

```lean
private def tick (q : Option machine.Cfg) := q.bind machine.step
```

**theorem** `GoalPNP.AppendSeparator.tick_some` (proof elided · prova elidida)

```lean
private theorem tick_some (c : machine.Cfg) : tick (some c) = machine.step c := …
```

**theorem** `GoalPNP.AppendSeparator.drain_run` (proof elided · prova elidida)

```lean
private theorem drain_run (w a : List Simbolo) :
    tick^[w.length + 1] (some (cfg (some false) w a)) =
      some (cfg (some true) [.sep] (w.reverse ++ a)) := …
```

**theorem** `GoalPNP.AppendSeparator.restore_run` (proof elided · prova elidida)

```lean
private theorem restore_run (a w : List Simbolo) :
    tick^[a.length + 1] (some (cfg (some true) w a)) =
      some (cfg none (a.reverse ++ w) []) := …
```

**theorem** `GoalPNP.AppendSeparator.init_cfg` (proof elided · prova elidida)

```lean
private theorem init_cfg (w : List Simbolo) : initList machine w = cfg (some false) w [] := …
```

**theorem** `GoalPNP.AppendSeparator.halt_cfg` (proof elided · prova elidida)

```lean
private theorem halt_cfg (w : List Simbolo) : haltList machine w = cfg none w [] := …
```

**def** `GoalPNP.AppendSeparator.outputs`

> Clean halt with the separator on the bottom of the word and empty scratch.

```lean
def outputs (w : List Simbolo) :
    TM2OutputsInTime machine w (some (w ++ [.sep])) (2 * w.length + 2) := by
  refine ⟨⟨2 * w.length + 2, ?_⟩, le_rfl⟩
  change tick^[2 * w.length + 2] (some (initList machine w)) =
    some (haltList machine (w ++ [.sep]))
  rw [init_cfg, halt_cfg, show 2 * w.length + 2 = (w.length + 1) + (w.length + 1) by omega,
    Function.iterate_add_apply, drain_run, List.append_nil]
  have restored := restore_run w.reverse [.sep]
  rw [List.length_reverse, List.reverse_reverse] at restored
  exact restored
```

**def** `GoalPNP.AppendSeparator.formulaConversion`

> Uniform encoding conversion for every raw formula, including the empty formula.

```lean
noncomputable def formulaConversion :
    TM2ComputableInPolyTime codificaFormula codificaSoFormula id where
  tm := machine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := by
    intro f
    change TM2OutputsInTime machine ((codificaFormula f).map id)
      (some ((codificaSoFormula f).map id)) _
    simp [codificaSoFormula, codificaEntrada, codificaBits]
    exact outputs (codificaFormula f)
```

### `TGLExt.AttractorPeakSAT` · v417 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AttractorPeakSAT.lean)

**def** `GoalPNP.AttractorPeakSAT.energy`

```lean
def energy (i : Fin m) : ℝ := custoCNF φ (e i)
```

**theorem** `GoalPNP.AttractorPeakSAT.energy_nonneg` (proof elided · prova elidida)

```lean
theorem energy_nonneg (i : Fin m) : 0 ≤ energy φ e i := …
```

**theorem** `GoalPNP.AttractorPeakSAT.solution_iff` (proof elided · prova elidida)

```lean
private theorem solution_iff : SAT φ ↔ ∃ i, energy φ e i = 0 := …
```

**theorem** `GoalPNP.AttractorPeakSAT.projected_read` (proof elided · prova elidida)

> Input-dependent zero-energy sector of the finite-face dynamics.

```lean
theorem projected_read (β t : ℝ) :
    observerProj (energy φ e) (diagFlow β (energy φ e) t (fun _ => 1)) ≠ 0 ↔ SAT φ := …
```

**theorem** `GoalPNP.AttractorPeakSAT.limit_coordinate` (proof elided · prova elidida)

```lean
theorem limit_coordinate {β : ℝ} (hβ : 0 < β) (i : Fin m) :
    Filter.Tendsto (fun t => diagFlow β (energy φ e) t (fun _ => 1) i) Filter.atTop
      (nhds (observerProj (energy φ e) (fun _ => 1) i)) := …
```

**def** `GoalPNP.AttractorPeakSAT.peak`

```lean
def peak (β t : ℝ) : ℝ :=
  Finset.univ.sup' ⟨e.symm (fun _ => false),Finset.mem_univ _⟩
    (diagFlow β (energy φ e) t (fun _ => 1))
```

**theorem** `GoalPNP.AttractorPeakSAT.peak_separation` (proof elided · prova elidida)

> At one fixed positive load, the unnormalized peak has a dimension-independent decision gap.

```lean
theorem peak_separation (β t : ℝ) (pos : 0 ≤ t * β) :
    (SAT φ → peak φ e β t = 1) ∧ (¬ SAT φ → peak φ e β t ≤ Real.exp (-(t*β))) := …
```

**theorem** `GoalPNP.AttractorPeakSAT.half_nat_read` (proof elided · prova elidida)

> A constant absolute precision suffices when applied to this particular global statistic.

```lean
theorem half_nat_read (β t v : ℝ) (charge : t * β = 1/2)
    (accuracy : |v - peak φ e β t| < 1/6) :
    (5/6 < v) ↔ SAT φ := …
```

**theorem** `GoalPNP.AttractorPeakSAT.same_ray` (proof elided · prova elidida)

> The true empty conjunction and the false conjunction with one empty clause differ
> by a strictly positive scale at every finite time when initialized at unit amplitude.

```lean
theorem same_ray (β t : ℝ) :
    diagFlow β (energy ([[]] : CNF n) e) t (fun _ => 1) =
      Real.exp (-(t*β)) • diagFlow β (energy ([] : CNF n) e) t (fun _ => 1) := …
```

**theorem** `GoalPNP.AttractorPeakSAT.ray_only_read_fails` (proof elided · prova elidida)

```lean
theorem ray_only_read_fails (β t : ℝ) (read : (Fin m → ℝ) → Bool)
    (invariant : ∀ (c : ℝ), 0 < c → ∀ x, read (c • x) = read x) :
    ¬ ∀ p : CNF n, read (diagFlow β (energy p e) t (fun _ => 1)) = true ↔ SAT p := …
```

### `TGLExt.AttractorPeakTape` · v417 · 10 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AttractorPeakTape.lean)

**def** `GoalPNP.AttractorPeakTape.halfTime`

```lean
noncomputable def halfTime (c : TGLCoupling) : ℝ := (1/2) / c.beta
```

**theorem** `GoalPNP.AttractorPeakTape.halfTime_charge` (proof elided · prova elidida)

```lean
theorem halfTime_charge (c : TGLCoupling) : halfTime c * c.beta = 1/2 := …
```

**def** `GoalPNP.AttractorPeakTape.rawPeak`

```lean
noncomputable def rawPeak (c : TGLCoupling) (f : FormulaCrua) : ℝ :=
  peak (paraCNF f) (Fintype.equivFin (Fin (nomesDaFita f) → Bool)).symm c.beta (halfTime c)
```

**def** `GoalPNP.AttractorPeakTape.digitBit`

```lean
def digitBit (d : Fin 5) : Bool := decide (d.val = 4)
```

**theorem** `GoalPNP.AttractorPeakTape.read_digit` (proof elided · prova elidida)

```lean
theorem read_digit (c : TGLCoupling) (f : FormulaCrua) (d : Fin 5)
    (accuracy : |(d.val : ℝ)/4 - rawPeak c f| < 1/6) : digitBit d = decideSAT f := …
```

**def** `GoalPNP.AttractorPeakTape.Alphabet`

```lean
private def Alphabet : Bool → Type
  | false => Fin 5
  | true => Bool
```

**def** `GoalPNP.AttractorPeakTape.thresholdMachine`

> One outer TM2 instruction converts the single digit to its one-symbol Boolean output.

```lean
def thresholdMachine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := true
  Γ := Alphabet
  Γk₀Fin := inferInstanceAs (Fintype (Fin 5))
  Λ := Unit
  main := ()
  σ := Bool
  initialState := false
  m _ := .pop false (fun _ d => d.any digitBit)
    (.push true id (.load (fun _ => false) .halt))
```

**def** `GoalPNP.AttractorPeakTape.digitRun`

```lean
def digitRun (d : Fin 5) :
    TM2OutputsInTime thresholdMachine [d] (some [digitBit d]) 1 := by
  refine ⟨⟨1,?_⟩,Nat.le_refl _⟩
  change thresholdMachine.step (initList thresholdMachine [d]) = some (haltList thresholdMachine _)
  simp [FinTM2.step, TM2.step, TM2.stepAux, thresholdMachine, initList, haltList,
    List.head?, List.tail, Option.any]
  congr
  funext k
  cases k <;> rfl
```

**def** `GoalPNP.AttractorPeakTape.threshold`

```lean
noncomputable def threshold :
    TM2ComputableInPolyTime (fun d : Fin 5 => [d]) codificaSaida digitBit where
  tm := thresholdMachine
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun d := by
    change TM2OutputsInTime thresholdMachine [d] (some [digitBit d]) _
    simpa using digitRun d
```

**theorem** `GoalPNP.AttractorPeakTape.frontier_of_digit_writer` (proof elided · prova elidida)

> The open premise is the physical production of the digit from just the encoded formula.

```lean
theorem frontier_of_digit_writer (c : TGLCoupling) (sample : FormulaCrua → Fin 5)
    (writer : TM2ComputableInPolyTime codificaSoFormula (fun d : Fin 5 => [d]) sample)
    (accuracy : ∀ f, |((sample f).val : ℝ)/4 - rawPeak c f| < 1/6) : AFronteira := …
```

### `TGLExt.BoundaryReturnAndNeutrinoEscape` · v417 · 28 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundaryReturnAndNeutrinoEscape.lean)

> # BoundaryReturnAndNeutrinoEscape — dualidade da luz e escape neutrínico
>
> Este módulo compõe, sem novos axiomas, a leitura XOR, a condição de contorno,
> a suficiência de identidade e a porta Toffoli.
>
> No canal neutrínico, a matemática é apenas a de três matrizes 4×4:
> `Zpar = Z⊗I`, `Qem = I⊗Z` e `Lν = X⊗I`. A identificação física de UNSAT com
> o neutrino é [ONTO/CONJECTURE], não um teorema sobre a natureza.
>
> Correção de sinal: `returnSign` é a convenção do retorno. Nos representantes,
> `returnSign = -rhoParity`; ele não é identificado com `rhoParity`.
>
> Nenhum enunciado aqui afirma P=NP, uma cota polinomial para SAT ou CONFIRMED.

**inductive** `TGLExt.BoundaryReturnAndNeutrinoEscape.BoundaryVerdict`

> Os dois ramos da condição de contorno.

```lean
inductive BoundaryVerdict where
  | verdadeiro | falso
  deriving DecidableEq, Repr
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.boundaryRead`

> XOR falso lê coincidência; XOR verdadeiro lê contraste.

```lean
noncomputable def boundaryRead (a b : Bool) : BoundaryVerdict :=
  if readVerb (codeAmp (transportedAngle a b)) then .falso else .verdadeiro
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.returnSign`

> O sinal de retorno é uma convenção própria, distinta de `rhoParity`.

```lean
def returnSign : BoundaryVerdict → Int
  | .verdadeiro => 1
  | .falso => -1
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.boundaryRead_verdadeiro_iff` (proof elided · prova elidida)

> O ramo verdadeiro ocorre exatamente quando `a = b`.

```lean
theorem boundaryRead_verdadeiro_iff (a b : Bool) :
    boundaryRead a b = .verdadeiro ↔ a = b := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.boundaryRead_falso_iff` (proof elided · prova elidida)

> O ramo falso ocorre exatamente quando `a ≠ b`.

```lean
theorem boundaryRead_falso_iff (a b : Bool) :
    boundaryRead a b = .falso ↔ a ≠ b := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.boundary_partition` (proof elided · prova elidida)

> A partição de contorno é exaustiva e exclusiva.

```lean
theorem boundary_partition (a b : Bool) :
    (boundaryRead a b = .verdadeiro ∧ a = b) ∨
      (boundaryRead a b = .falso ∧ a ≠ b) := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.return_sign_flips_under_reflection` (proof elided · prova elidida)

> Inverter o controle troca os ramos e inverte o sinal de retorno.

```lean
theorem return_sign_flips_under_reflection (a b : Bool) :
    returnSign (boundaryRead a (!b)) = -returnSign (boundaryRead a b) := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.boundary_weight_is_half` (proof elided · prova elidida)

> Os dois ramos carregam o mesmo peso `1/2`.

```lean
theorem boundary_weight_is_half (a b : Bool) :
    (codeAmp (transportedAngle a b)).weight = 1 / 2 := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.no_post_collapse_xor_machine` (proof elided · prova elidida)

> Nenhuma função apenas pós-colapso recupera XOR.

```lean
theorem no_post_collapse_xor_machine :
    ¬ ∃ M : Matrix (Fin 2) (Fin 2) ℂ → Bool, ∀ a b : Bool,
      M (diagExpect (rhoOut (transportedAngle a b))) = Bool.xor a b := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.no_weight_only_xor_machine` (proof elided · prova elidida)

> Nenhuma função apenas do peso recupera XOR.

```lean
theorem no_weight_only_xor_machine :
    ¬ ∃ M : ℝ → Bool, ∀ a b : Bool,
      M (codeAmp (transportedAngle a b)).weight = Bool.xor a b := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.collapse_erases_boundary_condition` (proof elided · prova elidida)

> O colapso apaga a condição de contorno: não há leitor apenas pós-colapso.

```lean
theorem collapse_erases_boundary_condition :
    ¬ ∃ M : Matrix (Fin 2) (Fin 2) ℂ → BoundaryVerdict, ∀ a b : Bool,
      M (diagExpect (rhoOut (transportedAngle a b))) = boundaryRead a b := …
```

**structure** `TGLExt.BoundaryReturnAndNeutrinoEscape.IdentityPreservingChannel`

> Uma redução é suficiente para a identidade se o leitor a recupera exatamente.

```lean
structure IdentityPreservingChannel (State Boundary Id : Type) where
  ident : State → Id
  compress : State → Boundary
  read : Boundary → Id
  preserves_identity : ∀ s : State, read (compress s) = ident s
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.xorIdentityChannel`

> A instância XOR preserva a identidade sem reconstruir o par de entrada.

```lean
noncomputable def xorIdentityChannel : IdentityPreservingChannel (Bool × Bool) Code Bool where
  ident p := Bool.xor p.1 p.2
  compress p := codeAmp (transportedAngle p.1 p.2)
  read c := readVerb c
  preserves_identity p := xor_read_by_psibit p.1 p.2
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.xorIdentityChannel_not_injective` (proof elided · prova elidida)

> A redução não é injetiva: `(0,0)` e `(1,1)` têm o mesmo código e a mesma identidade.

```lean
theorem xorIdentityChannel_not_injective :
    ¬ Function.Injective xorIdentityChannel.compress := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.reductive_yet_identity_preserving` (proof elided · prova elidida)

> Suficiência sem pureza: identidade exata apesar de compressão não injetiva.

```lean
theorem reductive_yet_identity_preserving :
    (∀ p : Bool × Bool,
      xorIdentityChannel.read (xorIdentityChannel.compress p) = xorIdentityChannel.ident p) ∧
      ¬ Function.Injective xorIdentityChannel.compress := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.and_read_here` (proof elided · prova elidida)

> Reexportação da porta não-linear AND, lida antes do colapso.

```lean
theorem and_read_here (a b : Bool) :
    readVerb (codeAmp (andAngle a b)) = Bool.and a b := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.toffoli_read_here` (proof elided · prova elidida)

> Reexportação da Toffoli: `c XOR (a AND b)`.

```lean
theorem toffoli_read_here (a b c : Bool) :
    readVerb (codeAmp (toffoliAngle a b c)) = Bool.xor c (Bool.and a b) := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.toffoli_weight_here` (proof elided · prova elidida)

> A Toffoli restaura o peso `1/2` no alvo.

```lean
theorem toffoli_weight_here (a b c : Bool) :
    (codeAmp (toffoliAngle a b c)).weight = 1 / 2 := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.toffoli_unit_here` (proof elided · prova elidida)

> A norma do alvo permanece unitária.

```lean
theorem toffoli_unit_here (a b c : Bool) :
    (v (toffoliAngle a b c)).1 ^ 2 + (v (toffoliAngle a b c)).2 ^ 2 = 1 := …
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.pauliX`

> Matriz de Pauli X sobre dois níveis.

```lean
def pauliX : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.pauliZ`

> Matriz de Pauli Z sobre dois níveis.

```lean
def pauliZ : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, -1]
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.Lnu`

> O canal `Lν = X⊗I`.

```lean
def Lnu : Matrix (Fin 4) (Fin 4) ℝ := !![0, 0, 1, 0; 0, 0, 0, 1; 1, 0, 0, 0; 0, 1, 0, 0]
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.Zpar`

> A paridade `Z⊗I`.

```lean
def Zpar : Matrix (Fin 4) (Fin 4) ℝ := !![1, 0, 0, 0; 0, 1, 0, 0; 0, 0, -1, 0; 0, 0, 0, -1]
```

**def** `TGLExt.BoundaryReturnAndNeutrinoEscape.Qem`

> A carga `I⊗Z`.

```lean
def Qem : Matrix (Fin 4) (Fin 4) ℝ := !![1, 0, 0, 0; 0, -1, 0, 0; 0, 0, 1, 0; 0, 0, 0, -1]
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.L_nu_anticommutes_parity` (proof elided · prova elidida)

> O canal é ímpar na paridade: `{Zpar, Lν} = 0`.

```lean
theorem L_nu_anticommutes_parity : Zpar * Lnu + Lnu * Zpar = 0 := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.L_nu_commutes_charge` (proof elided · prova elidida)

> O canal é neutro na carga: `[Qem, Lν] = 0`.

```lean
theorem L_nu_commutes_charge : Qem * Lnu - Lnu * Qem = 0 := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.L_nu_involution_dissipative` (proof elided · prova elidida)

> `LνᵀLν = I ≠ 0`: o dissipador associado não é o operador nulo.

```lean
theorem L_nu_involution_dissipative : Lnu.transpose * Lnu = 1 ∧ Lnu.transpose * Lnu ≠ 0 := …
```

**theorem** `TGLExt.BoundaryReturnAndNeutrinoEscape.unsat_escape_coupling` (proof elided · prova elidida)

> Síntese algébrica do escape: contraste, paridade ímpar e neutralidade de carga.
>     A leitura física UNSAT ↔ neutrino permanece [ONTO/CONJECTURE].

```lean
theorem unsat_escape_coupling :
    (returnSign .falso = -1)
      ∧ (Zpar * Lnu + Lnu * Zpar = 0)
      ∧ (Qem * Lnu - Lnu * Qem = 0)
      ∧ (Lnu.transpose * Lnu ≠ 0) := …
```

### `TGLExt.BoundaryReturnSignal` · v417 · 9 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundaryReturnSignal.lean)

> # Condição de contorno {[1=1=Verdadeiro][1=0=Falso]} e sinal do ponto de retorno
>
> Tipagem sem contradição aritmética:
> - `verdadeiro` corresponde à coincidência `a = b` (`XOR = false`, ângulo `+π/4`, `returnSign = +1`);
> - `falso` corresponde ao contraste `a ≠ b` (`XOR = true`, ângulo `-π/4`, `returnSign = -1`),
>   que aciona o ponto de retorno sob a reflexão controlada.
>
> CORREÇÃO DE SINAL: `returnSign` é uma convenção nova para o retorno. Na órbita de
> `Psibit`, `rhoParity(+π/4) = −1` e `rhoParity(−π/4) = +1`; logo `returnSign` é
> `-rhoParity` nos representantes, não `rhoParity`. A inversão de sinal provada aqui
> não é, sozinha, uma prova do anticomutador físico `{Z_∂, R} = 0`.

**inductive** `TGLExt.BoundaryReturnSignal.BoundaryVerdict`

> Os dois ramos da condição de contorno lidos pelo psibit.

```lean
inductive BoundaryVerdict
  | verdadeiro
  | falso
  deriving DecidableEq, Repr
```

**def** `TGLExt.BoundaryReturnSignal.boundaryRead`

> Leitura de contorno: `XOR = false` (coincidência) ↦ `verdadeiro`;
>     `XOR = true` (contraste / retorno) ↦ `falso`.

```lean
noncomputable def boundaryRead (a b : Bool) : BoundaryVerdict :=
  if readVerb (codeAmp (transportedAngle a b)) then .falso else .verdadeiro
```

**def** `TGLExt.BoundaryReturnSignal.returnSign`

> Sinal do ponto de retorno: `+1` na coincidência, `-1` no contraste.
>     Não confundir com `rhoParity`: nos representantes, `returnSign = -rhoParity`.

```lean
def returnSign : BoundaryVerdict → Int
  | .verdadeiro => 1
  | .falso => -1
```

**theorem** `TGLExt.BoundaryReturnSignal.boundaryRead_verdadeiro_iff` (proof elided · prova elidida)

> Ramo `[1=1=Verdadeiro]`: ocorre exatamente quando `a = b`.

```lean
theorem boundaryRead_verdadeiro_iff (a b : Bool) :
    boundaryRead a b = .verdadeiro ↔ a = b := …
```

**theorem** `TGLExt.BoundaryReturnSignal.boundaryRead_falso_iff` (proof elided · prova elidida)

> Ramo `[1=0=Falso]`: ocorre exatamente quando `a ≠ b` (contraste).

```lean
theorem boundaryRead_falso_iff (a b : Bool) :
    boundaryRead a b = .falso ↔ a ≠ b := …
```

**theorem** `TGLExt.BoundaryReturnSignal.boundary_partition` (proof elided · prova elidida)

> ★ PARTIÇÃO DE CONTORNO `{[1=1=Verdadeiro][1=0=Falso]}`:
>     exaustiva e mutuamente exclusiva.

```lean
theorem boundary_partition (a b : Bool) :
    (boundaryRead a b = .verdadeiro ∧ a = b) ∨
    (boundaryRead a b = .falso ∧ a ≠ b) := …
```

**theorem** `TGLExt.BoundaryReturnSignal.return_sign_flips_under_reflection` (proof elided · prova elidida)

> ★ SINAL DO PONTO DE RETORNO (anticomutação sob reflexão):
>     inverter o controle troca os dois colchetes e inverte o sinal (`±1 ↦ ∓1`).

```lean
theorem return_sign_flips_under_reflection (a b : Bool) :
    returnSign (boundaryRead a (!b)) = - returnSign (boundaryRead a b) := …
```

**theorem** `TGLExt.BoundaryReturnSignal.boundary_weight_is_half` (proof elided · prova elidida)

> Os dois ramos da condição de contorno carregam o mesmo peso `1/2`.

```lean
theorem boundary_weight_is_half (a b : Bool) :
    (codeAmp (transportedAngle a b)).weight = 1 / 2 := …
```

**theorem** `TGLExt.BoundaryReturnSignal.collapse_erases_boundary_condition` (proof elided · prova elidida)

> ★ SEM LEITOR A CONDIÇÃO DE CONTORNO DESAPARECE:
>     o colapso diagonal (`diagExpect`) apaga a distinção entre `verdadeiro` e `falso`.

```lean
theorem collapse_erases_boundary_condition :
    ¬ ∃ M : Matrix (Fin 2) (Fin 2) ℂ → BoundaryVerdict, ∀ a b : Bool,
      M (diagExpect (rhoOut (transportedAngle a b))) = boundaryRead a b := …
```

### `TGLExt.BoundedPivotPass` · v417 · 22 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/BoundedPivotPass.lean)

**def** `GoalPNP.BoundedPivotPass.letters`

```lean
def letters (c : Clausula n) : ℕ :=
  (c.map fun l => l.var.val + 1).sum
```

**def** `GoalPNP.BoundedPivotPass.payload`

```lean
def payload (p : CNF n) : ℕ := (p.map letters).sum
```

**def** `GoalPNP.BoundedPivotPass.cells`

```lean
def cells (p : CNF n) : ℕ := payload p + p.length
```

**theorem** `GoalPNP.BoundedPivotPass.letters_append` (proof elided · prova elidida)

```lean
@[simp] private theorem letters_append (a b : Clausula n) :
    letters (a ++ b) = letters a + letters b := …
```

**theorem** `GoalPNP.BoundedPivotPass.payload_cons` (proof elided · prova elidida)

```lean
@[simp] private theorem payload_cons (a : Clausula n) (p : CNF n) :
    payload (a::p) = letters a + payload p := …
```

**theorem** `GoalPNP.BoundedPivotPass.payload_append` (proof elided · prova elidida)

```lean
@[simp] private theorem payload_append (a b : CNF n) :
    payload (a ++ b) = payload a + payload b := …
```

**theorem** `GoalPNP.BoundedPivotPass.row_cost` (proof elided · prova elidida)

```lean
private theorem row_cost (a : Clausula n) (r : CNF n) :
    payload (r.map (a ++ ·)) = letters a * r.length + payload r := …
```

**theorem** `GoalPNP.BoundedPivotPass.joined_cost` (proof elided · prova elidida)

```lean
private theorem joined_cost (l r : CNF n) :
    payload (join l r) = payload l * r.length + l.length * payload r ∧
    (join l r).length = l.length * r.length := …
```

**def** `GoalPNP.BoundedPivotPass.joinCells`

> Two counts and the two literal lengths predict the output before building any pair.

```lean
def joinCells (l r : CNF n) : ℕ :=
  payload l * r.length + l.length * payload r + l.length * r.length
```

**def** `GoalPNP.BoundedPivotPass.propose`

```lean
def propose (budget : ℕ) (v : Fin n) (p : CNF n) : CNF n :=
  let unchanged := fixed v p
  let left := arm v false p
  let right := arm v true p
  if cells unchanged + joinCells left right ≤ budget then
    unchanged ++ join left right
  else p
```

**theorem** `GoalPNP.BoundedPivotPass.exact_forecast` (proof elided · prova elidida)

```lean
theorem exact_forecast (v : Fin n) (p : CNF n) :
    cells (eliminate v p) =
      cells (fixed v p) + joinCells (arm v false p) (arm v true p) := …
```

**theorem** `GoalPNP.BoundedPivotPass.propose_eq` (proof elided · prova elidida)

```lean
private theorem propose_eq (budget : ℕ) (v : Fin n) (p : CNF n) :
    propose budget v p = if cells (eliminate v p) ≤ budget then eliminate v p else p := …
```

**theorem** `GoalPNP.BoundedPivotPass.eliminate_sat` (proof elided · prova elidida)

```lean
private theorem eliminate_sat (v : Fin n) (p : CNF n) :
    SAT (eliminate v p) ↔ SAT p := …
```

**theorem** `GoalPNP.BoundedPivotPass.propose_spec` (proof elided · prova elidida)

```lean
theorem propose_spec (budget : ℕ) (v : Fin n) (p : CNF n) (h : cells p ≤ budget) :
    (SAT (propose budget v p) ↔ SAT p) ∧ cells (propose budget v p) ≤ budget := …
```

**def** `GoalPNP.BoundedPivotPass.sweep`

> The second component counts all resulting clause records in their original unary coding.
> Rejected proposals are charged the full retained formula as well.

```lean
def sweep (budget : ℕ) : List (Fin n) → CNF n → CNF n × ℕ
  | [], p => (p,0)
  | v::vs, p =>
    let next := propose budget v p
    let tail := sweep budget vs next
    (tail.1, cells next + tail.2)
```

**theorem** `GoalPNP.BoundedPivotPass.sweep_spec` (proof elided · prova elidida)

```lean
theorem sweep_spec (budget : ℕ) (vs : List (Fin n)) (p : CNF n) (h : cells p ≤ budget) :
    let result := …
```

**def** `GoalPNP.BoundedPivotPass.raw`

```lean
def raw (p : CNF n) : FormulaCrua := p.map fun c => c.map (fun l => (l.var.val,l.pos))
```

**theorem** `GoalPNP.BoundedPivotPass.raw_round` (proof elided · prova elidida)

```lean
private theorem raw_round (f : FormulaCrua) : raw (paraCNF f) = f := …
```

**theorem** `GoalPNP.BoundedPivotPass.raw_length` (proof elided · prova elidida)

```lean
private theorem raw_length (p : CNF n) :
    (codificaSoFormula (raw p)).length = cells p + 2 := …
```

**theorem** `GoalPNP.BoundedPivotPass.raw_sweep` (proof elided · prova elidida)

> For all inputs, on the encoding: the pass preserves the SAT signal and every
> output fits in the input tape length. The summed intermediate clause cells are quadratic.

```lean
theorem raw_sweep (f : FormulaCrua) :
    let p := …
```

**theorem** `GoalPNP.BoundedPivotPass.pivot_removed` (proof elided · prova elidida)

> A successful proposal removes every occurrence of its pivot, even with duplicate
> or complementary literals in a clause. No assignment is inspected.

```lean
theorem pivot_removed (v : Fin n) (p : CNF n)
    {c : Clausula n} (hc : c ∈ eliminate v p) {l : Literal n} (hl : l ∈ c) : l.var ≠ v := …
```

**theorem** `GoalPNP.BoundedPivotPass.sweep_scale` (proof elided · prova elidida)

> The pass preserves existence of a context crossing the actual scale threshold.

```lean
theorem sweep_scale (vs : List (Fin n)) (p : CNF n) :
    let residual := …
```

### `TGLExt.CappedFactorWidth` · v417 · 18 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CappedFactorWidth.lean)

**def** `GoalPNP.CappedFactorWidth.column`

```lean
def column (is : List (Fin n)) (b : Bool) : Clausula n := is.map (⟨·,b⟩)
```

**def** `GoalPNP.CappedFactorWidth.pair`

```lean
def pair (is : List (Fin n)) : CNF n := [column is true, column is false]
```

**theorem** `GoalPNP.CappedFactorWidth.keys_column` (proof elided · prova elidida)

```lean
private theorem keys_column (is : List (Fin n)) (b : Bool) :
    (Factor.clause (column is b)).keys = is := …
```

**def** `GoalPNP.CappedFactorWidth.firstCells`

> Number of leaves in the first actual factor emitted by a pivot.

```lean
def firstCells : List (Factor n) → ℕ
  | Factor.table _ t :: _ => t.cells
  | _ => 0
```

**theorem** `GoalPNP.CappedFactorWidth.incident_width` (proof elided · prova elidida)

> Any one incident factor bounds the width from below, even with additional factors.

```lean
theorem incident_width (v : Fin n) (fs : List (Factor n)) {f : Factor n}
    (hf : f ∈ fs) (hv : v ∈ f.keys) (nd : f.keys.Nodup) :
    f.keys.length - 1 ≤ (neighbors v (active v fs)).length := …
```

**theorem** `GoalPNP.CappedFactorWidth.incident_cells` (proof elided · prova elidida)

```lean
theorem incident_cells (v : Fin n) (fs : List (Factor n)) {f : Factor n}
    (hf : f ∈ fs) (hv : v ∈ f.keys) (nd : f.keys.Nodup) :
    2^(f.keys.length-1) ≤ firstCells (pivot v fs) := …
```

**theorem** `GoalPNP.CappedFactorWidth.pair_cells` (proof elided · prova elidida)

> Every occurring pivot sees all other names in this pair of opposite clauses.

```lean
theorem pair_cells (is : List (Fin n)) (nd : is.Nodup) (v : Fin n) (hv : v ∈ is) :
    firstCells (pivot v ((pair is).map Factor.clause)) = 2^(is.length-1) := …
```

**theorem** `GoalPNP.CappedFactorWidth.column_hit` (proof elided · prova elidida)

```lean
private theorem column_hit (is : List (Fin n)) (b : Bool) (x : Assignment n)
    {i : Fin n} (hi : i ∈ is) (hb : x i = b) : satisfeita (column is b) x = true := …
```

**theorem** `GoalPNP.CappedFactorWidth.pair_constant` (proof elided · prova elidida)

> Once one different name is available, every exterior assignment extends
> to a zero-penalty assignment. The exponentially many cells carry one value.

```lean
theorem pair_constant (is : List (Fin n)) {v j : Fin n} (hv : v ∈ is) (hj : j ∈ is) (ne : j ≠ v)
    (x : Assignment n) : score (pivot v ((pair is).map Factor.clause)) x = 0 := …
```

**def** `GoalPNP.CappedFactorWidth.rawColumn`

```lean
private def rawColumn (m : ℕ) (b : Bool) : List (ℕ × Bool) :=
  (List.range m).map (·,b)
```

**def** `GoalPNP.CappedFactorWidth.family`

```lean
def family (k : ℕ) : FormulaCrua := [rawColumn (k+1) true, rawColumn (k+1) false]
```

**theorem** `GoalPNP.CappedFactorWidth.residual` (proof elided · prova elidida)

```lean
theorem residual (k : ℕ) : RawEchoGuard.guardResult (family k) = none := …
```

**theorem** `GoalPNP.CappedFactorWidth.tape_length` (proof elided · prova elidida)

> Unary indices and both tape terminators are included in this exact length.

```lean
theorem tape_length (k : ℕ) :
    (codificaSoFormula (family k)).length = (k+1)*(k+2)+4 := …
```

**def** `GoalPNP.CappedFactorWidth.firstName`

```lean
def firstName (p : FormulaCrua) : Fin (nomesDaFita p) := ⟨0,nomesDaFita_pos p⟩
```

**theorem** `GoalPNP.CappedFactorWidth.representation` (proof elided · prova elidida)

```lean
private theorem representation (k : ℕ) : ∃ is : List (Fin (nomesDaFita (family k))),
    is.Nodup ∧ is.length = k+1 ∧ firstName (family k) ∈ is ∧ paraCNF (family k) = pair is := …
```

**theorem** `GoalPNP.CappedFactorWidth.raw_cells` (proof elided · prova elidida)

> Statement at the raw entry point, including its arity translation.

```lean
theorem raw_cells (k : ℕ) :
    firstCells (pivot (firstName (family k)) ((paraCNF (family k)).map Factor.clause)) = 2^k := …
```

**theorem** `GoalPNP.CappedFactorWidth.raw_constant` (proof elided · prova elidida)

```lean
theorem raw_constant (k : ℕ) (positive : 0 < k) (x : Assignment (nomesDaFita (family k))) :
    score (pivot (firstName (family k)) ((paraCNF (family k)).map Factor.clause)) x = 0 := …
```

**def** `GoalPNP.CappedFactorWidth.guard_pass`

```lean
def guard_pass (k : ℕ) :
    Turing.TM2OutputsInTime RawEchoGuard.machine (codificaSoFormula (family k)) (some [])
      ((k+1)*(k+2)+5) := by
  simpa only [tape_length, Nat.add_assoc] using RawEchoGuard.outputs_continue (family k) (residual k)
```

### `TGLExt.CappedFactors` · v417 · 27 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CappedFactors.lean)

**abbrev** `GoalPNP.CappedFactors.Assignment`

```lean
abbrev Assignment (n : ℕ) := Fin n → Bool
```

**inductive** `GoalPNP.CappedFactors.Table`

> Internal tables hold saturated penalties. The key order is stored once per factor.

```lean
inductive Table where
  | leaf (value : ℕ)
  | node (zero one : Table)
```

**def** `GoalPNP.CappedFactors.Table.lookup`

```lean
def Table.lookup : Table → List (Fin n) → Assignment n → ℕ
  | .leaf k, _, _ => k
  | .node _ _, [], _ => 4
  | .node a b, i :: is, x => if x i then b.lookup is x else a.lookup is x
```

**def** `GoalPNP.CappedFactors.build`

```lean
def build (value : Assignment n → ℕ) : List (Fin n) → Assignment n → Table
  | [], base => .leaf (value base)
  | i :: is, base => .node (build value is (Function.update base i false))
      (build value is (Function.update base i true))
```

**def** `GoalPNP.CappedFactors.fill`

```lean
private def fill (s : List (Fin n)) (x base : Assignment n) : Assignment n :=
  fun i => if i ∈ s then x i else base i
```

**theorem** `GoalPNP.CappedFactors.fill_cons` (proof elided · prova elidida)

```lean
private theorem fill_cons (i : Fin n) (s : List (Fin n)) (x base : Assignment n) :
    fill s x (Function.update base i (x i)) = fill (i::s) x base := …
```

**theorem** `GoalPNP.CappedFactors.lookup_build` (proof elided · prova elidida)

```lean
private theorem lookup_build (g : Assignment n → ℕ) (s : List (Fin n)) (base x : Assignment n) :
    (build g s base).lookup s x = g (fill s x base) := …
```

**theorem** `GoalPNP.CappedFactors.table_local` (proof elided · prova elidida)

```lean
private theorem table_local (t : Table) (s : List (Fin n)) {x y : Assignment n}
    (h : ∀ i ∈ s, x i = y i) : t.lookup s x = t.lookup s y := …
```

**inductive** `GoalPNP.CappedFactors.Factor`

```lean
inductive Factor (n : ℕ) where
  | clause (c : Clausula n)
  | table (keys : List (Fin n)) (t : Table)
```

**def** `GoalPNP.CappedFactors.Factor.keys`

```lean
def Factor.keys : Factor n → List (Fin n)
  | .clause c => c.map (·.var)
  | .table s _ => s
```

**def** `GoalPNP.CappedFactors.Factor.eval`

```lean
def Factor.eval : Factor n → Assignment n → ℕ
  | .clause c, x => if satisfeita c x then 0 else 1
  | .table s t, x => t.lookup s x
```

**theorem** `GoalPNP.CappedFactors.factor_local` (proof elided · prova elidida)

```lean
theorem factor_local (f : Factor n) {x y : Assignment n}
    (agree : ∀ i ∈ f.keys, x i = y i) : f.eval x = f.eval y := …
```

**def** `GoalPNP.CappedFactors.sumCost`

```lean
def sumCost : List (Factor n) → Assignment n → ℕ
  | [], _ => 0
  | f :: fs, x => f.eval x + sumCost fs x
```

**def** `GoalPNP.CappedFactors.score`

```lean
def score (fs : List (Factor n)) (x : Assignment n) := min 4 (sumCost fs x)
```

**def** `GoalPNP.CappedFactors.active`

```lean
def active (v : Fin n) (fs : List (Factor n)) := fs.filter (fun f => decide (v ∈ f.keys))
```

**def** `GoalPNP.CappedFactors.outside`

```lean
def outside (v : Fin n) (fs : List (Factor n)) := fs.filter (fun f => decide (v ∉ f.keys))
```

**theorem** `GoalPNP.CappedFactors.split_sum` (proof elided · prova elidida)

```lean
theorem split_sum (v : Fin n) (fs : List (Factor n)) (x : Assignment n) :
    sumCost fs x = sumCost (active v fs) x + sumCost (outside v fs) x := …
```

**theorem** `GoalPNP.CappedFactors.sum_local` (proof elided · prova elidida)

```lean
private theorem sum_local (fs : List (Factor n)) {x y : Assignment n}
    (h : ∀ f ∈ fs, ∀ i ∈ f.keys, x i = y i) : sumCost fs x = sumCost fs y := …
```

**def** `GoalPNP.CappedFactors.neighbors`

> Only neighboring variables of the pivot are materialized in this table.

```lean
def neighbors (v : Fin n) (bag : List (Factor n)) :=
  ((bag.flatMap Factor.keys).filter (fun i => i ≠ v)).dedup
```

**def** `GoalPNP.CappedFactors.marginal`

```lean
def marginal (v : Fin n) (bag : List (Factor n)) (x : Assignment n) :=
  min (score bag (Function.update x v false)) (score bag (Function.update x v true))
```

**theorem** `GoalPNP.CappedFactors.marginal_local` (proof elided · prova elidida)

```lean
private theorem marginal_local (v : Fin n) (bag : List (Factor n)) {x y : Assignment n}
    (h : ∀ i ∈ neighbors v bag, x i = y i) : marginal v bag x = marginal v bag y := …
```

**def** `GoalPNP.CappedFactors.pivot`

```lean
def pivot (v : Fin n) (fs : List (Factor n)) : List (Factor n) :=
  let bag := active v fs
  if bag.isEmpty then fs else
    let s := neighbors v bag
    .table s (build (marginal v bag) s (fun _ => false)) :: outside v fs
```

**theorem** `GoalPNP.CappedFactors.unchanged` (proof elided · prova elidida)

```lean
theorem unchanged (v : Fin n) (fs : List (Factor n)) (x : Assignment n) (b : Bool) :
    sumCost (outside v fs) (Function.update x v b) = sumCost (outside v fs) x := …
```

**theorem** `GoalPNP.CappedFactors.pivot_law` (proof elided · prova elidida)

> Exact one-variable minimization, under every fixed outside assignment.

```lean
theorem pivot_law (v : Fin n) (fs : List (Factor n)) (x : Assignment n) :
    score (pivot v fs) x =
      min (score fs (Function.update x v false)) (score fs (Function.update x v true)) := …
```

**theorem** `GoalPNP.CappedFactors.input_cost` (proof elided · prova elidida)

```lean
theorem input_cost (p : CNF n) (x : Assignment n) :
    score (p.map Factor.clause) x = min 4 (custoCNF p x) := …
```

**def** `GoalPNP.CappedFactors.Table.cells`

```lean
def Table.cells : Table → ℕ
  | .leaf _ => 1
  | .node a b => a.cells + b.cells
```

**theorem** `GoalPNP.CappedFactors.table_cells` (proof elided · prova elidida)

```lean
theorem table_cells (g : Assignment n → ℕ) (s : List (Fin n)) (x : Assignment n) :
    (build g s x).cells = 2^s.length := …
```

### `TGLExt.CappedPeakReturn` · v417 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CappedPeakReturn.lean)

**def** `GoalPNP.CappedPeakReturn.digit`

> The finite display accepts a clipped cost. Values at or above four share the last digit.

```lean
def digit (k : ℕ) : Fin 5 :=
  if k ≤ 0 then 4 else if k ≤ 1 then 2 else if k ≤ 3 then 1 else 0
```

**theorem** `GoalPNP.CappedPeakReturn.eq_digitFrom` (proof elided · prova elidida)

> This compares the display directly with the independently verified subquery specification.
> The display itself takes only the minimum and makes no subqueries.

```lean
theorem eq_digitFrom {n : ℕ} (p : CNF n) (k : ℕ)
    (lower : ∀ x, k ≤ min 4 (custoCNF p x))
    (attained : ∃ x, min 4 (custoCNF p x) = k)
    (ask : CNF n → Bool) (correct : ∀ q, ask q = true ↔ SAT q) :
    digit k = FinitePeakDigit.digitFrom ask p := …
```

**theorem** `GoalPNP.CappedPeakReturn.raw_return` (proof elided · prova elidida)

> Precision and Boolean output on the raw encoding, using the half-nat charge.

```lean
theorem raw_return (c : TGLCoupling) (f : FormulaCrua) (k : ℕ)
    (lower : ∀ x, k ≤ min 4 (custoCNF (paraCNF f) x))
    (attained : ∃ x, min 4 (custoCNF (paraCNF f) x) = k) :
    |((digit k).val : ℝ) / 4 - AttractorPeakTape.rawPeak c f| < 1/6 ∧
      AttractorPeakTape.digitBit (digit k) = decideSAT f := …
```

### `TGLExt.CertificatePairAdapter` · v417 · 38 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/CertificatePairAdapter.lean)

**abbrev** `GoalPNP.CertificatePair.publicPair`

```lean
abbrev publicPair {Γ : Type} (c x : List Γ) : List (Option Γ) :=
  c.map some ++ none :: x.map some
```

**def** `GoalPNP.CertificatePair.decodeBit`

```lean
def decodeBit {Γ : Type} [DecidableEq Γ] (bit : Bool → Γ) (a : Γ) : Bool :=
  decide (a = bit true)
```

**theorem** `GoalPNP.CertificatePair.reencode_bit` (proof elided · prova elidida)

```lean
theorem reencode_bit {Γ : Type} [DecidableEq Γ] (bit : Bool → Γ) (b : Bool) :
    bit (decodeBit bit (bit b)) = bit b := …
```

**abbrev** `GoalPNP.CertificatePair.K`

```lean
private abbrev K := Option Bool
```

**abbrev** `GoalPNP.CertificatePair.Phase`

```lean
private abbrev Phase := Bool × Bool
```

**abbrev** `GoalPNP.CertificatePair.saveCert`

```lean
private abbrev saveCert : Phase := (false, false)
```

**abbrev** `GoalPNP.CertificatePair.writeCert`

```lean
private abbrev writeCert : Phase := (false, true)
```

**abbrev** `GoalPNP.CertificatePair.saveData`

```lean
private abbrev saveData : Phase := (true, false)
```

**abbrev** `GoalPNP.CertificatePair.writeData`

```lean
private abbrev writeData : Phase := (true, true)
```

**abbrev** `GoalPNP.CertificatePair.input`

```lean
private abbrev input : K := none
```

**abbrev** `GoalPNP.CertificatePair.scratch`

```lean
private abbrev scratch : K := some false
```

**abbrev** `GoalPNP.CertificatePair.output`

```lean
private abbrev output : K := some true
```

**def** `GoalPNP.CertificatePair.Alphabet`

```lean
private def Alphabet (Γ : Type) : K → Type
  | none => Option Γ
  | some _ => Γ
```

**abbrev** `GoalPNP.CertificatePair.Reg`

```lean
private abbrev Reg (Γ : Type) := Option (Option Γ)
```

**abbrev** `GoalPNP.CertificatePair.Stmt`

```lean
private abbrev Stmt (Γ : Type) := TM2.Stmt (Alphabet Γ) Phase (Reg Γ)
```

**abbrev** `GoalPNP.CertificatePair.Config`

```lean
private abbrev Config (Γ : Type) := TM2.Cfg (Alphabet Γ) Phase (Reg Γ)
```

**def** `GoalPNP.CertificatePair.next`

```lean
private def next (l : Phase) : Stmt Γ := load (fun _ => none) (goto fun _ => l)
```

**def** `GoalPNP.CertificatePair.machine`

> Reorders the tagged certificate-first pair to the verifier's input-first format.
> The map is applied during the first traversal of the certificate.

```lean
def machine [Fintype Γ] (sep : Γ) (letter : Γ → Γ) : FinTM2 where …
```

**def** `GoalPNP.CertificatePair.cfg`

```lean
private def cfg (l : Option Phase) (r : List (Option Γ)) (s o : List Γ) : Config Γ :=
  ⟨l, none, fun k => match k with
    | none => r
    | some false => s
    | some true => o⟩
```

**theorem** `GoalPNP.CertificatePair.cfg_ext` (proof elided · prova elidida)

```lean
private theorem cfg_ext {q r : Config Γ} (hl : q.l = r.l) (hv : q.var = r.var)
    (hs : ∀ k, q.stk k = r.stk k) : q = r := …
```

**theorem** `GoalPNP.CertificatePair.certCell` (proof elided · prova elidida)

```lean
private theorem certCell (a : Γ) (r : List (Option Γ)) (s o : List Γ) :
    (machine sep f).step (cfg (some saveCert) (some a :: r) s o) =
      some (cfg (some saveCert) r (f a :: s) o) := …
```

**theorem** `GoalPNP.CertificatePair.certDelimiter` (proof elided · prova elidida)

```lean
private theorem certDelimiter (r : List (Option Γ)) (s o : List Γ) :
    (machine sep f).step (cfg (some saveCert) (none :: r) s o) =
      some (cfg (some writeCert) r s o) := …
```

**theorem** `GoalPNP.CertificatePair.certWriteCell` (proof elided · prova elidida)

```lean
private theorem certWriteCell (a : Γ) (r : List (Option Γ)) (s o : List Γ) :
    (machine sep f).step (cfg (some writeCert) r (a :: s) o) =
      some (cfg (some writeCert) r s (a :: o)) := …
```

**theorem** `GoalPNP.CertificatePair.certWriteEnd` (proof elided · prova elidida)

```lean
private theorem certWriteEnd (r : List (Option Γ)) (o : List Γ) :
    (machine sep f).step (cfg (some writeCert) r [] o) =
      some (cfg (some saveData) r [] (sep :: o)) := …
```

**theorem** `GoalPNP.CertificatePair.dataCell` (proof elided · prova elidida)

```lean
private theorem dataCell (a : Γ) (r : List (Option Γ)) (s o : List Γ) :
    (machine sep f).step (cfg (some saveData) (some a :: r) s o) =
      some (cfg (some saveData) r (a :: s) o) := …
```

**theorem** `GoalPNP.CertificatePair.dataEnd` (proof elided · prova elidida)

```lean
private theorem dataEnd (s o : List Γ) :
    (machine sep f).step (cfg (some saveData) [] s o) =
      some (cfg (some writeData) [] s o) := …
```

**theorem** `GoalPNP.CertificatePair.dataWriteCell` (proof elided · prova elidida)

```lean
private theorem dataWriteCell (a : Γ) (s o : List Γ) :
    (machine sep f).step (cfg (some writeData) [] (a :: s) o) =
      some (cfg (some writeData) [] s (a :: o)) := …
```

**theorem** `GoalPNP.CertificatePair.dataWriteEnd` (proof elided · prova elidida)

```lean
private theorem dataWriteEnd (o : List Γ) :
    (machine sep f).step (cfg (some writeData) [] [] o) = some (cfg none [] [] o) := …
```

**def** `GoalPNP.CertificatePair.tick`

```lean
private def tick (q : Option (Config Γ)) : Option (Config Γ) := q.bind (machine sep f).step
```

**theorem** `GoalPNP.CertificatePair.tick_some` (proof elided · prova elidida)

```lean
private theorem tick_some (c : Config Γ) : tick sep f (some c) = (machine sep f).step c := …
```

**theorem** `GoalPNP.CertificatePair.saveCertRun` (proof elided · prova elidida)

```lean
private theorem saveCertRun (c : List Γ) (r : List (Option Γ)) (s o : List Γ) :
    (tick sep f)^[c.length + 1] (some (cfg (some saveCert) (c.map some ++ none :: r) s o)) =
      some (cfg (some writeCert) r ((c.map f).reverse ++ s) o) := …
```

**theorem** `GoalPNP.CertificatePair.writeCertRun` (proof elided · prova elidida)

```lean
private theorem writeCertRun (s : List Γ) (r : List (Option Γ)) (o : List Γ) :
    (tick sep f)^[s.length + 1] (some (cfg (some writeCert) r s o)) =
      some (cfg (some saveData) r [] (sep :: (s.reverse ++ o))) := …
```

**theorem** `GoalPNP.CertificatePair.saveDataRun` (proof elided · prova elidida)

```lean
private theorem saveDataRun (x s o : List Γ) :
    (tick sep f)^[x.length + 1] (some (cfg (some saveData) (x.map some) s o)) =
      some (cfg (some writeData) [] (x.reverse ++ s) o) := …
```

**theorem** `GoalPNP.CertificatePair.writeDataRun` (proof elided · prova elidida)

```lean
private theorem writeDataRun (s o : List Γ) :
    (tick sep f)^[s.length + 1] (some (cfg (some writeData) [] s o)) =
      some (cfg none [] [] (s.reverse ++ o)) := …
```

**theorem** `GoalPNP.CertificatePair.enter` (proof elided · prova elidida)

```lean
private theorem enter (w : List (Option Γ)) :
    initList (machine sep f) w = cfg (some saveCert) w [] [] := …
```

**theorem** `GoalPNP.CertificatePair.leave` (proof elided · prova elidida)

```lean
private theorem leave (w : List Γ) : haltList (machine sep f) w = cfg none [] [] w := …
```

**def** `GoalPNP.CertificatePair.outputs`

```lean
def outputs (c x : List Γ) : TM2OutputsInTime (machine sep f)
    (publicPair c x) (some (x ++ sep :: c.map f)) (2 * (publicPair c x).length + 2) := …
```

**def** `GoalPNP.CertificatePair.conversion`

```lean
noncomputable def conversion :
    TM2ComputableInPolyTime (fun p : List Γ × List Γ => publicPair p.1 p.2) id
      (fun p => p.2 ++ sep :: p.1.map f) where
  tm := machine sep f
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := by
    intro q
    change TM2OutputsInTime (machine sep f) ((publicPair q.1 q.2).map id)
      (some ((q.2 ++ sep :: q.1.map f).map id)) _
    simpa using outputs sep f q.1 q.2
```

