import TGLExt.OCocicloEmTodoTipo

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O estado do vácuo perturbado por um relógio

`ω^κ(x) = ω(x·u_κ(−i))`, o estado de Araki, em C*-álgebra de qualquer tipo com `ω` KMS para o fluxo.

* ★★★★ `o_estado_perturbado_e_kms`: `ω^κ` é KMS para o fluxo perturbado.
* ★★★★ `a_condicao_relativa`: `ω^κ(y·x) = ω(x·u(−i)·σ_{−i}(y))`, que na literatura é a
  condição de fronteira do cociclo `[Dω^κ : Dω]` [KNOWN: Connes, 1973].
* ★★★★ `o_estado_perturbado_e_positivo`, `o_estado_perturbado_e_fiel` (por `u(−i) = u(−i/2)·σ_{−i/2}(u(−i/2))`).
* ★★★★ `a_cadeia_dos_estados`: `(ω^κ)^μ = ω^{κ+μ}`; ★★★ `o_vacuo_de_volta`.
* ★★★★ `o_estado_kms_e_invariante` (Liouville na faixa periódica).
* ★★★★ `o_cociclo_entre_estados`, `o_gerador_e_a_diferenca` (`−i(κ − μ)`), `trivial_sse`.

## Estatuto

Relógios limitados e inteiros. `ω^κ` não está normalizado (a normalização soma uma constante a `κ`). `AFronteira` não se
move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OEstadoPerturbadoPeloRelogio

open Filter Topology Complex
open OCocicloEmTodoTipo OCocicloEmTodoTipo.Fluxo

noncomputable section

variable {A : Type*} [CStarAlgebra A] (F : Fluxo A)

/-! ## 1. O estado KMS e o estado perturbado -/

/-- [DEF] `ω` É KMS para o fluxo (temperatura inversa 1): `ω(x·y) = ω(y·σ_{−i}(x))` para todo `x` inteiro. -/
def KMS (ω : A →L[ℂ] ℂ) : Prop := ∀ x y : A, F.Inteiro x → ω (x * y) = ω (y * F.em x (-I))

open scoped ComplexOrder in
/-- [DEF] `ω` É POSITIVO. -/
def Positivo (ω : A →L[ℂ] ℂ) : Prop := ∀ x : A, 0 ≤ ω (star x * x)

/-- [DEF] `ω` É FIEL: `ω(x*x) = 0` só em `x = 0`. -/
def Fiel (ω : A →L[ℂ] ℂ) : Prop := ∀ x : A, ω (star x * x) = 0 → x = 0

/-- [DEF] O ESTADO PERTURBADO PELO RELÓGIO: `ω^κ(x) = ω(x·u_κ(−i))`. -/
def estado (ω : A →L[ℂ] ℂ) (κ : A) : A →L[ℂ] ℂ := ω.comp ((ContinuousLinearMap.mul ℂ A).flip (coc F κ (-I)))

@[simp] theorem estado_apply (ω : A →L[ℂ] ℂ) (κ x : A) : estado F ω κ x = ω (x * coc F κ (-I)) := rfl

variable {F} {κ : A} {ω : A →L[ℂ] ℂ}

/-- ★★★★ O ESTADO PERTURBADO É KMS PARA O FLUXO PERTURBADO, nos elementos inteiros do fluxo de
    partida, para `ω` KMS e `κ` relógio. -/
theorem o_estado_perturbado_e_kms (h : Relogio F κ) (hω : KMS F ω) :
    ∀ x y : A, F.Inteiro x → estado F ω κ (x * y) = estado F ω κ (y * (perturbado h).em x (-I)) := by
  intro x y hx
  rw [(orbita_perturbada h hx.orbita).em_eq, estado_apply, estado_apply, mul_assoc x, hω x _ hx]
  congr 1
  show _ = y * (coc F κ (-I) * F.em x (-I) * cocInv F κ (-I)) * coc F κ (-I)
  simp only [mul_assoc, inv_mul_coc h.inteiro, mul_one]

/-- ★★★★ A CONDIÇÃO RELATIVA DE CONNES: `ω^κ(y·x) = ω(x·u(−i)·σ_{−i}(y))`. Na literatura, é a condição de
    fronteira que caracteriza o cociclo `[Dω^κ : Dω]` [KNOWN: Connes, 1973]; a caracterização não é
    enunciada aqui. -/
theorem a_condicao_relativa (hω : KMS F ω) (x y : A) (hy : F.Inteiro y) :
    estado F ω κ (y * x) = ω (x * (coc F κ (-I) * F.em y (-I))) := by
  rw [estado_apply, mul_assoc, hω y _ hy, mul_assoc]

/-- A raiz do estado: `u(−i) = u(−i/2)·σ_{−i/2}(u(−i/2))` e `σ_{i/2}(u(−i/2)) = u(−i/2)*`. -/
theorem a_raiz_do_estado (h : Relogio F κ) (hω : KMS F ω) (y : A) :
    ω (y * coc F κ (-I)) = ω (star (coc F κ (-I / 2)) * (y * coc F κ (-I / 2))) := by
  set a := coc F κ (-I / 2) with ha
  have o := orbita_do_cociclo h.inteiro (-I / 2)
  have e1 : star a = cocInv F κ (I / 2) := by
    rw [← estrela_do_cociclo h, ha]
    congr 2
    rw [map_div₀, Complex.conj_I, map_ofNat]
  have e2 : F.Orbita (star a) fun z => cocInv F κ (I / 2 + z) * coc F κ (I / 2 + z + -I / 2) := by
    have o1 := o.desloca (I / 2)
    have e : cocInv F κ (I / 2) * coc F κ (I / 2 + -I / 2) = star a := by
      rw [show I / 2 + -I / 2 = (0:ℂ) by ring, coc_zero h.inteiro, mul_one, e1]
    rw [e] at o1
    exact o1
  rw [hω (star a) _ e2.inteiro, e2.em_eq]
  congr 1
  simp only
  rw [show I / 2 + -I = -I / 2 by ring, show -I / 2 + -I / 2 = -I by ring, mul_assoc y, ← mul_assoc a, ha,
    coc_mul_inv h.inteiro, one_mul]

/-- ★★★ `ω^κ(x*x) = ω((x·a)*(x·a))` com `a = u(−i/2)`. -/
theorem estado_no_quadrado (h : Relogio F κ) (hω : KMS F ω) (x : A) :
    estado F ω κ (star x * x) = ω (star (x * coc F κ (-I / 2)) * (x * coc F κ (-I / 2))) := by
  rw [estado_apply, a_raiz_do_estado h hω, star_mul]
  simp only [mul_assoc]

/-- ★★★★ O ESTADO PERTURBADO É POSITIVO. -/
theorem o_estado_perturbado_e_positivo (h : Relogio F κ) (hω : KMS F ω) (hp : Positivo ω) :
    Positivo (estado F ω κ) := fun x => by
  rw [estado_no_quadrado h hω]; exact hp _

/-- ★★★★ O ESTADO PERTURBADO É FIEL quando `ω` é fiel. -/
theorem o_estado_perturbado_e_fiel (h : Relogio F κ) (hω : KMS F ω) (hf : Fiel ω) : Fiel (estado F ω κ) := by
  intro x hx
  rw [estado_no_quadrado h hω] at hx
  have h1 := hf _ hx
  have h2 := congrArg (fun q => q * cocInv F κ (-I / 2)) h1
  simpa only [mul_assoc, coc_mul_inv h.inteiro, mul_one, zero_mul] using h2

/-- ★★★★ A CADEIA DOS ESTADOS: `(ω^κ)^μ = ω^{κ+μ}`. Os estados perturbados por relógios formam uma família só, e
qualquer um deles serve de ponto de partida. -/
theorem a_cadeia_dos_estados (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) :
    estado (perturbado h) (estado F ω κ) μ = estado F ω (κ + μ) := by
  ext x
  rw [estado_apply, estado_apply, estado_apply, mul_assoc, regra_da_cadeia h hμ]

theorem coc_do_zero (z : ℂ) : coc F (0 : A) z = 1 := by
  have hz := (Relogio.zero (F := F)).inteiro
  refine (congrFun (coc_unico hz (u := fun _ => 1) rfl fun z => ?_) z).symm
  have e : coef F (0 : A) z = 0 := by
    unfold coef
    rw [Fluxo.Orbita.em_eq (f := fun _ => 0) ⟨differentiable_const _, fun _ => (map_zero _).symm⟩, smul_zero]
  rw [e, mul_zero]
  exact hasDerivAt_const z 1

theorem estado_zero : estado F ω 0 = ω := by
  ext x; rw [estado_apply, coc_do_zero, mul_one]

/-- ★★★ A VOLTA: perturbar por `κ` e depois por `−κ` devolve o vácuo. -/
theorem o_vacuo_de_volta (h : Relogio F κ) : estado (perturbado h) (estado F ω κ) (-κ) = ω := by
  rw [a_cadeia_dos_estados h h.nega, add_neg_cancel, estado_zero]

/-! ## 2. O estado KMS é invariante -/

/-- ★★★★ O ESTADO KMS É INVARIANTE PELO SEU FLUXO nos elementos inteiros (Liouville na faixa periódica). -/
theorem o_estado_kms_e_invariante (hω : KMS F ω) {x : A} (hx : F.Inteiro x) (z : ℂ) : ω (F.em x z) = ω x := by
  have o := hx.orbita
  have per : ∀ z, ω (F.em x (z + -I)) = ω (F.em x z) := by
    intro z
    have h1 := hω (F.em x z) 1 (o.desloca z).inteiro
    rw [mul_one, one_mul, (o.desloca z).em_eq] at h1
    exact h1.symm
  have hd : Differentiable ℂ fun z => ω (F.em x z) := ω.differentiable.comp o.1
  have hper : Function.Periodic (fun z => ω (F.em x z)) I := by
    intro z
    have h1 := per (z + I)
    rw [add_neg_cancel_right] at h1
    exact h1.symm
  obtain ⟨C, hC⟩ := (isCompact_Icc (a := (0:ℝ)) (b := 1)).exists_bound_of_continuousOn
    (f := fun s : ℝ => F.em x (s * I)) (o.1.continuous.comp (by fun_prop)).continuousOn
  have hb : Bornology.IsBounded (Set.range fun z => ω (F.em x z)) := by
    refine isBounded_iff_forall_norm_le.mpr ⟨‖ω‖ * C, ?_⟩
    rintro _ ⟨z, rfl⟩
    have e1 : ω (F.em x z) = ω (F.em x (z.re + (Int.fract z.im : ℝ) * I)) := by
      have h1 := hper.sub_int_mul_eq ⌊z.im⌋ (x := z)
      rw [← h1]
      congr 2
      apply Complex.ext <;> simp
    show ‖ω (F.em x z)‖ ≤ _
    rw [e1]
    refine (ω.le_opNorm _).trans ?_
    gcongr
    have e2 : F.em x (z.re + (Int.fract z.im : ℝ) * I) = F.σ z.re (F.em x ((Int.fract z.im : ℝ) * I)) := by
      rw [← (o.desloca _).2, add_comm]
    rw [e2, F.norma]
    exact hC _ ⟨Int.fract_nonneg _, (Int.fract_lt_one _).le⟩
  have h1 := hd.apply_eq_apply_of_bounded hb z 0
  simp only [o.zero] at h1
  exact h1

/-! ## 3. O cociclo entre dois estados perturbados -/

/-- [DEF] O COCICLO DE CONNES ENTRE DOIS ESTADOS: `[Dω^κ : Dω^μ]_t = u_κ(t)·u_μ(t)*`. -/
def entre (F : Fluxo A) (κ μ : A) (t : ℝ) : A := coc F κ t * star (coc F μ t)

/-- ★★★★ O cociclo entre `ω^κ` e `ω^μ` é o cociclo de `κ − μ` com `ω^μ` como vácuo: só a diferença dos relógios
conta, lida no fluxo da perna de partida. -/
theorem o_cociclo_entre_estados {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) (t : ℝ) :
    entre F κ μ t = coc (perturbado hμ) (κ - μ) t := by
  have h1 := regra_da_cadeia hμ (h.menos hμ) (t:ℂ)
  rw [add_sub_cancel] at h1
  unfold entre
  rw [← h1, ← inv_real hμ, mul_assoc, coc_mul_inv hμ.inteiro, mul_one]

/-- ★★★ A regra da cadeia entre três estados. -/
theorem a_cadeia_dos_cociclos {μ ν : A} (hμ : Relogio F μ) (t : ℝ) :
    entre F κ μ t * entre F μ ν t = entre F κ ν t := by
  unfold entre
  have := (Unitary.mem_iff.mp (coc_unitario hμ t)).1
  calc coc F κ t * star (coc F μ t) * (coc F μ t * star (coc F ν t))
      = coc F κ t * (star (coc F μ t) * coc F μ t) * star (coc F ν t) := by noncomm_ring
    _ = _ := by rw [this, mul_one]

theorem na_reta {f : ℂ → A} {f' : A} {t : ℝ} (h : HasDerivAt f f' (t:ℂ)) : HasDerivAt (fun s : ℝ => f s) f' t := by
  have h1 := h.scomp t (Complex.ofRealCLM.hasDerivAt (x := t))
  simp only [Complex.ofRealCLM_apply, Complex.ofReal_one, one_smul] at h1
  exact h1

/-- O gerador do cociclo: a derivada em `t = 0` é `−i·κ`. -/
theorem o_gerador_do_coc (h : F.Inteiro κ) : HasDerivAt (coc F κ) ((-I) • κ) 0 := by
  have h1 := coc_deriv h 0
  rw [coc_zero h, one_mul] at h1
  unfold coef at h1
  rwa [h.orbita.zero] at h1

theorem o_gerador_na_reta (h : F.Inteiro κ) : HasDerivAt (fun t : ℝ => coc F κ t) ((-I) • κ) 0 := by
  have h1 := o_gerador_do_coc h
  rw [← Complex.ofReal_zero] at h1
  exact na_reta h1

/-- ★★★★ O GERADOR DO COCICLO ENTRE DOIS ESTADOS É A DIFERENÇA DOS RELÓGIOS. -/
theorem o_gerador_e_a_diferenca {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) :
    HasDerivAt (entre F κ μ) ((-I) • (κ - μ)) 0 := by
  have e : entre F κ μ = fun t : ℝ => coc (perturbado hμ) (κ - μ) t := funext (o_cociclo_entre_estados h hμ)
  rw [e]
  exact o_gerador_na_reta (hμ.perturba (h.menos hμ)).inteiro

/-- ★★★★ O COCICLO É TRIVIAL SÓ QUANDO OS RELÓGIOS COINCIDEM. -/
theorem trivial_sse {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) : (∀ t, entre F κ μ t = 1) ↔ κ = μ := by
  constructor
  · intro h1
    have e : entre F κ μ = fun _ => 1 := funext h1
    have h2 := o_gerador_e_a_diferenca h hμ
    rw [e] at h2
    have h3 := h2.unique (hasDerivAt_const (0:ℝ) (1:A))
    exact sub_eq_zero.mp ((smul_eq_zero.mp h3).resolve_left (neg_ne_zero.mpr I_ne_zero))
  · rintro rfl t
    exact (Unitary.mem_iff.mp (coc_unitario h t)).2

end

end TGLExt.OEstadoPerturbadoPeloRelogio
