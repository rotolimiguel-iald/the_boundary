import TGLExt.Fronteira418.QWEN.ALagrangianaDaTGL

/-!
# Conexão KMS/GKLS (QWEN, 20/12/2026): o gerador da TGL na fórmula

Reescrita do `ConexaoKMSGKLS.lean` do Qwen. Correções de tipo: o espaço de Hilbert é o das funções das
`2ⁿ` atribuições em `ℂ` (no original, `Fin (2^n) → ℂ` com `x = y` entre tipos diferentes), e o
hamiltoniano é diagonal, com energia `Σⱼ cⱼ(x)`. O `gapEspectral` do original, definido por sorry, é aqui o gap do
gerador da TGL na fórmula, `G = β_TGL (P − 1)`, com `P` o projetor nos Nomes (as atribuições de energia zero):

* `projetor_idempotente`; ★ `gerador_anula_os_nomes` (`G(Pv) = 0`) e ★ `gerador_no_complemento`
  (`G(v − Pv) = −β_TGL (v − Pv)`): os autovalores são `0` e `−β_TGL`. O gap é `β_TGL = betatgl`, o mesmo
  em toda fórmula e em todo `n`: não é exponencialmente pequeno.
* `gapEspectralPolinomial_vale`: o enunciado do Qwen (`gap ≥ 1/p(n)`) vale, com `p` constante.
* parede ★ `o_projetor_le_o_nome`: `P 1 ≠ 0` se e só se há Nome. O que custa não é o gap: é escrever `P`,
  isto é, ler o Nome; na fita isso é `AFronteira` (`a_lagrangiana_na_fita_e_a_fronteira`).

O enunciado vazio `gapPolinomial_implica_P_NP : … → True` do original não foi trazido.

Sem sorry, sem axioma novo.
-/

set_option autoImplicit false

namespace Fronteira418.QWEN

open TGLExt.TraducaoTuring

/-- O espaço de Hilbert da fórmula: amplitudes nas `2ⁿ` atribuições (a base computacional `|x⟩`). -/
abbrev espacoHilbert (n : ℕ) : Type := (Fin n → Bool) → ℂ

open Classical in
/-- O vetor da base computacional `|x⟩`. -/
noncomputable def baseComputacional {n : ℕ} (x : Fin n → Bool) : espacoHilbert n :=
  fun y => if x = y then 1 else 0

/-- O hamiltoniano diagonal: a energia de `|x⟩` é o número de cláusulas violadas. -/
noncomputable def Hamiltoniano {n : ℕ} (φ : Formula n) (x : Fin n → Bool) : ℂ :=
  ((∑ j, custoClausula φ j x : ℝ) : ℂ)

/-- Um estado clássico: uma distribuição de probabilidade nas atribuições. -/
def estadoClassico {n : ℕ} (p : (Fin n → Bool) → ℝ) : Prop :=
  (∀ x, 0 ≤ p x) ∧ ∑ x, p x = 1

/-- A energia esperada `Σₓ p(x) E(x)`. -/
noncomputable def energiaEsperada {n : ℕ} (φ : Formula n) (p : (Fin n → Bool) → ℝ) : ℝ :=
  ∑ x, p x * ∑ j, custoClausula φ j x

/-- A entropia de um estado clássico, `−Σₓ p(x) log p(x)`. -/
noncomputable def entropiaClassica {n : ℕ} (p : (Fin n → Bool) → ℝ) : ℝ :=
  -∑ x, p x * Real.log (p x)

/-- A energia livre `F = ⟨H⟩ − (1/β) S`. -/
noncomputable def energiaLivre {n : ℕ} (φ : Formula n) (β : ℝ) (p : (Fin n → Bool) → ℝ) : ℝ :=
  energiaEsperada φ p - (1 / β) * entropiaClassica p

open Classical in
/-- O projetor nos Nomes: guarda as amplitudes das atribuições de energia zero. -/
noncomputable def projetorNomes {n : ℕ} (φ : Formula n) (v : espacoHilbert n) : espacoHilbert n :=
  fun x => if lagrangiana φ x (fun _ => 0) = 0 then v x else 0

/-- O gerador da TGL na fórmula: `G = β_TGL (P − 1)`. -/
noncomputable def geradorTGL (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    espacoHilbert n :=
  fun x => (β_TGL c : ℂ) * (projetorNomes φ v x - v x)

theorem projetor_idempotente {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    projetorNomes φ (projetorNomes φ v) = projetorNomes φ v := by
  funext x
  unfold projetorNomes
  split <;> simp_all

theorem projetor_do_complemento {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    projetorNomes φ (v - projetorNomes φ v) = 0 := by
  funext x
  simp only [projetorNomes, Pi.sub_apply, Pi.zero_apply]
  split <;> simp_all

/-- ★ Os Nomes são o núcleo do gerador: `G(Pv) = 0`. -/
theorem gerador_anula_os_nomes (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    geradorTGL c φ (projetorNomes φ v) = 0 := by
  funext x
  simp [geradorTGL, projetor_idempotente]

/-- ★ No complemento dos Nomes o gerador é `−β_TGL`: `G(v − Pv) = −β_TGL (v − Pv)`. -/
theorem gerador_no_complemento (c : TGLExt.TGLCoupling) {n : ℕ} (φ : Formula n) (v : espacoHilbert n) :
    geradorTGL c φ (v - projetorNomes φ v) = (-(β_TGL c : ℂ)) • (v - projetorNomes φ v) := by
  funext x
  have h := congrFun (projetor_do_complemento φ v) x
  simp only [Pi.zero_apply] at h
  simp only [geradorTGL, Pi.smul_apply, smul_eq_mul, Pi.sub_apply]
  rw [h]
  ring

/-- O gap espectral do gerador da TGL: `β_TGL` (autovalores `0` e `−β_TGL`). -/
def gapEspectral (c : TGLExt.TGLCoupling) : ℝ := β_TGL c

/-- O enunciado do Qwen: o gap é pelo menos `1/p(n)` para algum `p`. -/
def gapEspectralPolinomial (c : TGLExt.TGLCoupling) (n : ℕ) : Prop :=
  ∃ p : ℕ → ℕ, 1 / (p n : ℝ) ≤ gapEspectral c

theorem gapEspectralPolinomial_vale (c : TGLExt.TGLCoupling) (n : ℕ) : gapEspectralPolinomial c n := by
  refine ⟨fun _ => ⌈1 / β_TGL c⌉₊, ?_⟩
  show 1 / (⌈1 / β_TGL c⌉₊ : ℝ) ≤ β_TGL c
  have hβ := β_TGL_pos c
  have h2 : 0 < 1 / β_TGL c := by positivity
  have h1 : 1 / β_TGL c ≤ (⌈1 / β_TGL c⌉₊ : ℝ) := Nat.le_ceil _
  calc 1 / (⌈1 / β_TGL c⌉₊ : ℝ) ≤ 1 / (1 / β_TGL c) := one_div_le_one_div_of_le h2 h1
    _ = β_TGL c := one_div_one_div _

/-- ★ Parede: o projetor nos Nomes lê o Nome. `P 1 ≠ 0` se e só se a fórmula tem Nome. -/
theorem o_projetor_le_o_nome {n : ℕ} (φ : Formula n) :
    projetorNomes φ (fun _ => 1) ≠ 0 ↔ decideSAT φ = true := by
  rw [decideSAT_true_iff]
  constructor
  · intro h
    by_contra hn
    push_neg at hn
    apply h
    funext x
    simp only [projetorNomes, Pi.zero_apply]
    rw [if_neg]
    intro hx
    obtain ⟨C, hC, hf⟩ := hn x
    exact hf ((lagrangiana_eq_zero_iff φ x _ fun _ => le_refl 0).mp hx C hC)
  · rintro ⟨x, hx⟩ h
    have h2 := congrFun h x
    simp only [projetorNomes, Pi.zero_apply] at h2
    rw [if_pos ((lagrangiana_eq_zero_iff φ x _ fun _ => le_refl 0).mpr hx)] at h2
    exact one_ne_zero h2

end Fronteira418.QWEN

#print axioms Fronteira418.QWEN.projetor_idempotente
#print axioms Fronteira418.QWEN.projetor_do_complemento
#print axioms Fronteira418.QWEN.gerador_anula_os_nomes
#print axioms Fronteira418.QWEN.gerador_no_complemento
#print axioms Fronteira418.QWEN.gapEspectralPolinomial_vale
#print axioms Fronteira418.QWEN.o_projetor_le_o_nome
