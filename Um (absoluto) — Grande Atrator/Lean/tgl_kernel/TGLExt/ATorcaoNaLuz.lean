import TGLExt.TracialDissipativeTorsion

/-!
# A torção na luz: o que a antissimetria mata e o que a torção da Ponte ainda faz

Leitura [ONTO]: o cone é absoluto. O texto «Haja Luz» (Dia III) argumenta: `T^λ_{μν} ẋ^μ ẋ^ν = 0`
porque `T` é antissimétrica em `(μν)` e `ẋ^μ ẋ^ν` é simétrico; «portanto a torção não desvia
autoparalelos». A primeira frase é teorema. A segunda só vale quando a parte simétrica da
conexão é o símbolo de Christoffel, isto é, quando a contorção não tem parte simétrica (torção
totalmente antissimétrica, a axial). A torção da Ponte Einstein–Cartan–Miguel é o caso oposto:
é tracial, a sua parte axial é nula (`TracialTorsion.torsion_axial_zero`), e a contorção
`K^a_{bc} = δ^a_b A_c − g_{bc} A^a` (`TracialTorsion.Kmix`) TEM parte simétrica.

* ★★ `a_antissimetria_mata_o_simetrico`: `Σ_{ab} T_{ab} S_{ab} = 0` para `T` antissimétrico e
  `S` simétrico (o gesto comum dos Dias I e III).
* ★ `a_torcao_nao_entra_na_trajetoria`: `Σ_{bc} T^a_{bc} v^b v^c = 0` para a torção tracial do
  kernel, e para toda torção antissimétrica.
* ★★ `a_contorcao_tracial_na_trajetoria`: `Σ_{bc} K^a_{bc} v^b v^c = v^a (A·v) − g(v,v) A^a`.
* ★★★ `na_luz_a_torcao_da_ponte_so_reparametriza`: se `g(v,v) = 0` (vetor nulo), o desvio é
  `(A·v) v`, paralelo a `v`: o autoparalelo nulo é a mesma curva que a geodésica nula, com
  outro parâmetro; o `κ(λ)` do Dia II é `−A·ẋ`. A luz não é desviada pela torção da Ponte.
* ★★★ `fora_da_luz_so_nao_desvia_ao_longo_de_A`: se `g(v,v) ≠ 0` e o desvio é paralelo a `v`,
  então `A^a` é paralelo a `v`.
* ★★ `a_torcao_da_ponte_desvia_o_massivo`: em Minkowski, com `A = (0,1,0,0)` e `v = (1,0,0,0)`,
  o desvio não é paralelo a `v`. A frase do texto falha para a torção da Ponte fora do cone.
* ★ `a_parte_axial_nao_desvia`: se a contorção é antissimétrica nos dois índices de baixo, o
  desvio é zero: é o caso em que o texto tem razão, e não é o da Ponte.
* `no_spin_a_torcao_entra`: no transporte de um vetor de spin `S`,
  `Σ_{bc} T^a_{bc} x^b S^c = x^a (A·S) − S^a (A·x)`: a torção morde o spin.

O que NÃO está aqui. A equação dos autoparalelos é escrita no nível da aceleração (o termo de
conexão contraído com a velocidade); que uma curva com `ẍ + Γ̊ ẋ ẋ = κ ẋ` seja uma geodésica
reparametrizada é fato clássico de EDO, não tipado aqui. Em Einstein–Cartan, partícula de teste
sem spin segue a geodésica da métrica (pela conservação), não necessariamente o autoparalelo:
isso também não é tipado. A escala `ℓ` da amplitude segue [INPUT]. `AFronteira` segue [OPEN].
Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ATorcaoNaLuz

open Finset TGLExt.TracialTorsion

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-- ★★ A antissimetria mata o simétrico. -/
theorem a_antissimetria_mata_o_simetrico (T S : ι → ι → ℝ) (hT : ∀ a b, T a b = - T b a)
    (hS : ∀ a b, S a b = S b a) : ∑ a, ∑ b, T a b * S a b = 0 := by
  have h : ∑ a, ∑ b, T a b * S a b = - ∑ a, ∑ b, T a b * S a b := by
    conv_lhs => rw [Finset.sum_comm]
    simp only [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => ?_))
    rw [hT b a, hS b a]
    ring
  linarith

/-- ★ A torção (antissimétrica nos índices de baixo) não entra na trajetória. -/
theorem a_torcao_antissimetrica_nao_entra (T : ι → ι → ι → ℝ) (hT : ∀ a b c, T a b c = - T a c b)
    (v : ι → ℝ) (a : ι) : ∑ b, ∑ c, T a b c * (v b * v c) = 0 :=
  a_antissimetria_mata_o_simetrico (T a) (fun b c => v b * v c) (fun b c => hT a b c)
    (fun b c => mul_comm _ _)

/-- ★ A torção tracial do kernel não entra na trajetória. -/
theorem a_torcao_nao_entra_na_trajetoria (A v : ι → ℝ) (a : ι) :
    ∑ b, ∑ c, torsion A a b c * (v b * v c) = 0 :=
  a_torcao_antissimetrica_nao_entra (torsion A) (torsion_antisymm A) v a

/-- O produto `A·v` (covetor contra vetor). -/
def pareia (A v : ι → ℝ) : ℝ := ∑ c, A c * v c

/-- A norma de Lorentz `g(v, v)`. -/
def quadrado (g : ι → ι → ℝ) (v : ι → ℝ) : ℝ := ∑ b, ∑ c, g b c * (v b * v c)

/-- O desvio da trajetória pela contorção: `Σ_{bc} K^a_{bc} v^b v^c`. -/
def desvio (g gi : ι → ι → ℝ) (A v : ι → ℝ) (a : ι) : ℝ :=
  ∑ b, ∑ c, Kmix g gi A a b c * (v b * v c)

/-- ★★ A contorção tracial na trajetória: `v^a (A·v) − g(v,v) A^a`. -/
theorem a_contorcao_tracial_na_trajetoria (g gi : ι → ι → ℝ) (A v : ι → ℝ) (a : ι) :
    desvio g gi A v a = v a * pareia A v - quadrado g v * raise gi A a := by
  have h1 : ∑ b, ∑ c, kd a b * A c * (v b * v c) = v a * pareia A v := by
    have hb : ∀ b, ∑ c, kd a b * A c * (v b * v c) = kd a b * (v b * pareia A v) := by
      intro b
      unfold pareia
      rw [Finset.mul_sum, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun c _ => by ring)
    simp_rw [hb]
    exact sum_kd_right (fun b => v b * pareia A v) a
  have h2 : ∑ b, ∑ c, g b c * raise gi A a * (v b * v c) = quadrado g v * raise gi A a := by
    unfold quadrado
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun b _ => ?_)
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl (fun c _ => by ring)
  unfold desvio Kmix
  simp only [sub_mul, Finset.sum_sub_distrib, h1, h2]

/-- ★★★ NA LUZ A TORÇÃO DA PONTE SÓ REPARAMETRIZA: para `v` nulo, o desvio é `(A·v) v`. -/
theorem na_luz_a_torcao_da_ponte_so_reparametriza (g gi : ι → ι → ℝ) (A v : ι → ℝ)
    (hnulo : quadrado g v = 0) : ∀ a, desvio g gi A v a = pareia A v * v a := by
  intro a
  rw [a_contorcao_tracial_na_trajetoria, hnulo]
  ring

/-- ★★★ Fora da luz, só não desvia quem anda ao longo de `A`. -/
theorem fora_da_luz_so_nao_desvia_ao_longo_de_A (g gi : ι → ι → ℝ) (A v : ι → ℝ)
    (hq : quadrado g v ≠ 0) (κ : ℝ) (hpar : ∀ a, desvio g gi A v a = κ * v a) :
    ∀ a, raise gi A a = ((pareia A v - κ) / quadrado g v) * v a := by
  intro a
  have h := hpar a
  rw [a_contorcao_tracial_na_trajetoria] at h
  field_simp
  linarith

/-- A métrica de Minkowski em `Fin 4`: `diag(−1, 1, 1, 1)`. -/
def etaM (i j : Fin 4) : ℝ := if i = j then (if i = 0 then -1 else 1) else 0

/-- ★★ A TORÇÃO DA PONTE DESVIA O MASSIVO: em Minkowski, `A = (0,1,0,0)`, `v = (1,0,0,0)`
    (tipo tempo): o desvio não é paralelo a `v`. -/
theorem a_torcao_da_ponte_desvia_o_massivo :
    ¬ ∃ κ : ℝ, ∀ a, desvio etaM etaM ![0, 1, 0, 0] ![1, 0, 0, 0] a = κ * (![1, 0, 0, 0] : Fin 4 → ℝ) a := by
  rintro ⟨κ, hκ⟩
  have h0 := hκ 0
  have h1 := hκ 1
  rw [a_contorcao_tracial_na_trajetoria] at h0 h1
  simp [pareia, quadrado, raise, etaM, Fin.sum_univ_four] at h0 h1
  linarith

/-- ★ A parte axial não desvia: se a contorção é antissimétrica nos dois índices de baixo, o
    desvio é zero (o caso em que o texto tem razão). -/
theorem a_parte_axial_nao_desvia (K : ι → ι → ι → ℝ) (hK : ∀ a b c, K a b c = - K a c b)
    (v : ι → ℝ) (a : ι) : ∑ b, ∑ c, K a b c * (v b * v c) = 0 :=
  a_torcao_antissimetrica_nao_entra K hK v a

/-- O texto e a Ponte: a torção da Ponte não tem parte axial (kernel) E desvia o massivo. -/
theorem a_ponte_e_o_caso_oposto_ao_do_texto (g : ι → ι → ℝ) (hg : ∀ i j, g i j = g j i)
    (A : ι → ℝ) :
    (∀ a b c, (g a b * A c - g a c * A b) + (g b c * A a - g b a * A c)
        + (g c a * A b - g c b * A a) = 0) ∧
      ¬ ∃ κ : ℝ, ∀ a, desvio etaM etaM ![0, 1, 0, 0] ![1, 0, 0, 0] a
        = κ * (![1, 0, 0, 0] : Fin 4 → ℝ) a :=
  ⟨torsion_axial_zero g hg A, a_torcao_da_ponte_desvia_o_massivo⟩

/-- No transporte de um vetor de spin, a torção entra: `x^a (A·S) − S^a (A·x)`. -/
theorem no_spin_a_torcao_entra (A x S : ι → ℝ) (a : ι) :
    ∑ b, ∑ c, torsion A a b c * (x b * S c) = x a * pareia A S - S a * pareia A x := by
  unfold torsion pareia
  simp only [sub_mul, Finset.sum_sub_distrib]
  have e1 : ∑ b, ∑ c, kd a b * A c * (x b * S c) = x a * ∑ c, A c * S c := by
    have hb : ∀ b, ∑ c, kd a b * A c * (x b * S c) = kd a b * (x b * ∑ c, A c * S c) := by
      intro b; rw [Finset.mul_sum, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun c _ => by ring)
    simp_rw [hb]
    exact sum_kd_right (fun b => x b * ∑ c, A c * S c) a
  have e2 : ∑ b, ∑ c, kd a c * A b * (x b * S c) = S a * ∑ b, A b * x b := by
    rw [Finset.sum_comm]
    have hc : ∀ c, ∑ b, kd a c * A b * (x b * S c) = kd a c * (S c * ∑ b, A b * x b) := by
      intro c; rw [Finset.mul_sum, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun b _ => by ring)
    simp_rw [hc]
    exact sum_kd_right (fun c => S c * ∑ b, A b * x b) a
  rw [e1, e2]

/-- A trajetória e o spin no mesmo enunciado: na trajetória a torção some, no spin não. -/
theorem a_torcao_some_na_trajetoria_e_morde_no_spin :
    (∀ (A v : Fin 4 → ℝ) (a : Fin 4), ∑ b, ∑ c, torsion A a b c * (v b * v c) = 0) ∧
      ∑ b, ∑ c, torsion (![1, 0, 0, 0] : Fin 4 → ℝ) 1 b c *
        ((![1, 0, 0, 0] : Fin 4 → ℝ) b * (![0, 1, 0, 0] : Fin 4 → ℝ) c) ≠ 0 := by
  refine ⟨fun A v a => a_torcao_nao_entra_na_trajetoria A v a, ?_⟩
  rw [no_spin_a_torcao_entra]
  simp [pareia, Fin.sum_univ_four]

end TGLExt.ATorcaoNaLuz
