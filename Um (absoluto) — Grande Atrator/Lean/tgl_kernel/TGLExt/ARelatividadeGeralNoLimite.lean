import TGLExt.ABirefringenciaDoVacuo

/-!
# A relatividade geral no limite: o zero da birefringência é o resgate, não a falta

Leitura [ONTO], palavras do operador (27/12/2026): o zero da birefringência «não separa a TGL da
relatividade geral, ao contrário, ele confirma que a TGL resgata a relatividade geral no limite
assintótico». O `um.py` já o diz: «a relatividade geral é o limite clássico recuperado
(correspondência, não disputa)»; e o README: «General Relativity is the classical limit of the
theory». Esta pedra liga, em teorema, os zeros de `ABirefringenciaDoVacuo` e de `ATorcaoNaLuz` a
esse resgate, para a conexão da Ponte `Γ = Γ̊ + K` com a torção tracial de amplitude
`A = (θ_M / ((n−1)ℓ))·u`, `θ_M = arcsin √betatgl` (`TracialTorsion`: «a escala ℓ de
α = θ_M/((n−1)ℓ) [INPUT]»).

1. NA LUZ, O RESGATE É EXATO (para todo `betatgl` e toda `ℓ`, sem limite):
   o autoparalelo nulo é a geodésica nula reparametrizada
   (`ATorcaoNaLuz.na_luz_a_torcao_da_ponte_so_reparametriza`); o símbolo do fóton com o eixo axial
   da Ponte é o de Maxwell sem CFJ (`ABirefringenciaDoVacuo.a_birefringencia_do_vacuo_na_tgl`),
   logo as duas helicidades andam em `ω² = κ²`; e o gráviton anda no cone (`c_g = c`).
2. FORA DA LUZ, O RESGATE É ASSINTÓTICO:
   ★★ `o_desvio_e_linear_na_torcao`: o desvio da trajetória é linear na amplitude `A`.
   ★★★ `o_desvio_do_massivo_some_no_limite`: com a amplitude `s(ℓ) → 0`, o desvio tende a zero:
   o autoparalelo massivo volta à geodésica de Levi-Civita.
   ★★★ `o_einstein_da_ponte_tende_ao_de_levi_civita`: pela forma fechada do kernel
   (`TracialTorsion.einstein_closed_form`), `G_{bd}(ℓ) → G̊_{bd}`: o tensor de Einstein da Ponte
   tende ao da relatividade geral.
   ★★ `a_amplitude_da_ponte_some_no_limite_assintotico`: `θ_M/((n−1)ℓ) → 0` quando `ℓ → ∞`.
   ★ `a_amplitude_da_ponte_some_com_betatgl`: `arcsin √b / ((n−1)ℓ) → 0` quando `b → 0`.
3. ★★★★ `a_tgl_resgata_a_relatividade_geral`: tudo num só termo.

Leitura do zero: a TGL prevê birefringência do vácuo 0 e `c_g = c` porque, na luz, a conexão da
Ponte já é a da relatividade geral; e fora da luz a diferença é de ordem `θ_M/ℓ` e some no limite
assintótico. Uma detecção de birefringência do vácuo, ou de `c_g ≠ c`, refutaria esse resgate.

O que NÃO está aqui: a convergência das soluções da equação de campo (só a do tensor de Einstein
ponto a ponto, com `∇̊A` escalado com `A`); a identificação de `ℓ` (segue [INPUT]); a equivalência
dos limites `ℓ → ∞` e «clássico» de `GeometryFluctuation.classical_limit` (outro limite, por
agregação). `AFronteira` segue [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ARelatividadeGeralNoLimite

open Filter Topology Finset TGLExt.TracialTorsion TGLExt.ATorcaoNaLuz TGLExt.ABirefringenciaDoVacuo

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-! ## 1. A escala da torção -/

theorem pareia_escala (s : ℝ) (u v : ι → ℝ) : pareia (fun c => s * u c) v = s * pareia u v := by
  unfold pareia
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun c _ => by ring)

theorem raise_escala (gi : ι → ι → ℝ) (s : ℝ) (u : ι → ℝ) (a : ι) :
    raise gi (fun d => s * u d) a = s * raise gi u a := by
  unfold raise
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun d _ => by ring)

theorem divA_escala (gi : ι → ι → ℝ) (s : ℝ) (DU : ι → ι → ℝ) :
    divA gi (fun a e => s * DU a e) = s * divA gi DU := by
  unfold divA
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun a _ => ?_)
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun e _ => by ring)

theorem normSq_escala (gi : ι → ι → ℝ) (s : ℝ) (u : ι → ℝ) :
    normSq gi (fun d => s * u d) = s ^ 2 * normSq gi u := by
  unfold normSq
  simp_rw [raise_escala]
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun d _ => by ring)

/-- ★★ O desvio da trajetória é linear na amplitude da torção. -/
theorem o_desvio_e_linear_na_torcao (g gi : ι → ι → ℝ) (s : ℝ) (u v : ι → ℝ) (a : ι) :
    desvio g gi (fun c => s * u c) v a = s * desvio g gi u v a := by
  rw [a_contorcao_tracial_na_trajetoria, a_contorcao_tracial_na_trajetoria, pareia_escala,
    raise_escala]
  ring

/-! ## 2. O resgate assintótico fora da luz -/

/-- ★★★ O DESVIO DO MASSIVO SOME NO LIMITE: com a amplitude `s(ℓ) → 0`, o desvio de toda
    trajetória (nula ou não) tende a zero: o autoparalelo volta à geodésica de Levi-Civita. -/
theorem o_desvio_do_massivo_some_no_limite (g gi : ι → ι → ℝ) (u v : ι → ℝ) (a : ι)
    (s : ℝ → ℝ) (hs : Tendsto s atTop (𝓝 0)) :
    Tendsto (fun ℓ => desvio g gi (fun c => s ℓ * u c) v a) atTop (𝓝 0) := by
  have h : (fun ℓ => desvio g gi (fun c => s ℓ * u c) v a)
      = fun ℓ => s ℓ * desvio g gi u v a :=
    funext fun ℓ => o_desvio_e_linear_na_torcao g gi (s ℓ) u v a
  rw [h]
  simpa using hs.mul_const (desvio g gi u v a)

/-- ★★★ O EINSTEIN DA PONTE TENDE AO DE LEVI-CIVITA: com `A = s(ℓ)·u`, `∇̊A = s(ℓ)·∇̊u` e
    `s(ℓ) → 0`, o tensor de Einstein da conexão da Ponte (forma fechada do kernel) tende ao
    tensor de Einstein da relatividade geral, componente a componente. -/
theorem o_einstein_da_ponte_tende_ao_de_levi_civita (g gi : ι → ι → ℝ)
    (hg : ∀ i j, g i j = g j i) (hinv : ∀ i j, ∑ k, g i k * gi k j = kd i j)
    (hgi : ∀ i j, gi i j = gi j i) (Ric0 : ι → ι → ℝ) (u : ι → ℝ) (DU : ι → ι → ℝ)
    (s : ℝ → ℝ) (hs : Tendsto s atTop (𝓝 0)) (Ric : ℝ → ι → ι → ℝ)
    (hRic : ∀ ℓ b d, Ric ℓ b d = Ric0 b d - ((Fintype.card ι : ℝ) - 2) * (s ℓ * DU d b)
        - g d b * divA gi (fun a e => s ℓ * DU a e)
        + ((Fintype.card ι : ℝ) - 2) * (s ℓ * u b * (s ℓ * u d)
          - g d b * normSq gi (fun a => s ℓ * u a)))
    (b d : ι) :
    Tendsto (fun ℓ => einsteinOf g gi (Ric ℓ) b d) atTop (𝓝 (einsteinOf g gi Ric0 b d)) := by
  obtain ⟨X, hX⟩ : ∃ X : ℝ, X = DU d b - g b d * divA gi DU := ⟨_, rfl⟩
  obtain ⟨Y, hY⟩ : ∃ Y : ℝ, Y = u b * u d + ((Fintype.card ι : ℝ) - 3) / 2 * (g b d * normSq gi u) :=
    ⟨_, rfl⟩
  have key : ∀ ℓ, einsteinOf g gi (Ric ℓ) b d
      = einsteinOf g gi Ric0 b d - ((Fintype.card ι : ℝ) - 2) * (s ℓ * X - s ℓ ^ 2 * Y) := by
    intro ℓ
    have h := einstein_closed_form g gi hg hinv hgi (Ric ℓ) Ric0 (fun a => s ℓ * u a)
      (fun a e => s ℓ * DU a e) (hRic ℓ) b d
    simp only [divA_escala, normSq_escala] at h
    rw [h, hX, hY]
    ring
  have hlim : Tendsto (fun ℓ => einsteinOf g gi Ric0 b d
      - ((Fintype.card ι : ℝ) - 2) * (s ℓ * X - s ℓ ^ 2 * Y)) atTop
      (𝓝 (einsteinOf g gi Ric0 b d - ((Fintype.card ι : ℝ) - 2) * (0 * X - 0 ^ 2 * Y))) :=
    tendsto_const_nhds.sub (((hs.mul_const X).sub ((hs.pow 2).mul_const Y)).const_mul _)
  rw [show (0 : ℝ) * X - 0 ^ 2 * Y = 0 by ring, mul_zero, sub_zero] at hlim
  exact hlim.congr (fun ℓ => (key ℓ).symm)

/-- ★★ A amplitude da Ponte some no limite assintótico: `θ_M / ((n−1)ℓ) → 0` quando `ℓ → ∞`,
    com `θ_M = arcsin √betatgl`. -/
theorem a_amplitude_da_ponte_some_no_limite_assintotico (betatgl m : ℝ) :
    Tendsto (fun ℓ : ℝ => Real.arcsin (Real.sqrt betatgl) / (m * ℓ)) atTop (𝓝 0) := by
  have h : (fun ℓ : ℝ => Real.arcsin (Real.sqrt betatgl) / (m * ℓ))
      = fun ℓ => (Real.arcsin (Real.sqrt betatgl) / m) * ℓ⁻¹ := by
    funext ℓ
    ring
  rw [h]
  simpa using tendsto_inv_atTop_zero.const_mul (Real.arcsin (Real.sqrt betatgl) / m)

/-- ★ A amplitude da Ponte some com o acoplamento: `arcsin √b / ((n−1)ℓ) → 0` quando `b → 0`. -/
theorem a_amplitude_da_ponte_some_com_betatgl (m ℓ : ℝ) :
    Tendsto (fun b : ℝ => Real.arcsin (Real.sqrt b) / (m * ℓ)) (𝓝 0) (𝓝 0) := by
  have h := ((Real.continuous_arcsin.comp Real.continuous_sqrt).tendsto 0).div_const (m * ℓ)
  simpa using h

/-! ## 3. Tudo num só termo -/

/-- ★★★★ A TGL RESGATA A RELATIVIDADE GERAL.
    (i) NA LUZ, EXATO: para toda métrica e toda amplitude `A` da torção da Ponte, o autoparalelo
    nulo só se reparametriza (mesma curva que a geodésica nula);
    (ii) o símbolo do fóton com o eixo axial da Ponte, com qualquer acoplamento `lam`, é o de
    Maxwell sem torção: birefringência do vácuo zero;
    (iii) o gráviton anda no cone: `c_g = c`;
    (iv) FORA DA LUZ, NO LIMITE ASSINTÓTICO: com a amplitude da Ponte
    `A_ℓ = (arcsin √betatgl / ((n−1)ℓ))·u`, o desvio de toda trajetória tende a zero quando
    `ℓ → ∞`;
    (v) e o tensor de Einstein da Ponte tende ao de Levi-Civita. -/
theorem a_tgl_resgata_a_relatividade_geral (betatgl : ℝ)
    (g gi : ι → ι → ℝ) (hg : ∀ i j, g i j = g j i)
    (hinv : ∀ i j, ∑ k, g i k * gi k j = kd i j) (hgi : ∀ i j, gi i j = gi j i)
    (u : ι → ℝ) (DU : ι → ι → ℝ) (Ric0 : ι → ι → ℝ) (Ric : ℝ → ι → ι → ℝ)
    (hRic : ∀ ℓ b d, Ric ℓ b d = Ric0 b d - ((Fintype.card ι : ℝ) - 2)
        * (Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * DU d b)
        - g d b * divA gi (fun a e =>
            Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * DU a e)
        + ((Fintype.card ι : ℝ) - 2)
          * (Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u b
              * (Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u d)
            - g d b * normSq gi (fun a =>
                Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u a)))
    (g4 : Fin 4 → Fin 4 → ℝ) (hg4 : ∀ i j, g4 i j = g4 j i) (A4 : Fin 4 → ℝ) (lam : ℝ)
    (p : EuclideanSpace ℝ (Fin 3)) :
    (∀ (A v : ι → ℝ), quadrado g v = 0 → ∀ a, desvio g gi A v a = pareia A v * v a) ∧
      (∀ (k : Fin 4 → ℝ) (ε : Fin 4 → ℂ) (ν : Fin 4),
        maxwellCFJ (fun μ => lam * eixoAxial g4 A4 μ) k ε ν = maxwellCFJ 0 k ε ν) ∧
      (-(‖p‖ + ‖p‖) ^ 2 + ‖p + p‖ ^ 2 = 0) ∧
      (∀ (v : ι → ℝ) (a : ι), Tendsto (fun ℓ => desvio g gi (fun c =>
          Real.arcsin (Real.sqrt betatgl) / (((Fintype.card ι : ℝ) - 1) * ℓ) * u c) v a)
          atTop (𝓝 0)) ∧
      (∀ b d, Tendsto (fun ℓ => einsteinOf g gi (Ric ℓ) b d) atTop
          (𝓝 (einsteinOf g gi Ric0 b d))) := by
  have hs := a_amplitude_da_ponte_some_no_limite_assintotico betatgl ((Fintype.card ι : ℝ) - 1)
  refine ⟨fun A v h => na_luz_a_torcao_da_ponte_so_reparametriza g gi A v h,
    (a_birefringencia_do_vacuo_na_tgl g4 hg4 A4 lam 0 0).2.2, (o_graviton_anda_na_luz p).2,
    fun v a => o_desvio_do_massivo_some_no_limite g gi u v a _ hs,
    fun b d => o_einstein_da_ponte_tende_ao_de_levi_civita g gi hg hinv hgi Ric0 u DU _ hs Ric
      hRic b d⟩

end TGLExt.ARelatividadeGeralNoLimite
