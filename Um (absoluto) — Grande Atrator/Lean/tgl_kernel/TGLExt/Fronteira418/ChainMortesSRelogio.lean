import TGLExt.Fronteira418.ChainMortesSNaMaquina
import TGLExt.CLRSLean.Chapter_34.Section_34_1_Polynomial_Time.Composition
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.CookLevin.Configuration

set_option autoImplicit false

/-!
# Um relógio inferior para um prefixo concreto das mortes

Contamos as células da pilha `S` ao longo de uma execução concreta das
primeiras `n+1` rodadas sobre `canonRaw n`.  O resultado pretendido é somente
uma desigualdade para essa execução e suas constantes explícitas, não uma
afirmação `P ≠ NP` nem uma cota inferior universal de tempo.
-/

namespace Chain418.MortesS.Relogio

open TGLExt TGLExt.TraducaoTuring TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AMorteNoPocoComoSinal TGLExt.OLimiteComoSombra
open TGLExt.AMaquinaDasMortes TGLExt.AMaquinaDasMortesDecide
open TGLExt.AMaquinaDasMortesNaFita
open Chain418.MortesS.NaMaquina
open CLRS.Chapter34.Turing.CookLevin (maxPushesPerStep step_stack_length_le)

/-- Constante positiva usada no denominador do relógio inferior. -/
noncomputable def relogioK : ℕ := maxPushesPerStep mortesTM + 1

theorem relogioK_pos : 0 < relogioK := by
  unfold relogioK
  omega

/-- Toda execução de `mortesTM` aumenta uma pilha no máximo linearmente. -/
theorem mortes_evalsTo_stk_len_le {a b : Cf} (k : K)
    (h : StateTransition.EvalsTo (Turing.TM2.step prog) a (some b)) :
    (b.stk k).length ≤ (a.stk k).length + maxPushesPerStep mortesTM * h.steps := by
  exact Turing.TM2Comp.evalsTo_stk_len_le k (maxPushesPerStep mortesTM)
    (fun _ _ hstep => step_stack_length_le mortesTM hstep k) h

/-- Toda CNF da fita tem largura induzida no máximo seu número de letras. -/
theorem larguraInduzida_tape (f : List (List (ℕ × Bool))) :
    ALarguraInduzida.LarguraInduzida (cnf f) (codificaSoFormula f).length := by
  intro j
  exact (Finset.card_le_univ _).trans (by simp)

/-- A cota trivial das sombras ao longo das rodadas. -/
theorem rodadas_le_bigM (f : List (List (ℕ × Bool))) :
    let L := (codificaSoFormula f).length
    ∀ k ≤ L, (rodada^[k] (inicial L f)).length ≤ L * 4 ^ (L + 1) + 1 := by
  dsimp only
  exact a_sombra_da_maquina_pela_largura f (codificaSoFormula f).length (larguraInduzida_tape f)

/-- A lista inicial não tem mais vetores que a fórmula tem cláusulas. -/
theorem inicial_length_le_formula (L : ℕ) (f : List (List (ℕ × Bool))) :
    (inicial L f).length ≤ f.length := by
  have hnd := nodup_inicial (L := L) f
  have hsub : inicial L f ⊆ f.map (vetor L) := by
    intro v hv
    obtain ⟨C, hC, rfl⟩ := (mem_inicial f v).mp hv
    exact List.mem_map.mpr ⟨C, hC, rfl⟩
  have hp := hnd.subperm hsub
  simpa using hp.length_le

/-- A lista inicial tem no máximo `L` vetores. -/
theorem inicial_length_le_tape (f : List (List (ℕ × Bool))) :
    (inicial (codificaSoFormula f).length f).length ≤ (codificaSoFormula f).length := by
  exact (inicial_length_le_formula _ f).trans (AMaquinaDasMortesNaFita.indices f).2.2

/-- A pilha `S` inicial tem no máximo `L·(2L+1)` células. -/
theorem initial_cells_le (f : List (List (ℕ × Bool))) :
    let L := (codificaSoFormula f).length
    (blocos (inicial L f)).length ≤ L * (2 * L + 1) := by
  dsimp only
  have hlen : ∀ v ∈ inicial (codificaSoFormula f).length f,
      v.length = 2 * (codificaSoFormula f).length := by
    have h := (invariante (L_pos f) f (AMaquinaDasMortesNaFita.indices f).1 0 (Nat.zero_le _)).1
    simpa using h
  rw [len_blocos _ _ hlen]
  exact Nat.mul_le_mul_right _ (inicial_length_le_tape f)

/-- Abreviatura do número de letras da representação na fita. -/
abbrev entradaL (f : List (List (ℕ × Bool))) := (codificaSoFormula f).length

/-- As pilhas no início das rodadas. -/
def pilhasIniciais (f : List (List (ℕ × Bool))) : Pi :=
  { vazio with
    Z := List.replicate (entradaL f) Cel.z
    S := blocos (inicial (entradaL f) f) }

/-- As pilhas depois de `k` rodadas do prefixo. -/
def pilhasDepois (f : List (List (ℕ × Bool))) (k : ℕ) : Pi :=
  { pilhasIniciais f with
    Z := List.replicate (entradaL f - k) Cel.z
    S := blocos (rodada^[k] (inicial (entradaL f) f)) }

/-- Configuração inicial das rodadas. -/
def cfgInicial (f : List (List (ℕ × Bool))) : Cf := cfg .rod r0 [] (pilhasIniciais f)

/-- Configuração depois de `k` rodadas do prefixo. -/
def cfgDepois (f : List (List (ℕ × Bool))) (k : ℕ) (σ : Reg) : Cf :=
  cfg .rod σ [] (pilhasDepois f k)

/-- Execução concreta das primeiras `k` rodadas, com custo uniforme explícito. -/
theorem prefixo_rodadas (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ entradaL f, (rodada^[k] (inicial (entradaL f) f)).length ≤ M) :
    ∀ k ≤ entradaL f, ∃ σ : Reg, Runs (k * cRod M M (2 * entradaL f))
      (cfgInicial f) (cfgDepois f k σ) := by
  intro k
  induction k with
  | zero =>
    intro _
    have he : cfgDepois f 0 r0 = cfgInicial f := by
      unfold cfgDepois cfgInicial
      apply cfg_eq rfl
      apply Pi.ext <;> simp [pilhasDepois, pilhasIniciais]
    refine ⟨r0, ?_⟩
    rw [he]
    simpa using Runs.refl (cfgInicial f)
  | succ k ih =>
    intro hk
    have hkL : k ≤ entradaL f := by omega
    have hklt : k < entradaL f := by omega
    obtain ⟨σ, hprev⟩ := ih hkL
    let R := rodada^[k] (inicial (entradaL f) f)
    let p := pilhasDepois f k
    have hlen : ∀ v ∈ R, v.length = 2 * (entradaL f - k) := by
      exact (invariante (L_pos f) f (AMaquinaDasMortesNaFita.indices f).1 k hkL).1
    have hM0 : R.length ≤ M := hM k hkL
    have hM1 : (rodada R).length ≤ M := by
      have h := hM (k + 1) hk
      rwa [Function.iterate_succ_apply'] at h
    have hZ : p.Z = Cel.z :: List.replicate (entradaL f - (k + 1)) Cel.z := by
      have he : entradaL f - k = (entradaL f - (k + 1)) + 1 := by omega
      change List.replicate (entradaL f - k) Cel.z = _
      rw [he, List.replicate_succ]
    have hlen' : ∀ v ∈ R, v.length = 2 * (entradaL f - (k + 1)) + 2 := by
      intro v hv
      rw [hlen v hv]
      omega
    obtain ⟨σ', hstep⟩ := rodada_maquina (2 * (entradaL f - (k + 1))) M R σ [] p
      (List.replicate (entradaL f - (k + 1)) Cel.z) hlen' hM1 hZ rfl
      rfl rfl rfl rfl rfl rfl rfl rfl
    have hcost : cRod R.length M (2 * (entradaL f - (k + 1))) ≤ cRod M M (2 * entradaL f) :=
      cRod_mono hM0 le_rfl (by omega)
    have hstep' := hstep.mono hcost
    have hstep'' : Runs (cRod M M (2 * entradaL f)) (cfgDepois f k σ)
        (cfgDepois f (k + 1) σ') := by
      simpa [cfgDepois, p, pilhasDepois, Function.iterate_succ_apply'] using hstep'
    refine ⟨σ', ?_⟩
    simpa [Nat.succ_mul] using hprev.trans hstep''

/-- Testemunha concreta da execução das primeiras `n+1` rodadas da cadeia. -/
theorem chain_prefix_witness (n : ℕ) :
    let f := canonRaw n
    let L := entradaL f
    let M := L * 4 ^ (L + 1) + 1
    ∃ σ : Reg, Runs ((n + 1) * cRod M M (2 * L)) (cfgInicial f) (cfgDepois f (n + 1) σ) := by
  dsimp only
  have hk : n + 1 ≤ entradaL (canonRaw n) :=
    (show n + 1 ≤ Chain418.dim n by simp [Chain418.dim]; omega).trans (dim_le_tapeL n)
  exact prefixo_rodadas (canonRaw n) _ (rodadas_le_bigM (canonRaw n)) (n + 1) hk

/-- As células de `S` limitam o número real de transições por uma desigualdade explícita. -/
theorem chain_cells_steps_bound (n : ℕ) {σ : Reg} {N : ℕ}
    (run : StateTransition.EvalsToInTime (Turing.TM2.step prog)
      (cfgInicial (canonRaw n)) (some (cfgDepois (canonRaw n) (n + 1) σ)) N) :
    2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
      entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) +
        relogioK * run.toEvalsTo.steps := by
  have hk : n + 1 ≤ entradaL (canonRaw n) :=
    (show n + 1 ≤ Chain418.dim n by simp [Chain418.dim]; omega).trans (dim_le_tapeL n)
  have hlen : ∀ v ∈ rodada^[n + 1] (inicial (entradaL (canonRaw n)) (canonRaw n)),
      v.length = 2 * (entradaL (canonRaw n) - (n + 1)) :=
    (invariante (L_pos (canonRaw n)) (canonRaw n)
      (AMaquinaDasMortesNaFita.indices (canonRaw n)).1 (n + 1) hk).1
  have hblocks := len_blocos _ _ hlen
  have hlower : 2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
      (blocos (rodada^[n + 1] (inicial (entradaL (canonRaw n)) (canonRaw n)))).length := by
    rw [hblocks]
    exact Nat.mul_le_mul_right _ (chain_rodada_length_lower n)
  have hu := mortes_evalsTo_stk_len_le (K.w W.S) run.toEvalsTo
  simp only [cfgDepois, pilhasDepois, cfgInicial, pilhasIniciais, cfg, stks, Pi.get] at hu
  have hinit := initial_cells_le (canonRaw n)
  have hu' := hu.trans (Nat.add_le_add_right hinit _)
  have hmain := hlower.trans hu'
  have hKle : maxPushesPerStep mortesTM ≤ relogioK := by
    unfold relogioK
    omega
  have hmul : maxPushesPerStep mortesTM * run.toEvalsTo.steps ≤
      relogioK * run.toEvalsTo.steps :=
    Nat.mul_le_mul_right run.toEvalsTo.steps hKle
  calc
    _ ≤ entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) +
        maxPushesPerStep mortesTM * run.toEvalsTo.steps := hmain
    _ ≤ entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) +
        relogioK * run.toEvalsTo.steps :=
      Nat.add_le_add_left hmul (entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1))

/-- Cota inferior racional para o número real de transições dessa execução. -/
theorem chain_relogio_steps_lower (n : ℕ) {σ : Reg} {N : ℕ}
    (run : StateTransition.EvalsToInTime (Turing.TM2.step prog)
      (cfgInicial (canonRaw n)) (some (cfgDepois (canonRaw n) (n + 1) σ)) N) :
    (((2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) : ℕ) : ℝ) -
        (entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) : ℕ)) /
      (relogioK) ≤ (run.toEvalsTo.steps : ℝ) := by
  have hnat := chain_cells_steps_bound n run
  have hreal :
      (((2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) : ℕ) : ℝ)) ≤
        (entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) : ℕ) +
          (relogioK) * (run.toEvalsTo.steps : ℝ) := by
    exact_mod_cast hnat
  have hK : (0 : ℝ) < (relogioK : ℝ) := Nat.cast_pos.mpr relogioK_pos
  apply (div_le_iff₀ hK).2
  have hdiff :
      (((2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) : ℕ) : ℝ) -
        (entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) : ℕ)) ≤
          (relogioK) * (run.toEvalsTo.steps : ℝ) := by
    linarith [hreal]
  simpa [mul_comm] using hdiff

end Chain418.MortesS.Relogio

#print axioms Chain418.MortesS.Relogio.mortes_evalsTo_stk_len_le
#print axioms Chain418.MortesS.Relogio.initial_cells_le
#print axioms Chain418.MortesS.Relogio.prefixo_rodadas
#print axioms Chain418.MortesS.Relogio.chain_prefix_witness
#print axioms Chain418.MortesS.Relogio.chain_cells_steps_bound
#print axioms Chain418.MortesS.Relogio.chain_relogio_steps_lower
