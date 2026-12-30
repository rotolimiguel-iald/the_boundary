import TGLExt.Fronteira418.ChainMortesSTamanho
import Mathlib.Analysis.SpecificLimits.Normed

set_option autoImplicit false

/-!
# A cota exponencial de uma máquina fixa de mortes

Para toda execução completa de `mortesTM` de `initList` até `haltList` sobre `canonRaw n`:
`2^n·(2(L − (n+1)) + 1) ≤ L(2L + 1) + relogioK·passos`, com `L = entradaL (canonRaw n) ≤ 24(n+1)²`
(`chain_full_cells_steps_bound`); logo nenhum polinômio é relógio de `mortesTM` [REAL]. A cota é desta máquina
fixa; SAT em geral e `AFronteira` seguem [OPEN].
-/

namespace Chain418.MortesS.NaoPolinomial

open TGLExt TGLExt.TraducaoTuring TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AMorteNoPocoComoSinal TGLExt.OLimiteComoSombra
open TGLExt.AMaquinaDasMortes TGLExt.AMaquinaDasMortesDecide
open TGLExt.AMaquinaDasMortesNaFita
open Chain418.MortesS.NaMaquina Chain418.MortesS.Relogio
open Chain418.MortesS.Tamanho
open CLRS.Chapter34.Turing.CookLevin (maxPushesPerStep)
open Filter Asymptotics

abbrev passo := Turing.TM2.step prog

/-- A fase de leitura chega ao início das rodadas com as pilhas canônicas. -/
theorem inicio_rodadas (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ entradaL f, (rodada^[k] (inicial (entradaL f) f)).length ≤ M) :
    ∃ σ : Reg, ∃ N : ℕ, Runs N (Turing.initList mortesTM (codificaSoFormula f))
      (cfg .rod σ [] (pilhasIniciais f)) := by
  set w := codificaSoFormula f with hw
  set L := w.length with hL
  obtain ⟨i1, i2, i3⟩ := AMaquinaDasMortesNaFita.indices f
  rw [← hw, ← hL] at i1 i2 i3
  obtain ⟨σ1, h1⟩ := len_laco w r0 vazio
  obtain ⟨σ2, h2⟩ := vol_laco w.reverse σ1 []
    { vazio with E := (w.map Cel.sy).reverse ++ vazio.E, Z := List.replicate w.length Cel.z ++ vazio.Z }
    (by simp [vazio, List.map_reverse])
  have hw' : w.reverse.reverse ++ [] = f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep] := by
    rw [List.reverse_reverse, List.append_nil, hw, sem_formula]
  rw [hw'] at h2
  obtain ⟨σ3, h3⟩ := clausulas L M f [] σ2
    { { vazio with E := (w.map Cel.sy).reverse ++ vazio.E, Z := List.replicate w.length Cel.z ++ vazio.Z } with E := [] }
    i1 i2 (by simp) (by simpa [inicial] using hM 0 (Nat.zero_le _)) (by simp [vazio, hL])
    rfl rfl rfl rfl rfl
  have hchain := (h1.trans h2).trans h3
  rw [init_eq]
  refine ⟨σ3, _, hchain.conv rfl (cfg_eq rfl ?_) le_rfl⟩
  apply Pi.ext <;> simp [pilhasIniciais, vazio, hL, hw, entradaL, inicial]

/-- A cota de células também vale começando em qualquer registrador. -/
theorem chain_cells_steps_bound_from (n : ℕ) (σ₀ σ : Reg) {N : ℕ}
    (run : StateTransition.EvalsToInTime passo
      (cfg .rod σ₀ [] (pilhasIniciais (canonRaw n))) (some (cfgDepois (canonRaw n) (n + 1) σ)) N) :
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
  simp only [cfgDepois, pilhasDepois, pilhasIniciais, cfg, stks, Pi.get] at hu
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

/-- A execução prefixada começando em qualquer registrador. -/
theorem prefixo_rodadas_from (f : List (List (ℕ × Bool))) (M : ℕ)
    (hM : ∀ k ≤ entradaL f, (rodada^[k] (inicial (entradaL f) f)).length ≤ M) (σ₀ : Reg) :
    ∀ k ≤ entradaL f, ∃ σ : Reg, Runs (k * cRod M M (2 * entradaL f))
      (cfg .rod σ₀ [] (pilhasIniciais f)) (cfgDepois f k σ) := by
  intro k
  induction k with
  | zero =>
    intro _
    have he : cfgDepois f 0 σ₀ = cfg .rod σ₀ [] (pilhasIniciais f) := by
      unfold cfgDepois
      apply cfg_eq rfl
      apply Pi.ext <;> simp [pilhasDepois, pilhasIniciais]
    refine ⟨σ₀, ?_⟩
    rw [he]
    simpa using Runs.refl (cfg .rod σ₀ [] (pilhasIniciais f))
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

/-- Um prefixo concreto desde `initList`, com a cota exponencial de células. -/
theorem chain_prefix_from_init (n : ℕ) :
    ∃ σ : Reg, ∃ run : StateTransition.EvalsTo passo
      (Turing.initList mortesTM (codificaSoFormula (canonRaw n)))
      (some (cfgDepois (canonRaw n) (n + 1) σ)),
      2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
        entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) + relogioK * run.steps := by
  obtain ⟨σ₀, N₀, h₀⟩ := inicio_rodadas (canonRaw n) _ (rodadas_le_bigM (canonRaw n))
  have hk : n + 1 ≤ entradaL (canonRaw n) :=
    (show n + 1 ≤ Chain418.dim n by simp [Chain418.dim]; omega).trans (dim_le_tapeL n)
  obtain ⟨σ, h₁⟩ := prefixo_rodadas_from (canonRaw n) _ (rodadas_le_bigM (canonRaw n)) σ₀ (n + 1) hk
  obtain ⟨r₀⟩ := h₀
  obtain ⟨r₁⟩ := h₁
  refine ⟨σ, StateTransition.EvalsTo.trans passo _ _ _ r₀.toEvalsTo r₁.toEvalsTo, ?_⟩
  have hl := chain_cells_steps_bound_from n σ₀ σ r₁
  exact hl.trans (Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.le_add_right _ _)) _)

/-- Qualquer prefixo de uma computação determinística é no máximo tão longo quanto uma parada. -/
theorem evalsTo_steps_le_of_halt {a b c : Cf}
    (pre : StateTransition.EvalsTo passo a (some c)) (stop : passo b = none)
    (run : StateTransition.EvalsTo passo a (some b)) : pre.steps ≤ run.steps := by
  let next : Option Cf → Option Cf := flip bind passo
  have dead (j : ℕ) : next^[j] none = none := by
    induction j with
    | zero => rfl
    | succ j ih => rw [Function.iterate_succ_apply', ih]; rfl
  by_contra h
  obtain ⟨j, hj⟩ := Nat.exists_eq_add_of_le (show run.steps + 1 ≤ pre.steps by omega)
  have he : next^[pre.steps] (some a) = some c := pre.evals_in_steps
  have he' : next^[run.steps] (some a) = some b := run.evals_in_steps
  have halt : next (some b) = none := stop
  rw [show pre.steps = j + (run.steps + 1) by omega, Function.iterate_add_apply,
    Function.iterate_succ_apply' next run.steps, he', halt, dead] at he
  contradiction

/-- A cota exponencial de células vale para toda execução completa até `haltList`. -/
theorem chain_full_cells_steps_bound (n : ℕ) (out : List Bool)
    (run : StateTransition.EvalsTo passo (Turing.initList mortesTM (codificaSoFormula (canonRaw n)))
      (some (Turing.haltList mortesTM out))) :
    2 ^ n * (2 * (entradaL (canonRaw n) - (n + 1)) + 1) ≤
      entradaL (canonRaw n) * (2 * entradaL (canonRaw n) + 1) + relogioK * run.steps := by
  obtain ⟨σ, pre, hl⟩ := chain_prefix_from_init n
  exact hl.trans (Nat.add_le_add_left
    (Nat.mul_le_mul_left _ (evalsTo_steps_le_of_halt pre rfl run)) _)

/-- Para todo polinômio `p` de coeficientes naturais, `p(n) = o(2^n)` quando `n → ∞`, em ℝ [KNOWN]. -/
theorem polynomial_small (p : Polynomial ℕ) :
    (fun n : ℕ => ((p.eval n : ℕ) : ℝ)) =o[atTop] (fun n => (2 : ℝ) ^ n) := by
  induction p using Polynomial.induction_on' with
  | add p q hp hq => simpa only [Polynomial.eval_add, Nat.cast_add] using hp.add hq
  | monomial i a =>
    have h := isLittleO_pow_const_const_pow_of_one_lt (R := ℝ) i (show 1 < (2 : ℝ) by norm_num)
    simpa only [Polynomial.eval_monomial, Nat.cast_mul, Nat.cast_pow] using h.const_mul_left (a : ℝ)

/-- Uma versão natural do domínio exponencial sobre polinômios. -/
theorem polynomial_loses (p : Polynomial ℕ) : ∃ m : ℕ, ∀ n ≥ m, p.eval n < 2 ^ n := by
  obtain ⟨m, hm⟩ := eventually_atTop.1 ((polynomial_small p).def (show (0 : ℝ) < 1 / 2 by norm_num))
  refine ⟨m, ?_⟩
  intro n hn
  have h := hm n hn
  simp only [Real.norm_of_nonneg (Nat.cast_nonneg (p.eval n)),
    Real.norm_of_nonneg (show (0 : ℝ) ≤ 2 ^ n by positivity)] at h
  have h' : ((p.eval n : ℕ) : ℝ) < (2 : ℝ) ^ n := by
    have hp : (0 : ℝ) < 2 ^ n := by positivity
    linarith
  exact_mod_cast h'

/-- O polinômio que majora o comprimento da fita. -/
def Q (n : ℕ) : ℕ := 24 * (n + 1) ^ 2

noncomputable def qPoly : Polynomial ℕ := Polynomial.C 24 * (Polynomial.X + 1) ^ 2

@[simp] theorem qPoly_eval (n : ℕ) : qPoly.eval n = Q n := by
  simp [qPoly, Q, pow_two]

/-- O custo inicial majorado por `Q(2Q+1)`. -/
noncomputable def bPoly : Polynomial ℕ := qPoly * (2 * qPoly + 1)

@[simp] theorem bPoly_eval (n : ℕ) : bPoly.eval n = Q n * (2 * Q n + 1) := by
  simp [bPoly]

/-- O polinômio que tem de dominar `2^n` para contradizer o relógio. -/
noncomputable def totalPoly (p : Polynomial ℕ) : Polynomial ℕ :=
  bPoly + Polynomial.C relogioK * p.comp qPoly

@[simp] theorem totalPoly_eval (p : Polynomial ℕ) (n : ℕ) :
    (totalPoly p).eval n = Q n * (2 * Q n + 1) + relogioK * p.eval (Q n) := by
  simp [totalPoly, Polynomial.eval_comp]

/-- Para a máquina fixa `mortesTM`, que escreve `algo f`, nenhum polinômio `p` dá, para toda `f`, a saída em
tempo `≤ p(|codificaSoFormula f|)` [REAL]. A cota é desta máquina; SAT em geral segue [OPEN]. -/
theorem no_polynomial_clock (p : Polynomial ℕ) :
    ¬ (∀ f : List (List (ℕ × Bool)),
      Nonempty (Turing.TM2OutputsInTime mortesTM (codificaSoFormula f)
        (some (codificaSaida (algo f))) (p.eval (codificaSoFormula f).length))) := by
  intro h
  obtain ⟨m, hm⟩ := polynomial_loses (totalPoly p)
  obtain ⟨r⟩ := h (canonRaw m)
  change StateTransition.EvalsToInTime passo (Turing.initList mortesTM (codificaSoFormula (canonRaw m)))
    (some (Turing.haltList mortesTM (codificaSaida (algo (canonRaw m))))) _ at r
  have hfactor : 1 ≤ 2 * (entradaL (canonRaw m) - (m + 1)) + 1 := by omega
  have hpow : 2 ^ m ≤ 2 ^ m * (2 * (entradaL (canonRaw m) - (m + 1)) + 1) := by
    have hh := Nat.mul_le_mul_left (2 ^ m) hfactor
    simp only [Nat.mul_one] at hh
    exact hh
  have hL : entradaL (canonRaw m) ≤ Q m := entradaL_canonRaw_le m
  have hB : entradaL (canonRaw m) * (2 * entradaL (canonRaw m) + 1) ≤ Q m * (2 * Q m + 1) :=
    Nat.mul_le_mul hL (by omega)
  have hP : relogioK * p.eval (entradaL (canonRaw m)) ≤ relogioK * p.eval (Q m) :=
    Nat.mul_le_mul_left _ (Turing.TM2Comp.Polynomial.eval_mono_nat hL)
  have hbound : 2 ^ m ≤ (totalPoly p).eval m := by
    calc
      2 ^ m ≤ 2 ^ m * (2 * (entradaL (canonRaw m) - (m + 1)) + 1) := hpow
      _ ≤ entradaL (canonRaw m) * (2 * entradaL (canonRaw m) + 1) + relogioK * r.toEvalsTo.steps :=
        chain_full_cells_steps_bound m _ r.toEvalsTo
      _ ≤ entradaL (canonRaw m) * (2 * entradaL (canonRaw m) + 1) +
          relogioK * p.eval (entradaL (canonRaw m)) :=
        Nat.add_le_add_left (Nat.mul_le_mul_left _ r.steps_le_m) _
      _ ≤ Q m * (2 * Q m + 1) + relogioK * p.eval (Q m) := Nat.add_le_add hB hP
      _ = (totalPoly p).eval m := (totalPoly_eval p m).symm
  exact (Nat.not_lt_of_ge hbound) (hm m le_rfl)

/-- A apresentação da máquina de mortes com alfabetos identidade. -/
def mortesAux : Turing.TM2ComputableAux Simbolo Bool where
  tm := mortesTM
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _

/-- A apresentação fixa `mortesAux` não admite relógio polinomial. -/
theorem mortesAux_nao_polinomial :
    ¬ ∃ M : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida algo,
      M.toTM2ComputableAux = mortesAux := by
  rintro ⟨⟨aux, time, outputs⟩, haux⟩
  cases haux
  apply no_polynomial_clock time
  intro f
  exact ⟨by simpa [mortesAux] using outputs f⟩

/-- O tipo de relógios polinomiais na apresentação fixa da máquina de mortes. -/
def MortesTMPolyTime := { M : Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida algo //
  M.toTM2ComputableAux = mortesAux }

/-- Não há `M : TM2ComputableInPolyTime codificaSoFormula codificaSaida algo` cuja máquina seja `mortesAux` (a
`mortesTM` com alfabetos identidade) [REAL]. Elimina esta rota; SAT em geral segue [OPEN]. -/
theorem mortesTM_nao_polinomial : ¬ Nonempty MortesTMPolyTime := by
  rintro ⟨⟨M, hM⟩⟩
  exact mortesAux_nao_polinomial ⟨M, hM⟩

end Chain418.MortesS.NaoPolinomial
