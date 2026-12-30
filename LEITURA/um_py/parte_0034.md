<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 34 de 542 · reading edition, part 34 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 41.057 a 42.470 do um.py; bytes [2434680, 2504702) da fonte (o original exato desta faixa: `curl -L -r 2434680-2504701 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0033.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0035.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0034.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 41057  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 41058  -- ---------------------------------------------------------------------
 41059  import TGLExt.PolarizerCostSeries
 41060  import TGLExt.CovariantAreaCounterexample
 41061  
 41062  set_option autoImplicit false
 41063  set_option maxHeartbeats 3200000
 41064  
 41065  namespace ChatgptAudit.Cost054
 41066  open TGLExt Matrix Filter Topology Set ClosedSubmodule
 41067  open scoped ENNReal NNReal
 41068  open ChatgptAudit ChatgptAudit.Covariant053 ChatgptAudit.Observable035
 41069    ChatgptAudit.Orbit052 ChatgptAudit.Density033 ChatgptAudit.Thermal025
 41070  noncomputable section
 41071  
 41072  /-- The extended cost of the actual global state polarizer, with no spectral gap assumed. -/
 41073  def towerModularCost (P : SiteProfile) (x : TowerHilbert P) : ℝ≥0∞ :=
 41074    polarizerModularCost (statePolarizer P) x
 41075  
 41076  def towerModularCostDomain (P : SiteProfile) : Submodule ℝ (TowerHilbert P) :=
 41077    polarizerCostDomain (statePolarizer P)
 41078  
 41079  theorem tower_modular_cost_domain (P : SiteProfile) (x : TowerHilbert P) :
 41080      x ∈ towerModularCostDomain P ↔ towerModularCost P x < ⊤ :=
 41081    mem_polarizerCostDomain (statePolarizer P) x
 41082  
 41083  theorem tower_modular_cost_zero_iff (P : SiteProfile) (x : TowerHilbert P) :
 41084      towerModularCost P x = 0 ↔ statePolarizer P x = 0 :=
 41085    polarizer_modular_cost_zero_iff (statePolarizer P) x
 41086  
 41087  theorem tower_modular_cost_centralizer (P : SiteProfile)
 41088      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 41089      (hA : A ∈ theFactorObject P) (hsa : IsSelfAdjoint A) :
 41090      towerModularCost P (A (hOmega P)) = 0 ↔ A ∈ omegaCentralizer P :=
 41091    (tower_modular_cost_zero_iff P _).trans (state_polarizer_zero_iff P A hA hsa)
 41092  
 41093  theorem tower_modular_cost_response_kernel (P : SiteProfile)
 41094      (A : TowerHilbert P →L[ℂ] TowerHilbert P)
 41095      (hA : A ∈ theFactorObject P) (hsa : IsSelfAdjoint A) :
 41096      towerModularCost P (A (hOmega P)) = 0 ↔
 41097        ∀ B ∈ theFactorObject P, IsSelfAdjoint B → realStateResponse P A B = 0 := by
 41098    rw [tower_modular_cost_centralizer P A hA hsa]
 41099    exact (state_response_kernel P A hA hsa).symm
 41100  
 41101  /-- Scalar restriction of the existing GNS implementation, not a new horizon. -/
 41102  def horizonCostIsometry (P : SiteProfile) (h : TowerHorizon P) :
 41103      TowerHilbert P ≃ₗᵢ[ℝ] TowerHilbert P :=
 41104    { (horizonGNSUnitary P h).toLinearEquiv.restrictScalars ℝ with
 41105      norm_map' := (horizonGNSUnitary P h).norm_map }
 41106  
 41107  theorem tower_modular_cost_covariant (P : SiteProfile) (h : TowerHorizon P)
 41108      (x : TowerHilbert P) :
 41109      towerModularCost P (horizonGNSUnitary P h x) = towerModularCost P x :=
 41110    polarizer_modular_cost_covariant (statePolarizer P) (horizonCostIsometry P h)
 41111      (state_polarizer_covariant P h) x
 41112  
 41113  theorem tower_modular_domain_covariant (P : SiteProfile) (h : TowerHorizon P)
 41114      (x : TowerHilbert P) :
 41115      horizonGNSUnitary P h x ∈ towerModularCostDomain P ↔
 41116        x ∈ towerModularCostDomain P := by
 41117    rw [tower_modular_cost_domain, tower_modular_cost_domain, tower_modular_cost_covariant]
 41118  
 41119  theorem tower_modular_cost_factor_invariant (P : SiteProfile) (h : TowerHorizon P)
 41120      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 41121      towerModularCost P (adT h A (hOmega P)) = towerModularCost P (A (hOmega P)) := by
 41122    rw [← horizon_gns_apply_factor P h A hA]
 41123    exact tower_modular_cost_covariant P h _
 41124  
 41125  theorem tower_modular_cost_lowerSemicontinuous (P : SiteProfile) :
 41126      LowerSemicontinuous (towerModularCost P) :=
 41127    polarizer_modular_cost_lowerSemicontinuous (statePolarizer P)
 41128  
 41129  /-- Iteration takes place in the same finite matrix algebra and represents powers of global D. -/
 41130  def localPolarizerIterate (P : SiteProfile) (N : ℕ)
 41131      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : ℕ → Matrix (chainIdx N) (chainIdx N) ℂ
 41132    | 0 => a
 41133    | n + 1 => localPolarizerMatrix P N (localPolarizerIterate P N a n)
 41134  
 41135  theorem local_polarizer_iterate_hermitian (P : SiteProfile) (N : ℕ)
 41136      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) (n : ℕ) :
 41137      (localPolarizerIterate P N a n).IsHermitian := by
 41138    induction n with
 41139    | zero => exact ha
 41140    | succ n ih => exact local_polarizer_hermitian P N _ ih
 41141  
 41142  theorem local_polarizer_iterate_entry (P : SiteProfile) (N : ℕ)
 41143      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (n : ℕ) (i j : chainIdx N) :
 41144      localPolarizerIterate P N a n i j =
 41145        (Complex.I * (((towerW P N i - towerW P N j) /
 41146          (towerW P N i + towerW P N j) : ℝ) : ℂ)) ^ n * a i j := by
 41147    induction n with
 41148    | zero => simp [localPolarizerIterate]
 41149    | succ n ih =>
 41150      simp only [localPolarizerIterate, localPolarizerMatrix, ih, pow_succ]
 41151      ring
 41152  
 41153  theorem state_polarizer_local_power (P : SiteProfile) (N : ℕ)
 41154      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) (n : ℕ) :
 41155      (statePolarizer P ^ n) (towerPi P a (hOmega P)) =
 41156        towerPi P (localPolarizerIterate P N a n) (hOmega P) := by
 41157    induction n with
 41158    | zero => simp [localPolarizerIterate]
 41159    | succ n ih =>
 41160      rw [pow_succ', mul_apply_eq_comp, ih,
 41161        state_polarizer_local P N _ (local_polarizer_iterate_hermitian P N a ha n)]
 41162      rfl
 41163  
 41164  theorem local_iterate_normSq (P : SiteProfile) (N : ℕ)
 41165      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (n : ℕ) (i j : chainIdx N) :
 41166      Complex.normSq (localPolarizerIterate P N a n i j) =
 41167        ((towerW P N i - towerW P N j) / (towerW P N i + towerW P N j)) ^ (2 * n) *
 41168          Complex.normSq (a i j) := by
 41169    rw [local_polarizer_iterate_entry, Complex.normSq_mul, map_pow,
 41170      Complex.normSq_mul, Complex.normSq_I, Complex.normSq_ofReal, one_mul]
 41171    rw [← pow_two, ← pow_mul]
 41172  
 41173  theorem state_polarizer_local_power_norm (P : SiteProfile) (N : ℕ)
 41174      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) (n : ℕ) :
 41175      ‖(statePolarizer P ^ n) (towerPi P a (hOmega P))‖ ^ 2 =
 41176        ∑ j, ∑ i, towerW P N j *
 41177          (((towerW P N i - towerW P N j) / (towerW P N i + towerW P N j)) ^ (2 * n) *
 41178            Complex.normSq (a i j)) := by
 41179    rw [state_polarizer_local_power P N a ha n, norm_sq_eq_re_inner (𝕜 := ℂ),
 41180      local_operator_pairing]
 41181    change (tInner P N (localPolarizerIterate P N a n) (localPolarizerIterate P N a n)).re = _
 41182    rw [tInner_self_eq, Complex.ofReal_re]
 41183    simp only [Finset.mul_sum, local_iterate_normSq]
 41184  
 41185  /-- A finite column-weighted expression, before symmetrizing the ordered pairs. -/
 41186  def localModularCost (P : SiteProfile) (N : ℕ)
 41187      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : ℝ :=
 41188    ∑ j, ∑ i, towerW P N j *
 41189      (((towerW P N i - towerW P N j) / (towerW P N i + towerW P N j)) *
 41190        (Real.log (towerW P N i) - Real.log (towerW P N j))) * Complex.normSq (a i j)
 41191  
 41192  theorem tower_local_cost_hasSum (P : SiteProfile) (N : ℕ)
 41193      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41194      HasSum (fun n : ℕ => (2 : ℝ) / (2 * (n : ℝ) + 1) *
 41195        ‖(statePolarizer P ^ (n + 1)) (towerPi P a (hOmega P))‖ ^ 2)
 41196        (localModularCost P N a) := by
 41197    have hs (j i : chainIdx N) :=
 41198      ((polarizer_cost_weights_hasSum (towerW P N i) (towerW P N j)
 41199        (towerW_pos P N i) (towerW_pos P N j)).mul_left (towerW P N j)).mul_right
 41200          (Complex.normSq (a i j))
 41201    have hall := hasSum_sum (s := Finset.univ) (fun j _ =>
 41202      hasSum_sum (s := Finset.univ) (fun i _ => hs j i))
 41203    change HasSum _ (localModularCost P N a) at hall
 41204    apply hall.congr_fun
 41205    intro n
 41206    rw [state_polarizer_local_power_norm P N a ha (n + 1)]
 41207    simp only [Finset.mul_sum]
 41208    apply Finset.sum_congr rfl
 41209    intro j _
 41210    apply Finset.sum_congr rfl
 41211    intro i _
 41212    ring
 41213  
 41214  theorem tower_local_cost_formula (P : SiteProfile) (N : ℕ)
 41215      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41216      towerModularCost P (towerPi P a (hOmega P)) = ENNReal.ofReal (localModularCost P N a) :=
 41217    polarizer_modular_cost_eq_of_hasSum (statePolarizer P) _ _
 41218      (tower_local_cost_hasSum P N a ha)
 41219  
 41220  theorem tower_local_mem_cost_domain (P : SiteProfile) (N : ℕ)
 41221      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41222      towerPi P a (hOmega P) ∈ towerModularCostDomain P := by
 41223    rw [tower_modular_cost_domain, tower_local_cost_formula P N a ha]
 41224    exact ENNReal.ofReal_lt_top
 41225  
 41226  /-- Local self-adjoint vectors form a Hilbert-dense subset of the real state sector.
 41227  This does not claim that they are a core for the cost form. -/
 41228  theorem tower_cost_domain_dense_real (P : SiteProfile) :
 41229      (towerModularCostDomain P ⊓ realStateSubspace P).topologicalClosure =
 41230        realStateSubspace P := by
 41231    apply le_antisymm
 41232    · exact Submodule.topologicalClosure_minimal _ inf_le_right (real_state_subspace_closed P)
 41233    · change (Submodule.span ℝ (realStateGenerators P)).topologicalClosure ≤ _
 41234      apply Submodule.topologicalClosure_minimal _ ?_ (Submodule.isClosed_topologicalClosure _)
 41235      apply Submodule.span_le.mpr
 41236      rintro x ⟨A, hA, hsa, hx⟩
 41237      rw [hx]
 41238      apply (Submodule.isClosed_topologicalClosure _).mem_of_tendsto
 41239        (expectation_omega_limit (P := P) A)
 41240      apply Filter.Eventually.of_forall
 41241      intro N
 41242      apply Submodule.le_topologicalClosure
 41243      change towerPi P (expectationMatrix P N A) (hOmega P) ∈
 41244        towerModularCostDomain P ⊓ realStateSubspace P
 41245      have hmat := expectationMatrix_hermitian N A hA hsa
 41246      exact ⟨tower_local_mem_cost_domain P N _ hmat,
 41247        real_state_generator_mem P _ (towerPi_mem_factor _)
 41248          (tower_local_selfadjoint P N _ hmat)⟩
 41249  
 41250  /-- The ordered-pair formula has a factor one half. No choice of ordering on chainIdx is used. -/
 41251  theorem local_modular_cost_symmetric (P : SiteProfile) (N : ℕ)
 41252      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41253      localModularCost P N a = (1 / 2 : ℝ) *
 41254        ∑ i, ∑ j, (towerW P N i - towerW P N j) *
 41255          (Real.log (towerW P N i) - Real.log (towerW P N j)) * Complex.normSq (a i j) := by
 41256    let f : chainIdx N → chainIdx N → ℝ := fun i j =>
 41257      towerW P N j * (((towerW P N i - towerW P N j) /
 41258        (towerW P N i + towerW P N j)) *
 41259        (Real.log (towerW P N i) - Real.log (towerW P N j))) * Complex.normSq (a i j)
 41260    have hp (i j : chainIdx N) : f i j + f j i =
 41261        (towerW P N i - towerW P N j) *
 41262          (Real.log (towerW P N i) - Real.log (towerW P N j)) * Complex.normSq (a i j) := by
 41263      have hij : star (a j i) = a i j := congrFun (congrFun ha i) j
 41264      have hn : Complex.normSq (a j i) = Complex.normSq (a i j) := by
 41265        simpa only [Complex.star_def, Complex.normSq_conj] using congrArg Complex.normSq hij
 41266      have hd : towerW P N i + towerW P N j ≠ 0 :=
 41267        ne_of_gt (add_pos (towerW_pos P N i) (towerW_pos P N j))
 41268      dsimp only [f]
 41269      rw [hn, add_comm (towerW P N j) (towerW P N i)]
 41270      field_simp [hd]
 41271      ring
 41272    have hswap : (∑ i, ∑ j, f j i) = ∑ i, ∑ j, f i j := Finset.sum_comm
 41273    have hdef : localModularCost P N a = ∑ i, ∑ j, f i j := by
 41274      unfold localModularCost
 41275      exact Finset.sum_comm
 41276    rw [hdef]
 41277    calc
 41278      (∑ i, ∑ j, f i j) = (1 / 2 : ℝ) *
 41279          ((∑ i, ∑ j, f i j) + (∑ i, ∑ j, f j i)) := by rw [hswap]; ring
 41280      _ = (1 / 2 : ℝ) * ∑ i, ∑ j, (f i j + f j i) := by
 41281        simp only [Finset.sum_add_distrib]
 41282      _ = _ := by simp only [hp]
 41283  
 41284  theorem tower_local_cost_symmetric_formula (P : SiteProfile) (N : ℕ)
 41285      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41286      towerModularCost P (towerPi P a (hOmega P)) = ENNReal.ofReal ((1 / 2 : ℝ) *
 41287        ∑ i, ∑ j, (towerW P N i - towerW P N j) *
 41288          (Real.log (towerW P N i) - Real.log (towerW P N j)) * Complex.normSq (a i j)) := by
 41289    rw [tower_local_cost_formula P N a ha, local_modular_cost_symmetric P N a ha]
 41290  
 41291  section RotatingPair
 41292  variable {H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]
 41293  
 41294  theorem rotating_pair_norm_powers (D : H →L[ℝ] H) (x y : H) (k : ℝ)
 41295      (hx : D x = k • y) (hy : D y = (-k) • x) (hn : ‖y‖ ^ 2 = ‖x‖ ^ 2) (n : ℕ) :
 41296      ‖(D ^ n) x‖ ^ 2 = k ^ (2 * n) * ‖x‖ ^ 2 ∧
 41297        ‖(D ^ n) y‖ ^ 2 = k ^ (2 * n) * ‖x‖ ^ 2 := by
 41298    induction n with
 41299    | zero => simp [hn]
 41300    | succ n ih =>
 41301      have hp : 2 * (n + 1) = 2 * n + 2 := by omega
 41302      constructor
 41303      · rw [pow_succ D n, mul_apply_eq_comp, hx, map_smul, norm_smul, mul_pow,
 41304          Real.norm_eq_abs, sq_abs, ih.2, hp, pow_add]
 41305        ring
 41306      · rw [pow_succ D n, mul_apply_eq_comp, hy, map_smul, norm_smul, mul_pow,
 41307          Real.norm_eq_abs, abs_neg, sq_abs, ih.1, hp, pow_add]
 41308        ring
 41309  
 41310  end RotatingPair
 41311  
 41312  theorem first_pauli_cost_norm_powers (n : ℕ) :
 41313      ‖(statePolarizer thirdThermalReference ^ n)
 41314        (sitePauliX thirdThermalReference 0 (hOmega _))‖ ^ 2 = (1 / 3 : ℝ) ^ (2 * n) := by
 41315    have hn := first_pair_real_gram
 41316    have hxx : ‖sitePauliX thirdThermalReference 0 (hOmega _)‖ ^ 2 = 1 := by
 41317      simpa only [real_inner_self_eq_norm_sq] using hn.1
 41318    have hyy : ‖sitePauliY thirdThermalReference 0 (hOmega _)‖ ^ 2 = 1 := by
 41319      simpa only [real_inner_self_eq_norm_sq] using hn.2.1
 41320    have h := (rotating_pair_norm_powers (statePolarizer thirdThermalReference) _ _ (1 / 3)
 41321      first_pauli_polarizer_x (by simpa only [neg_div] using first_pauli_polarizer_y)
 41322      (by rw [hxx, hyy]) n).1
 41323    simpa only [hxx, mul_one] using h
 41324  
 41325  theorem double_flip_cost_norm_powers (n : ℕ) :
 41326      ‖(statePolarizer thirdThermalReference ^ n) (doubleFlipX (hOmega _))‖ ^ 2 =
 41327        (3 / 5 : ℝ) ^ (2 * n) * (5 / 9) := by
 41328    have h := (rotating_pair_norm_powers (statePolarizer thirdThermalReference) _ _ (3 / 5)
 41329      double_flip_polarizer_x (by simpa only [neg_div] using double_flip_polarizer_y)
 41330      (by rw [double_flip_norm_squares.1, double_flip_norm_squares.2]) n).1
 41331    simpa only [double_flip_norm_squares.1] using h
 41332  
 41333  /-- The first reference vector is unchanged from the previous construction. -/
 41334  theorem first_pauli_modular_cost :
 41335      towerModularCost thirdThermalReference (sitePauliX thirdThermalReference 0 (hOmega _)) =
 41336        ENNReal.ofReal (Real.log 2 / 3) := by
 41337    have hn : ‖sitePauliX thirdThermalReference 0 (hOmega _)‖ ^ 2 = 1 := by
 41338      simpa using first_pauli_cost_norm_powers 0
 41339    have h := polarizer_cost_of_weight_norm_powers (statePolarizer thirdThermalReference)
 41340      (sitePauliX thirdThermalReference 0 (hOmega _)) 2 1 (by norm_num) (by norm_num)
 41341      (fun n => by rw [first_pauli_cost_norm_powers, hn]; norm_num)
 41342    change towerModularCost thirdThermalReference _ = _ at h
 41343    rw [hn] at h
 41344    convert h using 1
 41345    congr 1
 41346    norm_num [Real.log_one]
 41347    ring
 41348  
 41349  /-- The second vector is raw: its squared GNS norm is five ninths, not one. -/
 41350  theorem double_flip_modular_cost :
 41351      towerModularCost thirdThermalReference (doubleFlipX (hOmega _)) =
 41352        ENNReal.ofReal (2 * Real.log 2 / 3) := by
 41353    have h := polarizer_cost_of_weight_norm_powers (statePolarizer thirdThermalReference)
 41354      (doubleFlipX (hOmega _)) 4 1 (by norm_num) (by norm_num)
 41355      (fun n => by rw [double_flip_cost_norm_powers, double_flip_norm_squares.1]; norm_num)
 41356    have hlog : Real.log (4 : ℝ) = 2 * Real.log 2 := by
 41357      have he : (4 : ℝ) = 2 ^ 2 := by norm_num
 41358      rw [he, Real.log_pow]
 41359      norm_num
 41360    change towerModularCost thirdThermalReference _ = _ at h
 41361    rw [double_flip_norm_squares.1] at h
 41362    convert h using 1
 41363    congr 1
 41364    norm_num [Real.log_one, hlog]
 41365    ring
 41366  
 41367  #print axioms towerModularCost
 41368  #print axioms towerModularCostDomain
 41369  #print axioms tower_modular_cost_domain
 41370  #print axioms tower_modular_cost_zero_iff
 41371  #print axioms tower_modular_cost_centralizer
 41372  #print axioms tower_modular_cost_response_kernel
 41373  #print axioms horizonCostIsometry
 41374  #print axioms tower_modular_cost_covariant
 41375  #print axioms tower_modular_domain_covariant
 41376  #print axioms tower_modular_cost_factor_invariant
 41377  #print axioms tower_modular_cost_lowerSemicontinuous
 41378  #print axioms localPolarizerIterate
 41379  #print axioms local_polarizer_iterate_hermitian
 41380  #print axioms local_polarizer_iterate_entry
 41381  #print axioms state_polarizer_local_power
 41382  #print axioms local_iterate_normSq
 41383  #print axioms state_polarizer_local_power_norm
 41384  #print axioms localModularCost
 41385  #print axioms tower_local_cost_hasSum
 41386  #print axioms tower_local_cost_formula
 41387  #print axioms tower_local_mem_cost_domain
 41388  #print axioms tower_cost_domain_dense_real
 41389  #print axioms local_modular_cost_symmetric
 41390  #print axioms tower_local_cost_symmetric_formula
 41391  #print axioms rotating_pair_norm_powers
 41392  #print axioms first_pauli_cost_norm_powers
 41393  #print axioms double_flip_cost_norm_powers
 41394  #print axioms first_pauli_modular_cost
 41395  #print axioms double_flip_modular_cost
 41396  
 41397  end
 41398  end ChatgptAudit.Cost054
 41399  ''',
 41400      "TGLExt/ModularCostDerivative.lean":
 41401  r'''-- ---------------------------------------------------------------------
 41402  -- PEDRA DA BANCADA CHATGPT — ENTREGA_054 (06-07/09/2026), transposta em 07/09/2026
 41403  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 41404  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 41405  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 41406  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 41407  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 41408  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 41409  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 41410  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 41411  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 41412  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 41413  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 41414  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 41415  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 41416  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 41417  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 41418  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 41419  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 41420  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 41421  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 41422  --     da area (9/10 vs 1377/1250 no 2o par).
 41423  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 41424  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 41425  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 41426  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 41427  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 41428  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 41429  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 41430  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 41431  -- ---------------------------------------------------------------------
 41432  import TGLExt.TowerModularCost
 41433  import Mathlib.Analysis.Calculus.LHopital
 41434  
 41435  set_option autoImplicit false
 41436  set_option maxHeartbeats 3600000
 41437  
 41438  namespace ChatgptAudit.Cost054
 41439  open TGLExt Matrix Filter Topology Set
 41440  open ChatgptAudit ChatgptAudit.Observable035 ChatgptAudit.Angular034
 41441    ChatgptAudit.Covariant053 ChatgptAudit.Cocycle030 ChatgptAudit.Density033
 41442  noncomputable section
 41443  
 41444  /-- The real expectation is a continuous real-linear functional. -/
 41445  def omegaRealContinuous (P : SiteProfile) :
 41446      (TowerHilbert P →L[ℂ] TowerHilbert P) →L[ℝ] ℝ :=
 41447    Complex.reCLM.comp ((omegaContinuous P).restrictScalars ℝ)
 41448  
 41449  theorem omega_real_continuous_apply (P : SiteProfile)
 41450      (B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 41451      omegaRealContinuous P B = (omegaState P B).re := rfl
 41452  
 41453  theorem bounded_phase_negative_generator (P : SiteProfile)
 41454      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (t : ℝ) :
 41455      boundedPhase P (-A) t = boundedPhase P A (-t) := by
 41456    simp only [boundedPhase, Complex.ofReal_neg, neg_mul, neg_smul, smul_neg]
 41457  
 41458  theorem negative_phase_derivative (P : SiteProfile)
 41459      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (t : ℝ) :
 41460      HasDerivAt (fun s : ℝ => boundedPhase P A (-s))
 41461        (-(boundedPhase P A (-t) * (Complex.I • A))) t := by
 41462    have h := bounded_phase_derivative P (-A) t
 41463    change HasDerivAt (fun s : ℝ => boundedPhase P (-A) s) _ t at h
 41464    simpa only [bounded_phase_negative_generator, smul_neg, mul_neg] using h
 41465  
 41466  /-- Product-rule velocity; no derivative is taken as a definition of the cost. -/
 41467  def unitaryConjugationVelocity (P : SiteProfile)
 41468      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (t : ℝ) :
 41469      TowerHilbert P →L[ℂ] TowerHilbert P :=
 41470    -(boundedPhase P A (-t) * (Complex.I • A) * B * boundedPhase P A t) +
 41471      boundedPhase P A (-t) * B * boundedPhase P A t * (Complex.I • A)
 41472  
 41473  theorem unitary_conjugation_has_derivative (P : SiteProfile)
 41474      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : IsSelfAdjoint A) (t : ℝ) :
 41475      HasDerivAt (unitaryConjugation P A B) (unitaryConjugationVelocity P A B t) t := by
 41476    have h := ((negative_phase_derivative P A t).mul_const B).mul
 41477      (bounded_phase_derivative P A t)
 41478    have hf : (fun s : ℝ => boundedPhase P A (-s) * B * boundedPhase P A s) =
 41479        unitaryConjugation P A B := by
 41480      funext s
 41481      simp only [unitaryConjugation, bounded_phase_star P A hA]
 41482    change HasDerivAt (fun s : ℝ => boundedPhase P A (-s) * B * boundedPhase P A s) _ t at h
 41483    rw [hf] at h
 41484    simpa only [unitaryConjugationVelocity, neg_mul, mul_assoc] using h
 41485  
 41486  /-- Minus the double commutator [A,[A,B]]. -/
 41487  def doubleModularCommutator (P : SiteProfile)
 41488      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 41489      TowerHilbert P →L[ℂ] TowerHilbert P :=
 41490    -(A * A * B) + A * B * A + A * B * A - B * (A * A)
 41491  
 41492  theorem unitary_velocity_derivative_zero (P : SiteProfile)
 41493      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 41494      HasDerivAt (unitaryConjugationVelocity P A B) (doubleModularCommutator P A B) 0 := by
 41495    let C := Complex.I • A
 41496    have hn := negative_phase_derivative P A 0
 41497    have hp := bounded_phase_derivative P A 0
 41498    have hleft := (((hn.mul_const C).mul_const B).mul hp).neg
 41499    have hright := ((hn.mul_const B).mul hp).mul_const C
 41500    have h := hleft.add hright
 41501    change HasDerivAt (unitaryConjugationVelocity P A B) _ 0 at h
 41502    have hsq : C * C = -(A * A) := by
 41503      simp only [C, smul_mul_assoc, mul_smul_comm, smul_smul,
 41504        Complex.I_mul_I, neg_one_smul]
 41505    have hmid : C * B * C = -(A * B * A) := by
 41506      simp only [C, smul_mul_assoc, mul_smul_comm, smul_smul,
 41507        Complex.I_mul_I, neg_one_smul]
 41508    convert h using 1
 41509    simp only [neg_zero, bounded_phase_zero, one_mul, mul_one]
 41510    change doubleModularCommutator P A B =
 41511      -(-C * C * B + C * B * C) + (-C * B + B * C) * C
 41512    calc
 41513      doubleModularCommutator P A B =
 41514          C * C * B - C * B * C - C * B * C + B * (C * C) := by
 41515        rw [hsq, hmid]
 41516        simp only [doubleModularCommutator]
 41517        noncomm_ring
 41518      _ = _ := by noncomm_ring
 41519  
 41520  def unitaryEnergy (P : SiteProfile)
 41521      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (t : ℝ) : ℝ :=
 41522    (omegaState P (unitaryConjugation P A B t)).re
 41523  
 41524  def unitaryEnergyVelocity (P : SiteProfile)
 41525      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (t : ℝ) : ℝ :=
 41526    (omegaState P (unitaryConjugationVelocity P A B t)).re
 41527  
 41528  theorem unitary_energy_derivative (P : SiteProfile)
 41529      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : IsSelfAdjoint A) (t : ℝ) :
 41530      HasDerivAt (unitaryEnergy P A B) (unitaryEnergyVelocity P A B t) t := by
 41531    have h := (omegaRealContinuous P).hasFDerivAt.comp_hasDerivAt t
 41532      (unitary_conjugation_has_derivative P A B hA t)
 41533    convert h using 1
 41534    all_goals rfl
 41535  
 41536  theorem unitary_energy_velocity_zero (P : SiteProfile)
 41537      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 41538      unitaryEnergyVelocity P A B 0 = (Complex.I * omegaState P (B*A-A*B)).re := by
 41539    have h : unitaryConjugationVelocity P A B 0 = Complex.I • (B*A-A*B) := by
 41540      simp only [unitaryConjugationVelocity, neg_zero, bounded_phase_zero, one_mul, mul_one,
 41541        smul_mul_assoc, mul_smul_comm, smul_sub]
 41542      module
 41543    rw [unitaryEnergyVelocity, h, omega_state_smul]
 41544  
 41545  theorem unitary_energy_velocity_derivative (P : SiteProfile)
 41546      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) :
 41547      HasDerivAt (unitaryEnergyVelocity P A B)
 41548        (omegaState P (doubleModularCommutator P A B)).re 0 := by
 41549    have h := (omegaRealContinuous P).hasFDerivAt.comp_hasDerivAt 0
 41550      (unitary_velocity_derivative_zero P A B)
 41551    convert h using 1
 41552    all_goals rfl
 41553  
 41554  theorem unitary_energy_second_derivative (P : SiteProfile)
 41555      (A B : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : IsSelfAdjoint A) :
 41556      HasDerivAt (deriv (unitaryEnergy P A B))
 41557        (omegaState P (doubleModularCommutator P A B)).re 0 := by
 41558    have he : deriv (unitaryEnergy P A B) = unitaryEnergyVelocity P A B := by
 41559      funext t
 41560      exact (unitary_energy_derivative P A B hA t).deriv
 41561    rw [he]
 41562    exact unitary_energy_velocity_derivative P A B
 41563  
 41564  /-- Second-order response from actual derivatives, with the factor one half explicit. -/
 41565  theorem quadratic_response_from_velocity (f v : ℝ → ℝ) (c : ℝ)
 41566      (hf : ∀ t, HasDerivAt f (v t) t) (hv : HasDerivAt v c 0) (hv0 : v 0=0) :
 41567      Tendsto (fun t => (f t-f 0)/t^2) (𝓝[≠] 0) (𝓝 (c/2)) := by
 41568    have hvs : Tendsto (fun t => v t/t) (𝓝[≠] 0) (𝓝 c) := by
 41569      simpa only [zero_add, hv0, sub_zero, smul_eq_mul, div_eq_mul_inv, mul_comm]
 41570        using hv.tendsto_slope_zero
 41571    have hderiv : ∀ᶠ t in 𝓝[≠] (0:ℝ), HasDerivAt (fun s => f s-f 0) (v t) t :=
 41572      Filter.Eventually.of_forall (fun t => (hf t).sub_const (f 0))
 41573    have hg : ∀ᶠ t in 𝓝[≠] (0:ℝ),
 41574        HasDerivAt (fun s : ℝ => s^2) (2*t) t :=
 41575      Filter.Eventually.of_forall (fun t => by
 41576        convert (hasDerivAt_id t).pow 2 using 1
 41577        all_goals norm_num
 41578        all_goals rfl)
 41579    have hgn : ∀ᶠ t in 𝓝[≠] (0:ℝ), 2*t≠0 := by
 41580      filter_upwards [self_mem_nhdsWithin] with t ht
 41581      exact mul_ne_zero (by norm_num) ht
 41582    have hfzero : Tendsto (fun t => f t-f 0) (𝓝[≠] 0) (𝓝 0) := by
 41583      simpa only [sub_self] using ((hf 0).continuousAt.sub_const (f 0)).mono_left
 41584        nhdsWithin_le_nhds
 41585    have hgzero : Tendsto (fun t : ℝ => t^2) (𝓝[≠] 0) (𝓝 0) := by
 41586      simpa using ((continuousAt_id : ContinuousAt (fun t : ℝ => t) 0).pow 2).tendsto.mono_left
 41587        nhdsWithin_le_nhds
 41588    have hratio : Tendsto (fun t => v t/(2*t)) (𝓝[≠] 0) (𝓝 (c/2)) := by
 41589      simpa only [mul_comm (2:ℝ), div_mul_eq_div_div] using hvs.div_const (2:ℝ)
 41590    exact HasDerivAt.lhopital_zero_nhdsNE hderiv hg hgn hfzero hgzero hratio
 41591  
 41592  def localModularMatrix (P : SiteProfile) (N : ℕ) :
 41593      Matrix (chainIdx N) (chainIdx N) ℂ :=
 41594    Matrix.diagonal (fun i => ((-Real.log (towerW P N i) : ℝ) : ℂ))
 41595  
 41596  def localModularObservable (P : SiteProfile) (N : ℕ) :
 41597      TowerHilbert P →L[ℂ] TowerHilbert P :=
 41598    towerPi P (localModularMatrix P N)
 41599  
 41600  def finiteModularEnergy (P : SiteProfile) (N : ℕ)
 41601      (a : Matrix (chainIdx N) (chainIdx N) ℂ) : ℝ → ℝ :=
 41602    unitaryEnergy P (towerPi P a) (localModularObservable P N)
 41603  
 41604  theorem local_modular_matrix_hermitian (P : SiteProfile) (N : ℕ) :
 41605      (localModularMatrix P N).IsHermitian := by
 41606    ext i j
 41607    by_cases h : i=j
 41608    · subst j
 41609      simp [localModularMatrix]
 41610    · simp [localModularMatrix, Matrix.diagonal, h, Ne.symm h]
 41611  
 41612  theorem local_modular_commutator_state (P : SiteProfile) (N : ℕ)
 41613      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 41614      omegaState P (localModularObservable P N * towerPi P a -
 41615        towerPi P a * localModularObservable P N)=0 := by
 41616    have hm : towerPi P (localModularMatrix P N*a-a*localModularMatrix P N) =
 41617        localModularObservable P N*towerPi P a-towerPi P a*localModularObservable P N := by
 41618      change (towerPiAlgHom P N) (_-_) = _
 41619      simp only [map_sub, map_mul]
 41620      rfl
 41621    rw [← hm, omegaState_pi]
 41622    simp [tState, localModularMatrix, Matrix.sub_apply, Matrix.diagonal_mul,
 41623      Matrix.mul_diagonal, mul_comm]
 41624  
 41625  theorem finite_modular_energy_first_zero (P : SiteProfile) (N : ℕ)
 41626      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41627      HasDerivAt (finiteModularEnergy P N a) 0 0 := by
 41628    have h := unitary_energy_derivative P (towerPi P a) (localModularObservable P N)
 41629      (tower_local_selfadjoint P N a ha) 0
 41630    simpa only [unitary_energy_velocity_zero, local_modular_commutator_state,
 41631      mul_zero, Complex.zero_re, finiteModularEnergy] using h
 41632  
 41633  theorem local_modular_double_coefficient (P : SiteProfile) (N : ℕ)
 41634      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41635      (omegaState P (doubleModularCommutator P (towerPi P a)
 41636        (localModularObservable P N))).re = 2 * localModularCost P N a := by
 41637    let k := localModularMatrix P N
 41638    have hm : towerPi P (-(a*a*k)+a*k*a+a*k*a-k*(a*a)) =
 41639        doubleModularCommutator P (towerPi P a) (localModularObservable P N) := by
 41640      change (towerPiAlgHom P N) (-(a*a*k)+a*k*a+a*k*a-k*(a*a)) = _
 41641      simp only [map_sub, map_add, map_neg, map_mul]
 41642      rfl
 41643    rw [← hm, omegaState_pi]
 41644    have hright (b : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 41645        (b*k) i j = b i j * ((-Real.log (towerW P N j) : ℝ) : ℂ) := by
 41646      change (b * Matrix.diagonal (fun j =>
 41647        ((-Real.log (towerW P N j) : ℝ) : ℂ))) i j = _
 41648      exact Matrix.mul_diagonal _ _ _ _
 41649    have hleft (b : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 41650        (k*b) i j = ((-Real.log (towerW P N i) : ℝ) : ℂ) * b i j := by
 41651      change (Matrix.diagonal (fun i =>
 41652        ((-Real.log (towerW P N i) : ℝ) : ℂ)) * b) i j = _
 41653      exact Matrix.diagonal_mul _ _ _ _
 41654    have hmiddle (i : chainIdx N) :
 41655        (a*k*a) i i = ∑ j,
 41656          (a i j * ((-Real.log (towerW P N j) : ℝ) : ℂ)) * a j i := by
 41657      rw [Matrix.mul_apply]
 41658      apply Finset.sum_congr rfl
 41659      intro j _
 41660      rw [hright]
 41661    have hd (i : chainIdx N) :
 41662        (-(a*a*k)+a*k*a+a*k*a-k*(a*a)) i i =
 41663          ∑ j, ((2*(Real.log (towerW P N i)-Real.log (towerW P N j)) : ℝ) : ℂ) *
 41664            (Complex.normSq (a i j) : ℂ) := by
 41665      simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.neg_apply]
 41666      rw [hright, hleft]
 41667      simp only [hmiddle]
 41668      simp only [Matrix.mul_apply]
 41669      rw [Finset.sum_mul, Finset.mul_sum]
 41670      rw [← Finset.sum_neg_distrib, ← Finset.sum_add_distrib,
 41671        ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
 41672      apply Finset.sum_congr rfl
 41673      intro j _
 41674      have hji : a j i = star (a i j) := by
 41675        simpa only [Matrix.conjTranspose_apply] using
 41676          (congrFun (congrFun ha j) i).symm
 41677      have hprod : a i j * a j i = (Complex.normSq (a i j) : ℂ) := by
 41678        rw [hji, Complex.star_def, Complex.mul_conj]
 41679      calc
 41680        _ = ((2*(Real.log (towerW P N i)-Real.log (towerW P N j)) : ℝ) : ℂ) *
 41681            (a i j * a j i) := by
 41682          push_cast
 41683          ring
 41684        _ = _ := by rw [hprod]
 41685    have hn (i j : chainIdx N) : Complex.normSq (a j i)=Complex.normSq (a i j) := by
 41686      simpa only [Matrix.conjTranspose_apply, Complex.star_def, Complex.normSq_conj] using
 41687        congrArg Complex.normSq (congrFun (congrFun ha i) j)
 41688    have hswap :
 41689        (∑ i, ∑ j, towerW P N j *
 41690          (Real.log (towerW P N i)-Real.log (towerW P N j))*Complex.normSq (a i j)) =
 41691        -(∑ i, ∑ j, towerW P N i *
 41692          (Real.log (towerW P N i)-Real.log (towerW P N j))*Complex.normSq (a i j)) := by
 41693      rw [Finset.sum_comm]
 41694      simp only [← Finset.sum_neg_distrib]
 41695      apply Finset.sum_congr rfl
 41696      intro i _
 41697      apply Finset.sum_congr rfl
 41698      intro j _
 41699      rw [hn]
 41700      ring
 41701    have he :
 41702        (∑ i, ∑ j, (towerW P N i-towerW P N j) *
 41703          (Real.log (towerW P N i)-Real.log (towerW P N j))*Complex.normSq (a i j)) =
 41704        2 * ∑ i, ∑ j, towerW P N i *
 41705          (Real.log (towerW P N i)-Real.log (towerW P N j))*Complex.normSq (a i j) := by
 41706      simp only [sub_mul, Finset.sum_sub_distrib]
 41707      rw [hswap]
 41708      ring
 41709    have hre (f : chainIdx N → ℂ) : (∑ i, f i).re = ∑ i, (f i).re :=
 41710      map_sum Complex.reAddGroupHom f Finset.univ
 41711    have htrace :
 41712        (tState P N (-(a*a*k)+a*k*a+a*k*a-k*(a*a))).re =
 41713        2 * ∑ i, ∑ j, towerW P N i *
 41714          (Real.log (towerW P N i)-Real.log (towerW P N j))*Complex.normSq (a i j) := by
 41715      simp only [tState, hd, Finset.mul_sum]
 41716      simp only [hre]
 41717      apply Finset.sum_congr rfl
 41718      intro i _
 41719      apply Finset.sum_congr rfl
 41720      intro j _
 41721      rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, Complex.ofReal_re]
 41722      ring
 41723    rw [htrace, local_modular_cost_symmetric P N a ha, he]
 41724    ring
 41725  
 41726  theorem finite_modular_energy_second (P : SiteProfile) (N : ℕ)
 41727      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41728      HasDerivAt (deriv (finiteModularEnergy P N a)) (2*localModularCost P N a) 0 := by
 41729    simpa only [finiteModularEnergy, local_modular_double_coefficient P N a ha] using
 41730      unitary_energy_second_derivative P (towerPi P a) (localModularObservable P N)
 41731        (tower_local_selfadjoint P N a ha)
 41732  
 41733  theorem finite_modular_energy_quadratic_limit (P : SiteProfile) (N : ℕ)
 41734      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41735      Tendsto (fun t => (finiteModularEnergy P N a t-finiteModularEnergy P N a 0)/t^2)
 41736        (𝓝[≠] 0) (𝓝 (localModularCost P N a)) := by
 41737    have hv := unitary_energy_velocity_derivative P (towerPi P a) (localModularObservable P N)
 41738    rw [local_modular_double_coefficient P N a ha] at hv
 41739    have hv0 : unitaryEnergyVelocity P (towerPi P a) (localModularObservable P N) 0=0 := by
 41740      rw [unitary_energy_velocity_zero, local_modular_commutator_state, mul_zero, Complex.zero_re]
 41741    have h := quadratic_response_from_velocity _ _ _
 41742      (unitary_energy_derivative P (towerPi P a) (localModularObservable P N)
 41743        (tower_local_selfadjoint P N a ha)) hv hv0
 41744    have he : 2*localModularCost P N a/2=localModularCost P N a := by ring
 41745    rw [he] at h
 41746    exact h
 41747  
 41748  /-- The extended global cost equals half the actual local energy second derivative. -/
 41749  theorem global_cost_is_modular_response (P : SiteProfile) (N : ℕ)
 41750      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (ha : a.IsHermitian) :
 41751      towerModularCost P (towerPi P a (hOmega P)) =
 41752        ENNReal.ofReal (deriv (deriv (finiteModularEnergy P N a)) 0/2) := by
 41753    rw [(finite_modular_energy_second P N a ha).deriv, tower_local_cost_formula P N a ha]
 41754    congr 1
 41755    ring
 41756  
 41757  #print axioms omegaRealContinuous
 41758  #print axioms omega_real_continuous_apply
 41759  #print axioms bounded_phase_negative_generator
 41760  #print axioms negative_phase_derivative
 41761  #print axioms unitaryConjugationVelocity
 41762  #print axioms unitary_conjugation_has_derivative
 41763  #print axioms doubleModularCommutator
 41764  #print axioms unitary_velocity_derivative_zero
 41765  #print axioms unitaryEnergy
 41766  #print axioms unitaryEnergyVelocity
 41767  #print axioms unitary_energy_derivative
 41768  #print axioms unitary_energy_velocity_zero
 41769  #print axioms unitary_energy_velocity_derivative
 41770  #print axioms unitary_energy_second_derivative
 41771  #print axioms quadratic_response_from_velocity
 41772  #print axioms localModularMatrix
 41773  #print axioms localModularObservable
 41774  #print axioms finiteModularEnergy
 41775  #print axioms local_modular_matrix_hermitian
 41776  #print axioms local_modular_commutator_state
 41777  #print axioms finite_modular_energy_first_zero
 41778  #print axioms local_modular_double_coefficient
 41779  #print axioms finite_modular_energy_second
 41780  #print axioms finite_modular_energy_quadratic_limit
 41781  #print axioms global_cost_is_modular_response
 41782  end
 41783  end ChatgptAudit.Cost054
 41784  ''',
 41785      # ===== v330: ENTREGAS 044..045 DA BANCADA CHATGPT (06/09/2026) — 8 pedras =====
 41786      # 044: boost aproximado (chi = -kappa u d_u + kappa v d_v; defeito de Lie -2kappa(aX^2+cY^2)du^2; nao-Killing) e
 41787      # orientacao do calor (Q_boost = opticalHeat041; sinais de calor e area invertem juntos). 045 (ORDEM_010):
 41788      # swapHorizon (troca de sitios e TowerHorizon), permutacoes finitas com covariancia das esperancas; StateClock:
 41789      # DICOTOMIA — para todo relogio comum alguma tela falha (gap eta r^2/96), cada tela isolada admite relogio;
 41790      # covariancia por horizontes NAO fixa a normalizacao da area. [OPEN]: shift, aperiodico, H3 fisico, ponte.
 41791      # Auditoria: hashes 100%; 2/2 auditores; recompilacao independente 8/8 trio; guarda; ORDEM_008 cumprida.
 41792      "TGLExt/ApproximateBoostFlow.lean":
 41793  r'''-- ---------------------------------------------------------------------
 41794  -- PEDRA DA BANCADA CHATGPT — ENTREGA_044 (06/09/2026), transposta em 06/09/2026
 41795  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 41796  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 41797  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 41798  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 41799  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 41800  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 41801  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 41802  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 41803  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 41804  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 41805  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 41806  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 41807  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 41808  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 41809  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 41810  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 41811  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 41812  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 41813  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 41814  -- ---------------------------------------------------------------------
 41815  import TGLExt.OpticalConstructedHeat
 41816  
 41817  set_option autoImplicit false
 41818  set_option maxHeartbeats 8000000
 41819  set_option maxRecDepth 4096
 41820  
 41821  namespace ChatgptAudit.Boost044
 41822  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Wave029
 41823    ChatgptAudit.Optical036 ChatgptAudit.Optical043
 41824  open scoped Topology ContDiff Matrix.Norms.Elementwise
 41825  noncomputable section
 41826  
 41827  /-- The affine boost field in the original plane-wave coordinates. -/
 41828  def boostField (rate : ℝ) (x : Coordinate4) : Coordinate4 :=
 41829    ![-rate * x 3, 0, 0, -rate * x 0]
 41830  
 41831  def boostGenerator (rate : ℝ) : Tensor4 :=
 41832    !![0,0,0,-rate; 0,0,0,0; 0,0,0,0; -rate,0,0,0]
 41833  
 41834  def boostEven (rate s : ℝ) : ℝ :=
 41835    (Real.exp (-rate*s) + Real.exp (rate*s))/2
 41836  
 41837  def boostOdd (rate s : ℝ) : ℝ :=
 41838    (Real.exp (-rate*s) - Real.exp (rate*s))/2
 41839  
 41840  /-- The actual differential of the finite boost map. -/
 41841  def boostMatrix (rate s : ℝ) : Tensor4 :=
 41842    !![boostEven rate s,0,0,boostOdd rate s;
 41843      0,1,0,0; 0,0,1,0;
 41844      boostOdd rate s,0,0,boostEven rate s]
 41845  
 41846  def boostFlow (rate s : ℝ) (x : Coordinate4) : Coordinate4 :=
 41847    (boostMatrix rate s).mulVec x
 41848  
 41849  /-- Matrix action as a continuous linear map on the same coordinate space. -/
 41850  def boostMatrixAction (M : Tensor4) : Coordinate4 →L[ℝ] Coordinate4 :=
 41851    ContinuousLinearMap.pi (fun i =>
 41852      ∑ j : Fin 4, M i j •
 41853        (ContinuousLinearMap.proj j : Coordinate4 →L[ℝ] ℝ))
 41854  
 41855  theorem boost_matrix_action_apply (M : Tensor4) (x : Coordinate4) :
 41856      boostMatrixAction M x = M.mulVec x := by
 41857    ext i
 41858    simp [boostMatrixAction, Matrix.mulVec, dotProduct]
 41859  
 41860  theorem boost_even_add_odd (rate s : ℝ) :
 41861      boostEven rate s + boostOdd rate s = Real.exp (-rate*s) := by
 41862    unfold boostEven boostOdd
 41863    ring
 41864  
 41865  theorem boost_even_sub_odd (rate s : ℝ) :
 41866      boostEven rate s - boostOdd rate s = Real.exp (rate*s) := by
 41867    unfold boostEven boostOdd
 41868    ring
 41869  
 41870  theorem boost_exponential_product (rate s : ℝ) :
 41871      Real.exp (-rate*s) * Real.exp (rate*s) = 1 := by
 41872    rw [← Real.exp_add]
 41873    have he : -rate*s + rate*s = 0 := by ring
 41874    rw [he, Real.exp_zero]
 41875  
 41876  theorem boost_coeff_hyperbolic (rate s : ℝ) :
 41877      boostEven rate s ^ 2 - boostOdd rate s ^ 2 = 1 := by
 41878    calc
 41879      boostEven rate s ^ 2 - boostOdd rate s ^ 2 =
 41880          Real.exp (-rate*s) * Real.exp (rate*s) := by
 41881        unfold boostEven boostOdd
 41882        ring
 41883      _ = 1 := boost_exponential_product rate s
 41884  
 41885  theorem boost_even_add (rate s t : ℝ) :
 41886      boostEven rate (s+t) =
 41887        boostEven rate s * boostEven rate t + boostOdd rate s * boostOdd rate t := by
 41888    unfold boostEven boostOdd
 41889    rw [show -rate*(s+t) = -rate*s + -rate*t by ring,
 41890      show rate*(s+t) = rate*s + rate*t by ring, Real.exp_add, Real.exp_add]
 41891    ring
 41892  
 41893  theorem boost_odd_add (rate s t : ℝ) :
 41894      boostOdd rate (s+t) =
 41895        boostEven rate s * boostOdd rate t + boostOdd rate s * boostEven rate t := by
 41896    unfold boostEven boostOdd
 41897    rw [show -rate*(s+t) = -rate*s + -rate*t by ring,
 41898      show rate*(s+t) = rate*s + rate*t by ring, Real.exp_add, Real.exp_add]
 41899    ring
 41900  
 41901  theorem boost_even_hasDerivAt (rate s : ℝ) :
 41902      HasDerivAt (boostEven rate) (-rate * boostOdd rate s) s := by
 41903    have hm := ((hasDerivAt_id s).const_mul (-rate)).exp
 41904    have hp := ((hasDerivAt_id s).const_mul rate).exp
 41905    have h := (hm.add hp).div_const 2
 41906    convert h using 1
 41907    all_goals first | rfl | (dsimp [boostEven, boostOdd]; ring)
 41908  
 41909  theorem boost_odd_hasDerivAt (rate s : ℝ) :
 41910      HasDerivAt (boostOdd rate) (-rate * boostEven rate s) s := by
 41911    have hm := ((hasDerivAt_id s).const_mul (-rate)).exp
 41912    have hp := ((hasDerivAt_id s).const_mul rate).exp
 41913    have h := (hm.sub hp).div_const 2
 41914    convert h using 1
 41915    all_goals first | rfl | (dsimp [boostEven, boostOdd]; ring)
 41916  
 41917  theorem boost_field_smooth (rate : ℝ) :
 41918      SmoothVectorOn Set.univ (boostField rate) := by
 41919    intro i
 41920    fin_cases i <;> dsimp [boostField] <;> fun_prop
 41921  
 41922  theorem boost_field_origin (rate : ℝ) : boostField rate 0 = 0 := by
 41923    ext i
 41924    fin_cases i <;> simp [boostField]
 41925  
 41926  theorem boost_field_central (rate t : ℝ) :
 41927      boostField rate (centralNullCurve t) = (-rate*t) • centralNullDirection := by
 41928    ext i
 41929    fin_cases i <;>
 41930      simp [boostField, centralNullCurve, centralNullDirection] <;> ring
 41931  
 41932  theorem boost_field_future_central (rate t : ℝ) (hrate : 0 < rate) (ht : t < 0) :
 41933      0 < boostField rate (centralNullCurve t) 0 := by
 41934    rw [boost_field_central]
 41935    change 0 < (-rate*t) * (1/2 : ℝ)
 41936    nlinarith [mul_pos hrate (neg_pos.mpr ht)]
 41937  
 41938  theorem boost_field_frequency (rate : ℝ) (x : Coordinate4) :
 41939      dotProduct waveCovector (boostField rate x) = -rate * opticalPhaseCoordinate x := by
 41940    norm_num [dotProduct, Fin.sum_univ_four, waveCovector, boostField,
 41941      opticalPhaseCoordinate, Matrix.cons_val_two, Matrix.cons_val_three]
 41942    ring
 41943  
 41944  theorem boost_field_as_linear (rate : ℝ) :
 41945      boostField rate = (boostMatrixAction (boostGenerator rate) : Coordinate4 → Coordinate4) := by
 41946    funext x
 41947    rw [boost_matrix_action_apply]
 41948    ext i
 41949    fin_cases i <;>
 41950      simp [boostField, boostGenerator, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
 41951  
 41952  theorem boost_field_hasFDerivAt (rate : ℝ) (x : Coordinate4) :
 41953      HasFDerivAt (boostField rate) (boostMatrixAction (boostGenerator rate)) x := by
 41954    rw [boost_field_as_linear]
 41955    exact (boostMatrixAction (boostGenerator rate)).hasFDerivAt
 41956  
 41957  theorem boost_field_partial (rate : ℝ) (x : Coordinate4) (i : Fin 4) :
 41958      vectorPartial (boostField rate) x i = (fun j => boostGenerator rate j i) := by
 41959    ext j
 41960    have h := hasFDerivAt_pi'.mp (boost_field_hasFDerivAt rate x) j
 41961    change fderiv ℝ (fun y : Coordinate4 => boostField rate y j) x (Pi.single i 1) =
 41962      boostGenerator rate j i
 41963    rw [h.fderiv]
 41964    change (boostMatrixAction (boostGenerator rate) (Pi.single i 1)) j =
 41965      boostGenerator rate j i
 41966    rw [boost_matrix_action_apply, Matrix.mulVec_single_one]
 41967    rfl
 41968  
 41969  theorem boost_matrix_zero (rate : ℝ) : boostMatrix rate 0 = 1 := by
 41970    ext i j
 41971    fin_cases i <;> fin_cases j <;>
 41972      norm_num [boostMatrix, boostEven, boostOdd, Matrix.one_apply]
 41973  
 41974  theorem boost_matrix_add (rate s t : ℝ) :
 41975      boostMatrix rate (s+t) = boostMatrix rate s * boostMatrix rate t := by
 41976    ext i j
 41977    fin_cases i <;> fin_cases j <;>
 41978      norm_num [boostMatrix, Matrix.mul_apply, Fin.sum_univ_four,
 41979        boost_even_add, boost_odd_add, Matrix.cons_val_two, Matrix.cons_val_three] <;> ring
 41980  
 41981  theorem boost_matrix_mul_neg (rate s : ℝ) :
 41982      boostMatrix rate s * boostMatrix rate (-s) = 1 := by
 41983    rw [← boost_matrix_add, add_neg_cancel, boost_matrix_zero]
 41984  
 41985  theorem boost_matrix_neg_mul (rate s : ℝ) :
 41986      boostMatrix rate (-s) * boostMatrix rate s = 1 := by
 41987    rw [← boost_matrix_add, neg_add_cancel, boost_matrix_zero]
 41988  
 41989  theorem boost_matrix_hasDerivAt (rate s : ℝ) :
 41990      HasDerivAt (boostMatrix rate) (boostGenerator rate * boostMatrix rate s) s := by
 41991    apply hasDerivAt_pi.2
 41992    intro i
 41993    apply hasDerivAt_pi.2
 41994    intro j
 41995    fin_cases i <;> fin_cases j <;>
 41996      norm_num [boostMatrix, boostGenerator, Matrix.mul_apply, Fin.sum_univ_four,
 41997        Matrix.cons_val_two, Matrix.cons_val_three] <;>
 41998      first
 41999      | simpa only [neg_mul] using boost_even_hasDerivAt rate s
 42000      | simpa only [neg_mul] using boost_odd_hasDerivAt rate s
 42001      | exact hasDerivAt_const s (0 : ℝ)
 42002      | exact hasDerivAt_const s (1 : ℝ)
 42003  
 42004  theorem boost_matrix_hasDerivAt_zero (rate : ℝ) :
 42005      HasDerivAt (boostMatrix rate) (boostGenerator rate) 0 := by
 42006    simpa only [boost_matrix_zero, mul_one] using boost_matrix_hasDerivAt rate 0
 42007  
 42008  theorem boost_flow_coordinates (rate s : ℝ) (x : Coordinate4) :
 42009      boostFlow rate s x =
 42010        ![boostEven rate s * x 0 + boostOdd rate s * x 3,
 42011          x 1, x 2, boostOdd rate s * x 0 + boostEven rate s * x 3] := by
 42012    ext i
 42013    fin_cases i <;> simp [boostFlow, boostMatrix, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
 42014  
 42015  theorem boost_flow_zero (rate : ℝ) (x : Coordinate4) : boostFlow rate 0 x = x := by
 42016    simp [boostFlow, boost_matrix_zero]
 42017  
 42018  theorem boost_flow_add (rate s t : ℝ) (x : Coordinate4) :
 42019      boostFlow rate (s+t) x = boostFlow rate s (boostFlow rate t x) := by
 42020    unfold boostFlow
 42021    rw [boost_matrix_add, Matrix.mulVec_mulVec]
 42022  
 42023  theorem boost_flow_neg_left (rate s : ℝ) (x : Coordinate4) :
 42024      boostFlow rate (-s) (boostFlow rate s x) = x := by
 42025    rw [← boost_flow_add, neg_add_cancel, boost_flow_zero]
 42026  
 42027  theorem boost_flow_neg_right (rate s : ℝ) (x : Coordinate4) :
 42028      boostFlow rate s (boostFlow rate (-s) x) = x := by
 42029    rw [← boost_flow_add, add_neg_cancel, boost_flow_zero]
 42030  
 42031  theorem boost_flow_hasDerivAt (rate s : ℝ) (x : Coordinate4) :
 42032      HasDerivAt (fun q => boostFlow rate q x)
 42033        (boostField rate (boostFlow rate s x)) s := by
 42034    simp only [boost_flow_coordinates]
 42035    apply hasDerivAt_pi.2
 42036    intro i
 42037    fin_cases i
 42038    · change HasDerivAt (fun q : ℝ => boostEven rate q * x 0 + boostOdd rate q * x 3)
 42039        (-rate * (boostOdd rate s * x 0 + boostEven rate s * x 3)) s
 42040      convert ((boost_even_hasDerivAt rate s).mul_const (x 0)).add
 42041        ((boost_odd_hasDerivAt rate s).mul_const (x 3)) using 1
 42042      all_goals first | rfl | ring
 42043    · change HasDerivAt (fun _ : ℝ => x 1) 0 s
 42044      exact hasDerivAt_const s _
 42045    · change HasDerivAt (fun _ : ℝ => x 2) 0 s
 42046      exact hasDerivAt_const s _
 42047    · change HasDerivAt (fun q : ℝ => boostOdd rate q * x 0 + boostEven rate q * x 3)
 42048        (-rate * (boostEven rate s * x 0 + boostOdd rate s * x 3)) s
 42049      convert ((boost_odd_hasDerivAt rate s).mul_const (x 0)).add
 42050        ((boost_even_hasDerivAt rate s).mul_const (x 3)) using 1
 42051      all_goals first | rfl | ring
 42052  
 42053  theorem boost_flow_hasFDerivAt (rate s : ℝ) (x : Coordinate4) :
 42054      HasFDerivAt (boostFlow rate s) (boostMatrixAction (boostMatrix rate s)) x := by
 42055    have he : boostFlow rate s =
 42056        (boostMatrixAction (boostMatrix rate s) : Coordinate4 → Coordinate4) := by
 42057      funext y
 42058      exact (boost_matrix_action_apply (boostMatrix rate s) y).symm
 42059    rw [he]
 42060    exact (boostMatrixAction (boostMatrix rate s)).hasFDerivAt
 42061  
 42062  /-- The spatial Jacobian is certified independently of the time derivative. -/
 42063  theorem boost_flow_fderiv (rate s : ℝ) (x : Coordinate4) :
 42064      fderiv ℝ (boostFlow rate s) x = boostMatrixAction (boostMatrix rate s) :=
 42065    (boost_flow_hasFDerivAt rate s x).fderiv
 42066  
 42067  theorem boost_flow_one (rate s : ℝ) (x : Coordinate4) :
 42068      boostFlow rate s x 1 = x 1 := by
 42069    rw [boost_flow_coordinates]
 42070    rfl
 42071  
 42072  theorem boost_flow_two (rate s : ℝ) (x : Coordinate4) :
 42073      boostFlow rate s x 2 = x 2 := by
 42074    rw [boost_flow_coordinates]
 42075    rfl
 42076  
 42077  theorem boost_phase_coordinate (rate s : ℝ) (x : Coordinate4) :
 42078      opticalPhaseCoordinate (boostFlow rate s x) =
 42079        Real.exp (-rate*s) * opticalPhaseCoordinate x := by
 42080    rw [boost_flow_coordinates]
 42081    dsimp [opticalPhaseCoordinate, boostEven, boostOdd]
 42082    ring
 42083  
 42084  theorem boost_flow_central (rate s t : ℝ) :
 42085      boostFlow rate s (centralNullCurve t) =
 42086        centralNullCurve (Real.exp (-rate*s)*t) := by
 42087    rw [boost_flow_coordinates]
 42088    ext i
 42089    fin_cases i <;>
 42090      simp [centralNullCurve, centralNullDirection, boostEven, boostOdd] <;> ring
 42091  
 42092  theorem boost_matrix_covector (rate s : ℝ) :
 42093      (boostMatrix rate s)ᵀ.mulVec waveCovector =
 42094        Real.exp (-rate*s) • waveCovector := by
 42095    ext i
 42096    fin_cases i <;>
 42097      simp [boostMatrix, boostEven, boostOdd, waveCovector, Matrix.transpose_apply,
 42098        Matrix.mulVec, dotProduct, Fin.sum_univ_four] <;> ring
 42099  
 42100  /-- Exact preservation of the flat metric; no claim of exact plane-wave symmetry. -/
 42101  theorem boost_matrix_flat_preserving (rate s : ℝ) :
 42102      (boostMatrix rate s)ᵀ * eta4 * boostMatrix rate s = eta4 := by
 42103    have h := boost_coeff_hyperbolic rate s
 42104    ext i j
 42105    simp only [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_four]
 42106    fin_cases i <;> fin_cases j <;>
 42107      norm_num [boostMatrix, eta4, Matrix.diagonal_apply, Matrix.cons_val_two,
 42108        Matrix.cons_val_three, Fin.ext_iff] <;> nlinarith [h]
 42109  
 42110  theorem boost_field_rate_zero (x : Coordinate4) : boostField 0 x = 0 := by
 42111    ext i
 42112    fin_cases i <;> simp [boostField]
 42113  
 42114  theorem boost_matrix_rate_zero (s : ℝ) : boostMatrix 0 s = 1 := by
 42115    ext i j
 42116    fin_cases i <;> fin_cases j <;>
 42117      norm_num [boostMatrix, boostEven, boostOdd, Matrix.one_apply]
 42118  
 42119  theorem boost_flow_rate_zero (s : ℝ) (x : Coordinate4) : boostFlow 0 s x = x := by
 42120    simp [boostFlow, boost_matrix_rate_zero]
 42121  
 42122  #print axioms boostField
 42123  #print axioms boostGenerator
 42124  #print axioms boostEven
 42125  #print axioms boostOdd
 42126  #print axioms boostMatrix
 42127  #print axioms boostFlow
 42128  #print axioms boostMatrixAction
 42129  #print axioms boost_matrix_action_apply
 42130  #print axioms boost_even_add_odd
 42131  #print axioms boost_even_sub_odd
 42132  #print axioms boost_exponential_product
 42133  #print axioms boost_coeff_hyperbolic
 42134  #print axioms boost_even_add
 42135  #print axioms boost_odd_add
 42136  #print axioms boost_even_hasDerivAt
 42137  #print axioms boost_odd_hasDerivAt
 42138  #print axioms boost_field_smooth
 42139  #print axioms boost_field_origin
 42140  #print axioms boost_field_central
 42141  #print axioms boost_field_future_central
 42142  #print axioms boost_field_frequency
 42143  #print axioms boost_field_as_linear
 42144  #print axioms boost_field_hasFDerivAt
 42145  #print axioms boost_field_partial
 42146  #print axioms boost_matrix_zero
 42147  #print axioms boost_matrix_add
 42148  #print axioms boost_matrix_mul_neg
 42149  #print axioms boost_matrix_neg_mul
 42150  #print axioms boost_matrix_hasDerivAt
 42151  #print axioms boost_matrix_hasDerivAt_zero
 42152  #print axioms boost_flow_coordinates
 42153  #print axioms boost_flow_zero
 42154  #print axioms boost_flow_add
 42155  #print axioms boost_flow_neg_left
 42156  #print axioms boost_flow_neg_right
 42157  #print axioms boost_flow_hasDerivAt
 42158  #print axioms boost_flow_hasFDerivAt
 42159  #print axioms boost_flow_fderiv
 42160  #print axioms boost_flow_one
 42161  #print axioms boost_flow_two
 42162  #print axioms boost_phase_coordinate
 42163  #print axioms boost_flow_central
 42164  #print axioms boost_matrix_covector
 42165  #print axioms boost_matrix_flat_preserving
 42166  #print axioms boost_field_rate_zero
 42167  #print axioms boost_matrix_rate_zero
 42168  #print axioms boost_flow_rate_zero
 42169  
 42170  end
 42171  end ChatgptAudit.Boost044
 42172  ''',
 42173      "TGLExt/BoostMetricPullback.lean":
 42174  r'''-- ---------------------------------------------------------------------
 42175  -- PEDRA DA BANCADA CHATGPT — ENTREGA_044 (06/09/2026), transposta em 06/09/2026
 42176  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 42177  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 42178  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 42179  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 42180  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 42181  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 42182  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 42183  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 42184  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 42185  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 42186  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 42187  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 42188  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 42189  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 42190  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 42191  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 42192  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 42193  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 42194  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 42195  -- ---------------------------------------------------------------------
 42196  import TGLExt.ApproximateBoostFlow
 42197  
 42198  set_option autoImplicit false
 42199  set_option maxHeartbeats 12000000
 42200  set_option maxRecDepth 4096
 42201  
 42202  namespace ChatgptAudit.Boost044
 42203  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Wave029
 42204    ChatgptAudit.Optical036 ChatgptAudit.Optical043
 42205  open scoped Topology ContDiff Matrix.Norms.Elementwise
 42206  noncomputable section
 42207  
 42208  /-- Pullback by the actual linear boost flow and its certified spatial Jacobian. -/
 42209  def boostMetricPullback (a c rate s : ℝ) (x : Coordinate4) : Tensor4 :=
 42210    (boostMatrix rate s)ᵀ *
 42211      frameMetricField (waveSolder a c) (boostFlow rate s x) * boostMatrix rate s
 42212  
 42213  /-- The coordinate Lie derivative uses the actual scalar and vector partial derivatives. -/
 42214  def coordinateMetricLie (g : TensorField4) (V : VectorField4) : TensorField4 :=
 42215    fun x i j =>
 42216      scalarAlong V (fun y => g y i j) x +
 42217      (∑ k, g x k j * vectorPartial V x i k) +
 42218      ∑ k, g x i k * vectorPartial V x j k
 42219  
 42220  theorem boost_wave_profile (a c rate s : ℝ) (x : Coordinate4) :
 42221      waveProfile a c (boostFlow rate s x)=waveProfile a c x := by
 42222    simp only [waveProfile,boost_flow_one,boost_flow_two]
 42223  
 42224  theorem boost_wave_covector_pullback (rate s : ℝ) :
 42225      (boostMatrix rate s)ᵀ * Matrix.vecMulVec waveCovector waveCovector *
 42226        boostMatrix rate s =
 42227        Real.exp (-2*rate*s) • Matrix.vecMulVec waveCovector waveCovector := by
 42228    have hv : waveCovector ᵥ* boostMatrix rate s =
 42229        Real.exp (-rate*s) • waveCovector := by
 42230      calc
 42231        waveCovector ᵥ* boostMatrix rate s =
 42232            (boostMatrix rate s)ᵀ *ᵥ waveCovector := by
 42233          simpa only [Matrix.transpose_transpose] using
 42234            (Matrix.vecMul_transpose (boostMatrix rate s)ᵀ waveCovector)
 42235        _ = _ := boost_matrix_covector rate s
 42236    rw [Matrix.mul_vecMulVec,Matrix.vecMulVec_mul,boost_matrix_covector,hv]
 42237    have he : Real.exp (-rate*s)*Real.exp (-rate*s)=Real.exp (-2*rate*s) := by
 42238      rw [← Real.exp_add]
 42239      congr 1
 42240      ring
 42241    ext i j
 42242    simp only [Matrix.vecMulVec_apply,Pi.smul_apply,smul_eq_mul]
 42243    calc
 42244      (Real.exp (-rate*s)*waveCovector i)*(Real.exp (-rate*s)*waveCovector j) =
 42245          (Real.exp (-rate*s)*Real.exp (-rate*s))*(waveCovector i*waveCovector j) := by ring
 42246      _ = Real.exp (-2*rate*s)*(waveCovector i*waveCovector j) := by rw [he]
 42247  
 42248  /-- Exact pullback identity for arbitrary real profile coefficients. -/
 42249  theorem boost_metric_pullback_formula (a c rate s : ℝ) (x : Coordinate4) :
 42250      boostMetricPullback a c rate s x =
 42251        frameMetricField (waveSolder a c) x +
 42252          ((Real.exp (-2*rate*s)-1)*waveProfile a c x) •
 42253            Matrix.vecMulVec waveCovector waveCovector := by
 42254    rw [boostMetricPullback,wave_metric_formula,boost_wave_profile,mul_add,add_mul,
 42255      Matrix.mul_smul,Matrix.smul_mul,boost_matrix_flat_preserving,
 42256      boost_wave_covector_pullback,wave_metric_formula]
 42257    ext i j
 42258    simp only [Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
 42259    ring
 42260  
 42261  theorem boost_metric_scalar_along (a c rate : ℝ) (x : Coordinate4) (i j : Fin 4) :
 42262      scalarAlong (boostField rate)
 42263        (fun y => frameMetricField (waveSolder a c) y i j) x=0 := by
 42264    change (∑ k, boostField rate x k *
 42265      tensorFieldJet (frameMetricField (waveSolder a c)) x k i j)=0
 42266    simp only [Fin.sum_univ_four,wave_metric_jet]
 42267    norm_num [boostField,waveTransverse,Matrix.smul_apply,
 42268      Matrix.cons_val_two,Matrix.cons_val_three]
 42269  
 42270  /-- The Lie defect is computed from derivatives, independently of its pullback description. -/
 42271  theorem boost_metric_lie_formula (a c rate : ℝ) (x : Coordinate4) :
 42272      coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate) x =
 42273        (-2*rate*waveProfile a c x) • Matrix.vecMulVec waveCovector waveCovector := by
 42274    ext i j
 42275    unfold coordinateMetricLie
 42276    rw [boost_metric_scalar_along,zero_add]
 42277    simp only [boost_field_partial,wave_metric_formula,Fin.sum_univ_four]
 42278    fin_cases i <;> fin_cases j <;>
 42279      norm_num [boostGenerator,eta4,waveCovector,Matrix.vecMulVec,
 42280        Matrix.diagonal_apply,Matrix.cons_val_two,Matrix.cons_val_three,Fin.ext_iff]
 42281    all_goals ring
 42282  
 42283  /-- Differentiating the actual pullback at zero gives the coordinate Lie derivative. -/
 42284  theorem boost_metric_pullback_derivative_zero (a c rate : ℝ) (x : Coordinate4) :
 42285      HasMatrixDerivAt (fun s => boostMetricPullback a c rate s x)
 42286        (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate) x) 0 := by
 42287    intro i j
 42288    have he : HasDerivAt (fun s : ℝ => Real.exp (-2*rate*s)) (-2*rate) 0 := by
 42289      simpa using ((hasDerivAt_id (0:ℝ)).const_mul (-2*rate)).exp
 42290    have hd := ((he.sub_const 1).mul_const
 42291      (waveProfile a c x*Matrix.vecMulVec waveCovector waveCovector i j)).const_add
 42292        (frameMetricField (waveSolder a c) x i j)
 42293    have hf : (fun s => boostMetricPullback a c rate s x i j) =
 42294        (fun s => frameMetricField (waveSolder a c) x i j +
 42295          (Real.exp (-2*rate*s)-1)*
 42296            (waveProfile a c x*Matrix.vecMulVec waveCovector waveCovector i j)) := by
 42297      funext s
 42298      rw [boost_metric_pullback_formula]
 42299      simp only [Matrix.add_apply,Matrix.smul_apply,smul_eq_mul]
 42300      ring
 42301    rw [hf,boost_metric_lie_formula]
 42302    apply hd.congr_deriv
 42303    simp only [Matrix.smul_apply,smul_eq_mul]
 42304    ring
 42305  
 42306  #print axioms boostMetricPullback
 42307  #print axioms coordinateMetricLie
 42308  #print axioms boost_wave_profile
 42309  #print axioms boost_wave_covector_pullback
 42310  #print axioms boost_metric_pullback_formula
 42311  #print axioms boost_metric_scalar_along
 42312  #print axioms boost_metric_lie_formula
 42313  #print axioms boost_metric_pullback_derivative_zero
 42314  end
 42315  end ChatgptAudit.Boost044
 42316  ''',
 42317      "TGLExt/BoostMetricJets.lean":
 42318  r'''-- ---------------------------------------------------------------------
 42319  -- PEDRA DA BANCADA CHATGPT — ENTREGA_044 (06/09/2026), transposta em 06/09/2026
 42320  -- Lote 044..045 (ORDEM_008 cumprida). 044: BOOST APROXIMADO e orientacao do calor — o peso -kappa t realizado
 42321  --   por um campo de boost chi = -kappa u d_u + kappa v d_v e seu fluxo (grupo, inversa, jacobiano); pullback da
 42322  --   metrica e defeito de Lie -2kappa(aX^2+cY^2)du^2 (zera com o 1o jato na central); controle negativo: nao e
 42323  --   Killing em aberto se kappa != 0 e (a,c) != 0; T(chi,d) = -kappa t T(d,d); Q_boost = opticalHeat041 globalmente,
 42324  --   = opticalScreenHeat043 como germe; orientacao do passado certificada (calor e area invertem sinal juntos).
 42325  --   045 (resposta a ORDEM_010): swapHorizon P p hp i j — troca de sitios no perfil estacionario e um TowerHorizon
 42326  --   por prova (unitario, normaliza M, preserva omega); permutacoes finitas com lei de grupo e covariancia das
 42327  --   esperancas estacionaria/tracial (horizontes algebricos; identificacao fisica OPEN); shift unilateral NAO
 42328  --   construido; aperiodico OPEN (rota Cesaro nomeada); StateClock: classe cinematica (origem, derivada 1, jato) —
 42329  --   DICOTOMIA: para todo relogio comum g alguma tela falha (duas telas sigma = 0, r/4, mesmo estado e Ricci:
 42330  --   diferenca dos residuos/t^4 -> +eta r^2/96), cada tela isolada admite relogio que cancela a 4a ordem;
 42331  --   area: covariancia por horizontes NAO fixa a normalizacao (h e alpha h ambos invariantes; area x alpha).
 42332  --   Estatuto [REAL / DERIVED / INPUT / OPEN]: familia, carta e kappa sao INPUT; kappa/(2pi) e normalizacao
 42333  --   herdada (sem Unruh/KMS); H3 fisico, lei finita geral, ponte regiao-algebra, shift e aperiodico OPEN.
 42334  -- Auditoria da gerencia (sessao d554e796, 06/09/2026): hashes 10/10 + 8/8; 2/2 auditores exit 0;
 42335  --   recompilacao INDEPENDENTE 8/8, axiomas no trio; guarda de colisao; enunciados lidos.
 42336  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3, sem efeito). As fontes v329 (gerencia) NAO sao
 42337  --   reincorporadas: a bancada as recompilou como dependencia, sem novidade contada.
 42338  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 42339  -- ---------------------------------------------------------------------
 42340  import TGLExt.BoostMetricPullback
 42341  
 42342  set_option autoImplicit false
 42343  set_option maxHeartbeats 12000000
 42344  set_option maxRecDepth 4096
 42345  
 42346  namespace ChatgptAudit.Boost044
 42347  open Matrix Filter Set TGLExt ChatgptAudit ChatgptAudit.Wave029
 42348    ChatgptAudit.Optical036 ChatgptAudit.Optical043
 42349  open scoped Topology ContDiff Matrix.Norms.Elementwise
 42350  noncomputable section
 42351  
 42352  theorem scalar_fixed_tensor_jet (f : Coordinate4 → ℝ) (K : Tensor4)
 42353      (x : Coordinate4) (hf : DifferentiableAt ℝ f x) (d : Fin 4) :
 42354      tensorFieldJet (fun y => f y • K) x d=coordinatePartial f x d • K := by
 42355    ext i j
 42356    change coordinatePartial (fun y => f y*K i j) x d=coordinatePartial f x d*K i j
 42357    rw [coordinatePartial_mul f (fun _ => K i j) x hf (differentiableAt_const _) d]
 42358    simp [coordinatePartial]
 42359  
 42360  /-- The complete first spatial jet of the coordinate Lie derivative. -/
 42361  theorem boost_metric_lie_first (a c rate : ℝ) (x : Coordinate4) (d : Fin 4) :
 42362      tensorFieldJet
 42363        (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) x d =
 42364        (-4*rate*waveTransverse a c x d) • Matrix.vecMulVec waveCovector waveCovector := by
 42365    have he : coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate) =
 42366        (fun y => waveProfile a c y •
 42367          ((-2*rate) • Matrix.vecMulVec waveCovector waveCovector)) := by
 42368      funext y
 42369      rw [boost_metric_lie_formula]
 42370      ext i j
 42371      simp only [Matrix.smul_apply,smul_eq_mul]
 42372      ring
 42373    have hf : DifferentiableAt ℝ (waveProfile a c) x :=
 42374      (wave_profile_smooth a c).differentiable (by simp) x
 42375    rw [he,scalar_fixed_tensor_jet _ _ x hf d,wave_profile_partial]
 42376    ext i j
 42377    fin_cases d <;>
 42378      norm_num [waveTransverse,Pi.single_apply,Matrix.smul_apply,
 42379        Matrix.cons_val_two,Matrix.cons_val_three,Fin.ext_iff]
 42380    all_goals ring
 42381  
 42382  /-- The complete second spatial jet; this is an ordinary derivative of the first jet. -/
 42383  theorem boost_metric_lie_second (a c rate : ℝ) (x : Coordinate4) (d e : Fin 4) :
 42384      tensorFieldJet
 42385        (fun y => tensorFieldJet
 42386          (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) y d) x e =
 42387        (-4*rate*(if e=d then (if d=1 then a else if d=2 then c else 0) else 0)) •
 42388          Matrix.vecMulVec waveCovector waveCovector := by
 42389    have he : (fun y => tensorFieldJet
 42390        (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) y d) =
 42391        (fun y => waveTransverse a c y d •
 42392          ((-4*rate) • Matrix.vecMulVec waveCovector waveCovector)) := by
 42393      funext y
 42394      rw [boost_metric_lie_first]
 42395      ext i j
 42396      simp only [Matrix.smul_apply,smul_eq_mul]
 42397      ring
 42398    have hf : DifferentiableAt ℝ (fun y => waveTransverse a c y d) x := by
 42399      fin_cases d <;> dsimp [waveTransverse] <;> fun_prop
 42400    rw [he,scalar_fixed_tensor_jet _ _ x hf e,wave_transverse_partial]
 42401    ext i j
 42402    simp only [Matrix.smul_apply,smul_eq_mul]
 42403    ring
 42404  
 42405  theorem boost_metric_lie_second_one (a c rate : ℝ) (x : Coordinate4) :
 42406      tensorFieldJet
 42407        (fun y => tensorFieldJet
 42408          (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) y 1) x 1 =
 42409        (-4*rate*a) • Matrix.vecMulVec waveCovector waveCovector := by
 42410    simpa using boost_metric_lie_second a c rate x 1 1
 42411  
 42412  theorem boost_metric_lie_second_two (a c rate : ℝ) (x : Coordinate4) :
 42413      tensorFieldJet
 42414        (fun y => tensorFieldJet
 42415          (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)) y 2) x 2 =
 42416        (-4*rate*c) • Matrix.vecMulVec waveCovector waveCovector := by
 42417    have h := boost_metric_lie_second a c rate x 2 2
 42418    norm_num [Fin.ext_iff] at h
 42419    simpa only [neg_mul,neg_smul] using h
 42420  
 42421  theorem boost_metric_lie_central (a c rate t : ℝ) :
 42422      coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate)
 42423        (centralNullCurve t)=0 := by
 42424    rw [boost_metric_lie_formula]
 42425    simp [waveProfile,centralNullCurve,centralNullDirection]
 42426  
 42427  theorem boost_metric_lie_first_central (a c rate t : ℝ) (d : Fin 4) :
 42428      tensorFieldJet
 42429        (coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField rate))
 42430        (centralNullCurve t) d=0 := by
 42431    rw [boost_metric_lie_first]
 42432    fin_cases d <;> simp [waveTransverse,centralNullCurve,centralNullDirection]
 42433  
 42434  theorem boost_metric_pullback_central (a c rate s t : ℝ) :
 42435      boostMetricPullback a c rate s (centralNullCurve t)=
 42436        frameMetricField (waveSolder a c) (centralNullCurve t) := by
 42437    rw [boost_metric_pullback_formula]
 42438    simp [waveProfile,centralNullCurve,centralNullDirection]
 42439  
 42440  theorem boost_metric_lie_zero_rate (a c : ℝ) (x : Coordinate4) :
 42441      coordinateMetricLie (frameMetricField (waveSolder a c)) (boostField 0) x=0 := by
 42442    rw [boost_metric_lie_formula]
 42443    simp
 42444  
 42445  theorem boost_metric_lie_flat (rate : ℝ) (x : Coordinate4) :
 42446      coordinateMetricLie (frameMetricField (waveSolder 0 0)) (boostField rate) x=0 := by
 42447    rw [boost_metric_lie_formula]
 42448    simp [waveProfile]
 42449  
 42450  theorem boost_metric_pullback_zero_rate (a c s : ℝ) (x : Coordinate4) :
 42451      boostMetricPullback a c 0 s x=frameMetricField (waveSolder a c) x := by
 42452    rw [boost_metric_pullback_formula]
 42453    simp
 42454  
 42455  theorem boost_metric_pullback_flat (rate s : ℝ) (x : Coordinate4) :
 42456      boostMetricPullback 0 0 rate s x=frameMetricField (waveSolder 0 0) x := by
 42457    rw [boost_metric_pullback_formula]
 42458    simp [waveProfile]
 42459  
 42460  /-- This specified boost field is not exactly Killing on any open neighborhood of zero.
 42461  The conclusion neither excludes other Killing fields nor asserts an obstruction to
 42462  an approximate local boost, a KMS state, or any thermodynamic identification. -/
 42463  theorem boost_not_killing_near_origin (a c rate : ℝ)
 42464      (hRate : rate≠0) (hac : a≠0 ∨ c≠0)
 42465      (U : Set Coordinate4) (hU : IsOpen U) (h0 : (0:Coordinate4)∈U) :
 42466      ¬ (∀ x∈U, coordinateMetricLie
 42467        (frameMetricField (waveSolder a c)) (boostField rate) x=0) := by
 42468    intro hK
 42469    have hJ (d : Fin 4) : Set.EqOn
 42470        (fun x => tensorFieldJet
````
