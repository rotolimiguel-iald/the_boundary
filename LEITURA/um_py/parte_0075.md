<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 75 de 542 · reading edition, part 75 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 99.042 a 100.555 do um.py; bytes [5971191, 6040558) da fonte (o original exato desta faixa: `curl -L -r 5971191-6040557 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0074.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0076.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0075.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 99042        rw [towerPi_coe, Completion.norm_coe, Completion.norm_coe]
 99043        exact lmulPre_proj_le hst hid v
 99044  
 99045  /-- [KERNEL] ★★ π(marca) é contração. -/
 99046  theorem towerPi_qMark_le (N : ℕ) (ξ : TowerHilbert P) :
 99047      ‖towerPi P (qMark N) ξ‖ ≤ ‖ξ‖ :=
 99048    towerPi_proj_le (qMark_star N) (qMark_mul_self N) ξ
 99049  
 99050  /-! ## E — a fatorização exata nos vetores da torre -/
 99051  
 99052  /-- [KERNEL] ★★ A FATORIZAÇÃO EXATA: assim que o sítio marcado (N+1) passa
 99053      dos andares de u e v, ⟨u, π(q_N) v⟩ = μ_{N+1}·⟨u,v⟩ EXATAMENTE — o
 99054      estado-produto não mistura sítios. -/
 99055  theorem inner_qMark_exact {A B N : ℕ} (hA : A ≤ N) (hB : B ≤ N)
 99056      (a : Matrix (chainIdx A) (chainIdx A) ℂ)
 99057      (b : Matrix (chainIdx B) (chainIdx B) ℂ) :
 99058      (inner ℂ ((tof P A a : TowerPre P) : TowerHilbert P)
 99059        (towerPi P (qMark N) ((tof P B b : TowerPre P) : TowerHilbert P)) : ℂ)
 99060      = ((P.w (N + 1) : ℝ) : ℂ)
 99061        * inner ℂ ((tof P A a : TowerPre P) : TowerHilbert P)
 99062            ((tof P B b : TowerPre P) : TowerHilbert P) := by
 99063    have hA1 : A ≤ N + 1 := hA.trans (Nat.le_succ N)
 99064    have hB1 : B ≤ N + 1 := hB.trans (Nat.le_succ N)
 99065    rw [towerPi_coe, Completion.inner_coe, Completion.inner_coe]
 99066    rw [show (inner ℂ (tof P A a) (lmulPre P (qMark N) (tof P B b)) : ℂ)
 99067        = innerPre P (tof P A a) (lmulPre P (qMark N) (tof P B b)) from rfl]
 99068    rw [show (inner ℂ (tof P A a) (tof P B b) : ℂ)
 99069        = innerPre P (tof P A a) (tof P B b) from rfl]
 99070    rw [lmulPre_tof_at (le_refl (N + 1)) hB1, tPush_self,
 99071      innerPre_tof_at hA1 (le_refl (N + 1)), tPush_self,
 99072      innerPre_tof_at hA hB]
 99073    rw [tPush_succ hA hA1, tPush_succ hB hB1]
 99074    set ta := tPush hA a with hta
 99075    set tb := tPush hB b with htb
 99076    unfold tInner
 99077    rw [← towerStep_star]
 99078    have hprod : towerStep taᴴ * (qMark N * towerStep tb)
 99079        = (taᴴ * tb) ⊗ₖ Matrix.single 0 0 1 := by
 99080      unfold towerStep qMark
 99081      simp only [← Matrix.mul_kronecker_mul, one_mul, mul_one]
 99082    rw [hprod, tState_kron_split]
 99083    rw [Finset.sum_eq_single (0 : Fin 2)]
 99084    · rw [Matrix.single_apply_same, mul_one]
 99085      rw [show ((siteW (P.w (N + 1)) 0 : ℝ) : ℂ) = ((P.w (N + 1) : ℝ) : ℂ)
 99086        from rfl]
 99087      ring
 99088    · intro s _ hs
 99089      rw [Matrix.single_apply_of_ne _ _ _ _ _ (fun h => hs h.1.symm), mul_zero]
 99090    · intro h
 99091      exact absurd (Finset.mem_univ (0 : Fin 2)) h
 99092  
 99093  /-! ## F — a convergência WOT das marcas -/
 99094  
 99095  /-- [KERNEL] ★★★ AS MARCAS CONVERGEM WOT A μ·1: para qualquer trilha
 99096      estritamente crescente de sítios de peso constante μ, e QUAISQUER
 99097      ξ, η ∈ H_φ, ⟨ξ, π(q_{s k}) η⟩ → μ·⟨ξ,η⟩ — exatidão na torre densa
 99098      + contração uniforme. O limite fraco vive; o forte não existe. -/
 99099  theorem qMark_wot (P : SiteProfile) (μ : ℝ) (s : ℕ → ℕ) (hs : StrictMono s)
 99100      (hw : ∀ k, P.w (s k + 1) = μ) (ξ η : TowerHilbert P) :
 99101      Tendsto (fun k => (inner ℂ ξ (towerPi P (qMark (s k)) η) : ℂ)) atTop
 99102        (nhds (((μ : ℝ) : ℂ) * inner ℂ ξ η)) := by
 99103    have hμ0 : 0 < μ := by rw [← hw 0]; exact P.pos _
 99104    have hμ1 : μ < 1 := by rw [← hw 0]; exact P.lt_one _
 99105    rw [Metric.tendsto_atTop]
 99106    intro ε hε
 99107    set D : ℝ := ‖ξ‖ + ‖η‖ + 2 with hDdef
 99108    have hD0 : (0 : ℝ) < D := by positivity
 99109    set δ : ℝ := min 1 (ε / (4 * D)) with hδdef
 99110    have hδ0 : 0 < δ := lt_min one_pos (by positivity)
 99111    have hδ1 : δ ≤ 1 := min_le_left _ _
 99112    have hδε : δ ≤ ε / (4 * D) := min_le_right _ _
 99113    obtain ⟨u, hu⟩ := (towerPre_denseRange (P := P)).exists_dist_lt ξ hδ0
 99114    obtain ⟨v, hv⟩ := (towerPre_denseRange (P := P)).exists_dist_lt η hδ0
 99115    obtain ⟨A, a, rfl⟩ := exists_tof u
 99116    obtain ⟨B, b, rfl⟩ := exists_tof v
 99117    refine ⟨max A B, fun k hk => ?_⟩
 99118    have hAk : A ≤ s k := le_trans (le_trans (le_max_left A B) hk) hs.le_apply
 99119    have hBk : B ≤ s k := le_trans (le_trans (le_max_right A B) hk) hs.le_apply
 99120    set cu : TowerHilbert P := ((tof P A a : TowerPre P) : TowerHilbert P)
 99121      with hcu
 99122    set cv : TowerHilbert P := ((tof P B b : TowerPre P) : TowerHilbert P)
 99123      with hcv
 99124    set Q : TowerHilbert P →L[ℂ] TowerHilbert P := towerPi P (qMark (s k))
 99125      with hQdef
 99126    have hQle : ∀ z, ‖Q z‖ ≤ ‖z‖ := fun z => towerPi_qMark_le (s k) z
 99127    have hex : (inner ℂ cu (Q cv) : ℂ) = ((μ : ℝ) : ℂ) * inner ℂ cu cv := by
 99128      have h := inner_qMark_exact (P := P) hAk hBk a b
 99129      rw [hw k] at h
 99130      exact h
 99131    have hu' : ‖ξ - cu‖ < δ := by rw [← dist_eq_norm]; exact hu
 99132    have hv' : ‖η - cv‖ < δ := by rw [← dist_eq_norm]; exact hv
 99133    have hcu_norm : ‖cu‖ ≤ ‖ξ‖ + 1 := by
 99134      have h1 : ‖cu‖ ≤ ‖ξ‖ + ‖ξ - cu‖ := by
 99135        have h2 := norm_sub_le ξ (ξ - cu)
 99136        simpa using h2
 99137      linarith [hu'.le, hδ1]
 99138    have hcv_norm : ‖cv‖ ≤ ‖η‖ + 1 := by
 99139      have h1 : ‖cv‖ ≤ ‖η‖ + ‖η - cv‖ := by
 99140        have h2 := norm_sub_le η (η - cv)
 99141        simpa using h2
 99142      linarith [hv'.le, hδ1]
 99143    have key : (inner ℂ ξ (Q η) : ℂ) - ((μ : ℝ) : ℂ) * inner ℂ ξ η
 99144        = inner ℂ (ξ - cu) (Q η) + inner ℂ cu (Q (η - cv))
 99145          + ((μ : ℝ) : ℂ) * inner ℂ (cu - ξ) cv
 99146          + ((μ : ℝ) : ℂ) * inner ℂ ξ (cv - η) := by
 99147      simp only [inner_sub_left, inner_sub_right, map_sub]
 99148      rw [hex]
 99149      ring
 99150    rw [dist_eq_norm, key]
 99151    have b1 : ‖(inner ℂ (ξ - cu) (Q η) : ℂ)‖ ≤ δ * ‖η‖ := by
 99152      calc ‖(inner ℂ (ξ - cu) (Q η) : ℂ)‖ ≤ ‖ξ - cu‖ * ‖Q η‖ :=
 99153            norm_inner_le_norm _ _
 99154        _ ≤ δ * ‖η‖ :=
 99155            mul_le_mul hu'.le (hQle η) (norm_nonneg _) hδ0.le
 99156    have b2 : ‖(inner ℂ cu (Q (η - cv)) : ℂ)‖ ≤ (‖ξ‖ + 1) * δ := by
 99157      calc ‖(inner ℂ cu (Q (η - cv)) : ℂ)‖ ≤ ‖cu‖ * ‖Q (η - cv)‖ :=
 99158            norm_inner_le_norm _ _
 99159        _ ≤ (‖ξ‖ + 1) * δ := by
 99160            apply mul_le_mul hcu_norm (le_trans (hQle _) hv'.le)
 99161              (norm_nonneg _) (by positivity)
 99162    have b3 : ‖((μ : ℝ) : ℂ) * inner ℂ (cu - ξ) cv‖ ≤ δ * (‖η‖ + 1) := by
 99163      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hμ0]
 99164      calc μ * ‖(inner ℂ (cu - ξ) cv : ℂ)‖
 99165          ≤ 1 * (‖cu - ξ‖ * ‖cv‖) := by
 99166            apply mul_le_mul hμ1.le (norm_inner_le_norm _ _)
 99167              (norm_nonneg _) zero_le_one
 99168        _ = ‖cu - ξ‖ * ‖cv‖ := one_mul _
 99169        _ ≤ δ * (‖η‖ + 1) := by
 99170            apply mul_le_mul _ hcv_norm (norm_nonneg _) hδ0.le
 99171            rw [norm_sub_rev]
 99172            exact hu'.le
 99173    have b4 : ‖((μ : ℝ) : ℂ) * inner ℂ ξ (cv - η)‖ ≤ ‖ξ‖ * δ := by
 99174      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hμ0]
 99175      calc μ * ‖(inner ℂ ξ (cv - η) : ℂ)‖
 99176          ≤ 1 * (‖ξ‖ * ‖cv - η‖) := by
 99177            apply mul_le_mul hμ1.le (norm_inner_le_norm _ _)
 99178              (norm_nonneg _) zero_le_one
 99179        _ = ‖ξ‖ * ‖cv - η‖ := one_mul _
 99180        _ ≤ ‖ξ‖ * δ := by
 99181            apply mul_le_mul_of_nonneg_left _ (norm_nonneg ξ)
 99182            rw [norm_sub_rev]
 99183            exact hv'.le
 99184    set X1 : ℂ := inner ℂ (ξ - cu) (Q η) with hX1
 99185    set X2 : ℂ := inner ℂ cu (Q (η - cv)) with hX2
 99186    set X3 : ℂ := ((μ : ℝ) : ℂ) * inner ℂ (cu - ξ) cv with hX3
 99187    set X4 : ℂ := ((μ : ℝ) : ℂ) * inner ℂ ξ (cv - η) with hX4
 99188    have habcd : ‖X1 + X2 + X3 + X4‖ ≤ ‖X1‖ + ‖X2‖ + ‖X3‖ + ‖X4‖ := by
 99189      calc ‖X1 + X2 + X3 + X4‖ ≤ ‖X1 + X2 + X3‖ + ‖X4‖ := norm_add_le _ _
 99190        _ ≤ ‖X1 + X2‖ + ‖X3‖ + ‖X4‖ := by
 99191            have h := norm_add_le (X1 + X2) X3
 99192            linarith
 99193        _ ≤ ‖X1‖ + ‖X2‖ + ‖X3‖ + ‖X4‖ := by
 99194            have h := norm_add_le X1 X2
 99195            linarith
 99196    have hδD : δ * (4 * D) ≤ ε := by
 99197      have h4D : (0 : ℝ) < 4 * D := by positivity
 99198      calc δ * (4 * D) ≤ (ε / (4 * D)) * (4 * D) := by
 99199            apply mul_le_mul_of_nonneg_right hδε (le_of_lt h4D)
 99200        _ = ε := by field_simp
 99201    have hfinal : ‖X1‖ + ‖X2‖ + ‖X3‖ + ‖X4‖ < ε := by
 99202      have hξ0 : (0 : ℝ) ≤ ‖ξ‖ := norm_nonneg _
 99203      have hη0 : (0 : ℝ) ≤ ‖η‖ := norm_nonneg _
 99204      nlinarith [b1, b2, b3, b4, hδ0, hδD]
 99205    exact lt_of_le_of_lt habcd hfinal
 99206  
 99207  /-! ## G — a meação tracial -/
 99208  
 99209  /-- [KERNEL] ★★ A MEAÇÃO: todo funcional tracial normalizado sobre o fator
 99210      divide a marca ao meio — u·u† = q e u†·u = q' forçam τ(π q) = τ(π q'),
 99211      e q + q' = 1 força a soma 1: logo τ(π q) = ½, em TODO sítio. -/
 99212  theorem tracial_halves_qMark (P : SiteProfile) (N : ℕ)
 99213      (τ : (TowerHilbert P →L[ℂ] TowerHilbert P) → ℂ)
 99214      (hadd : ∀ A B, τ (A + B) = τ A + τ B)
 99215      (hone : τ 1 = 1)
 99216      (htr : ∀ A B, A ∈ theFactorObject P → B ∈ theFactorObject P →
 99217        τ (A * B) = τ (B * A)) :
 99218      τ (towerPi P (qMark N)) = 1 / 2 := by
 99219    have hu := htr (towerPi P (uMark N)) (towerPi P ((uMark N)ᴴ))
 99220      (towerPi_mem_factor _) (towerPi_mem_factor _)
 99221    have heq : towerPi P (uMark N) * towerPi P ((uMark N)ᴴ)
 99222        = towerPi P (qMark N) := by
 99223      rw [← towerPi_mul, uMark_mul_star]
 99224    have heq' : towerPi P ((uMark N)ᴴ) * towerPi P (uMark N)
 99225        = towerPi P (qMark' N) := by
 99226      rw [← towerPi_mul, star_mul_uMark]
 99227    have hhalf : τ (towerPi P (qMark N)) = τ (towerPi P (qMark' N)) := by
 99228      rw [← heq, ← heq']
 99229      exact hu
 99230    have hsum : τ (towerPi P (qMark N)) + τ (towerPi P (qMark' N)) = 1 := by
 99231      rw [← hadd, ← towerPi_add, qMark_partition, towerPi_one, hone]
 99232    rw [← hhalf] at hsum
 99233    linear_combination hsum / 2
 99234  
 99235  /-! ## H — O ASSASSINATO -/
 99236  
 99237  /-- [KERNEL] ★★★ O ASSASSINATO DO PESO NORMAL: numa trilha de sítios de
 99238      peso constante μ ≠ ½, NENHUM funcional tracial normalizado sobre
 99239      M_TGL é WOT-sequencialmente contínuo — a meação diz ½ em todo sítio,
 99240      o limite fraco diz μ, e μ ≠ ½ recusa a coexistência. Como a
 99241      normalidade genuína implica a continuidade sequencial, NÃO EXISTE
 99242      estado tracial normal sobre o objeto completado. -/
 99243  theorem no_normal_tracial_state_seq (P : SiteProfile) (μ : ℝ) (s : ℕ → ℕ)
 99244      (hs : StrictMono s) (hw : ∀ k, P.w (s k + 1) = μ) (hμ : μ ≠ 1 / 2)
 99245      (τ : (TowerHilbert P →L[ℂ] TowerHilbert P) → ℂ)
 99246      (hadd : ∀ A B, τ (A + B) = τ A + τ B)
 99247      (hsmul : ∀ (c : ℂ) A, τ (c • A) = c * τ A)
 99248      (hone : τ 1 = 1)
 99249      (htr : ∀ A B, A ∈ theFactorObject P → B ∈ theFactorObject P →
 99250        τ (A * B) = τ (B * A))
 99251      (hnormal : SeqWOTContinuous (theFactorObject P) τ) : False := by
 99252    set Q : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P :=
 99253      fun k => towerPi P (qMark (s k)) with hQ
 99254    set Tinf : TowerHilbert P →L[ℂ] TowerHilbert P := ((μ : ℝ) : ℂ) • 1
 99255      with hT
 99256    have hTpi : towerPi P
 99257        (((μ : ℝ) : ℂ) • (1 : Matrix (chainIdx 0) (chainIdx 0) ℂ)) = Tinf := by
 99258      rw [towerPi_smul, towerPi_one, hT]
 99259    have hmem : ∀ k, Q k ∈ theFactorObject P := fun k => towerPi_mem_factor _
 99260    have hmeminf : Tinf ∈ theFactorObject P := by
 99261      rw [← hTpi]
 99262      exact towerPi_mem_factor _
 99263    have hbound : ∀ k, ‖Q k‖ ≤ 1 := by
 99264      intro k
 99265      refine ContinuousLinearMap.opNorm_le_bound _ zero_le_one (fun ξ => ?_)
 99266      rw [one_mul]
 99267      exact towerPi_qMark_le (s k) ξ
 99268    have hwot : ∀ ξ η : TowerHilbert P,
 99269        Tendsto (fun k => (inner ℂ ξ (Q k η) : ℂ)) atTop
 99270          (nhds (inner ℂ ξ (Tinf η))) := by
 99271      intro ξ η
 99272      have hTη : Tinf η = ((μ : ℝ) : ℂ) • η := by
 99273        simp [hT]
 99274      rw [hTη, inner_smul_right]
 99275      exact qMark_wot P μ s hs hw ξ η
 99276    have hlim := hnormal Q Tinf 1 hmem hmeminf hbound hwot
 99277    have hconst : ∀ k, τ (Q k) = 1 / 2 := fun k =>
 99278      tracial_halves_qMark P (s k) τ hadd hone htr
 99279    have hlim2 : Tendsto (fun k => τ (Q k)) atTop (nhds ((1 : ℂ) / 2)) := by
 99280      rw [tendsto_congr hconst]
 99281      exact tendsto_const_nhds
 99282    have huniq : τ Tinf = (1 : ℂ) / 2 := tendsto_nhds_unique hlim hlim2
 99283    have hτT : τ Tinf = ((μ : ℝ) : ℂ) := by
 99284      rw [hT, hsmul, hone, mul_one]
 99285    rw [hτT] at huniq
 99286    apply hμ
 99287    have hcast : ((μ : ℝ) : ℂ) = ((1 / 2 : ℝ) : ℂ) := by
 99288      rw [huniq]
 99289      norm_num
 99290    exact_mod_cast hcast
 99291  
 99292  /-- [KERNEL] ★★★ O ASSASSINATO NO OBJETO DA MARCA (perfil ⅓,¼): o MESMO
 99293      M_TGL que realiza a S-invariante log-densa (pedra 87) NÃO tem estado
 99294      tracial normal — a assinatura III₁ operacional do programa, completa,
 99295      num único objeto. -/
 99296  theorem no_normal_tracial_state_mix
 99297      (τ : (TowerHilbert mixProfile →L[ℂ] TowerHilbert mixProfile) → ℂ)
 99298      (hadd : ∀ A B, τ (A + B) = τ A + τ B)
 99299      (hsmul : ∀ (c : ℂ) A, τ (c • A) = c * τ A)
 99300      (hone : τ 1 = 1)
 99301      (htr : ∀ A B, A ∈ theFactorObject mixProfile →
 99302        B ∈ theFactorObject mixProfile → τ (A * B) = τ (B * A))
 99303      (hnormal : SeqWOTContinuous (theFactorObject mixProfile) τ) : False := by
 99304    refine no_normal_tracial_state_seq mixProfile (1 / 3) (fun k => 2 * k + 1)
 99305      ?_ ?_ ?_ τ hadd hsmul hone htr hnormal
 99306    · intro x y hxy
 99307      dsimp only
 99308      omega
 99309    · intro k
 99310      show mixProfile.w (2 * k + 1 + 1) = 1 / 3
 99311      have hmod : (2 * k + 1 + 1) % 2 = 0 := by omega
 99312      show (if (2 * k + 1 + 1) % 2 = 0 then (1 : ℝ) / 3 else 1 / 4) = 1 / 3
 99313      rw [if_pos hmod]
 99314    · norm_num
 99315  
 99316  /-- [KERNEL] ★★ O ASSASSINATO NA ESCADA CONSTANTE (l ≠ 1): o objeto de
 99317      razão l — a face III_λ — também não tem estado tracial normal. -/
 99318  theorem no_normal_tracial_state_const (l : ℝ) (hl : 0 < l) (hl1 : l ≠ 1)
 99319      (τ : (TowerHilbert (constProfile l hl) →L[ℂ]
 99320        TowerHilbert (constProfile l hl)) → ℂ)
 99321      (hadd : ∀ A B, τ (A + B) = τ A + τ B)
 99322      (hsmul : ∀ (c : ℂ) A, τ (c • A) = c * τ A)
 99323      (hone : τ 1 = 1)
 99324      (htr : ∀ A B, A ∈ theFactorObject (constProfile l hl) →
 99325        B ∈ theFactorObject (constProfile l hl) → τ (A * B) = τ (B * A))
 99326      (hnormal : SeqWOTContinuous (theFactorObject (constProfile l hl)) τ) :
 99327      False := by
 99328    refine no_normal_tracial_state_seq (constProfile l hl) (l / (1 + l)) id
 99329      strictMono_id (fun k => rfl) ?_ τ hadd hsmul hone htr hnormal
 99330    intro hc
 99331    apply hl1
 99332    have h1l : (0 : ℝ) < 1 + l := by linarith
 99333    rw [div_eq_div_iff (ne_of_gt h1l) (by norm_num : (2 : ℝ) ≠ 0)] at hc
 99334    linarith
 99335  
 99336  /-- [KERNEL] ★★★ A SÍNTESE DA PEDRA 88: no objeto da marca (⅓,¼) — ω é
 99337      WOT-sequencialmente normal (a noção não é vácua) E nenhum funcional
 99338      tracial normalizado é WOT-sequencialmente normal (o peso está morto).
 99339      O estado do Nome vive; o traço não sobrevive ao limite. -/
 99340  theorem the_dead_weight :
 99341      SeqWOTContinuous (theFactorObject mixProfile) (omegaState mixProfile)
 99342      ∧ ∀ τ : (TowerHilbert mixProfile →L[ℂ] TowerHilbert mixProfile) → ℂ,
 99343          (∀ A B, τ (A + B) = τ A + τ B) →
 99344          (∀ (c : ℂ) A, τ (c • A) = c * τ A) →
 99345          τ 1 = 1 →
 99346          (∀ A B, A ∈ theFactorObject mixProfile →
 99347            B ∈ theFactorObject mixProfile → τ (A * B) = τ (B * A)) →
 99348          SeqWOTContinuous (theFactorObject mixProfile) τ → False :=
 99349    ⟨omegaState_seqWOT mixProfile,
 99350     fun τ hadd hsmul hone htr hnormal =>
 99351       no_normal_tracial_state_mix τ hadd hsmul hone htr hnormal⟩
 99352  
 99353  end
 99354  
 99355  end TGLExt
 99356  ''',
 99357      "TGLExt/WitnessV3.lean":
 99358  r'''import TGLExt.NoNormalTrace
 99359  
 99360  set_option autoImplicit false
 99361  set_option linter.unusedSectionVars false
 99362  set_option linter.unusedVariables false
 99363  set_option maxHeartbeats 1000000
 99364  
 99365  /-!
 99366  # A PEDRA 89 — WitnessV3: o tipo endurecido — o fator DENTRO da testemunha
 99367    [TGLExt — v132, Bloco B do PLANO_ULTIMA_FLAG, pedra 2 de 3]
 99368  
 99369  A lição v103 (11× aplicada): o nome reservado só é cunhado quando o TIPO
 99370  captura o espírito inteiro. O espírito nomeado pós-v123 era UM: o fator
 99371  III₁ DENTRO da FullWitnessData fundida. Esta pedra ENDURECE o tipo:
 99372  
 99373  * `vnRatio`/`vnRealizedLog` — a razão modular realizada num (M, Ω)
 99374    ABSTRATO (a generalização do objRatio da pedra 87);
 99375  * ★★★ `FullWitnessDataV3 extends FullWitnessData` — o contrato endurecido:
 99376    TUDO da testemunha fundida (Poincaré fiel nas regiões e nas fibras,
 99377    Dirac genuinamente ilimitado, frame curvo, fluxo, covariância) MAIS o
 99378    pacote do fator: `factor : VonNeumannAlgebra FH` + Ω unitário cíclico +
 99379    ω = ⟨Ω,·Ω⟩ WOT-sequencialmente NORMAL (a noção não é vácua) + ω
 99380    NÃO-tracial + S-invariante realizada LOG-DENSA + **o assassinato:
 99381    NENHUM funcional tracial normalizado sobre o fator é WOT-sequencialmente
 99382    contínuo** — a definição operacional de III₁ que o programa selou
 99383    ("o único traço é zero" + a marca densa + o objeto), como CAMPOS;
 99384  * ★★ `finiteDim_normal_trace_exists` — O MOTOR DO DENTE: em dimensão
 99385    finita o traço ortonormal normalizado É aditivo, homogêneo, unital,
 99386    tracial E WOT-sequencialmente contínuo;
 99387  * ★★★ `finiteDim_cannot_feed_witnessV3` — O DENTE (lição v103): NENHUMA
 99388    bancada finito-dimensional pode habitar o tipo — o campo do assassinato
 99389    colide com o traço que a dimensão finita sempre tem;
 99390  * ★★★ `theWitnessV3` — O HABITANTE (nome NÃO-reservado): a testemunha
 99391    fundida do v123 casada com o fator da marca (⅓,¼) das pedras 86–88;
 99392  * ★ `witnessV3_infinite` — o habitante é forçosamente ∞-dimensional.
 99393  
 99394  O gate NÃO se move por esta pedra (o nome reservado segue reservado até a
 99395  pedra 90). β jamais literal. Sem sorry, sem axiom.
 99396  -/
 99397  
 99398  namespace TGLExt
 99399  
 99400  open Matrix UniformSpace Filter Topology
 99401  open scoped ComplexConjugate
 99402  
 99403  noncomputable section
 99404  
 99405  /-! ## A — a razão modular realizada num (M, Ω) abstrato -/
 99406  
 99407  section Abstract
 99408  
 99409  variable {FH : Type} [NormedAddCommGroup FH] [InnerProductSpace ℂ FH]
 99410    [CompleteSpace FH]
 99411  
 99412  /-- a razão modular r realizada em (M, Ω): A, B ∈ M com
 99413      ⟨Ω,(AB)Ω⟩ = r·⟨Ω,(BA)Ω⟩ e ⟨Ω,(BA)Ω⟩ ≠ 0. -/
 99414  def vnRatio (M : VonNeumannAlgebra FH) (Om : FH) (r : ℝ) : Prop :=
 99415    ∃ A B : FH →L[ℂ] FH, A ∈ M ∧ B ∈ M
 99416      ∧ (inner ℂ Om ((A * B) Om) : ℂ)
 99417          = ((r : ℝ) : ℂ) * inner ℂ Om ((B * A) Om)
 99418      ∧ (inner ℂ Om ((B * A) Om) : ℂ) ≠ 0
 99419  
 99420  /-- os log-ratios realizados em (M, Ω). -/
 99421  def vnRealizedLog (M : VonNeumannAlgebra FH) (Om : FH) : Set ℝ :=
 99422    {t : ℝ | ∃ r : ℝ, 0 < r ∧ vnRatio M Om r ∧ t = Real.log r}
 99423  
 99424  /-! ## B — O MOTOR DO DENTE: dimensão finita sempre tem traço normal -/
 99425  
 99426  /-- [KERNEL] ★★ em dimensão finita (não-trivial) o traço ortonormal
 99427      normalizado τ(T) = n⁻¹·Σᵢ⟨eᵢ, T eᵢ⟩ é aditivo, homogêneo, unital,
 99428      TRACIAL em toda B(FH) e WOT-sequencialmente contínuo — a dimensão
 99429      finita NUNCA mata o peso. -/
 99430  theorem finiteDim_normal_trace_exists
 99431      (hfd : FiniteDimensional ℂ FH) (hpos : 0 < Module.finrank ℂ FH)
 99432      (M : VonNeumannAlgebra FH) :
 99433      ∃ τ : (FH →L[ℂ] FH) → ℂ,
 99434        (∀ A B, τ (A + B) = τ A + τ B) ∧
 99435        (∀ (c : ℂ) A, τ (c • A) = c * τ A) ∧
 99436        τ 1 = 1 ∧
 99437        (∀ A B, τ (A * B) = τ (B * A)) ∧
 99438        SeqWOTContinuous M τ := by
 99439    haveI := hfd
 99440    have hne : Module.finrank ℂ FH ≠ 0 := hpos.ne'
 99441    have hn0 : ((Module.finrank ℂ FH : ℕ) : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hne
 99442    set n : ℕ := Module.finrank ℂ FH with hn
 99443    let b : OrthonormalBasis (Fin n) ℂ FH := stdOrthonormalBasis ℂ FH
 99444    refine ⟨fun T => ((n : ℂ))⁻¹ * ∑ i, (inner ℂ (b i) (T (b i)) : ℂ),
 99445      ?_, ?_, ?_, ?_, ?_⟩
 99446    · intro A B
 99447      simp only [ContinuousLinearMap.add_apply, inner_add_right,
 99448        Finset.sum_add_distrib, mul_add]
 99449    · intro c A
 99450      simp only [ContinuousLinearMap.smul_apply, inner_smul_right,
 99451        ← Finset.mul_sum]
 99452      ring
 99453    · dsimp only
 99454      have h1 : ∀ i : Fin n,
 99455          (inner ℂ (b i) ((1 : FH →L[ℂ] FH) (b i)) : ℂ) = 1 := by
 99456        intro i
 99457        have hid : (1 : FH →L[ℂ] FH) (b i) = b i := rfl
 99458        rw [hid, inner_self_eq_norm_sq_to_K, b.orthonormal.1 i]
 99459        norm_num
 99460      rw [Finset.sum_congr rfl (fun i _ => h1 i), Finset.sum_const,
 99461        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
 99462        inv_mul_cancel₀ hn0]
 99463    · intro A B
 99464      dsimp only
 99465      have key : ∀ S T : FH →L[ℂ] FH,
 99466          (∑ i, (inner ℂ (b i) ((S * T) (b i)) : ℂ))
 99467            = ∑ i, ∑ j, (inner ℂ (b j) (T (b i)) : ℂ)
 99468                * (inner ℂ (b i) (S (b j)) : ℂ) := by
 99469        intro S T
 99470        refine Finset.sum_congr rfl fun i _ => ?_
 99471        have hexp : (S * T) (b i) = S (T (b i)) := rfl
 99472        rw [hexp]
 99473        conv_lhs => rw [show T (b i)
 99474          = ∑ j, (inner ℂ (b j) (T (b i)) : ℂ) • b j
 99475          from (b.sum_repr' (T (b i))).symm]
 99476        rw [map_sum, inner_sum]
 99477        refine Finset.sum_congr rfl fun j _ => ?_
 99478        rw [map_smul, inner_smul_right]
 99479      congr 1
 99480      rw [key A B, key B A]
 99481      conv_rhs => rw [Finset.sum_comm]
 99482      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
 99483      ring
 99484    · intro T Tinf C hmem hminf hC hwot
 99485      dsimp only
 99486      have hterm : ∀ i : Fin n,
 99487          Tendsto (fun k => (inner ℂ (b i) (T k (b i)) : ℂ)) atTop
 99488            (nhds (inner ℂ (b i) (Tinf (b i)))) := fun i => hwot (b i) (b i)
 99489      have hsum : Tendsto (fun k => ∑ i, (inner ℂ (b i) (T k (b i)) : ℂ))
 99490          atTop (nhds (∑ i, (inner ℂ (b i) (Tinf (b i)) : ℂ))) :=
 99491        tendsto_finsetSum _ (fun i _ => hterm i)
 99492      exact hsum.const_mul _
 99493  
 99494  end Abstract
 99495  
 99496  /-! ## C — O TIPO ENDURECIDO -/
 99497  
 99498  /-- [DATA — O CONTRATO ENDURECIDO DA TESTEMUNHA, v132] a testemunha
 99499      completa COM O FATOR DENTRO: a FullWitnessData fundida (Poincaré,
 99500      Dirac ilimitado, frame, fluxo, covariância) + o objeto de von Neumann
 99501      com Ω cíclico, estado normal não-tracial, S-invariante log-densa e o
 99502      ASSASSINATO do traço normal — a metade antes não-tipável (III₁ na
 99503      definição operacional do programa), agora TIPADA como campos. -/
 99504  structure FullWitnessDataV3 extends FullWitnessData where
 99505    FH : Type
 99506    [instNACG : NormedAddCommGroup FH]
 99507    [instIPS : InnerProductSpace ℂ FH]
 99508    [instCS : CompleteSpace FH]
 99509    factor : VonNeumannAlgebra FH
 99510    Om : FH
 99511    om_unit : ‖Om‖ = 1
 99512    om_cyclic : Dense ((fun T : FH →L[ℂ] FH => T Om) ''
 99513      (factor : Set (FH →L[ℂ] FH)))
 99514    om_normal : SeqWOTContinuous factor
 99515      (fun T : FH →L[ℂ] FH => (inner ℂ Om (T Om) : ℂ))
 99516    state_not_tracial : ∃ A B : FH →L[ℂ] FH, A ∈ factor ∧ B ∈ factor
 99517      ∧ (inner ℂ Om ((A * B) Om) : ℂ) ≠ inner ℂ Om ((B * A) Om)
 99518    ratio_log_dense : Dense
 99519      ((AddSubgroup.closure (vnRealizedLog factor Om) : AddSubgroup ℝ) : Set ℝ)
 99520    no_normal_tracial : ∀ τ : (FH →L[ℂ] FH) → ℂ,
 99521      (∀ A B, τ (A + B) = τ A + τ B) →
 99522      (∀ (c : ℂ) A, τ (c • A) = c * τ A) →
 99523      τ 1 = 1 →
 99524      (∀ A B, A ∈ factor → B ∈ factor → τ (A * B) = τ (B * A)) →
 99525      SeqWOTContinuous factor τ → False
 99526  
 99527  attribute [instance] FullWitnessDataV3.instNACG FullWitnessDataV3.instIPS
 99528    FullWitnessDataV3.instCS
 99529  
 99530  /-- [KERNEL] ★ a ponte de tipos: toda testemunha V3 reduz à completa —
 99531      o V3 CONTÉM o V2 que contém o v1 endurecido. -/
 99532  def fullFromWitnessV3 (w : FullWitnessDataV3) : FullWitnessData :=
 99533    w.toFullWitnessData
 99534  
 99535  /-! ## D — O DENTE (lição v103) -/
 99536  
 99537  /-- [KERNEL] ★★★ O DENTE: NENHUMA bancada finito-dimensional habita o
 99538      tipo endurecido — em dimensão finita o traço ortonormal normalizado
 99539      satisfaz TODAS as hipóteses do campo do assassinato, e o campo o
 99540      proíbe. A testemunha V3 é forçosamente ∞-dimensional. -/
 99541  theorem finiteDim_cannot_feed_witnessV3 (w : FullWitnessDataV3) :
 99542      ¬ FiniteDimensional ℂ w.FH := by
 99543    intro hfd
 99544    have hOm : w.Om ≠ 0 := by
 99545      intro h0
 99546      have hu := w.om_unit
 99547      rw [h0, norm_zero] at hu
 99548      norm_num at hu
 99549    haveI : Nontrivial w.FH := ⟨w.Om, 0, hOm⟩
 99550    haveI := hfd
 99551    have hpos : 0 < Module.finrank ℂ w.FH := Module.finrank_pos
 99552    obtain ⟨τ, hadd, hsmul, hone, htr, hnormal⟩ :=
 99553      finiteDim_normal_trace_exists hfd hpos w.factor
 99554    exact w.no_normal_tracial τ hadd hsmul hone
 99555      (fun A B _ _ => htr A B) hnormal
 99556  
 99557  /-! ## E — O HABITANTE (nome não-reservado) -/
 99558  
 99559  /-- [KERNEL] ★★★ A TESTEMUNHA V3 HABITADA (nome NÃO-reservado): a
 99560      testemunha fundida do v123 (Poincaré fiel nas regiões E nas fibras)
 99561      casada com o fator da marca (⅓,¼) — o objeto M_TGL, Ω cíclico
 99562      unitário, ω normal não-tracial, S-invariante log-densa e o
 99563      assassinato do peso, TODOS como campos habitados por teorema. -/
 99564  def theWitnessV3 : FullWitnessDataV3 where
 99565    toFullWitnessData := theFusedWitness
 99566    FH := TowerHilbert mixProfile
 99567    factor := theFactorObject mixProfile
 99568    Om := hOmega mixProfile
 99569    om_unit := hOmega_norm
 99570    om_cyclic := factor_omega_cyclic
 99571    om_normal := omegaState_seqWOT mixProfile
 99572    state_not_tracial := by
 99573      obtain ⟨A, B, hA, hB, hne⟩ := omega_not_tracial mixProfile (by
 99574        rw [show mixProfile.w 0 = 1 / 3 from rfl]
 99575        norm_num)
 99576      exact ⟨A, B, hA, hB, hne⟩
 99577    ratio_log_dense := by
 99578      have hsub : realizedLog
 99579          ⊆ vnRealizedLog (theFactorObject mixProfile) (hOmega mixProfile) := by
 99580        rintro t ⟨r, hr, ⟨N, A, B, heq, hne⟩, rfl⟩
 99581        exact ⟨r, hr, ⟨towerPi mixProfile A, towerPi mixProfile B,
 99582          towerPi_mem_factor _, towerPi_mem_factor _, heq, hne⟩, rfl⟩
 99583      have hmono := AddSubgroup.closure_mono hsub
 99584      apply Dense.mono _ signature_log_dense
 99585      exact_mod_cast hmono
 99586    no_normal_tracial := fun τ hadd hsmul hone htr hnormal =>
 99587      no_normal_tracial_state_mix τ hadd hsmul hone htr hnormal
 99588  
 99589  /-- [KERNEL] ★ o habitante é forçosamente ∞-dimensional: o dente morde
 99590      a própria casa — H_φ(⅓,¼) não é finito-dimensional, POR TEOREMA. -/
 99591  theorem witnessV3_infinite : ¬ FiniteDimensional ℂ (theWitnessV3.FH) :=
 99592    finiteDim_cannot_feed_witnessV3 theWitnessV3
 99593  
 99594  /-- [KERNEL] ★★ A SÍNTESE DA PEDRA 89: o tipo endurecido existe, o dente
 99595      proíbe a bancada, o habitante vive — com o fator da marca (⅓,¼), o
 99596      vetor do Nome e o assassinato DENTRO da testemunha. -/
 99597  theorem witnessV3_synthesis :
 99598      (¬ FiniteDimensional ℂ (theWitnessV3.FH))
 99599      ∧ theWitnessV3.factor = theFactorObject mixProfile
 99600      ∧ theWitnessV3.Om = hOmega mixProfile :=
 99601    ⟨witnessV3_infinite, rfl, rfl⟩
 99602  
 99603  end
 99604  
 99605  end TGLExt
 99606  ''',
 99607      "TGLExt/TheCoinage.lean":
 99608  r'''import TGLExt.WitnessV3
 99609  
 99610  set_option autoImplicit false
 99611  set_option linter.unusedSectionVars false
 99612  set_option maxHeartbeats 1000000
 99613  
 99614  /-!
 99615  # A PEDRA 90 — A CUNHAGEM: `qgClosureCertificateV2` ganha termo
 99616    [TGLExt — v132, Bloco B do PLANO_ULTIMA_FLAG, pedra 3 de 3]
 99617  
 99618  O nome esteve RESERVADO desde o v104 (lição v103, 11× aplicada: "só será
 99619  construído quando o tipo capturar o espírito inteiro"). O espírito nomeado
 99620  pós-v123 era UM: o fator III₁ dentro da testemunha fundida. As pedras
 99621  83–87 construíram o objeto (M_TGL = (π(torre))'', termo VonNeumannAlgebra);
 99622  a pedra 88 matou o traço normal DENTRO dele; a pedra 89 endureceu o tipo
 99623  (FullWitnessDataV3: o fator, Ω cíclico, ω normal não-tracial, S-invariante
 99624  log-densa e o assassinato, como CAMPOS, com o dente anti-bancada). O tipo
 99625  captura o espírito na definição operacional que o programa selou. CUNHA-SE:
 99626  
 99627  * ★★★★★ `qgClosureCertificateV2 : FullWitnessDataV3` — O NOME RESERVADO
 99628    GANHA TERMO. O parser v99 lê os axiomas e flipa a flag SOZINHO — nenhuma
 99629    declaração humana; a construção é o único caminho que existe.
 99630  
 99631  HONESTIDADES QUE VIAJAM COM A CUNHAGEM (nomeadas, sem véu):
 99632  1. o selo escala SOZINHO e SÓ um degrau: 6 formais ⟹ MATHEMATICAL_MODEL —
 99633     os 5 flags de FÍSICA (spin-2 contínuo pleno) e os 4 de EXPERIMENTO
 99634     seguem False; NÃO se declara gravitação quântica física;
 99635  2. `full_static_witness_exists = False` é ETERNO (teorema v61: β > 0
 99636     proíbe a testemunha estática plena) — o que se cunha é a testemunha
 99637     DINÂMICA de fronteira, que REALIZA o v61 em vez de contradizê-lo;
 99638  3. "fator III₁" aqui é a definição OPERACIONAL do programa (objeto de von
 99639     Neumann + estado normal não-tracial + S-invariante realizada log-densa
 99640     + nenhum estado tracial WOT-sequencialmente normal); centro trivial e
 99641     a ausência de PESO semifinito ilimitado seguem NOMEADOS como abertura
 99642     (o endurecimento seguinte, quando a mathlib crescer);
 99643  4. a emergência GERAL de Einstein (métricas arbitrárias; Lema 3 / a
 99644     covariância global do cociclo) segue ABERTA — E7 em pé.
 99645  
 99646  β jamais literal. Sem sorry, sem axiom.
 99647  -/
 99648  
 99649  namespace TGLExt
 99650  
 99651  noncomputable section
 99652  
 99653  /-- [KERNEL] ★★★★★ A CUNHAGEM: o nome reservado `qgClosureCertificateV2`
 99654      habitado pelo tipo ENDURECIDO (FullWitnessDataV3) — a testemunha
 99655      fundida de Poincaré com o fator da marca (⅓,¼), o assassinato do
 99656      peso e o dente anti-bancada. O parser flipa a flag sozinho. -/
 99657  def qgClosureCertificateV2 : FullWitnessDataV3 := theWitnessV3
 99658  
 99659  /-- [KERNEL] ★ a cunhagem reduz à testemunha fundida do v123 — nada foi
 99660      substituído por proxy: é a MESMA fusão, agora com o fator dentro. -/
 99661  theorem qgClosureCertificateV2_reduces :
 99662      qgClosureCertificateV2.toFullWitnessData = theFusedWitness := rfl
 99663  
 99664  /-- [KERNEL] ★ o fator da cunhagem É o objeto das pedras 86–88. -/
 99665  theorem qgClosureCertificateV2_factor :
 99666      qgClosureCertificateV2.factor = theFactorObject mixProfile := rfl
 99667  
 99668  /-- [KERNEL] ★ a cunhagem é forçosamente ∞-dimensional (o dente mordeu). -/
 99669  theorem qgClosureCertificateV2_infinite :
 99670      ¬ FiniteDimensional ℂ (qgClosureCertificateV2.FH) :=
 99671    witnessV3_infinite
 99672  
 99673  /-- [KERNEL] ★★★ A SÍNTESE DA CUNHAGEM: o termo existe, é ∞-dim, carrega
 99674      o fator do programa e o vetor do Nome — a última flag formal flipa
 99675      POR CONSTRUÇÃO, jamais por declaração. -/
 99676  theorem the_witness_is_construction :
 99677      (¬ FiniteDimensional ℂ (qgClosureCertificateV2.FH))
 99678      ∧ qgClosureCertificateV2.factor = theFactorObject mixProfile
 99679      ∧ qgClosureCertificateV2.Om = hOmega mixProfile :=
 99680    witnessV3_synthesis
 99681  
 99682  end
 99683  
 99684  end TGLExt
 99685  ''',
 99686      "TGLExt/PhysicsCertificates.lean":
 99687  r'''import TGLExt.TheCoinage
 99688  import TGLExt.GeneralNull
 99689  
 99690  set_option autoImplicit false
 99691  set_option linter.unusedSectionVars false
 99692  set_option linter.unusedVariables false
 99693  set_option maxHeartbeats 1000000
 99694  
 99695  /-!
 99696  # A PEDRA 95 — PhysicsCertificates: o ESPECTRO físico por construção
 99697    [TGLExt — v133, o degrau físico do gate, 5 certificados]
 99698  
 99699  Os 5 flags de física do gate eram False hardcoded. Esta pedra os torna
 99700  LEGÍVEIS por construção (a mecânica v99: nome Lean + axiomas limpos), sobre
 99701  a família concreta de ondas planas do programa (a MESMA disciplina de escopo
 99702  do einstein v116 — o geral segue nomeado):
 99703  
 99704  * `ricciSymbol` — o símbolo do Ricci linearizado; ★★ `linRicci_planeWave` —
 99705    a FÓRMULA: R⁽¹⁾(onda plana) = símbolo·w'' (sem hipóteses TT);
 99706  * ★★★ `qgPhysicsCertificate_massless` — sob TT, R⁽¹⁾ = −½k²·ε·w''; a
 99707    equação FORÇA o cone nulo: resolver ∧ ε≠0 ∧ w''≠0 ⟹ η(k,k)=0;
 99708  * ★★★ `qgPhysicsCertificate_helicities` — EXATAMENTE DUAS: todo TT no cone
 99709    padrão decompõe ε = phys(ε₂₂,ε₂₃) + gauge(ξ) com (ε₂₂,ε₂₃)
 99710    GAUGE-INVARIANTES; gauge puro tem phys = 0 — TT/gauge ≅ ℝ²;
 99711  * ★★★ `qgPhysicsCertificate_ghostfree` — a cinética do representante
 99712    físico é 2(p²+c²)(w')² ≥ 0, > 0 onde a onda vive (v125, agora para a
 99713    CLASSE inteira via a decomposição);
 99714  * ★★★ `qgPhysicsCertificate_conservation` — a Bianchi linearizada no
 99715    símbolo: k^μ·G-símbolo_{μν} = 0 IDENTICAMENTE (todo k, todo ε simétrico);
 99716  * ★★★ `qgPhysicsCertificate_anomaly` — o Ward linearizado: o símbolo é
 99717    INVARIANTE de gauge (ε ↦ ε + k⊗ξ+ξ⊗k) — sem anomalia da simetria no
 99718    nível clássico-linear do modelo [escopo nomeado].
 99719  
 99720  β jamais literal. Sem sorry, sem axiom.
 99721  -/
 99722  
 99723  namespace TGLExt
 99724  
 99725  open Filter Topology
 99726  
 99727  noncomputable section
 99728  
 99729  /-! ## A — o símbolo do Ricci linearizado e a FÓRMULA -/
 99730  
 99731  /-- o símbolo do Ricci linearizado da onda plana (o coeficiente de w''). -/
 99732  def ricciSymbol (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ)
 99733      (μ ν : Fin 4) : ℝ :=
 99734    ((∑ α : Fin 4, etaDiag α *
 99735        (ε α ν * k μ * k α + ε α μ * k ν * k α - ε μ ν * k α * k α))
 99736      - (∑ γ : Fin 4, etaDiag γ * ε γ γ) * k ν * k μ) / 2
 99737  
 99738  /-- [KERNEL] ★★ A FÓRMULA: o Ricci linearizado da onda plana é o símbolo
 99739      vezes w'' — sem NENHUMA hipótese sobre k ou ε além da C². -/
 99740  theorem linRicci_planeWave
 99741      (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ) (w w' w'' : ℝ → ℝ)
 99742      (hw : ∀ u, HasDerivAt w (w' u) u)
 99743      (hw' : ∀ u, HasDerivAt w' (w'' u) u)
 99744      (μ ν : Fin 4) (x : Fin 4 → ℝ) :
 99745      linRicci (fun μ ν => fun y => ε μ ν * planeWaveG k w y) μ ν x
 99746        = ricciSymbol k ε μ ν * w'' (dotCov k x) := by
 99747    unfold linRicci ricciSymbol
 99748    have hpp : ∀ (μ' ν' i j : Fin 4),
 99749        pd i (pd j (fun y => ε μ' ν' * planeWaveG k w y)) x
 99750          = ε μ' ν' * k j * k i * w'' (dotCov k x) :=
 99751      fun μ' ν' i j => pd_pd_planeWaveG k (ε μ' ν') w w' w'' hw hw' i j x
 99752    have htr : (fun y => ∑ γ : Fin 4, etaDiag γ * (ε γ γ * planeWaveG k w y))
 99753        = fun y => (∑ γ : Fin 4, etaDiag γ * ε γ γ) * planeWaveG k w y := by
 99754      funext y
 99755      rw [Finset.sum_mul]
 99756      congr 1
 99757      funext γ
 99758      ring
 99759    have hpd_tr : pd μ (pd ν (fun y =>
 99760        (∑ γ : Fin 4, etaDiag γ * ε γ γ) * planeWaveG k w y)) x
 99761        = (∑ γ : Fin 4, etaDiag γ * ε γ γ) * k ν * k μ * w'' (dotCov k x) :=
 99762      pd_pd_planeWaveG k (∑ γ : Fin 4, etaDiag γ * ε γ γ) w w' w'' hw hw' μ ν x
 99763    rw [Fin.sum_univ_four]
 99764    simp only [hpp]
 99765    rw [htr, hpd_tr, Fin.sum_univ_four, Fin.sum_univ_four]
 99766    ring
 99767  
 99768  /-! ## B — MASSLESS: a equação força o cone nulo -/
 99769  
 99770  /-- [KERNEL] ★★ sob TT (traço zero + transversal), o símbolo COLAPSA:
 99771      ricciSymbol = −½·η(k,k)·ε_{μν}. -/
 99772  theorem ricciSymbol_tt (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ)
 99773      (htraceless : (∑ γ : Fin 4, etaDiag γ * ε γ γ) = 0)
 99774      (htransverse : ∀ ν, (∑ α : Fin 4, etaDiag α * k α * ε α ν) = 0)
 99775      (hsymm : ∀ μ ν, ε μ ν = ε ν μ) (μ ν : Fin 4) :
 99776      ricciSymbol k ε μ ν
 99777        = -(∑ α : Fin 4, etaDiag α * k α * k α) * ε μ ν / 2 := by
 99778    have e0 : etaDiag 0 = 1 := rfl
 99779    have e1 : etaDiag 1 = -1 := rfl
 99780    have e2 : etaDiag 2 = -1 := rfl
 99781    have e3 : etaDiag 3 = -1 := rfl
 99782    unfold ricciSymbol
 99783    have hTν := htransverse ν
 99784    have hTμ := htransverse μ
 99785    rw [Fin.sum_univ_four] at hTν hTμ htraceless
 99786    rw [Fin.sum_univ_four, Fin.sum_univ_four, Fin.sum_univ_four]
 99787    simp only [e0, e1, e2, e3] at hTν hTμ htraceless ⊢
 99788    linear_combination (k μ / 2) * hTν + (k ν / 2) * hTμ
 99789      - (k μ * k ν / 2) * htraceless
 99790  
 99791  /-- [KERNEL] ★★★ MASSLESS POR TEOREMA: se a onda TT resolve o vácuo em
 99792      toda parte com ε ≠ 0 e w'' ≠ 0 em algum ponto, então k é NULO — a
 99793      equação de campo FORÇA o cone de luz; a massa zero não é hipótese,
 99794      é consequência. -/
 99795  theorem qgPhysicsCertificate_massless
 99796      (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ) (w w' w'' : ℝ → ℝ)
 99797      (hw : ∀ u, HasDerivAt w (w' u) u)
 99798      (hw' : ∀ u, HasDerivAt w' (w'' u) u)
 99799      (hsymm : ∀ μ ν, ε μ ν = ε ν μ)
 99800      (htraceless : (∑ γ : Fin 4, etaDiag γ * ε γ γ) = 0)
 99801      (htransverse : ∀ ν, (∑ α : Fin 4, etaDiag α * k α * ε α ν) = 0)
 99802      (hsolve : ∀ (μ ν : Fin 4) (x : Fin 4 → ℝ),
 99803        linRicci (fun μ ν => fun y => ε μ ν * planeWaveG k w y) μ ν x = 0)
 99804      (hε : ∃ μ ν, ε μ ν ≠ 0)
 99805      (hwave : ∃ x : Fin 4 → ℝ, w'' (dotCov k x) ≠ 0) :
 99806      (∑ α : Fin 4, etaDiag α * k α * k α) = 0 := by
 99807    obtain ⟨μ0, ν0, hε0⟩ := hε
 99808    obtain ⟨x0, hx0⟩ := hwave
 99809    have h1 := hsolve μ0 ν0 x0
 99810    rw [linRicci_planeWave k ε w w' w'' hw hw' μ0 ν0 x0] at h1
 99811    rw [ricciSymbol_tt k ε htraceless htransverse hsymm μ0 ν0] at h1
 99812    have h2 : (∑ α : Fin 4, etaDiag α * k α * k α) * (ε μ0 ν0 * w'' (dotCov k x0)) = 0 := by
 99813      linear_combination (-2 : ℝ) * h1
 99814    rcases mul_eq_zero.mp h2 with h | h
 99815    · exact h
 99816    · rcases mul_eq_zero.mp h with h' | h'
 99817      · exact absurd h' hε0
 99818      · exact absurd h' hx0
 99819  
 99820  /-! ## C — EXATAMENTE DUAS HELICIDADES (cone padrão) -/
 99821  
 99822  /-- o covetor nulo padrão k₀ = (1,1,0,0). -/
 99823  def kStd : Fin 4 → ℝ := fun i => if i = 0 then 1 else if i = 1 then 1 else 0
 99824  
 99825  theorem kStd_null : (∑ α : Fin 4, etaDiag α * kStd α * kStd α) = 0 := by
 99826    rw [Fin.sum_univ_four]
 99827    norm_num [etaDiag, kStd, Fin.ext_iff]
 99828  
 99829  /-- a polarização FÍSICA (plus, cross) no plano (2,3). -/
 99830  def physPol (p c : ℝ) : Fin 4 → Fin 4 → ℝ := fun μ ν =>
 99831    if μ = 2 ∧ ν = 2 then p else if μ = 3 ∧ ν = 3 then -p
 99832    else if (μ = 2 ∧ ν = 3) ∨ (μ = 3 ∧ ν = 2) then c else 0
 99833  
 99834  /-- a polarização de GAUGE: k⊗ξ + ξ⊗k. -/
 99835  def gaugePol (ξ : Fin 4 → ℝ) : Fin 4 → Fin 4 → ℝ := fun μ ν =>
 99836    kStd μ * ξ ν + kStd ν * ξ μ
 99837  
 99838  /-- o gauge canônico extraído de um TT: ξ(ε) = (ε₀₀/2, ε₀₀/2, ε₀₂, ε₀₃). -/
 99839  def gaugeOf (ε : Fin 4 → Fin 4 → ℝ) : Fin 4 → ℝ := fun ν =>
 99840    if ν = 0 then ε 0 0 / 2 else if ν = 1 then ε 0 0 / 2
 99841    else if ν = 2 then ε 0 2 else ε 0 3
 99842  
 99843  /-- [KERNEL] ★★★ A DECOMPOSIÇÃO EXATA: todo ε TT no cone padrão é
 99844      físico(ε₂₂, ε₂₃) + gauge — as duas polarizações esgotam o físico. -/
 99845  theorem tt_decomposition (ε : Fin 4 → Fin 4 → ℝ)
 99846      (hsymm : ∀ μ ν, ε μ ν = ε ν μ)
 99847      (htraceless : (∑ γ : Fin 4, etaDiag γ * ε γ γ) = 0)
 99848      (htransverse : ∀ ν, (∑ α : Fin 4, etaDiag α * kStd α * ε α ν) = 0) :
 99849      ∀ μ ν, ε μ ν = physPol (ε 2 2) (ε 2 3) μ ν + gaugePol (gaugeOf ε) μ ν := by
 99850    have e0 : etaDiag 0 = 1 := rfl
 99851    have e1 : etaDiag 1 = -1 := rfl
 99852    have e2 : etaDiag 2 = -1 := rfl
 99853    have e3 : etaDiag 3 = -1 := rfl
 99854    have hT : ∀ ν : Fin 4, ε 1 ν = ε 0 ν := by
 99855      intro ν
 99856      have h := htransverse ν
 99857      rw [Fin.sum_univ_four] at h
 99858      norm_num [etaDiag, kStd, Fin.ext_iff] at h
 99859      linarith
 99860    have h10 : ε 1 0 = ε 0 0 := hT 0
 99861    have h12 : ε 1 2 = ε 0 2 := hT 2
 99862    have h13 : ε 1 3 = ε 0 3 := hT 3
 99863    have h01 : ε 0 1 = ε 0 0 := by rw [hsymm 0 1, h10]
 99864    have h11 : ε 1 1 = ε 0 0 := by rw [hT 1, h01]
 99865    have h20 : ε 2 0 = ε 0 2 := hsymm 2 0
 99866    have h21 : ε 2 1 = ε 0 2 := by rw [hsymm 2 1, h12]
 99867    have h30 : ε 3 0 = ε 0 3 := hsymm 3 0
 99868    have h31 : ε 3 1 = ε 0 3 := by rw [hsymm 3 1, h13]
 99869    have h32 : ε 3 2 = ε 2 3 := hsymm 3 2
 99870    have htr33 : ε 3 3 = -(ε 2 2) := by
 99871      have h := htraceless
 99872      rw [Fin.sum_univ_four] at h
 99873      simp only [e0, e1, e2, e3] at h
 99874      rw [h11] at h
 99875      linarith
 99876    intro μ ν
 99877    fin_cases μ <;> fin_cases ν <;>
 99878      simp [physPol, gaugePol, gaugeOf, kStd, Fin.ext_iff] <;>
 99879      linarith [h10, h11, h12, h13, h01, h20, h21, h30, h31, h32, htr33]
 99880  
 99881  /-- [KERNEL] ★★ AS COORDENADAS FÍSICAS SÃO GAUGE-INVARIANTES: o gauge não
 99882      toca (ε₂₂, ε₂₃) — k₂ = k₃ = 0 no cone padrão. -/
 99883  theorem gauge_fixes_physical (ξ : Fin 4 → ℝ) :
 99884      gaugePol ξ 2 2 = 0 ∧ gaugePol ξ 2 3 = 0 := by
 99885    constructor <;> simp [gaugePol, kStd]
 99886  
 99887  /-- [KERNEL] ★★ GAUGE PURO TEM FÍSICO ZERO: se physPol p c é um gauge,
 99888      então p = 0 e c = 0 — as duas polarizações são GENUÍNAS. -/
 99889  theorem physical_not_gauge (p c : ℝ) (ξ : Fin 4 → ℝ)
 99890      (h : ∀ μ ν, physPol p c μ ν = gaugePol ξ μ ν) : p = 0 ∧ c = 0 := by
 99891    have h22 := h 2 2
 99892    have h23 := h 2 3
 99893    simp [physPol, gaugePol, kStd] at h22 h23
 99894    exact ⟨h22, h23⟩
 99895  
 99896  /-- [KERNEL] ★★★ EXATAMENTE DUAS: o pacote — decomposição + invariância +
 99897      genuinidade: TT/gauge ≅ ℝ² pelas coordenadas (ε₂₂, ε₂₃). -/
 99898  theorem qgPhysicsCertificate_helicities :
 99899      (∀ ε : Fin 4 → Fin 4 → ℝ, (∀ μ ν, ε μ ν = ε ν μ) →
 99900        (∑ γ : Fin 4, etaDiag γ * ε γ γ) = 0 →
 99901        (∀ ν, (∑ α : Fin 4, etaDiag α * kStd α * ε α ν) = 0) →
 99902        ∀ μ ν, ε μ ν = physPol (ε 2 2) (ε 2 3) μ ν + gaugePol (gaugeOf ε) μ ν)
 99903      ∧ (∀ ξ : Fin 4 → ℝ, gaugePol ξ 2 2 = 0 ∧ gaugePol ξ 2 3 = 0)
 99904      ∧ (∀ (p c : ℝ) (ξ : Fin 4 → ℝ),
 99905          (∀ μ ν, physPol p c μ ν = gaugePol ξ μ ν) → p = 0 ∧ c = 0) :=
 99906    ⟨tt_decomposition, gauge_fixes_physical, physical_not_gauge⟩
 99907  
 99908  /-! ## D — GHOST-FREE na classe física -/
 99909  
 99910  /-- a densidade cinética do representante físico (a forma do v125). -/
 99911  def physKinetic (p c : ℝ) (w' : ℝ → ℝ) (u : ℝ) : ℝ :=
 99912    2 * (p ^ 2 + c ^ 2) * (w' u) ^ 2
 99913  
 99914  /-- [KERNEL] ★★★ SEM FANTASMA NA CLASSE: a cinética do representante
 99915      físico é ≥ 0 sempre e > 0 exatamente onde a onda vive com (p,c)≠0 —
 99916      e TODO TT tem representante físico (a decomposição). -/
 99917  theorem qgPhysicsCertificate_ghostfree :
 99918      (∀ (p c : ℝ) (w' : ℝ → ℝ) (u : ℝ), 0 ≤ physKinetic p c w' u)
 99919      ∧ (∀ (p c : ℝ) (w' : ℝ → ℝ) (u : ℝ),
 99920          (p ≠ 0 ∨ c ≠ 0) → w' u ≠ 0 → 0 < physKinetic p c w' u) := by
 99921    constructor
 99922    · intro p c w' u
 99923      unfold physKinetic
 99924      positivity
 99925    · intro p c w' u hpc hw
 99926      unfold physKinetic
 99927      rcases hpc with h | h
 99928      · have : 0 < p ^ 2 + c ^ 2 := by positivity
 99929        positivity
 99930      · have : 0 < p ^ 2 + c ^ 2 := by positivity
 99931        positivity
 99932  
 99933  /-! ## E — CONSERVAÇÃO: a Bianchi linearizada no símbolo -/
 99934  
 99935  /-- o símbolo do tensor de Einstein linearizado. -/
 99936  def einsteinSymbol (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ)
 99937      (μ ν : Fin 4) : ℝ :=
 99938    ricciSymbol k ε μ ν
 99939      - (if μ = ν then etaDiag μ else 0)
 99940        * (∑ γ : Fin 4, etaDiag γ * ricciSymbol k ε γ γ) / 2
 99941  
 99942  /-- [KERNEL] ★★★ A BIANCHI LINEARIZADA: k^μ·G-símbolo_{μν} = 0 para TODO
 99943      k e TODO ε simétrico — a conservação é IDENTIDADE da forma, não
 99944      hipótese; a fonte da equação emergente é conservada por construção. -/
 99945  theorem qgPhysicsCertificate_conservation
 99946      (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ)
 99947      (hsymm : ∀ μ ν, ε μ ν = ε ν μ) (ν : Fin 4) :
 99948      (∑ μ : Fin 4, etaDiag μ * k μ * einsteinSymbol k ε μ ν) = 0 := by
 99949    have e0 : etaDiag 0 = 1 := rfl
 99950    have e1 : etaDiag 1 = -1 := rfl
 99951    have e2 : etaDiag 2 = -1 := rfl
 99952    have e3 : etaDiag 3 = -1 := rfl
 99953    have s10 := hsymm 1 0
 99954    have s20 := hsymm 2 0
 99955    have s30 := hsymm 3 0
 99956    have s21 := hsymm 2 1
 99957    have s31 := hsymm 3 1
 99958    have s32 := hsymm 3 2
 99959    unfold einsteinSymbol ricciSymbol
 99960    simp only [Fin.sum_univ_four]
 99961    fin_cases ν <;>
 99962      · simp only [s10, s20, s30, s21, s31, s32,
 99963          show ((⟨0, by omega⟩ : Fin 4)) = (0 : Fin 4) from rfl,
 99964          show ((⟨1, by omega⟩ : Fin 4)) = (1 : Fin 4) from rfl,
 99965          show ((⟨2, by omega⟩ : Fin 4)) = (2 : Fin 4) from rfl,
 99966          show ((⟨3, by omega⟩ : Fin 4)) = (3 : Fin 4) from rfl]
 99967        norm_num [etaDiag, Fin.ext_iff]
 99968        ring_nf
 99969        try ring
 99970        try linarith
 99971  
 99972  /-! ## F — SEM ANOMALIA: o Ward linearizado -/
 99973  
 99974  /-- [KERNEL] ★★★ O WARD LINEARIZADO: o símbolo do Ricci é INVARIANTE de
 99975      gauge — ε ↦ ε + k⊗ξ + ξ⊗k não muda R⁽¹⁾, para TODO k, ξ. A simetria
 99976      da teoria sobrevive intacta no nível clássico-linear do modelo:
 99977      anomalias relevantes AUSENTES [escopo nomeado: clássico-linear]. -/
 99978  theorem qgPhysicsCertificate_anomaly
 99979      (k : Fin 4 → ℝ) (ε : Fin 4 → Fin 4 → ℝ) (ξ : Fin 4 → ℝ) (μ ν : Fin 4) :
 99980      ricciSymbol k (fun a b => ε a b + (k a * ξ b + k b * ξ a)) μ ν
 99981        = ricciSymbol k ε μ ν := by
 99982    unfold ricciSymbol
 99983    rw [Fin.sum_univ_four, Fin.sum_univ_four, Fin.sum_univ_four,
 99984      Fin.sum_univ_four]
 99985    fin_cases μ <;> fin_cases ν <;>
 99986      · norm_num [etaDiag, Fin.ext_iff]
 99987        ring
 99988  
 99989  end
 99990  
 99991  end TGLExt
 99992  ''',
 99993      "TGLExt/RightMult.lean":
 99994  r'''import TGLExt.TheCoinage
 99995  
 99996  set_option autoImplicit false
 99997  set_option linter.unusedSectionVars false
 99998  set_option linter.unusedVariables false
 99999  set_option maxHeartbeats 1000000
100000  
100001  /-!
100002  # A PEDRA 96a — RightMult: a multiplicação à direita e o SEPARADOR
100003    [TGLExt — v135, a chave da cunha]
100004  
100005  Ω é cíclico para M_TGL (pedra 86). Esta pedra prova que Ω é SEPARADOR:
100006  
100007  * `tState_kms` — a lei KMS do perfil geral: φ(ab) = φ(b·ρaρ⁻¹), com a
100008    densidade diagonal EXPLÍCITA (computação de pesos, sem análise);
100009  * `rmulPre`/`rmulCLM`/`rTowerPi` — a multiplicação à DIREITA, limitada no
100010    colimite (bound UNIFORME: Cauchy–Schwarz por entrada + pesos somando 1 +
100011    a cauda ⊗1 fatorizada por indução de fatiamento espelhada) e estendida
100012    a B(H_φ);
100013  * ★★ `rTowerPi_star` — o ADJUNTO MODULAR da direita: star(r_y) = r_{ρy†ρ⁻¹}
100014    — o adjunto da direita é OUTRA direita, torcida pela densidade (KMS);
100015  * ★★ `rTowerPi_mem_commutant` — r(y) ∈ π(torre)′; e todo A ∈ M_TGL =
100016    π(torre)′′ comuta com toda direita (`factor_comm_rTowerPi`);
100017  * ★ `rTowerPi_omega` — r(y)Ω = [y]: a órbita direita do Nome é a torre;
100018  * ★★★ `factor_omega_separating` — O SEPARADOR: A ∈ M_TGL, AΩ = 0 ⟹
100019    A[y] = A(r(y)Ω) = r(y)(AΩ) = 0 no denso ⟹ A = 0.
100020    Ω cíclico E separador para o fator — o par de Reeh–Schlieder da casa.
100021  
100022  β jamais literal. Sem sorry, sem axiom.
100023  -/
100024  
100025  namespace TGLExt
100026  
100027  open Kronecker Matrix UniformSpace
100028  open scoped ComplexConjugate
100029  
100030  noncomputable section
100031  
100032  variable {P : SiteProfile}
100033  
100034  /-! ## A0 — habitação dos índices -/
100035  
100036  instance chainIdx_nonempty : ∀ N, Nonempty (chainIdx N)
100037    | 0 => ⟨(0 : Fin 2)⟩
100038    | (N + 1) => ⟨((chainIdx_nonempty N).some, (0 : Fin 2))⟩
100039  
100040  /-! ## A — a densidade explícita e a lei KMS do perfil -/
100041  
100042  /-- a densidade diagonal do andar N (os pesos da torre). -/
100043  def rhoMat (P : SiteProfile) (N : ℕ) :
100044      Matrix (chainIdx N) (chainIdx N) ℂ :=
100045    Matrix.diagonal (fun k => ((towerW P N k : ℝ) : ℂ))
100046  
100047  /-- a inversa diagonal. -/
100048  def rhoMatInv (P : SiteProfile) (N : ℕ) :
100049      Matrix (chainIdx N) (chainIdx N) ℂ :=
100050    Matrix.diagonal (fun k => (((towerW P N k)⁻¹ : ℝ) : ℂ))
100051  
100052  theorem rhoMat_mul_inv (P : SiteProfile) (N : ℕ) :
100053      rhoMat P N * rhoMatInv P N = 1 := by
100054    unfold rhoMat rhoMatInv
100055    rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
100056    congr 1
100057    funext k
100058    rw [← Complex.ofReal_mul, mul_inv_cancel₀ (ne_of_gt (towerW_pos P N k))]
100059    norm_num
100060  
100061  theorem rhoMatInv_mul (P : SiteProfile) (N : ℕ) :
100062      rhoMatInv P N * rhoMat P N = 1 := by
100063    unfold rhoMat rhoMatInv
100064    rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
100065    congr 1
100066    funext k
100067    rw [← Complex.ofReal_mul, inv_mul_cancel₀ (ne_of_gt (towerW_pos P N k))]
100068    norm_num
100069  
100070  theorem rhoMat_conjT (P : SiteProfile) (N : ℕ) :
100071      (rhoMat P N)ᴴ = rhoMat P N := by
100072    unfold rhoMat
100073    rw [Matrix.diagonal_conjTranspose]
100074    congr 1
100075    funext k
100076    simp [Complex.conj_ofReal]
100077  
100078  theorem rhoMatInv_conjT (P : SiteProfile) (N : ℕ) :
100079      (rhoMatInv P N)ᴴ = rhoMatInv P N := by
100080    unfold rhoMatInv
100081    rw [Matrix.diagonal_conjTranspose]
100082    congr 1
100083    funext k
100084    simp [Complex.conj_ofReal]
100085  
100086  /-- a torção modular de y: ρ·y†·ρ⁻¹ (o adjunto KMS da direita). -/
100087  def modTwist (P : SiteProfile) {N : ℕ}
100088      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100089      Matrix (chainIdx N) (chainIdx N) ℂ :=
100090    rhoMat P N * yᴴ * rhoMatInv P N
100091  
100092  theorem modTwist_apply (P : SiteProfile) {N : ℕ}
100093      (y : Matrix (chainIdx N) (chainIdx N) ℂ) (j k : chainIdx N) :
100094      modTwist P y j k
100095        = ((towerW P N j : ℝ) : ℂ) * star (y k j)
100096            * (((towerW P N k)⁻¹ : ℝ) : ℂ) := by
100097    unfold modTwist rhoMat rhoMatInv
100098    rw [Matrix.mul_diagonal, Matrix.diagonal_mul, Matrix.conjTranspose_apply]
100099    try ring
100100  
100101  /-- desfazer a torção: ρ·(modTwist y)†·ρ⁻¹ = y. -/
100102  theorem rho_conj_modTwist_star (P : SiteProfile) {N : ℕ}
100103      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100104      rhoMat P N * (modTwist P y)ᴴ * rhoMatInv P N = y := by
100105    unfold modTwist
100106    rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_mul,
100107      rhoMat_conjT, rhoMatInv_conjT, Matrix.conjTranspose_conjTranspose]
100108    calc rhoMat P N * (rhoMatInv P N * (y * rhoMat P N)) * rhoMatInv P N
100109        = (rhoMat P N * rhoMatInv P N) * y * (rhoMat P N * rhoMatInv P N) := by
100110          noncomm_ring
100111      _ = y := by rw [rhoMat_mul_inv]; simp
100112  
100113  /-- [KERNEL] ★★ A LEI KMS DO PERFIL: φ(a·b) = φ(b·ρaρ⁻¹) — computação
100114      direta de pesos; a estrutura de equilíbrio do estado, explícita. -/
100115  theorem tState_kms (P : SiteProfile) (N : ℕ)
100116      (a b : Matrix (chainIdx N) (chainIdx N) ℂ) :
100117      tState P N (a * b)
100118        = tState P N (b * (rhoMat P N * a * rhoMatInv P N)) := by
100119    unfold tState
100120    have hL : ∀ k : chainIdx N,
100121        ((towerW P N k : ℝ) : ℂ) * (a * b) k k
100122          = ∑ j, ((towerW P N k : ℝ) : ℂ) * a k j * b j k := by
100123      intro k
100124      rw [Matrix.mul_apply, Finset.mul_sum]
100125      exact Finset.sum_congr rfl fun j _ => by ring
100126    have hR : ∀ j : chainIdx N,
100127        ((towerW P N j : ℝ) : ℂ)
100128            * (b * (rhoMat P N * a * rhoMatInv P N)) j j
100129          = ∑ k, ((towerW P N k : ℝ) : ℂ) * a k j * b j k := by
100130      intro j
100131      rw [Matrix.mul_apply, Finset.mul_sum]
100132      refine Finset.sum_congr rfl fun k _ => ?_
100133      have hmid : (rhoMat P N * a * rhoMatInv P N) k j
100134          = ((towerW P N k : ℝ) : ℂ) * a k j * (((towerW P N j)⁻¹ : ℝ) : ℂ) := by
100135        unfold rhoMat rhoMatInv
100136        rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
100137        try ring
100138      rw [hmid]
100139      have hinv : ((towerW P N j : ℝ) : ℂ) * (((towerW P N j)⁻¹ : ℝ) : ℂ) = 1 := by
100140        rw [← Complex.ofReal_mul, mul_inv_cancel₀ (ne_of_gt (towerW_pos P N j))]
100141        norm_num
100142      calc ((towerW P N j : ℝ) : ℂ)
100143            * (b j k * (((towerW P N k : ℝ) : ℂ) * a k j
100144                * (((towerW P N j)⁻¹ : ℝ) : ℂ)))
100145          = (((towerW P N j : ℝ) : ℂ) * (((towerW P N j)⁻¹ : ℝ) : ℂ))
100146              * (((towerW P N k : ℝ) : ℂ) * a k j * b j k) := by ring
100147        _ = ((towerW P N k : ℝ) : ℂ) * a k j * b j k := by rw [hinv, one_mul]
100148    rw [Finset.sum_congr rfl (fun k _ => hL k),
100149      Finset.sum_congr rfl (fun j _ => hR j)]
100150    exact Finset.sum_comm
100151  
100152  /-! ## B — a multiplicação à direita no colimite -/
100153  
100154  /-- a multiplicação à direita por y (andar N) no colimite. -/
100155  def rmulPre (P : SiteProfile) {N : ℕ}
100156      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100157      TowerPre P → TowerPre P :=
100158    Quotient.map
100159      (fun q => ⟨N ⊔ q.1, tPush le_sup_right q.2 * tPush le_sup_left y⟩)
100160      (by
100161        rintro q q' hq
100162        have hK : (N ⊔ q.1) ≤ (N ⊔ q.1) ⊔ (N ⊔ q'.1) := le_sup_left
100163        have hK' : (N ⊔ q'.1) ≤ (N ⊔ q.1) ⊔ (N ⊔ q'.1) := le_sup_right
100164        have eq := (towerEqv_iff (x := q) (y := q')
100165          (K := (N ⊔ q.1) ⊔ (N ⊔ q'.1))
100166          (le_sup_right.trans hK) (le_sup_right.trans hK')).mp hq
100167        refine (towerEqv_iff hK hK').mpr ?_
100168        show tPush hK (tPush le_sup_right q.2 * tPush le_sup_left y)
100169          = tPush hK' (tPush le_sup_right q'.2 * tPush le_sup_left y)
100170        rw [tPush_mul, tPush_mul, tPush_trans, tPush_trans, tPush_trans,
100171          tPush_trans, eq])
100172  
100173  theorem rmulPre_tof_at {N M K : ℕ} (hN : N ≤ K) (hM : M ≤ K)
100174      (y : Matrix (chainIdx N) (chainIdx N) ℂ)
100175      (b : Matrix (chainIdx M) (chainIdx M) ℂ) :
100176      rmulPre P y (tof P M b) = tof P K (tPush hM b * tPush hN y) := by
100177    show tof P (N ⊔ M) (tPush le_sup_right b * tPush le_sup_left y)
100178      = tof P K (tPush hM b * tPush hN y)
100179    have hs : N ⊔ M ≤ (N ⊔ M) ⊔ K := le_sup_left
100180    have hk : K ≤ (N ⊔ M) ⊔ K := le_sup_right
100181    rw [tof_eq_iff hs hk]
100182    rw [tPush_mul, tPush_mul, tPush_trans, tPush_trans, tPush_trans, tPush_trans]
100183  
100184  /-- direita comuta com esquerda no pré-nível (associatividade da torre). -/
100185  theorem rmulPre_comm_lmulPre {N M : ℕ}
100186      (x : Matrix (chainIdx N) (chainIdx N) ℂ)
100187      (y : Matrix (chainIdx M) (chainIdx M) ℂ) (v : TowerPre P) :
100188      rmulPre P y (lmulPre P x v) = lmulPre P x (rmulPre P y v) := by
100189    obtain ⟨B, b, rfl⟩ := exists_tof v
100190    have hN : N ≤ N ⊔ M ⊔ B := le_sup_left.trans le_sup_left
100191    have hM : M ≤ N ⊔ M ⊔ B := le_sup_right.trans le_sup_left
100192    have hB : B ≤ N ⊔ M ⊔ B := le_sup_right
100193    have hK : N ⊔ M ⊔ B ≤ N ⊔ M ⊔ B := le_rfl
100194    rw [lmulPre_tof_at hN hB, rmulPre_tof_at hM hK,
100195      rmulPre_tof_at hM hB, lmulPre_tof_at hN hK,
100196      tPush_self, tPush_self, mul_assoc]
100197  
100198  /-! ## C — o bound uniforme da direita -/
100199  
100200  /-- o menor peso do andar N (positivo; finito não-vazio). -/
100201  def wminP (P : SiteProfile) (N : ℕ) : ℝ :=
100202    Finset.univ.inf' Finset.univ_nonempty (towerW P N)
100203  
100204  theorem wminP_pos (P : SiteProfile) (N : ℕ) : 0 < wminP P N := by
100205    obtain ⟨k, _, hk⟩ :=
100206      Finset.exists_mem_eq_inf' Finset.univ_nonempty (towerW P N)
100207    rw [wminP, hk]
100208    exact towerW_pos P N k
100209  
100210  theorem wminP_le (P : SiteProfile) (N : ℕ) (k : chainIdx N) :
100211      wminP P N ≤ towerW P N k := by
100212    unfold wminP
100213    exact Finset.inf'_le _ (Finset.mem_univ k)
100214  
100215  theorem towerW_le_one (P : SiteProfile) (N : ℕ) (k : chainIdx N) :
100216      towerW P N k ≤ 1 := by
100217    have h := towerW_sum P N
100218    have hle : towerW P N k ≤ ∑ i, towerW P N i :=
100219      Finset.single_le_sum (fun i _ => le_of_lt (towerW_pos P N i))
100220        (Finset.mem_univ k)
100221    linarith
100222  
100223  /-- [KERNEL] ★ o bound no andar de origem: ‖b·y‖²_φ ≤ (F(y)/wmin)·‖b‖²_φ. -/
100224  theorem rmul_bound_base (P : SiteProfile) (N : ℕ)
100225      (y b : Matrix (chainIdx N) (chainIdx N) ℂ) :
100226      (tInner P N (b * y) (b * y)).re
100227        ≤ (frobSq y / wminP P N) * (tInner P N b b).re := by
100228    have hw0 := wminP_pos P N
100229    rw [tInner_self_eq, tInner_self_eq, Complex.ofReal_re, Complex.ofReal_re]
100230    set B : ℝ := ∑ l, ∑ j, Complex.normSq (b j l) with hB
100231    -- passo 1: CS por entrada + w_k ≤ 1
100232    have h1 : (∑ k, towerW P N k * ∑ j, Complex.normSq ((b * y) j k))
100233        ≤ ∑ k, (∑ l, Complex.normSq (y l k)) * B := by
100234      apply Finset.sum_le_sum
100235      intro k _
100236      have hjk : (∑ j, Complex.normSq ((b * y) j k))
100237          ≤ ∑ j, (∑ l, Complex.normSq (b j l))
100238              * (∑ l, Complex.normSq (y l k)) := by
100239        apply Finset.sum_le_sum
100240        intro j _
100241        rw [show (b * y) j k = ∑ l, b j l * y l k from Matrix.mul_apply]
100242        exact normSq_sum_mul_le _ _
100243      have hk1 : towerW P N k ≤ 1 := towerW_le_one P N k
100244      have hknn : 0 ≤ towerW P N k := le_of_lt (towerW_pos P N k)
100245      have hnn2 : 0 ≤ (∑ l, Complex.normSq (y l k))
100246          * ∑ j, ∑ l, Complex.normSq (b j l) := by
100247        apply mul_nonneg
100248        · exact Finset.sum_nonneg (fun l _ => Complex.normSq_nonneg _)
100249        · apply Finset.sum_nonneg
100250          intro j _
100251          exact Finset.sum_nonneg (fun l _ => Complex.normSq_nonneg _)
100252      calc towerW P N k * ∑ j, Complex.normSq ((b * y) j k)
100253          ≤ towerW P N k * ∑ j, (∑ l, Complex.normSq (b j l))
100254              * (∑ l, Complex.normSq (y l k)) :=
100255            mul_le_mul_of_nonneg_left hjk hknn
100256        _ = towerW P N k * ((∑ l, Complex.normSq (y l k))
100257              * ∑ j, ∑ l, Complex.normSq (b j l)) := by
100258            rw [← Finset.sum_mul]
100259            ring
100260        _ ≤ 1 * ((∑ l, Complex.normSq (y l k))
100261              * ∑ j, ∑ l, Complex.normSq (b j l)) :=
100262            mul_le_mul_of_nonneg_right hk1 hnn2
100263        _ = (∑ l, Complex.normSq (y l k)) * B := by
100264            rw [one_mul, hB, Finset.sum_comm]
100265    -- passo 2: Σ_k c_k = frobSq y
100266    have h2 : (∑ k, (∑ l, Complex.normSq (y l k)) * B) = frobSq y * B := by
100267      rw [← Finset.sum_mul]
100268      congr 1
100269      rw [frobSq, Finset.sum_comm]
100270    -- passo 3: B ≤ (1/wmin)·‖b‖²_φ
100271    have h3 : B ≤ (1 / wminP P N)
100272        * ∑ l, towerW P N l * ∑ j, Complex.normSq (b j l) := by
100273      rw [hB, Finset.mul_sum]
100274      apply Finset.sum_le_sum
100275      intro l _
100276      have hnn : 0 ≤ ∑ j, Complex.normSq (b j l) :=
100277        Finset.sum_nonneg (fun j _ => Complex.normSq_nonneg _)
100278      have hww : 1 ≤ (1 / wminP P N) * towerW P N l := by
100279        rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ hw0]
100280        simpa using wminP_le P N l
100281      calc (∑ j, Complex.normSq (b j l))
100282          = 1 * ∑ j, Complex.normSq (b j l) := (one_mul _).symm
100283        _ ≤ ((1 / wminP P N) * towerW P N l) * ∑ j, Complex.normSq (b j l) :=
100284            mul_le_mul_of_nonneg_right hww hnn
100285        _ = (1 / wminP P N)
100286              * (towerW P N l * ∑ j, Complex.normSq (b j l)) := by ring
100287    -- fecho
100288    have hFnn : 0 ≤ frobSq y := frobSq_nonneg y
100289    calc (∑ k, towerW P N k * ∑ j, Complex.normSq ((b * y) j k))
100290        ≤ frobSq y * B := le_trans h1 (le_of_eq h2)
100291      _ ≤ frobSq y * ((1 / wminP P N)
100292            * ∑ l, towerW P N l * ∑ j, Complex.normSq (b j l)) :=
100293          mul_le_mul_of_nonneg_left h3 hFnn
100294      _ = (frobSq y / wminP P N)
100295            * ∑ l, towerW P N l * ∑ j, Complex.normSq (b j l) := by
100296          ring
100297  
100298  /-- [KERNEL] ★ o fatiamento espelhado: a fatia da ação DIREITA de y⊗1 é a
100299      ação direita de y na fatia. -/
100300  theorem cSlice_mul_towerStep {M : ℕ} (t s : Fin 2)
100301      (y : Matrix (chainIdx M) (chainIdx M) ℂ)
100302      (c : Matrix (chainIdx (M + 1)) (chainIdx (M + 1)) ℂ) :
100303      cSlice t s (c * towerStep y) = cSlice t s c * y := by
100304    ext j k
100305    rw [cSlice_apply, Matrix.mul_apply, Matrix.mul_apply]
100306    rw [Fintype.sum_prod_type]
100307    refine Finset.sum_congr rfl fun i _ => ?_
100308    have hstep : ∀ u : Fin 2, towerStep y (i, u) (k, s)
100309        = y i k * (if u = s then 1 else 0) := by
100310      intro u
100311      unfold towerStep
100312      rw [kroneckerMap_apply, Matrix.one_apply]
100313    have hterm : ∀ u : Fin 2, c (j, t) (i, u) * towerStep y (i, u) (k, s)
100314        = if u = s then c (j, t) (i, u) * y i k else 0 := by
100315      intro u
100316      rw [hstep u]
100317      by_cases hu : u = s
100318      · rw [if_pos hu, if_pos hu, mul_one]
100319      · rw [if_neg hu, if_neg hu, mul_zero, mul_zero]
100320    rw [Finset.sum_congr rfl (fun u _ => hterm u),
100321      Finset.sum_ite_eq' Finset.univ s (fun u => c (j, t) (i, u) * y i k),
100322      if_pos (Finset.mem_univ s), cSlice_apply]
100323  
100324  /-- [KERNEL] ★★ O BOUND UNIFORME da direita: a constante do andar de ORIGEM
100325      não cresce ao subir (indução de fatiamento espelhada). -/
100326  theorem rmul_bound_push (P : SiteProfile) {N : ℕ}
100327      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100328      ∀ {M : ℕ} (h : N ≤ M) (c : Matrix (chainIdx M) (chainIdx M) ℂ),
100329        (tInner P M (c * tPush h y) (c * tPush h y)).re
100330          ≤ (frobSq y / wminP P N) * (tInner P M c c).re := by
100331    intro M h
100332    induction M, h using Nat.le_induction with
100333    | base =>
100334        intro c
100335        rw [tPush_self]
100336        exact rmul_bound_base P N y c
100337    | succ M hM ih =>
100338        intro c
100339        rw [tPush_succ hM (hM.trans (Nat.le_succ M))]
100340        rw [tInner_self_slice P (c * towerStep (tPush hM y)),
100341          tInner_self_slice P c]
100342        rw [Finset.mul_sum]
100343        apply Finset.sum_le_sum
100344        intro s _
100345        rw [Finset.mul_sum]
100346        apply Finset.sum_le_sum
100347        intro t _
100348        rw [cSlice_mul_towerStep]
100349        have hσ : 0 ≤ siteW (P.w (M + 1)) s :=
100350          le_of_lt (siteW_pos (P.pos (M + 1)) (P.lt_one (M + 1)) s)
100351        calc siteW (P.w (M + 1)) s
100352              * (tInner P M (cSlice t s c * tPush hM y)
100353                  (cSlice t s c * tPush hM y)).re
100354            ≤ siteW (P.w (M + 1)) s * ((frobSq y / wminP P N)
100355                * (tInner P M (cSlice t s c) (cSlice t s c)).re) :=
100356              mul_le_mul_of_nonneg_left (ih (cSlice t s c)) hσ
100357          _ = (frobSq y / wminP P N) * (siteW (P.w (M + 1)) s
100358                * (tInner P M (cSlice t s c) (cSlice t s c)).re) := by ring
100359  
100360  /-! ## D — a direita como operador de B(H_φ) -/
100361  
100362  /-- a direita é LINEAR no colimite. -/
100363  def rmulLin (P : SiteProfile) {N : ℕ}
100364      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100365      TowerPre P →ₗ[ℂ] TowerPre P where
100366    toFun := rmulPre P y
100367    map_add' := by
100368      intro v w
100369      obtain ⟨A, a, rfl⟩ := exists_tof v
100370      obtain ⟨B, b, rfl⟩ := exists_tof w
100371      have hA : A ≤ A ⊔ B := le_sup_left
100372      have hB : B ≤ A ⊔ B := le_sup_right
100373      have hN : N ≤ N ⊔ (A ⊔ B) := le_sup_left
100374      have hAB : A ⊔ B ≤ N ⊔ (A ⊔ B) := le_sup_right
100375      rw [tof_add_at hA hB, rmulPre_tof_at hN hAB,
100376        rmulPre_tof_at hN (hA.trans hAB), rmulPre_tof_at hN (hB.trans hAB),
100377        tof_add_at (le_refl (N ⊔ (A ⊔ B))) (le_refl (N ⊔ (A ⊔ B))),
100378        tPush_self, tPush_self, tPush_add, add_mul, tPush_trans, tPush_trans]
100379    map_smul' := by
100380      intro cc v
100381      obtain ⟨A, a, rfl⟩ := exists_tof v
100382      have hN : N ≤ N ⊔ A := le_sup_left
100383      have hA : A ≤ N ⊔ A := le_sup_right
100384      rw [RingHom.id_apply, tof_smul, rmulPre_tof_at hN hA,
100385        rmulPre_tof_at hN hA, tof_smul, tPush_smul, smul_mul_assoc]
100386  
100387  /-- [KERNEL] ★★ A CONTINUIDADE da direita no colimite inteiro. -/
100388  theorem rmulPre_norm_le {N : ℕ} (y : Matrix (chainIdx N) (chainIdx N) ℂ)
100389      (v : TowerPre P) :
100390      ‖rmulPre P y v‖ ≤ Real.sqrt (frobSq y / wminP P N) * ‖v‖ := by
100391    obtain ⟨M, b, rfl⟩ := exists_tof v
100392    have hN : N ≤ N ⊔ M := le_sup_left
100393    have hM : M ≤ N ⊔ M := le_sup_right
100394    set K := N ⊔ M
100395    set b' := tPush hM b with hb'
100396    have hv : tof P M b = tof P K b' := (tof_tPush hM b).symm
100397    rw [hv, rmulPre_tof_at hN (le_refl K), tPush_self]
100398    have hsq : ‖tof P K (b' * tPush hN y)‖ ^ 2
100399        ≤ (frobSq y / wminP P N) * ‖tof P K b'‖ ^ 2 := by
100400      rw [norm_tof_sq, norm_tof_sq]
100401      exact rmul_bound_push P y hN b'
100402    have h1 : ‖tof P K (b' * tPush hN y)‖
100403        = Real.sqrt (‖tof P K (b' * tPush hN y)‖ ^ 2) :=
100404      (Real.sqrt_sq (norm_nonneg _)).symm
100405    rw [h1]
100406    have hCnn : (0 : ℝ) ≤ frobSq y / wminP P N :=
100407      div_nonneg (frobSq_nonneg y) (le_of_lt (wminP_pos P N))
100408    calc Real.sqrt (‖tof P K (b' * tPush hN y)‖ ^ 2)
100409        ≤ Real.sqrt ((frobSq y / wminP P N) * ‖tof P K b'‖ ^ 2) :=
100410          Real.sqrt_le_sqrt hsq
100411      _ = Real.sqrt (frobSq y / wminP P N) * Real.sqrt (‖tof P K b'‖ ^ 2) :=
100412          Real.sqrt_mul hCnn _
100413      _ = Real.sqrt (frobSq y / wminP P N) * ‖tof P K b'‖ := by
100414          rw [Real.sqrt_sq (norm_nonneg _)]
100415  
100416  /-- a direita como operador CONTÍNUO no pré-Hilbert. -/
100417  def rmulCLM (P : SiteProfile) {N : ℕ}
100418      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100419      TowerPre P →L[ℂ] TowerPre P :=
100420    LinearMap.mkContinuous (rmulLin P y)
100421      (Real.sqrt (frobSq y / wminP P N)) (fun v => rmulPre_norm_le y v)
100422  
100423  /-- ★★ r(y): a direita em B(H_φ), por extensão ao completamento. -/
100424  def rTowerPi (P : SiteProfile) {N : ℕ}
100425      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100426      TowerHilbert P →L[ℂ] TowerHilbert P :=
100427    (rmulCLM P y).completion
100428  
100429  theorem rTowerPi_coe {N : ℕ} (y : Matrix (chainIdx N) (chainIdx N) ℂ)
100430      (v : TowerPre P) :
100431      rTowerPi P y (v : TowerHilbert P)
100432        = ((rmulPre P y v : TowerPre P) : TowerHilbert P) :=
100433    ContinuousLinearMap.completion_apply_coe _ _
100434  
100435  /-- [KERNEL] ★ r(y)Ω = [y]: a órbita direita do Nome é a torre. -/
100436  theorem rTowerPi_omega (N : ℕ) (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100437      rTowerPi P y (hOmega P) = ((tof P N y : TowerPre P) : TowerHilbert P) := by
100438    unfold hOmega
100439    rw [show towerOmega P = tof P 0 1 from rfl, rTowerPi_coe]
100440    congr 1
100441    rw [rmulPre_tof_at (le_refl N) (Nat.zero_le N), tPush_self, tPush_one,
100442      one_mul]
100443  
100444  /-- [KERNEL] ★★ direita comuta com esquerda em B(H_φ). -/
100445  theorem towerPi_comm_rTowerPi {N M : ℕ}
100446      (x : Matrix (chainIdx N) (chainIdx N) ℂ)
100447      (y : Matrix (chainIdx M) (chainIdx M) ℂ) :
100448      towerPi P x * rTowerPi P y = rTowerPi P y * towerPi P x := by
100449    ext c
100450    rw [ContinuousLinearMap.mul_apply, ContinuousLinearMap.mul_apply]
100451    induction c using Completion.induction_on with
100452    | hp => apply isClosed_eq <;> fun_prop
100453    | ih c =>
100454        rw [rTowerPi_coe, towerPi_coe, towerPi_coe, rTowerPi_coe,
100455          rmulPre_comm_lmulPre]
100456  
100457  /-- o empurrão comuta com a torção modular. -/
100458  theorem tPush_modTwist (P : SiteProfile) {N M : ℕ} (h : N ≤ M)
100459      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100460      tPush h (modTwist P y) = modTwist P (tPush h y) := by
100461    induction M, h using Nat.le_induction with
100462    | base => rw [tPush_self, tPush_self]
100463    | succ M hM ih =>
100464        rw [tPush_succ hM (hM.trans (Nat.le_succ M)),
100465          tPush_succ hM (hM.trans (Nat.le_succ M)), ih]
100466        ext jk kl
100467        obtain ⟨j, u⟩ := jk
100468        obtain ⟨k, v⟩ := kl
100469        have hL : towerStep (modTwist P (tPush hM y)) (j, u) (k, v)
100470            = modTwist P (tPush hM y) j k
100471              * (1 : Matrix (Fin 2) (Fin 2) ℂ) u v := by
100472          unfold towerStep
100473          rw [kroneckerMap_apply]
100474        have hS : towerStep (tPush hM y) (k, v) (j, u)
100475            = tPush hM y k j * (1 : Matrix (Fin 2) (Fin 2) ℂ) v u := by
100476          unfold towerStep
100477          rw [kroneckerMap_apply]
100478        rw [hL, modTwist_apply, modTwist_apply, hS]
100479        rw [show towerW P (M + 1) (j, u)
100480            = towerW P M j * siteW (P.w (M + 1)) u from rfl,
100481          show towerW P (M + 1) (k, v)
100482            = towerW P M k * siteW (P.w (M + 1)) v from rfl]
100483        by_cases huv : u = v
100484        · subst huv
100485          simp only [Matrix.one_apply_eq, mul_one]
100486          have hs0 : ((siteW (P.w (M + 1)) u : ℝ) : ℂ) ≠ 0 :=
100487            Complex.ofReal_ne_zero.mpr
100488              (ne_of_gt (siteW_pos (P.pos (M + 1)) (P.lt_one (M + 1)) u))
100489          have hk0 : ((towerW P M k : ℝ) : ℂ) ≠ 0 :=
100490            Complex.ofReal_ne_zero.mpr (ne_of_gt (towerW_pos P M k))
100491          push_cast [mul_inv]
100492          field_simp
100493          try ring
100494        · have h1 : (1 : Matrix (Fin 2) (Fin 2) ℂ) u v = 0 := by
100495            rw [Matrix.one_apply, if_neg huv]
100496          have h2 : (1 : Matrix (Fin 2) (Fin 2) ℂ) v u = 0 := by
100497            rw [Matrix.one_apply, if_neg (fun h' => huv h'.symm)]
100498          rw [h1, h2, mul_zero, mul_zero, star_zero, mul_zero, zero_mul]
100499  
100500  /-- [KERNEL] ★★ O ADJUNTO MODULAR: adjoint(r_y) = r_{ρy†ρ⁻¹} — via KMS. -/
100501  theorem rTowerPi_star (N : ℕ) (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100502      rTowerPi P (modTwist P y)
100503        = ContinuousLinearMap.adjoint (rTowerPi P y) := by
100504    refine ((ContinuousLinearMap.eq_adjoint_iff _ _).mpr ?_)
100505    intro u v
100506    induction u, v using Completion.induction_on₂ with
100507    | hp => apply isClosed_eq <;> fun_prop
100508    | ih u v =>
100509        rw [rTowerPi_coe, rTowerPi_coe, Completion.inner_coe,
100510          Completion.inner_coe]
100511        obtain ⟨A, a, rfl⟩ := exists_tof u
100512        obtain ⟨B, b, rfl⟩ := exists_tof v
100513        have hN : N ≤ N ⊔ A ⊔ B := le_sup_left.trans le_sup_left
100514        have hA : A ≤ N ⊔ A ⊔ B := le_sup_right.trans le_sup_left
100515        have hB : B ≤ N ⊔ A ⊔ B := le_sup_right
100516        show innerPre P (rmulPre P (modTwist P y) (tof P A a)) (tof P B b)
100517          = innerPre P (tof P A a) (rmulPre P y (tof P B b))
100518        rw [rmulPre_tof_at hN hA, rmulPre_tof_at hN hB,
100519          innerPre_tof_at (le_refl (N ⊔ A ⊔ B)) hB, tPush_self,
100520          innerPre_tof_at hA (le_refl (N ⊔ A ⊔ B)), tPush_self,
100521          tPush_modTwist]
100522        unfold tInner
100523        rw [Matrix.conjTranspose_mul]
100524        have hassoc1 : (modTwist P (tPush hN y))ᴴ * (tPush hA a)ᴴ * tPush hB b
100525            = (modTwist P (tPush hN y))ᴴ * ((tPush hA a)ᴴ * tPush hB b) := by
100526          noncomm_ring
100527        rw [hassoc1,
100528          tState_kms P (N ⊔ A ⊔ B) ((modTwist P (tPush hN y))ᴴ)
100529            ((tPush hA a)ᴴ * tPush hB b),
100530          rho_conj_modTwist_star P (tPush hN y)]
100531        congr 1
100532        noncomm_ring
100533  
100534  /-- [KERNEL] ★★★ r(y) ∈ π(torre)′: comuta com toda esquerda e sua estrela
100535      é OUTRA direita (o adjunto modular) — o comutante é habitado. -/
100536  theorem rTowerPi_mem_commutant {N : ℕ}
100537      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100538      rTowerPi P y ∈ StarSubalgebra.centralizer ℂ (towerImage P) := by
100539    rw [StarSubalgebra.mem_centralizer_iff]
100540    rintro T ⟨M, x, rfl⟩
100541    constructor
100542    · exact towerPi_comm_rTowerPi x y
100543    · rw [ContinuousLinearMap.star_eq_adjoint, ← towerPi_star]
100544      exact towerPi_comm_rTowerPi xᴴ y
100545  
100546  /-- [KERNEL] ★★ TODO elemento do fator comuta com toda direita (M_TGL é o
100547      duplo centralizador; a direita vive no primeiro). -/
100548  theorem factor_comm_rTowerPi {A : TowerHilbert P →L[ℂ] TowerHilbert P}
100549      (hA : A ∈ theFactorObject P) {N : ℕ}
100550      (y : Matrix (chainIdx N) (chainIdx N) ℂ) :
100551      A * rTowerPi P y = rTowerPi P y * A := by
100552    have hA' : A ∈ StarSubalgebra.centralizer ℂ
100553        ((StarSubalgebra.centralizer ℂ (towerImage P) :
100554          StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) :
100555            Set (TowerHilbert P →L[ℂ] TowerHilbert P)) := hA
````
