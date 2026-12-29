<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 27 de 484 · reading edition, part 27 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 31.779 a 33.076 do um.py; bytes [1932731, 2003632) da fonte (o original exato desta faixa: `curl -L -r 1932731-2003631 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0026.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0028.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0027.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
 31779  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 31780  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 31781  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 31782  -- ---------------------------------------------------------------------
 31783  import TGLExt.PeriodAveragePrefix
 31784  import Mathlib.Analysis.SpecificLimits.Basic
 31785  
 31786  set_option autoImplicit false
 31787  
 31788  namespace ChatgptAudit.Aperiodic046
 31789  
 31790  open TGLExt Matrix MeasureTheory Filter
 31791  open scoped Topology
 31792  
 31793  noncomputable section
 31794  
 31795  /-- The normalized interval average of one modular phase. No period is specified. -/
 31796  def phaseAverage (T r : ℝ) : ℂ :=
 31797    T⁻¹ • (∫ t in (0 : ℝ)..T, modularPhase t r)
 31798  
 31799  /-- The zero frequency survives every nondegenerate averaging interval. -/
 31800  theorem phase_average_zero (T : ℝ) (hT : T ≠ 0) :
 31801      phaseAverage T 0 = 1 := by
 31802    have hz (t : ℝ) : modularPhase t 0 = 1 := by
 31803      simp [modularPhase]
 31804    unfold phaseAverage
 31805    simp_rw [hz]
 31806    rw [intervalIntegral.integral_const, sub_zero, smul_smul,
 31807      inv_mul_cancel₀ hT, one_smul]
 31808  
 31809  /-- An exact primitive for a nonzero frequency; no endpoint phase is assumed. -/
 31810  theorem integral_phase_nonzero (T r : ℝ) (hr : r ≠ 0) :
 31811      (∫ t in (0 : ℝ)..T, modularPhase t r) =
 31812        (modularPhase T r - 1) / ((r : ℂ) * Complex.I) := by
 31813    have hc : (r : ℂ) * Complex.I ≠ 0 :=
 31814      mul_ne_zero (by exact_mod_cast hr) Complex.I_ne_zero
 31815    have he (t : ℝ) :
 31816        modularPhase t r = Complex.exp (((r : ℂ) * Complex.I) * t) := by
 31817      unfold modularPhase
 31818      congr 1
 31819      push_cast
 31820      ring
 31821    simp_rw [he]
 31822    rw [integral_exp_mul_complex hc]
 31823    simp only [Complex.ofReal_zero, mul_zero, Complex.exp_zero]
 31824  
 31825  /-- The nonresonant average is bounded by an explicit inverse-length estimate. -/
 31826  theorem phase_average_norm_le (T r : ℝ) (hT : 0 < T) (hr : r ≠ 0) :
 31827      ‖phaseAverage T r‖ ≤ T⁻¹ * (2 / |r|) := by
 31828    have hn : ‖modularPhase T r - 1‖ ≤ 2 := by
 31829      calc
 31830        ‖modularPhase T r - 1‖ ≤ ‖modularPhase T r‖ + ‖(1 : ℂ)‖ :=
 31831          norm_sub_le _ _
 31832        _ = 2 := by rw [modularPhase_norm, norm_one]; norm_num
 31833    have hd : ‖(r : ℂ) * Complex.I‖ = |r| := by simp
 31834    calc
 31835      ‖phaseAverage T r‖ = T⁻¹ * (‖modularPhase T r - 1‖ / |r|) := by
 31836        rw [phaseAverage, integral_phase_nonzero T r hr, norm_smul,
 31837          norm_div, hd, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hT)]
 31838      _ ≤ T⁻¹ * (2 / |r|) :=
 31839        mul_le_mul_of_nonneg_left
 31840          (div_le_div_of_nonneg_right hn (abs_nonneg r)) (inv_nonneg.mpr hT.le)
 31841  
 31842  /-- Cesaro cancellation at every nonzero real frequency. -/
 31843  theorem phase_average_nonzero_limit (r : ℝ) (hr : r ≠ 0) :
 31844      Tendsto (fun n : ℕ => phaseAverage ((n : ℝ) + 1) r)
 31845        atTop (𝓝 0) := by
 31846    apply squeeze_zero_norm (fun n : ℕ => phase_average_norm_le ((n : ℝ) + 1) r
 31847      (by positivity) hr)
 31848    have hi : Tendsto (fun n : ℕ => ((n : ℝ) + 1)⁻¹) atTop (𝓝 0) := by
 31849      simpa only [one_div] using
 31850        (tendsto_one_div_add_atTop_nhds_zero_nat :
 31851          Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝 0))
 31852    simpa only [zero_mul] using hi.mul_const (2 / |r|)
 31853  
 31854  /-- Resonant and nonresonant frequencies are handled without a common period. -/
 31855  theorem phase_average_limit (r : ℝ) :
 31856      Tendsto (fun n : ℕ => phaseAverage ((n : ℝ) + 1) r)
 31857        atTop (𝓝 (if r = 0 then 1 else 0)) := by
 31858    by_cases hr : r = 0
 31859    · rw [if_pos hr]
 31860      subst r
 31861      have he : (fun n : ℕ => phaseAverage ((n : ℝ) + 1) 0) =
 31862          fun _ : ℕ => (1 : ℂ) := by
 31863        funext n
 31864        exact phase_average_zero _ (ne_of_gt (by positivity))
 31865      rw [he]
 31866      exact tendsto_const_nhds
 31867    · rw [if_neg hr]
 31868      exact phase_average_nonzero_limit r hr
 31869  
 31870  /-- The finite matrix average of the actual local modular flow. -/
 31871  def flowAverage (P : SiteProfile) (T : ℝ) (N : ℕ)
 31872      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 31873      Matrix (chainIdx N) (chainIdx N) ℂ :=
 31874    T⁻¹ • (∫ t in (0 : ℝ)..T, flowLevel P t N a)
 31875  
 31876  theorem flow_average_entry (P : SiteProfile) (T : ℝ) (N : ℕ)
 31877      (a : Matrix (chainIdx N) (chainIdx N) ℂ) (i j : chainIdx N) :
 31878      flowAverage P T N a i j =
 31879        phaseAverage T (Real.log (towerW P N i) - Real.log (towerW P N j)) *
 31880          a i j := by
 31881    have hi := (matrixEntryCLM N i j).intervalIntegral_comp_comm (μ := volume)
 31882      ((flowLevel_continuous (P := P) N a).intervalIntegrable 0 T)
 31883    change (∫ t in (0 : ℝ)..T, flowLevel P t N a i j) =
 31884      (∫ t in (0 : ℝ)..T, flowLevel P t N a) i j at hi
 31885    change T⁻¹ • ((∫ t in (0 : ℝ)..T, flowLevel P t N a) i j) = _
 31886    rw [← hi]
 31887    simp only [flowLevel, intervalIntegral.integral_mul_const]
 31888    rw [phaseAverage, smul_mul_assoc]
 31889  
 31890  /-- The whole finite matrix converges to spectral pinching, including degenerate blocks. -/
 31891  theorem flow_average_limit (P : SiteProfile) (N : ℕ)
 31892      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 31893      Tendsto (fun n : ℕ => flowAverage P ((n : ℝ) + 1) N a)
 31894        atTop (𝓝 (specExpect (towerW P N) a)) := by
 31895    apply tendsto_pi_nhds.mpr
 31896    intro i
 31897    apply tendsto_pi_nhds.mpr
 31898    intro j
 31899    have he : Real.log (towerW P N i) - Real.log (towerW P N j) = 0 ↔
 31900        towerW P N i = towerW P N j := by
 31901      rw [sub_eq_zero]
 31902      exact ⟨Real.log_injOn_pos (towerW_pos P N i) (towerW_pos P N j),
 31903        congrArg Real.log⟩
 31904    have h := (phase_average_limit
 31905      (Real.log (towerW P N i) - Real.log (towerW P N j))).mul_const (a i j)
 31906    by_cases hij : towerW P N i = towerW P N j
 31907    · have hr := he.mpr hij
 31908      rw [if_pos hr, one_mul] at h
 31909      simpa only [flow_average_entry, specExpect, Matrix.of_apply, if_pos hij] using h
 31910    · have hr : Real.log (towerW P N i) - Real.log (towerW P N j) ≠ 0 :=
 31911        fun hzero => hij (he.mp hzero)
 31912      rw [if_neg hr, zero_mul] at h
 31913      simpa only [flow_average_entry, specExpect, Matrix.of_apply, if_neg hij] using h
 31914  
 31915  /-- The finite matrix average is exactly the average of its existing GNS image. -/
 31916  theorem local_average_eq_embedding (P : SiteProfile) (T : ℝ) (N : ℕ)
 31917      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 31918      T⁻¹ • (∫ t in (0 : ℝ)..T, modularFlow P t (levelEmbedding P N a)) =
 31919        levelEmbeddingCLM P N (flowAverage P T N a) := by
 31920    have h (t : ℝ) : modularFlow P t (levelEmbedding P N a) =
 31921        levelEmbeddingCLM P N (flowLevel P t N a) := by
 31922      change modularFlow P t ((tof P N a : TowerPre P) : TowerHilbert P) = _
 31923      rw [modularFlow_coe, flowPre_tof]
 31924      rfl
 31925    simp_rw [h]
 31926    rw [(levelEmbeddingCLM P N).intervalIntegral_comp_comm
 31927      ((flowLevel_continuous (P := P) N a).intervalIntegrable 0 T),
 31928      flowAverage, (levelEmbeddingCLM P N).map_smul_of_tower]
 31929  
 31930  /-- Local GNS vectors have an aperiodic Cesaro limit; this is not an expectation on M. -/
 31931  theorem local_average_limit (P : SiteProfile) (N : ℕ)
 31932      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 31933      Tendsto
 31934        (fun n : ℕ => ((n : ℝ) + 1)⁻¹ •
 31935          (∫ t in (0 : ℝ)..((n : ℝ) + 1),
 31936            modularFlow P t (levelEmbedding P N a)))
 31937        atTop (𝓝 (levelEmbedding P N (specExpect (towerW P N) a))) := by
 31938    have h := ((levelEmbeddingCLM P N).continuous.tendsto
 31939      (specExpect (towerW P N) a)).comp (flow_average_limit P N a)
 31940    have he : levelEmbeddingCLM P N (specExpect (towerW P N) a) =
 31941        levelEmbedding P N (specExpect (towerW P N) a) := rfl
 31942    rw [he] at h
 31943    apply h.congr'
 31944    exact Filter.Eventually.of_forall (fun n =>
 31945      (local_average_eq_embedding P ((n : ℝ) + 1) N a).symm)
 31946  
 31947  #print axioms phaseAverage
 31948  #print axioms phase_average_zero
 31949  #print axioms integral_phase_nonzero
 31950  #print axioms phase_average_norm_le
 31951  #print axioms phase_average_nonzero_limit
 31952  #print axioms phase_average_limit
 31953  #print axioms flowAverage
 31954  #print axioms flow_average_entry
 31955  #print axioms flow_average_limit
 31956  #print axioms local_average_eq_embedding
 31957  #print axioms local_average_limit
 31958  
 31959  end
 31960  
 31961  end ChatgptAudit.Aperiodic046
 31962  ''',
 31963      "TGLExt/BoundedOmegaLimit.lean":
 31964  r'''-- ---------------------------------------------------------------------
 31965  -- PEDRA DA BANCADA CHATGPT — ENTREGA_046 (06-07/09/2026), transposta em 07/09/2026
 31966  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 31967  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 31968  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 31969  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 31970  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 31971  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 31972  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 31973  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 31974  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 31975  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 31976  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 31977  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 31978  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 31979  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 31980  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 31981  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 31982  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 31983  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 31984  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 31985  --     da area (9/10 vs 1377/1250 no 2o par).
 31986  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 31987  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 31988  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 31989  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 31990  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 31991  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 31992  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 31993  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 31994  -- ---------------------------------------------------------------------
 31995  import TGLExt.TomitaClosability
 31996  import Mathlib.Analysis.Normed.Operator.Completeness
 31997  import Mathlib.Topology.MetricSpace.Cauchy
 31998  
 31999  set_option autoImplicit false
 32000  set_option maxHeartbeats 1200000
 32001  
 32002  namespace ChatgptAudit.Aperiodic046
 32003  
 32004  open TGLExt Filter
 32005  open scoped Topology
 32006  
 32007  noncomputable section
 32008  
 32009  /-- Convergence on the cyclic vector propagates to each local right orbit. -/
 32010  theorem omega_limit_on_local (P : SiteProfile)
 32011      (C : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P)
 32012      (hmem : ∀ n, C n ∈ theFactorObject P)
 32013      (z : TowerHilbert P)
 32014      (hz : Tendsto (fun n => C n (hOmega P)) atTop (𝓝 z))
 32015      (N : ℕ) (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 32016      Tendsto
 32017        (fun n => C n ((tof P N a : TowerPre P) : TowerHilbert P))
 32018        atTop (𝓝 (rTowerPi P a z)) := by
 32019    rw [← rTowerPi_omega (P := P) N a]
 32020    have he : (fun n => C n (rTowerPi P a (hOmega P))) =
 32021        (fun n => rTowerPi P a (C n (hOmega P))) := by
 32022      funext n
 32023      simpa only [mul_apply_eq_comp] using
 32024        congrArg (fun A : TowerHilbert P →L[ℂ] TowerHilbert P => A (hOmega P))
 32025          (factor_comm_rTowerPi (hmem n) a)
 32026    rw [he]
 32027    exact ((rTowerPi P a).continuous.tendsto z).comp hz
 32028  
 32029  /-- A common operator bound extends local Cauchy convergence to every Hilbert vector. -/
 32030  theorem bounded_local_cauchy (P : SiteProfile)
 32031      (C : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P)
 32032      (bound : ℝ) (hbound : 0 ≤ bound)
 32033      (hnorm : ∀ n, ‖C n‖ ≤ bound)
 32034      (hlocal : ∀ w : TowerPre P,
 32035        CauchySeq (fun n => C n (w : TowerHilbert P)))
 32036      (v : TowerHilbert P) :
 32037      CauchySeq (fun n => C n v) := by
 32038    apply Metric.cauchySeq_iff.mpr
 32039    intro ε hε
 32040    have hden : 0 < 4 * (bound + 1) := by positivity
 32041    obtain ⟨w, hw⟩ := (towerPre_denseRange (P := P)).exists_dist_lt v
 32042      (div_pos hε hden)
 32043    have hshort : bound * dist v (w : TowerHilbert P) < ε / 4 := by
 32044      have hmul := (lt_div_iff₀ hden).mp hw
 32045      nlinarith [(dist_nonneg : 0 ≤ dist v (w : TowerHilbert P))]
 32046    obtain ⟨N, hN⟩ := Metric.cauchySeq_iff.mp (hlocal w) (ε / 2) (by positivity)
 32047    refine ⟨N, ?_⟩
 32048    intro m hm n hn
 32049    have hmshort : dist (C m v) (C m (w : TowerHilbert P)) < ε / 4 :=
 32050      lt_of_le_of_lt
 32051        ((C m).dist_le_opNorm v (w : TowerHilbert P) |>.trans
 32052          (mul_le_mul_of_nonneg_right (hnorm m)
 32053            (dist_nonneg : 0 ≤ dist v (w : TowerHilbert P)))) hshort
 32054    have hnshort : dist (C n (w : TowerHilbert P)) (C n v) < ε / 4 := by
 32055      rw [dist_comm]
 32056      exact lt_of_le_of_lt
 32057        ((C n).dist_le_opNorm v (w : TowerHilbert P) |>.trans
 32058          (mul_le_mul_of_nonneg_right (hnorm n)
 32059            (dist_nonneg : 0 ≤ dist v (w : TowerHilbert P)))) hshort
 32060    have hmid := hN m hm n hn
 32061    have htri := dist_triangle (C m v) (C m (w : TowerHilbert P)) (C n v)
 32062    have htri' := dist_triangle (C m (w : TowerHilbert P))
 32063      (C n (w : TowerHilbert P)) (C n v)
 32064    linarith
 32065  
 32066  /-- Strong limits preserve a fixed commutation relation, without a norm limit. -/
 32067  theorem strong_limit_commutes (P : SiteProfile)
 32068      (C : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P)
 32069      (B Y : TowerHilbert P →L[ℂ] TowerHilbert P)
 32070      (hlim : ∀ v, Tendsto (fun n => C n v) atTop (𝓝 (B v)))
 32071      (hcomm : ∀ n, Y * C n = C n * Y) :
 32072      Y * B = B * Y := by
 32073    ext v
 32074    change Y (B v) = B (Y v)
 32075    have he : (fun n => Y (C n v)) = (fun n => C n (Y v)) := by
 32076      funext n
 32077      simpa only [mul_apply_eq_comp] using
 32078        congrArg (fun A : TowerHilbert P →L[ℂ] TowerHilbert P => A v) (hcomm n)
 32079    have hl := (Y.continuous.tendsto (B v)).comp (hlim v)
 32080    change Tendsto (fun n => Y (C n v)) atTop (𝓝 (Y (B v))) at hl
 32081    rw [he] at hl
 32082    exact tendsto_nhds_unique hl (hlim (Y v))
 32083  
 32084  /-- Membership in the factor passes to a strong limit through its defining bicommutant. -/
 32085  theorem factor_mem_of_strong_limit (P : SiteProfile)
 32086      (C : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P)
 32087      (B : TowerHilbert P →L[ℂ] TowerHilbert P)
 32088      (hmem : ∀ n, C n ∈ theFactorObject P)
 32089      (hlim : ∀ v, Tendsto (fun n => C n v) atTop (𝓝 (B v))) :
 32090      B ∈ theFactorObject P := by
 32091    change B ∈ StarSubalgebra.centralizer ℂ
 32092      ((StarSubalgebra.centralizer ℂ (towerImage P) :
 32093        StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set _)
 32094    rw [StarSubalgebra.mem_centralizer_iff]
 32095    intro Y hY
 32096    have hc (n : ℕ) : Y * C n = C n * Y ∧ star Y * C n = C n * star Y := by
 32097      have hn := hmem n
 32098      change C n ∈ StarSubalgebra.centralizer ℂ
 32099        ((StarSubalgebra.centralizer ℂ (towerImage P) :
 32100          StarSubalgebra ℂ (TowerHilbert P →L[ℂ] TowerHilbert P)) : Set _) at hn
 32101      rw [StarSubalgebra.mem_centralizer_iff] at hn
 32102      exact hn Y hY
 32103    exact ⟨strong_limit_commutes P C B Y hlim (fun n => (hc n).1),
 32104      strong_limit_commutes P C B (star Y) hlim (fun n => (hc n).2)⟩
 32105  
 32106  /-- Construct a bounded operator in the factor from a bounded sequence and its limit on Ω.
 32107  The strong limit and the operator itself are conclusions, not inputs. -/
 32108  theorem bounded_omega_limit_lift (P : SiteProfile)
 32109      (C : ℕ → TowerHilbert P →L[ℂ] TowerHilbert P)
 32110      (bound : ℝ) (hbound : 0 ≤ bound)
 32111      (hmem : ∀ n, C n ∈ theFactorObject P)
 32112      (hnorm : ∀ n, ‖C n‖ ≤ bound)
 32113      (z : TowerHilbert P)
 32114      (hz : Tendsto (fun n => C n (hOmega P)) atTop (𝓝 z)) :
 32115      ∃ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 32116        B ∈ theFactorObject P ∧ ‖B‖ ≤ bound ∧ B (hOmega P) = z ∧
 32117        ∀ v, Tendsto (fun n => C n v) atTop (𝓝 (B v)) := by
 32118    have hlocal (w : TowerPre P) :
 32119        CauchySeq (fun n => C n (w : TowerHilbert P)) := by
 32120      obtain ⟨N, a, rfl⟩ := exists_tof w
 32121      exact (omega_limit_on_local P C hmem z hz N a).cauchySeq
 32122    have hex (v : TowerHilbert P) :
 32123        ∃ y, Tendsto (fun n => C n v) atTop (𝓝 y) :=
 32124      cauchySeq_tendsto_of_complete
 32125        (bounded_local_cauchy P C bound hbound hnorm hlocal v)
 32126    choose f hf using hex
 32127    have hrange : Bornology.IsBounded (Set.range C) := by
 32128      refine isBounded_iff_forall_norm_le.mpr ⟨bound, ?_⟩
 32129      rintro D ⟨n, rfl⟩
 32130      exact hnorm n
 32131    let B : TowerHilbert P →L[ℂ] TowerHilbert P :=
 32132      ContinuousLinearMap.ofTendstoOfBoundedRange f C (tendsto_pi_nhds.mpr hf) hrange
 32133    have hBlim (v : TowerHilbert P) :
 32134        Tendsto (fun n => C n v) atTop (𝓝 (B v)) := hf v
 32135    have hBnorm : ‖B‖ ≤ bound := by
 32136      apply B.opNorm_le_bound hbound
 32137      intro v
 32138      exact le_of_tendsto (hBlim v).norm
 32139        (Filter.Eventually.of_forall fun n => (C n).le_of_opNorm_le (hnorm n) v)
 32140    exact ⟨B, factor_mem_of_strong_limit P C B hmem hBlim, hBnorm,
 32141      tendsto_nhds_unique (hBlim (hOmega P)) hz, hBlim⟩
 32142  
 32143  /-- The constructed factor element is uniquely determined by its value on Ω. -/
 32144  theorem omega_lift_unique (P : SiteProfile)
 32145      (B D : TowerHilbert P →L[ℂ] TowerHilbert P)
 32146      (hB : B ∈ theFactorObject P) (hD : D ∈ theFactorObject P)
 32147      (z : TowerHilbert P) (hBz : B (hOmega P) = z) (hDz : D (hOmega P) = z) :
 32148      B = D := by
 32149    apply sub_eq_zero.mp
 32150    apply factor_omega_separating ((theFactorObject P).sub_mem hB hD)
 32151    change B (hOmega P) - D (hOmega P) = 0
 32152    rw [hBz, hDz, sub_self]
 32153  
 32154  #print axioms omega_limit_on_local
 32155  #print axioms bounded_local_cauchy
 32156  #print axioms strong_limit_commutes
 32157  #print axioms factor_mem_of_strong_limit
 32158  #print axioms bounded_omega_limit_lift
 32159  #print axioms omega_lift_unique
 32160  
 32161  end
 32162  
 32163  end ChatgptAudit.Aperiodic046
 32164  ''',
 32165      "TGLExt/AperiodicVectorAverage.lean":
 32166  r'''-- ---------------------------------------------------------------------
 32167  -- PEDRA DA BANCADA CHATGPT — ENTREGA_046 (06-07/09/2026), transposta em 07/09/2026
 32168  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 32169  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 32170  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 32171  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 32172  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 32173  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 32174  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 32175  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 32176  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 32177  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 32178  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 32179  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 32180  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 32181  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 32182  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 32183  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 32184  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 32185  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 32186  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 32187  --     da area (9/10 vs 1377/1250 no 2o par).
 32188  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 32189  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 32190  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 32191  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 32192  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 32193  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 32194  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 32195  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 32196  -- ---------------------------------------------------------------------
 32197  import TGLExt.AperiodicPhaseAverage
 32198  import TGLExt.BoundedOmegaLimit
 32199  
 32200  set_option autoImplicit false
 32201  set_option maxHeartbeats 1200000
 32202  
 32203  namespace ChatgptAudit.Aperiodic046
 32204  
 32205  open TGLExt MeasureTheory Filter
 32206  open scoped Topology
 32207  
 32208  noncomputable section
 32209  
 32210  /-- A normalized interval average of the actual modular flow on Hilbert vectors. -/
 32211  def modularAverageVector (P : SiteProfile) (T : ℝ)
 32212      (v : TowerHilbert P) : TowerHilbert P :=
 32213    T⁻¹ • ∫ t in (0 : ℝ)..T, modularFlow P t v
 32214  
 32215  theorem modular_average_vector_add (P : SiteProfile) (T : ℝ)
 32216      (v w : TowerHilbert P) :
 32217      modularAverageVector P T (v+w) =
 32218        modularAverageVector P T v + modularAverageVector P T w := by
 32219    simp only [modularAverageVector, modularFlow_add]
 32220    rw [intervalIntegral.integral_add
 32221      ((modularFlow_strongly_continuous v).intervalIntegrable 0 T)
 32222      ((modularFlow_strongly_continuous w).intervalIntegrable 0 T), smul_add]
 32223  
 32224  theorem modular_average_vector_smul (P : SiteProfile) (T : ℝ)
 32225      (c : ℂ) (v : TowerHilbert P) :
 32226      modularAverageVector P T (c • v) = c • modularAverageVector P T v := by
 32227    simp only [modularAverageVector, modularFlow_smul, intervalIntegral.integral_smul]
 32228    exact smul_comm _ _ _
 32229  
 32230  /-- This vector estimate, rather than an estimate only on AΩ, permits dense approximation. -/
 32231  theorem modular_average_vector_bound (P : SiteProfile) (T : ℝ) (hT : 0 < T)
 32232      (v : TowerHilbert P) :
 32233      ‖modularAverageVector P T v‖ ≤ ‖v‖ := by
 32234    have hb := intervalIntegral.norm_integral_le_of_norm_le_const
 32235      (a := (0 : ℝ)) (b := T)
 32236      (fun t _ => le_of_eq (modularFlow_norm (P := P) t v))
 32237    simp only [sub_zero, abs_of_pos hT] at hb
 32238    calc
 32239      ‖modularAverageVector P T v‖ =
 32240          T⁻¹ * ‖∫ t in (0 : ℝ)..T, modularFlow P t v‖ := by
 32241        rw [modularAverageVector, norm_smul, Real.norm_eq_abs,
 32242          abs_of_pos (inv_pos.mpr hT)]
 32243      _ ≤ T⁻¹ * (‖v‖ * T) :=
 32244        mul_le_mul_of_nonneg_left hb (le_of_lt (inv_pos.mpr hT))
 32245      _ = ‖v‖ := by field_simp
 32246  
 32247  /-- The vector average as a complex continuous linear contraction. -/
 32248  def modularVectorAverage (P : SiteProfile) (T : ℝ) (hT : 0 < T) :
 32249      TowerHilbert P →L[ℂ] TowerHilbert P :=
 32250    ({ toFun := modularAverageVector P T
 32251       map_add' := modular_average_vector_add P T
 32252       map_smul' := fun c v => modular_average_vector_smul P T c v } :
 32253      TowerHilbert P →ₗ[ℂ] TowerHilbert P).mkContinuous 1
 32254        (fun v => by
 32255          change ‖modularAverageVector P T v‖ ≤ 1 * ‖v‖
 32256          simpa only [one_mul] using modular_average_vector_bound P T hT v)
 32257  
 32258  theorem modular_vector_average_apply (P : SiteProfile) (T : ℝ) (hT : 0 < T)
 32259      (v : TowerHilbert P) :
 32260      modularVectorAverage P T hT v =
 32261        T⁻¹ • ∫ t in (0 : ℝ)..T, modularFlow P t v := rfl
 32262  
 32263  theorem modular_vector_average_norm_le_one (P : SiteProfile) (T : ℝ) (hT : 0 < T) :
 32264      ‖modularVectorAverage P T hT‖ ≤ 1 := by
 32265    apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
 32266    intro v
 32267    change ‖modularAverageVector P T v‖ ≤ 1 * ‖v‖
 32268    simpa only [one_mul] using modular_average_vector_bound P T hT v
 32269  
 32270  /-- Local convergence is spectral pinching, with no common phase period. -/
 32271  theorem modular_vector_average_local_limit (P : SiteProfile) (N : ℕ)
 32272      (a : Matrix (chainIdx N) (chainIdx N) ℂ) :
 32273      Tendsto
 32274        (fun n : ℕ => modularVectorAverage P ((n : ℝ)+1) (by positivity)
 32275          (levelEmbedding P N a))
 32276        atTop (𝓝 (levelEmbedding P N (specExpect (towerW P N) a))) := by
 32277    simpa only [modular_vector_average_apply] using local_average_limit P N a
 32278  
 32279  /-- The uniform contraction bound extends Cauchy convergence from the dense pre-Hilbert space. -/
 32280  theorem modular_vector_average_cauchy (P : SiteProfile) (v : TowerHilbert P) :
 32281      CauchySeq
 32282        (fun n : ℕ => modularVectorAverage P ((n : ℝ)+1) (by positivity) v) := by
 32283    apply bounded_local_cauchy P
 32284      (fun n : ℕ => modularVectorAverage P ((n : ℝ)+1) (by positivity))
 32285      1 (by norm_num)
 32286      (fun n => modular_vector_average_norm_le_one P ((n : ℝ)+1) (by positivity))
 32287      ?_ v
 32288    intro w
 32289    obtain ⟨N, a, rfl⟩ := exists_tof w
 32290    change CauchySeq
 32291      (fun n : ℕ => modularVectorAverage P ((n : ℝ)+1) (by positivity)
 32292        (levelEmbedding P N a))
 32293    exact (modular_vector_average_local_limit P N a).cauchySeq
 32294  
 32295  /-- The Hilbert limit is constructed by completeness for every vector. -/
 32296  theorem modular_vector_average_limit_exists (P : SiteProfile) (v : TowerHilbert P) :
 32297      ∃ z : TowerHilbert P,
 32298        Tendsto
 32299          (fun n : ℕ => modularVectorAverage P ((n : ℝ)+1) (by positivity) v)
 32300          atTop (𝓝 z) :=
 32301    cauchySeq_tendsto_of_complete (modular_vector_average_cauchy P v)
 32302  
 32303  /-- Conjugation averages on Ω are exactly the vector averages of AΩ. -/
 32304  theorem period_average_omega_eq_vector_average (P : SiteProfile) (T : ℝ)
 32305      (hT : 0 < T) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 32306      periodAverage P T hT A (hOmega P) =
 32307        modularVectorAverage P T hT (A (hOmega P)) := by
 32308    change T⁻¹ • (∫ t in (0 : ℝ)..T, modularConjugation P t A (hOmega P)) =
 32309      T⁻¹ • (∫ t in (0 : ℝ)..T, modularFlow P t (A (hOmega P)))
 32310    congr 1
 32311    apply intervalIntegral.integral_congr
 32312    intro t _
 32313    change modularFlow P t (A (modularFlow P (-t) (hOmega P))) =
 32314      modularFlow P t (A (hOmega P))
 32315    rw [modularFlow_fixes_omega]
 32316  
 32317  /-- Aperiodic convergence on Ω follows without assuming A belongs to the factor. -/
 32318  theorem aperiodic_average_omega_limit (P : SiteProfile)
 32319      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 32320      ∃ z : TowerHilbert P,
 32321        Tendsto
 32322          (fun n : ℕ => periodAverage P ((n : ℝ)+1) (by positivity) A (hOmega P))
 32323          atTop (𝓝 z) := by
 32324    obtain ⟨z, hz⟩ := modular_vector_average_limit_exists P (A (hOmega P))
 32325    refine ⟨z, ?_⟩
 32326    simpa only [period_average_omega_eq_vector_average] using hz
 32327  
 32328  /-- The limiting factor element and its strong convergence are conclusions.
 32329  No expectation, periodicity, or operator limit is supplied as a hypothesis. -/
 32330  theorem aperiodic_average_operator (P : SiteProfile)
 32331      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32332      ∃ B : TowerHilbert P →L[ℂ] TowerHilbert P,
 32333        B ∈ theFactorObject P ∧ ‖B‖ ≤ ‖A‖ ∧
 32334        ∀ v : TowerHilbert P,
 32335          Tendsto
 32336            (fun n : ℕ => periodAverage P ((n : ℝ)+1) (by positivity) A v)
 32337            atTop (𝓝 (B v)) := by
 32338    obtain ⟨z, hz⟩ := aperiodic_average_omega_limit P A
 32339    obtain ⟨B, hB, hnorm, _, hlim⟩ := bounded_omega_limit_lift P
 32340      (fun n : ℕ => periodAverage P ((n : ℝ)+1) (by positivity) A)
 32341      ‖A‖ (norm_nonneg A)
 32342      (fun n => period_average_mem_factor (P := P) ((n : ℝ)+1) (by positivity) A hA)
 32343      (fun n => (period_average_operator (P := P) ((n : ℝ)+1) (by positivity) A).2)
 32344      z hz
 32345    exact ⟨B, hB, hnorm, hlim⟩
 32346  
 32347  #print axioms modularAverageVector
 32348  #print axioms modular_average_vector_add
 32349  #print axioms modular_average_vector_smul
 32350  #print axioms modular_average_vector_bound
 32351  #print axioms modularVectorAverage
 32352  #print axioms modular_vector_average_apply
 32353  #print axioms modular_vector_average_norm_le_one
 32354  #print axioms modular_vector_average_local_limit
 32355  #print axioms modular_vector_average_cauchy
 32356  #print axioms modular_vector_average_limit_exists
 32357  #print axioms period_average_omega_eq_vector_average
 32358  #print axioms aperiodic_average_omega_limit
 32359  #print axioms aperiodic_average_operator
 32360  
 32361  end
 32362  end ChatgptAudit.Aperiodic046
 32363  ''',
 32364      "TGLExt/AperiodicAveragePrefix.lean":
 32365  r'''-- ---------------------------------------------------------------------
 32366  -- PEDRA DA BANCADA CHATGPT — ENTREGA_046 (06-07/09/2026), transposta em 07/09/2026
 32367  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 32368  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 32369  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 32370  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 32371  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 32372  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 32373  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 32374  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 32375  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 32376  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 32377  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 32378  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 32379  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 32380  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 32381  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 32382  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 32383  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 32384  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 32385  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 32386  --     da area (9/10 vs 1377/1250 no 2o par).
 32387  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 32388  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 32389  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 32390  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 32391  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 32392  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 32393  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 32394  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 32395  -- ---------------------------------------------------------------------
 32396  import TGLExt.AperiodicPhaseAverage
 32397  
 32398  set_option autoImplicit false
 32399  set_option maxHeartbeats 1200000
 32400  
 32401  namespace ChatgptAudit.Aperiodic046
 32402  
 32403  open TGLExt Matrix MeasureTheory Filter
 32404  open scoped Topology
 32405  
 32406  noncomputable section
 32407  
 32408  /-- Projecting a finite-time average is exactly the local finite matrix average. -/
 32409  theorem period_average_prefix_vector (P : SiteProfile) (T : ℝ) (hT : 0 < T)
 32410      (N : ℕ) (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 32411      towerExpectation P N (periodAverage P T hT A) (hOmega P) =
 32412        levelEmbeddingCLM P N (flowAverage P T N (expectationMatrix P N A)) := by
 32413    rw [expectation_omega, (period_average_operator T hT A).1]
 32414    have ho (t : ℝ) : modularConjugation P t A (hOmega P) =
 32415        modularFlow P t (A (hOmega P)) := by
 32416      change modularFlow P t (A (modularFlow P (-t) (hOmega P))) = _
 32417      rw [modularFlow_fixes_omega]
 32418    simp_rw [ho]
 32419    rw [(levelProject P N).map_smul_of_tower,
 32420      ← (levelProject P N).intervalIntegral_comp_comm
 32421        ((modularFlow_strongly_continuous (A (hOmega P))).intervalIntegrable 0 T)]
 32422    simp_rw [project_flow_commutes, ← expectation_omega]
 32423    change T⁻¹ • (∫ t in (0 : ℝ)..T,
 32424      modularFlow P t (towerPi P (expectationMatrix P N A) (hOmega P))) = _
 32425    simp_rw [towerPi_omega]
 32426    exact local_average_eq_embedding P T N (expectationMatrix P N A)
 32427  
 32428  /-- Each finite cut of the time averages has the spectral-pinching limit. -/
 32429  theorem period_average_prefix_omega_limit (P : SiteProfile) (N : ℕ)
 32430      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 32431      Tendsto
 32432        (fun n : ℕ => towerExpectation P N
 32433          (periodAverage P ((n : ℝ) + 1) (by positivity) A) (hOmega P))
 32434        atTop (𝓝 (levelEmbedding P N
 32435          (specExpect (towerW P N) (expectationMatrix P N A)))) := by
 32436    have h := ((levelEmbeddingCLM P N).continuous.tendsto
 32437        (specExpect (towerW P N) (expectationMatrix P N A))).comp
 32438      (flow_average_limit P N (expectationMatrix P N A))
 32439    have he : levelEmbeddingCLM P N
 32440        (specExpect (towerW P N) (expectationMatrix P N A)) =
 32441        levelEmbedding P N (specExpect (towerW P N) (expectationMatrix P N A)) := rfl
 32442    rw [he] at h
 32443    apply h.congr'
 32444    exact Filter.Eventually.of_forall (fun n =>
 32445      (period_average_prefix_vector P ((n : ℝ) + 1) (by positivity) N A).symm)
 32446  
 32447  /-- A limit on Ω forces the exact prefix identity; existence of that limit is separate. -/
 32448  theorem aperiodic_average_prefix_of_limit (P : SiteProfile) (N : ℕ)
 32449      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 32450      (hlim : Tendsto
 32451        (fun n : ℕ => periodAverage P ((n : ℝ) + 1) (by positivity) A (hOmega P))
 32452        atTop (𝓝 (B (hOmega P)))) :
 32453      towerExpectation P N B =
 32454        towerPi P (specExpect (towerW P N) (expectationMatrix P N A)) := by
 32455    apply factor_eq_of_omega (expectation_mem_factor _ _) (towerPi_mem_factor _)
 32456    rw [towerPi_omega]
 32457    have h : Tendsto
 32458        (fun n : ℕ => towerExpectation P N
 32459          (periodAverage P ((n : ℝ) + 1) (by positivity) A) (hOmega P))
 32460        atTop (𝓝 (towerExpectation P N B (hOmega P))) := by
 32461      have hcomp := ((levelProject P N).continuous.tendsto (B (hOmega P))).comp hlim
 32462      have he : levelProject P N (B (hOmega P)) =
 32463          towerExpectation P N B (hOmega P) := by rw [expectation_omega]
 32464      rw [he] at hcomp
 32465      apply hcomp.congr'
 32466      exact Filter.Eventually.of_forall (fun n : ℕ => by
 32467        change levelProject P N
 32468            (periodAverage P ((n : ℝ) + 1) (by positivity) A (hOmega P)) =
 32469          towerExpectation P N
 32470            (periodAverage P ((n : ℝ) + 1) (by positivity) A) (hOmega P)
 32471        rw [expectation_omega])
 32472    exact tendsto_nhds_unique h (period_average_prefix_omega_limit P N A)
 32473  
 32474  #print axioms period_average_prefix_vector
 32475  #print axioms period_average_prefix_omega_limit
 32476  #print axioms aperiodic_average_prefix_of_limit
 32477  
 32478  end
 32479  
 32480  end ChatgptAudit.Aperiodic046
 32481  ''',
 32482      "TGLExt/AperiodicCentralizerExpectation.lean":
 32483  r'''-- ---------------------------------------------------------------------
 32484  -- PEDRA DA BANCADA CHATGPT — ENTREGA_046 (06-07/09/2026), transposta em 07/09/2026
 32485  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 32486  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 32487  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 32488  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 32489  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 32490  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 32491  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 32492  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 32493  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 32494  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 32495  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 32496  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 32497  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 32498  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 32499  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 32500  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 32501  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 32502  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 32503  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 32504  --     da area (9/10 vs 1377/1250 no 2o par).
 32505  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 32506  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 32507  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 32508  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 32509  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 32510  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 32511  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 32512  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 32513  -- ---------------------------------------------------------------------
 32514  import TGLExt.AperiodicVectorAverage
 32515  import TGLExt.AperiodicAveragePrefix
 32516  import TGLExt.TracialCentralizerExpectation
 32517  
 32518  set_option autoImplicit false
 32519  set_option maxHeartbeats 1200000
 32520  
 32521  namespace ChatgptAudit.Aperiodic046
 32522  
 32523  open TGLExt Filter
 32524  open scoped Topology
 32525  
 32526  noncomputable section
 32527  
 32528  /-- Choose the constructed strong limit on the factor; the contract ignores values outside it. -/
 32529  def aperiodicExpectation (P : SiteProfile)
 32530      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 32531      TowerHilbert P →L[ℂ] TowerHilbert P := by
 32532    classical
 32533    exact if hA : A ∈ theFactorObject P then
 32534      Classical.choose (aperiodic_average_operator P A hA)
 32535    else 0
 32536  
 32537  /-- Membership, norm bound, and strong convergence are proved by the operator construction. -/
 32538  theorem aperiodic_expectation_spec (P : SiteProfile)
 32539      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32540      aperiodicExpectation P A ∈ theFactorObject P ∧
 32541        ‖aperiodicExpectation P A‖ ≤ ‖A‖ ∧
 32542        ∀ v, Tendsto
 32543          (fun n : ℕ => periodAverage P ((n : ℝ) + 1) (by positivity) A v)
 32544          atTop (𝓝 (aperiodicExpectation P A v)) := by
 32545    simpa only [aperiodicExpectation, dif_pos hA] using
 32546      Classical.choose_spec (aperiodic_average_operator P A hA)
 32547  
 32548  /-- The selected limit has the local pinching as every finite prefix. -/
 32549  theorem aperiodic_expectation_prefix (P : SiteProfile) (N : ℕ)
 32550      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32551      towerExpectation P N (aperiodicExpectation P A) =
 32552        towerPi P (specExpect (towerW P N) (expectationMatrix P N A)) :=
 32553    aperiodic_average_prefix_of_limit P N A (aperiodicExpectation P A)
 32554      ((aperiodic_expectation_spec P A hA).2.2 (hOmega P))
 32555  
 32556  /-- The limit lies in the global centralizer, without a common local phase period. -/
 32557  theorem aperiodic_expectation_into (P : SiteProfile)
 32558      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32559      aperiodicExpectation P A ∈ omegaCentralizer P := by
 32560    apply centralizer_from_expectations _ (aperiodic_expectation_spec P A hA).1
 32561    intro N
 32562    rw [aperiodic_expectation_prefix P N A hA]
 32563    exact pinching_into_global_centralizer _ _
 32564  
 32565  /-- Every element of the centralizer is fixed by the constructed map. -/
 32566  theorem aperiodic_expectation_fixes (P : SiteProfile)
 32567      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ omegaCentralizer P) :
 32568      aperiodicExpectation P A = A := by
 32569    have he (N : ℕ) :
 32570        towerExpectation P N (aperiodicExpectation P A) = towerExpectation P N A := by
 32571      rw [aperiodic_expectation_prefix P N A hA.1,
 32572        pinching_fixes_global_local N _
 32573          (expectation_of_centralizer_is_centralizer N A hA)]
 32574      rfl
 32575    apply factor_eq_of_omega (aperiodic_expectation_spec P A hA.1).1 hA.1
 32576    have ht := expectation_omega_limit (aperiodicExpectation P A)
 32577    simp only [he] at ht
 32578    exact tendsto_nhds_unique ht (expectation_omega_limit A)
 32579  
 32580  /-- The finite pinching orthogonalities pass to the GNS limit. -/
 32581  theorem aperiodic_expectation_ortho (P : SiteProfile)
 32582      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 32583      (hA : A ∈ theFactorObject P) (hB : B ∈ omegaCentralizer P) :
 32584      omegaState P (star B * (A - aperiodicExpectation P A)) = 0 := by
 32585    have hn (N : ℕ) : inner ℂ (towerExpectation P N B (hOmega P))
 32586        (towerExpectation P N A (hOmega P) -
 32587          towerExpectation P N (aperiodicExpectation P A) (hOmega P)) = 0 := by
 32588      have h := pinching_global_ortho N (expectationMatrix P N A)
 32589        (towerExpectation P N B) (expectation_of_centralizer_is_centralizer N B hB)
 32590      rw [omega_product_inner, star_star] at h
 32591      rw [aperiodic_expectation_prefix P N A hA]
 32592      exact h
 32593    have ht : Tendsto (fun N => inner ℂ (towerExpectation P N B (hOmega P))
 32594        (towerExpectation P N A (hOmega P) -
 32595          towerExpectation P N (aperiodicExpectation P A) (hOmega P)))
 32596        atTop (𝓝 (inner ℂ (B (hOmega P))
 32597          (A (hOmega P) - aperiodicExpectation P A (hOmega P)))) :=
 32598      (expectation_omega_limit B).inner
 32599        ((expectation_omega_limit A).sub
 32600          (expectation_omega_limit (aperiodicExpectation P A)))
 32601    have he : (fun N => inner ℂ (towerExpectation P N B (hOmega P))
 32602        (towerExpectation P N A (hOmega P) -
 32603          towerExpectation P N (aperiodicExpectation P A) (hOmega P))) =
 32604        (fun _ : ℕ => (0 : ℂ)) := funext hn
 32605    rw [he] at ht
 32606    have hz := tendsto_nhds_unique ht tendsto_const_nhds
 32607    rw [omega_product_inner, star_star]
 32608    exact hz
 32609  
 32610  /-- A constructed inhabitant for every admissible profile, including aperiodic ones. -/
 32611  def aperiodicExpectationInput (P : SiteProfile) : ExpectationInput P where
 32612    E := aperiodicExpectation P
 32613    into := aperiodic_expectation_into P
 32614    fixes := aperiodic_expectation_fixes P
 32615    ortho := fun A hA B hB => aperiodic_expectation_ortho P A B hA hB
 32616  
 32617  theorem aperiodic_contract_inhabited (P : SiteProfile) : Nonempty (ExpectationInput P) :=
 32618    ⟨aperiodicExpectationInput P⟩
 32619  
 32620  theorem aperiodic_expectation_contractive (P : SiteProfile)
 32621      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32622      ‖(aperiodicExpectationInput P).E A‖ ≤ ‖A‖ :=
 32623    (aperiodic_expectation_spec P A hA).2.1
 32624  
 32625  theorem aperiodic_expectation_idempotent (P : SiteProfile)
 32626      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32627      (aperiodicExpectationInput P).E ((aperiodicExpectationInput P).E A) =
 32628        (aperiodicExpectationInput P).E A :=
 32629    (aperiodicExpectationInput P).fixes _ ((aperiodicExpectationInput P).into A hA)
 32630  
 32631  #print axioms aperiodicExpectation
 32632  #print axioms aperiodic_expectation_spec
 32633  #print axioms aperiodic_expectation_prefix
 32634  #print axioms aperiodic_expectation_into
 32635  #print axioms aperiodic_expectation_fixes
 32636  #print axioms aperiodic_expectation_ortho
 32637  #print axioms aperiodicExpectationInput
 32638  #print axioms aperiodic_contract_inhabited
 32639  #print axioms aperiodic_expectation_contractive
 32640  #print axioms aperiodic_expectation_idempotent
 32641  
 32642  end
 32643  
 32644  end ChatgptAudit.Aperiodic046
 32645  ''',
 32646      "TGLExt/AperiodicTowerLift.lean":
 32647  r'''-- ---------------------------------------------------------------------
 32648  -- PEDRA DA BANCADA CHATGPT — ENTREGA_046 (06-07/09/2026), transposta em 07/09/2026
 32649  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 32650  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 32651  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 32652  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 32653  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 32654  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 32655  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 32656  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 32657  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 32658  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 32659  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 32660  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 32661  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 32662  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 32663  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 32664  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 32665  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 32666  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 32667  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 32668  --     da area (9/10 vs 1377/1250 no 2o par).
 32669  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 32670  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 32671  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 32672  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 32673  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 32674  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 32675  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 32676  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 32677  -- ---------------------------------------------------------------------
 32678  import TGLExt.AperiodicCentralizerExpectation
 32679  import TGLExt.TheLiftFiresOnThePeriodicTower
 32680  import TGLExt.TheModularFlowIsAHorizon
 32681  
 32682  set_option autoImplicit false
 32683  
 32684  namespace ChatgptAudit.Aperiodic046
 32685  
 32686  open TGLExt
 32687  
 32688  noncomputable section
 32689  
 32690  /-- The lift now has a constructed expectation for every admissible profile. -/
 32691  theorem the_lift_fires_on_the_aperiodic_tower (P : SiteProfile) (h : TowerHorizon P) :
 32692      ∀ A ∈ theFactorObject P,
 32693        adT h ((aperiodicExpectationInput P).E A) =
 32694          (aperiodicExpectationInput P).E (adT h A) :=
 32695    the_lift_on_the_tower (aperiodicExpectationInput P) h
 32696  
 32697  /-- Every other inhabitant agrees on the factor and has the same covariance. -/
 32698  theorem every_expectation_on_the_general_tower_is_covariant (P : SiteProfile)
 32699      (I : ExpectationInput P) (h : TowerHorizon P) :
 32700      ∀ A ∈ theFactorObject P,
 32701        I.E A = (aperiodicExpectationInput P).E A ∧
 32702          adT h (I.E A) = I.E (adT h A) :=
 32703    fun A hA => ⟨the_expectation_is_unique I (aperiodicExpectationInput P) A hA,
 32704      the_lift_on_the_tower I h A hA⟩
 32705  
 32706  theorem aperiodic_expectation_agrees_periodic (P : SiteProfile)
 32707      (T : ℝ) (hT : 0 < T) (hp : LocalPhasePeriod P T)
 32708      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32709      (aperiodicExpectationInput P).E A = (periodicExpectationInput P T hT hp).E A :=
 32710    the_expectation_is_unique (aperiodicExpectationInput P)
 32711      (periodicExpectationInput P T hT hp) A hA
 32712  
 32713  theorem aperiodic_expectation_agrees_tracial (P : SiteProfile)
 32714      (hp : ∀ n, P.w n = 1 / 2)
 32715      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32716      (aperiodicExpectationInput P).E A = (tracialExpectationInput P hp).E A :=
 32717    the_expectation_is_unique (aperiodicExpectationInput P) (tracialExpectationInput P hp) A hA
 32718  
 32719  theorem aperiodic_expectation_commutes_with_modular_flow (P : SiteProfile) (t : ℝ) :
 32720      ∀ A ∈ theFactorObject P,
 32721        modularConjugation P t ((aperiodicExpectationInput P).E A) =
 32722          (aperiodicExpectationInput P).E (modularConjugation P t A) :=
 32723    every_expectation_commutes_with_modular_flow (aperiodicExpectationInput P) t
 32724  
 32725  /-- The response composition remains conditional on a factor-preserving covariant source. -/
 32726  theorem response_covariant_on_the_general_tower (P : SiteProfile) (h : TowerHorizon P)
 32727      (K : (TowerHilbert P →L[ℂ] TowerHilbert P) → (TowerHilbert P →L[ℂ] TowerHilbert P))
 32728      (hKmem : ∀ A ∈ theFactorObject P, K A ∈ theFactorObject P)
 32729      (hKcov : ∀ A ∈ theFactorObject P, adT h (K A) = K (adT h A)) :
 32730      ∀ A ∈ theFactorObject P,
 32731        adT h ((aperiodicExpectationInput P).E (K A)) =
 32732          (aperiodicExpectationInput P).E (K (adT h A)) := by
 32733    intro A hA
 32734    rw [the_lift_on_the_tower (aperiodicExpectationInput P) h (K A) (hKmem A hA),
 32735      hKcov A hA]
 32736  
 32737  #print axioms the_lift_fires_on_the_aperiodic_tower
 32738  #print axioms every_expectation_on_the_general_tower_is_covariant
 32739  #print axioms aperiodic_expectation_agrees_periodic
 32740  #print axioms aperiodic_expectation_agrees_tracial
 32741  #print axioms aperiodic_expectation_commutes_with_modular_flow
 32742  #print axioms response_covariant_on_the_general_tower
 32743  
 32744  end
 32745  
 32746  end ChatgptAudit.Aperiodic046
 32747  ''',
 32748      "TGLExt/ExpectationAlgebra.lean":
 32749  r'''-- ---------------------------------------------------------------------
 32750  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 32751  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 32752  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 32753  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 32754  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 32755  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 32756  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 32757  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 32758  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 32759  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 32760  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 32761  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 32762  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 32763  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 32764  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 32765  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 32766  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 32767  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 32768  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 32769  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 32770  --     da area (9/10 vs 1377/1250 no 2o par).
 32771  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 32772  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 32773  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 32774  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 32775  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 32776  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 32777  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 32778  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 32779  -- ---------------------------------------------------------------------
 32780  import TGLExt.CentralizerDensity
 32781  import TGLExt.AperiodicCentralizerExpectation
 32782  
 32783  set_option autoImplicit false
 32784  set_option maxHeartbeats 1200000
 32785  
 32786  namespace ChatgptAudit.Expectation047
 32787  
 32788  open TGLExt ChatgptAudit.Density033 ChatgptAudit.Aperiodic046
 32789  
 32790  noncomputable section
 32791  
 32792  /-- The vector state takes adjoints to scalar conjugates. -/
 32793  theorem omega_state_star (P : SiteProfile)
 32794      (A : TowerHilbert P →L[ℂ] TowerHilbert P) :
 32795      omegaState P (star A) = star (omegaState P A) := by
 32796    change inner ℂ (hOmega P) (ContinuousLinearMap.adjoint A (hOmega P)) =
 32797      star (inner ℂ (hOmega P) (A (hOmega P)))
 32798    rw [ContinuousLinearMap.adjoint_inner_right]
 32799    exact (inner_conj_symm (A (hOmega P)) (hOmega P)).symm
 32800  
 32801  /-- The state centralizer is closed under adjoints. -/
 32802  theorem omega_centralizer_star (P : SiteProfile)
 32803      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ omegaCentralizer P) :
 32804      star A ∈ omegaCentralizer P := by
 32805    refine ⟨star_mem hA.1, ?_⟩
 32806    intro B hB
 32807    have h := hA.2 (star B) (star_mem hB)
 32808    have hs : omegaState P (star (A * star B)) =
 32809        omegaState P (star (star B * A)) := by
 32810      simpa only [omega_state_star] using congrArg star h
 32811    simpa only [star_mul, star_star] using hs.symm
 32812  
 32813  /-- Orthogonality determines a single image, without positing a second expectation. -/
 32814  theorem expectation_eq_of_ortho (P : SiteProfile) (I : ExpectationInput P)
 32815      (A C : TowerHilbert P →L[ℂ] TowerHilbert P)
 32816      (hA : A ∈ theFactorObject P) (hC : C ∈ omegaCentralizer P)
 32817      (h : ∀ B ∈ omegaCentralizer P, omegaState P (star B * (A-C)) = 0) :
 32818      I.E A = C := by
 32819    have hE := I.into A hA
 32820    have hD : I.E A-C ∈ omegaCentralizer P := by
 32821      refine ⟨sub_mem hE.1 hC.1, ?_⟩
 32822      intro B hB
 32823      rw [sub_mul, mul_sub, omegaState_sub, omegaState_sub, hE.2 B hB, hC.2 B hB]
 32824    apply sub_eq_zero.mp
 32825    apply omega_definite hD.1
 32826    have hid : I.E A-C = (A-C)-(A-I.E A) := by abel
 32827    calc
 32828      omegaState P (star (I.E A-C) * (I.E A-C)) =
 32829          omegaState P (star (I.E A-C) * ((A-C)-(A-I.E A))) :=
 32830        congrArg (fun X => omegaState P (star (I.E A-C) * X)) hid
 32831      _ = 0 := by
 32832        rw [mul_sub, omegaState_sub, h _ hD, I.ortho A hA _ hD, sub_self]
 32833  
 32834  theorem expectation_zero (P : SiteProfile) (I : ExpectationInput P) :
 32835      I.E 0 = 0 :=
 32836    I.fixes 0 (omega_centralizer_zero P)
 32837  
 32838  theorem expectation_one (P : SiteProfile) (I : ExpectationInput P) :
 32839      I.E 1 = 1 :=
 32840    I.fixes 1 (omega_centralizer_one P)
 32841  
 32842  theorem expectation_add (P : SiteProfile) (I : ExpectationInput P)
 32843      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 32844      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P) :
 32845      I.E (A+B) = I.E A+I.E B := by
 32846    apply expectation_eq_of_ortho P I (A+B) (I.E A+I.E B) (add_mem hA hB)
 32847      (omega_centralizer_add P (I.into A hA) (I.into B hB))
 32848    intro C hC
 32849    have hid : A+B-(I.E A+I.E B) = (A-I.E A)+(B-I.E B) := by abel
 32850    rw [hid, mul_add, omega_state_add, I.ortho A hA C hC, I.ortho B hB C hC, add_zero]
 32851  
 32852  theorem expectation_smul (P : SiteProfile) (I : ExpectationInput P) (c : ℂ)
 32853      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32854      I.E (c • A) = c • I.E A := by
 32855    apply expectation_eq_of_ortho P I (c • A) (c • I.E A)
 32856      ((theFactorObject P).toStarSubalgebra.smul_mem hA c)
 32857      (omega_centralizer_smul P c (I.into A hA))
 32858    intro B hB
 32859    rw [← smul_sub, mul_smul_comm, omega_state_smul, I.ortho A hA B hB, mul_zero]
 32860  
 32861  theorem expectation_sub (P : SiteProfile) (I : ExpectationInput P)
 32862      (A B : TowerHilbert P →L[ℂ] TowerHilbert P)
 32863      (hA : A ∈ theFactorObject P) (hB : B ∈ theFactorObject P) :
 32864      I.E (A-B) = I.E A-I.E B := by
 32865    have hE : I.E A-I.E B ∈ omegaCentralizer P := by
 32866      refine ⟨sub_mem (I.into A hA).1 (I.into B hB).1, ?_⟩
 32867      intro C hC
 32868      rw [sub_mul, mul_sub, omegaState_sub, omegaState_sub,
 32869        (I.into A hA).2 C hC, (I.into B hB).2 C hC]
 32870    apply expectation_eq_of_ortho P I (A-B) (I.E A-I.E B) (sub_mem hA hB) hE
 32871    intro C hC
 32872    have hid : A-B-(I.E A-I.E B) = (A-I.E A)-(B-I.E B) := by abel
 32873    rw [hid, mul_sub, omegaState_sub, I.ortho A hA C hC, I.ortho B hB C hC, sub_self]
 32874  
 32875  theorem expectation_preserves_omega (P : SiteProfile) (I : ExpectationInput P)
 32876      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32877      omegaState P (I.E A) = omegaState P A := by
 32878    have h := I.ortho A hA 1 (omega_centralizer_one P)
 32879    rw [star_one, one_mul, omegaState_sub] at h
 32880    exact (sub_eq_zero.mp h).symm
 32881  
 32882  /-- Adjoint preservation uses centralizer cyclicity and orthogonality. -/
 32883  theorem expectation_star (P : SiteProfile) (I : ExpectationInput P)
 32884      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32885      I.E (star A) = star (I.E A) := by
 32886    apply expectation_eq_of_ortho P I (star A) (star (I.E A)) (star_mem hA)
 32887      (omega_centralizer_star P (I.E A) (I.into A hA))
 32888    intro B hB
 32889    have h := I.ortho A hA (star B) (omega_centralizer_star P B hB)
 32890    simp only [star_star] at h
 32891    have hr : omegaState P ((A-I.E A)*B) = 0 :=
 32892      (hB.2 (A-I.E A) (sub_mem hA (I.into A hA).1)).symm.trans h
 32893    have hs : omegaState P (star ((A-I.E A)*B)) = 0 := by
 32894      rw [omega_state_star, hr, star_zero]
 32895    simpa only [star_mul, star_sub] using hs
 32896  
 32897  theorem expectation_mul_left (P : SiteProfile) (I : ExpectationInput P)
 32898      (C A : TowerHilbert P →L[ℂ] TowerHilbert P)
 32899      (hC : C ∈ omegaCentralizer P) (hA : A ∈ theFactorObject P) :
 32900      I.E (C*A) = C*I.E A := by
 32901    apply expectation_eq_of_ortho P I (C*A) (C*I.E A) (mul_mem hC.1 hA)
 32902      (omega_centralizer_mul P hC (I.into A hA))
 32903    intro B hB
 32904    have h := I.ortho A hA (star C*B)
 32905      (omega_centralizer_mul P (omega_centralizer_star P C hC) hB)
 32906    rw [star_mul, star_star] at h
 32907    calc
 32908      omegaState P (star B*(C*A-C*I.E A)) =
 32909          omegaState P ((star B*C)*(A-I.E A)) := by
 32910        congr 1
 32911        noncomm_ring
 32912      _ = 0 := h
 32913  
 32914  theorem expectation_mul_right (P : SiteProfile) (I : ExpectationInput P)
 32915      (A D : TowerHilbert P →L[ℂ] TowerHilbert P)
 32916      (hA : A ∈ theFactorObject P) (hD : D ∈ omegaCentralizer P) :
 32917      I.E (A*D) = I.E A*D := by
 32918    apply expectation_eq_of_ortho P I (A*D) (I.E A*D) (mul_mem hA hD.1)
 32919      (omega_centralizer_mul P (I.into A hA) hD)
 32920    intro B hB
 32921    have h := I.ortho A hA (B*star D)
 32922      (omega_centralizer_mul P hB (omega_centralizer_star P D hD))
 32923    rw [star_mul, star_star] at h
 32924    calc
 32925      omegaState P (star B*(A*D-I.E A*D)) =
 32926          omegaState P ((star B*(A-I.E A))*D) := by
 32927        congr 1
 32928      _ = omegaState P (D*(star B*(A-I.E A))) :=
 32929        (hD.2 (star B*(A-I.E A))
 32930          (mul_mem (star_mem hB.1) (sub_mem hA (I.into A hA).1))).symm
 32931      _ = omegaState P ((D*star B)*(A-I.E A)) := by rw [mul_assoc]
 32932      _ = 0 := h
 32933  
 32934  theorem expectation_bimodular (P : SiteProfile) (I : ExpectationInput P)
 32935      (C A D : TowerHilbert P →L[ℂ] TowerHilbert P)
 32936      (hC : C ∈ omegaCentralizer P) (hA : A ∈ theFactorObject P)
 32937      (hD : D ∈ omegaCentralizer P) :
 32938      I.E (C*A*D) = C*I.E A*D := by
 32939    rw [expectation_mul_right P I (C*A) D (mul_mem hC.1 hA) hD,
 32940      expectation_mul_left P I C A hC hA]
 32941  
 32942  /-- Any contract inherits the constructed norm estimate by uniqueness on the factor. -/
 32943  theorem expectation_norm_le (P : SiteProfile) (I : ExpectationInput P)
 32944      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (hA : A ∈ theFactorObject P) :
 32945      ‖I.E A‖ ≤ ‖A‖ := by
 32946    rw [the_expectation_is_unique I (aperiodicExpectationInput P) A hA]
 32947    exact aperiodic_expectation_contractive P A hA
 32948  
 32949  /-- The expectation is linear on the factor; no assertion concerns external inputs. -/
 32950  def expectationLinearMap (P : SiteProfile) (I : ExpectationInput P) :
 32951      (theFactorObject P).toStarSubalgebra →ₗ[ℂ]
 32952        (TowerHilbert P →L[ℂ] TowerHilbert P) where
 32953    toFun := fun A => I.E A
 32954    map_add' := fun A B => expectation_add P I A B A.property B.property
 32955    map_smul' := fun c A => expectation_smul P I c A A.property
 32956  
 32957  theorem expectation_linear_map_apply (P : SiteProfile) (I : ExpectationInput P)
 32958      (A : (theFactorObject P).toStarSubalgebra) :
 32959      expectationLinearMap P I A = I.E A := rfl
 32960  
 32961  /-- Continuity follows from the norm bound, which was derived rather than added to the contract. -/
 32962  def expectationContinuousLinearMap (P : SiteProfile) (I : ExpectationInput P) :
 32963      (theFactorObject P).toStarSubalgebra →L[ℂ]
 32964        (TowerHilbert P →L[ℂ] TowerHilbert P) :=
 32965    (expectationLinearMap P I).mkContinuous 1 (fun A => by
 32966      change ‖I.E A‖ ≤ 1*‖(A : TowerHilbert P →L[ℂ] TowerHilbert P)‖
 32967      simpa only [one_mul] using expectation_norm_le P I A A.property)
 32968  
 32969  theorem expectation_continuous_linear_map_apply (P : SiteProfile) (I : ExpectationInput P)
 32970      (A : (theFactorObject P).toStarSubalgebra) :
 32971      expectationContinuousLinearMap P I A = I.E A := rfl
 32972  
 32973  theorem expectation_continuous_linear_map_norm_le_one (P : SiteProfile)
 32974      (I : ExpectationInput P) :
 32975      ‖expectationContinuousLinearMap P I‖ ≤ 1 := by
 32976    apply ContinuousLinearMap.opNorm_le_bound _ (by norm_num)
 32977    intro A
 32978    change ‖I.E A‖ ≤ 1*‖(A : TowerHilbert P →L[ℂ] TowerHilbert P)‖
 32979    simpa only [one_mul] using expectation_norm_le P I A A.property
 32980  
 32981  #print axioms omega_state_star
 32982  #print axioms omega_centralizer_star
 32983  #print axioms expectation_eq_of_ortho
 32984  #print axioms expectation_zero
 32985  #print axioms expectation_one
 32986  #print axioms expectation_add
 32987  #print axioms expectation_smul
 32988  #print axioms expectation_sub
 32989  #print axioms expectation_preserves_omega
 32990  #print axioms expectation_star
 32991  #print axioms expectation_mul_left
 32992  #print axioms expectation_mul_right
 32993  #print axioms expectation_bimodular
 32994  #print axioms expectation_norm_le
 32995  #print axioms expectationLinearMap
 32996  #print axioms expectation_linear_map_apply
 32997  #print axioms expectationContinuousLinearMap
 32998  #print axioms expectation_continuous_linear_map_apply
 32999  #print axioms expectation_continuous_linear_map_norm_le_one
 33000  
 33001  end
 33002  
 33003  end ChatgptAudit.Expectation047
 33004  ''',
 33005      "TGLExt/GeneralExpectationPositive.lean":
 33006  r'''-- ---------------------------------------------------------------------
 33007  -- PEDRA DA BANCADA CHATGPT — ENTREGA_047 (06-07/09/2026), transposta em 07/09/2026
 33008  -- Lote 046..054 (ORDEM_008 cumprida; «tudo o que a bancada podia», 9 entregas, 43 modulos).
 33009  --   046: a ESPERANCA APERIODICA — aperiodicExpectationInput P : ExpectationInput P para TODO perfil da torre
 33010  --     (media de Cesaro do fluxo modular; limite forte; into/fixes/ortho); o levantamento do Lema 3 dispara para
 33011  --     todo perfil e todo horizonte (the_lift_fires_on_the_aperiodic_tower); unicidade; E comuta com sigma_t.
 33012  --   047: propriedades da esperanca — linear sobre M, preserva 1/estado/adjunto, bimodular sobre o centralizador,
 33013  --     COMPLETAMENTE POSITIVA (CompletelyPositiveMap da mathlib), contracao GNS, NORMAL (supremos positivos dirigidos).
 33014  --   048: obstrucoes da identificacao modular/geometrica — Borchers trivial sobrevive ao transporte de estado (027);
 33015  --     periodo do fluxo forca retorno de rotulos em localizacao fiel covariante; ligado ao boost 044 (negativos tipados).
 33016  --   049-050: SUBESPACO PADRAO CONTINUO em L^2 — T_c = M_exp(-c xi) positivo auto-adjunto (grafo limitado), J
 33017  --     antiunitaria, S_c = J T_c involucao fechada, K_c = Fix S_c subespaco padrao; adjunto S_c^dagger = T_c J,
 33018  --     Delta_c = S_c^dagger S_c = T_c^2 = T_{2c} com igualdade de dominios, resolvente (I + Delta_c)^{-1}.
 33019  --     Identificacao T_c = Delta_c^{1/2} e BW seguem OPEN.
 33020  --   051: balanco optico finito — Q - K DeltaA = K E com E >= 0 (integral optica), E/t^4 -> (a^2 + c^2)/12; Riccati;
 33021  --     no caso variavel o drift Z_R(s) - s R(s) persiste (controles).
 33022  --   052: setor horizontal (plano de Pauli X,Y do 1o sitio) — a esperanca centralizante zera as duas direcoes;
 33023  --     o horizonte modular faz o quarto de volta; forma invariante = c x produto GNS real; [INPUT] traco relativo = 1
 33024  --     fixa c = 1/2 (densidade de area 1/2); forma efetiva de densidade |2p - 1|. Escala livre sem calibracao por Omega.
 33025  --   053: polarizador D = P_R(-i)P_R no Hilbert real; acao GNS de todo TowerHorizon preserva Omega e entrelaca D;
 33026  --     radical = centralizador (setor auto-adjunto); CONTRAEXEMPLO: covariancia + calibracao comum NAO da unicidade
 33027  --     da area (9/10 vs 1377/1250 no 2o par).
 33028  --   054: custo modular do polarizador C_D(x) = sum 2||D^(n+1)x||^2/(2n+1): l.s.c., preservado por todo TowerHorizon,
 33029  --     custo zero <=> centralizador; f(0)=0, f(0)=2 localModularCost; C_D(X_1 Omega) = log2/3 na referencia p = 1/3.
 33030  --   Estatuto: [REAL] o que esta compilado; [INPUT] calibracao por Omega, traco relativo = 1; [OPEN] H3, selecao
 33031  --   fisica da area, escala dimensional, regiao <-> algebra, BW/identificacao T_c = Delta^{1/2}, reconstrucao geral.
 33032  -- Auditoria da gerencia (sessao d554e796, 07/09/2026): hashes 185/185 (9 entregas); 9/9 auditores exit 0;
 33033  --   recompilacao INDEPENDENTE 43/43, axiomas no trio; guarda de colisao; enunciados lidos.
 33034  --   Transposicao: cabecalho + prefixo TGLExt. (+ regra 3).
 33035  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
 33036  -- ---------------------------------------------------------------------
 33037  import TGLExt.ExpectationAlgebra
 33038  import Mathlib.Analysis.InnerProductSpace.Positive
 33039  
 33040  set_option autoImplicit false
 33041  set_option maxHeartbeats 1200000
 33042  
 33043  namespace ChatgptAudit.Expectation047
 33044  
 33045  open TGLExt Filter MeasureTheory
 33046  open ChatgptAudit.Aperiodic046
 33047  open scoped Topology ComplexOrder
 33048  
 33049  noncomputable section
 33050  
 33051  /-- Simultaneous modular transport of both test vectors is the actual conjugation form. -/
 33052  theorem modular_conjugation_inner (P : SiteProfile) (t : ℝ)
 33053      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (v w : TowerHilbert P) :
 33054      inner ℂ v (modularConjugation P t A w) =
 33055        inner ℂ (modularFlow P (-t) v) (A (modularFlow P (-t) w)) := by
 33056    have h := (modularFlowIsometry P t).inner_map_map
 33057      (modularFlow P (-t) v) (A (modularFlow P (-t) w))
 33058    change inner ℂ (modularFlow P t (modularFlow P (-t) v))
 33059        (modularFlow P t (A (modularFlow P (-t) w))) = _ at h
 33060    rw [modularFlow_group, add_neg_cancel, modularFlow_zero_time] at h
 33061    exact h
 33062  
 33063  theorem modular_conjugation_inner_continuous (P : SiteProfile)
 33064      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (v w : TowerHilbert P) :
 33065      Continuous (fun t : ℝ => inner ℂ v (modularConjugation P t A w)) :=
 33066    continuous_const.inner (modular_orbit_continuous A w)
 33067  
 33068  /-- The continuous vector functional commutes with the finite-time average. -/
 33069  theorem period_average_inner (P : SiteProfile) (T : ℝ) (hT : 0 < T)
 33070      (A : TowerHilbert P →L[ℂ] TowerHilbert P) (v w : TowerHilbert P) :
 33071      inner ℂ v (periodAverage P T hT A w) =
 33072        T⁻¹ • (∫ t in (0 : ℝ)..T, inner ℂ v (modularConjugation P t A w)) := by
 33073    rw [(period_average_operator T hT A).1]
 33074    change (innerSL ℂ v)
 33075        (T⁻¹ • (∫ t in (0 : ℝ)..T, modularConjugation P t A w)) = _
 33076    rw [(innerSL ℂ v).map_smul_of_tower,
````
